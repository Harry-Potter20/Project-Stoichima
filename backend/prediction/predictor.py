"""
Predictor — loads all trained models at startup and serves predictions.

Decouples model loading from the FastAPI route so models are loaded once
(at app startup via lifespan) rather than on every request.

Usage (in main.py lifespan):
    predictor = Predictor()
    predictor.load()

Usage (in route):
    result = predictor.predict(upcoming_df, finished_df)
"""

import os
import numpy as np
import pandas as pd

from data_processing.feature_engineering import build_features
from data_processing.player_feature_engineering import build_player_features
from models.match_outcome_model import MatchOutcomeModel
from models.goals_model import GoalsModel, MultiLineGoalsModel
from models.goals_distribution_model import GoalsDistributionModel
from models.bilstm_model import BiLSTMModel
from models.player_form_model import PlayerFormModel
from models.ensemble_model import EnsembleModel
from models.xg_model import XGModel


def _pick_outcome(h: float, d: float, a: float, draw_floor: float = 0.40) -> str:
    """
    Outcome pick that doesn't naively argmax draws.

    Draws are rarely the modal result with high probability, so a calibrated
    distribution that leans slightly toward D still loses most of the time when
    you bet it. Only call a draw when it genuinely dominates (>= draw_floor and
    above both sides); otherwise take the stronger of H/A. This changes only the
    headline pick, never the probabilities shown to the user.
    """
    if d >= draw_floor and d > h and d > a:
        return "D"
    return "H" if h >= a else "A"


def _market_implied_from_row(row) -> list[float] | None:
    """
    De-vigged [P(H), P(D), P(A)] from whatever closing/market odds the row
    carries — average market, then Bet365, then opening as last resort.
    Returns None when no usable odds are present (the common case for genuine
    upcoming fixtures, in which the caller simply keeps the model's numbers).
    """
    for h_key, d_key, a_key in (
        ("avg_home", "avg_draw", "avg_away"),
        ("b365_home", "b365_draw", "b365_away"),
        ("opening_home_odds", "opening_draw_odds", "opening_away_odds"),
    ):
        oh, od, oa = row.get(h_key), row.get(d_key), row.get(a_key)
        try:
            oh, od, oa = float(oh), float(od), float(oa)
        except (TypeError, ValueError):
            continue
        if min(oh, od, oa) <= 1.0:
            continue
        raw = [1.0 / oh, 1.0 / od, 1.0 / oa]
        s = sum(raw)
        if s > 0:
            return [r / s for r in raw]
    return None


def _blend_with_market(h: float, d: float, a: float, row, weight: float):
    """
    Anchor model probabilities to the bookmaker line: weight is the share given
    to the market (0 = pure model, 1 = pure market). The closing line is
    extremely well-calibrated, so even a modest weight stops the model from
    doing worse than the market on 1X2. No-op when weight<=0 or odds absent.
    """
    if weight <= 0:
        return h, d, a
    market = _market_implied_from_row(row)
    if market is None:
        return h, d, a
    w = min(max(weight, 0.0), 1.0)
    bh = (1 - w) * h + w * market[0]
    bd = (1 - w) * d + w * market[1]
    ba = (1 - w) * a + w * market[2]
    tot = bh + bd + ba
    return (bh / tot, bd / tot, ba / tot) if tot > 0 else (h, d, a)


def _rotation_penalty_for_match(db, home: str, away: str, match_date) -> float:
    """
    If we have a ConfirmedLineup for either side, compare the starting XI's
    summed xG-per-90 against the team's recent squad-wide xG average. A big
    drop signals heavy rotation (common in friendlies); we return an extra
    shrinkage weight to apply.

    Returns 0.0 when no lineup data is available or the rotation isn't material.
    """
    if db is None or not home or not away:
        return 0.0
    try:
        from app.models import ConfirmedLineup, PlayerMatchStats
        from sqlalchemy import func
        from datetime import datetime, timedelta

        # Only treat lineups confirmed within ±48h of kickoff as authoritative
        if match_date is None:
            return 0.0
        if not isinstance(match_date, datetime):
            try:
                match_date = pd.to_datetime(match_date).to_pydatetime()
            except Exception:
                return 0.0
        window_lo = match_date - timedelta(hours=48)
        window_hi = match_date + timedelta(hours=4)

        worst_drop = 0.0
        for team in (home, away):
            lineup = (
                db.query(ConfirmedLineup)
                .filter(
                    ConfirmedLineup.team == team,
                    ConfirmedLineup.confirmed_at >= window_lo,
                    ConfirmedLineup.confirmed_at <= window_hi,
                )
                .order_by(ConfirmedLineup.confirmed_at.desc())
                .first()
            )
            if not lineup or not lineup.starters:
                continue

            starters = [s.strip() for s in lineup.starters.split(",") if s.strip()][:11]
            if not starters:
                continue

            # Sum starter per-90 xG over the last year
            cutoff = datetime.utcnow() - timedelta(days=730)
            rows = (
                db.query(
                    PlayerMatchStats.player_name,
                    func.sum(PlayerMatchStats.xg).label("xg"),
                    func.sum(PlayerMatchStats.minutes).label("min"),
                )
                .filter(
                    PlayerMatchStats.player_name.in_(starters),
                    PlayerMatchStats.match_date >= cutoff,
                    PlayerMatchStats.minutes.isnot(None),
                )
                .group_by(PlayerMatchStats.player_name)
                .all()
            )
            starter_xg_per_90 = 0.0
            for r in rows:
                if r.min and r.min > 0:
                    starter_xg_per_90 += (r.xg or 0.0) / r.min * 90.0

            # Compare to team's average xG-per-match (sum of starter equivalents)
            team_match_xg = (
                db.query(func.avg(PlayerMatchStats.xg) * 11)
                .filter(
                    PlayerMatchStats.team == team,
                    PlayerMatchStats.match_date >= cutoff,
                )
                .scalar()
            )
            if not team_match_xg or team_match_xg <= 0:
                continue

            drop = 1.0 - (starter_xg_per_90 / float(team_match_xg))
            if drop > worst_drop:
                worst_drop = drop

        # Translate drop → shrinkage. 30% drop ≈ +0.10 shrink, 60% ≈ +0.25.
        if worst_drop < 0.20:
            return 0.0
        return min(0.30, (worst_drop - 0.20) * 0.7)
    except Exception:
        return 0.0

MODEL_DIR = "saved_models"


class Predictor:
    def __init__(self):
        self.outcome_model:      MatchOutcomeModel | None     = None
        self.goals_model:        GoalsModel | None            = None
        self.multiline_model:    MultiLineGoalsModel | None   = None
        self.dist_model:         GoalsDistributionModel | None = None
        self.bilstm_model:       BiLSTMModel | None           = None
        self.player_form_model:  PlayerFormModel | None       = None
        self.ensemble:           EnsembleModel | None         = None
        self.xg_model:           XGModel | None               = None
        self._loaded = False

    def reload_distribution_models(self) -> bool:
        """
        Hot-reload only the Dixon-Coles artifacts (club + international) from disk.
        Used after a live refit so the running predictor picks up new ratings
        WITHOUT re-initialising the BiLSTM — torch can't reset its thread config
        once the process has started, so a full load() would crash mid-run.
        """
        club = os.path.join(MODEL_DIR, "goals_distribution.pkl")
        intl = os.path.join(MODEL_DIR, "goals_distribution_intl.pkl")
        if os.path.exists(club):
            self.dist_model = GoalsDistributionModel.load(club)
        if os.path.exists(intl):
            self.dist_model_intl = GoalsDistributionModel.load(intl)
        return True

    def load(self) -> None:
        """Load all available saved models. Missing models are silently skipped."""
        def _path(name: str) -> str:
            return os.path.join(MODEL_DIR, name)

        if os.path.exists(_path("match_outcome.pkl")):
            self.outcome_model = MatchOutcomeModel()
            self.outcome_model.load(_path("match_outcome.pkl"))

        # Load per-competition variants — keyed by competition ID string
        self._comp_models: dict[str, MatchOutcomeModel] = {}
        for fname in os.listdir(MODEL_DIR):
            if fname.startswith("match_outcome_") and fname.endswith(".pkl") \
                    and "_label_encoder" not in fname:
                comp = fname[len("match_outcome_"):-len(".pkl")]
                try:
                    m = MatchOutcomeModel()
                    m.load(_path(fname))
                    self._comp_models[comp] = m
                except Exception:
                    pass

        if os.path.exists(_path("goals.pkl")):
            self.goals_model = GoalsModel()
            self.goals_model.load(_path("goals.pkl"))

        ml_dir = _path("goals_multiline")
        if os.path.isdir(ml_dir):
            self.multiline_model = MultiLineGoalsModel()
            self.multiline_model.load(ml_dir)

        if os.path.exists(_path("goals_distribution.pkl")):
            self.dist_model = GoalsDistributionModel.load(_path("goals_distribution.pkl"))
        else:
            self.dist_model = None

        # International-only DC model — used for WC/EC/UNL/etc. since the
        # club-trained model has parameters drowned out by 50k+ club matches.
        self.dist_model_intl = None
        if os.path.exists(_path("goals_distribution_intl.pkl")):
            self.dist_model_intl = GoalsDistributionModel.load(_path("goals_distribution_intl.pkl"))

        if os.path.exists(_path("bilstm_model.pt")):
            self.bilstm_model = BiLSTMModel()
            self.bilstm_model.load(_path("bilstm_model.pt"))

        if os.path.exists(_path("player_form_model.pkl")):
            self.player_form_model = PlayerFormModel()
            self.player_form_model.load(_path("player_form_model.pkl"))

        if os.path.exists(_path("xg_model.pkl")):
            try:
                self.xg_model = XGModel()
                self.xg_model.load(_path("xg_model.pkl"))
            except Exception:
                self.xg_model = None

        # Ensemble weights — load if saved, otherwise use defaults
        self.ensemble = EnsembleModel(
            outcome_model=self.outcome_model,
            bilstm_model=self.bilstm_model,
            player_form_model=self.player_form_model,
        )
        if os.path.exists(_path("ensemble_weights.pkl")):
            self.ensemble.load_weights(_path("ensemble_weights.pkl"))

        self._loaded = True

    def predict(
        self,
        upcoming_df: pd.DataFrame,
        finished_df: pd.DataFrame,
        db=None,
        competition: str | None = None,
    ) -> list[dict]:
        """
        Returns a list of prediction dicts — one per upcoming match.

        Args:
            upcoming_df:  DataFrame of upcoming matches (result=None)
            finished_df:  DataFrame of finished matches (for feature context)
            db:           Optional SQLAlchemy session — used for player features
        """
        if not self._loaded:
            self.load()

        # Inject current snapshot odds into upcoming rows so the mkt_open_* features
        # get real values at inference time (they'd otherwise be 0.0 for all upcoming).
        upcoming_df = self._inject_snapshot_odds(upcoming_df, competition, db)

        combined = pd.concat([finished_df, upcoming_df], ignore_index=True)

        # Load shots DataFrame from DB when xg_model is available so that
        # model-derived xG features match the training pipeline exactly.
        shots_df = None
        if self.xg_model is not None and db is not None:
            try:
                from app.models import Shot
                shot_rows = db.query(Shot).all()
                if shot_rows:
                    shots_df = pd.DataFrame([{
                        "x": s.x, "y": s.y, "result": s.result,
                        "shot_type": s.shot_type, "situation": s.situation,
                        "last_action": s.last_action,
                        "home_team": s.home_team, "away_team": s.away_team,
                        "player_team": s.player_team,
                        "season": s.season,
                    } for s in shot_rows])
            except Exception as _e:
                import logging as _l
                _l.getLogger("stoichima").warning("shots_df load failed: %s", _e)
                shots_df = None

        feature_df = build_features(
            combined,
            shots_df=shots_df,
            xg_model=self.xg_model,
            dist_model=self.dist_model,
            db=db,
        )

        if db is not None:
            feature_df = build_player_features(feature_df, db, competition=competition)

        upcoming_feat = feature_df[feature_df["status"].isin(["SCHEDULED", "TIMED"])]

        # Swap in competition-specific outcome model when available
        comp_outcome_model = (
            self._comp_models.get(competition)
            if competition and hasattr(self, "_comp_models") else None
        ) or self.outcome_model

        # Use per-competition ensemble weights when competition is supplied
        active_ensemble = (
            self.ensemble.for_competition(competition)
            if competition else self.ensemble
        )
        # Patch the active ensemble's outcome_model with the competition-specific one
        if comp_outcome_model is not self.outcome_model:
            active_ensemble = type(active_ensemble).__new__(type(active_ensemble))
            active_ensemble.__dict__.update(self.ensemble.__dict__)
            active_ensemble.outcome_model = comp_outcome_model

        # --- Outcome probabilities ---
        if active_ensemble.outcome_model is not None or active_ensemble.bilstm_model is not None:
            ens_details = active_ensemble.predict_with_confidence(upcoming_feat)
            ensemble_proba    = ens_details["ensemble"]     # (n, 3) [H, D, A]
            outcome_proba     = ens_details["outcome"]
            bilstm_proba      = ens_details["bilstm"]
            player_form_proba = ens_details["player_form"]
        else:
            uniform = np.full((len(upcoming_feat), 3), 1.0 / 3.0)
            ensemble_proba = outcome_proba = bilstm_proba = player_form_proba = uniform

        # Goals model unchanged — uses default ensemble

        # --- SHAP explanations ---
        shap_explanations: list[list[dict]] = []
        if self.outcome_model is not None:
            shap_explanations = self.outcome_model.explain(upcoming_feat)
        if not shap_explanations:
            shap_explanations = [[] for _ in range(len(upcoming_feat))]

        # --- Goals / markets ---
        if self.goals_model is not None:
            goals_proba = self.goals_model.predict_proba(upcoming_feat)  # (n, 2) [under, over]
        else:
            goals_proba = np.full((len(upcoming_feat), 2), 0.5)

        # Multi-line O/U probabilities
        ml_probas: dict[float, np.ndarray] = {}
        if self.multiline_model is not None:
            ml_probas = self.multiline_model.all_lines_proba(upcoming_feat)

        # Per-team historical match counts for data quality warnings (vectorised)
        team_counts: dict[str, int] = {}
        if len(finished_df) > 0:
            import collections
            counts = collections.Counter(
                list(finished_df["home_team"]) + list(finished_df["away_team"])
            )
            team_counts = dict(counts)

        # Prediction tuning knobs (market anchoring + draw-pick floor)
        try:
            from app.config import get_settings as _gs
            _s = _gs()
            _blend_w   = float(getattr(_s, "market_blend_weight", 0.0))
            _draw_floor = float(getattr(_s, "draw_pick_floor", 0.40))
        except Exception:
            _blend_w, _draw_floor = 0.0, 0.40

        # Teams that have an international Elo rating — when both sides are rated
        # we skip the low-data uniform shrink (the Elo-seeded DC already handles
        # the thin-data side via its prior, so hedging to uniform only re-mushes).
        _rated_teams: set[str] = set()
        if db is not None:
            try:
                from app.models import EloRating
                _rated_teams = {
                    t for (t,) in db.query(EloRating.team)
                    .filter(EloRating.competition.is_(None)).all()
                }
            except Exception:
                _rated_teams = set()

        results = []
        for i, (_, row) in enumerate(upcoming_feat.iterrows()):
            home = row["home_team"]
            away = row["away_team"]

            h_prob = round(float(ensemble_proba[i][0]), 4)
            d_prob = round(float(ensemble_proba[i][1]), 4)
            a_prob = round(float(ensemble_proba[i][2]), 4)
            # Anchor to the closing line where odds exist (no-op otherwise)
            h_prob, d_prob, a_prob = _blend_with_market(h_prob, d_prob, a_prob, row, _blend_w)
            h_prob, d_prob, a_prob = round(h_prob, 4), round(d_prob, 4), round(a_prob, 4)
            predicted_outcome = _pick_outcome(h_prob, d_prob, a_prob, _draw_floor)

            over25_prob = round(float(goals_proba[i][1]), 4)

            markets: dict = {}
            xg_range: dict = {}
            # Use international DC model for WC/EC/UNL/AFC/ASIA/CA/GOLD — club-trained
            # DC has parameters drowned out by ~50k club matches and underpredicts
            # international scoring rates.
            _intl_comps = {
                "WC", "EC", "UNL", "AFC", "ASIA", "CA", "GOLD",
                "FRIENDLY",
                "WCQ_EU", "WCQ_AF", "WCQ_AS", "WCQ_SA", "WCQ_CC", "WCQ_OC",
            }
            active_dist = (
                self.dist_model_intl
                if competition in _intl_comps and self.dist_model_intl is not None
                else self.dist_model
            )
            if active_dist is not None:
                try:
                    neutral = bool(row.get("is_neutral_venue", False))
                    markets = active_dist.all_markets(home, away, neutral_venue=neutral)
                    # Expected goals range from DC lambda values (Poisson 10th–90th percentile)
                    lam_h, lam_a = active_dist.get_lambdas(home, away, neutral_venue=neutral)
                    from scipy.stats import poisson as _poisson
                    xg_range = {
                        "home_xg": round(lam_h, 2),
                        "away_xg": round(lam_a, 2),
                        "home_low":  round(float(_poisson.ppf(0.10, lam_h)), 1),
                        "home_high": round(float(_poisson.ppf(0.90, lam_h)), 1),
                        "away_low":  round(float(_poisson.ppf(0.10, lam_a)), 1),
                        "away_high": round(float(_poisson.ppf(0.90, lam_a)), 1),
                        "total_xg":  round(lam_h + lam_a, 2),
                    }

                    # For international competitions, the XGB outcome model trained
                    # on club data has no signal for national teams — it returns
                    # ~uniform 51/24/25 priors. Blending too much of that pollutes
                    # the DC signal. Use 85% DC / 15% ensemble: the small ensemble
                    # contribution captures player-form data where it exists, but
                    # the team-strength signal comes overwhelmingly from DC.
                    if competition in _intl_comps:
                        dc_outcome = markets.get("1x2", {})
                        if dc_outcome:
                            dc_h = dc_outcome.get("H", h_prob)
                            dc_d = dc_outcome.get("D", d_prob)
                            dc_a = dc_outcome.get("A", a_prob)
                            h_prob = round(0.85 * dc_h + 0.15 * h_prob, 4)
                            d_prob = round(0.85 * dc_d + 0.15 * d_prob, 4)
                            a_prob = round(0.85 * dc_a + 0.15 * a_prob, 4)

                            # ── Uniform-prior shrinkage for noisy / low-data matches ──
                            # 1. FRIENDLY matches are inherently noisy (rotated squads,
                            #    low stakes). Pull probabilities toward 33/33/33 to
                            #    reduce overconfidence — gives proper credit when wrong.
                            # 2. Low-data fallback: ONLY when a team has few DC matches
                            #    AND no Elo rating. With an Elo prior the DC estimate is
                            #    already the team's rating-implied strength, so hedging to
                            #    uniform would just re-mush a correct favourite (this is
                            #    what made Spain come out 0.50 vs Cape Verde).
                            shrink = 0.0
                            if competition == "FRIENDLY":
                                shrink += 0.30
                            try:
                                counts = getattr(active_dist, "team_match_counts", {}) or {}
                                home_n = counts.get(home, 0)
                                away_n = counts.get(away, 0)
                                low_n  = min(home_n, away_n)
                                both_rated = home in _rated_teams and away in _rated_teams
                                if low_n < 5 and not both_rated:
                                    # Full 50% if one team has zero data, tapering to zero
                                    # at >= 5 matches. Skipped entirely once both teams have
                                    # a rating to anchor the low-data side.
                                    shrink += 0.50 * (1.0 - low_n / 5.0)
                                shrink = min(shrink, 0.85)   # cap so we never go fully uniform
                            except Exception:
                                pass
                            if shrink > 0.0:
                                uniform = 1.0 / 3.0
                                h_prob = (1 - shrink) * h_prob + shrink * uniform
                                d_prob = (1 - shrink) * d_prob + shrink * uniform
                                a_prob = (1 - shrink) * a_prob + shrink * uniform

                            # ── Rotation penalty: if confirmed lineup is available and
                            # the starting XI's combined xG-per-90 is materially below
                            # the team's recent squad average, the model is over-fit to
                            # the regular XI. Apply additional shrinkage in that case.
                            try:
                                rotation_shrink = _rotation_penalty_for_match(
                                    db, home, away, row.get("match_date"),
                                )
                                if rotation_shrink > 0.0:
                                    h_prob = (1 - rotation_shrink) * h_prob + rotation_shrink * (1/3)
                                    d_prob = (1 - rotation_shrink) * d_prob + rotation_shrink * (1/3)
                                    a_prob = (1 - rotation_shrink) * a_prob + rotation_shrink * (1/3)
                            except Exception:
                                pass

                            # Renormalise (blending + shrinkage can drift slightly)
                            total = h_prob + d_prob + a_prob
                            if total > 0:
                                h_prob = round(h_prob / total, 4)
                                d_prob = round(d_prob / total, 4)
                                a_prob = round(a_prob / total, 4)
                            # Optional market anchor (no-op when weight 0 / no odds)
                            h_prob, d_prob, a_prob = _blend_with_market(
                                h_prob, d_prob, a_prob, row, _blend_w)
                            h_prob, d_prob, a_prob = round(h_prob, 4), round(d_prob, 4), round(a_prob, 4)
                            predicted_outcome = _pick_outcome(h_prob, d_prob, a_prob, _draw_floor)
                except Exception:
                    markets = {}

            btts_prob = round(float(markets.get("btts", {}).get("yes", over25_prob * 0.7)), 4)

            # Replace binary-model O2.5 with DC-derived O2.5 when available — the
            # binary GoalsModel has the same club-data dilution issue as the outcome
            # model, returning ~constant 0.40 for any international fixture.
            dc_o25 = (markets.get("over_under") or {}).get("2.5", {}).get("over")
            if dc_o25 is not None:
                over25_prob = round(float(dc_o25), 4)

            # Confidence interval from component model disagreement
            component_probs = np.array([
                [outcome_proba[i][0], outcome_proba[i][1], outcome_proba[i][2]],
                [bilstm_proba[i][0],  bilstm_proba[i][1],  bilstm_proba[i][2]],
                [player_form_proba[i][0], player_form_proba[i][1], player_form_proba[i][2]],
            ])
            prob_std = component_probs.std(axis=0)  # (3,)
            # model_agreement: 1 = all models agree perfectly, 0 = max disagreement.
            # std of a uniform [0,1] outcome is ≤ 0.5; normalise so max disagreement → 0.
            model_agreement = round(float(np.clip(1.0 - prob_std.mean() * 2, 0.0, 1.0)), 3)

            # Conformal prediction intervals (split-conformal, 90% coverage target).
            # The conformal quantile is estimated from historical calibration residuals
            # stored on the outcome model. Falls back to ±1.65*std (Gaussian approx).
            q = getattr(self.outcome_model, "_conformal_q90", None)
            if q is not None:
                hw = float(q)
            else:
                hw_arr = 1.65 * prob_std  # Gaussian 90% half-widths per class

            def _ci(p: float, hw_val: float) -> list:
                return [round(max(0.0, p - hw_val), 4), round(min(1.0, p + hw_val), 4)]

            confidence = {
                "home_win_ci":   _ci(h_prob, hw_arr[0] if q is None else hw),
                "draw_ci":       _ci(d_prob, hw_arr[1] if q is None else hw),
                "away_win_ci":   _ci(a_prob, hw_arr[2] if q is None else hw),
                "model_agreement": model_agreement,
            }

            # Corners O/U market from rolling feature averages
            exp_corners = float(row.get("expected_corners", 9.0))
            corners_market = {
                "expected_total": round(exp_corners, 1),
                "over_8_5":  round(float(1.0 - np.exp(-max(0, exp_corners - 8.5))), 3),
                "over_9_5":  round(float(1.0 - np.exp(-max(0, exp_corners - 9.5))), 3),
                "over_10_5": round(float(1.0 - np.exp(-max(0, exp_corners - 10.5))), 3),
                "home_avg":  round(float(row.get("home_corners_avg", 5.0)), 1),
                "away_avg":  round(float(row.get("away_corners_avg", 4.0)), 1),
            }

            # Data quality warning
            home_count = team_counts.get(home, 0)
            away_count = team_counts.get(away, 0)
            quality_warnings = []
            if home_count < 10:
                quality_warnings.append(f"{home}: only {home_count} historical matches")
            if away_count < 10:
                quality_warnings.append(f"{away}: only {away_count} historical matches")

            results.append({
                "home_team":       home,
                "away_team":       away,
                "match_date":      str(row["match_date"]),
                "shap_features":   shap_explanations[i],
                "signals": {
                    "home_steam":         bool(float(row.get("home_steam", 0)) > 0.5),
                    "away_steam":         bool(float(row.get("away_steam", 0)) > 0.5),
                    "draw_steam":         bool(float(row.get("draw_steam", 0)) > 0.5),
                    "max_steam_pct":      round(float(row.get("max_steam", 0)) * 100, 1),
                    "match_importance":   round(float(row.get("match_importance", 0)), 3),
                    "home_newly_promoted":bool(float(row.get("home_newly_promoted", 0)) > 0.5),
                    "away_newly_promoted":bool(float(row.get("away_newly_promoted", 0)) > 0.5),
                    "home_relegation_danger": round(float(row.get("home_relegation_danger", 0)), 3),
                    "away_relegation_danger": round(float(row.get("away_relegation_danger", 0)), 3),
                    "home_title_pressure":    round(float(row.get("home_title_pressure", 0)), 3),
                    "away_title_pressure":    round(float(row.get("away_title_pressure", 0)), 3),
                },
                "outcome": {
                    "predicted":     predicted_outcome,
                    "home_win_prob": h_prob,
                    "draw_prob":     d_prob,
                    "away_win_prob": a_prob,
                },
                "confidence":       confidence,
                "xg_range":         xg_range,
                "corners":          corners_market,
                "data_quality": {
                    "home_matches": home_count,
                    "away_matches": away_count,
                    "warnings":     quality_warnings,
                    "low_data":     len(quality_warnings) > 0,
                },
                "component_probas": {
                    "outcome_model":     {
                        "H": round(float(outcome_proba[i][0]), 4),
                        "D": round(float(outcome_proba[i][1]), 4),
                        "A": round(float(outcome_proba[i][2]), 4),
                    },
                    "bilstm": {
                        "H": round(float(bilstm_proba[i][0]), 4),
                        "D": round(float(bilstm_proba[i][1]), 4),
                        "A": round(float(bilstm_proba[i][2]), 4),
                    },
                    "player_form": {
                        "H": round(float(player_form_proba[i][0]), 4),
                        "D": round(float(player_form_proba[i][1]), 4),
                        "A": round(float(player_form_proba[i][2]), 4),
                    },
                },
                "markets": {
                    "over_under":    markets.get("over_under", {}),
                    "btts":          markets.get("btts", {"yes": btts_prob, "no": round(1 - btts_prob, 4)}),
                    "dnb":           markets.get("dnb", {}),
                    "wbtts":         markets.get("wbtts", {}),
                    "double_chance": markets.get("double_chance", {}),
                    "asian_handicap": markets.get("asian_handicap", {}),
                    "correct_score": markets.get("correct_score", []),
                    "corners":       corners_market,
                    "ml_over_under": {
                        str(line): {
                            "over":  round(float(ml_probas[line][i][1]), 4),
                            "under": round(float(ml_probas[line][i][0]), 4),
                        }
                        for line in ml_probas
                        if i < len(ml_probas[line])
                    },
                },
                "_meta": {
                    "predicted_over_2_5": bool(goals_proba[i][1] >= 0.5),
                    "over_2_5_prob":      over25_prob,
                    "predicted_btts":     bool(btts_prob >= 0.5),
                    "btts_prob":          btts_prob,
                    "predicted_outcome":  predicted_outcome,
                    "home_win_prob":      h_prob,
                    "draw_prob":          d_prob,
                    "away_win_prob":      a_prob,
                },
            })

        return results

    def _inject_snapshot_odds(
        self,
        upcoming_df: pd.DataFrame,
        competition: str | None,
        db,
    ) -> pd.DataFrame:
        """
        Fill opening_home/draw/away_odds columns from the OddsSnapshot table for
        upcoming matches that don't already have odds set. This ensures the
        mkt_open_* features get real market probabilities at inference time.
        """
        if db is None or competition is None:
            return upcoming_df
        try:
            from app.models import OddsSnapshot
            from data_collection.odds_client import _norm
            rows = db.query(OddsSnapshot).filter(
                OddsSnapshot.competition == competition
            ).all()
            snap_map = {(_norm(r.home_team), _norm(r.away_team)): r for r in rows}
            if not snap_map:
                return upcoming_df

            df = upcoming_df.copy()
            for idx, row in df.iterrows():
                if row.get("opening_home_odds"):
                    continue  # already has odds, don't overwrite
                key = (_norm(str(row.get("home_team", ""))),
                       _norm(str(row.get("away_team", ""))))
                snap = snap_map.get(key)
                if snap:
                    df.at[idx, "opening_home_odds"] = snap.home_odds
                    df.at[idx, "opening_draw_odds"] = snap.draw_odds
                    df.at[idx, "opening_away_odds"] = snap.away_odds
            return df
        except Exception:
            return upcoming_df


# Module-level singleton — loaded once by app lifespan
_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
        _predictor.load()
    return _predictor
