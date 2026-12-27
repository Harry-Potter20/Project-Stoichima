"""
GET /api/v1/bets/feasibility

"Feasibility bet" — a banker accumulator. Scans the nearest upcoming fixtures
across competitions, takes the single most-probable selection per match, ranks
them, and combines the top N into one bet. The headline number is the combined
probability ("feasibility"): how likely it is that ALL legs land.

One leg per match, so legs are cross-match independent and the joint probability
is the product of the leg probabilities (no correlation to model — that only
matters for multiple legs on the SAME match, which we don't do here).

Params:
  n            target number of legs (2-30, default 15)
  mode         'dc'   double-chance bankers (default; meaningful, ~0.6-0.9)
               '1x2'  match-result favourites only
               'safe' single safest selection incl. O/U and BTTS
  min_prob     drop selections below this probability (default 0.55)
  max_prob     drop near-locks above this so legs stay meaningful (default 0.95)
  horizon_days optional: only consider fixtures within this many days
  competition  optional: restrict to one competition
"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from datetime import datetime, timedelta

from app.database import get_db
from app.models import Match
from prediction.predictor import get_predictor
from api.routes.predictions import _matches_to_df
import prediction.cache as pred_cache

router = APIRouter()

PREDICT_CAP = 90   # bound the predictor cost — only score the nearest fixtures

_DC_LABELS  = {"1X": "Home or Draw (1X)", "X2": "Draw or Away (X2)", "12": "Home or Away (12)"}
_1X2_LABELS = {"H": "Home win", "D": "Draw", "A": "Away win"}


def _dc_1x2(m: dict) -> dict | None:
    """
    Reconstruct a clean 1X2 from the Dixon-Coles double_chance market.
    We deliberately do NOT use the ensemble `outcome` block — on out-of-sample
    fixtures it is miscalibrated to the point of absurdity (draw probs > 0.9),
    while the DC score matrix behind double_chance stays sane.
        P(D) = 1 - 12,  P(H) = 1X - D,  P(A) = X2 - D
    """
    dc = m.get("double_chance") or {}
    if not all(k in dc for k in ("1X", "X2", "12")):
        return None
    d = max(0.0, 1.0 - dc["12"])
    h = max(0.0, dc["1X"] - d)
    a = max(0.0, dc["X2"] - d)
    s = h + d + a
    if s <= 0:
        return None
    return {"H": h / s, "D": d / s, "A": a / s}


def _best_selection(p: dict, mode: str, max_prob: float) -> dict | None:
    """Highest-probability selection for one match under the chosen mode."""
    m = p.get("markets", {}) or {}
    cands: list[tuple[str, str, float]] = []   # (label, market, prob)

    trio = _dc_1x2(m)
    if mode in ("1x2", "safe") and trio:
        fav = max(trio, key=trio.get)
        cands.append((_1X2_LABELS[fav], "1x2", trio[fav]))
    if mode in ("dc", "safe"):
        dc = m.get("double_chance") or {}
        for k, lab in _DC_LABELS.items():
            if dc.get(k):
                cands.append((lab, "double_chance", dc[k]))
    if mode == "safe":
        # Only the meaningful goal lines — 3.5/4.5 Under are near-locks on every
        # match and would flood the accumulator with identical trivial legs.
        for line, d in (m.get("over_under") or {}).items():
            if line not in ("1.5", "2.5"):
                continue
            if d.get("over"):
                cands.append((f"Over {line}", "over_under", d["over"]))
            if d.get("under"):
                cands.append((f"Under {line}", "over_under", d["under"]))
        btts = m.get("btts") or {}
        if btts.get("yes"):
            cands.append(("BTTS Yes", "btts", btts["yes"]))
        if btts.get("no"):
            cands.append(("BTTS No", "btts", btts["no"]))

    # Exclude near-locks so the accumulator stays meaningful (not 15x Under 4.5)
    cands = [c for c in cands if c[2] <= max_prob]
    if not cands:
        return None
    label, market, prob = max(cands, key=lambda c: c[2])
    return {"label": label, "market": market, "prob": float(prob)}


def _predictions_for(comp: str, db) -> list[dict]:
    """
    Predictions (with full markets) for a competition, reusing the same cache the
    /predictions route fills so we compute each competition at most once. On a
    cache miss we compute and populate that shared key — so the first call is
    slow (pre-season, when the whole season is 'upcoming', this is the known
    build_features cost) but every subsequent read is instant.
    """
    key = f"predictions:{comp}"
    cached = pred_cache.get(key)
    if cached and cached.get("predictions"):
        return cached["predictions"]

    upcoming = (
        db.query(Match)
        .filter(Match.competition == comp, Match.status.in_(["TIMED", "SCHEDULED"]))
        .order_by(Match.match_date).all()
    )
    if not upcoming:
        return []
    finished = (
        db.query(Match)
        .filter(Match.competition == comp, Match.status == "FINISHED")
        .order_by(Match.match_date).all()
    )
    try:
        preds = get_predictor().predict(
            _matches_to_df(upcoming, include_result=False),
            _matches_to_df(finished, include_result=True),
            db=db, competition=comp,
        )
    except Exception:
        return []
    for p in preds:
        p.pop("_meta", None)
    pred_cache.set(key, {"competition": comp, "predictions": preds})
    return preds


def compute_feasibility(db, n=15, mode="dc", min_prob=0.55, max_prob=0.95,
                        horizon_days=None, competition=None) -> dict:
    """Core builder — shared by the HTTP route and the Telegram command."""
    cache_key = f"feasibility:{n}:{mode}:{min_prob}:{max_prob}:{horizon_days}:{competition}"
    cached = pred_cache.get(cache_key)
    if cached:
        return cached

    now = datetime.utcnow()
    q = db.query(Match).filter(
        Match.status.in_(["TIMED", "SCHEDULED"]),
        Match.match_date >= now,
    )
    if competition:
        q = q.filter(Match.competition == competition)
    if horizon_days:
        q = q.filter(Match.match_date <= now + timedelta(days=horizon_days))
    upcoming = q.order_by(Match.match_date).limit(PREDICT_CAP).all()

    if not upcoming:
        return {"legs": [], "feasibility": None, "note": "No upcoming fixtures found."}

    by_comp: dict[str, list] = {}
    for m in upcoming:
        by_comp.setdefault(m.competition, []).append(m)

    candidates: list[dict] = []
    for comp, matches in by_comp.items():
        preds = _predictions_for(comp, db)
        if not preds:
            continue
        for p in preds:
            sel = _best_selection(p, mode, max_prob)
            if not sel or sel["prob"] < min_prob:
                continue
            candidates.append({
                "competition": comp,
                "match": f"{p['home_team']} v {p['away_team']}",
                "match_date": (p.get("match_date") or "")[:16].replace("T", " "),
                "selection": sel["label"],
                "market": sel["market"],
                "prob_pct": round(sel["prob"] * 100, 1),
                "fair_odds": round(1.0 / sel["prob"], 2),
                "_prob": sel["prob"],
            })

    candidates.sort(key=lambda c: -c["_prob"])
    legs = candidates[:n]
    if not legs:
        return {"legs": [], "feasibility": None,
                "note": f"No selections cleared {min_prob:.0%}–{max_prob:.0%} probability."}

    combined = 1.0
    for leg in legs:
        combined *= leg["_prob"]
    for leg in legs:
        leg.pop("_prob", None)

    combined_odds = round(1.0 / combined, 2) if combined > 0 else None
    result = {
        "legs": legs,
        "n": len(legs),
        "feasibility": {
            "combined_prob_pct": round(combined * 100, 4),
            "combined_fair_odds": combined_odds,
            "avg_leg_prob_pct": round(sum(l["prob_pct"] for l in legs) / len(legs), 1),
            "band": ("strong" if combined > 0.20 else
                     "moderate" if combined > 0.05 else "longshot"),
        },
        "mode": mode,
    }
    pred_cache.set(cache_key, result)
    return result


@router.get("/bets/feasibility")
def feasibility_bet(
    n: int = Query(15, ge=2, le=30),
    mode: str = Query("dc", pattern="^(dc|1x2|safe)$"),
    min_prob: float = Query(0.55, ge=0.0, le=1.0),
    max_prob: float = Query(0.95, ge=0.0, le=1.0),
    horizon_days: int | None = Query(None, ge=1, le=365),
    competition: str | None = None,
    db: Session = Depends(get_db),
):
    return compute_feasibility(db, n=n, mode=mode, min_prob=min_prob, max_prob=max_prob,
                               horizon_days=horizon_days, competition=competition)
