"""
Player-club-pooled international ratings.

A national team's strength is, to first order, the strength of the clubs its
players play for. "0 national caps" is not "0 information" — Cape Verde's XI
play at known clubs with known Elo. This derives a national rating by pooling
the club Elo of each squad player's current club:

    squad (NationalTeamSquad)  ->  each player's latest club (PlayerMatchStats)
    ->  club Elo (elo_ratings, clubelo source)  ->  mean of the best XI

Pooled values are then mapped onto the FIFA-seed scale (mean/std alignment) so
pooled nations and seed-only nations (minnows whose players we don't track) sit
on ONE consistent scale — the Dixon-Coles prior z-scores across the field, so a
scale mismatch would corrupt it. Nations with too few resolvable players keep
their FIFA seed.

Run from backend/ (after fifa_seed_elo so seeds exist as the fallback/anchor):
    python -m data_collection.player_pool_elo
"""
from __future__ import annotations
import logging
from datetime import datetime

import numpy as np

from app.database import SessionLocal
from app.models import NationalTeamSquad, PlayerMatchStats, EloRating
from data_collection.fifa_seed_elo import WC2026_ELO

log = logging.getLogger(__name__)

MIN_RESOLVED = 6     # need at least this many players with a club Elo to pool
BEST_XI      = 11    # pool the best N club Elos (a nation's strength ≈ its best XI)


def _norm(name: str) -> str:
    return (name or "").lower().replace(".", "").replace("-", " ").replace("'", "").strip()


def _club_elo_lookup(db) -> dict[str, float]:
    """Normalised club-name -> Elo from clubelo-sourced rows."""
    rows = db.query(EloRating).filter(EloRating.competition.isnot(None)).all()
    lut: dict[str, float] = {}
    for r in rows:
        if r.elo is not None:
            lut[_norm(r.team)] = float(r.elo)
    return lut


def _match_club_elo(club: str, lut: dict[str, float]) -> float | None:
    if not club:
        return None
    n = _norm(club)
    if n in lut:
        return lut[n]
    for k, v in lut.items():          # substring fallback (Man City <-> Manchester City)
        if n and (n in k or k in n):
            return v
    return None


def _name_bridge(db):
    """Build a NameBridge over PlayerMatchStats (latest club + appearance counts)."""
    from data_processing.player_name_bridge import NameBridge
    rows = (
        db.query(PlayerMatchStats.player_name, PlayerMatchStats.team,
                 PlayerMatchStats.match_date)
        .order_by(PlayerMatchStats.match_date.desc())
        .all()
    )
    latest: dict[str, str] = {}
    counts: dict[str, int] = {}
    for name, team, _ in rows:
        counts[name] = counts.get(name, 0) + 1
        if name not in latest and team:
            latest[name] = team
    return NameBridge([(n, latest.get(n), counts[n]) for n in counts])


def compute_pooled() -> dict[str, float]:
    """Return {nation: pooled_rating_raw} (raw pooled club-Elo mean of best XI)."""
    with SessionLocal() as db:
        squads: dict[str, list[str]] = {}
        for row in db.query(NationalTeamSquad).all():
            squads.setdefault(row.nation, []).append(row.player_name)
        club_elo = _club_elo_lookup(db)
        bridge = _name_bridge(db)

    pooled: dict[str, float] = {}
    for nation, players in squads.items():
        elos = []
        for p in players:
            club = bridge.resolve_club(p)   # exact, then surname+initial match
            e = _match_club_elo(club, club_elo) if club else None
            if e is not None:
                elos.append(e)
        if len(elos) >= MIN_RESOLVED:
            top = sorted(elos, reverse=True)[:BEST_XI]
            pooled[nation] = float(np.mean(top))
    return pooled


def _align(pooled: dict[str, float], seed: dict[str, float]) -> dict[str, float]:
    """Linear map of pooled raw values onto the seed scale via mean/std match."""
    common = [n for n in pooled if n in seed]
    if len(common) < 3:
        return dict(pooled)  # not enough overlap to align; return raw
    pr = np.array([pooled[n] for n in common])
    sr = np.array([seed[n] for n in common])
    mp, sp = pr.mean(), pr.std() or 1.0
    ms, ss = sr.mean(), sr.std() or 1.0
    return {n: float((v - mp) / sp * ss + ms) for n, v in pooled.items()}


def run() -> int:
    pooled_raw = compute_pooled()
    pooled = _align(pooled_raw, WC2026_ELO)
    print(f"Pooled {len(pooled)} nations from club strength "
          f"(>= {MIN_RESOLVED} resolved players each).\n")

    print(f"{'nation':<18}{'seed':>8}{'pooled':>9}")
    now = datetime.utcnow()
    written = 0
    with SessionLocal() as db:
        for nation in sorted(pooled, key=lambda n: -pooled[n]):
            seed = WC2026_ELO.get(nation)
            print(f"{nation:<18}{(f'{seed:.0f}' if seed else '—'):>8}{pooled[nation]:>9.0f}")
            row = (db.query(EloRating)
                   .filter(EloRating.team == nation, EloRating.competition.is_(None))
                   .first())
            if row:
                row.elo = round(pooled[nation], 1)
                row.as_of_date = now
                row.source = "player_pool"
            else:
                db.add(EloRating(team=nation, competition=None,
                                 elo=round(pooled[nation], 1), as_of_date=now,
                                 source="player_pool"))
            written += 1
        db.commit()
    print(f"\nUpserted {written} player-pooled ratings "
          f"(remaining WC teams keep their FIFA seed).")
    return written


if __name__ == "__main__":
    run()
