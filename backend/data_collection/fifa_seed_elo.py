"""
FIFA / World-Football-Elo seed ratings for the WC 2026 field.

Why: our computed international Elo (elo_client.compute_international_elo) is
built only from sparse WC/EC match history starting everyone at 1500, so ~18
teams have no rating at all and the rest are unreliable (Uruguay 1502, Brazil
1535 vs Spain 1729 — not credible). With no strength backbone, the Dixon-Coles
prior treats unknown teams as average, which deflates favourites: Spain came out
at 0.50 vs Cape Verde.

These are approximate World-Football-Elo-style ratings (relative spread is what
matters for the DC prior, which z-scores across the field). They give every WC
team a sensible strength estimate so favourites-vs-minnows sharpen. Refine later
from a live source (eloratings.net / FIFA ranking) or player-club pooling.

Run from backend/:
    python -m data_collection.fifa_seed_elo
"""
from datetime import datetime

from app.database import SessionLocal
from app.models import EloRating

# Team name keys MUST match the strings stored in matches/elo_ratings.
WC2026_ELO: dict[str, float] = {
    # Top tier
    "Argentina": 2105, "France": 2055, "Spain": 2050, "Brazil": 1995, "England": 1980,
    # Strong
    "Portugal": 1965, "Netherlands": 1950, "Belgium": 1905, "Germany": 1900,
    "Uruguay": 1880, "Colombia": 1870, "Croatia": 1850, "Morocco": 1840,
    # Upper-mid
    "Japan": 1830, "Switzerland": 1820, "Senegal": 1810, "United States": 1800,
    "Mexico": 1790, "Ecuador": 1790, "Turkey": 1790, "Norway": 1785,
    "Austria": 1780, "South Korea": 1780, "Iran": 1770,
    # Mid
    "Egypt": 1760, "Algeria": 1750, "Ivory Coast": 1750, "Czechia": 1740,
    "Sweden": 1735, "Canada": 1730, "Scotland": 1730, "Australia": 1720,
    "Paraguay": 1720, "Tunisia": 1700, "Ghana": 1700, "Bosnia-Herzegovina": 1700,
    # Lower
    "Saudi Arabia": 1690, "Qatar": 1680, "South Africa": 1680, "Congo DR": 1665,
    "Panama": 1660, "Uzbekistan": 1660, "Iraq": 1650, "Jordan": 1630,
    # Minnows
    "Cape Verde Islands": 1580, "Curaçao": 1550, "Haiti": 1520, "New Zealand": 1500,
}


def run(overwrite: bool = True) -> int:
    """Upsert seed ratings into elo_ratings (competition IS NULL). Returns count."""
    now = datetime.utcnow()
    written = 0
    with SessionLocal() as db:
        for team, elo in WC2026_ELO.items():
            row = (
                db.query(EloRating)
                .filter(EloRating.team == team, EloRating.competition.is_(None))
                .first()
            )
            if row:
                if not overwrite:
                    continue
                row.elo = float(elo)
                row.as_of_date = now
                row.source = "fifa_seed"
            else:
                db.add(EloRating(team=team, competition=None, elo=float(elo),
                                 as_of_date=now, source="fifa_seed"))
            written += 1
        db.commit()
    print(f"Seeded {written} WC team ratings (overwrite={overwrite}).")
    return written


if __name__ == "__main__":
    run()
