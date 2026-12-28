"""
Bridge API-Football player names to Understat (PlayerMatchStats) names.

API-Football squad names look like "L. Messi", "A. Mac Allister", "E. Martínez"
(first initial + surname, accents, multi-word surnames). Understat uses full
names: "Lionel Messi", "Alexis Mac Allister", "Lautaro Martínez". An exact join
hits ~8% of players, which is why player-pooling couldn't expand past the
nations whose curated names already matched.

This matches on **accent-stripped surname + first initial**, disambiguating
collisions (several "J. López") by preferring the candidate with the most
PlayerMatchStats appearances — i.e. the real top-league international, not a
lower-division namesake. Good enough for a strength prior, which averages club
Elo over the XI so a stray mismatch barely moves the pooled rating.
"""
from __future__ import annotations
import unicodedata


def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", s or "")
        if not unicodedata.combining(c)
    )


def _tokens(name: str) -> list[str]:
    norm = strip_accents(name).lower().replace(".", " ").replace("-", " ")
    return [t for t in norm.split() if t]


def _split(name: str) -> tuple[str, str] | None:
    """Return (first_initial, surname_norm). Surname is everything after token 0."""
    toks = _tokens(name)
    if not toks:
        return None
    initial = toks[0][0]
    surname = " ".join(toks[1:]) if len(toks) > 1 else toks[0]
    return initial, surname


class NameBridge:
    """Index of Understat names for resolving API-Football short names."""

    def __init__(self, pms_rows: list[tuple[str, str | None, int]]):
        # pms_rows: (understat_name, latest_club, appearances)
        self.by_surname: dict[str, list[tuple[str, str, str | None, int]]] = {}
        self.exact: dict[str, str | None] = {}
        for name, club, n in pms_rows:
            self.exact[name] = club
            sp = _split(name)
            if not sp:
                continue
            initial, surname = sp
            self.by_surname.setdefault(surname, []).append((name, initial, club, n))

    def resolve_club(self, api_name: str) -> str | None:
        """Club for an API-Football name, via exact hit then surname+initial match."""
        if api_name in self.exact and self.exact[api_name]:
            return self.exact[api_name]
        sp = _split(api_name)
        if not sp:
            return None
        initial, surname = sp
        cands = self.by_surname.get(surname)
        if not cands:
            return None
        same_initial = [c for c in cands if c[1] == initial]
        pool = [c for c in (same_initial or cands) if c[2]]  # need a club
        if not pool:
            return None
        # Prefer the most-seen player (the real international, not a namesake)
        return max(pool, key=lambda c: c[3])[2]
