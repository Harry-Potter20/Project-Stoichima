"""
One-off: clear the fake CLV on bets settled before the closing-line fix.

Before the fix, settlement copied the odds snapshot into closing_*_odds
unconditionally. The snapshot was the same stale row the bet had been priced
from, so every bet "closed" at its own entry price and clv_pct was exactly 0.
Those closing prices are not closing prices, so they are cleared (NULL = not
measured). Rows with a real capture (closing_captured_at set) are left alone.
A timestamped copy of the DB is written to backups/ first.

    cd backend && python3 backfill_clv_reset.py          # dry run
    cd backend && python3 backfill_clv_reset.py --apply
"""
import shutil, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path

DB = Path(__file__).with_name("football.db")


def main(apply: bool) -> None:
    con = sqlite3.connect(DB)
    cols = {r[1] for r in con.execute("pragma table_info(bet_log)")}
    q = ("select count(*) from bet_log where closing_home_odds is not null"
         + (" and closing_captured_at is null" if "closing_captured_at" in cols else ""))
    n = con.execute(q).fetchone()[0]
    print(f"{n} bet rows carry a closing price that was never captured before kickoff")
    if not apply:
        print("dry run — pass --apply to clear them"); return
    con.close()
    bk = DB.parent / "backups" / f"football_before_clv_reset_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.db"
    bk.parent.mkdir(exist_ok=True)
    src = sqlite3.connect(DB); dst = sqlite3.connect(bk); src.backup(dst); dst.close(); src.close()
    print(f"backup: {bk}")
    con = sqlite3.connect(DB)
    if "closing_captured_at" not in cols:
        con.execute("alter table bet_log add column closing_captured_at DATETIME")
    cur = con.execute("update bet_log set closing_home_odds=null, closing_draw_odds=null, closing_away_odds=null, "
                      "clv_pct=null where closing_home_odds is not null and closing_captured_at is null")
    con.commit(); print(f"cleared {cur.rowcount} rows")


if __name__ == "__main__":
    main("--apply" in sys.argv)
