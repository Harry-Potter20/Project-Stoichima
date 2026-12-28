from utils.betting import clv_pct


def test_clv_zero_when_entry_equals_fair_close():
    # fair closing prob of H = 0.5 (no vig) -> entry 2.0 is exactly fair
    assert clv_pct(2.0, "H", 2.0, 4.0, 4.0) == 0.0


def test_clv_positive_when_price_shortens():
    # took 2.20, closed 2.00 in a no-vig market -> +10%
    assert clv_pct(2.2, "H", 2.0, 4.0, 4.0) == 10.0


def test_clv_removes_vig():
    # 5% overround: fair prob = (1/1.9)/(1/1.9+2/3.8) = 0.5 -> entry 2.0 is +0.0, not -5%
    assert clv_pct(2.0, "H", 1.9, 3.8, 3.8) == 0.0


def test_clv_none_on_incomplete_market():
    assert clv_pct(2.0, "D", 2.0, None, 4.0) is None
    assert clv_pct(2.0, "X", 2.0, 4.0, 4.0) is None


def test_odds_age_hours():
    from datetime import datetime
    from data_collection.odds_client import odds_age_hours
    now = datetime(2026, 6, 13, 19, 0)
    assert odds_age_hours("2026-06-13T13:00:00", now) == 6.0
    assert odds_age_hours(datetime(2026, 5, 29, 13, 2), now) > 300   # the stale WC snapshot
    assert odds_age_hours(None, now) is None
    assert odds_age_hours("not a date", now) is None
