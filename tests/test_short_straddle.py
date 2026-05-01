from datetime import date, timedelta

from src.strategy.short_straddle import ShortStraddle
from src.volscore.implied_vol import bs_price


def _make_pos(spot=100.0, sigma=0.3, dte=30):
    K = round(spot)
    T = dte / 365.0
    c = bs_price(spot, K, 0.04, sigma, T, "call")
    p = bs_price(spot, K, 0.04, sigma, T, "put")
    today = date(2025, 1, 1)
    return ShortStraddle.open(
        ticker="TEST", expiry=today + timedelta(days=dte), strike=K,
        contracts=1, spot=spot, call_mid=c, put_mid=p, iv=sigma,
        risk_free_rate=0.04, entry_date=today,
    )


def test_pnl_zero_at_entry():
    pos = _make_pos()
    pnl = pos.total_pnl(spot=100.0, sigma=0.3, today=pos.entry_date)
    assert abs(pnl) < 1e-6


def test_short_straddle_profits_when_iv_collapses():
    pos = _make_pos(sigma=0.40)
    # Same spot, lower vol next day → option values fall → short profits
    next_day = pos.entry_date + timedelta(days=1)
    pnl = pos.total_pnl(spot=100.0, sigma=0.20, today=next_day)
    assert pnl > 0


def test_hedge_offsets_delta():
    pos = _make_pos()
    # Spot moves up — short straddle gains negative delta
    pos.rebalance_hedge(spot=110.0, sigma=0.30, today=pos.entry_date,
                        delta_band=0.0, underlying_bps=0.0)
    # After rebalance, option-delta + hedge_shares should be ~0
    opt_delta = pos.position_delta(110.0, 0.30, pos.entry_date)
    assert abs(opt_delta + pos.hedge_shares) < 1e-6
