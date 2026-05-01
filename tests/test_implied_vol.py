import math

from src.volscore.implied_vol import (
    atm_straddle_iv, bs_delta, bs_gamma, bs_price, implied_vol,
)


def test_iv_roundtrip_call():
    S, K, r, T, sigma = 100, 100, 0.05, 0.25, 0.30
    price = bs_price(S, K, r, sigma, T, "call")
    iv = implied_vol(price, S, K, r, T, "call")
    assert iv is not None
    assert abs(iv - sigma) < 1e-4


def test_iv_roundtrip_put():
    S, K, r, T, sigma = 100, 100, 0.05, 0.25, 0.30
    price = bs_price(S, K, r, sigma, T, "put")
    iv = implied_vol(price, S, K, r, T, "put")
    assert iv is not None
    assert abs(iv - sigma) < 1e-4


def test_atm_call_delta_is_about_half():
    d = bs_delta(100, 100, 0.05, 0.30, 0.25, "call")
    assert 0.5 < d < 0.65


def test_atm_gamma_positive():
    g = bs_gamma(100, 100, 0.05, 0.30, 0.25)
    assert g > 0


def test_straddle_iv_averages():
    S, K, r, T, sigma = 100, 100, 0.04, 0.1, 0.25
    c = bs_price(S, K, r, sigma, T, "call")
    p = bs_price(S, K, r, sigma, T, "put")
    iv = atm_straddle_iv(c, p, S, K, r, T)
    assert iv is not None
    assert math.isclose(iv, sigma, abs_tol=1e-4)
