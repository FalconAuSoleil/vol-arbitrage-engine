"""Black-Scholes pricing + implied-vol inversion.

The straddle is priced as call + put on the same strike/expiry. ATM IV is
recovered by inverting BS on the mid price of each leg and taking the average,
or — equivalently and more numerically stable — by inverting on the straddle.
"""
from __future__ import annotations

import math

from scipy.stats import norm
from scipy.optimize import brentq

SQRT_2PI = math.sqrt(2 * math.pi)


def _d1(S: float, K: float, r: float, sigma: float, T: float) -> float:
    return (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))


def bs_price(S: float, K: float, r: float, sigma: float, T: float, kind: str) -> float:
    """Black-Scholes-Merton price (no dividends). kind in {'call', 'put'}."""
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
        return intrinsic
    d1 = _d1(S, K, r, sigma, T)
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "call":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_vega(S: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = _d1(S, K, r, sigma, T)
    return S * math.sqrt(T) * math.exp(-0.5 * d1 * d1) / SQRT_2PI


def bs_delta(S: float, K: float, r: float, sigma: float, T: float, kind: str) -> float:
    if T <= 0 or sigma <= 0:
        if kind == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1 = _d1(S, K, r, sigma, T)
    return norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0


def bs_gamma(S: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = _d1(S, K, r, sigma, T)
    return math.exp(-0.5 * d1 * d1) / (S * sigma * math.sqrt(T) * SQRT_2PI)


def implied_vol(
    price: float,
    S: float,
    K: float,
    r: float,
    T: float,
    kind: str,
    lo: float = 1e-4,
    hi: float = 5.0,
) -> float | None:
    """Invert BS for sigma. Returns None if no root in [lo, hi]."""
    if price <= 0 or T <= 0:
        return None
    intrinsic = max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    if price < intrinsic - 1e-6:
        return None

    def objective(sigma: float) -> float:
        return bs_price(S, K, r, sigma, T, kind) - price

    try:
        return brentq(objective, lo, hi, maxiter=100, xtol=1e-6)
    except ValueError:
        return None


def atm_straddle_iv(
    call_mid: float,
    put_mid: float,
    S: float,
    K: float,
    r: float,
    T: float,
) -> float | None:
    """Average of call-IV and put-IV. Robust when one leg is illiquid."""
    iv_c = implied_vol(call_mid, S, K, r, T, "call")
    iv_p = implied_vol(put_mid, S, K, r, T, "put")
    if iv_c is None and iv_p is None:
        return None
    if iv_c is None:
        return iv_p
    if iv_p is None:
        return iv_c
    return 0.5 * (iv_c + iv_p)
