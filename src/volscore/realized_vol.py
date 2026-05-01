"""Realised-vol estimators."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL = 252


def close_to_close(prices: pd.Series, window: int = 20) -> pd.Series:
    """Annualised close-to-close realised vol over a rolling window."""
    log_ret = np.log(prices / prices.shift(1))
    return log_ret.rolling(window).std() * np.sqrt(ANNUAL)


def yang_zhang(ohlc: pd.DataFrame, window: int = 20) -> pd.Series:
    """Yang-Zhang RV — overnight + open-to-close + Rogers-Satchell drift term.

    More efficient than close-to-close when the underlying gaps overnight.
    `ohlc` must have columns Open, High, Low, Close.
    """
    o, h, l, c = ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"]
    prev_c = c.shift(1)

    overnight = np.log(o / prev_c)
    open_close = np.log(c / o)
    rs = (
        np.log(h / c) * np.log(h / o)
        + np.log(l / c) * np.log(l / o)
    )

    sigma_o = overnight.rolling(window).var()
    sigma_c = open_close.rolling(window).var()
    sigma_rs = rs.rolling(window).mean()

    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    var = sigma_o + k * sigma_c + (1 - k) * sigma_rs
    return np.sqrt(var * ANNUAL)


def realized_vol(ohlc: pd.DataFrame, window: int, estimator: str) -> pd.Series:
    if estimator == "close_to_close":
        return close_to_close(ohlc["Close"], window)
    if estimator == "yang_zhang":
        return yang_zhang(ohlc, window)
    raise ValueError(f"Unknown estimator: {estimator}")
