import numpy as np
import pandas as pd

from src.volscore.realized_vol import close_to_close, yang_zhang


def test_close_to_close_constant_returns_zero_vol():
    prices = pd.Series([100.0] * 30)
    rv = close_to_close(prices, window=20)
    assert rv.dropna().iloc[-1] == 0


def test_close_to_close_known_value():
    # ~1% daily log-vol → ~16% annualised
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, 5000)
    prices = pd.Series(100 * np.exp(np.cumsum(rets)))
    rv = close_to_close(prices, window=252).dropna()
    assert 0.13 < rv.iloc[-1] < 0.19


def test_yang_zhang_runs_and_is_positive():
    n = 100
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close})
    rv = yang_zhang(df, window=20).dropna()
    assert (rv > 0).all()
