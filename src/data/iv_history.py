"""Real historical implied vol — CBOE-published indices.

These are honest, daily, free, going back ~20 years. They give the
30-day ATM IV for the underlying index, which is exactly what our
strategy trades on the corresponding ETF.

    SPY  ←→  ^VIX   (S&P 500)
    QQQ  ←→  ^VXN   (Nasdaq 100)
    IWM  ←→  ^RVX   (Russell 2000)
    DIA  ←→  ^VXD   (Dow Jones)

For single-name equities (AAPL, NVDA, …) there is no free historical IV.
The backtest restricts itself to the ETFs above when run in `real_iv` mode
so every number is reproducible from public data.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from src.data.pipeline import fetch_ohlc

ETF_TO_VOL_INDEX = {
    "SPY": "^VIX",
    "QQQ": "^VXN",
    "IWM": "^RVX",
    "DIA": "^VXD",
}

REAL_IV_TICKERS = list(ETF_TO_VOL_INDEX.keys())


def fetch_real_iv(etf: str, start: str | date, end: str | date) -> pd.Series:
    """Daily 30-day ATM IV for the ETF, as published by CBOE.

    The vol index is quoted in percentage points (e.g. 18.5 = 18.5%); we
    return it in decimal form (0.185) for consistency with the rest of the
    code base.
    """
    if etf not in ETF_TO_VOL_INDEX:
        raise KeyError(
            f"No free IV index for {etf}. Real-IV mode is restricted to "
            f"{REAL_IV_TICKERS}."
        )
    df = fetch_ohlc(ETF_TO_VOL_INDEX[etf], start, end)
    return (df["Close"] / 100).rename(f"iv_{etf}")
