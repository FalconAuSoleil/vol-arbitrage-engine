"""Data pipeline.

Vendor-agnostic interface around historical OHLC and option chains.
The default backend is `yfinance` because it's free and adequate for research;
swap in Polygon/CBOE behind the same interface for production use.

Caches to ./cache/ as parquet to avoid hammering the source.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import REPO_ROOT

log = logging.getLogger(__name__)

CACHE_DIR = REPO_ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# OHLC
# ---------------------------------------------------------------------------

def fetch_ohlc(
    ticker: str,
    start: str | date,
    end: str | date,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Daily OHLCV. Index is tz-naive DatetimeIndex of trading days."""
    cache_path = CACHE_DIR / f"ohlc_{ticker}_{start}_{end}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    df = yf.download(
        ticker, start=str(start), end=str(end),
        auto_adjust=True, progress=False,
    )
    if df.empty:
        raise ValueError(f"No OHLC data for {ticker} between {start} and {end}")

    # yfinance returns a MultiIndex columns when only one ticker is passed in
    # newer versions — flatten it.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_parquet(cache_path)
    return df


def fetch_ohlc_universe(
    tickers: list[str],
    start: str | date,
    end: str | date,
) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            out[t] = fetch_ohlc(t, start, end)
        except Exception as e:  # noqa: BLE001
            log.warning("OHLC fetch failed for %s: %s", t, e)
    return out


# ---------------------------------------------------------------------------
# Option chains
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OptionQuote:
    ticker: str
    expiry: date
    strike: float
    call_mid: float
    put_mid: float
    spot: float
    days_to_expiry: int


def fetch_atm_straddle(
    ticker: str,
    target_dte: int,
    tolerance_days: int = 7,
) -> OptionQuote | None:
    """Pick the ATM call+put on the expiry closest to `target_dte`.

    Returns None if no expiry within tolerance has usable mid prices.
    yfinance only exposes current chains, not history — this function is for
    live signal generation. For backtesting use a historical chain source.
    """
    tk = yf.Ticker(ticker)
    try:
        spot = float(tk.fast_info["last_price"])
    except Exception:  # noqa: BLE001
        info = tk.history(period="1d")
        if info.empty:
            return None
        spot = float(info["Close"].iloc[-1])

    expiries = tk.options
    if not expiries:
        return None

    today = datetime.now().date()
    expiry_objs = [datetime.strptime(e, "%Y-%m-%d").date() for e in expiries]
    dtes = [(e - today).days for e in expiry_objs]

    # Find expiry closest to target within tolerance
    best_idx, best_diff = None, None
    for i, dte in enumerate(dtes):
        if dte <= 0:
            continue
        diff = abs(dte - target_dte)
        if diff <= tolerance_days and (best_diff is None or diff < best_diff):
            best_idx, best_diff = i, diff
    if best_idx is None:
        return None

    expiry = expiry_objs[best_idx]
    chain = tk.option_chain(expiries[best_idx])
    calls, puts = chain.calls, chain.puts

    # ATM = strike closest to spot present in BOTH calls and puts
    common = sorted(set(calls["strike"]) & set(puts["strike"]))
    if not common:
        return None
    atm_strike = min(common, key=lambda k: abs(k - spot))

    call_row = calls.loc[calls["strike"] == atm_strike].iloc[0]
    put_row = puts.loc[puts["strike"] == atm_strike].iloc[0]

    call_mid = _mid_price(call_row)
    put_mid = _mid_price(put_row)
    if call_mid is None or put_mid is None:
        return None

    return OptionQuote(
        ticker=ticker,
        expiry=expiry,
        strike=float(atm_strike),
        call_mid=call_mid,
        put_mid=put_mid,
        spot=spot,
        days_to_expiry=dtes[best_idx],
    )


def _mid_price(row) -> float | None:
    bid, ask, last = row.get("bid"), row.get("ask"), row.get("lastPrice")
    if bid and ask and bid > 0 and ask > 0:
        return float((bid + ask) / 2)
    if last and last > 0:
        return float(last)
    return None
