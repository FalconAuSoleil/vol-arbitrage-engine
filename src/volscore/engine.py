"""VolScore engine — combines IV and RV into a ranked richness signal."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.data.pipeline import fetch_atm_straddle, fetch_ohlc
from src.volscore.implied_vol import atm_straddle_iv
from src.volscore.realized_vol import realized_vol

log = logging.getLogger(__name__)


@dataclass
class VolScoreRow:
    ticker: str
    spot: float
    iv: float
    rv: float
    volscore: float        # IV - RV
    volscore_z: float      # z-scored vs. own history
    days_to_expiry: int
    strike: float


def compute_volscore_row(
    ticker: str,
    rv_window: int,
    rv_estimator: str,
    iv_tenor: int,
    iv_tolerance: int,
    risk_free_rate: float,
    zscore_window: int,
    history_days: int = 400,
) -> VolScoreRow | None:
    """Single-name snapshot: latest IV - RV with a per-name z-score."""
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=history_days)
    ohlc = fetch_ohlc(ticker, start.date(), end.date())

    rv_series = realized_vol(ohlc, rv_window, rv_estimator).dropna()
    if rv_series.empty:
        return None
    rv_today = float(rv_series.iloc[-1])

    quote = fetch_atm_straddle(ticker, iv_tenor, iv_tolerance)
    if quote is None:
        return None

    T = quote.days_to_expiry / 365.0
    iv = atm_straddle_iv(
        quote.call_mid, quote.put_mid, quote.spot, quote.strike, risk_free_rate, T,
    )
    if iv is None:
        return None

    volscore = iv - rv_today

    # Build a synthetic VolScore history using RV history vs. *today's* IV is not
    # honest. Z-score IV-RV over the RV's own distribution as a proxy: if today's
    # spread is wide vs. how wide RV typically swings, the trade is interesting.
    # For a proper IV history we need historical chain data — flagged in roadmap.
    rv_recent = rv_series.iloc[-zscore_window:] if len(rv_series) >= zscore_window else rv_series
    proxy_spread = iv - rv_recent
    mu, sigma = proxy_spread.mean(), proxy_spread.std()
    z = float((volscore - mu) / sigma) if sigma and sigma > 0 else 0.0

    return VolScoreRow(
        ticker=ticker,
        spot=quote.spot,
        iv=float(iv),
        rv=rv_today,
        volscore=float(volscore),
        volscore_z=z,
        days_to_expiry=quote.days_to_expiry,
        strike=quote.strike,
    )


def rank_universe(
    tickers: list[str],
    rv_window: int,
    rv_estimator: str,
    iv_tenor: int,
    iv_tolerance: int,
    risk_free_rate: float,
    zscore_window: int,
) -> pd.DataFrame:
    rows: list[VolScoreRow] = []
    for t in tickers:
        try:
            row = compute_volscore_row(
                t, rv_window, rv_estimator, iv_tenor, iv_tolerance,
                risk_free_rate, zscore_window,
            )
            if row is not None:
                rows.append(row)
        except Exception as e:  # noqa: BLE001
            log.warning("VolScore failed for %s: %s", t, e)

    if not rows:
        return pd.DataFrame(
            columns=["ticker", "spot", "iv", "rv", "volscore", "volscore_z",
                     "days_to_expiry", "strike"]
        )

    df = pd.DataFrame([r.__dict__ for r in rows])
    return df.sort_values("volscore_z", ascending=False).reset_index(drop=True)
