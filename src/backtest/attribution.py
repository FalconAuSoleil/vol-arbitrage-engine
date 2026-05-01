"""PnL attribution for short-straddle delta-hedged positions.

For each day, the realised PnL of a delta-hedged short straddle decomposes
approximately into:

    dPnL ≈  θ·dt                              (theta — what we collect)
          + 0.5·Γ·(dS)²                        (gamma — what we pay if S moves)
          - V·dσ                               (vega — what we pay if IV rises)
          - hedge transaction costs

    Net per day  ≈  0.5 · Γ · S² · (IV² − RV_intraday²) · dt

So the strategy makes money when, on average, the realised squared move is
smaller than what implied vol priced in. This module produces the daily
breakdown and the cumulative attribution chart used in the dashboard.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AttributionRow:
    date: pd.Timestamp
    ticker: str
    theta_pnl: float          # premium decay we collect (positive when short)
    gamma_pnl: float          # cost of underlying movement (negative when S moves)
    vega_pnl: float           # cost of IV repricing (negative when IV rises)
    hedge_cost: float         # transaction costs from delta hedge
    iv: float
    rv: float


def attribute_daily(
    spot_t0: float, spot_t1: float,
    iv_t0: float, iv_t1: float,
    theta: float, gamma: float, vega: float,
    contracts: int,
    dt_years: float = 1 / 252,
) -> tuple[float, float, float]:
    """First-order attribution for one day. Returns (theta, gamma, vega) PnL.

    Greeks are *position* greeks (already signed for the short straddle, in
    per-share units). We multiply by 100 (contract multiplier) × contracts.
    """
    multiplier = 100 * contracts
    dS = spot_t1 - spot_t0
    dsigma = iv_t1 - iv_t0

    theta_pnl = theta * dt_years * multiplier
    gamma_pnl = 0.5 * gamma * dS * dS * multiplier
    vega_pnl = vega * dsigma * multiplier
    return theta_pnl, gamma_pnl, vega_pnl


def summarise_attribution(rows: list[AttributionRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([r.__dict__ for r in rows])
    df["total"] = df["theta_pnl"] + df["gamma_pnl"] + df["vega_pnl"] - df["hedge_cost"]
    df["spread"] = df["iv"] - df["rv"]
    return df


def regime_table(attr: pd.DataFrame, iv_quantiles: int = 4) -> pd.DataFrame:
    """Bucket trades by IV regime to show when the edge is real."""
    if attr.empty:
        return pd.DataFrame()
    attr = attr.copy()
    attr["iv_bucket"] = pd.qcut(attr["iv"], iv_quantiles, duplicates="drop")
    grouped = attr.groupby("iv_bucket", observed=True).agg(
        days=("total", "count"),
        avg_iv=("iv", "mean"),
        avg_rv=("rv", "mean"),
        avg_spread=("spread", "mean"),
        total_pnl=("total", "sum"),
        avg_pnl=("total", "mean"),
        win_rate=("total", lambda s: float((s > 0).mean())),
    )
    return grouped.reset_index()
