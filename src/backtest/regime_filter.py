"""Regime filter — stop entering (and optionally exit) short-vol positions
when market conditions are hostile to the strategy.

The two events that destroyed 2024-2025 PnL:
  - Jan 2025 : RV exploded on macro uncertainty, spread → -0.30
  - Apr 2025 : Trump tariff shock, VIX spiked > 40, RV >> IV for weeks

Root cause: we kept entering trades into rising-vol regimes. The VRP
inverts exactly when a shock arrives — the market was *right* to price
high IV, and we were wrong to sell it.

Filters implemented here (stackable, all optional via config):

  1. VIX level gate      — no new entries if VIX > vix_entry_max
  2. Spread sign gate    — no new entry if today's IV - RV < spread_floor
  3. Drawdown gate       — no new entries if portfolio drawdown > dd_max
  4. Emergency exit      — close ALL positions if VIX spikes > vix_panic
"""
from __future__ import annotations

import pandas as pd


def is_entry_allowed(
    vix: float,
    spread: float,
    equity_today: float,
    equity_peak: float,
    vix_entry_max: float = 25.0,
    spread_floor: float = 0.0,
    dd_max: float = 0.05,
) -> tuple[bool, str]:
    """Return (allowed, reason_blocked). All three conditions must pass."""
    dd = (equity_today / equity_peak) - 1.0

    if vix > vix_entry_max:
        return False, f"VIX {vix:.1f} > {vix_entry_max} (high-vol regime)"
    if spread < spread_floor:
        return False, f"spread {spread*100:.2f}pts < floor {spread_floor*100:.2f}pts"
    if dd < -dd_max:
        return False, f"portfolio DD {dd:.1%} > limit {-dd_max:.1%}"
    return True, "ok"


def emergency_exit_triggered(vix: float, vix_panic: float = 35.0) -> bool:
    """True if VIX is in panic territory — close all open positions."""
    return vix > vix_panic
