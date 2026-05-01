"""Daily signal generator — turns a ranked VolScore table into a target list."""
from __future__ import annotations

import math

import pandas as pd

from src.config import Config
from src.volscore.engine import rank_universe


def generate_signals(cfg: Config) -> pd.DataFrame:
    tickers = cfg["universe"]["tickers"]

    ranked = rank_universe(
        tickers=tickers,
        rv_window=cfg["rv"]["window_days"],
        rv_estimator=cfg["rv"]["estimator"],
        iv_tenor=cfg["iv"]["tenor_days"],
        iv_tolerance=cfg["iv"]["tenor_tolerance_days"],
        risk_free_rate=cfg["iv"]["risk_free_rate"],
        zscore_window=cfg["volscore"]["zscore_window"],
    )

    if ranked.empty:
        return ranked

    floor = cfg["volscore"]["min_volscore"]
    eligible = ranked[ranked["volscore"] >= floor].copy()

    n_top = max(1, math.ceil(len(ranked) * cfg["volscore"]["top_decile"]))
    n_top = min(n_top, cfg["position"]["max_concurrent_positions"])
    targets = eligible.head(n_top).copy()

    targets["action"] = "SHORT_STRADDLE"
    targets["notional_usd"] = cfg["position"]["notional_per_trade_usd"]
    targets["contracts"] = (targets["notional_usd"] / (targets["spot"] * 100)).round().astype(int)
    return targets
