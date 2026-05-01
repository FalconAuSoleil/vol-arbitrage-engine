"""Run the honest backtest (real CBOE IV) from CLI."""
from __future__ import annotations

import argparse
import logging

from src.backtest.real_iv_engine import run_real_backtest
from src.config import load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", help="Override backtest start (YYYY-MM-DD)")
    p.add_argument("--end", help="Override backtest end (YYYY-MM-DD)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    if args.start:
        cfg.raw["backtest"]["start"] = args.start
    if args.end:
        cfg.raw["backtest"]["end"] = args.end

    result = run_real_backtest(cfg)

    print("\n=== Headline ===")
    for k, v in result.summary.items():
        if isinstance(v, float):
            print(f"{k:>16}: {v:.4f}")
        else:
            print(f"{k:>16}: {v}")

    if not result.iv_rv_history.empty:
        print("\n=== IV vs RV per ticker (mean over window) ===")
        avg = result.iv_rv_history.groupby("ticker").agg(
            mean_iv=("iv", "mean"),
            mean_rv=("rv", "mean"),
            mean_spread=("spread", "mean"),
            pct_positive=("spread", lambda s: (s > 0).mean()),
        ).round(4)
        print(avg.to_string())

    if not result.regime.empty:
        print("\n=== PnL by IV regime ===")
        print(result.regime.to_string(index=False))


if __name__ == "__main__":
    main()
