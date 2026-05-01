"""Run the vol-arb backtest from CLI."""
from __future__ import annotations

import argparse
import logging

from src.backtest.engine import run_backtest
from src.config import load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", help="Override backtest start (YYYY-MM-DD)")
    p.add_argument("--end", help="Override backtest end (YYYY-MM-DD)")
    p.add_argument("--vrp", type=float, default=0.15, help="Synthetic VRP for IV proxy")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    if args.start:
        cfg.raw["backtest"]["start"] = args.start
    if args.end:
        cfg.raw["backtest"]["end"] = args.end

    result = run_backtest(cfg, vrp=args.vrp)
    print("\n=== Summary ===")
    for k, v in result.summary.items():
        print(f"{k:>16}: {v}")
    print(f"\nTrades logged: {len(result.trades)}")
    print(f"Final equity:  {result.equity_curve.iloc[-1]:,.0f}")


if __name__ == "__main__":
    main()
