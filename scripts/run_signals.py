"""Generate today's short-straddle candidate list."""
from __future__ import annotations

import logging

from src.config import load_config
from src.signals.generator import generate_signals


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    sigs = generate_signals(cfg)
    if sigs.empty:
        print("No signals today.")
        return
    cols = ["ticker", "spot", "iv", "rv", "volscore", "volscore_z",
            "days_to_expiry", "strike", "contracts"]
    print(sigs[cols].to_string(index=False))


if __name__ == "__main__":
    main()
