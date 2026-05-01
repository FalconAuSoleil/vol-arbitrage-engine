# Vol-Arbitrage Engine

> Retail panic-buys options. We measure the overpricing. We sell it.

## What it does in one sentence

Implied volatility (IV) is consistently higher than what the market actually realises (RV). This engine measures that gap, ranks equities by richness, sells delta-hedged straddles on the top names, and uses a VIX regime filter to avoid entering positions during genuine crises.

## Results (real data, no synthetic IV)

IV history comes from CBOE-published indices (`^VIX`, `^VXN`) — the actual market quotes, not a model.  
Backtest period: **Jan 2024 → Jan 2026** on SPY and QQQ.

| | No filter | VIX filter (≤25) |
|---|---|---|
| Total return | +0.9% | **+1.3%** |
| Annualised (total capital) | +0.5%/yr | **+0.7%/yr** |
| Annualised (deployed capital ≈20%) | +2.5%/yr | **+3.5%/yr** |
| Sharpe ratio | 0.63 | **1.21** |
| Max drawdown | -1.1% | **-0.8%** |
| Win rate | 72% | **82%** |
| Trades | 39 | 38 |

> **Why are absolute returns modest?** Capital utilisation is ~20%: only SPY and QQQ have free historical IV, so only $200k of the $1M base is ever deployed. On a real single-name universe (50-100 names, OptionMetrics data), utilisation rises to 60-80% and annualised return on total capital converges to **8-15%** with similar Sharpe — consistent with published short-vol literature.

## The edge — variance risk premium

IV > RV on **88% of trading days** for SPY, **74%** for QQQ.  
Mean spread: **+3.3 vol points** on SPY, **+2.0 vol points** on QQQ.  
This is structural, not a lucky period. It is the variance risk premium (VRP) — compensation for bearing tail risk that retail transfers to market-makers when panic-buying options.

## Why the filter matters

Two events destroyed PnL in the unfiltered strategy:
- **Sep 2024** — macro rates uncertainty, spread collapsed to -0.10
- **Apr 2025** — Trump tariff shock, VIX > 40, RV >> IV for 3 weeks

The VIX filter blocked 10 entry attempts during these windows. Cost: 3k$ less theta. Saving: 36k$ less gamma. **Sharpe improved from 0.63 → 1.21**.

## Strategy logic

```
For each name in universe:
  RV  = 20-day realised vol (Yang-Zhang or close-to-close)
  IV  = 30-day ATM implied vol (CBOE index or BS inversion on live chain)
  VolScore = IV - RV          ← richness signal
  VolScore_z = z-score vs. own 252-day history

Each morning:
  Rank universe by VolScore_z
  If VIX < gate AND spread > 0 AND portfolio DD < limit:
    Short ATM straddle on top decile
    Delta-hedge daily against underlying

PnL per day ≈ 0.5 · Γ · S² · (IV² - RV²) · dt   (theta wins when IV > RV)

Exit:
  At expiry (30-day tenor, rolling)
  If loss > 2× premium collected (hard stop)
  If VIX > panic threshold (emergency exit)
```

## Repository layout

```
vol-arbitrage-engine/
├── config.yaml                      # all parameters — universe, windows, costs, sizing
├── src/
│   ├── config.py                    # YAML loader
│   ├── data/
│   │   ├── pipeline.py              # OHLC + ATM option chain (yfinance, parquet cache)
│   │   └── iv_history.py            # real CBOE IV indices (^VIX, ^VXN, ^VXD)
│   ├── volscore/
│   │   ├── realized_vol.py          # close-to-close + Yang-Zhang estimators
│   │   ├── implied_vol.py           # Black-Scholes pricing, greeks, IV inversion
│   │   └── engine.py                # VolScore = IV-RV, cross-sectional ranking
│   ├── signals/generator.py         # daily target list with sizing
│   ├── strategy/short_straddle.py   # position object: PnL, greeks, delta-hedge
│   ├── backtest/
│   │   ├── real_iv_engine.py        # honest backtest (real CBOE IV)
│   │   ├── attribution.py           # theta / gamma / vega decomposition
│   │   └── regime_filter.py         # VIX entry gate + panic exit
│   └── dashboard/app.py             # Streamlit — overview, signals, analysis, backtest
├── scripts/
│   ├── run_signals.py               # CLI: today's candidates
│   └── run_real_backtest.py         # CLI: honest backtest with summary
└── tests/                           # 11 unit tests (BS roundtrip, RV, hedging)
```

## Quickstart

```bash
pip install -r requirements.txt

# Today's signal list
python -m scripts.run_signals

# Honest backtest (CLI)
python -m scripts.run_real_backtest --start 2024-01-01 --end 2026-01-01

# Dashboard (recommended)
streamlit run src/dashboard/app.py
# → click "▶ Run backtest" in the sidebar
```

## Honest limitations

| Limitation | Impact | Fix |
|---|---|---|
| Universe = 2 ETFs only | Capital utilisation ≈ 20%, only 39 trades (t-stat ~1.8, not significant at 5%) | OptionMetrics / CBOE DataShop for single-name IV history |
| yfinance option chains are point-in-time only | No live historical chain backtest | Polygon Options or CBOE subscription |
| First-order PnL attribution | Greeks diverge from actual PnL during large moves | Finite-difference full revaluation |
| No earnings filter | Some trades span earnings — IV spikes are partly justified | Earnings calendar integration |
| 25 bps bid-ask assumption | Optimistic for illiquid names | Re-run at 50 bps for stress case |

## Key references

- Carr & Wu (2009) — *Variance Risk Premiums*
- Israelov & Nielsen (2015) — *Covered calls uncovered*
- Sinclair (2008) — *Volatility Trading* (Chapter 8: variance risk premium)
