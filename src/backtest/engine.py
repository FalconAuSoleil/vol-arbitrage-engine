"""Event-driven backtester for the short-straddle vol-arb strategy.

Free option-chain history is not available through yfinance, so this
backtester uses a synthetic IV proxy:

    IV_proxy(t) = RV(t, window=20) · (1 + VRP)

where VRP is a configurable variance risk premium (default 15%) plus a
mean-zero noise term that injects the kind of dispersion the live
strategy keys off. This is enough to exercise the full hedging /
sizing / PnL accounting pipeline. Plug in a real historical chain
source by swapping `_synthetic_iv` for a lookup function.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.config import Config
from src.data.pipeline import fetch_ohlc
from src.strategy.short_straddle import ShortStraddle
from src.volscore.implied_vol import bs_price
from src.volscore.realized_vol import realized_vol

log = logging.getLogger(__name__)

DEFAULT_VRP = 0.15
NOISE_STD = 0.03
RNG_SEED = 42


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    daily_pnl: pd.Series
    summary: dict = field(default_factory=dict)


def _synthetic_iv(rv: float, rng: np.random.Generator, vrp: float = DEFAULT_VRP) -> float:
    noise = rng.normal(0.0, NOISE_STD)
    return max(0.05, rv * (1 + vrp) + noise)


def run_backtest(cfg: Config, vrp: float = DEFAULT_VRP) -> BacktestResult:
    start = pd.Timestamp(cfg["backtest"]["start"])
    end = pd.Timestamp(cfg["backtest"]["end"])
    tickers = cfg["universe"]["tickers"]
    rng = np.random.default_rng(RNG_SEED)

    # Pre-load OHLC and RV per ticker
    pad = pd.Timedelta(days=cfg["rv"]["window_days"] * 3)
    ohlc_by_t: dict[str, pd.DataFrame] = {}
    rv_by_t: dict[str, pd.Series] = {}
    for t in tickers:
        try:
            df = fetch_ohlc(t, (start - pad).date(), end.date())
            ohlc_by_t[t] = df
            rv_by_t[t] = realized_vol(df, cfg["rv"]["window_days"], cfg["rv"]["estimator"])
        except Exception as e:  # noqa: BLE001
            log.warning("Skipping %s: %s", t, e)

    if not ohlc_by_t:
        raise RuntimeError("No data loaded for backtest")

    # Common trading-day index, restricted to backtest window
    all_dates = sorted(set().union(*[df.index for df in ohlc_by_t.values()]))
    dates = [d for d in all_dates if start <= d <= end]

    cap = float(cfg["backtest"]["initial_capital"])
    equity = []
    daily_pnl = []
    trades_log = []
    open_positions: list[ShortStraddle] = []

    iv_tenor = cfg["iv"]["tenor_days"]
    r = cfg["iv"]["risk_free_rate"]
    notional = cfg["position"]["notional_per_trade_usd"]
    max_pos = cfg["position"]["max_concurrent_positions"]
    top_decile = cfg["volscore"]["top_decile"]
    floor = cfg["volscore"]["min_volscore"]
    stop_mult = cfg["position"]["hard_stop_multiple"]
    delta_band = cfg["hedge"]["delta_band"]
    opt_bps = cfg["costs"]["option_bid_ask_bps"]
    und_bps = cfg["costs"]["underlying_bid_ask_bps"]
    commission = cfg["costs"]["commission_per_contract"]

    for today in dates:
        today_d: date = today.date()

        # -- Mark + manage existing positions ---------------------------------
        day_pnl = 0.0
        still_open: list[ShortStraddle] = []
        for pos in open_positions:
            if today_d > pos.expiry:
                # Settle at intrinsic
                spot = float(ohlc_by_t[pos.ticker]["Close"].asof(today))
                pnl = pos.total_pnl(spot, 1e-6, today_d)
                cap += pnl - (commission * pos.contracts * 2)
                day_pnl += pnl
                pos.closed = True
                pos.close_reason = "expiry"
                trades_log.append(_trade_row(pos, today_d, spot, pnl))
                continue

            if pos.ticker not in ohlc_by_t:
                still_open.append(pos)
                continue
            spot = float(ohlc_by_t[pos.ticker]["Close"].asof(today))
            rv = rv_by_t[pos.ticker].asof(today)
            if pd.isna(rv):
                still_open.append(pos)
                continue
            sigma = _synthetic_iv(float(rv), rng, vrp)

            # Delta hedge
            pos.rebalance_hedge(spot, sigma, today_d, delta_band, und_bps)

            # Hard stop
            unreal = pos.total_pnl(spot, sigma, today_d)
            premium_dollars = pos.premium_collected * pos.contracts * 100
            if unreal < -stop_mult * premium_dollars:
                cap += unreal - (commission * pos.contracts * 2)
                day_pnl += unreal
                pos.closed = True
                pos.close_reason = "stop"
                trades_log.append(_trade_row(pos, today_d, spot, unreal))
                continue

            still_open.append(pos)
        open_positions = still_open

        # -- Generate new signals ---------------------------------------------
        if len(open_positions) < max_pos:
            scores = []
            for t in tickers:
                if t not in rv_by_t:
                    continue
                rv = rv_by_t[t].asof(today)
                if pd.isna(rv):
                    continue
                iv = _synthetic_iv(float(rv), rng, vrp)
                vs = iv - float(rv)
                if vs >= floor:
                    spot = float(ohlc_by_t[t]["Close"].asof(today))
                    scores.append((t, vs, iv, float(rv), spot))

            if scores:
                scores.sort(key=lambda x: x[1], reverse=True)
                n_top = max(1, int(len(scores) * top_decile))
                room = max_pos - len(open_positions)
                already = {p.ticker for p in open_positions}
                for t, vs, iv, rv, spot in scores[:n_top]:
                    if room <= 0:
                        break
                    if t in already:
                        continue
                    pos = _open_position(
                        t, today_d, spot, iv, iv_tenor, r, notional, opt_bps, commission,
                    )
                    if pos is not None:
                        open_positions.append(pos)
                        cap -= commission * pos.contracts * 2
                        room -= 1

        # MTM equity at end of day
        mtm = 0.0
        for pos in open_positions:
            if pos.ticker not in ohlc_by_t:
                continue
            spot = float(ohlc_by_t[pos.ticker]["Close"].asof(today))
            rv = rv_by_t[pos.ticker].asof(today)
            sigma = _synthetic_iv(float(rv) if not pd.isna(rv) else 0.2, rng, vrp)
            mtm += pos.total_pnl(spot, sigma, today_d)
        equity.append(cap + mtm)
        daily_pnl.append(day_pnl)

    eq = pd.Series(equity, index=pd.DatetimeIndex(dates), name="equity")
    pnl = pd.Series(daily_pnl, index=pd.DatetimeIndex(dates), name="daily_pnl")
    trades_df = pd.DataFrame(trades_log)

    return BacktestResult(
        equity_curve=eq,
        trades=trades_df,
        daily_pnl=pnl,
        summary=_summarise(eq, trades_df),
    )


def _open_position(
    ticker: str, today: date, spot: float, iv: float, tenor: int,
    r: float, notional: float, opt_bps: float, commission: float,
) -> ShortStraddle | None:
    T = tenor / 365.0
    # ATM strike rounded to nearest dollar
    K = round(spot)
    call = bs_price(spot, K, r, iv, T, "call")
    put = bs_price(spot, K, r, iv, T, "put")
    # Apply half-spread haircut (we sell at bid)
    haircut = (call + put) * (opt_bps / 1e4)
    call_mid = max(call - haircut / 2, 0.01)
    put_mid = max(put - haircut / 2, 0.01)

    contracts = max(1, int(notional / (spot * 100)))
    expiry = today + timedelta(days=tenor)
    return ShortStraddle.open(
        ticker=ticker, expiry=expiry, strike=K, contracts=contracts,
        spot=spot, call_mid=call_mid, put_mid=put_mid, iv=iv,
        risk_free_rate=r, entry_date=today,
    )


def _trade_row(pos: ShortStraddle, today: date, spot: float, pnl: float) -> dict:
    return {
        "ticker": pos.ticker,
        "entry": pos.entry_date,
        "exit": today,
        "expiry": pos.expiry,
        "strike": pos.strike,
        "contracts": pos.contracts,
        "entry_spot": pos.entry_spot,
        "exit_spot": spot,
        "premium_per_straddle": pos.premium_collected,
        "pnl": pnl,
        "reason": pos.close_reason,
    }


def _summarise(equity: pd.Series, trades: pd.DataFrame) -> dict:
    if equity.empty:
        return {}
    rets = equity.pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252)) if rets.std() > 0 else 0.0
    dd = (equity / equity.cummax() - 1).min()
    n_trades = int(len(trades))
    win_rate = float((trades["pnl"] > 0).mean()) if n_trades else 0.0
    return {
        "start_equity": float(equity.iloc[0]),
        "end_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "sharpe": sharpe,
        "max_drawdown": float(dd),
        "n_trades": n_trades,
        "win_rate": win_rate,
    }
