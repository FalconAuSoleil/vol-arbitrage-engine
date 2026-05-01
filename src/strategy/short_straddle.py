"""Short-straddle position object.

A short straddle = short 1 ATM call + short 1 ATM put on the same expiry.
PnL is dominated by gamma-vs-theta:

    dPnL ≈ -0.5 · Γ · S² · (dS/S)²  +  Θ · dt   (per contract, short)

We delta-hedge by trading the underlying so the residual driver is the
realised-vs-implied spread, not direction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from src.volscore.implied_vol import bs_delta, bs_gamma, bs_price


@dataclass
class StraddleLeg:
    kind: str          # 'call' or 'put'
    strike: float
    iv_at_entry: float
    entry_price: float


@dataclass
class ShortStraddle:
    ticker: str
    expiry: date
    strike: float
    contracts: int                  # number of straddles (each = 1 call + 1 put)
    risk_free_rate: float
    legs: list[StraddleLeg]
    entry_spot: float
    entry_date: date
    premium_collected: float        # per straddle
    hedge_shares: float = 0.0       # current underlying hedge position (signed)
    realized_pnl: float = 0.0       # cumulative cash from hedge rebalances
    closed: bool = False
    close_reason: str | None = None
    history: list[dict] = field(default_factory=list)

    @classmethod
    def open(
        cls,
        ticker: str,
        expiry: date,
        strike: float,
        contracts: int,
        spot: float,
        call_mid: float,
        put_mid: float,
        iv: float,
        risk_free_rate: float,
        entry_date: date,
    ) -> "ShortStraddle":
        legs = [
            StraddleLeg("call", strike, iv, call_mid),
            StraddleLeg("put", strike, iv, put_mid),
        ]
        return cls(
            ticker=ticker, expiry=expiry, strike=strike, contracts=contracts,
            risk_free_rate=risk_free_rate, legs=legs,
            entry_spot=spot, entry_date=entry_date,
            premium_collected=(call_mid + put_mid),
        )

    # -- greeks ------------------------------------------------------------

    def time_to_expiry(self, today: date) -> float:
        return max((self.expiry - today).days / 365.0, 0.0)

    def position_delta(self, spot: float, sigma: float, today: date) -> float:
        """Delta of the short straddle, in shares (per straddle × contracts × 100)."""
        T = self.time_to_expiry(today)
        d_call = bs_delta(spot, self.strike, self.risk_free_rate, sigma, T, "call")
        d_put = bs_delta(spot, self.strike, self.risk_free_rate, sigma, T, "put")
        # Short call (-d_call) + short put (-d_put), 100 shares per contract
        return -(d_call + d_put) * self.contracts * 100

    def position_gamma(self, spot: float, sigma: float, today: date) -> float:
        T = self.time_to_expiry(today)
        g = bs_gamma(spot, self.strike, self.risk_free_rate, sigma, T)
        return -2 * g * self.contracts * 100  # short 2 options per straddle

    # -- PnL ---------------------------------------------------------------

    def mark_to_market(self, spot: float, sigma: float, today: date) -> float:
        """Unrealised PnL of the option legs only (excludes hedge)."""
        T = self.time_to_expiry(today)
        call_now = bs_price(spot, self.strike, self.risk_free_rate, sigma, T, "call")
        put_now = bs_price(spot, self.strike, self.risk_free_rate, sigma, T, "put")
        # Short the legs: profit when current price < entry
        per_straddle = (self.legs[0].entry_price - call_now) + (self.legs[1].entry_price - put_now)
        return per_straddle * self.contracts * 100

    def total_pnl(self, spot: float, sigma: float, today: date) -> float:
        # Hedge MTM: hedge_shares × spot, vs. cash already realised on rebalances
        hedge_mtm = self.hedge_shares * spot
        return self.mark_to_market(spot, sigma, today) + self.realized_pnl + hedge_mtm

    # -- hedge -------------------------------------------------------------

    def rebalance_hedge(
        self,
        spot: float,
        sigma: float,
        today: date,
        delta_band: float,
        underlying_bps: float,
    ) -> float:
        """Hedge to flat delta if outside band. Returns transaction cost."""
        target_shares = -self.position_delta(spot, sigma, today)  # offset option delta
        # Convert band (in option-delta units, 0..1) to shares
        band_shares = delta_band * self.contracts * 100
        if abs(target_shares - self.hedge_shares) < band_shares:
            return 0.0

        trade = target_shares - self.hedge_shares
        notional = abs(trade) * spot
        cost = notional * underlying_bps / 1e4
        # Cash effect: buying shares costs cash, selling raises cash
        self.realized_pnl -= trade * spot  # cash out when buying
        self.hedge_shares += trade
        self.realized_pnl -= cost
        return cost
