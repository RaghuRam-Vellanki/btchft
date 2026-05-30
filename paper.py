"""
Phase B — paper trader.
Takes signals, opens/closes positions at microprice, charges taker fee both sides.
60s max hold. Reverses on opposite signal. No pyramiding.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

TAKER_FEE_BPS = 4.0
HOLD_TIME_SEC = 60
POSITION_NOTIONAL_USD = 1000.0
TRADE_HISTORY_KEEP = 200


@dataclass
class Position:
    open_ts: float
    direction: str
    entry_price: float
    qty: float
    notional_usd: float
    entry_obi_z: float
    fees_paid: float = 0.0


@dataclass
class ClosedTrade:
    direction: str
    entry_ts: float
    exit_ts: float
    entry_price: float
    exit_price: float
    qty: float
    fees: float
    pnl_usd: float
    exit_reason: str
    entry_obi_z: float


class PaperTrader:
    def __init__(self) -> None:
        self.open_position: Optional[Position] = None
        self.closed_trades: Deque[ClosedTrade] = deque(maxlen=TRADE_HISTORY_KEEP)

    def on_signal(self, sig, feat) -> None:
        if sig.direction not in ("LONG", "SHORT"):
            return
        if self.open_position is None:
            self._open(sig, feat)
            return
        if self.open_position.direction == sig.direction:
            return
        self._close(feat, reason="opposite_signal")
        self._open(sig, feat)

    def on_tick(self, feat) -> None:
        if self.open_position is None:
            return
        if time.time() - self.open_position.open_ts >= HOLD_TIME_SEC:
            self._close(feat, reason="time")

    def _open(self, sig, feat) -> None:
        entry = feat.microprice
        qty = POSITION_NOTIONAL_USD / entry
        fee = POSITION_NOTIONAL_USD * TAKER_FEE_BPS / 10000.0
        self.open_position = Position(
            open_ts=time.time(),
            direction=sig.direction,
            entry_price=entry,
            qty=qty,
            notional_usd=POSITION_NOTIONAL_USD,
            entry_obi_z=sig.obi_z,
            fees_paid=fee,
        )

    def _close(self, feat, reason: str) -> None:
        p = self.open_position
        if p is None:
            return
        exit_price = feat.microprice
        if p.direction == "LONG":
            gross = (exit_price - p.entry_price) * p.qty
        else:
            gross = (p.entry_price - exit_price) * p.qty
        exit_fee = p.notional_usd * TAKER_FEE_BPS / 10000.0
        total_fees = p.fees_paid + exit_fee
        pnl = gross - total_fees

        self.closed_trades.append(
            ClosedTrade(
                direction=p.direction,
                entry_ts=p.open_ts,
                exit_ts=time.time(),
                entry_price=p.entry_price,
                exit_price=exit_price,
                qty=p.qty,
                fees=total_fees,
                pnl_usd=pnl,
                exit_reason=reason,
                entry_obi_z=p.entry_obi_z,
            )
        )
        self.open_position = None

    def mtm(self, feat) -> Optional[dict]:
        if self.open_position is None:
            return None
        p = self.open_position
        cur = feat.microprice
        if p.direction == "LONG":
            unrealized = (cur - p.entry_price) * p.qty
        else:
            unrealized = (p.entry_price - cur) * p.qty
        return {
            "direction": p.direction,
            "entry_price": p.entry_price,
            "current_price": cur,
            "qty": p.qty,
            "age_sec": time.time() - p.open_ts,
            "unrealized_pnl_usd": unrealized,
            "fees_so_far": p.fees_paid,
            "entry_obi_z": p.entry_obi_z,
        }

    def stats(self) -> dict:
        trades = list(self.closed_trades)
        if not trades:
            return {
                "n_trades": 0,
                "total_pnl": 0.0,
                "win_rate": 0.0,
                "avg_pnl": 0.0,
                "best": 0.0,
                "worst": 0.0,
                "n_long": 0,
                "n_short": 0,
            }
        pnls = [t.pnl_usd for t in trades]
        wins = [p for p in pnls if p > 0]
        return {
            "n_trades": len(pnls),
            "total_pnl": sum(pnls),
            "win_rate": len(wins) / len(pnls),
            "avg_pnl": sum(pnls) / len(pnls),
            "best": max(pnls),
            "worst": min(pnls),
            "n_long": sum(1 for t in trades if t.direction == "LONG"),
            "n_short": sum(1 for t in trades if t.direction == "SHORT"),
        }
