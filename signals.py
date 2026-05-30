"""
Phase B — microstructure signal generator.
Emits LONG / SHORT / NEUTRAL from OBI z-score + microprice agreement, with cooldown.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

OBI_Z_ENTRY = 2.0
MICROPRICE_AGREE_MIN_BPS = 0.05
COOLDOWN_SEC = 5
SIGNAL_HISTORY_KEEP = 200


@dataclass
class Signal:
    ts: float
    direction: str
    confidence: float
    obi_z: float
    microprice_lean_bps: float
    mid: float
    reason: str


class SignalGenerator:
    def __init__(self) -> None:
        self.last_signal: Optional[Signal] = None
        self._last_directional_ts: dict[str, float] = {}
        self.history: Deque[Signal] = deque(maxlen=SIGNAL_HISTORY_KEEP)

    def evaluate(self, feat) -> Signal:
        mid = feat.mid
        micro_lean_bps = (feat.microprice - mid) / mid * 10000
        z = feat.obi_z
        now = time.time()

        if z >= OBI_Z_ENTRY and micro_lean_bps >= MICROPRICE_AGREE_MIN_BPS:
            direction = "LONG"
            confidence = min(1.0, abs(z) / 4.0)
            reason = f"obi_z={z:+.2f}≥{OBI_Z_ENTRY} & micro +{micro_lean_bps:.2f}bps"
        elif z <= -OBI_Z_ENTRY and micro_lean_bps <= -MICROPRICE_AGREE_MIN_BPS:
            direction = "SHORT"
            confidence = min(1.0, abs(z) / 4.0)
            reason = f"obi_z={z:+.2f}≤-{OBI_Z_ENTRY} & micro {micro_lean_bps:.2f}bps"
        else:
            direction = "NEUTRAL"
            confidence = 0.0
            reason = f"obi_z={z:+.2f}, micro {micro_lean_bps:+.2f}bps"

        if direction in ("LONG", "SHORT"):
            last_t = self._last_directional_ts.get(direction, 0.0)
            if now - last_t < COOLDOWN_SEC:
                reason = f"cooldown ({now - last_t:.1f}s) | {reason}"
                direction = "NEUTRAL"
                confidence = 0.0

        sig = Signal(
            ts=now,
            direction=direction,
            confidence=confidence,
            obi_z=z,
            microprice_lean_bps=micro_lean_bps,
            mid=mid,
            reason=reason,
        )
        if direction in ("LONG", "SHORT"):
            self._last_directional_ts[direction] = now
        self.last_signal = sig
        # Only retain directional signals + every 30th neutral to avoid spam
        if direction != "NEUTRAL" or (len(self.history) == 0 or now - self.history[-1].ts > 30):
            self.history.append(sig)
        return sig
