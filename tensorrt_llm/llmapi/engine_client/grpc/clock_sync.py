# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-host monotonic clock calibration between a frontend and a remote engine.

Engine ``RequestTiming`` timestamps (``host_accept_ns``) live in the engine's
monotonic clock domain ``T_E``, while frontend ``OpenAIServer`` timestamps live
in ``T_F``.  When the frontend and engine communicate over TCP, ``T_E`` and
``T_F`` can differ by an arbitrary boot-time offset.  This module estimates
``offset_ns = T_F - T_E`` using minimum-RTT midpoint sampling over the existing
``SessionAccepted.host_clock_ns`` and ``GetInfoResponse.server.host_clock_ns``
fields (zero proto changes) and records the worst-case asymmetric-delay error
bound ``half_rtt_ns = ceil(rtt_ns / 2)``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

__all__ = [
    "DEFAULT_DRIFT_RECALIBRATE_INTERVAL_S",
    "DEFAULT_GOOD_RTT_NS",
    "ClockCalibration",
    "MonotonicClockCalibrator",
]

DEFAULT_GOOD_RTT_NS = 5_000_000  # 5 ms
DEFAULT_DRIFT_RECALIBRATE_INTERVAL_S = 60.0
_NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class ClockCalibration:
    """Immutable snapshot of the estimated ``T_E -> T_F`` clock offset."""

    calibrated: bool
    is_local: bool
    offset_ns: int
    rtt_ns: int
    error_bound_ns: int
    sample_count: int
    last_calibrated_monotonic_s: float

    @property
    def offset_s(self) -> float:
        return self.offset_ns / _NS_PER_SECOND

    @property
    def error_bound_s(self) -> float | None:
        if not self.calibrated:
            return None
        return self.error_bound_ns / _NS_PER_SECOND

    def to_dict(self) -> dict[str, object]:
        """Serialize calibration state into a JSON-safe diagnostic mapping."""
        err_s = self.error_bound_s
        return {
            "calibrated": self.calibrated,
            "is_local": self.is_local,
            "offset_ms": (self.offset_ns / 1_000_000.0) if self.calibrated else None,
            "rtt_ms": (self.rtt_ns / 1_000_000.0) if self.calibrated else None,
            "error_bound_ms": (err_s * 1000.0) if err_s is not None else None,
            "sample_count": self.sample_count,
        }


class MonotonicClockCalibrator:
    """Thread-safe minimum-RTT midpoint estimator for ``T_E -> T_F`` translation."""

    def __init__(
        self,
        *,
        is_local: bool = False,
        good_rtt_ns: int = DEFAULT_GOOD_RTT_NS,
        drift_recalibrate_interval_s: float = DEFAULT_DRIFT_RECALIBRATE_INTERVAL_S,
    ) -> None:
        if good_rtt_ns < 0:
            raise ValueError(f"good_rtt_ns must be >= 0, got {good_rtt_ns!r}")
        if not math.isfinite(drift_recalibrate_interval_s) or drift_recalibrate_interval_s <= 0.0:
            raise ValueError(
                "drift_recalibrate_interval_s must be finite and > 0, "
                f"got {drift_recalibrate_interval_s!r}"
            )
        self._lock = threading.Lock()
        self._is_local = bool(is_local)
        self._good_rtt_ns = int(good_rtt_ns)
        self._recalibrate_interval_s = float(drift_recalibrate_interval_s)
        self._state = self._initial_state()

    def _initial_state(self) -> ClockCalibration:
        if self._is_local:
            return ClockCalibration(
                calibrated=True,
                is_local=True,
                offset_ns=0,
                rtt_ns=0,
                error_bound_ns=0,
                sample_count=0,
                last_calibrated_monotonic_s=time.monotonic(),
            )
        return ClockCalibration(
            calibrated=False,
            is_local=False,
            offset_ns=0,
            rtt_ns=0,
            error_bound_ns=0,
            sample_count=0,
            last_calibrated_monotonic_s=0.0,
        )

    @property
    def good_rtt_ns(self) -> int:
        return self._good_rtt_ns

    def snapshot(self) -> ClockCalibration:
        with self._lock:
            return self._state

    def reset_for_reconnect(self) -> None:
        """Discard prior remote samples on reconnect in case the engine restarted."""
        with self._lock:
            self._state = self._initial_state()

    def needs_recalibration(self, now_monotonic_s: float | None = None) -> bool:
        with self._lock:
            if self._is_local:
                return False
            if not self._state.calibrated:
                return True
            now = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
            return (now - self._state.last_calibrated_monotonic_s) >= self._recalibrate_interval_s

    def record_sample(
        self,
        t_send_ns: int,
        t_recv_ns: int,
        engine_clock_ns: int,
        *,
        reset_window: bool = False,
        now_monotonic_s: float | None = None,
    ) -> ClockCalibration | None:
        """Ingest one bracketed probe ``(t_send_ns, t_recv_ns, engine_clock_ns)``.

        Returns the updated :class:`ClockCalibration` if the sample is valid, or
        ``None`` when the engine omitted ``host_clock_ns`` (``<= 0``) or the
        local bracket is non-monotonic.
        """
        if self._is_local:
            return self.snapshot()
        if engine_clock_ns <= 0 or t_send_ns <= 0 or t_recv_ns < t_send_ns:
            return None
        rtt_ns = t_recv_ns - t_send_ns
        midpoint_ns = t_send_ns + (rtt_ns // 2)
        offset_ns = midpoint_ns - engine_clock_ns
        error_bound_ns = (rtt_ns + 1) // 2
        now = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        with self._lock:
            prev = self._state
            take_new = reset_window or not prev.calibrated or rtt_ns <= prev.rtt_ns
            sample_count = 1 if reset_window else prev.sample_count + 1
            if take_new:
                self._state = ClockCalibration(
                    calibrated=True,
                    is_local=False,
                    offset_ns=offset_ns,
                    rtt_ns=rtt_ns,
                    error_bound_ns=error_bound_ns,
                    sample_count=sample_count,
                    last_calibrated_monotonic_s=now,
                )
            else:
                self._state = ClockCalibration(
                    calibrated=prev.calibrated,
                    is_local=False,
                    offset_ns=prev.offset_ns,
                    rtt_ns=prev.rtt_ns,
                    error_bound_ns=prev.error_bound_ns,
                    sample_count=sample_count,
                    last_calibrated_monotonic_s=now,
                )
            return self._state

    def translate_engine_ns_to_frontend_s(self, engine_ns: int) -> float | None:
        """Translate an engine monotonic timestamp into frontend seconds ``T_F``."""
        if engine_ns <= 0:
            return None
        snap = self.snapshot()
        if not snap.calibrated:
            return None
        translated_ns = engine_ns + snap.offset_ns
        if translated_ns <= 0:
            return None
        return translated_ns / _NS_PER_SECOND
