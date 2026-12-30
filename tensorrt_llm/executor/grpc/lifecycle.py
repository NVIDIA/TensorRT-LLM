# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-0 direct gRPC lifecycle supervisor for single-GPU and multi-GPU MPI deployments."""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import os
import select
import signal
import threading
import time
from collections.abc import Callable, Mapping
from typing import Protocol

from tensorrt_llm.logger import logger

__all__ = [
    "DirectRankLifecycleConfig",
    "DirectRankLifecycleSupervisor",
    "EXIT_ENGINE_DEAD",
    "EXIT_LOAD_FAILED",
    "EXIT_OK",
    "EXIT_RANK_DEAD",
    "LifecycleExitReport",
    "LifecyclePhase",
]

EXIT_OK = 0
EXIT_RANK_DEAD = 1
EXIT_ENGINE_DEAD = 2
EXIT_LOAD_FAILED = 3


class LifecyclePhase(enum.Enum):
    """Lifecycle phase of a rank-0 direct gRPC engine process."""

    INIT = "init"
    LOADING = "loading"
    SERVING = "serving"
    DRAINING = "draining"
    DEAD = "dead"
    STOPPED = "stopped"


class _SupervisedRuntimeProto(Protocol):
    @property
    def is_alive(self) -> bool: ...
    @property
    def run_error(self) -> BaseException | None: ...


class _SupervisedAdapterProto(Protocol):
    def handle_fatal_error(self, msg: str) -> None: ...


class _SupervisedNativeProto(Protocol):
    @property
    def health_state(self) -> object: ...
    def set_startup_metrics(self, metrics_ms: Mapping[str, float]) -> None: ...


class _SupervisedServerProto(Protocol):
    @property
    def native_server(self) -> _SupervisedNativeProto: ...
    @property
    def runtime(self) -> _SupervisedRuntimeProto: ...
    @property
    def adapter(self) -> _SupervisedAdapterProto: ...
    @property
    def is_running(self) -> bool: ...
    @property
    def bound_address(self) -> str: ...
    @property
    def total_inflight_handles(self) -> int: ...
    def start(self, *, mark_serving: bool = ..., startup_timeout_s: float = ...) -> str: ...
    def enter_draining(self, message: str = ...) -> None: ...
    def enter_dead(self, message: str = ...) -> None: ...
    def stop(self, *, grace_ms: int = ..., runtime_timeout_s: float = ...) -> None: ...


@dataclasses.dataclass(frozen=True, slots=True)
class DirectRankLifecycleConfig:
    """Configuration for DirectRankLifecycleSupervisor startup, drain, and fault handling."""

    drain_grace_ms: int = 2000
    fatal_flush_ms: int = 500
    poll_interval_s: float = 0.02
    startup_timeout_s: float = 30.0
    runtime_stop_timeout_s: float = 10.0
    install_signal_handlers: bool = True
    world_size: int = 1
    rank: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class LifecycleExitReport:
    """Deterministic summary returned when DirectRankLifecycleSupervisor exits."""

    phase: LifecyclePhase
    exit_code: int
    reason: str
    startup_metrics_ms: dict[str, float]
    rank_death_detected: bool = False
    signal_received: int | None = None


class DirectRankLifecycleSupervisor:
    """Supervises rank-0 direct gRPC startup, signals, graceful draining, and MPI rank-death faults."""

    def __init__(
        self,
        *,
        config: DirectRankLifecycleConfig | None = None,
        stop_event: threading.Event | None = None,
        peer_health_fn: Callable[[], tuple[bool, str]] | None = None,
        active_handoffs_fn: Callable[[], int] | None = None,
        barrier_fn: Callable[[], None] | None = None,
        interrupt_load_fn: Callable[[], None] | None = None,
        on_ready: Callable[[_SupervisedServerProto], None] | None = None,
        on_rank_death: Callable[[str], None] | None = None,
    ) -> None:
        self._config = config if config is not None else DirectRankLifecycleConfig()
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._peer_health_fn = peer_health_fn
        self._active_handoffs_fn = active_handoffs_fn
        self._barrier_fn = barrier_fn
        self._interrupt_load_fn = interrupt_load_fn
        self._on_ready = on_ready
        self._on_rank_death = on_rank_death

        self._lock = threading.Lock()
        self._phase = LifecyclePhase.INIT
        self._signal_received: int | None = None
        self._pending_signal: int | None = None
        self._stop_reason = ""
        self._rank_death_reason: str | None = None
        self._server: _SupervisedServerProto | None = None
        self._stopped_once = False

    @property
    def phase(self) -> LifecyclePhase:
        with self._lock:
            return self._phase

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def request_stop(
        self,
        reason: str = "shutdown requested",
        *,
        signum: int | None = None,
    ) -> None:
        """Idempotently request graceful shutdown from any normal thread context."""
        interrupt_cb: Callable[[], None] | None = None
        with self._lock:
            if signum is not None and self._signal_received is None:
                self._signal_received = int(signum)
            if not self._stop_reason:
                self._stop_reason = reason
            if self._phase == LifecyclePhase.LOADING:
                interrupt_cb = self._interrupt_load_fn
        self._stop_event.set()
        if interrupt_cb is not None:
            try:
                interrupt_cb()
            except Exception as exc:
                logger.warning(f"interrupt_load_fn failed during shutdown: {exc}")

    def report_rank_death(self, reason: str) -> None:
        """Inject or propagate a mid-run peer rank death event."""
        with self._lock:
            if self._rank_death_reason is None:
                self._rank_death_reason = reason
        self._stop_event.set()

    def _set_phase(self, phase: LifecyclePhase) -> None:
        with self._lock:
            self._phase = phase

    def _start_signal_watcher(
        self,
    ) -> tuple[int, threading.Thread, list[tuple[signal.Signals, object]]] | None:
        """Install async-signal-safe pipe handlers and a normal-thread poll(2) wake watcher."""
        if (
            not self._config.install_signal_handlers
            or threading.current_thread() is not threading.main_thread()
        ):
            return None
        wake_r, wake_w = os.pipe()
        watcher_started = False
        try:
            for fd in (wake_r, wake_w):
                os.set_blocking(fd, False)
                os.set_inheritable(fd, False)
            self._pending_signal = None

            def _watch_signal_pipe() -> None:
                poller = select.poll()
                poller.register(wake_r, select.POLLIN | select.POLLHUP | select.POLLERR)
                try:
                    while True:
                        try:
                            if not poller.poll():
                                continue
                        except InterruptedError:
                            continue
                        except OSError:
                            return
                        eof = False
                        saw_sig = False
                        try:
                            while True:
                                chunk = os.read(wake_r, 64)
                                if not chunk:
                                    eof = True
                                    break
                                if b"\x01" in chunk:
                                    saw_sig = True
                                if b"\x02" in chunk:
                                    eof = True
                        except BlockingIOError:
                            pass
                        except OSError:
                            eof = True
                        if saw_sig and (sig := self._pending_signal) is not None:
                            try:
                                sig_name = signal.Signals(sig).name
                            except ValueError:
                                sig_name = f"signal {sig}"
                            self.request_stop(f"received {sig_name}", signum=sig)
                        if eof:
                            return
                finally:
                    with contextlib.suppress(OSError):
                        os.close(wake_r)

            watcher = threading.Thread(
                target=_watch_signal_pipe, name="trtllm-direct-grpc-sigwake", daemon=True
            )
            watcher.start()
            watcher_started = True

            def _handle_signal(signum: int, _frame: object) -> None:
                # Async-signal-safe only: no locks, no logging, no user callbacks.
                self._pending_signal = int(signum)
                try:
                    os.write(wake_w, b"\x01")
                except OSError:
                    pass

            saved: list[tuple[signal.Signals, object]] = []
            try:
                for sig in (signal.SIGTERM, signal.SIGINT):
                    prev: object = signal.getsignal(sig)
                    signal.signal(sig, _handle_signal)
                    saved.append((sig, prev))
            except BaseException:
                self._stop_signal_watcher((wake_w, watcher, saved))
                raise
            return wake_w, watcher, saved
        except BaseException:
            if not watcher_started:
                for fd in (wake_r, wake_w):
                    with contextlib.suppress(OSError):
                        os.close(fd)
            raise

    def _stop_signal_watcher(
        self,
        watcher: tuple[int, threading.Thread, list[tuple[signal.Signals, object]]] | None,
    ) -> None:
        if watcher is None:
            return
        wake_w, thread, saved = watcher
        for sig, prev in saved:
            if isinstance(prev, (int, signal.Handlers)) or callable(prev):
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, prev)
        # Close wake_w so the watcher thread observes EOF and closes wake_r in its own finally.
        with contextlib.suppress(OSError):
            os.write(wake_w, b"\x02")
        with contextlib.suppress(OSError):
            os.close(wake_w)
        thread.join(timeout=2.0)

    def _active_handoffs(self) -> int:
        if self._active_handoffs_fn is None:
            return 0
        try:
            return max(0, int(self._active_handoffs_fn()))
        except Exception as exc:
            logger.warning(f"active_handoffs_fn failed during drain: {exc}")
            return 0

    def stop(self, *, grace_ms: int | None = None) -> None:
        """Idempotently stop any attached server and mark the supervisor stopped."""
        self.request_stop("explicit stop")
        with self._lock:
            if self._stopped_once:
                return
            self._stopped_once = True
            server = self._server
        if server is not None:
            eff_grace = (
                int(grace_ms) if grace_ms is not None else max(0, int(self._config.drain_grace_ms))
            )
            try:
                server.stop(
                    grace_ms=eff_grace,
                    runtime_timeout_s=float(self._config.runtime_stop_timeout_s),
                )
            except Exception as exc:
                logger.warning(f"DirectRankLifecycleSupervisor server.stop failed: {exc}")
        with self._lock:
            if self._phase != LifecyclePhase.DEAD:
                self._phase = LifecyclePhase.STOPPED

    def _check_peer_health(self) -> str | None:
        with self._lock:
            if self._rank_death_reason is not None:
                return self._rank_death_reason
        if self._peer_health_fn is None:
            return None
        try:
            ok, msg = self._peer_health_fn()
        except Exception as exc:
            return f"peer health probe raised: {exc}"
        return None if ok else (msg or "peer MPI rank died")

    def _detect_fatal(
        self, server: _SupervisedServerProto, dead_state: object, *, during_drain: bool = False
    ) -> tuple[str, bool] | None:
        if (rank_err := self._check_peer_health()) is not None:
            return rank_err, True
        is_dead = server.native_server.health_state == dead_state
        if not is_dead and server.runtime.is_alive:
            return None
        err = None if server.runtime.is_alive else server.runtime.run_error
        if during_drain:
            msg = (
                f"DirectRuntime exited during drain: {err}"
                if err is not None
                else "native server entered DEAD state during drain"
            )
        elif is_dead:
            msg = "native server entered DEAD state"
        else:
            msg = (
                f"DirectRuntime exited with error: {err}"
                if err is not None
                else "DirectRuntime exited unexpectedly"
            )
        return msg, False

    def _wait_drain_complete(
        self, server: _SupervisedServerProto, dead_state: object, deadline: float
    ) -> bool:
        step_s = max(0.005, min(0.05, float(self._config.poll_interval_s)))
        while time.monotonic() < deadline:
            if self._detect_fatal(server, dead_state) is not None:
                return False
            if server.total_inflight_handles == 0 and self._active_handoffs() == 0:
                return True
            time.sleep(min(step_s, max(0.001, deadline - time.monotonic())))
        return server.total_inflight_handles == 0 and self._active_handoffs() == 0

    def _abort_fatal(
        self,
        server: _SupervisedServerProto,
        reason: str,
        metrics_ms: Mapping[str, float],
        *,
        is_rank_death: bool,
    ) -> LifecycleExitReport:
        self._set_phase(LifecyclePhase.DEAD)
        for label, cb in (
            ("Adapter handle_fatal_error", server.adapter.handle_fatal_error),
            ("Server enter_dead", server.enter_dead),
            ("on_rank_death callback", self._on_rank_death if is_rank_death else None),
        ):
            if cb is not None:
                try:
                    cb(reason)
                except Exception as exc:
                    logger.warning(f"{label} failed during teardown: {exc}")
        with self._lock:
            self._stopped_once = True
            sig = self._signal_received
        server.stop(
            grace_ms=max(1, int(self._config.fatal_flush_ms)),
            runtime_timeout_s=float(self._config.runtime_stop_timeout_s),
        )
        return LifecycleExitReport(
            phase=LifecyclePhase.DEAD,
            exit_code=EXIT_RANK_DEAD if is_rank_death else EXIT_ENGINE_DEAD,
            reason=reason,
            startup_metrics_ms=dict(metrics_ms),
            rank_death_detected=is_rank_death,
            signal_received=sig,
        )

    def run(
        self, build_server: Callable[[], _SupervisedServerProto], *, dead_state: object
    ) -> LifecycleExitReport:
        """Execute full rank-0 lifecycle: signals -> load -> barrier -> serve -> drain/fault exit."""
        t_start = time.monotonic()
        metrics_ms: dict[str, float] = {}
        server: _SupervisedServerProto | None = None
        signal_watcher = self._start_signal_watcher()
        try:
            self._set_phase(LifecyclePhase.LOADING)
            if self._stop_event.is_set():
                return self._make_signal_or_stop_report(metrics_ms, "stopped before load")

            t_load0 = time.monotonic()
            try:
                server = build_server()
            except KeyboardInterrupt:
                self.request_stop("interrupted during load", signum=int(signal.SIGINT))
                return self._make_signal_or_stop_report(metrics_ms, "interrupted during load")
            except BaseException as exc:
                if self._stop_event.is_set():
                    return self._make_signal_or_stop_report(
                        metrics_ms, f"aborted during load: {exc}"
                    )
                self._set_phase(LifecyclePhase.DEAD)
                return LifecycleExitReport(
                    LifecyclePhase.DEAD,
                    EXIT_LOAD_FAILED,
                    f"worker/server load failed: {exc}",
                    metrics_ms,
                )
            metrics_ms["load_ms"] = (time.monotonic() - t_load0) * 1000.0
            with self._lock:
                self._server = server

            if self._stop_event.is_set():
                self.stop(grace_ms=0)
                return self._make_signal_or_stop_report(metrics_ms, "stopped during load")

            if self._barrier_fn is not None:
                t_bar0 = time.monotonic()
                try:
                    self._barrier_fn()
                except BaseException as exc:
                    self._set_phase(LifecyclePhase.DEAD)
                    self.stop(grace_ms=0)
                    return LifecycleExitReport(
                        LifecyclePhase.DEAD,
                        EXIT_RANK_DEAD,
                        f"multi-rank startup barrier failed: {exc}",
                        metrics_ms,
                        rank_death_detected=True,
                    )
                metrics_ms["barrier_ms"] = (time.monotonic() - t_bar0) * 1000.0

            if self._stop_event.is_set():
                self.stop(grace_ms=0)
                return self._make_signal_or_stop_report(metrics_ms, "stopped after barrier")

            t_srv0 = time.monotonic()
            server.start(mark_serving=True, startup_timeout_s=float(self._config.startup_timeout_s))
            metrics_ms["server_start_ms"] = (time.monotonic() - t_srv0) * 1000.0
            metrics_ms["total_ready_ms"] = (time.monotonic() - t_start) * 1000.0
            if callable(set_metrics := getattr(server.native_server, "set_startup_metrics", None)):
                set_metrics(metrics_ms)

            self._set_phase(LifecyclePhase.SERVING)
            if self._on_ready is not None:
                self._on_ready(server)

            poll_s = max(0.005, float(self._config.poll_interval_s))
            while True:
                if (fatal := self._detect_fatal(server, dead_state)) is not None:
                    return self._abort_fatal(server, fatal[0], metrics_ms, is_rank_death=fatal[1])
                if self._stop_event.wait(timeout=poll_s):
                    if (rank_err := self._check_peer_health()) is not None:
                        return self._abort_fatal(server, rank_err, metrics_ms, is_rank_death=True)
                    break

            self._set_phase(LifecyclePhase.DRAINING)
            drain_reason = self._stop_reason or "graceful shutdown"
            drain_grace_ms = max(0, int(self._config.drain_grace_ms))
            remaining_ms = drain_grace_ms
            if server.is_running and server.native_server.health_state != dead_state:
                server.enter_draining(drain_reason)
                drain_deadline = time.monotonic() + (drain_grace_ms / 1000.0)
                drained = self._wait_drain_complete(server, dead_state, drain_deadline)
                remaining_ms = max(0, int((drain_deadline - time.monotonic()) * 1000.0))
                if not drained and (
                    fatal := self._detect_fatal(server, dead_state, during_drain=True)
                ):
                    return self._abort_fatal(server, fatal[0], metrics_ms, is_rank_death=fatal[1])
            self.stop(grace_ms=remaining_ms)
            return self._make_signal_or_stop_report(metrics_ms, drain_reason)
        finally:
            try:
                if server is not None and server.is_running:
                    self.stop(grace_ms=0)
            finally:
                self._stop_signal_watcher(signal_watcher)

    def _make_signal_or_stop_report(
        self, metrics_ms: dict[str, float], default_reason: str
    ) -> LifecycleExitReport:
        with self._lock:
            sig = self._signal_received
            reason = self._stop_reason or default_reason
            if self._phase != LifecyclePhase.DEAD:
                self._phase = LifecyclePhase.STOPPED
            phase = self._phase
        return LifecycleExitReport(
            phase,
            (128 + sig) if sig is not None else EXIT_OK,
            reason,
            dict(metrics_ms),
            rank_death_detected=False,
            signal_received=sig,
        )
