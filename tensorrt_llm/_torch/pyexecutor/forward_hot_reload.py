# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit experimental hot reload at the executor's all-rank drain boundary.

No CUDA work runs on the RPC thread. Candidate hooks run on the inference
thread with its existing CUDA stream and inference communicator. The independent
control communicator only carries bounded point-to-point consensus messages.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import os
import pickle  # nosec B403 - private intra-group MPI control communicator
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from typing import Any, Callable

RESULT_HISTORY_SIZE = 128
CONTROL_HANDLER = "forward_hot_reload"
ADAPTER_ENV = "TLLM_FORWARD_HOT_RELOAD_ADAPTER"
# Host opt-in (default off): keep the prefix cache across installs of candidates
# that declare FORWARD_HOT_RELOAD_KV_COMPATIBLE = True.
KEEP_PREFIX_CACHE_ENV = "TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE"
STARTUP_ENV = (
    ADAPTER_ENV,
    "TLLM_FORWARD_HOT_RELOAD_STATELESS",
    "TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S",
    KEEP_PREFIX_CACHE_ENV,
)


def _logger():
    """The TensorRT-LLM logger, imported lazily (unit tests load this file standalone)."""
    from tensorrt_llm.logger import logger

    return logger


def _state_module():
    """``forward_hot_reload_state``, imported lazily (a seam for standalone unit tests)."""
    from . import forward_hot_reload_state

    return forward_hot_reload_state


def _kv_cache_manager_v2_type():
    """``KVCacheManagerV2``, imported lazily: only the keep-cache opt-in needs it."""
    from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    return KVCacheManagerV2


class _PhaseClock:
    """Wall-clock phases of one hot reload operation on this rank, logged when it ends."""

    def __init__(self):
        self.phases = OrderedDict()
        self._t0 = None
        self.marks = {}

    def start(self):
        self.phases.clear()
        self.marks.clear()
        self._t0 = time.monotonic()

    def add(self, name, seconds):
        self.phases[name] = self.phases.get(name, 0.0) + seconds

    def mark(self, name):
        self.marks[name] = time.monotonic()

    def since(self, name):
        start = self.marks.get(name)
        return None if start is None else time.monotonic() - start

    def phase(self, name):
        clock = self

        class _Phase:
            def __enter__(self):
                self.start = time.monotonic()

            def __exit__(self, *exc):
                clock.add(name, time.monotonic() - self.start)
                return False

        return _Phase()

    def report(self, label):
        total = None if self._t0 is None else time.monotonic() - self._t0
        parts = ", ".join(f"{name}={value:.2f}s" for name, value in self.phases.items())
        _logger().info(
            f"Forward hot reload profile [{label}]: total="
            f"{'?' if total is None else f'{total:.2f}'}s | {parts}"
        )
        return dict(self.phases, total=total)


class _ThreadLocalPhaseClock:
    """Thread-local per-safe-point phase clock so concurrent TP1 executors never collide."""

    def __init__(self):
        self._local = threading.local()

    def _current(self) -> _PhaseClock | None:
        return getattr(self._local, "clock", None)

    def bind(self, clock: _PhaseClock | None) -> _PhaseClock | None:
        previous = self._current()
        self._local.clock = clock
        return previous

    def start(self):
        clock = self._current()
        if clock is None:
            clock = _PhaseClock()
            self._local.clock = clock
        clock.start()

    def add(self, name, seconds):
        clock = self._current()
        if clock is not None:
            clock.add(name, seconds)

    @property
    def marks(self):
        clock = self._current()
        return {} if clock is None else clock.marks

    def mark(self, name):
        clock = self._current()
        if clock is not None:
            clock.mark(name)

    def since(self, name):
        clock = self._current()
        return None if clock is None else clock.since(name)

    def phase(self, name):
        clock = self._current()
        return nullcontext() if clock is None else clock.phase(name)

    def report(self, label):
        clock = self._current()
        return {} if clock is None else clock.report(label)


# Per-thread active phase clock; each safe point binds a fresh _PhaseClock and restores it in finally.
PHASES = _ThreadLocalPhaseClock()


def propagate_startup_environment(llm_args: Any, *, copy_args: bool = False) -> Any:
    """Carry host opt-in through worker arguments, including reused MPI pools."""
    if llm_args is None:
        return None
    overrides = dict(llm_args.env_overrides or {})
    added = False
    for name in STARTUP_ENV:
        if name not in overrides:
            overrides[name] = os.environ.get(name, "")
            added = True
    if copy_args:
        model_copy = getattr(llm_args, "model_copy", None)
        if callable(model_copy):
            return model_copy(update={"env_overrides": overrides})
        cloned = copy.copy(llm_args)
        cloned.env_overrides = overrides
        return cloned
    if added:
        llm_args.env_overrides = overrides
    return llm_args


class ReloadRejected(RuntimeError):
    """All ranks rejected a candidate before mutating the installed forward."""


class RankReloadProtocol:
    """Execute one operation concurrently on every drained executor thread."""

    def __init__(
        self, session, transport, fence: Callable, timeout_s: float = 300, transaction_id=None
    ):
        self.session = session
        self.transport = transport
        self.fence = fence
        self.timeout_s = timeout_s
        self.transaction_id = transaction_id

    def run(self, command: dict | None, *, deadline: float | None = None) -> dict:
        deadline = time.monotonic() + self.timeout_s if deadline is None else deadline
        is_root = getattr(self.transport, "rank", 0) == 0
        timings = {}

        def exchange(phase, value):
            start = time.monotonic()
            result = self.transport.exchange(phase, value, deadline)
            timings[phase] = time.monotonic() - start
            return result

        try:
            command = exchange("command", command)[0]
            if command is None:
                raise RuntimeError("stale forward hot reload control request (no pending command)")
            action = command["action"]
            owner = command.get("transaction_id")
            ownership_error = None
            if action == "hold":
                if self.transaction_id is not None or owner != command["operation_id"]:
                    ownership_error = "Invalid hold transaction"
            elif owner != self.transaction_id:
                ownership_error = "Hot reload transaction differs across ranks"
            ownership = exchange("ownership", ownership_error)
            if any(error is not None for error in ownership):
                raise RuntimeError(f"Hot reload ownership rejected: {ownership}")
            if action in ("hold", "release"):
                status = self.session.status()
                error = None
                if status["state"] != "READY":
                    error = "Session is not READY"
                if action == "release" and status["active_version"] != command["expected_version"]:
                    error = "Installed version differs from release version"
                if error is None and is_root and time.monotonic() > deadline:
                    error = "TimeoutError: Forward hot reload timed out"
                outcomes = exchange(action, dict(error=error, status=status))
                if any(item["error"] is not None for item in outcomes):
                    raise RuntimeError(f"Hot reload {action} rejected: {outcomes}")
                return dict(
                    operation_id=command["operation_id"],
                    transaction_id=owner,
                    state="HELD" if action == "hold" else "READY",
                    active_version=status["active_version"],
                    ranks=[item["status"] for item in outcomes],
                    timings=timings,
                )
            if action not in ("install", "restore"):
                raise ValueError("Unknown hot reload action")
            error = None
            descriptor = None
            try:
                with PHASES.phase("prepare"):
                    if command["action"] == "install":
                        descriptor = self.session.prepare(command["source"], command["sha256"])
                    else:
                        descriptor = self.session.prepare_restore()
            except BaseException as exc:
                # Trusted candidate code can raise SystemExit/KeyboardInterrupt;
                # every peer must still receive this rank's phase outcome.
                error = f"{type(exc).__name__}: {exc}"
            prepared = exchange(
                "prepare", dict(error=error, version=descriptor.version if descriptor else None)
            )
            errors = [
                dict(rank=i, error=item["error"])
                for i, item in enumerate(prepared)
                if item["error"] is not None
            ]
            versions = {item["version"] for item in prepared if item["error"] is None}
            if errors or len(versions) != 1:
                if self.session.status()["state"] == "PREPARING":
                    self.session.abort_prepare()
                exchange("abort", True)
                raise ReloadRejected(f"Hot reload prepare rejected: {errors}; versions={versions}")
            error = None
            pre_warmup_exchanged = False
            pre_warmup_failed = False
            control_transport_error: list[BaseException] = []

            def agree_pre_warmup():
                nonlocal pre_warmup_exchanged, pre_warmup_failed
                pre_warmup_exchanged = True
                pre_warmup_failed = True
                commit_entry = getattr(self.session, "commit_capture_entry", None)

                def decide_before_reply(values: list[Any]) -> list[Any]:
                    if callable(commit_entry) and all(item["error"] is None for item in values):
                        fence_err = commit_entry()
                        if fence_err is not None:
                            values = list(values)
                            values[0] = dict(error=fence_err)
                    return values

                set_hook = getattr(self.transport, "set_before_reply", None)
                if callable(set_hook):
                    set_hook("pre_warmup", decide_before_reply)
                try:
                    pre = exchange("pre_warmup", dict(error=None))
                finally:
                    if callable(set_hook):
                        set_hook("pre_warmup", None)
                pre_errors = [
                    dict(rank=i, error=item["error"])
                    for i, item in enumerate(pre)
                    if item["error"] is not None
                ]
                if pre_errors:
                    raise RuntimeError(
                        f"Hot reload installation failed before warmup: {pre_errors}"
                    )
                pre_warmup_failed = False

            def keep_cache_exchange(phase: str, value: Any) -> list[Any]:
                try:
                    return exchange(phase, value)
                except BaseException as transport_exc:
                    control_transport_error.append(transport_exc)
                    raise

            adapter = getattr(self.session, "_adapter", None)
            set_control_allgather = getattr(adapter, "set_control_allgather", None)
            if callable(set_control_allgather):
                set_control_allgather(keep_cache_exchange)
            try:
                with PHASES.phase("install"):
                    self.session.install(before_warmup=agree_pre_warmup)
            except BaseException as exc:
                # Trusted candidate code can raise SystemExit/KeyboardInterrupt;
                # every peer must still receive this rank's phase outcome.
                error = f"{type(exc).__name__}: {exc}"
            finally:
                if callable(set_control_allgather):
                    set_control_allgather(None)
            if control_transport_error:
                raise control_transport_error[0]
            if not pre_warmup_exchanged:
                pre = exchange("pre_warmup", dict(error=error))
                pre_errors = [
                    dict(rank=i, error=item["error"])
                    for i, item in enumerate(pre)
                    if item["error"] is not None
                ]
                raise RuntimeError(f"Hot reload installation failed before warmup: {pre_errors}")
            if pre_warmup_failed:
                raise RuntimeError(error)
            if error is None and is_root and time.monotonic() > deadline:
                error = "TimeoutError: Forward hot reload timed out"
            installed = exchange("install", dict(error=error, status=self.session.status()))
            errors = [
                dict(rank=i, error=item["error"])
                for i, item in enumerate(installed)
                if item["error"] is not None
            ]
            if errors:
                raise RuntimeError(f"Hot reload installation failed: {errors}")
            # Every participant has the same installed version before any rank
            # advertises READY. Admission stays shut through the final exchange.
            self.session.publish_ready()
            statuses = exchange("ready", self.session.status())
            return dict(
                operation_id=command["operation_id"],
                sha256=command.get("sha256"),
                ranks=statuses,
                active_version=statuses[0]["active_version"],
                state="HELD" if owner else "READY",
                transaction_id=owner,
                timings=timings,
            )
        except ReloadRejected:
            raise
        except BaseException as error:
            # Closable only if READY or PREPARING: then no rank is mutating, as on a host fence.
            self.session.fail(error, release_on_close=True)
            self.fence(error)
            raise


# Extra time a peer waits for rank 0's broadcast beyond the shared deadline.
_PEER_GRACE_S = 5.0
# Dedicated point-to-point MPI tags so abort wakeups can never collide with normal phase replies.
_TAG_REQUEST = 0
_TAG_REPLY = 1
_TAG_ABORT = 2

# Module-level retention for posted MPI requests and payload buffers. Slots are reserved in
# _PENDING_MPI_REQUESTS *before* Isend/Irecv so storing the returned request allocates nothing
# and cannot drop a live buffer even under MemoryError or transport GC.
_PENDING_MPI_REQUESTS_LOCK = threading.Lock()
_PENDING_MPI_REQUESTS: list[list[Any]] = []


def _test_mpi_request(req: Any, buffer_mode: bool) -> bool:
    tested = req.Test() if buffer_mode else req.test()
    return bool(tested[0] if isinstance(tested, tuple) else tested)


def _reserve_pending_slots(count: int, payload: Any, buffer_mode: bool) -> list[list[Any]]:
    """Preallocate global retention slots before posting any MPI request.

    Each slot is ``[req, payload, buffer_mode, handed_off]``. While ``handed_off``
    is False, the posting thread owns polling; setting ``handed_off = True`` hands
    the live request to ``_reap_pending_mpi_requests()`` with zero heap allocation.
    """
    slots: list[list[Any]] = [[None, payload, buffer_mode, False] for _ in range(count)]
    with _PENDING_MPI_REQUESTS_LOCK:
        _PENDING_MPI_REQUESTS.extend(slots)
    return slots


def _release_empty_slots(slots: list[list[Any]]) -> None:
    """Clear payload references on slots that never received an MPI request."""
    for slot in slots:
        if slot[0] is None:
            slot[1] = None
            slot[3] = True


def _cancel_pending_slots(slots: list[list[Any]], *, cancel: bool = True) -> None:
    """Hand off still-live requests in already-rooted global slots without allocating."""
    for slot in slots:
        if slot[3]:
            continue
        req = slot[0]
        if req is None:
            slot[1] = None
            slot[3] = True
            continue
        try:
            if cancel:
                try:
                    cancel_fn = getattr(req, "Cancel", None) or getattr(req, "cancel", None)
                    if callable(cancel_fn):
                        cancel_fn()
                except BaseException:
                    pass
            try:
                if _test_mpi_request(req, slot[2]):
                    slot[0] = None
                    slot[1] = None
            except BaseException:
                pass
        finally:
            slot[3] = True


def _reap_pending_mpi_requests() -> None:
    """Release handed-off MPI requests/buffers only after a non-blocking completion check succeeds."""
    with _PENDING_MPI_REQUESTS_LOCK:
        if not _PENDING_MPI_REQUESTS:
            return
        still_pending: list[list[Any]] = []
        for slot in _PENDING_MPI_REQUESTS:
            req = slot[0]
            if req is None:
                if slot[3]:
                    slot[1] = None
                else:
                    still_pending.append(slot)
                continue
            if not slot[3]:
                still_pending.append(slot)
                continue
            try:
                completed = _test_mpi_request(req, slot[2])
            except Exception:
                completed = False
            if completed:
                slot[0] = None
                slot[1] = None
            else:
                still_pending.append(slot)
        _PENDING_MPI_REQUESTS[:] = still_pending


class MPIControlTransport:
    """Bounded single-frame point-to-point exchanges without sharing inference MPI traffic."""

    def __init__(self, comm, rank: int, world_size: int, operation_id: str):
        self.comm, self.rank, self.world_size = comm, rank, world_size
        self.operation_id = operation_id
        self._buffer_mode = (
            comm is not None
            and callable(getattr(comm, "Isend", None))
            and callable(getattr(comm, "Irecv", None))
            and callable(getattr(comm, "Iprobe", None))
        )
        self._mpi = None
        if self._buffer_mode:
            from mpi4py import MPI

            self._mpi = MPI
        self._before_reply_hooks: dict[str, Callable[[list[Any]], list[Any]]] = {}
        _reap_pending_mpi_requests()

    def set_before_reply(self, phase: str, hook: Callable[[list[Any]], list[Any]] | None) -> None:
        if hook is None:
            self._before_reply_hooks.pop(phase, None)
        else:
            self._before_reply_hooks[phase] = hook

    @staticmethod
    def _pause(deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        time.sleep(0.001)

    def _probe(self, source: int, tag: int) -> tuple[bool, Any]:
        if self._buffer_mode:
            status = self._mpi.Status()
            return bool(self.comm.Iprobe(source=source, tag=tag, status=status)), status
        return bool(self.comm.iprobe(source=source, tag=tag)), None

    def _serialize(self, value: Any) -> Any:
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL) if self._buffer_mode else value

    def _raw_post_send(self, payload: Any, rank: int, tag: int) -> Any:
        if self._buffer_mode:
            return self.comm.Isend([payload, self._mpi.BYTE], dest=rank, tag=tag)
        return self.comm.isend(payload, dest=rank, tag=tag)

    def _consume_abort_frame(self, status: Any, deadline: float) -> None:
        """Consume a probed _TAG_ABORT frame directly (no second probe) and fail closed."""
        try:
            message = self._recv_ready(0, _TAG_ABORT, status, deadline, check_abort=False)
        except BaseException as exc:
            raise RuntimeError(
                f"Forward hot reload control abort receive failed: {type(exc).__name__}: {exc}"
            ) from exc
        if (
            isinstance(message, dict)
            and message.get("operation_id") == self.operation_id
            and message.get("phase") == "__abort__"
        ):
            raise RuntimeError(
                "Stale or divergent forward hot reload control message (aborted by rank 0)"
            )
        raise RuntimeError("Stale or malformed forward hot reload control abort message")

    def _recv_ready(
        self, rank: int, tag: int, status: Any, deadline: float, *, check_abort: bool
    ) -> Any:
        if self._buffer_mode:
            count = status.Get_count(self._mpi.BYTE)
            buf = bytearray(count)
            # Reserve global ownership slot *before* Irecv so no post-post allocation can lose it.
            slots = _reserve_pending_slots(1, buf, True)
            try:
                slots[0][0] = self.comm.Irecv([buf, self._mpi.BYTE], source=rank, tag=tag)
            except BaseException:
                _release_empty_slots(slots)
                raise
            self._wait_slots(slots, deadline, check_abort=check_abort)
            return pickle.loads(buf)  # nosec B301 - private intra-group MPI control comm
        return self.comm.recv(source=rank, tag=tag)

    def _poll_slots_once(self, slots: list[list[Any]]) -> int:
        pending_count = 0
        for slot in slots:
            req = slot[0]
            if req is None:
                continue
            if _test_mpi_request(req, slot[2]):
                slot[0] = None
                slot[1] = None
                slot[3] = True
            else:
                pending_count += 1
        return pending_count

    def _wait_slots(
        self, slots: list[list[Any]], deadline: float, *, check_abort: bool = False
    ) -> None:
        try:
            while True:
                if self._poll_slots_once(slots) == 0:
                    return
                if check_abort and self.rank != 0:
                    has_abort, status = self._probe(0, _TAG_ABORT)
                    if has_abort:
                        _cancel_pending_slots(slots, cancel=True)
                        self._consume_abort_frame(status, deadline)
                if time.monotonic() >= deadline:
                    # One final non-blocking check so an already-delivered broadcast does not
                    # falsely time out after peers already received approval.
                    if self._poll_slots_once(slots) == 0:
                        return
                    raise TimeoutError("Forward hot reload control coordination timed out")
                time.sleep(0.001)
        except BaseException:
            _cancel_pending_slots(slots, cancel=True)
            raise

    def _send(self, value, rank, tag, deadline):
        if self.rank == 0 and time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        payload = self._serialize(value)
        slots = _reserve_pending_slots(1, payload, self._buffer_mode)
        try:
            slots[0][0] = self._raw_post_send(payload, rank, tag)
        except BaseException:
            _release_empty_slots(slots)
            raise
        self._wait_slots(slots, deadline, check_abort=(self.rank != 0 and tag == _TAG_REQUEST))

    def _broadcast_abort(self) -> None:
        """Notify peers on dedicated _TAG_ABORT without self-cancelling the posted notifications."""
        abort = dict(operation_id=self.operation_id, phase="__abort__", value=None)
        payload = self._serialize(abort)
        slots = _reserve_pending_slots(self.world_size - 1, payload, self._buffer_mode)
        try:
            for idx, peer in enumerate(range(1, self.world_size)):
                try:
                    slots[idx][0] = self._raw_post_send(payload, peer, _TAG_ABORT)
                except Exception:
                    pass
        finally:
            _cancel_pending_slots(slots, cancel=False)

    def _recv(self, rank, tag, phase, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        while True:
            ready, status = self._probe(rank, tag)
            if ready:
                break
            if self.rank != 0 and tag == _TAG_REPLY:
                has_abort, abort_status = self._probe(0, _TAG_ABORT)
                if has_abort:
                    self._consume_abort_frame(abort_status, deadline)
            self._pause(deadline)
        message = self._recv_ready(
            rank,
            tag,
            status,
            deadline,
            check_abort=(self.rank != 0 and tag == _TAG_REPLY),
        )
        if message["operation_id"] != self.operation_id:
            raise RuntimeError("Stale or divergent forward hot reload control message")
        if message["phase"] != phase:
            if self.rank == 0:
                # Notify peers on dedicated _TAG_ABORT so valid _TAG_REPLY frames never collide.
                self._broadcast_abort()
            raise RuntimeError("Stale or divergent forward hot reload control message")
        return message["value"]

    def exchange(self, phase, value, deadline):
        _reap_pending_mpi_requests()
        before_reply = self._before_reply_hooks.get(phase)
        message = dict(operation_id=self.operation_id, phase=phase, value=value)
        if self.world_size == 1:
            if time.monotonic() >= deadline:
                raise TimeoutError("Forward hot reload control coordination timed out")
            values = [value]
            return before_reply(values) if before_reply is not None else values
        if self.rank:
            self._send(message, 0, _TAG_REQUEST, deadline)
            # Rank 0's broadcast is never acked: wait a little longer so rank 0 always gives up first.
            return self._recv(0, _TAG_REPLY, phase, deadline + _PEER_GRACE_S)
        values = [value]
        for rank in range(1, self.world_size):
            values.append(self._recv(rank, _TAG_REQUEST, phase, deadline))
        if time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        if before_reply is not None:
            values = before_reply(values)
        message["value"] = values
        # Serialize once and reserve global ownership slots *before* posting to any peer.
        payload = self._serialize(message)
        slots = _reserve_pending_slots(self.world_size - 1, payload, self._buffer_mode)
        try:
            for idx, rank in enumerate(range(1, self.world_size)):
                slots[idx][0] = self._raw_post_send(payload, rank, _TAG_REPLY)
        except BaseException:
            _cancel_pending_slots(slots, cancel=True)
            raise
        self._wait_slots(slots, deadline)
        return values

    def gather(self, phase: str, value: Any, deadline: float) -> list[Any] | None:
        if self.world_size <= 1:
            return [value]
        message = dict(operation_id=self.operation_id, phase=phase, value=value)
        if self.rank:
            self._send(message, 0, 0, deadline)
            return None
        values = [value]
        for rank in range(1, self.world_size):
            values.append(self._recv(rank, 0, phase, deadline))
        return values


class DecoderAdapter:
    """Built-in eager decoder and decode-graph lifecycle.

    Request state is reset by the owners that hold it: every forward-state owner
    reachable from the core (``forward_state_owners``), found at each reset, so
    the model declares nothing. A core with no owner needs the host's explicit
    statement that it keeps no state across steps (TLLM_FORWARD_HOT_RELOAD_STATELESS=1).
    Each optional feature is accepted on its own precondition: a PD transceiver
    with the idle contract, speculation drafted inside the target by a spec
    worker with a reset hook, and recurrent KV managers with a reset hook.
    Weights, derived weights and existing KV storage remain in place throughout
    recapture. PD installations require a held multi-endpoint transaction at
    the controller.
    """

    def __init__(self, executor):
        self.executor = executor
        self.engine = executor.model_engine
        self.core = getattr(self.engine.model, "model", None)
        if self.core is None:
            raise ValueError("Forward hot reload needs the core at model_engine.model.model")
        value = os.environ.get(KEEP_PREFIX_CACHE_ENV, "")
        if value not in ("", "0", "1"):
            raise ValueError(f"{KEEP_PREFIX_CACHE_ENV} must be 0 or 1")
        self._keep_cache_enabled = value == "1"
        # Per-install decision, made in begin_install on every rank alike.
        self._keep_cache_manager = None
        # A scope start failure, raised at the arm allgather every rank reaches.
        self._keep_cache_error = None
        self._install_report = None
        self._control_allgather = None

    def check_supported(self):
        executor, engine = self.executor, self.engine
        args = executor.llm_args
        owners = self._model_state_owners()
        base_reset = _state_module().ResettableForwardState.reset_forward_hot_reload_state
        for owner in owners:
            hook = getattr(type(owner), "reset_forward_hot_reload_state", None)
            if not callable(hook) or hook is base_reset:
                raise ValueError(
                    f"Forward state owner {type(owner).__name__} does not implement "
                    "reset_forward_hot_reload_state"
                )
        if owners:
            _logger().info(
                "Forward hot reload state owners: "
                + ", ".join(sorted({type(owner).__name__ for owner in owners}))
            )
        elif os.environ.get("TLLM_FORWARD_HOT_RELOAD_STATELESS") != "1":
            raise ValueError(
                "Forward hot reload found no forward-state owner on the core: implement "
                "reset_forward_hot_reload_state on the modules that keep request state "
                "(constructed by the end of startup warmup), or set "
                "TLLM_FORWARD_HOT_RELOAD_STATELESS=1 if the core keeps no request state "
                "across steps"
            )
        if getattr(args, "torch_compile_config", None) is not None:
            raise ValueError("Forward hot reload does not support torch.compile")
        if getattr(engine, "_torch_compile_backend", None) is not None:
            raise ValueError("Forward hot reload requires an eager core")
        if getattr(executor, "drafter", None):
            raise ValueError("Forward hot reload does not support a separate drafter")
        self._check_speculation()
        prefill = getattr(args, "prefill_cuda_graph_backend", None)
        if prefill is not None and str(getattr(prefill, "value", prefill)).lower() not in (
            "disabled",
            "none",
            "",
        ):
            raise ValueError("Forward hot reload supports ordinary decode graphs only")
        transceiver = getattr(executor, "kv_cache_transceiver", None)
        if transceiver is not None and not callable(
            getattr(transceiver, "is_forward_hot_reload_idle", None)
        ):
            raise ValueError("PD transceiver lacks the hot reload idle contract")
        for name in (
            "kv_connector_manager",
            "draft_model_engine",
            "dwdp_manager",
            "dense_dwdp_manager",
        ):
            if getattr(executor, name, None) is not None:
                raise ValueError(f"Forward hot reload does not support {name}")
        if getattr(args, "lora_config", None) is not None:
            raise ValueError("Forward hot reload does not support lora_config")
        # ModelEngine builds only decoder runners (encoder-decoder adds a cross KV
        # manager, refused below); an engine without one is not supported.
        if getattr(engine, "_runner", None) is None:
            raise ValueError("Forward hot reload requires an ordinary decoder runner")
        for kind, manager in executor.resource_manager.resource_managers.items():
            # Runtime initialization keeps draft/cross KV entries with None
            # when those pools are disabled. Only live owners carry state.
            if manager is None:
                continue
            resource = getattr(kind, "value", kind)
            if resource not in ("KV_CACHE_MANAGER", "SEQ_SLOT_MANAGER"):
                raise ValueError(f"Forward hot reload does not handle resource {resource}")
            if (
                getattr(manager, "keeps_recurrent_state", False)
                or getattr(manager, "is_linear_attention", False)
                or getattr(manager, "linear_attention_metadata", None) is not None
            ) and not callable(getattr(manager, "reset_forward_hot_reload_state", None)):
                raise ValueError("recurrent request state requires an owner reset hook")
            if getattr(manager, "_guard_page_value", None) is not None:
                raise ValueError("Forward hot reload does not support reserved KV guard pages")
        if self.core is not engine.model.model:
            raise ValueError("Forward hot reload core path model.model changed")
        modules = self.core.modules() if hasattr(self.core, "modules") else (self.core,)
        for module in modules:
            if hasattr(module, "_orig_mod") or hasattr(
                getattr(module, "forward", None), "_torchdynamo_orig_callable"
            ):
                raise ValueError("Compiled submodules require a custom adapter")

    def _resolve_spec_worker(self):
        getter = getattr(self.engine, "_get_spec_worker", None)
        if callable(getter):
            worker = getter()
            if worker is not None:
                return worker
        return getattr(self.engine.model, "spec_worker", None)

    def _model_state_owners(self):
        """Forward-state owners of the core; resource managers and the spec worker reset separately."""
        exclude = [
            m for m in self.executor.resource_manager.resource_managers.values() if m is not None
        ]
        worker = self._resolve_spec_worker()
        if worker is not None:
            exclude.append(worker)
        with PHASES.phase("owner_discovery"):
            return _state_module().forward_state_owners(self.core, exclude=exclude)

    def _check_speculation(self):
        # One-engine speculation whose drafter is embedded in the target and
        # whose spec worker owns a drained-state reset hook
        # (``reset_forward_hot_reload_state``; e.g. DSpark's DSv4DSparkWorker).
        # The worker sits outside the swapped core. Any separate drafter
        # engine, draft KV pool or spec resource manager is still refused by
        # the generic checks.
        for config in (
            getattr(self.engine, "spec_config", None),
            getattr(self.executor.llm_args, "speculative_config", None),
        ):
            if config is None:
                continue
            if getattr(config, "draft_is_embedded_in_target", False) is not True:
                raise ValueError(
                    "Forward hot reload supports only speculation drafted inside the target"
                )
        worker = self._resolve_spec_worker()
        if worker is None:
            for config in (
                getattr(self.engine, "spec_config", None),
                getattr(self.executor.llm_args, "speculative_config", None),
            ):
                if config is not None and getattr(config, "spec_dec_mode", None) is not None:
                    raise ValueError(
                        "Forward hot reload with embedded speculation requires a resolved spec worker"
                    )
        if worker is not None and not callable(
            getattr(worker, "reset_forward_hot_reload_state", None)
        ):
            raise ValueError(
                "Forward hot reload with speculation requires a spec worker that "
                "implements reset_forward_hot_reload_state"
            )

    def install_report(self):
        """KV cache outcome of the last install; None while the opt-in is off."""
        return None if self._install_report is None else dict(self._install_report)

    def _forward_allgather(self):
        dist = getattr(self.executor, "dist", None)
        if dist is None or getattr(dist, "world_size", 1) <= 1:
            return None
        return dist.allgather

    def _keep_cache_blocker(self, kv_compatible):
        """Why this install cannot keep the prefix cache on this rank, or None."""
        if not kv_compatible:
            return "candidate does not declare FORWARD_HOT_RELOAD_KV_COMPATIBLE = True"
        manager = getattr(self.executor, "kv_cache_manager", None)
        if not isinstance(manager, _kv_cache_manager_v2_type()):
            return "KV cache manager is not KVCacheManagerV2"
        if getattr(self.executor, "enable_joint_kv_cache_reuse", False) or (
            getattr(self.executor, "draft_kv_cache_manager", None) is not None
        ):
            return "a separate draft KV cache is not covered"
        if getattr(self.executor, "kv_cache_transceiver", None) is not None:
            return "disaggregated KV transceiver requires prefix cache reset on install/restore"
        if getattr(self.engine, "route_capture", None) is not None:
            return (
                "route capture requires full prefix reset so cached routed_experts cannot go stale"
            )
        if not callable(getattr(self.engine, "warmup_without_kv_cleanup", None)):
            return "engine lacks warmup_without_kv_cleanup"
        return manager.forward_hot_reload_keep_cache_support()

    def begin_install(self, *, kv_compatible):
        """Decide, identically on every rank, whether this install keeps the prefix cache.

        Off by default: without the host opt-in nothing here runs a collective
        and install behaves exactly as before (full reset and pool scrub).
        """
        self._keep_cache_manager = None
        if not self._keep_cache_enabled:
            self._install_report = None
            return
        with PHASES.phase("install.begin_install"):
            self._plan_keep_cache(kv_compatible)

    def set_control_allgather(self, exchange: Callable[[str, Any], list[Any]] | None) -> None:
        """Bind/unbind the deadline-aware control exchange for keep-cache votes."""
        self._control_allgather = exchange

    def _keep_cache_allgather(self, phase: str) -> Callable[[Any], list[Any]] | None:
        control_exchange = getattr(self, "_control_allgather", None)
        if control_exchange is not None:
            return lambda value: control_exchange(phase, value)
        return self._forward_allgather()

    def _plan_keep_cache(self, kv_compatible):
        # Reset report before voting so an exchange failure never exposes a prior install's outcome.
        self._install_report = dict(prefix_cache="planned", reason=None)
        # Every rank must reach the allgather, even one whose check raises.
        try:
            reason = self._keep_cache_blocker(kv_compatible)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
        allgather = self._keep_cache_allgather("keep_cache_plan")
        if allgather is not None:
            reasons = list(allgather(reason))
            blocked = {rank: item for rank, item in enumerate(reasons) if item is not None}
            if blocked:
                reason = f"blocked on rank(s) {blocked}"
        if reason is None:
            self._keep_cache_manager = self.executor.kv_cache_manager
        self._install_report = dict(prefix_cache="planned", reason=reason)
        _logger().info(f"Forward hot reload KV cache plan: {self._install_report}")

    def retire_graphs(self):
        self._keep_cache_error = None
        if self._keep_cache_manager is not None:
            # Record the retired padding dummies' pages as they are freed.
            try:
                self._keep_cache_manager.begin_forward_hot_reload_keep_cache()
            except Exception as error:
                self._keep_cache_error = f"{type(error).__name__}: {error}"
        with PHASES.phase("install.retire_graphs"):
            self._retire_graphs()
        PHASES.mark("retired")

    def _retire_graphs(self):
        self.executor._synchronize_forward_hot_reload()
        runner = getattr(self.engine, "cuda_graph_runner", None)
        dummy_requests, managers = [], []
        if runner is not None:
            # clear() drops these references for resource-manager replacement;
            # here the pools persist, so retain the exact allocation owners.
            dummy_requests = [
                request for cache in runner._padding_dummy_caches() for request in cache.values()
            ]
            managers = runner._padding_dummy_managers(self.executor.resource_manager)
        self.engine._release_model_owned_cuda_graphs()
        self.engine._release_cuda_graphs()
        # No executable graph may still refer to a dummy before its KV/slots
        # are returned to the retained resource managers.
        for request in dummy_requests:
            for manager in managers:
                manager.free_resources(request)

    def note_install_step(self, step):
        # The session marks the end of the previous candidate's cleanup ("cleaned") and of the bind ("bound").
        PHASES.mark(step)

    def _note_candidate_hooks(self):
        # Between graph retirement and the first reset the session runs the previous
        # candidate's cleanup, binds the new forward and runs the candidate's prepare.
        elapsed = PHASES.since("retired")
        if elapsed is not None:
            PHASES.add("install.candidate_cleanup_bind_prepare", elapsed)
            retired, cleaned, bound = (PHASES.marks.get(k) for k in ("retired", "cleaned", "bound"))
            if cleaned is not None and bound is not None:
                PHASES.add("install.previous_candidate_cleanup", cleaned - retired)
                PHASES.add("install.bind", bound - cleaned)
                PHASES.add("install.candidate_prepare", time.monotonic() - bound)
            for key in ("retired", "cleaned", "bound"):
                PHASES.marks.pop(key, None)

    def _restore_remote_tail_adp(self) -> None:
        """Restore execution-only idle rows for remote-tail attention-DP workers."""
        if getattr(self.executor, "_enable_remote_tail_adp", False):
            self.executor._initialize_remote_tail_adp()
            runner = getattr(self.engine, "cuda_graph_runner", None)
            dummies = getattr(runner, "padding_dummy_requests", None)
            if isinstance(dummies, dict) and 0 not in dummies:
                raise RuntimeError(
                    "Remote-tail attention-DP idle rows were not restored after hot reload"
                )

    def _keep_cache_min_blocks_and_long_floor(self, manager) -> tuple[int, int]:
        """Return (min_blocks, long_seq_min_tokens) for bounded cold-LRU warmup/capture."""
        runner = getattr(self.engine, "cuda_graph_runner", None)
        graph_sizes = (
            getattr(self.engine, "cuda_graph_batch_sizes", ())
            if runner is not None and getattr(runner, "enabled", False)
            else ()
        )
        max_graph_bs = max((int(bs) for bs in graph_sizes), default=0)
        spec_cfg = getattr(self.engine, "spec_config", None)
        max_draft = int(getattr(spec_cfg, "max_draft_len", 0) or 0)
        per_draft_variants = 2 if getattr(spec_cfg, "confidence_cost_table_path", None) else 1
        remote_tail_dummies = (
            (max_draft + 1) * per_draft_variants
            if getattr(self.executor, "_enable_remote_tail_adp", False)
            else per_draft_variants
        )
        min_reqs = max(1, max_graph_bs, remote_tail_dummies)
        tokens_per_block = max(int(getattr(manager, "tokens_per_block", 128) or 128), 1)
        extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
        beam_width = max(int(getattr(self.executor, "max_beam_width", 1) or 1), 1)
        capacity = max(1 + max_draft, 1) + extra + max_draft
        per_req_blocks = ((capacity + tokens_per_block - 1) // tokens_per_block) * beam_width
        min_blocks = min_reqs * per_req_blocks

        # When short/long CUDA graph families are split by short_long_seq_len_threshold,
        # reserve the bounded extra blocks needed by the single longest warmup row so
        # keep-cache reload preserves the long-sequence graph key on a full prefix cache.
        threshold = (
            getattr(runner, "short_long_seq_len_threshold", None) if runner is not None else None
        )
        long_seq_min_tokens = 0
        if isinstance(threshold, int) and threshold > 0 and max_graph_bs > 0:
            long_seq_min_tokens = threshold + 1
            long_cap = long_seq_min_tokens + extra + max_draft
            prompt_blocks = max(long_cap - 1, 0) // tokens_per_block
            tail_tokens = long_cap - prompt_blocks * tokens_per_block
            tail_blocks = ((tail_tokens + tokens_per_block - 1) // tokens_per_block) * beam_width
            long_row_blocks = prompt_blocks + tail_blocks
            min_blocks += max(long_row_blocks - per_req_blocks, 0)
        return min_blocks, long_seq_min_tokens

    def _execution_stream_context(self):
        """Run reload warmup/scrub on executor.execution_stream like startup warmup."""
        stream = getattr(self.executor, "execution_stream", None)
        if stream is None:
            return nullcontext()
        import torch

        if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
            return nullcontext()

        class _StreamOrder:
            def __enter__(self):
                stream.wait_stream(torch.cuda.current_stream())
                self._ctx = torch.cuda.stream(stream)
                return self._ctx.__enter__()

            def __exit__(self, exc_type, exc, tb):
                try:
                    return self._ctx.__exit__(exc_type, exc, tb)
                finally:
                    torch.cuda.current_stream().wait_stream(stream)

        return _StreamOrder()

    def _run_counted_warmup(self, warmup_fn: Callable[[Any], Any]) -> int:
        core = self.core
        has_core_forward = "forward" in getattr(core, "__dict__", {})
        original_core_attr = core.__dict__["forward"] if has_core_forward else None
        target = core.forward

        outer_model = getattr(self.engine, "model", None)
        wrap_outer = (
            outer_model is not None
            and outer_model is not core
            and callable(getattr(outer_model, "forward", None))
        )
        has_outer_forward = wrap_outer and "forward" in getattr(outer_model, "__dict__", {})
        original_outer_attr = outer_model.__dict__["forward"] if has_outer_forward else None
        outer_target = outer_model.forward if wrap_outer else None

        calls = 0
        core_depth = 0
        outer_depth = 0
        core_completed_in_step = False

        def counted_core(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls, core_depth, core_completed_in_step
            core_depth += 1
            try:
                result = target(*args, **kwargs)
            finally:
                core_depth -= 1
            if core_depth == 0:
                if outer_depth > 0:
                    core_completed_in_step = True
                else:
                    calls += 1
            return result

        def counted_outer(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls, outer_depth, core_completed_in_step
            is_top = outer_depth == 0
            if is_top:
                core_completed_in_step = False
            outer_depth += 1
            try:
                result = outer_target(*args, **kwargs)
            finally:
                outer_depth -= 1
            if is_top and core_completed_in_step:
                calls += 1
            return result

        core.forward = counted_core
        if wrap_outer:
            outer_model.forward = counted_outer
        try:
            warmup_fn(self.executor.resource_manager)
        finally:
            if wrap_outer:
                if has_outer_forward:
                    outer_model.forward = original_outer_attr
                else:
                    outer_model.__dict__.pop("forward", None)
            if has_core_forward:
                core.forward = original_core_attr
            else:
                core.__dict__.pop("forward", None)
        return calls

    def warmup_and_capture(self):
        manager = self._keep_cache_manager
        if manager is None:
            metrics = getattr(self.engine, "_metrics", None)
            cleanup_before = _metric(metrics, "kv_cache_cleanup_seconds")
            with PHASES.phase("install.warmup_and_capture"):
                with self._execution_stream_context():
                    forwards = self._run_counted_warmup(self.engine.warmup)
                    if forwards < 1:
                        raise RuntimeError(
                            "Forward hot reload warmup executed zero successful validation forwards"
                        )
                    self._restore_remote_tail_adp()
                self.executor._synchronize_forward_hot_reload()
            cleanup = _metric(metrics, "kv_cache_cleanup_seconds")
            if cleanup is not None:
                # The engine accumulates this metric over every warmup of the process.
                PHASES.add(
                    "install.warmup_and_capture.kv_zero_fill", cleanup - (cleanup_before or 0.0)
                )
            return
        start = time.monotonic()
        try:
            allgather = self._keep_cache_allgather("keep_cache_arm")
            min_blocks = 0
            long_seq_min_tokens = 0
            if self._keep_cache_error is None:
                try:
                    min_blocks, long_seq_min_tokens = self._keep_cache_min_blocks_and_long_floor(
                        manager
                    )
                except Exception as error:
                    self._keep_cache_error = f"{type(error).__name__}: {error}"
            if self._keep_cache_error is not None:
                # Peers wait in their arm allgather; fail it on every rank.
                if allgather is not None:
                    allgather(self._keep_cache_error)
                raise RuntimeError(self._keep_cache_error)
            manager.arm_forward_hot_reload_keep_cache(
                allgather,
                min_blocks=min_blocks,
                long_seq_min_tokens=long_seq_min_tokens,
            )
            # Run warmup without the full-pool KV scrub; the keep-cache scope
            # zeroes only the dummy pages used during warmup and graph capture.
            with self._execution_stream_context():
                forwards = self._run_counted_warmup(self.engine.warmup_without_kv_cleanup)
                if forwards < 1:
                    raise RuntimeError(
                        "Keep-prefix-cache warmup executed zero successful validation forwards; "
                        "reclaimable KV slots are exhausted or every warmup shape failed"
                    )
                self._restore_remote_tail_adp()
        except BaseException:
            # The install fences; close the scope without zeroing so its error stays.
            self._keep_cache_manager = None
            self._install_report["prefix_cache"] = "failed"
            manager.end_forward_hot_reload_keep_cache(finish=False)
            raise
        finally:
            PHASES.add("install.warmup_and_capture", time.monotonic() - start)
        self._keep_cache_manager = None
        try:
            with self._execution_stream_context():
                report = manager.end_forward_hot_reload_keep_cache()
        except BaseException:
            self._install_report["prefix_cache"] = "failed"
            raise
        self._install_report.update(report, prefix_cache="kept")
        _logger().info(f"Forward hot reload KV cache result: {self._install_report}")
        self.executor._synchronize_forward_hot_reload()

    def reset_state(self):
        self._note_candidate_hooks()
        with PHASES.phase("install.reset_state"):
            self._reset_owned_state(clear_prefix_cache=self._keep_cache_manager is None)

    def reset_captured_state(self):
        # Warmup preallocates a graph padding dummy KV cache. Its allocation
        # must remain open, so native clear_reusable_blocks is illegal here.
        # Prefix reuse was already invalidated before capture, or deliberately
        # kept (TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE); only state mutated
        # by warmup needs another reset.
        with PHASES.phase("install.reset_captured_state"):
            self._reset_owned_state(clear_prefix_cache=False)

    def _reset_owned_state(self, *, clear_prefix_cache):
        import torch

        self.executor._synchronize_forward_hot_reload()
        # Captured model and recurrent pools may be inference tensors. Retain
        # their storage addresses while clearing them under PyTorch's required
        # inference context before and after graph capture.
        with torch.inference_mode():
            if clear_prefix_cache:
                with PHASES.phase("reset.prefix_cache"):
                    try:
                        self.executor.reset_prefix_cache()
                    except BaseException:
                        if self._install_report is not None:
                            self._install_report["prefix_cache"] = "failed"
                        raise
                if self._install_report is not None:
                    self._install_report["prefix_cache"] = "reset"
            route_capture = getattr(self.engine, "route_capture", None)
            if route_capture is not None:
                route_capture.reset_forward_hot_reload_state()
            with PHASES.phase("reset.managers"):
                for manager in self.executor.resource_manager.resource_managers.values():
                    reset = getattr(manager, "reset_forward_hot_reload_state", None)
                    if reset is not None:
                        reset()
            # Owners must exist once startup warmup has finished (check_supported
            # runs then); found again here so candidate-defined owners are reset too.
            owners = self._model_state_owners()
            with PHASES.phase("reset.model_owners"):
                _state_module().reset_forward_state(owners)
            worker = self._resolve_spec_worker()
            if worker is not None:
                with PHASES.phase("reset.spec_worker"):
                    worker.reset_forward_hot_reload_state()
        # reset_state also runs AFTER capture. No asynchronous state writes may
        # survive READY, even when a model uses auxiliary streams.
        self.executor._synchronize_forward_hot_reload()


class WorkerReloadControl:
    """Rank-zero RPC submission plus all-rank inference-thread execution."""

    def __init__(self, executor, adapter, runtime_factory=None):
        if runtime_factory is None:
            from .._experimental.forward_hot_reload import ForwardHotReload

            runtime_factory = ForwardHotReload
        self.executor = executor
        self.session = runtime_factory(adapter)
        self.timeout_s = float(os.environ.get("TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S") or "300")
        if not 0 < self.timeout_s < 86400:
            raise ValueError("Hot reload timeout must be between 0 and 86400 seconds")
        self.comm = None
        self._pending = None
        # Set when the safe point starts: from then the install has its own timeout.
        self._safe_point_started = threading.Event()
        self._wait_cond = threading.Condition()
        self._safe_point_started_at: float | None = None
        self._safe_point_completed_at: float | None = None
        self._operations = OrderedDict()
        # Small ID/hash tombstones prevent re-execution after response eviction.
        # This metadata grows with the number of distinct experiments.
        self._consumed = {}
        self._status_lock = threading.Lock()
        self._operation_id = None
        self._phase = "READY"
        self._fence_error: str | None = None
        self._closing = False
        self._held_transaction = None
        self._fence_authority_tx: str | None = None
        self._last_release = None

    def hold(self, operation_id):
        """Drain this group and retain its admission gate for a PD transaction."""
        return self.submit("hold", operation_id, transaction_id=operation_id)

    def release(self, transaction_id, expected_version):
        """Reopen only the held transaction with the confirmed installed version."""
        operation_id = (
            "release-"
            + hashlib.sha256(repr((transaction_id, expected_version)).encode()).hexdigest()
        )
        return self.submit(
            "release",
            operation_id,
            transaction_id=transaction_id,
            expected_version=expected_version,
        )

    def can_close(self) -> bool:
        """Whether this controller and its hot-reload session may safely close during teardown."""
        with self._status_lock:
            return self._phase == "CLOSED" or self.session.can_close()

    def close(self):
        """Release candidate ownership after executor threads have stopped."""
        with self._status_lock:
            if self._phase == "CLOSED":
                return
            self._closing = True
        executor = self.executor
        if executor is None:
            return
        pending = self._pending
        if pending is not None and not pending[1].is_set():
            # Its control request can no longer run; stop submit waiting on it.
            with self._wait_cond:
                pending[2]["error"] = "Forward hot reload controller closed"
                pending[1].set()
                self._wait_cond.notify_all()
        # A sleep RPC racing shutdown may hold the lock; do not wait forever.
        if not executor._sleep_wakeup_lock.acquire(timeout=self.timeout_s):
            raise RuntimeError("Forward hot reload close timed out on the sleep/wakeup lock")
        try:
            close_error: BaseException | None = None
            try:
                self.session.close()
            except BaseException as error:
                close_error = error
            _reap_pending_mpi_requests()
            # MPI_Comm_free is collective: invoke it symmetrically even if local candidate
            # cleanup failed on one rank, while _PENDING_MPI_REQUESTS keeps live buffers alive.
            if self.comm is not None:
                try:
                    self.comm.Free()
                    self.comm = None
                except BaseException as comm_error:
                    if close_error is None:
                        close_error = comm_error
            if close_error is not None:
                self.fence(close_error)
                raise close_error
            self._pending = None
            self._operations.clear()
            self._consumed.clear()
            with self._status_lock:
                self._phase = "CLOSED"
                self.executor = None
        finally:
            executor._sleep_wakeup_lock.release()

    def fence(self, error, *, expected_transaction_id: str | None = None):
        with self._status_lock:
            if self._phase == "CLOSED":
                return
            if expected_transaction_id is not None:
                if self._fence_authority_tx != expected_transaction_id:
                    raise RuntimeError(
                        f"Fence rejected: transaction {expected_transaction_id!r} does not own "
                        f"fence authority (current={self._fence_authority_tx!r})"
                    )
            self.session.fail(error, release_on_close=True)
            if self.executor is not None:
                # Admission only: the executor's own sleep state stays as it is.
                self.executor.executor_request_queue.fail_sleep_wakeup_transition()
            if self._fence_error is None:
                self._fence_error = str(error)
            self._phase = "FAILED"

    def status(self):
        with self._status_lock:
            snapshot = self.session.status()
            # Local publication precedes the final all-rank ACK. Never expose
            # READY to an RPC reader while that ACK/admission release is pending.
            if self._phase == "FAILED":
                snapshot["state"] = "FAILED"
                if snapshot.get("error") is None:
                    snapshot["error"] = self._fence_error
            elif snapshot["state"] == "READY" and self._phase != "READY":
                snapshot["state"] = self._phase
            return dict(
                snapshot,
                operation_id=self._operation_id,
                control_phase=self._phase,
                transaction_id=self._held_transaction,
            )

    def submit(
        self,
        action,
        operation_id,
        source=None,
        sha256=None,
        *,
        transaction_id=None,
        expected_version=None,
    ):
        executor = self.executor
        if executor is None:
            raise RuntimeError("Forward hot reload controller is closed")
        if executor.dist.rank != 0:
            raise RuntimeError("Hot reload RPC must target rank zero")
        if not isinstance(operation_id, str) or not operation_id or len(operation_id) > 128:
            raise ValueError("operation_id must be a nonempty string of at most 128 characters")
        if action == "install":
            if not isinstance(source, bytes):
                raise TypeError("Candidate source must be exact bytes")
            if hashlib.sha256(source).hexdigest() != sha256:
                raise ValueError("Candidate source SHA-256 mismatch")
        if action not in ("hold", "install", "restore", "release"):
            raise ValueError("Unknown hot reload action")
        fingerprint = (action, sha256, transaction_id, expected_version)
        with executor._sleep_wakeup_lock:
            with self._status_lock:
                if self._closing or self._phase == "CLOSED":
                    raise RuntimeError("Forward hot reload controller is closing")
            if self.session.status()["state"] != "READY":
                raise RuntimeError("Forward hot reload worker is not READY")
            if not executor.executor_request_queue.can_enqueue_control_request():
                raise RuntimeError("Executor is shutting down")
            held = self._held_transaction
            if action == "hold":
                if held is not None and held != transaction_id:
                    raise RuntimeError("Another hot reload transaction is held")
                if held is None and operation_id in self._consumed:
                    raise RuntimeError("Expired hold transaction; use a new operation_id")
            elif action == "release":
                if held is None and self._last_release is not None:
                    previous_transaction, version, result = self._last_release
                    if (transaction_id, expected_version) == (previous_transaction, version):
                        return result
                if held is None or held != transaction_id:
                    raise RuntimeError("Release does not own the held transaction")
                if self.session.status()["active_version"] != expected_version:
                    raise RuntimeError("Release expected_version differs from installed version")
            elif held != transaction_id or (
                getattr(executor, "kv_cache_transceiver", None) is not None and held is None
            ):
                raise RuntimeError("PD install/restore requires the held transaction")
            previous = self._operations.get(operation_id)
            if previous is not None:
                self._operations.move_to_end(operation_id)
                if previous["fingerprint"] != fingerprint:
                    raise ValueError("operation_id was already used for different content")
                if previous["error"] is not None:
                    raise RuntimeError(previous["error"])
                return previous["result"]
            if operation_id in self._consumed:
                if self._consumed[operation_id] != fingerprint:
                    raise ValueError("operation_id was already used for different content")
                raise RuntimeError(
                    "Hot reload result expired; query status and use a new operation_id"
                )
            # Reject conflicting sleep transitions before reserving the ID, and
            # perform the admission claim + fence-authority transfer atomically
            # under _status_lock (keeping lock order _status_lock -> enqueue_lock).
            with self._status_lock:
                if self._closing or self._phase in ("CLOSED", "FAILED"):
                    raise RuntimeError("Forward hot reload worker is not READY")
                if self.session.status()["state"] != "READY":
                    raise RuntimeError("Forward hot reload worker is not READY")
                if held is None:
                    executor.executor_request_queue.begin_sleep_transition(())
                    self._fence_authority_tx = transaction_id
                self._operation_id, self._phase = operation_id, "DRAINING"
            if action != "release":
                self._last_release = None
            record = dict(fingerprint=fingerprint, result=None, error=None)
            self._operations[operation_id] = record
            self._consumed[operation_id] = fingerprint
            if len(self._operations) > RESULT_HISTORY_SIZE:
                self._operations.popitem(last=False)
            command = dict(
                action=action,
                operation_id=operation_id,
                source=source,
                sha256=sha256,
                transaction_id=transaction_id,
                expected_version=expected_version,
            )
            done = threading.Event()
            self._submitted_at = time.monotonic()
            self._pending = (command, done, record)
            drain_deadline = time.monotonic() + self.timeout_s
            with self._wait_cond:
                self._safe_point_started.clear()
                self._safe_point_started_at = None
                self._safe_point_completed_at = None
                self._drain_deadline = drain_deadline
            try:
                executor.executor_request_queue.enqueue_control_request(
                    drain=True,
                    control_id=operation_id,
                    strict_transfer_drain=True,
                    handler=CONTROL_HANDLER,
                )
                # The drain and the safe-point execution each get timeout_s, with
                # the install deadline measured strictly from safe-point entry.
                with self._wait_cond:
                    while not done.is_set() and not self._safe_point_started.is_set():
                        remaining = drain_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._wait_cond.wait(remaining)
                    started_at = self._safe_point_started_at
                    timed_out = (started_at is None and not done.is_set()) or (
                        started_at is not None and started_at > drain_deadline
                    )
                    if not timed_out and started_at is not None:
                        install_deadline = started_at + self.timeout_s
                        while not done.is_set():
                            remaining = install_deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._wait_cond.wait(remaining)
                        completed_at = self._safe_point_completed_at
                        timed_out = not done.is_set() or (
                            completed_at is not None and completed_at > install_deadline
                        )
                if timed_out:
                    error = TimeoutError(
                        "Forward hot reload timed out; worker group restart required"
                    )
                    self.fence(error)
                    raise error
                if record["error"] is not None:
                    raise RuntimeError(record["error"])
                # fence() can run on another RPC thread while submit waits.
                # Serialize the final check and admission change against it.
                with self._status_lock:
                    if self.session.status()["state"] != "READY":
                        raise RuntimeError("Hot reload fenced before admission release")
                    if self._held_transaction is None:
                        executor.executor_request_queue.abort_sleep_transition()
                    if action == "release":
                        self._last_release = (transaction_id, expected_version, record["result"])
                return record["result"]
            except BaseException as error:
                record["error"] = str(error)
                with self._status_lock:
                    if self.session.status()["state"] == "READY" and self._held_transaction is None:
                        executor.executor_request_queue.abort_sleep_transition()
                raise
            finally:
                self._pending = None
                if self.session.status()["state"] == "READY":
                    with self._status_lock:
                        if self._phase != "FAILED":
                            self._phase = "HELD" if self._held_transaction else "READY"

    def execute_safe_point(self, operation_id: str) -> None:
        executor = self.executor
        entry_at = time.monotonic()
        pending = self._pending if executor.dist.rank == 0 else None
        command = pending[0] if pending else None
        with self._wait_cond:
            drain_deadline = getattr(self, "_drain_deadline", None)
        transport = MPIControlTransport(
            self.comm, executor.dist.rank, executor.dist.world_size, operation_id
        )
        protocol = RankReloadProtocol(
            self.session,
            transport,
            self.fence,
            timeout_s=self.timeout_s,
            transaction_id=self._held_transaction,
        )
        prev_clock = PHASES.bind(_PhaseClock())
        try:
            # Complete all-rank arrival under rank 0's drain deadline before starting
            # the independent install allowance (or mutating any state).
            if executor.dist.world_size > 1:
                arrival_deadline = (
                    drain_deadline
                    if (pending and drain_deadline is not None)
                    else entry_at + self.timeout_s
                )
                transport.exchange("arrived", True, arrival_deadline)
            started_at = time.monotonic()
            deadline = started_at + self.timeout_s
            with self._wait_cond:
                self._safe_point_started_at = started_at
                self._safe_point_started.set()
                self._wait_cond.notify_all()
            if pending and drain_deadline is not None and started_at > drain_deadline:
                raise TimeoutError("Forward hot reload drain timed out")
            PHASES.start()
            submitted = getattr(self, "_submitted_at", None)
            if pending and submitted is not None:
                # Rank 0: from the RPC's control request to this all-rank drained safe point.
                PHASES.add("drain_wait", started_at - submitted)
            result = protocol.run(command, deadline=deadline)
            for phase, seconds in result.get("timings", {}).items():
                PHASES.add(f"exchange.{phase}", seconds)
            result["profile"] = PHASES.report(f"{result.get('state')} {operation_id[:24]}")
            expected_owner = result.get("transaction_id") if result["state"] == "HELD" else None
            with self._status_lock:
                if self.session.status()["state"] != "READY":
                    raise RuntimeError("Hot reload fenced before transaction publication")
                self._held_transaction = expected_owner
                self._phase = (
                    "HELD"
                    if self._held_transaction
                    else ("RELEASING" if executor.dist.rank == 0 else "READY")
                )
            # Publish transaction ownership on every rank, verify all ranks
            # agree on the published state, then gather terminal receipts
            # before rank zero acknowledges the RPC or reopens admission.
            published = transport.exchange("published", self.status(), deadline)
            for rank, rank_status in enumerate(published):
                expected_state = (
                    "HELD"
                    if expected_owner is not None
                    else ("RELEASING" if rank == 0 else "READY")
                )
                if (
                    rank_status.get("state") != expected_state
                    or rank_status.get("transaction_id") != expected_owner
                ):
                    raise RuntimeError(
                        f"Hot reload published status mismatch on rank {rank}: {rank_status}"
                    )
            transport.gather("acked", True, deadline)
            if pending:
                pending[2]["result"] = result
        except BaseException as error:
            if not isinstance(error, ReloadRejected):
                self.fence(error)
            if pending:
                pending[2]["error"] = str(error)
            if self.session.status()["state"] == "FAILED":
                raise
        finally:
            PHASES.bind(prev_clock)
            if pending:
                with self._wait_cond:
                    self._safe_point_completed_at = time.monotonic()
                    pending[1].set()
                    self._wait_cond.notify_all()


def _metric(metrics: dict[str, Any] | None, name: str) -> Any:
    """A timing metric the engine recorded (``timing_metric``), or None."""
    return metrics.get(name) if metrics is not None else None


def create_worker_reload_control(executor: Any) -> WorkerReloadControl | None:
    """Resolve the host startup opt-in; candidates cannot choose this factory."""
    specification = os.environ.get(ADAPTER_ENV)
    if not specification:
        return None
    if executor.dist.world_size > 1 and executor._disable_mpi:
        raise ValueError("Forward hot reload currently supports MPI workers, not multi-rank Ray")
    # The executor's drain vote covers the TP group only; this holds for every adapter.
    if executor.dist.pp_size != 1:
        raise ValueError("Forward hot reload does not support pipeline parallelism")
    if executor.dist.cp_size != 1:
        raise ValueError("Forward hot reload does not support context parallelism")
    if getattr(executor, "checkpoint", None) is not None:
        raise ValueError("Forward hot reload cannot be enabled together with checkpointing")
    transceiver = getattr(executor, "kv_cache_transceiver", None)
    if transceiver is not None and not callable(
        getattr(transceiver, "is_forward_hot_reload_idle", None)
    ):
        raise ValueError(
            "Forward hot reload requires a KV cache transceiver that implements "
            "is_forward_hot_reload_idle"
        )
    if specification == "default":
        adapter = DecoderAdapter(executor)
    else:
        module_name, separator, factory_name = specification.partition(":")
        if not separator or not module_name or not factory_name:
            raise ValueError(f"{ADAPTER_ENV} must be default or module:factory")
        adapter = getattr(importlib.import_module(module_name), factory_name)(executor)
    adapter.check_supported()
    return WorkerReloadControl(executor, adapter)


def initialize_worker_reload_control(executor: Any, comm: Any = None) -> WorkerReloadControl | None:
    """Agree startup configuration and factory failures before communicator Dup.

    Every rank participates in the startup configuration exchange so disabled
    and enabled ranks fail cleanly on mismatch rather than stalling. No
    candidate or GPU lifecycle runs in these startup exchanges.
    """
    _reap_pending_mpi_requests()
    config = (
        tuple(os.environ.get(name, "") for name in STARTUP_ENV)
        if os.environ.get(ADAPTER_ENV)
        else ("",) * len(STARTUP_ENV)
    )
    if comm is not None:
        configurations = comm.allgather(config)
        if any(item != configurations[0] for item in configurations):
            raise RuntimeError("Forward hot reload startup configuration differs across ranks")
    if not config[0]:
        return None
    control, error = None, None
    try:
        control = create_worker_reload_control(executor)
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = comm.allgather(error) if comm is not None else [error]
    if any(item is not None for item in errors):
        raise RuntimeError(f"Forward hot reload adapter startup failed: {errors}")
    if comm is not None:
        control.comm = comm.Dup()
    return control
