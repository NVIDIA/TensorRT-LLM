# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in request-edge diagnostics for disaggregated KV transfer.

Set ``TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS=1`` before process startup for a
targeted diagnostic run. Standard and performance runs leave it unset, making
each instrumented edge a module-attribute check with no clock read, request
inspection, serialization, or log emission.

``RequestPerfMetrics`` and transceiver ``perf_logger`` remain the owners of
aggregate performance reports. These events cover additional lifecycle
boundaries using local monotonic timestamps; enabling diagnostics does not
enable either aggregate collector or replace its timing semantics.

For cross-process correlation, set
``TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS_RUN_ID`` to the same UUID for all CTX and
GEN workers in one diagnostic launch. Use a new UUID for each launch. An unset
or invalid value limits analysis to individual process lifetimes. Cross-process
joins also require an explicit disaggregated request ID; fallback IDs are local
to an engine and remain process-scoped even with a shared run UUID.

The qualified analysis profile is the native Python transfer path with Scheduler
V2. Other paths may emit common executor events, but are not assessed as complete
traces. REQUEST_DATA events identify receiver slices; sender queue/backend events
identify source slices and carry a separate receiver_slice_id. Native session
wait deadlines and executor deadlines are distinct observations, not resource-
retirement deadlines or proof that physical accesses have stopped.
"""

from __future__ import annotations

import atexit
import functools
import json
import os
import queue
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Iterator, Optional, TypeAlias

if TYPE_CHECKING:
    from tensorrt_llm import DisaggregatedParams
    from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.mapping import Mapping

_DIAGNOSTICS_ENV = "TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS"
_DIAGNOSTICS_RUN_ID_ENV = "TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS_RUN_ID"
DIAGNOSTICS_LOG_PREFIX = "[DISAGG_TRANSFER_DIAG] "
DIAGNOSTICS_SCHEMA_VERSION = 1
_DIAGNOSTIC_QUEUE_CAPACITY = 32_768
_DIAGNOSTIC_SHUTDOWN_TIMEOUT_S = 1.0

# Read once so the disabled path is a single caller-side branch. Tests may
# monkeypatch this module attribute without reloading importers.
DISAGG_TRANSFER_DIAGNOSTICS_ENABLED = os.getenv(_DIAGNOSTICS_ENV) == "1"

DiagnosticValue: TypeAlias = str | int | float | bool | None
DiagnosticRecord: TypeAlias = dict[str, DiagnosticValue]
DiagnosticTimestamp: TypeAlias = tuple[int, int]

# Qualification observers are installed explicitly in owned test processes.
# Ordinary serving keeps its nonblocking, best-effort diagnostic sink.
_capture_lock = threading.RLock()
_capture_observer: Callable[[DiagnosticRecord], None] | None = None
_capture_sequence = 0
_capture_errors = 0
_capture_first_error: str | None = None
_submitted_observer: Callable[[int, int, int, int | None], None] | None = None


def qualification_capture_enabled() -> bool:
    """Whether the owned qualification process requires all dispatch edges."""
    return _capture_observer is not None


def install_qualification_observers(
    capture: Callable[[DiagnosticRecord], None] | None,
    submitted: Callable[[int, int, int, int | None], None] | None = None,
) -> None:
    """Install or clear process-local, test-only observers before serving work.

    Args:
        capture: Receive a copy from the normal stdout writer, not a request
            thread. Tests require contiguous sequences, no drop records and a
            zero-error checkpoint from each process.
        submitted: Optional bounded hold point called with the stable request
            ID, instance rank, peer rank and KV slice ID (None for AUX).

    Installation requires diagnostics enabled. Reset observers after the owned
    test has stopped submitting work. Only the native sender's ownership-
    protected fallback path binds the hold point.
    """
    global _capture_observer, _submitted_observer
    global _capture_sequence, _capture_errors, _capture_first_error
    if capture is not None and not DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
        raise ValueError("qualification capture requires enabled diagnostics")
    if submitted is not None and capture is None:
        raise ValueError("a submitted observer requires reliable diagnostic capture")
    with _capture_lock:
        _capture_observer = capture
        _submitted_observer = submitted
        _capture_sequence = 0
        _capture_errors = 0
        _capture_first_error = None


def _record_capture_error(error: Exception) -> None:
    global _capture_errors, _capture_first_error
    if _capture_observer is not None:
        with _capture_lock:
            _capture_errors += 1
            if _capture_first_error is None:
                frame = error.__traceback__
                while frame is not None and frame.tb_next is not None:
                    frame = frame.tb_next
                location = (
                    f"{frame.tb_frame.f_code.co_name}:{frame.tb_lineno}" if frame else "observer"
                )
                _capture_first_error = f"{type(error).__name__} at {location}"


def _capture_record(record: DiagnosticRecord) -> None:
    """Mirror a written record; never call a file observer under a producer lock."""
    global _capture_sequence
    with _capture_lock:
        observer = _capture_observer
        if observer is None:
            return
        _capture_sequence += 1
        snapshot = dict(
            record,
            capture_sequence=_capture_sequence,
            capture_errors=_capture_errors,
            capture_first_error=_capture_first_error,
        )
    try:
        observer(snapshot)
    except Exception as error:
        _record_capture_error(error)


def observe_backend_submitted(
    request_id: int | None, instance_rank: int, peer_rank: int, slice_id: int | None
) -> None:
    """Notify an explicitly installed qualification hold point after rooting.

    Args:
        request_id: Stable transfer ID. A missing ID invalidates qualification.
        instance_rank: Sender's rank in its instance.
        peer_rank: Destination rank.
        slice_id: KV slice index, or None for AUX.

    On the owned native fallback path the callback delays the sender thread,
    including other sends queued to that thread. It does not stop backend DMA,
    other executor threads, or any physical retirement deadline.
    Callback failures are latched for qualification, never ownership decisions.
    """
    observer = _submitted_observer
    if observer is None:
        return
    if request_id is None:
        _record_capture_error(ValueError("submitted observer requires a stable request ID"))
        return
    try:
        observer(request_id, instance_rank, peer_rank, slice_id)
    except Exception as error:
        _record_capture_error(error)


@contextmanager
def suppress_diagnostic_errors() -> Iterator[None]:
    """Contain telemetry-only preparation without hiding runtime failures.

    Callers must keep core scheduling, transfer, and cleanup work outside this
    scope. The scope exists because Python evaluates ``emit_event`` arguments
    before that function can apply its own best-effort exception handling.
    """
    try:
        yield
    except Exception as error:
        # Diagnostics are best-effort and must never affect request progress.
        _record_capture_error(error)
        return


def capture_timestamp() -> DiagnosticTimestamp:
    """Capture one local event boundary before publishing shared state."""
    return time.monotonic_ns(), time.time_ns()


def get_request_id_scope(params: DisaggregatedParams | None) -> str:
    """Only explicit disaggregated IDs support cross-worker correlation."""
    return "run" if params is not None and params.disagg_request_id is not None else "process"


def get_request_id(request: LlmRequest) -> int | None:
    """Match the native session identity for diagnostics, not local table lookup."""
    params = request.py_disaggregated_params
    if params is not None:
        if params.disagg_request_id is not None:
            return params.disagg_request_id
        if params.ctx_request_id is not None:
            return params.ctx_request_id
    return request.py_request_id


def get_request_side(request: LlmRequest) -> str | None:
    """Return the role of a CTX-only or GEN-only disaggregated request."""
    if request.py_disaggregated_params is None:
        return None
    if request.is_context_only_request:
        return "ctx"
    if request.is_generation_only_request:
        return "gen"
    return None


def emit_request_event(
    event: str,
    request: LlmRequest,
    *,
    side: str,
    dist: Distributed | Mapping | None = None,
    rank: int | None = None,
    rank_info: RankInfo | None = None,
    timestamp: DiagnosticTimestamp | None = None,
    **details: DiagnosticValue,
) -> None:
    """Emit request identity and rank metadata without exposing diagnostic failures.

    Keep the caller-side enabled guard and protect any custom field construction
    with ``suppress_diagnostic_errors``. Request and rank inspection happens here
    only after diagnostics are enabled; importing this module remains lightweight.
    """
    if not DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
        return
    with suppress_diagnostic_errors():
        if dist is not None:
            if rank is None:
                rank = dist.rank
            details.update(tp_rank=dist.tp_rank, pp_rank=dist.pp_rank, cp_rank=dist.cp_rank)
        emit_event(
            event,
            side=side,
            request_id=get_request_id(request),
            request_id_scope=get_request_id_scope(request.py_disaggregated_params),
            local_request_id=request.py_request_id,
            rank=rank,
            rank_info=rank_info,
            timestamp=timestamp,
            **details,
        )


def emit_kv_admission_result(
    request: LlmRequest,
    kv_cache_manager: KVCacheManagerV2,
    *,
    admitted: bool,
    dist: Distributed | None = None,
) -> None:
    """Record the first KV deferral or the final, resource-prepared admission.

    Args:
        request: Local request whose failed preparation attempts are counted.
        kv_cache_manager: Owner of the request's destination KV allocation.
        admitted: True only after transfer-window and PP/CP selection, and resource preparation.
        dist: Coordinator rank metadata; the scheduler uses the manager's rank.
    """
    if not DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
        return
    with suppress_diagnostic_errors():
        deferral_count = getattr(request, "_disagg_diagnostics_kv_deferral_count", 0)
        if not admitted:
            deferral_count += 1
            request._disagg_diagnostics_kv_deferral_count = deferral_count
            if deferral_count > 1:
                return
        rollback_counts = getattr(request, "_disagg_diagnostics_kv_rollback_counts", {})
        kv_cache = kv_cache_manager.kv_cache_map.get(request.py_request_id)
        capacity_tokens = getattr(kv_cache, "capacity", None)
        tokens_per_block = kv_cache_manager.tokens_per_block
        prompt_tokens = getattr(request, "total_input_len_cp", None)
        if prompt_tokens is None:
            prompt_tokens = request.prompt_len
        emit_request_event(
            "gen_kv_admission_result",
            request,
            side="gen",
            dist=dist,
            rank=kv_cache_manager.mapping.rank,
            outcome="admitted" if admitted else "deferred",
            reason=None if admitted else "kv_or_index_capacity",
            kv_deferral_count=deferral_count,
            transfer_window_rollback_count=rollback_counts.get("transfer_window", 0),
            pp_reconciliation_rollback_count=rollback_counts.get("pp_reconciliation", 0),
            cp_reconciliation_rollback_count=rollback_counts.get("cp_reconciliation", 0),
            prompt_tokens=prompt_tokens,
            tokens_per_block=tokens_per_block,
            cache_present=kv_cache is not None,
            capacity_tokens=capacity_tokens,
            history_tokens=getattr(kv_cache, "history_length", None),
            capacity_block_equivalent=(
                (capacity_tokens + tokens_per_block - 1) // tokens_per_block
                if capacity_tokens is not None and tokens_per_block > 0
                else None
            ),
        )


def emit_kv_rollback(request: LlmRequest, *, reason: str, dist: Distributed) -> None:
    """Count completed rollbacks, recording only the first per local request and reason.

    Args:
        request: Request whose tentative destination allocation was released.
        reason: Transfer-window deferral or PP/CP schedule reconciliation.
        dist: Coordinator rank metadata.
    """
    if not DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
        return
    with suppress_diagnostic_errors():
        counts = getattr(request, "_disagg_diagnostics_kv_rollback_counts", None)
        if counts is None:
            counts = request._disagg_diagnostics_kv_rollback_counts = {}
        counts[reason] = counts.get(reason, 0) + 1
        if counts[reason] == 1:
            emit_request_event(
                "gen_kv_rollback", request, side="gen", dist=dist, reason=reason, rollback_count=1
            )


def emit_transfer_timeout(
    event: str,
    request: LlmRequest,
    *,
    side: str,
    dist: Distributed,
    timeout_ms: int | None,
    **details: DiagnosticValue,
) -> None:
    """Observe the existing executor deadline without starting or changing it."""
    if not DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
        return
    with suppress_diagnostic_errors():
        timeout_start = request.py_kv_transfer_start_time
        if timeout_start is None:
            return
        emit_request_event(
            event,
            request,
            side=side,
            dist=dist,
            timeout_ms=timeout_ms,
            timeout_owner="pyexecutor",
            timer_start_monotonic_ns=int(timeout_start * 1_000_000_000),
            state=request.state.name,
            **details,
        )


@functools.lru_cache(maxsize=1)
def _host_identity() -> str:
    """Return the execution-node identity, computed only when diagnostics run."""
    hostname = os.getenv("SLURMD_NODENAME")
    if not hostname:
        try:
            hostname = socket.gethostname()
        except OSError:
            hostname = os.getenv("HOSTNAME", "unknown")
    return "_".join(hostname.split()) if hostname else "unknown"


class _AsyncDiagnosticSink:
    """Serialize and write records away from request-progress threads."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._identity: DiagnosticRecord = {
            "process_uuid": str(uuid.uuid4()),
            "run_uuid": None,
            "run_uuid_status": "unset",
        }
        run_id = os.getenv(_DIAGNOSTICS_RUN_ID_ENV)
        if run_id is not None:
            try:
                self._identity["run_uuid"] = str(uuid.UUID(run_id))
            except ValueError:
                self._identity["run_uuid_status"] = "invalid"
            else:
                self._identity["run_uuid_status"] = "shared"
        self._queue: queue.Queue[DiagnosticRecord] = queue.Queue(maxsize=_DIAGNOSTIC_QUEUE_CAPACITY)
        self._stop_requested = threading.Event()
        self._submit_lock = threading.Lock()
        self._drop_lock = threading.Lock()
        self._dropped = 0
        self._thread = threading.Thread(
            target=self._run,
            name="disagg-transfer-diagnostics",
            daemon=True,
        )
        self._thread.start()

    def submit(self, record: DiagnosticRecord) -> None:
        with self._submit_lock:
            if self._stop_requested.is_set():
                return
            try:
                self._queue.put_nowait(record)
            except queue.Full:
                # Never block request progress on diagnostics. A later writer
                # pass reports the loss explicitly when the sink catches up.
                self._record_dropped(1)

    def _record_dropped(self, count: int) -> None:
        with self._drop_lock:
            self._dropped += count

    def _take_dropped(self) -> int:
        with self._drop_lock:
            dropped = self._dropped
            self._dropped = 0
        return dropped

    @staticmethod
    def _write(record: DiagnosticRecord) -> None:
        """Write one complete record to the process's OS-level stdout.

        File descriptor 1 is intentional: launcher and CI process-log capture
        should receive diagnostics independently of Python logging or
        ``sys.stdout`` replacement. Consequently, in-process redirection of
        ``sys.stdout`` alone does not capture these records. Partial writes
        are completed here, although records larger than the platform's
        ``PIPE_BUF`` may still interleave with other processes sharing a pipe.
        An unrecoverable descriptor error drops the record silently because
        the failed output channel cannot reliably carry its own loss report.
        """
        line = (
            f"{DIAGNOSTICS_LOG_PREFIX}{json.dumps(record, separators=(',', ':'), sort_keys=True)}\n"
        )
        encoded_line = line.encode("utf-8")
        offset = 0
        while offset < len(encoded_line):
            written = os.write(1, encoded_line[offset:])
            if written <= 0:
                raise OSError("diagnostic stdout write made no progress")
            offset += written

    def _write_identified_record(self, record: DiagnosticRecord) -> None:
        # Attach cached identities on the writer thread, overriding caller
        # details so no event can impersonate a different process lifetime.
        record.update(self._identity)
        record["host"] = _host_identity()
        record["pid"] = self.pid
        self._write(record)
        if _capture_observer is not None:
            _capture_record(record)

    def _write_drop_record(self) -> None:
        dropped = self._take_dropped()
        if dropped == 0:
            return
        try:
            self._write_identified_record(
                {
                    "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
                    "event": "diagnostics_events_dropped",
                    "side": "runtime",
                    "request_id": None,
                    "local_request_id": None,
                    "monotonic_ns": time.monotonic_ns(),
                    "wall_ns": time.time_ns(),
                    "dropped_events": dropped,
                }
            )
        except Exception as error:
            # The next record can be a qualification checkpoint even if the
            # loss notice failed. Latch that failure before the writer proceeds.
            _record_capture_error(error)
            self._record_dropped(dropped)
            raise

    def _run(self) -> None:
        while True:
            try:
                record = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_requested.is_set():
                    try:
                        self._write_drop_record()
                    except Exception:
                        pass
                    return
                continue

            try:
                self._write_drop_record()
            except Exception:
                pass
            try:
                self._write_identified_record(record)
            except Exception:
                # Diagnostics are best-effort and must never affect request
                # progress. Account for transient failures so a later healthy
                # write can make the missing record visible.
                self._record_dropped(1)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Wait for already accepted records; used only by focused tests."""
        self._queue.join()

    def close(self) -> None:
        """Stop accepting records and make a bounded best effort to drain.

        If stdout remains backpressured past the deadline, queued records are
        converted into one pending drop count so the writer can report the
        loss if the output channel recovers before process exit. The record
        currently blocked in an OS write cannot be recovered or counted.
        """
        with self._submit_lock:
            self._stop_requested.set()
        self._thread.join(timeout=_DIAGNOSTIC_SHUTDOWN_TIMEOUT_S)
        if not self._thread.is_alive():
            return

        abandoned = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            else:
                abandoned += 1
                self._queue.task_done()
        if abandoned:
            self._record_dropped(abandoned)


_sink_lock = threading.Lock()
_sink: Optional[_AsyncDiagnosticSink] = None


def _reset_sink_after_fork() -> None:
    """Discard inherited thread and lock state in a forked child."""
    global _sink, _sink_lock, _capture_lock, _capture_observer, _submitted_observer
    _sink = None
    _sink_lock = threading.Lock()
    _capture_lock = threading.RLock()
    _capture_observer = None
    _submitted_observer = None


def _get_sink(pid: int) -> _AsyncDiagnosticSink:
    """Return a per-process sink, replacing inherited pre-fork state."""
    global _sink
    sink = _sink
    if sink is not None and sink.pid == pid:
        return sink
    with _sink_lock:
        sink = _sink
        if sink is None or sink.pid != pid:
            sink = _AsyncDiagnosticSink(pid)
            _sink = sink
    return sink


def _flush_diagnostic_sink_for_tests() -> None:
    sink = _sink
    if sink is not None:
        sink.flush()


def _reset_diagnostic_sink_for_tests() -> None:
    global _sink
    with _sink_lock:
        sink = _sink
        _sink = None
    if sink is not None:
        sink.close()


def _shutdown_diagnostic_sink() -> None:
    sink = _sink
    if sink is not None and sink.pid == os.getpid():
        sink.close()


atexit.register(_shutdown_diagnostic_sink)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_sink_after_fork)


def emit_event(
    event: str,
    *,
    side: str,
    request_id: Optional[int],
    local_request_id: Optional[int] = None,
    rank_info: Optional["RankInfo"] = None,
    rank: Optional[int] = None,
    instance: Optional[str] = None,
    slice_id: Optional[int] = None,
    peer_rank: Optional[int] = None,
    timestamp: Optional[DiagnosticTimestamp] = None,
    **details: DiagnosticValue,
) -> None:
    """Emit one compact JSON request-edge event when explicitly enabled.

    Callers must also guard this function with
    ``DISAGG_TRANSFER_DIAGNOSTICS_ENABLED`` so argument construction and
    request-state inspection are absent from the disabled path. This internal
    check keeps accidental unguarded calls inexpensive and harmless.
    """
    if not DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
        return

    try:
        pid = os.getpid()
        if timestamp is None:
            timestamp = capture_timestamp()
        monotonic_ns, wall_ns = timestamp
        record: DiagnosticRecord = {
            "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
            "event": event,
            "side": side,
            "request_id": request_id,
            "local_request_id": local_request_id,
            "pid": pid,
            "monotonic_ns": monotonic_ns,
            "wall_ns": wall_ns,
        }
        if rank_info is not None:
            record.update(
                {
                    "instance": rank_info.instance_name,
                    "rank": rank_info.instance_rank,
                    "tp_rank": rank_info.tp_rank,
                    "pp_rank": rank_info.pp_rank,
                    "cp_rank": rank_info.cp_rank,
                    "dp_rank": rank_info.dp_rank,
                }
            )
        else:
            record["instance"] = instance
            record["rank"] = rank
        if slice_id is not None:
            record["slice_id"] = slice_id
        if peer_rank is not None:
            record["peer_rank"] = peer_rank
        record.update(details)
        _get_sink(pid).submit(record)
    except Exception as error:
        # Diagnostics are best-effort and must never affect request progress.
        _record_capture_error(error)
        return
