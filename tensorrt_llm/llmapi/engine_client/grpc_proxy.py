# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GenerationExecutor proxy talking to an external trtllm.engine.v1 server over gRPC."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import dataclasses
import math
import operator
import os
import queue as stdlib_queue
import struct
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

import grpc
from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm._utils import get_steady_clock_now_in_seconds
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY, GenerationRequest
from tensorrt_llm.executor.utils import (
    EngineDeadError,
    ErrorResponse,
    PostprocWorkerConfig,
    ResponseWrapper,
    context_length_exceeded_message,
    is_context_length_exceeded_message,
)
from tensorrt_llm.executor.zmq_wire.codec import (
    ZmqFinishReason,
    ZmqStepResponse,
    ZmqStepResult,
    _decode_frame_rows,
    _get_finish_reason_map,
)
from tensorrt_llm.llmapi.engine_client._endpoint_config import (
    ENGINE_CONTROL_TIMEOUT_ENV,
    ENGINE_READY_TIMEOUT_ENV,
    ENGINE_SERVER_INFO_DEBUG_ENV,
    is_truthy_env_flag,
    parse_engine_timeout_env,
    validate_engine_endpoint,
)
from tensorrt_llm.llmapi.engine_client._error_policy import (
    PUBLIC_DECODE_ERROR_MESSAGE,
    PUBLIC_ENGINE_FATAL_MESSAGE,
    PUBLIC_INTERNAL_ERROR_MESSAGE,
)
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import (
    CapabilityCache,
    LocalTokenizerFingerprint,
    validate_disagg_integrity,
    validate_reconnect_compatibility,
    validate_server_role,
)
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    ControlClient,
    DisaggLoadSnapshot,
    iteration_stats_proto_to_native,
    kv_event_proto_to_native,
    load_info_proto_to_iteration_stat,
    parse_disagg_load_info,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineClientError,
    EngineProtocolError,
    EngineRequestError,
    EngineStartupError,
    EngineUnavailableError,
    EngineUnsupportedError,
    EngineValidationError,
    error_info_to_exception,
)
from tensorrt_llm.llmapi.engine_client.grpc.handoff import (
    ContextTerminalCase,
    build_generation_first_server_info_params,
    decode_context_response,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    RequestMapper,
    apply_prompt_truncation,
    perf_metrics_emitted,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import (
    RequestStream,
    SessionClient,
    classify_disconnect_error,
    retry_scope_for_phase,
)
from tensorrt_llm.llmapi.engine_client.prompt_tail import PromptTailPolicy
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.engine_client.zmq_wire import (
    _is_not_finished_reason,
    finalize_step_responses,
)
from tensorrt_llm.llmapi.utils import AsyncQueue, _SyncQueue
from tensorrt_llm.logger import logger
from tensorrt_llm.metrics.enums import RequestEventTiming

if TYPE_CHECKING:

    class _ProtoMessageLike(Protocol):
        def HasField(self, field_name: str) -> bool: ...
        def WhichOneof(self, oneof_group: str) -> str | None: ...

    class _TensorRefProto(_ProtoMessageLike, Protocol):
        pass

    class _OutputTensorProto(_ProtoMessageLike, Protocol):
        ref: _TensorRefProto

    class _PromptLogprobsProto(_ProtoMessageLike, Protocol):
        pass

    class _PromptInfoProto(_ProtoMessageLike, Protocol):
        prompt_logprobs: _PromptLogprobsProto
        tensors: Sequence[_OutputTensorProto]

    class _TimeBreakdownProto(_ProtoMessageLike, Protocol):
        pass

    class _FinalInfoProto(_ProtoMessageLike, Protocol):
        time_breakdown: _TimeBreakdownProto
        tensors: Sequence[_OutputTensorProto]

    class _ErrorInfoProto(_ProtoMessageLike, Protocol):
        message: str
        engine_fatal: bool

    class _RowExtraProto(_ProtoMessageLike, Protocol):
        error: _ErrorInfoProto
        prompt_info: _PromptInfoProto
        final_info: _FinalInfoProto
        tensors: Sequence[_OutputTensorProto]

    class _ModelCapsProto(_ProtoMessageLike, Protocol):
        eos_token_ids: Sequence[int]
        max_batch_size: int
        max_seq_len: int
        engine_name: str
        engine_build: str

    class _KvCapsProto(_ProtoMessageLike, Protocol):
        tokens_per_block: int
        hash_algo: str

    class _MetricsCapsProto(_ProtoMessageLike, Protocol):
        perf: bool
        forced_perf: bool
        time_breakdown: bool
        iteration_stats: bool

    class _PriorityCapProto(_ProtoMessageLike, Protocol):
        supported: bool

    class _SchedCapsProto(_ProtoMessageLike, Protocol):
        priority: _PriorityCapProto

    class _DisaggCapsProto(_ProtoMessageLike, Protocol):
        instance_id: str

    class _CapabilitiesProto(_ProtoMessageLike, Protocol):
        model: _ModelCapsProto
        kv: _KvCapsProto
        metrics: _MetricsCapsProto
        sched: _SchedCapsProto
        disagg: _DisaggCapsProto

    class _ServerInfoProto(_ProtoMessageLike, Protocol):
        host_build: str

    class _GetInfoRespProto(_ProtoMessageLike, Protocol):
        capabilities: _CapabilitiesProto
        server: _ServerInfoProto

    class _HealthRespProto(_ProtoMessageLike, Protocol):
        state: int

    class _SessionLimitsProto(_ProtoMessageLike, Protocol):
        max_request_bytes: int

    class _SessionNoticeProto(_ProtoMessageLike, Protocol):
        kind: int
        message: str

    class _IterationStatProto(_ProtoMessageLike, Protocol):
        iter: int
        rank: int

    class _GetIterationStatsRespProto(_ProtoMessageLike, Protocol):
        stats: Sequence[ProtoMessage]

    class _LoadInfoProto(_ProtoMessageLike, Protocol):
        running_requests: int
        queued_requests: int
        kv_blocks_used: int
        kv_blocks_total: int

    class _KvCapacityRespProto(_ProtoMessageLike, Protocol):
        max_blocks: int
        tokens_per_block: int
        max_tokens: int

    class _StepResultLike(Protocol):
        is_final: bool
        sequence_index: int
        row_flags: int
        output_token_ids: Sequence[Sequence[int]]
        finish_reasons: Sequence[ZmqFinishReason] | None


_DEFAULT_MAX_QUEUED_RESPONSES = 16384
_PENDING_STATS_MAXLEN = 1024
_DEFAULT_KV_EVENTS_MAXLEN = 4096
_MAX_KV_EVENTS_MAXLEN = 65536
_MAX_PENDING_HANDOFF_RELEASES = 4096
_HANDOFF_RELEASE_BATCH_SIZE = 256
_NO_RELEASE_GEN_ERROR_CODES = frozenset(
    {
        int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID),
        int(pb.common_pb2.ERROR_CODE_ALREADY_EXISTS),
    }
)


def _is_eligible_for_handoff_release(phase: int, accepted: bool) -> bool:
    """Return whether a request in ``phase`` owns a handoff eligible for best-effort release."""
    if phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY):
        return accepted
    return phase == int(pb.common_pb2.PHASE_GENERATION_ONLY)


def _make_kv_events_reset_marker(event_id: int | None) -> dict[str, object]:
    return {
        "event_id": event_id or 0,
        "window_size": 0,
        "data": {"type": "all_cleared"},
        "truncated": True,
    }


_UINT64_MAX = (1 << 64) - 1
_TERMINAL_NON_HANDOFF_FINISHES = frozenset(
    {
        int(pb.common_pb2.FINISH_REASON_CANCELLED),
        int(pb.common_pb2.FINISH_REASON_TIMED_OUT),
        int(pb.common_pb2.FINISH_REASON_ERROR),
    }
)
_EARLY_STOP_FINISHES = frozenset(
    {
        int(pb.common_pb2.FINISH_REASON_END_ID),
        int(pb.common_pb2.FINISH_REASON_STOP_SEQUENCE),
    }
)

__all__ = [
    "DEFAULT_CONTROL_TIMEOUT_S",
    "DEFAULT_ENGINE_LOST_TIMEOUT_S",
    "DEFAULT_READY_TIMEOUT_S",
    "GenerationExecutorGrpcProxy",
    "HEALTH_POLL_SECONDS",
    "parse_engine_timeout_env",
    "validate_engine_endpoint",
]

DEFAULT_READY_TIMEOUT_S = 1800.0
DEFAULT_CONTROL_TIMEOUT_S = 5.0
DEFAULT_ENGINE_LOST_TIMEOUT_S = 30.0
HEALTH_POLL_SECONDS = 5.0

_T = TypeVar("_T")
_DEFAULT_CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.max_send_message_length", 64 << 20),
    ("grpc.max_receive_message_length", 64 << 20),
    ("grpc.keepalive_time_ms", 30_000),
    ("grpc.keepalive_timeout_ms", 10_000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
    ("grpc.http2.bdp_probe", 1),
    ("grpc.http2.lookahead_bytes", 4 * 1024 * 1024),
)


def _sanitize_non_finite(value: object) -> object:
    """Recursively drop dict entries / list items whose float value is NaN or Inf."""
    if isinstance(value, dict):
        cleaned: dict[object, object] = {}
        for k, v in value.items():
            if isinstance(v, float) and not math.isfinite(v):
                continue
            cleaned[k] = _sanitize_non_finite(v)
        return cleaned
    if isinstance(value, list):
        return [
            _sanitize_non_finite(item)
            for item in value
            if not (isinstance(item, float) and not math.isfinite(item))
        ]
    return value


_MAX_CONTINUATION_ENTRIES = 1_000_000
_MAX_CONTINUATION_FRAGMENTS = 10_000


def _is_cancelled_reason(fr: object) -> bool:
    """Return True when ``fr`` is CANCELLED (native binding enum or ZmqFinishReason)."""
    if fr == ZmqFinishReason.CANCELLED:
        return True
    if getattr(fr, "name", None) == "CANCELLED":
        return True
    return getattr(fr, "value", None) == int(ZmqFinishReason.CANCELLED)


def _check_prompt_logprobs_span(plp: dict[str, object]) -> None:
    """Reject PromptLogprobs whose ``start + count`` exceeds the continuation entry limit.

    ``start`` is an engine-supplied uint32; the frontend pads ``start`` leading ``None``
    entries, so an unbounded value would allocate an arbitrarily large list.
    """
    raw_start = plp.get("start", 0)
    start = int(raw_start) if isinstance(raw_start, int) and not isinstance(raw_start, bool) else 0
    raw_count = plp.get("count", 0)
    count = int(raw_count) if isinstance(raw_count, int) and not isinstance(raw_count, bool) else 0
    entries = plp.get("entries")
    if isinstance(entries, list):
        count = max(count, len(entries))
    if start < 0 or start + count > _MAX_CONTINUATION_ENTRIES:
        raise EngineProtocolError(
            f"PromptLogprobs span start={start} count={count} exceeds limit "
            f"{_MAX_CONTINUATION_ENTRIES}"
        )


def _append_bounded_slice(
    buf: list[_T],
    items: Sequence[_T],
    *,
    offset: int,
    label: str,
) -> None:
    if not items:
        return
    if offset != len(buf):
        raise EngineProtocolError(f"{label} offset={offset} != current {len(buf)}")
    if len(buf) + len(items) > _MAX_CONTINUATION_ENTRIES:
        raise EngineProtocolError(
            f"{label} entries {len(buf) + len(items)} exceed limit {_MAX_CONTINUATION_ENTRIES}"
        )
    buf.extend(items)


@dataclasses.dataclass(slots=True)
class _FragmentAssemblyState:
    """Per-(client_id, seq) reassembly state for multi-row PromptLogprobs / TimeBreakdown."""

    plp_start: int = 0
    plp_entries: list[object] = dataclasses.field(default_factory=list)
    plp_ids: list[int] = dataclasses.field(default_factory=list)
    plp_fragments: int = 0
    plp_active: bool = False
    tb_steps: list[dict[str, object]] = dataclasses.field(default_factory=list)
    tb_ctx_chunks: list[dict[str, object]] = dataclasses.field(default_factory=list)
    tb_ctx_gpu_forward_ms: float | None = None
    tb_ctx_gpu_sample_ms: float | None = None
    tb_fragments: int = 0
    tb_active: bool = False

    def feed_prompt_logprobs(self, plp: dict[str, object]) -> dict[str, object] | None:
        raw_start = plp.get("start", 0)
        frag_start = (
            int(raw_start) if isinstance(raw_start, int) and not isinstance(raw_start, bool) else 0
        )
        frag_entries = list(plp["entries"]) if isinstance(plp.get("entries"), list) else []
        raw_ids = plp.get("ids")
        frag_ids = (
            [int(t) for t in raw_ids if isinstance(t, int) and not isinstance(t, bool)]
            if isinstance(raw_ids, list)
            else []
        )
        has_more = bool(plp.get("has_more", False))
        if not self.plp_active and not has_more:
            return plp
        frag_count = max(len(frag_ids), len(frag_entries))
        if not self.plp_active:
            if frag_count > _MAX_CONTINUATION_ENTRIES:
                raise EngineProtocolError(
                    f"PromptLogprobs entries {frag_count} exceed limit {_MAX_CONTINUATION_ENTRIES}"
                )
            self.plp_start = frag_start
            self.plp_entries = frag_entries
            self.plp_ids = frag_ids
            self.plp_fragments = 1
            self.plp_active = True
            return None
        self.plp_fragments += 1
        if self.plp_fragments > _MAX_CONTINUATION_FRAGMENTS:
            raise EngineProtocolError(
                f"PromptLogprobs continuation fragments {self.plp_fragments} "
                f"exceed limit {_MAX_CONTINUATION_FRAGMENTS}"
            )
        expected = self.plp_start + len(self.plp_ids)
        if frag_start != expected:
            raise EngineProtocolError(
                f"PromptLogprobs continuation start={frag_start} != expected {expected}"
            )
        total_count = max(
            len(self.plp_ids) + len(frag_ids), len(self.plp_entries) + len(frag_entries)
        )
        # The merged span is padded with ``plp_start`` leading entries, so bound the sum.
        if self.plp_start + total_count > _MAX_CONTINUATION_ENTRIES:
            raise EngineProtocolError(
                f"PromptLogprobs span start={self.plp_start} count={total_count} exceeds limit "
                f"{_MAX_CONTINUATION_ENTRIES}"
            )
        self.plp_entries.extend(frag_entries)
        self.plp_ids.extend(frag_ids)
        if has_more:
            return None
        merged: dict[str, object] = {
            "start": self.plp_start,
            "count": len(self.plp_ids),
            "has_more": False,
            "entries": self.plp_entries,
            "ids": self.plp_ids,
        }
        self.plp_entries, self.plp_ids, self.plp_fragments, self.plp_active = [], [], 0, False
        return merged

    def feed_time_breakdown(self, tb: dict[str, object]) -> dict[str, object] | None:
        raw_steps = tb.get("steps")
        frag_steps = (
            [s for s in raw_steps if isinstance(s, dict)] if isinstance(raw_steps, list) else []
        )
        raw_ctx = tb.get("ctx_chunks")
        frag_ctx = [c for c in raw_ctx if isinstance(c, dict)] if isinstance(raw_ctx, list) else []
        raw_steps_off = tb.get("steps_offset")
        steps_off = (
            int(raw_steps_off)
            if isinstance(raw_steps_off, int) and not isinstance(raw_steps_off, bool)
            else 0
        )
        raw_ctx_off = tb.get("ctx_chunks_offset")
        ctx_off = (
            int(raw_ctx_off)
            if isinstance(raw_ctx_off, int) and not isinstance(raw_ctx_off, bool)
            else 0
        )
        has_more = bool(tb.get("has_more", False))
        if not self.tb_active and not has_more:
            return tb
        self.tb_fragments += 1
        if self.tb_fragments > _MAX_CONTINUATION_FRAGMENTS:
            raise EngineProtocolError(
                f"TimeBreakdown continuation fragments {self.tb_fragments} "
                f"exceed limit {_MAX_CONTINUATION_FRAGMENTS}"
            )
        _append_bounded_slice(
            self.tb_steps, frag_steps, offset=steps_off, label="TimeBreakdown steps"
        )
        _append_bounded_slice(
            self.tb_ctx_chunks, frag_ctx, offset=ctx_off, label="TimeBreakdown ctx_chunks"
        )
        raw_fwd = tb.get("ctx_gpu_forward_ms")
        if isinstance(raw_fwd, (int, float)) and not isinstance(raw_fwd, bool):
            self.tb_ctx_gpu_forward_ms = float(raw_fwd)
        raw_smp = tb.get("ctx_gpu_sample_ms")
        if isinstance(raw_smp, (int, float)) and not isinstance(raw_smp, bool):
            self.tb_ctx_gpu_sample_ms = float(raw_smp)
        self.tb_active = has_more
        if has_more:
            return None
        merged: dict[str, object] = {
            "steps": self.tb_steps,
            "ctx_chunks": self.tb_ctx_chunks,
            "steps_offset": 0,
            "ctx_chunks_offset": 0,
            "has_more": False,
        }
        if self.tb_ctx_gpu_forward_ms is not None:
            merged["ctx_gpu_forward_ms"] = self.tb_ctx_gpu_forward_ms
        if self.tb_ctx_gpu_sample_ms is not None:
            merged["ctx_gpu_sample_ms"] = self.tb_ctx_gpu_sample_ms
        self.tb_steps, self.tb_ctx_chunks, self.tb_fragments = [], [], 0
        self.tb_ctx_gpu_forward_ms = None
        self.tb_ctx_gpu_sample_ms = None
        return merged


class _EmptyAsyncIterable:
    """Empty async iterable returned by ``GenerationExecutorGrpcProxy.aget_kv_events``."""

    def __aiter__(self) -> AsyncIterator[dict[str, object]]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[dict[str, object]]:
        if False:
            yield {}


class _GrpcStatsAsyncIterable:
    """Async iterable returned by ``GenerationExecutorGrpcProxy.aget_stats``."""

    def __init__(self, proxy: GenerationExecutorGrpcProxy, timeout: float | None) -> None:
        self._proxy = proxy
        self._timeout = timeout

    def __aiter__(self) -> AsyncIterator[dict[str, object]]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[dict[str, object]]:
        for entry in await self._proxy._aget_stats_entries(self._timeout):
            yield entry


class _GrpcKvEventsAsyncIterable:
    """Async iterable returned by ``GenerationExecutorGrpcProxy.aget_kv_events``."""

    def __init__(self, proxy: GenerationExecutorGrpcProxy, timeout: float | None) -> None:
        self._proxy = proxy
        self._timeout = timeout

    def __aiter__(self) -> AsyncIterator[dict[str, object]]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[dict[str, object]]:
        for entry in await self._proxy._aget_kv_events_entries(self._timeout):
            yield entry


def _arrival_time_to_seconds(arrival_time: object) -> float | None:
    """Convert a GenerationRequest ``arrival_time`` (timedelta or seconds) to seconds."""
    if arrival_time is None:
        return None
    if hasattr(arrival_time, "total_seconds"):
        secs = float(arrival_time.total_seconds())
    elif isinstance(arrival_time, (int, float)) and not isinstance(arrival_time, bool):
        secs = float(arrival_time)
    else:
        raise TypeError(f"Unsupported arrival_time type: {type(arrival_time).__name__}")
    if not math.isfinite(secs):
        raise EngineValidationError(
            f"arrival_time must be finite, got {arrival_time!r}",
            field="arrival_time_ns",
        )
    return secs


def _arrival_time_to_ns(arrival_time: object) -> int | None:
    """Convert a GenerationRequest ``arrival_time`` (timedelta or seconds) to uint64 nanoseconds."""
    secs = _arrival_time_to_seconds(arrival_time)
    if secs is None:
        return None
    if secs <= 0.0:
        return 0
    ns = int(round(secs * 1e9))
    return min(ns, _UINT64_MAX)


def _queue_depth(queue: object) -> int:
    """Return the current backlog size of a ``_SyncQueue`` or ``queue.Queue``."""
    if isinstance(queue, _SyncQueue):
        return len(queue._aq._q)
    qsize = getattr(queue, "qsize", None)
    if callable(qsize):
        try:
            return int(qsize())
        except (NotImplementedError, TypeError, ValueError):
            return 0
    return 0


def _log_engine_lost_close_error(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.debug(f"Session close after engine loss failed: {exc!r}")


def _put_front(queue: object, item: object) -> None:
    """Queue ``item`` ahead of unread responses in a ``_SyncQueue`` or ``queue.Queue``.

    The consumer pops from the left without a lock, so the backlog is never cleared:
    ``appendleft`` keeps the deque non-empty for a consumer that already saw it non-empty.
    The caller notifies a ``_SyncQueue``; a ``queue.Queue`` is notified here.
    """
    if isinstance(queue, _SyncQueue):
        queue._aq._q.appendleft(item)
        return
    if isinstance(queue, stdlib_queue.Queue):
        with queue.not_empty:
            queue.queue.appendleft(item)
            queue.unfinished_tasks += 1
            queue.not_empty.notify()
        return
    put = getattr(queue, "put", None)
    if callable(put):
        put(item)


_FRAME_ROW_VALUES = operator.attrgetter(
    *(field.name for field in dataclasses.fields(wire_codec.FrameRow) if field.init)
)


def _copy_frame_row(row: wire_codec.FrameRow) -> wire_codec.FrameRow:
    """Shallow-copy a FrameRow preserving every dataclass field without per-call introspection."""
    return wire_codec.FrameRow(*_FRAME_ROW_VALUES(row))


def _engine_fatal_message(row: wire_codec.FrameRow) -> str | None:
    """Return the ErrorInfo message of an engine_fatal row, or None for any other row."""
    if not isinstance(row.extra, ProtoMessage):
        return None
    extra = cast("_RowExtraProto", row.extra)
    if not extra.HasField("error") or not extra.error.engine_fatal:
        return None
    return str(extra.error.message)


class GenerationExecutorGrpcProxy(GenerationExecutor):
    """GenerationExecutor proxy backed by ``trtllm.engine.v1`` over gRPC.

    Runs a dedicated background asyncio thread hosting the ``grpc.aio`` channel,
    ``ControlClient``, ``SessionClient``, and health watcher. Synchronous executor
    methods dispatch onto that loop via ``run_coroutine_threadsafe`` /
    ``call_soon_threadsafe`` and deliver responses into each ``GenerationResult.queue``.
    """

    is_external_grpc_engine: bool = True
    # Immutable class defaults keep bare ``__new__`` test stubs compatible with disagg/KV helpers.
    _is_launcher: bool = True
    _server_role: str | None = None
    _verified_caps_snapshot: pb.capabilities_pb2.Capabilities | None = None
    _on_release_handoff: Callable[[str, int], None] | None = None
    _kv_events_task: asyncio.Task[None] | None = None
    _release_drainer_task: asyncio.Task[None] | None = None
    _kv_events_last_id: int | None = None
    _kv_events_buf_overflowed: bool = False
    _kv_events_push_fallback_pull: bool = False
    _kv_events_max_buffered: int = _DEFAULT_KV_EVENTS_MAXLEN
    _prompt_tail_policy: PromptTailPolicy | None = None

    def __init__(
        self,
        endpoint: str,
        *,
        tokenizer: object = None,
        llm_args: object = None,
        hf_model_dir: Path | str | None = None,
        tokenizer_dir: Path | str | None = None,
        postproc_worker_config: PostprocWorkerConfig | None = None,
        is_llm_executor: bool | None = None,
        ready_timeout: float | None = None,
        control_timeout: float | None = None,
        engine_lost_timeout: float = DEFAULT_ENGINE_LOST_TIMEOUT_S,
        health_poll_interval: float = HEALTH_POLL_SECONDS,
        want_iteration_stats: bool = False,
        check_tokenizer_fingerprint: bool = True,
        verify_tokenizer_files: bool = True,
        generation_eos_token_ids: tuple[int, ...] = (),
        grpc_options: Sequence[tuple[str, object]] = (),
        wait_ready: bool = True,
        start_health_watcher: bool = True,
        on_engine_lost: Callable[[GenerationExecutorGrpcProxy], None] | None = None,
        max_queued_responses: int = _DEFAULT_MAX_QUEUED_RESPONSES,
        server_role: str | None = None,
        frontend_id: int = 0,
        on_release_handoff: Callable[[str, int], None] | None = None,
        max_kv_events_buffered: int = _DEFAULT_KV_EVENTS_MAXLEN,
    ) -> None:
        """Connect to a ``trtllm.engine.v1`` engine and start the background session.

        Args:
            endpoint: gRPC target of the engine (``host:port``, ``dns:///``, ``ipv4:``,
                ``ipv6:``, ``unix:`` or ``unix-abstract:``); validated by
                ``validate_engine_endpoint``.
            tokenizer: Frontend tokenizer used for stop strings and the CAP-02
                fingerprint check.
            llm_args: The ``LLM`` arguments; only ``return_perf_metrics`` is read, as the
                default for requests that do not set it.
            hf_model_dir: Local model directory used as the tokenizer source for the CAP-02
                fingerprint check.
            tokenizer_dir: Local tokenizer directory when it differs from the model's.
            postproc_worker_config: Must not enable postprocess workers; detokenization
                runs inline.
            is_llm_executor: Forwarded to ``GenerationExecutor``.
            ready_timeout: Seconds to wait for the engine to become ready; defaults to
                ``TLLM_ENGINE_READY_TIMEOUT`` or 1800.
            control_timeout: Deadline in seconds for control RPCs; defaults to
                ``TLLM_ENGINE_CONTROL_TIMEOUT`` or 5.
            engine_lost_timeout: Seconds of failed health checks before the engine is
                declared lost.
            health_poll_interval: Seconds between health checks.
            want_iteration_stats: Ask the engine to stream iteration stats on the session.
            check_tokenizer_fingerprint: Compare the frontend tokenizer with the engine's
                CAP-02 fingerprint at startup and after each reconnect.
            verify_tokenizer_files: Include tokenizer file hashes in that comparison; when
                False only vocab size and the EOS and BOS ids are compared.
            generation_eos_token_ids: EOS IDs from the loaded generation config for fingerprint
                checks when local tokenizer files are unavailable.
            grpc_options: Extra ``grpc.aio`` channel options.
            wait_ready: Block until the engine is ready before returning.
            start_health_watcher: Start the background health watch.
            on_engine_lost: Called once when the engine is declared lost.
            max_queued_responses: Unread responses a request may queue before it is
                cancelled as a slow consumer.
        """
        # Initialize minimal teardown attributes before validation so __del__ -> shutdown()
        # is safe even when __init__ raises early.
        self._closing = False
        self._shutdown_lock = threading.Lock()
        self._retry_shutdown_sweep = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._channel: grpc.aio.Channel | None = None
        self._control: ControlClient | None = None
        self._session: SessionClient | None = None
        self._health_task: asyncio.Task[None] | None = None
        self._kv_events_task: asyncio.Task[None] | None = None
        self._ack_tasks: set[asyncio.Task[None]] = set()
        self._release_drainer_task: asyncio.Task[None] | None = None
        self._pending_release_keys: deque[tuple[str, int]] = deque()
        self._pending_release_keys_set: set[tuple[str, int]] = set()
        self._results: dict[int, GenerationResult] = {}
        self._results_lock = threading.Lock()
        self._client_id_lock = threading.Lock()
        self._client_to_handle: dict[int, int] = {}
        self._handle_to_client: dict[int, int] = {}
        self._client_session_gen: dict[int, int] = {}
        self._client_phase: dict[int, int] = {}
        self._client_handoff_key: dict[int, tuple[str, int]] = {}
        self._client_accepted: set[int] = set()
        self._client_cancel_requested: set[int] = set()
        self._client_streams: dict[int, RequestStream] = {}
        self._stop_entries_by_client: dict[
            int, tuple[list[tuple[int | str, tuple[int, ...]]], set[int]]
        ] = {}
        self._frag_states: dict[tuple[int, int], _FragmentAssemblyState] = {}
        self._wire_decode_logged_handles: set[int] = set()
        self._close_task: asyncio.Task[None] | None = None
        # Holds the session close started on engine loss; the loop keeps only weak task refs.
        self._engine_lost_close_task: asyncio.Task[None] | None = None
        self._session_gen = 0
        self._engine_dead = False
        self._engine_lost_notified = False
        self._healthy = False
        self._verified_ready = False
        self._reconnecting = False
        self._cap_notice_gen = 0
        self._server_info_cache: _GetInfoRespProto | None = None
        self._mapper: RequestMapper | None = None
        self._capabilities = CapabilityCache()
        self._verified_caps_snapshot: pb.capabilities_pb2.Capabilities | None = None
        self._last_iter_seen_by_rank: dict[int | None, int] = {}
        self._last_load_stat_key: tuple[int, int, int, int, DisaggLoadSnapshot | None] | None = None
        self._pending_stats_deque: deque[dict[str, object]] = deque()
        self._kv_events_lock = threading.Lock()
        self._kv_events_buf: deque[dict[str, object]] = deque()
        self._kv_events_last_id: int | None = None
        self._kv_events_buf_overflowed = False
        self._kv_events_push_fallback_pull = False
        self._kv_events_max_buffered = _DEFAULT_KV_EVENTS_MAXLEN
        self._kv_events_wake = threading.Event()
        self._server_role: str | None = None
        self._is_launcher = True
        self._on_release_handoff: Callable[[str, int], None] | None = None
        self._prompt_tail_policy: PromptTailPolicy | None = None
        self.doing_shutdown = False
        self._fatal_error: BaseException | None = None

        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig()
        if postproc_worker_config.enabled:
            raise ValueError(
                "TLLM_ENGINE_ENDPOINT runs inline detokenization and does not support "
                "num_postprocess_workers > 0"
            )

        self.endpoint = validate_engine_endpoint(endpoint)
        self._tokenizer = tokenizer
        self._llm_args = llm_args
        self._hf_model_dir = str(hf_model_dir) if hf_model_dir is not None else ""
        self._tokenizer_dir = str(tokenizer_dir) if tokenizer_dir is not None else ""
        self._ready_timeout = (
            float(ready_timeout)
            if ready_timeout is not None
            else parse_engine_timeout_env(ENGINE_READY_TIMEOUT_ENV, DEFAULT_READY_TIMEOUT_S)
        )
        self._control_timeout = (
            float(control_timeout)
            if control_timeout is not None
            else parse_engine_timeout_env(ENGINE_CONTROL_TIMEOUT_ENV, DEFAULT_CONTROL_TIMEOUT_S)
        )
        if not (0.0 < self._ready_timeout < float("inf")):
            raise ValueError(
                f"ready_timeout must be a finite number greater than 0, got {self._ready_timeout!r}"
            )
        if not (0.0 < self._control_timeout < float("inf")):
            raise ValueError(
                f"control_timeout must be a finite number greater than 0, got {self._control_timeout!r}"
            )
        self._engine_lost_timeout = float(engine_lost_timeout)
        if not (0.0 < self._engine_lost_timeout < float("inf")):
            raise ValueError(
                "engine_lost_timeout must be a finite number greater than 0, "
                f"got {self._engine_lost_timeout!r}"
            )
        self._health_poll_interval = float(health_poll_interval)
        if not (0.0 < self._health_poll_interval < float("inf")):
            raise ValueError(
                "health_poll_interval must be a finite number greater than 0, "
                f"got {self._health_poll_interval!r}"
            )
        if (
            isinstance(max_queued_responses, bool)
            or not isinstance(max_queued_responses, int)
            or max_queued_responses < 1
        ):
            raise ValueError(
                f"max_queued_responses must be an integer >= 1, got {max_queued_responses!r}"
            )
        self._max_queued_responses = int(max_queued_responses)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._check_fingerprint = bool(check_tokenizer_fingerprint)
        self._verify_tokenizer_files = bool(verify_tokenizer_files)
        self._generation_eos_token_ids = generation_eos_token_ids
        self._grpc_options: list[tuple[str, object]] = list(grpc_options)
        self._on_engine_lost = on_engine_lost
        self._on_release_handoff = on_release_handoff
        if server_role is None:
            self._server_role = None
        elif hasattr(server_role, "name"):
            self._server_role = str(server_role.name).strip().lower() or None
        else:
            self._server_role = str(server_role).strip().lower() or None
        if isinstance(frontend_id, bool) or not isinstance(frontend_id, int) or frontend_id < 0:
            raise ValueError(f"frontend_id must be a non-negative integer, got {frontend_id!r}")
        self._is_launcher = frontend_id == 0
        if (
            isinstance(max_kv_events_buffered, bool)
            or not isinstance(max_kv_events_buffered, int)
            or max_kv_events_buffered < 1
        ):
            raise ValueError(
                f"max_kv_events_buffered must be an integer >= 1, got {max_kv_events_buffered!r}"
            )
        self._kv_events_max_buffered = min(int(max_kv_events_buffered), _MAX_KV_EVENTS_MAXLEN)
        raw_tail = getattr(llm_args, "gen_prompt_tail_tokens", None)
        if isinstance(raw_tail, int) and not isinstance(raw_tail, bool) and raw_tail > 0:
            self._prompt_tail_policy = PromptTailPolicy(raw_tail)

        super().__init__(
            num_postprocess_workers=0,
            postprocess_tokenizer_dir=None,
            is_llm_executor=is_llm_executor,
        )

        self._start_event_loop_thread()
        try:
            startup_timeout = (
                self._ready_timeout
                + self._control_timeout
                + min(self._ready_timeout, max(self._control_timeout, 10.0))
                + 15.0
            )
            self._run_coro_sync(
                self._async_start(
                    wait_ready=wait_ready,
                    start_health_watcher=start_health_watcher,
                ),
                timeout=startup_timeout,
            )
        except BaseException:
            self.shutdown()
            raise

    @property
    def capabilities(self) -> CapabilityCache:
        return self._capabilities

    @property
    def disagg_transfer_backend(self) -> str:
        return self._capabilities.disagg_transfer_backend

    @property
    def server_role(self) -> str | None:
        return self._server_role

    def _snapshot_verified_caps(self) -> None:
        snap = pb.capabilities_pb2.Capabilities()
        snap.CopyFrom(self._capabilities.capabilities)
        self._verified_caps_snapshot = snap

    def _client_phase_map(self) -> dict[int, int]:
        phases = self.__dict__.get("_client_phase")
        if not isinstance(phases, dict):
            phases = {}
            self._client_phase = phases
        return phases

    def _client_handoff_key_map(self) -> dict[int, tuple[str, int]]:
        keys = self.__dict__.get("_client_handoff_key")
        if not isinstance(keys, dict):
            keys = {}
            self._client_handoff_key = keys
        return keys

    def _client_accepted_set(self) -> set[int]:
        accepted = self.__dict__.get("_client_accepted")
        if not isinstance(accepted, set):
            accepted = set()
            self._client_accepted = accepted
        return accepted

    def _client_cancel_requested_set(self) -> set[int]:
        cancelled = self.__dict__.get("_client_cancel_requested")
        if not isinstance(cancelled, set):
            cancelled = set()
            self._client_cancel_requested = cancelled
        return cancelled

    def _client_streams_map(self) -> dict[int, RequestStream]:
        streams = self.__dict__.get("_client_streams")
        if not isinstance(streams, dict):
            streams = {}
            self._client_streams = streams
        return streams

    def _pending_release_state(self) -> tuple[deque[tuple[str, int]], set[tuple[str, int]]]:
        q = self.__dict__.get("_pending_release_keys")
        if not isinstance(q, deque):
            q = deque()
            self._pending_release_keys = q
        s = self.__dict__.get("_pending_release_keys_set")
        if not isinstance(s, set):
            s = set()
            self._pending_release_keys_set = s
        return q, s

    def _kv_events_lock_obj(self) -> threading.Lock:
        lock = self.__dict__.get("_kv_events_lock")
        if lock is None:
            lock = threading.Lock()
            self._kv_events_lock = lock
        return lock

    def _kv_events_buf_obj(self) -> deque[dict[str, object]]:
        buf = self.__dict__.get("_kv_events_buf")
        if not isinstance(buf, deque):
            buf = deque()
            self._kv_events_buf = buf
        return buf

    def _kv_events_wake_obj(self) -> threading.Event:
        wake = self.__dict__.get("_kv_events_wake")
        if not isinstance(wake, threading.Event):
            wake = threading.Event()
            self._kv_events_wake = wake
        return wake

    def _start_event_loop_thread(self) -> None:
        ready_evt = threading.Event()
        start_error: list[BaseException] = []

        def _thread_main() -> None:
            loop: asyncio.AbstractEventLoop | None = None
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
            except BaseException as exc:
                start_error.append(exc)
                ready_evt.set()
                return
            ready_evt.set()
            try:
                loop.run_forever()
            finally:
                try:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception as exc:
                    logger.debug(f"gRPC proxy event loop teardown error (ignored): {exc!r}")
                finally:
                    loop.close()
                    # Clear only after teardown, so a concurrent shutdown() still waits for it.
                    with self._shutdown_lock:
                        if self._loop is loop:
                            self._loop = None
                        if self._thread is threading.current_thread():
                            self._thread = None

        thread = threading.Thread(
            target=_thread_main,
            name="grpc_proxy_event_loop",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        ready_evt.wait()
        if start_error:
            raise start_error[0]

    def _run_coro_sync(self, coro: Awaitable[_T], *, timeout: float | None = None) -> _T:
        loop = self._loop
        if loop is None or loop.is_closed():
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            raise EngineUnavailableError("gRPC proxy event loop is not running")
        if self._thread is not None and threading.current_thread() is self._thread:
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            raise RuntimeError(
                "Synchronous GenerationExecutorGrpcProxy methods cannot be called "
                "from the proxy's own event loop thread"
            )
        try:
            fut: concurrent.futures.Future[_T] = asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError as exc:
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            raise EngineUnavailableError("gRPC proxy event loop is not running") from exc
        try:
            return fut.result(timeout=timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            fut.cancel()
            raise

    def _caps_proto(self) -> _CapabilitiesProto:
        return cast("_CapabilitiesProto", self._capabilities.capabilities)

    def _return_perf_metrics_default(self) -> bool:
        return bool(
            getattr(self._llm_args, "return_perf_metrics", False)
            if self._llm_args is not None
            else False
        )

    async def _async_start(
        self,
        *,
        wait_ready: bool = True,
        start_health_watcher: bool = True,
    ) -> None:
        if self._channel is not None or self._session is not None:
            raise EngineClientError("GenerationExecutorGrpcProxy is already started")
        self._closing = False
        self._engine_lost_notified = False

        merged_opts: dict[str, object] = dict(_DEFAULT_CHANNEL_OPTIONS)
        merged_opts.update(self._grpc_options)
        all_opts = list(merged_opts.items())
        channel_max_send = 64 << 20
        raw_max_send = merged_opts.get("grpc.max_send_message_length")
        if (
            isinstance(raw_max_send, int)
            and not isinstance(raw_max_send, bool)
            and raw_max_send > 0
        ):
            channel_max_send = raw_max_send

        self._channel = grpc.aio.insecure_channel(self.endpoint, options=all_opts)
        self._control = ControlClient(self._channel, timeout=self._control_timeout)
        try:
            if wait_ready:
                await self._wait_until_ready()

            try:
                info_resp = cast(
                    "_GetInfoRespProto",
                    await self._control.get_info(timeout=self._control_timeout),
                )
                self._server_info_cache = info_resp
                self._capabilities.update(cast(ProtoMessage, info_resp.capabilities))
            except grpc.aio.AioRpcError as exc:
                logger.debug(
                    f"GetInfo before SessionOpen failed ({exc.code().name}); "
                    "relying on SessionAccepted"
                )

            self._session = SessionClient(
                self._channel,
                endpoint=self.endpoint,
                capabilities=self._capabilities,
                want_iteration_stats=self._want_iteration_stats,
                accumulate_tokens=False,
                channel_max_send_bytes=channel_max_send,
                max_queued_rows=self._max_queued_responses,
                on_notice=self._on_session_notice,
                on_disconnect=self._on_session_disconnect,
                frame_sink=self._on_frame_rows,
                on_sink_error=self._on_session_sink_error,
            )
            await self._session.open(
                timeout=min(self._ready_timeout, max(self._control_timeout, 10.0))
            )
            self._session_gen += 1
            await self._verify_session_tokenizer()
            if self._closing or self._engine_is_lost() or not self._session.connected:
                raise EngineStartupError("Engine session closed during tokenizer verification")
            if self._server_role is not None:
                validate_server_role(self._capabilities, self._server_role)
            elif self._capabilities.supports_disagg:
                validate_disagg_integrity(self._capabilities)
            self._snapshot_verified_caps()
        except BaseException:
            if self._session is not None:
                try:
                    await self._session.close(cancel_inflight=True)
                except Exception as close_exc:
                    logger.debug(f"Startup cleanup: session close failed: {close_exc!r}")
                self._session = None
            if self._channel is not None:
                try:
                    await self._channel.close()
                except Exception as close_exc:
                    logger.debug(f"Startup cleanup: channel close failed: {close_exc!r}")
                self._channel = None
            self._control = None
            self._verified_ready = False
            self._reconnecting = False
            raise

        self._build_request_mapper()
        self._verified_ready = True
        self._reconnecting = False
        self._healthy = True
        self._maybe_start_kv_events_task()
        if start_health_watcher:
            self._health_task = asyncio.create_task(
                self._watch_health(), name="grpc-proxy-health-watcher"
            )

    async def _verify_session_tokenizer(self) -> None:
        """Compute local tokenizer fingerprint off the event loop and compare with live caps."""
        if not self._check_fingerprint or self._tokenizer is None:
            return
        if not self._capabilities.has_tokenizer_fingerprint(
            verify_files=self._verify_tokenizer_files
        ):
            return
        local_fp = await asyncio.to_thread(self._compute_local_tokenizer_fingerprint)
        if local_fp is None:
            return
        # A live refresh that drops the advertised fingerprint mid-check must not bypass CAP-02.
        if not self._capabilities.has_tokenizer_fingerprint(
            verify_files=self._verify_tokenizer_files
        ):
            raise EngineStartupError("Engine tokenizer fingerprint disappeared during verification")
        # Compare against the latest capability snapshot so equivalent refreshes (e.g. reordered
        # EOS IDs or updated file hashes in memory-only mode) pass while real mismatches fail.
        self._capabilities.verify_local_tokenizer_fingerprint(
            local_fp,
            strict=True,
            verify_files=self._verify_tokenizer_files,
        )

    def _compute_local_tokenizer_fingerprint(self) -> LocalTokenizerFingerprint | None:
        """Compute the local CAP-02 tokenizer fingerprint without touching event-loop state.

        Without local tokenizer files (``verify_tokenizer_files=False``) only the
        in-memory fields (vocab size, EOS and BOS ids) are collected.
        """
        if self._tokenizer is None:
            return None
        return CapabilityCache.fingerprint_local_tokenizer(
            self._tokenizer,
            self._hf_model_dir or None,
            tokenizer_dir=self._tokenizer_dir or None,
            strict=True,
            verify_files=self._verify_tokenizer_files,
            generation_eos_token_ids=self._generation_eos_token_ids,
        )

    def _build_request_mapper(self) -> None:
        return_perf_metrics_default = self._return_perf_metrics_default()
        caps = self._caps_proto()
        extra_eos = list(caps.model.eos_token_ids) if caps.HasField("model") else []
        self._mapper = RequestMapper(
            self._capabilities,
            tokenizer=self._tokenizer,
            extra_eos_token_ids=extra_eos,
            return_perf_metrics_default=return_perf_metrics_default,
        )

    async def _wait_until_ready(self) -> None:
        assert self._control is not None
        deadline = time.monotonic() + self._ready_timeout
        last_err = "engine not ready"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise EngineStartupError(
                    f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                    f"{self.endpoint}: {last_err}"
                )
            try:
                rpc_timeout = min(self._control_timeout, 2.0, remaining)
                resp = cast("_HealthRespProto", await self._control.health(timeout=rpc_timeout))
                if resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                ):
                    if time.monotonic() <= deadline:
                        return
                    raise EngineStartupError(
                        f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                        f"{self.endpoint}: readiness arrived after deadline"
                    )
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    raise EngineStartupError(
                        f"Engine at {self.endpoint} reported HEALTH_STATE_DEAD during startup"
                    )
                last_err = f"HealthState={resp.state}"
            except grpc.aio.AioRpcError as exc:
                last_err = f"{exc.code().name}: {exc.details()}"
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise EngineStartupError(
                    f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                    f"{self.endpoint}: {last_err}"
                )
            await asyncio.sleep(min(0.1, remaining))

    async def _on_session_reconnected(self) -> None:
        # Reset per-session stats state immediately because the reader can already push new rows
        # while GetInfo or verification yields. Without a protocol-level engine/stats epoch ID,
        # reconnect conservatively isolates sessions (same-engine reconnects may re-read retained
        # ring records or drop an in-flight timed-out batch from the prior session).
        self._last_iter_seen_by_rank.clear()
        self._last_load_stat_key = None
        self._pending_stats_deque = deque()
        prev_snap = self._verified_caps_snapshot
        fetched_caps: ProtoMessage | None = None
        cap_gen_before = self._cap_notice_gen
        if self._control is not None:
            try:
                info_resp = cast(
                    "_GetInfoRespProto",
                    await self._control.get_info(timeout=self._control_timeout),
                )
                self._server_info_cache = info_resp
                if self._cap_notice_gen == cap_gen_before:
                    fetched_caps = cast(ProtoMessage, info_resp.capabilities)
            except grpc.aio.AioRpcError:
                # The cached info may describe the previous engine instance.
                self._server_info_cache = None
        if self._closing:
            return
        session_caps = self._capabilities.capabilities
        if prev_snap is not None:
            validate_reconnect_compatibility(
                prev_snap, session_caps, expected_role=self._server_role
            )
            if fetched_caps is not None:
                validate_reconnect_compatibility(
                    prev_snap, fetched_caps, expected_role=self._server_role
                )
        elif self._server_role is not None:
            validate_server_role(session_caps, self._server_role)
            if fetched_caps is not None:
                validate_server_role(fetched_caps, self._server_role)
        if fetched_caps is not None and self._cap_notice_gen == cap_gen_before:
            self._capabilities.update(fetched_caps)
        await self._verify_session_tokenizer()
        if self._closing or self._engine_is_lost():
            return
        self._snapshot_verified_caps()
        self._build_request_mapper()
        self._kv_events_push_fallback_pull = False
        self._maybe_start_kv_events_task(restart=True)

    def _on_session_notice(self, notice: ProtoMessage) -> None:
        typed_notice = cast("_SessionNoticeProto", notice)
        if typed_notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            if typed_notice.message:
                logger.error("Engine reported ENGINE_DEAD notice: %s", typed_notice.message)
            self._mark_engine_lost("Engine reported SESSION_NOTICE_KIND_ENGINE_DEAD")
        elif typed_notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            self._healthy = False
        elif typed_notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED:
            self._cap_notice_gen += 1
            notice_msg = cast("pb.session_pb2.SessionNotice", notice)
            new_caps = (
                notice_msg.capabilities
                if notice_msg.HasField("capabilities")
                else self._capabilities.capabilities
            )
            try:
                if self._verified_caps_snapshot is not None:
                    validate_reconnect_compatibility(
                        self._verified_caps_snapshot,
                        new_caps,
                        expected_role=self._server_role,
                    )
                elif self._server_role is not None:
                    validate_server_role(new_caps, self._server_role)
            except EngineStartupError as exc:
                self._mark_engine_lost(
                    "incompatible capabilities after CAPABILITIES_CHANGED",
                    log_detail=f"CAPABILITIES_CHANGED compatibility check failed: {exc}",
                )
                return
            prev_kv_mode = (
                int(self._verified_caps_snapshot.kv.events.mode)
                if (
                    self._verified_caps_snapshot is not None
                    and self._verified_caps_snapshot.HasField("kv")
                    and self._verified_caps_snapshot.kv.HasField("events")
                )
                else None
            )
            self._snapshot_verified_caps()
            self._build_request_mapper()
            if prev_kv_mode != self._capabilities.kv_events_mode:
                self._kv_events_push_fallback_pull = False
            self._maybe_start_kv_events_task()

    def _clear_client_state_locked(self, client_id: int) -> tuple[int, int] | None:
        """Remove all per-request state for ``client_id`` (caller must hold ``_results_lock``)."""
        self._results.pop(client_id, None)
        handle = self._client_to_handle.pop(client_id, None)
        session_gen = self._client_session_gen.pop(client_id, None)
        self._client_phase_map().pop(client_id, None)
        self._client_handoff_key_map().pop(client_id, None)
        self._client_accepted_set().discard(client_id)
        self._client_cancel_requested_set().discard(client_id)
        self._client_streams_map().pop(client_id, None)
        if handle is not None:
            if self._handle_to_client.get(handle) == client_id:
                self._handle_to_client.pop(handle, None)
        self._stop_entries_by_client.pop(client_id, None)
        self._wire_decode_logged_handles.discard(client_id)
        self._drop_frag_states(client_id)
        if handle is None or session_gen is None:
            return None
        return (handle, session_gen)

    def _drop_frag_states(self, client_id: int) -> None:
        """Drop the fragment reassembly state of every sequence of ``client_id``."""
        # The event-loop thread mutates _frag_states without _results_lock; list() snapshots the
        # keys in one C-level call so a concurrent insert cannot break this iteration.
        for key in [k for k in list(self._frag_states) if k[0] == client_id]:
            self._frag_states.pop(key, None)

    def _fail_all_pending_results(
        self,
        error: BaseException | str,
        *,
        blocking: bool = True,
        disconnect_error: tuple[int, str] | None = None,
    ) -> bool:
        """Fail all pending results. Return False if a lock prevents an immediate sweep."""
        async_queues_by_loop: dict[asyncio.AbstractEventLoop, list[_SyncQueue]] = {}
        if not self._results_lock.acquire(blocking=blocking):
            return False
        try:
            # A GC finalizer can run while the caller holds a result queue's mutex.
            if not blocking and any(
                isinstance(result.queue, stdlib_queue.Queue) and result.queue.mutex.locked()
                for result in self._results.values()
            ):
                return False
            pending = list(self._results.items())
            phase_map = self._client_phase_map()
            ho_map = self._client_handoff_key_map()
            accepted_set = self._client_accepted_set()
            pending_phases = dict(phase_map)
            pending_handoffs = [
                ho_key
                for cid, ho_key in ho_map.items()
                if _is_eligible_for_handoff_release(
                    phase_map.get(cid, int(pb.common_pb2.PHASE_AGGREGATED)),
                    cid in accepted_set,
                )
            ]
            self._results.clear()
            self._client_to_handle.clear()
            self._handle_to_client.clear()
            self._client_session_gen.clear()
            phase_map.clear()
            ho_map.clear()
            accepted_set.clear()
            self._client_cancel_requested_set().clear()
            self._client_streams_map().clear()
            self._stop_entries_by_client.clear()
            self._frag_states.clear()
            self._wire_decode_logged_handles.clear()
            payload: EngineDeadError | EngineRequestError | None = None
            if disconnect_error is None:
                if isinstance(error, (EngineDeadError, EngineRequestError)):
                    payload = error
                else:
                    logger.error(
                        "Failing pending requests on %s with unexpected error: %r",
                        self.endpoint,
                        error,
                    )
                    payload = EngineRequestError(
                        pb.common_pb2.ERROR_CODE_INTERNAL,
                        PUBLIC_INTERNAL_ERROR_MESSAGE,
                    )
            for client_id, result in pending:
                if disconnect_error is not None:
                    err_code, public_reason = disconnect_error
                    phase = pending_phases.get(client_id, int(pb.common_pb2.PHASE_AGGREGATED))
                    item: EngineDeadError | ErrorResponse = ErrorResponse(
                        client_id,
                        EngineRequestError(
                            err_code,
                            public_reason,
                            retry_scope=retry_scope_for_phase(phase),
                        ),
                        client_id,
                    )
                else:
                    assert payload is not None
                    item = (
                        EngineDeadError(payload.root_cause)
                        if isinstance(payload, EngineDeadError)
                        else ErrorResponse(client_id, copy.copy(payload), client_id)
                    )
                queue = result.queue
                try:
                    if isinstance(queue, _SyncQueue):
                        queue.put_nowait(item)
                        async_queues_by_loop.setdefault(queue.loop, []).append(queue)
                    else:
                        queue.put(item)
                except Exception as queue_exc:
                    logger.debug(
                        f"Failed to enqueue terminal error for request {client_id} "
                        f"(ignored): {queue_exc!r}"
                    )
        finally:
            self._results_lock.release()

        for ho_key in pending_handoffs:
            self._schedule_handoff_release(ho_key)

        for ev_loop, queues in async_queues_by_loop.items():
            try:
                _SyncQueue.notify_many(ev_loop, queues)
            except AsyncQueue.EventLoopShutdownError:
                logger.warning(
                    "grpc_proxy: EventLoopShutdownError because caller event loop is not running"
                )
        return True

    def _set_fatal_error(self, error: BaseException) -> None:
        super()._set_fatal_error(error)
        self._engine_dead = True
        self._fail_all_pending_results(EngineDeadError(error))

    def _on_session_disconnect(self, exc: BaseException | None) -> None:
        self._session_gen += 1
        if not self._closing:
            self._healthy = False
            self._verified_ready = False
        err_code, public_reason = classify_disconnect_error(exc)
        if self._engine_dead or self._fatal_error is not None:
            self._fail_all_pending_results(EngineDeadError(self._fatal_error))
        else:
            self._fail_all_pending_results(
                "",
                disconnect_error=(err_code, public_reason),
            )

    def _on_session_sink_error(self, handle: int, exc: Exception) -> None:
        """Fail the GenerationResult mapped to ``handle`` if frame_sink raised unexpectedly."""
        with self._results_lock:
            client_id = self._handle_to_client.get(int(handle))
            still_pending = client_id is not None and client_id in self._results
        if client_id is None or not still_pending:
            return
        logger.error(
            f"Unhandled error processing gRPC response frame for request {client_id} "
            f"(handle={handle}): {exc!r}"
        )
        self._deliver_responses(
            [
                ErrorResponse(
                    client_id,
                    EngineRequestError(
                        pb.common_pb2.ERROR_CODE_INTERNAL,
                        PUBLIC_DECODE_ERROR_MESSAGE,
                    ),
                    client_id,
                )
            ]
        )

    def _engine_is_lost(self) -> bool:
        return self._engine_dead or self._fatal_error is not None

    def _stop_background_after_engine_lost(self) -> None:
        """Cancel the health watch and close the session once the engine is declared lost."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _stop() -> None:
            task = self._health_task
            if task is not None and not task.done() and task is not asyncio.current_task():
                task.cancel()
            kv_task = self._kv_events_task
            if kv_task is not None and not kv_task.done() and kv_task is not asyncio.current_task():
                kv_task.cancel()
            rel_task = self._release_drainer_task
            if (
                rel_task is not None
                and not rel_task.done()
                and rel_task is not asyncio.current_task()
            ):
                rel_task.cancel()
            session = self._session
            if session is not None and not self._closing and self._engine_lost_close_task is None:
                close_task = loop.create_task(session.close(cancel_inflight=True))
                close_task.add_done_callback(_log_engine_lost_close_error)
                self._engine_lost_close_task = close_task

        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            _stop()
        else:
            try:
                loop.call_soon_threadsafe(_stop)
            except RuntimeError:
                pass

    def set_on_engine_lost(
        self,
        callback: Callable[[GenerationExecutorGrpcProxy], None] | None,
    ) -> None:
        """Atomically register the callback invoked when the remote engine is declared lost.

        Raises ``EngineDeadError`` if the engine was already declared lost before registration.
        """
        with self._shutdown_lock:
            if self._engine_lost_notified:
                raise EngineDeadError(
                    self._fatal_error
                    or RuntimeError("External trtllm.engine.v1 engine was lost during startup")
                )
            self._on_engine_lost = callback

    def _mark_engine_lost(self, reason: str, *, log_detail: str | None = None) -> None:
        with self._shutdown_lock:
            if self._engine_lost_notified:
                return
            self._engine_lost_notified = True
            callback = self._on_engine_lost
        detail = log_detail if log_detail is not None else reason
        logger.error(f"GenerationExecutorGrpcProxy lost engine {self.endpoint}: {detail}")
        self._healthy = False
        self._verified_ready = False
        self._kv_events_wake_obj().set()
        self._set_fatal_error(RuntimeError(reason))
        self._stop_background_after_engine_lost()
        if callback is not None:
            try:
                callback(self)
            except Exception as cb_exc:
                logger.warning(f"on_engine_lost callback failed (ignored): {cb_exc!r}")

    async def _watch_health(self) -> None:
        lost_since: float | None = None
        while not self._closing:
            await asyncio.sleep(self._health_poll_interval)
            if self._closing or self._engine_is_lost():
                return
            ok = False
            rpc_ok = False
            reason = "unknown"
            log_detail = "unknown"
            try:
                control = self._control
                if control is None:
                    return
                resp = cast("_HealthRespProto", await control.health(timeout=self._control_timeout))
                if self._closing or self._engine_is_lost():
                    return
                rpc_ok = True
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    self._mark_engine_lost("Engine reported HEALTH_STATE_DEAD")
                    return
                ok = resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                )
                reason = f"HealthState={resp.state}"
                log_detail = reason
            except grpc.aio.AioRpcError as exc:
                if self._closing or self._engine_is_lost():
                    return
                reason = f"health RPC failed ({exc.code().name})"
                log_detail = f"{reason}: {exc.details()}"
            except Exception as exc:
                if self._closing or self._engine_is_lost():
                    return
                reason = f"health check failed ({type(exc).__name__})"
                log_detail = f"{reason}: {exc}"

            if (
                ok
                and self._session is not None
                and (not self._session.connected or not self._verified_ready)
            ):
                self._reconnecting = True
                self._verified_ready = False
                reconnected_new_session = False
                verified_state = None
                try:
                    if not self._session.connected:
                        await self._session.reconnect(timeout=self._control_timeout, max_attempts=1)
                        reconnected_new_session = True
                        self._session_gen += 1
                        if self._closing or self._engine_is_lost():
                            try:
                                await self._session.close(cancel_inflight=True)
                            except Exception as close_exc:
                                logger.debug(f"Session close on shutdown failed: {close_exc!r}")
                            return
                    verified_state = self._session.state
                    await self._on_session_reconnected()
                    if self._closing or self._engine_is_lost():
                        return
                    if (
                        self._session is None
                        or not self._session.connected
                        or self._session.state is not verified_state
                    ):
                        ok = False
                        reason = "session disconnected during post-reconnect verification"
                        log_detail = reason
                    else:
                        self._verified_ready = True
                except EngineStartupError as exc:
                    if reconnected_new_session or exc.fatal:
                        try:
                            await self._session.close(cancel_inflight=True)
                        except Exception as close_exc:
                            logger.debug(f"Session close failed: {close_exc!r}")
                    if self._closing:
                        return
                    if exc.fatal:
                        self._mark_engine_lost(
                            "post-reconnect engine compatibility verification failed",
                            log_detail=f"post-reconnect verification failed: {exc}",
                        )
                        return
                    ok = False
                    reason = "session reconnect timed out or rejected"
                    log_detail = f"session reconnect transient failure: {exc}"
                except Exception as exc:
                    if reconnected_new_session and self._session is not None:
                        try:
                            await self._session.close(cancel_inflight=True)
                        except Exception as close_exc:
                            logger.debug(f"Session close failed: {close_exc!r}")
                    if self._closing:
                        return
                    ok = False
                    reason = f"session reconnect failed ({type(exc).__name__})"
                    log_detail = f"session reconnect failed: {exc}"
                finally:
                    self._reconnecting = False

            if self._closing or self._engine_is_lost():
                return

            is_draining = (
                self._session is not None and self._session.connected and self._session.draining
            )
            if is_draining:
                self._healthy = False
                if rpc_ok:
                    lost_since = None
                    continue

            self._healthy = ok
            if ok:
                lost_since = None
                continue

            now = time.monotonic()
            if lost_since is None:
                lost_since = now
            elif now - lost_since >= self._engine_lost_timeout:
                self._mark_engine_lost(
                    f"Engine unhealthy for {now - lost_since:.1f}s ({reason})",
                    log_detail=f"Engine unhealthy for {now - lost_since:.1f}s ({log_detail})",
                )
                return

    def _get_next_client_id(self) -> int:
        with self._client_id_lock:
            return super()._get_next_client_id()

    def _pop_result_mapping(self, client_id: int) -> tuple[int, int] | None:
        with self._results_lock:
            return self._clear_client_state_locked(client_id)

    def _normalize_request_error(
        self, client_id: int, error: EngineRequestError
    ) -> EngineRequestError:
        """Normalize ``ERROR_CODE_CONTEXT_TOO_LONG`` errors into the standard context-length text."""
        if error.code != pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG:
            return error
        if is_context_length_exceeded_message(str(error)):
            return error
        prompt_len: int | None = None
        with self._results_lock:
            res = self._results.get(client_id)
            if res is not None:
                req_tokens = getattr(
                    getattr(res, "_generation_request", None), "prompt_token_ids", None
                )
                if isinstance(req_tokens, Sequence):
                    prompt_len = len(req_tokens)
        caps = self._caps_proto()
        cap_max_seq = int(caps.model.max_seq_len) if caps.HasField("model") else 0
        if prompt_len is None or prompt_len <= 0:
            return error
        max_ctx = cap_max_seq if cap_max_seq > 0 else prompt_len
        if max_ctx <= 0:
            return error
        msg = context_length_exceeded_message(
            max_context_length=max_ctx,
            num_prompt_tokens=prompt_len,
        )
        detail = error.engine_message.strip()
        if detail:
            msg = f"{msg} ({detail})"
        return EngineRequestError(
            error.code,
            msg,
            retry_scope=error.retry_scope,
            field=error.field,
            engine_fatal=error.engine_fatal,
            http_status=error.http_status,
        )

    def _typed_row_errors(
        self,
        finalized: list[ZmqStepResponse | ErrorResponse | ResponseWrapper],
        step_rsps: Sequence[ZmqStepResponse],
        *,
        decode_error_client_ids: set[int] | frozenset[int] = frozenset(),
    ) -> list[ZmqStepResponse | ErrorResponse | ResponseWrapper]:
        """Turn string ``ErrorResponse`` items of rows that carry ErrorInfo into typed errors.

        ``finalize_step_responses`` keeps only the error message; the matching decoded row
        still holds the ErrorInfo fields, which become an ``EngineRequestError`` so the
        caller keeps the error code, retry scope, field and HTTP status under the public
        error policy.
        """
        info_by_client: dict[int, dict[str, object]] = {
            int(rsp.client_id): rsp.error_info
            for rsp in step_rsps
            if rsp.has_error() and isinstance(rsp.error_info, dict)
        }
        if not info_by_client and not any(
            isinstance(item, ErrorResponse) and isinstance(item.error_msg, str)
            for item in finalized
        ):
            return finalized
        out: list[ZmqStepResponse | ErrorResponse | ResponseWrapper] = []
        for item in finalized:
            if not (isinstance(item, ErrorResponse) and isinstance(item.error_msg, str)):
                out.append(item)
                continue
            cid = int(item.client_id)
            info = info_by_client.get(cid)
            if info is None:
                if cid in decode_error_client_ids:
                    out.append(
                        ErrorResponse(
                            item.client_id,
                            EngineRequestError(
                                pb.common_pb2.ERROR_CODE_INTERNAL,
                                PUBLIC_DECODE_ERROR_MESSAGE,
                            ),
                            item.request_id,
                        )
                    )
                    continue
                logger.error(
                    "Untyped string error from %s for request %d: %r",
                    self.endpoint,
                    cid,
                    item.error_msg,
                )
                out.append(
                    ErrorResponse(
                        item.client_id,
                        EngineRequestError(
                            pb.common_pb2.ERROR_CODE_INTERNAL,
                            PUBLIC_INTERNAL_ERROR_MESSAGE,
                        ),
                        item.request_id,
                    )
                )
                continue
            if info.get("local_decode_error") is True:
                out.append(
                    ErrorResponse(
                        item.client_id,
                        EngineRequestError(
                            pb.common_pb2.ERROR_CODE_INTERNAL,
                            PUBLIC_DECODE_ERROR_MESSAGE,
                        ),
                        item.request_id,
                    )
                )
                continue
            raw_msg = info.get("message")
            proto_info = pb.common_pb2.ErrorInfo(
                message=raw_msg if isinstance(raw_msg, str) else str(item.error_msg)
            )
            for key in ("code", "retry_scope"):
                value = info.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    setattr(proto_info, key, value)
            proto_info.engine_fatal = info.get("engine_fatal") is True
            field = info.get("field")
            if isinstance(field, str) and field:
                proto_info.field = field
            typed = self._normalize_request_error(
                int(item.client_id),
                error_info_to_exception(proto_info, target=self.endpoint),
            )
            out.append(ErrorResponse(item.client_id, typed, item.request_id))
        return out

    def _deliver_responses(
        self, items: Sequence[ZmqStepResponse | ErrorResponse | ResponseWrapper]
    ) -> None:
        async_queues_by_loop: dict[asyncio.AbstractEventLoop, list[_SyncQueue]] = {}
        overflow_handles_to_abort: list[tuple[int, int]] = []
        handoffs_to_release: list[tuple[str, int]] = []
        for res in items:
            client_id = int(res.client_id)
            with self._results_lock:
                result = self._results.get(client_id)
                if result is None:
                    continue
                inner = res._response if isinstance(res, ResponseWrapper) else res
                is_terminal = isinstance(inner, ErrorResponse) or (
                    isinstance(inner, ZmqStepResponse)
                    and (
                        inner.has_error()
                        or bool(
                            inner.result is not None
                            and cast("_StepResultLike", inner.result).is_final
                        )
                    )
                )
                queue = result.queue
                if not is_terminal and _queue_depth(queue) >= self._max_queued_responses:
                    req_phase = self._client_phase_map().get(
                        client_id, int(pb.common_pb2.PHASE_AGGREGATED)
                    )
                    was_accepted = client_id in self._client_accepted_set()
                    ho_key = self._client_handoff_key_map().get(client_id)
                    cleared = self._clear_client_state_locked(client_id)
                    if cleared is not None:
                        overflow_handles_to_abort.append(cleared)
                    if ho_key is not None and _is_eligible_for_handoff_release(
                        req_phase, was_accepted
                    ):
                        handoffs_to_release.append(ho_key)
                    overflow_err = ErrorResponse(
                        client_id,
                        EngineRequestError(
                            pb.common_pb2.ERROR_CODE_SLOW_CONSUMER,
                            f"Slow consumer queue overflow: {self._max_queued_responses} "
                            "unread responses buffered",
                            retry_scope=retry_scope_for_phase(req_phase),
                        ),
                        client_id,
                    )
                    # The request is failed, so deliver the error ahead of the backlog.
                    _put_front(queue, overflow_err)
                    if isinstance(queue, _SyncQueue):
                        async_queues_by_loop.setdefault(queue.loop, []).append(queue)
                    continue

                if is_terminal:
                    self._clear_client_state_locked(client_id)

                if isinstance(queue, _SyncQueue):
                    queue.put_nowait(res)
                    async_queues_by_loop.setdefault(queue.loop, []).append(queue)
                else:
                    queue.put(res)

        for ho_key in handoffs_to_release:
            self._schedule_handoff_release(ho_key)

        if overflow_handles_to_abort:
            loop = self._loop
            for handle, expected_gen in overflow_handles_to_abort:
                if self._thread is not None and threading.current_thread() is self._thread:
                    self._abort_handle_on_loop(
                        handle,
                        pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                        expected_gen,
                    )
                elif loop is not None and not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(
                            self._abort_handle_on_loop,
                            handle,
                            pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                            expected_gen,
                        )
                    except RuntimeError:
                        pass

        for ev_loop, queues in async_queues_by_loop.items():
            try:
                _SyncQueue.notify_many(ev_loop, queues)
            except AsyncQueue.EventLoopShutdownError:
                logger.warning(
                    "grpc_proxy: EventLoopShutdownError because caller event loop is not running"
                )

    def _validate_inline_tensor_refs(
        self, tensors: Sequence[_OutputTensorProto], location: str
    ) -> None:
        for tensor in tensors:
            if not tensor.HasField("ref"):
                continue
            ref_kind = tensor.ref.WhichOneof("location")
            if ref_kind in ("shm", "cuda_ipc", "blob"):
                raise EngineProtocolError(
                    f"{location} tensor delivery {ref_kind!r} is not supported on inline-only client"
                )

    def _validate_inline_row_extra(self, extra: ProtoMessage | bytes | None) -> None:
        """Reject non-inline RowExtra payloads (SHM/CUDA_IPC/blob) on the inline-only gRPC client."""
        if extra is None:
            return
        if isinstance(extra, (bytes, bytearray, memoryview)):
            msg = pb.output_pb2.RowExtra()
            msg.ParseFromString(bytes(extra))
            typed_extra = cast("_RowExtraProto", msg)
        else:
            typed_extra = cast("_RowExtraProto", extra)
        if typed_extra.HasField("prompt_info"):
            pinfo = typed_extra.prompt_info
            if pinfo.HasField("prompt_logprobs"):
                ref_kind = pinfo.prompt_logprobs.WhichOneof("payload_ref")
                if ref_kind in ("shm", "blob"):
                    raise EngineProtocolError(
                        f"PromptLogprobs payload_ref={ref_kind} is not supported on inline-only client"
                    )
            self._validate_inline_tensor_refs(pinfo.tensors, "PromptInfo")
        self._validate_inline_tensor_refs(typed_extra.tensors, "RowExtra")
        if typed_extra.HasField("final_info"):
            finfo = typed_extra.final_info
            if finfo.HasField("time_breakdown"):
                ref_kind = finfo.time_breakdown.WhichOneof("payload_ref")
                if ref_kind in ("shm", "blob"):
                    raise EngineProtocolError(
                        f"TimeBreakdown payload_ref={ref_kind} is not supported on inline-only client"
                    )
            self._validate_inline_tensor_refs(finfo.tensors, "FinalInfo")

    def _validate_frame_row_bounds(
        self, row: wire_codec.FrameRow, gen_res: GenerationResult | None
    ) -> None:
        """Validate sequence index and replace_from bounds against the submitted request."""
        if gen_res is None:
            return
        sp = getattr(gen_res, "sampling_params", None)
        if sp is None:
            return
        n_raw = getattr(sp, "n", 1)
        n_val = int(n_raw) if n_raw is not None else 1
        best_of_raw = getattr(sp, "best_of", None)
        best_of = int(best_of_raw) if best_of_raw is not None else n_val
        seq = int(row.seq)
        if seq < 0 or seq >= best_of:
            raise EngineProtocolError(
                f"Response row seq={seq} out of range [0, {best_of}) for request {row.handle}"
            )
        if (
            not getattr(sp, "use_beam_search", False)
            and int(row.replace_from) != wire_codec.NO_REPLACE_FROM
        ):
            raise EngineProtocolError(
                f"Unexpected replace_from={row.replace_from} on non-beam request {row.handle}"
            )

    def _reassemble_step_fragments(self, step_rsp: ZmqStepResponse) -> None:
        """Reassemble multi-row ``has_more`` PromptLogprobs and TimeBreakdown fragments in place."""
        res = step_rsp.result
        if res is None:
            return
        step_res = cast("_StepResultLike", res)
        key = (int(step_rsp.client_id), int(step_res.sequence_index))
        is_terminal_row = bool(
            step_res.row_flags & (wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE)
        )
        is_cancelled_row = bool(
            step_res.finish_reasons
            and all(_is_cancelled_reason(fr) for fr in step_res.finish_reasons)
        )
        st = self._frag_states.get(key)
        if isinstance(res, ZmqStepResult):
            if res.prompt_logprobs is not None:
                _check_prompt_logprobs_span(res.prompt_logprobs)
                if st is None and bool(res.prompt_logprobs.get("has_more", False)):
                    st = _FragmentAssemblyState()
                    self._frag_states[key] = st
                if st is not None:
                    res.prompt_logprobs = st.feed_prompt_logprobs(res.prompt_logprobs)
            if res.time_breakdown_metrics is not None:
                if st is None and bool(res.time_breakdown_metrics.get("has_more", False)):
                    st = _FragmentAssemblyState()
                    self._frag_states[key] = st
                if st is not None:
                    res.time_breakdown_metrics = st.feed_time_breakdown(res.time_breakdown_metrics)
        if step_res.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
            # REQUEST_DONE ends every sequence of the request, so no sibling sequence may
            # still be waiting for continuation rows.
            # abort_request() may clear these keys from another thread, so pop each one once
            # and skip keys that are already gone.
            sibling_keys = [k for k in list(self._frag_states) if k[0] == key[0] and k != key]
            incomplete: list[tuple[int, int]] = []
            for sibling_key in sibling_keys:
                sibling = self._frag_states.pop(sibling_key, None)
                if sibling is not None and (sibling.plp_active or sibling.tb_active):
                    incomplete.append(sibling_key)
            if incomplete and not is_cancelled_row:
                self._frag_states.pop(key, None)
                raise EngineProtocolError(
                    f"Incomplete continuation on sequence {incomplete[0][1]} at REQUEST_DONE "
                    f"(client_id={step_rsp.client_id})"
                )
        if st is not None:
            if is_terminal_row and (st.plp_active or st.tb_active):
                self._frag_states.pop(key, None)
                if is_cancelled_row:
                    return
                kind = "PromptLogprobs" if st.plp_active else "TimeBreakdown"
                raise EngineProtocolError(
                    f"Incomplete {kind} continuation on terminal row "
                    f"(client_id={step_rsp.client_id}, seq={step_res.sequence_index})"
                )
            if not st.plp_active and not st.tb_active:
                self._frag_states.pop(key, None)

    def _resolve_stop_sequence_row(
        self,
        row: wire_codec.FrameRow,
        stop_meta: tuple[list[tuple[int | str, tuple[int, ...]]], set[int]] | None,
    ) -> wire_codec.FrameRow:
        """Map extra-EOS STOP_SEQUENCE hits back to END_ID using mapped stop_sequence_entries."""
        if (
            int(row.finish) != pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
            or row.stop_index == wire_codec.NO_STOP_INDEX
            or stop_meta is None
        ):
            return row
        entries, user_stop_token_ids = stop_meta
        idx = int(row.stop_index)
        if not (0 <= idx < len(entries)):
            return row
        label, _seq_tokens = entries[idx]
        if isinstance(label, int) and label not in user_stop_token_ids:
            remapped = _copy_frame_row(row)
            remapped.finish = pb.common_pb2.FINISH_REASON_END_ID
            remapped.stop_index = wire_codec.NO_STOP_INDEX
            return remapped
        return row

    @staticmethod
    def _strip_row_extra_handoff(
        row: wire_codec.FrameRow, parsed_extra: pb.output_pb2.RowExtra | None
    ) -> wire_codec.FrameRow:
        if parsed_extra is None or not parsed_extra.HasField("handoff"):
            return row
        stripped = _copy_frame_row(row)
        cleaned_extra = pb.output_pb2.RowExtra()
        cleaned_extra.CopyFrom(parsed_extra)
        cleaned_extra.ClearField("handoff")
        stripped.extra = cleaned_extra
        return stripped

    def _decode_inline_row(
        self,
        row: wire_codec.FrameRow,
        frame_seq: int,
        row_errors: list[tuple[int, Exception]],
    ) -> list[ZmqStepResponse]:
        decoded_batch = _decode_frame_rows(
            [row],
            frame_seq,
            unlink_shm=False,
            failed_handles_out=row_errors,
        )
        for step_rsp in decoded_batch:
            if not step_rsp.has_error():
                self._reassemble_step_fragments(step_rsp)
        return decoded_batch

    def _decode_context_row(
        self,
        row: wire_codec.FrameRow,
        frame_seq: int,
        gen_res: GenerationResult | None,
        row_errors: list[tuple[int, Exception]],
    ) -> list[ZmqStepResponse]:
        parsed_extra = row.parsed_extra()
        max_ho = self._capabilities.disagg_max_handoff_bytes or None
        ctx_handoff = decode_context_response(
            int(row.finish),
            row_tokens=row.tokens,
            row_extra=parsed_extra,
            max_handoff_bytes=max_ho,
            prefer_torch=True,
        )
        stripped_row = self._strip_row_extra_handoff(row, parsed_extra)
        decoded_batch = self._decode_inline_row(stripped_row, frame_seq, row_errors)
        sp = getattr(gen_res, "sampling_params", None)
        length_reason = _get_finish_reason_map()[int(pb.common_pb2.FINISH_REASON_LENGTH)]
        for step_rsp in decoded_batch:
            if step_rsp.has_error():
                continue
            res = step_rsp.result
            if not isinstance(res, ZmqStepResult):
                continue
            dp = ctx_handoff.disaggregated_params
            res.context_phase_params = dp
            if dp.ctx_usage is not None:
                res.ctx_usage = dp.ctx_usage
            if ctx_handoff.terminal_case in (
                ContextTerminalCase.CONTEXT_DONE,
                ContextTerminalCase.REMOTE_TAIL,
            ):
                res.output_token_ids = [[]]
                res.log_probs = None
                res.remote_tail_start = dp.remote_tail_start
                if sp is not None and getattr(sp, "max_tokens", None) == 1:
                    res.finish_reasons = [length_reason]
        return decoded_batch

    def _on_frame_rows(self, frame_seq: int, rows: list[wire_codec.FrameRow]) -> None:
        """SessionClient frame_sink callback running on the background asyncio loop."""
        # An engine_fatal row means the engine is unusable, even when its own request is
        # no longer pending: remember it and mark the engine lost once rows are delivered.
        fatal_row = next((row for row in rows if _engine_fatal_message(row) is not None), None)
        remapped_rows: list[wire_codec.FrameRow] = []
        client_row_flags: dict[int, int] = {}
        with self._results_lock:
            results_snapshot = dict(self._results)
            client_phases = dict(self._client_phase_map())
            ho_map = self._client_handoff_key_map()
            accepted_set = self._client_accepted_set()
            streams_map = self._client_streams_map()
            for row in rows:
                client_id = self._handle_to_client.get(int(row.handle))
                if client_id is None or client_id not in self._results:
                    continue
                # Locally synthesized unsent cancels mark stream.done=True before invoking
                # frame_sink; real engine rows arrive while stream.done is still False.
                stream = streams_map.get(client_id)
                if stream is None or not (stream.cancelled_by_client and stream.done):
                    accepted_set.add(client_id)
                client_row_flags[client_id] = client_row_flags.get(client_id, 0) | int(
                    row.row_flags
                )
                stop_meta = self._stop_entries_by_client.get(client_id)
                if client_id != int(row.handle):
                    remapped = _copy_frame_row(row)
                    remapped.handle = client_id
                    row = remapped
                row = self._resolve_stop_sequence_row(row, stop_meta)
                remapped_rows.append(row)
            client_accepted = set(accepted_set)
            client_handoff_keys = dict(ho_map)

        if not remapped_rows:
            if fatal_row is not None:
                self._mark_engine_fatal_row(fatal_row)
            return

        # Decode with unlink_shm=False (gRPC sessions are inline-only and must never unlink
        # host /dev/shm paths). Disaggregated context rows are intercepted via grpc/handoff.py
        # so signed envelopes never fall through to the ZMQ disagg_codec path.
        row_errors: list[tuple[int, Exception]] = []
        failed_cids: set[int] = set()
        step_rsps: list[ZmqStepResponse] = []
        handoffs_to_release: list[tuple[str, int]] = []
        released_cids: set[int] = set()
        for row in remapped_rows:
            cid = int(row.handle)
            if cid in failed_cids:
                continue
            req_phase = client_phases.get(cid, int(pb.common_pb2.PHASE_AGGREGATED))
            finish_code = int(row.finish)
            is_context_only = req_phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY)
            is_context_done = finish_code == int(pb.common_pb2.FINISH_REASON_CONTEXT_DONE)
            try:
                gen_res = results_snapshot.get(cid)
                self._validate_frame_row_bounds(row, gen_res)
                self._validate_inline_row_extra(row.extra)

                if finish_code in _TERMINAL_NON_HANDOFF_FINISHES:
                    parsed_extra = row.parsed_extra()
                    row_err_code = (
                        int(parsed_extra.error.code)
                        if (parsed_extra is not None and parsed_extra.HasField("error"))
                        else None
                    )
                    skip_gen_release = (
                        req_phase == int(pb.common_pb2.PHASE_GENERATION_ONLY)
                        and row_err_code in _NO_RELEASE_GEN_ERROR_CODES
                    )
                    ho_key = client_handoff_keys.get(cid)
                    if (
                        ho_key is not None
                        and cid not in released_cids
                        and not skip_gen_release
                        and _is_eligible_for_handoff_release(req_phase, cid in client_accepted)
                    ):
                        released_cids.add(cid)
                        handoffs_to_release.append(ho_key)
                    stripped = self._strip_row_extra_handoff(row, parsed_extra)
                    step_rsps.extend(self._decode_inline_row(stripped, frame_seq, row_errors))
                elif is_context_done or (is_context_only and finish_code in _EARLY_STOP_FINISHES):
                    if is_context_done and not is_context_only:
                        raise EngineProtocolError(
                            "Received FINISH_REASON_CONTEXT_DONE for non-context-only request"
                        )
                    step_rsps.extend(self._decode_context_row(row, frame_seq, gen_res, row_errors))
                else:
                    parsed_extra = row.parsed_extra()
                    if parsed_extra is not None and parsed_extra.HasField("handoff"):
                        raise EngineProtocolError(
                            f"Unexpected RowExtra.handoff on finish={finish_code} row"
                        )
                    step_rsps.extend(self._decode_inline_row(row, frame_seq, row_errors))
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                struct.error,
                RuntimeError,
                DecodeError,
                EngineProtocolError,
            ) as decode_exc:
                failed_cids.add(cid)
                row_errors.append((cid, decode_exc))
                ho_key = client_handoff_keys.get(cid)
                if (
                    ho_key is not None
                    and cid not in released_cids
                    and _is_eligible_for_handoff_release(req_phase, cid in client_accepted)
                ):
                    released_cids.add(cid)
                    handoffs_to_release.append(ho_key)
                # The request fails here; no later row will clean up its fragment state.
                self._drop_frag_states(cid)
                step_rsps.append(
                    ZmqStepResponse(
                        client_id=cid,
                        request_id=cid,
                        result=None,
                        error_msg=PUBLIC_DECODE_ERROR_MESSAGE,
                        error_info={
                            "code": int(pb.common_pb2.ERROR_CODE_INTERNAL),
                            "retry_scope": int(pb.common_pb2.RETRY_SCOPE_NONE),
                            "message": PUBLIC_DECODE_ERROR_MESSAGE,
                            "engine_fatal": False,
                            "local_decode_error": True,
                        },
                        frame_seq=frame_seq,
                    )
                )

        finalized = finalize_step_responses(
            step_rsps,
            results_map=results_snapshot,
            row_errors=row_errors,
            return_perf_metrics_default=self._return_perf_metrics_default(),
            preserve_prompt_logprobs_start=True,
            preserve_logprobs_dict_format=True,
        )
        finalized = self._attach_frontend_perf_metrics(finalized, results_snapshot)

        for ho_key in handoffs_to_release:
            self._schedule_handoff_release(ho_key)

        if row_errors:
            handles_to_abort: list[tuple[int, bool]] = []
            with self._results_lock:
                for bad_cid, row_exc in row_errors:
                    if bad_cid not in self._results:
                        continue
                    if bad_cid not in self._wire_decode_logged_handles:
                        self._wire_decode_logged_handles.add(bad_cid)
                        logger.error(
                            "Failed to decode trtllm.engine.v1 response row "
                            f"for request {bad_cid}: {row_exc}"
                        )
                    handle = self._client_to_handle.get(bad_cid)
                    if handle is not None:
                        already_done = bool(
                            client_row_flags.get(bad_cid, 0) & wire_codec.ROW_FLAG_REQUEST_DONE
                        )
                        handles_to_abort.append((handle, not already_done))
            session = self._session
            if session is not None:
                for handle, send_cancel in handles_to_abort:
                    try:
                        session.abort_inflight_handle(
                            handle,
                            reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                            send_cancel=send_cancel,
                        )
                    except Exception as abort_exc:
                        logger.debug(
                            f"Failed to abort handle {handle} after decode error "
                            f"(ignored): {abort_exc}"
                        )

        decode_error_cids = {int(bad_cid) for bad_cid, _ in row_errors}
        self._deliver_responses(
            self._typed_row_errors(finalized, step_rsps, decode_error_client_ids=decode_error_cids)
        )
        if fatal_row is not None:
            self._mark_engine_fatal_row(fatal_row)

    def _attach_frontend_perf_metrics(
        self,
        items: list[ZmqStepResponse | ErrorResponse | ResponseWrapper],
        results_snapshot: dict[int, GenerationResult],
    ) -> list[ZmqStepResponse | ErrorResponse | ResponseWrapper]:
        """Fill frontend steady-clock event timings when the engine omits ``metrics.perf``.

        Leaves ``sr.result.request_perf_metrics`` untouched (None) so ``/perf_metrics`` still
        reflects engine-side timing while ``GenerationResult.record_stats`` can populate
        Prometheus request counters, token counts, and E2E/TTFT histograms.
        """
        now_s: float | None = None

        def _maybe_wrap(
            item: ZmqStepResponse | ErrorResponse | ResponseWrapper,
        ) -> ZmqStepResponse | ErrorResponse | ResponseWrapper:
            nonlocal now_s
            if isinstance(item, ResponseWrapper):
                inner = item._response
                existing_lp = item.logprobs
                existing_perf = item.request_perf_metrics
            else:
                inner = item
                existing_lp = None
                existing_perf = None
            if (
                existing_perf
                or not isinstance(inner, ZmqStepResponse)
                or inner.has_error()
                or inner.result is None
            ):
                return item
            gen_res = results_snapshot.get(inner.client_id)
            gen_req = getattr(gen_res, "_generation_request", None)
            try:
                arrival_s = _arrival_time_to_seconds(getattr(gen_req, "arrival_time", None))
            except (TypeError, ValueError):
                return item
            if gen_res is None or arrival_s is None or arrival_s <= 0.0:
                return item

            res = cast("_StepResultLike", inner.result)
            seq_idx = res.sequence_index
            if now_s is None:
                now_s = get_steady_clock_now_in_seconds()

            ft_by_seq = gen_res.__dict__.setdefault("_grpc_first_token_time_by_seq", {})
            if (
                isinstance(ft_by_seq, dict)
                and any(res.output_token_ids)
                and seq_idx not in ft_by_seq
            ):
                ft_by_seq[seq_idx] = now_s

            finish_reasons = res.finish_reasons or ()
            is_seq_final = bool(res.is_final) or any(
                not _is_not_finished_reason(fr) and not _is_cancelled_reason(fr)
                for fr in finish_reasons
            )
            if not is_seq_final:
                return item

            synth: dict[RequestEventTiming, float] = {
                RequestEventTiming.ARRIVAL_TIME: arrival_s,
                RequestEventTiming.LAST_TOKEN_TIME: now_s,
            }
            if isinstance(ft_by_seq, dict) and seq_idx in ft_by_seq:
                synth[RequestEventTiming.FIRST_TOKEN_TIME] = float(ft_by_seq[seq_idx])
            return ResponseWrapper(inner, existing_lp, synth)

        return [_maybe_wrap(item) for item in items]

    def _mark_engine_fatal_row(self, row: wire_codec.FrameRow) -> None:
        """Fail every pending request and stop admitting new ones after an engine_fatal row."""
        message = _engine_fatal_message(row) or ""
        self._mark_engine_lost(
            PUBLIC_ENGINE_FATAL_MESSAGE,
            log_detail=f"Engine reported engine_fatal for handle {int(row.handle)}: {message}",
        )

    async def _watch_stream_accepted(self, client_id: int, stream: RequestStream) -> None:
        try:
            await stream.wait_accepted()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if self._closing or self.doing_shutdown:
                return
            fatal = isinstance(exc, EngineRequestError) and exc.engine_fatal
            with self._results_lock:
                still_pending = client_id in self._results
                req_phase = self._client_phase_map().get(
                    client_id, int(pb.common_pb2.PHASE_AGGREGATED)
                )
                ho_key = self._client_handoff_key_map().pop(client_id, None)
            # Never release a context_only handoff whose SubmitAck was rejected (it may belong
            # to another active request on ALREADY_EXISTS); for generation_only, skip release on
            # invalid/duplicate handoff rejections so forged requests cannot evict a victim handoff.
            skip_gen_release = (
                isinstance(exc, EngineRequestError) and int(exc.code) in _NO_RELEASE_GEN_ERROR_CODES
            )
            if (
                ho_key is not None
                and req_phase == int(pb.common_pb2.PHASE_GENERATION_ONLY)
                and not skip_gen_release
            ):
                self._schedule_handoff_release(ho_key)
            if still_pending and not (self._engine_dead or self._fatal_error is not None):
                error: EngineRequestError
                if isinstance(exc, EngineRequestError):
                    # SessionClient already translated ErrorInfo through the public error policy;
                    # only normalize ERROR_CODE_CONTEXT_TOO_LONG into standard context-length text.
                    error = self._normalize_request_error(client_id, exc)
                else:
                    logger.error(
                        "Unexpected wait_accepted error for request %d on %s: %r",
                        client_id,
                        self.endpoint,
                        exc,
                    )
                    error = EngineRequestError(
                        pb.common_pb2.ERROR_CODE_INTERNAL,
                        PUBLIC_INTERNAL_ERROR_MESSAGE,
                    )
                self._deliver_responses([ErrorResponse(client_id, error, client_id)])
            elif still_pending:
                self._fail_all_pending_results(EngineDeadError(self._fatal_error))
            if fatal:
                self._mark_engine_lost(
                    PUBLIC_ENGINE_FATAL_MESSAGE,
                    log_detail=f"Engine rejected request {client_id} with engine_fatal: {exc}",
                )
            return

        # Real server acceptance (exclude locally synthesized unsent cancels where
        # cancelled_by_client and done are both True before wait_accepted resumes).
        if stream.cancelled_by_client and stream.done:
            return
        deferred_ho_key: tuple[str, int] | None = None
        with self._results_lock:
            if client_id in self._results:
                self._client_accepted_set().add(client_id)
                if client_id in self._client_cancel_requested_set():
                    deferred_ho_key = self._client_handoff_key_map().pop(client_id, None)
        if deferred_ho_key is not None:
            self._schedule_handoff_release(deferred_ho_key)

    async def _async_submit(
        self,
        client_id: int,
        request: GenerationRequest,
    ) -> None:
        session = self._session
        mapper = self._mapper
        if session is None or mapper is None:
            raise EngineClientError("GenerationExecutorGrpcProxy is not started")
        if self._closing or self._engine_dead or self._fatal_error is not None:
            raise EngineDeadError(
                self._fatal_error or RuntimeError("GenerationExecutorGrpcProxy is shutting down")
            )
        if self._reconnecting or not self._verified_ready:
            raise EngineUnavailableError(
                "Engine unavailable: session reconnection verification in progress"
            )

        if request.multimodal_params is not None:
            raise EngineValidationError(
                "multimodal input is not supported on this engine gRPC client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="mm",
            )
        if request.prompt_embeds is not None:
            raise EngineValidationError(
                "prompt_embeds is not supported on this engine gRPC client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="prompt_embeds",
            )

        prompt_ids = apply_prompt_truncation(request.prompt_token_ids, request.sampling_params)
        enc_ids = (
            [int(t) for t in request.encoder_input_token_ids]
            if request.encoder_input_token_ids is not None
            else None
        )
        handle = session.allocate_handle()
        session_gen = self._session_gen
        limits = cast("_SessionLimitsProto | None", session.limits)
        max_req_bytes = int(limits.max_request_bytes) if limits is not None else 0

        caps = self._caps_proto()
        caps_metrics = caps.metrics if caps.HasField("metrics") else None
        tb_supported = bool(caps_metrics is not None and caps_metrics.time_breakdown)
        perf_supported = bool(caps_metrics is not None and caps_metrics.perf)
        forced_perf = bool(caps_metrics is not None and caps_metrics.forced_perf)
        caps_sched = caps.sched if caps.HasField("sched") else None
        priority_supported = bool(
            caps_sched is not None
            and caps_sched.HasField("priority")
            and caps_sched.priority.supported
        )
        # GenerationRequest defaults priority to DEFAULT_REQUEST_PRIORITY (0.5).
        # Omit the default priority when the remote engine does not advertise
        # priority scheduling so default LLM.generate() calls are not rejected;
        # still forward any explicit non-default priority so CapabilityCache
        # rejects unsupported overrides cleanly.
        eff_priority: float | None = request.priority
        if (
            not priority_supported
            and eff_priority is not None
            and not isinstance(eff_priority, bool)
            and isinstance(eff_priority, (int, float))
            and float(eff_priority) == DEFAULT_REQUEST_PRIORITY
        ):
            eff_priority = None
        # Request the time breakdown only when RequestMapper also emits perf metrics.
        perf_emitted = perf_metrics_emitted(
            request.sampling_params,
            default_perf=bool(self._return_perf_metrics_default()),
            perf_supported=perf_supported,
            forced_perf=forced_perf,
        )
        eff_return_time_breakdown = perf_emitted and tb_supported
        # request.proto defines arrival_time_ns as a same-machine monotonic stamp, so only
        # send it over a Unix socket; a TCP engine may run on another host's clock.
        arrival_time_ns = (
            _arrival_time_to_ns(request.arrival_time) if self._endpoint_is_local_socket() else None
        )
        raw_user_stop_ids = getattr(request.sampling_params, "stop_token_ids", None)
        model_eos_stop_ids_raw = getattr(request.sampling_params, "_model_eos_stop_token_ids", None)
        model_eos_stop_ids: set[int] = (
            {int(t) for t in model_eos_stop_ids_raw} if model_eos_stop_ids_raw else set()
        )
        user_stop_token_ids: set[int] = (
            {int(t) for t in raw_user_stop_ids if int(t) not in model_eos_stop_ids}
            if raw_user_stop_ids
            else set()
        )

        # Re-check that this client_id was not cleared by a concurrent disconnect,
        # engine loss, or submit() timeout before registering mappings and submitting.
        with self._results_lock:
            if (
                client_id not in self._results
                or self._closing
                or self._engine_dead
                or self._fatal_error is not None
            ):
                session.release_allocated_handle(handle)
                if self._closing or self._engine_dead or self._fatal_error is not None:
                    raise EngineDeadError(
                        self._fatal_error
                        or RuntimeError("GenerationExecutorGrpcProxy is shutting down")
                    )
                raise EngineUnavailableError(
                    "Request cancelled or session disconnected prior to submit"
                )
            self._client_to_handle[client_id] = handle
            self._handle_to_client[handle] = client_id
            self._client_session_gen[client_id] = session_gen

        submitted = False
        prompt_tail_tokens = int(getattr(request, "_prompt_tail_tokens", 0) or 0)
        if prompt_tail_tokens <= 0 and self._prompt_tail_policy is not None:
            prompt_tail_tokens = self._prompt_tail_policy(request)
        try:
            mapped = mapper.prepare_request(
                handle=handle,
                request_id=str(client_id),
                prompt_token_ids=prompt_ids,
                encoder_input_tokens=enc_ids,
                sampling_params=request.sampling_params,
                streaming=request.streaming,
                lora_request=request.lora_request,
                disaggregated_params=request.disaggregated_params,
                cache_salt=request.cache_salt,
                kv_cache_retention_config=request.kv_cache_retention_config,
                kv_hints=request.kv_hints,
                conversation_params=request.conversation_params,
                scheduling_params=request.scheduling_params,
                priority=eff_priority,
                arrival_time_ns=arrival_time_ns,
                trace_headers=request.trace_headers,
                logit_bias=None,
                logits_processor_names=None,
                tokenizer=self._tokenizer,
                prompt_adapter_request=request.prompt_adapter_request,
                return_time_breakdown=eff_return_time_breakdown,
                prompt_tail_tokens=prompt_tail_tokens,
                validate=True,
                max_request_bytes=max_req_bytes,
            )
            with self._results_lock:
                if (
                    client_id not in self._results
                    or self._closing
                    or self._engine_dead
                    or self._fatal_error is not None
                ):
                    if self._closing or self._engine_dead or self._fatal_error is not None:
                        raise EngineDeadError(
                            self._fatal_error
                            or RuntimeError("GenerationExecutorGrpcProxy is shutting down")
                        )
                    raise EngineUnavailableError(
                        "Request cancelled or session disconnected prior to submit"
                    )
                self._client_phase_map()[client_id] = mapped.phase
                if mapped.handoff_key is not None:
                    self._client_handoff_key_map()[client_id] = mapped.handoff_key
                if mapped.stop_sequence_entries:
                    self._stop_entries_by_client[client_id] = (
                        list(mapped.stop_sequence_entries),
                        user_stop_token_ids,
                    )
            stream = session.submit(mapped.request, validate=False)
            submitted = True
            with self._results_lock:
                self._client_streams_map()[client_id] = stream
                still_live = (
                    client_id in self._results
                    and not self._closing
                    and not self._engine_dead
                    and self._fatal_error is None
                )
            if not still_live:
                if self._closing or self._engine_dead or self._fatal_error is not None:
                    raise EngineDeadError(
                        self._fatal_error
                        or RuntimeError("GenerationExecutorGrpcProxy is shutting down")
                    )
                raise EngineUnavailableError(
                    "Request cancelled or session disconnected during submit"
                )
        except BaseException:
            with self._results_lock:
                self._client_to_handle.pop(client_id, None)
                self._client_session_gen.pop(client_id, None)
                req_phase = self._client_phase_map().pop(
                    client_id, int(pb.common_pb2.PHASE_AGGREGATED)
                )
                was_accepted = client_id in self._client_accepted_set()
                self._client_accepted_set().discard(client_id)
                self._client_cancel_requested_set().discard(client_id)
                self._client_streams_map().pop(client_id, None)
                ho_key = self._client_handoff_key_map().pop(client_id, None)
                if self._handle_to_client.get(handle) == client_id:
                    self._handle_to_client.pop(handle, None)
                self._stop_entries_by_client.pop(client_id, None)
            if (
                ho_key is not None
                and submitted
                and _is_eligible_for_handoff_release(req_phase, was_accepted)
            ):
                self._schedule_handoff_release(ho_key)
            if submitted:
                if self._session_gen == session_gen:
                    session.abort_inflight_handle(
                        handle,
                        reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                        send_cancel=True,
                    )
            else:
                if self._session_gen == session_gen:
                    session.release_allocated_handle(handle)
            raise

        ack_task = asyncio.create_task(
            self._watch_stream_accepted(client_id, stream),
            name=f"grpc-proxy-ack-{client_id}",
        )
        self._ack_tasks.add(ack_task)
        ack_task.add_done_callback(self._ack_tasks.discard)

    def _abort_handle_on_loop(
        self, handle: int, reason: int, expected_session_gen: int | None = None
    ) -> None:
        if expected_session_gen is not None and self._session_gen != expected_session_gen:
            return
        session = self._session
        if session is not None:
            session.abort_inflight_handle(handle, reason=reason, send_cancel=True)

    def submit(self, request: GenerationRequest) -> GenerationResult:
        """Submit a ``GenerationRequest`` to the remote gRPC engine."""
        if self._engine_dead or self._fatal_error is not None:
            raise EngineDeadError(self._fatal_error)
        if self._closing or self.doing_shutdown:
            raise EngineDeadError(RuntimeError("GenerationExecutorGrpcProxy is shutting down"))

        # Apply truncate_prompt_tokens before building GenerationResult so its
        # prompt_token_ids, prompt logprob alignment and token counts match the wire request.
        if (
            getattr(request.sampling_params, "truncate_prompt_tokens", None) is not None
            and request.prompt_token_ids is not None
        ):
            truncated_ids = apply_prompt_truncation(
                request.prompt_token_ids, request.sampling_params
            )
            if len(truncated_ids) != len(request.prompt_token_ids):
                request.prompt_token_ids = truncated_ids

        client_id = self._get_next_client_id()
        request.set_id(client_id)
        logprob_params = self._get_logprob_params(request)

        result = GenerationResult(
            request,
            background_error_handler=self._handle_background_error,
            executor=self,
            disaggregated_params=request.disaggregated_params,
            logprob_params=logprob_params,
        )
        # Pre-seed the stop-string tracking dict so RequestOutput._from_generation_result
        # shares the same dict reference when copying generation_result.__dict__, allowing
        # abort_request() to distinguish frontend stop-string aborts from client disconnects.
        result.__dict__.setdefault("_str_stopped_outputs", {})
        with self._results_lock:
            if self._engine_dead or self._fatal_error is not None:
                raise EngineDeadError(self._fatal_error)
            if self._closing or self.doing_shutdown:
                raise EngineDeadError(RuntimeError("GenerationExecutorGrpcProxy is shutting down"))
            self._results[client_id] = result

        try:
            self._run_coro_sync(
                self._async_submit(client_id, request),
                timeout=max(self._control_timeout, 5.0),
            )
        except BaseException:
            with self._results_lock:
                req_phase = self._client_phase_map().get(
                    client_id, int(pb.common_pb2.PHASE_AGGREGATED)
                )
                was_accepted = client_id in self._client_accepted_set()
                ho_key = self._client_handoff_key_map().get(client_id)
                orphaned = self._clear_client_state_locked(client_id)
            if (
                orphaned is not None
                and ho_key is not None
                and _is_eligible_for_handoff_release(req_phase, was_accepted)
            ):
                self._schedule_handoff_release(ho_key)
            if orphaned is not None:
                orphaned_handle, orphaned_gen = orphaned
                loop = self._loop
                if loop is not None and not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(
                            self._abort_handle_on_loop,
                            orphaned_handle,
                            pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                            orphaned_gen,
                        )
                    except RuntimeError:
                        pass
            raise

        self._handle_background_error()
        return result

    def _cancel_on_loop(
        self, handle: int, reason: int, expected_session_gen: int | None = None
    ) -> None:
        if expected_session_gen is not None and self._session_gen != expected_session_gen:
            return
        session = self._session
        if session is not None:
            session.cancel(handle, reason=reason)

    def abort_request(self, request_id: int) -> None:
        """Send a CancelBatch for ``request_id`` with stop-string or disconnect reason."""
        ho_key: tuple[str, int] | None = None
        with self._results_lock:
            result = self._results.get(request_id)
            handle = self._client_to_handle.get(request_id)
            session_gen = self._client_session_gen.get(request_id)
            req_phase = self._client_phase_map().get(
                request_id, int(pb.common_pb2.PHASE_AGGREGATED)
            )
            was_accepted = request_id in self._client_accepted_set()
            if _is_eligible_for_handoff_release(req_phase, was_accepted):
                ho_key = self._client_handoff_key_map().pop(request_id, None)
            elif request_id in self._client_handoff_key_map():
                self._client_cancel_requested_set().add(request_id)
        if ho_key is not None:
            self._schedule_handoff_release(ho_key)
        if handle is None:
            return
        str_stopped = result.__dict__.get("_str_stopped_outputs") if result is not None else None
        reason = (
            pb.common_pb2.CANCEL_REASON_STOP_STRING
            if str_stopped
            else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
        )
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._cancel_on_loop, handle, reason, session_gen)
        except RuntimeError:
            pass

    async def _drain_handoff_releases(self) -> None:
        """Drain deduplicated pending handoff keys in bounded batches via ``ReleaseHandoffs``."""
        pending_q, pending_set = self._pending_release_state()
        while pending_q and not self._closing and not self._engine_is_lost():
            control = self._control
            if control is None:
                pending_q.clear()
                pending_set.clear()
                return
            batch: list[tuple[str, int]] = []
            while pending_q and len(batch) < _HANDOFF_RELEASE_BATCH_SIZE:
                item = pending_q.popleft()
                pending_set.discard(item)
                batch.append(item)
            if not batch:
                continue
            try:
                await control.release_handoffs(batch, timeout=self._control_timeout)
            except (grpc.aio.AioRpcError, ValueError, TypeError, RuntimeError) as exc:
                logger.debug(
                    "Best-effort ReleaseHandoffs batch (%d item(s)) failed (ignored): %r",
                    len(batch),
                    exc,
                )

    def _schedule_handoff_release(self, handoff_key: tuple[str, int]) -> None:
        """Trigger best-effort ``ReleaseHandoffs`` or registered callback for ``handoff_key``."""
        ctx_instance_id, disagg_request_id = handoff_key
        cb = self._on_release_handoff
        if cb is not None:
            try:
                cb(ctx_instance_id, disagg_request_id)
            except Exception as cb_exc:
                logger.debug(f"on_release_handoff callback failed (ignored): {cb_exc!r}")
        if (
            not self._capabilities.supports_disagg_release
            or not ctx_instance_id
            or ctx_instance_id != self._capabilities.disagg_instance_id
            or self._closing
            or self._engine_is_lost()
        ):
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _enqueue() -> None:
            if self._closing or self._engine_is_lost() or self._control is None:
                return
            pending_q, pending_set = self._pending_release_state()
            if handoff_key in pending_set:
                return
            if len(pending_q) >= _MAX_PENDING_HANDOFF_RELEASES:
                logger.debug(
                    "ReleaseHandoffs queue full (%d); relying on engine TTL for (%r, %d)",
                    _MAX_PENDING_HANDOFF_RELEASES,
                    ctx_instance_id,
                    disagg_request_id,
                )
                return
            pending_q.append(handoff_key)
            pending_set.add(handoff_key)
            drainer = self._release_drainer_task
            if drainer is None or drainer.done():
                self._release_drainer_task = asyncio.create_task(
                    self._drain_handoff_releases(), name="grpc-proxy-release-drainer"
                )

        if self._thread is not None and threading.current_thread() is self._thread:
            _enqueue()
        else:
            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError:
                pass

    def release_handoffs(
        self,
        disagg_request_ids: Sequence[int],
        *,
        ctx_instance_id: str | None = None,
        timeout: float | None = None,
    ) -> list[int]:
        """Synchronously call ``ReleaseHandoffs`` when the engine advertises ``supports_release``.

        Returns per-item ``ReleaseHandoffStatus`` enum ints, or ``[]`` when the engine relies on
        TTL reclamation (``supports_release=false``) or the control channel is unavailable.
        """
        if not self._capabilities.supports_disagg_release:
            return []
        eff_inst = (
            self._capabilities.disagg_instance_id if ctx_instance_id is None else ctx_instance_id
        )
        if self._loop is None or self._control is None or self._closing or self._loop.is_closed():
            return []
        eff_timeout = self._control_timeout if timeout is None else float(timeout)
        resp = self._run_coro_sync(
            self._control.release_handoffs(
                ctx_instance_id=eff_inst,
                disagg_request_ids=disagg_request_ids,
                timeout=eff_timeout,
            ),
            timeout=eff_timeout + 1.0,
        )
        return [int(item.status) for item in resp.results]

    def _collect_new_iteration_stats(
        self, stats: Sequence[ProtoMessage]
    ) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for st in stats:
            typed_st = cast("_IterationStatProto", st)
            iter_val = int(typed_st.iter)
            dp_rank = int(typed_st.rank) if typed_st.HasField("rank") else None
            last_seen = self._last_iter_seen_by_rank.get(dp_rank)
            if last_seen is not None and iter_val <= last_seen:
                continue
            raw_dict = iteration_stats_proto_to_native(st)
            sanitized = _sanitize_non_finite(raw_dict)
            self._last_iter_seen_by_rank[dp_rank] = iter_val
            if isinstance(sanitized, dict):
                out.append(sanitized)
        return out

    def _pending_stats_buf(self) -> deque[dict[str, object]]:
        buf = getattr(self, "_pending_stats_deque", None)
        if not isinstance(buf, deque):
            buf = deque()
            self._pending_stats_deque = buf
        return buf

    def _enqueue_pending_stats(
        self, entries: Sequence[dict[str, object]], *, session_gen: int
    ) -> None:
        buf = self._pending_stats_buf()
        if self._session_gen != session_gen:
            return
        buf.extend(entries)
        # Keep salvage memory bounded across consecutive timed-out reads without evicting a
        # single in-flight batch larger than _PENDING_STATS_MAXLEN.
        cap = max(_PENDING_STATS_MAXLEN, len(entries))
        while len(buf) > cap:
            try:
                buf.popleft()
            except IndexError:
                break

    def _drain_pending_stats(self) -> list[dict[str, object]]:
        buf = self._pending_stats_buf()
        out: list[dict[str, object]] = []
        while True:
            try:
                out.append(buf.popleft())
            except IndexError:
                break
        return out

    async def _fetch_stats(self, *, rpc_timeout: float | None = None) -> list[dict[str, object]]:
        if self._session is not None:
            session_entries = self._collect_new_iteration_stats(
                self._session.drain_iteration_stats()
            )
            if session_entries:
                return session_entries
        if self._pending_stats_buf():
            return []
        if self._control is None:
            return []
        eff_rpc_timeout = (
            self._control_timeout
            if rpc_timeout is None
            else min(self._control_timeout, max(float(rpc_timeout), 0.0))
        )
        if eff_rpc_timeout <= 0.0:
            return []
        caps = self._caps_proto()
        gen_before = self._session_gen
        if caps.HasField("metrics") and caps.metrics.iteration_stats:
            since_iter: int | None = None
            seen = self._last_iter_seen_by_rank
            dp_size = self._capabilities.parallelism.attention_dp_size
            # A single cursor must not skip early records from ranks we have yet to see, while a
            # rank-unset stream (no attention DP or aggregated over ranks) advances as one stream.
            if len(seen) == 1 and None in seen:
                since_iter = seen[None]
            elif dp_size and len(seen) >= dp_size and all(rank in seen for rank in range(dp_size)):
                since_iter = min(seen.values())
            try:
                resp = cast(
                    "_GetIterationStatsRespProto",
                    await self._control.get_iteration_stats(
                        since_iter=since_iter,
                        timeout=eff_rpc_timeout,
                    ),
                )
                if self._session_gen != gen_before:
                    return []
                return self._collect_new_iteration_stats(resp.stats)
            except grpc.aio.AioRpcError:
                return []
        try:
            raw_load = await self._control.get_load(timeout=eff_rpc_timeout)
            if self._session_gen != gen_before:
                return []
            load = cast("_LoadInfoProto", raw_load)
            disagg = parse_disagg_load_info(raw_load)
            key = (
                int(load.running_requests),
                int(load.queued_requests),
                int(load.kv_blocks_used),
                int(load.kv_blocks_total),
                disagg,
            )
            is_idle = (
                key[0] == 0 and key[1] == 0 and (disagg is None or disagg.active_handoffs == 0)
            )
            if is_idle and key == self._last_load_stat_key:
                return []
            self._last_load_stat_key = key
            sanitized = _sanitize_non_finite(load_info_proto_to_iteration_stat(raw_load))
            return [sanitized] if isinstance(sanitized, dict) else []
        except grpc.aio.AioRpcError:
            return []

    def _submit_fetch_stats(
        self, loop: asyncio.AbstractEventLoop, *, rpc_timeout: float
    ) -> tuple[concurrent.futures.Future[list[dict[str, object]]], Callable[[], None]] | None:
        """Schedule ``_fetch_stats`` so any completed batch is salvaged into the pending buffer on timeout/cancel."""
        handoff_lock = threading.Lock()
        gen_before = self._session_gen
        abandoned = False
        delivered: list[dict[str, object]] | None = None

        async def _run() -> list[dict[str, object]]:
            nonlocal delivered
            if self._session_gen != gen_before:
                return []
            entries = await self._fetch_stats(rpc_timeout=rpc_timeout)
            if not entries:
                return []
            with handoff_lock:
                if abandoned:
                    self._enqueue_pending_stats(entries, session_gen=gen_before)
                    return []
                delivered = entries
                return entries

        coro = _run()
        try:
            cfut: concurrent.futures.Future[list[dict[str, object]]] = (
                asyncio.run_coroutine_threadsafe(coro, loop)
            )
        except RuntimeError:
            coro.close()
            return None

        def _abandon() -> None:
            nonlocal abandoned, delivered
            with handoff_lock:
                abandoned = True
                salvaged = delivered
                delivered = None
            if salvaged:
                self._enqueue_pending_stats(salvaged, session_gen=gen_before)
            cfut.cancel()

        return cfut, _abandon

    def _stats_wait_timeout(self, eff_timeout: float) -> float:
        # Zero-timeout polls still need a cross-thread wakeup to read pushed session stats.
        # Positive timeouts include a margin for delivering replies received by the RPC deadline.
        return (
            eff_timeout + min(self._control_timeout, 1.0)
            if eff_timeout > 0.0
            else min(self._control_timeout, 0.25)
        )

    def get_stats(self, timeout: float | None = 2.0) -> list[dict[str, object]]:
        loop = self._loop
        if loop is None or self._closing or loop.is_closed():
            return self._drain_pending_stats()
        if self._thread is not None and threading.current_thread() is self._thread:
            return self._drain_pending_stats()
        eff_timeout = self._control_timeout if timeout is None else max(float(timeout), 0.0)
        wait_timeout = self._stats_wait_timeout(eff_timeout)
        submitted = self._submit_fetch_stats(loop, rpc_timeout=eff_timeout)
        if submitted is None:
            return self._drain_pending_stats()
        cfut, abandon = submitted
        direct: list[dict[str, object]] = []
        try:
            direct = cfut.result(timeout=wait_timeout)
        except (
            TimeoutError,
            concurrent.futures.TimeoutError,
            EngineUnavailableError,
            RuntimeError,
        ):
            abandon()
        drained = self._drain_pending_stats()
        if direct:
            drained.extend(direct)
        return drained

    async def _aget_stats_entries(self, timeout: float | None) -> list[dict[str, object]]:
        loop = self._loop
        if loop is None or self._closing or loop.is_closed():
            return self._drain_pending_stats()
        eff_timeout = self._control_timeout if timeout is None else max(float(timeout), 0.0)
        wait_timeout = self._stats_wait_timeout(eff_timeout)
        submitted = self._submit_fetch_stats(loop, rpc_timeout=eff_timeout)
        if submitted is None:
            return self._drain_pending_stats()
        cfut, abandon = submitted
        direct: list[dict[str, object]] = []
        try:
            direct = await asyncio.wait_for(asyncio.wrap_future(cfut), timeout=wait_timeout)
        except (asyncio.TimeoutError, TimeoutError, RuntimeError):
            abandon()
        except asyncio.CancelledError:
            abandon()
            raise
        drained = self._drain_pending_stats()
        if direct:
            drained.extend(direct)
        return drained

    def aget_stats(self, timeout: float | None = 2.0) -> _GrpcStatsAsyncIterable:
        """Return an async iterable yielding iteration stats dicts from the remote engine."""
        return _GrpcStatsAsyncIterable(self, None if timeout is None else float(timeout))

    def _kv_events_uses_push(self) -> bool:
        mode = self._capabilities.kv_events_mode
        return self._is_launcher and (
            mode == int(pb.capabilities_pb2.KV_EVENTS_MODE_PUSH)
            or (
                mode == int(pb.capabilities_pb2.KV_EVENTS_MODE_BOTH)
                and not self._kv_events_push_fallback_pull
            )
        )

    def _kv_events_uses_pull(self) -> bool:
        mode = self._capabilities.kv_events_mode
        return self._is_launcher and (
            mode == int(pb.capabilities_pb2.KV_EVENTS_MODE_PULL)
            or (
                mode == int(pb.capabilities_pb2.KV_EVENTS_MODE_BOTH)
                and self._kv_events_push_fallback_pull
            )
        )

    def _maybe_start_kv_events_task(self, *, restart: bool = False) -> None:
        if self._closing or self._engine_is_lost():
            return
        task = self._kv_events_task
        want_push = self._kv_events_uses_push()
        if not want_push:
            if task is not None and not task.done():
                task.cancel()
            self._kv_events_task = None
            return
        if task is not None and not task.done():
            if not restart:
                return
            task.cancel()
        self._kv_events_task = asyncio.create_task(
            self._watch_kv_events(), name="grpc-proxy-kv-events"
        )

    def _ingest_kv_event_batch(self, batch: pb.stats_pb2.KvEventBatch) -> int:
        max_buf = self._kv_events_max_buffered
        caps = self._capabilities.capabilities
        default_hash_algo = (
            str(caps.kv.hash_algo) if (caps.HasField("kv") and caps.kv.hash_algo) else None
        )
        raw_events = list(batch.events)
        truncated = bool(batch.truncated)
        if len(raw_events) > max_buf:
            truncated = True
            raw_events = raw_events[-max_buf:]
        converted_events: list[tuple[int, dict[str, object] | None]] = [
            (
                int(raw_ev.event_id),
                kv_event_proto_to_native(raw_ev, default_hash_algo=default_hash_algo),
            )
            for raw_ev in raw_events
        ]

        added = 0
        buf = self._kv_events_buf_obj()

        def _append_bounded(entry: dict[str, object]) -> None:
            while len(buf) >= max_buf:
                buf.popleft()
                self._kv_events_buf_overflowed = True
            buf.append(entry)

        with self._kv_events_lock_obj():
            reset_emitted = False
            if truncated:
                logger.warning(
                    "Remote engine KV event buffer overflowed (truncated=true); "
                    "emitting all_cleared reset marker"
                )
                buf.clear()
                self._kv_events_buf_overflowed = False
                _append_bounded(_make_kv_events_reset_marker(self._kv_events_last_id))
                self._kv_events_last_id = None
                added += 1
                reset_emitted = True
            for eid, native_ev in converted_events:
                if not truncated and self._kv_events_last_id is not None:
                    if eid <= self._kv_events_last_id:
                        continue
                    if not reset_emitted and eid > self._kv_events_last_id + 1:
                        logger.warning(
                            "Remote engine KV event cursor gap (%d -> %d); "
                            "emitting all_cleared reset marker",
                            self._kv_events_last_id,
                            eid,
                        )
                        _append_bounded(_make_kv_events_reset_marker(self._kv_events_last_id))
                        added += 1
                        reset_emitted = True
                self._kv_events_last_id = eid
                if native_ev is None:
                    continue
                _append_bounded(native_ev)
                added += 1
            if added > 0:
                self._kv_events_wake_obj().set()
        return added

    def _drain_kv_events_buf(self) -> list[dict[str, object]]:
        buf = self._kv_events_buf_obj()
        with self._kv_events_lock_obj():
            out: list[dict[str, object]] = []
            if self._kv_events_buf_overflowed:
                self._kv_events_buf_overflowed = False
                out.append(_make_kv_events_reset_marker(self._kv_events_last_id))
            while buf:
                out.append(buf.popleft())
            self._kv_events_wake_obj().clear()
            return out

    async def _watch_kv_events(self) -> None:
        backoff = 0.05
        while not self._closing and not self._engine_is_lost() and self._kv_events_uses_push():
            control = self._control
            if control is None:
                return
            with self._kv_events_lock_obj():
                cursor = self._kv_events_last_id
            stream = None
            try:
                stream = control.subscribe_kv_events(from_event_id=cursor, timeout=None)
                async for batch in stream:
                    if self._closing or self._engine_is_lost():
                        return
                    backoff = 0.05
                    self._ingest_kv_event_batch(batch)
            except asyncio.CancelledError:
                if stream is not None:
                    stream.cancel()
                raise
            except grpc.aio.AioRpcError as exc:
                if self._closing or self._engine_is_lost():
                    return
                if (
                    exc.code() == grpc.StatusCode.UNIMPLEMENTED
                    and self._capabilities.kv_events_mode
                    == int(pb.capabilities_pb2.KV_EVENTS_MODE_BOTH)
                ):
                    logger.warning(
                        "Remote engine returned UNIMPLEMENTED for SubscribeKvEvents; "
                        "falling back to GetKvEvents pull mode"
                    )
                    self._kv_events_push_fallback_pull = True
                    return
                logger.debug(
                    "SubscribeKvEvents stream interrupted (%s); retrying in %.2fs",
                    exc.code().name,
                    backoff,
                )
            except Exception as exc:
                if self._closing or self._engine_is_lost():
                    return
                logger.debug(
                    "SubscribeKvEvents watcher error (%r); retrying in %.2fs",
                    exc,
                    backoff,
                )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 1.0)

    async def _pull_kv_events(self, *, rpc_timeout: float) -> list[dict[str, object]]:
        control = self._control
        if control is None or self._closing or self._engine_is_lost():
            return self._drain_kv_events_buf()
        try:
            batch = await control.get_kv_events(
                max_count=self._kv_events_max_buffered,
                timeout=rpc_timeout,
            )
            self._ingest_kv_event_batch(batch)
        except grpc.aio.AioRpcError as exc:
            logger.debug(f"GetKvEvents RPC failed ({exc.code().name}): {exc.details()}")
        return self._drain_kv_events_buf()

    def get_kv_events(self, timeout: float | None = None) -> list[dict[str, object]]:
        """Drain or pull native KV cache event dicts from the remote engine (launcher only)."""
        if not self._is_launcher or not self._capabilities.supports_kv_events:
            return []
        if self._kv_events_uses_pull():
            loop = self._loop
            if loop is None or self._closing or self._engine_is_lost() or loop.is_closed():
                return self._drain_kv_events_buf()
            if self._thread is not None and threading.current_thread() is self._thread:
                return self._drain_kv_events_buf()
            eff_timeout = (
                self._control_timeout
                if (timeout is None or float(timeout) <= 0.0)
                else min(self._control_timeout, float(timeout))
            )
            try:
                return self._run_coro_sync(
                    self._pull_kv_events(rpc_timeout=eff_timeout),
                    timeout=eff_timeout + 1.0,
                )
            except (
                TimeoutError,
                concurrent.futures.TimeoutError,
                EngineUnavailableError,
                RuntimeError,
            ):
                return self._drain_kv_events_buf()

        drained = self._drain_kv_events_buf()
        if (
            drained
            or self._closing
            or self._engine_is_lost()
            or timeout is None
            or float(timeout) <= 0.0
        ):
            return drained
        self._kv_events_wake_obj().wait(timeout=float(timeout))
        return self._drain_kv_events_buf()

    async def _aget_kv_events_entries(self, timeout: float | None) -> list[dict[str, object]]:
        if not self._is_launcher or not self._capabilities.supports_kv_events:
            return []
        if self._kv_events_uses_pull():
            loop = self._loop
            if loop is None or self._closing or self._engine_is_lost() or loop.is_closed():
                return self._drain_kv_events_buf()
            eff_timeout = (
                self._control_timeout
                if (timeout is None or float(timeout) <= 0.0)
                else min(self._control_timeout, float(timeout))
            )
            coro = self._pull_kv_events(rpc_timeout=eff_timeout)
            try:
                cfut: concurrent.futures.Future[list[dict[str, object]]] = (
                    asyncio.run_coroutine_threadsafe(coro, loop)
                )
            except RuntimeError:
                coro.close()
                return self._drain_kv_events_buf()
            try:
                return await asyncio.wait_for(asyncio.wrap_future(cfut), timeout=eff_timeout + 1.0)
            except (asyncio.TimeoutError, TimeoutError, RuntimeError):
                cfut.cancel()
                return self._drain_kv_events_buf()

        drained = self._drain_kv_events_buf()
        if (
            drained
            or self._closing
            or self._engine_is_lost()
            or timeout is None
            or float(timeout) <= 0.0
        ):
            return drained
        await asyncio.to_thread(self._kv_events_wake_obj().wait, float(timeout))
        return self._drain_kv_events_buf()

    def aget_kv_events(
        self, timeout: float | None = None
    ) -> _EmptyAsyncIterable | _GrpcKvEventsAsyncIterable:
        """Return an async iterable of native KV cache events (launcher only)."""
        if not self._is_launcher or not self._capabilities.supports_kv_events:
            return _EmptyAsyncIterable()
        return _GrpcKvEventsAsyncIterable(self, None if timeout is None else float(timeout))

    def get_disaggregated_params(self) -> dict[str, object]:
        """Synthesize ``/server_info.disaggregated_params`` from ``Capabilities.disagg.rendezvous``."""
        if (
            not self._verified_ready
            or self._reconnecting
            or self._closing
            or self._engine_is_lost()
            or not self._capabilities.supports_disagg
            or int(pb.common_pb2.PHASE_CONTEXT_ONLY) not in self._capabilities.disagg_phases
            or int(pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
            not in self._capabilities.disagg_schedule_styles
        ):
            return {}
        caps = self._capabilities.capabilities
        disagg = caps.disagg
        scheme = int(disagg.integrity.scheme)
        require_mac = scheme == int(pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256)
        valid_key_ids = (
            frozenset(str(k) for k in disagg.integrity.key_ids if str(k).strip())
            if require_mac
            else None
        )
        max_ho = self._capabilities.disagg_max_handoff_bytes or None
        return build_generation_first_server_info_params(
            self._capabilities.disagg_rendezvous_tickets,
            max_handoff_bytes=max_ho,
            expected_instance_id=self._capabilities.disagg_instance_id,
            expected_transfer_backend=self._capabilities.disagg_transfer_backend,
            require_mac=require_mac,
            valid_key_ids=valid_key_ids,
        )

    def get_kv_cache_capacity(self) -> dict[str, int]:
        if self._loop is None or self._control is None or self._closing or self._loop.is_closed():
            return {}
        try:
            resp = cast(
                "_KvCapacityRespProto",
                self._run_coro_sync(
                    self._control.get_kv_capacity(timeout=self._control_timeout),
                    timeout=self._control_timeout + 1.0,
                ),
            )
            max_blocks = int(resp.max_blocks)
            tokens_per_block = int(resp.tokens_per_block)
            if max_blocks <= 0 or tokens_per_block <= 0:
                return {}
            max_tokens = int(resp.max_tokens) or max_blocks * tokens_per_block
            return {
                "maxNumBlocks": max_blocks,
                "tokensPerBlock": tokens_per_block,
                "maxNumTokens": max_tokens,
            }
        except (
            grpc.aio.AioRpcError,
            EngineUnavailableError,
            TimeoutError,
            concurrent.futures.TimeoutError,
            RuntimeError,
        ):
            return {}

    def get_data_transceiver_state(self) -> bytes:
        """Fetch raw ``DataTransceiverState`` bytes via ``ControlService.GetTransceiverState``."""
        if not self._capabilities.supports_disagg:
            raise EngineUnsupportedError(
                "/v1/data_transceiver_state requires disaggregated capabilities on the remote engine"
            )
        if self._loop is None or self._control is None or self._closing or self._loop.is_closed():
            raise EngineUnavailableError("Remote engine control channel is not available")
        try:
            return self._run_coro_sync(
                self._control.get_transceiver_state(timeout=self._control_timeout),
                timeout=self._control_timeout + 1.0,
            )
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise EngineUnsupportedError(
                    "/v1/data_transceiver_state is not implemented by the remote engine"
                ) from exc
            raise EngineUnavailableError(
                f"Failed to fetch data transceiver state ({exc.code().name})"
            ) from exc

    def start_profile(
        self,
        output_dir: str | None = None,
        num_steps: int | None = None,
        start_step: int = 0,
        activities: list[str] | None = None,
        *,
        with_stack: bool = False,
        record_shapes: bool = True,
        profile_memory: bool = False,
        profile_prefix: str | None = None,
    ) -> None:
        del (
            output_dir,
            num_steps,
            start_step,
            activities,
            with_stack,
            record_shapes,
            profile_memory,
            profile_prefix,
        )
        raise EngineUnsupportedError(
            "/start_profile is not supported on external trtllm.engine.v1 frontends"
        )

    def stop_profile(self) -> None:
        raise EngineUnsupportedError(
            "/stop_profile is not supported on external trtllm.engine.v1 frontends"
        )

    def collective_rpc(
        self,
        method: str,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        target_ranks: int | list[int] | None = None,
    ) -> list[object]:
        del args, kwargs, non_block, unique_reply_rank, target_ranks
        if method == "get_memory_report":
            raise EngineUnsupportedError(
                "/memory_report is not supported on external trtllm.engine.v1 frontends"
            )
        raise EngineUnsupportedError(
            f"collective_rpc({method!r}) is not supported on external trtllm.engine.v1 frontends"
        )

    def engine_server_info(self) -> dict[str, object]:
        caps = self._caps_proto()
        fields: dict[str, object] = {}
        if caps.HasField("model") and caps.model.max_batch_size:
            fields["max_batch_size"] = int(caps.model.max_batch_size)
        if caps.HasField("kv"):
            if caps.kv.tokens_per_block:
                fields["tokens_per_block"] = int(caps.kv.tokens_per_block)
            if caps.kv.hash_algo:
                fields["kv_cache_hash_algo"] = caps.kv.hash_algo
        return fields

    def engine_block(self) -> dict[str, object]:
        caps = self._caps_proto()
        host_build = ""
        if self._server_info_cache is not None and self._server_info_cache.HasField("server"):
            host_build = str(self._server_info_cache.server.host_build)
        transport = "unix" if self.endpoint.startswith(("unix:", "unix-abstract:")) else "tcp"
        block: dict[str, object] = {
            "kind": "trtllm.engine.v1",
            "transport": transport,
            "connected": bool(self._session is not None and self._session.connected),
            "engine_name": caps.model.engine_name if caps.HasField("model") else "",
            "engine_build": caps.model.engine_build if caps.HasField("model") else "",
            "host_build": host_build,
            "instance_id": caps.disagg.instance_id if caps.HasField("disagg") else "",
        }
        if is_truthy_env_flag(os.getenv(ENGINE_SERVER_INFO_DEBUG_ENV, "")):
            block["endpoint"] = self.endpoint
            block["session_id"] = int(self._session.session_id) if self._session else 0
        return block

    def check_health(self) -> bool:
        if not super().check_health():
            return False
        return (
            self._session is not None
            and self._session.connected
            and not self._session.draining
            and self._healthy
            and self._verified_ready
            and not self._reconnecting
            and not self._closing
            and not self._engine_dead
        )

    async def _async_close(self) -> None:
        self._closing = True
        self._healthy = False
        self._verified_ready = False
        self._kv_events_wake_obj().set()
        task = self._health_task
        self._health_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        kv_task = self._kv_events_task
        self._kv_events_task = None
        if kv_task is not None and not kv_task.done():
            kv_task.cancel()
            try:
                await kv_task
            except (asyncio.CancelledError, Exception):
                pass
        rel_task = self._release_drainer_task
        self._release_drainer_task = None
        pending_q, pending_set = self._pending_release_state()
        pending_q.clear()
        pending_set.clear()
        if rel_task is not None and not rel_task.done():
            rel_task.cancel()
            try:
                await rel_task
            except (asyncio.CancelledError, Exception):
                pass
        session = self._session
        channel = self._channel
        try:
            if session is not None:
                await session.close(cancel_inflight=True)
        finally:
            self._session = None
            self._control = None
            self._healthy = False
            self._verified_ready = False
            self._reconnecting = False
            try:
                if channel is not None:
                    await channel.close()
            finally:
                self._channel = None

        ack_tasks = list(self._ack_tasks)
        self._ack_tasks.clear()
        for t in ack_tasks:
            if not t.done():
                t.cancel()
        if ack_tasks:
            await asyncio.gather(*ack_tasks, return_exceptions=True)

    async def _ensure_async_close(self) -> None:
        """Share one in-flight ``_async_close`` task across concurrent shutdown callers."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._async_close())
        await asyncio.shield(self._close_task)

    def _endpoint_is_local_socket(self) -> bool:
        """Return True when the endpoint is a Unix-domain socket on this host."""
        return self.endpoint.startswith(("unix:", "unix-abstract:"))

    def shutdown(self) -> None:
        """Close the session/channel, stop the event-loop thread, and fail pending results.

        Safe to call repeatedly once teardown succeeds. When both ``_results_lock`` and
        every pending result queue mutex are free, pending results are failed inline before
        returning; if either lock is held concurrently (for example during a GC finalizer
        or an active consumer ``Queue.get``), the sweep is handed off to a daemon thread
        and may complete shortly after ``shutdown()`` returns.

        Raises:
            RuntimeError: If a lock prevents an inline sweep and starting the background
                cleanup thread fails; the proxy marks itself for retry so an explicit
                ``shutdown()`` caller can retry after releasing the lock. The ``__del__``
                finalizer suppresses this exception and has no subsequent caller to retry,
                so pending results can remain unfailed if finalization hits thread-creation
                failure (for example during interpreter shutdown).
        """
        with self._shutdown_lock:
            if (
                self._closing
                and self._loop is None
                and self._thread is None
                and not self._retry_shutdown_sweep
            ):
                return
            self._retry_shutdown_sweep = False
            self._closing = True
            self.doing_shutdown = True
            self._healthy = False
            self._verified_ready = False
            self._kv_events_wake_obj().set()

            loop = self._loop
            thread = self._thread
            close_started = self._close_task is not None
            reentrant = (
                loop is not None
                and not loop.is_closed()
                and thread is not None
                and threading.current_thread() is thread
            )
            if reentrant:
                assert loop is not None
                if self._close_task is None:
                    close_task = loop.create_task(self._async_close())
                    self._close_task = close_task

                    def _stop_after_close(t: asyncio.Task[None]) -> None:
                        try:
                            t.exception()
                        except (asyncio.CancelledError, Exception):
                            pass
                        # _thread_main clears _loop and _thread once teardown has finished.
                        if not loop.is_closed():
                            loop.stop()

                    close_task.add_done_callback(_stop_after_close)

        if not reentrant:
            if close_started and thread is not None and threading.current_thread() is not thread:
                # Another shutdown() is already closing; give it the same close budget to
                # stop the loop, then stop it here if that caller never got to.
                if thread.is_alive():
                    thread.join(timeout=min(self._control_timeout + 5.0, 10.0) + 5.0)
                if thread.is_alive() and loop is not None and not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(loop.stop)
                    except RuntimeError:
                        pass
                    thread.join(timeout=5.0)
            elif loop is not None and not loop.is_closed():
                try:
                    fut = asyncio.run_coroutine_threadsafe(self._ensure_async_close(), loop)
                    fut.result(timeout=min(self._control_timeout + 5.0, 10.0))
                except Exception as exc:
                    logger.debug(f"gRPC proxy async close error during shutdown (ignored): {exc!r}")
                finally:
                    # Stop the loop even when the wait above is interrupted.
                    try:
                        loop.call_soon_threadsafe(loop.stop)
                    except RuntimeError:
                        pass
                if thread is not None and thread.is_alive():
                    thread.join(timeout=5.0)
                with self._shutdown_lock:
                    if self._loop is loop:
                        self._loop = None
                    if self._thread is thread:
                        self._thread = None
            else:
                if (
                    thread is not None
                    and thread.is_alive()
                    and threading.current_thread() is not thread
                ):
                    thread.join(timeout=5.0)
                with self._shutdown_lock:
                    if self._loop is loop:
                        self._loop = None
                    if self._thread is thread:
                        self._thread = None

        self._fail_pending_on_shutdown(
            EngineDeadError(
                self._fatal_error or RuntimeError("GenerationExecutorGrpcProxy shut down")
            )
        )

    def _fail_pending_on_shutdown(self, error: EngineDeadError) -> None:
        """Sweep inline when both locks are free, or defer to a daemon thread if busy."""
        if self._fail_all_pending_results(error, blocking=False):
            return
        sweeper = threading.Thread(
            target=self._fail_all_pending_results,
            args=(error,),
            name="grpc_proxy_shutdown_sweep",
            daemon=True,
        )
        try:
            sweeper.start()
        except RuntimeError:
            # Never wait on a lock the finalizer may hold. Explicit shutdown() callers
            # can retry after releasing the lock; __del__ suppresses this exception.
            if not self._fail_all_pending_results(error, blocking=False):
                with self._shutdown_lock:
                    self._retry_shutdown_sweep = True
                raise

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass

    def __enter__(self) -> GenerationExecutorGrpcProxy:
        return self

    def __exit__(self, exc_type: object, exc_value: object, tb: object) -> bool:
        del exc_type, exc_value, tb
        self.shutdown()
        return False
