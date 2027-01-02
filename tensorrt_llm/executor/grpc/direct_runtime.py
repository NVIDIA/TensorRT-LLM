# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-0 single-event-loop runtime draining the lock-free RingBridge into DirectWorkerAdapter."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import math
import threading
import time
from collections.abc import Callable, Sequence, Sized
from typing import NamedTuple, Protocol, cast

from google.protobuf.message import DecodeError

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.logprobs_csr import extract_row_logprobs_csr
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import ResponseWrapper, is_context_length_exceeded_message
from tensorrt_llm.executor.worker_capabilities import resolve_worker_vocab_size
from tensorrt_llm.executor.worker_metrics import read_kv_capacity_proto, read_load_info_proto
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams

from .blob_service import DirectBlobService
from .direct_adapter import (
    CancelOutcome,
    DirectResponseItem,
    DirectWorkerAdapter,
    _engine_fatal_error,
)
from .disagg_handoff import DisaggHandoffManager, release_worker_kv_handoff
from .request_mapper import RequestMappingMeta, encode_first_token_logprobs, map_request_bytes

__all__ = [
    "DirectRuntime",
    "DirectRuntimeConfig",
    "DirectSessionSink",
]

_NO_REPLACE_FROM = 0xFFFFFFFF
_NO_STOP_INDEX = -1
_CONTEXT_RETRYABLE_DISAGG_CODES: frozenset[int] = frozenset(
    {
        int(pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND),
        int(pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE),
        int(pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED),
        int(pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT),
    }
)
_FINISH_REASON_TO_PROTO: dict[tllm.FinishReason, int] = {
    tllm.FinishReason.NOT_FINISHED: int(pb.common_pb2.FINISH_REASON_NOT_FINISHED),
    tllm.FinishReason.END_ID: int(pb.common_pb2.FINISH_REASON_END_ID),
    tllm.FinishReason.STOP_WORDS: int(pb.common_pb2.FINISH_REASON_STOP_SEQUENCE),
    tllm.FinishReason.LENGTH: int(pb.common_pb2.FINISH_REASON_LENGTH),
    tllm.FinishReason.TIMED_OUT: int(pb.common_pb2.FINISH_REASON_TIMED_OUT),
    tllm.FinishReason.CANCELLED: int(pb.common_pb2.FINISH_REASON_CANCELLED),
}


class _IngressItemProto(Protocol):
    kind: object
    session_id: int
    handle: int
    aux: int
    prompt_tokens: Sequence[int]
    payload: bytes


class _RingBridgeProto(Protocol):
    def drain_ingress(self, max_items: int = 256) -> Sequence[_IngressItemProto]: ...
    @property
    def ingress_dequeue_pos(self) -> int: ...
    def close(self) -> None: ...


class _SessionOutboxProto(Protocol):
    def push_step_rows(self, rows: Sequence[object], step_seq: int = 0) -> tuple[int, object]: ...
    def close(self) -> None: ...


class _SessionEventProto(Protocol):
    kind: object
    session_id: int
    frontend_label: str
    close_reason: str
    want_iteration_stats: bool
    consumed_frame_seq: int
    undelivered_done_handles: Sequence[int]


class _NativeServerProto(Protocol):
    def ring_bridge(self) -> _RingBridgeProto: ...
    def poll_session_events(self) -> Sequence[_SessionEventProto]: ...
    def poll_cancel_events(self) -> Sequence[_IngressItemProto]: ...
    def get_session_outbox(self, session_id: int) -> _SessionOutboxProto | None: ...
    def notify_session_egress(self, session_id: int) -> None: ...
    def close_session_slow_consumer(self, session_id: int, reason: str = ...) -> None: ...
    def enter_draining(self, message: str = ...) -> None: ...
    def enter_dead(self, message: str = ...) -> None: ...
    def update_kv_capacity_bytes(self, data: bytes) -> None: ...
    def update_load_info_bytes(self, data: bytes) -> None: ...
    @property
    def ingress_event_fd(self) -> int: ...
    def ack_ingress_event(self) -> None: ...


class _RingModuleProto(Protocol):
    IngressKind: object
    PushStatus: object
    StepRow: Callable[..., object]
    ROW_FLAG_NONE: int
    ROW_FLAG_FIRST_ROW: int
    ROW_FLAG_SEQ_FINAL: int
    ROW_FLAG_REQUEST_DONE: int
    ROW_FLAG_HAS_EXTRA: int
    ROW_FLAG_HAS_LOGPROBS: int
    ROW_FLAG_HAS_CUM_LOGPROB: int


class _ServiceModuleProto(Protocol):
    SessionEventKind: object


class _PendingContextDone(NamedTuple):
    row_idx: int
    handle: int
    disagg_request_id: int
    client_id: int
    suppressed: bool


@dataclasses.dataclass(frozen=True, slots=True)
class DirectRuntimeConfig:
    """Tuning parameters for the rank-0 single-event-loop ingress/egress driver.

    Args:
        drain_batch_size: Maximum number of ingress items drained per
            ``drain_once()`` pass. Must be greater than 0.
        poll_interval_s: Fallback wake interval in seconds when waiting on the
            ingress eventfd. Must be finite and non-negative.
        metrics_refresh_interval_s: Interval in seconds between periodic
            KV-capacity and load-info refreshes pushed to ControlService.
            Must be finite and positive.
        fatal_drain_timeout_s: Maximum seconds to wait after an engine fatal
            error is observed for already-published engine responses to finish
            draining before sweeping remaining live requests with
            ``ENGINE_DEAD`` and transitioning the server to ``DEAD``. While
            active, newly drained ingress requests receive ``ERROR_CODE_DRAINING``
            with a phase-aware ``retry_scope`` (``engine_fatal=False``). Must be
            finite and non-negative.
    """

    drain_batch_size: int = 256
    poll_interval_s: float = 0.005
    metrics_refresh_interval_s: float = 0.5
    fatal_drain_timeout_s: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.drain_batch_size, bool) or self.drain_batch_size <= 0:
            raise ValueError(
                f"drain_batch_size must be a positive integer, got {self.drain_batch_size!r}"
            )
        if (
            isinstance(self.poll_interval_s, bool)
            or not math.isfinite(self.poll_interval_s)
            or self.poll_interval_s < 0
        ):
            raise ValueError(
                f"poll_interval_s must be finite and non-negative, got {self.poll_interval_s!r}"
            )
        if (
            isinstance(self.metrics_refresh_interval_s, bool)
            or not math.isfinite(self.metrics_refresh_interval_s)
            or self.metrics_refresh_interval_s <= 0
        ):
            raise ValueError(
                "metrics_refresh_interval_s must be finite and positive, "
                f"got {self.metrics_refresh_interval_s!r}"
            )
        if (
            isinstance(self.fatal_drain_timeout_s, bool)
            or not math.isfinite(self.fatal_drain_timeout_s)
            or self.fatal_drain_timeout_s < 0
        ):
            raise ValueError(
                "fatal_drain_timeout_s must be finite and non-negative, "
                f"got {self.fatal_drain_timeout_s!r}"
            )


@dataclasses.dataclass(slots=True)
class _RequestTrack:
    """Per-request state tracked inside a DirectSessionSink (guarded by the sink lock)."""

    meta: RequestMappingMeta
    generation_request: GenerationRequest | None = None
    first_row_emitted: set[int] = dataclasses.field(default_factory=set)
    finished_seqs: set[int] = dataclasses.field(default_factory=set)
    emitted_tokens: dict[int, int] = dataclasses.field(default_factory=dict)
    buffered_tokens: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    buffered_logprobs: dict[int, list[object]] = dataclasses.field(default_factory=dict)
    recent_tokens: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    effective_max_tokens: int = 0
    max_tokens_clamped: bool = False
    request_done: bool = False
    cancel_reason: int = int(pb.common_pb2.CANCEL_REASON_UNSPECIFIED)
    gen_wait_deadline_mono: float | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _ResultMetrics:
    cum_logprobs: tuple[float | None, ...] = ()
    decoding_iter: int = 0
    cached_tokens: int = 0
    avg_decoded_tokens_per_iter: float | None = None
    log_probs: Sequence[object] | None = None
    is_sequence_final: bool = False
    admitted_max_tokens: int = 0
    stop_index: int = _NO_STOP_INDEX


def _match_stop_index(tokens: Sequence[int], stop_sequences: Sequence[tuple[int, ...]]) -> int:
    """Return the smallest index in ``stop_sequences`` matching a suffix of ``tokens``, or ``-1``."""
    n_tok = len(tokens)
    for idx, seq_toks in enumerate(stop_sequences):
        seq_len = len(seq_toks)
        if 0 < seq_len <= n_tok and tuple(tokens[n_tok - seq_len :]) == seq_toks:
            return idx
    return _NO_STOP_INDEX


def _extract_result_metrics(raw_response: object) -> _ResultMetrics:
    """Extract per-step metrics and sequence-final bit from raw_response."""
    if raw_response is None:
        return _ResultMetrics()
    inner = raw_response._response if isinstance(raw_response, ResponseWrapper) else raw_response
    if not isinstance(inner, (LlmResponse, tllm.Response)) or inner.has_error():
        return _ResultMetrics()
    res = getattr(inner, "result", None)
    if res is None:
        return _ResultMetrics()
    if isinstance(res, LlmResult) and isinstance(res._result, bytes):
        res.deserialize()

    cum_lps: list[float | None] = []
    raw_cum = getattr(res, "cum_log_probs", None)
    if isinstance(raw_cum, Sequence):
        for raw_val in raw_cum:
            val = float(raw_val)
            cum_lps.append(None if math.isnan(val) else val)
    raw_avg = getattr(res, "avg_decoded_tokens_per_iter", None)
    avg_decoded = (
        float(raw_avg)
        if isinstance(raw_avg, (int, float)) and not isinstance(raw_avg, bool)
        else None
    )
    raw_lps = getattr(res, "log_probs", None)
    raw_admitted = getattr(res, "admitted_max_tokens", None)
    admitted_max_tokens = (
        raw_admitted
        if isinstance(raw_admitted, int) and not isinstance(raw_admitted, bool) and raw_admitted > 0
        else 0
    )
    raw_stop_index = getattr(res, "stop_index", None)
    stop_index = (
        raw_stop_index
        if (
            isinstance(raw_stop_index, int)
            and not isinstance(raw_stop_index, bool)
            and raw_stop_index >= 0
        )
        else _NO_STOP_INDEX
    )
    return _ResultMetrics(
        cum_logprobs=tuple(cum_lps),
        decoding_iter=int(getattr(res, "decoding_iter", 0) or 0),
        cached_tokens=int(getattr(res, "cached_tokens", 0) or 0),
        avg_decoded_tokens_per_iter=avg_decoded,
        log_probs=raw_lps if isinstance(raw_lps, Sequence) else None,
        is_sequence_final=bool(getattr(res, "is_sequence_final", False)),
        admitted_max_tokens=admitted_max_tokens,
        stop_index=stop_index,
    )


def _finish_reason_int(reason: tllm.FinishReason | None, *, is_final: bool) -> int:
    if reason is not None:
        return _FINISH_REASON_TO_PROTO.get(reason, int(pb.common_pb2.FINISH_REASON_END_ID))
    return (
        int(pb.common_pb2.FINISH_REASON_END_ID)
        if is_final
        else int(pb.common_pb2.FINISH_REASON_NOT_FINISHED)
    )


def _retry_scope_for_phase(phase: int) -> int:
    if phase == int(pb.common_pb2.PHASE_GENERATION_ONLY):
        return int(pb.common_pb2.RETRY_SCOPE_FROM_PREFILL)
    if phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY):
        return int(pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID)
    return int(pb.common_pb2.RETRY_SCOPE_SAME_REQUEST)


def _extract_context_phase_params(raw_response: object) -> tuple[object, object]:
    """Return ``(res, context_phase_params)`` from ``raw_response``, deserializing LlmResult if needed."""
    if raw_response is None:
        return None, None
    inner = raw_response._response if isinstance(raw_response, ResponseWrapper) else raw_response
    if inner is None:
        return None, None
    has_error = getattr(inner, "has_error", None)
    if callable(has_error) and has_error():
        return None, None
    res = getattr(inner, "result", None)
    if res is None:
        return None, None
    if isinstance(res, LlmResult) and isinstance(res._result, bytes):
        res.deserialize()
    return res, getattr(res, "context_phase_params", None)


def _is_context_handoff_ready(cp: object, reason_enum: tllm.FinishReason | None) -> bool:
    """Return True when context prefill produced handoff params without an early stop."""
    return cp is not None and reason_enum not in (
        tllm.FinishReason.END_ID,
        tllm.FinishReason.STOP_WORDS,
    )


def _is_nonempty_seq(value: object) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) > 0
    )


def _extract_first_gen_logprobs_fallback(
    metrics: _ResultMetrics, first_gen_tokens: Sequence[int]
) -> list[object] | None:
    raw_lps = metrics.log_probs
    if not raw_lps:
        return None
    if len(raw_lps) > 1:
        extracted = [beam_lps[0] for beam_lps in raw_lps if _is_nonempty_seq(beam_lps)]
        return extracted or None
    row_lps = raw_lps[0]
    if _is_nonempty_seq(row_lps):
        if len(first_gen_tokens) > 1 and len(row_lps) > 1:
            return list(row_lps[: len(first_gen_tokens)])
        return [row_lps[0]]
    return None


def _extract_native_context_handoff(
    res: object,
    cp: object,
    track: _RequestTrack,
    metrics: _ResultMetrics,
) -> pb.disagg_pb2.KvHandoff:
    """Build a KvHandoff proto from real context_phase_params and result fields."""
    disagg_id = int(track.meta.disagg_request_id)
    opaque_raw = getattr(cp, "opaque_state", None)
    ctx_endpoint = str(getattr(cp, "disagg_info_endpoint", None) or "")
    raw_req_id = getattr(cp, "req_id", None)
    ctx_engine_req_id = (
        int(raw_req_id)
        if isinstance(raw_req_id, int) and not isinstance(raw_req_id, bool)
        else disagg_id
    )
    ctx_dp_rank = getattr(cp, "ctx_dp_rank", None)
    handoff = pb.disagg_pb2.KvHandoff(
        disagg_request_id=disagg_id,
        ctx_engine_request_id=ctx_engine_req_id,
        ctx_endpoint=ctx_endpoint,
        opaque_state=bytes(opaque_raw) if isinstance(opaque_raw, (bytes, bytearray)) else b"",
        schedule_style=(
            track.meta.schedule_style
            if track.meta.schedule_style != int(pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED)
            else int(pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST)
        ),
    )
    if isinstance(ctx_dp_rank, int) and not isinstance(ctx_dp_rank, bool):
        handoff.ctx_dp_rank = ctx_dp_rank
    remote_tail_start = getattr(res, "remote_tail_start", None)
    if isinstance(remote_tail_start, int) and not isinstance(remote_tail_start, bool):
        handoff.remote_tail_start = remote_tail_start
    else:
        first_toks_raw = getattr(cp, "first_gen_tokens", None) or ()
        first_gen_tokens = [int(t) for t in first_toks_raw]
        draft_toks_raw = getattr(cp, "draft_tokens", None) or ()
        handoff.first_gen_tokens.extend(first_gen_tokens)
        handoff.draft_tokens.extend(int(t) for t in draft_toks_raw)
        raw_first_lps = getattr(res, "first_gen_log_probs", None)
        if raw_first_lps is None:
            raw_first_lps = _extract_first_gen_logprobs_fallback(metrics, first_gen_tokens)
        if _is_nonempty_seq(raw_first_lps):
            try:
                handoff.first_gen_logprobs.extend(
                    encode_first_token_logprobs(
                        cast(Sequence[object], raw_first_lps), first_gen_tokens
                    )
                )
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "Omitting first_gen_logprobs from CONTEXT_DONE handoff for "
                    f"disagg_request_id={disagg_id}: {exc}"
                )
    admitted = metrics.admitted_max_tokens
    eff_max = admitted if admitted > 0 else track.effective_max_tokens
    requested = track.meta.requested_max_tokens
    if eff_max > 0:
        handoff.effective_max_tokens.value = int(eff_max)
        if track.max_tokens_clamped or (requested is not None and requested > eff_max):
            handoff.effective_max_tokens.clamped = True
    elif requested is not None and requested > 0:
        handoff.effective_max_tokens.value = int(requested)
    return handoff


class DirectSessionSink:
    """Thread-safe SPSC SessionSink serializing worker step batches into one SessionOutbox."""

    def __init__(
        self,
        session_id: int,
        outbox: _SessionOutboxProto,
        ring_mod: _RingModuleProto,
        native_server: _NativeServerProto,
        *,
        egress_ring_capacity: int | None = None,
        disagg_manager: DisaggHandoffManager | None = None,
        worker: object | None = None,
    ) -> None:
        self.session_id = int(session_id)
        self.stream_id = f"session-{self.session_id}"
        self._outbox = outbox
        self._ring_mod = ring_mod
        self._server = native_server
        self._disagg = disagg_manager
        self._worker = worker
        # Per-session lock enforces strict SPSC producer serialization on SessionOutbox.
        self._lock = threading.Lock()
        self._step_seq = 0
        self._ok_status = getattr(ring_mod.PushStatus, "OK")
        self._closed_status = getattr(ring_mod.PushStatus, "CLOSED")
        cap_attr = getattr(outbox, "capacity", None)
        if egress_ring_capacity is not None and egress_ring_capacity > 0:
            ring_cap = int(egress_ring_capacity)
        elif isinstance(cap_attr, int) and not isinstance(cap_attr, bool) and cap_attr > 0:
            ring_cap = cap_attr
        else:
            ring_cap = 8192
        self._max_push_chunk = max(1, ring_cap // 2)
        self._tracks: dict[int, _RequestTrack] = {}
        self._forced_terminated: set[int] = set()
        self._closed = False
        self._closed_by_outbox = False

    def register_request(
        self,
        meta: RequestMappingMeta,
        generation_request: GenerationRequest | None = None,
        now_mono: float | None = None,
    ) -> None:
        gen_deadline: float | None = None
        if (
            self._disagg is not None
            and self._disagg.enabled
            and self._disagg.config.gen_max_wait_ms > 0
            and meta.phase == int(pb.common_pb2.PHASE_GENERATION_ONLY)
            and meta.streaming
        ):
            now = time.monotonic() if now_mono is None else float(now_mono)
            gen_deadline = now + (float(self._disagg.config.gen_max_wait_ms) / 1000.0)
        with self._lock:
            self._forced_terminated.discard(meta.handle)
            self._tracks[meta.handle] = _RequestTrack(
                meta=meta,
                generation_request=generation_request,
                gen_wait_deadline_mono=gen_deadline,
            )

    def collect_expired_gen_waits(self, now_mono: float) -> list[int]:
        """Return handles of streaming generation legs past their ``gen_max_wait_ms`` deadline."""
        with self._lock:
            if self._closed:
                return []
            return [
                handle
                for handle, track in self._tracks.items()
                if (
                    track.gen_wait_deadline_mono is not None
                    and not track.first_row_emitted
                    and not track.request_done
                    and now_mono >= track.gen_wait_deadline_mono
                )
            ]

    def note_cancel_reason(self, handle: int, reason: int) -> None:
        with self._lock:
            track = self._tracks.get(handle)
            if track is not None:
                track.cancel_reason = int(reason)

    def _push_rows_locked(self, rows: Sequence[object], *, step_seq: int) -> tuple[int, bool, bool]:
        """Push ``rows`` under ``self._lock``; returns ``(pushed, ok, trigger_slow_close)``."""
        pushed, status = self._outbox.push_step_rows(rows, step_seq=step_seq)
        if status == self._ok_status and pushed == len(rows):
            return int(pushed), True, False
        self._closed = True
        if status == self._closed_status:
            self._closed_by_outbox = True
            return int(pushed), False, False
        return int(pushed), False, True

    def _push_direct_terminal_row(
        self,
        handle: int,
        finish_reason: int,
        extra: pb.output_pb2.RowExtra,
        *,
        require_unemitted_row: bool = False,
    ) -> bool:
        rm = self._ring_mod
        step_row = rm.StepRow(
            handle=handle,
            tokens=[],
            finish_reason=finish_reason,
            seq=0,
            row_flags=(
                rm.ROW_FLAG_FIRST_ROW
                | rm.ROW_FLAG_SEQ_FINAL
                | rm.ROW_FLAG_REQUEST_DONE
                | rm.ROW_FLAG_HAS_EXTRA
            ),
            row_extra=extra.SerializeToString(),
            replace_from=_NO_REPLACE_FROM,
            stop_index=_NO_STOP_INDEX,
        )
        close_slow = False
        pushed_ok = False
        with self._lock:
            if self._closed or handle in self._forced_terminated:
                return False
            track = self._tracks.get(handle)
            if require_unemitted_row and (
                track is None or bool(track.first_row_emitted) or track.request_done
            ):
                return False
            if track is not None:
                if len(self._forced_terminated) >= 4096:
                    self._forced_terminated.pop()
                self._forced_terminated.add(handle)
                self._tracks.pop(handle, None)
            self._step_seq = (self._step_seq + 1) & 0xFFFFFFFF
            _, pushed_ok, close_slow = self._push_rows_locked((step_row,), step_seq=self._step_seq)
        if close_slow:
            self._outbox.close()
            self._server.close_session_slow_consumer(self.session_id, "slow consumer backpressure")
            return False
        if pushed_ok:
            self._server.notify_session_egress(self.session_id)
        return pushed_ok

    def push_direct_error(
        self,
        handle: int,
        code: int,
        message: str,
        *,
        retry_scope: int = int(pb.common_pb2.RETRY_SCOPE_NONE),
        require_unemitted_row: bool = False,
    ) -> bool:
        """Emit an immediate terminal ERROR row for a request rejected after ring admission."""
        extra = pb.output_pb2.RowExtra(
            final_info=pb.output_pb2.FinalInfo(
                usage=pb.output_pb2.Usage(), decoding=pb.output_pb2.DecodingStats()
            ),
            error=pb.common_pb2.ErrorInfo(code=code, retry_scope=retry_scope, message=message),
        )
        return self._push_direct_terminal_row(
            handle,
            int(pb.common_pb2.FINISH_REASON_ERROR),
            extra,
            require_unemitted_row=require_unemitted_row,
        )

    def push_direct_cancelled(self, handle: int, reason: int) -> None:
        """Emit an immediate terminal CANCELLED row for a request cancelled before engine enqueue."""
        extra = pb.output_pb2.RowExtra(
            final_info=pb.output_pb2.FinalInfo(
                usage=pb.output_pb2.Usage(),
                decoding=pb.output_pb2.DecodingStats(),
                cancel_reason=reason or int(pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED),
            ),
        )
        self._push_direct_terminal_row(handle, int(pb.common_pb2.FINISH_REASON_CANCELLED), extra)

    def _resolve_terminal_error(
        self,
        item: DirectResponseItem,
        *,
        is_context_phase: bool,
        is_gen_phase: bool,
    ) -> tuple[int, int, bool]:
        """Return ``(error_code, retry_scope, engine_fatal)`` for a failed terminal item."""
        err_msg = item.error_message or "Engine request failed"
        if item.error_cause == "engine_dead":
            phase = (
                int(pb.common_pb2.PHASE_GENERATION_ONLY)
                if is_gen_phase
                else (
                    int(pb.common_pb2.PHASE_CONTEXT_ONLY)
                    if is_context_phase
                    else int(pb.common_pb2.PHASE_AGGREGATED)
                )
            )
            return int(pb.common_pb2.ERROR_CODE_ENGINE_DEAD), _retry_scope_for_phase(phase), True
        if item.error_cause == "rejected":
            code = (
                pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG
                if is_context_length_exceeded_message(err_msg)
                else pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            )
            scope = (
                pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
                if is_gen_phase
                else pb.common_pb2.RETRY_SCOPE_NONE
            )
            return int(code), int(scope), False
        classified = (
            self._disagg.classify_runtime_error(err_msg)
            if (self._disagg is not None and (is_gen_phase or is_context_phase))
            else int(pb.common_pb2.ERROR_CODE_INTERNAL)
        )
        if is_gen_phase:
            scope = pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
        elif is_context_phase and classified in _CONTEXT_RETRYABLE_DISAGG_CODES:
            scope = pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID
        else:
            scope = pb.common_pb2.RETRY_SCOPE_NONE
        return classified, int(scope), False

    def _build_context_done_extra_locked(
        self,
        item: DirectResponseItem,
        track: _RequestTrack,
        metrics: _ResultMetrics,
        res: object,
        cp: object,
        extra_msg: pb.output_pb2.RowExtra | None,
        *,
        row_idx: int,
    ) -> tuple[int, pb.output_pb2.RowExtra, _PendingContextDone]:
        """Build CONTEXT_DONE RowExtra without yet registering the handoff as CREATED."""
        disagg = self._disagg
        if disagg is None:
            raise RuntimeError("Context-done row requested without DisaggHandoffManager")
        disagg_id = int(track.meta.disagg_request_id)
        handoff = _extract_native_context_handoff(res, cp, track, metrics)
        handoff_extra = disagg.build_context_done_row_extra(
            handoff,
            prompt_tokens=track.meta.prompt_len,
            cached_tokens=metrics.cached_tokens,
            request_digest=track.meta.request_digest,
        )
        if extra_msg is not None:
            extra_msg.MergeFrom(handoff_extra)
            out_extra = extra_msg
        else:
            out_extra = handoff_extra
        return (
            int(pb.common_pb2.FINISH_REASON_CONTEXT_DONE),
            out_extra,
            _PendingContextDone(
                row_idx=row_idx,
                handle=item.handle,
                disagg_request_id=disagg_id,
                client_id=int(item.client_id),
                suppressed=False,
            ),
        )

    @staticmethod
    def _build_prompt_info_extra_locked(
        item: DirectResponseItem,
        track: _RequestTrack,
        metrics: _ResultMetrics,
    ) -> pb.output_pb2.RowExtra:
        extra_msg = pb.output_pb2.RowExtra()
        extra_msg.prompt_info.engine_request_id = item.client_id
        extra_msg.prompt_info.prompt_len = track.meta.prompt_len
        admitted = metrics.admitted_max_tokens
        wire_eff = getattr(track.generation_request, "_wire_effective_max_tokens", None)
        wire_limit = (
            wire_eff
            if isinstance(wire_eff, int) and not isinstance(wire_eff, bool) and wire_eff > 0
            else 0
        )
        limit = admitted if admitted > 0 else wire_limit
        requested = track.meta.requested_max_tokens
        if limit > 0:
            extra_msg.prompt_info.max_tokens = limit
            track.effective_max_tokens = limit
            sp = getattr(track.generation_request, "sampling_params", None)
            prefix = getattr(sp, "_decoder_output_token_prefix", ()) or ()
            prefix_len = len(prefix) if isinstance(prefix, Sized) else 0
            if requested is not None and (requested - prefix_len) > limit:
                extra_msg.prompt_info.max_tokens_clamped = True
                track.max_tokens_clamped = True
        else:
            extra_msg.prompt_info.max_tokens = requested or 0
        track.generation_request = None
        return extra_msg

    def _populate_final_info_extra_locked(
        self,
        item: DirectResponseItem,
        track: _RequestTrack,
        metrics: _ResultMetrics,
        completion_tokens: int,
        extra_msg: pb.output_pb2.RowExtra | None,
        *,
        is_context_phase: bool,
        is_gen_phase: bool,
    ) -> pb.output_pb2.RowExtra:
        out_extra = extra_msg if extra_msg is not None else pb.output_pb2.RowExtra()
        out_extra.final_info.usage.prompt_tokens = track.meta.prompt_len
        out_extra.final_info.usage.completion_tokens = completion_tokens
        out_extra.final_info.usage.cached_tokens = metrics.cached_tokens
        out_extra.final_info.decoding.decoding_iter = metrics.decoding_iter
        if metrics.avg_decoded_tokens_per_iter is not None:
            out_extra.final_info.decoding.avg_decoded_tokens_per_iter = (
                metrics.avg_decoded_tokens_per_iter
            )
        if item.is_error:
            if is_context_phase and self._disagg is not None:
                self._disagg.mark_context_failed_or_cancelled(self.session_id, item.handle)
            code, scope, engine_fatal = self._resolve_terminal_error(
                item, is_context_phase=is_context_phase, is_gen_phase=is_gen_phase
            )
            out_extra.error.code = code
            out_extra.error.retry_scope = scope
            if engine_fatal:
                out_extra.error.engine_fatal = True
            out_extra.error.message = item.error_message or "Engine request failed"
            return out_extra
        if item.is_cancelled:
            if is_context_phase and self._disagg is not None:
                self._disagg.mark_context_failed_or_cancelled(self.session_id, item.handle)
            out_extra.final_info.cancel_reason = track.cancel_reason or int(
                pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
        return out_extra

    def _classify_context_terminal_locked(
        self,
        item: DirectResponseItem,
        track: _RequestTrack,
        reasons: Sequence[tllm.FinishReason | None],
    ) -> tuple[str, object, object]:
        """Classify a terminal context item once: ('tombstone'|'handoff'|'normal', res, cp)."""
        if (
            track.meta.phase != int(pb.common_pb2.PHASE_CONTEXT_ONLY)
            or item.is_error
            or item.is_cancelled
            or self._disagg is None
            or not self._disagg.enabled
        ):
            return "normal", None, None
        res, cp = _extract_context_phase_params(item.raw_response)
        disagg_id = int(track.meta.disagg_request_id)
        if disagg_id != 0 and self._disagg.check_context_tombstone(disagg_id):
            return "tombstone", res, cp
        if (
            any(_is_context_handoff_ready(cp, r) for r in reasons)
            if reasons
            else _is_context_handoff_ready(cp, None)
        ):
            return "handoff", res, cp
        self._disagg.mark_context_failed_or_cancelled(self.session_id, item.handle)
        return "normal", res, cp

    def _build_step_row_locked(
        self,
        item: DirectResponseItem,
        track: _RequestTrack,
        metrics: _ResultMetrics,
        *,
        seq: int,
        toks: list[int],
        completion_tokens: int,
        is_seq_final: bool,
        is_request_done: bool,
        reason_enum: tllm.FinishReason | None = None,
        replace_from: int = _NO_REPLACE_FROM,
        lp_slot: int = 0,
        override_lp_seq: object = None,
        stop_match_tokens: Sequence[int] | None = None,
        pending_context_done: list[_PendingContextDone] | None = None,
        row_idx: int = 0,
        context_terminal: tuple[str, object, object] | None = None,
    ) -> object:
        rm = self._ring_mod
        finish_val = (
            int(pb.common_pb2.FINISH_REASON_ERROR)
            if item.is_error
            else (
                int(pb.common_pb2.FINISH_REASON_CANCELLED)
                if item.is_cancelled
                else _finish_reason_int(reason_enum, is_final=is_seq_final)
            )
        )
        flags = rm.ROW_FLAG_NONE
        extra_msg: pb.output_pb2.RowExtra | None = None
        if seq not in track.first_row_emitted:
            flags |= rm.ROW_FLAG_FIRST_ROW
            track.first_row_emitted.add(seq)
            if seq == 0:
                extra_msg = self._build_prompt_info_extra_locked(item, track, metrics)
        if is_seq_final:
            flags |= rm.ROW_FLAG_SEQ_FINAL
            track.finished_seqs.add(seq)
            is_context_phase = track.meta.phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY)
            is_gen_phase = track.meta.phase == int(pb.common_pb2.PHASE_GENERATION_ONLY)
            ctx_kind, ctx_res, ctx_cp = (
                context_terminal
                if context_terminal is not None
                else self._classify_context_terminal_locked(item, track, (reason_enum,))
            )
            if ctx_kind == "tombstone":
                out_extra = extra_msg if extra_msg is not None else pb.output_pb2.RowExtra()
                out_extra.final_info.usage.prompt_tokens = track.meta.prompt_len
                out_extra.final_info.usage.completion_tokens = 0
                out_extra.final_info.cancel_reason = int(
                    pb.common_pb2.CANCEL_REASON_HANDOFF_RELEASED
                )
                finish_val = int(pb.common_pb2.FINISH_REASON_CANCELLED)
                extra_msg = out_extra
                toks = []
                if ctx_cp is not None and pending_context_done is not None:
                    pending_context_done.append(
                        _PendingContextDone(
                            row_idx,
                            item.handle,
                            int(track.meta.disagg_request_id),
                            int(item.client_id),
                            True,
                        )
                    )
            elif ctx_kind == "handoff":
                finish_val, extra_msg, pending_cd = self._build_context_done_extra_locked(
                    item, track, metrics, ctx_res, ctx_cp, extra_msg, row_idx=row_idx
                )
                if pending_context_done is not None:
                    pending_context_done.append(pending_cd)
                toks = []
            else:
                extra_msg = self._populate_final_info_extra_locked(
                    item,
                    track,
                    metrics,
                    completion_tokens,
                    extra_msg,
                    is_context_phase=is_context_phase,
                    is_gen_phase=is_gen_phase,
                )
            if is_request_done:
                flags |= rm.ROW_FLAG_REQUEST_DONE
                track.request_done = True
        if extra_msg is not None:
            row_extra_bytes = extra_msg.SerializeToString()
            flags |= rm.ROW_FLAG_HAS_EXTRA
        else:
            row_extra_bytes = b""
        row_cum_lp = (
            metrics.cum_logprobs[lp_slot]
            if (
                not item.is_error
                and track.meta.want_cum_logprob
                and lp_slot < len(metrics.cum_logprobs)
            )
            else None
        )
        row_lp_seq: object = (
            override_lp_seq
            if override_lp_seq is not None
            else (
                metrics.log_probs[lp_slot]
                if (
                    not item.is_error
                    and track.meta.want_logprobs
                    and metrics.log_probs is not None
                    and lp_slot < len(metrics.log_probs)
                )
                else None
            )
        )
        lp_s, lp_r, lp_off, lp_ids, lp_vals = extract_row_logprobs_csr(row_lp_seq, toks)
        stop_index = _NO_STOP_INDEX
        if finish_val == int(pb.common_pb2.FINISH_REASON_STOP_SEQUENCE):
            stop_index = metrics.stop_index
            if stop_index == _NO_STOP_INDEX and track.meta.stop_sequences:
                match_toks = stop_match_tokens if stop_match_tokens is not None else toks
                stop_index = _match_stop_index(match_toks, track.meta.stop_sequences)
        row_decoding_iter = (
            metrics.decoding_iter
            if (track.meta.want_decoding_stats and metrics.decoding_iter > 0)
            else 0
        )
        row_cached_tokens = metrics.cached_tokens if metrics.cached_tokens > 0 else 0
        # avg_decoded_tokens_per_iter stays on final rows only (NaN denotes "not reported" per
        # output.proto); intermediate chunks omit it to avoid per-step RowSidecar allocation.
        row_avg_decoded = (
            metrics.avg_decoded_tokens_per_iter
            if (is_seq_final and track.meta.want_decoding_stats)
            else None
        )
        return rm.StepRow(
            handle=item.handle,
            tokens=toks,
            finish_reason=finish_val,
            seq=seq,
            row_flags=flags,
            row_extra=row_extra_bytes,
            replace_from=replace_from,
            stop_index=stop_index,
            cum_logprob=row_cum_lp,
            decoding_iter=row_decoding_iter,
            cached_tokens=row_cached_tokens,
            avg_decoded_tokens_per_iter=row_avg_decoded,
            lp_sampled=lp_s,
            lp_rank=lp_r,
            lp_topk_offsets=lp_off,
            lp_topk_ids=lp_ids,
            lp_topk_logprobs=lp_vals,
        )

    def _build_rows_for_item_locked(
        self,
        item: DirectResponseItem,
        pending_context_done: list[_PendingContextDone] | None = None,
        *,
        row_idx_base: int = 0,
    ) -> list[object]:
        if item.handle in self._forced_terminated:
            if item.is_final or item.is_cancelled or item.is_error:
                self._forced_terminated.discard(item.handle)
            return []
        track = self._tracks.get(item.handle)
        if track is None:
            track = _RequestTrack(
                meta=RequestMappingMeta(
                    handle=item.handle,
                    prompt_len=0,
                    streaming=True,
                    is_beam=len(item.token_ids) > 1,
                    num_sequences=max(1, len(item.token_ids)),
                    requested_max_tokens=None,
                    want_logprobs=False,
                    want_cum_logprob=False,
                )
            )
            self._tracks[item.handle] = track
        if track.request_done:
            return []
        if track.gen_wait_deadline_mono is not None:
            track.gen_wait_deadline_mono = None

        metrics = _extract_result_metrics(item.raw_response)
        if item.is_error:
            seq = item.sequence_index
            if seq in track.finished_seqs:
                open_seqs = set(range(track.meta.num_sequences)) - track.finished_seqs
                if not open_seqs:
                    track.request_done = True
                    self._tracks.pop(item.handle, None)
                    return []
                seq = min(open_seqs)
            row = self._build_step_row_locked(
                item,
                track,
                metrics,
                seq=seq,
                toks=[],
                completion_tokens=track.emitted_tokens.get(seq, 0),
                is_seq_final=True,
                is_request_done=True,
                pending_context_done=pending_context_done,
                row_idx=row_idx_base,
            )
            self._tracks.pop(item.handle, None)
            return [row]

        rows: list[object] = []
        if track.meta.is_beam:
            beam_count = max(1, len(item.token_ids))
            is_final = bool(item.is_final or item.is_cancelled)
            beam_reasons: list[tllm.FinishReason | None] = [
                item.finish_reasons[b]
                if b < len(item.finish_reasons)
                else (tllm.FinishReason.CANCELLED if item.is_cancelled else None)
                for b in range(beam_count)
            ]
            ctx_term: tuple[str, object, object] | None = (
                self._classify_context_terminal_locked(item, track, beam_reasons)
                if is_final
                else None
            )
            if ctx_term is not None and ctx_term[0] in ("tombstone", "handoff"):
                # One KvHandoff carries all beams; emit a single request-done row on seq 0.
                rows.append(
                    self._build_step_row_locked(
                        item,
                        track,
                        metrics,
                        seq=0,
                        toks=[],
                        completion_tokens=0,
                        is_seq_final=True,
                        is_request_done=True,
                        reason_enum=beam_reasons[0],
                        replace_from=0,
                        lp_slot=0,
                        pending_context_done=pending_context_done,
                        row_idx=row_idx_base,
                        context_terminal=ctx_term,
                    )
                )
                self._tracks.pop(item.handle, None)
                return rows
            for beam_idx in range(beam_count):
                if beam_idx in track.finished_seqs or (not track.meta.streaming and not is_final):
                    continue
                toks = list(item.token_ids[beam_idx]) if beam_idx < len(item.token_ids) else []
                rows.append(
                    self._build_step_row_locked(
                        item,
                        track,
                        metrics,
                        seq=beam_idx,
                        toks=toks,
                        completion_tokens=len(toks),
                        is_seq_final=is_final,
                        is_request_done=(is_final and beam_idx == beam_count - 1),
                        reason_enum=beam_reasons[beam_idx],
                        replace_from=0,
                        lp_slot=beam_idx,
                        pending_context_done=pending_context_done,
                        row_idx=row_idx_base + len(rows),
                        context_terminal=ctx_term,
                    )
                )
            if track.request_done:
                self._tracks.pop(item.handle, None)
            return rows

        seq = item.sequence_index
        if seq in track.finished_seqs:
            return []
        step_toks = list(item.token_ids[0]) if item.token_ids else []
        step_lp_seq = (
            metrics.log_probs[0]
            if (
                track.meta.want_logprobs
                and metrics.log_probs is not None
                and len(metrics.log_probs) > 0
            )
            else None
        )
        is_seq_final = bool(item.is_final or item.is_cancelled or metrics.is_sequence_final)
        if not track.meta.streaming and not is_seq_final:
            if step_toks:
                buf_toks = track.buffered_tokens.setdefault(seq, [])
                buf_toks.extend(step_toks)
                if isinstance(step_lp_seq, Sequence):
                    if len(step_lp_seq) == len(step_toks):
                        track.buffered_logprobs.setdefault(seq, []).extend(step_lp_seq)
                    elif len(step_lp_seq) == len(buf_toks):
                        track.buffered_logprobs[seq] = list(step_lp_seq)
            return []

        buffered = track.buffered_tokens.pop(seq, [])
        buffered_lps = track.buffered_logprobs.pop(seq, [])
        toks = buffered + step_toks if buffered else step_toks
        override_lp_seq: object = None
        if buffered_lps:
            if isinstance(step_lp_seq, Sequence):
                if len(step_lp_seq) == len(toks):
                    override_lp_seq = step_lp_seq
                elif len(step_lp_seq) == len(step_toks):
                    override_lp_seq = buffered_lps + list(step_lp_seq)
            elif not step_toks:
                override_lp_seq = buffered_lps
        stop_match_tokens: Sequence[int] = toks
        if track.meta.stop_sequences:
            max_stop_len = max((len(s) for s in track.meta.stop_sequences), default=0)
            if max_stop_len > 0:
                recent = track.recent_tokens.setdefault(seq, [])
                if toks:
                    recent.extend(toks)
                    if len(recent) > max_stop_len:
                        del recent[:-max_stop_len]
                stop_match_tokens = list(recent)
                if is_seq_final:
                    track.recent_tokens.pop(seq, None)
        track.emitted_tokens[seq] = track.emitted_tokens.get(seq, 0) + len(toks)
        reason_enum = (
            item.finish_reasons[0]
            if item.finish_reasons
            else (tllm.FinishReason.CANCELLED if item.is_cancelled else None)
        )
        is_req_done = is_seq_final and (
            item.is_final
            or item.is_cancelled
            or (len(track.finished_seqs) + 1) >= track.meta.num_sequences
        )
        rows.append(
            self._build_step_row_locked(
                item,
                track,
                metrics,
                seq=seq,
                toks=toks,
                completion_tokens=track.emitted_tokens.get(seq, 0),
                is_seq_final=is_seq_final,
                is_request_done=is_req_done,
                reason_enum=reason_enum,
                override_lp_seq=override_lp_seq,
                stop_match_tokens=stop_match_tokens,
                pending_context_done=pending_context_done,
                row_idx=row_idx_base,
            )
        )
        if track.request_done:
            self._tracks.pop(item.handle, None)
        return rows

    def _release_kv_safe(self, cd: _PendingContextDone, context: str) -> None:
        if self._worker is None:
            return
        try:
            release_worker_kv_handoff(self._worker, cd.disagg_request_id, client_id=cd.client_id)
        except Exception as exc:
            logger.warning(
                f"Failed to release KV handoff {cd.disagg_request_id} ({context}): {exc}"
            )

    def _release_undelivered_context_handoffs(
        self, pending_context_done: Sequence[_PendingContextDone]
    ) -> None:
        for cd in pending_context_done:
            if self._disagg is not None:
                self._disagg.mark_context_failed_or_cancelled(self.session_id, cd.handle)
            self._release_kv_safe(cd, "outbox push failure")

    def try_push_batch(self, items: Sequence[DirectResponseItem]) -> bool:
        chunk_size = self._max_push_chunk
        pending_context_done: list[_PendingContextDone] = []
        closed_pending_cleanup: list[int] = []
        pushed_rows = 0
        pushed_all = False
        with self._lock:
            outbox_closed = self._closed
            if not outbox_closed and getattr(self._outbox, "is_closed", False):
                self._closed = True
                self._closed_by_outbox = True
                outbox_closed = True
            if outbox_closed:
                ctx_phase = int(pb.common_pb2.PHASE_CONTEXT_ONLY)
                for item in items:
                    track = self._tracks.pop(item.handle, None)
                    if track is None or track.meta.phase != ctx_phase:
                        continue
                    did = int(track.meta.disagg_request_id)
                    if item.is_final and not item.is_error and not item.is_cancelled and did != 0:
                        _res, cp = _extract_context_phase_params(item.raw_response)
                        reason_enum = item.finish_reasons[0] if item.finish_reasons else None
                        if _is_context_handoff_ready(cp, reason_enum):
                            pending_context_done.append(
                                _PendingContextDone(0, item.handle, did, int(item.client_id), False)
                            )
                            continue
                    closed_pending_cleanup.append(item.handle)
            else:
                rows: list[object] = []
                for item in items:
                    rows.extend(
                        self._build_rows_for_item_locked(
                            item, pending_context_done, row_idx_base=len(rows)
                        )
                    )
                if not rows:
                    return True
                self._step_seq = (self._step_seq + 1) & 0xFFFFFFFF
                step_seq = self._step_seq
                n_rows = len(rows)
                pushed_all = True
                # Hold _lock across chunks so concurrent terminal pushes cannot interleave.
                for offset in range(0, n_rows, chunk_size):
                    chunk = rows if n_rows <= chunk_size else rows[offset : offset + chunk_size]
                    n_pushed, pushed_ok, _ = self._push_rows_locked(chunk, step_seq=step_seq)
                    pushed_rows += n_pushed
                    if not pushed_ok:
                        pushed_all = False
                        break
                    if offset + chunk_size < n_rows:
                        self._server.notify_session_egress(self.session_id)
        if closed_pending_cleanup and self._disagg is not None:
            for hdl in closed_pending_cleanup:
                self._disagg.mark_context_failed_or_cancelled(self.session_id, hdl)
        pushed_cd = [cd for cd in pending_context_done if cd.row_idx < pushed_rows]
        unpushed_cd = [cd for cd in pending_context_done if cd.row_idx >= pushed_rows]
        if pushed_cd and self._disagg is not None:
            for cd in pushed_cd:
                if cd.suppressed or not self._disagg.mark_context_done(
                    self.session_id, cd.handle, cd.disagg_request_id, client_id=cd.client_id
                ):
                    self._release_kv_safe(cd, "suppressed handoff")
        if unpushed_cd:
            self._release_undelivered_context_handoffs(unpushed_cd)
        if pushed_rows > 0:
            self._server.notify_session_egress(self.session_id)
        return pushed_all

    def on_backpressure_disconnect(self, reason: str) -> None:
        with self._lock:
            closed_by_outbox = self._closed_by_outbox
            self._closed = True
            self._tracks.clear()
            self._forced_terminated.clear()
        self._outbox.close()
        if not closed_by_outbox:
            self._server.close_session_slow_consumer(self.session_id, reason)


class _ProbeSink:
    """Internal SessionSink capturing a single 1-token Health(probe=true) response."""

    __slots__ = ("_done", "ok", "message")

    def __init__(self) -> None:
        self._done = threading.Event()
        self.ok = False
        self.message = ""

    def try_push_batch(self, items: Sequence[DirectResponseItem]) -> bool:
        for item in items:
            if item.is_error:
                self.ok = False
                self.message = item.error_message or "health probe failed"
                self._done.set()
            elif item.is_final or item.is_cancelled:
                self.ok = not item.is_cancelled
                self.message = "probe cancelled" if item.is_cancelled else "probe ok"
                self._done.set()
        return True

    def on_backpressure_disconnect(self, reason: str) -> None:
        self.ok = False
        self.message = reason
        self._done.set()

    def wait(self, timeout_s: float) -> bool:
        return self._done.wait(timeout=max(0.01, float(timeout_s)))


class DirectRuntime:
    """Rank-0 single-event-loop ingress driver bridging DirectGrpcServer and DirectWorkerAdapter."""

    def __init__(
        self,
        worker: BaseWorker,
        native_server: _NativeServerProto,
        ring_mod: _RingModuleProto,
        service_mod: _ServiceModuleProto,
        *,
        adapter: DirectWorkerAdapter | None = None,
        config: DirectRuntimeConfig | None = None,
        egress_ring_capacity: int = 8192,
        vocab_size: int | None = None,
        disagg_manager: DisaggHandoffManager | None = None,
        blob_service: DirectBlobService | None = None,
    ) -> None:
        self._worker = worker
        self._server = native_server
        self._ring_mod = ring_mod
        self._service_mod = service_mod
        self._adapter = (
            adapter
            if adapter is not None
            else DirectWorkerAdapter(worker, on_fatal_error=native_server.enter_dead)
        )
        self._config = config if config is not None else DirectRuntimeConfig()
        self._egress_ring_capacity = int(egress_ring_capacity)
        self._vocab_size: int | None = None
        self.set_vocab_size(
            vocab_size if vocab_size is not None else resolve_worker_vocab_size(worker)
        )
        self._disagg = disagg_manager
        self._blob_service = blob_service
        take_digest_attr: object = getattr(native_server, "take_request_digest", None)
        self._take_request_digest: Callable[[int, int], bytes] | None = (
            cast(Callable[[int, int], bytes], take_digest_attr)
            if callable(take_digest_attr)
            else None
        )
        self._ring = native_server.ring_bridge()
        self._probe_seq = 0
        self._probe_lock = threading.Lock()

        self._sinks: dict[int, DirectSessionSink] = {}
        self._deferred_cancels: dict[int, dict[int, tuple[int, int]]] = {}
        self._last_metrics_refresh_mono = 0.0
        self._fatal_drain_deadline_mono: float | None = None

        self._stop_requested = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._started_event = threading.Event()
        self._run_error: BaseException | None = None

        self._kind_submit = getattr(ring_mod.IngressKind, "SUBMIT")
        self._ev_opened = getattr(service_mod.SessionEventKind, "OPENED")
        self._ev_closed = getattr(service_mod.SessionEventKind, "CLOSED")

    @property
    def adapter(self) -> DirectWorkerAdapter:
        return self._adapter

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def run_error(self) -> BaseException | None:
        return self._run_error

    def set_vocab_size(self, vocab_size: int | None) -> None:
        """Update the vocabulary upper bound used by Layer-2 request validation."""
        self._vocab_size = (
            vocab_size
            if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0
            else None
        )

    def cancel_request(self, session_id: int, handle: int, reason: int) -> None:
        """Cancel a live request from the control plane (e.g. ReleaseHandoffs tombstone)."""
        sink = self._sinks.get(int(session_id))
        if sink is None:
            return
        sink.note_cancel_reason(int(handle), int(reason))
        self._adapter.cancel(sink.stream_id, int(handle))

    def run_health_probe(self, timeout_s: float = 5.0) -> tuple[bool, str]:
        """Run an internal 1-token local probe through DirectWorkerAdapter for Health(probe=true)."""
        with self._probe_lock:
            self._probe_seq += 1
            stream_id = f"__health_probe_{self._probe_seq}"
        sink = _ProbeSink()
        try:
            self._adapter.register_stream(stream_id, sink)
        except Exception as exc:
            return False, f"probe stream registration failed: {exc}"
        try:
            probe_req = GenerationRequest(
                prompt_token_ids=[1],
                sampling_params=SamplingParams(max_tokens=1, detokenize=False),
                streaming=False,
            )
            self._adapter.submit_request(stream_id, 1, probe_req)
            if not sink.wait(timeout_s):
                self._adapter.cancel(stream_id, 1)
                return False, f"health probe timed out after {timeout_s:.2f}s"
            return sink.ok, sink.message
        except Exception as exc:
            return False, f"health probe failed: {exc}"
        finally:
            self._adapter.unregister_stream(stream_id)

    def check_gen_watchdogs(self, now_mono: float | None = None) -> int:
        """Fail and cancel streaming generation legs exceeding ``gen_max_wait_ms``."""
        if (
            self._disagg is None
            or not self._disagg.enabled
            or self._disagg.config.gen_max_wait_ms <= 0
        ):
            return 0
        now = time.monotonic() if now_mono is None else float(now_mono)
        fired = 0
        for sink in list(self._sinks.values()):
            for handle in sink.collect_expired_gen_waits(now):
                if sink.push_direct_error(
                    handle,
                    int(pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT),
                    "Generation KV transfer exceeded gen_max_wait_ms watchdog",
                    retry_scope=int(pb.common_pb2.RETRY_SCOPE_FROM_PREFILL),
                    require_unemitted_row=True,
                ):
                    self._adapter.cancel(sink.stream_id, handle)
                    self._disagg.record_gen_watchdog_fired(1)
                    fired += 1
        return fired

    def publish_metrics_once(self) -> None:
        """Refresh KV capacity, load snapshots, disagg counters, and watchdogs."""
        if self._disagg is not None and self._disagg.enabled:
            release_fn = functools.partial(release_worker_kv_handoff, self._worker)
            self._disagg.sweep_expired(release_kv_fn=release_fn)
            self.check_gen_watchdogs()
        if self._blob_service is not None:
            self._blob_service.drain_native_release_events()
            self._blob_service.sweep_expired()
        update_cap = getattr(self._server, "update_kv_capacity_bytes", None)
        if callable(update_cap):
            try:
                cap = read_kv_capacity_proto(self._worker)
                if cap.ListFields():
                    update_cap(cap.SerializeToString())
            except Exception as exc:
                logger.warning(f"Failed to refresh direct gRPC KV capacity snapshot: {exc}")
        update_load = getattr(self._server, "update_load_info_bytes", None)
        if callable(update_load):
            try:
                load = read_load_info_proto(self._worker)
                if self._disagg is not None and self._disagg.enabled:
                    load.disagg.CopyFrom(self._disagg.to_load_info_proto())
                if load.ListFields():
                    update_load(load.SerializeToString())
            except Exception as exc:
                logger.warning(f"Failed to refresh direct gRPC load snapshot: {exc}")
        self._last_metrics_refresh_mono = time.monotonic()

    def _maybe_wait_intake_window(self) -> None:
        engine = getattr(self._worker, "engine", None)
        if not getattr(engine, "client_io_during_gpu_wait", False):
            return
        wait_fn = getattr(engine, "wait_for_intake_window", None)
        if callable(wait_fn):
            wait_fn()

    def _drain_session_events(self) -> int:
        events = self._server.poll_session_events()
        for ev in events:
            sid = int(ev.session_id)
            if ev.kind == self._ev_opened:
                if sid in self._sinks:
                    continue
                outbox = self._server.get_session_outbox(sid)
                if outbox is None:
                    continue
                sink = DirectSessionSink(
                    session_id=sid,
                    outbox=outbox,
                    ring_mod=self._ring_mod,
                    native_server=self._server,
                    egress_ring_capacity=self._egress_ring_capacity,
                    disagg_manager=self._disagg,
                    worker=self._worker,
                )
                try:
                    self._adapter.register_stream(sink.stream_id, sink)
                except (RuntimeError, ValueError) as exc:
                    logger.warning(f"Failed to register direct session {sid}: {exc}")
                    continue
                self._sinks[sid] = sink
            elif ev.kind == self._ev_closed:
                self._deferred_cancels.pop(sid, None)
                sink = self._sinks.pop(sid, None)
                if sink is not None:
                    self._adapter.unregister_stream(sink.stream_id)
                if self._disagg is not None and self._disagg.enabled:
                    undelivered = getattr(ev, "undelivered_done_handles", ()) or ()
                    self._disagg.reclaim_undelivered_on_disconnect(
                        sid,
                        undelivered,
                        release_kv_fn=functools.partial(release_worker_kv_handoff, self._worker),
                    )
                if self._blob_service is not None:
                    self._blob_service.on_session_closed(sid)
        return len(events)

    def _drain_cancel_events(self) -> int:
        cancels = self._server.poll_cancel_events()
        for ev in cancels:
            sid, handle, reason = int(ev.session_id), int(ev.handle), int(ev.aux)
            sink = self._sinks.get(sid)
            if sink is None:
                self._drain_session_events()
                sink = self._sinks.get(sid)
            if sink is None:
                continue
            sink.note_cancel_reason(handle, reason)
            if self._adapter.cancel(sink.stream_id, handle) is CancelOutcome.NOT_FOUND:
                watermark = int(ev.payload.decode("ascii")) if ev.payload else 0
                self._deferred_cancels.setdefault(sid, {})[handle] = (reason, watermark)
        return len(cancels)

    def _handle_ingress_item(self, item: _IngressItemProto) -> None:
        if item.kind != self._kind_submit:
            return
        sid = int(item.session_id)
        handle = int(item.handle)
        raw_digest = (
            self._take_request_digest(sid, handle) if self._take_request_digest is not None else b""
        )
        request_digest = bytes(raw_digest) if isinstance(raw_digest, (bytes, bytearray)) else b""
        sink = self._sinks.get(sid)
        if sink is None:
            self._drain_session_events()
            sink = self._sinks.get(sid)
            if sink is None:
                return
        deferred_for_sid = self._deferred_cancels.get(sid)
        if deferred_for_sid is not None and handle in deferred_for_sid:
            cancel_reason, _watermark = deferred_for_sid.pop(handle)
            if not deferred_for_sid:
                self._deferred_cancels.pop(sid, None)
            sink.push_direct_cancelled(handle, cancel_reason)
            return
        drain_err = self._fatal_drain_error_if_active(_engine_fatal_error(self._worker))
        if drain_err is not None:
            phase = int(pb.common_pb2.PHASE_AGGREGATED)
            if item.payload:
                try:
                    drain_req = pb.request_pb2.Request()
                    drain_req.ParseFromString(bytes(item.payload))
                    phase = int(drain_req.phase)
                except DecodeError:
                    pass
            sink.push_direct_error(
                handle,
                int(pb.common_pb2.ERROR_CODE_DRAINING),
                f"Engine draining after fatal error: {drain_err}",
                retry_scope=_retry_scope_for_phase(phase),
            )
            return
        self._maybe_wait_intake_window()
        allow_disagg = bool(self._disagg is not None and self._disagg.enabled)
        try:
            mapped = map_request_bytes(
                item.payload,
                prompt_tokens_override=item.prompt_tokens,
                vocab_size=self._vocab_size,
                allow_disagg=allow_disagg,
                request_digest=request_digest,
            )
        except (DecodeError, ValueError) as exc:
            logger.warning(f"Direct submit mapping failed for handle={handle}: {exc}")
            sink.push_direct_error(
                handle, int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT), f"Invalid request: {exc}"
            )
            return
        except Exception as exc:
            logger.error(f"Unexpected direct submit mapping failure for handle={handle}: {exc}")
            sink.push_direct_error(
                handle,
                int(pb.common_pb2.ERROR_CODE_INTERNAL),
                f"Internal request mapping error: {exc}",
            )
            return
        if self._disagg is not None and self._disagg.enabled:
            if (
                mapped.meta.phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY)
                and mapped.meta.disagg_request_id != 0
                and self._disagg.check_context_tombstone(mapped.meta.disagg_request_id)
            ):
                sink.push_direct_cancelled(
                    mapped.meta.handle, int(pb.common_pb2.CANCEL_REASON_HANDOFF_RELEASED)
                )
                return
            ok_adm, err_code, err_msg = self._disagg.record_accepted(
                mapped.meta.phase,
                session_id=sid,
                handle=mapped.meta.handle,
                disagg_request_id=mapped.meta.disagg_request_id,
            )
            if not ok_adm:
                sink.push_direct_error(
                    mapped.meta.handle,
                    err_code,
                    err_msg,
                    retry_scope=int(pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID),
                )
                return
        sink.register_request(mapped.meta, mapped.generation_request)
        try:
            cid = self._adapter.submit_request(
                sink.stream_id, mapped.meta.handle, mapped.generation_request
            )
            if (
                self._disagg is not None
                and self._disagg.enabled
                and mapped.meta.phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY)
                and mapped.meta.disagg_request_id != 0
            ):
                self._disagg.set_client_id(mapped.meta.disagg_request_id, cid)
        except Exception as exc:
            logger.warning(
                f"Direct submit rejected by adapter for session={sid} handle={handle}: {exc}"
            )
            if self._disagg is not None and mapped.meta.phase == int(
                pb.common_pb2.PHASE_CONTEXT_ONLY
            ):
                self._disagg.mark_context_failed_or_cancelled(sid, mapped.meta.handle)
            sink.push_direct_error(
                mapped.meta.handle,
                int(pb.common_pb2.ERROR_CODE_INTERNAL),
                str(exc),
                retry_scope=(
                    int(pb.common_pb2.RETRY_SCOPE_FROM_PREFILL)
                    if mapped.meta.phase == int(pb.common_pb2.PHASE_GENERATION_ONLY)
                    else int(pb.common_pb2.RETRY_SCOPE_NONE)
                ),
            )

    def _fatal_drain_error_if_active(self, engine_err: object) -> str | None:
        """Start or continue the fatal-error drain window while live requests remain.

        Returns the fatal error message while the drain window is active, or ``None``
        when ``engine_err`` is ``None``, no live work remains, or the window has expired.
        """
        if engine_err is None:
            return None
        has_work = self._adapter.has_live_entries() or self._adapter.has_inflight_push()
        if not has_work:
            return None
        msg = str(engine_err)
        now = time.monotonic()
        if self._fatal_drain_deadline_mono is None:
            self._server.enter_draining(msg)
            self._fatal_drain_deadline_mono = now + float(self._config.fatal_drain_timeout_s)
        if now < self._fatal_drain_deadline_mono:
            return msg
        return None

    def _check_fatal_error(self) -> None:
        engine_err = _engine_fatal_error(self._worker)
        if self._fatal_drain_error_if_active(engine_err) is not None:
            return
        err = engine_err if engine_err is not None else getattr(self._worker, "_fatal_error", None)
        if err is not None:
            self._adapter.handle_fatal_error(str(err))
            return
        pending = self._adapter.pending_fatal_message
        if (
            pending is not None
            and not self._adapter.has_live_entries()
            and not self._adapter.has_inflight_push()
        ):
            self._adapter.notify_fatal_error(pending)

    def _maybe_publish_metrics(self, refresh_interval_s: float) -> None:
        if (time.monotonic() - self._last_metrics_refresh_mono) >= refresh_interval_s:
            self.publish_metrics_once()

    def drain_once(self) -> int:
        """Synchronously drain pending session/cancel events and one batch of ingress items."""
        handled = self._drain_session_events()
        handled += self._drain_cancel_events()
        if self._blob_service is not None:
            handled += self._blob_service.drain_native_release_events()
        items = self._ring.drain_ingress(self._config.drain_batch_size)
        for item in items:
            self._handle_ingress_item(item)
        if self._deferred_cancels:
            deq_pos = int(self._ring.ingress_dequeue_pos)
            for sid in list(self._deferred_cancels):
                per_sid = self._deferred_cancels[sid]
                stale = [h for h, (_r, wm) in per_sid.items() if deq_pos >= wm]
                for h in stale:
                    del per_sid[h]
                if not per_sid:
                    del self._deferred_cancels[sid]
        self._check_fatal_error()
        return handled + len(items)

    def _on_event_fd_ready(self) -> None:
        self._server.ack_ingress_event()
        if self._wake_event is not None:
            self._wake_event.set()

    async def run(self) -> None:
        """Run the single-event-loop ingress pump until ``request_stop()`` is called."""
        loop = asyncio.get_running_loop()
        wake_event = asyncio.Event()
        self._loop = loop
        self._wake_event = wake_event
        fd = self._server.ingress_event_fd
        reader_added = False
        if fd >= 0:
            try:
                loop.add_reader(fd, self._on_event_fd_ready)
                reader_added = True
            except (OSError, NotImplementedError) as exc:
                logger.debug(f"Falling back to timed polling for direct ingress eventfd: {exc}")
        if self._last_metrics_refresh_mono == 0.0:
            self.publish_metrics_once()
        refresh_interval_s = float(self._config.metrics_refresh_interval_s)
        self._started_event.set()
        loop_failed = False
        try:
            while not self._stop_requested.is_set():
                wake_event.clear()
                while not self._stop_requested.is_set():
                    if self.drain_once() == 0:
                        break
                    self._maybe_publish_metrics(refresh_interval_s)
                    await asyncio.sleep(0)
                if self._stop_requested.is_set():
                    break
                self._maybe_publish_metrics(refresh_interval_s)
                wait_s = max(0.001, float(self._config.poll_interval_s))
                if self._fatal_drain_deadline_mono is not None:
                    remaining_s = self._fatal_drain_deadline_mono - time.monotonic()
                    if remaining_s > 0.0:
                        wait_s = min(wait_s, max(0.001, remaining_s))
                try:
                    await asyncio.wait_for(
                        wake_event.wait(),
                        timeout=wait_s,
                    )
                except asyncio.TimeoutError:
                    pass
        except BaseException:
            loop_failed = True
            raise
        finally:
            if reader_added:
                try:
                    loop.remove_reader(fd)
                except OSError:
                    pass
            self._drain_session_events()
            self._adapter.close(error_cause="engine_dead" if loop_failed else "generic")
            self._sinks.clear()
            self._loop = None
            self._wake_event = None

    def request_stop(self) -> None:
        """Signal the running event loop to drain and exit cleanly."""
        self._stop_requested.set()
        loop = self._loop
        wake = self._wake_event
        if loop is not None and wake is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass

    def start(self, *, timeout_s: float = 10.0) -> None:
        """Launch the single-event-loop ingress driver on a dedicated rank-0 thread."""
        if self._thread is not None and self._thread.is_alive():
            if self._stop_requested.is_set():
                raise RuntimeError("DirectRuntime previous thread is still alive while stopping")
            return
        self._stop_requested.clear()
        self._started_event.clear()
        self._run_error = None

        def _thread_main() -> None:
            try:
                asyncio.run(self.run())
            except BaseException as exc:
                self._run_error = exc
                self._started_event.set()
                logger.error(f"DirectRuntime event loop failed: {exc}")
                self._adapter.wait_for_inflight_pushes(timeout_s=5.0)
                try:
                    self._server.enter_dead(f"DirectRuntime event loop failed: {exc}")
                except Exception as dead_exc:
                    logger.warning(f"Failed to mark native server DEAD: {dead_exc}")

        self._thread = threading.Thread(
            target=_thread_main,
            name="trtllm-direct-grpc-runtime",
            daemon=True,
        )
        self._thread.start()
        if not self._started_event.wait(timeout=timeout_s):
            self.request_stop()
            raise TimeoutError("DirectRuntime failed to start within timeout")
        if self._run_error is not None:
            raise RuntimeError(f"DirectRuntime failed during startup: {self._run_error}")

    def stop(self, *, timeout_s: float = 10.0) -> None:
        """Stop the dedicated event-loop thread and close the worker adapter.

        Raises:
            TimeoutError: If the runtime thread does not exit within ``timeout_s``;
                in that case the thread reference, adapter, and sinks are retained
                so the live thread is not mutated underneath it.
        """
        self.request_stop()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                raise TimeoutError(f"DirectRuntime thread did not exit within {timeout_s}s")
        self._thread = None
        self._adapter.close()
        self._sinks.clear()
