# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SessionService.Stream bidirectional-stream servicer for trtllm.engine.v1 (v1.1).

Implements:
  - SessionOpen / SessionAccepted handshake with major == 1 enforcement & minor negotiation
  - SubmitBatch -> SubmitAck (strict O1 ordering: ack precedes any output row of that batch;
    piggybacked on Frame.acks[] when rows are queued, else standalone ServerMessage.submit_ack)
  - Columnar Frame packing via wire_codec.encode_frame (13 hot columns + 5 logprobs columns +
    sparse RowExtra with PromptInfo / prompt_logprobs chunking / FinalInfo / ErrorInfo /
    unsigned SignedHandoff / streaming OutputTensor append-only segments)
  - CancelBatch (specific handles or all=true, idempotent, emits CANCELLED terminal row + usage)
  - Progress tracking + two-tier backpressure (backlog frame coalescing never crossing
    SessionNotice barrier; soft_unconsumed_bytes -> row-level OVERLOADED;
    hard_unconsumed_bytes / stall_timeout -> abort stream UNAVAILABLE + cancel in-flight)
  - Automatic cleanup on session disconnect (cancel in-flight requests + release session blobs)
  - Piggybacked / standalone IterationStats (to single subscribed session) and LoraSetChanged
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import dataclasses
import importlib
import inspect
import logging
import secrets
import struct
import sys
import time
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping, Sequence
from typing import Protocol, SupportsIndex, SupportsInt

import grpc
from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

from ._output_builder import (
    StreamingTensorSegment,
    append_streaming_tensor_slice,
    build_context_chunk_stats,
    build_prompt_logprobs_chunks,
    build_request_timing,
    build_signed_handoff,
    build_spec_stats,
    build_time_breakdown,
    encode_output_tensor,
    extract_token_logprobs,
    resolve_finish_reason,
)
from .blob_store import BlobQuotaExceededError, BlobStore, TensorDeliveryError
from .capabilities import (
    _build_rendezvous_tickets,
    _normalize_optional_dir,
    _resolve_lora_path,
    _validate_http_media_url,
    build_session_limits,
    filter_capabilities_for_minor,
    validate_request,
)
from .request_mapper import MappedRequest, RequestMapper, _release_shared_handle_if_needed

logger = logging.getLogger(__name__)

# Hard upper bound on disjoint handle intervals per session so pathological
# non-monotonic/random handle generators cannot exhaust host memory.
_MAX_DISJOINT_HANDLE_INTERVALS = 65536

_MROPE_HANDLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("mrope_position_ids_handle", "mrope_position_ids"),
    ("mrope_position_deltas_handle", "mrope_position_deltas"),
)

_RELEASE_HANDOFF_STATUS_MAP: dict[str, int] = {
    "released": pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
    "not_found": pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
    "in_transfer": pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER,
    "pending_cancelled": pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
}

_TERMINAL_RELEASE_HANDOFF_STATUSES: frozenset[int] = frozenset(
    {
        pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
        pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
        pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
    }
)

# Optional compatibility arguments that a concrete runtime adapter may explicitly omit when
# the underlying engine computes them internally (e.g. BaseLLM computes arrival_time via
# steady_clock_now()). Core generate_async arguments are never silently dropped.
_COMPAT_OMITTABLE_GENERATE_ARGS: frozenset[str] = frozenset({"arrival_time"})

_FRAME_HEADER_OVERHEAD_BYTES = 64


class EngineRuntimeAdapter(Protocol):
    """Explicit submission interface decoupling SessionServiceServicer from LLM signatures."""

    @property
    def omitted_optional_args(self) -> frozenset[str]: ...

    def submit(
        self,
        inputs: object,
        *,
        sampling_params: object,
        streaming: bool,
        lora_request: object,
        kv_cache_retention_config: object,
        disaggregated_params: object,
        trace_headers: dict[str, str] | None,
        scheduling_params: object,
        conversation_params: object,
        cache_salt: str | None,
        priority: float,
        kv_hints: object,
        arrival_time: float | None = None,
    ) -> object: ...


@dataclasses.dataclass(frozen=True)
class TrtllmRuntimeAdapter:
    """Explicit runtime adapter for TensorRT-LLM ``BaseLLM`` / ``AsyncLLM`` / test runtimes."""

    llm: object
    omitted_optional_args: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        unknown = self.omitted_optional_args - _COMPAT_OMITTABLE_GENERATE_ARGS
        if unknown:
            raise ValueError(
                f"omitted_optional_args may only contain {sorted(_COMPAT_OMITTABLE_GENERATE_ARGS)}, "
                f"got {sorted(unknown)}"
            )

    def submit(
        self,
        inputs: object,
        *,
        sampling_params: object,
        streaming: bool,
        lora_request: object,
        kv_cache_retention_config: object,
        disaggregated_params: object,
        trace_headers: dict[str, str] | None,
        scheduling_params: object,
        conversation_params: object,
        cache_salt: str | None,
        priority: float,
        kv_hints: object,
        arrival_time: float | None = None,
    ) -> object:
        gen_fn = getattr(self.llm, "generate_async", None)
        if not callable(gen_fn):
            raise AttributeError(f"{type(self.llm).__name__} has no callable generate_async")
        kwargs: dict[str, object] = {
            "sampling_params": sampling_params,
            "streaming": streaming,
            "lora_request": lora_request,
            "kv_cache_retention_config": kv_cache_retention_config,
            "disaggregated_params": disaggregated_params,
            "trace_headers": trace_headers,
            "scheduling_params": scheduling_params,
            "conversation_params": conversation_params,
            "cache_salt": cache_salt,
            "priority": priority,
            "kv_hints": kv_hints,
        }
        if arrival_time is not None and "arrival_time" not in self.omitted_optional_args:
            kwargs["arrival_time"] = arrival_time
        return gen_fn(inputs, **kwargs)


def _runtime_accepts_optional_arg(llm: object, arg_name: str) -> bool:
    """Determine once at servicer setup whether ``llm.generate_async`` accepts ``arg_name``."""
    gen_fn = getattr(llm, "generate_async", None)
    if not callable(gen_fn):
        return True
    try:
        sig = inspect.signature(gen_fn)
    except (TypeError, ValueError):
        return True

    params = list(sig.parameters.values())
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return any(
            p.name == arg_name
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            for p in params
        )

    # Instance-bound callable accepting **kwargs directly (e.g. test stub closure).
    if "generate_async" in getattr(llm, "__dict__", {}):
        return True

    # Unwrap thin (*args, **kwargs) class forwarders (e.g. AsyncLLM -> BaseLLM) once at init.
    for cls in type(llm).__mro__:
        raw = cls.__dict__.get("generate_async")
        if raw is None:
            continue
        try:
            cls_sig = inspect.signature(raw)
        except (TypeError, ValueError):
            continue
        cls_params = list(cls_sig.parameters.values())
        if cls_params and cls_params[0].name in ("self", "cls"):
            cls_params = cls_params[1:]
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cls_params):
            return any(
                p.name == arg_name
                and p.kind
                in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                for p in cls_params
            )
    return True


def resolve_runtime_adapter(llm: object) -> TrtllmRuntimeAdapter:
    """Resolve an explicit ``TrtllmRuntimeAdapter`` for ``llm`` once at servicer construction."""
    omitted: set[str] = set()
    for opt_arg in _COMPAT_OMITTABLE_GENERATE_ARGS:
        if not _runtime_accepts_optional_arg(llm, opt_arg):
            omitted.add(opt_arg)
    if omitted:
        logger.debug(
            "TrtllmRuntimeAdapter for %s omits allowlisted optional args %s",
            type(llm).__name__,
            sorted(omitted),
        )
    return TrtllmRuntimeAdapter(llm=llm, omitted_optional_args=frozenset(omitted))


class _AsyncMediaLoader(Protocol):
    async def async_load_bytes(self, data: bytes) -> object: ...
    async def async_load(self, url: str) -> object: ...


def _parse_release_handoff_status(st: object) -> int:
    """Normalize a backend release_handoffs status (enum int or status name) to protobuf enum."""
    if isinstance(st, int) and not isinstance(st, bool):
        return int(st)
    return _RELEASE_HANDOFF_STATUS_MAP.get(
        str(st).lower(), pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND
    )


def _extract_dp_mrope_config(dp: object) -> dict[str, object] | None:
    """Extract validated ``mrope_config`` handle dict from ``DisaggregatedParams``, if set."""
    dp_ids = getattr(dp, "mrope_position_ids_handle", None)
    dp_deltas = getattr(dp, "mrope_position_deltas_handle", None)
    if dp_ids is None:
        return None
    if dp_deltas is None:
        raise RuntimeError(
            "`mrope_position_ids_handle` and `mrope_position_deltas_handle` "
            "must both be provided, or both `None`."
        )
    return {
        "mrope_position_ids": dp_ids,
        "mrope_position_deltas": dp_deltas,
    }


def _release_mapped_mrope_handles(mapped: MappedRequest) -> None:
    """Release any exported SharedTensorContainer mRoPE handles on a MappedRequest."""
    dp = mapped.disaggregated_params
    if dp is None:
        return
    for dp_attr, _ in _MROPE_HANDLE_PAIRS:
        handle_obj = getattr(dp, dp_attr, None)
        if handle_obj is not None:
            _release_shared_handle_if_needed(handle_obj)
            try:
                setattr(dp, dp_attr, None)
            except (AttributeError, TypeError):
                pass


def _release_preprocessed_mm_handles(
    inputs_obj: object, mapped: MappedRequest | None = None
) -> None:
    """Release exported SharedTensorContainer handles on a PreprocessedInputs or MultimodalParams."""
    mm_params = getattr(inputs_obj, "multimodal_params", None)
    if mm_params is None:
        mm_params = inputs_obj if hasattr(inputs_obj, "release_handles") else None
    if mm_params is None:
        return
    # Clear matching mRoPE references from mapped.disaggregated_params before releasing so
    # _release_mapped_mrope_handles() in finally does not double-release the same handle dicts.
    dp = mapped.disaggregated_params if mapped is not None else None
    mm_dict = getattr(mm_params, "multimodal_data", None)
    if dp is not None and isinstance(mm_dict, dict):
        mrope_cfg = mm_dict.get("mrope_config")
        if isinstance(mrope_cfg, dict):
            for dp_attr, cfg_key in _MROPE_HANDLE_PAIRS:
                dp_h = getattr(dp, dp_attr, None)
                if dp_h is not None and dp_h is mrope_cfg.get(cfg_key):
                    try:
                        setattr(dp, dp_attr, None)
                    except (AttributeError, TypeError):
                        pass
    release_fn = getattr(mm_params, "release_handles", None)
    if callable(release_fn):
        try:
            release_fn()
        except Exception as exc:
            logger.debug("Failed to release preprocessed multimodal handles: %s", exc)


@dataclasses.dataclass
class DisaggCounters:
    """Shared disagg counters reported by ControlService.GetLoad."""

    accepted_aggregated: int = 0
    accepted_context_only: int = 0
    accepted_generation_only: int = 0
    context_done_emitted: int = 0
    active_handoffs: int = 0
    expired_handoffs: int = 0
    released_handoffs: int = 0
    released_undelivered_handoffs: int = 0
    pending_cancelled_handoffs: int = 0
    consumed_handoffs: int = 0
    failed_handoffs: int = 0
    gen_watchdog_fired: int = 0

    def has_activity(self) -> bool:
        """Return True if any request acceptance or context-done counter is non-zero."""
        return bool(
            self.accepted_aggregated
            or self.accepted_context_only
            or self.accepted_generation_only
            or self.context_done_emitted
        )

    def to_proto(self) -> ProtoMessage:
        """Serialize all 12 counters into a ``control_pb2.DisaggLoadInfo`` message."""
        return pb.control_pb2.DisaggLoadInfo(
            accepted_aggregated=self.accepted_aggregated,
            accepted_context_only=self.accepted_context_only,
            accepted_generation_only=self.accepted_generation_only,
            context_done_emitted=self.context_done_emitted,
            active_handoffs=self.active_handoffs,
            expired_handoffs=self.expired_handoffs,
            released_handoffs=self.released_handoffs,
            released_undelivered_handoffs=self.released_undelivered_handoffs,
            pending_cancelled_handoffs=self.pending_cancelled_handoffs,
            consumed_handoffs=self.consumed_handoffs,
            failed_handoffs=self.failed_handoffs,
            gen_watchdog_fired=self.gen_watchdog_fired,
        )


@dataclasses.dataclass(slots=True)
class _InflightRequest:
    handle: int
    mapped: MappedRequest
    host_accept_ns: int
    engine_request_id: int
    engine_handle: object = None
    task: asyncio.Task[object] | None = None
    started: bool = False
    cancelled_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED
    terminal_emitted: bool = False
    disagg_request_id: int | None = None
    finished_seqs: set[int] = dataclasses.field(default_factory=set)
    last_prompt_len: int = 0
    last_completion_counts: dict[int, int] = dataclasses.field(default_factory=dict)
    last_cached_tokens: int = 0
    last_decoding_iter: int = 0
    last_avg_decoded_tokens_per_iter: float = 0.0


def _split_time_breakdown_pieces(
    tb: ProtoMessage,
    *,
    max_frame_bytes: int,
    blob_store: BlobStore,
    session_id: int,
    handle: int,
    preferred_deliveries: tuple[int, ...],
) -> tuple[list[ProtoMessage], ProtoMessage]:
    """Ensure ``TimeBreakdown`` fits within ``max_frame_bytes`` per output.proto.

    Returns ``(prefix_pieces, final_piece)`` where each ``prefix_piece`` has
    ``has_more=True`` and must be emitted on a non-final row ahead of ``SEQ_FINAL``,
    and ``final_piece`` goes on ``FinalInfo.time_breakdown``.
    """
    budget = max(512, int(max_frame_bytes * 0.85))
    if tb.ByteSize() <= budget or tb.WhichOneof("payload_ref") is not None:
        return [], tb

    # Option 2 (output.proto): out-of-band SHM / Blob reference when negotiated and steps/chunks
    # exceed a single frame budget. Prefer continuation splitting when only INLINE is allowed.
    raw = tb.SerializeToString()
    for delivery in preferred_deliveries:
        if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
            shm_loc = blob_store.put_shm_bytes(
                session_id,
                raw,
                handle=handle,
                quota_error_label="TimeBreakdown SHM",
            )
            return [], pb.output_pb2.TimeBreakdown(shm=shm_loc)
        if delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
            blob_loc = blob_store.put_blob(session_id, raw, handle=handle)
            return [], pb.output_pb2.TimeBreakdown(blob=blob_loc)

    # Option 1 (output.proto): split steps[] and ctx_chunks[] into continuation pieces so no
    # single Frame exceeds max_frame_bytes.
    all_steps = list(tb.steps)
    all_chunks = list(tb.ctx_chunks)
    has_cgf = tb.HasField("ctx_gpu_forward_ms")
    has_cgs = tb.HasField("ctx_gpu_sample_ms")

    pieces: list[ProtoMessage] = []
    step_idx = 0
    chunk_idx = 0
    while True:
        piece = pb.output_pb2.TimeBreakdown(
            steps_offset=step_idx,
            ctx_chunks_offset=chunk_idx,
        )
        added = 0
        while step_idx < len(all_steps):
            st = all_steps[step_idx]
            st_size = st.ByteSize() + 4
            if added > 0 and piece.ByteSize() + st_size > budget:
                break
            piece.steps.append(st)
            step_idx += 1
            added += 1
        while chunk_idx < len(all_chunks):
            ch = all_chunks[chunk_idx]
            ch_size = ch.ByteSize() + 4
            if added > 0 and piece.ByteSize() + ch_size > budget:
                break
            piece.ctx_chunks.append(ch)
            chunk_idx += 1
            added += 1

        more = step_idx < len(all_steps) or chunk_idx < len(all_chunks)
        piece.has_more = more
        if not more:
            if has_cgf:
                piece.ctx_gpu_forward_ms = tb.ctx_gpu_forward_ms
            if has_cgs:
                piece.ctx_gpu_sample_ms = tb.ctx_gpu_sample_ms
            pieces.append(piece)
            break
        pieces.append(piece)

    return pieces[:-1], pieces[-1]


def _unfinished_seq_indices(expected_seqs: int, finished_seqs: set[int]) -> list[int]:
    """Return sorted sequence indices that have not yet emitted SEQ_FINAL."""
    target_count = max(1, expected_seqs)
    return [s for s in range(target_count) if s not in finished_seqs]


@dataclasses.dataclass(slots=True)
class _OutboxItem:
    """One queued unit in a session's outbound queue."""

    kind: str  # "rows" | "ack" | "notice" | "iter_stats" | "lora_changed"
    payload: object
    iter_no: int = 0
    approx_bytes: int = 0


@dataclasses.dataclass(slots=True)
class _FramePayloadParts:
    """Intermediate assembled frame fields prior to protobuf or raw-bytes encoding."""

    rows: list[wire_codec.FrameRow]
    iter_first: int
    iter_last: int
    acks: list[ProtoMessage]
    iter_stats: list[ProtoMessage]
    lora_deltas: list[ProtoMessage]


@dataclasses.dataclass(slots=True)
class _RawStreamEnvelope:
    """Pre-serialized ServerMessage plus lightweight metadata for native C++ transport."""

    raw: bytes
    is_frame: bool = False
    is_notice: bool = False
    is_dead: bool = False
    accepted_limits: ProtoMessage | None = None


def _estimate_row_bytes(row: wire_codec.FrameRow) -> int:
    # Base fixed columns (~64 B) + tokens + logprobs + extra.
    n = 64 + 4 * len(row.tokens)
    if row.lp_sampled is not None:
        n += 4 * len(row.lp_sampled)
    if row.lp_rank is not None:
        n += 4 * len(row.lp_rank)
    if row.lp_topk is not None:
        n += 4 * (len(row.lp_topk) + 1)
        for cands in row.lp_topk:
            n += 8 * len(cands)
    if row.extra is not None:
        if isinstance(row.extra, (bytes, bytearray, memoryview)):
            n += len(row.extra)
        else:
            n += row.extra.ByteSize()
    return n


def _is_row_splittable(row: wire_codec.FrameRow) -> bool:
    """Return True when ``row`` can safely be split into token prefix + suffix chunks."""
    if len(row.tokens) <= 1:
        return False
    if row.replace_from != wire_codec.NO_REPLACE_FROM:
        return False
    if row.extra is not None:
        extra_msg: ProtoMessage | None
        if isinstance(row.extra, (bytes, bytearray, memoryview)):
            extra_msg = pb.output_pb2.RowExtra()
            try:
                extra_msg.ParseFromString(bytes(row.extra))
            except (DecodeError, TypeError, ValueError):
                return False
        else:
            extra_msg = row.extra
        # Splitting a row with streaming OutputTensor slices would desync token_range.
        if extra_msg.tensors:
            return False
    return True


def _split_oversized_row_once(
    row: wire_codec.FrameRow,
    *,
    max_bytes: int,
    force_split: bool = False,
) -> tuple[wire_codec.FrameRow, wire_codec.FrameRow] | None:
    """Split ``row`` into ``(head_chunk, tail_chunk)`` preserving wire invariants.

    ``head_chunk`` carries a non-empty prefix of ``row.tokens`` (and ``FIRST_ROW`` /
    ``PromptInfo`` if present), while ``tail_chunk`` retains ``SEQ_FINAL`` / ``REQUEST_DONE`` /
    ``FinalInfo`` / ``ErrorInfo`` / ``SignedHandoff`` and the remaining tokens.
    """
    if not _is_row_splittable(row):
        return None
    n_tok = len(row.tokens)

    # Separate PromptInfo (belongs on head_chunk) from terminal/other RowExtra fields (tail_chunk).
    head_extra: ProtoMessage | None = None
    tail_extra: ProtoMessage | None = None
    if row.extra is not None:
        if isinstance(row.extra, (bytes, bytearray, memoryview)):
            orig_extra = pb.output_pb2.RowExtra()
            orig_extra.ParseFromString(bytes(row.extra))
        else:
            orig_extra = pb.output_pb2.RowExtra()
            orig_extra.CopyFrom(row.extra)
        if orig_extra.HasField("prompt_info"):
            head_extra = pb.output_pb2.RowExtra(prompt_info=orig_extra.prompt_info)
            orig_extra.ClearField("prompt_info")
        if orig_extra.ByteSize() > 0:
            tail_extra = orig_extra

    head_base = _FRAME_HEADER_OVERHEAD_BYTES + 64 + (head_extra.ByteSize() if head_extra else 0)
    avail = max(16, max_bytes - head_base)

    # Choose the largest non-empty token prefix fitting within ``avail`` (leaving >= 1 token
    # or at least splitting in half when ``force_split`` is requested after wire-size check).
    per_tok = 4
    if row.lp_sampled is not None:
        per_tok += 4
    if row.lp_rank is not None:
        per_tok += 4
    split_k = 0
    acc = 4 if row.lp_topk is not None else 0
    for idx in range(n_tok):
        step_b = per_tok + (8 * len(row.lp_topk[idx]) + 4 if row.lp_topk is not None else 0)
        if split_k > 0 and acc + step_b > avail:
            break
        acc += step_b
        split_k += 1

    is_terminal = bool(
        row.row_flags & (wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE)
    )
    if split_k >= n_tok:
        if is_terminal and tail_extra is not None:
            # Move tokens onto a non-terminal prefix row so the final metadata fits on its own row.
            split_k = max(1, min(n_tok, avail // max(1, per_tok)))
            if split_k == n_tok and force_split and n_tok > 1:
                split_k = n_tok // 2
        elif force_split and n_tok > 1:
            split_k = n_tok // 2
        else:
            return None
    if split_k <= 0:
        return None
    if not is_terminal and split_k >= n_tok:
        split_k = n_tok // 2
        if split_k <= 0:
            return None

    head_flags = row.row_flags & ~(
        wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA
        | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
    )
    if head_extra is not None:
        head_flags |= wire_codec.ROW_FLAG_HAS_EXTRA

    tail_flags = row.row_flags & ~(
        wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
        | wire_codec.ROW_FLAG_HAS_EXTRA
    )
    if tail_extra is not None:
        tail_flags |= wire_codec.ROW_FLAG_HAS_EXTRA

    tail_tokens = row.tokens[split_k:]
    tail_has_lp = row.lp_sampled is not None and len(tail_tokens) > 0
    if not tail_has_lp:
        tail_flags &= ~wire_codec.ROW_FLAG_HAS_LOGPROBS

    head_row = wire_codec.FrameRow(
        handle=row.handle,
        seq=row.seq,
        tokens=row.tokens[:split_k],
        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
        row_flags=head_flags,
        stop_index=wire_codec.NO_STOP_INDEX,
        replace_from=wire_codec.NO_REPLACE_FROM,
        cum_logprob=None,
        decoding_iter=row.decoding_iter,
        cached_tokens=row.cached_tokens,
        lp_sampled=row.lp_sampled[:split_k] if row.lp_sampled is not None else None,
        lp_rank=row.lp_rank[:split_k] if row.lp_rank is not None else None,
        lp_topk=row.lp_topk[:split_k] if row.lp_topk is not None else None,
        extra=head_extra,
        avg_decoded_tokens_per_iter=row.avg_decoded_tokens_per_iter,
    )
    tail_row = wire_codec.FrameRow(
        handle=row.handle,
        seq=row.seq,
        tokens=tail_tokens,
        finish=row.finish,
        row_flags=tail_flags,
        stop_index=row.stop_index,
        replace_from=wire_codec.NO_REPLACE_FROM,
        cum_logprob=row.cum_logprob,
        decoding_iter=row.decoding_iter,
        cached_tokens=row.cached_tokens,
        lp_sampled=row.lp_sampled[split_k:] if tail_has_lp and row.lp_sampled is not None else None,
        lp_rank=row.lp_rank[split_k:] if tail_has_lp and row.lp_rank is not None else None,
        lp_topk=row.lp_topk[split_k:] if tail_has_lp and row.lp_topk is not None else None,
        extra=tail_extra,
        avg_decoded_tokens_per_iter=row.avg_decoded_tokens_per_iter,
    )
    return head_row, tail_row


def _split_prompt_info_from_row(
    row: wire_codec.FrameRow,
) -> tuple[wire_codec.FrameRow, wire_codec.FrameRow] | None:
    """Split ``PromptInfo`` off into a preceding 0-token ``FIRST_ROW`` when combined with tokens/other extras."""
    if row.extra is None:
        return None
    if isinstance(row.extra, (bytes, bytearray, memoryview)):
        orig_extra = pb.output_pb2.RowExtra()
        try:
            orig_extra.ParseFromString(bytes(row.extra))
        except (DecodeError, TypeError, ValueError):
            return None
    else:
        orig_extra = pb.output_pb2.RowExtra()
        orig_extra.CopyFrom(row.extra)
    if not orig_extra.HasField("prompt_info"):
        return None
    prompt_extra = pb.output_pb2.RowExtra(prompt_info=orig_extra.prompt_info)
    orig_extra.ClearField("prompt_info")
    # Only split when the remaining row still carries tokens, terminal flags, or other extras.
    has_other_extra = orig_extra.ByteSize() > 0
    is_terminal = bool(
        row.row_flags & (wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE)
    )
    if not row.tokens and not has_other_extra and not is_terminal:
        return None
    first_row = wire_codec.FrameRow(
        handle=row.handle,
        seq=row.seq,
        tokens=[],
        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
        extra=prompt_extra,
    )
    tail_flags = row.row_flags & ~wire_codec.ROW_FLAG_FIRST_ROW
    if has_other_extra:
        tail_flags |= wire_codec.ROW_FLAG_HAS_EXTRA
    else:
        tail_flags &= ~wire_codec.ROW_FLAG_HAS_EXTRA
    tail_row = wire_codec.FrameRow(
        handle=row.handle,
        seq=row.seq,
        tokens=row.tokens,
        finish=row.finish,
        row_flags=tail_flags,
        stop_index=row.stop_index,
        replace_from=row.replace_from,
        cum_logprob=row.cum_logprob,
        decoding_iter=row.decoding_iter,
        cached_tokens=row.cached_tokens,
        lp_sampled=row.lp_sampled,
        lp_rank=row.lp_rank,
        lp_topk=row.lp_topk,
        extra=orig_extra if has_other_extra else None,
        avg_decoded_tokens_per_iter=row.avg_decoded_tokens_per_iter,
    )
    return first_row, tail_row


def _extract_first_row_from_batch(
    batch_rows: Sequence[wire_codec.FrameRow],
) -> wire_codec.FrameRow | None:
    """Split ``FIRST_ROW`` + ``PromptInfo`` off its owning row in ``batch_rows`` into a 0-token row.

    Mutates the owning row in-place to clear ``prompt_info`` and ``ROW_FLAG_FIRST_ROW`` (and clears
    ``ROW_FLAG_HAS_EXTRA`` if no other ``RowExtra`` fields remain). Returns the extracted 0-token
    ``FIRST_ROW`` so callers can enqueue it ahead of continuation rows (``PromptLogprobs`` /
    ``TimeBreakdown``) per ``common.proto:80-81``, or ``None`` if no row carries ``PromptInfo``.
    """
    for orig in batch_rows:
        if (
            (orig.row_flags & wire_codec.ROW_FLAG_FIRST_ROW)
            and orig.extra is not None
            and not isinstance(orig.extra, (bytes, bytearray, memoryview))
            and orig.extra.HasField("prompt_info")
        ):
            first_extra = pb.output_pb2.RowExtra(prompt_info=orig.extra.prompt_info)
            first_row = wire_codec.FrameRow(
                handle=orig.handle,
                seq=orig.seq,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=first_extra,
            )
            orig.extra.ClearField("prompt_info")
            orig.row_flags &= ~wire_codec.ROW_FLAG_FIRST_ROW
            if orig.extra.ByteSize() == 0:
                orig.extra = None
                orig.row_flags &= ~wire_codec.ROW_FLAG_HAS_EXTRA
            return first_row
    return None


def _make_oversized_row_error_row(
    row: wire_codec.FrameRow,
    *,
    actual_bytes: int,
    max_frame_bytes: int,
) -> wire_codec.FrameRow:
    """Replace an unsplittable oversized row with a bounded terminal ERROR row."""
    err_msg = f"frame row exceeds max_frame_bytes ({actual_bytes} > {max_frame_bytes})"
    flags = (
        wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA
    )
    extra = pb.output_pb2.RowExtra(
        error=pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INTERNAL,
            retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
            message=err_msg,
        )
    )
    return wire_codec.FrameRow(
        handle=row.handle,
        seq=row.seq,
        tokens=[],
        finish=pb.common_pb2.FINISH_REASON_ERROR,
        row_flags=flags,
        extra=extra,
    )


def _concat_non_streaming_tensor_chunks(chunks: Sequence[object]) -> object:
    """Concatenate per-step generation tensor chunks along axis 0 for non-streaming FinalInfo."""
    if len(chunks) == 1:
        return chunks[0]
    first_dt: int | None = None
    trailing: list[int] | None = None
    total_rows = 0
    raw_parts: list[bytes] = []
    for chunk in chunks:
        if isinstance(chunk, dict) and "raw_bytes" in chunk:
            dt = int(chunk["dtype"])
            shape = [int(d) for d in chunk["shape"]]
            raw = bytes(chunk["raw_bytes"])
        else:
            dt, shape, raw = wire_codec.tensor_to_raw_bytes(chunk)
        if len(shape) == 1:
            rows = 1
            trail = list(shape)
        elif len(shape) >= 2:
            rows = shape[0]
            trail = list(shape[1:])
        else:
            return chunks[-1]
        if first_dt is None:
            first_dt = dt
            trailing = trail
        elif dt != first_dt or trail != trailing:
            return chunks[-1]
        total_rows += rows
        raw_parts.append(raw)
    assert first_dt is not None and trailing is not None
    return {
        "dtype": first_dt,
        "shape": [total_rows, *trailing],
        "raw_bytes": b"".join(raw_parts),
    }


def _tensor_axis0_len(tensor: object) -> int | None:
    """Return axis-0 token count of a 2D+ tensor/raw-tensor-dict, or 1 for 1D, else None."""
    if isinstance(tensor, dict) and "shape" in tensor:
        shape = tensor["shape"]
        if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
            if len(shape) == 1:
                return 1
            if len(shape) >= 2:
                return int(shape[0])
        return None
    shape_attr = getattr(tensor, "shape", None)
    if shape_attr is not None:
        dims = [int(d) for d in shape_attr]
        if len(dims) == 1:
            return 1
        if len(dims) >= 2:
            return dims[0]
    return None


def _negotiate_deliveries(
    client_want: ProtoMessage | None, cap_tensor: ProtoMessage | None
) -> tuple[int, ...]:
    host_allowed = (
        list(cap_tensor.deliveries)
        if cap_tensor is not None and cap_tensor.deliveries
        else [
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        ]
    )
    host_set = set(host_allowed)
    if client_want is not None and client_want.tensor_delivery:
        client_pref = list(client_want.tensor_delivery)
    else:
        # Per session.proto: empty SessionPreferences.tensor_delivery means [INLINE, BLOB_FETCH]
        # (never enables SHM or CUDA_IPC unless explicitly requested by the client).
        client_pref = [
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        ]
    negotiated = [d for d in client_pref if d in host_set]
    if not negotiated:
        negotiated = [pb.common_pb2.TENSOR_DELIVERY_INLINE]
    return tuple(negotiated)


def _submit_retry_scope_for_phase(phase: int) -> int:
    if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
        return pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID
    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        return pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
    return pb.common_pb2.RETRY_SCOPE_SAME_REQUEST


class _MediaDecodeClientError(ValueError):
    """Raised when media decoding fails due to a client-supplied invalid/blocked URL or payload."""


class _HandleTrackerOverflowError(OverflowError):
    """Raised when non-monotonic handle fragmentation exceeds the bounded interval cap."""


def _matches_optional_error(
    exc: BaseException,
    module_name: str,
    class_name: str,
) -> bool:
    """Return True when ``exc`` matches an optionally imported exception class or name."""
    try:
        mod = importlib.import_module(module_name, package=__package__)
        err_cls = getattr(mod, class_name, None)
        if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
            if isinstance(exc, err_cls):
                return True
    except (ImportError, ModuleNotFoundError):
        pass
    return type(exc).__name__ == class_name


def _is_engine_dead_error(exc: BaseException) -> bool:
    """Return True when ``exc`` is TRT-LLM's ``EngineDeadError``."""
    return _matches_optional_error(exc, "tensorrt_llm.executor.utils", "EngineDeadError")


def _is_lora_conflict_error(exc: BaseException) -> bool:
    """Return True when ``exc`` is ``LoraConflictError`` (not a generic ValueError)."""
    return _matches_optional_error(exc, ".control_servicer", "LoraConflictError")


def _abort_engine_handle(engine_handle: object, handle: int) -> None:
    """Best-effort invoke ``engine_handle.abort()`` logging failures."""
    if engine_handle is None:
        return
    abort_fn = getattr(engine_handle, "abort", None)
    if callable(abort_fn):
        try:
            abort_fn()
        except Exception as exc:
            logger.warning("abort failed for handle=%s: %s", handle, exc)


def _make_rejected_request(
    index: int,
    handle: int,
    code: int,
    message: str,
    *,
    retry_scope: int = pb.common_pb2.RETRY_SCOPE_NONE,
    field: str | None = None,
    engine_fatal: bool = False,
) -> ProtoMessage:
    """Construct a ``RejectedRequest`` protobuf with an attached ``ErrorInfo``."""
    err = pb.common_pb2.ErrorInfo(
        code=code,
        retry_scope=retry_scope,
        message=message,
        engine_fatal=engine_fatal,
    )
    if field is not None:
        err.field = field
    return pb.common_pb2.RejectedRequest(index=index, handle=handle, error=err)


def _build_synthesized_terminal_rows(
    handle: int,
    *,
    expected_seqs: int,
    finished_seqs: set[int],
    prompt_tokens: int,
    completion_counts: Mapping[int, int],
    cached_tokens: int,
    decoding_iter: int,
    avg_decoded_tokens_per_iter: float = 0.0,
    finish: int,
    cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
    error_info: ProtoMessage | None = None,
) -> list[wire_codec.FrameRow]:
    """Synthesize per-unfinished-sequence terminal rows without duplicating ``SEQ_FINAL``."""
    remaining_seqs = _unfinished_seq_indices(expected_seqs, finished_seqs)
    if not remaining_seqs:
        return []
    out_rows: list[wire_codec.FrameRow] = []
    for idx_s, s_idx in enumerate(remaining_seqs):
        finished_seqs.add(s_idx)
        is_last = idx_s == len(remaining_seqs) - 1
        r_flags = wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_HAS_EXTRA
        if is_last:
            r_flags |= wire_codec.ROW_FLAG_REQUEST_DONE
        comp_toks = completion_counts.get(s_idx, 0)
        fi_msg = pb.output_pb2.FinalInfo(
            usage=pb.output_pb2.Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_toks,
                cached_tokens=cached_tokens,
            ),
            decoding=pb.output_pb2.DecodingStats(
                decoding_iter=decoding_iter,
                avg_decoded_tokens_per_iter=avg_decoded_tokens_per_iter,
            ),
            cancel_reason=cancel_reason,
        )
        row_extra = pb.output_pb2.RowExtra(final_info=fi_msg)
        if error_info is not None:
            row_extra.error.CopyFrom(error_info)
        out_rows.append(
            wire_codec.FrameRow(
                handle=handle,
                seq=s_idx,
                tokens=[],
                finish=finish,
                row_flags=r_flags,
                extra=row_extra,
            )
        )
    return out_rows


def _is_real_base_llm(llm: object) -> bool:
    """Return True when ``llm`` is (or delegates to) a ``BaseLLM`` without importing ``llmapi``."""
    llm_mod = sys.modules.get("tensorrt_llm.llmapi.llm")
    base_cls = vars(llm_mod).get("BaseLLM") if llm_mod is not None else None
    if isinstance(base_cls, type):
        if isinstance(llm, base_cls):
            return True
        preprocess_fn = getattr(llm, "_preprocess", None)
        bound_self = getattr(preprocess_fn, "__self__", None) if callable(preprocess_fn) else None
        if bound_self is not None and isinstance(bound_self, base_cls):
            return True
    # Fallback for test doubles or BaseLLM-like wrappers when tensorrt_llm.llmapi.llm is not loaded:
    # check class attributes across the MRO rather than dynamic instance attributes (e.g. MagicMock).
    for cls in type(llm).__mro__:
        if "_preprocess" in cls.__dict__ and callable(cls.__dict__["_preprocess"]):
            return True
    return False


def _resolve_preprocessed_inputs_factory(
    llm: object,
    explicit_factory: Callable[..., object] | None = None,
) -> Callable[..., object] | None:
    """Resolve a ``PreprocessedInputs`` constructor without importing ``tensorrt_llm.llmapi``."""
    if explicit_factory is not None:
        return explicit_factory
    candidates: list[type[object]] = list(type(llm).__mro__)
    preprocess_fn = getattr(llm, "_preprocess", None)
    bound_self = getattr(preprocess_fn, "__self__", None) if callable(preprocess_fn) else None
    if bound_self is not None and bound_self is not llm:
        candidates.extend(type(bound_self).__mro__)
    seen_mods: set[str] = set()
    for cls in candidates:
        mod_name = cls.__module__
        if mod_name in seen_mods:
            continue
        seen_mods.add(mod_name)
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        factory = vars(mod).get("PreprocessedInputs")
        if callable(factory):
            return factory
    llm_mod = sys.modules.get("tensorrt_llm.llmapi.llm")
    if llm_mod is not None:
        factory = vars(llm_mod).get("PreprocessedInputs")
        if callable(factory):
            return factory
    return None


def _media_decode_client_exc_types() -> tuple[type[BaseException], ...]:
    """Return decode/format exception classes treated as client-caused invalid media errors."""
    types_list: list[type[BaseException]] = [ValueError, OSError, RuntimeError]
    try:
        from PIL import Image

        decompression_err = getattr(Image, "DecompressionBombError", None)
        if isinstance(decompression_err, type) and issubclass(decompression_err, BaseException):
            types_list.append(decompression_err)
    except (ImportError, ModuleNotFoundError):
        pass
    return tuple(types_list)


def _media_url_client_exc_types() -> tuple[type[BaseException], ...]:
    """Return URL decode + non-retryable HTTP client exception classes."""
    types_list: list[type[BaseException]] = list(_media_decode_client_exc_types())
    try:
        import aiohttp

        for attr in ("ClientResponseError", "InvalidURL", "ClientSSLError", "ClientError"):
            cls = getattr(aiohttp, attr, None)
            if isinstance(cls, type) and issubclass(cls, BaseException) and cls not in types_list:
                types_list.append(cls)
    except (ImportError, ModuleNotFoundError):
        pass
    return tuple(types_list)


def _extract_ctx_usage_counts(
    ctx_u: object,
    *,
    default_prompt_tokens: int,
    default_cached_tokens: int,
) -> tuple[int, int] | None:
    """Extract ``(prompt_tokens, cached_tokens)`` from ``DisaggregatedParams.ctx_usage``.

    Supports:
      - Canonical OpenAI/TRT-LLM nested dict:
        ``{"prompt_tokens": P, ..., "prompt_tokens_details": {"cached_tokens": C}}``
      - Flat fallback dict: ``{"prompt_tokens": P, "cached_tokens": C}``
      - Attribute-based ``UsageInfo`` objects (with ``prompt_tokens`` and
        ``prompt_tokens_details.cached_tokens`` or ``cached_tokens``).
    """
    if ctx_u is None:
        return None
    if isinstance(ctx_u, Mapping):
        raw_prompt = ctx_u.get("prompt_tokens")
        raw_cached: object = None
        details = ctx_u.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            raw_cached = details.get("cached_tokens")
        elif details is not None:
            raw_cached = getattr(details, "cached_tokens", None)
        if raw_cached is None:
            raw_cached = ctx_u.get("cached_tokens")
    else:
        raw_prompt = getattr(ctx_u, "prompt_tokens", None)
        details = getattr(ctx_u, "prompt_tokens_details", None)
        if isinstance(details, Mapping):
            raw_cached = details.get("cached_tokens")
        elif details is not None:
            raw_cached = getattr(details, "cached_tokens", None)
        else:
            raw_cached = None
        if raw_cached is None:
            raw_cached = getattr(ctx_u, "cached_tokens", None)
        if raw_prompt is None and raw_cached is None:
            return None

    prompt_val = (
        int(raw_prompt)
        if raw_prompt is not None and not isinstance(raw_prompt, bool)
        else default_prompt_tokens
    )
    cached_val = (
        int(raw_cached)
        if raw_cached is not None and not isinstance(raw_cached, bool)
        else default_cached_tokens
    )
    return prompt_val, cached_val


def _is_generation_first_effective(mapped: MappedRequest) -> bool:
    """Return True when effective disagg schedule style is GENERATION_FIRST."""
    disagg = mapped.disaggregated_params
    if disagg is not None:
        raw_style = getattr(disagg, "schedule_style", None)
        if raw_style is not None:
            try:
                if int(raw_style) == 1:
                    return True
                if int(raw_style) == 0:
                    return False
            except (TypeError, ValueError):
                pass
    return (
        mapped.parsed_handoff is not None
        and mapped.parsed_handoff.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    )


def _insert_dotted_path(target: dict[str, object], dotted_path: str, value: object) -> None:
    """Insert ``value`` at a dot-separated key path inside nested dicts."""
    parts = dotted_path.split(".")
    cur = target
    for seg in parts[:-1]:
        nxt = cur.get(seg)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[seg] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _hash_bytes_to_int32_list(raw_hash: bytes) -> list[int]:
    """Convert a 32-byte KV reuse digest into 8 signed int32 values matching ``hexdigest_to_int32``."""
    if len(raw_hash) == 32:
        return list(struct.unpack(">8i", raw_hash))
    padded = raw_hash.ljust(32, b"\x00")[:32]
    return list(struct.unpack(">8i", padded))


def _build_preprocessed_multimodal_params(
    mapped: MappedRequest,
    llm: object,
) -> object:
    """Build native ``MultimodalParams`` for ``MULTIMODAL_MODE_PREPROCESSED`` on real ``BaseLLM``."""
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalInput,
        MultimodalItemMetadata,
        MultimodalItemPartition,
        MultimodalParams,
    )
    from tensorrt_llm.inputs.registry import (
        BaseMultimodalInputProcessor,
        maybe_compute_mm_embed_cumsum,
    )

    mm = mapped.multimodal_input
    assert mm is not None

    mm_data: dict[str, object] = {}
    for dotted_path, val in mm.model_inputs.items():
        _insert_dotted_path(mm_data, dotted_path, val)

    if mm.embeddings:
        ordered_embs = [mm.embeddings[idx] for idx in sorted(mm.embeddings)]
        mm_data["multimodal_embedding"] = ordered_embs

    mm_input_obj: MultimodalInput | None = None
    if mm.items:
        hashes: list[list[int]] = []
        positions: list[int] = []
        lengths: list[int] = []
        uuids: list[str | None] = []
        has_any_uuid = False
        has_any_runs = False
        cu_offsets: list[int] = [0]
        run_positions: list[int] = []
        run_lengths: list[int] = []
        for item in mm.items:
            raw_h = item.get("hash", b"")
            raw_bytes = bytes(raw_h) if isinstance(raw_h, (bytes, bytearray, memoryview)) else b""
            hashes.append(_hash_bytes_to_int32_list(raw_bytes))
            raw_pos = item.get("position", 0)
            raw_len = item.get("length", 0)
            pos_val = (
                int(raw_pos)
                if isinstance(raw_pos, (int, float, str, SupportsInt, SupportsIndex))
                and not isinstance(raw_pos, bool)
                else 0
            )
            len_val = (
                int(raw_len)
                if isinstance(raw_len, (int, float, str, SupportsInt, SupportsIndex))
                and not isinstance(raw_len, bool)
                else 0
            )
            positions.append(pos_val)
            lengths.append(len_val)
            u_val = item.get("uuid")
            if isinstance(u_val, str):
                has_any_uuid = True
                uuids.append(u_val)
            else:
                uuids.append(None)
            r_pos = item.get("run_positions")
            r_len = item.get("run_lengths")
            if isinstance(r_pos, list) and isinstance(r_len, list) and r_pos and r_len:
                has_any_runs = True
                run_positions.extend(int(x) for x in r_pos)
                run_lengths.extend(int(x) for x in r_len)
                cu_offsets.append(len(run_positions))
            else:
                run_positions.append(pos_val)
                run_lengths.append(len_val)
                cu_offsets.append(len(run_positions))

        mm_input_obj = MultimodalInput.from_components(
            mm_hashes=hashes,
            mm_positions=positions,
            mm_lengths=lengths,
            mm_uuids=uuids if has_any_uuid else None,
            mm_item_run_cu_offsets=cu_offsets if has_any_runs else None,
            mm_run_positions=run_positions if has_any_runs else None,
            mm_run_lengths=run_lengths if has_any_runs else None,
        )

    if mm.item_metadata is not None:
        md = mm.item_metadata
        raw_refs = md.get("item_refs") or []
        item_refs: list[tuple[str, int]] = []
        if isinstance(raw_refs, list):
            for r in raw_refs:
                if isinstance(r, tuple) and len(r) == 2:
                    item_refs.append((str(r[0]), int(r[1])))
        enc_lens = md.get("encoder_token_lengths")
        out_lens = md.get("output_embedding_lengths")
        raw_parts = md.get("partitions") or []
        partitions: dict[str, dict[str, MultimodalItemPartition]] = {}
        if isinstance(raw_parts, list):
            for p in raw_parts:
                if not isinstance(p, Mapping):
                    continue
                mod_name = str(p.get("modality", ""))
                field_name = str(p.get("field", ""))
                if not mod_name or not field_name:
                    continue
                axis_raw = p.get("item_axis")
                lens_raw = p.get("item_lengths")
                lens_list = [int(x) for x in lens_raw] if isinstance(lens_raw, list) else []
                if axis_raw is None and not lens_list:
                    part = MultimodalItemPartition.shared()
                elif lens_list:
                    part = MultimodalItemPartition.packed(
                        lens_list, axis=0 if axis_raw is None else int(axis_raw)
                    )
                else:
                    part = MultimodalItemPartition.batched(0 if axis_raw is None else int(axis_raw))
                partitions.setdefault(mod_name, {})[field_name] = part
        item_meta_obj = MultimodalItemMetadata(
            item_refs=item_refs,
            encoder_token_lengths=(
                [int(x) for x in enc_lens] if isinstance(enc_lens, list) else None
            ),
            output_embedding_lengths=(
                [int(x) for x in out_lens] if isinstance(out_lens, list) else None
            ),
            input_partitions=partitions,
        )
        item_meta_obj.validate()
        mm_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = item_meta_obj

    input_processor = getattr(llm, "input_processor", None)
    if isinstance(input_processor, BaseMultimodalInputProcessor) and mm_data:
        maybe_compute_mm_embed_cumsum(
            list(mapped.prompt_tokens),
            {"multimodal_data": mm_data},
            input_processor,
        )

    mm_params = MultimodalParams(
        multimodal_input=mm_input_obj,
        multimodal_data=mm_data,
    )
    dp = mapped.disaggregated_params
    if mm_params.has_content():
        mm_params.to_handle("multimodal_data")
        mm_dict = mm_params.multimodal_data
        if dp is not None and isinstance(mm_dict, dict):
            # Mirror BaseLLM._preprocess() mRoPE handle propagation because returning
            # PreprocessedInputs bypasses BaseLLM._preprocess() inside generate_async().
            if "mrope_config" in mm_dict and isinstance(mm_dict["mrope_config"], dict):
                mrope_cfg = mm_dict["mrope_config"]
                mrope_ids = mrope_cfg.get("mrope_position_ids")
                mrope_deltas = mrope_cfg.get("mrope_position_deltas")
                if mrope_ids is not None and mrope_deltas is not None:
                    if hasattr(dp, "mrope_position_ids_handle"):
                        old_ids = getattr(dp, "mrope_position_ids_handle", None)
                        if old_ids is not None and old_ids is not mrope_ids:
                            _release_shared_handle_if_needed(old_ids)
                        setattr(dp, "mrope_position_ids_handle", mrope_ids)
                    if hasattr(dp, "mrope_position_deltas_handle"):
                        old_deltas = getattr(dp, "mrope_position_deltas_handle", None)
                        if old_deltas is not None and old_deltas is not mrope_deltas:
                            _release_shared_handle_if_needed(old_deltas)
                        setattr(dp, "mrope_position_deltas_handle", mrope_deltas)
            else:
                try:
                    dp_mrope = _extract_dp_mrope_config(dp)
                except RuntimeError:
                    mm_params.release_handles()
                    raise
                if dp_mrope is not None:
                    mm_dict["mrope_config"] = dp_mrope
        return mm_params
    if dp is not None:
        dp_mrope = _extract_dp_mrope_config(dp)
        if dp_mrope is not None:
            return MultimodalParams(multimodal_data={"mrope_config": dp_mrope})
    return None


async def _decode_media_items_for_llm(
    mm: object,
    llm: object,
) -> tuple[dict[str, list[object]], dict[str, list[object]], list[dict[str, object]]]:
    """Fetch and decode MEDIA-mode MediaItems into PIL/tensor/audio objects for TRT-LLM."""
    # Validate URL syntax and schemes before importing optional media_io dependencies so
    # malformed or non-http(s) URLs are rejected deterministically in every environment.
    media_items = getattr(mm, "media_items", ()) or ()
    for item in media_items:
        if item.get("source_kind") == "url" and isinstance(item.get("source"), str):
            url_err = _validate_http_media_url(item["source"], field_label="mm.media.url")
            if url_err is not None:
                raise _MediaDecodeClientError(url_err)

    from tensorrt_llm.inputs.media_io import (
        AudioMediaIO,
        ImageMediaIO,
        MediaFetchError,
        VideoMediaIO,
    )
    from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor

    input_processor = getattr(llm, "input_processor", None)
    prefs = (
        (input_processor.get_preferred_media_io_kwargs() or {})
        if isinstance(input_processor, BaseMultimodalInputProcessor)
        else {}
    )
    io_overrides = getattr(mm, "io_options", None) or {}
    media_ios: dict[str, _AsyncMediaLoader] = {}

    def _get_io(mod: str) -> _AsyncMediaLoader:
        if mod not in media_ios:
            cls_map = {"image": ImageMediaIO, "video": VideoMediaIO, "audio": AudioMediaIO}
            io_cls = cls_map.get(mod)
            if io_cls is None:
                raise _MediaDecodeClientError(f"Unsupported modality for decoding: {mod!r}")
            mod_ovr = {
                k.split(".", 1)[1]: v for k, v in io_overrides.items() if k.startswith(f"{mod}.")
            }
            media_ios[mod] = io_cls.create(prefs.get(mod), mod_ovr or None)
        return media_ios[mod]

    decode_client_excs = _media_decode_client_exc_types()
    url_client_excs = _media_url_client_exc_types()

    mm_data: dict[str, list[object]] = {}
    mm_uuids: dict[str, list[object]] = {}
    item_order: list[dict[str, object]] = []
    for item in media_items:
        mod = str(item["modality"])
        src_kind = item.get("source_kind")
        src = item["source"]
        if src_kind in ("data", "blob") and isinstance(src, (bytes, bytearray, memoryview)):
            try:
                decoded = await _get_io(mod).async_load_bytes(bytes(src))
            except decode_client_excs as exc:
                raise _MediaDecodeClientError(f"Invalid {mod} media payload: {exc}") from exc
        elif src_kind == "url" and isinstance(src, str):
            url_err = _validate_http_media_url(src, field_label="mm.media.url")
            if url_err is not None:
                raise _MediaDecodeClientError(url_err)
            try:
                decoded = await _get_io(mod).async_load(src)
            except MediaFetchError as exc:
                raise _MediaDecodeClientError(f"Failed to fetch {mod} media URL") from exc
            except url_client_excs as exc:
                # media_io raises RuntimeError on SSRF / non-public IP / redirect / size-limit
                # violations, OSError/UnidentifiedImageError/DecompressionBombError/LibsndfileError
                # on corrupt payloads, and aiohttp 4xx/InvalidURL/SSLError on client URL errors;
                # map all of them to a generic client error without echoing resolved internal IPs.
                logger.warning("Rejected %s media URL during decode: %s", mod, exc)
                raise _MediaDecodeClientError(f"Rejected or invalid {mod} media URL") from exc
        else:
            decoded = src
        mod_list = mm_data.setdefault(mod, [])
        idx_in_mod = len(mod_list)
        mod_list.append(decoded)
        mm_uuids.setdefault(mod, []).append(item.get("uuid"))
        item_order.append({"modality": mod, "index": idx_in_mod})
    return mm_data, mm_uuids, item_order


def _build_engine_inputs(
    mapped: MappedRequest,
    *,
    decoded_media: tuple[dict[str, list[object]], dict[str, list[object]], list[dict[str, object]]]
    | None = None,
    llm: object | None = None,
    preprocessed_inputs_factory: Callable[..., object] | None = None,
) -> object:
    """Build ``PreprocessedInputs`` (for real ``BaseLLM`` enc-dec/preprocessed MM) or ``TokensPrompt`` dict."""
    mm = mapped.multimodal_input
    is_preprocessed_mm = mm is not None and mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    use_real_base_llm = llm is not None and _is_real_base_llm(llm)

    if use_real_base_llm and (mapped.encoder_input_tokens is not None or is_preprocessed_mm):
        assert llm is not None
        preprocessed_cls = _resolve_preprocessed_inputs_factory(llm, preprocessed_inputs_factory)
        if preprocessed_cls is None:
            raise RuntimeError(
                "PreprocessedInputs factory is required to submit preprocessed multimodal or "
                "encoder-decoder inputs to a BaseLLM instance; pass preprocessed_inputs_factory "
                "to EngineGrpcServer / SessionServiceServicer."
            )

        mm_params = None
        if is_preprocessed_mm:
            mm_params = _build_preprocessed_multimodal_params(mapped, llm)
        elif decoded_media is not None and mapped.encoder_input_tokens is not None:
            # Encoder-decoder with decoded raw media: let BaseLLM.preprocess produce
            # MultimodalParams and attach the explicit encoder_input_token_ids.
            preprocess_fn = getattr(llm, "preprocess", None)
            if callable(preprocess_fn):
                raw_dict = _build_engine_inputs(mapped, decoded_media=decoded_media, llm=None)
                assert isinstance(raw_dict, dict)
                raw_dict.pop("encoder_input_token_ids", None)
                prep = preprocess_fn(
                    raw_dict,
                    sampling_params=mapped.sampling_params,
                    disaggregated_params=mapped.disaggregated_params,
                )
                try:
                    return preprocessed_cls(
                        prompt_token_ids=list(prep.prompt_token_ids),
                        multimodal_params=prep.multimodal_params,
                        encoder_input_token_ids=list(mapped.encoder_input_tokens),
                    )
                except BaseException:
                    _release_preprocessed_mm_handles(prep, mapped)
                    raise
        elif mapped.disaggregated_params is not None:
            # Encoder-decoder without preprocessed MM: preserve GENERATION_ONLY mRoPE handles
            # since returning PreprocessedInputs bypasses BaseLLM._preprocess().
            dp_mrope = _extract_dp_mrope_config(mapped.disaggregated_params)
            if dp_mrope is not None:
                from tensorrt_llm.inputs.multimodal import MultimodalParams

                mm_params = MultimodalParams(multimodal_data={"mrope_config": dp_mrope})
        try:
            return preprocessed_cls(
                prompt_token_ids=list(mapped.prompt_tokens),
                multimodal_params=mm_params,
                encoder_input_token_ids=(
                    list(mapped.encoder_input_tokens)
                    if mapped.encoder_input_tokens is not None
                    else None
                ),
            )
        except BaseException:
            if mm_params is not None:
                _release_preprocessed_mm_handles(mm_params, mapped)
            raise

    d: dict[str, object] = {"prompt_token_ids": list(mapped.prompt_tokens)}
    if mapped.encoder_input_tokens is not None:
        d["encoder_input_token_ids"] = list(mapped.encoder_input_tokens)
    if mm is not None:
        # Expose structured multi_modal_data / mm_processor_kwargs matching TokensPrompt,
        # while also carrying multimodal_input for custom engines.
        mm_data: dict[str, object] = {}
        mm_uuids: dict[str, list[object]] = {}
        if decoded_media is not None:
            dec_data, dec_uuids, item_order = decoded_media
            mm_data.update(dec_data)
            mm_uuids.update(dec_uuids)
            if item_order:
                d["mm_item_order"] = item_order
        elif mm.media_items:
            for item in mm.media_items:
                mod = str(item["modality"])
                mod_list = mm_data.setdefault(mod, [])
                assert isinstance(mod_list, list)
                mod_list.append(item["source"])
                mm_uuids.setdefault(mod, []).append(item.get("uuid"))
        if mm.model_inputs:
            mm_data["model_inputs"] = dict(mm.model_inputs)
        if mm.embeddings:
            mm_data["embeddings"] = dict(mm.embeddings)
        if mm.items:
            mm_data["items"] = list(mm.items)
        if mm.item_metadata is not None:
            mm_data["item_metadata"] = dict(mm.item_metadata)
        if mm_data:
            d["multi_modal_data"] = mm_data
        if any(any(u is not None for u in us) for us in mm_uuids.values()):
            d["multi_modal_uuids"] = mm_uuids
        if mm.processor_options:
            d["mm_processor_kwargs"] = dict(mm.processor_options)
        if decoded_media is None:
            d["multimodal_input"] = mm
    return d


class _SessionState:
    """Per-stream state for one connected SessionService.Stream client."""

    def __init__(
        self,
        servicer: SessionServiceServicer,
        *,
        session_id: int,
        frontend_label: str,
        effective_minor: int,
        capabilities: ProtoMessage,
        limits: ProtoMessage,
        preferred_deliveries: tuple[int, ...],
        want_iteration_stats: bool,
        metadata_headers: dict[str, str] | None = None,
    ) -> None:
        self.servicer = servicer
        self.session_id = session_id
        self.frontend_label = frontend_label
        self.effective_minor = effective_minor
        self.capabilities = capabilities
        self.limits = limits
        self.preferred_deliveries = preferred_deliveries
        self.want_iteration_stats = want_iteration_stats
        self.metadata_headers: dict[str, str] = dict(metadata_headers or {})

        self.batch_seq = 0
        self.emitted_frame_seq = 0
        self.consumed_frame_seq = 0
        self.unacked_frames: deque[tuple[int, int]] = deque()  # (frame_seq, byte_size)
        self.unacked_bytes = 0
        self.outbox: deque[_OutboxItem] = deque()
        self.outbox_bytes = 0
        self._outbox_rows_count = 0
        self._outbox_notice_count = 0
        self.outbox_event = asyncio.Event()

        self.inflight: dict[int, _InflightRequest] = {}
        # Handles terminated by the frame serializer (e.g. unsplittable oversized row);
        # any subsequent queued rows for these handles are dropped so REQUEST_DONE is never duplicated.
        self._aborted_oversized_handles: set[int] = set()
        # Tracks every explicitly set handle ever seen in this session (never reused after
        # REQUEST_DONE or rejection, per request.proto:28-31). Uses sorted disjoint closed
        # intervals [start, end] so monotonic runs (regardless of starting offset or permanent
        # gaps) coalesce into O(gaps) memory rather than leaking per handle.
        self._handle_starts: list[int] = []
        self._handle_ends: list[int] = []
        self._max_handle_intervals = _MAX_DISJOINT_HANDLE_INTERVALS
        self.streaming_segments: dict[tuple[int, int, int, str], StreamingTensorSegment] = {}
        self.closed = False
        self.slow_consumer_tripped = False
        self.slow_consumer_reason = ""
        self._stall_since: float | None = None

    @property
    def _contiguous_used_max(self) -> int:
        """Largest handle ``H`` such that every handle in ``[1, H]`` has been claimed."""
        for start, end in zip(self._handle_starts, self._handle_ends):
            if start <= 1 <= end:
                return end
            if start > 1:
                break
        return 0

    @property
    def _used_handles_above(self) -> set[int]:
        """Compatibility view of claimed handles strictly above ``_contiguous_used_max``."""
        wm = self._contiguous_used_max
        out: set[int] = set()
        for start, end in zip(self._handle_starts, self._handle_ends):
            if end <= wm:
                continue
            lo = max(start, wm + 1)
            # Cap expansion defensively if inspected on a huge disjoint range.
            if end - lo > 4096:
                out.add(lo)
                out.add(end)
            else:
                out.update(range(lo, end + 1))
        return out

    @property
    def handle_interval_count(self) -> int:
        """Number of disjoint claimed handle intervals currently tracked."""
        return len(self._handle_starts)

    def is_handle_used(self, handle: int) -> bool:
        """Return True if ``handle`` has already been claimed in this session."""
        idx = bisect.bisect_right(self._handle_starts, handle) - 1
        return idx >= 0 and handle <= self._handle_ends[idx]

    def claim_handle(self, handle: int) -> bool:
        """Atomically record ``handle`` if unused. Returns False if already claimed.

        Raises ``_HandleTrackerOverflowError`` if adding a new disjoint interval would
        exceed ``self._max_handle_intervals``.
        """
        starts = self._handle_starts
        ends = self._handle_ends
        idx = bisect.bisect_right(starts, handle)

        # Already covered by previous interval [starts[idx-1], ends[idx-1]].
        if idx > 0 and handle <= ends[idx - 1]:
            return False

        merge_prev = idx > 0 and ends[idx - 1] + 1 == handle
        merge_next = idx < len(starts) and handle + 1 == starts[idx]

        if merge_prev and merge_next:
            ends[idx - 1] = ends[idx]
            del starts[idx]
            del ends[idx]
            return True
        if merge_prev:
            ends[idx - 1] = handle
            return True
        if merge_next:
            starts[idx] = handle
            return True

        if self._max_handle_intervals > 0 and len(starts) >= self._max_handle_intervals:
            raise _HandleTrackerOverflowError(
                f"session handle tracker disjoint interval limit ({self._max_handle_intervals}) exceeded"
            )
        starts.insert(idx, handle)
        ends.insert(idx, handle)
        return True

    @property
    def unconsumed_frames(self) -> int:
        return max(0, self.emitted_frame_seq - self.consumed_frame_seq)

    @property
    def unconsumed_bytes(self) -> int:
        return self.outbox_bytes + self.unacked_bytes

    def is_soft_overloaded(self) -> bool:
        soft = int(self.limits.session_soft_unconsumed_bytes)
        return soft > 0 and self.unconsumed_bytes > soft

    def _update_stall_timer(self, now: float) -> None:
        # Stall timer runs ONLY when emitted_frame_seq > consumed_frame_seq AND
        # (outbox non-empty OR unconsumed_bytes > merge_unconsumed_bytes).
        merge_bytes = int(self.limits.merge_unconsumed_bytes)
        should_tick = self.emitted_frame_seq > self.consumed_frame_seq and (
            bool(self.outbox) or (merge_bytes > 0 and self.unconsumed_bytes > merge_bytes)
        )
        if should_tick:
            if self._stall_since is None:
                self._stall_since = now
        else:
            self._stall_since = None

    def check_hard_backpressure(self, now: float | None = None) -> bool:
        """Check hard byte ceiling and stall timeout; sets slow_consumer_tripped on breach."""
        if self.slow_consumer_tripped:
            return True
        now_t = time.monotonic() if now is None else now
        hard = int(self.limits.session_hard_unconsumed_bytes)
        if hard > 0 and self.unconsumed_bytes > hard:
            self.slow_consumer_tripped = True
            self.slow_consumer_reason = (
                f"slow consumer hard threshold exceeded: "
                f"unconsumed_bytes={self.unconsumed_bytes} > {hard}"
            )
            self.outbox_event.set()
            return True
        self._update_stall_timer(now_t)
        stall_ms = int(self.limits.session_stall_timeout_ms)
        if stall_ms > 0 and self._stall_since is not None:
            elapsed_ms = (now_t - self._stall_since) * 1000.0
            if elapsed_ms >= stall_ms:
                self.slow_consumer_tripped = True
                self.slow_consumer_reason = (
                    f"slow consumer stall timeout exceeded: {elapsed_ms:.1f}ms >= {stall_ms}ms "
                    f"(emitted={self.emitted_frame_seq}, consumed={self.consumed_frame_seq})"
                )
                self.outbox_event.set()
                return True
        return False

    def advance_progress(self, consumed_seq: int) -> None:
        if consumed_seq <= self.consumed_frame_seq:
            return
        self.consumed_frame_seq = min(consumed_seq, self.emitted_frame_seq)
        while self.unacked_frames and self.unacked_frames[0][0] <= self.consumed_frame_seq:
            _, sz = self.unacked_frames.popleft()
            self.unacked_bytes = max(0, self.unacked_bytes - sz)
        # Progress moved -> reset stall timer baseline.
        self._stall_since = None
        self._update_stall_timer(time.monotonic())

    def _popleft_outbox(self) -> _OutboxItem:
        item = self.outbox.popleft()
        self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
        if item.kind == "rows":
            self._outbox_rows_count = max(0, self._outbox_rows_count - 1)
        elif item.kind == "notice":
            self._outbox_notice_count = max(0, self._outbox_notice_count - 1)
        return item

    def enqueue(self, item: _OutboxItem, *, bypass_backpressure: bool = False) -> None:
        if self.closed:
            return
        self.outbox.append(item)
        self.outbox_bytes += item.approx_bytes
        if item.kind == "rows":
            self._outbox_rows_count += 1
        elif item.kind == "notice":
            self._outbox_notice_count += 1
        if not bypass_backpressure:
            self.check_hard_backpressure()
        self.outbox_event.set()

    def enqueue_rows(
        self,
        rows: list[wire_codec.FrameRow],
        iter_no: int,
        *,
        bypass_backpressure: bool = False,
    ) -> None:
        if not rows or self.closed:
            return
        if self._aborted_oversized_handles:
            rows = [r for r in rows if r.handle not in self._aborted_oversized_handles]
            if not rows:
                return
        approx = sum(_estimate_row_bytes(r) for r in rows)
        self.enqueue(
            _OutboxItem(kind="rows", payload=rows, iter_no=iter_no, approx_bytes=approx),
            bypass_backpressure=bypass_backpressure,
        )

    def _drop_queued_rows_for_handle(self, handle: int) -> None:
        """Remove any queued rows belonging to ``handle`` from ``self.outbox`` after a terminal error."""
        if not self.outbox:
            return
        new_outbox: deque[_OutboxItem] = deque()
        new_bytes = 0
        new_rows_count = 0
        new_notice_count = 0
        for item in self.outbox:
            if item.kind == "rows":
                assert isinstance(item.payload, list)
                kept = [r for r in item.payload if r.handle != handle]
                if not kept:
                    continue
                if len(kept) != len(item.payload):
                    item = _OutboxItem(
                        kind="rows",
                        payload=kept,
                        iter_no=item.iter_no,
                        approx_bytes=sum(_estimate_row_bytes(r) for r in kept),
                    )
                new_rows_count += 1
            elif item.kind == "notice":
                new_notice_count += 1
            new_outbox.append(item)
            new_bytes += item.approx_bytes
        self.outbox = new_outbox
        self.outbox_bytes = new_bytes
        self._outbox_rows_count = new_rows_count
        self._outbox_notice_count = new_notice_count

    @staticmethod
    def _wrap_standalone_control_item(item: _OutboxItem) -> ProtoMessage | None:
        """Wrap a non-row control ``_OutboxItem`` into a standalone ``ServerMessage``."""
        if item.kind == "notice":
            return pb.session_pb2.ServerMessage(notice=item.payload)
        if item.kind == "ack":
            return pb.session_pb2.ServerMessage(submit_ack=item.payload)
        if item.kind == "iter_stats":
            return pb.session_pb2.ServerMessage(iteration_stats=item.payload)
        if item.kind == "lora_changed":
            return pb.session_pb2.ServerMessage(lora_set_changed=item.payload)
        return None

    def _enqueue_control_proto(
        self,
        kind: str,
        payload: ProtoMessage,
        *,
        bypass_backpressure: bool = False,
    ) -> None:
        self.enqueue(
            _OutboxItem(kind=kind, payload=payload, approx_bytes=payload.ByteSize()),
            bypass_backpressure=bypass_backpressure,
        )

    def enqueue_ack(self, ack: ProtoMessage) -> None:
        self._enqueue_control_proto("ack", ack)

    def enqueue_notice(
        self,
        notice: ProtoMessage,
        *,
        bypass_backpressure: bool = False,
    ) -> None:
        self._enqueue_control_proto("notice", notice, bypass_backpressure=bypass_backpressure)

    def enqueue_iteration_stats(self, stats: ProtoMessage) -> None:
        self._enqueue_control_proto("iter_stats", stats)

    def enqueue_lora_changed(self, delta: ProtoMessage) -> None:
        self._enqueue_control_proto("lora_changed", delta)

    def should_coalesce(self) -> bool:
        merge_frames = int(self.limits.merge_unconsumed_frames)
        merge_bytes = int(self.limits.merge_unconsumed_bytes)
        if merge_frames > 0 and self.unconsumed_frames > merge_frames:
            return True
        if merge_bytes > 0 and self.unconsumed_bytes >= merge_bytes:
            return True
        return False

    def _pop_next_outbox_payload(
        self, *, aggregate_queued_rows: bool = False
    ) -> ProtoMessage | _FramePayloadParts | None:
        """Pop the next logical server message payload obeying barriers, O1, and coalescing.

        Returns:
          - ``None`` when the outbox is empty.
          - A standalone ``ServerMessage`` protobuf (notice / submit_ack / iteration_stats /
            lora_set_changed) when no rows should be emitted in this message.
          - A ``_FramePayloadParts`` when rows (and optional piggybacked control items) should
            be encoded as a ``Frame``.

        When ``aggregate_queued_rows`` is True, multiple row items already queued ahead of the
        next ``SessionNotice`` barrier (for example from concurrent per-request tasks resolved on
        the same event-loop turn) are merged into a single ``Frame`` up to ``max_rows_per_frame``
        and ``max_frame_bytes`` even when backlog coalescing is not active.
        """
        if not self.outbox:
            return None

        # Barrier at head: emit notice immediately.
        if self.outbox[0].kind == "notice":
            item = self._popleft_outbox()
            return pb.session_pb2.ServerMessage(notice=item.payload)

        # Check if any rows exist ahead of the next notice barrier (O(1) fast path when
        # no rows are queued or no notice barriers are queued).
        if self.outbox[0].kind == "rows":
            has_rows_before_barrier = True
        elif self._outbox_rows_count == 0:
            has_rows_before_barrier = False
        elif self._outbox_notice_count == 0:
            has_rows_before_barrier = True
        else:
            has_rows_before_barrier = False
            for it in self.outbox:
                if it.kind == "notice":
                    break
                if it.kind == "rows":
                    has_rows_before_barrier = True
                    break

        if not has_rows_before_barrier:
            return self._wrap_standalone_control_item(self._popleft_outbox())

        # Assemble a Frame (stopping at SessionNotice barrier, max_rows_per_frame, max_frame_bytes).
        max_rows = max(1, int(self.limits.max_rows_per_frame))
        max_bytes = max(1024, int(self.limits.max_frame_bytes))
        coalesce = self.should_coalesce()
        merge_rows = coalesce or aggregate_queued_rows

        # If leading control item(s) plus the first queued row would exceed max_frame_bytes,
        # emit the leading control item standalone so the combined Frame never exceeds max_bytes.
        if self.outbox[0].kind != "rows":
            first_row_bytes = 0
            for it in self.outbox:
                if it.kind == "notice":
                    break
                if it.kind == "rows" and isinstance(it.payload, list) and it.payload:
                    first_row_bytes = _estimate_row_bytes(it.payload[0])
                    break
            if (
                _FRAME_HEADER_OVERHEAD_BYTES + self.outbox[0].approx_bytes + first_row_bytes
                > max_bytes
            ):
                return self._wrap_standalone_control_item(self._popleft_outbox())

        acks: list[ProtoMessage] = []
        iter_stats: list[ProtoMessage] = []
        lora_deltas: list[ProtoMessage] = []
        rows: list[wire_codec.FrameRow] = []
        iter_first: int | None = None
        iter_last: int = 0
        acc_bytes = _FRAME_HEADER_OVERHEAD_BYTES
        row_items_taken = 0

        while self.outbox:
            head = self.outbox[0]
            if head.kind == "notice":
                break  # Never cross SessionNotice barrier.
            if head.kind == "ack":
                # Do not piggyback an ack *after* rows that already belong to an earlier frame
                # unless it's still before any row of its own batch (which O1 guarantees since
                # enqueue_ack always runs before the batch's tasks start). Still keep piggyback
                # safe: attach acks before rows or while coalescing.
                if rows and not coalesce:
                    break
                if acc_bytes + head.approx_bytes > max_bytes and (
                    rows or acks or iter_stats or lora_deltas
                ):
                    break
                item = self._popleft_outbox()
                assert isinstance(item.payload, ProtoMessage)
                acks.append(item.payload)
                acc_bytes += item.approx_bytes
            elif head.kind == "iter_stats":
                if acc_bytes + head.approx_bytes > max_bytes and (
                    rows or acks or iter_stats or lora_deltas
                ):
                    break
                item = self._popleft_outbox()
                assert isinstance(item.payload, ProtoMessage)
                iter_stats.append(item.payload)
                acc_bytes += item.approx_bytes
            elif head.kind == "lora_changed":
                if acc_bytes + head.approx_bytes > max_bytes and (
                    rows or acks or iter_stats or lora_deltas
                ):
                    break
                item = self._popleft_outbox()
                assert isinstance(item.payload, ProtoMessage)
                lora_deltas.append(item.payload)
                acc_bytes += item.approx_bytes
            elif head.kind == "rows":
                if row_items_taken > 0 and not merge_rows:
                    break
                pending_rows = head.payload
                assert isinstance(pending_rows, list)
                # Fast path: pop the entire batch directly without per-row size estimation
                # when the precomputed batch size fits within remaining frame limits.
                if (
                    len(rows) + len(pending_rows) <= max_rows
                    and acc_bytes + head.approx_bytes <= max_bytes
                ):
                    item = self._popleft_outbox()
                    if not rows:
                        rows = pending_rows if not merge_rows else list(pending_rows)
                    else:
                        rows.extend(pending_rows)
                    acc_bytes += item.approx_bytes
                    if iter_first is None:
                        iter_first = item.iter_no
                    else:
                        iter_first = min(iter_first, item.iter_no)
                    iter_last = max(iter_last, item.iter_no)
                    row_items_taken += 1
                    continue
                # Take as many rows from this item as fit in max_rows & max_bytes.
                taken_idx = 0
                split_tail: wire_codec.FrameRow | None = None
                for r in pending_rows:
                    rb = _estimate_row_bytes(r)
                    if (rows or acks or iter_stats or lora_deltas) and (
                        len(rows) + 1 > max_rows or acc_bytes + rb > max_bytes
                    ):
                        break
                    if not rows and not acks and not iter_stats and not lora_deltas:
                        if acc_bytes + rb > max_bytes:
                            split = _split_oversized_row_once(r, max_bytes=max_bytes)
                            if split is not None:
                                head_r, tail_r = split
                                rows.append(head_r)
                                acc_bytes += _estimate_row_bytes(head_r)
                                split_tail = tail_r
                                taken_idx += 1
                                break
                    rows.append(r)
                    acc_bytes += rb
                    taken_idx += 1
                if taken_idx == 0:
                    break
                if iter_first is None:
                    iter_first = head.iter_no
                else:
                    iter_first = min(iter_first, head.iter_no)
                iter_last = max(iter_last, head.iter_no)
                row_items_taken += 1
                if taken_idx == len(pending_rows) and split_tail is None:
                    self._popleft_outbox()
                else:
                    # Split oversized row or row batch across frames.
                    remaining = (
                        [split_tail, *pending_rows[taken_idx:]]
                        if split_tail is not None
                        else pending_rows[taken_idx:]
                    )
                    rem_bytes = sum(_estimate_row_bytes(r) for r in remaining)
                    consumed_b = max(0, head.approx_bytes - rem_bytes)
                    head.payload = remaining
                    head.approx_bytes = rem_bytes
                    self.outbox_bytes = max(0, self.outbox_bytes - consumed_b)
                    break

        if not rows:
            # Leading control items filled the frame budget before any row fit.
            if len(acks) == 1 and not iter_stats and not lora_deltas:
                return pb.session_pb2.ServerMessage(submit_ack=acks[0])
            if len(iter_stats) == 1 and not acks and not lora_deltas:
                return pb.session_pb2.ServerMessage(iteration_stats=iter_stats[0])
            if len(lora_deltas) == 1 and not acks and not iter_stats:
                return pb.session_pb2.ServerMessage(lora_set_changed=lora_deltas[0])

        return _FramePayloadParts(
            rows=rows,
            iter_first=iter_first or 0,
            iter_last=iter_last or (iter_first or 0),
            acks=acks,
            iter_stats=iter_stats,
            lora_deltas=lora_deltas,
        )

    def _prepend_outbox_item(self, item: _OutboxItem) -> None:
        self.outbox.appendleft(item)
        self.outbox_bytes += item.approx_bytes
        if item.kind == "rows":
            self._outbox_rows_count += 1
        elif item.kind == "notice":
            self._outbox_notice_count += 1

    def _requeue_frame_payload_remainder(
        self,
        *,
        rows: list[wire_codec.FrameRow],
        iter_last: int,
        acks: Sequence[ProtoMessage] = (),
        iter_stats: Sequence[ProtoMessage] = (),
        lora_deltas: Sequence[ProtoMessage] = (),
    ) -> None:
        if rows:
            self._prepend_outbox_item(
                _OutboxItem(
                    kind="rows",
                    payload=rows,
                    iter_no=iter_last,
                    approx_bytes=sum(_estimate_row_bytes(r) for r in rows),
                )
            )
        for delta in reversed(lora_deltas):
            self._prepend_outbox_item(
                _OutboxItem(kind="lora_changed", payload=delta, approx_bytes=delta.ByteSize())
            )
        for st in reversed(iter_stats):
            self._prepend_outbox_item(
                _OutboxItem(kind="iter_stats", payload=st, approx_bytes=st.ByteSize())
            )
        for ack in reversed(acks):
            self._prepend_outbox_item(
                _OutboxItem(kind="ack", payload=ack, approx_bytes=ack.ByteSize())
            )

    def _shrink_oversized_frame_payload(
        self,
        payload: _FramePayloadParts,
        *,
        actual_bytes: int,
        max_bytes: int,
    ) -> _FramePayloadParts | ProtoMessage:
        """Reduce an encoded frame exceeding ``max_bytes`` while preserving wire order.

        Returns either a smaller ``_FramePayloadParts`` to re-encode (re-queuing the
        remainder at the front of ``self.outbox``) or a standalone control ``ServerMessage``
        when leading control items must be emitted ahead of rows.
        """
        # 1. Shed piggybacked control items first if rows are present.
        if payload.rows and (payload.acks or payload.iter_stats or payload.lora_deltas):
            self._requeue_frame_payload_remainder(
                rows=payload.rows,
                iter_last=payload.iter_last,
                acks=payload.acks[1:] if payload.acks else (),
                iter_stats=payload.iter_stats if payload.acks else payload.iter_stats[1:],
                lora_deltas=(
                    payload.lora_deltas
                    if (payload.acks or payload.iter_stats)
                    else payload.lora_deltas[1:]
                ),
            )
            if payload.acks:
                return pb.session_pb2.ServerMessage(submit_ack=payload.acks[0])
            if payload.iter_stats:
                return pb.session_pb2.ServerMessage(iteration_stats=payload.iter_stats[0])
            return pb.session_pb2.ServerMessage(lora_set_changed=payload.lora_deltas[0])

        # 2. If multiple rows were packed and estimate underestimated wire size, split batch in half.
        if len(payload.rows) > 1:
            half = max(1, len(payload.rows) // 2)
            self._requeue_frame_payload_remainder(
                rows=payload.rows[half:],
                iter_last=payload.iter_last,
            )
            return _FramePayloadParts(
                rows=payload.rows[:half],
                iter_first=payload.iter_first,
                iter_last=payload.iter_last,
                acks=[],
                iter_stats=[],
                lora_deltas=[],
            )

        # 3. Single row exceeds max_bytes: first try splitting PromptInfo off into a dedicated
        #    FIRST_ROW (preserves streaming tensors/logprobs on the data row), then try token
        #    splitting, else terminate the request cleanly with a bounded ERROR + REQUEST_DONE row.
        if len(payload.rows) == 1:
            single = payload.rows[0]
            prompt_split = _split_prompt_info_from_row(single)
            if prompt_split is not None:
                head_r, tail_r = prompt_split
                self._requeue_frame_payload_remainder(rows=[tail_r], iter_last=payload.iter_last)
                return _FramePayloadParts(
                    rows=[head_r],
                    iter_first=payload.iter_first,
                    iter_last=payload.iter_last,
                    acks=[],
                    iter_stats=[],
                    lora_deltas=[],
                )
            split = _split_oversized_row_once(single, max_bytes=max_bytes, force_split=True)
            if split is not None:
                head_r, tail_r = split
                self._requeue_frame_payload_remainder(rows=[tail_r], iter_last=payload.iter_last)
                return _FramePayloadParts(
                    rows=[head_r],
                    iter_first=payload.iter_first,
                    iter_last=payload.iter_last,
                    acks=[],
                    iter_stats=[],
                    lora_deltas=[],
                )
            # Last resort: emit terminal ERROR + REQUEST_DONE and cancel/drop any subsequent
            # rows for this handle so REQUEST_DONE is emitted at most once.
            self._aborted_oversized_handles.add(single.handle)
            self._drop_queued_rows_for_handle(single.handle)
            req_state = self.inflight.get(single.handle)
            if req_state is not None:
                req_state.terminal_emitted = True
                _abort_engine_handle(req_state.engine_handle, req_state.handle)
                if req_state.task is not None and not req_state.task.done() and req_state.started:
                    req_state.task.cancel()
            err_row = _make_oversized_row_error_row(
                single,
                actual_bytes=actual_bytes,
                max_frame_bytes=max_bytes,
            )
            return _FramePayloadParts(
                rows=[err_row],
                iter_first=payload.iter_first,
                iter_last=payload.iter_last,
                acks=[],
                iter_stats=[],
                lora_deltas=[],
            )

        return payload

    def pop_next_server_message(
        self, *, aggregate_queued_rows: bool = False
    ) -> ProtoMessage | None:
        """Build the next ServerMessage from the outbox obeying barriers, O1, and coalescing.

        Rules enforced:
          1. SessionNotice is a strict barrier: nothing before it merges with anything after it.
          2. SubmitAck piggybacks onto Frame.acks[] when rows follow before any barrier; if no
             rows are waiting before the next barrier/end, emits standalone ServerMessage.submit_ack.
          3. When backlog triggers coalescing (or ``aggregate_queued_rows`` is True), rows across
             queued row batches are merged up to ``max_rows_per_frame`` and ``max_frame_bytes``
             without crossing any SessionNotice.
          4. IterationStats and LoraSetChanged piggyback onto Frame when rows are emitted, else
             emit standalone ServerMessage.
        """
        payload = self._pop_next_outbox_payload(aggregate_queued_rows=aggregate_queued_rows)
        if payload is None:
            return None
        if not isinstance(payload, _FramePayloadParts):
            return payload

        max_bytes = max(1024, int(self.limits.max_frame_bytes))
        next_seq = self.emitted_frame_seq + 1
        emit_ns = time.monotonic_ns()
        frame = wire_codec.encode_frame(
            payload.rows,
            frame_seq=next_seq,
            iter_first=payload.iter_first,
            iter_last=payload.iter_last,
            emit_time_ns=emit_ns,
            acks=payload.acks,
            iteration_stats=payload.iter_stats,
            lora_set_changed=payload.lora_deltas,
        )
        wire_bytes = frame.ByteSize()
        for _ in range(32):
            if wire_bytes <= max_bytes:
                break
            shrunk = self._shrink_oversized_frame_payload(
                payload, actual_bytes=wire_bytes, max_bytes=max_bytes
            )
            if not isinstance(shrunk, _FramePayloadParts):
                return shrunk
            if shrunk is payload:
                break
            payload = shrunk
            frame = wire_codec.encode_frame(
                payload.rows,
                frame_seq=next_seq,
                iter_first=payload.iter_first,
                iter_last=payload.iter_last,
                emit_time_ns=emit_ns,
                acks=payload.acks,
                iteration_stats=payload.iter_stats,
                lora_set_changed=payload.lora_deltas,
            )
            wire_bytes = frame.ByteSize()

        self.emitted_frame_seq = next_seq
        self.unacked_frames.append((self.emitted_frame_seq, wire_bytes))
        self.unacked_bytes += wire_bytes
        if not getattr(self.servicer, "is_engine_dead", False):
            self.check_hard_backpressure()
        return pb.session_pb2.ServerMessage(frame=frame)

    def pop_next_server_message_bytes(
        self, *, aggregate_queued_rows: bool = False
    ) -> tuple[bytes, bool, bool, bool] | None:
        """Build the next serialized ``ServerMessage`` wire bytes without protobuf round-trip.

        Returns ``(raw_bytes, is_frame, is_notice, is_dead)`` or ``None`` when outbox is empty.
        For frames, encodes directly to ``ServerMessage{frame=...}`` wire bytes via
        ``wire_codec.encode_frame_bytes(..., server_message=True)``, skipping ``Frame.FromString``
        and re-serialization.
        """
        payload = self._pop_next_outbox_payload(aggregate_queued_rows=aggregate_queued_rows)
        if payload is None:
            return None
        if not isinstance(payload, _FramePayloadParts):
            which = payload.WhichOneof("payload")
            is_notice = which == "notice"
            is_dead = is_notice and (
                int(payload.notice.kind) == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
            )
            return payload.SerializeToString(), False, is_notice, is_dead

        max_bytes = max(1024, int(self.limits.max_frame_bytes))
        next_seq = self.emitted_frame_seq + 1
        emit_ns = time.monotonic_ns()
        raw = wire_codec.encode_frame_bytes(
            payload.rows,
            frame_seq=next_seq,
            iter_first=payload.iter_first,
            iter_last=payload.iter_last,
            emit_time_ns=emit_ns,
            acks=payload.acks,
            iteration_stats=payload.iter_stats,
            lora_set_changed=payload.lora_deltas,
            server_message=True,
        )
        wire_bytes = len(raw)
        for _ in range(32):
            if wire_bytes <= max_bytes:
                break
            shrunk = self._shrink_oversized_frame_payload(
                payload, actual_bytes=wire_bytes, max_bytes=max_bytes
            )
            if not isinstance(shrunk, _FramePayloadParts):
                which = shrunk.WhichOneof("payload")
                is_notice = which == "notice"
                is_dead = is_notice and (
                    int(shrunk.notice.kind) == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                )
                return shrunk.SerializeToString(), False, is_notice, is_dead
            if shrunk is payload:
                break
            payload = shrunk
            raw = wire_codec.encode_frame_bytes(
                payload.rows,
                frame_seq=next_seq,
                iter_first=payload.iter_first,
                iter_last=payload.iter_last,
                emit_time_ns=emit_ns,
                acks=payload.acks,
                iteration_stats=payload.iter_stats,
                lora_set_changed=payload.lora_deltas,
                server_message=True,
            )
            wire_bytes = len(raw)

        self.emitted_frame_seq = next_seq
        self.unacked_frames.append((self.emitted_frame_seq, wire_bytes))
        self.unacked_bytes += wire_bytes
        if not getattr(self.servicer, "is_engine_dead", False):
            self.check_hard_backpressure()
        return raw, True, False, False


class SessionServiceServicer(grpc_stubs.SessionServiceServicer):
    """Implements ``trtllm.engine.v1.SessionService.Stream``."""

    def __init__(
        self,
        llm: object,
        *,
        capabilities: ProtoMessage,
        blob_store: BlobStore,
        lora_registry: object | None = None,
        limits_overrides: Mapping[str, int] | None = None,
        logits_processor_registry: Mapping[str, Callable[..., object]] | None = None,
        on_engine_dead: Callable[[str], None] | None = None,
        on_counters_changed: Callable[[], None] | None = None,
        allowed_kv_offload_dir: str | None = None,
        allowed_lora_dir: str | None = None,
        preprocessed_inputs_factory: Callable[..., object] | None = None,
        runtime_adapter: EngineRuntimeAdapter | None = None,
    ) -> None:
        self._llm = llm
        self._capabilities = capabilities
        self._blob_store = blob_store
        self._lora_registry = lora_registry
        self._limits_overrides = dict(limits_overrides or {})
        self._logits_processor_registry = dict(logits_processor_registry or {})
        self._on_engine_dead = on_engine_dead
        self._on_counters_changed = on_counters_changed
        self._allowed_kv_offload_dir = _normalize_optional_dir(allowed_kv_offload_dir)
        self._allowed_lora_dir = _normalize_optional_dir(allowed_lora_dir)
        self._preprocessed_inputs_factory = preprocessed_inputs_factory
        self._runtime_adapter: EngineRuntimeAdapter = (
            runtime_adapter if runtime_adapter is not None else resolve_runtime_adapter(llm)
        )

        self._next_engine_req_id = 1
        self._iter_counter = 0

        self._sessions: dict[int, _SessionState] = {}
        self._iter_stats_session_id: int | None = None
        self._active_disagg_ids: dict[int, _InflightRequest] = {}
        self._released_handoff_keys: dict[tuple[str, int], None] = {}
        self._inflight_release_handoff_keys: set[tuple[str, int]] = set()
        self.disagg_counters = DisaggCounters()
        self.dropped_rows = 0

        self._draining = False
        self._engine_dead = False
        self._engine_dead_reason = ""
        self._loop: asyncio.AbstractEventLoop | None = None

    def _alloc_session_id(self) -> int:
        """Allocate an unpredictable non-zero 63-bit session ID."""
        while True:
            sid = secrets.randbits(63) | 1
            if sid not in self._sessions:
                return sid

    @property
    def capabilities(self) -> ProtoMessage:
        return self._capabilities

    def current_capabilities(self, *, effective_minor: int | None = None) -> ProtoMessage:
        """Return a cloned Capabilities snapshot with live LoRAs and rendezvous overlaid.

        Shared source of truth for ``SessionAccepted.capabilities``, ``CAPABILITIES_CHANGED``
        notices, and ``ControlService.GetInfo`` (``capabilities.proto:337-339``, ``control.proto:48``).
        """
        caps = pb.capabilities_pb2.Capabilities()
        caps.CopyFrom(self._capabilities)
        if self._lora_registry is not None and caps.HasField("lora"):
            list_adapters = getattr(self._lora_registry, "list_adapters", None)
            if callable(list_adapters):
                del caps.lora.loaded[:]
                caps.lora.loaded.extend(list_adapters())
        # Refresh CAP-15 rendezvous dynamically if transceiver became ready after startup.
        if (
            caps.HasField("disagg")
            and bool(caps.disagg.transfer_backend)
            and not caps.disagg.rendezvous
        ):
            try:
                executor = getattr(self._llm, "_executor", None)
                getter = getattr(executor, "get_disaggregated_params", None)
                dparams = getter() if callable(getter) else {}
                if inspect.iscoroutine(dparams):
                    dparams.close()
                    dparams = {}
                tickets = _build_rendezvous_tickets(
                    dparams,
                    caps.disagg.instance_id,
                    caps.disagg.transfer_backend,
                )
                if tickets:
                    caps.disagg.rendezvous.extend(tickets)
                    del self._capabilities.disagg.rendezvous[:]
                    self._capabilities.disagg.rendezvous.extend(tickets)
            except Exception as exc:
                logger.debug(
                    "Failed to lazily populate disagg rendezvous tickets: %s",
                    exc,
                    exc_info=True,
                )
        if effective_minor is not None:
            return filter_capabilities_for_minor(caps, effective_minor)
        return caps

    @property
    def blob_store(self) -> BlobStore:
        return self._blob_store

    @property
    def is_draining(self) -> bool:
        return self._draining

    @property
    def is_engine_dead(self) -> bool:
        return self._engine_dead

    def notify_counters_changed(self) -> None:
        """Notify listeners (e.g. native C++ GetLoad cache) when disagg counters change."""
        cb = self._on_counters_changed
        if cb is not None:
            try:
                cb()
            except Exception as exc:
                logger.debug("on_counters_changed callback failed: %s", exc)

    def total_inflight_handles(self) -> int:
        return sum(len(s.inflight) for s in self._sessions.values())

    def active_session_ids(self) -> list[int]:
        return list(self._sessions.keys())

    def has_active_session(self, session_id: int) -> bool:
        """Return True if ``session_id`` refers to a currently open generation session."""
        sess = self._sessions.get(session_id)
        return sess is not None and not sess.closed

    @property
    def runtime_adapter(self) -> EngineRuntimeAdapter:
        """Return the explicit engine submission adapter bound to this servicer."""
        return self._runtime_adapter

    def _release_disagg_claim(self, req_state: _InflightRequest) -> None:
        """Release ``req_state.disagg_request_id`` only if ``req_state`` still owns the claim."""
        did = req_state.disagg_request_id
        if did is not None and self._active_disagg_ids.get(did) is req_state:
            del self._active_disagg_ids[did]

    def _alloc_engine_req_id(self) -> int:
        rid = self._next_engine_req_id
        self._next_engine_req_id += 1
        return rid

    def _next_iter(self) -> int:
        self._iter_counter += 1
        return self._iter_counter

    def broadcast_lora_set_changed(self, delta: ProtoMessage) -> None:
        """Broadcast a non-barrier LoraSetChanged delta to every active session."""
        for sess in list(self._sessions.values()):
            sess.enqueue_lora_changed(delta)

    def has_iter_stats_subscriber(self) -> bool:
        """Return True if an active, open session currently subscribes to IterationStats."""
        sid = self._iter_stats_session_id
        if sid is None:
            return False
        sess = self._sessions.get(sid)
        if sess is None or sess.closed:
            self._iter_stats_session_id = None
            return False
        return True

    def push_iteration_stats(self, stats: ProtoMessage) -> bool:
        """Push one IterationStats to the single subscribed session (SES-08)."""
        sid = self._iter_stats_session_id
        if sid is None:
            return False
        sess = self._sessions.get(sid)
        if sess is None or sess.closed:
            self._iter_stats_session_id = None
            return False
        sess.enqueue_iteration_stats(stats)
        return True

    def update_capabilities(self, new_capabilities: ProtoMessage, message: str = "") -> None:
        """Update snapshot and broadcast barrier SessionNotice(CAPABILITIES_CHANGED)."""
        self._capabilities = new_capabilities
        for sess in list(self._sessions.values()):
            filtered = self.current_capabilities(effective_minor=sess.effective_minor)
            sess.capabilities = filtered
            notice = pb.session_pb2.SessionNotice(
                kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                capabilities=filtered,
                message=message,
            )
            sess.enqueue_notice(notice)

    def begin_draining(self, message: str = "server draining") -> None:
        """Transition into DRAINING: reject new submissions and emit barrier SessionNotice."""
        if self._draining:
            return
        self._draining = True
        notice = pb.session_pb2.SessionNotice(
            kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING,
            message=message,
        )
        for sess in list(self._sessions.values()):
            sess.enqueue_notice(notice)

    def _apply_mark_engine_dead_on_loop(self, reason: str) -> None:
        """Execute ENGINE_DEAD session fanout on the owning asyncio event loop."""
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        for sess in list(self._sessions.values()):
            rows: list[wire_codec.FrameRow] = []
            for req_state in list(sess.inflight.values()):
                if req_state.terminal_emitted:
                    continue
                req_state.terminal_emitted = True
                if (
                    req_state.task is not None
                    and not req_state.task.done()
                    and req_state.task is not current_task
                    and req_state.started
                ):
                    req_state.task.cancel()
                err = pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                    retry_scope=_submit_retry_scope_for_phase(req_state.mapped.phase),
                    message=reason,
                    engine_fatal=True,
                )
                req_mapped = req_state.mapped
                is_beam_req = req_mapped.use_beam_search or req_mapped.beam_width > 1
                exp_seqs = req_mapped.num_return_beams if is_beam_req else req_mapped.num_sequences
                prompt_toks = req_state.last_prompt_len or len(req_mapped.prompt_tokens)
                rows.extend(
                    _build_synthesized_terminal_rows(
                        req_state.handle,
                        expected_seqs=exp_seqs,
                        finished_seqs=req_state.finished_seqs,
                        prompt_tokens=prompt_toks,
                        completion_counts=req_state.last_completion_counts,
                        cached_tokens=req_state.last_cached_tokens,
                        decoding_iter=req_state.last_decoding_iter,
                        avg_decoded_tokens_per_iter=req_state.last_avg_decoded_tokens_per_iter,
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        error_info=err,
                    )
                )
            if rows:
                sess.enqueue_rows(rows, self._next_iter(), bypass_backpressure=True)
            sess.enqueue_notice(
                pb.session_pb2.SessionNotice(
                    kind=pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
                    message=reason,
                ),
                bypass_backpressure=True,
            )

    def mark_engine_dead(self, reason: str = "engine fatal error") -> None:
        """Synthesize ERROR(ENGINE_DEAD) terminal rows for all in-flight requests then emit notice.

        Safe to invoke either on the serving asyncio event loop or from a background watchdog thread.
        """
        if self._engine_dead:
            return
        self._engine_dead = True
        self._engine_dead_reason = reason
        if self._on_engine_dead is not None:
            try:
                self._on_engine_dead(reason)
            except Exception as exc:
                logger.warning(
                    "on_engine_dead callback failed (reason=%s): %s",
                    reason,
                    exc,
                    exc_info=True,
                )

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        saved_loop = self._loop
        if saved_loop is not None and not saved_loop.is_closed() and running_loop is not saved_loop:
            try:
                saved_loop.call_soon_threadsafe(self._apply_mark_engine_dead_on_loop, reason)
                return
            except RuntimeError:
                pass
        self._apply_mark_engine_dead_on_loop(reason)

    def _cancel_request_state(self, req_state: _InflightRequest, reason: int) -> None:
        if req_state.terminal_emitted:
            return
        if req_state.cancelled_reason == pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
            req_state.cancelled_reason = reason
        _abort_engine_handle(req_state.engine_handle, req_state.handle)
        # Only cancel the asyncio Task once _run_request has entered its try/finally block;
        # cancelling a brand-new Task before its first step skips the coroutine body completely,
        # dropping terminal rows and leaking inflight/disagg/mRoPE state. When started is False,
        # cancelled_reason is already set and _run_request handles cancellation on its first step.
        if req_state.task is not None and not req_state.task.done() and req_state.started:
            req_state.task.cancel()

    async def _submit_to_engine_async(self, mapped: MappedRequest) -> object:
        """Decode raw media items when running against a real multimodal TRT-LLM engine, then submit."""
        decoded_media = None
        mm = mapped.multimodal_input
        if (
            mm is not None
            and mm.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA
            and mm.media_items
            and getattr(self._llm, "input_processor", None) is not None
        ):
            from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor

            if isinstance(
                getattr(self._llm, "input_processor", None), BaseMultimodalInputProcessor
            ):
                decoded_media = await _decode_media_items_for_llm(mm, self._llm)
        return self._submit_to_engine(mapped, decoded_media=decoded_media)

    def _submit_to_engine(
        self,
        mapped: MappedRequest,
        *,
        decoded_media: tuple[
            dict[str, list[object]], dict[str, list[object]], list[dict[str, object]]
        ]
        | None = None,
    ) -> object:
        """Invoke the configured runtime adapter with explicit generate_async arguments."""
        inputs = _build_engine_inputs(
            mapped,
            decoded_media=decoded_media,
            llm=self._llm,
            preprocessed_inputs_factory=self._preprocessed_inputs_factory,
        )
        try:
            arrival_time = (
                float(mapped.arrival_time_ns) / 1_000_000_000.0
                if mapped.arrival_time_ns is not None
                else None
            )
            return self._runtime_adapter.submit(
                inputs,
                sampling_params=mapped.sampling_params,
                streaming=mapped.streaming,
                lora_request=mapped.lora_request,
                kv_cache_retention_config=mapped.kv_cache_retention_config,
                disaggregated_params=mapped.disaggregated_params,
                trace_headers=mapped.trace_headers,
                scheduling_params=mapped.scheduling_params,
                conversation_params=mapped.conversation_params,
                cache_salt=mapped.cache_salt,
                priority=mapped.priority,
                kv_hints=mapped.kv_hints,
                arrival_time=arrival_time,
            )
        except BaseException:
            _release_preprocessed_mm_handles(inputs, mapped)
            raise

    async def _run_request(self, sess: _SessionState, req_state: _InflightRequest) -> None:
        """Drive one accepted request from engine async stream into ``sess`` columnar rows."""
        mapped = req_state.mapped
        handle = req_state.handle
        is_ctx_only = mapped.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
        is_beam = mapped.use_beam_search or mapped.beam_width > 1
        expected_seqs = mapped.num_return_beams if is_beam else mapped.num_sequences

        sent_token_counts: dict[int, int] = {}
        first_row_sent: set[int] = set()
        finished_seqs: set[int] = req_state.finished_seqs
        prompt_info_sent = False
        first_token_ns: int | None = None
        last_token_ns: int | None = None
        first_iter: int | None = None
        last_iter: int = 0
        last_decoding_iter = 0
        last_cached_tokens = 0
        last_prompt_len = len(mapped.prompt_tokens)
        last_completion_counts: dict[int, int] = {}
        engine_finished = False
        context_done_enqueued = False
        seen_ctx_handoff_keys: set[tuple[str, int]] = set()
        omitted_first_lp_seqs: set[int] = set()
        # Non-streaming fallback accumulators when an engine yields incremental step chunks.
        nonstream_gen_logits_chunks: dict[int, list[object]] = {}
        nonstream_add_gen_chunks: dict[tuple[int, str], list[object]] = {}
        nonstream_seen_tokens: dict[int, int] = {}

        def _make_synthesized_terminal_rows(
            *,
            finish: int,
            cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
            error_info: ProtoMessage | None = None,
        ) -> list[wire_codec.FrameRow]:
            """Synthesize per-unfinished-sequence terminal rows without duplicating SEQ_FINAL."""
            return _build_synthesized_terminal_rows(
                handle,
                expected_seqs=expected_seqs,
                finished_seqs=finished_seqs,
                prompt_tokens=last_prompt_len,
                completion_counts=last_completion_counts,
                cached_tokens=last_cached_tokens,
                decoding_iter=last_decoding_iter,
                finish=finish,
                cancel_reason=cancel_reason,
                error_info=error_info,
            )

        def _emit_synthesized_terminal(
            *,
            finish: int,
            iter_no: int | None = None,
            cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
            error_info: ProtoMessage | None = None,
            bypass_backpressure: bool = False,
        ) -> None:
            """Emit synthesized terminal rows once if the session is still open."""
            if req_state.terminal_emitted or sess.closed:
                return
            req_state.terminal_emitted = True
            rows_to_emit = _make_synthesized_terminal_rows(
                finish=finish,
                cancel_reason=cancel_reason,
                error_info=error_info,
            )
            if rows_to_emit:
                sess.enqueue_rows(
                    rows_to_emit,
                    self._next_iter() if iter_no is None else iter_no,
                    bypass_backpressure=bypass_backpressure,
                )

        def _make_prompt_info(
            result: object,
            output: object,
            first_gen_token: int | None,
        ) -> tuple[ProtoMessage, list[ProtoMessage]]:
            """Return (primary PromptInfo, extra continuation PromptLogprobs chunks)."""
            prompt_toks = list(getattr(result, "prompt_token_ids", None) or mapped.prompt_tokens)
            nonlocal last_prompt_len
            last_prompt_len = len(prompt_toks)
            req_state.last_prompt_len = last_prompt_len
            pi = pb.output_pb2.PromptInfo(
                engine_request_id=req_state.engine_request_id,
                prompt_len=len(prompt_toks),
                max_tokens=mapped.effective_max_tokens,
                max_tokens_clamped=mapped.max_tokens_clamped,
            )
            if (
                is_ctx_only or mapped.return_expanded_prompt
            ) and prompt_toks != mapped.prompt_tokens:
                pi.expanded_prompt_tokens.extend(int(t) for t in prompt_toks)

            # PI-06: gen-first prefill_usage on GENERATION_ONLY.
            if (
                mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                and _is_generation_first_effective(mapped)
            ):
                ctx_u = getattr(getattr(output, "disaggregated_params", None), "ctx_usage", None)
                usage_counts = _extract_ctx_usage_counts(
                    ctx_u,
                    default_prompt_tokens=len(prompt_toks),
                    default_cached_tokens=0,
                )
                if usage_counts is not None:
                    pi.prefill_usage.CopyFrom(
                        pb.common_pb2.PrefillUsage(
                            prompt_tokens=usage_counts[0],
                            cached_tokens=usage_counts[1],
                        )
                    )

            # PI-07: prompt-aligned tensors (context_logits, encoder_output, additional_context).
            ctx_logits = getattr(result, "context_logits", None)
            if mapped.want_context_logits and ctx_logits is not None:
                pi.tensors.append(
                    encode_output_tensor(
                        ctx_logits,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS,
                        token_begin=0,
                        token_end=len(prompt_toks),
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                )
            enc_out = getattr(result, "encoder_output", None)
            if mapped.want_encoder_output and enc_out is not None:
                enc_len = len(mapped.encoder_input_tokens or prompt_toks)
                pi.tensors.append(
                    encode_output_tensor(
                        enc_out,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT,
                        token_begin=0,
                        token_end=enc_len,
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                )
            add_ctx = getattr(output, "additional_context_outputs", None) or {}
            for name in mapped.want_additional_context:
                if name in add_ctx and add_ctx[name] is not None:
                    pi.tensors.append(
                        encode_output_tensor(
                            add_ctx[name],
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT,
                            name=name,
                            token_begin=0,
                            token_end=len(prompt_toks),
                            blob_store=self._blob_store,
                            session_id=sess.session_id,
                            handle=handle,
                            preferred_deliveries=sess.preferred_deliveries,
                            max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                        )
                    )

            # Chunked-context prefill counters when present on the first row.
            ctx_chunks_stats = build_context_chunk_stats(result)
            if ctx_chunks_stats is not None:
                pi.ctx_chunks.CopyFrom(ctx_chunks_stats)

            # PI-05: prompt_logprobs (with chunking if > max_frame_bytes).
            cont_chunks: list[ProtoMessage] = []
            if mapped.want_prompt_logprobs is not None:
                raw_plp = getattr(output, "prompt_logprobs", None) or getattr(
                    result, "prompt_logprobs", None
                )
                if raw_plp:
                    plp_start = int(getattr(output, "prompt_logprobs_start", 0) or 0)
                    # Leave explicit headroom for PromptInfo tensors/fields + Frame framing overhead
                    # so chunk 0 fits inside max_frame_bytes alongside context_logits / RowExtra.
                    plp_frame_budget = max(
                        512,
                        int(sess.limits.max_frame_bytes) - pi.ByteSize() - 256,
                    )
                    chunks = build_prompt_logprobs_chunks(
                        prompt_toks,
                        raw_plp,
                        first_gen_token=first_gen_token,
                        want_top_k=mapped.want_prompt_logprobs,
                        want_rank=mapped.want_prompt_logprob_rank,
                        max_frame_bytes=plp_frame_budget,
                        start_offset=plp_start,
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                    )
                    if chunks:
                        pi.prompt_logprobs.CopyFrom(chunks[0])
                        cont_chunks = chunks[1:]
            return pi, cont_chunks

        def _make_final_info(
            result: object,
            output: object,
            seq_idx: int,
            comp_tokens: int,
            cached_toks: int,
            dec_iter: int,
            *,
            cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
            is_context_done: bool = False,
        ) -> tuple[ProtoMessage, list[wire_codec.FrameRow]]:
            avg_tpi = getattr(result, "avg_decoded_tokens_per_iter", None)
            if avg_tpi is None:
                avg_tpi = float(comp_tokens / dec_iter) if dec_iter > 0 else 0.0
            fi = pb.output_pb2.FinalInfo(
                usage=pb.output_pb2.Usage(
                    prompt_tokens=last_prompt_len,
                    completion_tokens=0 if is_context_done else comp_tokens,
                    cached_tokens=cached_toks,
                ),
                decoding=pb.output_pb2.DecodingStats(
                    decoding_iter=dec_iter,
                    avg_decoded_tokens_per_iter=float(avg_tpi),
                ),
                cancel_reason=cancel_reason,
            )
            if is_context_done:
                fi.prefill_usage.CopyFrom(
                    pb.common_pb2.PrefillUsage(
                        prompt_tokens=last_prompt_len,
                        cached_tokens=cached_toks,
                    )
                )
            elif (
                mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                and _is_generation_first_effective(mapped)
            ):
                ctx_u = getattr(getattr(output, "disaggregated_params", None), "ctx_usage", None)
                usage_counts = _extract_ctx_usage_counts(
                    ctx_u,
                    default_prompt_tokens=last_prompt_len,
                    default_cached_tokens=cached_toks,
                )
                if usage_counts is not None:
                    fi.prefill_usage.CopyFrom(
                        pb.common_pb2.PrefillUsage(
                            prompt_tokens=usage_counts[0],
                            cached_tokens=usage_counts[1],
                        )
                    )

            spec_stats = build_spec_stats(result, output)
            if spec_stats is not None:
                fi.spec.CopyFrom(spec_stats)

            if mapped.want_perf:
                fi.timing.CopyFrom(
                    build_request_timing(
                        output,
                        host_accept_ns=req_state.host_accept_ns,
                        first_token_ns=first_token_ns,
                        last_token_ns=last_token_ns,
                        first_iter=first_iter or last_iter,
                        last_iter=last_iter,
                    )
                )
            cont_tb_rows: list[wire_codec.FrameRow] = []
            if mapped.want_time_breakdown:
                tb = build_time_breakdown(result, output, host_accept_ns=req_state.host_accept_ns)
                if tb is not None:
                    if not mapped.want_perf and not fi.HasField("timing"):
                        # Populate timing.host_accept_ns anchor so clients can align relative
                        # StepTiming.*_us offsets even when metrics.perf is false.
                        anchor_timing = build_request_timing(
                            output,
                            host_accept_ns=req_state.host_accept_ns,
                            first_token_ns=first_token_ns,
                            last_token_ns=last_token_ns,
                            first_iter=first_iter or last_iter,
                            last_iter=last_iter,
                        )
                        fi.timing.host_accept_ns = anchor_timing.host_accept_ns
                    tb_prefix_pieces, tb_final_piece = _split_time_breakdown_pieces(
                        tb,
                        max_frame_bytes=int(sess.limits.max_frame_bytes),
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                    )
                    for tb_piece in tb_prefix_pieces:
                        cont_tb_rows.append(
                            wire_codec.FrameRow(
                                handle=handle,
                                seq=seq_idx,
                                tokens=[],
                                finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                                extra=pb.output_pb2.RowExtra(
                                    final_info=pb.output_pb2.FinalInfo(time_breakdown=tb_piece)
                                ),
                            )
                        )
                    fi.time_breakdown.CopyFrom(tb_final_piece)

            # FI-07: non-streaming generation logits, additional_generation, and routed_experts.
            if not mapped.streaming:
                gen_logits = getattr(output, "generation_logits", None)
                if gen_logits is None:
                    gen_logits = getattr(output, "generation_logits_diff", None)
                if mapped.want_generation_logits:
                    acc_chunks = nonstream_gen_logits_chunks.get(seq_idx)
                    if acc_chunks:
                        final_rows = _tensor_axis0_len(gen_logits) if gen_logits is not None else 0
                        if (
                            gen_logits is None
                            or final_rows is None
                            or (comp_tokens > 0 and final_rows < comp_tokens)
                        ):
                            gen_logits = _concat_non_streaming_tensor_chunks(acc_chunks)
                if mapped.want_generation_logits and gen_logits is not None:
                    fi.tensors.append(
                        encode_output_tensor(
                            gen_logits,
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_begin=0,
                            token_end=comp_tokens,
                            blob_store=self._blob_store,
                            session_id=sess.session_id,
                            handle=handle,
                            preferred_deliveries=sess.preferred_deliveries,
                            max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                        )
                    )
                add_gen = getattr(output, "additional_generation_outputs", None) or {}
                for name in mapped.want_additional_generation:
                    add_val = add_gen.get(name)
                    acc_add = nonstream_add_gen_chunks.get((seq_idx, name))
                    if acc_add:
                        final_rows = _tensor_axis0_len(add_val) if add_val is not None else 0
                        if (
                            add_val is None
                            or final_rows is None
                            or (comp_tokens > 0 and final_rows < comp_tokens)
                        ):
                            add_val = _concat_non_streaming_tensor_chunks(acc_add)
                    if add_val is not None:
                        fi.tensors.append(
                            encode_output_tensor(
                                add_val,
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                name=name,
                                token_begin=0,
                                token_end=comp_tokens,
                                blob_store=self._blob_store,
                                session_id=sess.session_id,
                                handle=handle,
                                preferred_deliveries=sess.preferred_deliveries,
                                max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                            )
                        )
            # ROUTED_EXPERTS is always delivered once on SEQ_FINAL (default non-streaming).
            routed = getattr(output, "routed_experts", None)
            if mapped.want_routed_experts and routed is not None:
                fi.tensors.append(
                    encode_output_tensor(
                        routed,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS,
                        token_begin=0,
                        token_end=max(0, last_prompt_len + comp_tokens - 1),
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                )

            diag_dict = getattr(output, "diag", None)
            if isinstance(diag_dict, dict) and diag_dict:
                fi.diag.CopyFrom(wire_codec.dict_to_typed_extension("diag", diag_dict))

            ctx_chunks_stats = build_context_chunk_stats(result)
            if ctx_chunks_stats is not None:
                fi.ctx_chunks.CopyFrom(ctx_chunks_stats)
            return fi, cont_tb_rows

        def _output_handoff_key(out_disagg: object) -> tuple[str, int] | None:
            if out_disagg is None:
                return None
            has_ho = (
                getattr(out_disagg, "ctx_request_id", None) is not None
                or bool(getattr(out_disagg, "ctx_info_endpoint", None))
                or bool(getattr(out_disagg, "opaque_state", None))
            )
            if not has_ho:
                return None
            raw_did = getattr(out_disagg, "disagg_request_id", None)
            if raw_did is None:
                raw_did = req_state.disagg_request_id
            if raw_did is None and mapped.disaggregated_params is not None:
                raw_did = getattr(mapped.disaggregated_params, "disagg_request_id", None)
            if raw_did is None:
                return None
            did_int = int(raw_did)
            if did_int == 0:
                return None
            default_inst = (
                self._capabilities.disagg.instance_id
                if self._capabilities.HasField("disagg")
                else ""
            )
            ctx_inst = str(getattr(out_disagg, "ctx_instance_id", None) or default_inst)
            return (ctx_inst, did_int)

        async def _release_suppressed_ctx_handoffs(keys: list[tuple[str, int]]) -> None:
            if not keys:
                return
            try:
                await asyncio.shield(self._release_handoff_keys(keys))
            except Exception as exc:
                logger.warning("Failed to release suppressed ctx handoffs: %s", exc)

        try:
            req_state.started = True
            if req_state.engine_handle is None:
                if (
                    sess.closed
                    or self._engine_dead
                    or req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                ):
                    raise asyncio.CancelledError()
                req_state.engine_handle = await self._submit_to_engine_async(mapped)
                if (
                    sess.closed
                    or self._engine_dead
                    or req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                ):
                    _abort_engine_handle(req_state.engine_handle, handle)
                    raise asyncio.CancelledError()
            engine_stream = req_state.engine_handle
            if not isinstance(engine_stream, AsyncIterable):
                raise TypeError(
                    f"engine handle {type(engine_stream).__name__} is not async-iterable"
                )
            async for result in engine_stream:
                if getattr(result, "finished", False):
                    engine_finished = True
                if sess.closed or self._engine_dead:
                    if is_ctx_only:
                        suppressed_keys: list[tuple[str, int]] = []
                        for out_obj in getattr(result, "outputs", None) or ():
                            key = _output_handoff_key(
                                getattr(out_obj, "disaggregated_params", None)
                            )
                            if key is not None:
                                seen_ctx_handoff_keys.add(key)
                                if key not in suppressed_keys:
                                    suppressed_keys.append(key)
                        await _release_suppressed_ctx_handoffs(suppressed_keys)
                    return
                iter_no = int(getattr(result, "iter", 0) or 0) or self._next_iter()
                if first_iter is None:
                    first_iter = iter_no
                last_iter = iter_no

                err_val = getattr(result, "error", None)
                if err_val:
                    err_code = pb.common_pb2.ERROR_CODE_INTERNAL
                    if isinstance(err_val, pb.common_pb2.ErrorInfo):
                        err_info = err_val
                    else:
                        msg_str = str(err_val)
                        if (
                            "timeout" in msg_str.lower()
                            and mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                        ):
                            err_code = pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT
                        err_info = pb.common_pb2.ErrorInfo(
                            code=err_code,
                            retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                            message=msg_str,
                        )
                    _emit_synthesized_terminal(
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        iter_no=iter_no,
                        error_info=err_info,
                    )
                    return

                outputs = list(getattr(result, "outputs", None) or ())
                if not outputs:
                    continue

                res_dec_iter = int(getattr(result, "decoding_iter", 0) or 0)
                if res_dec_iter > 0:
                    last_decoding_iter = res_dec_iter
                    req_state.last_decoding_iter = last_decoding_iter
                res_cached = int(getattr(result, "cached_tokens", 0) or 0)
                if res_cached > 0:
                    last_cached_tokens = res_cached
                    req_state.last_cached_tokens = last_cached_tokens
                res_avg_d_raw = getattr(result, "avg_decoded_tokens_per_iter", None)
                res_avg_d: float | None = (
                    float(res_avg_d_raw) if res_avg_d_raw is not None else None
                )
                if res_avg_d is not None:
                    req_state.last_avg_decoded_tokens_per_iter = res_avg_d

                # Non-streaming mode: accumulate incremental step tensor slices if the backend
                # yields multiple intermediate updates despite streaming=False, and wait until
                # the engine reports finished (or all seqs finish) before emitting rows.
                if not mapped.streaming:
                    if mapped.want_generation_logits or mapped.want_additional_generation:
                        for out_idx, out_item in enumerate(outputs):
                            s_idx = int(getattr(out_item, "index", out_idx))
                            if s_idx in finished_seqs:
                                continue
                            raw_tids = getattr(out_item, "token_ids", None)
                            cur_tok_count = len(raw_tids) if raw_tids is not None else 0
                            prev_tok_count = nonstream_seen_tokens.get(s_idx, 0)
                            delta_toks = max(0, cur_tok_count - prev_tok_count)
                            nonstream_seen_tokens[s_idx] = max(prev_tok_count, cur_tok_count)
                            if mapped.want_generation_logits:
                                diff_gl = getattr(out_item, "generation_logits_diff", None)
                                if diff_gl is not None:
                                    nonstream_gen_logits_chunks.setdefault(s_idx, []).append(
                                        diff_gl
                                    )
                                else:
                                    full_gl = getattr(out_item, "generation_logits", None)
                                    if full_gl is not None:
                                        gl_rows = _tensor_axis0_len(full_gl)
                                        # If tensor covers the cumulative token count (> delta_toks),
                                        # replace stored chunks with the latest cumulative snapshot
                                        # rather than duplicating earlier prefixes on concatenation.
                                        if (
                                            gl_rows is not None
                                            and cur_tok_count > 0
                                            and gl_rows >= cur_tok_count
                                            and (delta_toks == 0 or gl_rows > delta_toks)
                                        ):
                                            nonstream_gen_logits_chunks[s_idx] = [full_gl]
                                        else:
                                            nonstream_gen_logits_chunks.setdefault(
                                                s_idx, []
                                            ).append(full_gl)
                            if mapped.want_additional_generation:
                                step_ag = (
                                    getattr(out_item, "additional_generation_outputs", None) or {}
                                )
                                for name in mapped.want_additional_generation:
                                    val = step_ag.get(name)
                                    if val is not None:
                                        val_rows = _tensor_axis0_len(val)
                                        if (
                                            val_rows is not None
                                            and cur_tok_count > 0
                                            and val_rows >= cur_tok_count
                                            and (delta_toks == 0 or val_rows > delta_toks)
                                        ):
                                            nonstream_add_gen_chunks[(s_idx, name)] = [val]
                                        else:
                                            nonstream_add_gen_chunks.setdefault(
                                                (s_idx, name), []
                                            ).append(val)
                    if not getattr(result, "finished", False):
                        all_have_fr = all(
                            getattr(o, "finish_reason", None) is not None for o in outputs
                        )
                        if not all_have_fr:
                            continue

                batch_rows: list[wire_codec.FrameRow] = []
                cont_plp_rows: list[wire_codec.FrameRow] = []
                cont_tb_rows: list[wire_codec.FrameRow] = []
                batch_finished_seqs: set[int] = set()
                batch_terminal = False
                batch_context_done_emitted = False
                now_ns = time.monotonic_ns()

                for out_idx, output in enumerate(outputs):
                    seq_idx = int(getattr(output, "index", out_idx))
                    if seq_idx in finished_seqs:
                        continue

                    raw_tokens_obj = getattr(output, "token_ids", None)
                    raw_tokens: Sequence[int]
                    if raw_tokens_obj is None:
                        raw_tokens = ()
                    elif isinstance(raw_tokens_obj, Sequence) and not isinstance(
                        raw_tokens_obj, (str, bytes)
                    ):
                        raw_tokens = raw_tokens_obj
                    else:
                        raw_tokens = tuple(raw_tokens_obj)
                    total_len = len(raw_tokens)
                    last_completion_counts[seq_idx] = total_len
                    req_state.last_completion_counts[seq_idx] = total_len
                    out_cached = int(getattr(output, "cached_tokens", res_cached) or 0)
                    out_dec_iter = int(getattr(output, "decoding_iter", res_dec_iter) or 0)
                    if out_dec_iter == 0 and total_len > 0:
                        out_dec_iter = total_len
                    last_decoding_iter = max(last_decoding_iter, out_dec_iter)
                    last_cached_tokens = max(last_cached_tokens, out_cached)
                    req_state.last_decoding_iter = max(
                        req_state.last_decoding_iter, last_decoding_iter
                    )
                    req_state.last_cached_tokens = max(
                        req_state.last_cached_tokens, last_cached_tokens
                    )
                    out_avg_d_raw = getattr(output, "avg_decoded_tokens_per_iter", res_avg_d)
                    out_avg_d: float | None = (
                        float(out_avg_d_raw) if out_avg_d_raw is not None else None
                    )
                    if out_avg_d is not None:
                        req_state.last_avg_decoded_tokens_per_iter = out_avg_d

                    # Context-only disagg leg -> CONTEXT_DONE row with unsigned SignedHandoff,
                    # unless the request was cancelled/timed out/errored, or a single-beam
                    # request stopped on its first token without producing a KV handoff.
                    if is_ctx_only:
                        out_disagg = getattr(output, "disaggregated_params", None)
                        # Only context-phase-produced handoff fields indicate a real KV handoff.
                        # Never check disagg_request_id here because TRT-LLM unconditionally
                        # copies the request's disagg_request_id onto every output step.
                        has_handoff = out_disagg is not None and (
                            getattr(out_disagg, "ctx_request_id", None) is not None
                            or bool(getattr(out_disagg, "ctx_info_endpoint", None))
                            or bool(getattr(out_disagg, "opaque_state", None))
                        )
                        if has_handoff:
                            obs_key = _output_handoff_key(out_disagg)
                            if obs_key is not None:
                                seen_ctx_handoff_keys.add(obs_key)
                        ctx_fr, _ = resolve_finish_reason(
                            output,
                            mapped,
                            raw_tokens,
                            cancel_reason=req_state.cancelled_reason,
                        )
                        ctx_is_aborted = (
                            req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                            or ctx_fr
                            in (
                                pb.common_pb2.FINISH_REASON_CANCELLED,
                                pb.common_pb2.FINISH_REASON_TIMED_OUT,
                                pb.common_pb2.FINISH_REASON_ERROR,
                            )
                        )
                        if (
                            not has_handoff
                            and not ctx_is_aborted
                            and not getattr(result, "finished", False)
                        ):
                            continue
                        if ctx_is_aborted or (
                            not has_handoff
                            and not is_beam
                            and ctx_fr
                            in (
                                pb.common_pb2.FINISH_REASON_END_ID,
                                pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
                            )
                        ):
                            # Prefill may have finished concurrently with CancelBatch/abort and
                            # already allocated a live KV handoff on the context server; release
                            # it immediately since we will not emit a CONTEXT_DONE row.
                            if ctx_is_aborted and has_handoff:
                                key = _output_handoff_key(out_disagg)
                                if key is not None:
                                    await _release_suppressed_ctx_handoffs([key])
                            # Fall through to normal terminal row emission.
                            pass
                        elif not has_handoff:
                            # Context-only result finished without producing a handoff or
                            # normal early-stop/cancel/timeout finish reason -> emit ERROR.
                            req_state.terminal_emitted = True
                            err_rows = _make_synthesized_terminal_rows(
                                finish=pb.common_pb2.FINISH_REASON_ERROR,
                                error_info=pb.common_pb2.ErrorInfo(
                                    code=pb.common_pb2.ERROR_CODE_INTERNAL,
                                    retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                                    message=(
                                        "context-only request finished without producing KV handoff"
                                    ),
                                ),
                            )
                            batch_rows.extend(err_rows)
                            break
                        else:
                            if first_token_ns is None:
                                first_token_ns = now_ns
                            last_token_ns = now_ns

                            extra = pb.output_pb2.RowExtra()
                            flags = (
                                wire_codec.ROW_FLAG_FIRST_ROW
                                | wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            )
                            if not prompt_info_sent:
                                first_gen_tok = int(raw_tokens[0]) if total_len > 0 else None
                                pi, cont_chunks = _make_prompt_info(result, output, first_gen_tok)
                                extra.prompt_info.CopyFrom(pi)
                                prompt_info_sent = True
                                for ch in cont_chunks:
                                    cont_plp_rows.append(
                                        wire_codec.FrameRow(
                                            handle=handle,
                                            seq=0,
                                            tokens=[],
                                            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                            row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                                            extra=pb.output_pb2.RowExtra(
                                                prompt_info=pb.output_pb2.PromptInfo(
                                                    prompt_logprobs=ch
                                                )
                                            ),
                                        )
                                    )
                            fi_msg, tb_rows = _make_final_info(
                                result,
                                output,
                                seq_idx,
                                total_len,
                                out_cached,
                                out_dec_iter,
                                is_context_done=True,
                            )
                            extra.final_info.CopyFrom(fi_msg)
                            cont_tb_rows.extend(tb_rows)
                            cap_d = self._capabilities.disagg
                            prompt_toks_out = list(
                                getattr(result, "prompt_token_ids", None) or mapped.prompt_tokens
                            )
                            expanded = (
                                prompt_toks_out if prompt_toks_out != mapped.prompt_tokens else None
                            )
                            signed_ho = build_signed_handoff(
                                out_disagg or mapped.disaggregated_params,
                                ctx_instance_id=cap_d.instance_id,
                                transfer_backend=cap_d.transfer_backend,
                                expanded_prompt_tokens=expanded,
                                handoff_ttl_ms=int(cap_d.handoff_ttl_ms),
                                effective_max_tokens=mapped.effective_max_tokens,
                                max_tokens_clamped=mapped.max_tokens_clamped,
                            )
                            extra.handoff.CopyFrom(signed_ho)
                            batch_context_done_emitted = True
                            batch_finished_seqs.add(seq_idx)
                            batch_terminal = True
                            # CONTEXT_DONE row carries no tokens (common.proto:64).
                            batch_rows.append(
                                wire_codec.FrameRow(
                                    handle=handle,
                                    seq=seq_idx,
                                    tokens=[],
                                    finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                                    row_flags=flags,
                                    decoding_iter=out_dec_iter if mapped.want_decoding_stats else 0,
                                    cached_tokens=out_cached,
                                    extra=extra,
                                    avg_decoded_tokens_per_iter=out_avg_d,
                                )
                            )
                            break

                    # Normal (AGGREGATED / GENERATION_ONLY) sequence row.
                    prev_sent = sent_token_counts.get(seq_idx, 0)
                    explicit_replace = getattr(output, "replace_from", None)
                    if is_beam:
                        replace_from = int(explicit_replace) if explicit_replace is not None else 0
                        row_tokens = [int(t) for t in raw_tokens[replace_from:]]
                        lp_slice_start = replace_from
                    else:
                        replace_from = wire_codec.NO_REPLACE_FROM
                        row_tokens = (
                            [int(t) for t in raw_tokens[prev_sent:]]
                            if prev_sent < total_len
                            else []
                        )
                        lp_slice_start = prev_sent

                    if row_tokens:
                        if first_token_ns is None:
                            first_token_ns = now_ns
                        last_token_ns = now_ns

                    fr, stop_index = resolve_finish_reason(
                        output,
                        mapped,
                        raw_tokens,
                        cancel_reason=req_state.cancelled_reason,
                    )
                    if fr == pb.common_pb2.FINISH_REASON_NOT_FINISHED and getattr(
                        result, "finished", False
                    ):
                        # Engine marked whole result finished without per-output finish_reason.
                        fr = (
                            pb.common_pb2.FINISH_REASON_CANCELLED
                            if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                            else pb.common_pb2.FINISH_REASON_LENGTH
                        )

                    is_seq_final = fr != pb.common_pb2.FINISH_REASON_NOT_FINISHED
                    if not row_tokens and not is_seq_final:
                        continue

                    sent_token_counts[seq_idx] = total_len

                    flags = wire_codec.ROW_FLAG_NONE
                    extra = pb.output_pb2.RowExtra()
                    has_extra = False

                    if seq_idx not in first_row_sent:
                        first_row_sent.add(seq_idx)
                        flags |= wire_codec.ROW_FLAG_FIRST_ROW
                        if seq_idx == 0 and not prompt_info_sent:
                            first_gen_tok = int(raw_tokens[0]) if total_len > 0 else None
                            pi, cont_chunks = _make_prompt_info(result, output, first_gen_tok)
                            extra.prompt_info.CopyFrom(pi)
                            has_extra = True
                            prompt_info_sent = True
                            for ch in cont_chunks:
                                cont_plp_rows.append(
                                    wire_codec.FrameRow(
                                        handle=handle,
                                        seq=0,
                                        tokens=[],
                                        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                        row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                                        extra=pb.output_pb2.RowExtra(
                                            prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=ch)
                                        ),
                                    )
                                )

                    # Streaming output-aligned tensors (always on RowExtra.tensors[], even on SEQ_FINAL).
                    if mapped.streaming and row_tokens:
                        tok_begin = lp_slice_start
                        tok_end = total_len
                        gen_logits_step = getattr(output, "generation_logits_diff", None)
                        if gen_logits_step is None:
                            gen_logits_step = getattr(output, "generation_logits", None)
                        if mapped.want_generation_logits and gen_logits_step is not None:
                            out_tensor = append_streaming_tensor_slice(
                                gen_logits_step,
                                segments=sess.streaming_segments,
                                handle=handle,
                                seq=seq_idx,
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                name=None,
                                token_begin=tok_begin,
                                token_end=tok_end,
                                blob_store=self._blob_store,
                                session_id=sess.session_id,
                                replace_from=replace_from,
                                preferred_deliveries=sess.preferred_deliveries,
                            )
                            extra.tensors.append(out_tensor)
                            has_extra = True
                        add_gen = getattr(output, "additional_generation_outputs", None) or {}
                        for name in mapped.want_additional_generation:
                            if name in add_gen and add_gen[name] is not None:
                                out_tensor = append_streaming_tensor_slice(
                                    add_gen[name],
                                    segments=sess.streaming_segments,
                                    handle=handle,
                                    seq=seq_idx,
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                    name=name,
                                    token_begin=tok_begin,
                                    token_end=tok_end,
                                    blob_store=self._blob_store,
                                    session_id=sess.session_id,
                                    replace_from=replace_from,
                                    preferred_deliveries=sess.preferred_deliveries,
                                )
                                extra.tensors.append(out_tensor)
                                has_extra = True

                    # Logprobs columns (aligned with row_tokens).
                    lp_sampled = None
                    lp_rank = None
                    lp_topk = None
                    if mapped.want_logprobs is not None and row_tokens:
                        raw_lp = getattr(output, "logprobs", None)
                        omit_first_lp_on_row = False
                        if raw_lp is not None:
                            raw_lp_list = list(raw_lp)
                            if mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY and (
                                (total_len > 0 and len(raw_lp_list) == total_len - 1)
                                or seq_idx in omitted_first_lp_seqs
                            ):
                                omitted_first_lp_seqs.add(seq_idx)
                                # Token 0 (transferred from context server) omits its logprob:
                                # prepend a None slot so index k aligns with raw_tokens[k].
                                aligned_lp: list[object] = [None, *raw_lp_list]
                                raw_slice = aligned_lp[
                                    lp_slice_start : lp_slice_start + len(row_tokens)
                                ]
                                if lp_slice_start == 0:
                                    omit_first_lp_on_row = True
                            else:
                                raw_slice = raw_lp_list[
                                    lp_slice_start : lp_slice_start + len(row_tokens)
                                ]
                        else:
                            raw_slice = None
                        lp_sampled, lp_rank, lp_topk = extract_token_logprobs(
                            row_tokens,
                            raw_slice,
                            want_top_k=mapped.want_logprobs,
                            want_rank=mapped.want_logprob_rank,
                        )
                        if lp_sampled is not None:
                            flags |= wire_codec.ROW_FLAG_HAS_LOGPROBS
                            if omit_first_lp_on_row:
                                flags |= wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB

                    cum_lp = getattr(output, "cumulative_logprob", None)
                    if cum_lp is not None:
                        cum_lp = float(cum_lp)
                        flags |= wire_codec.ROW_FLAG_HAS_CUM_LOGPROB

                    if is_seq_final:
                        flags |= wire_codec.ROW_FLAG_SEQ_FINAL
                        fi_msg, tb_rows = _make_final_info(
                            result,
                            output,
                            seq_idx,
                            total_len,
                            out_cached,
                            out_dec_iter,
                            cancel_reason=(
                                req_state.cancelled_reason
                                if fr == pb.common_pb2.FINISH_REASON_CANCELLED
                                else pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                            ),
                        )
                        extra.final_info.CopyFrom(fi_msg)
                        cont_tb_rows.extend(tb_rows)
                        has_extra = True
                        batch_finished_seqs.add(seq_idx)

                    if has_extra:
                        flags |= wire_codec.ROW_FLAG_HAS_EXTRA

                    batch_rows.append(
                        wire_codec.FrameRow(
                            handle=handle,
                            seq=seq_idx,
                            tokens=row_tokens,
                            finish=fr,
                            row_flags=flags,
                            stop_index=stop_index,
                            replace_from=replace_from,
                            cum_logprob=cum_lp,
                            decoding_iter=out_dec_iter if mapped.want_decoding_stats else 0,
                            cached_tokens=out_cached,
                            lp_sampled=lp_sampled,
                            lp_rank=lp_rank,
                            lp_topk=lp_topk,
                            extra=extra if has_extra else None,
                            avg_decoded_tokens_per_iter=out_avg_d,
                        )
                    )

                # Commit staged completion state only after all rows in this update succeeded.
                finished_seqs.update(batch_finished_seqs)
                if batch_context_done_emitted:
                    self.disagg_counters.context_done_emitted += 1
                    self.notify_counters_changed()
                if batch_terminal:
                    req_state.terminal_emitted = True

                # Mark REQUEST_DONE on the final row of the request.
                result_finished = bool(getattr(result, "finished", False))
                if not req_state.terminal_emitted and (
                    len(finished_seqs) >= expected_seqs or result_finished
                ):
                    if (
                        result_finished
                        and len(finished_seqs) < expected_seqs
                        and not (is_ctx_only and batch_context_done_emitted)
                    ):
                        if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
                            synth_rows = _make_synthesized_terminal_rows(
                                finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                                cancel_reason=req_state.cancelled_reason,
                            )
                        elif is_ctx_only:
                            synth_rows = _make_synthesized_terminal_rows(
                                finish=pb.common_pb2.FINISH_REASON_ERROR,
                                error_info=pb.common_pb2.ErrorInfo(
                                    code=pb.common_pb2.ERROR_CODE_INTERNAL,
                                    retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                                    message=(
                                        "context-only request finished without producing KV handoff"
                                    ),
                                ),
                            )
                        else:
                            synth_rows = _make_synthesized_terminal_rows(
                                finish=pb.common_pb2.FINISH_REASON_LENGTH,
                            )
                        if synth_rows:
                            for br in batch_rows:
                                br.row_flags &= ~wire_codec.ROW_FLAG_REQUEST_DONE
                            batch_rows.extend(synth_rows)
                    if batch_rows:
                        for br in batch_rows[:-1]:
                            br.row_flags &= ~wire_codec.ROW_FLAG_REQUEST_DONE
                        batch_rows[-1].row_flags |= wire_codec.ROW_FLAG_REQUEST_DONE
                    req_state.terminal_emitted = True

                # Enqueue rows respecting chunk-0-before-continuations and continuation-before-SEQ_FINAL:
                #   1. If cont_plp_rows exist and any batch row is terminal (SEQ_FINAL / REQUEST_DONE),
                #      locate the exact row carrying PromptInfo (chunk 0) regardless of its index in
                #      batch_rows, split PromptInfo into a dedicated FIRST_ROW ahead of cont_plp_rows,
                #      then emit cont_plp_rows (one outbox item per chunk), then any cont_tb_rows,
                #      then batch_rows.
                #   2. If cont_plp_rows exist and batch_rows is non-terminal, enqueue batch_rows first
                #      (containing chunk 0), then each cont_plp_row individually.
                #   3. Any TimeBreakdown continuation pieces (has_more=True) always precede the
                #      SEQ_FINAL row and are enqueued one piece per outbox item to respect max_frame_bytes;
                #      if batch_rows still carries FIRST_ROW + PromptInfo, split FIRST_ROW ahead of
                #      cont_tb_rows so PromptInfo always precedes continuation rows per common.proto:80-81.
                batch_has_context_done = is_ctx_only and any(
                    r.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE for r in batch_rows
                )
                if cont_plp_rows:
                    has_terminal_row = any(
                        bool(
                            r.row_flags
                            & (wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE)
                        )
                        for r in batch_rows
                    )
                    if batch_rows and has_terminal_row:
                        first_row = _extract_first_row_from_batch(batch_rows)
                        if first_row is not None:
                            # Enqueue each PromptLogprobs chunk in its own outbox item so each
                            # can respect max_frame_bytes cleanly.
                            sess.enqueue_rows([first_row], iter_no)
                        for c_row in cont_plp_rows:
                            sess.enqueue_rows([c_row], iter_no)
                        for tb_row in cont_tb_rows:
                            sess.enqueue_rows([tb_row], iter_no)
                        sess.enqueue_rows(batch_rows, iter_no)
                        if batch_has_context_done and not sess.closed:
                            context_done_enqueued = True
                    else:
                        if batch_rows:
                            sess.enqueue_rows(batch_rows, iter_no)
                            if batch_has_context_done and not sess.closed:
                                context_done_enqueued = True
                        for c_row in cont_plp_rows:
                            sess.enqueue_rows([c_row], iter_no)
                        for tb_row in cont_tb_rows:
                            sess.enqueue_rows([tb_row], iter_no)
                elif batch_rows:
                    if cont_tb_rows:
                        first_row = _extract_first_row_from_batch(batch_rows)
                        if first_row is not None:
                            sess.enqueue_rows([first_row], iter_no)
                        for tb_row in cont_tb_rows:
                            sess.enqueue_rows([tb_row], iter_no)
                    sess.enqueue_rows(batch_rows, iter_no)
                    if batch_has_context_done and not sess.closed:
                        context_done_enqueued = True

                if req_state.terminal_emitted:
                    return

            # Engine async iterator exited cleanly (exhausted).
            engine_finished = True

            # Stream ended without terminal row -> synthesize CANCELLED or ERROR per unfinished seq.
            if not req_state.terminal_emitted and not sess.closed:
                if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
                    _emit_synthesized_terminal(
                        finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                        cancel_reason=req_state.cancelled_reason,
                    )
                else:
                    _emit_synthesized_terminal(
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        error_info=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_INTERNAL,
                            retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                            message="engine stream terminated without a final output",
                        ),
                    )
        except asyncio.CancelledError:
            if not sess.slow_consumer_tripped and not self._engine_dead:
                reason = (
                    req_state.cancelled_reason
                    if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                    else pb.common_pb2.CANCEL_REASON_SHUTDOWN
                )
                _emit_synthesized_terminal(
                    finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                    cancel_reason=reason,
                )
        except _MediaDecodeClientError as exc:
            _emit_synthesized_terminal(
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                error_info=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                    field="mm.media",
                    message=str(exc),
                ),
            )
        except (BlobQuotaExceededError, TensorDeliveryError) as exc:
            err_code = (
                pb.common_pb2.ERROR_CODE_OVERLOADED
                if isinstance(exc, BlobQuotaExceededError)
                else pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            )
            _emit_synthesized_terminal(
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                error_info=pb.common_pb2.ErrorInfo(
                    code=err_code,
                    retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                    field="output.tensors",
                    message=str(exc),
                ),
            )
        except Exception as exc:
            if _is_engine_dead_error(exc):
                logger.error("EngineDeadError streaming request handle=%s: %s", handle, exc)
                self.mark_engine_dead(str(exc))
                _emit_synthesized_terminal(
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    error_info=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                        retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                        message=str(exc),
                        engine_fatal=True,
                    ),
                    bypass_backpressure=True,
                )
            else:
                logger.exception("Unhandled error streaming request handle=%s", handle)
                _emit_synthesized_terminal(
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    error_info=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL,
                        retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                        message=str(exc),
                    ),
                )
        finally:
            if req_state.engine_handle is None:
                _release_mapped_mrope_handles(mapped)
            if req_state.engine_handle is not None and not engine_finished:
                _abort_engine_handle(req_state.engine_handle, handle)
                aclose_fn = getattr(req_state.engine_handle, "aclose", None)
                if callable(aclose_fn):
                    try:
                        close_res = aclose_fn()
                        if inspect.isawaitable(close_res):
                            await close_res
                    except (asyncio.CancelledError, Exception) as exc:
                        logger.debug("aclose failed for handle=%s: %s", handle, exc)
            if (
                is_ctx_only
                and req_state.engine_handle is not None
                and not context_done_enqueued
                and not self._engine_dead
            ):
                release_keys: set[tuple[str, int]] = set(seen_ctx_handoff_keys)
                if req_state.disagg_request_id:
                    default_inst = (
                        self._capabilities.disagg.instance_id
                        if self._capabilities.HasField("disagg")
                        else ""
                    )
                    release_keys.add((default_inst, int(req_state.disagg_request_id)))
                if release_keys:
                    try:
                        await asyncio.shield(self._release_handoff_keys(list(release_keys)))
                    except (asyncio.CancelledError, Exception) as exc:
                        logger.warning(
                            "Failed to release ctx handoffs in finally for handle=%s: %s",
                            handle,
                            exc,
                        )
            removed = False
            if sess.inflight.get(handle) is req_state:
                del sess.inflight[handle]
                removed = True
            self._release_disagg_claim(req_state)
            for seg_key in [k for k in sess.streaming_segments if k[0] == handle]:
                seg = sess.streaming_segments.pop(seg_key, None)
                if seg is not None:
                    self._blob_store.unpin_blob(sess.session_id, seg.blob_id)
            if removed:
                self.notify_counters_changed()

    async def _release_handoff_keys(self, keys: list[tuple[str, int]]) -> int:
        if not keys:
            return 0

        executor = getattr(self._llm, "_executor", None)
        pending_keys = [
            k
            for k in keys
            if k not in self._released_handoff_keys and k not in self._inflight_release_handoff_keys
        ]
        if not pending_keys:
            return 0
        release_fn = getattr(self._llm, "release_handoffs", None) or getattr(
            executor, "release_handoffs", None
        )
        if not callable(release_fn):
            return 0

        self._inflight_release_handoff_keys.update(pending_keys)
        try:
            res = release_fn(pending_keys)
            if inspect.isawaitable(res):
                statuses = await res
            else:
                statuses = res
        except Exception as exc:
            logger.warning("Failed to release undelivered handoffs on disconnect: %s", exc)
            return 0
        finally:
            self._inflight_release_handoff_keys.difference_update(pending_keys)

        released_count = 0
        pending_cancelled_count = 0
        status_list = list(statuses or ())
        for idx, st in enumerate(status_list):
            st_enum = _parse_release_handoff_status(st)
            if idx < len(pending_keys) and st_enum in _TERMINAL_RELEASE_HANDOFF_STATUSES:
                self._released_handoff_keys[pending_keys[idx]] = None
            if st_enum == pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED:
                released_count += 1
            elif st_enum == pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED:
                pending_cancelled_count += 1
        while len(self._released_handoff_keys) > 4096:
            self._released_handoff_keys.pop(next(iter(self._released_handoff_keys)))
        if released_count or pending_cancelled_count:
            self.disagg_counters.released_undelivered_handoffs += released_count
            self.disagg_counters.pending_cancelled_handoffs += pending_cancelled_count
            self.notify_counters_changed()
        return released_count

    def _extract_row_handoff_key(
        self,
        row: wire_codec.FrameRow,
        default_instance_id: str,
    ) -> tuple[str, int] | None:
        if row.finish != pb.common_pb2.FINISH_REASON_CONTEXT_DONE:
            return None
        if row.extra is None or isinstance(row.extra, (bytes, bytearray, memoryview)):
            return None
        if not row.extra.HasField("handoff"):
            return None
        hb = row.extra.handoff.handoff_bytes
        if not hb:
            return None
        kv_h = pb.disagg_pb2.KvHandoff()
        try:
            kv_h.ParseFromString(hb)
        except (DecodeError, TypeError, ValueError):
            return None
        ctx_id = kv_h.ctx_instance_id or default_instance_id
        did = int(kv_h.disagg_request_id)
        if did == 0:
            return None
        return (ctx_id, did)

    async def release_undelivered_raw_messages(self, raw_messages: Sequence[bytes]) -> int:
        """Decode serialized ServerMessage frames dropped by native C++ outbox and release handoffs."""
        keys: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        default_instance_id = (
            self._capabilities.disagg.instance_id if self._capabilities.HasField("disagg") else ""
        )
        for raw in raw_messages:
            try:
                kind, payload = wire_codec.parse_server_message(raw)
            except (DecodeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Skipping malformed raw server message during handoff release: %s", exc
                )
                continue
            if kind != "frame" or not isinstance(payload, wire_codec.DecodedFrame):
                continue
            for row in payload.rows:
                key = self._extract_row_handoff_key(row, default_instance_id)
                if key is not None and key not in seen:
                    seen.add(key)
                    keys.append(key)
        return await self._release_handoff_keys(keys)

    async def _release_undelivered_handoffs(
        self,
        sess: _SessionState,
        pending_out_msg: ProtoMessage | bytes | None = None,
    ) -> int:
        """Drain unsent CONTEXT_DONE handoffs on disconnect and release them on the backend."""
        keys: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        default_instance_id = (
            self._capabilities.disagg.instance_id if self._capabilities.HasField("disagg") else ""
        )

        def _collect(row: wire_codec.FrameRow) -> None:
            key = self._extract_row_handoff_key(row, default_instance_id)
            if key is not None and key not in seen:
                seen.add(key)
                keys.append(key)

        if isinstance(pending_out_msg, (bytes, bytearray)):
            try:
                kind, parsed = wire_codec.parse_server_message(bytes(pending_out_msg))
                if kind == "frame" and isinstance(parsed, wire_codec.DecodedFrame):
                    for row in parsed.rows:
                        _collect(row)
            except Exception as exc:
                logger.debug("Failed to decode pending raw unsent frame during disconnect: %s", exc)
        elif pending_out_msg is not None and pending_out_msg.WhichOneof("payload") == "frame":
            try:
                for row in wire_codec.decode_frame(pending_out_msg.frame):
                    _collect(row)
            except Exception as exc:
                logger.debug("Failed to decode pending unsent frame during disconnect: %s", exc)

        while sess.outbox:
            item = sess._popleft_outbox()
            if item.kind == "rows" and isinstance(item.payload, list):
                for row in item.payload:
                    _collect(row)
        sess.outbox_bytes = 0
        sess._outbox_rows_count = 0
        sess._outbox_notice_count = 0

        return await self._release_handoff_keys(keys)

    async def _handle_submit_batch(self, sess: _SessionState, batch: ProtoMessage) -> None:
        if batch.consumed_frame_seq:
            sess.advance_progress(int(batch.consumed_frame_seq))
        sess.batch_seq += 1
        batch_seq = sess.batch_seq

        rejected: list[ProtoMessage] = []
        accepted_pairs: list[tuple[ProtoMessage, MappedRequest]] = []
        pending_lora_added: list[ProtoMessage] = []
        batch_disagg_ids: set[int] = set()

        mapper = RequestMapper(
            sess.capabilities,
            blob_store=self._blob_store,
            lora_registry=self._lora_registry,
            logits_processor_registry=self._logits_processor_registry,
            negotiated_deliveries=sess.preferred_deliveries,
            allowed_kv_offload_dir=self._allowed_kv_offload_dir,
        )

        # Phase 1: Validate every request in the batch before launching any engine task (O1).
        for idx, req in enumerate(batch.requests):
            if not req.HasField("handle"):
                rejected.append(
                    _make_rejected_request(
                        idx,
                        0,
                        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        "request.handle is required",
                        field="handle",
                    )
                )
                continue

            handle = int(req.handle)
            phase = int(req.phase)

            # Handles remain unique for the lifetime of the session and are never reused after
            # REQUEST_DONE or rejection (request.proto:28-31).
            try:
                claimed = handle not in sess.inflight and sess.claim_handle(handle)
            except _HandleTrackerOverflowError as exc:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_OVERLOADED,
                        str(exc),
                        retry_scope=_submit_retry_scope_for_phase(phase),
                        field="handle",
                    )
                )
                continue
            if not claimed:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                        f"duplicate handle {handle} in session",
                        field="handle",
                    )
                )
                continue

            if self._engine_dead:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                        self._engine_dead_reason or "engine dead",
                        retry_scope=_submit_retry_scope_for_phase(phase),
                        engine_fatal=True,
                    )
                )
                continue

            if self._draining:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_DRAINING,
                        "server is draining",
                        retry_scope=_submit_retry_scope_for_phase(phase),
                    )
                )
                continue

            if sess.is_soft_overloaded():
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_OVERLOADED,
                        (
                            f"session soft unconsumed bytes exceeded "
                            f"({sess.unconsumed_bytes} > {sess.limits.session_soft_unconsumed_bytes})"
                        ),
                        retry_scope=_submit_retry_scope_for_phase(phase),
                    )
                )
                continue

            max_inflight = int(sess.limits.max_inflight_requests)
            if max_inflight > 0 and (len(sess.inflight) + len(accepted_pairs)) >= max_inflight:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_OVERLOADED,
                        f"session max_inflight_requests ({max_inflight}) reached",
                        retry_scope=_submit_retry_scope_for_phase(phase),
                    )
                )
                continue

            # Canonicalize per-request LoRA path once BEFORE validate_request so containment
            # checks, LoraRegistry.check_path_conflict, register_on_demand, and RequestMapper
            # all observe the exact same resolved path (no symlink / trailing-slash drift).
            req_for_validate = req
            canonical_lora_path: str | None = None
            if (
                req.HasField("lora")
                and req.lora.HasField("path")
                and req.lora.path
                and sess.capabilities.HasField("lora")
                and sess.capabilities.lora.path_loading
            ):
                raw_lora_path = str(req.lora.path)
                resolved_lora, lora_dir_err = _resolve_lora_path(
                    raw_lora_path,
                    self._allowed_lora_dir,
                    self._lora_registry,
                    field_label="lora.path",
                )
                if lora_dir_err is not None or resolved_lora is None:
                    rejected.append(
                        _make_rejected_request(
                            idx,
                            handle,
                            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                            lora_dir_err or "invalid lora.path",
                            field="lora.path",
                        )
                    )
                    continue
                canonical_lora_path = resolved_lora

                if canonical_lora_path != raw_lora_path:
                    req_copy = pb.request_pb2.Request()
                    req_copy.CopyFrom(req)
                    req_copy.lora.path = canonical_lora_path
                    req_for_validate = req_copy

            err = validate_request(
                req_for_validate,
                sess.capabilities,
                sess.limits,
                effective_minor=sess.effective_minor,
                blob_store=self._blob_store,
                session_id=sess.session_id,
                lora_registry=self._lora_registry,
                active_disagg_ids=set(self._active_disagg_ids) | batch_disagg_ids,
                negotiated_deliveries=sess.preferred_deliveries,
                allowed_kv_offload_dir=self._allowed_kv_offload_dir,
                allowed_lora_dir=self._allowed_lora_dir,
            )
            if err is not None:
                rejected.append(pb.common_pb2.RejectedRequest(index=idx, handle=handle, error=err))
                continue

            req_for_map = req_for_validate

            # Map the request BEFORE mutating LoraRegistry so any mapper failure (SamplingParams,
            # TensorRef/blob/SHM decode, etc.) never leaks a LoRA slot or broadcasts LoraSetChanged.
            try:
                mapped = mapper.map(req_for_map, session_id=sess.session_id)
            except Exception as exc:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        str(exc),
                    )
                )
                continue

            # Register on-demand LoRA path AFTER mapping succeeds; defer LoraSetChanged broadcast
            # until AFTER SubmitAck (O1). Update mapped.lora_request if the registry returns a
            # canonicalized/bound path distinct from req_for_map.lora.path.
            if (
                req_for_map.HasField("lora")
                and req_for_map.lora.HasField("path")
                and self._lora_registry is not None
            ):
                register_on_demand = getattr(self._lora_registry, "register_on_demand", None)
                if callable(register_on_demand):
                    try:
                        info, added = register_on_demand(
                            int(req_for_map.lora.adapter_id),
                            req_for_map.lora.name or f"lora-{req_for_map.lora.adapter_id}",
                            canonical_lora_path or req_for_map.lora.path,
                            int(req_for_map.lora.format),
                        )
                        if added:
                            pending_lora_added.append(info)
                        info_path = getattr(info, "path", None)
                        if (
                            isinstance(info_path, str)
                            and info_path
                            and info_path != req_for_map.lora.path
                        ):
                            if req_for_map is req:
                                req_copy = pb.request_pb2.Request()
                                req_copy.CopyFrom(req)
                                req_for_map = req_copy
                            req_for_map.lora.path = info_path
                            if mapped.lora_request is not None and hasattr(
                                mapped.lora_request, "lora_path"
                            ):
                                setattr(mapped.lora_request, "lora_path", info_path)
                    except ValueError as exc:
                        _release_mapped_mrope_handles(mapped)
                        err_code = (
                            pb.common_pb2.ERROR_CODE_LORA_CONFLICT
                            if _is_lora_conflict_error(exc)
                            else pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
                        )
                        rejected.append(
                            _make_rejected_request(idx, handle, err_code, str(exc), field="lora")
                        )
                        continue
                    except OverflowError as exc:
                        _release_mapped_mrope_handles(mapped)
                        rejected.append(
                            _make_rejected_request(
                                idx,
                                handle,
                                pb.common_pb2.ERROR_CODE_OVERLOADED,
                                str(exc),
                                retry_scope=_submit_retry_scope_for_phase(phase),
                                field="lora",
                            )
                        )
                        continue
                    except (FileNotFoundError, OSError) as exc:
                        _release_mapped_mrope_handles(mapped)
                        rejected.append(
                            _make_rejected_request(
                                idx,
                                handle,
                                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                str(exc),
                                field="lora.path",
                            )
                        )
                        continue

            if (
                phase == pb.common_pb2.PHASE_CONTEXT_ONLY
                and mapped.disaggregated_params is not None
                and getattr(mapped.disaggregated_params, "disagg_request_id", None) is not None
            ):
                batch_disagg_ids.add(int(mapped.disaggregated_params.disagg_request_id))
            accepted_pairs.append((req_for_map, mapped))

        # Phase 2 (O1 invariant): Enqueue SubmitAck BEFORE LoraSetChanged and before launching tasks.
        ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)
        sess.enqueue_ack(ack)
        if pending_lora_added:
            self.broadcast_lora_set_changed(pb.common_pb2.LoraSetChanged(added=pending_lora_added))

        # Phase 3: Register inflight state and spawn per-request tasks (engine submission + media
        # loading runs inside _run_request so _reader never blocks on slow remote media downloads).
        for _req, mapped in accepted_pairs:
            engine_req_id = self._alloc_engine_req_id()
            req_state = _InflightRequest(
                handle=mapped.handle,
                mapped=mapped,
                host_accept_ns=time.monotonic_ns(),
                engine_request_id=engine_req_id,
            )
            if mapped.phase == pb.common_pb2.PHASE_AGGREGATED:
                self.disagg_counters.accepted_aggregated += 1
            elif mapped.phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                self.disagg_counters.accepted_context_only += 1
                did = getattr(mapped.disaggregated_params, "disagg_request_id", None)
                if did is not None:
                    req_state.disagg_request_id = int(did)
                    self._active_disagg_ids[int(did)] = req_state
            elif mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                self.disagg_counters.accepted_generation_only += 1

            sess.inflight[mapped.handle] = req_state
            task = asyncio.create_task(self._run_request(sess, req_state))
            req_state.task = task

            def _cleanup_unstarted_task(
                _t: asyncio.Task[object],
                _sess: _SessionState = sess,
                _req: _InflightRequest = req_state,
            ) -> None:
                if _req.started:
                    return
                if _req.engine_handle is None:
                    _release_mapped_mrope_handles(_req.mapped)
                removed = False
                if _sess.inflight.get(_req.handle) is _req:
                    del _sess.inflight[_req.handle]
                    removed = True
                self._release_disagg_claim(_req)
                if removed:
                    self.notify_counters_changed()

            task.add_done_callback(_cleanup_unstarted_task)
        if accepted_pairs:
            self.notify_counters_changed()

    def _handle_cancel_batch(self, sess: _SessionState, cancel_batch: ProtoMessage) -> None:
        if cancel_batch.consumed_frame_seq:
            sess.advance_progress(int(cancel_batch.consumed_frame_seq))
        if cancel_batch.all:
            reason = (
                int(cancel_batch.all_reason)
                if cancel_batch.all_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            for req_state in list(sess.inflight.values()):
                self._cancel_request_state(req_state, reason)
            return

        for item in cancel_batch.cancels:
            req_state = sess.inflight.get(int(item.handle))
            if req_state is None:
                continue  # Idempotent no-op for unknown or already completed handles.
            reason = (
                int(item.reason)
                if item.reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            self._cancel_request_state(req_state, reason)

    async def Stream(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[ProtoMessage]:
        async with contextlib.aclosing(
            self._stream_impl(request_iterator, context, output_mode="proto")
        ) as stream:
            async for msg in stream:
                assert isinstance(msg, ProtoMessage)
                yield msg

    async def StreamRaw(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[bytes]:
        """Yield pre-serialized ``ServerMessage`` wire bytes without protobuf round-trip."""
        async with contextlib.aclosing(
            self._stream_impl(request_iterator, context, output_mode="raw_bytes")
        ) as stream:
            async for raw in stream:
                assert isinstance(raw, bytes)
                yield raw

    # gRPC server fast path bound by add_SessionServiceServicer_to_server.
    _stream_raw_for_grpc = StreamRaw

    async def _stream_raw_envelopes(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[_RawStreamEnvelope]:
        """Native C++ transport fast path yielding raw ``ServerMessage`` bytes + metadata."""
        async with contextlib.aclosing(
            self._stream_impl(request_iterator, context, output_mode="native_envelope")
        ) as stream:
            async for env in stream:
                assert isinstance(env, _RawStreamEnvelope)
                yield env

    async def _stream_impl(
        self,
        request_iterator: AsyncIterator[ProtoMessage],
        context: grpc.aio.ServicerContext,
        *,
        output_mode: str = "proto",
    ) -> AsyncIterator[ProtoMessage | bytes | _RawStreamEnvelope]:
        # Step 1: Handshake — first ClientMessage MUST be SessionOpen.
        self._loop = asyncio.get_running_loop()
        try:
            first_msg = await request_iterator.__anext__()
        except StopAsyncIteration:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "SessionService.Stream closed before SessionOpen",
            )
            return

        if first_msg.WhichOneof("payload") != "open":
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"first ClientMessage must be 'open', got {first_msg.WhichOneof('payload')!r}",
            )
            return

        open_msg = first_msg.open
        client_major = int(open_msg.version.major)
        client_minor = int(open_msg.version.minor)
        if client_major != pb.PROTOCOL_MAJOR:
            await context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"incompatible protocol major version: client={client_major}, server={pb.PROTOCOL_MAJOR}",
            )
            return

        effective_minor = min(client_minor, pb.PROTOCOL_MINOR)
        session_id = self._alloc_session_id()

        filtered_caps = self.current_capabilities(effective_minor=effective_minor)
        want = open_msg.want if open_msg.HasField("want") else None
        limits = build_session_limits(
            overrides=self._limits_overrides,
            capabilities=filtered_caps,
            client_max_inline_bytes=int(want.max_inline_tensor_bytes) if want else 0,
        )
        deliveries = _negotiate_deliveries(
            want,
            filtered_caps.tensor if filtered_caps.HasField("tensor") else None,
        )
        want_iter_stats = bool(want.want_iteration_stats) if want else False

        meta_headers: dict[str, str] = {}
        try:
            inv_meta = context.invocation_metadata()
            if inv_meta:
                for k, v in inv_meta:
                    if isinstance(v, str):
                        meta_headers[str(k).lower()] = v
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("Failed to read session invocation metadata: %s", exc)

        sess = _SessionState(
            self,
            session_id=session_id,
            frontend_label=open_msg.frontend_label,
            effective_minor=effective_minor,
            capabilities=filtered_caps,
            limits=limits,
            preferred_deliveries=deliveries,
            want_iteration_stats=want_iter_stats,
            metadata_headers=meta_headers,
        )

        use_raw = output_mode != "proto"
        use_envelope = output_mode == "native_envelope"
        reader_task: asyncio.Task[None] | None = None
        pending_out_msg: ProtoMessage | bytes | None = None
        try:
            self._sessions[session_id] = sess
            if want_iter_stats and self._iter_stats_session_id is None:
                self._iter_stats_session_id = session_id
            # Refresh snapshot after registration so no LoraSetChanged delta can be missed
            # between building SessionAccepted and joining self._sessions.
            filtered_caps = self.current_capabilities(effective_minor=effective_minor)
            sess.capabilities = filtered_caps

            # Send SessionAccepted as first ServerMessage inside the cleanup try/finally
            # so immediate disconnect on/before this yield never leaks session state.
            accepted = pb.session_pb2.SessionAccepted(
                version=pb.common_pb2.ProtocolVersion(
                    major=pb.PROTOCOL_MAJOR,
                    minor=effective_minor,
                ),
                session_id=session_id,
                capabilities=filtered_caps,
                limits=limits,
                host_clock_ns=time.monotonic_ns(),
            )
            accepted_msg = pb.session_pb2.ServerMessage(accepted=accepted)
            if use_envelope:
                yield _RawStreamEnvelope(
                    raw=accepted_msg.SerializeToString(),
                    accepted_limits=limits,
                )
            elif use_raw:
                yield accepted_msg.SerializeToString()
            else:
                yield accepted_msg

            # Spawn reader task to consume subsequent ClientMessages concurrently with outbound frames.
            reader_error: list[tuple[grpc.StatusCode, str]] = []
            client_eof = asyncio.Event()
            client_disconnected = asyncio.Event()

            def _on_rpc_done(_ctx: object) -> None:
                if context.cancelled():
                    client_disconnected.set()
                    sess.outbox_event.set()

            if hasattr(context, "add_done_callback"):
                context.add_done_callback(_on_rpc_done)

            async def _reader() -> None:
                try:
                    async for msg in request_iterator:
                        if sess.closed or (not self._engine_dead and sess.slow_consumer_tripped):
                            return
                        kind = msg.WhichOneof("payload")
                        if kind == "submit_batch":
                            sb = msg.submit_batch
                            if (
                                limits.max_submit_batch > 0
                                and len(sb.requests) > limits.max_submit_batch
                            ):
                                reader_error.append(
                                    (
                                        grpc.StatusCode.INVALID_ARGUMENT,
                                        f"SubmitBatch count {len(sb.requests)} exceeds "
                                        f"max_submit_batch {limits.max_submit_batch}",
                                    )
                                )
                                sess.outbox_event.set()
                                return
                            if (
                                limits.max_submit_bytes > 0
                                and sb.ByteSize() > limits.max_submit_bytes
                            ):
                                reader_error.append(
                                    (
                                        grpc.StatusCode.INVALID_ARGUMENT,
                                        f"SubmitBatch bytes {sb.ByteSize()} exceeds "
                                        f"max_submit_bytes {limits.max_submit_bytes}",
                                    )
                                )
                                sess.outbox_event.set()
                                return
                            await self._handle_submit_batch(sess, sb)
                        elif kind == "cancel_batch":
                            self._handle_cancel_batch(sess, msg.cancel_batch)
                        elif kind == "progress":
                            sess.advance_progress(int(msg.progress.consumed_frame_seq))
                        elif kind == "open":
                            reader_error.append(
                                (
                                    grpc.StatusCode.INVALID_ARGUMENT,
                                    "duplicate SessionOpen on an already opened stream",
                                )
                            )
                            sess.outbox_event.set()
                            return
                        else:
                            reader_error.append(
                                (
                                    grpc.StatusCode.INVALID_ARGUMENT,
                                    f"unknown or empty ClientMessage payload: {kind!r}",
                                )
                            )
                            sess.outbox_event.set()
                            return
                except asyncio.CancelledError:
                    client_disconnected.set()
                    raise
                except Exception as exc:
                    logger.debug("Session %d reader exited: %s", session_id, exc)
                    client_disconnected.set()
                finally:
                    if context.cancelled():
                        client_disconnected.set()
                    client_eof.set()
                    sess.outbox_event.set()

            reader_task = asyncio.create_task(_reader())

            stall_check_s = max(
                0.02,
                min(0.25, (int(limits.session_stall_timeout_ms) / 1000.0) / 4.0)
                if int(limits.session_stall_timeout_ms) > 0
                else 0.25,
            )
            just_woke = False
            while True:
                if client_disconnected.is_set() or context.cancelled():
                    return

                if reader_error:
                    code, detail = reader_error[0]
                    await context.abort(code, detail)
                    return

                if not self._engine_dead and sess.check_hard_backpressure():
                    # Hard threshold / stall timeout -> abort UNAVAILABLE without terminal rows.
                    await context.abort(
                        grpc.StatusCode.UNAVAILABLE,
                        sess.slow_consumer_reason or "slow consumer",
                    )
                    return

                # Same-turn row aggregation: when waking up with multiple inflight requests and
                # queued rows without an urgent notice/error/close barrier, yield once with zero
                # wall-clock delay so sibling already-ready request tasks on this event-loop turn
                # can enqueue their rows into one combined Frame.
                if (
                    just_woke
                    and len(sess.inflight) > 1
                    and sess._outbox_rows_count > 0
                    and sess._outbox_notice_count == 0
                    and not sess.closed
                    and not client_eof.is_set()
                    and not reader_error
                    and not sess.slow_consumer_tripped
                ):
                    just_woke = False
                    await asyncio.sleep(0)
                    continue
                just_woke = False

                aggregate_rows = sess._outbox_rows_count > 1 and sess._outbox_notice_count == 0
                if use_raw:
                    popped = sess.pop_next_server_message_bytes(
                        aggregate_queued_rows=aggregate_rows
                    )
                    if popped is not None:
                        raw, is_frame, is_notice, is_dead = popped
                        pending_out_msg = raw if is_frame else None
                        if use_envelope:
                            yield _RawStreamEnvelope(
                                raw=raw,
                                is_frame=is_frame,
                                is_notice=is_notice,
                                is_dead=is_dead,
                            )
                        else:
                            yield raw
                        pending_out_msg = None
                        if is_dead:
                            return
                        continue
                else:
                    out_msg = sess.pop_next_server_message(aggregate_queued_rows=aggregate_rows)
                    if out_msg is not None:
                        pending_out_msg = out_msg
                        yield out_msg
                        pending_out_msg = None
                        if (
                            out_msg.WhichOneof("payload") == "notice"
                            and out_msg.notice.kind
                            == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                        ):
                            return
                        continue

                if client_eof.is_set() and not sess.inflight and not sess.outbox:
                    return

                sess.outbox_event.clear()
                if (
                    sess.outbox
                    or reader_error
                    or (not self._engine_dead and sess.slow_consumer_tripped)
                    or client_disconnected.is_set()
                    or context.cancelled()
                ):
                    continue
                if client_eof.is_set() and not sess.inflight:
                    return
                wait_task = asyncio.create_task(sess.outbox_event.wait())
                try:
                    done, _ = await asyncio.wait((wait_task,), timeout=stall_check_s)
                    if done:
                        just_woke = True
                    else:
                        wait_task.cancel()
                        await asyncio.gather(wait_task, return_exceptions=True)
                except asyncio.CancelledError:
                    if not wait_task.done():
                        wait_task.cancel()
                        await asyncio.gather(wait_task, return_exceptions=True)
                    raise
        finally:
            sess.closed = True
            self._sessions.pop(session_id, None)
            if self._iter_stats_session_id == session_id:
                self._iter_stats_session_id = None
                # Promote another subscribed session if any.
                for other_id, other_sess in self._sessions.items():
                    if other_sess.want_iteration_stats and not other_sess.closed:
                        self._iter_stats_session_id = other_id
                        break

            if reader_task is not None:
                reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)

            # Cancel all remaining in-flight requests and await their cleanup before releasing
            # any disagg ID claims so another session cannot reclaim an ID mid-teardown.
            tasks_to_wait: list[asyncio.Task[object]] = []
            remaining_reqs = list(sess.inflight.values())
            for req_state in remaining_reqs:
                self._cancel_request_state(
                    req_state, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                )
                if req_state.task is not None:
                    tasks_to_wait.append(req_state.task)
            if tasks_to_wait:
                await asyncio.gather(*tasks_to_wait, return_exceptions=True)
            # Defense in depth: clean up any inflight entry, disagg claim, or mRoPE handle that
            # was never entered (only releasing disagg claims still owned by req_state).
            removed_any = False
            for req_state in remaining_reqs:
                if req_state.engine_handle is None:
                    _release_mapped_mrope_handles(req_state.mapped)
                if sess.inflight.get(req_state.handle) is req_state:
                    del sess.inflight[req_state.handle]
                    removed_any = True
                self._release_disagg_claim(req_state)
            if removed_any:
                self.notify_counters_changed()

            # Drain any undelivered CONTEXT_DONE handoffs remaining in outbox (or mid-yield)
            # and release them on the backend (session.proto:17-20).
            await self._release_undelivered_handoffs(sess, pending_out_msg=pending_out_msg)

            # Reclaim all blobs / SHM / CUDA_IPC allocations owned by this session.
            self._blob_store.release_session(session_id)


__all__ = [
    "DisaggCounters",
    "EngineRuntimeAdapter",
    "SessionServiceServicer",
    "TrtllmRuntimeAdapter",
    "resolve_runtime_adapter",
]
