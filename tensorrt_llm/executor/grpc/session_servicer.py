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

import array
import asyncio
import bisect
import concurrent.futures
import contextlib
import dataclasses
import importlib
import inspect
import logging
import math
import re
import secrets
import struct
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping, Sequence
from typing import Protocol, SupportsIndex, SupportsInt, TypedDict

import grpc
from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

from . import request_mapper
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
    UnservableGenerationDefault,
    _build_rendezvous_tickets,
    _normalize_optional_dir,
    _resolve_lora_path,
    _validate_http_media_url,
    _validate_media_io_kwargs,
    build_session_limits,
    collect_oov_mm_placeholder_token_ids,
    filter_capabilities_for_minor,
    get_unservable_generation_defaults,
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

# Rendezvous discovery timeout and retry backoff when refreshing off-loop.
_RENDEZVOUS_REFRESH_TIMEOUT_S = 2.0
_RENDEZVOUS_RETRY_BASE_BACKOFF_S = 1.0
_RENDEZVOUS_RETRY_MAX_BACKOFF_S = 30.0

# Bounded grace window for retaining output blobs/SHM after a clean client half-close.
_MAX_CLEAN_HALF_CLOSE_BLOB_GRACE_S = 30.0
_DEFAULT_CLEAN_HALF_CLOSE_BLOB_GRACE_S = 5.0

# Dedicated bounded CUDA IPC import executor & per-session admission defaults.
_DEFAULT_CUDA_IPC_MAX_PENDING = 16
_DEFAULT_CUDA_IPC_BATCH_TIMEOUT_S = 5.0
# Cap on queued real batches carrying CUDA IPC refs per session (each can hold the worker up to
# _DEFAULT_CUDA_IPC_BATCH_TIMEOUT_S); text-only batches are bounded instead by queued request
# count against remaining session in-flight headroom (fallback when max_inflight_requests == 0).
_MAX_PENDING_CUDA_IPC_ADMISSION_BATCHES_PER_SESSION = 4
_DEFAULT_MAX_QUEUED_ADMISSION_REQUESTS = 1024


class _OffloopMapState(TypedDict):
    """Single-owner handoff state between the off-loop CUDA IPC worker and awaiting task."""

    cancelled: bool
    result: MappedRequest | None


@dataclasses.dataclass(slots=True)
class _CompactOverloadedBatch:
    """Compact wire-sized record for an overflow SubmitBatch evaluated at dequeue time."""

    handles: array.array[int]
    has_handle: bytearray
    phases: bytearray
    reason: str


@dataclasses.dataclass(slots=True)
class _QueuedAdmissionEntry:
    """One ordered entry in ``_SessionState._admission_queue``."""

    batch_seq: int
    batch: ProtoMessage | None = None
    compact: _CompactOverloadedBatch | None = None
    has_cuda_ipc: bool = False
    num_requests: int = 0
    real_handles: tuple[int, ...] = ()


def _detect_current_cuda_device() -> int | None:
    """Safely capture the current CUDA device index at servicer startup, or None on CPU-only hosts."""
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except Exception:
        return None
    return None


_KV_TRANSFER_TIMEOUT_RE = re.compile(
    r"(?:^request\s+\d+\s+timed\s+out\b|request\s+timed\s+out\s*\(\s*kv\s+transfer\s*\)|kv\s*(?:cache\s*)?transfer\s+timed?\s*out)",
    re.IGNORECASE,
)
_KV_TRANSFER_FAILED_RE = re.compile(
    r"(?:error\s+in\s+kv\s+cache\s+transfer|disagg\s+kv\s+cache\s+transfer\s+error|kv\s+cache\s+transfer\s+failed)",
    re.IGNORECASE,
)
# Explicit allowlist of engine per-request context/encoder length error patterns.
# Keep narrow so unrelated assertions mentioning max_num_tokens / max_seq_len (e.g. batch-wide
# forward assertions in decoder/inputs.py) still map to ERROR_CODE_INTERNAL.
_ENGINE_CONTEXT_TOO_LONG_PATTERNS: tuple[re.Pattern[str], ...] = (
    # tensorrt_llm/llmapi/llm.py (_check_arguments when chunked prefill is disabled)
    re.compile(r"The prompt length \([^)]+\) should not exceed max_num_tokens \([^)]+\)"),
    # tensorrt_llm/_torch/pyexecutor/py_executor.py (encoder token budget exceeded)
    re.compile(r"The number of encoder tokens \(\d+\) exceeds the limit value \(\d+\)"),
    # tensorrt_llm/_torch/pyexecutor/llm_request.py (initialize_multimodal_encoder_request)
    re.compile(r"Multimodal item requires \d+ encoder tokens, exceeding"),
    # tensorrt_llm/_torch/pyexecutor/llm_request.py (format_multimodal_encoder_output_budget_error)
    re.compile(
        r"Multimodal request(?: \d+)? needs \d+ bytes of resident encoder output "
        r"but the encoder output budget is only \d+ bytes"
    ),
    # tensorrt_llm/_torch/pyexecutor/scheduled_encoder_executor.py (_check_admissible)
    re.compile(r"The request runs \d+ sequences of \d+ tokens in one forward, which exceeds"),
)


def _is_engine_context_too_long_message(message: str) -> bool:
    """Return True only for canonical per-request context/encoder length errors."""
    try:
        from tensorrt_llm.executor.utils import is_context_length_exceeded_message

        if is_context_length_exceeded_message(message):
            return True
    except (ImportError, ModuleNotFoundError):
        pass
    return any(pat.search(message) is not None for pat in _ENGINE_CONTEXT_TOO_LONG_PATTERNS)


def _extract_input_blob_ids(req: ProtoMessage) -> list[int]:
    """Collect distinct positive input ``blob_id``s referenced anywhere inside ``Request``."""
    ids: list[int] = []
    seen: set[int] = set()

    def _record_blob_loc(loc: ProtoMessage | None) -> None:
        if loc is None:
            return
        bid = int(getattr(loc, "blob_id", 0) or 0)
        if bid > 0 and bid not in seen:
            seen.add(bid)
            ids.append(bid)

    def _record_tensor_ref(ref: ProtoMessage | None) -> None:
        if ref is None:
            return
        if ref.WhichOneof("location") == "blob":
            _record_blob_loc(ref.blob)

    if req.HasField("mm"):
        mm = req.mm
        for item in mm.media:
            if item.WhichOneof("source") == "blob":
                _record_blob_loc(item.blob)
        for mi in mm.model_inputs:
            if mi.WhichOneof("value") == "tensor":
                _record_tensor_ref(mi.tensor)
        for emb in mm.embeddings:
            if emb.HasField("tensor"):
                _record_tensor_ref(emb.tensor)

    return ids


def _request_has_cuda_ipc(req: ProtoMessage) -> bool:
    """Return True if any TensorRef inside ``req`` uses ``TENSOR_DELIVERY_CUDA_IPC``."""

    def _is_ipc(ref: ProtoMessage | None) -> bool:
        return ref is not None and ref.WhichOneof("location") == "cuda_ipc"

    if req.HasField("mm"):
        mm = req.mm
        for mi in mm.model_inputs:
            if mi.WhichOneof("value") == "tensor" and _is_ipc(mi.tensor):
                return True
        for emb in mm.embeddings:
            if emb.HasField("tensor") and _is_ipc(emb.tensor):
                return True
    return False


def _extract_request_lora_adapter_id(req: ProtoMessage) -> int | None:
    """Return the integer LoRA adapter_id if ``req`` requests a LoRA adapter, else None."""
    if not req.HasField("lora"):
        return None
    return int(req.lora.adapter_id)


def _extract_blob_id_from_output_tensor(out_tensor: ProtoMessage) -> int | None:
    """Return the ``blob_id`` owned by an ``OutputTensor`` if it points to a blob."""
    if not out_tensor.HasField("ref"):
        return None
    if out_tensor.ref.WhichOneof("location") != "blob":
        return None
    bid = int(out_tensor.ref.blob.blob_id)
    return bid if bid > 0 else None


def _extract_blob_id_from_payload_ref(msg: ProtoMessage) -> int | None:
    """Return the ``blob_id`` owned by a ``PromptLogprobs`` or ``TimeBreakdown`` spilled to blob."""
    if msg.WhichOneof("payload_ref") != "blob":
        return None
    bid = int(msg.blob.blob_id)
    return bid if bid > 0 else None


def _extract_shm_name_from_output_tensor(out_tensor: ProtoMessage) -> str | None:
    """Return the SHM segment name owned by an ``OutputTensor`` if it points to SHM."""
    if not out_tensor.HasField("ref"):
        return None
    if out_tensor.ref.WhichOneof("location") != "shm":
        return None
    name = str(out_tensor.ref.shm.name)
    return name or None


def _extract_shm_name_from_payload_ref(msg: ProtoMessage) -> str | None:
    """Return the SHM segment name owned by a ``PromptLogprobs`` or ``TimeBreakdown`` spilled to SHM."""
    if msg.WhichOneof("payload_ref") != "shm":
        return None
    name = str(msg.shm.name)
    return name or None


def _extract_cuda_ipc_key_from_output_tensor(
    out_tensor: ProtoMessage,
) -> tuple[bytes, bytes, int, int] | None:
    """Return the CUDA IPC identity tuple if ``out_tensor.ref`` carries a ``cuda_ipc`` location."""
    if not out_tensor.HasField("ref") or out_tensor.ref.WhichOneof("location") != "cuda_ipc":
        return None
    ipc = out_tensor.ref.cuda_ipc
    return (bytes(ipc.mem_handle), bytes(ipc.event_handle), int(ipc.offset), int(ipc.size))


def _resolve_engine_request_id(
    result: object | None,
    output: object | None,
    req_state: _InflightRequest,
) -> int:
    """Resolve ``PromptInfo.engine_request_id`` from real engine identifiers (0 when unknown).

    Never falls back to ``result.request_id``, which on ``GenerationResult`` is the
    proxy-assigned client id rather than the engine's internal request id.
    """
    if output is not None:
        out_disagg = getattr(output, "disaggregated_params", None)
        if out_disagg is not None:
            ctx_req_id = getattr(out_disagg, "ctx_request_id", None)
            if isinstance(ctx_req_id, int) and not isinstance(ctx_req_id, bool) and ctx_req_id > 0:
                return int(ctx_req_id)

    if req_state.mapped.phase in (
        pb.common_pb2.PHASE_CONTEXT_ONLY,
        pb.common_pb2.PHASE_GENERATION_ONLY,
    ):
        did = req_state.disagg_request_id
        if did is None and req_state.mapped.disaggregated_params is not None:
            raw_did = getattr(req_state.mapped.disaggregated_params, "disagg_request_id", None)
            if isinstance(raw_did, int) and not isinstance(raw_did, bool) and raw_did > 0:
                did = int(raw_did)
        if did is not None and did > 0:
            return int(did)

    for obj in (output, result):
        if obj is None:
            continue
        for attr in ("engine_request_id", "_engine_request_id"):
            raw_eid = getattr(obj, attr, None)
            if isinstance(raw_eid, int) and not isinstance(raw_eid, bool) and raw_eid > 0:
                return int(raw_eid)

    if req_state.engine_request_id > 0:
        return int(req_state.engine_request_id)
    return 0


def _recompute_effective_max_tokens_for_prompt(
    mapped: MappedRequest,
    prompt_len: int,
    *,
    max_seq_len_counts_whole_sequence: bool = False,
    processor_max_tokens_cap: int | None = None,
) -> tuple[int, bool]:
    """Recompute ``(effective_max_tokens, max_tokens_clamped)`` after MEDIA expansion/processor cap."""
    eff_max = int(mapped.effective_max_tokens)
    clamped = bool(mapped.max_tokens_clamped)
    req_max = getattr(mapped, "requested_max_tokens", None)
    if getattr(mapped, "recompute_effective_max_tokens", False) and prompt_len != len(
        mapped.prompt_tokens
    ):
        derive_fn = getattr(request_mapper, "_derive_effective_max_tokens", None)
        cp_size = int(getattr(mapped, "cp_size_for_max_seq_len", 1) or 1)
        eff_cp = 1 if max_seq_len_counts_whole_sequence else max(1, cp_size)
        max_seq_len = int(getattr(mapped, "max_seq_len", 0) or 0)
        if callable(derive_fn):
            try:
                derived = derive_fn(
                    prompt_len,
                    cp_size=eff_cp,
                    max_seq_len=max_seq_len,
                    req_max_tokens=req_max,
                    max_seq_len_counts_whole_sequence=max_seq_len_counts_whole_sequence,
                )
            except ValueError:
                new_eff = 0
                new_clamped = req_max is not None and int(req_max) > 0
            else:
                if isinstance(derived, tuple) and len(derived) >= 2:
                    new_eff, new_clamped = int(derived[0]), bool(derived[1])
                else:
                    new_eff = int(derived)
                    new_clamped = bool(req_max is not None and new_eff < int(req_max))
        else:
            effective_prompt = prompt_len // eff_cp
            remaining = max(0, max_seq_len - effective_prompt) if max_seq_len > 0 else eff_max
            if req_max is not None:
                req_max_i = int(req_max)
                new_eff = min(req_max_i, remaining) if max_seq_len > 0 else req_max_i
                new_clamped = new_eff < req_max_i
            else:
                new_eff = remaining
                new_clamped = False
        if new_eff < eff_max:
            eff_max = new_eff
            clamped = clamped or new_clamped or (req_max is not None and eff_max < int(req_max))
        elif new_eff == eff_max:
            clamped = clamped or new_clamped
    if (
        processor_max_tokens_cap is not None
        and not isinstance(processor_max_tokens_cap, bool)
        and processor_max_tokens_cap >= 0
    ):
        cap_i = int(processor_max_tokens_cap)
        if cap_i < eff_max:
            eff_max = cap_i
        if req_max is not None and eff_max < int(req_max):
            clamped = True
    return eff_max, clamped


def _classify_post_acceptance_error(
    message: str,
    *,
    phase: int,
    exc: BaseException | None = None,
) -> tuple[int, int, str]:
    """Classify post-acceptance error text/exception into ``(ErrorCode, RetryScope, message)``."""
    msg = str(message)
    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        if _KV_TRANSFER_TIMEOUT_RE.search(msg):
            return (
                pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT,
                pb.common_pb2.RETRY_SCOPE_FROM_PREFILL,
                msg,
            )
        if _KV_TRANSFER_FAILED_RE.search(msg):
            return (
                pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
                pb.common_pb2.RETRY_SCOPE_FROM_PREFILL,
                msg,
            )
    if _is_engine_context_too_long_message(msg):
        scope = (
            pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY
            else pb.common_pb2.RETRY_SCOPE_NONE
        )
        return pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG, scope, msg
    if (
        msg.startswith("Failed to load LoRA adapter")
        or "failed to load lora adapter" in msg.lower()
    ):
        scope = (
            pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY
            else pb.common_pb2.RETRY_SCOPE_NONE
        )
        return pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED, scope, msg
    if exc is not None and _matches_optional_error(
        exc, "tensorrt_llm.inputs.media_io", "MediaFetchError"
    ):
        return (
            pb.common_pb2.ERROR_CODE_INTERNAL,
            _submit_retry_scope_for_phase(phase),
            "Failed to fetch media URL",
        )
    return pb.common_pb2.ERROR_CODE_INTERNAL, _submit_retry_scope_for_phase(phase), msg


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
    lora_adapter_id: int | None = None
    lora_ref_released: bool = False
    pinned_input_blob_ids: list[int] = dataclasses.field(default_factory=list)
    first_row_sent: set[int] = dataclasses.field(default_factory=set)
    prompt_info_sent: bool = False
    finished_seqs: set[int] = dataclasses.field(default_factory=set)
    last_prompt_len: int = 0
    last_completion_counts: dict[int, int] = dataclasses.field(default_factory=dict)
    last_cached_tokens: int = 0
    last_decoding_iter: int = 0
    last_avg_decoded_tokens_per_iter: float = 0.0
    processor_max_tokens_cap: int | None = None
    last_token_ns: int | None = None
    last_token_engine_ts_us: int | None = None


def _extract_engine_last_token_ts_us(outputs: Sequence[object]) -> int | None:
    """Extract the latest positive ``timing_metrics.last_token_time`` (microseconds) across outputs."""
    latest_us: int | None = None
    for out_obj in outputs:
        rpm = getattr(out_obj, "request_perf_metrics", None)
        tm = getattr(rpm, "timing_metrics", None) if rpm is not None else None
        if tm is None:
            continue
        raw = getattr(tm, "last_token_time", None)
        if raw is None or isinstance(raw, bool):
            continue
        ts_us: int | None = None
        if isinstance(raw, float):
            if math.isfinite(raw) and raw > 0.0:
                ts_us = int(round(raw * 1_000_000.0))
        elif isinstance(raw, int):
            if raw > 0:
                ts_us = int(raw)
        else:
            total_seconds = getattr(raw, "total_seconds", None)
            if callable(total_seconds):
                sec = float(total_seconds())
                if math.isfinite(sec) and sec > 0.0:
                    ts_us = int(round(sec * 1_000_000.0))
        if ts_us is not None and ts_us > 0 and (latest_us is None or ts_us > latest_us):
            latest_us = ts_us
    return latest_us


@dataclasses.dataclass(slots=True)
class _HandleTerminalContext:
    """Compact per-handle terminal snapshot retained while rows remain queued in outbox."""

    phase: int
    expected_seqs: int
    engine_request_id: int
    effective_max_tokens: int
    max_tokens_clamped: bool
    prompt_tokens: int
    completion_counts: dict[int, int]
    cached_tokens: int
    decoding_iter: int
    avg_decoded_tokens_per_iter: float
    first_row_sent: set[int]
    prompt_info_sent: bool
    finished_seqs: set[int]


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
            has_more=True,
        )
        piece_bytes = piece.ByteSize()
        added = 0
        while step_idx < len(all_steps):
            st = all_steps[step_idx]
            st_size = st.ByteSize() + 4
            if added > 0 and piece_bytes + st_size > budget:
                break
            piece.steps.append(st)
            piece_bytes += st_size
            step_idx += 1
            added += 1
        while chunk_idx < len(all_chunks):
            ch = all_chunks[chunk_idx]
            ch_size = ch.ByteSize() + 4
            if added > 0 and piece_bytes + ch_size > budget:
                break
            piece.ctx_chunks.append(ch)
            piece_bytes += ch_size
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


def _split_time_breakdown_from_row(
    row: wire_codec.FrameRow,
    *,
    max_bytes: int,
    blob_store: BlobStore,
    session_id: int,
    preferred_deliveries: tuple[int, ...],
    frame_seq: int = 1,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    server_message: bool = False,
) -> tuple[list[wire_codec.FrameRow], wire_codec.FrameRow] | None:
    """Split an oversized ``FinalInfo.time_breakdown`` off ``row`` into continuation rows.

    Follows ``output.proto:359-366``: earlier pieces carry ``has_more=True`` on non-SEQ_FINAL
    rows (with ``steps_offset`` / ``ctx_chunks_offset``) and the last piece stays on ``row``
    with ``has_more=False`` (or is spilled to SHM / Blob when negotiated).
    """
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
    if not orig_extra.HasField("final_info") or not orig_extra.final_info.HasField(
        "time_breakdown"
    ):
        return None
    tb = orig_extra.final_info.time_breakdown
    if tb.WhichOneof("payload_ref") is not None:
        return None
    total_entries = len(tb.steps) + len(tb.ctx_chunks)
    if total_entries == 0:
        return None

    # Compute the row size without time_breakdown so we know how much room remains for the final piece.
    tb_copy = pb.output_pb2.TimeBreakdown()
    tb_copy.CopyFrom(tb)
    orig_extra.final_info.ClearField("time_breakdown")
    if tb_copy.ByteSize() <= 16:
        return None

    base_steps_offset = int(tb_copy.steps_offset)
    base_chunks_offset = int(tb_copy.ctx_chunks_offset)
    all_steps = list(tb_copy.steps)
    all_chunks = list(tb_copy.ctx_chunks)
    has_cgf = tb_copy.HasField("ctx_gpu_forward_ms")
    has_cgs = tb_copy.HasField("ctx_gpu_sample_ms")

    # Pre-check the minimal tail shape ONCE before spilling or splitting: if the row with an empty
    # final TimeBreakdown at the final offsets already exceeds max_bytes, splitting or spilling
    # TimeBreakdown cannot make the tail fit. Return None immediately so the caller proceeds
    # directly to streaming token split or per-sequence ERROR SEQ_FINAL without emitting orphaned
    # has_more=True continuation pieces or leaking spilled SHM/Blob allocations.
    minimal_tb = pb.output_pb2.TimeBreakdown(
        steps_offset=base_steps_offset + len(all_steps),
        ctx_chunks_offset=base_chunks_offset + len(all_chunks),
        has_more=False,
    )
    if has_cgf:
        minimal_tb.ctx_gpu_forward_ms = tb_copy.ctx_gpu_forward_ms
    if has_cgs:
        minimal_tb.ctx_gpu_sample_ms = tb_copy.ctx_gpu_sample_ms
    minimal_extra = pb.output_pb2.RowExtra()
    minimal_extra.CopyFrom(orig_extra)
    minimal_extra.final_info.time_breakdown.CopyFrom(minimal_tb)
    minimal_tail_row = dataclasses.replace(
        row,
        row_flags=row.row_flags & ~wire_codec.ROW_FLAG_FIRST_ROW,
        extra=minimal_extra,
    )

    def _measure_single_row_bytes(candidate: wire_codec.FrameRow) -> int:
        if server_message:
            return len(
                wire_codec.encode_frame_bytes(
                    [candidate],
                    frame_seq=frame_seq,
                    iter_first=iter_first,
                    iter_last=iter_last,
                    emit_time_ns=emit_time_ns,
                    server_message=True,
                )
            )
        return wire_codec.encode_frame(
            [candidate],
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            emit_time_ns=emit_time_ns,
        ).ByteSize()

    minimal_tail_bytes = _measure_single_row_bytes(minimal_tail_row)
    if minimal_tail_bytes > max_bytes:
        return None

    # First try out-of-band spill if negotiated and the encoded spilled tail actually fits
    # within max_bytes. A spill reference adds 20-60 B over an empty inline TimeBreakdown, so
    # if the spilled row still exceeds max_bytes, release the allocation and fall through to
    # continuation splitting (whose tail has the pre-checked minimal shape).
    raw = tb_copy.SerializeToString()
    for delivery in preferred_deliveries:
        if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
            try:
                shm_loc = blob_store.put_shm_bytes(
                    session_id,
                    raw,
                    handle=row.handle,
                    quota_error_label="TimeBreakdown SHM",
                )
            except (BlobQuotaExceededError, TensorDeliveryError, OSError):
                continue
            spilled_tb = pb.output_pb2.TimeBreakdown(shm=shm_loc)
            if spilled_tb.ByteSize() < tb_copy.ByteSize():
                orig_extra.final_info.time_breakdown.CopyFrom(spilled_tb)
                new_tail = dataclasses.replace(row, extra=orig_extra)
                if _measure_single_row_bytes(new_tail) <= max_bytes:
                    return [], new_tail
                orig_extra.final_info.ClearField("time_breakdown")
            blob_store.release_shm_names(session_id, [str(shm_loc.name)])
        elif delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
            try:
                blob_loc = blob_store.put_blob(session_id, raw, handle=row.handle)
            except (BlobQuotaExceededError, TensorDeliveryError):
                continue
            spilled_tb = pb.output_pb2.TimeBreakdown(blob=blob_loc)
            if spilled_tb.ByteSize() < tb_copy.ByteSize():
                orig_extra.final_info.time_breakdown.CopyFrom(spilled_tb)
                new_tail = dataclasses.replace(row, extra=orig_extra)
                if _measure_single_row_bytes(new_tail) <= max_bytes:
                    return [], new_tail
                orig_extra.final_info.ClearField("time_breakdown")
            blob_store.release_blob_ids(session_id, [int(blob_loc.blob_id)])

    # Continuation splitting: keep each continuation piece comfortably below max_bytes and move
    # entries ahead of the final row so the final row carries at most what fits in its remaining budget.
    cont_budget = max(128, int(max_bytes * 0.75) - _FRAME_HEADER_OVERHEAD_BYTES - 96)
    final_budget = max(0, max_bytes - minimal_tail_bytes - 32)

    # Decide how many entries remain on the final piece (0 if minimal tail leaves no room).
    tail_steps: list[ProtoMessage] = []
    tail_chunks: list[ProtoMessage] = []
    if final_budget > 0:
        acc_final = 16
        for ch in reversed(all_chunks):
            sz = ch.ByteSize() + 4
            if acc_final + sz > final_budget:
                break
            tail_chunks.append(ch)
            acc_final += sz
        tail_chunks.reverse()
        if len(tail_chunks) == len(all_chunks):
            for st in reversed(all_steps):
                sz = st.ByteSize() + 4
                if acc_final + sz > final_budget:
                    break
                tail_steps.append(st)
                acc_final += sz
            tail_steps.reverse()

    prefix_steps = all_steps[: len(all_steps) - len(tail_steps)]
    prefix_chunks = all_chunks[: len(all_chunks) - len(tail_chunks)]
    if not prefix_steps and not prefix_chunks:
        # Force at least half the entries into a prefix continuation piece if > 1 entry exists,
        # or move the single entry into a prefix piece so the final row shrinks.
        if all_steps:
            move_n = max(1, len(all_steps) // 2)
            prefix_steps = all_steps[:move_n]
            tail_steps = all_steps[move_n:]
            prefix_chunks = []
            tail_chunks = all_chunks
        else:
            move_n = max(1, len(all_chunks) // 2)
            prefix_chunks = all_chunks[:move_n]
            tail_chunks = all_chunks[move_n:]

    cont_rows: list[wire_codec.FrameRow] = []
    s_idx = 0
    c_idx = 0
    while s_idx < len(prefix_steps) or c_idx < len(prefix_chunks):
        piece = pb.output_pb2.TimeBreakdown(
            steps_offset=base_steps_offset + s_idx,
            ctx_chunks_offset=base_chunks_offset + c_idx,
            has_more=True,
        )
        piece_bytes = piece.ByteSize()
        added = 0
        while s_idx < len(prefix_steps):
            st = prefix_steps[s_idx]
            st_size = st.ByteSize() + 4
            if added > 0 and piece_bytes + st_size > cont_budget:
                break
            piece.steps.append(st)
            piece_bytes += st_size
            s_idx += 1
            added += 1
        while c_idx < len(prefix_chunks):
            ch = prefix_chunks[c_idx]
            ch_size = ch.ByteSize() + 4
            if added > 0 and piece_bytes + ch_size > cont_budget:
                break
            piece.ctx_chunks.append(ch)
            piece_bytes += ch_size
            c_idx += 1
            added += 1
        cont_rows.append(
            wire_codec.FrameRow(
                handle=row.handle,
                seq=row.seq,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(time_breakdown=piece)
                ),
            )
        )

    final_tb = pb.output_pb2.TimeBreakdown(
        steps=tail_steps,
        ctx_chunks=tail_chunks,
        steps_offset=base_steps_offset + len(prefix_steps),
        ctx_chunks_offset=base_chunks_offset + len(prefix_chunks),
        has_more=False,
    )
    if has_cgf:
        final_tb.ctx_gpu_forward_ms = tb_copy.ctx_gpu_forward_ms
    if has_cgs:
        final_tb.ctx_gpu_sample_ms = tb_copy.ctx_gpu_sample_ms
    orig_extra.final_info.time_breakdown.CopyFrom(final_tb)
    tail_flags = row.row_flags
    if cont_rows and (tail_flags & wire_codec.ROW_FLAG_FIRST_ROW):
        cont_rows[0] = dataclasses.replace(
            cont_rows[0],
            row_flags=cont_rows[0].row_flags | wire_codec.ROW_FLAG_FIRST_ROW,
        )
        tail_flags &= ~wire_codec.ROW_FLAG_FIRST_ROW
    tail_row = dataclasses.replace(row, row_flags=tail_flags, extra=orig_extra)
    return cont_rows, tail_row


def _extract_row_output_allocs(
    row: wire_codec.FrameRow,
) -> tuple[list[int], list[str], list[tuple[bytes, bytes, int, int]]]:
    """Extract all output blob IDs, SHM names, and CUDA IPC keys referenced by ``row.extra``."""
    blob_ids: list[int] = []
    shm_names: list[str] = []
    ipc_keys: list[tuple[bytes, bytes, int, int]] = []
    if row.extra is None:
        return blob_ids, shm_names, ipc_keys
    if isinstance(row.extra, (bytes, bytearray, memoryview)):
        extra_msg = pb.output_pb2.RowExtra()
        try:
            extra_msg.ParseFromString(bytes(row.extra))
        except (DecodeError, TypeError, ValueError):
            return blob_ids, shm_names, ipc_keys
    else:
        extra_msg = row.extra

    def _collect_tensor(out_t: ProtoMessage) -> None:
        bid = _extract_blob_id_from_output_tensor(out_t)
        if bid is not None:
            blob_ids.append(bid)
        shm_name = _extract_shm_name_from_output_tensor(out_t)
        if shm_name is not None:
            shm_names.append(shm_name)
        ipc_key = _extract_cuda_ipc_key_from_output_tensor(out_t)
        if ipc_key is not None:
            ipc_keys.append(ipc_key)

    def _collect_payload_ref(msg: ProtoMessage) -> None:
        bid = _extract_blob_id_from_payload_ref(msg)
        if bid is not None:
            blob_ids.append(bid)
        shm_name = _extract_shm_name_from_payload_ref(msg)
        if shm_name is not None:
            shm_names.append(shm_name)

    for out_t in extra_msg.tensors:
        _collect_tensor(out_t)
    if extra_msg.HasField("prompt_info"):
        for out_t in extra_msg.prompt_info.tensors:
            _collect_tensor(out_t)
        if extra_msg.prompt_info.HasField("prompt_logprobs"):
            _collect_payload_ref(extra_msg.prompt_info.prompt_logprobs)
    if extra_msg.HasField("final_info"):
        for out_t in extra_msg.final_info.tensors:
            _collect_tensor(out_t)
        if extra_msg.final_info.HasField("time_breakdown"):
            _collect_payload_ref(extra_msg.final_info.time_breakdown)
    return blob_ids, shm_names, ipc_keys


def _make_oversized_row_error_row(
    row: wire_codec.FrameRow,
    *,
    actual_bytes: int,
    max_frame_bytes: int,
    retry_scope: int = pb.common_pb2.RETRY_SCOPE_NONE,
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
            retry_scope=retry_scope,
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


def _tensor_shape_dims(tensor: object) -> list[int] | None:
    """Return integer shape dimensions for a tensor or raw-tensor dict, else None."""
    if isinstance(tensor, dict) and "shape" in tensor:
        shape = tensor["shape"]
        if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
            return [int(d) for d in shape]
        return None
    shape_attr = getattr(tensor, "shape", None)
    if shape_attr is not None:
        return [int(d) for d in shape_attr]
    return None


def _slice_tensor_axis0(tensor: object, limit: int) -> object:
    """Return ``tensor[:limit]`` along axis 0 for tensors or raw-tensor dicts."""
    if limit < 0:
        return tensor
    dims = _tensor_shape_dims(tensor)
    if dims is None or len(dims) < 2 or dims[0] <= limit:
        return tensor
    if isinstance(tensor, dict) and "raw_bytes" in tensor:
        rows = dims[0]
        raw = bytes(tensor["raw_bytes"])
        if rows > 0 and len(raw) % rows == 0:
            row_bytes = len(raw) // rows
            return {
                "dtype": int(tensor["dtype"]),
                "shape": [limit, *dims[1:]],
                "raw_bytes": raw[: limit * row_bytes],
            }
        return tensor
    dt, shape, raw = wire_codec.tensor_to_raw_bytes(tensor)
    if len(shape) >= 2 and shape[0] > limit and len(raw) % shape[0] == 0:
        row_bytes = len(raw) // shape[0]
        return {
            "dtype": dt,
            "shape": [limit, *shape[1:]],
            "raw_bytes": raw[: limit * row_bytes],
        }
    return tensor


def _slice_additional_gen_for_beam(
    tensor: object,
    *,
    seq_idx: int,
    beam_width: int,
    max_rows: int | None,
) -> object:
    """Slice beam axis (axis 1) for a beam request's additional generation output and trim axis 0.

    ``HandleAdditionalOutputs`` packs per-token additional generation outputs with shape
    ``[steps, beam_width, ...]`` and ``GenerationResult`` attaches that full block to every
    beam's ``CompletionOutput``. For beam requests, select ``[:, seq_idx, ...]`` when axis 1
    matches ``beam_width`` (leaving 2D ``[steps, hidden]`` tensors untouched), and trim axis 0
    to ``max_rows`` so early-finished beams do not ship rows beyond their ``token_range``.
    """
    if tensor is None:
        return None
    dims = _tensor_shape_dims(tensor)
    if dims is None:
        return tensor
    result = tensor
    if beam_width > 1 and len(dims) >= 3 and dims[1] == beam_width and 0 <= seq_idx < beam_width:
        steps = dims[0]
        if isinstance(result, dict) and "raw_bytes" in result:
            raw = bytes(result["raw_bytes"])
            total_slots = steps * beam_width
            if total_slots > 0 and len(raw) % total_slots == 0:
                slot_bytes = len(raw) // total_slots
                beam_stride = beam_width * slot_bytes
                parts = [
                    raw[
                        step * beam_stride + seq_idx * slot_bytes : step * beam_stride
                        + (seq_idx + 1) * slot_bytes
                    ]
                    for step in range(steps)
                ]
                result = {
                    "dtype": int(result["dtype"]),
                    "shape": [steps, *dims[2:]],
                    "raw_bytes": b"".join(parts),
                }
        else:
            dt, shape, raw = wire_codec.tensor_to_raw_bytes(result)
            total_slots = shape[0] * beam_width
            if (
                len(shape) >= 3
                and shape[1] == beam_width
                and total_slots > 0
                and len(raw) % total_slots == 0
            ):
                slot_bytes = len(raw) // total_slots
                beam_stride = beam_width * slot_bytes
                parts = [
                    raw[
                        step * beam_stride + seq_idx * slot_bytes : step * beam_stride
                        + (seq_idx + 1) * slot_bytes
                    ]
                    for step in range(shape[0])
                ]
                result = {
                    "dtype": dt,
                    "shape": [shape[0], *shape[2:]],
                    "raw_bytes": b"".join(parts),
                }
    if max_rows is not None and max_rows >= 0:
        result = _slice_tensor_axis0(result, max_rows)
    return result


def _resolve_non_streaming_gen_token_range(
    *,
    phase: int,
    is_beam: bool,
    comp_tokens: int,
    tensor_rows: int | None,
    is_additional_generation: bool = False,
) -> tuple[int, int]:
    """Compute ``(token_begin, token_end)`` for non-streaming generation tensors (TR2-05).

    On ``PHASE_GENERATION_ONLY``, token 0 is produced by the context leg:
      - ``PyExecutor`` prepends ``first_gen_logits`` only when ``beam_width == 1`` and the
        handoff carried ``first_gen_logits`` (giving ``rows == comp_tokens`` -> ``[0, comp_tokens)``);
        otherwise ``rows == comp_tokens - 1`` -> ``[1, comp_tokens)``.
      - For ``beam_width > 1`` on ``PHASE_GENERATION_ONLY``, ``PyExecutor`` never prepends
        first-token logits or additional outputs, so token_range starts at 1 (``[1, comp_tokens)``).
      - ``PyExecutor`` never prepends ``additional_generation_outputs`` from prefill, while a
        generation-first leg sampling its own first token yields ``rows == comp_tokens``.
    """
    if phase != pb.common_pb2.PHASE_GENERATION_ONLY:
        return 0, comp_tokens
    if comp_tokens <= 0:
        return 0, 0
    if is_beam:
        return 1, max(1, comp_tokens)
    if tensor_rows is not None:
        if tensor_rows == comp_tokens:
            return 0, comp_tokens
        if tensor_rows == comp_tokens - 1:
            return 1, comp_tokens
    if is_additional_generation and comp_tokens > 1:
        return 1, comp_tokens
    return 0, comp_tokens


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


class _MediaFetchTransientError(RuntimeError):
    """Raised when remote media fetching fails transiently (retryable phase scope, INTERNAL)."""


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
    first_row_sent: set[int] | None = None,
    prompt_info_sent: bool = True,
    engine_request_id: int = 0,
    effective_max_tokens: int = 0,
    max_tokens_clamped: bool = False,
    expanded_prompt_tokens: Sequence[int] | None = None,
) -> list[wire_codec.FrameRow]:
    """Synthesize per-unfinished-sequence terminal rows without duplicating ``SEQ_FINAL``."""
    remaining_seqs = _unfinished_seq_indices(expected_seqs, finished_seqs)
    if not remaining_seqs:
        return []
    out_rows: list[wire_codec.FrameRow] = []
    sent_prompt_info = prompt_info_sent
    for idx_s, s_idx in enumerate(remaining_seqs):
        finished_seqs.add(s_idx)
        is_last = idx_s == len(remaining_seqs) - 1
        r_flags = wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_HAS_EXTRA
        if is_last:
            r_flags |= wire_codec.ROW_FLAG_REQUEST_DONE
        if first_row_sent is not None and s_idx not in first_row_sent:
            first_row_sent.add(s_idx)
            r_flags |= wire_codec.ROW_FLAG_FIRST_ROW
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
        if s_idx == 0 and not sent_prompt_info:
            sent_prompt_info = True
            pi_msg = pb.output_pb2.PromptInfo(
                engine_request_id=engine_request_id,
                prompt_len=prompt_tokens,
                max_tokens=effective_max_tokens,
                max_tokens_clamped=max_tokens_clamped,
            )
            if expanded_prompt_tokens:
                pi_msg.expanded_prompt_tokens.extend(int(t) for t in expanded_prompt_tokens)
            row_extra.prompt_info.CopyFrom(pi_msg)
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
            merged_for_validation: dict[str, object] = {}
            mod_pref = prefs.get(mod)
            if isinstance(mod_pref, Mapping):
                merged_for_validation.update(mod_pref)
            merged_for_validation.update(mod_ovr)
            if merged_for_validation:
                try:
                    _validate_media_io_kwargs({mod: merged_for_validation})
                except ValueError as exc:
                    raise _MediaDecodeClientError(str(exc)) from exc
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
                logger.warning("Transient %s media URL fetch error: %s", mod, exc)
                raise _MediaFetchTransientError(f"Failed to fetch {mod} media URL") from exc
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
        # Non-streaming handles currently alive until their REQUEST_DONE row is committed/dropped
        # (TR2-03: protocol v1.1 forbids splitting non-streaming rows across multiple token rows).
        self._non_streaming_handles: set[int] = set()
        # Compact terminal context for handles that still have rows in the outbox (TR2-04: allows
        # per-sequence ERROR SEQ_FINAL synthesis even after _run_request has left sess.inflight).
        self._handle_terminal_ctx: dict[int, _HandleTerminalContext] = {}
        # Committed wire-delivery state per handle (updated only when a Frame is actually committed
        # by pop_next_server_message* so dropped outbox rows never count as delivered).
        self._delivered_first_row_seqs: dict[int, set[int]] = {}
        self._delivered_finished_seqs: dict[int, set[int]] = {}
        self._delivered_prompt_info_handles: set[int] = set()
        # Handles terminated by the frame serializer (e.g. unsplittable oversized row);
        # any subsequent queued rows for these handles are dropped so REQUEST_DONE is never duplicated.
        self._aborted_oversized_handles: set[int] = set()
        # Handoff keys extracted from oversized CONTEXT_DONE rows discarded during frame shrinking,
        # scheduled for asynchronous backend release and drained on disconnect if still pending.
        self._discarded_handoff_keys: list[tuple[str, int]] = []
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
        self.slow_consumer_event = asyncio.Event()
        self.watchdog_closed = False
        self._stall_since: float | None = None
        # Sticky flag set whenever an out-of-band output (blob / SHM / CUDA IPC) is committed
        # on this session; replaces unbounded per-session id sets (TR2-01).
        self.produced_out_of_band_outputs: bool = False
        # Per-session cancel Event set on teardown / stop so off-loop CUDA IPC event polls abort.
        self.cuda_ipc_cancel_event = threading.Event()
        # Per-session ordered background admission queue/task for SubmitBatches when CUDA IPC
        # off-loop mapping is active, keeping _reader unblocked for CancelBatch/Progress/intake credit.
        # Real batches are bounded by queued CUDA IPC batch count and queued request count;
        # batches beyond either cap are stored as wire-sized ``_CompactOverloadedBatch`` entries
        # and evaluated with the same per-request checks in strict arrival order at dequeue time.
        self._admission_queue: deque[_QueuedAdmissionEntry] = deque()
        self._admission_queued_cuda_ipc_batches: int = 0
        self._admission_queued_requests: int = 0
        self._admission_task: asyncio.Task[None] | None = None
        self._admission_active: bool = False
        # Handles belonging to queued or currently-admitting real batches mapped to their pending
        # CancelBatch reason (None until cancelled), paired with per-handle reference counts so
        # unknown cancel handles are a strict zero-allocation no-op and duplicate handles across
        # queued real batches stay tracked accurately.
        self._pending_cancel_handles: dict[int, int | None] = {}
        self._pending_admission_handle_counts: dict[int, int] = {}
        self._pending_cancel_all_reason: int | None = None
        self._pending_cancel_all_batch_seq: int = 0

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
            self.slow_consumer_event.set()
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
                self.slow_consumer_event.set()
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

    def _record_handle_terminal_context(
        self,
        req_state: _InflightRequest,
        *,
        expected_seqs: int,
        prompt_tokens: int,
        completion_counts: Mapping[int, int],
        cached_tokens: int,
        decoding_iter: int,
        avg_decoded_tokens_per_iter: float,
        engine_request_id: int,
        effective_max_tokens: int,
        max_tokens_clamped: bool,
    ) -> None:
        """Record/update compact per-handle terminal metadata for outbox oversized-row recovery."""
        handle = req_state.handle
        delivered_first = set(self._delivered_first_row_seqs.get(handle, ()))
        delivered_finished = set(self._delivered_finished_seqs.get(handle, ()))
        self._handle_terminal_ctx[handle] = _HandleTerminalContext(
            phase=int(req_state.mapped.phase),
            expected_seqs=max(1, int(expected_seqs)),
            engine_request_id=int(engine_request_id),
            effective_max_tokens=int(effective_max_tokens),
            max_tokens_clamped=bool(max_tokens_clamped),
            prompt_tokens=int(prompt_tokens),
            completion_counts=dict(completion_counts),
            cached_tokens=int(cached_tokens),
            decoding_iter=int(decoding_iter),
            avg_decoded_tokens_per_iter=float(avg_decoded_tokens_per_iter),
            first_row_sent=delivered_first,
            prompt_info_sent=(handle in self._delivered_prompt_info_handles),
            finished_seqs=delivered_finished,
        )

    def _prune_handle_delivery_state(self, handle: int) -> None:
        """Clear per-handle serializer tracking once REQUEST_DONE is committed or handle dropped."""
        self._non_streaming_handles.discard(handle)
        self._handle_terminal_ctx.pop(handle, None)
        self._delivered_first_row_seqs.pop(handle, None)
        self._delivered_finished_seqs.pop(handle, None)
        self._delivered_prompt_info_handles.discard(handle)

    def _commit_emitted_rows(self, rows: Sequence[wire_codec.FrameRow]) -> None:
        """Advance committed per-handle delivery state after a Frame is finalized for transmission."""
        for row in rows:
            h = row.handle
            if row.row_flags & wire_codec.ROW_FLAG_FIRST_ROW:
                self._delivered_first_row_seqs.setdefault(h, set()).add(row.seq)
                ctx = self._handle_terminal_ctx.get(h)
                if ctx is not None:
                    ctx.first_row_sent.add(row.seq)
                if row.seq == 0 and row.extra is not None:
                    has_pi = False
                    if isinstance(row.extra, (bytes, bytearray, memoryview)):
                        extra_msg = pb.output_pb2.RowExtra()
                        try:
                            extra_msg.ParseFromString(bytes(row.extra))
                            has_pi = extra_msg.HasField("prompt_info")
                        except (DecodeError, TypeError, ValueError):
                            has_pi = False
                    else:
                        has_pi = row.extra.HasField("prompt_info")
                    if has_pi:
                        self._delivered_prompt_info_handles.add(h)
                        if ctx is not None:
                            ctx.prompt_info_sent = True
            if row.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL:
                self._delivered_finished_seqs.setdefault(h, set()).add(row.seq)
                ctx = self._handle_terminal_ctx.get(h)
                if ctx is not None:
                    ctx.finished_seqs.add(row.seq)
            if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                self._prune_handle_delivery_state(h)

    def _release_dropped_row_output_allocs(
        self, dropped_rows: Sequence[wire_codec.FrameRow]
    ) -> None:
        """Release output blobs / SHM segments / CUDA IPC records referenced by dropped rows."""
        blob_ids: list[int] = []
        shm_names: list[str] = []
        ipc_keys: list[tuple[bytes, bytes, int, int]] = []
        for row in dropped_rows:
            r_blobs, r_shms, r_ipcs = _extract_row_output_allocs(row)
            blob_ids.extend(r_blobs)
            shm_names.extend(r_shms)
            ipc_keys.extend(r_ipcs)
        if blob_ids:
            self.servicer._blob_store.release_blob_ids(
                self.session_id, list(dict.fromkeys(blob_ids))
            )
        if shm_names:
            release_shm_fn = getattr(self.servicer._blob_store, "release_shm_names", None)
            if callable(release_shm_fn):
                release_shm_fn(self.session_id, list(dict.fromkeys(shm_names)))
        if ipc_keys:
            release_ipc_fn = getattr(self.servicer._blob_store, "release_cuda_ipc_keys", None)
            if callable(release_ipc_fn):
                release_ipc_fn(self.session_id, list(dict.fromkeys(ipc_keys)))

    def _drop_queued_rows_for_handle(self, handle: int) -> list[wire_codec.FrameRow]:
        """Remove queued rows belonging to ``handle`` from ``self.outbox`` and return them."""
        if not self.outbox:
            return []
        dropped_rows: list[wire_codec.FrameRow] = []
        new_outbox: deque[_OutboxItem] = deque()
        new_bytes = 0
        new_rows_count = 0
        new_notice_count = 0
        for item in self.outbox:
            if item.kind == "rows":
                assert isinstance(item.payload, list)
                kept: list[wire_codec.FrameRow] = []
                for r in item.payload:
                    if r.handle == handle:
                        dropped_rows.append(r)
                    else:
                        kept.append(r)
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
        return dropped_rows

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
                    if item.iter_no > 0:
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
                            # TR2-03: never token-split rows of a non-streaming handle (protocol v1.1
                            # guarantees a single token row on SEQ_FINAL for non-streaming requests).
                            if r.handle not in self._non_streaming_handles:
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
                if head.iter_no > 0:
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
        frame_seq: int = 1,
        emit_time_ns: int = 0,
        server_message: bool = False,
    ) -> _FramePayloadParts | ProtoMessage:
        """Reduce an encoded frame exceeding ``max_bytes`` while preserving wire order.

        Returns either a smaller ``_FramePayloadParts`` to re-encode (re-queuing the
        remainder at the front of ``self.outbox``) or a standalone control ``ServerMessage``
        when leading control items must be emitted ahead of rows.
        """
        # 1. Shed piggybacked control items first when rows are present or multiple control items exist.
        total_ctrl = len(payload.acks) + len(payload.iter_stats) + len(payload.lora_deltas)
        if (payload.rows and total_ctrl > 0) or total_ctrl > 1:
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

        # 3. Single row exceeds max_bytes:
        #    (a) split PromptInfo off into a dedicated FIRST_ROW (preserves streaming tensors/logprobs),
        #    (b) split oversized FinalInfo.time_breakdown into continuation rows (output.proto:359-366),
        #    (c) for streaming handles only, split tokens across rows (TR2-03 keeps non-streaming one-row),
        #    (d) else abort the handle and emit per-unfinished-sequence ERROR SEQ_FINAL rows (TR2-04).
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
            tb_split = _split_time_breakdown_from_row(
                single,
                max_bytes=max_bytes,
                blob_store=self.servicer._blob_store,
                session_id=self.session_id,
                preferred_deliveries=self.preferred_deliveries,
                frame_seq=frame_seq,
                iter_first=payload.iter_first,
                iter_last=payload.iter_last,
                emit_time_ns=emit_time_ns,
                server_message=server_message,
            )
            if tb_split is not None:
                cont_tb_rows, tail_r = tb_split
                if cont_tb_rows:
                    self._requeue_frame_payload_remainder(
                        rows=[*cont_tb_rows[1:], tail_r],
                        iter_last=payload.iter_last,
                    )
                    return _FramePayloadParts(
                        rows=[cont_tb_rows[0]],
                        iter_first=payload.iter_first,
                        iter_last=payload.iter_last,
                        acks=[],
                        iter_stats=[],
                        lora_deltas=[],
                    )
                # TimeBreakdown was spilled out-of-band (SHM / Blob); mark sticky flag & re-encode.
                self.produced_out_of_band_outputs = True
                return _FramePayloadParts(
                    rows=[tail_r],
                    iter_first=payload.iter_first,
                    iter_last=payload.iter_last,
                    acks=[],
                    iter_stats=[],
                    lora_deltas=[],
                )
            if single.handle not in self._non_streaming_handles:
                split = _split_oversized_row_once(single, max_bytes=max_bytes, force_split=True)
                if split is not None:
                    head_r, tail_r = split
                    self._requeue_frame_payload_remainder(
                        rows=[tail_r], iter_last=payload.iter_last
                    )
                    return _FramePayloadParts(
                        rows=[head_r],
                        iter_first=payload.iter_first,
                        iter_last=payload.iter_last,
                        acks=[],
                        iter_stats=[],
                        lora_deltas=[],
                    )
            # Last resort (TR2-04): drop all remaining queued sibling rows of this handle, release
            # their KV handoffs and out-of-band output allocations, abort any still-live engine
            # request, and synthesize per-sequence ERROR SEQ_FINAL rows with FinalInfo (plus
            # FIRST_ROW + minimal PromptInfo where needed) for every unfinished sequence.
            default_inst = (
                self.capabilities.disagg.instance_id if self.capabilities.HasField("disagg") else ""
            )
            self._aborted_oversized_handles.add(single.handle)
            dropped_siblings = self._drop_queued_rows_for_handle(single.handle)
            all_dropped = (single, *dropped_siblings)
            self._release_dropped_row_output_allocs(all_dropped)
            collected_discarded = False
            for dropped_row in all_dropped:
                discarded_key = self.servicer._extract_row_handoff_key(dropped_row, default_inst)
                if discarded_key is not None and discarded_key not in self._discarded_handoff_keys:
                    self._discarded_handoff_keys.append(discarded_key)
                    collected_discarded = True
            if collected_discarded:
                self.servicer._schedule_discarded_handoff_release(self)

            req_state = self.inflight.get(single.handle)
            term_ctx = self._handle_terminal_ctx.get(single.handle)
            if req_state is not None:
                req_state.terminal_emitted = True
                _abort_engine_handle(req_state.engine_handle, req_state.handle)
                if req_state.task is not None and not req_state.task.done() and req_state.started:
                    req_state.task.cancel()

            err_msg = f"frame row exceeds max_frame_bytes ({actual_bytes} > {max_bytes})"
            err_rows: list[wire_codec.FrameRow] = []
            if req_state is not None or term_ctx is not None:
                if req_state is not None:
                    req_mapped = req_state.mapped
                    phase = int(req_mapped.phase)
                    is_beam_req = req_mapped.use_beam_search or req_mapped.beam_width > 1
                    exp_seqs = (
                        req_mapped.num_return_beams if is_beam_req else req_mapped.num_sequences
                    )
                    prompt_toks = req_state.last_prompt_len or len(req_mapped.prompt_tokens)
                    eff_max, eff_clamped = _recompute_effective_max_tokens_for_prompt(
                        req_mapped,
                        prompt_toks,
                        max_seq_len_counts_whole_sequence=(
                            self.servicer._max_seq_len_counts_whole_sequence
                        ),
                        processor_max_tokens_cap=req_state.processor_max_tokens_cap,
                    )
                    eng_req_id = _resolve_engine_request_id(
                        req_state.engine_handle, None, req_state
                    )
                    comp_counts: Mapping[int, int] = req_state.last_completion_counts
                    cached_toks = req_state.last_cached_tokens
                    dec_iter = req_state.last_decoding_iter
                    avg_tpi = req_state.last_avg_decoded_tokens_per_iter
                else:
                    assert term_ctx is not None
                    phase = term_ctx.phase
                    exp_seqs = term_ctx.expected_seqs
                    prompt_toks = term_ctx.prompt_tokens
                    eff_max = term_ctx.effective_max_tokens
                    eff_clamped = term_ctx.max_tokens_clamped
                    eng_req_id = term_ctx.engine_request_id
                    comp_counts = term_ctx.completion_counts
                    cached_toks = term_ctx.cached_tokens
                    dec_iter = term_ctx.decoding_iter
                    avg_tpi = term_ctx.avg_decoded_tokens_per_iter

                retry_scope = (
                    pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
                    if phase == pb.common_pb2.PHASE_GENERATION_ONLY
                    else pb.common_pb2.RETRY_SCOPE_NONE
                )
                err_info = pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INTERNAL,
                    retry_scope=retry_scope,
                    message=err_msg,
                )
                delivered_finished = set(self._delivered_finished_seqs.get(single.handle, ()))
                delivered_first = set(self._delivered_first_row_seqs.get(single.handle, ()))
                prompt_info_delivered = single.handle in self._delivered_prompt_info_handles
                err_rows = _build_synthesized_terminal_rows(
                    single.handle,
                    expected_seqs=exp_seqs,
                    finished_seqs=delivered_finished,
                    prompt_tokens=prompt_toks,
                    completion_counts=comp_counts,
                    cached_tokens=cached_toks,
                    decoding_iter=dec_iter,
                    avg_decoded_tokens_per_iter=avg_tpi,
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    error_info=err_info,
                    first_row_sent=delivered_first,
                    prompt_info_sent=prompt_info_delivered,
                    engine_request_id=eng_req_id,
                    effective_max_tokens=eff_max,
                    max_tokens_clamped=eff_clamped,
                    expanded_prompt_tokens=None,
                )

            if not err_rows:
                err_rows = [
                    _make_oversized_row_error_row(
                        single,
                        actual_bytes=actual_bytes,
                        max_frame_bytes=max_bytes,
                    )
                ]

            # Chunk synthesized terminal rows to <= max_rows_per_frame, requeueing the remainder.
            max_rows = max(1, int(self.limits.max_rows_per_frame))
            if len(err_rows) > max_rows:
                self._requeue_frame_payload_remainder(
                    rows=err_rows[max_rows:],
                    iter_last=payload.iter_last,
                )
                err_rows = err_rows[:max_rows]
            return _FramePayloadParts(
                rows=err_rows,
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
                payload,
                actual_bytes=wire_bytes,
                max_bytes=max_bytes,
                frame_seq=next_seq,
                emit_time_ns=emit_ns,
                server_message=False,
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

        self._commit_emitted_rows(payload.rows)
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
                payload,
                actual_bytes=wire_bytes,
                max_bytes=max_bytes,
                frame_seq=next_seq,
                emit_time_ns=emit_ns,
                server_message=True,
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

        self._commit_emitted_rows(payload.rows)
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
        max_seq_len_counts_whole_sequence: bool = False,
        unservable_generation_defaults: Sequence[UnservableGenerationDefault] | None = None,
        oov_mm_placeholder_token_ids: frozenset[int] | None = None,
        cuda_device_index: int | None = None,
        clock_ns: Callable[[], int] | None = None,
        cuda_ipc_timeout_s: float = _DEFAULT_CUDA_IPC_BATCH_TIMEOUT_S,
        cuda_ipc_max_pending: int = _DEFAULT_CUDA_IPC_MAX_PENDING,
    ) -> None:
        self._llm = llm
        self._capabilities = capabilities
        self._unservable_generation_defaults: tuple[UnservableGenerationDefault, ...] = (
            tuple(unservable_generation_defaults)
            if unservable_generation_defaults is not None
            else get_unservable_generation_defaults(capabilities)
        )
        vocab_size = int(capabilities.model.vocab_size) if capabilities.HasField("model") else 0
        self._oov_mm_placeholder_token_ids: frozenset[int] = (
            frozenset(int(t) for t in oov_mm_placeholder_token_ids)
            if oov_mm_placeholder_token_ids is not None
            else collect_oov_mm_placeholder_token_ids(llm, vocab_size)
        )
        self._cuda_device_index: int | None = (
            int(cuda_device_index)
            if cuda_device_index is not None
            else _detect_current_cuda_device()
        )
        self._clock_ns: Callable[[], int] = clock_ns if clock_ns is not None else time.monotonic_ns
        self._cuda_ipc_timeout_s: float = max(0.0, float(cuda_ipc_timeout_s))
        self._cuda_ipc_max_pending: int = max(1, int(cuda_ipc_max_pending))
        self._cuda_ipc_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._cuda_ipc_pending: int = 0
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
        self._max_seq_len_counts_whole_sequence = bool(max_seq_len_counts_whole_sequence)

        self._sessions: dict[int, _SessionState] = {}
        self._iter_stats_session_id: int | None = None
        self._active_disagg_ids: dict[int, _InflightRequest] = {}
        self._active_lora_refcounts: dict[int, int] = {}
        self._released_handoff_keys: dict[tuple[str, int], None] = {}
        self._inflight_release_handoff_keys: set[tuple[str, int]] = set()
        self._pending_re_release_handoff_keys: set[tuple[str, int]] = set()
        self._bg_handoff_release_tasks: set[asyncio.Task[object]] = set()
        self._deferred_blob_cleanup_handles: dict[int, asyncio.TimerHandle] = {}
        # B09: rendezvous discovery caching / off-loop single-flight state.
        # If startup already populated rendezvous tickets or disagg has no transfer_backend,
        # mark as finalized so current_capabilities() never calls executor synchronously.
        has_initial_rendezvous = (
            capabilities.HasField("disagg")
            and bool(capabilities.disagg.transfer_backend)
            and bool(capabilities.disagg.rendezvous)
        )
        self._rendezvous_resolved: bool = has_initial_rendezvous or not (
            capabilities.HasField("disagg") and bool(capabilities.disagg.transfer_backend)
        )
        # Single-flight worker Future kept alive across timeouts so a stuck RPC never spawns
        # duplicate default-executor threads (TR2-08).
        self._rendezvous_worker_future: asyncio.Future[object] | None = None
        self._rendezvous_refresh_task: asyncio.Task[None] | None = None
        self._rendezvous_error_count: int = 0
        self._rendezvous_retry_after: float = 0.0
        self._shutting_down: bool = False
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

    def _effective_max_concurrent_loras(self, caps: ProtoMessage | None = None) -> int:
        """Return effective in-flight distinct LoRA concurrency cap (> 0), or 0 if unbounded."""
        target_caps = caps if caps is not None else self._capabilities
        if target_caps.HasField("lora"):
            cap_val = int(target_caps.lora.max_loras)
            if cap_val > 0:
                return cap_val
        return 0

    def _acquire_lora_ref(self, adapter_id: int) -> None:
        self._active_lora_refcounts[adapter_id] = self._active_lora_refcounts.get(adapter_id, 0) + 1

    def _release_lora_ref(self, req_state: _InflightRequest) -> None:
        """Idempotently release ``req_state``'s in-flight LoRA adapter refcount."""
        if req_state.lora_ref_released:
            return
        req_state.lora_ref_released = True
        aid = req_state.lora_adapter_id
        if aid is None:
            return
        cur = self._active_lora_refcounts.get(aid, 0)
        if cur <= 1:
            self._active_lora_refcounts.pop(aid, None)
        else:
            self._active_lora_refcounts[aid] = cur - 1

    def _pin_input_blobs(self, session_id: int, blob_ids: Sequence[int]) -> list[int]:
        """Pin each input ``blob_id`` on ``self._blob_store``; returns the list actually pinned."""
        pin_fn = getattr(self._blob_store, "pin_blob", None)
        if not callable(pin_fn) or not blob_ids:
            return []
        pinned: list[int] = []
        for bid in blob_ids:
            try:
                ok = pin_fn(bid, session_id=session_id)
            except TypeError:
                ok = pin_fn(session_id, bid)
            if ok is not False:
                pinned.append(bid)
        return pinned

    def _unpin_input_blobs(self, session_id: int, req_state: _InflightRequest) -> None:
        """Idempotently unpin all input blobs held by ``req_state``."""
        if not req_state.pinned_input_blob_ids:
            return
        blob_ids = list(req_state.pinned_input_blob_ids)
        req_state.pinned_input_blob_ids.clear()
        unpin_fn = getattr(self._blob_store, "unpin_blob", None)
        if not callable(unpin_fn):
            return
        for bid in blob_ids:
            try:
                unpin_fn(bid)
            except TypeError:
                unpin_fn(session_id, bid)

    def _unpin_streaming_segment_blob(self, session_id: int, blob_id: int) -> None:
        """Unpin a streaming output segment blob compatibly across BlobStore signatures."""
        unpin_fn = getattr(self._blob_store, "unpin_blob", None)
        if not callable(unpin_fn):
            return
        try:
            unpin_fn(session_id, blob_id)
        except TypeError:
            unpin_fn(blob_id)

    def _promote_next_iter_stats_subscriber(self, session_id: int) -> None:
        """Transfer IterationStats subscription off ``session_id`` synchronously."""
        if self._iter_stats_session_id != session_id:
            return
        self._iter_stats_session_id = None
        for other_id, other_sess in self._sessions.items():
            if other_id != session_id and other_sess.want_iteration_stats and not other_sess.closed:
                self._iter_stats_session_id = other_id
                break

    def _cancel_deferred_blob_cleanup(self, session_id: int | None = None) -> None:
        """Cancel one or all deferred half-close blob cleanup timers."""
        if session_id is not None:
            handle = self._deferred_blob_cleanup_handles.pop(session_id, None)
            if handle is not None:
                handle.cancel()
            return
        for handle in self._deferred_blob_cleanup_handles.values():
            handle.cancel()
        self._deferred_blob_cleanup_handles.clear()

    def _schedule_deferred_session_blob_release(self, session_id: int) -> None:
        """Defer output-blob/SHM cleanup for a bounded window after clean client half-close."""
        ttl_ms = 0
        if self._capabilities.HasField("tensor"):
            ttl_ms = int(self._capabilities.tensor.blob_ttl_ms)
        if ttl_ms > 0:
            grace_s = min(float(ttl_ms) / 1000.0, _MAX_CLEAN_HALF_CLOSE_BLOB_GRACE_S)
        else:
            grace_s = _DEFAULT_CLEAN_HALF_CLOSE_BLOB_GRACE_S
        grace_s = max(0.05, grace_s)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._blob_store.release_session(session_id)
            return

        self._cancel_deferred_blob_cleanup(session_id)

        def _do_release(sid: int = session_id) -> None:
            self._deferred_blob_cleanup_handles.pop(sid, None)
            self._blob_store.release_session(sid)

        self._deferred_blob_cleanup_handles[session_id] = loop.call_later(grace_s, _do_release)

    def _apply_rendezvous_dparams(self, dparams: object) -> None:
        """Merge fetched disagg rendezvous params into ``self._capabilities``."""
        if (
            not self._capabilities.HasField("disagg")
            or not self._capabilities.disagg.transfer_backend
        ):
            return
        tickets = _build_rendezvous_tickets(
            dparams,
            self._capabilities.disagg.instance_id,
            self._capabilities.disagg.transfer_backend,
        )
        if tickets:
            del self._capabilities.disagg.rendezvous[:]
            self._capabilities.disagg.rendezvous.extend(tickets)

    def _on_rendezvous_worker_done(self, fut: asyncio.Future[object]) -> None:
        """Apply late rendezvous results, clear single-flight token, and schedule error backoff."""
        if self._rendezvous_worker_future is fut:
            self._rendezvous_worker_future = None
        if fut.cancelled():
            return
        try:
            dparams = fut.result()
        except Exception as exc:
            self._rendezvous_error_count += 1
            # First retry is immediate (as expected by transient startup failure tests);
            # subsequent errors apply exponential backoff capped at _RENDEZVOUS_RETRY_MAX_BACKOFF_S.
            if self._rendezvous_error_count >= 2:
                backoff = min(
                    _RENDEZVOUS_RETRY_MAX_BACKOFF_S,
                    _RENDEZVOUS_RETRY_BASE_BACKOFF_S * (2 ** (self._rendezvous_error_count - 2)),
                )
                self._rendezvous_retry_after = time.monotonic() + backoff
            else:
                self._rendezvous_retry_after = 0.0
            logger.debug(
                "Failed to lazily populate disagg rendezvous tickets off-loop (attempt %d): %s",
                self._rendezvous_error_count,
                exc,
                exc_info=True,
            )
            return
        if inspect.iscoroutine(dparams):
            dparams.close()
            dparams = {}
        self._apply_rendezvous_dparams(dparams)
        self._rendezvous_error_count = 0
        self._rendezvous_retry_after = 0.0
        # Treat any clean return (including {}) as final so transceivers that do not
        # issue rendezvous tickets (e.g. C++ transceiver / UCX / MPI) never re-poll.
        self._rendezvous_resolved = True

    async def _refresh_rendezvous_bg(self, worker_fut: asyncio.Future[object]) -> None:
        """Bounded wrapper awaiting ``worker_fut`` without cancelling the underlying thread call."""
        try:
            done, _ = await asyncio.wait(
                {worker_fut},
                timeout=_RENDEZVOUS_REFRESH_TIMEOUT_S,
            )
            if not done:
                logger.debug(
                    "Timed out refreshing disagg rendezvous tickets after %.1fs "
                    "(keeping single-flight worker alive)",
                    _RENDEZVOUS_REFRESH_TIMEOUT_S,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Rendezvous refresh wrapper failed: %s", exc, exc_info=True)
        finally:
            if self._rendezvous_refresh_task is asyncio.current_task():
                self._rendezvous_refresh_task = None

    def _maybe_start_rendezvous_refresh(self) -> None:
        """Schedule at most one off-loop rendezvous refresh without blocking the event loop."""
        if self._rendezvous_resolved or self._engine_dead or self._draining or self._shutting_down:
            return
        if not (
            self._capabilities.HasField("disagg")
            and bool(self._capabilities.disagg.transfer_backend)
            and not self._capabilities.disagg.rendezvous
        ):
            self._rendezvous_resolved = True
            return
        # Single-flight token across timeouts: if a worker Future is already in flight, never
        # spawn a second thread even after an earlier wrapper timed out.
        if self._rendezvous_worker_future is not None and not self._rendezvous_worker_future.done():
            return
        if self._rendezvous_refresh_task is not None and not self._rendezvous_refresh_task.done():
            return
        if self._rendezvous_retry_after > 0.0 and time.monotonic() < self._rendezvous_retry_after:
            return
        executor = getattr(self._llm, "_executor", None)
        getter = getattr(executor, "get_disaggregated_params", None)
        if not callable(getter):
            self._rendezvous_resolved = True
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running event loop (synchronous startup/unit call): resolve once directly.
            try:
                dparams = getter()
                if inspect.iscoroutine(dparams):
                    dparams.close()
                    dparams = {}
                self._apply_rendezvous_dparams(dparams)
                self._rendezvous_resolved = True
            except Exception as exc:
                logger.debug(
                    "Failed to lazily populate disagg rendezvous tickets synchronously: %s",
                    exc,
                    exc_info=True,
                )
            return
        worker_fut: asyncio.Future[object] = asyncio.ensure_future(
            asyncio.to_thread(getter),
            loop=loop,
        )
        self._rendezvous_worker_future = worker_fut
        worker_fut.add_done_callback(self._on_rendezvous_worker_done)
        self._rendezvous_refresh_task = loop.create_task(self._refresh_rendezvous_bg(worker_fut))

    def current_capabilities(self, *, effective_minor: int | None = None) -> ProtoMessage:
        """Return a cloned Capabilities snapshot with live LoRAs and cached rendezvous overlaid.

        Never invokes ``executor.get_disaggregated_params()`` synchronously on a running
        asyncio event loop; when rendezvous discovery is still unresolved, triggers a bounded
        single-flight off-loop refresh and serves the cached snapshot immediately.
        """
        if not self._rendezvous_resolved:
            self._maybe_start_rendezvous_refresh()
        caps = pb.capabilities_pb2.Capabilities()
        caps.CopyFrom(self._capabilities)
        if self._lora_registry is not None and caps.HasField("lora"):
            list_adapters = getattr(self._lora_registry, "list_adapters", None)
            if callable(list_adapters):
                del caps.lora.loaded[:]
                caps.lora.loaded.extend(list_adapters())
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

    def has_pending_admission_work(self) -> bool:
        """Return True if any open session has an active or queued SubmitBatch admission."""
        return any(
            (not s.closed) and (s._admission_active or bool(s._admission_queue))
            for s in self._sessions.values()
        )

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

    def _get_cuda_ipc_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """Lazily create the dedicated bounded ThreadPoolExecutor for CUDA IPC imports."""
        ex = self._cuda_ipc_executor
        if ex is None:
            ex = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._cuda_ipc_max_pending,
                thread_name_prefix="trtllm-cuda-ipc",
            )
            self._cuda_ipc_executor = ex
        return ex

    def _shutdown_cuda_ipc_executor(self) -> None:
        """Signal all active sessions to abort CUDA IPC polling and tear down the dedicated pool."""
        for sess in list(self._sessions.values()):
            sess.cuda_ipc_cancel_event.set()
        ex, self._cuda_ipc_executor = self._cuda_ipc_executor, None
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)

    def shutdown(self) -> None:
        """Release servicer-owned background resources (dedicated CUDA IPC executor)."""
        self._shutting_down = True
        self._shutdown_cuda_ipc_executor()

    def stop(self) -> None:
        """Alias for ``shutdown()`` to cleanly tear down servicer-owned executors."""
        self.shutdown()

    async def _run_cuda_ipc_in_pool(
        self,
        func: Callable[[], MappedRequest],
        *,
        deadline: float | None = None,
    ) -> MappedRequest:
        """Run a CUDA IPC mapping callable on the dedicated bounded ThreadPoolExecutor.

        Tracks ``self._cuda_ipc_pending`` for the full lifetime of the submitted worker thread
        (incremented on submit, decremented on ``concurrent.futures.Future`` completion), and
        bounds waiting against ``deadline`` without relabeling worker ``CudaIpcTimeoutError`` /
        ``CudaIpcCancelledError`` exceptions.
        """
        loop = asyncio.get_running_loop()
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise wire_codec.CudaIpcTimeoutError(
                    f"CUDA IPC import deadline exceeded before scheduling ({self._cuda_ipc_timeout_s}s)"
                )
        else:
            remaining = None

        executor = self._get_cuda_ipc_executor()
        self._cuda_ipc_pending += 1
        try:
            cf = executor.submit(func)
        except BaseException:
            self._cuda_ipc_pending = max(0, self._cuda_ipc_pending - 1)
            raise

        def _dec_pending() -> None:
            self._cuda_ipc_pending = max(0, self._cuda_ipc_pending - 1)

        def _on_cf_done(_done_cf: concurrent.futures.Future[MappedRequest]) -> None:
            try:
                loop.call_soon_threadsafe(_dec_pending)
            except RuntimeError:
                pass

        cf.add_done_callback(_on_cf_done)
        fut = asyncio.wrap_future(cf, loop=loop)
        if remaining is None:
            return await fut
        try:
            return await asyncio.wait_for(fut, timeout=remaining)
        except wire_codec.CudaIpcTimeoutError:
            raise
        except asyncio.TimeoutError as exc:
            raise wire_codec.CudaIpcTimeoutError(
                f"CUDA IPC import timed out waiting on dedicated executor ({self._cuda_ipc_timeout_s}s)"
            ) from exc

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
            sess.cuda_ipc_cancel_event.set()
            sess.enqueue_notice(notice)

    async def cancel_inflight_for_shutdown(self, *, flush_timeout_s: float = 2.0) -> None:
        """Cancel remaining in-flight requests and drain pending admissions before stream close.

        Runs while active sessions still have ``sess.closed == False`` so each cancelled request
        enqueues its ``FINISH_REASON_CANCELLED`` / ``CANCEL_REASON_SHUTDOWN`` terminal row and
        active/queued SubmitBatches enqueue their ``DRAINING`` / ``ENGINE_DEAD`` SubmitAcks before
        streams tear down. Admission tasks are first given until the flush deadline (with cancel
        events set) to finish and ack naturally, and only force-cancelled if still running when
        the deadline expires.
        """
        self._shutting_down = True
        self._cancel_deferred_blob_cleanup()
        if self._rendezvous_refresh_task is not None and not self._rendezvous_refresh_task.done():
            self._rendezvous_refresh_task.cancel()
            await asyncio.gather(self._rendezvous_refresh_task, return_exceptions=True)

        deadline = time.monotonic() + max(0.0, float(flush_timeout_s))
        active_sessions = [s for s in list(self._sessions.values()) if not s.closed]
        admission_tasks: list[asyncio.Task[None]] = []
        tasks_to_wait: list[asyncio.Task[object]] = []
        for sess in active_sessions:
            sess.cuda_ipc_cancel_event.set()
            if sess._admission_task is not None and not sess._admission_task.done():
                admission_tasks.append(sess._admission_task)
            for req_state in list(sess.inflight.values()):
                if req_state.terminal_emitted:
                    continue
                self._cancel_request_state(req_state, pb.common_pb2.CANCEL_REASON_SHUTDOWN)
                if req_state.task is not None and not req_state.task.done():
                    tasks_to_wait.append(req_state.task)

        combined_tasks: list[asyncio.Task[object]] = [*tasks_to_wait, *admission_tasks]
        if combined_tasks:
            remaining = max(0.0, deadline - time.monotonic())
            if remaining > 0.0:
                await asyncio.wait(combined_tasks, timeout=remaining)
            else:
                await asyncio.sleep(0)

        still_running_admission = [t for t in admission_tasks if not t.done()]
        if still_running_admission:
            for t in still_running_admission:
                t.cancel()
            await asyncio.gather(*still_running_admission, return_exceptions=True)

        # Wake every open session writer and allow a bounded flush window so enqueued
        # SubmitAcks and CANCELLED/SHUTDOWN frames enter the transport before teardown.
        for sess in active_sessions:
            if sess.outbox:
                sess.outbox_event.set()
        while True:
            still_queued = any((not s.closed) and bool(s.outbox) for s in active_sessions)
            if not still_queued:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            await asyncio.sleep(min(0.01, remaining))
        self._shutdown_cuda_ipc_executor()

    def _apply_mark_engine_dead_on_loop(self, reason: str) -> None:
        """Execute ENGINE_DEAD session fanout on the owning asyncio event loop."""
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        for sess in list(self._sessions.values()):
            sess.cuda_ipc_cancel_event.set()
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
                raw_eng_prompt = getattr(req_state.engine_handle, "prompt_token_ids", None)
                if (
                    isinstance(raw_eng_prompt, Sequence)
                    and not isinstance(raw_eng_prompt, (str, bytes))
                    and len(raw_eng_prompt) > 0
                ):
                    prompt_toks_seq: Sequence[int] = raw_eng_prompt
                    prompt_toks = len(raw_eng_prompt)
                else:
                    prompt_toks_seq = req_mapped.prompt_tokens
                    prompt_toks = req_state.last_prompt_len or len(req_mapped.prompt_tokens)
                eff_max, eff_clamped = _recompute_effective_max_tokens_for_prompt(
                    req_mapped,
                    prompt_toks,
                    max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
                    processor_max_tokens_cap=req_state.processor_max_tokens_cap,
                )
                exp_prompt = (
                    list(prompt_toks_seq)
                    if (
                        (
                            req_mapped.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
                            or req_mapped.return_expanded_prompt
                        )
                        and list(prompt_toks_seq) != req_mapped.prompt_tokens
                    )
                    else None
                )
                eng_req_id = _resolve_engine_request_id(req_state.engine_handle, None, req_state)
                sess._record_handle_terminal_context(
                    req_state,
                    expected_seqs=exp_seqs,
                    prompt_tokens=prompt_toks,
                    completion_counts=req_state.last_completion_counts,
                    cached_tokens=req_state.last_cached_tokens,
                    decoding_iter=req_state.last_decoding_iter,
                    avg_decoded_tokens_per_iter=req_state.last_avg_decoded_tokens_per_iter,
                    engine_request_id=eng_req_id,
                    effective_max_tokens=eff_max,
                    max_tokens_clamped=eff_clamped,
                )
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
                        first_row_sent=req_state.first_row_sent,
                        prompt_info_sent=req_state.prompt_info_sent,
                        engine_request_id=eng_req_id,
                        effective_max_tokens=eff_max,
                        max_tokens_clamped=eff_clamped,
                        expanded_prompt_tokens=exp_prompt,
                    )
                )
                if 0 in req_state.first_row_sent:
                    req_state.prompt_info_sent = True
            if rows:
                sess.enqueue_rows(rows, 0, bypass_backpressure=True)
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
        first_row_sent: set[int] = req_state.first_row_sent
        finished_seqs: set[int] = req_state.finished_seqs
        first_token_ns: int | None = None
        last_token_ns: int | None = None
        first_iter: int | None = None
        last_iter: int = 0
        last_decoding_iter = 0
        last_cached_tokens = 0
        last_prompt_len = len(mapped.prompt_tokens)
        last_prompt_tokens: Sequence[int] = mapped.prompt_tokens
        last_completion_counts: dict[int, int] = {}
        engine_finished = False
        context_done_enqueued = False
        seen_ctx_handoff_keys: set[tuple[str, int]] = set()
        omitted_first_lp_seqs: set[int] = set()
        # Non-streaming fallback accumulators when an engine yields incremental step chunks.
        nonstream_gen_logits_chunks: dict[int, list[object]] = {}
        nonstream_add_gen_chunks: dict[tuple[int, str], list[object]] = {}
        nonstream_seen_tokens: dict[int, int] = {}

        # Track newly allocated output blobs / SHM segments / CUDA IPC outputs within the current
        # update so an encoding/quota failure rolls back only unpublished allocations from this update.
        pending_update_blob_ids: list[int] = []
        pending_update_shm_names: list[str] = []
        pending_update_cuda_ipc_keys: list[tuple[bytes, bytes, int, int]] = []
        pending_update_new_seg_keys: list[tuple[int, int, int, str]] = []

        def _track_output_tensor_alloc(out_tensor: ProtoMessage) -> None:
            bid = _extract_blob_id_from_output_tensor(out_tensor)
            if bid is not None:
                pending_update_blob_ids.append(bid)
            shm_name = _extract_shm_name_from_output_tensor(out_tensor)
            if shm_name is not None:
                pending_update_shm_names.append(shm_name)
            ipc_key = _extract_cuda_ipc_key_from_output_tensor(out_tensor)
            if ipc_key is not None:
                pending_update_cuda_ipc_keys.append(ipc_key)

        def _track_payload_ref_alloc(msg: ProtoMessage) -> None:
            bid = _extract_blob_id_from_payload_ref(msg)
            if bid is not None:
                pending_update_blob_ids.append(bid)
            shm_name = _extract_shm_name_from_payload_ref(msg)
            if shm_name is not None:
                pending_update_shm_names.append(shm_name)

        def _rollback_pending_update_allocs() -> None:
            if pending_update_blob_ids:
                self._blob_store.release_blob_ids(
                    sess.session_id,
                    list(pending_update_blob_ids),
                )
                pending_update_blob_ids.clear()
            if pending_update_shm_names:
                release_shm_fn = getattr(self._blob_store, "release_shm_names", None)
                if callable(release_shm_fn):
                    release_shm_fn(sess.session_id, list(pending_update_shm_names))
                else:
                    for shm_name in pending_update_shm_names:
                        try:
                            wire_codec.unlink_shm(pb.common_pb2.ShmLocation(name=shm_name))
                        except OSError:
                            pass
                pending_update_shm_names.clear()
            if pending_update_cuda_ipc_keys:
                release_ipc_fn = getattr(self._blob_store, "release_cuda_ipc_keys", None)
                if callable(release_ipc_fn):
                    release_ipc_fn(sess.session_id, list(pending_update_cuda_ipc_keys))
                pending_update_cuda_ipc_keys.clear()
            if pending_update_new_seg_keys:
                for seg_key in pending_update_new_seg_keys:
                    sess.streaming_segments.pop(seg_key, None)
                pending_update_new_seg_keys.clear()

        def _commit_pending_update_allocs() -> None:
            if pending_update_blob_ids or pending_update_shm_names or pending_update_cuda_ipc_keys:
                sess.produced_out_of_band_outputs = True
            pending_update_blob_ids.clear()
            pending_update_shm_names.clear()
            pending_update_cuda_ipc_keys.clear()
            pending_update_new_seg_keys.clear()

        def _make_synthesized_terminal_rows(
            *,
            finish: int,
            cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
            error_info: ProtoMessage | None = None,
        ) -> list[wire_codec.FrameRow]:
            """Synthesize per-unfinished-sequence terminal rows without duplicating SEQ_FINAL."""
            eff_prompt_seq = last_prompt_tokens
            eff_prompt_len = last_prompt_len
            raw_eng_prompt = getattr(req_state.engine_handle, "prompt_token_ids", None)
            if (
                isinstance(raw_eng_prompt, Sequence)
                and not isinstance(raw_eng_prompt, (str, bytes))
                and len(raw_eng_prompt) > 0
            ):
                eff_prompt_seq = raw_eng_prompt
                eff_prompt_len = len(raw_eng_prompt)
            eff_max, eff_clamped = _recompute_effective_max_tokens_for_prompt(
                mapped,
                eff_prompt_len,
                max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
                processor_max_tokens_cap=req_state.processor_max_tokens_cap,
            )
            exp_prompt = (
                list(eff_prompt_seq)
                if (
                    (is_ctx_only or mapped.return_expanded_prompt)
                    and list(eff_prompt_seq) != mapped.prompt_tokens
                )
                else None
            )
            eng_req_id = _resolve_engine_request_id(req_state.engine_handle, None, req_state)
            sess._record_handle_terminal_context(
                req_state,
                expected_seqs=expected_seqs,
                prompt_tokens=eff_prompt_len,
                completion_counts=last_completion_counts,
                cached_tokens=last_cached_tokens,
                decoding_iter=last_decoding_iter,
                avg_decoded_tokens_per_iter=req_state.last_avg_decoded_tokens_per_iter,
                engine_request_id=eng_req_id,
                effective_max_tokens=eff_max,
                max_tokens_clamped=eff_clamped,
            )
            rows_built = _build_synthesized_terminal_rows(
                handle,
                expected_seqs=expected_seqs,
                finished_seqs=finished_seqs,
                prompt_tokens=eff_prompt_len,
                completion_counts=last_completion_counts,
                cached_tokens=last_cached_tokens,
                decoding_iter=last_decoding_iter,
                avg_decoded_tokens_per_iter=req_state.last_avg_decoded_tokens_per_iter,
                finish=finish,
                cancel_reason=cancel_reason,
                error_info=error_info,
                first_row_sent=first_row_sent,
                prompt_info_sent=req_state.prompt_info_sent,
                engine_request_id=eng_req_id,
                effective_max_tokens=eff_max,
                max_tokens_clamped=eff_clamped,
                expanded_prompt_tokens=exp_prompt,
            )
            if 0 in first_row_sent:
                req_state.prompt_info_sent = True
            return rows_built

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
                    0 if iter_no is None else iter_no,
                    bypass_backpressure=bypass_backpressure,
                )

        def _make_prompt_info(
            result: object,
            output: object,
            first_gen_token: int | None,
        ) -> tuple[ProtoMessage, list[ProtoMessage]]:
            """Return (primary PromptInfo, extra continuation PromptLogprobs chunks)."""
            prompt_toks = list(getattr(result, "prompt_token_ids", None) or mapped.prompt_tokens)
            nonlocal last_prompt_len, last_prompt_tokens
            last_prompt_len = len(prompt_toks)
            last_prompt_tokens = prompt_toks
            req_state.last_prompt_len = last_prompt_len
            eff_max, eff_clamped = _recompute_effective_max_tokens_for_prompt(
                mapped,
                len(prompt_toks),
                max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
                processor_max_tokens_cap=req_state.processor_max_tokens_cap,
            )
            eng_req_id = _resolve_engine_request_id(result, output, req_state)
            if eng_req_id > 0:
                req_state.engine_request_id = eng_req_id
            pi = pb.output_pb2.PromptInfo(
                engine_request_id=eng_req_id,
                prompt_len=len(prompt_toks),
                max_tokens=eff_max,
                max_tokens_clamped=eff_clamped,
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
                ctx_t = encode_output_tensor(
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
                _track_output_tensor_alloc(ctx_t)
                pi.tensors.append(ctx_t)
            enc_out = getattr(result, "encoder_output", None)
            if mapped.want_encoder_output and enc_out is not None:
                enc_len = len(mapped.encoder_input_tokens or prompt_toks)
                enc_t = encode_output_tensor(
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
                _track_output_tensor_alloc(enc_t)
                pi.tensors.append(enc_t)
            add_ctx = getattr(output, "additional_context_outputs", None) or {}
            prompt_len_total = len(prompt_toks)
            for name in mapped.want_additional_context:
                if name in add_ctx and add_ctx[name] is not None:
                    add_ctx_val = add_ctx[name]
                    returned_rows = _tensor_axis0_len(add_ctx_val)
                    # HandleAdditionalOutputs collects only uncached suffix context chunks when
                    # KV prefix reuse prepopulated earlier prompt tokens. Align token_begin with
                    # the returned suffix length when 0 <= returned_rows <= prompt_len_total.
                    if returned_rows is not None and 0 <= returned_rows <= prompt_len_total:
                        add_ctx_begin = prompt_len_total - returned_rows
                    else:
                        add_ctx_begin = 0
                    add_ctx_t = encode_output_tensor(
                        add_ctx_val,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT,
                        name=name,
                        token_begin=add_ctx_begin,
                        token_end=prompt_len_total,
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                    _track_output_tensor_alloc(add_ctx_t)
                    pi.tensors.append(add_ctx_t)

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
                    for ch in chunks:
                        _track_payload_ref_alloc(ch)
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

            terminal_ns = self._clock_ns()
            if mapped.want_perf:
                fi.timing.CopyFrom(
                    build_request_timing(
                        output,
                        host_accept_ns=req_state.host_accept_ns,
                        first_token_ns=first_token_ns,
                        last_token_ns=last_token_ns,
                        first_iter=first_iter or last_iter,
                        last_iter=last_iter,
                        terminal_ns=terminal_ns,
                        last_token_engine_ts_us=req_state.last_token_engine_ts_us,
                    )
                )
            cont_tb_rows: list[wire_codec.FrameRow] = []
            if mapped.want_time_breakdown:
                tb = build_time_breakdown(
                    result,
                    output,
                    host_accept_ns=req_state.host_accept_ns,
                    terminal_ns=terminal_ns,
                    last_token_ns=last_token_ns,
                )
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
                            terminal_ns=terminal_ns,
                            last_token_engine_ts_us=req_state.last_token_engine_ts_us,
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
                        _track_payload_ref_alloc(tb_piece)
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
                    _track_payload_ref_alloc(tb_final_piece)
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
                        # Prefer accumulated chunks whenever full cumulative generation_logits
                        # is absent (only incremental generation_logits_diff was emitted, whose
                        # final step may carry stale rows for an already-finished sibling seq)
                        # or has fewer rows than comp_tokens.
                        has_full_cumulative = getattr(output, "generation_logits", None) is not None
                        expected_min_rows = (
                            max(0, comp_tokens - 1)
                            if mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                            else comp_tokens
                        )
                        if (
                            gen_logits is None
                            or not has_full_cumulative
                            or final_rows is None
                            or (expected_min_rows > 0 and final_rows < expected_min_rows)
                        ):
                            gen_logits = _concat_non_streaming_tensor_chunks(acc_chunks)
                if mapped.want_generation_logits and gen_logits is not None:
                    gl_rows = _tensor_axis0_len(gen_logits)
                    gl_begin, gl_end = _resolve_non_streaming_gen_token_range(
                        phase=mapped.phase,
                        is_beam=is_beam,
                        comp_tokens=comp_tokens,
                        tensor_rows=gl_rows,
                        is_additional_generation=False,
                    )
                    expected_gl_rows = max(0, gl_end - gl_begin)
                    if is_beam and gl_rows is not None and gl_rows > expected_gl_rows:
                        gen_logits = _slice_tensor_axis0(gen_logits, expected_gl_rows)
                    gen_t = encode_output_tensor(
                        gen_logits,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                        token_begin=gl_begin,
                        token_end=gl_end,
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                    _track_output_tensor_alloc(gen_t)
                    fi.tensors.append(gen_t)
                add_gen = getattr(output, "additional_generation_outputs", None) or {}
                eff_beam_width = max(1, int(mapped.beam_width)) if is_beam else 1
                for name in mapped.want_additional_generation:
                    add_val = add_gen.get(name)
                    acc_add = nonstream_add_gen_chunks.get((seq_idx, name))
                    if acc_add:
                        final_rows = _tensor_axis0_len(add_val) if add_val is not None else 0
                        expected_min_rows = (
                            max(0, comp_tokens - 1)
                            if mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                            else comp_tokens
                        )
                        if (
                            add_val is None
                            or final_rows is None
                            or (expected_min_rows > 0 and final_rows < expected_min_rows)
                        ):
                            add_val = _concat_non_streaming_tensor_chunks(acc_add)
                    if add_val is not None:
                        ag_rows = _tensor_axis0_len(add_val)
                        ag_begin, ag_end = _resolve_non_streaming_gen_token_range(
                            phase=mapped.phase,
                            is_beam=is_beam,
                            comp_tokens=comp_tokens,
                            tensor_rows=ag_rows,
                            is_additional_generation=True,
                        )
                        expected_ag_rows = max(0, ag_end - ag_begin)
                        if is_beam:
                            add_val = _slice_additional_gen_for_beam(
                                add_val,
                                seq_idx=seq_idx,
                                beam_width=eff_beam_width,
                                max_rows=expected_ag_rows,
                            )
                        add_gen_t = encode_output_tensor(
                            add_val,
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                            name=name,
                            token_begin=ag_begin,
                            token_end=ag_end,
                            blob_store=self._blob_store,
                            session_id=sess.session_id,
                            handle=handle,
                            preferred_deliveries=sess.preferred_deliveries,
                            max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                        )
                        _track_output_tensor_alloc(add_gen_t)
                        fi.tensors.append(add_gen_t)
            # ROUTED_EXPERTS is always delivered once on SEQ_FINAL (default non-streaming).
            routed = getattr(output, "routed_experts", None)
            if mapped.want_routed_experts and routed is not None:
                routed_t = encode_output_tensor(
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
                _track_output_tensor_alloc(routed_t)
                fi.tensors.append(routed_t)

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
                # RE-01: Capture in-place max_tokens mutations made by input processors (e.g.
                # Whisper capping sampling_params.max_tokens to its decoder position table).
                # Skip PHASE_CONTEXT_ONLY because BaseLLM.generate_async forces max_tokens=1 there.
                if mapped.phase != pb.common_pb2.PHASE_CONTEXT_ONLY:
                    post_mt = getattr(mapped.sampling_params, "max_tokens", None)
                    if isinstance(post_mt, int) and not isinstance(post_mt, bool) and post_mt >= 0:
                        req_state.processor_max_tokens_cap = int(post_mt)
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
                raw_iter = getattr(result, "iter", None)
                iter_no = (
                    int(raw_iter)
                    if isinstance(raw_iter, int) and not isinstance(raw_iter, bool) and raw_iter > 0
                    else 0
                )
                if iter_no > 0:
                    if first_iter is None:
                        first_iter = iter_no
                    last_iter = iter_no

                err_val = getattr(result, "error", None)
                if err_val:
                    if isinstance(err_val, pb.common_pb2.ErrorInfo):
                        err_info = err_val
                    else:
                        err_code, err_scope, err_msg = _classify_post_acceptance_error(
                            str(err_val),
                            phase=mapped.phase,
                        )
                        err_info = pb.common_pb2.ErrorInfo(
                            code=err_code,
                            retry_scope=err_scope,
                            message=err_msg,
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

                raw_res_prompt = getattr(result, "prompt_token_ids", None)
                if (
                    isinstance(raw_res_prompt, Sequence)
                    and not isinstance(raw_res_prompt, (str, bytes))
                    and len(raw_res_prompt) > 0
                ):
                    last_prompt_tokens = raw_res_prompt
                    last_prompt_len = len(raw_res_prompt)
                    req_state.last_prompt_len = last_prompt_len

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
                                    if delta_toks > 0 or prev_tok_count == 0:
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
                                        elif delta_toks > 0 or prev_tok_count == 0:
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
                                        elif delta_toks > 0 or prev_tok_count == 0:
                                            nonstream_add_gen_chunks.setdefault(
                                                (s_idx, name), []
                                            ).append(val)
                    if not getattr(result, "finished", False):

                        def _is_finished_reason(raw_fr: object) -> bool:
                            if raw_fr is None:
                                return False
                            if isinstance(raw_fr, int) and not isinstance(raw_fr, bool):
                                return int(raw_fr) != pb.common_pb2.FINISH_REASON_NOT_FINISHED
                            return str(raw_fr).strip().lower() not in ("", "not_finished")

                        all_have_fr = len(outputs) >= max(1, expected_seqs) and all(
                            _is_finished_reason(getattr(o, "finish_reason", None)) for o in outputs
                        )
                        if not all_have_fr:
                            continue

                batch_rows: list[wire_codec.FrameRow] = []
                cont_plp_rows: list[wire_codec.FrameRow] = []
                cont_tb_rows: list[wire_codec.FrameRow] = []
                batch_finished_seqs: set[int] = set()
                batch_first_row_seqs: set[int] = set()
                batch_prompt_info_sent = False
                batch_terminal = False
                batch_context_done_emitted = False
                now_ns = self._clock_ns()
                # Clear per-update rollback trackers at start of row assembly.
                _commit_pending_update_allocs()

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
                            prompt_tokens=last_prompt_tokens,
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
                            req_state.last_token_ns = now_ns
                            req_state.last_token_engine_ts_us = _extract_engine_last_token_ts_us(
                                outputs
                            )

                            extra = pb.output_pb2.RowExtra()
                            flags = (
                                wire_codec.ROW_FLAG_FIRST_ROW
                                | wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            )
                            batch_first_row_seqs.add(seq_idx)
                            if not req_state.prompt_info_sent and not batch_prompt_info_sent:
                                first_gen_tok: int | None = None
                                if total_len > 0:
                                    first_gen_tok = int(raw_tokens[0])
                                else:
                                    fgt = getattr(out_disagg, "first_gen_tokens", None)
                                    if (
                                        isinstance(fgt, Sequence)
                                        and not isinstance(fgt, (str, bytes))
                                        and len(fgt) > 0
                                    ):
                                        first_gen_tok = int(fgt[0])
                                pi, cont_chunks = _make_prompt_info(result, output, first_gen_tok)
                                extra.prompt_info.CopyFrom(pi)
                                batch_prompt_info_sent = True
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
                            ho_eff_max, ho_clamped = _recompute_effective_max_tokens_for_prompt(
                                mapped,
                                len(prompt_toks_out),
                                max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
                                processor_max_tokens_cap=req_state.processor_max_tokens_cap,
                            )
                            signed_ho = build_signed_handoff(
                                out_disagg or mapped.disaggregated_params,
                                ctx_instance_id=cap_d.instance_id,
                                transfer_backend=cap_d.transfer_backend,
                                expanded_prompt_tokens=expanded,
                                handoff_ttl_ms=int(cap_d.handoff_ttl_ms),
                                effective_max_tokens=ho_eff_max,
                                max_tokens_clamped=ho_clamped,
                                want_top_k=(
                                    mapped.want_logprobs if mapped.want_logprobs is not None else 0
                                ),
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
                        req_state.last_token_ns = now_ns
                        req_state.last_token_engine_ts_us = _extract_engine_last_token_ts_us(
                            outputs
                        )

                    fr, stop_index = resolve_finish_reason(
                        output,
                        mapped,
                        raw_tokens,
                        cancel_reason=req_state.cancelled_reason,
                        prompt_tokens=last_prompt_tokens,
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

                    if seq_idx not in first_row_sent and seq_idx not in batch_first_row_seqs:
                        batch_first_row_seqs.add(seq_idx)
                        flags |= wire_codec.ROW_FLAG_FIRST_ROW
                        if (
                            seq_idx == 0
                            and not req_state.prompt_info_sent
                            and not batch_prompt_info_sent
                        ):
                            first_gen_tok = int(raw_tokens[0]) if total_len > 0 else None
                            pi, cont_chunks = _make_prompt_info(result, output, first_gen_tok)
                            extra.prompt_info.CopyFrom(pi)
                            has_extra = True
                            batch_prompt_info_sent = True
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
                            gl_seg_key = (
                                handle,
                                seq_idx,
                                pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                "",
                            )
                            was_new_seg = gl_seg_key not in sess.streaming_segments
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
                            if was_new_seg and gl_seg_key in sess.streaming_segments:
                                pending_update_new_seg_keys.append(gl_seg_key)
                                _track_output_tensor_alloc(out_tensor)
                            extra.tensors.append(out_tensor)
                            has_extra = True
                        add_gen = getattr(output, "additional_generation_outputs", None) or {}
                        eff_stream_beam_w = max(1, int(mapped.beam_width)) if is_beam else 1
                        for name in mapped.want_additional_generation:
                            if name in add_gen and add_gen[name] is not None:
                                ag_val = add_gen[name]
                                if is_beam:
                                    ag_val = _slice_additional_gen_for_beam(
                                        ag_val,
                                        seq_idx=seq_idx,
                                        beam_width=eff_stream_beam_w,
                                        max_rows=None,
                                    )
                                ag_seg_key = (
                                    handle,
                                    seq_idx,
                                    pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                    name,
                                )
                                was_new_ag = ag_seg_key not in sess.streaming_segments
                                out_tensor = append_streaming_tensor_slice(
                                    ag_val,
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
                                if was_new_ag and ag_seg_key in sess.streaming_segments:
                                    pending_update_new_seg_keys.append(ag_seg_key)
                                    _track_output_tensor_alloc(out_tensor)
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

                # Commit staged first-row / prompt-info / completion state only after all rows
                # in this update succeeded (no tensor/quota exception).
                first_row_sent.update(batch_first_row_seqs)
                if batch_prompt_info_sent:
                    req_state.prompt_info_sent = True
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

                # Record compact terminal context whenever final rows are enqueued so the frame
                # serializer can synthesize per-sequence ERROR rows if any queued row turns out to
                # be unsplittably oversized even after _run_request exits sess.inflight (TR2-04).
                if req_state.terminal_emitted and batch_rows:
                    term_eff_max, term_clamped = _recompute_effective_max_tokens_for_prompt(
                        mapped,
                        last_prompt_len,
                        max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
                        processor_max_tokens_cap=req_state.processor_max_tokens_cap,
                    )
                    term_eng_id = _resolve_engine_request_id(result, None, req_state)
                    sess._record_handle_terminal_context(
                        req_state,
                        expected_seqs=expected_seqs,
                        prompt_tokens=last_prompt_len,
                        completion_counts=last_completion_counts,
                        cached_tokens=last_cached_tokens,
                        decoding_iter=last_decoding_iter,
                        avg_decoded_tokens_per_iter=req_state.last_avg_decoded_tokens_per_iter,
                        engine_request_id=term_eng_id,
                        effective_max_tokens=term_eff_max,
                        max_tokens_clamped=term_clamped,
                    )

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

                # Rows are now enqueued in the outbox -> commit this update's blob/SHM ownership.
                _commit_pending_update_allocs()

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
            _rollback_pending_update_allocs()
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
            _rollback_pending_update_allocs()
            _emit_synthesized_terminal(
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                error_info=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                    field="mm.media",
                    message=str(exc),
                ),
            )
        except _MediaFetchTransientError as exc:
            _rollback_pending_update_allocs()
            _emit_synthesized_terminal(
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                error_info=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INTERNAL,
                    retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                    field="mm.media",
                    message=str(exc),
                ),
            )
        except (BlobQuotaExceededError, TensorDeliveryError) as exc:
            _rollback_pending_update_allocs()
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
            _rollback_pending_update_allocs()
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
                err_code, err_scope, err_msg = _classify_post_acceptance_error(
                    str(exc),
                    phase=mapped.phase,
                    exc=exc,
                )
                if err_code == pb.common_pb2.ERROR_CODE_INTERNAL:
                    logger.exception("Unhandled error streaming request handle=%s", handle)
                else:
                    logger.warning(
                        "Classified post-acceptance error for handle=%s (code=%s): %s",
                        handle,
                        err_code,
                        err_msg,
                    )
                _emit_synthesized_terminal(
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    error_info=pb.common_pb2.ErrorInfo(
                        code=err_code,
                        retry_scope=err_scope,
                        message=err_msg,
                    ),
                )
        finally:
            _rollback_pending_update_allocs()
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
            if sess.closed:
                sess._prune_handle_delivery_state(handle)
            self._release_disagg_claim(req_state)
            self._release_lora_ref(req_state)
            self._unpin_input_blobs(sess.session_id, req_state)
            for seg_key in [k for k in sess.streaming_segments if k[0] == handle]:
                seg = sess.streaming_segments.pop(seg_key, None)
                if seg is not None:
                    self._unpin_streaming_segment_blob(sess.session_id, seg.blob_id)
            if removed:
                self.notify_counters_changed()

    async def _release_handoff_keys(self, keys: list[tuple[str, int]]) -> int:
        if not keys:
            return 0

        executor = getattr(self._llm, "_executor", None)
        release_fn = getattr(self._llm, "release_handoffs", None) or getattr(
            executor, "release_handoffs", None
        )
        if not callable(release_fn):
            return 0

        total_released = 0
        pending_keys: list[tuple[str, int]] = []
        for k in keys:
            if k in self._inflight_release_handoff_keys:
                # P1-13: another release for this key is currently in flight (e.g. a reused
                # disagg_request_id disconnected mid-release). Record it so the active caller
                # issues a follow-up release once its in-flight call finishes.
                self._pending_re_release_handoff_keys.add(k)
            elif k not in self._released_handoff_keys and k not in pending_keys:
                pending_keys.append(k)

        while pending_keys:
            batch = pending_keys
            pending_keys = []
            self._inflight_release_handoff_keys.update(batch)
            try:
                res = release_fn(batch)
                if inspect.isawaitable(res):
                    statuses = await res
                else:
                    statuses = res
            except Exception as exc:
                logger.warning("Failed to release undelivered handoffs on disconnect: %s", exc)
                statuses = None
            finally:
                self._inflight_release_handoff_keys.difference_update(batch)
                # Collect any keys that were requested for re-release while this batch was in flight.
                for k in batch:
                    if k in self._pending_re_release_handoff_keys:
                        self._pending_re_release_handoff_keys.discard(k)
                        self._released_handoff_keys.pop(k, None)
                        pending_keys.append(k)

            if statuses is None:
                continue

            released_count = 0
            pending_cancelled_count = 0
            status_list = list(statuses or ())
            for idx, st in enumerate(status_list):
                st_enum = _parse_release_handoff_status(st)
                if idx < len(batch) and st_enum in _TERMINAL_RELEASE_HANDOFF_STATUSES:
                    # Do not mark terminally released if a follow-up re-release was just queued.
                    if batch[idx] not in pending_keys:
                        self._released_handoff_keys[batch[idx]] = None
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
            total_released += released_count
        return total_released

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

    def _schedule_discarded_handoff_release(self, sess: _SessionState) -> None:
        """Schedule asynchronous backend release for handoffs dropped by oversized frame shrinking."""
        if not sess._discarded_handoff_keys:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (e.g. direct synchronous unit test): keys remain queued on
            # sess._discarded_handoff_keys for disconnect/explicit drain.
            return
        keys = list(dict.fromkeys(sess._discarded_handoff_keys))
        sess._discarded_handoff_keys.clear()
        task: asyncio.Task[object] = loop.create_task(self._release_handoff_keys(keys))
        self._bg_handoff_release_tasks.add(task)
        task.add_done_callback(self._bg_handoff_release_tasks.discard)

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

        def _collect_key(key: tuple[str, int]) -> None:
            if key not in seen:
                seen.add(key)
                keys.append(key)

        if sess._discarded_handoff_keys:
            for key in sess._discarded_handoff_keys:
                _collect_key(key)
            sess._discarded_handoff_keys.clear()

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

    def _check_request_pre_admission(
        self,
        sess: _SessionState,
        idx: int,
        has_handle: bool,
        handle: int,
        phase: int,
    ) -> ProtoMessage | None:
        """Run arrival-order handle/lifecycle checks shared by real and compact admission paths."""
        if not has_handle:
            return _make_rejected_request(
                idx,
                0,
                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                "request.handle is required",
                field="handle",
            )

        # Handles remain unique for the lifetime of the session and are never reused after
        # REQUEST_DONE or rejection (request.proto:28-31). Explicit handle 0 is valid.
        try:
            claimed = handle not in sess.inflight and sess.claim_handle(handle)
        except _HandleTrackerOverflowError as exc:
            return _make_rejected_request(
                idx,
                handle,
                pb.common_pb2.ERROR_CODE_OVERLOADED,
                str(exc),
                retry_scope=_submit_retry_scope_for_phase(phase),
                field="handle",
            )
        if not claimed:
            return _make_rejected_request(
                idx,
                handle,
                pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                f"duplicate handle {handle} in session",
                field="handle",
            )

        if self._engine_dead:
            return _make_rejected_request(
                idx,
                handle,
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                self._engine_dead_reason or "engine dead",
                retry_scope=_submit_retry_scope_for_phase(phase),
                engine_fatal=True,
            )

        if self._draining:
            return _make_rejected_request(
                idx,
                handle,
                pb.common_pb2.ERROR_CODE_DRAINING,
                "server is draining",
                retry_scope=_submit_retry_scope_for_phase(phase),
            )

        return None

    def _make_shutdown_rejection(self, idx: int, handle: int, phase: int) -> ProtoMessage:
        """Build an ENGINE_DEAD or DRAINING rejection for an aborted/cancelled admission item."""
        if self._engine_dead:
            return _make_rejected_request(
                idx,
                handle,
                pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                self._engine_dead_reason or "engine dead",
                retry_scope=_submit_retry_scope_for_phase(phase),
                engine_fatal=True,
            )
        return _make_rejected_request(
            idx,
            handle,
            pb.common_pb2.ERROR_CODE_DRAINING,
            "server is draining",
            retry_scope=_submit_retry_scope_for_phase(phase),
        )

    def _build_compact_overloaded_ack(
        self,
        sess: _SessionState,
        batch_seq: int,
        compact: _CompactOverloadedBatch,
        *,
        for_shutdown: bool = False,
    ) -> ProtoMessage:
        """Build a SubmitAck for a dequeued compact overflow entry using shared pre-admission checks."""
        rejected: list[ProtoMessage] = []
        handles = compact.handles
        has_handle_arr = compact.has_handle
        phases = compact.phases
        for idx in range(len(handles)):
            has_h = bool(has_handle_arr[idx])
            handle = int(handles[idx])
            phase = int(phases[idx])
            pre_rej = self._check_request_pre_admission(sess, idx, has_h, handle, phase)
            if pre_rej is not None:
                rejected.append(pre_rej)
                continue
            if for_shutdown:
                rejected.append(self._make_shutdown_rejection(idx, handle, phase))
            else:
                rejected.append(
                    _make_rejected_request(
                        idx,
                        handle,
                        pb.common_pb2.ERROR_CODE_OVERLOADED,
                        compact.reason,
                        retry_scope=_submit_retry_scope_for_phase(phase),
                    )
                )
        return pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)

    def _build_real_batch_shutdown_ack(
        self,
        sess: _SessionState,
        batch_seq: int,
        batch: ProtoMessage,
    ) -> ProtoMessage:
        """Build a DRAINING / ENGINE_DEAD SubmitAck for an unstarted queued real SubmitBatch."""
        rejected: list[ProtoMessage] = []
        for idx, req in enumerate(batch.requests):
            has_h = req.HasField("handle")
            handle = int(req.handle) if has_h else 0
            phase = int(req.phase)
            pre_rej = self._check_request_pre_admission(sess, idx, has_h, handle, phase)
            if pre_rej is not None:
                rejected.append(pre_rej)
                continue
            rejected.append(self._make_shutdown_rejection(idx, handle, phase))
        return pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)

    async def _handle_submit_batch(
        self,
        sess: _SessionState,
        batch: ProtoMessage,
        *,
        assigned_batch_seq: int | None = None,
    ) -> None:
        if batch.consumed_frame_seq:
            sess.advance_progress(int(batch.consumed_frame_seq))
        if assigned_batch_seq is not None:
            batch_seq = assigned_batch_seq
        else:
            sess.batch_seq += 1
            batch_seq = sess.batch_seq

        rejected: list[ProtoMessage] = []
        accepted_pairs: list[tuple[int, ProtoMessage, MappedRequest, int | None, list[int]]] = []
        pending_lora_added: list[ProtoMessage] = []
        batch_disagg_ids: set[int] = set()
        batch_lora_ids: set[int] = set()
        had_offloop_map = False
        batch_cuda_ipc_deadline: float | None = None
        max_concurrent_loras = self._effective_max_concurrent_loras(sess.capabilities)

        mapper = RequestMapper(
            sess.capabilities,
            blob_store=self._blob_store,
            lora_registry=self._lora_registry,
            logits_processor_registry=self._logits_processor_registry,
            negotiated_deliveries=sess.preferred_deliveries,
            allowed_kv_offload_dir=self._allowed_kv_offload_dir,
            max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
            cuda_ipc_device=self._cuda_device_index,
            cuda_ipc_timeout_s=self._cuda_ipc_timeout_s,
        )

        # Phase 1: Validate every request in the batch before launching any engine task (O1).
        # Wrap staging/mapping/revalidation so cancellation or any unexpected BaseException during
        # off-loop CUDA IPC mapping releases all exported mRoPE SharedTensorContainer handles
        # (both previously staged entries and any in-flight worker result).
        transferred_to_inflight = False
        ack_emitted = False
        try:
            for idx, req in enumerate(batch.requests):
                has_handle = req.HasField("handle")
                handle = int(req.handle) if has_handle else 0
                phase = int(req.phase)

                pre_rej = self._check_request_pre_admission(sess, idx, has_handle, handle, phase)
                if pre_rej is not None:
                    rejected.append(pre_rej)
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
                    max_seq_len_counts_whole_sequence=self._max_seq_len_counts_whole_sequence,
                    unservable_generation_defaults=self._unservable_generation_defaults,
                    oov_mm_placeholder_token_ids=self._oov_mm_placeholder_token_ids,
                )
                if err is not None:
                    rejected.append(
                        pb.common_pb2.RejectedRequest(index=idx, handle=handle, error=err)
                    )
                    continue

                # T07: enforce effective server-wide concurrent distinct LoRA adapter limit
                # across all sessions + already admitted requests in this batch.
                req_lora_id = _extract_request_lora_adapter_id(req_for_validate)
                if req_lora_id is not None and max_concurrent_loras > 0:
                    if (
                        req_lora_id not in self._active_lora_refcounts
                        and req_lora_id not in batch_lora_ids
                    ):
                        active_distinct = len(set(self._active_lora_refcounts) | batch_lora_ids)
                        if active_distinct >= max_concurrent_loras:
                            rejected.append(
                                _make_rejected_request(
                                    idx,
                                    handle,
                                    pb.common_pb2.ERROR_CODE_OVERLOADED,
                                    (
                                        f"concurrent active LoRA adapter limit "
                                        f"({max_concurrent_loras}) reached"
                                    ),
                                    retry_scope=_submit_retry_scope_for_phase(phase),
                                    field="lora",
                                )
                            )
                            continue

                req_for_map = req_for_validate

                # Map the request BEFORE mutating LoraRegistry so any mapper failure (SamplingParams,
                # TensorRef/blob/SHM decode, etc.) never leaks a LoRA slot or broadcasts LoraSetChanged.
                # Offload map() onto the dedicated bounded CUDA IPC pool when any TensorRef uses
                # cuda_ipc so open_cuda_ipc_ref never blocks the asyncio event loop or default pool.
                try:
                    if _request_has_cuda_ipc(req_for_map):
                        if self._cuda_ipc_pending >= self._cuda_ipc_max_pending:
                            rejected.append(
                                _make_rejected_request(
                                    idx,
                                    handle,
                                    pb.common_pb2.ERROR_CODE_OVERLOADED,
                                    (
                                        f"CUDA IPC import queue full "
                                        f"({self._cuda_ipc_max_pending} pending)"
                                    ),
                                    retry_scope=_submit_retry_scope_for_phase(phase),
                                )
                            )
                            continue
                        if batch_cuda_ipc_deadline is None:
                            batch_cuda_ipc_deadline = time.monotonic() + self._cuda_ipc_timeout_s
                        elif time.monotonic() >= batch_cuda_ipc_deadline:
                            raise wire_codec.CudaIpcTimeoutError(
                                f"SubmitBatch CUDA IPC deadline exceeded ({self._cuda_ipc_timeout_s}s)"
                            )
                        had_offloop_map = True
                        map_lock = threading.Lock()
                        state: _OffloopMapState = {"cancelled": False, "result": None}
                        cancel_ev = sess.cuda_ipc_cancel_event
                        deadline_val = batch_cuda_ipc_deadline

                        def _map_guarded(
                            _req_m: ProtoMessage = req_for_map,
                            _sid_m: int = sess.session_id,
                            _lock: threading.Lock = map_lock,
                            _state: _OffloopMapState = state,
                            _deadline: float = deadline_val,
                            _cancel_ev: threading.Event = cancel_ev,
                        ) -> MappedRequest:
                            result = mapper.map(
                                _req_m,
                                session_id=_sid_m,
                                cuda_ipc_deadline=_deadline,
                                cuda_ipc_cancel_event=_cancel_ev,
                            )
                            with _lock:
                                if not _state["cancelled"]:
                                    _state["result"] = result
                                    return result
                            _release_mapped_mrope_handles(result)
                            return result

                        try:
                            mapped = await self._run_cuda_ipc_in_pool(
                                _map_guarded,
                                deadline=deadline_val,
                            )
                        except BaseException as pool_exc:
                            with map_lock:
                                state["cancelled"] = True
                                late, state["result"] = state["result"], None
                            if late is not None:
                                _release_mapped_mrope_handles(late)
                            if (
                                isinstance(pool_exc, asyncio.CancelledError)
                                and not ack_emitted
                                and not sess.closed
                            ):
                                # Emit a complete SubmitAck covering already-decided rejections,
                                # staged entries, the cancelled request, and remaining unprocessed
                                # requests so shutdown force-cancel never drops a SubmitAck.
                                for (
                                    staged_idx,
                                    _staged_req,
                                    staged_mapped,
                                    _staged_lora,
                                    _staged_blobs,
                                ) in accepted_pairs:
                                    _release_mapped_mrope_handles(staged_mapped)
                                    rejected.append(
                                        self._make_shutdown_rejection(
                                            staged_idx,
                                            staged_mapped.handle,
                                            int(staged_mapped.phase),
                                        )
                                    )
                                accepted_pairs = []
                                rejected.append(self._make_shutdown_rejection(idx, handle, phase))
                                for rem_idx in range(idx + 1, len(batch.requests)):
                                    rem_req = batch.requests[rem_idx]
                                    rem_has_h = rem_req.HasField("handle")
                                    rem_h = int(rem_req.handle) if rem_has_h else 0
                                    rem_phase = int(rem_req.phase)
                                    rem_pre = self._check_request_pre_admission(
                                        sess, rem_idx, rem_has_h, rem_h, rem_phase
                                    )
                                    if rem_pre is not None:
                                        rejected.append(rem_pre)
                                    else:
                                        rejected.append(
                                            self._make_shutdown_rejection(rem_idx, rem_h, rem_phase)
                                        )
                                rejected.sort(key=lambda r: int(r.index))
                                sess.enqueue_ack(
                                    pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)
                                )
                                ack_emitted = True
                            raise
                        with map_lock:
                            state["result"] = None  # caller owns `mapped` now
                    else:
                        mapped = mapper.map(req_for_map, session_id=sess.session_id)
                except Exception as exc:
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
                    elif self._draining:
                        rejected.append(
                            _make_rejected_request(
                                idx,
                                handle,
                                pb.common_pb2.ERROR_CODE_DRAINING,
                                "server is draining",
                                retry_scope=_submit_retry_scope_for_phase(phase),
                            )
                        )
                    elif isinstance(exc, wire_codec.CudaIpcTimeoutError):
                        rejected.append(
                            _make_rejected_request(
                                idx,
                                handle,
                                pb.common_pb2.ERROR_CODE_OVERLOADED,
                                str(exc),
                                retry_scope=_submit_retry_scope_for_phase(phase),
                            )
                        )
                    else:
                        rejected.append(
                            _make_rejected_request(
                                idx,
                                handle,
                                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                                str(exc),
                            )
                        )
                    continue

                # Re-check global LoRA concurrency cap after an off-loop await (another concurrent
                # SubmitBatch may have admitted an adapter while asyncio.to_thread ran).
                if req_lora_id is not None and max_concurrent_loras > 0:
                    if (
                        req_lora_id not in self._active_lora_refcounts
                        and req_lora_id not in batch_lora_ids
                    ):
                        active_distinct = len(set(self._active_lora_refcounts) | batch_lora_ids)
                        if active_distinct >= max_concurrent_loras:
                            _release_mapped_mrope_handles(mapped)
                            rejected.append(
                                _make_rejected_request(
                                    idx,
                                    handle,
                                    pb.common_pb2.ERROR_CODE_OVERLOADED,
                                    (
                                        f"concurrent active LoRA adapter limit "
                                        f"({max_concurrent_loras}) reached"
                                    ),
                                    retry_scope=_submit_retry_scope_for_phase(phase),
                                    field="lora",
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
                                _make_rejected_request(
                                    idx, handle, err_code, str(exc), field="lora"
                                )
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
                if req_lora_id is not None:
                    batch_lora_ids.add(req_lora_id)
                input_blob_ids = _extract_input_blob_ids(req_for_map)
                accepted_pairs.append((idx, req_for_map, mapped, req_lora_id, input_blob_ids))

            # Revalidate staged entries after any off-loop CUDA IPC mapping yield so engine death,
            # draining, or another session claiming a staged disagg_request_id or global LoRA slot
            # cannot be bypassed across the off-loop await.
            if had_offloop_map and accepted_pairs:
                if self._engine_dead or self._draining:
                    for (
                        req_idx,
                        _req_for_map,
                        mapped,
                        _req_lora_id,
                        _input_blob_ids,
                    ) in accepted_pairs:
                        reval_phase = int(mapped.phase)
                        _release_mapped_mrope_handles(mapped)
                        if self._engine_dead:
                            rejected.append(
                                _make_rejected_request(
                                    req_idx,
                                    mapped.handle,
                                    pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                                    self._engine_dead_reason or "engine dead",
                                    retry_scope=_submit_retry_scope_for_phase(reval_phase),
                                    engine_fatal=True,
                                )
                            )
                        else:
                            rejected.append(
                                _make_rejected_request(
                                    req_idx,
                                    mapped.handle,
                                    pb.common_pb2.ERROR_CODE_DRAINING,
                                    "server is draining",
                                    retry_scope=_submit_retry_scope_for_phase(reval_phase),
                                )
                            )
                    accepted_pairs = []
                    rejected.sort(key=lambda r: int(r.index))
                else:
                    revalidated_pairs: list[
                        tuple[int, ProtoMessage, MappedRequest, int | None, list[int]]
                    ] = []
                    reval_disagg_ids: set[int] = set()
                    reval_lora_ids: set[int] = set()
                    for req_idx, req_for_map, mapped, req_lora_id, input_blob_ids in accepted_pairs:
                        reval_phase = int(mapped.phase)
                        reval_did: int | None = None
                        if (
                            reval_phase == pb.common_pb2.PHASE_CONTEXT_ONLY
                            and mapped.disaggregated_params is not None
                            and getattr(mapped.disaggregated_params, "disagg_request_id", None)
                            is not None
                        ):
                            reval_did = int(mapped.disaggregated_params.disagg_request_id)
                            if (
                                reval_did in self._active_disagg_ids
                                or reval_did in reval_disagg_ids
                            ):
                                _release_mapped_mrope_handles(mapped)
                                rejected.append(
                                    _make_rejected_request(
                                        req_idx,
                                        mapped.handle,
                                        pb.common_pb2.ERROR_CODE_ALREADY_EXISTS,
                                        f"disagg.request_id={reval_did} is already active on this ctx instance",
                                        retry_scope=pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID,
                                        field="disagg.request_id",
                                    )
                                )
                                continue
                        if req_lora_id is not None and max_concurrent_loras > 0:
                            if (
                                req_lora_id not in self._active_lora_refcounts
                                and req_lora_id not in reval_lora_ids
                            ):
                                active_distinct = len(
                                    set(self._active_lora_refcounts) | reval_lora_ids
                                )
                                if active_distinct >= max_concurrent_loras:
                                    _release_mapped_mrope_handles(mapped)
                                    rejected.append(
                                        _make_rejected_request(
                                            req_idx,
                                            mapped.handle,
                                            pb.common_pb2.ERROR_CODE_OVERLOADED,
                                            (
                                                f"concurrent active LoRA adapter limit "
                                                f"({max_concurrent_loras}) reached"
                                            ),
                                            retry_scope=_submit_retry_scope_for_phase(reval_phase),
                                            field="lora",
                                        )
                                    )
                                    continue
                        if reval_did is not None:
                            reval_disagg_ids.add(reval_did)
                        if req_lora_id is not None:
                            reval_lora_ids.add(req_lora_id)
                        revalidated_pairs.append(
                            (req_idx, req_for_map, mapped, req_lora_id, input_blob_ids)
                        )
                    accepted_pairs = revalidated_pairs
                    rejected.sort(key=lambda r: int(r.index))

            # Phase 2 (O1 invariant): Enqueue SubmitAck BEFORE LoraSetChanged and before launching tasks.
            ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)
            sess.enqueue_ack(ack)
            ack_emitted = True
            if pending_lora_added:
                self.broadcast_lora_set_changed(
                    pb.common_pb2.LoraSetChanged(added=pending_lora_added)
                )

            # Phase 3: Register inflight state and spawn per-request tasks (engine submission + media
            # loading runs inside _run_request so _reader never blocks on slow remote media downloads).
            transferred_to_inflight = True
        finally:
            if not transferred_to_inflight:
                for _req_idx, _req, mapped, _req_lora_id, _input_blob_ids in accepted_pairs:
                    _release_mapped_mrope_handles(mapped)
        for _req_idx, _req, mapped, req_lora_id, input_blob_ids in accepted_pairs:
            if not mapped.streaming:
                sess._non_streaming_handles.add(mapped.handle)
            pinned_ids = self._pin_input_blobs(sess.session_id, input_blob_ids)
            req_state = _InflightRequest(
                handle=mapped.handle,
                mapped=mapped,
                host_accept_ns=self._clock_ns(),
                engine_request_id=0,
                lora_adapter_id=req_lora_id,
                pinned_input_blob_ids=pinned_ids,
            )
            pending_reason = sess._pending_cancel_handles.get(mapped.handle)
            if pending_reason is not None:
                sess._pending_cancel_handles[mapped.handle] = None
            if pending_reason is None and (
                sess._pending_cancel_all_reason is not None
                and batch_seq <= sess._pending_cancel_all_batch_seq
            ):
                pending_reason = sess._pending_cancel_all_reason
            if pending_reason is not None:
                req_state.cancelled_reason = pending_reason
            if req_lora_id is not None:
                self._acquire_lora_ref(req_lora_id)
            if mapped.phase == pb.common_pb2.PHASE_AGGREGATED:
                self.disagg_counters.accepted_aggregated += 1
            elif mapped.phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                self.disagg_counters.accepted_context_only += 1
                did = getattr(mapped.disaggregated_params, "disagg_request_id", None)
                if did is not None:
                    did_int = int(did)
                    req_state.disagg_request_id = did_int
                    req_state.engine_request_id = did_int
                    self._active_disagg_ids[did_int] = req_state
                    default_inst = (
                        self._capabilities.disagg.instance_id
                        if self._capabilities.HasField("disagg")
                        else ""
                    )
                    self._released_handoff_keys.pop((default_inst, did_int), None)
                    for prev_key in [k for k in self._released_handoff_keys if k[1] == did_int]:
                        self._released_handoff_keys.pop(prev_key, None)
            elif mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                self.disagg_counters.accepted_generation_only += 1
                did = getattr(mapped.disaggregated_params, "disagg_request_id", None)
                if did is not None:
                    did_int = int(did)
                    req_state.disagg_request_id = did_int
                    req_state.engine_request_id = did_int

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
                _sess._prune_handle_delivery_state(_req.handle)
                self._release_disagg_claim(_req)
                self._release_lora_ref(_req)
                self._unpin_input_blobs(_sess.session_id, _req)
                if removed:
                    self.notify_counters_changed()

            task.add_done_callback(_cleanup_unstarted_task)
        if accepted_pairs:
            self.notify_counters_changed()

    def _release_pending_admission_handles(
        self,
        sess: _SessionState,
        handles: Sequence[int],
    ) -> None:
        """Decrement per-handle pending-admission refcounts and drop entries at zero."""
        for h in handles:
            cur = sess._pending_admission_handle_counts.get(h, 0)
            if cur <= 1:
                sess._pending_admission_handle_counts.pop(h, None)
                sess._pending_cancel_handles.pop(h, None)
            else:
                sess._pending_admission_handle_counts[h] = cur - 1

    def _clear_admission_queue_state(self, sess: _SessionState) -> None:
        """Reset all per-session background admission queue state and counters."""
        sess._admission_active = False
        sess._admission_queue.clear()
        sess._admission_queued_cuda_ipc_batches = 0
        sess._admission_queued_requests = 0
        sess._pending_cancel_handles.clear()
        sess._pending_admission_handle_counts.clear()
        sess._pending_cancel_all_reason = None
        sess._pending_cancel_all_batch_seq = 0

    def _enqueue_submit_batch_for_session(
        self,
        sess: _SessionState,
        batch: ProtoMessage,
    ) -> None:
        """Queue ``batch`` for per-session ordered background admission (keeps _reader unblocked).

        Never closes the session on backlog. Real batches are bounded by:
          - ``_MAX_PENDING_CUDA_IPC_ADMISSION_BATCHES_PER_SESSION`` for batches carrying CUDA IPC
            refs (each can hold the worker up to ``_cuda_ipc_timeout_s``), and
          - remaining in-flight request headroom ``max(1, max_inflight_requests - len(inflight))``
            (or ``_DEFAULT_MAX_QUEUED_ADMISSION_REQUESTS`` when ``max_inflight_requests == 0``).
        Batches exceeding either cap are stored in compact wire-sized form (dropping the heavy
        SubmitBatch payload) and evaluated in strict arrival order at dequeue time with the same
        per-request checks as ``_handle_submit_batch``.
        """
        if batch.consumed_frame_seq:
            sess.advance_progress(int(batch.consumed_frame_seq))

        num_reqs = len(batch.requests)
        has_cuda_ipc = any(_request_has_cuda_ipc(r) for r in batch.requests)
        max_inflight = int(sess.limits.max_inflight_requests)
        req_cap = (
            max(1, max_inflight - len(sess.inflight))
            if max_inflight > 0
            else _DEFAULT_MAX_QUEUED_ADMISSION_REQUESTS
        )
        cuda_ipc_full = (
            has_cuda_ipc
            and sess._admission_queued_cuda_ipc_batches
            >= _MAX_PENDING_CUDA_IPC_ADMISSION_BATCHES_PER_SESSION
        )
        req_cap_full = (sess._admission_queued_requests + num_reqs) > req_cap

        sess.batch_seq += 1
        assigned_batch_seq = sess.batch_seq

        if cuda_ipc_full or req_cap_full:
            reason = (
                (
                    f"session pending CUDA IPC SubmitBatch admission queue full "
                    f"({_MAX_PENDING_CUDA_IPC_ADMISSION_BATCHES_PER_SESSION})"
                )
                if cuda_ipc_full
                else (f"session pending SubmitBatch request queue full ({req_cap} requests)")
            )
            handles_arr: array.array[int] = array.array("Q")
            has_handle_arr = bytearray(num_reqs)
            phases_arr = bytearray(num_reqs)
            for idx, req in enumerate(batch.requests):
                if req.HasField("handle"):
                    has_handle_arr[idx] = 1
                    handles_arr.append(int(req.handle) & 0xFFFFFFFFFFFFFFFF)
                else:
                    handles_arr.append(0)
                phases_arr[idx] = int(req.phase) & 0xFF
            compact = _CompactOverloadedBatch(
                handles=handles_arr,
                has_handle=has_handle_arr,
                phases=phases_arr,
                reason=reason,
            )
            sess._admission_queue.append(
                _QueuedAdmissionEntry(
                    batch_seq=assigned_batch_seq,
                    compact=compact,
                )
            )
            if sess._admission_task is None or sess._admission_task.done():
                sess._admission_task = asyncio.create_task(self._run_session_admission_worker(sess))
            return

        real_handles_list: list[int] = []
        for req in batch.requests:
            if req.HasField("handle"):
                h = int(req.handle)
                real_handles_list.append(h)
                sess._pending_cancel_handles.setdefault(h, None)
                sess._pending_admission_handle_counts[h] = (
                    sess._pending_admission_handle_counts.get(h, 0) + 1
                )

        if has_cuda_ipc:
            sess._admission_queued_cuda_ipc_batches += 1
        sess._admission_queued_requests += num_reqs
        sess._admission_queue.append(
            _QueuedAdmissionEntry(
                batch_seq=assigned_batch_seq,
                batch=batch,
                has_cuda_ipc=has_cuda_ipc,
                num_requests=num_reqs,
                real_handles=tuple(real_handles_list),
            )
        )
        if sess._admission_task is None or sess._admission_task.done():
            sess._admission_task = asyncio.create_task(self._run_session_admission_worker(sess))

    async def _run_session_admission_worker(self, sess: _SessionState) -> None:
        """Process queued SubmitBatches for one session in strict FIFO order."""
        try:
            while not sess.closed:
                if not sess._admission_queue:
                    self._clear_admission_queue_state(sess)
                    sess.outbox_event.set()
                    return
                entry = sess._admission_queue.popleft()
                if entry.batch is not None:
                    if entry.has_cuda_ipc:
                        sess._admission_queued_cuda_ipc_batches = max(
                            0, sess._admission_queued_cuda_ipc_batches - 1
                        )
                    sess._admission_queued_requests = max(
                        0, sess._admission_queued_requests - entry.num_requests
                    )
                sess._admission_active = True
                try:
                    if entry.compact is not None:
                        ack = self._build_compact_overloaded_ack(
                            sess, entry.batch_seq, entry.compact
                        )
                        sess.enqueue_ack(ack)
                    elif entry.batch is not None:
                        await self._handle_submit_batch(
                            sess,
                            entry.batch,
                            assigned_batch_seq=entry.batch_seq,
                        )
                finally:
                    if entry.real_handles:
                        self._release_pending_admission_handles(sess, entry.real_handles)
                    if not sess._admission_queue:
                        self._clear_admission_queue_state(sess)
                        sess.outbox_event.set()
                if sess._admission_queue and not sess.closed:
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            if not sess.closed:
                while sess._admission_queue:
                    rem_entry = sess._admission_queue.popleft()
                    if rem_entry.batch is not None:
                        if rem_entry.has_cuda_ipc:
                            sess._admission_queued_cuda_ipc_batches = max(
                                0, sess._admission_queued_cuda_ipc_batches - 1
                            )
                        sess._admission_queued_requests = max(
                            0, sess._admission_queued_requests - rem_entry.num_requests
                        )
                        sess.enqueue_ack(
                            self._build_real_batch_shutdown_ack(
                                sess, rem_entry.batch_seq, rem_entry.batch
                            )
                        )
                    elif rem_entry.compact is not None:
                        sess.enqueue_ack(
                            self._build_compact_overloaded_ack(
                                sess,
                                rem_entry.batch_seq,
                                rem_entry.compact,
                                for_shutdown=True,
                            )
                        )
                sess.outbox_event.set()
            self._clear_admission_queue_state(sess)
            raise
        except Exception as exc:
            self._clear_admission_queue_state(sess)
            logger.exception(
                "Session %d background SubmitBatch admission worker failed: %s",
                sess.session_id,
                exc,
            )
            sess.outbox_event.set()

    def _handle_cancel_batch(self, sess: _SessionState, cancel_batch: ProtoMessage) -> None:
        if cancel_batch.consumed_frame_seq:
            sess.advance_progress(int(cancel_batch.consumed_frame_seq))
        has_pending_admission = sess._admission_active or bool(sess._admission_queue)
        if cancel_batch.all:
            reason = (
                int(cancel_batch.all_reason)
                if cancel_batch.all_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            for req_state in list(sess.inflight.values()):
                self._cancel_request_state(req_state, reason)
            if has_pending_admission:
                sess._pending_cancel_all_reason = reason
                sess._pending_cancel_all_batch_seq = sess.batch_seq
            return

        for item in cancel_batch.cancels:
            target_h = int(item.handle)
            reason = (
                int(item.reason)
                if item.reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            req_state = sess.inflight.get(target_h)
            if req_state is None:
                if has_pending_admission and target_h in sess._pending_cancel_handles:
                    sess._pending_cancel_handles[target_h] = reason
                continue  # Idempotent no-op for unknown or already completed handles.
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
        watchdog_task: asyncio.Task[None] | None = None
        watchdog_teardown_started = False
        pending_out_msg: ProtoMessage | bytes | None = None
        client_eof = asyncio.Event()
        client_disconnected = asyncio.Event()
        clean_half_close_exit = False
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
                host_clock_ns=self._clock_ns(),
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

            def _on_rpc_done(_ctx: object) -> None:
                if context.cancelled():
                    client_disconnected.set()
                    sess.outbox_event.set()
                    if session_id in self._deferred_blob_cleanup_handles:
                        self._cancel_deferred_blob_cleanup(session_id)
                        self._blob_store.release_session(session_id)

            if hasattr(context, "add_done_callback"):
                context.add_done_callback(_on_rpc_done)

            async def _reader() -> None:
                req_iter = request_iterator.__aiter__()
                try:
                    while True:
                        try:
                            msg = await req_iter.__anext__()
                        except StopAsyncIteration:
                            return
                        except asyncio.CancelledError:
                            client_disconnected.set()
                            raise
                        except Exception as exc:
                            logger.debug("Session %d reader exited: %s", session_id, exc)
                            client_disconnected.set()
                            return

                        if sess.closed or (not self._engine_dead and sess.slow_consumer_tripped):
                            return
                        try:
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
                                if (
                                    sess._admission_active
                                    or sess._admission_queue
                                    or any(_request_has_cuda_ipc(r) for r in sb.requests)
                                ):
                                    self._enqueue_submit_batch_for_session(sess, sb)
                                else:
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
                            logger.exception(
                                "Session %d internal error handling ClientMessage", session_id
                            )
                            reader_error.append(
                                (
                                    grpc.StatusCode.INTERNAL,
                                    f"internal error handling client message: {exc}",
                                )
                            )
                            sess.outbox_event.set()
                            return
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

            # B10: On grpc.aio (output_mode != "native_envelope"), run a lightweight per-session
            # watchdog polling every stall_check_s (awakened immediately on slow_consumer_event) so
            # that even if the writer is parked inside `yield` under HTTP/2 flow control, a hard
            # backpressure / stall breach immediately tears down in-flight requests, outbox
            # handoffs, and session blobs and promotes the next iteration-stats subscriber.
            if not use_envelope:

                async def _slow_consumer_watchdog() -> None:
                    nonlocal watchdog_teardown_started
                    while not sess.closed:
                        if not self._engine_dead and sess.check_hard_backpressure():
                            watchdog_teardown_started = True
                            sess.watchdog_closed = True
                            sess.closed = True
                            sess.cuda_ipc_cancel_event.set()
                            sess.outbox_event.set()
                            self._promote_next_iter_stats_subscriber(session_id)
                            if sess._admission_task is not None and not sess._admission_task.done():
                                sess._admission_task.cancel()
                                await asyncio.shield(
                                    asyncio.gather(sess._admission_task, return_exceptions=True)
                                )
                            tasks_to_cancel: list[asyncio.Task[object]] = []
                            reqs_snapshot = list(sess.inflight.values())
                            for req_state in reqs_snapshot:
                                self._cancel_request_state(
                                    req_state, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                                )
                                if req_state.task is not None:
                                    tasks_to_cancel.append(req_state.task)
                            if tasks_to_cancel:
                                await asyncio.shield(
                                    asyncio.gather(*tasks_to_cancel, return_exceptions=True)
                                )
                            removed_any = False
                            for req_state in reqs_snapshot:
                                if req_state.engine_handle is None:
                                    _release_mapped_mrope_handles(req_state.mapped)
                                if sess.inflight.get(req_state.handle) is req_state:
                                    del sess.inflight[req_state.handle]
                                    removed_any = True
                                self._release_disagg_claim(req_state)
                                self._release_lora_ref(req_state)
                                self._unpin_input_blobs(session_id, req_state)
                            if removed_any:
                                self.notify_counters_changed()
                            # Release outbox handoffs only (leave pending_out_msg to finally
                            # because grpc.aio may still finish transmitting it).
                            await asyncio.shield(
                                self._release_undelivered_handoffs(sess, pending_out_msg=None)
                            )
                            self._blob_store.release_session(session_id)
                            return
                        wait_sc = asyncio.create_task(sess.slow_consumer_event.wait())
                        try:
                            done, _ = await asyncio.wait((wait_sc,), timeout=stall_check_s)
                            if not done:
                                wait_sc.cancel()
                                await asyncio.gather(wait_sc, return_exceptions=True)
                        except asyncio.CancelledError:
                            if not wait_sc.done():
                                wait_sc.cancel()
                                await asyncio.gather(wait_sc, return_exceptions=True)
                            raise

                watchdog_task = asyncio.create_task(_slow_consumer_watchdog())

            just_woke = False
            while True:
                if sess.watchdog_closed:
                    await context.abort(
                        grpc.StatusCode.UNAVAILABLE,
                        sess.slow_consumer_reason or "slow consumer",
                    )
                    return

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
                        if sess.watchdog_closed:
                            await context.abort(
                                grpc.StatusCode.UNAVAILABLE,
                                sess.slow_consumer_reason or "slow consumer",
                            )
                            return
                        if is_dead:
                            return
                        continue
                else:
                    out_msg = sess.pop_next_server_message(aggregate_queued_rows=aggregate_rows)
                    if out_msg is not None:
                        pending_out_msg = out_msg
                        yield out_msg
                        pending_out_msg = None
                        if sess.watchdog_closed:
                            await context.abort(
                                grpc.StatusCode.UNAVAILABLE,
                                sess.slow_consumer_reason or "slow consumer",
                            )
                            return
                        if (
                            out_msg.WhichOneof("payload") == "notice"
                            and out_msg.notice.kind
                            == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                        ):
                            return
                        continue

                if (
                    client_eof.is_set()
                    and not sess.inflight
                    and not sess.outbox
                    and not sess._admission_active
                    and not sess._admission_queue
                ):
                    clean_half_close_exit = (
                        not client_disconnected.is_set()
                        and not context.cancelled()
                        and not reader_error
                        and not sess.watchdog_closed
                        and not sess.slow_consumer_tripped
                    )
                    return

                sess.outbox_event.clear()
                if (
                    sess.outbox
                    or reader_error
                    or sess.watchdog_closed
                    or (not self._engine_dead and sess.slow_consumer_tripped)
                    or client_disconnected.is_set()
                    or context.cancelled()
                ):
                    continue
                if (
                    client_eof.is_set()
                    and not sess.inflight
                    and not sess._admission_active
                    and not sess._admission_queue
                ):
                    clean_half_close_exit = (
                        not client_disconnected.is_set()
                        and not context.cancelled()
                        and not reader_error
                        and not sess.watchdog_closed
                        and not sess.slow_consumer_tripped
                    )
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
            sess.cuda_ipc_cancel_event.set()
            self._sessions.pop(session_id, None)
            self._promote_next_iter_stats_subscriber(session_id)

            if watchdog_task is not None:
                if not watchdog_teardown_started:
                    watchdog_task.cancel()
                await asyncio.gather(watchdog_task, return_exceptions=True)

            if reader_task is not None:
                reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)

            if sess._admission_task is not None and not sess._admission_task.done():
                sess._admission_task.cancel()
                await asyncio.gather(sess._admission_task, return_exceptions=True)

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
            # Defense in depth: clean up any inflight entry, disagg claim, LoRA refcount,
            # input blob pins, or mRoPE handle that was never entered.
            removed_any = False
            for req_state in remaining_reqs:
                if req_state.engine_handle is None:
                    _release_mapped_mrope_handles(req_state.mapped)
                if sess.inflight.get(req_state.handle) is req_state:
                    del sess.inflight[req_state.handle]
                    removed_any = True
                self._release_disagg_claim(req_state)
                self._release_lora_ref(req_state)
                self._unpin_input_blobs(session_id, req_state)
            if removed_any:
                self.notify_counters_changed()

            # Drain any undelivered CONTEXT_DONE handoffs remaining in outbox (or mid-yield)
            # and release them on the backend (session.proto:17-20).
            await self._release_undelivered_handoffs(sess, pending_out_msg=pending_out_msg)

            # On clean client half-close, release session input blobs immediately while deferring
            # output blob / SHM / CUDA IPC cleanup for a bounded grace window so trailing reads of
            # the final frames succeed without NOT_FOUND/ENOENT. When no output blobs/SHM/CUDA IPC
            # were produced by this session, release everything immediately. Disconnects, cancels,
            # and aborts also reclaim everything immediately.
            if clean_half_close_exit:
                release_inputs_fn = getattr(self._blob_store, "release_session_inputs", None)
                if callable(release_inputs_fn):
                    release_inputs_fn(session_id)
                if (
                    sess.produced_out_of_band_outputs
                    and self._blob_store.session_used_bytes(session_id) > 0
                ):
                    self._schedule_deferred_session_blob_release(session_id)
                else:
                    self._blob_store.release_session(session_id)
            else:
                self._cancel_deferred_blob_cleanup(session_id)
                self._blob_store.release_session(session_id)


__all__ = [
    "DisaggCounters",
    "EngineRuntimeAdapter",
    "SessionServiceServicer",
    "TrtllmRuntimeAdapter",
    "resolve_runtime_adapter",
]
