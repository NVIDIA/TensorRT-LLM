# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ServeEngineLLM facade implementing the OpenAIServer AsyncLLM interface over trtllm.engine.v1."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextvars
import copy
import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import signal
import sys
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast
from urllib.parse import urlparse

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.llmapi.engine_client.grpc.blobs import BlobClient, TensorData
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    ControlClient,
    iteration_stats_proto_to_native,
    kv_event_batch_proto_to_native,
    load_info_proto_to_iteration_stat,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineClientError,
    EngineRequestError,
    EngineStartupError,
    EngineUnavailableError,
    EngineUnsupportedError,
    is_client_fault_error_code,
    make_completion_output,
    make_logprob,
    redact_addresses,
)
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import (
    DecodedPromptLogprobs,
    DecodedRow,
    DecodedTimeBreakdown,
    finish_reason_to_str,
)
from tensorrt_llm.llmapi.engine_client.grpc.handoff import (
    ClientDisaggregatedParams,
    signed_handoff_to_disaggregated_params,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    MappedRequest,
    RequestMapper,
    apply_prompt_truncation,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream, SessionClient
from tensorrt_llm.llmapi.engine_client.grpc.thinking_budget import (
    BudgetTrigger,
    ThinkingBudgetMonitor,
    ThinkingBudgetSpec,
)
from tensorrt_llm.logger import logger

from .media import chat_media_references
from .postproc_dispatch import GenerateCounter
from .postproc_pool import (
    PostprocError,
    PostprocOverflowError,
    PostprocPool,
    PPOutputFinished,
    PPPrefillReady,
    PPPromptInfo,
    PPResult,
    PPTokenDelta,
    PPTokenLogprob,
    PPUsage,
    _ProtocolPostprocSession,
    create_postproc_pool,
)

if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, Response

    from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
    from tensorrt_llm.serve.detokenize import IncrementalDetokenizer
    from tensorrt_llm.serve.openai_protocol import UCompletionRequest


_AsgiMessage = Mapping[str, object]
_AsgiReceive = Callable[[], Awaitable[_AsgiMessage]]
_AsgiSend = Callable[[_AsgiMessage], Awaitable[None]]
_AsgiApp = Callable[[Mapping[str, object], _AsgiReceive, _AsgiSend], Awaitable[None]]


class _CompletionOutputLike(Protocol):
    index: int
    text: str
    token_ids: list[int]
    cumulative_logprob: float | None
    logprobs: list[object]
    prompt_logprobs: list[object] | None
    finish_reason: Literal["stop", "length", "timeout", "cancelled"] | None
    stop_reason: int | str | None
    generation_logits: object
    additional_context_outputs: dict[str, object] | None
    additional_generation_outputs: dict[str, object] | None
    disaggregated_params: object
    request_perf_metrics: object
    _last_text_len: int
    _last_token_ids_len: int
    _last_logprobs_len: int
    _postprocess_result: object
    _spec_dec_counters: object


@dataclasses.dataclass(frozen=True, slots=True)
class _SpecDecCountersCompat:
    """Lightweight mirror of executor.result._SpecDecCounters for _build_spec_decode_stats."""

    per_pos_drafted: list[int] | None = None
    per_pos_accepted: list[int] | None = None
    spec_dec_totals: tuple[int, int] | None = None


def _spec_proto_to_counters(
    spec: ProtoMessage,
) -> tuple[object, dict[str, object]] | None:
    """Convert FinalInfo.spec to (CompletionOutput._spec_dec_counters, plain PP dict)."""
    total_d = int(spec.total_drafted)
    total_a = int(spec.total_accepted)
    drafted_per_pos = [int(x) for x in spec.drafted_per_pos]
    accepted_per_pos = [int(x) for x in spec.accepted_per_pos]
    if total_d <= 0 and not drafted_per_pos and not accepted_per_pos:
        return None
    if not drafted_per_pos and total_d > 0:
        drafted_per_pos = [total_d]
    if not accepted_per_pos and total_d > 0:
        accepted_per_pos = [total_a]
    totals = (total_a, total_d)
    plain: dict[str, object] = {
        "spec_dec_totals": totals,
        "per_pos_drafted": tuple(drafted_per_pos),
        "per_pos_accepted": tuple(accepted_per_pos),
    }
    try:
        from tensorrt_llm.executor.result import _SpecDecCounters

        counters: object = _SpecDecCounters(
            per_pos_drafted=drafted_per_pos,
            per_pos_accepted=accepted_per_pos,
            spec_dec_totals=totals,
        )
    except (ImportError, ModuleNotFoundError):
        counters = _SpecDecCountersCompat(
            per_pos_drafted=drafted_per_pos,
            per_pos_accepted=accepted_per_pos,
            spec_dec_totals=totals,
        )
    return counters, plain


class _AdaptableServer(Protocol):
    app: FastAPI
    get_server_info: Callable[[], Awaitable[JSONResponse]]
    create_error_response: Callable[[str, str, HTTPStatus], Response]

    def _create_not_supported_error(self, message: str) -> Response: ...


__all__ = [
    "DEFAULT_CONTROL_TIMEOUT_S",
    "DEFAULT_ENGINE_LOST_TIMEOUT_S",
    "DEFAULT_READY_TIMEOUT_S",
    "EngineGrpcLLM",
    "HEALTH_POLL_SECONDS",
    "ServeEngineLLM",
    "ServeEngineRequestOutput",
    "adapt_server",
]

DEFAULT_READY_TIMEOUT_S = 1800.0
DEFAULT_CONTROL_TIMEOUT_S = 5.0
DEFAULT_ENGINE_LOST_TIMEOUT_S = 30.0
HEALTH_POLL_SECONDS = 5.0
_KV_EVENTS_BUFFER_MAXLEN = 65536
_MAX_DISAGG_INSPECT_BYTES = 1024 * 1024  # 1 MiB cap for ASGI body bucket inspection


def _steady_clock_now_seconds() -> float:
    """Return current steady-clock timestamp in seconds aligned with OpenAIServer."""
    try:
        from tensorrt_llm._utils import get_global_steady_clock_now_in_seconds

        return float(get_global_steady_clock_now_in_seconds())
    except Exception:
        return time.monotonic()


def _tensor_len_dim0(tensor: object) -> int:
    """Return length along dim=0 of a tensor-like object (or 0 if empty/unknown)."""
    if tensor is None:
        return 0
    shape = getattr(tensor, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    if isinstance(tensor, (list, tuple)):
        return len(tensor)
    return 0


_GENERATION_PATHS = frozenset(
    {"/v1/completions", "/v1/chat/completions", "/v1/responses", "/v1/messages"}
)

# Serving-side disaggregated request bucket & counter names.
BUCKET_AGGREGATED = "aggregated"
REQUEST_TYPE_CONTEXT_ONLY = "context_only"
REQUEST_TYPE_GENERATION_ONLY = "generation_only"
SERVE_COUNTER_HTTP_RECEIVED_BUCKETS: Mapping[str, str] = {
    REQUEST_TYPE_CONTEXT_ONLY: "http_received.context_only",
    REQUEST_TYPE_GENERATION_ONLY: "http_received.generation_only",
    BUCKET_AGGREGATED: "http_received.aggregated",
}
SERVE_COUNTER_HTTP_REJECTED = "http_rejected"


@dataclasses.dataclass
class _HttpRequest:
    """One generation HTTP request being served; ``sent`` once a request was sent to the engine."""

    sent: bool = False


_HTTP_REQUEST: contextvars.ContextVar[_HttpRequest | None] = contextvars.ContextVar(
    "engine_grpc_http_request", default=None
)


def _http_bucket(body: bytes, msgpack: bool) -> str:
    """Extract disaggregated request bucket from generation HTTP request body."""
    try:
        if msgpack:
            import msgspec

            payload = msgspec.msgpack.decode(body)
        else:
            payload = json.loads(body)
    except Exception:
        return BUCKET_AGGREGATED
    if not isinstance(payload, dict):
        return BUCKET_AGGREGATED
    dp = payload.get("disaggregated_params")
    req_type = dp.get("request_type") if isinstance(dp, dict) else None
    if isinstance(req_type, str):
        req_type = req_type.lower()
    if req_type in (REQUEST_TYPE_CONTEXT_ONLY, REQUEST_TYPE_GENERATION_ONLY):
        return req_type
    return BUCKET_AGGREGATED


class _CountGenerationRequests:
    """ASGI middleware counting generation requests received by a worker frontend."""

    def __init__(self, app: _AsgiApp, facade: ServeEngineLLM) -> None:
        self.app = app
        self._facade = facade

    async def __call__(
        self, scope: Mapping[str, object], receive: _AsgiReceive, send: _AsgiSend
    ) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in _GENERATION_PATHS
            or not self._facade._counts_disaggregated()
        ):
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers")
        msgpack = False
        if isinstance(raw_headers, Iterable):
            for entry in raw_headers:
                if (
                    isinstance(entry, Sequence)
                    and len(entry) == 2
                    and isinstance(entry[0], bytes)
                    and entry[0].lower() == b"x-trtllm-msgpack"
                    and entry[1] == b"1"
                ):
                    msgpack = True
                    break
        chunks: list[bytes] = []
        buffered_bytes = 0
        inspect_abandoned = False
        request = _HttpRequest()
        received = False
        ended = False

        def count_received() -> None:
            nonlocal received
            if not received:
                received = True
                if inspect_abandoned:
                    bucket = BUCKET_AGGREGATED
                else:
                    bucket = _http_bucket(b"".join(chunks), msgpack)
                chunks.clear()
                self._facade._count(SERVE_COUNTER_HTTP_RECEIVED_BUCKETS[bucket])

        def count_end() -> None:
            nonlocal ended
            if not ended:
                ended = True
                count_received()
                if not request.sent:
                    self._facade._count(SERVE_COUNTER_HTTP_REJECTED)

        async def receive_counting() -> _AsgiMessage:
            nonlocal buffered_bytes, inspect_abandoned
            message = await receive()
            if message.get("type") == "http.request" and not received:
                if not inspect_abandoned:
                    body = message.get("body", b"")
                    if isinstance(body, (bytes, bytearray)):
                        if buffered_bytes + len(body) > _MAX_DISAGG_INSPECT_BYTES:
                            inspect_abandoned = True
                            chunks.clear()
                        elif body:
                            buffered_bytes += len(body)
                            chunks.append(bytes(body))
                if not message.get("more_body", False):
                    count_received()
            return message

        async def send_counting(message: _AsgiMessage) -> None:
            if message.get("type") == "http.response.body" and not message.get("more_body", False):
                count_end()
            await send(message)

        token = _HTTP_REQUEST.set(request)
        try:
            await self.app(scope, receive_counting, send_counting)
        finally:
            _HTTP_REQUEST.reset(token)
            count_end()


_ERROR_TYPES: dict[HTTPStatus, str] = {
    HTTPStatus.BAD_REQUEST: "BadRequestError",
    HTTPStatus.CONFLICT: "ConflictError",
    HTTPStatus.NOT_IMPLEMENTED: "NotImplementedError",
    HTTPStatus.SERVICE_UNAVAILABLE: "ServiceUnavailableError",
    HTTPStatus.GATEWAY_TIMEOUT: "GatewayTimeoutError",
    HTTPStatus.INTERNAL_SERVER_ERROR: "InternalServerError",
}


class _FacadeExecutor:
    """Minimal subset of LLM._executor inspected by OpenAIServer (/health, shutdown)."""

    resource_governor_queue = None

    def __init__(self) -> None:
        self._fatal_error: BaseException | None = None
        self.doing_shutdown = False

    def _set_fatal_error(self, error: BaseException) -> None:
        if self._fatal_error is None:
            self._fatal_error = error


def _default_stop_frontend(facade: ServeEngineLLM) -> None:
    if not facade._executor.doing_shutdown:
        facade._executor.doing_shutdown = True
        signal.raise_signal(signal.SIGINT)


@dataclasses.dataclass
class _PerfTimingMetrics:
    arrival_time: datetime.timedelta | None = None
    first_scheduled_time: datetime.timedelta | None = None
    first_token_time: datetime.timedelta | None = None
    last_token_time: datetime.timedelta | None = None
    kv_cache_transfer_start: datetime.timedelta | None = None
    kv_cache_transfer_end: datetime.timedelta | None = None
    kv_cache_size: int | None = None
    kv_cache_transfer_local_size: int | None = None
    kv_cache_transfer_local_duration: datetime.timedelta | None = None


@dataclasses.dataclass
class _PerfKvCacheMetrics:
    num_total_allocated_blocks: int = 0
    num_new_allocated_blocks: int = 0
    num_reused_blocks: int = 0
    num_missed_blocks: int = 0
    kv_cache_hit_rate: float = 0.0


@dataclasses.dataclass
class _PerfSpecDecMetrics:
    acceptance_rate: float | None = None
    total_accepted_draft_tokens: int = 0
    total_draft_tokens: int = 0


@dataclasses.dataclass
class _PerfMetrics:
    timing_metrics: _PerfTimingMetrics
    first_iter: int | None = None
    last_iter: int | None = None
    kv_cache_metrics: _PerfKvCacheMetrics = dataclasses.field(default_factory=_PerfKvCacheMetrics)
    speculative_decoding: _PerfSpecDecMetrics = dataclasses.field(
        default_factory=_PerfSpecDecMetrics
    )


def _decode_tokens_fallback(
    tokenizer: object,
    token_ids: Sequence[int],
    *,
    skip_special_tokens: bool = True,
    spaces_between_special_tokens: bool = True,
) -> str:
    """Fallback detokenizer when IncrementalDetokenizer cannot be used (e.g. mock tokenizer)."""
    if tokenizer is None or not token_ids:
        return ""
    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    decode_fn = getattr(hf_tok, "decode", None)
    if callable(decode_fn):
        try:
            return str(
                decode_fn(
                    list(token_ids),
                    skip_special_tokens=skip_special_tokens,
                    spaces_between_special_tokens=spaces_between_special_tokens,
                )
            )
        except TypeError:
            return str(decode_fn(list(token_ids)))
    return ""


class _SeqDetokenizer:
    """Per-sequence incremental detokenizer using tensorrt_llm.serve.detokenize when available."""

    def __init__(
        self,
        tokenizer: object,
        *,
        detokenize: bool,
        skip_special_tokens: bool,
        spaces_between_special_tokens: bool,
        stop_strings: Sequence[str],
        include_stop_str_in_output: bool,
    ) -> None:
        self._tokenizer = tokenizer
        self._detokenize = bool(detokenize)
        self._skip_special = bool(skip_special_tokens)
        self._spaces_between = bool(spaces_between_special_tokens)
        self._stop_strings = list(stop_strings)
        self._include_stop = bool(include_stop_str_in_output)
        self._inc_detok: IncrementalDetokenizer | None = None
        self._all_tokens: list[int] = []
        self._text: str = ""
        self._stop_match_str: str | None = None
        self._init_inc_detok()

    def _init_inc_detok(self) -> None:
        if not self._detokenize or self._tokenizer is None:
            return
        try:
            from tensorrt_llm.serve.detokenize import IncrementalDetokenizer
            from tensorrt_llm.tokenizer import TransformersTokenizer

            if isinstance(self._tokenizer, TransformersTokenizer):
                self._inc_detok = IncrementalDetokenizer(
                    self._tokenizer,
                    stop=self._stop_strings,
                    include_stop_str_in_output=self._include_stop,
                    skip_special_tokens=self._skip_special,
                    spaces_between_special_tokens=self._spaces_between,
                    engine_stop=True,
                    detokenize=True,
                )
        except Exception:
            self._inc_detok = None

    def step(
        self, new_tokens: Sequence[int], *, replaced_all_tokens: Sequence[int] | None = None
    ) -> str:
        """Advance detokenization; if ``replaced_all_tokens`` is set (beam overwrite), rebuild text."""
        if not self._detokenize:
            return ""
        if replaced_all_tokens is not None:
            self._all_tokens = list(replaced_all_tokens)
            self._text = _decode_tokens_fallback(
                self._tokenizer,
                self._all_tokens,
                skip_special_tokens=self._skip_special,
                spaces_between_special_tokens=self._spaces_between,
            )
            self._inc_detok = None
            return self._text

        if not new_tokens:
            return self._text

        self._all_tokens.extend(new_tokens)
        if self._inc_detok is not None:
            delta = self._inc_detok.step(list(new_tokens))
            self._text += delta.text
            return self._text

        self._text = _decode_tokens_fallback(
            self._tokenizer,
            self._all_tokens,
            skip_special_tokens=self._skip_special,
            spaces_between_special_tokens=self._spaces_between,
        )
        return self._text

    def finish(self) -> str:
        if not self._detokenize:
            return ""
        if self._inc_detok is not None:
            delta = self._inc_detok.finish()
            self._text += delta.text
            if delta.stop is not None:
                self._stop_match_str = delta.stop.stop_str
            return self._text
        for stop_str in self._stop_strings:
            pos = self._text.find(stop_str)
            if pos >= 0:
                self._stop_match_str = stop_str
                end = pos + (len(stop_str) if self._include_stop else 0)
                self._text = self._text[:end]
                break
        return self._text

    @property
    def stop_match_str(self) -> str | None:
        return self._stop_match_str

    def decode_full(self, tokens: Sequence[int]) -> str:
        if not self._detokenize:
            return ""
        return _decode_tokens_fallback(
            self._tokenizer,
            tokens,
            skip_special_tokens=self._skip_special,
            spaces_between_special_tokens=self._spaces_between,
        )


def _concat_streaming_tensors(prev: object, new_tensor: object) -> object:
    """Concatenate streaming tensor slices along dim=0 into a single tensor."""
    if prev is None:
        return new_tensor
    try:
        import torch

        if isinstance(prev, torch.Tensor) and isinstance(new_tensor, torch.Tensor):
            return torch.cat([prev, new_tensor], dim=0)
    except ImportError:
        pass
    try:
        import numpy as np

        if isinstance(prev, np.ndarray) and isinstance(new_tensor, np.ndarray):
            return np.concatenate([prev, new_tensor], axis=0)
    except ImportError:
        pass
    if isinstance(prev, TensorData) and isinstance(new_tensor, TensorData):
        if prev.dtype == new_tensor.dtype and prev.shape[1:] == new_tensor.shape[1:]:
            new_shape = (prev.shape[0] + new_tensor.shape[0], *prev.shape[1:])
            return TensorData(prev.dtype, new_shape, prev.raw + new_tensor.raw)
    if isinstance(prev, list):
        prev.append(new_tensor)
        return prev
    return [prev, new_tensor]


def _slice_tensor_head(tensor: object, keep_len: int) -> object:
    """Keep the leading ``keep_len`` tokens along dim=0 from a tensor-like object."""
    if tensor is None:
        return None
    keep = max(0, int(keep_len))
    if keep == 0:
        return None
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            if tensor.ndim >= 1 and tensor.shape[0] > keep:
                return tensor[:keep]
            return tensor
    except ImportError:
        pass
    try:
        import numpy as np

        if isinstance(tensor, np.ndarray):
            if tensor.ndim >= 1 and tensor.shape[0] > keep:
                return tensor[:keep]
            return tensor
    except ImportError:
        pass
    if isinstance(tensor, TensorData):
        if tensor.shape and tensor.shape[0] > keep:
            info = wire_codec.DTYPE_INFO.get(int(tensor.dtype))
            if info is not None:
                row_elems = 1
                for d in tensor.shape[1:]:
                    row_elems *= int(d)
                keep_bytes = keep * row_elems * info[2]
                return TensorData(
                    tensor.dtype,
                    (keep, *tensor.shape[1:]),
                    tensor.raw[:keep_bytes],
                )
        return tensor
    if isinstance(tensor, (list, tuple)) and len(tensor) > keep:
        return tensor[:keep]
    return tensor


def _trim_tensor_tail(tensor: object, trim_len: int) -> object:
    """Drop ``trim_len`` trailing tokens along dim=0 from a tensor-like object."""
    if tensor is None or trim_len <= 0:
        return tensor
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            if tensor.ndim >= 1 and tensor.shape[0] >= trim_len:
                return tensor[:-trim_len]
            return tensor
    except ImportError:
        pass
    try:
        import numpy as np

        if isinstance(tensor, np.ndarray):
            if tensor.ndim >= 1 and tensor.shape[0] >= trim_len:
                return tensor[:-trim_len]
            return tensor
    except ImportError:
        pass
    if isinstance(tensor, TensorData):
        if tensor.shape and tensor.shape[0] >= trim_len:
            info = wire_codec.DTYPE_INFO.get(int(tensor.dtype))
            if info is not None:
                row_elems = 1
                for d in tensor.shape[1:]:
                    row_elems *= int(d)
                keep_rows = tensor.shape[0] - trim_len
                keep_bytes = keep_rows * row_elems * info[2]
                return TensorData(
                    tensor.dtype,
                    (keep_rows, *tensor.shape[1:]),
                    tensor.raw[:keep_bytes],
                )
        return tensor
    if isinstance(tensor, list) and len(tensor) >= trim_len:
        return tensor[:-trim_len]
    return tensor


_THINKING_TERMINAL_NO_CONTINUE_FINISHES: frozenset[int] = frozenset(
    {
        pb.common_pb2.FINISH_REASON_END_ID,
        pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
        pb.common_pb2.FINISH_REASON_CANCELLED,
        pb.common_pb2.FINISH_REASON_TIMED_OUT,
    }
)


def _should_ignore_thinking_trigger(row: DecodedRow, trigger: BudgetTrigger | None) -> bool:
    """Return True when the sequence already terminated at the exact budget cutoff."""
    return (
        trigger is not None
        and trigger.overshoot_tokens == 0
        and row.finish in _THINKING_TERMINAL_NO_CONTINUE_FINISHES
    )


def _is_beam_search(sampling_params: object) -> bool:
    """Return True when sampling_params enables beam search (explicitly or via beam_width_array)."""
    return bool(getattr(sampling_params, "use_beam_search", False)) or bool(
        getattr(sampling_params, "beam_width_array", None)
    )


_DISAGG_MM_ATTRS: tuple[str, ...] = (
    "multimodal_positions",
    "multimodal_lengths",
    "multimodal_hashes",
    "multimodal_embedding_handles",
    "mrope_position_ids_handle",
    "mrope_position_deltas_handle",
    "mrope_position_ids",
    "mrope_position_deltas",
    "multimodal_input_layout",
    "expanded_prompt_tokens",
)


def _has_disagg_multimodal_without_local_mm(
    req: ProtoMessage, disaggregated_params: object
) -> bool:
    """Return True if a PHASE_GENERATION_ONLY request carries disagg MM state without local mm."""
    if int(req.phase) != pb.common_pb2.PHASE_GENERATION_ONLY:
        return False
    if req.HasField("mm") and int(req.mm.mode) != pb.request_pb2.MULTIMODAL_MODE_NONE:
        return False
    if disaggregated_params is not None:
        for attr in _DISAGG_MM_ATTRS:
            val = (
                disaggregated_params.get(attr)
                if isinstance(disaggregated_params, Mapping)
                else getattr(disaggregated_params, attr, None)
            )
            if val is not None and (not isinstance(val, (list, tuple, dict, set)) or len(val) > 0):
                return True
    if req.HasField("disagg") and req.disagg.HasField("handoff"):
        raw = req.disagg.handoff.handoff_bytes
        if raw:
            ho = pb.disagg_pb2.KvHandoff()
            try:
                ho.ParseFromString(raw)
            except Exception:
                return False
            if ho.HasField("multimodal") and (
                ho.multimodal.positions
                or ho.multimodal.lengths
                or ho.multimodal.HasField("mrope_position_ids")
                or ho.multimodal.HasField("mrope_position_deltas")
            ):
                return True
            if ho.HasField("expanded_prompt_tokens") and bool(ho.expanded_prompt_tokens.tokens):
                return True
    return False


_MEDIA_MODALITY_NAME_TO_PROTO: Mapping[str, int] = {
    "image": pb.common_pb2.MODALITY_IMAGE,
    "video": pb.common_pb2.MODALITY_VIDEO,
    "audio": pb.common_pb2.MODALITY_AUDIO,
}


def _prefill_usage_to_ctx_usage_dict(prefill_usage: ProtoMessage) -> dict[str, object] | None:
    """Convert ``common_pb2.PrefillUsage`` into the canonical ``ctx_usage`` dict."""
    prompt_tokens = int(prefill_usage.prompt_tokens)
    cached_tokens = int(prefill_usage.cached_tokens)
    if not prompt_tokens and not cached_tokens:
        return None
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": prompt_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
    }


def _get_header_ci(headers: object, name: str) -> object:
    """Case-insensitive header lookup supporting both Starlette Headers and plain mappings."""
    if headers is None:
        return None
    get_fn = getattr(headers, "get", None)
    if callable(get_fn):
        val = get_fn(name)
        if val is not None:
            return val
    items_fn = getattr(headers, "items", None)
    if callable(items_fn):
        target = name.lower()
        for k, v in items_fn():
            if isinstance(k, str) and k.lower() == target:
                return v
            if isinstance(k, (bytes, bytearray)) and k.decode("latin-1").lower() == target:
                return v
    return None


def _trim_stop_sequence(
    output: _CompletionOutputLike,
    detok: _SeqDetokenizer,
    *,
    stop_index: int,
    stop_entries: Sequence[tuple[int | str, tuple[int, ...]]],
    include_stop: bool,
    detok_trimmed_stop: bool = False,
) -> bool:
    """Apply frontend stop trimming based on ``Frame.stop_index`` and ``stop_sequence_entries``.

    The engine never strips matched stop tokens; it sets ``finish=STOP_SEQUENCE`` and
    ``stop_index`` into ``Request.stop.sequences[]``. The frontend sets ``output.stop_reason``
    and trims tokens/logprobs/text/generation_logits when ``include_stop_str_in_output`` is False.
    Returns True if ``output.text`` was re-decoded from ``output.token_ids``.
    """
    text_redecoded = False
    if 0 <= stop_index < len(stop_entries):
        label, seq_tokens = stop_entries[stop_index]
        if detok_trimmed_stop and detok.stop_match_str is not None and not isinstance(label, int):
            output.stop_reason = detok.stop_match_str
        else:
            output.stop_reason = label
        if not include_stop:
            seq_len = len(seq_tokens)
            tokens_trimmed = False
            if seq_len > 0 and len(output.token_ids) >= seq_len:
                if tuple(output.token_ids[-seq_len:]) == seq_tokens:
                    del output.token_ids[-seq_len:]
                    tokens_trimmed = True
                    if output.logprobs and len(output.logprobs) >= seq_len:
                        del output.logprobs[-seq_len:]
                    if output.generation_logits is not None:
                        output.generation_logits = _trim_tensor_tail(
                            output.generation_logits, seq_len
                        )
                    if isinstance(output.additional_generation_outputs, dict):
                        for k, v in list(output.additional_generation_outputs.items()):
                            if k != "routed_experts":
                                output.additional_generation_outputs[k] = _trim_tensor_tail(
                                    v, seq_len
                                )
            if isinstance(label, str) and label:
                if not detok_trimmed_stop:
                    if output.text.endswith(label):
                        output.text = output.text[: -len(label)]
                    elif label in output.text:
                        output.text = output.text.rsplit(label, 1)[0]
                    elif tokens_trimmed:
                        output.text = detok.decode_full(output.token_ids)
                        text_redecoded = True
            elif tokens_trimmed:
                output.text = detok.decode_full(output.token_ids)
                text_redecoded = True
            if hasattr(output, "_last_token_ids_len"):
                output._last_token_ids_len = min(output._last_token_ids_len, len(output.token_ids))
            if hasattr(output, "_last_logprobs_len"):
                output._last_logprobs_len = min(output._last_logprobs_len, len(output.logprobs))
            if hasattr(output, "_last_text_len"):
                output._last_text_len = min(output._last_text_len, len(output.text))
        return text_redecoded

    if detok_trimmed_stop:
        if detok.stop_match_str is not None and output.stop_reason is None:
            output.stop_reason = detok.stop_match_str
        return False

    for label, _seq in stop_entries:
        if isinstance(label, str) and label in output.text:
            output.stop_reason = label
            if not include_stop:
                output.text = output.text.rsplit(label, 1)[0]
                if hasattr(output, "_last_text_len"):
                    output._last_text_len = min(output._last_text_len, len(output.text))
            return False
    return False


def _format_token_logprob(
    token_id: int,
    sampled_lp: float,
    rank: int | None,
    topk: Sequence[tuple[int, float]] | None,
    *,
    simple: bool,
) -> object:
    if simple:
        return float(sampled_lp)
    eff_rank = int(rank) if (rank is not None and int(rank) > 0) else None
    entry: dict[int, object] = {int(token_id): make_logprob(float(sampled_lp), rank=eff_rank)}
    for idx, (ctid, clp) in enumerate(topk or (), start=1):
        entry.setdefault(int(ctid), make_logprob(float(clp), rank=idx))
    return entry


def _format_prompt_logprobs(
    plp: DecodedPromptLogprobs,
    *,
    simple: bool,
) -> list[object]:
    out: list[object] = []
    for i, tid in enumerate(plp.ids):
        sampled_lp = float(plp.sampled[i])
        if simple:
            out.append(sampled_lp)
            continue
        rank_i = int(plp.ranks[i]) if i < len(plp.ranks) and plp.ranks[i] > 0 else None
        entry: dict[int, object] = {}
        cands = plp.topk[i] if i < len(plp.topk) else ()
        for r_idx, (ctid, clp) in enumerate(cands, start=1):
            entry[int(ctid)] = make_logprob(float(clp), rank=r_idx)
        if int(tid) not in entry:
            entry[int(tid)] = make_logprob(sampled_lp, rank=rank_i)
        out.append(entry)
    return out


def _aligned_row_logprobs(
    row: DecodedRow, tokens: Sequence[int], *, pad_omitted: bool = True
) -> list[tuple[int, float, int | None, Sequence[tuple[int, float]] | None]]:
    """Pair ``tokens`` with ``row.lp_*`` honoring ``ROW_FLAG_OMIT_FIRST_LOGPROB``.

    When ``pad_omitted`` is True and ``row.omit_first_logprob`` is set, slot 0 is
    padded with ``(tokens[0], 0.0, None, None)`` so ``len(token_ids) == len(logprobs)``
    always holds for OpenAI logprobs postprocessors.
    """
    if row.lp_sampled is None or not tokens:
        return []
    pairs: list[tuple[int, float, int | None, Sequence[tuple[int, float]] | None]] = []
    offset = 1 if row.omit_first_logprob else 0
    if row.omit_first_logprob and pad_omitted:
        pairs.append((int(tokens[0]), 0.0, None, None))
    if offset >= len(tokens):
        return pairs
    aligned_tokens = tokens[offset:]
    count = min(len(aligned_tokens), len(row.lp_sampled))
    for i in range(count):
        rank_val = row.lp_rank[i] if (row.lp_rank is not None and i < len(row.lp_rank)) else None
        topk_val = row.lp_topk[i] if (row.lp_topk is not None and i < len(row.lp_topk)) else None
        pairs.append((int(aligned_tokens[i]), float(row.lp_sampled[i]), rank_val, topk_val))
    return pairs


def _parse_memory_reports(raw_reports: Sequence[str]) -> list[dict[str, object]]:
    """Parse per-rank UTF-8 JSON report strings into JSON-compatible dicts."""
    parsed: list[dict[str, object]] = []
    for item in raw_reports:
        obj = json.loads(item)
        if isinstance(obj, dict):
            parsed.append(obj)
        else:
            parsed.append({"report": obj})
    return parsed


class ServeEngineRequestOutput:
    """Async iterable & awaitable RequestOutput returned by ``ServeEngineLLM.generate_async``.

    Matches OpenAIServer's expected interface:
    - ``async for step in promise`` (streaming) and ``await promise.aresult()`` / ``await promise``
    - ``outputs`` (list of CompletionOutput-compatible objects with ``text_diff``,
      ``token_ids_diff``, ``logprobs_diff``, ``cumulative_logprob``, ``finish_reason``,
      ``stop_reason``, ``disaggregated_params``, ``generation_logits``,
      ``additional_context_outputs``, ``additional_generation_outputs``,
      ``request_perf_metrics``)
    - ``prompt_token_ids``, ``cached_tokens``, ``finished``, ``error``, ``context_logits``,
      ``disaggregated_params``, ``metrics_dict``, ``candidate_metrics``,
      ``time_breakdown_metrics``, ``decoding_iter``, ``avg_decoded_tokens_per_iter``, ``abort()``
    - Handles ``n`` / ``best_of`` ranking, beam ``replace_from`` overwrites, ``stop_index``
      trimming, thinking-budget continuation, and disconnect cancellation via ``CancelBatch``.
    """

    def __init__(
        self,
        *,
        facade: ServeEngineLLM,
        request_id: str,
        prompt_token_ids: list[int],
        sampling_params: object,
        mapped: MappedRequest | None,
        stream: RequestStream | None,
        disaggregated_params: object = None,
        _postproc_params: object = None,
        streaming: bool | None = None,
        deferred_submit_coro: Coroutine[object, object, tuple[MappedRequest, RequestStream]]
        | None = None,
        deferred_handle: int | None = None,
        deferred_keepalives: list[object] | None = None,
    ) -> None:
        self._facade = facade
        self.request_id = request_id
        self.id = request_id
        self.prompt_token_ids = list(prompt_token_ids)
        # Keep unexpanded leg-1 prompt tokens so MULTIMODAL_MODE_MEDIA thinking-budget
        # continuations can safely resend mm.media without double-expanding placeholders.
        self._raw_prompt_token_ids: list[int] = list(prompt_token_ids)
        self._sampling_params = sampling_params
        self._mapped = mapped
        self._stream = stream
        self._deferred_submit_coro = deferred_submit_coro
        self._deferred_handle = deferred_handle
        self._deferred_keepalives: list[object] = (
            list(deferred_keepalives) if deferred_keepalives else []
        )
        self._deferred_submit_task: asyncio.Task[tuple[MappedRequest, RequestStream]] | None = None
        self._disaggregated_params = disaggregated_params
        self.disaggregated_params = disaggregated_params

        self.finished = False
        self.error: str | None = None
        self.cached_tokens: int = 0
        self.context_logits: object = None
        self.encoder_output: object = None
        self.decoding_iter: int = 0
        self.avg_decoded_tokens_per_iter: float | None = None
        self.ctx_chunks: ProtoMessage | None = None
        self.time_breakdown_metrics: dict[str, object] | None = None
        self.metrics_dict: dict[object, object] = {}
        self.candidate_metrics: list[dict[object, object]] = []
        self._arrival_time = _steady_clock_now_seconds()
        self._first_token_wall_time: float | None = None

        self._use_beam = _is_beam_search(sampling_params)
        self._n = int(getattr(sampling_params, "n", 1) or 1)
        best_of_raw = getattr(sampling_params, "best_of", None)
        self._best_of = int(best_of_raw) if best_of_raw is not None else self._n
        self._expected_seqs = self._best_of
        if streaming is not None:
            self._streaming = bool(streaming)
        elif mapped is not None:
            self._streaming = bool(mapped.request.streaming)
        else:
            self._streaming = False
        self._include_stop = bool(getattr(sampling_params, "include_stop_str_in_output", False))
        has_postproc_hook = bool(
            getattr(getattr(facade, "args", None), "post_processor_hook", None)
        )
        self._detokenize = bool(getattr(sampling_params, "detokenize", True)) or has_postproc_hook
        self._logprobs_simple = bool(getattr(sampling_params, "logprobs_simple_format", False))
        self._prompt_logprobs_simple = bool(
            getattr(sampling_params, "prompt_logprobs_simple_format", False)
        )
        self._stop_entries = mapped.stop_sequence_entries if mapped is not None else []
        stop_strs = [lbl for lbl, _ in self._stop_entries if isinstance(lbl, str)]

        self._postproc_pool: PostprocPool | None = getattr(facade, "postproc_pool", None)
        self._postproc_params = _postproc_params

        self._all_outputs: dict[int, _CompletionOutputLike] = {}
        self._detoks: dict[int, _SeqDetokenizer] = {}
        self._stop_strs = stop_strs
        for seq_idx in range(self._expected_seqs):
            self._ensure_output(seq_idx)

        self._selected_outputs: list[_CompletionOutputLike] | None = None
        self._aborted = False
        self._stream_finished = False

        # Client-side thinking_token_budget monitor (CancelBatch + append end_tokens + continue).
        self._thinking_spec: ThinkingBudgetSpec | None = (
            mapped.thinking_budget_spec if mapped is not None else None
        )
        self._thinking_monitor: ThinkingBudgetMonitor | None = (
            ThinkingBudgetMonitor(self._thinking_spec, self.prompt_token_ids)
            if (
                self._thinking_spec is not None
                and mapped is not None
                and not self._use_beam
                and self._n <= 1
                and self._best_of <= 1
                and int(mapped.request.phase)
                in (pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.PHASE_GENERATION_ONLY)
            )
            else None
        )
        self._thinking_continuations: int = 0
        self._thinking_overshoot_tokens: int = 0
        self._thinking_leg_base_gen_len: int = 0
        self._thinking_leg_base_logits_len: int = 0
        self._thinking_leg_base_add_lens: dict[str, int] = {}
        self._thinking_leg_start_time: float = self._arrival_time
        self._orig_prompt_len: int = len(self.prompt_token_ids)
        self._thinking_leg_max_tokens: int | None = (
            int(mapped.request.stop.max_tokens)
            if (mapped is not None and mapped.request.stop.HasField("max_tokens"))
            else None
        )
        self._pinned_shm_handle: int = 0
        self._pinned_remote_blob_handles: list[int] = []
        if self._thinking_monitor is not None and self._stream is not None:
            stream_h = int(getattr(self._stream, "handle", 0) or 0)
            self._pin_handle_shm_for_thinking(stream_h)
            self._pin_remote_blobs_for_thinking(stream_h)

        self._pp_session: _ProtocolPostprocSession | None = None
        self._pp_results: asyncio.Queue[PPResult | BaseException | None] | None = None
        self._pp_tasks: list[asyncio.Task[None]] = []
        self._pp_closed = False
        self._pp_cached_tokens_sent: int = 0
        self._ctx_usage: dict[str, object] | None = None
        self._pp_ctx_usage_sent: dict[str, object] | None = None
        self._stream_drain_scheduled = False
        self._end_callbacks: list[Callable[[str], None]] = []
        if self._deferred_submit_coro is not None:
            try:
                loop = asyncio.get_running_loop()
                self._deferred_submit_task = loop.create_task(
                    self._deferred_submit_coro, name=f"se-deferred-submit-{self.id}"
                )
                self._deferred_submit_task.add_done_callback(self._on_deferred_submit_done)
                self._deferred_submit_coro = None
            except RuntimeError:
                pass
        if self._stream is not None and self.uses_postproc_pool:
            self._init_postproc_pool(_postproc_params)

    @property
    def sampling_params(self) -> object:
        return self._sampling_params

    def _on_deferred_submit_done(
        self, task: asyncio.Task[tuple[MappedRequest, RequestStream]]
    ) -> None:
        if not self._aborted:
            return
        if task.cancelled():
            self._release_deferred_handle_resources()
            self._release_pinned_shm(cleanup=True)
            self._release_pinned_remote_blobs()
            return
        try:
            exc = task.exception()
        except Exception:
            self._release_deferred_handle_resources()
            self._release_pinned_shm(cleanup=True)
            self._release_pinned_remote_blobs()
            return
        if exc is not None:
            self._release_deferred_handle_resources()
            self._release_pinned_shm(cleanup=True)
            self._release_pinned_remote_blobs()
            return
        try:
            mapped, stream = task.result()
        except Exception:
            self._release_deferred_handle_resources()
            self._release_pinned_shm(cleanup=True)
            self._release_pinned_remote_blobs()
            return
        self._deferred_handle = None
        if stream is not None:
            if self._mapped is None and mapped is not None:
                self._mapped = mapped
            if self._stream is None:
                self._stream = stream
            stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            stream_h = int(getattr(stream, "handle", 0) or 0)
            if stream_h != 0:
                sess = getattr(self._facade, "_session", None)
                rel_shm = getattr(sess, "release_handle_shm_cleanup", None)
                if callable(rel_shm):
                    rel_shm(stream_h, cleanup=False)
                rel_remote = getattr(sess, "release_deferred_remote_blobs", None)
                if callable(rel_remote):
                    rel_remote(stream_h)
            self._release_pinned_shm(cleanup=False)
            self._release_pinned_remote_blobs()
            self._schedule_aborted_stream_cleanup(stream, mapped)
            return
        if mapped is not None:
            if mapped.tensor_keepalives:
                for ka in mapped.tensor_keepalives:
                    wire_codec.close_cuda_ipc_keepalive(ka)
                mapped.tensor_keepalives.clear()
            self._release_uploaded_input_blobs(mapped)
        self._close_cuda_keepalives()
        self._release_pinned_shm(cleanup=True)
        self._release_pinned_remote_blobs()

    def _will_use_pool(self) -> bool:
        """Whether this request uses or will use ``PostprocPool`` once submitted."""
        return self.uses_postproc_pool

    @property
    def uses_postproc_pool(self) -> bool:
        """Whether this request is eligible to run through ``PostprocPool``."""
        if self._pp_session is not None:
            return True
        pool = getattr(self._facade, "postproc_pool", None)
        return (
            pool is not None
            and hasattr(pool, "open")
            and not getattr(pool, "_closed", False)
            and self._postproc_params is not None
            and not self._use_beam
            and not (self._best_of is not None and self._best_of > self._n)
            and not bool(getattr(self._sampling_params, "return_context_logits", False))
        )

    async def _ensure_submitted(self) -> None:
        """Complete any deferred async blob-upload + SessionClient.submit() before reading."""
        if self._stream is not None:
            return
        if self._aborted:
            return
        if self._deferred_submit_task is None and self._deferred_submit_coro is not None:
            self._deferred_submit_task = asyncio.create_task(
                self._deferred_submit_coro, name=f"se-deferred-submit-{self.id}"
            )
            self._deferred_submit_task.add_done_callback(self._on_deferred_submit_done)
            self._deferred_submit_coro = None
        if self._deferred_submit_task is None:
            raise EngineClientError(f"Request {self.id} has neither a stream nor deferred submit")
        try:
            mapped, stream = await self._deferred_submit_task
        except asyncio.CancelledError:
            cur_task = asyncio.current_task()
            cur_cancelling = (
                cur_task.cancelling() > 0
                if cur_task is not None and hasattr(cur_task, "cancelling")
                else False
            )
            if self._aborted and not cur_cancelling:
                self._cleanup_active_resources(push_sentinel=False)
                return
            raise
        self._mapped = mapped
        self._stream = stream
        self._deferred_keepalives.clear()
        self.prompt_token_ids = list(mapped.request.prompt_tokens)
        self._raw_prompt_token_ids = list(mapped.request.prompt_tokens)
        self._orig_prompt_len = len(self.prompt_token_ids)
        self._thinking_spec = mapped.thinking_budget_spec
        self._stop_entries = mapped.stop_sequence_entries
        self._stop_strs = [lbl for lbl, _ in self._stop_entries if isinstance(lbl, str)]
        if self._aborted:
            self._cleanup_active_resources(push_sentinel=False)
            return
        self._deferred_handle = None
        if (
            self._thinking_spec is not None
            and not self._use_beam
            and self._n <= 1
            and self._best_of <= 1
            and int(mapped.request.phase)
            in (pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.PHASE_GENERATION_ONLY)
        ):
            self._thinking_monitor = ThinkingBudgetMonitor(
                self._thinking_spec, self.prompt_token_ids
            )
            self._thinking_leg_max_tokens = (
                int(mapped.request.stop.max_tokens)
                if mapped.request.stop.HasField("max_tokens")
                else None
            )
            stream_h = int(getattr(stream, "handle", 0) or 0)
            self._pin_handle_shm_for_thinking(stream_h)
            self._pin_remote_blobs_for_thinking(stream_h)
        if self._stop_strs and self._detoks:
            for seq_idx in list(self._detoks):
                self._detoks[seq_idx] = _SeqDetokenizer(
                    self._facade.tokenizer,
                    detokenize=self._detokenize,
                    skip_special_tokens=bool(
                        getattr(self._sampling_params, "skip_special_tokens", True)
                    ),
                    spaces_between_special_tokens=bool(
                        getattr(self._sampling_params, "spaces_between_special_tokens", True)
                    ),
                    stop_strings=self._stop_strs,
                    include_stop_str_in_output=self._include_stop,
                )
        if self._pp_session is None and self.uses_postproc_pool:
            self._init_postproc_pool(self._postproc_params)

    def _init_postproc_pool(self, postproc_params: object) -> None:
        pool = self._facade.postproc_pool
        if pool is None or not hasattr(pool, "open") or self._mapped is None:
            return
        max_tok = (
            int(self._mapped.request.stop.max_tokens)
            if self._mapped.request.stop.HasField("max_tokens")
            else None
        )
        num_outputs = max(self._n, self._best_of)
        stop_token_seqs = tuple(seq_toks for _, seq_toks in self._stop_entries if len(seq_toks) > 1)
        self._pp_session = pool.open(
            self.id,
            postproc_params,
            self._sampling_params,
            streaming=self._streaming,
            num_outputs=num_outputs,
            num_prompt_tokens=len(self.prompt_token_ids),
            engine_stop_texts=bool(self._stop_strs),
            max_tokens=[max_tok] * num_outputs,
            stop_token_sequences=stop_token_seqs,
        )
        self._pp_results = asyncio.Queue()
        self._pp_tasks = [
            asyncio.create_task(self._pp_feed(), name=f"se-pp-feed-{self.id}"),
            asyncio.create_task(self._pp_drain(), name=f"se-pp-drain-{self.id}"),
        ]

    def _apply_prefill_usage(self, prefill_usage: ProtoMessage) -> None:
        """Apply generation-first context PrefillUsage to self.disaggregated_params & outputs."""
        if self._thinking_continuations != 0:
            return
        ctx_usage = _prefill_usage_to_ctx_usage_dict(prefill_usage)
        if ctx_usage is None:
            return
        self._ctx_usage = ctx_usage
        cached = int(prefill_usage.cached_tokens)
        if cached > 0:
            self.cached_tokens = max(self.cached_tokens, cached)
        src_dp = self.disaggregated_params
        if src_dp is None:
            updated_dp: object = ClientDisaggregatedParams(
                request_type=REQUEST_TYPE_GENERATION_ONLY,
                ctx_usage=dict(ctx_usage),
            )
        else:
            updated_dp = copy.copy(src_dp)
            setattr(updated_dp, "ctx_usage", dict(ctx_usage))
        self.disaggregated_params = updated_dp
        for seq_out in self._all_outputs.values():
            out_dp = seq_out.disaggregated_params
            if out_dp is None or out_dp is src_dp:
                seq_out.disaggregated_params = updated_dp
            else:
                out_dp_copy = copy.copy(out_dp)
                setattr(out_dp_copy, "ctx_usage", dict(ctx_usage))
                seq_out.disaggregated_params = out_dp_copy

    def _send_pp_prompt_info(self, row: DecodedRow) -> None:
        if self._thinking_continuations > 0:
            return
        expanded_toks = (
            row.prompt_info.expanded_prompt_tokens
            if row.prompt_info is not None and row.prompt_info.expanded_prompt_tokens
            else None
        )
        has_expanded = bool(expanded_toks)
        cached_val = max(self.cached_tokens, int(row.cached_tokens or 0))
        send_cached_alone = cached_val > self._pp_cached_tokens_sent
        send_ctx_usage = self._ctx_usage is not None and self._ctx_usage != self._pp_ctx_usage_sent
        if (
            row.prompt_logprobs is None
            and not has_expanded
            and not send_cached_alone
            and not send_ctx_usage
        ):
            return
        assert self._pp_session is not None
        plp_objs: list[PPTokenLogprob] = []
        if row.prompt_logprobs is not None:
            plp_ranks = row.prompt_logprobs.ranks
            plp_topk = row.prompt_logprobs.topk
            for pos_idx, tid in enumerate(row.prompt_logprobs.ids):
                lp_val = row.prompt_logprobs.sampled[pos_idx]
                rk_raw = plp_ranks[pos_idx] if pos_idx < len(plp_ranks) else 0
                rk = int(rk_raw) if rk_raw and int(rk_raw) > 0 else None
                topk = tuple(plp_topk[pos_idx]) if pos_idx < len(plp_topk) else ()
                plp_objs.append(PPTokenLogprob(int(tid), float(lp_val), rk, topk))
        expanded_len = len(expanded_toks) if expanded_toks is not None else None
        cached_arg = cached_val if cached_val > 0 else None
        if cached_arg is not None:
            self._pp_cached_tokens_sent = max(self._pp_cached_tokens_sent, cached_arg)
        ctx_usage_arg = dict(self._ctx_usage) if send_ctx_usage and self._ctx_usage else None
        if ctx_usage_arg is not None:
            self._pp_ctx_usage_sent = dict(ctx_usage_arg)
        self._pp_session.send(
            PPPromptInfo(
                token_logprobs=tuple(plp_objs),
                num_prompt_tokens=expanded_len,
                cached_tokens=cached_arg,
                ctx_usage=ctx_usage_arg,
            )
        )

    def _apply_row_level_metadata(
        self, row: DecodedRow, out: _CompletionOutputLike, *, format_prompt_logprobs: bool
    ) -> None:
        """Apply non-token row-1 / request-level metadata before token handling or thinking trigger."""
        if self._thinking_continuations == 0:
            if row.cached_tokens:
                self.cached_tokens = max(self.cached_tokens, row.cached_tokens)
            if row.ctx_chunks is not None:
                self.ctx_chunks = row.ctx_chunks
            if row.prompt_info is not None:
                if row.prompt_info.expanded_prompt_tokens:
                    self.prompt_token_ids = [int(t) for t in row.prompt_info.expanded_prompt_tokens]
                    self._orig_prompt_len = len(self.prompt_token_ids)
                if int(row.prompt_info.max_tokens) > 0:
                    eff_max = int(row.prompt_info.max_tokens)
                    if self._thinking_leg_max_tokens is None:
                        self._thinking_leg_max_tokens = eff_max
                    else:
                        self._thinking_leg_max_tokens = min(self._thinking_leg_max_tokens, eff_max)
                if row.prompt_info.HasField("prefill_usage"):
                    self._apply_prefill_usage(row.prompt_info.prefill_usage)
            if format_prompt_logprobs and row.prompt_logprobs is not None:
                formatted_plp = _format_prompt_logprobs(
                    row.prompt_logprobs, simple=self._prompt_logprobs_simple
                )
                for seq_out in self._all_outputs.values():
                    seq_out.prompt_logprobs = list(formatted_plp)
            for kind, name, _begin, _end, tensor in row.tensors:
                if kind == pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS:
                    self.context_logits = tensor
                elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT:
                    self.encoder_output = tensor
                elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT:
                    if out.additional_context_outputs is None:
                        out.additional_context_outputs = {}
                    out.additional_context_outputs[name] = tensor
        if row.decoding_iter:
            self.decoding_iter = max(self.decoding_iter, row.decoding_iter)
        if row.avg_decoded_tokens_per_iter is not None and not math.isnan(
            row.avg_decoded_tokens_per_iter
        ):
            self.avg_decoded_tokens_per_iter = float(row.avg_decoded_tokens_per_iter)
        if row.cum_logprob is not None and not math.isnan(row.cum_logprob):
            out.cumulative_logprob = float(row.cum_logprob)

    def _mirror_row_for_postproc(self, row: DecodedRow) -> None:
        """Lightweight metadata-only mirror for pooled requests (skips detok/logprobs/stop matching)."""
        out = self._ensure_output(row.seq)
        self._apply_row_level_metadata(row, out, format_prompt_logprobs=False)

        if row.tokens:
            if self._first_token_wall_time is None:
                self._first_token_wall_time = _steady_clock_now_seconds()
            out.token_ids.extend(row.tokens)

        for kind, _name, _begin, _end, tensor in row.tensors:
            if kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS:
                if out.additional_generation_outputs is None:
                    out.additional_generation_outputs = {}
                out.additional_generation_outputs["routed_experts"] = tensor

        if row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE and row.handoff is not None:
            prefill_usage = (
                row.final_info.prefill_usage
                if (row.final_info is not None and row.final_info.HasField("prefill_usage"))
                else None
            )
            fallback_id = getattr(self._disaggregated_params, "disagg_request_id", None) or getattr(
                self._disaggregated_params, "ctx_request_id", None
            )
            unpacked = signed_handoff_to_disaggregated_params(
                row.handoff,
                fallback_request_id=fallback_id,
                prefill_usage=prefill_usage,
            )
            if getattr(unpacked, "expanded_prompt_tokens", None):
                self.prompt_token_ids = list(unpacked.expanded_prompt_tokens)
                self._orig_prompt_len = len(self.prompt_token_ids)
            self.disaggregated_params = unpacked
            out.disaggregated_params = unpacked
            if row.is_request_done:
                for seq_out in self._all_outputs.values():
                    seq_out.disaggregated_params = unpacked
            self._facade._record_prefill_ready_received()

        if row.is_seq_final or row.finish != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
            finish_str = finish_reason_to_str(row.finish)
            if finish_str is not None:
                out.finish_reason = finish_str
                if (
                    row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
                    and row.handoff is not None
                    and row.is_request_done
                ):
                    for seq_out in self._all_outputs.values():
                        if seq_out.finish_reason is None:
                            seq_out.finish_reason = finish_str
            if row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE:
                if 0 <= row.stop_index < len(self._stop_entries):
                    lbl, seq_toks = self._stop_entries[row.stop_index]
                    out.stop_reason = lbl
                    if not self._include_stop and seq_toks and len(out.token_ids) >= len(seq_toks):
                        if tuple(out.token_ids[-len(seq_toks) :]) == seq_toks:
                            del out.token_ids[-len(seq_toks) :]

            if row.final_info is not None:
                self._apply_final_info(out, row.final_info, row.time_breakdown)

        if row.is_request_done:
            self._stream_finished = True
            self._finalize_request(mark_finished=False)

    async def _pp_feed(self) -> None:
        assert self._pp_session is not None
        assert self._pp_results is not None
        assert self._stream is not None
        try:
            while True:
                try:
                    row = await self._stream.__anext__()
                except StopAsyncIteration:
                    break
                if (
                    not self._aborted
                    and self._thinking_monitor is not None
                    and row.seq == 0
                    and row.tokens
                    and row.replace_from == wire_codec.NO_REPLACE_FROM
                ):
                    trigger = self._thinking_monitor.check_step(row.tokens)
                    if _should_ignore_thinking_trigger(row, trigger):
                        trigger = None
                    if trigger is not None:
                        self._snapshot_diffs()
                        self._send_pp_prompt_info(row)
                        emitted, kept_count, continued = self._apply_thinking_budget_continuation(
                            row, trigger, mark_finished=False, pooled=True
                        )
                        if emitted:
                            lps: tuple[PPTokenLogprob, ...] | None = None
                            if row.lp_sampled is not None:
                                kept_pairs = _aligned_row_logprobs(
                                    row, emitted[:kept_count], pad_omitted=True
                                )
                                lp_items: list[PPTokenLogprob] = [
                                    PPTokenLogprob(
                                        tid,
                                        lp_v,
                                        rk_v,
                                        tuple(topk_v) if topk_v is not None else (),
                                    )
                                    for tid, lp_v, rk_v, topk_v in kept_pairs
                                ]
                                for tok in emitted[len(lp_items) :]:
                                    lp_items.append(PPTokenLogprob(int(tok), 0.0, None, ()))
                                lps = tuple(lp_items)
                            self._pp_session.send(
                                PPTokenDelta(
                                    output_index=row.seq,
                                    token_ids=tuple(int(t) for t in emitted),
                                    logprobs=lps,
                                    cached_tokens=(
                                        self.cached_tokens if self.cached_tokens > 0 else None
                                    ),
                                    avg_decoded_tokens_per_iter=self.avg_decoded_tokens_per_iter,
                                )
                            )
                        if not continued:
                            out = self._all_outputs.get(row.seq)
                            spec_dict: dict[str, object] | None = None
                            if row.final_info is not None and row.final_info.HasField("spec"):
                                converted = _spec_proto_to_counters(row.final_info.spec)
                                if converted is not None:
                                    spec_dict = converted[1]
                            self._pp_session.send(
                                PPOutputFinished(
                                    output_index=row.seq,
                                    reason="length",
                                    usage=PPUsage(
                                        prompt_tokens=len(self.prompt_token_ids),
                                        completion_tokens=(
                                            len(out.token_ids) if out is not None else 0
                                        ),
                                        cached_prompt_tokens=self.cached_tokens,
                                    ),
                                    spec_dec_counters=spec_dict,
                                    avg_decoded_tokens_per_iter=self.avg_decoded_tokens_per_iter,
                                )
                            )
                            break
                        continue
                self._mirror_row_for_postproc(row)
                self._send_pp_prompt_info(row)

                stop_tok: int | None = None
                stop_txt: str | None = None
                stop_seq_toks: tuple[int, ...] = ()
                if (
                    row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                    and 0 <= row.stop_index < len(self._stop_entries)
                ):
                    lbl, seq_toks = self._stop_entries[row.stop_index]
                    stop_seq_toks = tuple(int(t) for t in seq_toks)
                    if isinstance(lbl, int):
                        stop_tok = lbl
                    elif isinstance(lbl, str):
                        stop_txt = lbl

                delta_tokens = list(row.tokens) if row.tokens else []
                trimmed_in_frame = False
                remaining_stop_toks = stop_seq_toks
                if (
                    delta_tokens
                    and not self._include_stop
                    and row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                    and stop_seq_toks
                ):
                    if (
                        len(delta_tokens) >= len(stop_seq_toks)
                        and tuple(delta_tokens[-len(stop_seq_toks) :]) == stop_seq_toks
                    ):
                        del delta_tokens[-len(stop_seq_toks) :]
                        trimmed_in_frame = True
                        remaining_stop_toks = ()
                    elif len(delta_tokens) < len(stop_seq_toks) and tuple(
                        stop_seq_toks[-len(delta_tokens) :]
                    ) == tuple(delta_tokens):
                        remaining_stop_toks = stop_seq_toks[: -len(delta_tokens)]
                        delta_tokens.clear()

                if delta_tokens:
                    lps_delta: tuple[PPTokenLogprob, ...] | None = None
                    if row.lp_sampled is not None:
                        pairs = _aligned_row_logprobs(row, delta_tokens, pad_omitted=True)
                        if pairs:
                            lps_delta = tuple(
                                PPTokenLogprob(
                                    tid,
                                    lp_v,
                                    rk_v,
                                    tuple(topk_v) if topk_v is not None else (),
                                )
                                for tid, lp_v, rk_v, topk_v in pairs
                            )
                    self._pp_session.send(
                        PPTokenDelta(
                            output_index=row.seq,
                            token_ids=tuple(int(t) for t in delta_tokens),
                            logprobs=lps_delta,
                            cached_tokens=self.cached_tokens if self.cached_tokens > 0 else None,
                            avg_decoded_tokens_per_iter=self.avg_decoded_tokens_per_iter,
                        )
                    )
                if (
                    row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
                    and row.handoff is not None
                ):
                    dp = self.disaggregated_params
                    ctx_rid = getattr(dp, "ctx_request_id", None)
                    usage = PPUsage(
                        prompt_tokens=len(self.prompt_token_ids),
                        completion_tokens=0,
                        cached_prompt_tokens=self.cached_tokens,
                    )
                    num_outputs = max(self._n, self._best_of)
                    target_indices = range(num_outputs) if row.is_request_done else (int(row.seq),)
                    for target_idx in target_indices:
                        self._pp_session.send(
                            PPPrefillReady(
                                output_index=target_idx,
                                ctx_request_id=None if ctx_rid is None else int(ctx_rid),
                                usage=usage,
                            )
                        )
                elif row.is_seq_final or row.finish != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
                    out = self._all_outputs.get(row.seq)
                    reason = finish_reason_to_str(row.finish) or "length"
                    if reason not in ("stop", "length", "cancelled", "timeout"):
                        reason = "stop"
                    eos_tok: int | None = None
                    if row.finish == pb.common_pb2.FINISH_REASON_END_ID:
                        eos_tok = (
                            int(self._mapped.request.stop.end_id)
                            if (
                                self._mapped is not None
                                and self._mapped.request.stop.HasField("end_id")
                            )
                            else None
                        )
                    usage = PPUsage(
                        prompt_tokens=len(self.prompt_token_ids),
                        completion_tokens=len(out.token_ids) if out is not None else 0,
                        cached_prompt_tokens=self.cached_tokens,
                    )
                    spec_dict: dict[str, object] | None = None
                    if row.final_info is not None and row.final_info.HasField("spec"):
                        converted = _spec_proto_to_counters(row.final_info.spec)
                        if converted is not None:
                            spec_dict = converted[1]
                    final_ctx_usage = dict(self._ctx_usage) if self._ctx_usage else None
                    if final_ctx_usage is not None:
                        self._pp_ctx_usage_sent = dict(final_ctx_usage)
                    self._pp_session.send(
                        PPOutputFinished(
                            output_index=row.seq,
                            reason=reason,
                            eos_token_id=eos_tok,
                            stop_token_id=stop_tok,
                            stop_text=stop_txt,
                            stop_token_ids=() if trimmed_in_frame else remaining_stop_toks,
                            stop_trimmed=trimmed_in_frame,
                            usage=usage,
                            spec_dec_counters=spec_dict,
                            avg_decoded_tokens_per_iter=self.avg_decoded_tokens_per_iter,
                            ctx_usage=final_ctx_usage,
                        )
                    )
            if not self._pp_closed:
                self._pp_closed = True
                self._pp_session.close("cancelled" if self._aborted else "done")
            self._stream_finished = True
        except PostprocOverflowError as exc:
            self._stream_finished = True
            self._pp_closed = True
            if self._stream is not None:
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            raw_sess = getattr(self._pp_session, "_raw", None)
            if not getattr(raw_sess, "_failed", False):
                self._pp_results.put_nowait(exc)
        except Exception as exc:
            if self._stream is not None:
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            self._stream_finished = True
            if not self._pp_closed:
                self._pp_closed = True
                try:
                    self._pp_session.close("cancelled")
                except Exception:
                    pass
            raw_sess = getattr(self._pp_session, "_raw", None)
            if not (isinstance(exc, PostprocError) and getattr(raw_sess, "_failed", False)):
                self._pp_results.put_nowait(exc)

    async def _pp_drain(self) -> None:
        assert self._pp_session is not None
        assert self._pp_results is not None
        try:
            async for item in self._pp_session:
                self._pp_results.put_nowait(item)
                if item.is_final:
                    if not self._stream_finished and self._stream is not None:
                        self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                    break
        except Exception as exc:
            self._pp_results.put_nowait(exc)
        finally:
            self._pp_results.put_nowait(None)

    def _ensure_output(self, seq_idx: int) -> _CompletionOutputLike:
        out = self._all_outputs.get(seq_idx)
        if out is None:
            out = cast(_CompletionOutputLike, make_completion_output(seq_idx))
            if self._disaggregated_params is not None:
                out.disaggregated_params = self._disaggregated_params
            self._all_outputs[seq_idx] = out
        return out

    def _ensure_seq(self, seq_idx: int) -> tuple[_CompletionOutputLike, _SeqDetokenizer]:
        out = self._ensure_output(seq_idx)
        detok = self._detoks.get(seq_idx)
        if detok is None:
            detok = _SeqDetokenizer(
                self._facade.tokenizer,
                detokenize=self._detokenize,
                skip_special_tokens=bool(
                    getattr(self._sampling_params, "skip_special_tokens", True)
                ),
                spaces_between_special_tokens=bool(
                    getattr(self._sampling_params, "spaces_between_special_tokens", True)
                ),
                stop_strings=self._stop_strs,
                include_stop_str_in_output=self._include_stop,
            )
            self._detoks[seq_idx] = detok
        return out, detok

    @property
    def outputs(self) -> list[_CompletionOutputLike]:
        if self._selected_outputs is not None:
            return self._selected_outputs
        return [self._all_outputs[i] for i in sorted(self._all_outputs)[: self._n]]

    @property
    def _done(self) -> bool:
        return self.finished

    def _pin_remote_blobs_for_thinking(self, handle: int) -> None:
        h = int(handle)
        if h == 0:
            return
        sess = getattr(self._facade, "_session", None)
        defer_fn = getattr(sess, "defer_remote_blob_release", None)
        if callable(defer_fn):
            defer_fn(h)
            if h not in self._pinned_remote_blob_handles:
                self._pinned_remote_blob_handles.append(h)

    def _release_pinned_remote_blobs(self) -> None:
        if not self._pinned_remote_blob_handles:
            return
        handles = list(self._pinned_remote_blob_handles)
        self._pinned_remote_blob_handles.clear()
        sess = getattr(self._facade, "_session", None)
        rel_fn = getattr(sess, "release_deferred_remote_blobs", None)
        if callable(rel_fn):
            for h in handles:
                try:
                    rel_fn(h)
                except Exception:
                    pass

    def _pin_handle_shm_for_thinking(self, handle: int) -> None:
        h = int(handle)
        if h == 0:
            return
        sess = getattr(self._facade, "_session", None)
        defer_fn = getattr(sess, "defer_handle_shm_cleanup", None)
        if callable(defer_fn):
            defer_fn(h)
        self._pinned_shm_handle = h

    def _release_pinned_shm(self, *, cleanup: bool = True) -> None:
        h = self._pinned_shm_handle
        if h == 0:
            return
        self._pinned_shm_handle = 0
        sess = getattr(self._facade, "_session", None)
        rel_fn = getattr(sess, "release_handle_shm_cleanup", None)
        if callable(rel_fn):
            rel_fn(h, cleanup=cleanup)
        elif cleanup and self._facade._blob_client is not None:
            self._facade._blob_client.cleanup_handle_shm(h)

    def _close_cuda_keepalives(self) -> None:
        if self._mapped is not None and self._mapped.tensor_keepalives:
            for ka in self._mapped.tensor_keepalives:
                wire_codec.close_cuda_ipc_keepalive(ka)
            self._mapped.tensor_keepalives.clear()
        if self._deferred_keepalives:
            for ka in self._deferred_keepalives:
                wire_codec.close_cuda_ipc_keepalive(ka)
            self._deferred_keepalives.clear()

    def _release_deferred_handle_resources(self) -> None:
        if self._deferred_handle is not None:
            dh = int(self._deferred_handle)
            self._deferred_handle = None
            sess = getattr(self._facade, "_session", None)
            rel_alloc = getattr(sess, "release_allocated_handle", None)
            if callable(rel_alloc):
                rel_alloc(dh)
            rel_fn = getattr(sess, "release_handle_shm_cleanup", None)
            if callable(rel_fn):
                rel_fn(dh, cleanup=True)
            elif self._facade._blob_client is not None:
                self._facade._blob_client.cleanup_handle_shm(dh)
            rel_remote = getattr(sess, "release_deferred_remote_blobs", None)
            if callable(rel_remote):
                rel_remote(dh)
        self._close_cuda_keepalives()

    def _release_uploaded_input_blobs(self, mapped: MappedRequest | None = None) -> None:
        """Schedule asynchronous ReleaseBlobs for any input blobs uploaded for this request."""
        target = mapped if mapped is not None else self._mapped
        if target is None or not target.uploaded_blob_ids:
            return
        blob_ids = list(target.uploaded_blob_ids)
        target.uploaded_blob_ids.clear()
        blob_client = self._facade._blob_client
        if blob_client is None or self._facade._closing:
            return
        sess = getattr(self._facade, "_session", None)
        if sess is not None and not getattr(sess, "connected", True):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            RequestMapper._release_uploaded_blobs_safely(blob_client, blob_ids),
            name=f"se-release-input-blobs-{self.id}",
        )
        self._facade._bg_tasks.add(task)
        task.add_done_callback(self._facade._bg_tasks.discard)

    def add_end_callback(self, callback: Callable[[str], None]) -> None:
        """Register a one-shot callback invoked with ``'cancelled'`` or ``'error'`` on abnormal end."""
        if self.finished:
            return
        self._end_callbacks.append(callback)

    def _notify_end(self, reason: str) -> None:
        callbacks = list(self._end_callbacks)
        self._end_callbacks.clear()
        for cb in callbacks:
            try:
                cb(reason)
            except Exception:
                pass

    def _schedule_aborted_stream_cleanup(
        self, stream: RequestStream, mapped: MappedRequest | None
    ) -> None:
        """Wait for a cancelled live stream to terminate before releasing input blobs/keepalives."""
        if self._stream_drain_scheduled:
            return
        self._stream_drain_scheduled = True
        target_mapped = mapped if mapped is not None else self._mapped
        has_blobs = bool(target_mapped is not None and target_mapped.uploaded_blob_ids)
        has_ka = bool(
            (target_mapped is not None and target_mapped.tensor_keepalives)
            or self._deferred_keepalives
        )
        if not has_blobs and not has_ka:
            return
        if getattr(stream, "done", False):
            self._release_uploaded_input_blobs(target_mapped)
            self._close_cuda_keepalives()
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._release_uploaded_input_blobs(target_mapped)
            self._close_cuda_keepalives()
            return

        async def _wait_and_release() -> None:
            try:
                while not getattr(stream, "done", False) and not self._facade._closing:
                    await asyncio.sleep(0.01)
            except BaseException:
                pass
            finally:
                if target_mapped is not None and target_mapped.tensor_keepalives:
                    for ka in target_mapped.tensor_keepalives:
                        wire_codec.close_cuda_ipc_keepalive(ka)
                    target_mapped.tensor_keepalives.clear()
                self._close_cuda_keepalives()
                self._release_uploaded_input_blobs(target_mapped)

        task = loop.create_task(
            _wait_and_release(),
            name=f"se-abort-drain-{self.id}",
        )
        self._facade._bg_tasks.add(task)
        task.add_done_callback(self._facade._bg_tasks.discard)

    def _cleanup_active_resources(self, *, push_sentinel: bool = True) -> None:
        """Cancel any active engine stream, postproc session, tasks, and deferred upload."""
        self._stream_finished = True
        deferred_running = False
        if self._deferred_submit_task is not None:
            if not self._deferred_submit_task.done():
                deferred_running = True
                self._deferred_submit_task.cancel()
            elif self._stream is None and not self._deferred_submit_task.cancelled():
                try:
                    exc = self._deferred_submit_task.exception()
                except Exception:
                    exc = None
                if exc is None:
                    try:
                        mapped, stream = self._deferred_submit_task.result()
                    except Exception:
                        mapped, stream = None, None
                    if mapped is not None and self._mapped is None:
                        self._mapped = mapped
                    if stream is not None and self._stream is None:
                        self._stream = stream
        if self._deferred_submit_coro is not None:
            self._deferred_submit_coro.close()
            self._deferred_submit_coro = None

        live_stream = self._stream
        stream_active = live_stream is not None and not getattr(live_stream, "done", False)
        if live_stream is not None:
            live_stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            # The handle was submitted to SessionClient; do not release its handle or unlink SHM
            # synchronously while the engine may still be decoding inputs.
            self._deferred_handle = None
            stream_h = int(getattr(live_stream, "handle", 0) or 0)
            if stream_h != 0:
                sess = getattr(self._facade, "_session", None)
                rel_shm = getattr(sess, "release_handle_shm_cleanup", None)
                if callable(rel_shm):
                    rel_shm(stream_h, cleanup=not stream_active)
                rel_remote = getattr(sess, "release_deferred_remote_blobs", None)
                if callable(rel_remote):
                    rel_remote(stream_h)
        if stream_active:
            self._release_pinned_shm(cleanup=False)
            self._release_pinned_remote_blobs()
            assert live_stream is not None
            self._schedule_aborted_stream_cleanup(live_stream, self._mapped)
        elif not deferred_running:
            self._release_deferred_handle_resources()
            self._release_uploaded_input_blobs()
            self._release_pinned_shm(cleanup=True)
            self._release_pinned_remote_blobs()
        else:
            self._release_pinned_shm(cleanup=False)
            self._release_pinned_remote_blobs()
        if self._pp_session is not None and not self._pp_closed:
            self._pp_closed = True
            try:
                self._pp_session.close("cancelled")
            except Exception:
                pass
        for task in list(self._pp_tasks):
            if not task.done():
                task.cancel()
        self._pp_tasks.clear()
        if push_sentinel and self._pp_results is not None:
            self._pp_results.put_nowait(None)

    def abort(self) -> None:
        if self.finished:
            return
        self._aborted = True
        self._notify_end("cancelled")
        self._cleanup_active_resources(push_sentinel=True)

    def __aiter__(self) -> ServeEngineRequestOutput:
        return self

    async def aresult(self) -> ServeEngineRequestOutput:
        async for _ in self:
            pass
        return self

    def __await__(self) -> Generator[object, None, ServeEngineRequestOutput]:
        return self.aresult().__await__()

    def _snapshot_diffs(self) -> None:
        for out in self._all_outputs.values():
            out._last_text_len = len(out.text)
            out._last_token_ids_len = len(out.token_ids)
            out._last_logprobs_len = len(out.logprobs)

    def _apply_thinking_budget_continuation(
        self,
        row: DecodedRow,
        trigger: BudgetTrigger,
        *,
        mark_finished: bool = True,
        pooled: bool = False,
    ) -> tuple[list[int], int, bool]:
        """Cancel current leg, keep exact pre-budget tokens + closing tag, and submit continuation.

        Returns ``(emitted_tokens_for_caller, kept_row_token_count, did_continue)``.
        """
        assert self._mapped is not None and self._stream is not None
        assert self._facade._session is not None and self._thinking_monitor is not None

        self._thinking_overshoot_tokens += trigger.overshoot_tokens
        if pooled:
            out = self._ensure_output(row.seq)
            detok: _SeqDetokenizer | None = None
        else:
            out, detok = self._ensure_seq(row.seq)

        self._apply_row_level_metadata(row, out, format_prompt_logprobs=not pooled)

        prev_leg_gen = len(out.token_ids) - self._thinking_leg_base_gen_len
        keep_from_row = max(0, trigger.keep_generated_len - prev_leg_gen)
        kept_row_tokens = list(row.tokens[:keep_from_row])
        injected = list(trigger.append_end_tokens)

        if self._thinking_leg_max_tokens is not None:
            avail = max(0, self._thinking_leg_max_tokens - len(out.token_ids))
            kept_row_tokens = kept_row_tokens[:avail]
            injected = injected[: max(0, avail - len(kept_row_tokens))]

        kept_count = len(kept_row_tokens)
        emitted = kept_row_tokens + injected

        if (row.tokens or emitted) and self._first_token_wall_time is None:
            self._first_token_wall_time = _steady_clock_now_seconds()

        if emitted:
            out.token_ids.extend(emitted)
            if not pooled:
                if row.lp_sampled is not None:
                    kept_pairs = _aligned_row_logprobs(row, kept_row_tokens, pad_omitted=True)
                    for tid, lp_v, rk_v, topk_v in kept_pairs:
                        out.logprobs.append(
                            _format_token_logprob(
                                tid,
                                lp_v,
                                rk_v,
                                topk_v,
                                simple=self._logprobs_simple,
                            )
                        )
                    for tok in emitted[len(kept_pairs) :]:
                        out.logprobs.append(
                            _format_token_logprob(
                                tok, 0.0, None, None, simple=self._logprobs_simple
                            )
                        )
                assert detok is not None
                out.text = detok.step(emitted)

        if not pooled and kept_count > 0:
            for kind, name, _begin, _end, tensor in row.tensors:
                if kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                    sliced = _slice_tensor_head(tensor, kept_count)
                    prev_gen = out.generation_logits
                    has_range = _end > _begin >= 0
                    if prev_gen is not None and has_range:
                        cut = self._thinking_leg_base_logits_len + int(_begin)
                        prev_gen = _slice_tensor_head(prev_gen, cut)
                    out.generation_logits = _concat_streaming_tensors(prev_gen, sliced)
                elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                    if out.additional_generation_outputs is None:
                        out.additional_generation_outputs = {}
                    sliced = _slice_tensor_head(tensor, kept_count)
                    prev_add = out.additional_generation_outputs.get(name)
                    has_range = _end > _begin >= 0
                    if prev_add is not None and has_range:
                        base_add = self._thinking_leg_base_add_lens.get(name, 0)
                        cut = base_add + int(_begin)
                        prev_add = _slice_tensor_head(prev_add, cut)
                    out.additional_generation_outputs[name] = _concat_streaming_tensors(
                        prev_add, sliced
                    )

        total_generated = len(out.token_ids)

        def _finish_on_length() -> tuple[list[int], int, bool]:
            assert self._stream is not None
            if not row.is_request_done:
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            out.finish_reason = "length"
            if detok is not None:
                out.text = detok.finish()
                if detok.stop_match_str is not None and out.stop_reason is None:
                    out.finish_reason = "stop"
                    out.stop_reason = detok.stop_match_str
            fi = (
                row.final_info
                if row.final_info is not None
                else pb.output_pb2.FinalInfo(
                    usage=pb.output_pb2.Usage(
                        prompt_tokens=self._orig_prompt_len,
                        completion_tokens=total_generated,
                        cached_tokens=self.cached_tokens,
                    )
                )
            )
            self._apply_final_info(out, fi, row.time_breakdown)
            self._stream_finished = True
            self._finalize_request(mark_finished=mark_finished)
            return emitted, kept_count, False

        remaining_max: int | None = None
        if self._thinking_leg_max_tokens is not None:
            remaining_max = self._thinking_leg_max_tokens - total_generated
            if remaining_max <= 0:
                return _finish_on_length()

        if _has_disagg_multimodal_without_local_mm(
            self._mapped.request, self._disaggregated_params
        ):
            if not row.is_request_done:
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                "thinking_token_budget continuation is not supported on disaggregated "
                "generation_only requests carrying multimodal handoff state without local "
                "multimodal inputs",
            )

        cont_req = pb.request_pb2.Request()
        cont_req.CopyFrom(self._mapped.request)
        if int(cont_req.phase) == pb.common_pb2.PHASE_GENERATION_ONLY:
            cont_req.phase = pb.common_pb2.PHASE_AGGREGATED
            cont_req.ClearField("disagg")
        if cont_req.HasField("output"):
            cont_req.output.ClearField("prompt_logprobs")
            cont_req.output.return_expanded_prompt = False
            if cont_req.output.HasField("tensors"):
                cont_req.output.tensors.context_logits = False
                cont_req.output.tensors.encoder_output = False
                del cont_req.output.tensors.additional_context[:]
        is_media_mm = (
            cont_req.HasField("mm")
            and int(cont_req.mm.mode) == pb.request_pb2.MULTIMODAL_MODE_MEDIA
        )
        base_prompt = self._raw_prompt_token_ids if is_media_mm else self.prompt_token_ids
        cont_prompt = list(base_prompt) + list(out.token_ids)

        del cont_req.prompt_tokens[:]
        cont_req.prompt_tokens.extend(cont_prompt)
        if remaining_max is not None:
            cont_req.stop.max_tokens = remaining_max
        if cont_req.stop.HasField("min_tokens"):
            rem_min = max(0, int(cont_req.stop.min_tokens) - total_generated)
            if rem_min == 0:
                cont_req.stop.ClearField("min_tokens")
            else:
                cont_req.stop.min_tokens = rem_min

        # Validate continuation prompt length & serialized size before mutating state or submitting.
        caps = self._facade._capabilities.capabilities
        if caps.HasField("model"):
            cp_size = (
                max(1, int(caps.parallel.cp))
                if caps.HasField("parallel") and caps.parallel.cp
                else 1
            )
            known_prompt_len = (
                max(len(cont_prompt), len(self.prompt_token_ids) + total_generated)
                if is_media_mm
                else len(cont_prompt)
            )
            eff_prompt_len = known_prompt_len // cp_size
            max_seq_len = int(caps.model.max_seq_len)
            if max_seq_len > 0:
                if eff_prompt_len == max_seq_len:
                    return _finish_on_length()
                if eff_prompt_len > max_seq_len:
                    if not row.is_request_done:
                        self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                    raise EngineRequestError(
                        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                        f"Thinking-budget continuation prompt length ({known_prompt_len}, "
                        f"effective {eff_prompt_len}) exceeds max_seq_len ({max_seq_len})",
                        field="prompt_tokens",
                    )
            max_num_tokens = int(caps.model.max_num_tokens)
            if (
                not is_media_mm
                and not caps.model.chunked_prefill
                and max_num_tokens > 0
                and eff_prompt_len > max_num_tokens
            ):
                if not row.is_request_done:
                    self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                raise EngineRequestError(
                    pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                    f"Thinking-budget continuation prompt length ({len(cont_prompt)}, "
                    f"effective {eff_prompt_len}) exceeds max_num_tokens ({max_num_tokens}) "
                    "without chunked_prefill",
                    field="prompt_tokens",
                )
        sess_limits = self._facade._session.limits
        max_req_bytes = int(sess_limits.max_request_bytes) if sess_limits else 0
        if max_req_bytes > 0 and cont_req.ByteSize() > max_req_bytes:
            if not row.is_request_done:
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                f"Thinking-budget continuation request size ({cont_req.ByteSize()} bytes) "
                f"exceeds max_request_bytes ({max_req_bytes})",
            )

        old_handle = int(getattr(self._stream, "handle", 0) or 0)
        if old_handle != 0:
            self._pin_remote_blobs_for_thinking(old_handle)
        new_handle = self._facade._session.allocate_handle()
        if self._facade._blob_client is not None and old_handle != 0:
            self._facade._blob_client.transfer_handle_shm(old_handle, new_handle)
        self._release_pinned_shm(cleanup=False)
        self._pin_handle_shm_for_thinking(new_handle)
        self._pin_remote_blobs_for_thinking(new_handle)

        submitted = False
        try:
            if not row.is_request_done:
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)

            cont_req.handle = new_handle
            new_stream = self._facade._session.submit(cont_req, validate=False)
            submitted = True
            self._thinking_continuations += 1
            self._thinking_leg_base_gen_len = total_generated
            self._thinking_leg_base_logits_len = _tensor_len_dim0(out.generation_logits)
            self._thinking_leg_base_add_lens = {
                k: _tensor_len_dim0(v)
                for k, v in (out.additional_generation_outputs or {}).items()
                if k != "routed_experts"
            }
            self._thinking_leg_start_time = _steady_clock_now_seconds()
            self._thinking_monitor.reset_for_continuation(cont_prompt)
            self._stream = new_stream
        except BaseException:
            if not submitted:
                rel_alloc = getattr(self._facade._session, "release_allocated_handle", None)
                if callable(rel_alloc):
                    rel_alloc(new_handle)
            self._release_pinned_shm(cleanup=True)
            self._release_pinned_remote_blobs()
            raise
        self._facade._record_generate_sent(int(cont_req.phase))
        return emitted, kept_count, True

    async def __anext__(self) -> ServeEngineRequestOutput:
        if self.finished:
            raise StopAsyncIteration
        if self._stream is None:
            try:
                await self._ensure_submitted()
            except EngineRequestError as exc:
                self.error = str(exc)
                self.finished = True
                self._notify_end("error")
                self._cleanup_active_resources(push_sentinel=False)
                if is_client_fault_error_code(exc.code):
                    raise ValueError(str(exc)) from exc
                raise
            except BaseException as exc:
                self.error = str(exc)
                self.finished = True
                self._notify_end("error")
                self._cleanup_active_resources(push_sentinel=False)
                raise
            if self._aborted:
                self.finished = True
                raise StopAsyncIteration
        if self._pp_results is not None:
            try:
                item = await self._pp_results.get()
            except BaseException as exc:
                self.error = str(exc)
                self.finished = True
                self._notify_end("error")
                self._cleanup_active_resources(push_sentinel=False)
                raise
            if item is None:
                self.finished = True
                self._end_callbacks.clear()
                for task in list(self._pp_tasks):
                    if not task.done():
                        task.cancel()
                self._pp_tasks.clear()
                live_stream = self._stream
                stream_active = live_stream is not None and not getattr(live_stream, "done", False)
                if stream_active:
                    assert live_stream is not None
                    self._release_pinned_shm(cleanup=False)
                    self._release_pinned_remote_blobs()
                    self._schedule_aborted_stream_cleanup(live_stream, self._mapped)
                else:
                    self._release_pinned_shm(cleanup=True)
                    self._release_pinned_remote_blobs()
                    self._release_uploaded_input_blobs()
                    self._close_cuda_keepalives()
                raise StopAsyncIteration
            if isinstance(item, BaseException):
                self.error = str(item)
                self.finished = True
                self._notify_end("error")
                self._cleanup_active_resources(push_sentinel=False)
                if isinstance(item, EngineRequestError) and is_client_fault_error_code(item.code):
                    raise ValueError(str(item)) from item
                raise item
            chunks = item.chunks
            if item.is_final and self.avg_decoded_tokens_per_iter is not None:
                for choice in getattr(chunks, "choices", None) or ():
                    if (
                        hasattr(choice, "avg_decoded_tokens_per_iter")
                        and getattr(choice, "avg_decoded_tokens_per_iter", None) is None
                    ):
                        choice.avg_decoded_tokens_per_iter = self.avg_decoded_tokens_per_iter
            if item.is_final and self._disaggregated_params is not None:
                from tensorrt_llm.serve.openai_protocol import to_disaggregated_params

                src_dp = self.disaggregated_params or self._disaggregated_params
                dp = to_disaggregated_params(src_dp)
                is_ctx_handoff = (
                    self.disaggregated_params is not None
                    and getattr(self.disaggregated_params, "request_type", None) == "context_only"
                )
                for choice in getattr(chunks, "choices", None) or ():
                    existing_dp = getattr(choice, "disaggregated_params", False)
                    if is_ctx_handoff or existing_dp is None:
                        if (
                            dp is not None
                            and existing_dp is not None
                            and existing_dp is not False
                            and getattr(dp, "resolved_thinking", None) is None
                            and getattr(existing_dp, "resolved_thinking", None) is not None
                        ):
                            dp.resolved_thinking = existing_dp.resolved_thinking
                        choice.disaggregated_params = dp
                if (
                    is_ctx_handoff
                    and hasattr(chunks, "disaggregated_params")
                    and not getattr(chunks, "choices", None)
                ):
                    chunks.disaggregated_params = dp
                    if hasattr(chunks, "prompt_token_ids"):
                        chunks.prompt_token_ids = list(self.prompt_token_ids)
                if (
                    isinstance(chunks, tuple)
                    and chunks
                    and hasattr(chunks[0], "disaggregated_params")
                ):
                    if is_ctx_handoff:
                        chunks[0].disaggregated_params = dp
                        if hasattr(chunks[0], "prompt_token_ids"):
                            chunks[0].prompt_token_ids = list(self.prompt_token_ids)
            self.outputs[0]._postprocess_result = chunks
            if item.is_final:
                self.finished = True
                self._end_callbacks.clear()
                self._stream_finished = True
                live_stream = self._stream
                stream_active = live_stream is not None and not getattr(live_stream, "done", False)
                if live_stream is not None:
                    live_stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                if self._pp_session is not None and not self._pp_closed:
                    self._pp_closed = True
                    try:
                        self._pp_session.close("done")
                    except Exception:
                        pass
                for task in list(self._pp_tasks):
                    if not task.done():
                        task.cancel()
                self._pp_tasks.clear()
                if stream_active:
                    assert live_stream is not None
                    self._release_pinned_shm(cleanup=False)
                    self._release_pinned_remote_blobs()
                    self._schedule_aborted_stream_cleanup(live_stream, self._mapped)
                else:
                    self._release_pinned_shm(cleanup=True)
                    self._release_pinned_remote_blobs()
                    self._release_uploaded_input_blobs()
                    self._close_cuda_keepalives()
            return self
        assert self._stream is not None
        try:
            while True:
                row = await self._stream.__anext__()
                if (
                    not self._aborted
                    and self._thinking_monitor is not None
                    and row.seq == 0
                    and row.tokens
                    and row.replace_from == wire_codec.NO_REPLACE_FROM
                ):
                    trigger = self._thinking_monitor.check_step(row.tokens)
                    if _should_ignore_thinking_trigger(row, trigger):
                        trigger = None
                    if trigger is not None:
                        self._snapshot_diffs()
                        emitted, _kept_count, continued = self._apply_thinking_budget_continuation(
                            row, trigger
                        )
                        if self.finished:
                            return self
                        if emitted and self._streaming:
                            return self
                        if continued:
                            continue
                changed = self._apply_decoded_row(row)
                if self.finished:
                    return self
                if changed and self._streaming:
                    return self
        except StopAsyncIteration:
            if not self.finished:
                self._finalize_request()
                if self._aborted:
                    raise
                return self
            raise
        except EngineRequestError as exc:
            self.error = str(exc)
            self.finished = True
            self._notify_end("error")
            self._cleanup_active_resources(push_sentinel=False)
            if is_client_fault_error_code(exc.code):
                raise ValueError(str(exc)) from exc
            raise
        except BaseException as exc:
            self.error = str(exc)
            self.finished = True
            self._notify_end("error")
            self._cleanup_active_resources(push_sentinel=False)
            raise

    def _apply_decoded_row(self, row: DecodedRow, *, mark_finished: bool = True) -> bool:
        self._snapshot_diffs()
        out, detok = self._ensure_seq(row.seq)

        self._apply_row_level_metadata(row, out, format_prompt_logprobs=True)

        is_beam_replace = row.replace_from != wire_codec.NO_REPLACE_FROM
        if row.tokens and self._first_token_wall_time is None:
            self._first_token_wall_time = _steady_clock_now_seconds()

        if is_beam_replace:
            out.token_ids = list(row.all_token_ids)
            if row.lp_sampled is not None or out.logprobs:
                pos = min(max(0, int(row.replace_from)), len(out.token_ids))
                if pos > len(out.logprobs):
                    for tid in out.token_ids[len(out.logprobs) : pos]:
                        out.logprobs.append(
                            _format_token_logprob(
                                tid, 0.0, None, None, simple=self._logprobs_simple
                            )
                        )
                if row.lp_sampled is not None:
                    new_lps = [
                        _format_token_logprob(
                            tid,
                            lp_v,
                            rk_v,
                            topk_v,
                            simple=self._logprobs_simple,
                        )
                        for tid, lp_v, rk_v, topk_v in _aligned_row_logprobs(
                            row, row.tokens, pad_omitted=True
                        )
                    ]
                    out.logprobs[pos:] = new_lps
                else:
                    del out.logprobs[pos:]
                if len(out.logprobs) > len(out.token_ids):
                    del out.logprobs[len(out.token_ids) :]
                elif len(out.logprobs) < len(out.token_ids):
                    for tid in out.token_ids[len(out.logprobs) :]:
                        out.logprobs.append(
                            _format_token_logprob(
                                tid, 0.0, None, None, simple=self._logprobs_simple
                            )
                        )
            out.text = detok.step(row.tokens, replaced_all_tokens=out.token_ids)
        elif row.tokens:
            out.token_ids.extend(row.tokens)
            if row.lp_sampled is not None:
                for tid, lp_v, rk_v, topk_v in _aligned_row_logprobs(
                    row, row.tokens, pad_omitted=True
                ):
                    out.logprobs.append(
                        _format_token_logprob(
                            tid,
                            lp_v,
                            rk_v,
                            topk_v,
                            simple=self._logprobs_simple,
                        )
                    )
            out.text = detok.step(row.tokens)

        for kind, name, _begin, _end, tensor in row.tensors:
            if kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                prev_gen = out.generation_logits
                has_range = _end > _begin >= 0
                if prev_gen is not None and (is_beam_replace or has_range):
                    local_cut = int(_begin) if has_range else int(row.replace_from)
                    cut = self._thinking_leg_base_logits_len + local_cut
                    prev_gen = _slice_tensor_head(prev_gen, cut)
                out.generation_logits = _concat_streaming_tensors(prev_gen, tensor)
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS:
                if out.additional_generation_outputs is None:
                    out.additional_generation_outputs = {}
                out.additional_generation_outputs["routed_experts"] = tensor
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                if out.additional_generation_outputs is None:
                    out.additional_generation_outputs = {}
                prev_add = out.additional_generation_outputs.get(name)
                has_range = _end > _begin >= 0
                if prev_add is not None and (is_beam_replace or has_range):
                    local_cut = int(_begin) if has_range else int(row.replace_from)
                    base_add = self._thinking_leg_base_add_lens.get(name, 0)
                    cut = base_add + local_cut
                    prev_add = _slice_tensor_head(prev_add, cut)
                out.additional_generation_outputs[name] = _concat_streaming_tensors(
                    prev_add, tensor
                )

        if row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE and row.handoff is not None:
            prefill_usage = (
                row.final_info.prefill_usage
                if (row.final_info is not None and row.final_info.HasField("prefill_usage"))
                else None
            )
            fallback_id = getattr(self._disaggregated_params, "disagg_request_id", None) or getattr(
                self._disaggregated_params, "ctx_request_id", None
            )
            unpacked = signed_handoff_to_disaggregated_params(
                row.handoff,
                fallback_request_id=fallback_id,
                prefill_usage=prefill_usage,
            )
            if getattr(unpacked, "expanded_prompt_tokens", None):
                self.prompt_token_ids = list(unpacked.expanded_prompt_tokens)
                self._orig_prompt_len = len(self.prompt_token_ids)
            self.disaggregated_params = unpacked
            out.disaggregated_params = unpacked
            if row.is_request_done:
                for seq_out in self._all_outputs.values():
                    seq_out.disaggregated_params = unpacked
            self._facade._record_prefill_ready_received()

        if row.is_seq_final or row.finish != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
            out.text = detok.finish()
            finish_str = finish_reason_to_str(row.finish)
            if finish_str is not None:
                out.finish_reason = finish_str
                if (
                    row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
                    and row.handoff is not None
                    and row.is_request_done
                ):
                    for seq_out in self._all_outputs.values():
                        if seq_out.finish_reason is None:
                            seq_out.finish_reason = finish_str
            matched_int_stop = (
                row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                and 0 <= row.stop_index < len(self._stop_entries)
                and isinstance(self._stop_entries[row.stop_index][0], int)
            )
            detok_stop_wins = (
                detok.stop_match_str is not None
                and row.finish != pb.common_pb2.FINISH_REASON_CANCELLED
                and not matched_int_stop
            )
            text_redecoded = False
            if row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE:
                text_redecoded = _trim_stop_sequence(
                    out,
                    detok,
                    stop_index=row.stop_index,
                    stop_entries=self._stop_entries,
                    include_stop=self._include_stop,
                    detok_trimmed_stop=(detok.stop_match_str is not None),
                )
            elif detok_stop_wins:
                # Match DetokenizedGenerationResultBase / PostprocPool parity: when the decoded
                # text matched a requested stop string (including on END_ID or LENGTH), report
                # finish_reason="stop" and stop_reason=stop_str so out.text and stop_reason agree.
                out.finish_reason = "stop"
                out.stop_reason = detok.stop_match_str
            if (
                detok.stop_match_str is not None
                and (
                    row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
                    or (matched_int_stop and not text_redecoded)
                )
                and self._detokenize
            ):
                # detok.finish() cut text at a stop string even though the engine cancelled or
                # stopped on an integer stop_token_id without re-decoding; restore decoded text.
                out.text = detok.decode_full(out.token_ids)
                out._last_text_len = min(out._last_text_len, len(out.text))

            # Parity with executor/result.py:1169-1176: omit trailing EOS from decoded text
            # only, preserving output.token_ids and output.logprobs intact.
            if (
                bool(getattr(self._sampling_params, "_omit_chat_eos", False))
                and not bool(getattr(self._sampling_params, "skip_special_tokens", True))
                and not self._include_stop
                and not detok_stop_wins
                and out.finish_reason == "stop"
                and out.stop_reason is None
                and out.token_ids
            ):
                sp_end_id = getattr(self._sampling_params, "end_id", None)
                if (
                    sp_end_id is None
                    and self._mapped is not None
                    and self._mapped.request.stop.HasField("end_id")
                ):
                    sp_end_id = int(self._mapped.request.stop.end_id)
                hf_tok = (
                    getattr(self._facade.tokenizer, "tokenizer", None) or self._facade.tokenizer
                )
                tok_eos_raw = getattr(hf_tok, "eos_token_id", None) if hf_tok is not None else None
                if isinstance(tok_eos_raw, (list, tuple)):
                    tok_eos_ids = {int(x) for x in tok_eos_raw if isinstance(x, int)}
                elif isinstance(tok_eos_raw, int) and not isinstance(tok_eos_raw, bool):
                    tok_eos_ids = {int(tok_eos_raw)}
                else:
                    tok_eos_ids = set()
                tail_tok = out.token_ids[-1]
                if (
                    sp_end_id is not None
                    and tail_tok == int(sp_end_id)
                    and (not tok_eos_ids or tail_tok in tok_eos_ids)
                ):
                    if self._detokenize:
                        out.text = detok.decode_full(out.token_ids[:-1])
                    out._last_text_len = min(out._last_text_len, len(out.text))

            if row.final_info is not None:
                self._apply_final_info(out, row.final_info, row.time_breakdown)

        if row.is_request_done:
            self._stream_finished = True
            self._finalize_request(mark_finished=mark_finished)

        return True

    def _apply_final_info(
        self,
        out: _CompletionOutputLike,
        fi: ProtoMessage,
        time_breakdown: DecodedTimeBreakdown | None,
    ) -> None:
        if self._thinking_continuations == 0:
            if fi.HasField("usage"):
                if fi.usage.cached_tokens:
                    self.cached_tokens = max(self.cached_tokens, int(fi.usage.cached_tokens))
            if (
                fi.HasField("prefill_usage")
                and getattr(self.disaggregated_params, "request_type", None)
                != REQUEST_TYPE_CONTEXT_ONLY
            ):
                self._apply_prefill_usage(fi.prefill_usage)
            if fi.HasField("ctx_chunks"):
                self.ctx_chunks = fi.ctx_chunks
        if fi.HasField("decoding"):
            self.decoding_iter = max(self.decoding_iter, int(fi.decoding.decoding_iter))
            self.avg_decoded_tokens_per_iter = float(fi.decoding.avg_decoded_tokens_per_iter)
        if fi.HasField("spec"):
            converted = _spec_proto_to_counters(fi.spec)
            if converted is not None:
                out._spec_dec_counters = converted[0]
        if fi.HasField("timing"):
            t = fi.timing
            has_sched = t.HasField("first_scheduled_us")
            has_ft = t.HasField("first_token_us")
            has_lt = t.HasField("last_token_us")
            local_bytes = (
                int(t.kv_transfer_local_bytes) if t.HasField("kv_transfer_local_bytes") else None
            )
            local_dur = (
                datetime.timedelta(seconds=float(t.kv_transfer_local_duration_s))
                if t.HasField("kv_transfer_local_duration_s")
                else None
            )
            if self._thinking_continuations == 0:
                base_s = self._arrival_time
                tm = _PerfTimingMetrics(
                    arrival_time=datetime.timedelta(seconds=base_s),
                    first_scheduled_time=(
                        datetime.timedelta(seconds=base_s + int(t.first_scheduled_us) / 1e6)
                        if has_sched
                        else None
                    ),
                    first_token_time=(
                        datetime.timedelta(seconds=base_s + int(t.first_token_us) / 1e6)
                        if has_ft
                        else None
                    ),
                    last_token_time=(
                        datetime.timedelta(seconds=base_s + int(t.last_token_us) / 1e6)
                        if has_lt
                        else None
                    ),
                    kv_cache_transfer_start=(
                        datetime.timedelta(seconds=base_s + int(t.kv_transfer_start_us) / 1e6)
                        if t.HasField("kv_transfer_start_us")
                        else None
                    ),
                    kv_cache_transfer_end=(
                        datetime.timedelta(seconds=base_s + int(t.kv_transfer_end_us) / 1e6)
                        if t.HasField("kv_transfer_end_us")
                        else None
                    ),
                    kv_cache_size=(
                        int(t.kv_transfer_bytes) if t.HasField("kv_transfer_bytes") else None
                    ),
                    kv_cache_transfer_local_size=local_bytes,
                    kv_cache_transfer_local_duration=local_dur,
                )
            else:
                now_s = _steady_clock_now_seconds()
                ft_offset_s = int(t.first_token_us) / 1e6 if has_ft else 0.0
                lt_offset_s = int(t.last_token_us) / 1e6 if has_lt else 0.0
                first_tok_s = (
                    self._first_token_wall_time
                    if self._first_token_wall_time is not None
                    else max(self._arrival_time, self._thinking_leg_start_time + ft_offset_s)
                )
                last_tok_s = max(
                    now_s,
                    first_tok_s,
                    self._thinking_leg_start_time + lt_offset_s,
                )
                tm = _PerfTimingMetrics(
                    arrival_time=datetime.timedelta(seconds=self._arrival_time),
                    first_scheduled_time=(
                        datetime.timedelta(
                            seconds=min(
                                first_tok_s, self._arrival_time + int(t.first_scheduled_us) / 1e6
                            )
                        )
                        if has_sched
                        else None
                    ),
                    first_token_time=datetime.timedelta(seconds=first_tok_s),
                    last_token_time=datetime.timedelta(seconds=last_tok_s),
                    kv_cache_transfer_start=(
                        datetime.timedelta(
                            seconds=self._thinking_leg_start_time
                            + int(t.kv_transfer_start_us) / 1e6
                        )
                        if t.HasField("kv_transfer_start_us")
                        else None
                    ),
                    kv_cache_transfer_end=(
                        datetime.timedelta(
                            seconds=self._thinking_leg_start_time + int(t.kv_transfer_end_us) / 1e6
                        )
                        if t.HasField("kv_transfer_end_us")
                        else None
                    ),
                    kv_cache_size=(
                        int(t.kv_transfer_bytes) if t.HasField("kv_transfer_bytes") else None
                    ),
                    kv_cache_transfer_local_size=local_bytes,
                    kv_cache_transfer_local_duration=local_dur,
                )
            kv_m = _PerfKvCacheMetrics()
            if t.HasField("kv_blocks"):
                kv_m = _PerfKvCacheMetrics(
                    num_total_allocated_blocks=int(t.kv_blocks.allocated),
                    num_new_allocated_blocks=int(t.kv_blocks.new_blocks),
                    num_reused_blocks=int(t.kv_blocks.reused),
                    num_missed_blocks=int(t.kv_blocks.missed),
                    kv_cache_hit_rate=float(t.kv_cache_hit_rate),
                )
            spec_m = _PerfSpecDecMetrics()
            if fi.HasField("spec"):
                total_d = int(fi.spec.total_drafted)
                total_a = int(fi.spec.total_accepted)
                spec_m = _PerfSpecDecMetrics(
                    acceptance_rate=(total_a / total_d) if total_d > 0 else None,
                    total_accepted_draft_tokens=total_a,
                    total_draft_tokens=total_d,
                )
            out.request_perf_metrics = _PerfMetrics(
                timing_metrics=tm,
                first_iter=int(t.first_iter),
                last_iter=int(t.last_iter),
                kv_cache_metrics=kv_m,
                speculative_decoding=spec_m,
            )

        # Populate Prometheus-compatible metrics dict using v1.1 RequestTiming (first_scheduled_us
        # gives the scheduling queue offset) with steady-clock fallback.
        if out.finish_reason:
            try:
                from tensorrt_llm.metrics.collector import MetricsCollector
                from tensorrt_llm.metrics.enums import MetricNames

                finish_key: object = MetricsCollector.labelname_finish_reason
                cand: dict[object, object] = {finish_key: out.finish_reason}
                if fi.HasField("timing") and self._thinking_continuations == 0:
                    t = fi.timing
                    e2e_s = int(t.last_token_us) / 1e6 if t.HasField("last_token_us") else 0.0
                    ttft_s = int(t.first_token_us) / 1e6 if t.HasField("first_token_us") else 0.0
                    sched_s = (
                        int(t.first_scheduled_us) / 1e6
                        if t.HasField("first_scheduled_us")
                        else None
                    )
                    if e2e_s > 0:
                        cand[MetricNames.E2E] = e2e_s
                    if ttft_s > 0:
                        cand[MetricNames.TTFT] = ttft_s
                    if sched_s is not None:
                        cand[MetricNames.REQUEST_QUEUE_TIME] = max(0.0, sched_s)
                        if ttft_s > sched_s:
                            cand[MetricNames.PREFILL_TIME] = ttft_s - sched_s
                        if e2e_s > sched_s:
                            cand[MetricNames.INFERENCE_TIME] = e2e_s - sched_s
                    if e2e_s > ttft_s and ttft_s > 0:
                        cand[MetricNames.DECODE_TIME] = e2e_s - ttft_s
                    if len(out.token_ids) > 1 and e2e_s > ttft_s and ttft_s > 0:
                        cand[MetricNames.TPOT] = (e2e_s - ttft_s) / (len(out.token_ids) - 1)
                else:
                    now_s = _steady_clock_now_seconds()
                    e2e_s = max(0.0, now_s - self._arrival_time)
                    if e2e_s > 0:
                        cand[MetricNames.E2E] = e2e_s
                    if self._first_token_wall_time is not None:
                        ttft_s = max(0.0, self._first_token_wall_time - self._arrival_time)
                        if ttft_s > 0:
                            cand[MetricNames.TTFT] = ttft_s
                        if len(out.token_ids) > 1 and e2e_s > ttft_s:
                            cand[MetricNames.TPOT] = (e2e_s - ttft_s) / (len(out.token_ids) - 1)
                if self._thinking_continuations > 0:
                    prompt_toks = self._orig_prompt_len
                    cached_toks = self.cached_tokens
                else:
                    prompt_toks = (
                        int(fi.usage.prompt_tokens)
                        if fi.HasField("usage") and fi.usage.prompt_tokens
                        else len(self.prompt_token_ids)
                    )
                    cached_toks = (
                        int(fi.usage.cached_tokens) if fi.HasField("usage") else self.cached_tokens
                    )
                gen_toks = len(out.token_ids)
                if out.index == 0:
                    cand[MetricNames.PROMPT_TOKENS] = prompt_toks
                    cand[MetricNames.PROMPT_CACHE_CACHED_TOKENS] = cached_toks
                cand[MetricNames.GENERATION_TOKENS] = gen_toks
                if fi.HasField("spec"):
                    if fi.spec.drafted_per_pos and fi.spec.accepted_per_pos:
                        cand[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = list(fi.spec.drafted_per_pos)
                        cand[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = list(fi.spec.accepted_per_pos)
                    elif fi.spec.total_drafted > 0:
                        cand[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = [int(fi.spec.total_drafted)]
                        cand[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = [int(fi.spec.total_accepted)]
            except Exception:
                cand = {"finished_reason": out.finish_reason}
            self.candidate_metrics.append(cand)
            self.metrics_dict.update(cand)

        if time_breakdown is not None:
            base_s = (
                self._thinking_leg_start_time
                if self._thinking_continuations > 0
                else self._arrival_time
            )

            def _from_step(s: ProtoMessage, *, is_ctx_chunk: bool) -> dict[str, object]:
                sampler_skipped = (
                    is_ctx_chunk and int(s.sample_start_us) == 0 and int(s.sample_end_us) == 0
                )
                entry: dict[str, object] = {
                    "forward_start_time": base_s + int(s.forward_start_us) / 1e6,
                    "forward_end_time": base_s + int(s.forward_end_us) / 1e6,
                    "sample_start_time": (
                        None if sampler_skipped else base_s + int(s.sample_start_us) / 1e6
                    ),
                    "sample_end_time": (
                        None if sampler_skipped else base_s + int(s.sample_end_us) / 1e6
                    ),
                    "gpu_forward_time": (
                        float(s.gpu_forward_ms) if s.HasField("gpu_forward_ms") else 0.0
                    ),
                    "gpu_sample_time": (
                        float(s.gpu_sample_ms) if s.HasField("gpu_sample_ms") else 0.0
                    ),
                    "token_time": base_s + int(s.token_us) / 1e6,
                }
                if s.HasField("iter"):
                    entry["iter"] = int(s.iter)
                return entry

            tb_dict: dict[str, object] = {}
            if time_breakdown.steps:
                tb_dict["step_metrics"] = [
                    _from_step(s, is_ctx_chunk=False) for s in time_breakdown.steps
                ]
            if time_breakdown.ctx_chunks:
                tb_dict["ctx_chunk_metrics"] = [
                    _from_step(c, is_ctx_chunk=True) for c in time_breakdown.ctx_chunks
                ]
            if time_breakdown.ctx_gpu_forward_ms is not None:
                tb_dict["ctx_gpu_forward_time"] = float(time_breakdown.ctx_gpu_forward_ms)
            if time_breakdown.ctx_gpu_sample_ms is not None:
                tb_dict["ctx_gpu_sample_time"] = float(time_breakdown.ctx_gpu_sample_ms)
            self.time_breakdown_metrics = tb_dict

    def _finalize_request(self, *, mark_finished: bool = True) -> None:
        if mark_finished:
            self.finished = True
            self._end_callbacks.clear()
        self._release_pinned_shm(cleanup=True)
        self._release_pinned_remote_blobs()
        self._release_uploaded_input_blobs()
        self._close_cuda_keepalives()
        all_seq = [self._all_outputs[i] for i in sorted(self._all_outputs)]
        if not self._use_beam and self._best_of > self._n and len(all_seq) > self._n:
            ranked = sorted(
                all_seq,
                key=lambda o: (
                    float("-inf")
                    if o.cumulative_logprob is None or math.isnan(o.cumulative_logprob)
                    else float(o.cumulative_logprob)
                ),
                reverse=True,
            )[: self._n]
            for new_idx, out in enumerate(ranked):
                out.index = new_idx
            self._selected_outputs = ranked
        else:
            selected = all_seq[: self._n]
            for new_idx, out in enumerate(selected):
                out.index = new_idx
            self._selected_outputs = selected


class ServeEngineLLM:
    """AsyncLLM-compatible facade for OpenAIServer backed by protocol v1 (trtllm.engine.v1).

    Supports aggregated and disaggregated ctx/gen worker serving over gRPC.
    """

    postproc_host = True
    takes_request_data = True

    def __init__(
        self,
        *,
        endpoint: str,
        args: object = None,
        tokenizer: object = None,
        input_processor: object = None,
        hf_model_dir: str | None = None,
        tokenizer_dir: str | None = None,
        ready_timeout: float = DEFAULT_READY_TIMEOUT_S,
        control_timeout: float = DEFAULT_CONTROL_TIMEOUT_S,
        engine_lost_timeout: float = DEFAULT_ENGINE_LOST_TIMEOUT_S,
        health_poll_interval: float = HEALTH_POLL_SECONDS,
        on_engine_lost: Callable[[ServeEngineLLM], None] = _default_stop_frontend,
        postproc_workers: int | None = None,
        server_role: object = None,
        check_tokenizer_fingerprint: bool = True,
        want_iteration_stats: bool = True,
        tensor_delivery: Sequence[int] = (),
        grpc_options: Sequence[tuple[str, object]] = (),
    ) -> None:
        self.endpoint = endpoint
        self.args = args
        self.tokenizer = tokenizer
        self.input_processor = input_processor
        self._hf_model_dir = hf_model_dir or ""
        self._tokenizer_dir = tokenizer_dir or self._hf_model_dir
        self._ready_timeout = float(ready_timeout)
        self._control_timeout = float(control_timeout)
        self._engine_lost_timeout = float(engine_lost_timeout)
        self._health_poll_interval = float(health_poll_interval)
        self._on_engine_lost = on_engine_lost
        self._server_role = server_role
        self._check_fingerprint = bool(check_tokenizer_fingerprint)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._tensor_delivery = list(tensor_delivery)
        self._grpc_options = list(grpc_options)
        self.llm_id = f"engine-grpc-{uuid.uuid4().hex[:12]}"

        self._executor = _FacadeExecutor()
        self._capabilities = CapabilityCache()
        self._channel: grpc.aio.Channel | None = None
        self._control: ControlClient | None = None
        self._blob_client: BlobClient | None = None
        self._session: SessionClient | None = None
        self._mapper: RequestMapper | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server_info_cache: ProtoMessage | None = None
        self._healthy = False
        self._closing = False
        self._health_task: asyncio.Task[None] | None = None
        self._last_iter_seen: int | None = None
        self._last_load_stat_key: tuple[int, int, int, int] | None = None
        self._kv_events_buffer: collections.deque[dict[str, object]] = collections.deque(
            maxlen=_KV_EVENTS_BUFFER_MAXLEN
        )
        self._kv_events_task: asyncio.Task[None] | None = None
        self._kv_events_last_id: int | None = None
        self._kv_events_subscribe_enabled = False
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._hashed_input_processor_src: object = None
        self._hashed_input_processor: (
            Callable[[object, object], tuple[Sequence[int], object]] | None
        ) = None
        self._counter: GenerateCounter | None = None
        try:
            self._counter = GenerateCounter()
        except Exception:
            self._counter = None

        if postproc_workers is None:
            postproc_workers = int(getattr(args, "num_postprocess_workers", 0) or 0)
        self.postproc_pool: PostprocPool | None = None
        if postproc_workers > 0:
            pp_tok_dir = getattr(args, "postprocess_tokenizer_dir", None) or self._tokenizer_dir
            try:
                self.postproc_pool = create_postproc_pool(
                    int(postproc_workers),
                    args=args,
                    tokenizer_dir=pp_tok_dir,
                )
            except Exception as exc:
                logger.warning(
                    f"Could not create engine gRPC postproc pool ({exc}); "
                    "disabling subprocess postproc pool and using inline detokenization"
                )
                self.postproc_pool = None

    @classmethod
    def from_llm_args(
        cls, llm_args: Mapping[str, object], endpoint: str, **kwargs: object
    ) -> ServeEngineLLM:
        """Construct ServeEngineLLM from trtllm-serve llm_args without loading model weights."""
        from tensorrt_llm.inputs.registry import create_input_processor
        from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
        from tensorrt_llm.llmapi.llm_utils import ModelLoader
        from tensorrt_llm.tokenizer import tokenizer_factory

        llm_args = dict(llm_args)
        llm_args.pop("build_config", None)
        raw_model = llm_args.get("model", "")
        model_str = str(raw_model) if raw_model is not None else ""
        if not model_str:
            raise ValueError("ServeEngineLLM.from_llm_args requires a non-empty 'model' argument")

        mode_label = "--engine-endpoint"

        model_path = Path(model_str)
        tok_arg = llm_args.get("tokenizer")
        tok_arg_path = Path(tok_arg) if isinstance(tok_arg, (str, Path)) and str(tok_arg) else None
        # Allow local directories, an explicit tokenizer path/ID, or an HF Hub repo ID
        # (resolved from HF cache/hub without downloading full model weights).
        resolved_model_dir: str = model_str
        if not model_path.is_dir():
            # Try resolving cached HF snapshot if available so local fingerprint/config files work.
            try:
                from tensorrt_llm.llmapi.utils import download_hf_partial

                cached_dir = download_hf_partial(
                    model_str,
                    allow_patterns=[
                        "config.json",
                        "generation_config.json",
                        "tokenizer*",
                        "special_tokens_map.json",
                        "vocab*",
                        "merges.txt",
                        "chat_template*",
                        "preprocessor_config.json",
                        "processor_config.json",
                        "tekken.json",
                    ],
                    revision=str(llm_args["revision"]) if llm_args.get("revision") else None,
                )
                if cached_dir.is_dir():
                    resolved_model_dir = str(cached_dir)
            except Exception:
                # Fall through and let tokenizer/config loaders resolve model_str directly.
                resolved_model_dir = model_str

        args = TorchLlmArgs(**llm_args)
        if args.skip_tokenizer_init:
            raise ValueError(f"{mode_label} requires tokenizer; do not set skip_tokenizer_init")
        tokenizer = args.tokenizer
        tokenizer_source = str(tok_arg_path) if tok_arg_path is not None else resolved_model_dir
        if tokenizer is None:
            tokenizer = ModelLoader.load_hf_tokenizer(
                tokenizer_source,
                trust_remote_code=args.trust_remote_code,
                use_fast=args.tokenizer_mode != "slow",
            )
        if tokenizer is None:
            if not Path(resolved_model_dir).is_dir() and not (
                tok_arg_path is not None and tok_arg_path.is_dir()
            ):
                raise ValueError(
                    f"{mode_label} could not load tokenizer/config for {raw_model!r} "
                    "(not a local directory and could not be resolved from Hugging Face Hub/cache)"
                )
            raise ValueError(f"Could not load tokenizer from {tokenizer_source}")
        input_processor = create_input_processor(
            resolved_model_dir,
            tokenizer,
            getattr(args, "checkpoint_format", None),
            trust_remote_code=args.trust_remote_code,
            enable_tokenization_cache=args.enable_tokenization_cache,
        )
        if getattr(input_processor, "tokenizer", None) is not None:
            tokenizer = tokenizer_factory(input_processor.tokenizer)
        tok_dir = (
            str(tok_arg_path)
            if tok_arg_path is not None and tok_arg_path.is_dir()
            else (
                resolved_model_dir
                if Path(resolved_model_dir).is_dir()
                else str(tok_arg_path)
                if tok_arg_path is not None
                else resolved_model_dir
            )
        )
        return cls(
            endpoint=endpoint,
            args=args,
            tokenizer=tokenizer,
            input_processor=input_processor,
            hf_model_dir=resolved_model_dir if Path(resolved_model_dir).is_dir() else "",
            tokenizer_dir=tok_dir,
            **kwargs,
        )

    @property
    def capabilities(self) -> CapabilityCache:
        return self._capabilities

    @property
    def session(self) -> SessionClient:
        if self._session is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        return self._session

    @property
    def control(self) -> ControlClient:
        if self._control is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        return self._control

    @property
    def blobs(self) -> BlobClient:
        if self._blob_client is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        return self._blob_client

    # --- Lifecycle ------------------------------------------------------------

    async def start(
        self,
        *,
        wait_ready: bool = True,
        start_health_watcher: bool = True,
        subscribe_kv_events: bool = False,
    ) -> None:
        """Connect gRPC channel, wait for engine readiness, open SessionService.Stream, verify CAP-02."""
        self._loop = asyncio.get_running_loop()
        self._closing = False

        default_opts: list[tuple[str, object]] = [
            ("grpc.max_send_message_length", 64 << 20),
            ("grpc.max_receive_message_length", 64 << 20),
            ("grpc.keepalive_time_ms", 30_000),
            ("grpc.keepalive_timeout_ms", 10_000),
            ("grpc.keepalive_permit_without_calls", 1),
            ("grpc.http2.max_pings_without_data", 0),
            ("grpc.http2.bdp_probe", 1),
            ("grpc.http2.lookahead_bytes", 4 * 1024 * 1024),
        ]
        options = default_opts + self._grpc_options
        self._channel = grpc.aio.insecure_channel(self.endpoint, options=options)
        self._blob_client = BlobClient(self._channel, timeout=max(30.0, self._control_timeout))
        self._control = ControlClient(
            self._channel,
            timeout=self._control_timeout,
            blob_client=self._blob_client,
        )

        if wait_ready:
            await self._wait_until_ready()

        try:
            self._server_info_cache = await self._control.get_info(timeout=self._control_timeout)
            self._capabilities.update(self._server_info_cache.capabilities)
        except grpc.aio.AioRpcError as exc:
            logger.debug(
                f"GetInfo before SessionOpen failed ({exc.code().name}); relying on SessionAccepted"
            )

        self._session = SessionClient(
            self._channel,
            endpoint=self.endpoint,
            capabilities=self._capabilities,
            blob_client=self._blob_client,
            tensor_delivery=self._tensor_delivery,
            want_iteration_stats=self._want_iteration_stats,
            on_notice=self._on_session_notice,
            on_disconnect=self._on_session_disconnect,
        )
        try:
            await self._session.open(
                timeout=min(self._ready_timeout, max(self._control_timeout, 10.0))
            )

            if self._check_fingerprint and self.tokenizer is not None:
                self._capabilities.check_tokenizer_fingerprint(
                    self.tokenizer,
                    self._hf_model_dir or None,
                    tokenizer_dir=self._tokenizer_dir or None,
                    strict=True,
                )
        except BaseException:
            try:
                await self._session.close(cancel_inflight=True)
            except Exception:
                pass
            self._session = None
            if self._channel is not None:
                try:
                    await self._channel.close()
                except Exception:
                    pass
                self._channel = None
            raise

        if (
            self._capabilities.capabilities.HasField("disagg")
            and bool(self._capabilities.capabilities.disagg.transfer_backend)
            and not self._capabilities.capabilities.disagg.rendezvous
        ):
            try:
                info_resp = await self._control.get_info(timeout=self._control_timeout)
                if (
                    info_resp.capabilities.HasField("disagg")
                    and info_resp.capabilities.disagg.rendezvous
                ):
                    self._capabilities.update(info_resp.capabilities)
            except Exception:
                pass

        self._build_request_mapper()
        await self._refresh_lora_cache()

        self._healthy = True
        self._kv_events_subscribe_enabled = bool(subscribe_kv_events)
        if self._counter is not None:
            try:
                self._counter.start()
            except Exception as exc:
                logger.warning(f"Could not start ServeEngineLLM generate_sent counter: {exc}")
        if start_health_watcher:
            self._health_task = asyncio.create_task(self._watch_health(), name="se-health-watcher")
        if subscribe_kv_events:
            self._kv_events_task = asyncio.create_task(
                self._kv_event_subscriber_loop(), name="se-kv-events"
            )

    def _build_request_mapper(self) -> None:
        """Build or refresh ``RequestMapper`` from current capabilities, deliveries, and limits."""
        assert self._blob_client is not None
        reasoning_parser = (
            getattr(self.args, "reasoning_parser", None) if self.args is not None else None
        )
        return_perf_metrics_default = bool(
            getattr(self.args, "return_perf_metrics", False) if self.args is not None else False
        )
        extra_eos = (
            list(self._capabilities.capabilities.model.eos_token_ids)
            if self._capabilities.capabilities.HasField("model")
            else []
        )
        negotiated_deliv = set(self._blob_client._allowed_deliveries)
        mapper = RequestMapper(
            self._capabilities,
            tokenizer=self.tokenizer,
            blob_client=self._blob_client,
            extra_eos_token_ids=extra_eos,
            reasoning_parser=reasoning_parser,
            server_role=self._server_role,
            prefer_shm=(pb.common_pb2.TENSOR_DELIVERY_SHM in negotiated_deliv),
            allow_cuda_ipc=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in negotiated_deliv),
            return_perf_metrics_default=return_perf_metrics_default,
        )
        set_limits = getattr(mapper, "set_session_limits", None)
        if callable(set_limits):
            sess_limits = self._session.limits if self._session is not None else None
            set_limits(sess_limits, allowed_deliveries=negotiated_deliv)
        self._mapper = mapper

    async def _refresh_lora_cache(self) -> None:
        if self._control is None:
            return
        if (
            self._capabilities.capabilities.HasField("lora")
            and self._capabilities.capabilities.lora.supported
            and self._capabilities.capabilities.lora.preload
        ):
            try:
                loras = await self._control.lora_list(timeout=self._control_timeout)
                self._capabilities.sync_loras(loras)
            except grpc.aio.AioRpcError:
                pass
        else:
            self._capabilities.sync_loras(())

    async def _on_session_reconnected(self) -> None:
        """Re-verify fingerprint and refresh mapper, info, LoRAs, and cursors after reconnect."""
        if self._control is not None:
            try:
                info_resp = await self._control.get_info(timeout=self._control_timeout)
                self._server_info_cache = info_resp
                self._capabilities.update(info_resp.capabilities)
            except grpc.aio.AioRpcError:
                pass
        if self._check_fingerprint and self.tokenizer is not None:
            self._capabilities.check_tokenizer_fingerprint(
                self.tokenizer,
                self._hf_model_dir or None,
                tokenizer_dir=self._tokenizer_dir or None,
                strict=True,
            )
        self._build_request_mapper()
        await self._refresh_lora_cache()
        self._last_iter_seen = None
        self._last_load_stat_key = None
        self._kv_events_last_id = None
        if self._kv_events_task is not None and not self._kv_events_task.done():
            self._kv_events_task.cancel()
            try:
                await self._kv_events_task
            except (asyncio.CancelledError, Exception):
                pass
        if not self._closing and self._kv_events_subscribe_enabled:
            self._kv_events_task = asyncio.create_task(
                self._kv_event_subscriber_loop(), name="se-kv-events"
            )
        else:
            self._kv_events_task = None

    async def _wait_until_ready(self) -> None:
        assert self._control is not None
        deadline = time.monotonic() + self._ready_timeout
        last_err: str = "engine not ready"
        while True:
            try:
                resp = await self._control.health(timeout=min(self._control_timeout, 2.0))
                if resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                ):
                    return
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    raise EngineStartupError(
                        f"Engine at {self.endpoint} reported HEALTH_STATE_DEAD during startup"
                    )
                last_err = f"HealthState={resp.state}"
            except grpc.aio.AioRpcError as exc:
                last_err = f"{exc.code().name}: {exc.details()}"
            if time.monotonic() >= deadline:
                raise EngineStartupError(
                    f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                    f"{self.endpoint}: {last_err}"
                )
            await asyncio.sleep(0.1)

    def _on_session_notice(self, notice: ProtoMessage) -> None:
        if notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            self._mark_engine_lost(
                notice.message or "Engine reported SESSION_NOTICE_KIND_ENGINE_DEAD"
            )
        elif notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            self._healthy = False

    def _on_session_disconnect(self, exc: BaseException | None) -> None:
        del exc
        if not self._closing:
            self._healthy = False

    def _mark_engine_lost(self, reason: str) -> None:
        logger.error(
            f"ServeEngineLLM lost engine {self.endpoint}: {reason}; stopping this frontend"
        )
        self._healthy = False
        safe_reason = redact_addresses(reason, self.endpoint)
        self._executor._set_fatal_error(RuntimeError(safe_reason))
        if self._on_engine_lost is not None:
            self._on_engine_lost(self)

    async def _watch_health(self) -> None:
        lost_since: float | None = None
        while not self._closing:
            await asyncio.sleep(self._health_poll_interval)
            if self._closing:
                return
            ok = False
            rpc_ok = False
            reason = "unknown"
            try:
                assert self._control is not None
                resp = await self._control.health(timeout=self._control_timeout)
                rpc_ok = True
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    self._mark_engine_lost("Engine reported HEALTH_STATE_DEAD")
                    return
                ok = resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                )
                reason = f"HealthState={resp.state}"
            except Exception as exc:
                reason = str(exc)

            if ok and self._session is not None and not self._session.connected:
                try:
                    await self._session.reconnect(timeout=self._control_timeout, max_attempts=1)
                    await self._on_session_reconnected()
                except EngineStartupError as exc:
                    try:
                        await self._session.close(cancel_inflight=True)
                    except Exception:
                        pass
                    self._mark_engine_lost(f"post-reconnect verification failed: {exc}")
                    return
                except Exception as exc:
                    ok = False
                    reason = f"session reconnect failed: {exc}"

            self._healthy = ok
            if ok:
                lost_since = None
                continue

            if (
                rpc_ok
                and self._session is not None
                and self._session.connected
                and self._session.draining
            ):
                lost_since = None
                continue

            now = time.monotonic()
            if lost_since is None:
                lost_since = now
            elif now - lost_since >= self._engine_lost_timeout:
                self._mark_engine_lost(f"Engine unhealthy for {now - lost_since:.1f}s ({reason})")
                return

    async def _kv_event_subscriber_loop(self) -> None:
        assert self._control is not None
        caps = self._capabilities.capabilities
        if not (
            caps.HasField("kv")
            and caps.kv.HasField("events")
            and caps.kv.events.mode
            in (pb.capabilities_pb2.KV_EVENTS_MODE_PUSH, pb.capabilities_pb2.KV_EVENTS_MODE_BOTH)
        ):
            return
        hash_algo = caps.kv.hash_algo or None
        self._kv_events_last_id = None
        while not self._closing:
            try:
                async for batch in self._control.subscribe_kv_events(
                    from_event_id=self._kv_events_last_id
                ):
                    entries = kv_event_batch_proto_to_native(batch, default_hash_algo=hash_algo)
                    if entries:
                        self._kv_events_last_id = int(entries[-1]["event_id"])  # type: ignore[arg-type]
                        self._kv_events_buffer.extend(entries)
            except asyncio.CancelledError:
                raise
            except Exception:
                if self._closing:
                    return
                await asyncio.sleep(0.5)

    def _check_health(self) -> bool:
        return (
            self._session is not None
            and self._session.connected
            and self._healthy
            and not self._closing
            and self._executor._fatal_error is None
        )

    def check_health(self) -> bool:
        return self._check_health()

    async def ahealth(self, *, probe: bool = False) -> bool:
        """Async health check querying ControlService.Health."""
        if self._closing or self._control is None:
            return False
        try:
            resp = await self._control.health(probe=probe, timeout=self._control_timeout)
            return resp.state in (
                pb.control_pb2.HEALTH_STATE_SERVING,
                pb.control_pb2.HEALTH_STATE_DEGRADED,
            )
        except Exception:
            return False

    def health(self) -> bool:
        return self._check_health()

    def shutdown(self) -> None:
        self._closing = True
        self._executor.doing_shutdown = True

    async def aclose(self) -> None:
        """Close health watcher, KV event subscriber, session stream, gRPC channel, postproc pool."""
        self.shutdown()
        for task_attr in ("_health_task", "_kv_events_task"):
            task = getattr(self, task_attr)
            setattr(self, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if self._session is not None:
            await self._session.close(cancel_inflight=True)
            self._session = None
        bg_tasks = list(self._bg_tasks)
        self._bg_tasks.clear()
        for task in bg_tasks:
            if not task.done():
                task.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        if self._channel is not None:
            await self._channel.close()
            self._channel = None
        if self.postproc_pool is not None:
            await self.postproc_pool.aclose()
        if self._counter is not None:
            try:
                self._counter.close()
            except Exception:
                pass

    # --- Disagg & Server info properties --------------------------------------

    @property
    def disaggregated_params(self) -> dict[str, object] | None:
        return self.get_disaggregated_params()

    def get_disaggregated_params(self) -> dict[str, object] | None:
        """Return /server_info disaggregated_params from CAP-15 rendezvous endpoints."""
        caps = self._capabilities.capabilities
        if not caps.HasField("disagg"):
            return None
        dc = caps.disagg
        endpoints = [t.endpoint for t in dc.rendezvous if t.endpoint]
        if not endpoints:
            return None
        dp_rank = (
            int(dc.rendezvous[0].attention_dp_rank)
            if dc.rendezvous[0].HasField("attention_dp_rank")
            else None
        )
        return {"ctx_dp_rank": dp_rank, "ctx_info_endpoint": endpoints}

    def engine_server_info(self) -> dict[str, object]:
        """Return engine-sourced /server_info fields (max_batch_size, tokens_per_block, hash_algo)."""
        caps = self._capabilities.capabilities
        fields: dict[str, object] = {}
        if caps.HasField("model") and caps.model.max_batch_size:
            fields["max_batch_size"] = int(caps.model.max_batch_size)
        if caps.HasField("kv"):
            if caps.kv.tokens_per_block:
                fields["tokens_per_block"] = int(caps.kv.tokens_per_block)
            if caps.kv.hash_algo:
                fields["kv_cache_hash_algo"] = caps.kv.hash_algo
        return fields

    def _dump_request_if_configured(
        self, req: ProtoMessage, disaggregated_params: object = None
    ) -> None:
        """Write a diagnostic JSON request dump when TLLM_ENGINE_GRPC_REQUEST_DUMP_DIR is set."""
        directory = os.environ.get("TLLM_ENGINE_GRPC_REQUEST_DUMP_DIR")
        if not directory:
            return
        try:
            from google.protobuf import json_format

            record = json_format.MessageToDict(req, preserving_proto_field_name=True)
            extra_compat: dict[str, object] = dict(record.get("extra") or {})
            phase = int(req.phase)
            if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                extra_compat["request_type"] = "context_only"
            elif phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                extra_compat["request_type"] = "generation_only"
            disagg_id = None
            if req.HasField("disagg") and req.disagg.HasField("request_id"):
                disagg_id = int(req.disagg.request_id)
            elif disaggregated_params is not None:
                disagg_id = getattr(disaggregated_params, "disagg_request_id", None)
            if disagg_id is not None:
                extra_compat["disagg_request_id"] = str(int(disagg_id))
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY and req.HasField("queue_age_us"):
                extra_compat["orig_elapsed_s"] = req.queue_age_us / 1_000_000.0
            if req.HasField("sched"):
                if req.sched.conversation_id:
                    extra_compat["conversation_id"] = req.sched.conversation_id
                sched_compat: dict[str, object] = {}
                if req.sched.agent_hierarchy:
                    sched_compat["agent_hierarchy"] = [
                        [str(n.agent_type), int(n.node_id)] for n in req.sched.agent_hierarchy
                    ]
                if sched_compat:
                    extra_compat["trtllm.scheduling"] = sched_compat
            if extra_compat:
                record["extra"] = extra_compat
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                kv_compat = dict(record.get("kv") or {})
                attrs: dict[str, object] = {}
                if disagg_id is not None:
                    attrs["disagg_request_id"] = int(disagg_id)
                if req.HasField("disagg") and req.disagg.HasField("handoff"):
                    ho = pb.disagg_pb2.KvHandoff()
                    try:
                        ho.ParseFromString(req.disagg.handoff.handoff_bytes)
                        if ho.disagg_request_id and "disagg_request_id" not in attrs:
                            attrs["disagg_request_id"] = int(ho.disagg_request_id)
                        if ho.HasField("ctx_engine_request_id"):
                            attrs["ctx_request_id"] = int(ho.ctx_engine_request_id)
                    except Exception:
                        pass
                kv_compat.setdefault("session", {"attributes_struct": attrs})
                record["kv"] = kv_compat

            toks = list(req.prompt_tokens)
            tok_bytes = json.dumps(toks, separators=(",", ":")).encode("utf-8")
            record["token_ids"] = {
                "count": len(toks),
                "bytes": len(tok_bytes),
                "sha256": hashlib.sha256(tok_bytes).hexdigest(),
            }
            name = str(req.request_id or f"handle-{req.handle}")
            if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name.startswith("."):
                name = hashlib.sha256(name.encode("utf-8")).hexdigest()
            path = Path(directory) / f"{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f".{path.name}.partial")
            partial.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(partial, path)
        except Exception as exc:
            logger.warning(f"Could not write engine gRPC request dump: {exc}")

    def _counts_disaggregated(self) -> bool:
        """Whether disaggregated serving counters are active."""
        caps = self._capabilities.capabilities
        if not caps.HasField("disagg"):
            return False
        return bool(caps.disagg.transfer_backend) or any(
            p in (pb.common_pb2.PHASE_CONTEXT_ONLY, pb.common_pb2.PHASE_GENERATION_ONLY)
            for p in caps.disagg.phases
        )

    def _count(self, key: str, count: int = 1) -> None:
        if self._counter is None or not self._counts_disaggregated():
            return
        try:
            self._counter.add(key, count)
        except Exception:
            pass

    def _record_generate_sent(self, phase: int) -> None:
        http_req = _HTTP_REQUEST.get()
        if http_req is not None:
            http_req.sent = True
        if self._counter is None:
            return
        bucket: str | None = None
        if self._counts_disaggregated():
            bucket = "aggregated"
            if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                bucket = "context_only"
            elif phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                bucket = "generation_only"
        try:
            self._counter.increment(1, bucket=bucket)
        except Exception:
            pass

    def _record_prefill_ready_received(self) -> None:
        self._count("prefill_ready_received", 1)

    def engine_block(self) -> dict[str, object]:
        caps = self._capabilities.capabilities
        host_build = ""
        if self._server_info_cache is not None and self._server_info_cache.HasField("server"):
            host_build = str(self._server_info_cache.server.host_build)
        transport = "unix" if self.endpoint.startswith(("unix:", "unix-abstract:")) else "tcp"
        session_id = int(self._session.session_id) if self._session else 0
        block: dict[str, object] = {
            "kind": "trtllm.engine.v1",
            "transport": transport,
            "connected": bool(self._session is not None and self._session.connected),
            "engine_name": caps.model.engine_name if caps.HasField("model") else "",
            "engine_build": caps.model.engine_build if caps.HasField("model") else "",
            "host_build": host_build,
            "instance_id": caps.disagg.instance_id if caps.HasField("disagg") else "",
        }
        debug_val = os.getenv("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "").strip().lower()
        if debug_val in ("1", "true", "yes", "on"):
            block["endpoint"] = self.endpoint
            block["session_id"] = session_id
        if self._counter is not None:
            block["generate_sent"] = self._counter.value
        return block

    # --- Tokenization / Preprocessing -----------------------------------------

    def media_references(
        self,
        messages: Iterable[object],
        media_io_kwargs: Mapping[str, object] | None = None,
        mm_processor_kwargs: Mapping[str, object] | None = None,
    ) -> dict[str, list[str]] | None:
        """Return chat media URL/data-URI references for engine-side fetch/decode (CAP-12 MEDIA)."""
        caps = self._capabilities.capabilities
        if not (
            caps.HasField("mm")
            and pb.request_pb2.MULTIMODAL_MODE_MEDIA in caps.mm.modes
            and caps.mm.modalities
        ):
            return None
        messages_list = messages if isinstance(messages, (list, tuple)) else list(messages)
        supports_preprocessed = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED in caps.mm.modes
        supports_precomputed = supports_preprocessed and bool(caps.mm.precomputed_embeddings)
        if supports_precomputed:
            for msg in messages_list:
                content = (
                    msg.get("content")
                    if isinstance(msg, Mapping)
                    else getattr(msg, "content", None)
                )
                if content is None or isinstance(content, str):
                    continue
                if not isinstance(content, (list, tuple)):
                    content = list(content)
                    if isinstance(msg, dict):
                        msg["content"] = content
                for part in content:
                    part_type = (
                        part.get("type")
                        if isinstance(part, Mapping)
                        else getattr(part, "type", None)
                    )
                    if part_type == "image_embeds":
                        return None
        if media_io_kwargs and supports_preprocessed and isinstance(media_io_kwargs, Mapping):
            registered_io = self._capabilities.extension_keys("mm.io")
            flat_keys: list[str] = []
            for k, v in media_io_kwargs.items():
                if isinstance(v, Mapping):
                    for sub_k in v:
                        flat_keys.append(f"{k}.{sub_k}")
                else:
                    flat_keys.append(str(k))
            if any(fk not in registered_io for fk in flat_keys):
                return None
        if (
            mm_processor_kwargs
            and supports_preprocessed
            and isinstance(mm_processor_kwargs, Mapping)
        ):
            registered_proc = self._capabilities.extension_keys("mm.processor")
            if any(str(k) not in registered_proc for k in mm_processor_kwargs):
                return None
        refs = chat_media_references(messages_list)
        if refs and supports_preprocessed:
            allowed_mods = set(caps.mm.modalities)
            allowed_srcs = set(caps.mm.media_sources)
            data_or_blob = pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA in allowed_srcs or (
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB in allowed_srcs
                and self._blob_client is not None
            )
            url_allowed = pb.capabilities_pb2.MEDIA_SOURCE_KIND_URL in allowed_srcs
            for mod_name, urls in refs.items():
                if not urls:
                    continue
                mod_proto = _MEDIA_MODALITY_NAME_TO_PROTO.get(mod_name.lower())
                if mod_proto is None or mod_proto not in allowed_mods:
                    return None
                for raw_url in urls:
                    try:
                        scheme = urlparse(raw_url).scheme.lower()
                    except ValueError:
                        continue
                    if scheme in ("http", "https"):
                        if not url_allowed:
                            return None
                    elif scheme in ("data", "", "file"):
                        if not data_or_blob:
                            return None
        return refs

    def _get_input_processor_with_hash(
        self,
    ) -> Callable[[object, object], tuple[Sequence[int], object]]:
        ip = self.input_processor
        if ip is None:
            raise ValueError("input_processor is not configured")
        if self._hashed_input_processor_src is ip and self._hashed_input_processor is not None:
            return self._hashed_input_processor
        if hasattr(ip, "multimodal_hashing_supported"):
            try:
                from tensorrt_llm.inputs.registry import create_input_processor_with_hash

                mm_cfg = (
                    getattr(self.args, "multimodal_config", None) if self.args is not None else None
                )
                encoder_cache_enabled = bool(
                    mm_cfg is not None and (getattr(mm_cfg, "encoder_cache_max_bytes", 0) or 0) > 0
                )
                wrapped = cast(
                    Callable[[object, object], tuple[Sequence[int], object]],
                    create_input_processor_with_hash(
                        cast("BaseMultimodalInputProcessor", ip),
                        encoder_cache_enabled=encoder_cache_enabled,
                    ),
                )
                self._hashed_input_processor_src = ip
                self._hashed_input_processor = wrapped
                return wrapped
            except (ImportError, ModuleNotFoundError):
                pass
        return cast(Callable[[object, object], tuple[Sequence[int], object]], ip)

    def _extract_prompt_tokens(
        self, inputs: object, sampling_params: object
    ) -> tuple[list[int], list[int] | None, dict[str, object] | None]:
        """Extract ``(prompt_token_ids, encoder_input_tokens, multimodal_input_dict)``."""
        has_raw_media = False
        has_mm_embeddings = False
        has_decoded_mm_data = False
        if isinstance(inputs, Mapping):
            mm_input: dict[str, object] | None = None
            if inputs.get("multimodal_input") is not None:
                mm_input = dict(inputs["multimodal_input"])
            elif any(
                inputs.get(k) is not None
                for k in ("multi_modal_data", "multi_modal_embeddings", "mm_processor_kwargs")
            ):
                mm_input = {
                    k: inputs[k]
                    for k in (
                        "multi_modal_data",
                        "multi_modal_embeddings",
                        "multi_modal_uuids",
                        "mm_item_order",
                        "mm_processor_kwargs",
                        "media_io_kwargs",
                    )
                    if inputs.get(k) is not None
                }
            if mm_input is not None:
                if mm_input.get("media"):
                    has_raw_media = True
                else:
                    mm_data_raw = mm_input.get("multi_modal_data")
                    if isinstance(mm_data_raw, Mapping):
                        for _items in mm_data_raw.values():
                            if isinstance(_items, Sequence) and not isinstance(
                                _items, (str, bytes)
                            ):
                                if any(
                                    isinstance(x, (str, bytes, bytearray, memoryview))
                                    for x in _items
                                ):
                                    has_raw_media = True
                                    break
            has_mm_embeddings = bool(inputs.get("multi_modal_embeddings"))
            has_decoded_mm_data = bool(inputs.get("multi_modal_data")) and not has_raw_media
            enc_ids = inputs.get("encoder_prompt_token_ids") or inputs.get("encoder_input_tokens")
            needs_mm_processing = (
                has_decoded_mm_data or has_mm_embeddings
            ) and self.input_processor is not None
            if inputs.get("prompt_token_ids") is not None and not needs_mm_processing:
                return (
                    [int(t) for t in inputs["prompt_token_ids"]],
                    [int(t) for t in enc_ids] if enc_ids is not None else None,
                    mm_input,
                )
            text = inputs.get("prompt", "")
        elif isinstance(inputs, str):
            text = inputs
            mm_input = None
            enc_ids = None
        elif isinstance(inputs, Sequence) and inputs and isinstance(inputs[0], int):
            return [int(t) for t in inputs], None, None
        else:
            raise ValueError(f"Unsupported inputs type: {type(inputs).__name__}")

        if not has_raw_media and self.input_processor is not None:
            proc_inputs: object = {"prompt": text} if isinstance(inputs, str) else inputs
            if has_mm_embeddings:
                attach_fn = getattr(self.input_processor, "attach_multimodal_embeddings", None)
                if callable(attach_fn):
                    mm_embed_info = cast(Mapping[str, object], inputs)["multi_modal_embeddings"]
                    prompt_ids, extra = attach_fn(proc_inputs, mm_embed_info, sampling_params)
                    if (
                        callable(getattr(self.input_processor, "get_vocab_size", None))
                        and callable(getattr(self.input_processor, "get_mm_token_ids", None))
                        and callable(
                            getattr(self.input_processor, "get_mm_special_token_ids", None)
                        )
                    ):
                        try:
                            from tensorrt_llm.inputs.registry import maybe_compute_mm_embed_cumsum

                            maybe_compute_mm_embed_cumsum(
                                prompt_ids,
                                extra,
                                cast("BaseMultimodalInputProcessor", self.input_processor),
                            )
                        except (ImportError, ModuleNotFoundError):
                            pass
                else:
                    prompt_ids, extra = self.input_processor(proc_inputs, sampling_params)
            elif has_decoded_mm_data:
                proc_with_hash = self._get_input_processor_with_hash()
                prompt_ids, extra = proc_with_hash(proc_inputs, sampling_params)
            else:
                prompt_ids, extra = self.input_processor(proc_inputs, sampling_params)
            if isinstance(extra, Mapping) and extra:
                extra_enc = extra.get("encoder_prompt_token_ids") or extra.get(
                    "encoder_input_tokens"
                )
                if isinstance(extra_enc, Iterable) and not isinstance(extra_enc, (str, bytes)):
                    enc_ids = [int(t) for t in extra_enc]
                mm_input = dict(mm_input) if mm_input is not None else {}
                consumed_mm_data = False
                for k, v in extra.items():
                    if v is None or k in ("encoder_prompt_token_ids", "encoder_input_tokens"):
                        continue
                    if k == "multimodal_input":
                        consumed_mm_data = True
                        if isinstance(v, Mapping):
                            mm_input.update(v)
                        else:
                            # Pass the MultimodalInput dataclass through directly; RequestMapper
                            # unpacks hashes (signed/unsigned int32), positions, lengths, uuids,
                            # and run spans with length validation.
                            mm_input["multimodal_input"] = v
                    elif k == "multimodal_data":
                        consumed_mm_data = True
                        # Pass multimodal_data through directly so RequestMapper's
                        # _flatten_multimodal_data owns dotted-path flattening,
                        # tensor-dict preservation, metadata, and embeddings.
                        mm_input["multimodal_data"] = v
                    else:
                        mm_input.setdefault(k, v)
                if consumed_mm_data:
                    # Raw PIL/media/embedding payloads have been consumed by input_processor; drop
                    # raw keys so RequestMapper uses processed PREPROCESSED payloads cleanly.
                    mm_input.pop("multi_modal_data", None)
                    mm_input.pop("multi_modal_embeddings", None)
                    mm_input.setdefault("mode", "preprocessed")
                if not mm_input:
                    mm_input = None
            return (
                [int(t) for t in prompt_ids],
                [int(t) for t in enc_ids] if enc_ids is not None else None,
                mm_input,
            )

        if self.tokenizer is not None:
            hf_tok = getattr(self.tokenizer, "tokenizer", None) or self.tokenizer
            add_special = bool(getattr(sampling_params, "add_special_tokens", True))
            try:
                ids = hf_tok.encode(text, add_special_tokens=add_special)
            except TypeError:
                ids = hf_tok.encode(text)
            return (
                [int(t) for t in ids],
                [int(t) for t in enc_ids] if enc_ids is not None else None,
                mm_input,
            )

        raise ValueError("Cannot tokenize text prompt without input_processor or tokenizer")

    def preprocess(
        self,
        inputs: object,
        sampling_params: object | None = None,
        disaggregated_params: object | None = None,
    ) -> dict[str, object]:
        del disaggregated_params
        prompt_ids, enc_ids, mm_input = self._extract_prompt_tokens(inputs, sampling_params)
        out: dict[str, object] = {"prompt_token_ids": prompt_ids}
        if enc_ids is not None:
            out["encoder_input_tokens"] = enc_ids
        if mm_input is not None:
            out["multimodal_input"] = mm_input
        return out

    # --- Generation -----------------------------------------------------------

    def generate_async(
        self,
        inputs: object,
        sampling_params: object | None = None,
        *,
        streaming: bool = False,
        lora_request: object = None,
        disaggregated_params: object = None,
        cache_salt: str | None = None,
        kv_cache_retention_config: object = None,
        kv_hints: object = None,
        conversation_params: object = None,
        scheduling_params: object = None,
        priority: float | None = None,
        queue_age_us: int | None = None,
        arrival_time_ns: int | None = None,
        trace_headers: Mapping[str, str] | None = None,
        logit_bias: Mapping[object, object] | None = None,
        logits_processor_names: Sequence[str] | None = None,
        reasoning_parser: str | None = None,
        chat_template_kwargs: Mapping[str, object] | None = None,
        tokenizer: object = None,
        prompt_adapter_request: object = None,
        engine_handoff_attributes: str | None = None,
        return_expanded_prompt: bool = False,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        request_id: str | None = None,
        _postproc_params: object = None,
        **_ignored: object,
    ) -> ServeEngineRequestOutput:
        """Submit a request on the persistent SessionService.Stream."""
        if self._session is None or self._mapper is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        if self._closing or self._executor._fatal_error is not None:
            reason = (
                str(self._executor._fatal_error)
                if self._executor._fatal_error is not None
                else "ServeEngineLLM is shutting down"
            )
            raise EngineUnavailableError(f"Engine unavailable: {reason}")

        prompt_ids, enc_ids, mm_input = self._extract_prompt_tokens(inputs, sampling_params)
        truncated_prompt_ids = apply_prompt_truncation(prompt_ids, sampling_params)
        req_id = request_id or f"req-{uuid.uuid4().hex}"
        handle = self._session.allocate_handle()
        max_req_bytes = int(self._session.limits.max_request_bytes) if self._session.limits else 0

        mapped: MappedRequest | None = None
        try:
            mapped, pending_uploads = self._mapper.prepare_request(
                handle=handle,
                request_id=req_id,
                prompt_token_ids=truncated_prompt_ids,
                encoder_input_tokens=enc_ids,
                sampling_params=sampling_params,
                streaming=streaming,
                lora_request=lora_request,
                disaggregated_params=disaggregated_params,
                multimodal_input=mm_input,
                cache_salt=cache_salt,
                kv_cache_retention_config=kv_cache_retention_config,
                kv_hints=kv_hints,
                conversation_params=conversation_params,
                scheduling_params=scheduling_params,
                priority=priority,
                queue_age_us=queue_age_us,
                arrival_time_ns=arrival_time_ns,
                trace_headers=trace_headers,
                logit_bias=logit_bias,
                logits_processor_names=logits_processor_names,
                reasoning_parser=reasoning_parser,
                chat_template_kwargs=chat_template_kwargs,
                tokenizer=tokenizer,
                prompt_adapter_request=prompt_adapter_request,
                return_expanded_prompt=return_expanded_prompt,
                return_time_breakdown=return_time_breakdown,
                return_decoding_stats=return_decoding_stats,
                extra_handoff_attributes=engine_handoff_attributes,
                validate=True,
                max_request_bytes=max_req_bytes,
            )
            if mapped.thinking_budget_spec is not None and _has_disagg_multimodal_without_local_mm(
                mapped.request, disaggregated_params
            ):
                raise ValueError(
                    "thinking_token_budget is not supported on disaggregated generation_only "
                    "requests carrying multimodal handoff state without local multimodal inputs"
                )
        except BaseException:
            rel_alloc = getattr(self._session, "release_allocated_handle", None)
            if callable(rel_alloc):
                rel_alloc(handle)
            if self._blob_client is not None:
                self._blob_client.cleanup_handle_shm(handle)
            if mapped is not None and mapped.tensor_keepalives:
                for ka in mapped.tensor_keepalives:
                    wire_codec.close_cuda_ipc_keepalive(ka)
                mapped.tensor_keepalives.clear()
            raise

        def _will_monitor_thinking(m: MappedRequest | None) -> bool:
            if m is None or m.thinking_budget_spec is None:
                return False
            use_beam = _is_beam_search(sampling_params)
            n_val = int(getattr(sampling_params, "n", 1) or 1)
            best_of_raw = getattr(sampling_params, "best_of", None)
            best_of_val = int(best_of_raw) if best_of_raw is not None else n_val
            return (
                not use_beam
                and n_val <= 1
                and best_of_val <= 1
                and int(m.request.phase)
                in (pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.PHASE_GENERATION_ONLY)
            )

        if pending_uploads:

            async def _deferred_upload_and_submit() -> tuple[MappedRequest, RequestStream]:
                assert self._session is not None and self._mapper is not None
                deferred_mapped: MappedRequest | None = None
                pinned = False
                remote_pinned = False
                submitted = False
                try:
                    deferred_mapped = await self._mapper.complete_request_uploads(
                        mapped,
                        pending_uploads,
                        validate=True,
                        max_request_bytes=max_req_bytes,
                    )
                    self._dump_request_if_configured(deferred_mapped.request, disaggregated_params)
                    if _will_monitor_thinking(deferred_mapped):
                        defer_fn = getattr(self._session, "defer_handle_shm_cleanup", None)
                        if callable(defer_fn):
                            defer_fn(handle)
                            pinned = True
                        defer_remote_fn = getattr(self._session, "defer_remote_blob_release", None)
                        if callable(defer_remote_fn):
                            defer_remote_fn(handle)
                            remote_pinned = True
                    deferred_stream = self._session.submit(deferred_mapped.request, validate=False)
                    submitted = True
                except BaseException:
                    if not submitted:
                        rel_alloc = getattr(self._session, "release_allocated_handle", None)
                        if callable(rel_alloc):
                            rel_alloc(handle)
                    if pinned:
                        rel_fn = getattr(self._session, "release_handle_shm_cleanup", None)
                        if callable(rel_fn):
                            rel_fn(handle, cleanup=False)
                    if remote_pinned:
                        rel_remote_fn = getattr(
                            self._session, "release_deferred_remote_blobs", None
                        )
                        if callable(rel_remote_fn):
                            rel_remote_fn(handle)
                    if self._blob_client is not None:
                        self._blob_client.cleanup_handle_shm(handle)
                        blob_ids = (
                            deferred_mapped.uploaded_blob_ids
                            if deferred_mapped is not None
                            else mapped.uploaded_blob_ids
                        )
                        if blob_ids:
                            ids_to_release = list(blob_ids)
                            blob_ids.clear()
                            await RequestMapper._release_uploaded_blobs_safely(
                                self._blob_client, ids_to_release
                            )
                    for ka in mapped.tensor_keepalives:
                        wire_codec.close_cuda_ipc_keepalive(ka)
                    mapped.tensor_keepalives.clear()
                    raise
                self._record_generate_sent(int(deferred_mapped.request.phase))
                return deferred_mapped, deferred_stream

            return ServeEngineRequestOutput(
                facade=self,
                request_id=req_id,
                prompt_token_ids=list(mapped.request.prompt_tokens),
                sampling_params=sampling_params,
                mapped=None,
                stream=None,
                disaggregated_params=disaggregated_params,
                _postproc_params=_postproc_params,
                streaming=streaming,
                deferred_submit_coro=_deferred_upload_and_submit(),
                deferred_handle=handle,
                deferred_keepalives=mapped.tensor_keepalives,
            )

        self._dump_request_if_configured(mapped.request, disaggregated_params)
        pinned = False
        remote_pinned = False
        stream: RequestStream | None = None
        if _will_monitor_thinking(mapped) and self._session is not None:
            defer_fn = getattr(self._session, "defer_handle_shm_cleanup", None)
            if callable(defer_fn):
                defer_fn(handle)
                pinned = True
            defer_remote_fn = getattr(self._session, "defer_remote_blob_release", None)
            if callable(defer_remote_fn):
                defer_remote_fn(handle)
                remote_pinned = True
        try:
            stream = self._session.submit(mapped.request, validate=False)
            out = ServeEngineRequestOutput(
                facade=self,
                request_id=req_id,
                prompt_token_ids=list(mapped.request.prompt_tokens),
                sampling_params=sampling_params,
                mapped=mapped,
                stream=stream,
                disaggregated_params=disaggregated_params,
                _postproc_params=_postproc_params,
                streaming=streaming,
            )
        except BaseException:
            if stream is not None:
                stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            elif self._session is not None:
                rel_alloc = getattr(self._session, "release_allocated_handle", None)
                if callable(rel_alloc):
                    rel_alloc(handle)
            if pinned and self._session is not None:
                rel_fn = getattr(self._session, "release_handle_shm_cleanup", None)
                if callable(rel_fn):
                    rel_fn(handle, cleanup=False)
            if remote_pinned and self._session is not None:
                rel_remote_fn = getattr(self._session, "release_deferred_remote_blobs", None)
                if callable(rel_remote_fn):
                    rel_remote_fn(handle)
            if self._blob_client is not None:
                self._blob_client.cleanup_handle_shm(handle)
            for ka in mapped.tensor_keepalives:
                wire_codec.close_cuda_ipc_keepalive(ka)
            raise
        self._record_generate_sent(int(mapped.request.phase))
        return out

    async def agenerate(
        self,
        inputs: object,
        sampling_params: object | None = None,
        **kwargs: object,
    ) -> ServeEngineRequestOutput:
        """Async variant of generate_async supporting async BlobService.UploadBlob."""
        if self._session is None or self._mapper is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        if self._closing or self._executor._fatal_error is not None:
            reason = (
                str(self._executor._fatal_error)
                if self._executor._fatal_error is not None
                else "ServeEngineLLM is shutting down"
            )
            raise EngineUnavailableError(f"Engine unavailable: {reason}")
        prompt_ids, enc_ids, mm_input = self._extract_prompt_tokens(inputs, sampling_params)
        truncated_prompt_ids = apply_prompt_truncation(prompt_ids, sampling_params)
        req_id = kwargs.pop("request_id", None) or f"req-{uuid.uuid4().hex}"
        postproc_params = kwargs.pop("_postproc_params", None)
        engine_handoff_attributes = kwargs.pop("engine_handoff_attributes", None)
        if engine_handoff_attributes is not None and "extra_handoff_attributes" not in kwargs:
            kwargs["extra_handoff_attributes"] = engine_handoff_attributes
        handle = self._session.allocate_handle()
        max_req_bytes = int(self._session.limits.max_request_bytes) if self._session.limits else 0
        mapped: MappedRequest | None = None
        stream: RequestStream | None = None
        pinned = False
        remote_pinned = False
        try:
            mapped = await self._mapper.map_request(
                handle=handle,
                request_id=req_id,
                prompt_token_ids=truncated_prompt_ids,
                encoder_input_tokens=enc_ids,
                sampling_params=sampling_params,
                multimodal_input=mm_input,
                max_request_bytes=max_req_bytes,
                **kwargs,
            )
            if mapped.thinking_budget_spec is not None and _has_disagg_multimodal_without_local_mm(
                mapped.request, kwargs.get("disaggregated_params")
            ):
                raise ValueError(
                    "thinking_token_budget is not supported on disaggregated generation_only "
                    "requests carrying multimodal handoff state without local multimodal inputs"
                )
            self._dump_request_if_configured(mapped.request, kwargs.get("disaggregated_params"))
            use_beam = _is_beam_search(sampling_params)
            n_val = int(getattr(sampling_params, "n", 1) or 1)
            best_of_raw = getattr(sampling_params, "best_of", None)
            best_of_val = int(best_of_raw) if best_of_raw is not None else n_val
            if (
                mapped.thinking_budget_spec is not None
                and not use_beam
                and n_val <= 1
                and best_of_val <= 1
                and int(mapped.request.phase)
                in (pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.PHASE_GENERATION_ONLY)
            ):
                defer_fn = getattr(self._session, "defer_handle_shm_cleanup", None)
                if callable(defer_fn):
                    defer_fn(handle)
                    pinned = True
                defer_remote_fn = getattr(self._session, "defer_remote_blob_release", None)
                if callable(defer_remote_fn):
                    defer_remote_fn(handle)
                    remote_pinned = True
            stream = self._session.submit(mapped.request, validate=False)
            out = ServeEngineRequestOutput(
                facade=self,
                request_id=req_id,
                prompt_token_ids=list(mapped.request.prompt_tokens),
                sampling_params=sampling_params,
                mapped=mapped,
                stream=stream,
                disaggregated_params=kwargs.get("disaggregated_params"),
                _postproc_params=postproc_params,
                streaming=bool(kwargs.get("streaming", False)),
            )
        except BaseException:
            if stream is not None:
                stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            else:
                rel_alloc = getattr(self._session, "release_allocated_handle", None)
                if callable(rel_alloc):
                    rel_alloc(handle)
            if pinned:
                rel_fn = getattr(self._session, "release_handle_shm_cleanup", None)
                if callable(rel_fn):
                    rel_fn(handle, cleanup=False)
            if remote_pinned:
                rel_remote_fn = getattr(self._session, "release_deferred_remote_blobs", None)
                if callable(rel_remote_fn):
                    rel_remote_fn(handle)
            if self._blob_client is not None:
                self._blob_client.cleanup_handle_shm(handle)
                if mapped is not None and mapped.uploaded_blob_ids:
                    ids_to_release = list(mapped.uploaded_blob_ids)
                    mapped.uploaded_blob_ids.clear()
                    await RequestMapper._release_uploaded_blobs_safely(
                        self._blob_client, ids_to_release
                    )
            if mapped is not None:
                for ka in mapped.tensor_keepalives:
                    wire_codec.close_cuda_ipc_keepalive(ka)
            raise
        self._record_generate_sent(int(mapped.request.phase))
        return out

    # --- Stats, KV events, Transceiver state, Admin ---------------------------

    async def _fetch_stats(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        if self._session is not None:
            buffered = self._session.drain_iteration_stats()
            for st in buffered:
                self._last_iter_seen = max(self._last_iter_seen or 0, int(st.iter))
                out.append(iteration_stats_proto_to_native(st))
        if out:
            return out
        if self._control is None:
            return []
        caps = self._capabilities.capabilities
        if caps.HasField("metrics") and caps.metrics.iteration_stats:
            try:
                resp = await self._control.get_iteration_stats(
                    since_iter=self._last_iter_seen, timeout=self._control_timeout
                )
                for st in resp.stats:
                    self._last_iter_seen = max(self._last_iter_seen or 0, int(st.iter))
                    out.append(iteration_stats_proto_to_native(st))
                return out
            except grpc.aio.AioRpcError:
                return []
        try:
            load = await self._control.get_load(timeout=self._control_timeout)
            key = (
                int(load.running_requests),
                int(load.queued_requests),
                int(load.kv_blocks_used),
                int(load.kv_blocks_total),
            )
            idle = key[0] == 0 and key[1] == 0
            if idle and key == self._last_load_stat_key:
                return []
            self._last_load_stat_key = key
            return [load_info_proto_to_iteration_stat(load)]
        except grpc.aio.AioRpcError:
            return []

    async def get_stats_async(
        self, timeout: float | None = None
    ) -> AsyncIterator[dict[str, object]]:
        del timeout
        for entry in await self._fetch_stats():
            yield entry

    def _check_not_on_event_loop(self, method_name: str) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            raise RuntimeError(
                f"{method_name}() cannot be called synchronously on the ServeEngineLLM event loop; "
                "use await asyncio.to_thread(...) or the async method."
            )

    def get_stats(self, timeout: float = 2.0) -> list[dict[str, object]]:
        if self._loop is None or self._closing:
            return []
        self._check_not_on_event_loop("get_stats")
        fut = asyncio.run_coroutine_threadsafe(self._fetch_stats(), self._loop)
        try:
            return fut.result(max(timeout, 0.0) + self._control_timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            fut.cancel()
            return []

    async def get_kv_cache_events_async(
        self, timeout: float | None = None
    ) -> AsyncIterator[dict[str, object]]:
        del timeout
        if self._kv_events_buffer:
            items = list(self._kv_events_buffer)
            self._kv_events_buffer.clear()
            for ev in items:
                yield ev
            return
        if self._control is None:
            return
        caps = self._capabilities.capabilities
        if not (caps.HasField("kv") and caps.kv.HasField("events")):
            return
        mode = caps.kv.events.mode
        hash_algo = caps.kv.hash_algo or None
        push_active = self._kv_events_task is not None and not self._kv_events_task.done()
        if mode == pb.capabilities_pb2.KV_EVENTS_MODE_PULL or (
            mode == pb.capabilities_pb2.KV_EVENTS_MODE_BOTH and not push_active
        ):
            try:
                batch = await self._control.get_kv_events(timeout=self._control_timeout)
                for ev in kv_event_batch_proto_to_native(batch, default_hash_algo=hash_algo):
                    yield ev
            except grpc.aio.AioRpcError:
                return

    def get_kv_cache_capacity(self) -> dict[str, int]:
        """Synchronous wrapper for OpenAIServer._live_tokens_per_block."""
        if self._loop is None or self._control is None or self._closing:
            return {}
        self._check_not_on_event_loop("get_kv_cache_capacity")
        fut = asyncio.run_coroutine_threadsafe(
            self._control.get_kv_capacity(timeout=self._control_timeout), self._loop
        )
        try:
            resp = fut.result(self._control_timeout + 1.0)
            return {
                "maxBlocks": int(resp.max_blocks),
                "tokensPerBlock": int(resp.tokens_per_block),
                "maxTokens": int(resp.max_tokens),
                "hostBlocks": int(resp.host_blocks),
            }
        except concurrent.futures.TimeoutError:
            fut.cancel()
            return {}
        except Exception:
            return {}

    def get_data_transceiver_state(self) -> bytes:
        if self._loop is None or self._control is None or self._closing:
            raise EngineUnsupportedError("/v1/data_transceiver_state unavailable")
        self._check_not_on_event_loop("get_data_transceiver_state")
        fut = asyncio.run_coroutine_threadsafe(
            self._control.get_transceiver_state(timeout=self._control_timeout), self._loop
        )
        try:
            return fut.result(self._control_timeout + 1.0)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise TimeoutError("/v1/data_transceiver_state timed out") from exc
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise EngineUnsupportedError(
                    "/v1/data_transceiver_state is not supported by this engine"
                ) from exc
            raise

    async def aget_memory_report(self, *, timeout: float | None = None) -> list[dict[str, object]]:
        """Fetch per-rank GPU memory reports via ``ControlService.Admin(get_memory_report)``."""
        if self._control is None or self._closing:
            raise EngineUnsupportedError("/memory_report unavailable")
        eff_timeout = max(30.0, self._control_timeout) if timeout is None else float(timeout)
        try:
            raw_reports = await self._control.admin_get_memory_report(
                blob_client=self._blob_client,
                release_blob=True,
                timeout=eff_timeout,
            )
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise EngineUnsupportedError(
                    "/memory_report is not supported by this engine"
                ) from exc
            raise
        return _parse_memory_reports(raw_reports)

    def get_memory_report(self) -> list[dict[str, object]]:
        """Synchronous ``LLM.get_memory_report()`` wrapper for ``OpenAIServer.memory_report``."""
        if self._loop is None or self._control is None or self._closing:
            raise EngineUnsupportedError("/memory_report unavailable")
        self._check_not_on_event_loop("get_memory_report")
        rpc_timeout = max(30.0, self._control_timeout)
        fut = asyncio.run_coroutine_threadsafe(
            self.aget_memory_report(timeout=rpc_timeout), self._loop
        )
        try:
            return fut.result(rpc_timeout + 2.0)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise TimeoutError("/memory_report timed out") from exc

    async def astart_profile(
        self,
        *,
        output_dir: str | None = None,
        num_steps: int | None = None,
        start_step: int = 0,
        activities: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> None:
        """Start engine profiling via ``ControlService.Admin(start_profile)``."""
        if self._control is None or self._closing:
            raise EngineUnsupportedError("/start_profile unavailable")
        caps = self._capabilities.capabilities
        if caps.HasField("admin") and not caps.admin.profile:
            raise EngineUnsupportedError("/start_profile is not supported by this engine")
        eff_timeout = max(60.0, self._control_timeout) if timeout is None else float(timeout)
        try:
            await self._control.admin_start_profile(
                output_dir=output_dir,
                num_steps=num_steps,
                start_step=start_step,
                activities=tuple(activities) if activities is not None else (),
                timeout=eff_timeout,
            )
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise EngineUnsupportedError(
                    "/start_profile is not supported by this engine"
                ) from exc
            details = redact_addresses(exc.details() or "", self.endpoint)
            if exc.code() in (
                grpc.StatusCode.ALREADY_EXISTS,
                grpc.StatusCode.FAILED_PRECONDITION,
            ):
                raise RuntimeError(details or "Profiling is already in progress") from exc
            if exc.code() == grpc.StatusCode.INVALID_ARGUMENT:
                raise ValueError(details or "Invalid /start_profile request") from exc
            if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise TimeoutError(details or "/start_profile timed out") from exc
            raise RuntimeError(details or f"/start_profile failed: {exc.code().name}") from exc

    def start_profile(
        self,
        output_dir: str | None = None,
        num_steps: int | None = None,
        start_step: int = 0,
        activities: Sequence[str] | None = None,
    ) -> None:
        """Synchronous ``LLM.start_profile(...)`` wrapper for ``OpenAIServer.start_profile``."""
        if self._loop is None or self._control is None or self._closing:
            raise EngineUnsupportedError("/start_profile unavailable")
        self._check_not_on_event_loop("start_profile")
        rpc_timeout = max(60.0, self._control_timeout)
        fut = asyncio.run_coroutine_threadsafe(
            self.astart_profile(
                output_dir=output_dir,
                num_steps=num_steps,
                start_step=start_step,
                activities=activities,
                timeout=rpc_timeout,
            ),
            self._loop,
        )
        try:
            fut.result(rpc_timeout + 2.0)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise TimeoutError("/start_profile timed out") from exc

    async def astop_profile(self, *, timeout: float | None = None) -> None:
        """Stop engine profiling via ``ControlService.Admin(stop_profile)``."""
        if self._control is None or self._closing:
            raise EngineUnsupportedError("/stop_profile unavailable")
        caps = self._capabilities.capabilities
        if caps.HasField("admin") and not caps.admin.profile:
            raise EngineUnsupportedError("/stop_profile is not supported by this engine")
        eff_timeout = max(60.0, self._control_timeout) if timeout is None else float(timeout)
        try:
            await self._control.admin_stop_profile(timeout=eff_timeout)
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise EngineUnsupportedError(
                    "/stop_profile is not supported by this engine"
                ) from exc
            details = redact_addresses(exc.details() or "", self.endpoint)
            if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise TimeoutError(details or "/stop_profile timed out") from exc
            raise RuntimeError(details or f"/stop_profile failed: {exc.code().name}") from exc

    def stop_profile(self) -> None:
        """Synchronous ``LLM.stop_profile()`` wrapper for ``OpenAIServer.stop_profile``."""
        if self._loop is None or self._control is None or self._closing:
            raise EngineUnsupportedError("/stop_profile unavailable")
        self._check_not_on_event_loop("stop_profile")
        rpc_timeout = max(60.0, self._control_timeout)
        fut = asyncio.run_coroutine_threadsafe(self.astop_profile(timeout=rpc_timeout), self._loop)
        try:
            fut.result(rpc_timeout + 2.0)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise TimeoutError("/stop_profile timed out") from exc


EngineGrpcLLM = ServeEngineLLM


def adapt_server(server: _AdaptableServer, facade: ServeEngineLLM) -> None:
    """Adapt OpenAIServer to ServeEngineLLM without touching VisualGen paths.

    - Enriches ``/server_info`` with engine-reported fields and ``engine`` block;
    - Maps ``EngineRequestError`` and ``PostprocError`` to their HTTPStatus in
      ``create_error_response``;
    - Maps ``EngineUnsupportedError`` to HTTP 501;
    - Allows internal disagg validation to consult engine CAP-15 capabilities and
      refuses signed disagg handoffs when no ``internal_request_auth_key`` is configured.
    """
    from fastapi.responses import JSONResponse
    from fastapi.routing import APIRoute

    app = server.app

    if not getattr(server, "_is_visual_gen", False):
        original_server_info = server.get_server_info

        async def server_info() -> JSONResponse:
            response = await original_server_info()
            if response.status_code != HTTPStatus.OK:
                return response
            content = json.loads(response.body)
            content.update(facade.engine_server_info())
            content["engine"] = facade.engine_block()
            return JSONResponse(content=content, status_code=response.status_code)

        routes = app.router.routes
        include_in_schema = False
        for route in list(routes):
            if (
                isinstance(route, APIRoute)
                and route.path == "/server_info"
                and "GET" in route.methods
            ):
                include_in_schema = include_in_schema or route.include_in_schema
                routes.remove(route)
        app.add_api_route(
            "/server_info",
            server_info,
            methods=["GET"],
            include_in_schema=include_in_schema,
            response_model=None,
        )

    async def unsupported_handler(request: object, error: Exception) -> Response:
        del request
        return server._create_not_supported_error(str(error))

    app.add_exception_handler(EngineUnsupportedError, unsupported_handler)

    create_error_response = server.create_error_response

    def create_status_error_response(
        message: str,
        err_type: str = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
    ) -> Response:
        err = sys.exc_info()[1]
        if status_code == HTTPStatus.BAD_REQUEST:
            if isinstance(err, EngineUnsupportedError):
                status_code = HTTPStatus(getattr(err, "http_status", HTTPStatus.NOT_IMPLEMENTED))
                err_type = _ERROR_TYPES.get(status_code, "NotImplementedError")
            elif isinstance(err, (EngineRequestError, PostprocError)):
                status_code = HTTPStatus(err.http_status)
                err_type = _ERROR_TYPES.get(status_code, "InternalServerError")
            elif isinstance(err, EngineUnavailableError):
                status_code = HTTPStatus.SERVICE_UNAVAILABLE
                err_type = _ERROR_TYPES.get(status_code, "ServiceUnavailableError")
            elif isinstance(err, EngineClientError):
                status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                err_type = _ERROR_TYPES.get(status_code, "InternalServerError")
        return create_error_response(message, err_type, status_code)

    server.create_error_response = create_status_error_response

    if hasattr(server, "_has_cache_transceiver_config"):
        orig_has_ct = server._has_cache_transceiver_config

        def _has_cache_transceiver_or_engine_disagg() -> bool:
            if orig_has_ct():
                return True
            caps = facade.capabilities.capabilities
            if caps.HasField("disagg") and (
                bool(caps.disagg.transfer_backend)
                or pb.common_pb2.PHASE_CONTEXT_ONLY in caps.disagg.phases
                or pb.common_pb2.PHASE_GENERATION_ONLY in caps.disagg.phases
            ):
                return True
            return False

        server._has_cache_transceiver_config = _has_cache_transceiver_or_engine_disagg

    # Refuse signed disagg handoff when this frontend has no internal_request_auth_key (DA-2).
    if hasattr(server, "_validate_internal_disagg_request"):
        from tensorrt_llm.serve.disagg_auth import (
            INTERNAL_DISAGG_AUTH_HEADER,
            request_requires_internal_disagg_auth,
        )

        orig_validate = getattr(server, "_validate_internal_disagg_request")

        def validate_refusing_unverifiable_sig(request: object, raw_request: object) -> None:
            req_typed = cast("UCompletionRequest", request)
            headers = getattr(raw_request, "headers", None) if raw_request is not None else None
            if (
                not getattr(server, "_internal_disagg_auth_key", None)
                and _get_header_ci(headers, INTERNAL_DISAGG_AUTH_HEADER) is not None
                and request_requires_internal_disagg_auth(req_typed)
            ):
                has_ct_fn = getattr(server, "_has_cache_transceiver_config", None)
                if callable(has_ct_fn) and not has_ct_fn():
                    orig_validate(request, raw_request)
                raise ValueError(
                    "Invalid internal disaggregated request authentication: the request carries a "
                    "signature, but this worker has no internal_request_auth_key to verify it"
                )
            orig_validate(request, raw_request)

        setattr(server, "_validate_internal_disagg_request", validate_refusing_unverifiable_sig)

    app.add_middleware(_CountGenerationRequests, facade=facade)
