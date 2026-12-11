# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ServeEngineLLM facade implementing the OpenAIServer AsyncLLM interface over trtllm.engine.v1."""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import datetime
import json
import math
import os
import signal
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Mapping, Sequence
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.utils import (
    context_length_exceeded_message,
    is_context_length_exceeded_message,
)
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    ControlClient,
    iteration_stats_proto_to_native,
    load_info_proto_to_iteration_stat,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineClientError,
    EngineRequestError,
    EngineStartupError,
    EngineUnavailableError,
    EngineUnsupportedError,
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
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    MappedRequest,
    RequestMapper,
    apply_prompt_truncation,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream, SessionClient
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, Response

    from tensorrt_llm.serve.detokenize import IncrementalDetokenizer, StopMatch


class _CompletionOutputLike(Protocol):
    index: int
    text: str
    token_ids: list[int]
    cumulative_logprob: float | None
    logprobs: list[object]
    prompt_logprobs: list[object] | None
    finish_reason: Literal["stop", "length", "timeout", "cancelled"] | None
    stop_reason: int | str | None
    request_perf_metrics: object
    _last_text_len: int
    _last_token_ids_len: int
    _last_logprobs_len: int
    _spec_dec_counters: object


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

_ERROR_TYPES: dict[HTTPStatus, str] = {
    HTTPStatus.BAD_REQUEST: "BadRequestError",
    HTTPStatus.CONFLICT: "ConflictError",
    HTTPStatus.NOT_IMPLEMENTED: "NotImplementedError",
    HTTPStatus.SERVICE_UNAVAILABLE: "ServiceUnavailableError",
    HTTPStatus.GATEWAY_TIMEOUT: "GatewayTimeoutError",
    HTTPStatus.INTERNAL_SERVER_ERROR: "InternalServerError",
}


def _steady_clock_now_seconds() -> float:
    try:
        from tensorrt_llm._utils import get_global_steady_clock_now_in_seconds

        return float(get_global_steady_clock_now_in_seconds())
    except Exception:
        return time.monotonic()


@dataclasses.dataclass(frozen=True, slots=True)
class _SpecDecCountersCompat:
    per_pos_drafted: list[int] | None = None
    per_pos_accepted: list[int] | None = None
    spec_dec_totals: tuple[int, int] | None = None


def _spec_proto_to_counters(spec: ProtoMessage) -> object | None:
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
    try:
        from tensorrt_llm.llmapi.engine_client.result import _SpecDecCounters

        return _SpecDecCounters(
            per_pos_drafted=drafted_per_pos,
            per_pos_accepted=accepted_per_pos,
            spec_dec_totals=totals,
        )
    except (ImportError, ModuleNotFoundError):
        return _SpecDecCountersCompat(
            per_pos_drafted=drafted_per_pos,
            per_pos_accepted=accepted_per_pos,
            spec_dec_totals=totals,
        )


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
    kv_cache_size: int = 0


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


def _normalize_stop_strings(raw_stop: object) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, Sequence) and not isinstance(raw_stop, (bytes, bytearray, memoryview)):
        return list(dict.fromkeys(s for s in raw_stop if isinstance(s, str) and s))
    return []


def _longest_stop_prefix_suffix(text: str, stop_strings: Sequence[str]) -> int:
    """Return length of longest suffix of ``text`` that is a proper prefix of any stop string."""
    if not text or not stop_strings:
        return 0
    best = 0
    for stop_str in stop_strings:
        max_len = min(len(text), len(stop_str) - 1)
        for length in range(max_len, best, -1):
            if text.endswith(stop_str[:length]):
                best = length
                break
    return best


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
        min_tokens: int = 0,
    ) -> None:
        self._tokenizer = tokenizer
        self._detokenize = bool(detokenize)
        self._skip_special = bool(skip_special_tokens)
        self._spaces_between = bool(spaces_between_special_tokens)
        self._stop_strings = [s for s in stop_strings if isinstance(s, str) and s]
        self._include_stop = bool(include_stop_str_in_output)
        self._min_tokens = max(0, int(min_tokens))
        self._inc_detok: IncrementalDetokenizer | None = None
        self._all_tokens: list[int] = []
        self._raw_text: str = ""
        self._text: str = ""
        self._stop_match_str: str | None = None
        self._stop_match_token_index: int | None = None
        self._stop_match_num_tokens: int = 0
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
                    min_tokens=self._min_tokens or None,
                    engine_stop=False,
                    detokenize=True,
                )
        except Exception:
            self._inc_detok = None

    def _record_inc_stop(self, stop: StopMatch | None) -> None:
        if stop is not None and self._stop_match_str is None:
            self._stop_match_str = stop.stop_str
            self._stop_match_token_index = int(stop.token_index)
            self._stop_match_num_tokens = int(stop.num_stop_tokens)

    def _find_fallback_stop(self, text: str) -> tuple[int, str] | None:
        earliest_pos: int | None = None
        earliest_stop: str | None = None
        for stop_str in self._stop_strings:
            pos = text.find(stop_str)
            if pos >= 0 and (earliest_pos is None or pos < earliest_pos):
                earliest_pos = pos
                earliest_stop = stop_str
        if earliest_stop is not None and earliest_pos is not None:
            return earliest_pos, earliest_stop
        return None

    def step(self, new_tokens: Sequence[int]) -> str:
        if not self._detokenize or not new_tokens:
            return self._text
        if self._stop_match_str is not None:
            return self._text
        if self._inc_detok is not None:
            self._all_tokens.extend(new_tokens)
            delta = self._inc_detok.step(list(new_tokens))
            self._text += delta.text
            self._record_inc_stop(delta.stop)
            return self._text

        for tok in new_tokens:
            self._all_tokens.append(int(tok))
            full_text = _decode_tokens_fallback(
                self._tokenizer,
                self._all_tokens,
                skip_special_tokens=self._skip_special,
                spaces_between_special_tokens=self._spaces_between,
            )
            self._raw_text = full_text
            if self._stop_strings and len(self._all_tokens) >= self._min_tokens:
                match = self._find_fallback_stop(full_text)
                if match is not None:
                    earliest_pos, earliest_stop = match
                    self._stop_match_str = earliest_stop
                    self._stop_match_token_index = len(self._all_tokens) - 1
                    self._stop_match_num_tokens = 0
                    end = earliest_pos + (len(earliest_stop) if self._include_stop else 0)
                    self._text = full_text[: max(end, len(self._text))]
                    return self._text
            if self._stop_strings and not self._include_stop:
                hold = _longest_stop_prefix_suffix(full_text, self._stop_strings)
                safe_end = len(full_text) - hold
                self._text = full_text[: max(safe_end, len(self._text))]
            else:
                self._text = full_text
        return self._text

    def finish(self) -> str:
        if not self._detokenize:
            return ""
        if self._inc_detok is not None:
            delta = self._inc_detok.finish()
            self._text += delta.text
            self._record_inc_stop(delta.stop)
            return self._text
        if self._stop_match_str is not None:
            return self._text
        full_text = self._raw_text
        if self._stop_strings and len(self._all_tokens) >= self._min_tokens:
            match = self._find_fallback_stop(full_text)
            if match is not None:
                earliest_pos, earliest_stop = match
                self._stop_match_str = earliest_stop
                self._stop_match_token_index = len(self._all_tokens) - 1
                self._stop_match_num_tokens = 0
                end = earliest_pos + (len(earliest_stop) if self._include_stop else 0)
                self._text = full_text[: max(end, len(self._text))]
                return self._text
        self._text = full_text
        return self._text

    @property
    def stop_match_str(self) -> str | None:
        return self._stop_match_str

    @property
    def stop_match_token_index(self) -> int | None:
        return self._stop_match_token_index

    @property
    def stop_match_num_tokens(self) -> int:
        return self._stop_match_num_tokens

    def decode_full(self, tokens: Sequence[int]) -> str:
        if not self._detokenize:
            return ""
        return _decode_tokens_fallback(
            self._tokenizer,
            tokens,
            skip_special_tokens=self._skip_special,
            spaces_between_special_tokens=self._spaces_between,
        )


def _trim_stop_sequence(
    output: _CompletionOutputLike,
    detok: _SeqDetokenizer,
    *,
    stop_index: int,
    stop_entries: Sequence[tuple[int | str, tuple[int, ...]]],
    include_stop: bool,
    detok_trimmed_stop: bool = False,
    detok_trimmed_tokens: bool = False,
) -> bool:
    """Apply frontend stop trimming based on ``Frame.stop_index`` and ``stop_sequence_entries``."""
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
            if (
                not detok_trimmed_tokens
                and seq_len > 0
                and len(output.token_ids) >= seq_len
                and tuple(output.token_ids[-seq_len:]) == seq_tokens
            ):
                del output.token_ids[-seq_len:]
                tokens_trimmed = True
                if output.logprobs and len(output.logprobs) >= seq_len:
                    del output.logprobs[-seq_len:]
            if isinstance(label, str) and label:
                if not detok_trimmed_stop:
                    pos = output.text.find(label)
                    if pos >= 0:
                        output.text = output.text[:pos]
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

    earliest_pos: int | None = None
    earliest_label: str | None = None
    for label, _seq in stop_entries:
        if isinstance(label, str) and label:
            pos = output.text.find(label)
            if pos >= 0 and (earliest_pos is None or pos < earliest_pos):
                earliest_pos = pos
                earliest_label = label
    if earliest_label is not None and earliest_pos is not None:
        output.stop_reason = earliest_label
        if not include_stop:
            output.text = output.text[:earliest_pos]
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
    entry: dict[int, object] = {}
    for idx, (ctid, clp) in enumerate(topk or (), start=1):
        entry[int(ctid)] = make_logprob(float(clp), rank=idx)
    entry.setdefault(int(token_id), make_logprob(float(sampled_lp), rank=eff_rank))
    return entry


def _format_prompt_logprobs(plp: DecodedPromptLogprobs, *, simple: bool) -> list[object]:
    if len(plp.sampled) != len(plp.ids):
        raise ValueError(
            f"PromptLogprobs length mismatch: len(sampled)={len(plp.sampled)} != len(ids)={len(plp.ids)}"
        )
    out: list[object] = [None] * max(0, int(plp.start))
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


class ServeEngineRequestOutput:
    """Async iterable & awaitable RequestOutput returned by ``ServeEngineLLM.generate_async``."""

    def __init__(
        self,
        *,
        facade: ServeEngineLLM,
        request_id: str,
        prompt_token_ids: list[int],
        sampling_params: object,
        mapped: MappedRequest,
        stream: RequestStream,
        streaming: bool,
    ) -> None:
        self._facade = facade
        self.request_id = request_id
        self.id = request_id
        self.prompt_token_ids = list(prompt_token_ids)
        self._sampling_params = sampling_params
        self._mapped = mapped
        self._stream = stream

        self.finished = False
        self.error: str | None = None
        self.cached_tokens: int = 0
        self.context_logits: object = None
        self.disaggregated_params: object = None
        self.decoding_iter: int = 0
        self.avg_decoded_tokens_per_iter: float | None = None
        self.time_breakdown_metrics: dict[str, object] | None = None
        self.metrics_dict: dict[object, object] = {}
        self.candidate_metrics: list[dict[object, object]] = []
        self._arrival_time = _steady_clock_now_seconds()
        self._first_token_wall_time: float | None = None

        self._n = int(getattr(sampling_params, "n", 1) or 1)
        best_of_raw = getattr(sampling_params, "best_of", None)
        self._best_of = int(best_of_raw) if best_of_raw is not None else self._n
        self._streaming = bool(streaming)
        self._include_stop = bool(getattr(sampling_params, "include_stop_str_in_output", False))
        self._detokenize = bool(getattr(sampling_params, "detokenize", True))
        self._logprobs_simple = bool(getattr(sampling_params, "logprobs_simple_format", False))
        self._prompt_logprobs_simple = bool(
            getattr(sampling_params, "prompt_logprobs_simple_format", False)
        )
        self._stop_entries = mapped.stop_sequence_entries
        ignore_eos = bool(getattr(sampling_params, "ignore_eos", False))
        self._stop_strs = (
            [] if ignore_eos else _normalize_stop_strings(getattr(sampling_params, "stop", None))
        )

        self._all_outputs: dict[int, _CompletionOutputLike] = {}
        self._detoks: dict[int, _SeqDetokenizer] = {}
        self._finalized_seqs: set[int] = set()
        self._frontend_stopped_seqs: set[int] = set()
        self._frontend_stop_trimmed_seqs: set[int] = set()
        self._seq_final_info: dict[int, ProtoMessage] = {}
        self._seq_time_breakdowns: dict[int, dict[str, object] | None] = {}
        self._stop_cancel_sent = False
        self._terminal_error: BaseException | None = None
        self._min_tokens = int(getattr(sampling_params, "min_tokens", 0) or 0)
        for seq_idx in range(self._best_of):
            self._ensure_output(seq_idx)

        self._selected_outputs: list[_CompletionOutputLike] | None = None
        self._aborted = False

    @property
    def sampling_params(self) -> object:
        return self._sampling_params

    def _ensure_output(self, seq_idx: int) -> _CompletionOutputLike:
        out = self._all_outputs.get(seq_idx)
        if out is None:
            out = cast(_CompletionOutputLike, make_completion_output(seq_idx))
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
                min_tokens=self._min_tokens,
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

    def abort(self) -> None:
        if self.finished:
            return
        self._aborted = True
        self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)

    async def aclose(self) -> None:
        self.abort()
        self.finished = True

    def __aiter__(self) -> ServeEngineRequestOutput:
        return self

    async def aresult(self) -> ServeEngineRequestOutput:
        if self._terminal_error is not None:
            raise self._terminal_error
        async for _ in self:
            pass
        if self._terminal_error is not None:
            raise self._terminal_error
        return self

    def __await__(self) -> Generator[object, None, ServeEngineRequestOutput]:
        return self.aresult().__await__()

    def _snapshot_diffs(self) -> None:
        for out in self._all_outputs.values():
            out._last_text_len = len(out.text)
            out._last_token_ids_len = len(out.token_ids)
            out._last_logprobs_len = len(out.logprobs)

    def _trim_to_frontend_stop(
        self, seq_idx: int, out: _CompletionOutputLike, detok: _SeqDetokenizer
    ) -> None:
        token_idx = detok.stop_match_token_index
        if token_idx is None:
            return
        keep_count = token_idx + 1
        trimmed_stop_tokens = False
        if not self._include_stop and detok.stop_match_num_tokens > 0:
            keep_count = max(0, keep_count - detok.stop_match_num_tokens)
            trimmed_stop_tokens = True
        if keep_count < len(out.token_ids):
            del out.token_ids[keep_count:]
            if trimmed_stop_tokens:
                self._frontend_stop_trimmed_seqs.add(seq_idx)
        if keep_count < len(out.logprobs):
            del out.logprobs[keep_count:]
        out._last_token_ids_len = min(out._last_token_ids_len, len(out.token_ids))
        out._last_logprobs_len = min(out._last_logprobs_len, len(out.logprobs))
        out._last_text_len = min(out._last_text_len, len(out.text))

    async def __anext__(self) -> ServeEngineRequestOutput:
        if self._terminal_error is not None:
            raise self._terminal_error
        if self.finished:
            raise StopAsyncIteration
        try:
            while True:
                row = await self._stream.__anext__()
                should_yield = self._apply_decoded_row(row)
                if self.finished:
                    return self
                if self._streaming and should_yield:
                    return self
        except StopAsyncIteration:
            if not self.finished:
                self._finalize_request()
                if self._aborted:
                    raise
                return self
            raise
        except asyncio.CancelledError:
            self._aborted = True
            self.finished = True
            self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            raise
        except EngineRequestError as exc:
            if exc.code == pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG and not (
                is_context_length_exceeded_message(str(exc))
            ):
                caps = self._facade.capabilities.capabilities
                max_ctx = (
                    int(caps.model.max_seq_len)
                    if caps.HasField("model") and caps.model.max_seq_len > 0
                    else len(self.prompt_token_ids)
                )
                msg = context_length_exceeded_message(
                    max_context_length=max_ctx,
                    num_prompt_tokens=len(self.prompt_token_ids),
                )
                exc = EngineRequestError(
                    exc.code,
                    msg,
                    retry_scope=exc.retry_scope,
                    field=exc.field,
                    engine_fatal=exc.engine_fatal,
                    http_status=exc.http_status,
                )
            self._terminal_error = exc
            self.error = str(exc)
            self.finished = True
            self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            raise exc
        except BaseException as exc:
            self._terminal_error = exc
            self.error = str(exc) or type(exc).__name__
            self.finished = True
            self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            raise

    def _apply_decoded_row(self, row: DecodedRow) -> bool:
        if row.seq < 0 or row.seq >= self._best_of:
            raise EngineRequestError(
                pb.common_pb2.ERROR_CODE_INTERNAL,
                f"Engine returned out-of-range seq={row.seq} for best_of={self._best_of}",
            )
        self._snapshot_diffs()
        out, detok = self._ensure_seq(row.seq)
        should_yield = False

        if row.cached_tokens:
            self.cached_tokens = max(self.cached_tokens, row.cached_tokens)
        if row.prompt_info is not None and row.prompt_info.expanded_prompt_tokens:
            self.prompt_token_ids = [int(t) for t in row.prompt_info.expanded_prompt_tokens]
        if row.prompt_logprobs is not None:
            formatted_plp = _format_prompt_logprobs(
                row.prompt_logprobs, simple=self._prompt_logprobs_simple
            )
            for seq_out in self._all_outputs.values():
                seq_out.prompt_logprobs = list(formatted_plp)
        if row.decoding_iter:
            self.decoding_iter = max(self.decoding_iter, row.decoding_iter)
        if row.avg_decoded_tokens_per_iter is not None and math.isfinite(
            row.avg_decoded_tokens_per_iter
        ):
            self.avg_decoded_tokens_per_iter = float(row.avg_decoded_tokens_per_iter)

        seq_frozen = row.seq in self._frontend_stopped_seqs
        if not seq_frozen and row.cum_logprob is not None and math.isfinite(row.cum_logprob):
            out.cumulative_logprob = float(row.cum_logprob)

        if row.tokens and row.seq not in self._finalized_seqs and not seq_frozen:
            should_yield = True
            if self._first_token_wall_time is None:
                self._first_token_wall_time = _steady_clock_now_seconds()
            out.token_ids.extend(row.tokens)
            if row.lp_sampled is not None:
                for tid, lp_v, rk_v, topk_v in _aligned_row_logprobs(
                    row, row.tokens, pad_omitted=True
                ):
                    out.logprobs.append(
                        _format_token_logprob(tid, lp_v, rk_v, topk_v, simple=self._logprobs_simple)
                    )
            out.text = detok.step(row.tokens)
            if detok.stop_match_str is not None:
                self._frontend_stopped_seqs.add(row.seq)
                self._trim_to_frontend_stop(row.seq, out, detok)
                if (
                    not row.is_seq_final
                    and row.finish == pb.common_pb2.FINISH_REASON_NOT_FINISHED
                    and not self._stop_cancel_sent
                    and len(self._frontend_stopped_seqs | self._finalized_seqs) >= self._best_of
                ):
                    self._stop_cancel_sent = True
                    self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_STOP_STRING)

        if (
            row.is_seq_final or row.finish != pb.common_pb2.FINISH_REASON_NOT_FINISHED
        ) and row.seq not in self._finalized_seqs:
            should_yield = True
            self._finalized_seqs.add(row.seq)
            if row.seq not in self._frontend_stopped_seqs:
                out.text = detok.finish()
                if detok.stop_match_str is not None:
                    self._frontend_stopped_seqs.add(row.seq)
                    self._trim_to_frontend_stop(row.seq, out, detok)
            finish_str = finish_reason_to_str(row.finish)
            if finish_str is not None:
                out.finish_reason = finish_str

            matched_int_stop = (
                row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                and 0 <= row.stop_index < len(self._stop_entries)
                and isinstance(self._stop_entries[row.stop_index][0], int)
            )
            detok_stop_wins = (
                detok.stop_match_str is not None
                and (row.finish != pb.common_pb2.FINISH_REASON_CANCELLED or self._stop_cancel_sent)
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
                    detok_trimmed_tokens=(row.seq in self._frontend_stop_trimmed_seqs),
                )
            elif detok_stop_wins:
                out.finish_reason = "stop"
                out.stop_reason = detok.stop_match_str
            if (
                detok.stop_match_str is not None
                and (
                    (
                        row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
                        and not self._stop_cancel_sent
                    )
                    or (matched_int_stop and not text_redecoded)
                )
                and self._detokenize
            ):
                out.text = detok.decode_full(out.token_ids)
                out._last_text_len = min(out._last_text_len, len(out.text))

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
                if sp_end_id is None and self._mapped.request.stop.HasField("end_id"):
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
                self._seq_final_info[row.seq] = row.final_info
                self._apply_final_info(row.seq, out, row.final_info, row.time_breakdown)

            if (
                not self._stop_cancel_sent
                and not row.is_request_done
                and self._frontend_stopped_seqs
                and len(self._frontend_stopped_seqs | self._finalized_seqs) >= self._best_of
            ):
                self._stop_cancel_sent = True
                self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_STOP_STRING)
        elif row.final_info is not None and row.seq in self._finalized_seqs:
            self._seq_final_info[row.seq] = row.final_info
            self._apply_final_info(row.seq, out, row.final_info, row.time_breakdown)

        if row.is_request_done:
            should_yield = True
            self._finalize_request()
        return should_yield

    def _apply_final_info(
        self,
        seq: int,
        out: _CompletionOutputLike,
        fi: ProtoMessage,
        time_breakdown: DecodedTimeBreakdown | None,
    ) -> None:
        if fi.HasField("usage") and fi.usage.cached_tokens:
            self.cached_tokens = max(self.cached_tokens, int(fi.usage.cached_tokens))
        if fi.HasField("decoding"):
            self.decoding_iter = max(self.decoding_iter, int(fi.decoding.decoding_iter))
            if math.isfinite(fi.decoding.avg_decoded_tokens_per_iter):
                self.avg_decoded_tokens_per_iter = float(fi.decoding.avg_decoded_tokens_per_iter)
        if fi.HasField("spec"):
            counters = _spec_proto_to_counters(fi.spec)
            if counters is not None:
                out._spec_dec_counters = counters
        if fi.HasField("timing"):
            t = fi.timing
            base_s = self._arrival_time
            tm = _PerfTimingMetrics(
                arrival_time=datetime.timedelta(seconds=base_s),
                first_scheduled_time=(
                    datetime.timedelta(seconds=base_s + int(t.first_scheduled_us) / 1e6)
                    if t.HasField("first_scheduled_us")
                    else None
                ),
                first_token_time=(
                    datetime.timedelta(seconds=base_s + int(t.first_token_us) / 1e6)
                    if t.HasField("first_token_us")
                    else None
                ),
                last_token_time=(
                    datetime.timedelta(seconds=base_s + int(t.last_token_us) / 1e6)
                    if t.HasField("last_token_us")
                    else None
                ),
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

        if time_breakdown is not None:
            base_s = self._arrival_time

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
            self._seq_time_breakdowns[seq] = tb_dict or None

    def _build_candidate_metric(
        self, out: _CompletionOutputLike, fi: ProtoMessage | None
    ) -> dict[object, object]:
        try:
            from tensorrt_llm.metrics.collector import MetricsCollector
            from tensorrt_llm.metrics.enums import MetricNames

            cand: dict[object, object] = {
                MetricsCollector.labelname_finish_reason: out.finish_reason
            }
            if fi is not None and fi.HasField("timing"):
                t = fi.timing
                e2e_s = int(t.last_token_us) / 1e6 if t.HasField("last_token_us") else 0.0
                ttft_s = int(t.first_token_us) / 1e6 if t.HasField("first_token_us") else 0.0
                sched_s = (
                    int(t.first_scheduled_us) / 1e6 if t.HasField("first_scheduled_us") else None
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
            prompt_toks = (
                int(fi.usage.prompt_tokens)
                if fi is not None and fi.HasField("usage") and fi.usage.prompt_tokens
                else len(self.prompt_token_ids)
            )
            cached_toks = (
                int(fi.usage.cached_tokens)
                if fi is not None and fi.HasField("usage")
                else self.cached_tokens
            )
            if out.index == 0:
                cand[MetricNames.PROMPT_TOKENS] = prompt_toks
                cand[MetricNames.PROMPT_CACHE_CACHED_TOKENS] = cached_toks
            cand[MetricNames.GENERATION_TOKENS] = len(out.token_ids)
            if fi is not None and fi.HasField("spec"):
                if fi.spec.drafted_per_pos and fi.spec.accepted_per_pos:
                    cand[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = list(fi.spec.drafted_per_pos)
                    cand[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = list(fi.spec.accepted_per_pos)
                elif fi.spec.total_drafted > 0:
                    cand[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = [int(fi.spec.total_drafted)]
                    cand[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = [int(fi.spec.total_accepted)]
            return cand
        except Exception:
            return {"finished_reason": out.finish_reason}

    def _finalize_request(self) -> None:
        self.finished = True
        seq_pairs = [(seq_idx, self._all_outputs[seq_idx]) for seq_idx in sorted(self._all_outputs)]
        if self._best_of > self._n and len(seq_pairs) > self._n:
            selected_pairs = sorted(
                seq_pairs,
                key=lambda item: (
                    float("-inf")
                    if item[1].cumulative_logprob is None
                    or not math.isfinite(item[1].cumulative_logprob)
                    else float(item[1].cumulative_logprob)
                ),
                reverse=True,
            )[: self._n]
        else:
            selected_pairs = seq_pairs[: self._n]
        selected: list[_CompletionOutputLike] = []
        self.candidate_metrics = []
        self.metrics_dict = {}
        for new_idx, (orig_seq, out) in enumerate(selected_pairs):
            out.index = new_idx
            selected.append(out)
            if out.finish_reason:
                cand = self._build_candidate_metric(out, self._seq_final_info.get(orig_seq))
                self.candidate_metrics.append(cand)
                self.metrics_dict.update(cand)
        self._selected_outputs = selected
        if selected_pairs:
            self.time_breakdown_metrics = self._seq_time_breakdowns.get(selected_pairs[0][0])
        else:
            self.time_breakdown_metrics = None


class ServeEngineLLM:
    """AsyncLLM-compatible facade for OpenAIServer backed by external trtllm.engine.v1 engines."""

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
        check_tokenizer_fingerprint: bool = True,
        want_iteration_stats: bool = True,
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
        self._check_fingerprint = bool(check_tokenizer_fingerprint)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._grpc_options = list(grpc_options)
        self.llm_id = f"engine-grpc-{uuid.uuid4().hex[:12]}"

        self._executor = _FacadeExecutor()
        self._capabilities = CapabilityCache()
        self._channel: grpc.aio.Channel | None = None
        self._control: ControlClient | None = None
        self._session: SessionClient | None = None
        self._mapper: RequestMapper | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server_info_cache: ProtoMessage | None = None
        self._healthy = False
        self._closing = False
        self._verified_ready = False
        self._reconnecting = False
        self._cap_notice_gen = 0
        self._health_task: asyncio.Task[None] | None = None
        self._last_iter_seen: int | None = None
        self._last_load_stat_key: tuple[int, int, int, int] | None = None
        self._engine_lost_notified = False

    @classmethod
    def from_llm_args(
        cls, llm_args: Mapping[str, object], endpoint: str, **kwargs: object
    ) -> ServeEngineLLM:
        """Construct ServeEngineLLM from trtllm-serve llm_args without loading model weights."""
        from tensorrt_llm.inputs.registry import create_input_processor
        from tensorrt_llm.llmapi.llm_args import MultimodalConfig, TorchLlmArgs
        from tensorrt_llm.llmapi.llm_utils import ModelLoader
        from tensorrt_llm.tokenizer import tokenizer_factory

        llm_args = dict(llm_args)
        llm_args.pop("build_config", None)

        if llm_args.get("post_processor_hook"):
            raise ValueError("TLLM_ENGINE_ENDPOINT cannot be combined with post_processor_hook")
        raw_postproc = llm_args.get("num_postprocess_workers")
        if raw_postproc is not None:
            if isinstance(raw_postproc, bool):
                raise ValueError(
                    "TLLM_ENGINE_ENDPOINT requires num_postprocess_workers to be 0, "
                    f"got {raw_postproc!r}"
                )
            if isinstance(raw_postproc, int):
                postproc_workers = raw_postproc
            elif isinstance(raw_postproc, str):
                try:
                    postproc_workers = int(raw_postproc.strip())
                except ValueError as exc:
                    raise ValueError(
                        "TLLM_ENGINE_ENDPOINT requires num_postprocess_workers to be an integer, "
                        f"got {raw_postproc!r}"
                    ) from exc
            else:
                raise ValueError(
                    "TLLM_ENGINE_ENDPOINT requires num_postprocess_workers to be an integer, "
                    f"got {raw_postproc!r}"
                )
            if postproc_workers < 0:
                raise ValueError(
                    "TLLM_ENGINE_ENDPOINT requires num_postprocess_workers >= 0, "
                    f"got {postproc_workers}"
                )
            if postproc_workers > 0:
                raise ValueError(
                    "TLLM_ENGINE_ENDPOINT runs inline detokenization and does not support "
                    "num_postprocess_workers > 0"
                )
        if llm_args.get("disagg_cluster") is not None:
            raise ValueError(
                "TLLM_ENGINE_ENDPOINT serves aggregated requests only; do not set disagg_cluster"
            )
        raw_model = llm_args.get("model", "")
        model_str = str(raw_model) if raw_model is not None else ""
        if not model_str:
            raise ValueError("ServeEngineLLM.from_llm_args requires a non-empty 'model' argument")

        partial_patterns = [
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
        ]
        model_path = Path(model_str)
        tok_arg = llm_args.get("tokenizer")
        tok_arg_str = str(tok_arg) if isinstance(tok_arg, (str, Path)) and str(tok_arg) else None
        tok_arg_path = Path(tok_arg_str) if tok_arg_str is not None else None
        resolved_model_dir: str = model_str
        model_revision = str(llm_args["revision"]) if llm_args.get("revision") else None
        tok_revision = (
            str(llm_args["tokenizer_revision"])
            if llm_args.get("tokenizer_revision")
            else model_revision
        )
        if not model_path.is_dir():
            try:
                from tensorrt_llm.llmapi.utils import download_hf_partial

                cached_dir = download_hf_partial(
                    model_str,
                    allow_patterns=partial_patterns,
                    revision=model_revision,
                )
                if cached_dir.is_dir():
                    resolved_model_dir = str(cached_dir)
            except Exception as exc:
                if model_revision:
                    raise ValueError(
                        f"Failed to download model metadata for {model_str!r} "
                        f"at revision {model_revision!r}: {exc}"
                    ) from exc
                resolved_model_dir = model_str

        resolved_tok_dir: str | None = tok_arg_str
        tok_download_failed = False
        if tok_arg_str is not None and tok_arg_path is not None and not tok_arg_path.is_dir():
            try:
                from tensorrt_llm.llmapi.utils import download_hf_partial

                cached_tok_dir = download_hf_partial(
                    tok_arg_str,
                    allow_patterns=partial_patterns,
                    revision=tok_revision,
                )
                if cached_tok_dir.is_dir():
                    resolved_tok_dir = str(cached_tok_dir)
            except Exception:
                tok_download_failed = True
                resolved_tok_dir = tok_arg_str

        if resolved_model_dir != model_str:
            llm_args["model"] = resolved_model_dir
        if resolved_tok_dir is not None and resolved_tok_dir != tok_arg_str:
            llm_args["tokenizer"] = resolved_tok_dir

        # If a pinned tokenizer revision was requested and partial download did not resolve
        # to a local snapshot directory, prevent TorchLlmArgs from loading an unpinned branch
        # before ModelLoader.load_hf_tokenizer(revision=tok_revision) runs below.
        deferred_tok_source: str | None = None
        if (
            tok_revision
            and tok_arg_str is not None
            and (tok_download_failed or resolved_tok_dir == tok_arg_str)
            and tok_arg_path is not None
            and not tok_arg_path.is_dir()
        ):
            deferred_tok_source = tok_arg_str
            llm_args["tokenizer"] = None

        # Inline detokenization runs inside the frontend process for aggregated mode.
        llm_args["num_postprocess_workers"] = 0
        args = TorchLlmArgs(**llm_args)

        if args.post_processor_hook:
            raise ValueError("TLLM_ENGINE_ENDPOINT cannot be combined with post_processor_hook")
        if args.max_beam_width is not None and args.max_beam_width > 1:
            raise ValueError("TLLM_ENGINE_ENDPOINT does not support max_beam_width > 1")
        if args.enable_lora or args.lora_config is not None:
            raise ValueError("TLLM_ENGINE_ENDPOINT does not support LoRA (lora_config)")
        if args.generation_config == "auto":
            raise ValueError(
                "TLLM_ENGINE_ENDPOINT does not support generation_config='auto'; "
                "use generation_config='trtllm'"
            )
        if args.multimodal_config != MultimodalConfig():
            raise ValueError("TLLM_ENGINE_ENDPOINT does not support multimodal_config")
        if args.cache_transceiver_config is not None:
            raise ValueError(
                "TLLM_ENGINE_ENDPOINT serves aggregated requests only; "
                "do not set cache_transceiver_config"
            )
        if args.sleep_config is not None:
            raise ValueError("TLLM_ENGINE_ENDPOINT does not support sleep_config")
        if args.skip_tokenizer_init:
            raise ValueError(
                "TLLM_ENGINE_ENDPOINT requires tokenizer; do not set skip_tokenizer_init"
            )

        tokenizer = args.tokenizer
        tokenizer_source = (
            deferred_tok_source
            if deferred_tok_source is not None
            else (resolved_tok_dir if resolved_tok_dir is not None else resolved_model_dir)
        )
        if tokenizer is None:
            load_kwargs: dict[str, object] = {
                "trust_remote_code": args.trust_remote_code,
                "use_fast": args.tokenizer_mode != "slow",
            }
            if tok_revision:
                load_kwargs["revision"] = tok_revision
            try:
                tokenizer = ModelLoader.load_hf_tokenizer(tokenizer_source, **load_kwargs)
            except TypeError as exc:
                if tok_revision:
                    raise ValueError(
                        f"Cannot honor tokenizer revision {tok_revision!r} when loading "
                        f"tokenizer from {tokenizer_source!r}: {exc}"
                    ) from exc
                tokenizer = ModelLoader.load_hf_tokenizer(tokenizer_source, **load_kwargs)
        if tokenizer is None:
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
            resolved_tok_dir
            if resolved_tok_dir is not None and Path(resolved_tok_dir).is_dir()
            else (
                resolved_model_dir
                if Path(resolved_model_dir).is_dir()
                else resolved_tok_dir
                if resolved_tok_dir is not None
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
    def disaggregated_params(self) -> dict[str, object] | None:
        return None

    def get_data_transceiver_state(self) -> bytes | None:
        raise EngineUnsupportedError(
            "/v1/data_transceiver_state is not supported on external trtllm.engine.v1 frontends"
        )

    def start_profile(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise EngineUnsupportedError(
            "/start_profile is not supported on external trtllm.engine.v1 frontends"
        )

    def stop_profile(self) -> None:
        raise EngineUnsupportedError(
            "/stop_profile is not supported on external trtllm.engine.v1 frontends"
        )

    def get_memory_report(self) -> object:
        raise EngineUnsupportedError(
            "/memory_report is not supported on external trtllm.engine.v1 frontends"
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

    async def start(
        self,
        *,
        wait_ready: bool = True,
        start_health_watcher: bool = True,
    ) -> None:
        """Connect gRPC channel, wait for engine readiness, open SessionService.Stream, verify CAP-02."""
        if self._channel is not None or self._session is not None:
            raise EngineClientError("ServeEngineLLM is already started")
        self._loop = asyncio.get_running_loop()
        self._closing = False
        self._engine_lost_notified = False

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
        merged_opts: dict[str, object] = dict(default_opts)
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
                self._server_info_cache = await self._control.get_info(
                    timeout=self._control_timeout
                )
                self._capabilities.update(self._server_info_cache.capabilities)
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
                on_notice=self._on_session_notice,
                on_disconnect=self._on_session_disconnect,
            )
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
            if self._session is not None:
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
            self._control = None
            self._verified_ready = False
            self._reconnecting = False
            raise

        self._build_request_mapper()
        self._verified_ready = True
        self._reconnecting = False
        self._healthy = True
        if start_health_watcher:
            self._health_task = asyncio.create_task(self._watch_health(), name="se-health-watcher")

    def _build_request_mapper(self) -> None:
        return_perf_metrics_default = bool(
            getattr(self.args, "return_perf_metrics", False) if self.args is not None else False
        )
        extra_eos = (
            list(self._capabilities.capabilities.model.eos_token_ids)
            if self._capabilities.capabilities.HasField("model")
            else []
        )
        self._mapper = RequestMapper(
            self._capabilities,
            tokenizer=self.tokenizer,
            extra_eos_token_ids=extra_eos,
            return_perf_metrics_default=return_perf_metrics_default,
        )

    async def _on_session_reconnected(self) -> None:
        if self._control is not None:
            cap_gen_before = self._cap_notice_gen
            try:
                info_resp = await self._control.get_info(timeout=self._control_timeout)
                self._server_info_cache = info_resp
                if self._cap_notice_gen == cap_gen_before:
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
        self._last_iter_seen = None
        self._last_load_stat_key = None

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
                resp = await self._control.health(timeout=rpc_timeout)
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

    def _on_session_notice(self, notice: ProtoMessage) -> None:
        if notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            if notice.message:
                logger.error("Engine reported ENGINE_DEAD notice: %s", notice.message)
            self._mark_engine_lost("Engine reported SESSION_NOTICE_KIND_ENGINE_DEAD")
        elif notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            self._healthy = False
        elif notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED:
            self._cap_notice_gen += 1
            self._build_request_mapper()

    def _on_session_disconnect(self, exc: BaseException | None) -> None:
        del exc
        if not self._closing:
            self._healthy = False
            self._verified_ready = False

    def _mark_engine_lost(self, reason: str, *, log_detail: str | None = None) -> None:
        if self._engine_lost_notified:
            return
        self._engine_lost_notified = True
        detail = log_detail if log_detail is not None else reason
        logger.error(
            f"ServeEngineLLM lost engine {self.endpoint}: {detail}; stopping this frontend"
        )
        self._healthy = False
        self._verified_ready = False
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
            log_detail = "unknown"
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
                log_detail = reason
            except grpc.aio.AioRpcError as exc:
                reason = f"health RPC failed ({exc.code().name})"
                log_detail = f"{reason}: {exc.details()}"
            except Exception as exc:
                reason = f"health check failed ({type(exc).__name__})"
                log_detail = f"{reason}: {exc}"

            if (
                ok
                and self._session is not None
                and (not self._session.connected or not self._verified_ready)
            ):
                self._reconnecting = True
                self._verified_ready = False
                try:
                    if not self._session.connected:
                        await self._session.reconnect(timeout=self._control_timeout, max_attempts=1)
                    await self._on_session_reconnected()
                    self._verified_ready = True
                except EngineStartupError as exc:
                    if exc.fatal:
                        try:
                            await self._session.close(cancel_inflight=True)
                        except Exception:
                            pass
                        self._mark_engine_lost(
                            "post-reconnect engine compatibility verification failed",
                            log_detail=f"post-reconnect verification failed: {exc}",
                        )
                        return
                    ok = False
                    reason = "session reconnect timed out or rejected"
                    log_detail = f"session reconnect transient failure: {exc}"
                except Exception as exc:
                    ok = False
                    reason = f"session reconnect failed ({type(exc).__name__})"
                    log_detail = f"session reconnect failed: {exc}"
                finally:
                    self._reconnecting = False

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

    def _check_health(self) -> bool:
        return (
            self._session is not None
            and self._session.connected
            and not self._session.draining
            and self._healthy
            and self._verified_ready
            and not self._reconnecting
            and not self._closing
            and self._executor._fatal_error is None
        )

    def check_health(self) -> bool:
        return self._check_health()

    def health(self) -> bool:
        return self._check_health()

    @property
    def fatal_error(self) -> BaseException | None:
        return self._executor._fatal_error

    @property
    def shutdown_started(self) -> bool:
        return bool(self._closing or self._executor.doing_shutdown)

    def shutdown(self) -> None:
        self._closing = True
        self._healthy = False
        self._verified_ready = False
        self._executor.doing_shutdown = True

    async def aclose(self) -> None:
        self.shutdown()
        task = self._health_task
        self._health_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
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

    def engine_server_info(self) -> dict[str, object]:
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

    def engine_block(self) -> dict[str, object]:
        caps = self._capabilities.capabilities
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
        debug_val = os.getenv("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "").strip().lower()
        if debug_val in ("1", "true", "yes", "on"):
            block["endpoint"] = self.endpoint
            block["session_id"] = int(self._session.session_id) if self._session else 0
        return block

    def _extract_prompt_tokens(
        self, inputs: object, sampling_params: object
    ) -> tuple[list[int], list[int] | None]:
        if isinstance(inputs, Mapping):
            if any(
                inputs.get(k) is not None
                for k in ("multimodal_input", "multi_modal_data", "multi_modal_embeddings")
            ):
                raise ValueError("multimodal input is not supported on this engine gRPC client")
            enc_ids = inputs.get("encoder_prompt_token_ids") or inputs.get("encoder_input_tokens")
            if inputs.get("prompt_token_ids") is not None:
                return (
                    [int(t) for t in inputs["prompt_token_ids"]],
                    [int(t) for t in enc_ids] if enc_ids is not None else None,
                )
            text = inputs.get("prompt", "")
        elif isinstance(inputs, str):
            text = inputs
            enc_ids = None
        elif (
            isinstance(inputs, Sequence)
            and not isinstance(inputs, (bytes, bytearray, memoryview))
            and inputs
            and all(isinstance(t, int) and not isinstance(t, bool) for t in inputs)
        ):
            return [int(t) for t in inputs], None
        else:
            raise ValueError(f"Unsupported inputs type: {type(inputs).__name__}")

        if self.input_processor is not None:
            proc_inputs: object = {"prompt": text} if isinstance(inputs, str) else inputs
            eff_sp = sampling_params
            if eff_sp is None:
                from tensorrt_llm.sampling_params import SamplingParams

                eff_sp = SamplingParams()
            prompt_ids, _extra = self.input_processor(proc_inputs, eff_sp)
            return [int(t) for t in prompt_ids], (
                [int(t) for t in enc_ids] if enc_ids is not None else None
            )

        if self.tokenizer is not None:
            hf_tok = getattr(self.tokenizer, "tokenizer", None) or self.tokenizer
            add_special = bool(getattr(sampling_params, "add_special_tokens", True))
            try:
                ids = hf_tok.encode(text, add_special_tokens=add_special)
            except TypeError:
                ids = hf_tok.encode(text)
            return [int(t) for t in ids], (
                [int(t) for t in enc_ids] if enc_ids is not None else None
            )

        raise ValueError("Cannot tokenize text prompt without input_processor or tokenizer")

    def preprocess(
        self,
        inputs: object,
        sampling_params: object | None = None,
        disaggregated_params: object | None = None,
    ) -> dict[str, object]:
        del disaggregated_params
        prompt_ids, enc_ids = self._extract_prompt_tokens(inputs, sampling_params)
        out: dict[str, object] = {"prompt_token_ids": prompt_ids}
        if enc_ids is not None:
            out["encoder_input_tokens"] = enc_ids
        return out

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
        tokenizer: object = None,
        prompt_adapter_request: object = None,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        request_id: str | None = None,
        **_ignored: object,
    ) -> ServeEngineRequestOutput:
        """Submit an aggregated request on the persistent SessionService.Stream."""
        if self._session is None or self._mapper is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        if self._closing or self._executor._fatal_error is not None:
            reason = (
                str(self._executor._fatal_error)
                if self._executor._fatal_error is not None
                else "ServeEngineLLM is shutting down"
            )
            raise EngineUnavailableError(f"Engine unavailable: {reason}")
        if self._reconnecting or not self._verified_ready:
            raise EngineUnavailableError(
                "Engine unavailable: session reconnection verification in progress"
            )

        prompt_ids, enc_ids = self._extract_prompt_tokens(inputs, sampling_params)
        truncated_prompt_ids = apply_prompt_truncation(prompt_ids, sampling_params)
        req_id = request_id or f"req-{uuid.uuid4().hex}"
        handle = self._session.allocate_handle()
        max_req_bytes = int(self._session.limits.max_request_bytes) if self._session.limits else 0

        caps = self._capabilities.capabilities
        caps_metrics = caps.metrics if caps.HasField("metrics") else None
        tb_supported = bool(caps_metrics is not None and caps_metrics.time_breakdown)
        return_perf_requested = bool(
            (getattr(self.args, "return_perf_metrics", False) if self.args is not None else False)
            or (
                getattr(sampling_params, "return_perf_metrics", False) if sampling_params else False
            )
        )
        eff_return_time_breakdown = bool(return_time_breakdown) or (
            return_perf_requested and tb_supported
        )

        try:
            mapped = self._mapper.prepare_request(
                handle=handle,
                request_id=req_id,
                prompt_token_ids=truncated_prompt_ids,
                encoder_input_tokens=enc_ids,
                sampling_params=sampling_params,
                streaming=streaming,
                lora_request=lora_request,
                disaggregated_params=disaggregated_params,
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
                tokenizer=tokenizer,
                prompt_adapter_request=prompt_adapter_request,
                return_time_breakdown=eff_return_time_breakdown,
                return_decoding_stats=return_decoding_stats,
                validate=True,
                max_request_bytes=max_req_bytes,
            )
            stream = self._session.submit(mapped.request, validate=False)
        except BaseException:
            self._session.release_allocated_handle(handle)
            raise

        return ServeEngineRequestOutput(
            facade=self,
            request_id=req_id,
            prompt_token_ids=list(mapped.request.prompt_tokens),
            sampling_params=sampling_params,
            mapped=mapped,
            stream=stream,
            streaming=streaming,
        )

    def _collect_new_iteration_stats(
        self, stats: Sequence[ProtoMessage]
    ) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for st in stats:
            iter_val = int(st.iter)
            if self._last_iter_seen is not None and iter_val <= self._last_iter_seen:
                continue
            self._last_iter_seen = iter_val
            out.append(iteration_stats_proto_to_native(st))
        return out

    async def _fetch_stats(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        if self._session is not None:
            out.extend(self._collect_new_iteration_stats(self._session.drain_iteration_stats()))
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
                out.extend(self._collect_new_iteration_stats(resp.stats))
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
            if key[0] == 0 and key[1] == 0 and key == self._last_load_stat_key:
                return []
            self._last_load_stat_key = key
            return [load_info_proto_to_iteration_stat(load)]
        except grpc.aio.AioRpcError:
            return []

    def _is_on_facade_loop(self) -> bool:
        try:
            return asyncio.get_running_loop() is self._loop
        except RuntimeError:
            return False

    async def get_stats_async(
        self, timeout: float | None = None
    ) -> AsyncIterator[dict[str, object]]:
        del timeout
        for entry in await self._fetch_stats():
            yield entry

    def get_stats(self, timeout: float = 2.0) -> list[dict[str, object]]:
        if self._loop is None or self._closing or self._loop.is_closed():
            return []
        if self._is_on_facade_loop():
            if self._session is None:
                return []
            return self._collect_new_iteration_stats(self._session.drain_iteration_stats())
        try:
            fut = asyncio.run_coroutine_threadsafe(self._fetch_stats(), self._loop)
        except RuntimeError:
            return []
        try:
            return fut.result(max(timeout, 0.0) + self._control_timeout)
        except (TimeoutError, concurrent.futures.TimeoutError, RuntimeError):
            fut.cancel()
            return []

    async def get_kv_cache_events_async(
        self, timeout: float | None = None
    ) -> AsyncIterator[dict[str, object]]:
        del timeout
        if False:
            yield {}

    def get_kv_cache_capacity(self) -> dict[str, int]:
        if self._loop is None or self._control is None or self._closing or self._loop.is_closed():
            return {}
        if self._is_on_facade_loop():
            return {}
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self._control.get_kv_capacity(timeout=self._control_timeout), self._loop
            )
            resp = fut.result(self._control_timeout + 1.0)
            return {
                "maxBlocks": int(resp.max_blocks),
                "tokensPerBlock": int(resp.tokens_per_block),
                "maxTokens": int(resp.max_tokens),
                "hostBlocks": int(resp.host_blocks),
            }
        except Exception:
            return {}


EngineGrpcLLM = ServeEngineLLM


def adapt_server(server: _AdaptableServer, facade: ServeEngineLLM) -> None:
    """Adapt OpenAIServer to ServeEngineLLM without touching VisualGen paths (idempotent)."""
    if getattr(server, "_engine_grpc_adapted", False):
        return
    setattr(server, "_engine_grpc_adapted", True)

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

        server.get_server_info = server_info
        routes = app.router.routes
        server_info_routes = [
            route
            for route in list(routes)
            if isinstance(route, APIRoute)
            and route.path == "/server_info"
            and "GET" in route.methods
        ]
        include_in_schema = any(r.include_in_schema for r in server_info_routes)
        server_info_deps = list(server_info_routes[0].dependencies) if server_info_routes else []
        for route in server_info_routes:
            routes.remove(route)
        app.add_api_route(
            "/server_info",
            server_info,
            methods=["GET"],
            include_in_schema=include_in_schema,
            dependencies=server_info_deps,
            response_model=None,
        )

        # OpenAIServer's /start_profile, /stop_profile, and /memory_report handlers catch
        # RuntimeError/Exception and downgrade them to HTTP 500 before FastAPI's exception
        # handlers run. Replace those routes on external-engine frontends so callers receive
        # a clean HTTP 501 NotImplementedError.
        unsupported_routes: dict[tuple[str, str], str] = {
            (
                "POST",
                "/start_profile",
            ): "/start_profile is not supported on external trtllm.engine.v1 frontends",
            (
                "POST",
                "/stop_profile",
            ): "/stop_profile is not supported on external trtllm.engine.v1 frontends",
            (
                "GET",
                "/memory_report",
            ): "/memory_report is not supported on external trtllm.engine.v1 frontends",
        }

        def _make_unsupported_endpoint(message: str) -> Callable[[], Awaitable[Response]]:
            async def _unsupported_endpoint() -> Response:
                return server._create_not_supported_error(message)

            return _unsupported_endpoint

        for (method, path), msg in unsupported_routes.items():
            matched_routes = [
                route
                for route in list(routes)
                if isinstance(route, APIRoute) and route.path == path and method in route.methods
            ]
            if not matched_routes:
                continue
            route_in_schema = any(r.include_in_schema for r in matched_routes)
            route_dependencies = list(matched_routes[0].dependencies)
            for route in matched_routes:
                routes.remove(route)

            app.add_api_route(
                path,
                _make_unsupported_endpoint(msg),
                methods=[method],
                include_in_schema=route_in_schema,
                dependencies=route_dependencies,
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
            elif isinstance(err, EngineRequestError):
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
