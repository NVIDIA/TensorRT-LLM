# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map aggregated LLM / serving request inputs to trtllm.engine.v1.Request."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeGuard

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.disaggregated_params import DisaggregatedParams

from .capabilities import CapabilityCache, param_domain_accepts, prompt_tail_exclusion_reason
from .errors import EngineValidationError
from .handoff import (
    PROMPT_EMBEDS_DTYPE_NAME_TO_PROTO,
    GenerationRequestHandoff,
    apply_context_request_disagg,
    apply_encoder_request_disagg,
    apply_generation_request_disagg,
    encode_disagg_extra,
    encode_prompt_embeds_input,
    encode_signed_encoder_handoff,
)

__all__ = [
    "MappedRequest",
    "RequestMapper",
    "apply_prompt_truncation",
    "perf_metrics_emitted",
    "tokenize_stop_sequences",
]

_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF
_INT32_MIN = -0x80000000
_INT32_MAX = 0x7FFFFFFF

_LOGPROBS_MODE_TO_PROTO: dict[str, int] = {
    "raw": pb.request_pb2.LOGPROBS_MODE_RAW,
    "processed": pb.request_pb2.LOGPROBS_MODE_PROCESSED,
}


@dataclasses.dataclass
class MappedRequest:
    """Mapped trtllm.engine.v1.Request together with frontend-side stop and disagg metadata."""

    request: pb.request_pb2.Request
    # Index-aligned metadata for Frame.stop_index -> stop_reason resolution:
    # each entry is (stop_reason_value: int | str, token_ids: tuple[int, ...])
    stop_sequence_entries: list[tuple[int | str, tuple[int, ...]]] = dataclasses.field(
        default_factory=list
    )
    phase: int = int(pb.common_pb2.PHASE_AGGREGATED)
    disagg_request_id: int | None = None
    handoff_key: tuple[str, int] | None = None


_VALID_REQUEST_PHASES: frozenset[int] = frozenset(
    (
        int(pb.common_pb2.PHASE_AGGREGATED),
        int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        int(pb.common_pb2.PHASE_GENERATION_ONLY),
        int(pb.common_pb2.PHASE_ENCODER_ONLY),
    )
)
_REQ_TYPE_TO_EXPECTED_PHASE: dict[str, int] = {
    "context_and_generation": int(pb.common_pb2.PHASE_AGGREGATED),
    "context_only": int(pb.common_pb2.PHASE_CONTEXT_ONLY),
    "generation_only": int(pb.common_pb2.PHASE_GENERATION_ONLY),
    "encoder_only": int(pb.common_pb2.PHASE_ENCODER_ONLY),
}


def _require_positive_int(val: object, *, name: str, field: str, max_val: int = _UINT32_MAX) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > max_val:
        raise EngineValidationError(
            f"{name} must be an integer in [1, {max_val}], got {val!r}",
            field=field,
        )
    return int(val)


def _coerce_disagg_extra(
    disagg_extra: Mapping[str, object]
    | tuple[str, Mapping[str, object]]
    | pb.common_pb2.TypedExtension
    | None,
    *,
    registered_keys: Mapping[str, Mapping[str, int]] | None = None,
) -> pb.common_pb2.TypedExtension | None:
    """Coerce optional ``disagg_extra`` input into ``common_pb2.TypedExtension``."""
    if disagg_extra is None:
        return None
    if isinstance(disagg_extra, pb.common_pb2.TypedExtension):
        return disagg_extra
    if isinstance(disagg_extra, tuple) and len(disagg_extra) == 2:
        ns, entries = disagg_extra
        if not isinstance(ns, str) or not isinstance(entries, Mapping):
            raise EngineValidationError(
                "disagg_extra tuple must be (ext_namespace: str, entries: Mapping)",
                field="disagg.extra",
            )
        expected = registered_keys.get(ns.strip()) if registered_keys is not None else None
        return encode_disagg_extra(ns, entries, expected_kinds=expected)
    if isinstance(disagg_extra, Mapping):
        ns_obj = disagg_extra.get("namespace")
        entries_obj = disagg_extra.get("entries")
        if (
            set(disagg_extra) == {"namespace", "entries"}
            and isinstance(ns_obj, str)
            and isinstance(entries_obj, Mapping)
        ):
            expected = registered_keys.get(ns_obj.strip()) if registered_keys is not None else None
            return encode_disagg_extra(ns_obj, entries_obj, expected_kinds=expected)
        raise EngineValidationError(
            "disagg_extra mapping must have {'namespace': str, 'entries': Mapping}",
            field="disagg.extra",
        )
    raise EngineValidationError(
        f"Unsupported disagg_extra type: {type(disagg_extra).__name__}",
        field="disagg.extra",
    )


def perf_metrics_emitted(
    sp: object | None, *, default_perf: bool, perf_supported: bool, forced_perf: bool
) -> bool:
    """Return whether a request asks the engine for perf metrics.

    An explicit ``return_perf_metrics`` is always sent; a default (from ``LLM`` args or
    ``default_perf``) only when the engine advertises perf metrics.  Nothing is sent when the
    engine forces perf metrics on but does not support returning them.

    Args:
        sp: Sampling params; ``return_perf_metrics`` and ``_return_perf_metrics_from_llm_args``
            are read when present.
        default_perf: Whether perf metrics are requested by default for this frontend.
        perf_supported: The engine advertises ``metrics.perf``.
        forced_perf: The engine advertises ``metrics.forced_perf``.

    Returns:
        True when the request should set ``output.metrics.perf``.
    """
    sp_perf_flag = bool(getattr(sp, "return_perf_metrics", False)) if sp is not None else False
    from_llm_args = (
        bool(getattr(sp, "_return_perf_metrics_from_llm_args", False)) if sp is not None else False
    )
    if forced_perf and not perf_supported:
        return False
    explicit_perf = sp_perf_flag and not from_llm_args
    defaulted_perf = default_perf or (sp_perf_flag and from_llm_args)
    return explicit_perf or (defaulted_perf and perf_supported)


def apply_prompt_truncation(
    prompt_ids: Sequence[int],
    sampling_params: object | None = None,
) -> list[int]:
    """Apply optional SamplingParams.truncate_prompt_tokens left truncation."""
    ids = [int(t) for t in prompt_ids]
    trunc = (
        getattr(sampling_params, "truncate_prompt_tokens", None)
        if sampling_params is not None
        else None
    )
    if trunc is not None:
        if isinstance(trunc, bool) or not isinstance(trunc, int):
            raise EngineValidationError(
                f"truncate_prompt_tokens must be an int, got {trunc!r}",
                field="truncate_prompt_tokens",
            )
        if trunc > 0 and len(ids) > trunc:
            return ids[-int(trunc) :]
    return ids


def _encode_text_no_special(tokenizer: object, text: str, *, field: str | None = None) -> list[int]:
    """Encode a stop/bad string without special tokens using HF/TRT-LLM tokenizer."""
    if tokenizer is None:
        raise EngineValidationError(f"Tokenizer is required to encode string {text!r}", field=field)

    inner_tok = getattr(tokenizer, "tokenizer", None)
    candidates: list[object] = [tokenizer]
    if inner_tok is not None and inner_tok is not tokenizer:
        candidates.append(inner_tok)

    saw_encode = False
    for cand in candidates:
        encode_fn = getattr(cand, "encode", None)
        if not callable(encode_fn):
            continue
        saw_encode = True
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            try:
                ids = encode_fn(text, bos=False, eos=False)
            except TypeError:
                ids = encode_fn(text)
        if not isinstance(ids, Iterable):
            raise TypeError(f"Tokenizer encode() returned non-iterable {type(ids).__name__}")
        return [int(t) for t in ids]

    if not saw_encode:
        raise TypeError(f"Tokenizer {type(tokenizer).__name__} does not implement encode()")
    raise TypeError(f"Tokenizer {type(tokenizer).__name__} failed to encode {text!r}")


def tokenize_stop_sequences(
    tokenizer: object,
    *,
    stop_token_ids: Sequence[int] | None = None,
    stop_strings: str | Sequence[str] | None = None,
    extra_eos_ids: Sequence[int] | None = None,
    field: str = "stop.sequences",
) -> list[tuple[int | str, tuple[int, ...]]]:
    """Assemble stop sequences in native REQ-45 order."""
    entries: list[tuple[int | str, tuple[int, ...]]] = []
    seen_seqs: set[tuple[int, ...]] = set()

    for tid in stop_token_ids or ():
        tid_i = int(tid)
        if tid_i < 0:
            raise EngineValidationError(
                f"stop_token_ids entry must be non-negative, got {tid_i}",
                field=field,
            )
        seq = (tid_i,)
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            entries.append((tid_i, seq))

    if stop_strings is not None:
        strs = [stop_strings] if isinstance(stop_strings, str) else list(stop_strings)
        seen_strings: set[str] = set()
        for s in strs:
            if not isinstance(s, str) or not s:
                raise EngineValidationError(
                    f"stop strings must be non-empty strings, got {s!r}",
                    field=field,
                )
            if s in seen_strings:
                continue
            seen_strings.add(s)
            ids = tuple(_encode_text_no_special(tokenizer, s, field=field))
            if ids and ids not in seen_seqs:
                seen_seqs.add(ids)
                entries.append((s, ids))

    for tid in extra_eos_ids or ():
        tid_i = int(tid)
        seq = (tid_i,)
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            entries.append((tid_i, seq))

    return entries


def _parse_logit_bias_pair(raw_key: object, raw_val: object, *, source: str) -> tuple[int, float]:
    if isinstance(raw_key, bool) or not isinstance(raw_key, (int, str)):
        raise EngineValidationError(
            f"Invalid {source} token id key: {raw_key!r}",
            field="sampling.logit_bias",
        )
    try:
        tid = int(raw_key)
    except ValueError:
        raise EngineValidationError(
            f"Invalid {source} token id key: {raw_key!r}",
            field="sampling.logit_bias",
        ) from None
    if tid < 0:
        raise EngineValidationError(
            f"{source} token id must be >= 0, got {tid}",
            field="sampling.logit_bias",
        )
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        raise EngineValidationError(
            f"{source}[{tid}] must be a number, got {raw_val!r}",
            field="sampling.logit_bias",
        )
    fval = float(raw_val)
    if not math.isfinite(fval):
        raise EngineValidationError(
            f"{source}[{tid}] must be finite, got {fval!r}",
            field="sampling.logit_bias",
        )
    return tid, fval


def _is_sparse_bias_pair(item: object) -> TypeGuard[Sequence[object]]:
    return isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray))


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _materialize_logit_bias(
    logit_bias: Mapping[object, object] | None,
    embedding_bias: object | None,
) -> list[pb.request_pb2.LogitBias]:
    """Convert sparse/dense embedding_bias and/or HTTP logit_bias to repeated LogitBias."""
    merged: dict[int, float] = {}
    if embedding_bias is not None:
        raw_emb = embedding_bias
        tolist_fn = getattr(raw_emb, "tolist", None)
        if callable(tolist_fn) and not isinstance(raw_emb, (Mapping, Sequence)):
            raw_emb = tolist_fn()
        if isinstance(raw_emb, Mapping):
            for raw_key, raw_val in raw_emb.items():
                tid, fval = _parse_logit_bias_pair(raw_key, raw_val, source="embedding_bias")
                if not (-100.0 <= fval <= 100.0):
                    raise EngineValidationError(
                        f"embedding_bias[{tid}] must be finite in [-100, 100], got {fval!r}",
                        field="sampling.logit_bias",
                    )
                merged[tid] = fval
        elif isinstance(raw_emb, Sequence) and not isinstance(raw_emb, (str, bytes, bytearray)):
            items = list(raw_emb)
            if items and _is_sparse_bias_pair(items[0]):
                for idx, entry in enumerate(items):
                    if not _is_sparse_bias_pair(entry) or len(entry) != 2:
                        raise EngineValidationError(
                            f"Sparse embedding_bias[{idx}] must be a (token_id, bias) pair, "
                            f"got {entry!r}",
                            field="sampling.logit_bias",
                        )
                    tid, fval = _parse_logit_bias_pair(
                        entry[0],
                        entry[1],
                        source="embedding_bias",
                    )
                    if not (-100.0 <= fval <= 100.0):
                        raise EngineValidationError(
                            f"embedding_bias[{tid}] must be finite in [-100, 100], got {fval!r}",
                            field="sampling.logit_bias",
                        )
                    merged[tid] = fval
            else:
                for idx, val in enumerate(items):
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        raise EngineValidationError(
                            f"embedding_bias[{idx}] must be a finite number, got {val!r}",
                            field="sampling.logit_bias",
                        )
                    fval = float(val)
                    if fval != 0.0:
                        if not math.isfinite(fval) or not (-100.0 <= fval <= 100.0):
                            raise EngineValidationError(
                                f"embedding_bias[{idx}] must be finite in [-100, 100], got {fval!r}",
                                field="sampling.logit_bias",
                            )
                        merged[idx] = fval
        else:
            raise EngineValidationError(
                f"Unsupported embedding_bias type: {type(embedding_bias).__name__}",
                field="sampling.logit_bias",
            )

    if logit_bias is not None:
        if not isinstance(logit_bias, Mapping):
            raise EngineValidationError(
                f"logit_bias must be a mapping of token_id to bias, got {type(logit_bias).__name__}",
                field="sampling.logit_bias",
            )
        for raw_key, raw_val in logit_bias.items():
            tid, fval = _parse_logit_bias_pair(raw_key, raw_val, source="logit_bias")
            if not (-100.0 <= fval <= 100.0):
                raise EngineValidationError(
                    f"logit_bias[{tid}] must be finite in [-100, 100], got {fval!r}",
                    field="sampling.logit_bias",
                )
            merged[tid] = fval

    return [
        pb.request_pb2.LogitBias(token_id=tid, bias=bias) for tid, bias in sorted(merged.items())
    ]


class RequestMapper:
    """Maps aggregated LLM / serving parameters to trtllm.engine.v1.Request."""

    def __init__(
        self,
        capabilities: CapabilityCache,
        *,
        tokenizer: object = None,
        default_end_id: int | None = None,
        default_pad_id: int | None = None,
        extra_eos_token_ids: Sequence[int] = (),
        return_perf_metrics_default: bool = False,
        default_phase: int = int(pb.common_pb2.PHASE_AGGREGATED),
    ) -> None:
        self._caps = capabilities
        self._tokenizer = tokenizer
        self._default_end_id = default_end_id
        self._default_pad_id = default_pad_id
        self._extra_eos_token_ids = tuple(int(x) for x in extra_eos_token_ids)
        self._return_perf_metrics_default = bool(return_perf_metrics_default)
        self._default_phase = int(default_phase)

    def _resolve_end_and_pad_id(
        self, sampling_params: object | None, tokenizer: object | None = None
    ) -> tuple[int, int]:
        tok = tokenizer if tokenizer is not None else self._tokenizer
        end_id = getattr(sampling_params, "end_id", None)
        if end_id is None:
            end_id = self._default_end_id
        if end_id is None and tok is not None:
            for cand in (tok, getattr(tok, "tokenizer", None)):
                if cand is None:
                    continue
                tok_eos = getattr(cand, "eos_token_id", None)
                if isinstance(tok_eos, (list, tuple)) and tok_eos:
                    end_id = int(tok_eos[0])
                    break
                if isinstance(tok_eos, int) and not isinstance(tok_eos, bool):
                    end_id = int(tok_eos)
                    break
        if end_id is None and self._caps.capabilities.HasField("model"):
            if self._caps.capabilities.model.eos_token_ids:
                end_id = int(self._caps.capabilities.model.eos_token_ids[0])
        if end_id is None:
            raise EngineValidationError(
                "Cannot materialize required stop.end_id: no end_id or tokenizer eos_token_id available",
                field="stop.end_id",
            )

        pad_id = getattr(sampling_params, "pad_id", None)
        if pad_id is None:
            pad_id = self._default_pad_id
        if pad_id is None and tok is not None:
            for cand in (tok, getattr(tok, "tokenizer", None)):
                if cand is None:
                    continue
                tok_pad = getattr(cand, "pad_token_id", None)
                if isinstance(tok_pad, int) and not isinstance(tok_pad, bool):
                    pad_id = int(tok_pad)
                    break
        if pad_id is None and self._caps.capabilities.HasField("model"):
            if self._caps.capabilities.model.HasField("pad_token_id"):
                pad_id = int(self._caps.capabilities.model.pad_token_id)
        if pad_id is None:
            pad_id = end_id
        return int(end_id), int(pad_id)

    def prepare_request(
        self,
        *,
        handle: int = 0,
        request_id: str = "",
        prompt_token_ids: Sequence[int],
        encoder_input_tokens: Sequence[int] | None = None,
        sampling_params: object | None = None,
        streaming: bool = False,
        lora_request: object | None = None,
        disaggregated_params: object | None = None,
        phase: int | None = None,
        multimodal_input: Mapping[str, object] | None = None,
        prompt_embeds: object | None = None,
        encoded_media_refs: Sequence[object] | None = None,
        signed_encoder_handoff: pb.disagg_pb2.SignedEncoderHandoff | None = None,
        disagg_extra: Mapping[str, object]
        | tuple[str, Mapping[str, object]]
        | pb.common_pb2.TypedExtension
        | None = None,
        prompt_tail_tokens: int | None = None,
        cache_salt: str | None = None,
        kv_cache_retention_config: object | None = None,
        kv_hints: object | None = None,
        conversation_params: object | None = None,
        scheduling_params: object | None = None,
        priority: float | None = None,
        queue_age_us: int | None = None,
        arrival_time_ns: int | None = None,
        trace_headers: Mapping[str, str] | None = None,
        logit_bias: Mapping[object, object] | None = None,
        logits_processor_names: Sequence[str] | None = None,
        tokenizer: object | None = None,
        prompt_adapter_request: object | None = None,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        validate: bool = True,
        max_request_bytes: int = 0,
    ) -> MappedRequest:
        """Synchronously build and validate an aggregated or disaggregated trtllm.engine.v1.Request."""
        if prompt_adapter_request is not None:
            raise EngineValidationError(
                "prompt_adapter_request is deprecated and not supported",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="prompt_adapter_request",
            )
        if disaggregated_params is not None and not isinstance(
            disaggregated_params, DisaggregatedParams
        ):
            raise EngineValidationError(
                "disaggregated_params must be a DisaggregatedParams instance",
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                field="disagg",
            )
        if lora_request is not None:
            raise EngineValidationError(
                "lora_request is not supported on this engine gRPC client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="lora",
            )
        if multimodal_input:
            raise EngineValidationError(
                "multimodal_input is not supported on this engine gRPC client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="mm",
            )
        if kv_cache_retention_config is not None:
            raise EngineValidationError(
                "kv_cache_retention_config is not supported on this engine gRPC client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="kv.retention",
            )
        if kv_hints is not None:
            raise EngineValidationError(
                "kv_hints is not supported on this engine gRPC client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="kv.hints",
            )

        tok = tokenizer if tokenizer is not None else self._tokenizer
        sp = sampling_params

        if sp is not None:
            if getattr(sp, "thinking_token_budget", None) is not None:
                raise EngineValidationError(
                    "thinking_token_budget is not supported on this engine gRPC client",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="thinking_token_budget",
                )
            if getattr(sp, "watermarking", None) is not None:
                raise EngineValidationError(
                    "watermarking is not supported over trtllm.engine.v1",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sampling.watermarking",
                )
            if getattr(sp, "apply_batched_logits_processor", False):
                raise EngineValidationError(
                    "apply_batched_logits_processor is not supported over trtllm.engine.v1",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="apply_batched_logits_processor",
                )
            if getattr(sp, "exclude_input_from_output", True) is False:
                raise EngineValidationError(
                    "exclude_input_from_output=False is not supported over trtllm.engine.v1",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="exclude_input_from_output",
                )
            if getattr(sp, "_decoder_output_token_prefix", None):
                raise EngineValidationError(
                    "_decoder_output_token_prefix is not supported over trtllm.engine.v1",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sampling.decoder_output_token_prefix",
                )
            raw_lp = getattr(sp, "logits_processor", None)
            if raw_lp is not None and not (isinstance(raw_lp, (list, tuple)) and not raw_lp):
                raise EngineValidationError(
                    "Arbitrary Python callable logits_processor is not supported over trtllm.engine.v1",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="logits_processors",
                )

        if not prompt_token_ids:
            raise EngineValidationError("prompt_token_ids must be non-empty", field="prompt_tokens")
        eff_prompt_embeds = prompt_embeds
        if eff_prompt_embeds is None and disaggregated_params is not None:
            eff_prompt_embeds = disaggregated_params.prompt_embeds
        prompt_ids = apply_prompt_truncation(prompt_token_ids, sp)
        was_truncated = len(prompt_ids) != len(prompt_token_ids)
        if eff_prompt_embeds is not None and was_truncated:
            raise EngineValidationError(
                "truncate_prompt_tokens cannot truncate prompts with prompt_embeds",
                field="truncate_prompt_tokens",
            )

        req = pb.request_pb2.Request(
            handle=int(handle),
            request_id=_truncate_utf8(str(request_id), 128),
            prompt_tokens=prompt_ids,
            phase=pb.common_pb2.PHASE_AGGREGATED,
            streaming=bool(streaming),
        )
        if encoder_input_tokens:
            req.encoder_input_tokens.extend(int(t) for t in encoder_input_tokens)
        if queue_age_us is not None:
            if (
                isinstance(queue_age_us, bool)
                or not isinstance(queue_age_us, int)
                or queue_age_us < 0
                or queue_age_us > _UINT64_MAX
            ):
                raise EngineValidationError(
                    f"queue_age_us must be an int in [0, {_UINT64_MAX}], got {queue_age_us!r}",
                    field="queue_age_us",
                )
            req.queue_age_us = int(queue_age_us)
        if arrival_time_ns is not None:
            if (
                isinstance(arrival_time_ns, bool)
                or not isinstance(arrival_time_ns, int)
                or arrival_time_ns < 0
                or arrival_time_ns > _UINT64_MAX
            ):
                raise EngineValidationError(
                    f"arrival_time_ns must be an int in [0, {_UINT64_MAX}], got {arrival_time_ns!r}",
                    field="arrival_time_ns",
                )
            req.arrival_time_ns = int(arrival_time_ns)

        self._fill_sampling(req, sp, logit_bias=logit_bias)
        stop_entries = self._fill_stop(req, sp, tok)
        self._fill_output(
            req,
            sp,
            return_time_breakdown=return_time_breakdown,
            return_decoding_stats=return_decoding_stats,
        )
        if logits_processor_names:
            req.logits_processors.extend(str(name) for name in logits_processor_names)
        self._fill_guided(req, sp)
        self._fill_scheduling(
            req,
            priority=priority,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
        )
        if trace_headers:
            tp = trace_headers.get("traceparent", "")
            ts = trace_headers.get("tracestate", "")
            if isinstance(tp, str) and tp and tp.isascii() and tp.isprintable():
                req.trace.traceparent = tp
                if isinstance(ts, str) and ts and ts.isascii() and ts.isprintable():
                    req.trace.tracestate = ts

        extra_proto = _coerce_disagg_extra(
            disagg_extra, registered_keys=self._caps.registered_disagg_extra_keys
        )
        disagg_request_id, handoff_key, gen_kv = self._fill_disagg(
            req,
            disaggregated_params,
            explicit_phase=None if phase is None else int(phase),
            explicit_queue_age_us=queue_age_us,
            encoded_media_refs=encoded_media_refs,
            signed_encoder_handoff=signed_encoder_handoff,
            disagg_extra=extra_proto,
            prompt_tail_tokens=prompt_tail_tokens,
            has_prompt_embeds=eff_prompt_embeds is not None,
        )
        self._fill_prompt_embeds_and_cache_salt(
            req,
            eff_prompt_embeds=eff_prompt_embeds,
            cache_salt=cache_salt,
            gen_kv=gen_kv,
            was_truncated=was_truncated,
        )

        if validate:
            self._caps.validate_request(req, max_request_bytes=max_request_bytes)
        return MappedRequest(
            request=req,
            stop_sequence_entries=stop_entries,
            phase=int(req.phase),
            disagg_request_id=disagg_request_id,
            handoff_key=handoff_key,
        )

    def _fill_prompt_embeds_and_cache_salt(
        self,
        req: pb.request_pb2.Request,
        *,
        eff_prompt_embeds: object | None,
        cache_salt: str | None,
        gen_kv: pb.disagg_pb2.KvHandoff | None,
        was_truncated: bool = False,
    ) -> None:
        pe_digest: str | None = None
        is_gen_only = int(req.phase) == int(pb.common_pb2.PHASE_GENERATION_ONLY)
        has_signed_pe = gen_kv is not None and gen_kv.HasField("prompt_embeds_identity")
        if has_signed_pe and was_truncated:
            raise EngineValidationError(
                "truncate_prompt_tokens cannot truncate prompts with prompt_embeds",
                field="truncate_prompt_tokens",
            )

        if eff_prompt_embeds is not None:
            from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds

            if not isinstance(eff_prompt_embeds, PromptEmbeds):
                raise EngineValidationError(
                    f"prompt_embeds must be a PromptEmbeds instance, "
                    f"got {type(eff_prompt_embeds).__name__}",
                    field="prompt_embeds",
                )
            if is_gen_only:
                if not has_signed_pe or gen_kv is None:
                    code = (
                        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID
                        if self._caps.supports_disagg_prompt_embeds_handoff
                        else pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG
                    )
                    raise EngineValidationError(
                        "generation_only prompt_embeds requires signed KvHandoff.prompt_embeds_identity",
                        code=code,
                        field="prompt_embeds",
                    )
                pe_id = gen_kv.prompt_embeds_identity
                pe_dtype = PROMPT_EMBEDS_DTYPE_NAME_TO_PROTO.get(str(eff_prompt_embeds.dtype))
                if (
                    str(eff_prompt_embeds.digest) != str(pe_id.digest)
                    or bytes(eff_prompt_embeds.row_digests) != bytes(pe_id.row_digests)
                    or [int(p) for p in eff_prompt_embeds.positions.tolist()]
                    != [int(p) for p in pe_id.positions]
                    or int(eff_prompt_embeds.hidden_size) != int(pe_id.hidden_size)
                    or pe_dtype != int(pe_id.dtype)
                ):
                    raise EngineValidationError(
                        "Mirror prompt_embeds conflicts with signed KvHandoff.prompt_embeds_identity",
                        code=pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
                        field="disagg.handoff",
                    )
            else:
                if eff_prompt_embeds.embeds is None:
                    raise EngineValidationError(
                        "prompt_embeds requires embedding rows on non-generation requests",
                        field="prompt_embeds",
                    )
                req.prompt_embeds.CopyFrom(encode_prompt_embeds_input(eff_prompt_embeds))
                pe_digest = str(eff_prompt_embeds.digest)

        if has_signed_pe and gen_kv is not None:
            pe_digest = str(gen_kv.prompt_embeds_identity.digest)

        if pe_digest is not None:
            if cache_salt is not None or self._caps.supports_cache_salt:
                from tensorrt_llm.inputs.prompt_embeds import prompt_embeds_cache_salt

                eff_cache_salt: str | None = prompt_embeds_cache_salt(
                    str(cache_salt) if cache_salt is not None else None,
                    pe_digest,
                )
                if (
                    has_signed_pe
                    and gen_kv is not None
                    and gen_kv.prompt_embeds_identity.HasField("derived_cache_salt")
                    and eff_cache_salt != gen_kv.prompt_embeds_identity.derived_cache_salt
                ):
                    raise EngineValidationError(
                        "Derived cache_salt mismatches signed KvHandoff.prompt_embeds_identity",
                        code=pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
                        field="kv.cache_salt",
                    )
            else:
                eff_cache_salt = None
        elif cache_salt is not None:
            raw_salt = str(cache_salt)
            if raw_salt.startswith("prompt_embeds."):
                from tensorrt_llm.inputs.prompt_embeds import plain_cache_salt

                eff_cache_salt = plain_cache_salt(raw_salt)
            else:
                eff_cache_salt = raw_salt
        else:
            eff_cache_salt = None

        if eff_cache_salt is not None:
            if len(eff_cache_salt.encode("utf-8")) > 256:
                raise EngineValidationError(
                    "cache_salt must be <= 256 UTF-8 bytes",
                    field="kv.cache_salt",
                )
            req.kv.cache_salt = eff_cache_salt

    def _fill_disagg(
        self,
        req: pb.request_pb2.Request,
        dp: DisaggregatedParams | None,
        *,
        explicit_phase: int | None,
        explicit_queue_age_us: int | None,
        encoded_media_refs: Sequence[object] | None = None,
        signed_encoder_handoff: pb.disagg_pb2.SignedEncoderHandoff | None = None,
        disagg_extra: pb.common_pb2.TypedExtension | None = None,
        prompt_tail_tokens: int | None = None,
        has_prompt_embeds: bool = False,
    ) -> tuple[int | None, tuple[str, int] | None, pb.disagg_pb2.KvHandoff | None]:
        eff_phase = self._default_phase if explicit_phase is None else explicit_phase
        if eff_phase not in _VALID_REQUEST_PHASES:
            raise EngineValidationError(
                f"phase={eff_phase} is not supported",
                code=pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
                field="phase",
            )
        req_type = dp.request_type if dp is not None else None
        if req_type is None:
            if eff_phase == int(pb.common_pb2.PHASE_ENCODER_ONLY):
                req_type = "encoder_only"
            elif explicit_phase in (
                int(pb.common_pb2.PHASE_CONTEXT_ONLY),
                int(pb.common_pb2.PHASE_GENERATION_ONLY),
            ):
                raise EngineValidationError(
                    f"phase={explicit_phase} requires matching disaggregated_params",
                    field="disagg",
                )
        elif explicit_phase is not None:
            expected_phase = _REQ_TYPE_TO_EXPECTED_PHASE.get(req_type)
            if expected_phase is not None and explicit_phase != expected_phase:
                raise EngineValidationError(
                    f"phase={explicit_phase} conflicts with disaggregated_params.request_type={req_type!r}",
                    field="phase",
                )

        if req_type is None or req_type == "context_and_generation":
            signed_enc = encode_signed_encoder_handoff(
                dp,
                encoded_media_refs=encoded_media_refs,
                signed_encoder_handoff=signed_encoder_handoff,
            )
            if signed_enc is not None:
                req.encoder_handoff.CopyFrom(signed_enc)
            if disagg_extra is not None:
                req.disagg.extra.CopyFrom(disagg_extra)
            return None, None, None

        disagg_request_id: int | None = None
        handoff_key: tuple[str, int] | None = None
        gen_kv: pb.disagg_pb2.KvHandoff | None = None

        if req_type == "encoder_only":
            apply_encoder_request_disagg(req, dp, disagg_extra=disagg_extra)
            if req.disagg.HasField("request_id"):
                disagg_request_id = int(req.disagg.request_id)
            signed_enc = encode_signed_encoder_handoff(
                dp,
                encoded_media_refs=encoded_media_refs,
                signed_encoder_handoff=signed_encoder_handoff,
            )
            if signed_enc is not None:
                req.encoder_handoff.CopyFrom(signed_enc)
        elif req_type == "context_only" and dp is not None:
            apply_context_request_disagg(
                req,
                dp,
                encoded_media_refs=encoded_media_refs,
                signed_encoder_handoff=signed_encoder_handoff,
                disagg_extra=disagg_extra,
            )
            if req.disagg.HasField("request_id"):
                disagg_request_id = int(req.disagg.request_id)
                inst_id = self._caps.disagg_instance_id
                if inst_id:
                    handoff_key = (inst_id, disagg_request_id)
        elif req_type == "generation_only" and dp is not None:
            # Forward explicit encoder handoff arguments so CapabilityCache fails closed
            # (never re-encode dp's own E-P mirrors forwarded from context responses).
            if signed_encoder_handoff is not None or encoded_media_refs:
                signed_enc = encode_signed_encoder_handoff(
                    None,
                    encoded_media_refs=encoded_media_refs,
                    signed_encoder_handoff=signed_encoder_handoff,
                )
                if signed_enc is not None:
                    req.encoder_handoff.CopyFrom(signed_enc)
            caps_proto = self._caps.capabilities
            is_benchmark_gen_only = (
                dp.opaque_state is None
                and caps_proto.HasField("disagg")
                and bool(caps_proto.disagg.benchmark_gen_only)
            )
            if is_benchmark_gen_only:
                req.phase = pb.common_pb2.PHASE_GENERATION_ONLY
                req.disagg.SetInParent()
                if dp.disagg_request_id is not None:
                    rid = dp.disagg_request_id
                    if (
                        isinstance(rid, bool)
                        or not isinstance(rid, int)
                        or not (0 <= rid <= _UINT64_MAX)
                    ):
                        raise EngineValidationError(
                            f"disagg_request_id must be uint64, got {rid!r}",
                            field="disagg.request_id",
                        )
                    req.disagg.request_id = rid
                    disagg_request_id = rid
                if disagg_extra is not None:
                    req.disagg.extra.CopyFrom(disagg_extra)
            else:
                max_ho = self._caps.disagg_max_handoff_bytes or None
                gen_handoff: GenerationRequestHandoff = apply_generation_request_disagg(
                    req,
                    dp,
                    prompt_tail_omitted_tokens=0,
                    max_handoff_bytes=max_ho,
                    disagg_extra=disagg_extra,
                )
                gen_kv = gen_handoff.kv_handoff
                disagg_request_id = gen_handoff.disagg_request_id
                if gen_kv.ctx_instance_id:
                    handoff_key = (gen_kv.ctx_instance_id, disagg_request_id)
                if (
                    gen_kv.HasField("expanded_prompt_tokens")
                    and gen_kv.expanded_prompt_tokens.tokens
                ):
                    req.prompt_tokens[:] = [int(t) for t in gen_kv.expanded_prompt_tokens.tokens]
                target_tail: int | None = None
                if prompt_tail_tokens is not None:
                    if (
                        isinstance(prompt_tail_tokens, bool)
                        or not isinstance(prompt_tail_tokens, int)
                        or prompt_tail_tokens < 0
                        or prompt_tail_tokens > _UINT32_MAX
                    ):
                        raise EngineValidationError(
                            f"prompt_tail_tokens must be uint32, got {prompt_tail_tokens!r}",
                            field="disagg.prompt_tail_omitted_tokens",
                        )
                    if prompt_tail_tokens > 0 and len(req.prompt_tokens) > prompt_tail_tokens:
                        target_tail = prompt_tail_tokens
                else:
                    min_tail = self._caps.disagg_min_prompt_tail_tokens
                    if (
                        min_tail > 0
                        and len(req.prompt_tokens) > min_tail
                        and not has_prompt_embeds
                        and prompt_tail_exclusion_reason(req, gen_kv, tail_len=min_tail) is None
                    ):
                        target_tail = min_tail
                if target_tail is not None:
                    omitted = len(req.prompt_tokens) - target_tail
                    req.prompt_tokens[:] = list(req.prompt_tokens[-target_tail:])
                    req.disagg.prompt_tail_omitted_tokens = omitted
        else:
            raise EngineValidationError(
                f"Unsupported disaggregated_params.request_type: {req_type!r}",
                field="disagg",
            )

        if explicit_queue_age_us is None and dp is not None and dp.orig_elapsed_s is not None:
            raw_elapsed = dp.orig_elapsed_s
            if (
                isinstance(raw_elapsed, bool)
                or not isinstance(raw_elapsed, (int, float))
                or not math.isfinite(float(raw_elapsed))
            ):
                raise EngineValidationError(
                    f"orig_elapsed_s must be a finite number, got {raw_elapsed!r}",
                    field="queue_age_us",
                )
            is_gen_first_gen = int(req.phase) == int(pb.common_pb2.PHASE_GENERATION_ONLY) and int(
                req.disagg.schedule_style
            ) == int(pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
            if (
                self._caps.supports_queue_age
                and self._caps.supports_disagg_queue_age
                and not is_gen_first_gen
            ):
                age_us = max(0, min(_UINT64_MAX, int(round(float(raw_elapsed) * 1_000_000))))
                req.queue_age_us = age_us

        return disagg_request_id, handoff_key, gen_kv

    def _fill_sampling(
        self,
        req: pb.request_pb2.Request,
        sp: object | None,
        *,
        logit_bias: Mapping[object, object] | None,
    ) -> None:
        """Populate ``req.sampling`` from ``SamplingParams`` and capability domains.

        Defaulting policy when ``_request_provided_fields`` is recorded (HTTP routes):
        - Parameters explicitly provided by the caller are always forwarded and strictly
          validated against the engine capability domain.
        - HTTP-materialized defaults for omitted ``temperature`` / ``top_p`` are forwarded
          only when the engine declares a supported capability domain accepting that value;
          if the capability field is absent, ``PARAM_DOMAIN_KIND_UNSUPPORTED``, or excludes
          the default value, the wire field is left unset so the engine uses its own default.
        - Other omitted parameters are left unset on the wire.
        """
        proto = req.sampling
        if sp is None:
            proto.num_sequences = 1
            proto.beam_width = 1
            if logit_bias is not None:
                proto.logit_bias.extend(_materialize_logit_bias(logit_bias, None))
            return

        use_beam = bool(getattr(sp, "use_beam_search", False))
        bwa_raw = getattr(sp, "beam_width_array", None)
        provided = getattr(sp, "_request_provided_fields", None)

        n_raw = getattr(sp, "n", 1)
        n = (
            1
            if n_raw is None
            else _require_positive_int(n_raw, name="n", field="sampling.num_sequences")
        )
        best_of_raw = getattr(sp, "best_of", None)
        best_of = (
            n
            if best_of_raw is None
            else _require_positive_int(best_of_raw, name="best_of", field="sampling.num_sequences")
        )
        if best_of < n:
            raise EngineValidationError(
                f"best_of ({best_of}) must be >= n ({n})",
                field="sampling.num_sequences",
            )

        bwa_vals: list[int] = []
        if bwa_raw:
            bwa_vals = [
                _require_positive_int(
                    item,
                    name="sampling.beam_width_array entry",
                    field="sampling.beam_width_array",
                )
                for item in bwa_raw
            ]
            proto.beam_width_array.extend(bwa_vals)

        nrb_raw = getattr(sp, "num_return_beams", None)
        if use_beam:
            proto.use_beam_search = True
            proto.num_sequences = 1
            proto.beam_width = max(best_of, max(bwa_vals, default=1))
            nrb_target = n if (nrb_raw is None and n != best_of) else nrb_raw
        else:
            proto.num_sequences = best_of
            bw_raw = getattr(sp, "beam_width", 1)
            bw_val = (
                1
                if bw_raw is None
                else _require_positive_int(bw_raw, name="beam_width", field="sampling.beam_width")
            )
            proto.beam_width = max(bw_val, max(bwa_vals, default=1)) if bwa_vals else bw_val
            nrb_target = nrb_raw
        if nrb_target is not None:
            proto.num_return_beams = _require_positive_int(
                nrb_target, name="num_return_beams", field="sampling.num_return_beams"
            )

        early_stop_val = getattr(sp, "early_stopping", None)
        if early_stop_val is not None and (provided is None or "early_stopping" in provided):
            if not isinstance(early_stop_val, int):
                raise EngineValidationError(
                    f"sampling.early_stopping must be an int or bool, got {early_stop_val!r}",
                    field="sampling.early_stopping",
                )
            es_int = int(early_stop_val)
            if es_int < _INT32_MIN or es_int > _INT32_MAX:
                raise EngineValidationError(
                    f"sampling.early_stopping must be in [{_INT32_MIN}, {_INT32_MAX}], "
                    f"got {early_stop_val!r}",
                    field="sampling.early_stopping",
                )
            proto.early_stopping = es_int

        sc = (
            self._caps.capabilities.sampling
            if self._caps.capabilities.HasField("sampling")
            else None
        )

        def _should_send(name: str) -> bool:
            val = getattr(sp, name, None)
            if val is None:
                return False
            if provided is not None:
                if name in provided:
                    return True
                # OpenAI/Responses defaults materialize temperature=1.0/top_p=1.0 on SamplingParams
                # even when omitted in the request body; forward them only when the engine declares
                # a supported domain that actually accepts the default value (otherwise leave unset
                # so constrained engines use their own default).
                if name in ("temperature", "top_p") and sc is not None and sc.HasField(name):
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        return False
                    dom = getattr(sc, name)
                    if int(dom.kind) == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
                        return False
                    return param_domain_accepts(f"sampling.{name}", float(val), dom, is_float=True)
                return False
            return True

        for attr in (
            "temperature",
            "top_p",
            "top_p_decay",
            "top_p_min",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "length_penalty",
            "beam_search_diversity_rate",
        ):
            if _should_send(attr):
                val = getattr(sp, attr)
                if isinstance(val, bool) or not math.isfinite(float(val)):
                    raise EngineValidationError(
                        f"sampling.{attr} must be a finite float, got {val!r}",
                        field=f"sampling.{attr}",
                    )
                setattr(proto, attr, float(val))

        for attr in (
            "top_k",
            "top_p_reset_ids",
            "seed",
            "prompt_ignore_length",
            "no_repeat_ngram_size",
        ):
            if _should_send(attr):
                val = getattr(sp, attr)
                if isinstance(val, bool) or not isinstance(val, int):
                    raise EngineValidationError(
                        f"sampling.{attr} must be an int, got {val!r}",
                        field=f"sampling.{attr}",
                    )
                if attr == "prompt_ignore_length":
                    if val <= 0:
                        continue
                    if val > _UINT32_MAX:
                        raise EngineValidationError(
                            f"sampling.prompt_ignore_length must be <= {_UINT32_MAX}, got {val!r}",
                            field="sampling.prompt_ignore_length",
                        )
                elif attr == "seed":
                    if val < 0 or val > _UINT64_MAX:
                        raise EngineValidationError(
                            f"sampling.seed must be in [0, {_UINT64_MAX}], got {val!r}",
                            field="sampling.seed",
                        )
                elif attr in ("top_k", "no_repeat_ngram_size"):
                    if val < 0 or val > _UINT32_MAX:
                        raise EngineValidationError(
                            f"sampling.{attr} must be in [0, {_UINT32_MAX}], got {val!r}",
                            field=f"sampling.{attr}",
                        )
                elif attr == "top_p_reset_ids":
                    if val < _INT32_MIN or val > _INT32_MAX:
                        raise EngineValidationError(
                            f"sampling.top_p_reset_ids must be in [{_INT32_MIN}, {_INT32_MAX}], "
                            f"got {val!r}",
                            field="sampling.top_p_reset_ids",
                        )
                setattr(proto, attr, int(val))

        emb_bias = getattr(sp, "embedding_bias", None)
        biases = _materialize_logit_bias(logit_bias, emb_bias)
        if biases:
            proto.logit_bias.extend(biases)

        lp_requested = (
            getattr(sp, "logprobs", None) is not None
            or getattr(sp, "prompt_logprobs", None) is not None
        )
        lp_mode = getattr(sp, "logprobs_mode", None)
        if lp_requested and lp_mode is not None:
            mode_str = str(getattr(lp_mode, "value", lp_mode)).strip().lower()
            if mode_str:
                if mode_str not in _LOGPROBS_MODE_TO_PROTO:
                    raise EngineValidationError(
                        f"sampling.logprobs_mode={lp_mode!r} is unrecognized "
                        f"(expected one of {sorted(_LOGPROBS_MODE_TO_PROTO)})",
                        field="sampling.logprobs_mode",
                    )
                proto_mode = _LOGPROBS_MODE_TO_PROTO[mode_str]
                cap_modes = (
                    list(self._caps.capabilities.logprobs.modes)
                    if self._caps.capabilities.HasField("logprobs")
                    else []
                )
                explicit_lp_mode = (
                    ("logprobs_mode" in provided)
                    if provided is not None
                    else (proto_mode != pb.request_pb2.LOGPROBS_MODE_RAW)
                )
                if proto_mode in cap_modes or explicit_lp_mode:
                    proto.logprobs_mode = proto_mode

    def _fill_stop(
        self,
        req: pb.request_pb2.Request,
        sp: object | None,
        tokenizer: object,
    ) -> list[tuple[int | str, tuple[int, ...]]]:
        end_id, pad_id = self._resolve_end_and_pad_id(sp, tokenizer)
        stop_proto = req.stop
        stop_proto.end_id = end_id
        stop_proto.pad_id = pad_id

        if sp is not None:
            max_tokens = getattr(sp, "max_tokens", None)
            if max_tokens is not None:
                if (
                    isinstance(max_tokens, bool)
                    or not isinstance(max_tokens, int)
                    or max_tokens < 1
                    or max_tokens > _UINT32_MAX
                ):
                    raise EngineValidationError(
                        f"max_tokens must be in [1, {_UINT32_MAX}], got {max_tokens!r}",
                        field="stop.max_tokens",
                    )
                stop_proto.max_tokens = int(max_tokens)

            min_tokens = getattr(sp, "min_tokens", None)
            if min_tokens is not None:
                if (
                    isinstance(min_tokens, bool)
                    or not isinstance(min_tokens, int)
                    or min_tokens < 0
                    or min_tokens > _UINT32_MAX
                ):
                    raise EngineValidationError(
                        f"min_tokens must be in [0, {_UINT32_MAX}], got {min_tokens!r}",
                        field="stop.min_tokens",
                    )
                if max_tokens is not None and min_tokens > int(max_tokens):
                    raise EngineValidationError(
                        f"min_tokens ({min_tokens}) cannot exceed max_tokens ({int(max_tokens)})",
                        field="stop.min_tokens",
                    )
                if min_tokens > 0:
                    stop_proto.min_tokens = int(min_tokens)

        ignore_eos = bool(getattr(sp, "ignore_eos", False)) if sp is not None else False
        stop_proto.ignore_eos = ignore_eos

        stop_entries: list[tuple[int | str, tuple[int, ...]]] = []
        if not ignore_eos:
            model_eos_set_raw = (
                getattr(sp, "_model_eos_stop_token_ids", None) if sp is not None else None
            )
            model_eos_set: set[int] = (
                {int(x) for x in model_eos_set_raw} if model_eos_set_raw else set()
            )
            raw_stop_ids = getattr(sp, "stop_token_ids", None) if sp is not None else None
            user_stop_ids: list[int] | None = None
            sp_model_extra_eos: list[int] = []
            if raw_stop_ids is not None:
                user_stop_ids = []
                for tid in raw_stop_ids:
                    tid_int = int(tid)
                    if tid_int == end_id:
                        # end_id already goes out as stop.end_id; also listing it in
                        # stop.sequences could report STOP_SEQUENCE where the native
                        # executor reports END_ID.
                        continue
                    if tid_int in model_eos_set:
                        sp_model_extra_eos.append(tid_int)
                    else:
                        user_stop_ids.append(tid_int)
            user_entries = (
                tokenize_stop_sequences(
                    tokenizer,
                    stop_token_ids=user_stop_ids or None,
                    stop_strings=getattr(sp, "stop", None),
                )
                if sp is not None
                else []
            )
            # An explicit end_id (including -1) replaces all model EOS defaults.
            use_model_eos = getattr(sp, "end_id", None) is None or getattr(
                sp, "_uses_model_eos", False
            )
            extra_eos = (
                [x for x in (*self._extra_eos_token_ids, *sp_model_extra_eos) if x != end_id]
                if use_model_eos
                else []
            )
            seen_seqs = {seq for _label, seq in user_entries}
            dedup_extra: list[int] = []
            for tid in extra_eos:
                seq = (int(tid),)
                if seq not in seen_seqs:
                    seen_seqs.add(seq)
                    dedup_extra.append(int(tid))

            if dedup_extra:
                if not self._caps.capabilities.HasField("stop"):
                    dedup_extra = []
                else:
                    max_seq = int(self._caps.capabilities.stop.max_sequences)
                    if max_seq <= 0:
                        dedup_extra = []
                    elif len(user_entries) + len(dedup_extra) > max_seq:
                        raise EngineValidationError(
                            f"stop.sequences has {len(user_entries)} user entries plus "
                            f"{len(dedup_extra)} extra model EOS tokens, exceeding engine "
                            f"max_sequences={max_seq}",
                            field="stop.sequences",
                        )

            stop_entries = list(user_entries)
            for tid in dedup_extra:
                stop_entries.append((int(tid), (int(tid),)))
            for _label, seq in stop_entries:
                stop_proto.sequences.append(pb.common_pb2.TokenSeq(tokens=list(seq)))

        if sp is not None:
            bad_token_ids = getattr(sp, "bad_token_ids", None)
            bad_strs = getattr(sp, "bad", None)
            if bad_token_ids or bad_strs:
                bad_entries = tokenize_stop_sequences(
                    tokenizer,
                    stop_token_ids=bad_token_ids,
                    stop_strings=bad_strs,
                    field="stop.bad_sequences",
                )
                for _label, seq in bad_entries:
                    stop_proto.bad_sequences.append(pb.common_pb2.TokenSeq(tokens=list(seq)))

        return stop_entries

    def _fill_output(
        self,
        req: pb.request_pb2.Request,
        sp: object | None,
        *,
        return_time_breakdown: bool,
        return_decoding_stats: bool,
    ) -> None:
        caps_metrics = (
            self._caps.capabilities.metrics if self._caps.capabilities.HasField("metrics") else None
        )
        emit_perf = perf_metrics_emitted(
            sp,
            default_perf=bool(self._return_perf_metrics_default),
            perf_supported=bool(caps_metrics is not None and caps_metrics.perf),
            forced_perf=bool(caps_metrics is not None and caps_metrics.forced_perf),
        )
        want_tb = bool(return_time_breakdown)
        if sp is None and not (emit_perf or want_tb or return_decoding_stats):
            return

        out = pb.request_pb2.OutputOptions()
        any_set = False
        if sp is not None:
            caps_lp = (
                self._caps.capabilities.logprobs
                if self._caps.capabilities.HasField("logprobs")
                else None
            )
            rank_supported = bool(caps_lp is not None and caps_lp.rank)
            lp = getattr(sp, "logprobs", None)
            plp = getattr(sp, "prompt_logprobs", None)
            lp_simple = bool(getattr(sp, "logprobs_simple_format", False))
            plp_simple = bool(getattr(sp, "prompt_logprobs_simple_format", False))
            explicit_lp_rank = getattr(sp, "logprob_rank", None)
            explicit_plp_rank = getattr(sp, "prompt_logprob_rank", None)

            effective_lp_rank: bool | None = None
            if lp is not None:
                if isinstance(lp, bool) or not isinstance(lp, int) or lp < 0:
                    raise EngineValidationError(
                        f"logprobs must be an integer >= 0, got {lp!r}",
                        field="output.logprobs",
                    )
                out.logprobs = int(lp)
                if explicit_lp_rank is not None:
                    effective_lp_rank = bool(explicit_lp_rank)
                    out.logprob_rank = effective_lp_rank
                elif not rank_supported or (int(lp) == 0 and lp_simple):
                    effective_lp_rank = False
                    out.logprob_rank = False
                else:
                    effective_lp_rank = True
                any_set = True

            if plp is not None:
                if isinstance(plp, bool) or not isinstance(plp, int) or plp < 0:
                    raise EngineValidationError(
                        f"prompt_logprobs must be an integer >= 0, got {plp!r}",
                        field="output.prompt_logprobs",
                    )
                out.prompt_logprobs = int(plp)
                if explicit_plp_rank is not None:
                    want_plp_rank = bool(explicit_plp_rank)
                elif not rank_supported or (int(plp) == 0 and plp_simple):
                    want_plp_rank = False
                else:
                    want_plp_rank = True
                inherited_rank = True if effective_lp_rank is None else effective_lp_rank
                if explicit_plp_rank is not None or want_plp_rank != inherited_rank:
                    out.prompt_logprob_rank = want_plp_rank
                any_set = True

            if (
                bool(getattr(sp, "return_context_logits", False))
                or bool(getattr(sp, "return_generation_logits", False))
                or bool(getattr(sp, "return_encoder_output", False))
                or bool(getattr(sp, "return_routed_experts", False))
                or bool(getattr(sp, "additional_model_outputs", None))
            ):
                raise EngineValidationError(
                    "output tensor delivery is not supported on this engine client",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.tensors",
                )

        if emit_perf or want_tb or return_decoding_stats:
            out.metrics.perf = emit_perf
            out.metrics.time_breakdown = want_tb
            out.metrics.decoding_stats = bool(return_decoding_stats)
            any_set = True

        if any_set:
            req.output.CopyFrom(out)

    def _fill_guided(self, req: pb.request_pb2.Request, sp: object | None) -> None:
        if sp is None:
            return
        gp = getattr(sp, "guided_decoding", None)
        if gp is None:
            return
        chosen: list[tuple[str, object]] = []
        for attr in (
            "json",
            "json_schema",
            "json_object",
            "regex",
            "grammar",
            "ebnf_grammar",
            "structural_tag",
            "choice",
        ):
            val = getattr(gp, attr, None)
            if val is not None and val is not False:
                chosen.append((attr, val))
        if not chosen:
            return
        if len(chosen) > 1:
            raise EngineValidationError(
                f"Only one guided_decoding kind may be set, got {[c[0] for c in chosen]}",
                field="guided",
            )
        kind_name, val = chosen[0]
        if kind_name in ("json", "json_schema"):
            if not isinstance(val, str):
                schema_fn = getattr(val, "model_json_schema", None)
                schema = schema_fn() if callable(schema_fn) else val
                val = json.dumps(schema, sort_keys=True, separators=(",", ":"))
            req.guided.json_schema = val
        elif kind_name == "json_object":
            req.guided.json_object = True
        elif kind_name == "regex":
            req.guided.regex = str(val)
        elif kind_name in ("grammar", "ebnf_grammar"):
            req.guided.ebnf_grammar = str(val)
        elif kind_name == "structural_tag":
            req.guided.structural_tag = str(val)
        elif kind_name == "choice":
            if not isinstance(val, Iterable) or isinstance(val, (str, bytes, bytearray)):
                raise EngineValidationError(
                    f"guided_decoding.choice must be a sequence of strings, got {val!r}",
                    field="guided.choice",
                )
            req.guided.choice.choices.extend(str(c) for c in val)

    def _fill_scheduling(
        self,
        req: pb.request_pb2.Request,
        *,
        priority: float | None,
        scheduling_params: object | None,
        conversation_params: object | None,
    ) -> None:
        sched = pb.request_pb2.SchedulingParams()
        any_set = False
        if priority is not None:
            if isinstance(priority, bool) or not isinstance(priority, (int, float)):
                raise EngineValidationError(
                    f"priority must be a float in [0, 1], got {priority!r}",
                    field="sched.priority",
                )
            fprio = float(priority)
            if not math.isfinite(fprio) or not (0.0 <= fprio <= 1.0):
                raise EngineValidationError(
                    f"priority must be finite in [0, 1], got {priority!r}",
                    field="sched.priority",
                )
            sched.priority = fprio
            any_set = True
        if scheduling_params is not None:
            dp_rank = getattr(scheduling_params, "attention_dp_rank", None)
            if dp_rank is not None:
                if (
                    isinstance(dp_rank, bool)
                    or not isinstance(dp_rank, int)
                    or dp_rank < 0
                    or dp_rank > _UINT32_MAX
                ):
                    raise EngineValidationError(
                        f"attention_dp_rank must be an int in [0, {_UINT32_MAX}], got {dp_rank!r}",
                        field="sched.attention_dp_rank",
                    )
            dp_relax = getattr(scheduling_params, "attention_dp_relax", None)
            if dp_relax is not None and not isinstance(dp_relax, bool):
                raise EngineValidationError(
                    "attention_dp_relax must be a bool", field="sched.attention_dp_relax"
                )
            # Without attention DP, rank 0 and the relax flag have no effect (the
            # native executor ignores them too), so they are left off the wire
            # rather than tripping the engine's dp_targeting capability check.
            omit_dp_fields = (
                dp_rank is None or dp_rank == 0
            ) and self._caps.parallelism.omit_dp_hints
            if not omit_dp_fields:
                if dp_rank is not None:
                    sched.attention_dp_rank = int(dp_rank)
                    any_set = True
                if dp_relax is False or (dp_relax is not None and dp_rank is not None):
                    sched.attention_dp_relax = bool(dp_relax)
                    any_set = True
            hierarchy = getattr(scheduling_params, "agent_hierarchy", None)
            if hierarchy is not None:
                if not isinstance(hierarchy, (list, tuple)):
                    raise EngineValidationError(
                        "agent_hierarchy must be a sequence", field="sched.agent_hierarchy"
                    )
                for node in hierarchy:
                    if (
                        not isinstance(node, (list, tuple))
                        or len(node) != 2
                        or not isinstance(node[0], str)
                        or isinstance(node[1], bool)
                        or not isinstance(node[1], int)
                        or not -(1 << 63) <= node[1] < (1 << 63)
                    ):
                        raise EngineValidationError(
                            "agent_hierarchy entries must be (str, int64) pairs",
                            field="sched.agent_hierarchy",
                        )
                    sched.agent_hierarchy.add(agent_type=node[0], node_id=node[1])
                    any_set = True
            affinity = getattr(scheduling_params, "subagent_affinity_id", None)
            if affinity is not None:
                sched.subagent_affinity_id = str(affinity)
                any_set = True
        if conversation_params is not None:
            cid = getattr(conversation_params, "conversation_id", None)
            if isinstance(conversation_params, str):
                cid = conversation_params
            if cid is not None and not isinstance(cid, str):
                raise EngineValidationError(
                    "conversation_id must be a string", field="sched.conversation_id"
                )
            if cid and self._caps.supports_conversation_id:
                sched.conversation_id = cid
                any_set = True
        if any_set:
            req.sched.CopyFrom(sched)
