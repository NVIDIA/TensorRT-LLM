# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone trtllm.engine.v1 Request -> GenerationRequest mapper for direct rank-0 serving."""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from typing import SupportsIndex

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.disaggregated_params import (
    MIN_GLOBAL_ID,
    DisaggregatedParams,
    DisaggScheduleStyle,
)
from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.executor.logprobs_csr import (
    _coerce_logprob_float,
    _is_scalar_logprob,
    split_logprob_entry,
)
from tensorrt_llm.executor.request import GenerationRequest, LoRARequest
from tensorrt_llm.executor.whisper_suppress import attach_whisper_suppress_tokens
from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams
from tensorrt_llm.scheduling_params import SchedulingParams

__all__ = [
    "MappedDirectRequest",
    "RequestMappingMeta",
    "encode_first_token_logprobs",
    "map_request_bytes",
    "map_request_proto",
]

_WIRE_WORD_PLACEHOLDER = "<trtllm.engine.v1 token sequence>"
_SAMPLING_PARAM_FIELDS = frozenset(f.name for f in dataclasses.fields(SamplingParams))

_LOGPROBS_MODE_MAP: dict[int, str] = {
    pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED: "raw",
    pb.request_pb2.LOGPROBS_MODE_RAW: "raw",
    pb.request_pb2.LOGPROBS_MODE_PROCESSED: "processed",
}

_LORA_FORMAT_MAP: dict[int, str] = {
    pb.common_pb2.LORA_FORMAT_UNSPECIFIED: "hf",
    pb.common_pb2.LORA_FORMAT_HF: "hf",
    pb.common_pb2.LORA_FORMAT_NEMO: "nemo",
}


@dataclasses.dataclass(frozen=True, slots=True)
class RequestMappingMeta:
    """Per-request metadata retained by DirectRuntime for accurate FrameRow assembly."""

    handle: int
    prompt_len: int
    streaming: bool
    is_beam: bool
    num_sequences: int
    requested_max_tokens: int | None
    want_logprobs: bool
    want_cum_logprob: bool
    want_decoding_stats: bool = False
    stop_sequences: tuple[tuple[int, ...], ...] = ()
    phase: int = int(pb.common_pb2.PHASE_AGGREGATED)
    disagg_request_id: int = 0
    schedule_style: int = int(pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED)
    request_digest: bytes = b""


@dataclasses.dataclass(frozen=True, slots=True)
class MappedDirectRequest:
    """Native GenerationRequest (with ``id is None``) paired with direct-runtime metadata."""

    generation_request: GenerationRequest
    meta: RequestMappingMeta


def _decode_json_object(raw: bytes, field_name: str) -> dict[str, object]:
    parsed: object = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must decode to a JSON object, got {type(parsed).__name__}")
    return {str(k): v for k, v in parsed.items()}


def _split_word_sequences(
    raw_seqs: Sequence[pb.common_pb2.TokenSeq], label: str
) -> tuple[list[int] | None, list[list[int]] | None]:
    if not raw_seqs:
        return None, None
    parsed: list[list[int]] = []
    for seq in raw_seqs:
        toks = [int(t) for t in seq.tokens]
        if not toks:
            raise ValueError(f"{label} must not be empty")
        parsed.append(toks)
    if all(len(seq) == 1 for seq in parsed):
        return [seq[0] for seq in parsed], None
    return None, parsed


_SAMPLING_SCALAR_FIELDS = (
    "temperature",
    "top_k",
    "top_p",
    "top_p_decay",
    "top_p_min",
    "top_p_reset_ids",
    "min_p",
    "seed",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "prompt_ignore_length",
    "no_repeat_ngram_size",
    "length_penalty",
    "early_stopping",
    "beam_search_diversity_rate",
    "watermarking",
)
_UNSUPPORTED_TENSOR_FIELDS = (
    "context_logits",
    "generation_logits",
    "encoder_output",
    "routed_experts",
    "additional_generation",
    "additional_context",
)


def _build_sampling_params(
    req: pb.request_pb2.Request, *, vocab_size: int | None = None
) -> tuple[SamplingParams, bool, int]:
    s = req.sampling if req.HasField("sampling") else pb.request_pb2.SamplingParams()
    st = req.stop if req.HasField("stop") else pb.request_pb2.StopParams()
    out = req.output if req.HasField("output") else pb.request_pb2.OutputOptions()
    sp_kwargs: dict[str, object] = {
        f: getattr(s, f) for f in _SAMPLING_SCALAR_FIELDS if s.HasField(f)
    }

    bw = int(s.beam_width) if s.beam_width else 0
    num_sequences = int(s.num_sequences) if s.num_sequences else 1
    bwa = [int(x) for x in s.beam_width_array]
    is_beam = (
        (bool(s.use_beam_search) if s.HasField("use_beam_search") else False) or bw > 1 or bool(bwa)
    )
    if is_beam:
        eff_bw = bw if bw > 0 else (max(bwa) if bwa else 1)
        expected_sequences = int(s.num_return_beams) if s.HasField("num_return_beams") else eff_bw
        sp_kwargs.update(use_beam_search=True, best_of=eff_bw, n=expected_sequences)
    else:
        expected_sequences = num_sequences
        sp_kwargs.update(n=num_sequences, best_of=num_sequences)
    if bwa:
        sp_kwargs["beam_width_array"] = bwa
    sp_kwargs["logprobs_mode"] = _LOGPROBS_MODE_MAP.get(int(s.logprobs_mode), "raw")

    # Stop parameters: keep max_tokens=None when unset; preserve stop tokens for frontend trimming.
    sp_kwargs["max_tokens"] = int(st.max_tokens) if st.HasField("max_tokens") else None
    for name in ("min_tokens", "end_id", "pad_id"):
        if st.HasField(name):
            sp_kwargs[name] = int(getattr(st, name))
    if st.ignore_eos:
        sp_kwargs["ignore_eos"] = True

    stop_token_ids, stop_word_ids = _split_word_sequences(st.sequences, "Stop sequence")
    if stop_token_ids is not None:
        sp_kwargs["stop_token_ids"] = stop_token_ids
    bad_token_ids, bad_word_ids = _split_word_sequences(st.bad_sequences, "Bad word sequence")
    if bad_token_ids is not None:
        sp_kwargs["bad_token_ids"] = bad_token_ids

    logprob_rank = bool(out.logprob_rank) if out.HasField("logprob_rank") else True
    if out.HasField("logprobs"):
        lp_k = int(out.logprobs)
        sp_kwargs["logprobs"] = lp_k
        if lp_k == 0 and not logprob_rank and not is_beam:
            sp_kwargs["logprobs_simple_format"] = True
    if out.HasField("prompt_logprobs"):
        raise ValueError("OutputOptions.prompt_logprobs is not supported on direct rank-0 serving")
    if out.HasField("tensors") and any(getattr(out.tensors, f) for f in _UNSUPPORTED_TENSOR_FIELDS):
        raise ValueError("OutputOptions.tensors is not supported on direct rank-0 serving")
    if out.HasField("metrics") and (
        out.metrics.perf or out.metrics.time_breakdown or out.metrics.decoding_stats
    ):
        sp_kwargs["return_perf_metrics"] = True

    if req.HasField("guided"):
        g = req.guided
        kind = g.WhichOneof("kind")
        if kind == "json_schema":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=g.json_schema)
        elif kind == "json_object":
            if not g.json_object:
                raise ValueError("Guided json_object decoding requires json_object=True")
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json_object=True)
        elif kind == "regex":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=g.regex)
        elif kind == "ebnf_grammar":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(grammar=g.ebnf_grammar)
        elif kind == "structural_tag":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(structural_tag=g.structural_tag)
        elif kind == "choice":
            if not g.choice.choices:
                raise ValueError("Guided choice decoding requires at least one choice")
            pattern = "^(?:" + "|".join(re.escape(str(c)) for c in g.choice.choices) + ")$"
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=pattern)

    for proc_name in req.logits_processors:
        if proc_name != "default_batched":
            raise ValueError(f"Unsupported named logits_processor {proc_name!r} on direct rank-0")
        sp_kwargs["apply_batched_logits_processor"] = True

    sp_kwargs["detokenize"] = False
    sp_kwargs["include_stop_str_in_output"] = True
    filtered = {k: v for k, v in sp_kwargs.items() if k in _SAMPLING_PARAM_FIELDS}
    try:
        sp = SamplingParams(**filtered)
    except ValueError as exc:
        if "TLLM_ALLOW_N_GREEDY_DECODING" not in str(exc):
            raise
        raw_n, raw_best = filtered.get("n", 1), filtered.get("best_of")
        orig_n = raw_n if isinstance(raw_n, int) and not isinstance(raw_n, bool) else 1
        orig_best = (
            raw_best if isinstance(raw_best, int) and not isinstance(raw_best, bool) else orig_n
        )
        if not (orig_n >= 1 and orig_best >= orig_n and orig_best > 1):
            raise
        sp = SamplingParams(**{**filtered, "n": 1, "best_of": 1})
        sp.n, sp.best_of = orig_n, orig_best

    if s.logit_bias:
        sp.embedding_bias = tuple((int(lb.token_id), float(lb.bias)) for lb in s.logit_bias)
    sp._decoder_output_token_prefix = tuple(int(t) for t in s.decoder_output_token_prefix)
    attach_whisper_suppress_tokens(
        sp, st.suppress_token_ids, st.begin_suppress_token_ids, vocab_size=vocab_size
    )
    if stop_word_ids:
        sp.stop = [_WIRE_WORD_PLACEHOLDER] * len(stop_word_ids)
        sp._stop_word_ids = stop_word_ids
    if bad_word_ids:
        sp.bad = [_WIRE_WORD_PLACEHOLDER] * len(bad_word_ids)
        sp._bad_word_ids = bad_word_ids
    return sp, is_beam, expected_sequences


def _build_kv_retention(ret: pb.request_pb2.KvRetention) -> object:
    from tensorrt_llm.bindings.executor import KvCacheRetentionConfig, KvCacheTransferMode

    mode_map = {
        pb.request_pb2.KV_TRANSFER_MODE_DRAM: KvCacheTransferMode.DRAM,
        pb.request_pb2.KV_TRANSFER_MODE_GDS: KvCacheTransferMode.GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: (
            KvCacheTransferMode.POSIX_DEBUG_FALLBACK
        ),
    }
    raw_mode = int(ret.transfer_mode)
    if raw_mode not in mode_map:
        raise ValueError(f"Unsupported KvTransferMode enum value: {raw_mode}")
    ranges = [
        KvCacheRetentionConfig.TokenRangeRetentionConfig(
            token_start=int(tr.token_start),
            token_end=int(tr.token_end) if tr.HasField("token_end") else None,
            priority=int(tr.priority),
            duration_ms=(
                datetime.timedelta(milliseconds=int(tr.duration_ms))
                if tr.HasField("duration_ms")
                else None
            ),
        )
        for tr in ret.ranges
    ]
    return KvCacheRetentionConfig(
        token_range_retention_configs=ranges,
        decode_retention_priority=int(ret.decode_priority),
        decode_duration_ms=(
            datetime.timedelta(milliseconds=int(ret.decode_duration_ms))
            if ret.HasField("decode_duration_ms")
            else None
        ),
        transfer_mode=mode_map[raw_mode],
        directory=ret.directory if ret.HasField("directory") else "",
    )


def _build_kv_hints(hints: pb.request_pb2.KvHints) -> dict[str, object]:
    env_dict: dict[str, object] = (
        _decode_json_object(hints.extra_fields, "kv.hints.extra_fields")
        if hints.HasField("extra_fields")
        else {}
    )
    actions_out: list[dict[str, object]] = []
    for act in hints.actions:
        entry: dict[str, object] = (
            _decode_json_object(act.extra_fields, "kv.hints.actions[].extra_fields")
            if act.HasField("extra_fields")
            else {}
        )
        entry["action_id"] = act.action_id
        entry["action_type"] = act.action_type
        entry["action_version"] = act.action_version
        entry["payload"] = (
            _decode_json_object(act.payload, "kv.hints.actions[].payload") if act.payload else {}
        )
        actions_out.append(entry)
    env_dict["protocol_version"] = hints.protocol_version
    env_dict["message_id"] = hints.message_id
    env_dict["actions"] = actions_out
    return env_dict


def _materialize_token_ids(tokens: Sequence[int]) -> list[int]:
    tolist = getattr(tokens, "tolist", None)
    if callable(tolist):
        converted = tolist()
        if isinstance(converted, list):
            return converted
    return list(tokens)


@dataclasses.dataclass(frozen=True, slots=True)
class _DisaggMappingResult:
    params: DisaggregatedParams
    disagg_request_id: int
    schedule_style: int
    expanded_prompt_tokens: list[int] | None = None
    effective_max_tokens: int | None = None


def _map_schedule_style(style_proto: int) -> DisaggScheduleStyle:
    return (
        DisaggScheduleStyle.GENERATION_FIRST
        if style_proto == int(pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
        else DisaggScheduleStyle.CONTEXT_FIRST
    )


def _decode_prefill_usage(msg: pb.common_pb2.PrefillUsage) -> dict[str, object]:
    prompt_tokens, cached_tokens = int(msg.prompt_tokens), int(msg.cached_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }


def _decode_first_token_logprobs(
    entries: Sequence[pb.disagg_pb2.FirstTokenLogprob],
) -> list[float | dict[int, Logprob]]:
    out: list[float | dict[int, Logprob]] = []
    for entry in entries:
        tok_id, rk = int(entry.token_id), int(entry.rank)
        if not entry.topk and rk == 0:
            out.append(
                {} if (tok_id == -1 and math.isnan(float(entry.logprob))) else float(entry.logprob)
            )
            continue
        sampled_lp = float(entry.logprob)
        for cand in entry.topk:
            if int(cand.token_id) == tok_id:
                sampled_lp = float(cand.logprob)
        decoded: dict[int, Logprob] = {
            tok_id: Logprob(logprob=sampled_lp, rank=rk if rk != 0 else None)
        }
        for pos, cand in enumerate(entry.topk, 1):
            if (cid := int(cand.token_id)) != tok_id:
                decoded[cid] = Logprob(logprob=float(cand.logprob), rank=pos)
        out.append(decoded)
    return out


def _coerce_token_id(key: object) -> int:
    if not isinstance(key, bool) and isinstance(key, (int, str, SupportsIndex)):
        return int(key)
    raise TypeError(f"Unsupported first-token logprob token_id: {type(key).__name__}")


def _parse_optional_rank(lp_obj: object) -> int | None:
    rk_raw: object = getattr(lp_obj, "rank", None)
    if rk_raw is None:
        return None
    if isinstance(rk_raw, bool) or not isinstance(rk_raw, (int, SupportsIndex)):
        raise TypeError(f"Unsupported first-token logprob rank: {type(rk_raw).__name__}")
    return int(rk_raw)


def _pick_first_token_id_from_mapping(entry: Mapping[int | str, object]) -> int:
    """Choose sampled token id when first_gen_tokens is absent (preserving out-of-top-k gap)."""
    ranked: list[tuple[int, float, int]] = []
    unranked: list[tuple[float, int]] = []
    for cid, lp_obj in entry.items():
        cid_i = int(cid)
        lp_val = _coerce_logprob_float(getattr(lp_obj, "logprob", lp_obj))
        rk_val = _parse_optional_rank(lp_obj) or 0
        if rk_val > 0:
            ranked.append((rk_val, -lp_val, cid_i))
        else:
            unranked.append((lp_val, cid_i))
    if ranked:
        ranked.sort()
        if (
            not unranked
            and len(ranked) >= 2
            and [item[0] for item in ranked[:-1]] == list(range(1, len(ranked)))
            and ranked[-1][0] > len(ranked)
        ):
            return ranked[-1][2]
        return ranked[0][2]
    return max(unranked, key=lambda item: (-math.inf if math.isnan(item[0]) else item[0]))[1]


def _validate_first_token_entry_ranks(
    entry: Mapping[int | str, object],
    resolved_id: int,
    topk_cands: Sequence[tuple[int, float]],
) -> None:
    """Raise ValueError if non-target candidate ranks cannot round-trip via TopLogprob."""
    orig_ranks: dict[int, int | None] = {}
    for cid, lp_obj in entry.items():
        cid_i = int(cid)
        rk = _parse_optional_rank(lp_obj)
        orig_ranks[cid_i] = rk
        if cid_i != resolved_id and rk is None:
            raise ValueError("first_gen_log_probs has unranked non-target candidate")
    for position, (cid, _lp) in enumerate(topk_cands, 1):
        if cid != resolved_id and orig_ranks.get(cid) != position:
            raise ValueError("first_gen_log_probs candidate ranks cannot be reconstructed")


def encode_first_token_logprobs(
    entries: Sequence[object], first_gen_tokens: Sequence[int]
) -> list[pb.disagg_pb2.FirstTokenLogprob]:
    """Encode first-token logprob entries (dicts or scalars) into ``FirstTokenLogprob`` protos."""
    out: list[pb.disagg_pb2.FirstTokenLogprob] = []
    for idx, entry in enumerate(entries):
        sampled_id: int | None = int(first_gen_tokens[idx]) if idx < len(first_gen_tokens) else None
        if isinstance(entry, (list, tuple)):
            raise ValueError("first_gen_log_probs nested list/tuple cannot round-trip")
        if _is_scalar_logprob(entry):
            out.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=0 if sampled_id is None else sampled_id,
                    logprob=_coerce_logprob_float(entry),
                    rank=0,
                )
            )
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(f"Unsupported first-token logprob entry: {type(entry).__name__}")
        if not entry:
            out.append(pb.disagg_pb2.FirstTokenLogprob(token_id=-1, logprob=math.nan, rank=0))
            continue
        typed_entry: dict[int | str, object] = {_coerce_token_id(k): v for k, v in entry.items()}
        if sampled_id is None:
            sampled_id = _pick_first_token_id_from_mapping(typed_entry)
        resolved_id, chosen_lp, chosen_rank, topk_cands = split_logprob_entry(
            typed_entry, sampled_id
        )
        _validate_first_token_entry_ranks(typed_entry, resolved_id, topk_cands)
        out.append(
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=resolved_id,
                logprob=chosen_lp,
                rank=int(chosen_rank or 0),
                topk=[pb.disagg_pb2.TopLogprob(token_id=t, logprob=lp) for t, lp in topk_cands],
            )
        )
    return out


def _build_disaggregated_params(
    req: pb.request_pb2.Request, *, vocab_size: int | None = None
) -> _DisaggMappingResult:
    """Build native ``DisaggregatedParams`` from a validated disagg ``Request``."""
    phase = int(req.phase)
    disagg = req.disagg if req.HasField("disagg") else pb.request_pb2.DisaggParams()
    style_proto = int(disagg.schedule_style)
    disagg_req_id = int(disagg.request_id) if disagg.HasField("request_id") else 0
    ctx_usage = (
        _decode_prefill_usage(disagg.prefill_usage) if disagg.HasField("prefill_usage") else None
    )
    orig_elapsed_s = int(req.queue_age_us) / 1_000_000.0 if req.HasField("queue_age_us") else None

    if phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY) or (
        phase == int(pb.common_pb2.PHASE_GENERATION_ONLY) and not disagg.HasField("handoff")
    ):
        is_ctx = phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY)
        first_gen_tokens: list[int] | None = None
        ctx_request_id: int | None = None
        if is_ctx:
            if style_proto == int(pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST):
                if disagg_req_id == 0:
                    raise ValueError(
                        "GENERATION_FIRST context request requires non-zero disagg.request_id"
                    )
            elif disagg_req_id == 0:
                disagg_req_id = MIN_GLOBAL_ID + secrets.randbelow((1 << 63) - MIN_GLOBAL_ID)
        else:
            eff_bw = (
                max(
                    1,
                    int(req.sampling.beam_width),
                    *(int(x) for x in req.sampling.beam_width_array),
                )
                if req.HasField("sampling")
                else 1
            )
            seed_tok = 7 if (vocab_size is None or vocab_size > 7) else 0
            first_gen_tokens = [seed_tok] * eff_bw
            ctx_request_id = disagg_req_id if disagg_req_id != 0 else 1
        return _DisaggMappingResult(
            params=DisaggregatedParams(
                request_type="context_only" if is_ctx else "generation_only",
                first_gen_tokens=first_gen_tokens,
                ctx_request_id=ctx_request_id,
                disagg_request_id=disagg_req_id if is_ctx else (disagg_req_id or None),
                schedule_style=_map_schedule_style(style_proto),
                ctx_usage=None if is_ctx else ctx_usage,
                orig_elapsed_s=orig_elapsed_s,
            ),
            disagg_request_id=disagg_req_id,
            schedule_style=style_proto,
        )
    if phase != int(pb.common_pb2.PHASE_GENERATION_ONLY):
        raise ValueError(f"Unsupported disaggregated Request.phase={phase}")
    if not disagg.handoff.handoff_bytes:
        raise ValueError("GENERATION_ONLY request disagg.handoff requires non-empty handoff_bytes")
    kv = pb.disagg_pb2.KvHandoff()
    kv.ParseFromString(disagg.handoff.handoff_bytes)
    eff_disagg_id = disagg_req_id or int(kv.disagg_request_id)
    eff_style_proto = style_proto or int(kv.schedule_style)
    mm = kv.multimodal if kv.HasField("multimodal") else None
    params = DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=eff_disagg_id or None,
        ctx_request_id=int(kv.ctx_engine_request_id)
        if kv.HasField("ctx_engine_request_id")
        else None,
        ctx_dp_rank=int(kv.ctx_dp_rank) if kv.HasField("ctx_dp_rank") else None,
        ctx_info_endpoint=kv.ctx_endpoint or None,
        opaque_state=bytes(kv.opaque_state) if kv.opaque_state else None,
        first_gen_tokens=list(kv.first_gen_tokens) if kv.first_gen_tokens else None,
        first_gen_log_probs=(
            _decode_first_token_logprobs(kv.first_gen_logprobs) if kv.first_gen_logprobs else None
        ),
        draft_tokens=list(kv.draft_tokens) if kv.draft_tokens else None,
        remote_tail_start=int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None,
        ctx_usage=ctx_usage,
        orig_elapsed_s=orig_elapsed_s,
        multimodal_positions=[int(p) for p in mm.positions] if (mm and mm.positions) else None,
        multimodal_lengths=[int(n) for n in mm.lengths] if (mm and mm.lengths) else None,
        schedule_style=_map_schedule_style(eff_style_proto),
    )
    return _DisaggMappingResult(
        params=params,
        disagg_request_id=eff_disagg_id,
        schedule_style=eff_style_proto,
        expanded_prompt_tokens=(
            [int(t) for t in kv.expanded_prompt_tokens.tokens]
            if (kv.HasField("expanded_prompt_tokens") and kv.expanded_prompt_tokens.tokens)
            else None
        ),
        effective_max_tokens=(
            int(kv.effective_max_tokens.value)
            if (kv.HasField("effective_max_tokens") and kv.effective_max_tokens.value > 0)
            else None
        ),
    )


def map_request_proto(
    req: pb.request_pb2.Request,
    *,
    prompt_tokens_override: Sequence[int] | None = None,
    vocab_size: int | None = None,
    allow_disagg: bool = False,
    request_digest: bytes = b"",
) -> MappedDirectRequest:
    """Convert a validated ``trtllm.engine.v1.Request`` into a native ``GenerationRequest``."""
    if not req.HasField("handle"):
        raise ValueError("Request missing required handle")
    phase = int(req.phase)
    disagg_res: _DisaggMappingResult | None = None
    if phase == int(pb.common_pb2.PHASE_AGGREGATED):
        if req.HasField("disagg"):
            raise ValueError(
                "Disaggregated Request.disagg is not allowed on PHASE_AGGREGATED requests"
            )
    elif allow_disagg and phase in (
        int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        int(pb.common_pb2.PHASE_GENERATION_ONLY),
    ):
        disagg_res = _build_disaggregated_params(req, vocab_size=vocab_size)
    else:
        raise ValueError(
            f"Unsupported Request.phase={phase}; direct rank-0 aggregated mode requires PHASE_AGGREGATED"
        )
    if req.HasField("mm") and (
        req.mm.mode != pb.request_pb2.MULTIMODAL_MODE_NONE or bool(req.mm.ListFields())
    ):
        raise ValueError("Multimodal Request.mm is not supported on direct rank-0 serving")
    if disagg_res is not None and disagg_res.expanded_prompt_tokens is not None:
        prompt_tokens = disagg_res.expanded_prompt_tokens
    elif prompt_tokens_override is not None:
        prompt_tokens = _materialize_token_ids(prompt_tokens_override)
    else:
        prompt_tokens = list(req.prompt_tokens)
    if not prompt_tokens:
        raise ValueError("Request.prompt_tokens must not be empty")

    sp, is_beam, expected_sequences = _build_sampling_params(req, vocab_size=vocab_size)
    eff_max_tokens = disagg_res.effective_max_tokens if disagg_res is not None else None
    if eff_max_tokens is not None:
        sp.max_tokens = eff_max_tokens

    lora_req = (
        LoRARequest(
            lora_name=req.lora.name or f"lora-{req.lora.adapter_id}",
            lora_int_id=int(req.lora.adapter_id),
            lora_path=req.lora.path if req.lora.HasField("path") else "",
            lora_ckpt_source=_LORA_FORMAT_MAP.get(int(req.lora.format), "hf"),
        )
        if req.HasField("lora")
        else None
    )

    sched_params: SchedulingParams | None = None
    conv_params: ConversationParams | None = None
    priority: float | None = None
    if req.HasField("sched"):
        sh = req.sched
        priority = float(sh.priority) if sh.HasField("priority") else None
        sc_kwargs: dict[str, object] = {}
        if sh.HasField("attention_dp_rank"):
            sc_kwargs["attention_dp_rank"] = int(sh.attention_dp_rank)
        if sh.HasField("attention_dp_relax"):
            sc_kwargs["attention_dp_relax"] = bool(sh.attention_dp_relax)
        if sh.agent_hierarchy:
            sc_kwargs["agent_hierarchy"] = [
                (str(n.agent_type), int(n.node_id)) for n in sh.agent_hierarchy
            ]
        if sh.HasField("subagent_affinity_id"):
            sc_kwargs["subagent_affinity_id"] = str(sh.subagent_affinity_id)
        if sc_kwargs:
            sched_params = SchedulingParams(**sc_kwargs)
        if sh.HasField("conversation_id") and sh.conversation_id.strip():
            conv_params = ConversationParams(conversation_id=str(sh.conversation_id))

    kv = req.kv if req.HasField("kv") else None
    req_kwargs: dict[str, object] = {
        "prompt_token_ids": prompt_tokens,
        "sampling_params": sp,
        "encoder_input_token_ids": list(req.encoder_input_tokens) or None,
        "lora_request": lora_req,
        "streaming": bool(req.streaming),
        "kv_cache_retention_config": (
            _build_kv_retention(kv.retention)
            if (kv is not None and kv.HasField("retention"))
            else None
        ),
        "cache_salt": str(kv.cache_salt)
        if (kv is not None and kv.HasField("cache_salt"))
        else None,
        "scheduling_params": sched_params,
        "conversation_params": conv_params,
    }
    if priority is not None:
        req_kwargs["priority"] = priority
    if kv is not None and kv.HasField("hints"):
        req_kwargs["kv_hints"] = _build_kv_hints(kv.hints)
    if disagg_res is not None:
        req_kwargs["disaggregated_params"] = disagg_res.params
    if req.HasField("arrival_time_ns"):
        req_kwargs["arrival_time"] = datetime.timedelta(
            microseconds=int(req.arrival_time_ns) / 1000.0
        )

    gen_req = GenerationRequest(**req_kwargs)
    if eff_max_tokens is not None:
        setattr(gen_req, "_wire_effective_max_tokens", eff_max_tokens)
    if req.HasField("trace"):
        trace_headers = {
            k: v
            for k, v in (
                ("traceparent", req.trace.traceparent),
                ("tracestate", req.trace.tracestate),
            )
            if v
        }
        if trace_headers:
            gen_req.trace_headers = trace_headers

    out_opts = req.output if req.HasField("output") else pb.request_pb2.OutputOptions()
    want_logprobs = out_opts.HasField("logprobs")

    meta = RequestMappingMeta(
        handle=int(req.handle),
        prompt_len=len(prompt_tokens),
        streaming=bool(req.streaming),
        is_beam=is_beam,
        num_sequences=expected_sequences,
        requested_max_tokens=(
            int(req.stop.max_tokens)
            if (req.HasField("stop") and req.stop.HasField("max_tokens"))
            else None
        ),
        want_logprobs=want_logprobs,
        want_cum_logprob=want_logprobs or is_beam or expected_sequences > 1,
        want_decoding_stats=bool(out_opts.HasField("metrics") and out_opts.metrics.decoding_stats),
        stop_sequences=(
            tuple(tuple(int(t) for t in seq.tokens) for seq in req.stop.sequences)
            if (req.HasField("stop") and req.stop.sequences)
            else ()
        ),
        phase=phase,
        disagg_request_id=disagg_res.disagg_request_id if disagg_res is not None else 0,
        schedule_style=(
            disagg_res.schedule_style
            if disagg_res is not None
            else int(pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED)
        ),
        request_digest=request_digest,
    )
    return MappedDirectRequest(generation_request=gen_req, meta=meta)


def map_request_bytes(
    raw: bytes | bytearray | memoryview,
    *,
    prompt_tokens_override: Sequence[int] | None = None,
    vocab_size: int | None = None,
    allow_disagg: bool = False,
    request_digest: bytes = b"",
) -> MappedDirectRequest:
    """Parse serialized ``trtllm.engine.v1.Request`` bytes and map to ``MappedDirectRequest``."""
    raw_bytes = bytes(raw)
    msg = pb.request_pb2.Request()
    msg.ParseFromString(raw_bytes)
    return map_request_proto(
        msg,
        prompt_tokens_override=prompt_tokens_override,
        vocab_size=vocab_size,
        allow_disagg=allow_disagg,
        request_digest=request_digest,
    )
