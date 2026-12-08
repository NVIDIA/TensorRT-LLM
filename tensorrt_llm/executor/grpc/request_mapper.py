# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map trtllm.engine.v1.Request (all top-level fields) to TRT-LLM request objects.

Works cleanly in both full TRT-LLM GPU/PyTorch environments and lightweight CPU unit-test
environments where torch / numpy / C++ bindings are absent (using duck-typed containers
or lazy imports).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Literal, Protocol, TypedDict

from google.protobuf.message import Message as ProtoMessage
from typing_extensions import Unpack

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .blob_store import DEFAULT_SESSION_BLOB_QUOTA_BYTES, BlobStore
from .capabilities import (
    _derive_effective_max_tokens,
    _normalize_optional_dir,
    _resolve_allowed_deliveries,
    _validate_client_shm_name,
    _validate_contained_directory,
    _validate_mm_io_flat_keys,
)

logger = logging.getLogger(__name__)

_DISAGG_REQUEST_ID_MIN = 1 << 40
_DISAGG_REQUEST_ID_LIMIT = 1 << 63

_LORA_FORMAT_TO_STR: dict[int, str] = {
    pb.common_pb2.LORA_FORMAT_UNSPECIFIED: "hf",
    pb.common_pb2.LORA_FORMAT_HF: "hf",
    pb.common_pb2.LORA_FORMAT_NEMO: "nemo",
}

_MODALITY_ENUM_TO_NAME: dict[int, str] = {
    pb.common_pb2.MODALITY_IMAGE: "image",
    pb.common_pb2.MODALITY_VIDEO: "video",
    pb.common_pb2.MODALITY_AUDIO: "audio",
}

_VALID_KV_TRANSFER_MODES: frozenset[int] = frozenset(
    {
        pb.request_pb2.KV_TRANSFER_MODE_DRAM,
        pb.request_pb2.KV_TRANSFER_MODE_GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
    }
)

_BATCHED_LOGITS_PROCESSOR_NAMES: frozenset[str] = frozenset({"default", "default_batched"})

_SamplingFloatField = Literal[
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
]

_SamplingIntField = Literal[
    "top_k",
    "top_p_reset_ids",
    "seed",
    "prompt_ignore_length",
    "no_repeat_ngram_size",
    "early_stopping",
]

_SAMPLING_FLOAT_FIELDS: tuple[_SamplingFloatField, ...] = (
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
)

_SAMPLING_INT_FIELDS: tuple[_SamplingIntField, ...] = (
    "top_k",
    "top_p_reset_ids",
    "seed",
    "prompt_ignore_length",
    "no_repeat_ngram_size",
    "early_stopping",
)


class _HasMaxTokens(Protocol):
    max_tokens: int


class _TokenRangeRetentionEntry(TypedDict):
    token_start: int
    token_end: int | None
    priority: int
    duration_ms: int | None


class _SamplingParamsKwargs(TypedDict, total=False):
    max_tokens: int
    min_tokens: int | None
    end_id: int | None
    pad_id: int | None
    ignore_eos: bool
    n: int
    best_of: int | None
    use_beam_search: bool
    beam_width_array: list[int] | None
    temperature: float | None
    top_k: int | None
    top_p: float | None
    top_p_decay: float | None
    top_p_min: float | None
    top_p_reset_ids: int | None
    min_p: float | None
    seed: int | None
    repetition_penalty: float | None
    presence_penalty: float | None
    frequency_penalty: float | None
    prompt_ignore_length: int | None
    no_repeat_ngram_size: int | None
    length_penalty: float | None
    early_stopping: int | None
    beam_search_diversity_rate: float | None
    embedding_bias: object
    logit_bias_sparse: dict[int, float] | None
    logprobs_mode: str
    logprobs: int | None
    prompt_logprobs: int | None
    logprobs_simple_format: bool
    prompt_logprobs_simple_format: bool
    return_context_logits: bool
    return_generation_logits: bool
    return_encoder_output: bool
    return_routed_experts: bool
    return_perf_metrics: bool
    additional_model_outputs: list[str] | None
    guided_decoding: object
    logits_processor: object
    apply_batched_logits_processor: bool
    registered_logits_processors: list[str]
    include_stop_str_in_output: bool
    detokenize: bool
    add_special_tokens: bool
    stop: list[str] | None
    bad: list[str] | None
    _stop_word_ids: list[list[int]] | None
    _bad_word_ids: list[list[int]] | None
    _explicit_stop_word_ids: list[list[int]] | None
    _explicit_bad_word_ids: list[list[int]] | None
    stop_token_ids: list[int] | None
    bad_token_ids: list[int] | None


class _DisaggregatedParamsKwargs(TypedDict, total=False):
    request_type: str | None
    first_gen_tokens: list[int] | None
    first_gen_log_probs: list[float | dict[int, dict[str, object]]] | None
    first_gen_logits: list[object] | None
    ctx_request_id: int | None
    opaque_state: bytes | None
    draft_tokens: list[int] | None
    disagg_request_id: int | None
    ctx_dp_rank: int | None
    ctx_info_endpoint: str | None
    schedule_style: int | None
    ctx_usage: dict[str, object] | None
    remote_tail_start: int | None
    multimodal_positions: list[int] | None
    multimodal_lengths: list[int] | None
    mrope_position_ids_handle: object
    mrope_position_deltas_handle: object
    orig_elapsed_s: float | None
    engine_state: bytes | None


def _opt_int(msg: ProtoMessage, field: str) -> int | None:
    return int(getattr(msg, field)) if msg.HasField(field) else None


def _opt_str(msg: ProtoMessage, field: str) -> str | None:
    return str(getattr(msg, field)) if msg.HasField(field) else None


def _opt_bool(msg: ProtoMessage, field: str, default: bool) -> bool:
    return bool(getattr(msg, field)) if msg.HasField(field) else default


def _split_token_sequences(
    sequences: Sequence[Sequence[int]],
) -> tuple[list[int], list[list[int]]]:
    single = [s[0] for s in sequences if len(s) == 1]
    multi = [list(s) for s in sequences if len(s) > 1]
    return single, multi


def _is_beam_search_request(req: ProtoMessage) -> bool:
    if not req.HasField("sampling"):
        return False
    s = req.sampling
    raw_bw = int(s.beam_width) if s.beam_width > 0 else 0
    explicit_beam = _opt_bool(s, "use_beam_search", False)
    return explicit_beam or raw_bw > 1 or bool(s.beam_width_array)


def _is_batched_logits_processor(proc: object) -> bool:
    try:
        from tensorrt_llm.sampling_params import BatchedLogitsProcessor
    except (ImportError, ModuleNotFoundError):
        return False
    return isinstance(proc, BatchedLogitsProcessor)


def _tensor_to_shared_handle(tensor: object) -> object:
    """Wrap a torch.Tensor as a SharedTensorContainer handle dict when available."""
    try:
        import torch

        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    except (ImportError, ModuleNotFoundError):
        return tensor
    if not isinstance(tensor, torch.Tensor):
        return tensor
    return SharedTensorContainer.from_tensor(tensor).dump_to_dict()


def _release_shared_handle_if_needed(handle: object) -> None:
    if not isinstance(handle, dict) or "method_key" not in handle:
        return
    try:
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

        SharedTensorContainer.release_dict(handle)
    except Exception:
        logger.debug("Failed to release temporary SharedTensorContainer handle", exc_info=True)


def _open_cuda_ipc_ref(
    ref: ProtoMessage,
    *,
    max_bytes: int | None,
    target_device: int | None = None,
    timeout_s: float | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> object:
    if timeout_s is None:
        return wire_codec.open_cuda_ipc_ref(
            ref,
            max_bytes=max_bytes,
            target_device=target_device,
            deadline=deadline,
            cancel_event=cancel_event,
        )
    return wire_codec.open_cuda_ipc_ref(
        ref,
        max_bytes=max_bytes,
        target_device=target_device,
        timeout_s=timeout_s,
        deadline=deadline,
        cancel_event=cancel_event,
    )


def _call_open_cuda_ipc_ref(
    ref: ProtoMessage,
    *,
    max_bytes: int | None,
    target_device: int | None = None,
    timeout_s: float | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> object:
    """Invoke ``_open_cuda_ipc_ref`` with fast-fail cancel/deadline checks.

    Passes extended CUDA IPC kwargs directly when ``_open_cuda_ipc_ref`` is the default
    implementation or when any extended kwarg is non-None; preserves ``max_bytes``-only
    calls for legacy test monkeypatches when all extended kwargs are None.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise wire_codec.CudaIpcCancelledError("CUDA IPC wait cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise wire_codec.CudaIpcTimeoutError(
            "Timed out waiting for peer CUDA IPC event to complete"
        )
    if (
        _open_cuda_ipc_ref is _DEFAULT_OPEN_CUDA_IPC_REF
        or target_device is not None
        or timeout_s is not None
        or deadline is not None
        or cancel_event is not None
    ):
        return _open_cuda_ipc_ref(
            ref,
            max_bytes=max_bytes,
            target_device=target_device,
            timeout_s=timeout_s,
            deadline=deadline,
            cancel_event=cancel_event,
        )
    return _open_cuda_ipc_ref(ref, max_bytes=max_bytes)


_DEFAULT_OPEN_CUDA_IPC_REF = _open_cuda_ipc_ref


@dataclasses.dataclass
class MappedSamplingParams:
    """Fallback SamplingParams container used when tensorrt_llm.sampling_params cannot be imported."""

    max_tokens: int = 32
    min_tokens: int | None = None
    end_id: int | None = None
    _original_end_id: int | None = dataclasses.field(default=None, init=False, repr=False)
    pad_id: int | None = None
    ignore_eos: bool = False
    n: int = 1
    best_of: int | None = None
    use_beam_search: bool = False
    beam_width_array: list[int] | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    top_p_decay: float | None = None
    top_p_min: float | None = None
    top_p_reset_ids: int | None = None
    min_p: float | None = None
    seed: int | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    prompt_ignore_length: int | None = None
    no_repeat_ngram_size: int | None = None
    length_penalty: float | None = None
    early_stopping: int | None = None
    beam_search_diversity_rate: float | None = None
    embedding_bias: object = None
    logit_bias_sparse: dict[int, float] | None = None
    logprobs_mode: str = "raw"
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    logprobs_simple_format: bool = False
    prompt_logprobs_simple_format: bool = False
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_routed_experts: bool = False
    return_perf_metrics: bool = False
    additional_model_outputs: list[str] | None = None
    guided_decoding: object = None
    logits_processor: object = None
    apply_batched_logits_processor: bool = False
    registered_logits_processors: list[str] = dataclasses.field(default_factory=list)
    include_stop_str_in_output: bool = True
    detokenize: bool = False
    add_special_tokens: bool = False
    stop: list[str] | None = None
    bad: list[str] | None = None
    _stop_word_ids: list[list[int]] | None = None
    _bad_word_ids: list[list[int]] | None = None
    _explicit_stop_word_ids: list[list[int]] | None = None
    _explicit_bad_word_ids: list[list[int]] | None = None
    stop_token_ids: list[int] | None = None
    bad_token_ids: list[int] | None = None
    _request_provided_fields: frozenset[str] | None = None

    def _set_request_provided_fields(self, field_names: Iterable[str]) -> None:
        self._request_provided_fields = frozenset(field_names)

    def _get_bad_words(self) -> list[list[int]]:
        words: list[list[int]] = []
        if self.bad_token_ids:
            words.extend([i] for i in self.bad_token_ids)
        if self.bad is not None and self._bad_word_ids:
            words.extend(list(seq) for seq in self._bad_word_ids)
        if self._explicit_bad_word_ids:
            words.extend(list(seq) for seq in self._explicit_bad_word_ids)
        return words

    def _get_stop_words(self) -> list[list[int]]:
        words: list[list[int]] = []
        if self.stop_token_ids:
            words.extend([i] for i in self.stop_token_ids)
        if self.stop is not None and self._stop_word_ids:
            words.extend(list(seq) for seq in self._stop_word_ids)
        if self._explicit_stop_word_ids:
            words.extend(list(seq) for seq in self._explicit_stop_word_ids)
        return words


@dataclasses.dataclass
class MappedGuidedDecoding:
    """Fallback GuidedDecodingParams container."""

    json: str | None = None
    json_object: bool = False
    regex: str | None = None
    grammar: str | None = None
    structural_tag: str | None = None
    choice: list[str] | None = None


@dataclasses.dataclass
class MappedDisaggregatedParams:
    """Fallback DisaggregatedParams container."""

    request_type: str | None = None
    first_gen_tokens: list[int] | None = None
    first_gen_log_probs: Sequence[object] | None = None
    first_gen_logits: list[object] | None = None
    ctx_request_id: int | None = None
    opaque_state: bytes | None = None
    draft_tokens: list[int] | None = None
    disagg_request_id: int | None = None
    ctx_dp_rank: int | None = None
    ctx_info_endpoint: str | None = None
    schedule_style: int | None = None
    ctx_usage: dict[str, object] | None = None
    remote_tail_start: int | None = None
    multimodal_positions: list[int] | None = None
    multimodal_lengths: list[int] | None = None
    mrope_position_ids_handle: object = None
    mrope_position_deltas_handle: object = None
    orig_elapsed_s: float | None = None
    engine_state: bytes | None = None


@dataclasses.dataclass
class MappedLoraRequest:
    """Fallback LoRARequest container."""

    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    lora_ckpt_source: str = "hf"


@dataclasses.dataclass
class MappedSchedulingParams:
    """Fallback SchedulingParams container."""

    attention_dp_rank: int | None = None
    attention_dp_relax: bool = True
    agent_hierarchy: list[tuple[str, int]] | None = None
    subagent_affinity_id: str | None = None


@dataclasses.dataclass
class MappedConversationParams:
    """Fallback ConversationParams container."""

    conversation_id: str


@dataclasses.dataclass
class MappedKvRetentionConfig:
    """Fallback KvCacheRetentionConfig container."""

    token_range_retention_configs: list[dict[str, object]] = dataclasses.field(default_factory=list)
    decode_retention_priority: int = 35
    decode_duration_ms: int | None = None
    transfer_mode: int = 0
    directory: str | None = None


@dataclasses.dataclass
class MappedMultimodalInput:
    """Decoded multimodal input for MEDIA or PREPROCESSED mode."""

    mode: int
    media_items: list[dict[str, object]] = dataclasses.field(default_factory=list)
    io_options: dict[str, object] = dataclasses.field(default_factory=dict)
    processor_options: dict[str, object] = dataclasses.field(default_factory=dict)
    items: list[dict[str, object]] = dataclasses.field(default_factory=list)
    model_inputs: dict[str, object] = dataclasses.field(default_factory=dict)
    embeddings: dict[int, object] = dataclasses.field(default_factory=dict)
    item_metadata: dict[str, object] | None = None


@dataclasses.dataclass
class MappedRequest:
    """Complete engine-side representation mapped from ``request_pb2.Request``."""

    handle: int
    request_id: str
    prompt_tokens: list[int]
    encoder_input_tokens: list[int] | None
    phase: int
    streaming: bool
    queue_age_us: int | None
    sampling_params: object
    effective_max_tokens: int
    max_tokens_clamped: bool
    stop_sequences: list[list[int]]
    bad_sequences: list[list[int]]
    end_id: int
    pad_id: int
    ignore_eos: bool
    arrival_time_ns: int | None = None
    disaggregated_params: object | None = None
    lora_request: object | None = None
    scheduling_params: object | None = None
    conversation_params: object | None = None
    priority: float = 0.5
    cache_salt: str | None = None
    kv_cache_retention_config: object | None = None
    kv_hints: object | None = None
    trace_headers: dict[str, str] | None = None
    multimodal_input: MappedMultimodalInput | None = None
    registered_logits_processors: list[str] = dataclasses.field(default_factory=list)
    want_logprobs: int | None = None
    want_logprob_rank: bool = True
    want_prompt_logprobs: int | None = None
    want_prompt_logprob_rank: bool = True
    want_context_logits: bool = False
    want_generation_logits: bool = False
    want_encoder_output: bool = False
    want_routed_experts: bool = False
    want_additional_context: list[str] = dataclasses.field(default_factory=list)
    want_additional_generation: list[str] = dataclasses.field(default_factory=list)
    want_perf: bool = False
    want_time_breakdown: bool = False
    want_decoding_stats: bool = False
    return_expanded_prompt: bool = False
    num_sequences: int = 1
    beam_width: int = 1
    num_return_beams: int = 1
    use_beam_search: bool = False
    parsed_handoff: ProtoMessage | None = None
    recompute_effective_max_tokens: bool = False
    requested_max_tokens: int | None = None
    max_seq_len: int = 0
    cp_size_for_max_seq_len: int = 1


def _try_make_native_sampling_params(
    *,
    original_end_id: int | None = None,
    **kwargs: Unpack[_SamplingParamsKwargs],
) -> _HasMaxTokens:
    """Construct native tensorrt_llm.sampling_params.SamplingParams when available, else fallback."""
    try:
        from tensorrt_llm.sampling_params import LogprobMode, SamplingParams
    except (ImportError, ModuleNotFoundError):
        sp_fb = MappedSamplingParams(**kwargs)
        if original_end_id is not None:
            sp_fb._original_end_id = original_end_id
        return sp_fb

    native_kw: dict[str, object] = dict(kwargs)
    stop_seqs = native_kw.pop("_explicit_stop_word_ids", None)
    bad_seqs = native_kw.pop("_explicit_bad_word_ids", None)
    native_kw.pop("logit_bias_sparse", None)
    native_kw.pop("registered_logits_processors", None)
    mode_str = native_kw.get("logprobs_mode", "raw")
    native_kw["logprobs_mode"] = (
        LogprobMode.PROCESSED if mode_str == "processed" else LogprobMode.RAW
    )
    sp_ctor: Callable[..., object] = SamplingParams
    sp = sp_ctor(**native_kw)
    assert isinstance(sp, SamplingParams)
    if original_end_id is not None:
        sp._original_end_id = original_end_id
    if isinstance(stop_seqs, list) and stop_seqs:
        sp._explicit_stop_word_ids = stop_seqs
    if isinstance(bad_seqs, list) and bad_seqs:
        sp._explicit_bad_word_ids = bad_seqs
    return sp


def _try_make_guided_params(guided_pb: ProtoMessage) -> object:
    oneof = guided_pb.WhichOneof("kind")
    if oneof is None:
        return None
    json_schema: str | None = None
    json_object = False
    regex: str | None = None
    grammar: str | None = None
    structural_tag: str | None = None
    choices: list[str] | None = None

    if oneof == "json_schema":
        json_schema = str(guided_pb.json_schema)
    elif oneof == "json_object":
        json_object = bool(guided_pb.json_object)
    elif oneof == "regex":
        regex = str(guided_pb.regex)
    elif oneof == "ebnf_grammar":
        grammar = str(guided_pb.ebnf_grammar)
    elif oneof == "structural_tag":
        structural_tag = str(guided_pb.structural_tag)
    elif oneof == "choice":
        # Convert choice list to anchored regex when native GuidedDecodingParams has no choice field.
        choices = list(guided_pb.choice.choices)
        escaped = "|".join(re.escape(c) for c in choices)
        regex = f"^({escaped})$"

    try:
        from tensorrt_llm.sampling_params import GuidedDecodingParams
    except (ImportError, ModuleNotFoundError):
        return MappedGuidedDecoding(
            json=json_schema,
            json_object=json_object,
            regex=regex,
            grammar=grammar,
            structural_tag=structural_tag,
            choice=choices,
        )
    return GuidedDecodingParams(
        json=json_schema,
        json_object=json_object,
        regex=regex,
        grammar=grammar,
        structural_tag=structural_tag,
    )


def _try_make_lora_request(
    lora_pb: ProtoMessage,
    *,
    lora_registry: object | None = None,
) -> object:
    adapter_id = int(lora_pb.adapter_id)
    name = str(lora_pb.name)
    path = str(lora_pb.path) if lora_pb.HasField("path") else ""
    fmt = _LORA_FORMAT_TO_STR.get(int(lora_pb.format), "hf")
    if not path and lora_registry is not None:
        get_adapter = getattr(lora_registry, "get_adapter", None)
        info = get_adapter(adapter_id) if callable(get_adapter) else None
        if info is not None:
            path = str(info.path)
            if not name:
                name = str(info.name)
            if lora_pb.format == pb.common_pb2.LORA_FORMAT_UNSPECIFIED:
                fmt = _LORA_FORMAT_TO_STR.get(int(info.format), "hf")
    if not name:
        name = f"lora-{adapter_id}"
    try:
        from tensorrt_llm.executor.request import LoRARequest
    except (ImportError, ModuleNotFoundError):
        return MappedLoraRequest(
            lora_name=name,
            lora_int_id=adapter_id,
            lora_path=path,
            lora_ckpt_source=fmt,
        )
    return LoRARequest(
        lora_name=name,
        lora_int_id=adapter_id,
        lora_path=path,
        lora_ckpt_source=fmt,
    )


def _build_embedding_bias(
    entries: Sequence[ProtoMessage],
    vocab_size: int = 0,
) -> tuple[tuple[tuple[int, float], ...] | None, dict[int, float]]:
    """Build sparse ``EmbeddingBias`` (sorted ``(token_id, bias)`` pairs) without dense tensors."""
    del vocab_size
    sparse = {int(e.token_id): float(e.bias) for e in entries}
    if not sparse:
        return None, {}
    embedding_bias = tuple(sorted(sparse.items(), key=lambda item: item[0]))
    return embedding_bias, sparse


def _try_make_scheduling_params(sc_pb: ProtoMessage) -> object | None:
    dp_rank = _opt_int(sc_pb, "attention_dp_rank")
    dp_relax = _opt_bool(sc_pb, "attention_dp_relax", True)
    hierarchy = (
        [(n.agent_type, int(n.node_id)) for n in sc_pb.agent_hierarchy]
        if sc_pb.agent_hierarchy
        else None
    )
    affinity = _opt_str(sc_pb, "subagent_affinity_id")
    if (
        dp_rank is None
        and not sc_pb.HasField("attention_dp_relax")
        and hierarchy is None
        and affinity is None
    ):
        return None
    try:
        from tensorrt_llm.scheduling_params import SchedulingParams
    except (ImportError, ModuleNotFoundError):
        return MappedSchedulingParams(
            attention_dp_rank=dp_rank,
            attention_dp_relax=dp_relax,
            agent_hierarchy=hierarchy,
            subagent_affinity_id=affinity,
        )
    return SchedulingParams(
        attention_dp_rank=dp_rank,
        attention_dp_relax=dp_relax,
        agent_hierarchy=hierarchy,
        subagent_affinity_id=affinity,
    )


def _try_make_conversation_params(sc_pb: ProtoMessage) -> object | None:
    cid = _opt_str(sc_pb, "conversation_id")
    if cid is None:
        return None
    try:
        from tensorrt_llm.conversation_params import ConversationParams
    except (ImportError, ModuleNotFoundError):
        return MappedConversationParams(conversation_id=cid)
    return ConversationParams(conversation_id=cid)


def _try_make_kv_retention(
    ret_pb: ProtoMessage,
    *,
    allowed_kv_offload_dir: str | None = None,
) -> object:
    ranges_list: list[_TokenRangeRetentionEntry] = [
        {
            "token_start": int(r.token_start),
            "token_end": _opt_int(r, "token_end"),
            "priority": int(r.priority),
            "duration_ms": _opt_int(r, "duration_ms"),
        }
        for r in ret_pb.ranges
    ]
    decode_priority = int(ret_pb.decode_priority)
    decode_duration_ms = _opt_int(ret_pb, "decode_duration_ms")
    transfer_mode = int(ret_pb.transfer_mode)
    if transfer_mode not in _VALID_KV_TRANSFER_MODES:
        raise ValueError(f"Unsupported kv.retention.transfer_mode enum value: {transfer_mode}")
    effective_allowed_dir = _normalize_optional_dir(allowed_kv_offload_dir)
    raw_directory = _opt_str(ret_pb, "directory")
    directory: str | None = raw_directory if raw_directory else None
    if transfer_mode in (
        pb.request_pb2.KV_TRANSFER_MODE_GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
    ):
        if not effective_allowed_dir:
            raise ValueError(
                f"kv.retention.transfer_mode={transfer_mode} is not allowed unless "
                "allowed_kv_offload_dir is configured"
            )
        if not directory or not directory.strip():
            raise ValueError("kv.retention.directory is required for disk/GDS transfer_mode")
    if directory is not None:
        resolved_dir, dir_err = _validate_contained_directory(
            directory,
            effective_allowed_dir,
            field_label="kv.retention.directory",
            config_label="allowed_kv_offload_dir",
        )
        if dir_err is not None or resolved_dir is None:
            raise ValueError(dir_err or "kv.retention.directory is invalid")
        directory = resolved_dir
    try:
        from datetime import timedelta

        from tensorrt_llm.bindings import executor as tllme
    except (ImportError, ModuleNotFoundError):
        return MappedKvRetentionConfig(
            token_range_retention_configs=[dict(r) for r in ranges_list],
            decode_retention_priority=decode_priority,
            decode_duration_ms=decode_duration_ms,
            transfer_mode=transfer_mode,
            directory=directory,
        )

    mode_map = {
        pb.request_pb2.KV_TRANSFER_MODE_DRAM: tllme.KvCacheTransferMode.DRAM,
        pb.request_pb2.KV_TRANSFER_MODE_GDS: tllme.KvCacheTransferMode.GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: (
            tllme.KvCacheTransferMode.POSIX_DEBUG_FALLBACK
        ),
    }
    token_ranges = [
        tllme.KvCacheRetentionConfig.TokenRangeRetentionConfig(
            token_start=r["token_start"],
            token_end=r["token_end"],
            priority=r["priority"],
            duration_ms=timedelta(milliseconds=r["duration_ms"])
            if r["duration_ms"] is not None
            else None,
        )
        for r in ranges_list
    ]
    return tllme.KvCacheRetentionConfig(
        token_range_retention_configs=token_ranges,
        decode_retention_priority=decode_priority,
        decode_duration_ms=timedelta(milliseconds=decode_duration_ms)
        if decode_duration_ms is not None
        else None,
        transfer_mode=mode_map[transfer_mode],
        directory=directory or "",
    )


def _decode_json_object_strict(raw: bytes, field_name: str) -> dict[str, object]:
    """Decode UTF-8 JSON object bytes strictly, rejecting invalid UTF-8, JSON, or non-dict values."""
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{field_name} must be valid UTF-8 JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must decode to a JSON object, got {type(parsed).__name__}")
    return parsed


def _decode_kv_hints(hints_pb: ProtoMessage) -> object | None:
    # Apply extra_fields first so validated typed protobuf fields always take precedence.
    envelope: dict[str, object] = {}
    if hints_pb.HasField("extra_fields") and hints_pb.extra_fields:
        envelope.update(_decode_json_object_strict(hints_pb.extra_fields, "kv.hints.extra_fields"))

    actions_list: list[dict[str, object]] = []
    for idx, act in enumerate(hints_pb.actions):
        entry: dict[str, object] = {}
        if act.HasField("extra_fields") and act.extra_fields:
            entry.update(
                _decode_json_object_strict(
                    act.extra_fields, f"kv.hints.actions[{idx}].extra_fields"
                )
            )
        payload_obj: dict[str, object] = {}
        if act.payload:
            payload_obj = _decode_json_object_strict(
                act.payload, f"kv.hints.actions[{idx}].payload"
            )
        entry["action_id"] = act.action_id
        entry["action_type"] = act.action_type
        entry["action_version"] = act.action_version
        entry["payload"] = payload_obj
        actions_list.append(entry)

    envelope["protocol_version"] = hints_pb.protocol_version
    envelope["message_id"] = hints_pb.message_id
    envelope["actions"] = actions_list

    try:
        from tensorrt_llm.kv_hints.protocol import admit_kv_hints
    except (ImportError, ModuleNotFoundError):
        return envelope
    return admit_kv_hints(envelope)


def _decode_tensor_payload(
    ref: ProtoMessage,
    *,
    blob_store: BlobStore | None,
    session_id: int,
    allow_shm: bool | None = None,
    allow_cuda_ipc: bool | None = None,
    cuda_ipc_device: int | None = None,
    cuda_ipc_timeout_s: float | None = None,
    cuda_ipc_deadline: float | None = None,
    cuda_ipc_cancel_event: threading.Event | None = None,
) -> object:
    """Resolve TensorRef into torch.Tensor / numpy.ndarray / raw dict."""
    loc = ref.WhichOneof("location")
    if loc == "cuda_ipc":
        eff_ipc = (
            bool(getattr(blob_store, "enable_cuda_ipc", False))
            if allow_cuda_ipc is None
            else bool(allow_cuda_ipc)
        )
        if not eff_ipc:
            raise PermissionError("TensorRef.cuda_ipc is not enabled/negotiated")
        max_ipc: int | None
        if blob_store is not None:
            max_shm_fn = getattr(blob_store, "_max_shm_bytes", None)
            if callable(max_shm_fn):
                raw_limit = max_shm_fn()
                max_ipc = int(raw_limit) if isinstance(raw_limit, int) else None
            else:
                sess_q = int(getattr(blob_store, "session_quota_bytes", 0) or 0)
                host_q = int(getattr(blob_store, "host_quota_bytes", 0) or 0)
                if sess_q > 0 and host_q > 0:
                    max_ipc = min(sess_q, host_q)
                elif sess_q > 0:
                    max_ipc = sess_q
                elif host_q > 0:
                    max_ipc = host_q
                else:
                    max_ipc = None
        else:
            max_ipc = DEFAULT_SESSION_BLOB_QUOTA_BYTES
        return _call_open_cuda_ipc_ref(
            ref,
            max_bytes=max_ipc,
            target_device=cuda_ipc_device,
            timeout_s=cuda_ipc_timeout_s,
            deadline=cuda_ipc_deadline,
            cancel_event=cuda_ipc_cancel_event,
        )

    if loc == "shm":
        eff_shm = (
            bool(getattr(blob_store, "enable_shm", True))
            if allow_shm is None and blob_store is not None
            else bool(allow_shm)
        )
        if not eff_shm:
            raise PermissionError("TensorRef.shm is not enabled/negotiated")
        _validate_client_shm_name(ref.shm.name)

    if blob_store is not None:
        dt, shape, raw = blob_store.resolve_tensor_ref_bytes(
            ref,
            session_id=session_id,
            allow_shm=allow_shm,
            allow_cuda_ipc=allow_cuda_ipc,
        )
    else:
        dt = int(ref.dtype)
        shape = [int(d) for d in ref.shape]
        if loc == "inline_bytes":
            raw = bytes(ref.inline_bytes)
        elif loc == "shm":
            raw = wire_codec.read_shm_bytes(
                ref.shm, unlink=False, max_bytes=DEFAULT_SESSION_BLOB_QUOTA_BYTES
            )
        else:
            raise ValueError(f"cannot resolve TensorRef location {loc!r} without BlobStore")
    try:
        return wire_codec.raw_bytes_to_tensor(dt, shape, raw, prefer_torch=True)
    except ImportError:
        return {"dtype": dt, "shape": shape, "raw_bytes": raw}


def _decode_inline_tensor(msg: ProtoMessage) -> object:
    try:
        return wire_codec.inline_tensor_to_tensor(msg, prefer_torch=True)
    except ImportError:
        return {
            "dtype": int(msg.dtype),
            "shape": [int(d) for d in msg.shape],
            "raw_bytes": bytes(msg.data),
        }


def _map_multimodal(
    mm_pb: ProtoMessage,
    *,
    blob_store: BlobStore | None,
    session_id: int,
    allow_shm: bool | None = None,
    allow_cuda_ipc: bool | None = None,
    cuda_ipc_device: int | None = None,
    cuda_ipc_timeout_s: float | None = None,
    cuda_ipc_deadline: float | None = None,
    cuda_ipc_cancel_event: threading.Event | None = None,
) -> MappedMultimodalInput | None:
    if mm_pb.mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
        return None
    io_opts = (
        wire_codec.typed_extension_to_dict(mm_pb.io_options) if mm_pb.HasField("io_options") else {}
    )
    if io_opts:
        _validate_mm_io_flat_keys(io_opts)
    proc_opts = (
        wire_codec.typed_extension_to_dict(mm_pb.processor_options)
        if mm_pb.HasField("processor_options")
        else {}
    )
    media_items: list[dict[str, object]] = []
    if mm_pb.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
        for item in mm_pb.media:
            src_kind = item.WhichOneof("source")
            src_val: object = None
            if src_kind == "url":
                src_val = item.url
            elif src_kind == "data":
                src_val = bytes(item.data)
            elif src_kind == "blob":
                if blob_store is None:
                    raise ValueError("MediaItem.blob requires a BlobStore")
                src_val = blob_store.get_bytes(int(item.blob.blob_id), session_id=session_id)
            media_items.append(
                {
                    "modality": _MODALITY_ENUM_TO_NAME.get(int(item.modality), "image"),
                    "source_kind": src_kind,
                    "source": src_val,
                    "mime_type": item.mime_type,
                    "uuid": item.uuid if item.HasField("uuid") else None,
                    "placeholder_index": int(item.placeholder_index),
                }
            )

    items: list[dict[str, object]] = []
    model_inputs: dict[str, object] = {}
    embeddings: dict[int, object] = {}
    item_metadata: dict[str, object] | None = None
    if mm_pb.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED:
        for it in mm_pb.items:
            items.append(
                {
                    "hash": bytes(it.hash),
                    "uuid": it.uuid if it.HasField("uuid") else None,
                    "position": int(it.position),
                    "length": int(it.length),
                    "run_positions": [int(x) for x in it.run_positions],
                    "run_lengths": [int(x) for x in it.run_lengths],
                }
            )

        def _decode_ref(ref: ProtoMessage) -> object:
            return _decode_tensor_payload(
                ref,
                blob_store=blob_store,
                session_id=session_id,
                allow_shm=allow_shm,
                allow_cuda_ipc=allow_cuda_ipc,
                cuda_ipc_device=cuda_ipc_device,
                cuda_ipc_timeout_s=cuda_ipc_timeout_s,
                cuda_ipc_deadline=cuda_ipc_deadline,
                cuda_ipc_cancel_event=cuda_ipc_cancel_event,
            )

        for mi in mm_pb.model_inputs:
            vkind = mi.WhichOneof("value")
            if vkind == "tensor":
                model_inputs[mi.path] = _decode_ref(mi.tensor)
            elif vkind == "i64_list":
                model_inputs[mi.path] = [int(x) for x in mi.i64_list.values]
            elif vkind == "f64_list":
                model_inputs[mi.path] = [float(x) for x in mi.f64_list.values]
            elif vkind == "bool_value":
                model_inputs[mi.path] = bool(mi.bool_value)
            elif vkind == "i64_value":
                model_inputs[mi.path] = int(mi.i64_value)
            elif vkind == "f64_value":
                model_inputs[mi.path] = float(mi.f64_value)
            elif vkind == "string_value":
                model_inputs[mi.path] = str(mi.string_value)

        for emb in mm_pb.embeddings:
            embeddings[int(emb.item_index)] = _decode_ref(emb.tensor)

        if mm_pb.HasField("item_metadata"):
            md = mm_pb.item_metadata
            item_metadata = {
                "item_refs": [(r.modality, int(r.index)) for r in md.item_refs],
                "encoder_token_lengths": (
                    [int(x) for x in md.encoder_token_lengths.values]
                    if md.HasField("encoder_token_lengths")
                    else None
                ),
                "output_embedding_lengths": (
                    [int(x) for x in md.output_embedding_lengths.values]
                    if md.HasField("output_embedding_lengths")
                    else None
                ),
                "partitions": [
                    {
                        "modality": p.modality,
                        "field": p.field,
                        "item_axis": _opt_int(p, "item_axis"),
                        "item_lengths": [int(x) for x in p.item_lengths],
                    }
                    for p in md.partitions
                ],
            }

    return MappedMultimodalInput(
        mode=int(mm_pb.mode),
        media_items=media_items,
        io_options=io_opts,
        processor_options=proc_opts,
        items=items,
        model_inputs=model_inputs,
        embeddings=embeddings,
        item_metadata=item_metadata,
    )


def _extract_want_logprob_rank(req: ProtoMessage) -> bool:
    """Return effective ``output.logprob_rank`` (defaults to True when omitted)."""
    return _opt_bool(req.output, "logprob_rank", True) if req.HasField("output") else True


def _compute_logprobs_simple_format(req: ProtoMessage) -> bool:
    """Return True when ``req`` selects ``SamplingParams.logprobs_simple_format``."""
    use_beam_search = _is_beam_search_request(req)
    want_logprob_rank = _extract_want_logprob_rank(req)
    want_logprobs = _opt_int(req.output, "logprobs") if req.HasField("output") else None
    return want_logprobs == 0 and not want_logprob_rank and not use_beam_search


def _decode_first_gen_logprobs(
    entries: Sequence[ProtoMessage],
    *,
    simple_format: bool,
) -> list[float | dict[int, dict[str, object]]]:
    """Decode ``KvHandoff.first_gen_logprobs`` into scalar floats or token logprob dicts.

    Always preserves handoff ranks and top-k candidate positions regardless of
    ``output.logprob_rank`` so tie ordering and narrower generation-leg ``logprobs``
    slicing remain exact; ``extract_token_logprobs`` omits the rank column on output
    whenever ``logprob_rank`` is False.
    """
    lps: list[float | dict[int, dict[str, object]]] = []
    for flp in entries:
        tok_id = int(flp.token_id)
        rk = int(flp.rank)
        if simple_format:
            lps.append(float(flp.logprob))
            continue
        sampled_lp = float(flp.logprob)
        sampled_rank: int | None = rk if rk > 0 else None
        can_infer_sampled_rank = len(flp.topk) > 1
        for position, cand in enumerate(flp.topk, 1):
            if int(cand.token_id) == tok_id:
                sampled_lp = float(cand.logprob)
                if sampled_rank is None and can_infer_sampled_rank:
                    sampled_rank = position
                break
        # Preserve native sampler invariant: sampled token is always the first dict key.
        entry: dict[int, dict[str, object]] = {
            tok_id: {
                "logprob": sampled_lp,
                "rank": sampled_rank,
            }
        }
        for position, cand in enumerate(flp.topk, 1):
            cid = int(cand.token_id)
            if cid == tok_id:
                continue
            entry.setdefault(
                cid,
                {
                    "logprob": float(cand.logprob),
                    "rank": position,
                },
            )
        lps.append(entry)
    return lps


def _map_disagg_params(
    req: ProtoMessage,
    *,
    phase: int,
    logprobs_simple_format: bool = False,
) -> tuple[object | None, ProtoMessage | None]:
    """Map Request.disagg into (DisaggregatedParams, parsed KvHandoff | None)."""
    EC = pb.common_pb2
    if phase == EC.PHASE_AGGREGATED:
        return None, None

    dp = req.disagg
    kw: _DisaggregatedParamsKwargs = {}
    parsed_handoff: ProtoMessage | None = None

    if phase == EC.PHASE_CONTEXT_ONLY:
        kw["request_type"] = "context_only"
        disagg_id = (
            int(dp.request_id)
            if dp.HasField("request_id")
            else _DISAGG_REQUEST_ID_MIN
            + secrets.randbelow(_DISAGG_REQUEST_ID_LIMIT - _DISAGG_REQUEST_ID_MIN)
        )
        kw["disagg_request_id"] = disagg_id
        style_val = 1 if dp.schedule_style == EC.SCHEDULE_STYLE_GENERATION_FIRST else 0
        kw["schedule_style"] = style_val
    elif phase == EC.PHASE_GENERATION_ONLY:
        kw["request_type"] = "generation_only"
        handoff = pb.disagg_pb2.KvHandoff()
        handoff.ParseFromString(dp.handoff.handoff_bytes)
        parsed_handoff = handoff

        if dp.HasField("request_id") and int(dp.request_id) != int(handoff.disagg_request_id):
            raise ValueError(
                f"disagg.request_id ({dp.request_id}) != "
                f"handoff.disagg_request_id ({handoff.disagg_request_id})"
            )
        kw["disagg_request_id"] = int(handoff.disagg_request_id)
        if handoff.HasField("ctx_engine_request_id"):
            kw["ctx_request_id"] = int(handoff.ctx_engine_request_id)
        if handoff.HasField("ctx_dp_rank"):
            kw["ctx_dp_rank"] = int(handoff.ctx_dp_rank)
        if handoff.ctx_endpoint:
            kw["ctx_info_endpoint"] = handoff.ctx_endpoint
        if handoff.opaque_state:
            kw["opaque_state"] = bytes(handoff.opaque_state)
        if handoff.first_gen_tokens:
            kw["first_gen_tokens"] = [int(t) for t in handoff.first_gen_tokens]
        if handoff.draft_tokens:
            kw["draft_tokens"] = [int(t) for t in handoff.draft_tokens]
        if handoff.HasField("remote_tail_start"):
            kw["remote_tail_start"] = int(handoff.remote_tail_start)
        if handoff.first_gen_logprobs:
            kw["first_gen_log_probs"] = _decode_first_gen_logprobs(
                handoff.first_gen_logprobs,
                simple_format=logprobs_simple_format,
            )
        if handoff.first_gen_logits:
            kw["first_gen_logits"] = [_decode_inline_tensor(t) for t in handoff.first_gen_logits]
        if handoff.HasField("multimodal"):
            mm_ho = handoff.multimodal
            if mm_ho.positions or mm_ho.lengths:
                if len(mm_ho.positions) != len(mm_ho.lengths):
                    raise ValueError(
                        "handoff.multimodal.positions and lengths must have the same length"
                    )
                if any(int(x) <= 0 for x in mm_ho.lengths):
                    raise ValueError("handoff.multimodal.lengths entries must be positive")
                kw["multimodal_positions"] = [int(x) for x in mm_ho.positions]
                kw["multimodal_lengths"] = [int(x) for x in mm_ho.lengths]
            has_mrope_ids = mm_ho.HasField("mrope_position_ids")
            has_mrope_deltas = mm_ho.HasField("mrope_position_deltas")
            if has_mrope_ids != has_mrope_deltas:
                raise ValueError(
                    "handoff.multimodal.mrope_position_ids and mrope_position_deltas must both be "
                    "provided or both omitted"
                )
            if has_mrope_ids and has_mrope_deltas:
                mrope_ids_tensor = _decode_inline_tensor(mm_ho.mrope_position_ids)
                mrope_deltas_tensor = _decode_inline_tensor(mm_ho.mrope_position_deltas)
                ids_handle = _tensor_to_shared_handle(mrope_ids_tensor)
                try:
                    deltas_handle = _tensor_to_shared_handle(mrope_deltas_tensor)
                except BaseException:
                    _release_shared_handle_if_needed(ids_handle)
                    raise
                kw["mrope_position_ids_handle"] = ids_handle
                kw["mrope_position_deltas_handle"] = deltas_handle
        if handoff.engine_state:
            kw["engine_state"] = bytes(handoff.engine_state)
        eff_style = (
            handoff.schedule_style
            if handoff.schedule_style != EC.SCHEDULE_STYLE_UNSPECIFIED
            else dp.schedule_style
        )
        if eff_style != EC.SCHEDULE_STYLE_UNSPECIFIED:
            kw["schedule_style"] = 1 if eff_style == EC.SCHEDULE_STYLE_GENERATION_FIRST else 0
        if dp.HasField("prefill_usage"):
            prompt_tokens_u = int(dp.prefill_usage.prompt_tokens)
            kw["ctx_usage"] = {
                "prompt_tokens": prompt_tokens_u,
                "completion_tokens": 0,
                "total_tokens": prompt_tokens_u,
                "prompt_tokens_details": {"cached_tokens": int(dp.prefill_usage.cached_tokens)},
            }
        if req.HasField("queue_age_us"):
            kw["orig_elapsed_s"] = float(req.queue_age_us) / 1_000_000.0

    def _cleanup_mrope_handles() -> None:
        _release_shared_handle_if_needed(kw.get("mrope_position_ids_handle"))
        _release_shared_handle_if_needed(kw.get("mrope_position_deltas_handle"))

    try:
        from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
    except (ImportError, ModuleNotFoundError):
        return MappedDisaggregatedParams(**kw), parsed_handoff

    try:
        valid_native = {f.name for f in dataclasses.fields(DisaggregatedParams)}
        native_kw: dict[str, object] = {k: v for k, v in kw.items() if k in valid_native}
        raw_style = native_kw.get("schedule_style")
        if isinstance(raw_style, int):
            native_kw["schedule_style"] = DisaggScheduleStyle(raw_style)
        # Convert first_gen_log_probs dicts to native Logprob when available; keep
        # simple-format scalar floats unwrapped to preserve SimpleTokenLogprobs.
        if "first_gen_log_probs" in native_kw:
            raw_beams = native_kw["first_gen_log_probs"]
            assert isinstance(raw_beams, list)
            if any(isinstance(entry, dict) for entry in raw_beams):
                try:
                    from tensorrt_llm.executor.logprobs import Logprob
                except (ImportError, ModuleNotFoundError):
                    return MappedDisaggregatedParams(**kw), parsed_handoff

                native_kw["first_gen_log_probs"] = [
                    {
                        tid: Logprob(logprob=v["logprob"], rank=v["rank"])
                        for tid, v in beam_entry.items()
                    }
                    if isinstance(beam_entry, dict)
                    else beam_entry
                    for beam_entry in raw_beams
                ]
        disagg_ctor: Callable[..., object] = DisaggregatedParams
        return disagg_ctor(**native_kw), parsed_handoff
    except BaseException:
        _cleanup_mrope_handles()
        raise


class RequestMapper:
    """Translates validated ``request_pb2.Request`` messages into engine-ready ``MappedRequest``."""

    def __init__(
        self,
        capabilities: ProtoMessage,
        *,
        blob_store: BlobStore | None = None,
        lora_registry: object | None = None,
        logits_processor_registry: Mapping[str, Callable[..., object]] | None = None,
        negotiated_deliveries: Sequence[int] | None = None,
        allowed_kv_offload_dir: str | None = None,
        max_seq_len_counts_whole_sequence: bool = False,
        cuda_ipc_device: int | None = None,
        cuda_ipc_timeout_s: float | None = None,
    ) -> None:
        self._capabilities = capabilities
        self._blob_store = blob_store
        self._lora_registry = lora_registry
        self._logits_processor_registry = dict(logits_processor_registry or {})
        self._negotiated_deliveries: list[int] | None = (
            [int(d) for d in negotiated_deliveries] if negotiated_deliveries is not None else None
        )
        self._allowed_kv_offload_dir = _normalize_optional_dir(allowed_kv_offload_dir)
        self._max_seq_len_counts_whole_sequence = bool(max_seq_len_counts_whole_sequence)
        self._cuda_ipc_device: int | None = (
            int(cuda_ipc_device) if cuda_ipc_device is not None else None
        )
        self._cuda_ipc_timeout_s: float | None = (
            float(cuda_ipc_timeout_s) if cuda_ipc_timeout_s is not None else None
        )

    def map(
        self,
        req: ProtoMessage,
        *,
        session_id: int = 0,
        cuda_ipc_deadline: float | None = None,
        cuda_ipc_cancel_event: threading.Event | None = None,
    ) -> MappedRequest:
        caps = self._capabilities
        vocab_size = int(caps.model.vocab_size) if caps.HasField("model") else 0
        max_seq_len = int(caps.model.max_seq_len) if caps.HasField("model") else 4096
        cp_size = max(1, int(caps.parallel.cp)) if caps.HasField("parallel") else 1
        cp_size_for_max_seq_len = 1 if self._max_seq_len_counts_whole_sequence else cp_size

        prompt_tokens = [int(t) for t in req.prompt_tokens]
        encoder_tokens = (
            [int(t) for t in req.encoder_input_tokens] if req.encoder_input_tokens else None
        )
        phase = int(req.phase)

        logprobs_simple_format = _compute_logprobs_simple_format(req)
        disagg_params, parsed_handoff = _map_disagg_params(
            req,
            phase=phase,
            logprobs_simple_format=logprobs_simple_format,
        )
        try:
            is_gen_only = phase == pb.common_pb2.PHASE_GENERATION_ONLY
            # On PHASE_GENERATION_ONLY the generation leg uses KvHandoff.expanded_prompt_tokens
            # as prompt_tokens whenever set.
            if (
                is_gen_only
                and parsed_handoff is not None
                and parsed_handoff.HasField("expanded_prompt_tokens")
                and parsed_handoff.expanded_prompt_tokens.tokens
            ):
                prompt_tokens = [int(t) for t in parsed_handoff.expanded_prompt_tokens.tokens]

            # Effective max_tokens derivation & clamping (REQ-40).
            # When max_seq_len == 0 (unbounded/unspecified in capabilities), do not artificially clamp.
            mm_mode = (
                int(req.mm.mode) if req.HasField("mm") else pb.request_pb2.MULTIMODAL_MODE_NONE
            )
            stop = req.stop
            req_max_tokens = _opt_int(stop, "max_tokens")
            is_unexpanded_media = (
                mm_mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA and not is_gen_only
            )
            effective_max_tokens, max_tokens_clamped, _ = _derive_effective_max_tokens(
                len(prompt_tokens),
                cp_size=cp_size_for_max_seq_len,
                max_seq_len=max_seq_len,
                req_max_tokens=req_max_tokens,
                is_unexpanded_media=is_unexpanded_media,
                handoff=parsed_handoff,
                is_gen_only=is_gen_only,
            )

            return self._map_rest(
                req=req,
                session_id=session_id,
                caps=caps,
                vocab_size=vocab_size,
                prompt_tokens=prompt_tokens,
                encoder_tokens=encoder_tokens,
                phase=phase,
                effective_max_tokens=effective_max_tokens,
                max_tokens_clamped=max_tokens_clamped,
                disagg_params=disagg_params,
                parsed_handoff=parsed_handoff,
                recompute_effective_max_tokens=is_unexpanded_media,
                requested_max_tokens=req_max_tokens,
                max_seq_len=max_seq_len,
                cp_size_for_max_seq_len=cp_size_for_max_seq_len,
                cuda_ipc_deadline=cuda_ipc_deadline,
                cuda_ipc_cancel_event=cuda_ipc_cancel_event,
            )
        except BaseException:
            if disagg_params is not None:
                _release_shared_handle_if_needed(
                    getattr(disagg_params, "mrope_position_ids_handle", None)
                )
                _release_shared_handle_if_needed(
                    getattr(disagg_params, "mrope_position_deltas_handle", None)
                )
            raise

    def _map_rest(
        self,
        *,
        req: ProtoMessage,
        session_id: int,
        caps: ProtoMessage,
        vocab_size: int,
        prompt_tokens: list[int],
        encoder_tokens: list[int] | None,
        phase: int,
        effective_max_tokens: int,
        max_tokens_clamped: bool,
        disagg_params: object | None,
        parsed_handoff: ProtoMessage | None,
        recompute_effective_max_tokens: bool,
        requested_max_tokens: int | None,
        max_seq_len: int,
        cp_size_for_max_seq_len: int,
        cuda_ipc_deadline: float | None = None,
        cuda_ipc_cancel_event: threading.Event | None = None,
    ) -> MappedRequest:
        stop = req.stop
        end_id = int(stop.end_id)
        pad_id = _opt_int(stop, "pad_id")
        if pad_id is None:
            pad_id = end_id
        ignore_eos = bool(stop.ignore_eos)
        stop_sequences = [[int(t) for t in seq.tokens] for seq in stop.sequences]
        bad_sequences = [[int(t) for t in seq.tokens] for seq in stop.bad_sequences]

        # request.proto defines stop.ignore_eos as ignoring end_id only while
        # leaving stop.sequences unaffected. Because base_worker clears stop_words when
        # SamplingParams.ignore_eos is True, suppress end_id (-1) instead when stop_sequences
        # are present, record _original_end_id for the min_tokens ban, and keep
        # MappedRequest.end_id / MappedRequest.ignore_eos intact.
        sp_end_id = -1 if (ignore_eos and stop_sequences) else end_id
        sp_ignore_eos = False if (ignore_eos and stop_sequences) else ignore_eos
        sp_original_end_id = end_id if (ignore_eos and stop_sequences) else None

        # Sampling & beam fields (REQ-20..REQ-35).
        sp_kwargs: _SamplingParamsKwargs = {
            "max_tokens": effective_max_tokens,
            "end_id": sp_end_id,
            "pad_id": pad_id,
            "ignore_eos": sp_ignore_eos,
            "include_stop_str_in_output": True,  # Engine never strips stop tokens.
            "detokenize": False,
            "add_special_tokens": False,
        }
        min_tokens = _opt_int(stop, "min_tokens")
        if min_tokens is not None:
            sp_kwargs["min_tokens"] = min_tokens
        if stop_sequences:
            single_stops, multi_stops = _split_token_sequences(stop_sequences)
            if single_stops:
                sp_kwargs["stop_token_ids"] = single_stops
            if multi_stops:
                sp_kwargs["_explicit_stop_word_ids"] = multi_stops
        if bad_sequences:
            single_bads, multi_bads = _split_token_sequences(bad_sequences)
            if single_bads:
                sp_kwargs["bad_token_ids"] = single_bads
            if multi_bads:
                sp_kwargs["_explicit_bad_word_ids"] = multi_bads

        num_sequences = 1
        beam_width = 1
        num_return_beams = 1
        use_beam_search = False
        provided_fields: set[str] = set()
        if req.HasField("sampling"):
            s = req.sampling
            num_sequences = int(s.num_sequences) if s.num_sequences > 0 else 1
            bwa = [int(x) for x in s.beam_width_array] if s.beam_width_array else []
            raw_bw = int(s.beam_width) if s.beam_width > 0 else 0
            use_beam_search = _is_beam_search_request(req)
            if use_beam_search:
                if raw_bw > 0:
                    beam_width = max(raw_bw, max(bwa)) if bwa else raw_bw
                elif bwa:
                    beam_width = max(bwa)
                else:
                    beam_width = 1
                opt_return_beams = _opt_int(s, "num_return_beams")
                num_return_beams = opt_return_beams if opt_return_beams is not None else beam_width
                sp_kwargs["use_beam_search"] = True
                sp_kwargs["best_of"] = beam_width
                sp_kwargs["n"] = num_return_beams
            else:
                beam_width = 1
                num_return_beams = num_sequences
                sp_kwargs["use_beam_search"] = False
                sp_kwargs["n"] = num_sequences
                sp_kwargs["best_of"] = num_sequences

            if bwa:
                sp_kwargs["beam_width_array"] = bwa

            for float_field in _SAMPLING_FLOAT_FIELDS:
                if s.HasField(float_field):
                    sp_kwargs[float_field] = float(getattr(s, float_field))
                    provided_fields.add(float_field)
            for int_field in _SAMPLING_INT_FIELDS:
                if s.HasField(int_field):
                    sp_kwargs[int_field] = int(getattr(s, int_field))
                    provided_fields.add(int_field)

            if s.logit_bias:
                emb_bias, sparse = _build_embedding_bias(s.logit_bias, vocab_size)
                sp_kwargs["embedding_bias"] = emb_bias
                sp_kwargs["logit_bias_sparse"] = sparse

            if s.logprobs_mode == pb.request_pb2.LOGPROBS_MODE_PROCESSED:
                sp_kwargs["logprobs_mode"] = "processed"
            else:
                sp_kwargs["logprobs_mode"] = "raw"

        # Normalize unspecified sampling knobs to the CAP-03 / OpenAI protocol defaults
        # outside `if req.HasField("sampling")` so omitted fields do not trigger implicit
        # greedy decoding (which also rejects default n > 1). Record only the wire-present
        # fields via `_set_request_provided_fields` so generation_config="auto" can still
        # override defaults.
        sp_kwargs.setdefault("temperature", 1.0)
        sp_kwargs.setdefault("top_p", 1.0)
        sp_kwargs.setdefault("top_k", 0)

        # OutputOptions (REQ-47..REQ-51, REQ-56).
        want_logprobs: int | None = None
        want_logprob_rank = True
        want_prompt_logprobs: int | None = None
        want_prompt_logprob_rank: bool | None = None
        want_context_logits = False
        want_generation_logits = False
        want_encoder_output = False
        want_routed_experts = False
        want_additional_context: list[str] = []
        want_additional_generation: list[str] = []
        want_perf = bool(caps.HasField("metrics") and caps.metrics.forced_perf)
        want_time_breakdown = bool(
            caps.HasField("metrics") and caps.metrics.forced_perf and caps.metrics.time_breakdown
        )
        want_decoding_stats = False
        return_expanded_prompt = False

        if req.HasField("output"):
            out = req.output
            want_logprobs = _opt_int(out, "logprobs")
            if want_logprobs is not None:
                sp_kwargs["logprobs"] = want_logprobs
            want_logprob_rank = _opt_bool(out, "logprob_rank", True)
            want_prompt_logprobs = _opt_int(out, "prompt_logprobs")
            if want_prompt_logprobs is not None:
                sp_kwargs["prompt_logprobs"] = want_prompt_logprobs
            if out.HasField("prompt_logprob_rank"):
                want_prompt_logprob_rank = bool(out.prompt_logprob_rank)
            if out.HasField("tensors"):
                t = out.tensors
                want_context_logits = bool(t.context_logits)
                want_generation_logits = bool(t.generation_logits)
                want_encoder_output = bool(t.encoder_output)
                want_routed_experts = bool(t.routed_experts)
                want_additional_context = list(dict.fromkeys(str(n) for n in t.additional_context))
                want_additional_generation = list(
                    dict.fromkeys(str(n) for n in t.additional_generation)
                )
                sp_kwargs["return_context_logits"] = want_context_logits
                sp_kwargs["return_generation_logits"] = want_generation_logits
                sp_kwargs["return_encoder_output"] = want_encoder_output
                sp_kwargs["return_routed_experts"] = want_routed_experts
                add_all = list(dict.fromkeys(want_additional_context + want_additional_generation))
                if add_all:
                    sp_kwargs["additional_model_outputs"] = add_all
            if out.HasField("metrics"):
                m = out.metrics
                want_perf = want_perf or bool(m.perf)
                want_time_breakdown = want_time_breakdown or bool(m.time_breakdown)
                want_decoding_stats = bool(m.decoding_stats)
            return_expanded_prompt = bool(out.return_expanded_prompt)

        effective_prompt_logprob_rank = (
            want_logprob_rank if want_prompt_logprob_rank is None else want_prompt_logprob_rank
        )
        if want_logprobs == 0 and not want_logprob_rank and not use_beam_search:
            sp_kwargs["logprobs_simple_format"] = True
        if want_prompt_logprobs == 0 and not effective_prompt_logprob_rank:
            sp_kwargs["prompt_logprobs_simple_format"] = True

        if want_perf or want_time_breakdown:
            sp_kwargs["return_perf_metrics"] = True

        # GuidedDecoding (REQ-54).
        if req.HasField("guided"):
            sp_kwargs["guided_decoding"] = _try_make_guided_params(req.guided)

        # Named logits_processors (REQ-53).
        processors: list[object] = []
        reg_names = list(req.logits_processors)
        if reg_names:
            sp_kwargs["registered_logits_processors"] = reg_names
            apply_batched = False
            for pname in reg_names:
                proc_fn = self._logits_processor_registry.get(pname)
                if proc_fn is not None:
                    if _is_batched_logits_processor(proc_fn):
                        apply_batched = True
                    else:
                        processors.append(proc_fn)
                elif pname in _BATCHED_LOGITS_PROCESSOR_NAMES:
                    apply_batched = True
                else:
                    raise ValueError(
                        f"logits_processor {pname!r} is not registered in logits_processor_registry"
                    )
            if apply_batched:
                sp_kwargs["apply_batched_logits_processor"] = True
        if processors:
            sp_kwargs["logits_processor"] = processors if len(processors) > 1 else processors[0]

        sampling_params = _try_make_native_sampling_params(
            original_end_id=sp_original_end_id,
            **sp_kwargs,
        )
        set_provided = getattr(sampling_params, "_set_request_provided_fields", None)
        if callable(set_provided):
            set_provided(provided_fields)

        # LoRA (REQ-55).
        lora_request = (
            _try_make_lora_request(req.lora, lora_registry=self._lora_registry)
            if req.HasField("lora")
            else None
        )

        # Scheduling (REQ-60..REQ-65).
        priority = 0.5
        scheduling_params = None
        conversation_params = None
        if req.HasField("sched"):
            if req.sched.HasField("priority"):
                priority = float(req.sched.priority)
            scheduling_params = _try_make_scheduling_params(req.sched)
            conversation_params = _try_make_conversation_params(req.sched)

        # KV (REQ-66..REQ-68).
        cache_salt = None
        kv_retention = None
        kv_hints = None
        if req.HasField("kv"):
            cache_salt = _opt_str(req.kv, "cache_salt")
            if req.kv.HasField("retention"):
                kv_retention = _try_make_kv_retention(
                    req.kv.retention,
                    allowed_kv_offload_dir=self._allowed_kv_offload_dir,
                )
            if req.kv.HasField("hints"):
                kv_hints = _decode_kv_hints(req.kv.hints)

        # TraceContext (REQ-69).
        trace_headers: dict[str, str] | None = None
        if req.HasField("trace"):
            th: dict[str, str] = {}
            if req.trace.traceparent:
                th["traceparent"] = req.trace.traceparent
            if req.trace.tracestate:
                th["tracestate"] = req.trace.tracestate
            if th:
                trace_headers = th

        # Multimodal (REQ-10..REQ-17).
        eff_deliveries = _resolve_allowed_deliveries(self._negotiated_deliveries, caps)
        allow_shm = pb.common_pb2.TENSOR_DELIVERY_SHM in eff_deliveries
        allow_cuda_ipc = pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in eff_deliveries
        mm_input = (
            _map_multimodal(
                req.mm,
                blob_store=self._blob_store,
                session_id=session_id,
                allow_shm=allow_shm,
                allow_cuda_ipc=allow_cuda_ipc,
                cuda_ipc_device=self._cuda_ipc_device,
                cuda_ipc_timeout_s=self._cuda_ipc_timeout_s,
                cuda_ipc_deadline=cuda_ipc_deadline,
                cuda_ipc_cancel_event=cuda_ipc_cancel_event,
            )
            if req.HasField("mm")
            else None
        )

        # For CONTEXT_ONLY, native trtllm-engine forces 1 token (CAP-15 ctx_forces_single_token=true).
        if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
            sampling_params.max_tokens = 1

        arrival_time_ns = _opt_int(req, "arrival_time_ns")

        return MappedRequest(
            handle=int(req.handle),
            request_id=req.request_id,
            prompt_tokens=prompt_tokens,
            encoder_input_tokens=encoder_tokens,
            phase=phase,
            streaming=bool(req.streaming),
            queue_age_us=_opt_int(req, "queue_age_us"),
            arrival_time_ns=arrival_time_ns,
            sampling_params=sampling_params,
            effective_max_tokens=effective_max_tokens,
            max_tokens_clamped=max_tokens_clamped,
            stop_sequences=stop_sequences,
            bad_sequences=bad_sequences,
            end_id=end_id,
            pad_id=pad_id,
            ignore_eos=ignore_eos,
            disaggregated_params=disagg_params,
            lora_request=lora_request,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
            priority=priority,
            cache_salt=cache_salt,
            kv_cache_retention_config=kv_retention,
            kv_hints=kv_hints,
            trace_headers=trace_headers,
            multimodal_input=mm_input,
            registered_logits_processors=reg_names,
            want_logprobs=want_logprobs,
            want_logprob_rank=want_logprob_rank,
            want_prompt_logprobs=want_prompt_logprobs,
            want_prompt_logprob_rank=effective_prompt_logprob_rank,
            want_context_logits=want_context_logits,
            want_generation_logits=want_generation_logits,
            want_encoder_output=want_encoder_output,
            want_routed_experts=want_routed_experts,
            want_additional_context=want_additional_context,
            want_additional_generation=want_additional_generation,
            want_perf=want_perf,
            want_time_breakdown=want_time_breakdown,
            want_decoding_stats=want_decoding_stats,
            return_expanded_prompt=return_expanded_prompt,
            num_sequences=num_sequences,
            beam_width=beam_width,
            num_return_beams=num_return_beams,
            use_beam_search=use_beam_search,
            parsed_handoff=parsed_handoff,
            recompute_effective_max_tokens=recompute_effective_max_tokens,
            requested_max_tokens=requested_max_tokens,
            max_seq_len=max_seq_len,
            cp_size_for_max_seq_len=cp_size_for_max_seq_len,
        )


def map_request(
    req: ProtoMessage,
    capabilities: ProtoMessage,
    *,
    blob_store: BlobStore | None = None,
    lora_registry: object | None = None,
    session_id: int = 0,
    logits_processor_registry: Mapping[str, Callable[..., object]] | None = None,
    negotiated_deliveries: Sequence[int] | None = None,
    allowed_kv_offload_dir: str | None = None,
    max_seq_len_counts_whole_sequence: bool = False,
    cuda_ipc_device: int | None = None,
    cuda_ipc_timeout_s: float | None = None,
    cuda_ipc_deadline: float | None = None,
    cuda_ipc_cancel_event: threading.Event | None = None,
) -> MappedRequest:
    """Functional shortcut for :class:`RequestMapper`."""
    return RequestMapper(
        capabilities,
        blob_store=blob_store,
        lora_registry=lora_registry,
        logits_processor_registry=logits_processor_registry,
        negotiated_deliveries=negotiated_deliveries,
        allowed_kv_offload_dir=allowed_kv_offload_dir,
        max_seq_len_counts_whole_sequence=max_seq_len_counts_whole_sequence,
        cuda_ipc_device=cuda_ipc_device,
        cuda_ipc_timeout_s=cuda_ipc_timeout_s,
    ).map(
        req,
        session_id=session_id,
        cuda_ipc_deadline=cuda_ipc_deadline,
        cuda_ipc_cancel_event=cuda_ipc_cancel_event,
    )


__all__ = [
    "MappedConversationParams",
    "MappedDisaggregatedParams",
    "MappedGuidedDecoding",
    "MappedKvRetentionConfig",
    "MappedLoraRequest",
    "MappedMultimodalInput",
    "MappedRequest",
    "MappedSamplingParams",
    "MappedSchedulingParams",
    "RequestMapper",
    "_derive_effective_max_tokens",
    "map_request",
]
