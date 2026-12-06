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
from collections.abc import Callable, Iterable, Mapping, Sequence

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .blob_store import DEFAULT_SESSION_BLOB_QUOTA_BYTES, BlobStore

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


def _open_cuda_ipc_ref(ref: ProtoMessage, *, max_bytes: int) -> object:
    try:
        return wire_codec.open_cuda_ipc_ref(ref, max_bytes=max_bytes)
    except TypeError:
        return wire_codec.open_cuda_ipc_ref(ref)


@dataclasses.dataclass
class MappedSamplingParams:
    """Fallback SamplingParams container used when tensorrt_llm.sampling_params cannot be imported."""

    max_tokens: int = 32
    min_tokens: int | None = None
    end_id: int | None = None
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
    stop_token_ids: list[int] | None = None
    bad_token_ids: list[int] | None = None
    _request_provided_fields: frozenset[str] | None = None

    def _set_request_provided_fields(self, field_names: Iterable[str]) -> None:
        self._request_provided_fields = frozenset(field_names)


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
    first_gen_log_probs: list[object] | None = None
    first_gen_logits: list[object] | None = None
    ctx_request_id: int | None = None
    opaque_state: bytes | None = None
    draft_tokens: list[int] | None = None
    disagg_request_id: int | None = None
    ctx_dp_rank: int | None = None
    ctx_info_endpoint: str | None = None
    schedule_style: int | None = None
    ctx_usage: dict[str, int] | None = None
    remote_tail_start: int | None = None
    multimodal_positions: list[int] | None = None
    multimodal_lengths: list[int] | None = None
    mrope_position_ids: object = None
    mrope_position_deltas: object = None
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


def _try_make_native_sampling_params(**kwargs: object) -> object:
    """Construct native tensorrt_llm.sampling_params.SamplingParams when available, else fallback."""
    try:
        from tensorrt_llm.sampling_params import LogprobMode, SamplingParams
    except (ImportError, ModuleNotFoundError):
        return MappedSamplingParams(**kwargs)  # type: ignore[arg-type]

    native_kw = dict(kwargs)
    stop_seqs = native_kw.pop("_stop_word_ids", None)
    bad_seqs = native_kw.pop("_bad_word_ids", None)
    native_kw.pop("logit_bias_sparse", None)
    native_kw.pop("registered_logits_processors", None)
    mode_str = native_kw.get("logprobs_mode", "raw")
    native_kw["logprobs_mode"] = (
        LogprobMode.PROCESSED if mode_str == "processed" else LogprobMode.RAW
    )
    sp = SamplingParams(**native_kw)  # type: ignore[arg-type]
    if stop_seqs:
        sp._stop_word_ids = stop_seqs  # type: ignore[assignment]
    if bad_seqs:
        sp._bad_word_ids = bad_seqs  # type: ignore[assignment]
    return sp


def _try_make_guided_params(guided_pb: ProtoMessage) -> object:
    oneof = guided_pb.WhichOneof("kind")
    if oneof is None:
        return None
    kw: dict[str, object] = {}
    if oneof == "json_schema":
        kw["json"] = guided_pb.json_schema
    elif oneof == "json_object":
        kw["json_object"] = bool(guided_pb.json_object)
    elif oneof == "regex":
        kw["regex"] = guided_pb.regex
    elif oneof == "ebnf_grammar":
        kw["grammar"] = guided_pb.ebnf_grammar
    elif oneof == "structural_tag":
        kw["structural_tag"] = guided_pb.structural_tag
    elif oneof == "choice":
        # Convert choice list to anchored regex when native GuidedDecodingParams has no choice field.
        choices = list(guided_pb.choice.choices)
        escaped = "|".join(re.escape(c) for c in choices)
        kw["regex"] = f"^({escaped})$"
        try:
            from tensorrt_llm.sampling_params import GuidedDecodingParams
        except (ImportError, ModuleNotFoundError):
            return MappedGuidedDecoding(choice=choices, regex=str(kw["regex"]))
        return GuidedDecodingParams(**kw)  # type: ignore[arg-type]

    try:
        from tensorrt_llm.sampling_params import GuidedDecodingParams
    except (ImportError, ModuleNotFoundError):
        return MappedGuidedDecoding(**kw)  # type: ignore[arg-type]
    return GuidedDecodingParams(**kw)  # type: ignore[arg-type]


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
    dp_rank = int(sc_pb.attention_dp_rank) if sc_pb.HasField("attention_dp_rank") else None
    dp_relax = bool(sc_pb.attention_dp_relax) if sc_pb.HasField("attention_dp_relax") else True
    hierarchy = (
        [(n.agent_type, int(n.node_id)) for n in sc_pb.agent_hierarchy]
        if sc_pb.agent_hierarchy
        else None
    )
    affinity = str(sc_pb.subagent_affinity_id) if sc_pb.HasField("subagent_affinity_id") else None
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
    if not sc_pb.HasField("conversation_id"):
        return None
    cid = str(sc_pb.conversation_id)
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
    ranges_list: list[dict[str, object]] = [
        {
            "token_start": int(r.token_start),
            "token_end": int(r.token_end) if r.HasField("token_end") else None,
            "priority": int(r.priority),
            "duration_ms": int(r.duration_ms) if r.HasField("duration_ms") else None,
        }
        for r in ret_pb.ranges
    ]
    decode_priority = int(ret_pb.decode_priority)
    decode_duration_ms = (
        int(ret_pb.decode_duration_ms) if ret_pb.HasField("decode_duration_ms") else None
    )
    transfer_mode = int(ret_pb.transfer_mode)
    directory = str(ret_pb.directory) if ret_pb.HasField("directory") else None
    if transfer_mode in (
        pb.request_pb2.KV_TRANSFER_MODE_GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
    ):
        if not allowed_kv_offload_dir:
            raise ValueError(
                f"kv.retention.transfer_mode={transfer_mode} is not allowed unless "
                "allowed_kv_offload_dir is configured"
            )
    if directory:
        from .capabilities import _validate_kv_offload_directory

        dir_err = _validate_kv_offload_directory(directory, allowed_kv_offload_dir)
        if dir_err is not None:
            raise ValueError(dir_err)
    try:
        from datetime import timedelta

        from tensorrt_llm.bindings import executor as tllme
    except (ImportError, ModuleNotFoundError):
        return MappedKvRetentionConfig(
            token_range_retention_configs=ranges_list,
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
            duration_ms=timedelta(milliseconds=int(r["duration_ms"]))  # type: ignore[arg-type]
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
        transfer_mode=mode_map.get(transfer_mode, tllme.KvCacheTransferMode.DRAM),
        directory=directory or "",
    )


def _decode_kv_hints(hints_pb: ProtoMessage) -> object:
    actions_list: list[dict[str, object]] = []
    envelope: dict[str, object] = {
        "protocol_version": hints_pb.protocol_version,
        "message_id": hints_pb.message_id,
        "actions": actions_list,
    }
    if hints_pb.HasField("extra_fields") and hints_pb.extra_fields:
        try:
            extra = json.loads(hints_pb.extra_fields.decode("utf-8"))
            if isinstance(extra, dict):
                envelope.update(extra)
        except Exception:
            pass
    for act in hints_pb.actions:
        payload_obj: dict[str, object] = {}
        if act.payload:
            try:
                loaded = json.loads(act.payload.decode("utf-8"))
                if isinstance(loaded, dict):
                    payload_obj = loaded
            except Exception:
                payload_obj = {}
        entry: dict[str, object] = {
            "action_id": act.action_id,
            "action_type": act.action_type,
            "action_version": act.action_version,
            "payload": payload_obj,
        }
        if act.HasField("extra_fields") and act.extra_fields:
            try:
                extra_a = json.loads(act.extra_fields.decode("utf-8"))
                if isinstance(extra_a, dict):
                    entry.update(extra_a)
            except Exception:
                pass
        actions_list.append(entry)
    try:
        from tensorrt_llm.kv_hints.protocol import admit_kv_hints

        admitted = admit_kv_hints(envelope)
        if admitted is not None:
            return admitted
    except Exception:
        pass
    return envelope


def _decode_tensor_payload(
    ref: ProtoMessage,
    *,
    blob_store: BlobStore | None,
    session_id: int,
    allow_shm: bool | None = None,
    allow_cuda_ipc: bool | None = None,
) -> object:
    """Resolve TensorRef into torch.Tensor / numpy.ndarray / raw dict."""
    if blob_store is not None:
        dt, shape, raw = blob_store.resolve_tensor_ref_bytes(
            ref,
            session_id=session_id,
            allow_shm=allow_shm,
            allow_cuda_ipc=allow_cuda_ipc,
        )
    else:
        loc = ref.WhichOneof("location")
        dt = int(ref.dtype)
        shape = [int(d) for d in ref.shape]
        if loc == "inline_bytes":
            raw = bytes(ref.inline_bytes)
        elif loc == "shm":
            if allow_shm is False:
                raise PermissionError("TensorRef.shm is not enabled/negotiated")
            raw = wire_codec.read_shm_bytes(
                ref.shm, unlink=False, max_bytes=DEFAULT_SESSION_BLOB_QUOTA_BYTES
            )
        elif loc == "cuda_ipc":
            if not allow_cuda_ipc:
                raise PermissionError("TensorRef.cuda_ipc is not enabled/negotiated")
            return _open_cuda_ipc_ref(ref, max_bytes=DEFAULT_SESSION_BLOB_QUOTA_BYTES)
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
) -> MappedMultimodalInput | None:
    if mm_pb.mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
        return None
    io_opts = (
        wire_codec.typed_extension_to_dict(mm_pb.io_options) if mm_pb.HasField("io_options") else {}
    )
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

        for mi in mm_pb.model_inputs:
            vkind = mi.WhichOneof("value")
            if vkind == "tensor":
                model_inputs[mi.path] = _decode_tensor_payload(
                    mi.tensor,
                    blob_store=blob_store,
                    session_id=session_id,
                    allow_shm=allow_shm,
                    allow_cuda_ipc=allow_cuda_ipc,
                )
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
            embeddings[int(emb.item_index)] = _decode_tensor_payload(
                emb.tensor,
                blob_store=blob_store,
                session_id=session_id,
                allow_shm=allow_shm,
                allow_cuda_ipc=allow_cuda_ipc,
            )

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
                        "item_axis": int(p.item_axis) if p.HasField("item_axis") else None,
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


def _map_disagg_params(
    req: ProtoMessage,
    *,
    phase: int,
) -> tuple[object | None, ProtoMessage | None]:
    """Map Request.disagg into (DisaggregatedParams, parsed KvHandoff | None)."""
    EC = pb.common_pb2
    if phase == EC.PHASE_AGGREGATED:
        return None, None

    dp = req.disagg
    kw: dict[str, object] = {}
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

        kw["disagg_request_id"] = (
            int(dp.request_id) if dp.HasField("request_id") else int(handoff.disagg_request_id)
        )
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
            lps: list[dict[int, dict[str, object]]] = []
            for flp in handoff.first_gen_logprobs:
                entry: dict[int, dict[str, object]] = {
                    int(flp.token_id): {
                        "logprob": float(flp.logprob),
                        "rank": int(flp.rank) if flp.rank > 0 else None,
                    }
                }
                for cand in flp.topk:
                    entry.setdefault(
                        int(cand.token_id),
                        {"logprob": float(cand.logprob), "rank": None},
                    )
                lps.append(entry)
            kw["first_gen_log_probs"] = lps
        if handoff.first_gen_logits:
            kw["first_gen_logits"] = [_decode_inline_tensor(t) for t in handoff.first_gen_logits]
        if handoff.HasField("multimodal"):
            mm_ho = handoff.multimodal
            if mm_ho.positions:
                kw["multimodal_positions"] = [int(x) for x in mm_ho.positions]
                kw["multimodal_lengths"] = [int(x) for x in mm_ho.lengths]
            if mm_ho.HasField("mrope_position_ids"):
                kw["mrope_position_ids"] = _decode_inline_tensor(mm_ho.mrope_position_ids)
            if mm_ho.HasField("mrope_position_deltas"):
                kw["mrope_position_deltas"] = _decode_inline_tensor(mm_ho.mrope_position_deltas)
        eff_style = (
            handoff.schedule_style
            if handoff.schedule_style != EC.SCHEDULE_STYLE_UNSPECIFIED
            else dp.schedule_style
        )
        if eff_style != EC.SCHEDULE_STYLE_UNSPECIFIED:
            kw["schedule_style"] = 1 if eff_style == EC.SCHEDULE_STYLE_GENERATION_FIRST else 0
        if dp.HasField("prefill_usage"):
            kw["ctx_usage"] = {
                "prompt_tokens": int(dp.prefill_usage.prompt_tokens),
                "cached_tokens": int(dp.prefill_usage.cached_tokens),
            }
        if req.HasField("queue_age_us"):
            kw["orig_elapsed_s"] = float(req.queue_age_us) / 1_000_000.0

    try:
        from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
    except (ImportError, ModuleNotFoundError):
        return MappedDisaggregatedParams(**kw), parsed_handoff  # type: ignore[arg-type]

    valid_native = {f.name for f in dataclasses.fields(DisaggregatedParams)}
    native_kw = {k: v for k, v in kw.items() if k in valid_native}
    if "schedule_style" in native_kw and native_kw["schedule_style"] is not None:
        native_kw["schedule_style"] = DisaggScheduleStyle(native_kw["schedule_style"])
    # Convert first_gen_log_probs dicts to native Logprob when available.
    if "first_gen_log_probs" in native_kw:
        try:
            from tensorrt_llm.executor.logprobs import Logprob
        except (ImportError, ModuleNotFoundError):
            return MappedDisaggregatedParams(**kw), parsed_handoff  # type: ignore[arg-type]

        raw_beams = native_kw["first_gen_log_probs"]
        assert isinstance(raw_beams, list)
        native_kw["first_gen_log_probs"] = [
            {tid: Logprob(logprob=v["logprob"], rank=v["rank"]) for tid, v in beam_dict.items()}
            for beam_dict in raw_beams
        ]
    return DisaggregatedParams(**native_kw), parsed_handoff  # type: ignore[arg-type]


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
    ) -> None:
        self._capabilities = capabilities
        self._blob_store = blob_store
        self._lora_registry = lora_registry
        self._logits_processor_registry = dict(logits_processor_registry or {})
        self._negotiated_deliveries = (
            {int(d) for d in negotiated_deliveries} if negotiated_deliveries is not None else None
        )
        self._allowed_kv_offload_dir = allowed_kv_offload_dir

    def map(self, req: ProtoMessage, *, session_id: int = 0) -> MappedRequest:
        caps = self._capabilities
        vocab_size = int(caps.model.vocab_size) if caps.HasField("model") else 0
        max_seq_len = int(caps.model.max_seq_len) if caps.HasField("model") else 4096
        cp_size = max(1, int(caps.parallel.cp)) if caps.HasField("parallel") else 1

        prompt_tokens = [int(t) for t in req.prompt_tokens]
        encoder_tokens = (
            [int(t) for t in req.encoder_input_tokens] if req.encoder_input_tokens else None
        )

        # Effective max_tokens derivation & clamping (REQ-40 / PI-04).
        # When max_seq_len == 0 (unbounded/unspecified in capabilities), do not artificially clamp.
        derived_max = (
            max(1, max_seq_len - (len(prompt_tokens) // cp_size)) if max_seq_len > 0 else 0
        )
        stop = req.stop
        if stop.HasField("max_tokens"):
            req_max = int(stop.max_tokens)
            if derived_max > 0 and req_max > derived_max:
                effective_max_tokens = derived_max
                max_tokens_clamped = True
            else:
                effective_max_tokens = req_max
                max_tokens_clamped = False
        else:
            effective_max_tokens = derived_max if derived_max > 0 else 2048
            max_tokens_clamped = False

        end_id = int(stop.end_id)
        pad_id = int(stop.pad_id) if stop.HasField("pad_id") else end_id
        ignore_eos = bool(stop.ignore_eos)
        stop_sequences = [[int(t) for t in seq.tokens] for seq in stop.sequences]
        bad_sequences = [[int(t) for t in seq.tokens] for seq in stop.bad_sequences]

        # request.proto defines stop.ignore_eos as ignoring end_id only while
        # leaving stop.sequences unaffected. Because base_worker clears stop_words when
        # SamplingParams.ignore_eos is True, suppress end_id (-1) instead when stop_sequences
        # are present while keeping MappedRequest.end_id / MappedRequest.ignore_eos intact.
        sp_end_id = -1 if (ignore_eos and stop_sequences) else end_id
        sp_ignore_eos = False if (ignore_eos and stop_sequences) else ignore_eos

        # Sampling & beam fields (REQ-20..REQ-35).
        sp_kwargs: dict[str, object] = {
            "max_tokens": effective_max_tokens,
            "end_id": sp_end_id,
            "pad_id": pad_id,
            "ignore_eos": sp_ignore_eos,
            "include_stop_str_in_output": True,  # Protocol-1: engine never strips stop tokens.
            "detokenize": False,
            "add_special_tokens": False,
        }
        if stop.HasField("min_tokens"):
            sp_kwargs["min_tokens"] = int(stop.min_tokens)
        if stop_sequences:
            single_stops = [s[0] for s in stop_sequences if len(s) == 1]
            multi_stops = [s for s in stop_sequences if len(s) > 1]
            if single_stops:
                sp_kwargs["stop_token_ids"] = single_stops
            if multi_stops:
                sp_kwargs["_stop_word_ids"] = multi_stops
        if bad_sequences:
            single_bads = [s[0] for s in bad_sequences if len(s) == 1]
            multi_bads = [s for s in bad_sequences if len(s) > 1]
            if single_bads:
                sp_kwargs["bad_token_ids"] = single_bads
            if multi_bads:
                sp_kwargs["_bad_word_ids"] = multi_bads

        num_sequences = 1
        beam_width = 1
        num_return_beams = 1
        use_beam_search = False
        provided_fields: set[str] = set()
        if req.HasField("sampling"):
            s = req.sampling
            num_sequences = int(s.num_sequences) if s.num_sequences > 0 else 1
            beam_width = int(s.beam_width) if s.beam_width > 0 else 1
            explicit_beam = bool(s.use_beam_search) if s.HasField("use_beam_search") else False
            use_beam_search = explicit_beam or beam_width > 1 or bool(s.beam_width_array)
            if use_beam_search:
                num_return_beams = (
                    int(s.num_return_beams) if s.HasField("num_return_beams") else beam_width
                )
                sp_kwargs["use_beam_search"] = True
                sp_kwargs["best_of"] = beam_width
                sp_kwargs["n"] = num_return_beams
            else:
                num_return_beams = num_sequences
                sp_kwargs["use_beam_search"] = False
                sp_kwargs["n"] = num_sequences
                sp_kwargs["best_of"] = num_sequences

            if s.beam_width_array:
                sp_kwargs["beam_width_array"] = [int(x) for x in s.beam_width_array]

            for fname in (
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
                if s.HasField(fname):
                    sp_kwargs[fname] = float(getattr(s, fname))
                    provided_fields.add(fname)

            for fname in (
                "top_k",
                "top_p_reset_ids",
                "seed",
                "prompt_ignore_length",
                "no_repeat_ngram_size",
                "early_stopping",
            ):
                if s.HasField(fname):
                    sp_kwargs[fname] = int(getattr(s, fname))
                    provided_fields.add(fname)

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
            if out.HasField("logprobs"):
                want_logprobs = int(out.logprobs)
                sp_kwargs["logprobs"] = want_logprobs
            if out.HasField("logprob_rank"):
                want_logprob_rank = bool(out.logprob_rank)
            if out.HasField("prompt_logprobs"):
                want_prompt_logprobs = int(out.prompt_logprobs)
                sp_kwargs["prompt_logprobs"] = want_prompt_logprobs
            if out.HasField("prompt_logprob_rank"):
                want_prompt_logprob_rank = bool(out.prompt_logprob_rank)
            if out.HasField("tensors"):
                t = out.tensors
                want_context_logits = bool(t.context_logits)
                want_generation_logits = bool(t.generation_logits)
                want_encoder_output = bool(t.encoder_output)
                want_routed_experts = bool(t.routed_experts)
                want_additional_context = list(t.additional_context)
                want_additional_generation = list(t.additional_generation)
                sp_kwargs["return_context_logits"] = want_context_logits
                sp_kwargs["return_generation_logits"] = want_generation_logits
                sp_kwargs["return_encoder_output"] = want_encoder_output
                sp_kwargs["return_routed_experts"] = want_routed_experts
                add_all = want_additional_context + want_additional_generation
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

        if want_perf or want_time_breakdown:
            sp_kwargs["return_perf_metrics"] = True

        # GuidedDecoding (REQ-54).
        if req.HasField("guided"):
            sp_kwargs["guided_decoding"] = _try_make_guided_params(req.guided)

        # Named logits_processors (REQ-53).
        processors: list[object] = []
        reg_names = list(req.logits_processors)
        if reg_names:
            sp_kwargs["apply_batched_logits_processor"] = True
            sp_kwargs["registered_logits_processors"] = reg_names
            for pname in reg_names:
                proc_fn = self._logits_processor_registry.get(pname)
                if proc_fn is not None:
                    processors.append(proc_fn)
        if processors:
            sp_kwargs["logits_processor"] = processors if len(processors) > 1 else processors[0]

        sampling_params = _try_make_native_sampling_params(**sp_kwargs)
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
            if req.kv.HasField("cache_salt"):
                cache_salt = str(req.kv.cache_salt)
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
        if self._negotiated_deliveries is not None:
            eff_deliveries = self._negotiated_deliveries
        elif caps.HasField("tensor"):
            eff_deliveries = {int(d) for d in caps.tensor.deliveries}
        else:
            eff_deliveries = {
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            }
        allow_shm = pb.common_pb2.TENSOR_DELIVERY_SHM in eff_deliveries
        allow_cuda_ipc = pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in eff_deliveries
        mm_input = (
            _map_multimodal(
                req.mm,
                blob_store=self._blob_store,
                session_id=session_id,
                allow_shm=allow_shm,
                allow_cuda_ipc=allow_cuda_ipc,
            )
            if req.HasField("mm")
            else None
        )

        # Disagg (REQ-70..REQ-73).
        phase = int(req.phase)
        disagg_params, parsed_handoff = _map_disagg_params(req, phase=phase)

        # For CONTEXT_ONLY, native trtllm-engine forces 1 token (CAP-15 ctx_forces_single_token=true).
        if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
            sampling_params.max_tokens = 1  # type: ignore[attr-defined]

        arrival_time_ns = int(req.arrival_time_ns) if req.HasField("arrival_time_ns") else None

        return MappedRequest(
            handle=int(req.handle),
            request_id=req.request_id,
            prompt_tokens=prompt_tokens,
            encoder_input_tokens=encoder_tokens,
            phase=phase,
            streaming=bool(req.streaming),
            queue_age_us=int(req.queue_age_us) if req.HasField("queue_age_us") else None,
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
) -> MappedRequest:
    """Functional shortcut for :class:`RequestMapper`."""
    return RequestMapper(
        capabilities,
        blob_store=blob_store,
        lora_registry=lora_registry,
        logits_processor_registry=logits_processor_registry,
        negotiated_deliveries=negotiated_deliveries,
        allowed_kv_offload_dir=allowed_kv_offload_dir,
    ).map(req, session_id=session_id)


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
    "map_request",
]
