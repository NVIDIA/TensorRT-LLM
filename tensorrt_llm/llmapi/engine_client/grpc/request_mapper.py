# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map LLM / serving request inputs to trtllm.engine.v1.Request."""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import datetime
import errno
import json
import math
import mimetypes
import os
import stat
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from urllib.parse import unquote, urlparse

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .blobs import BlobClient, choose_tensor_delivery, encode_tensor_raw
from .capabilities import CapabilityCache, validate_http_media_url
from .handoff import disaggregated_params_to_proto
from .thinking_budget import ThinkingBudgetSpec, resolve_thinking_budget_spec

__all__ = [
    "KV_HINTS_MAX_BYTES_DEFAULT",
    "KV_HINTS_SUPPORTED_VERSIONS_DEFAULT",
    "MappedRequest",
    "PendingBlobUpload",
    "RequestMapper",
    "apply_prompt_truncation",
    "tokenize_stop_sequences",
]

KV_HINTS_MAX_BYTES_DEFAULT = 65536  # 64 KiB native limit
KV_HINTS_SUPPORTED_VERSIONS_DEFAULT = frozenset({"0.1"})

_MODALITY_TO_PROTO: dict[str, int] = {
    "image": pb.common_pb2.MODALITY_IMAGE,
    "video": pb.common_pb2.MODALITY_VIDEO,
    "audio": pb.common_pb2.MODALITY_AUDIO,
}

_LORA_FORMAT_TO_PROTO: dict[str, int] = {
    "": pb.common_pb2.LORA_FORMAT_UNSPECIFIED,
    "hf": pb.common_pb2.LORA_FORMAT_HF,
    "nemo": pb.common_pb2.LORA_FORMAT_NEMO,
}

_LOGPROBS_MODE_TO_PROTO: dict[str, int] = {
    "raw": pb.request_pb2.LOGPROBS_MODE_RAW,
    "processed": pb.request_pb2.LOGPROBS_MODE_PROCESSED,
}

_KV_TRANSFER_MODE_TO_PROTO: dict[str, int] = {
    "dram": pb.request_pb2.KV_TRANSFER_MODE_DRAM,
    "gds": pb.request_pb2.KV_TRANSFER_MODE_GDS,
    "posix_debug_fallback": pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
}

_KV_TRANSFER_MODE_INT_TO_PROTO: dict[int, int] = {
    0: pb.request_pb2.KV_TRANSFER_MODE_DRAM,
    1: pb.request_pb2.KV_TRANSFER_MODE_GDS,
    2: pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
}


@dataclasses.dataclass
class PendingBlobUpload:
    """Deferred BlobService.UploadBlob payload produced by RequestMapper.prepare_request."""

    raw: bytes
    attach: Callable[[ProtoMessage], None]


@dataclasses.dataclass
class MappedRequest:
    """Mapped trtllm.engine.v1.Request together with frontend-side stop metadata."""

    request: ProtoMessage  # request_pb2.Request
    # Index-aligned metadata for Frame.stop_index -> stop_reason resolution:
    # each entry is (stop_reason_value: int | str, token_ids: tuple[int, ...])
    stop_sequence_entries: list[tuple[int | str, tuple[int, ...]]] = dataclasses.field(
        default_factory=list
    )
    # Keepalive refs for CUDA_IPC / SHM tensors attached to this request
    tensor_keepalives: list[object] = dataclasses.field(default_factory=list)
    # Server-side blob_ids uploaded during complete_request_uploads() (for rollback on submit failure)
    uploaded_blob_ids: list[int] = dataclasses.field(default_factory=list)
    # Client-side thinking_token_budget spec (enforced in the client layer, never sent on wire).
    thinking_budget_spec: ThinkingBudgetSpec | None = None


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
    if trunc is not None and trunc > 0 and len(ids) > trunc:
        return ids[-int(trunc) :]
    return ids


def _encode_text_no_special(tokenizer: object, text: str) -> list[int]:
    """Encode a stop/bad string without special tokens using HF/TRT-LLM tokenizer."""
    if tokenizer is None:
        raise ValueError(f"Tokenizer is required to encode string {text!r}")
    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    encode_fn = getattr(hf_tok, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
        return [int(t) for t in ids]  # type: ignore[union-attr]
    raise TypeError(f"Tokenizer {type(tokenizer).__name__} does not implement encode()")


def tokenize_stop_sequences(
    tokenizer: object,
    *,
    stop_token_ids: Sequence[int] | None = None,
    stop_strings: str | Sequence[str] | None = None,
    extra_eos_ids: Sequence[int] | None = None,
) -> list[tuple[int | str, tuple[int, ...]]]:
    """Assemble stop sequences in native REQ-45 order.

    1) stop_token_ids (each length 1)
    2) tokenized stop strings (in request order)
    3) extra EOS ids from generation_config (each length 1)
    """
    entries: list[tuple[int | str, tuple[int, ...]]] = []
    seen_seqs: set[tuple[int, ...]] = set()

    for tid in stop_token_ids or ():
        tid_i = int(tid)
        if tid_i < 0:
            raise ValueError(f"stop_token_ids entry must be non-negative, got {tid_i}")
        seq = (tid_i,)
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            entries.append((tid_i, seq))

    if stop_strings is not None:
        strs = [stop_strings] if isinstance(stop_strings, str) else list(stop_strings)
        for s in strs:
            if not isinstance(s, str) or not s:
                raise ValueError(f"stop strings must be non-empty strings, got {s!r}")
            ids = tuple(_encode_text_no_special(tokenizer, s))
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


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _parse_logit_bias_pair(raw_key: object, raw_val: object, *, source: str) -> tuple[int, float]:
    """Validate and parse one (token_id, bias) pair."""
    if isinstance(raw_key, bool):
        raise ValueError(f"Invalid {source} token id key: {raw_key!r}")
    try:
        tid = int(raw_key)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {source} token id key: {raw_key!r}") from None
    if tid < 0:
        raise ValueError(f"{source} token id must be >= 0, got {tid}")
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        raise ValueError(f"{source}[{tid}] must be a number, got {raw_val!r}")
    fval = float(raw_val)
    if not math.isfinite(fval):
        raise ValueError(f"{source}[{tid}] must be finite, got {fval!r}")
    return tid, fval


def _is_sparse_bias_pair(item: object) -> bool:
    """Return True if item looks like a sparse (token_id, bias) pair rather than a scalar."""
    return isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray))


def _materialize_logit_bias(
    logit_bias: Mapping[object, object] | None,
    embedding_bias: object | None,
) -> list[ProtoMessage]:
    """Convert sparse/dense embedding_bias and/or HTTP logit_bias to repeated LogitBias.

    Supports all three embedding_bias representations:
      (a) Sparse EmbeddingBias: Sequence of (token_id, bias) 2-tuples/pairs;
      (b) Mapping[int | str, float];
      (c) Dense 1-D vector (torch.Tensor, numpy.ndarray, or flat numeric Sequence).
    """
    merged: dict[int, float] = {}

    if embedding_bias is not None:
        if isinstance(embedding_bias, Mapping):
            for raw_key, raw_val in embedding_bias.items():
                tid, fval = _parse_logit_bias_pair(raw_key, raw_val, source="embedding_bias")
                if not (-100.0 <= fval <= 100.0):
                    raise ValueError(
                        f"embedding_bias[{tid}] must be finite in [-100, 100], got {fval!r}"
                    )
                merged[tid] = fval
        elif hasattr(embedding_bias, "detach") or hasattr(embedding_bias, "tolist"):
            vals = (
                embedding_bias.detach().cpu().tolist()  # type: ignore[union-attr]
                if hasattr(embedding_bias, "detach")
                else embedding_bias.tolist()  # type: ignore[union-attr]
            )
            if not isinstance(vals, list):
                raise ValueError(
                    f"Dense embedding_bias must be a 1-D sequence, got {type(vals).__name__}"
                )
            for idx, val in enumerate(vals):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"embedding_bias[{idx}] must be a finite number, got {val!r}")
                fval = float(val)
                if fval != 0.0:
                    if not math.isfinite(fval) or not (-100.0 <= fval <= 100.0):
                        raise ValueError(
                            f"embedding_bias[{idx}] must be finite in [-100, 100], got {fval!r}"
                        )
                    merged[idx] = fval
        elif isinstance(embedding_bias, Sequence) and not isinstance(
            embedding_bias, (str, bytes, bytearray)
        ):
            items = list(embedding_bias)
            if items and _is_sparse_bias_pair(items[0]):
                for idx, entry in enumerate(items):
                    if not _is_sparse_bias_pair(entry) or len(entry) != 2:  # type: ignore[arg-type]
                        raise ValueError(
                            f"Sparse embedding_bias[{idx}] must be a (token_id, bias) pair, got {entry!r}"
                        )
                    tid, fval = _parse_logit_bias_pair(
                        entry[0],  # type: ignore[index]
                        entry[1],  # type: ignore[index]
                        source="embedding_bias",
                    )
                    if not (-100.0 <= fval <= 100.0):
                        raise ValueError(
                            f"embedding_bias[{tid}] must be finite in [-100, 100], got {fval!r}"
                        )
                    merged[tid] = fval
            else:
                for idx, val in enumerate(items):
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        raise ValueError(
                            f"embedding_bias[{idx}] must be a finite number, got {val!r}"
                        )
                    fval = float(val)
                    if fval != 0.0:
                        if not math.isfinite(fval) or not (-100.0 <= fval <= 100.0):
                            raise ValueError(
                                f"embedding_bias[{idx}] must be finite in [-100, 100], got {fval!r}"
                            )
                        merged[idx] = fval
        else:
            raise ValueError(f"Unsupported embedding_bias type: {type(embedding_bias).__name__}")

    if logit_bias:
        for raw_key, raw_val in logit_bias.items():
            tid, fval = _parse_logit_bias_pair(raw_key, raw_val, source="logit_bias")
            if not (-100.0 <= fval <= 100.0):
                raise ValueError(f"logit_bias[{tid}] must be finite in [-100, 100], got {fval!r}")
            merged[tid] = fval

    return [
        pb.request_pb2.LogitBias(token_id=tid, bias=bias) for tid, bias in sorted(merged.items())
    ]


class RequestMapper:
    """Maps LLM / serving parameters to trtllm.engine.v1.Request."""

    def __init__(
        self,
        capabilities: CapabilityCache,
        *,
        tokenizer: object = None,
        blob_client: BlobClient | None = None,
        default_end_id: int | None = None,
        default_pad_id: int | None = None,
        extra_eos_token_ids: Sequence[int] = (),
        reasoning_parser: str | None = None,
        server_role: object = None,
        prefer_shm: bool = False,
        allow_cuda_ipc: bool = False,
        return_perf_metrics_default: bool = False,
        max_inline_tensor_bytes: int | None = None,
        allowed_deliveries: Iterable[int] | None = None,
    ) -> None:
        self._caps = capabilities
        self._tokenizer = tokenizer
        self._blob_client = blob_client
        self._default_end_id = default_end_id
        self._default_pad_id = default_pad_id
        self._extra_eos_token_ids = tuple(int(x) for x in extra_eos_token_ids)
        self._reasoning_parser = reasoning_parser
        self._server_role = server_role
        self._prefer_shm = bool(prefer_shm)
        self._allow_cuda_ipc = bool(allow_cuda_ipc)
        self._return_perf_metrics_default = bool(return_perf_metrics_default)
        self._max_inline_tensor_bytes: int | None = (
            int(max_inline_tensor_bytes)
            if (max_inline_tensor_bytes is not None and int(max_inline_tensor_bytes) > 0)
            else None
        )
        self._allowed_deliveries: tuple[int, ...] | None = (
            tuple(int(d) for d in allowed_deliveries) if allowed_deliveries is not None else None
        )

    def set_session_limits(
        self,
        limits: ProtoMessage | None = None,
        *,
        max_inline_tensor_bytes: int | None = None,
        allowed_deliveries: Iterable[int] | None = None,
    ) -> None:
        """Update session-negotiated inline tensor byte limit and tensor deliveries."""
        if limits is not None:
            lim_inline = int(getattr(limits, "max_inline_tensor_bytes", 0) or 0)
            if lim_inline > 0:
                self._max_inline_tensor_bytes = lim_inline
        if max_inline_tensor_bytes is not None:
            self._max_inline_tensor_bytes = (
                int(max_inline_tensor_bytes) if int(max_inline_tensor_bytes) > 0 else None
            )
        if allowed_deliveries is not None:
            self._allowed_deliveries = tuple(int(d) for d in allowed_deliveries)

    def _effective_tensor_transport(self) -> tuple[list[int], int]:
        """Return (effective_deliveries, effective_max_inline_bytes) honoring SessionLimits."""
        caps_deliv: list[int] = []
        caps_max_inline = 0
        if self._caps.capabilities.HasField("tensor"):
            caps_deliv = [int(d) for d in self._caps.capabilities.tensor.deliveries]
            caps_max_inline = int(self._caps.capabilities.tensor.max_inline_bytes)

        if self._allowed_deliveries is not None:
            if caps_deliv:
                caps_set = set(caps_deliv)
                supported_deliv = [d for d in self._allowed_deliveries if d in caps_set]
            else:
                supported_deliv = list(self._allowed_deliveries)
        elif self._blob_client is not None:
            blob_allowed = getattr(self._blob_client, "_allowed_deliveries", None)
            if blob_allowed is not None:
                supported_deliv = (
                    [d for d in caps_deliv if d in blob_allowed]
                    if caps_deliv
                    else [int(d) for d in blob_allowed]
                )
            else:
                supported_deliv = caps_deliv
        else:
            supported_deliv = caps_deliv

        if self._max_inline_tensor_bytes is not None and self._max_inline_tensor_bytes > 0:
            max_inline = (
                min(caps_max_inline, self._max_inline_tensor_bytes)
                if caps_max_inline > 0
                else self._max_inline_tensor_bytes
            )
        else:
            max_inline = caps_max_inline

        return supported_deliv, max_inline

    def _resolve_end_and_pad_id(self, sampling_params: object | None) -> tuple[int, int]:
        end_id = getattr(sampling_params, "end_id", None)
        if end_id is None:
            end_id = self._default_end_id
        if end_id is None and self._tokenizer is not None:
            hf_tok = getattr(self._tokenizer, "tokenizer", None) or self._tokenizer
            tok_eos = getattr(hf_tok, "eos_token_id", None)
            if isinstance(tok_eos, (list, tuple)) and tok_eos:
                end_id = int(tok_eos[0])
            elif isinstance(tok_eos, int) and not isinstance(tok_eos, bool):
                end_id = int(tok_eos)
        if end_id is None and self._caps.capabilities.HasField("model"):
            if self._caps.capabilities.model.eos_token_ids:
                end_id = int(self._caps.capabilities.model.eos_token_ids[0])
        if end_id is None:
            raise ValueError(
                "Cannot materialize required stop.end_id: no end_id or tokenizer eos_token_id available"
            )

        pad_id = getattr(sampling_params, "pad_id", None)
        if pad_id is None:
            pad_id = self._default_pad_id
        if pad_id is None and self._tokenizer is not None:
            hf_tok = getattr(self._tokenizer, "tokenizer", None) or self._tokenizer
            tok_pad = getattr(hf_tok, "pad_token_id", None)
            if isinstance(tok_pad, int) and not isinstance(tok_pad, bool):
                pad_id = int(tok_pad)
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
        multimodal_input: Mapping[str, object] | None = None,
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
        reasoning_parser: str | None = None,
        chat_template_kwargs: Mapping[str, object] | None = None,
        tokenizer: object | None = None,
        prompt_adapter_request: object | None = None,
        return_expanded_prompt: bool = False,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        extra_handoff_attributes: str | None = None,
        validate: bool = True,
        max_request_bytes: int = 0,
    ) -> tuple[MappedRequest, list[PendingBlobUpload]]:
        """Synchronously build and validate a trtllm.engine.v1.Request without starting network RPCs.

        Returns ``(mapped, pending_uploads)``. When ``pending_uploads`` is empty, ``mapped`` is
        already complete and validated (when ``validate=True``). When non-empty, callers must
        await ``complete_request_uploads(mapped, pending_uploads, ...)`` before submitting so no
        ``UploadBlob`` RPC is ever started and abandoned synchronously.
        """
        if prompt_adapter_request is not None:
            raise ValueError("prompt_adapter_request is deprecated and not supported")

        tok = tokenizer if tokenizer is not None else self._tokenizer
        sp = sampling_params

        raw_lp = getattr(sp, "logits_processor", None) if sp is not None else None
        if raw_lp is not None:
            if isinstance(raw_lp, (list, tuple)) and not raw_lp:
                pass
            else:
                raise ValueError(
                    "Arbitrary Python callable logits_processor is not supported over trtllm.engine.v1; "
                    "use thinking_budget or named registered logits_processors instead"
                )

        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty")

        prompt_ids = apply_prompt_truncation(prompt_token_ids, sp)

        # Disagg phase & DisaggParams (REQ-05, REQ-70..73).
        # Pass the gen engine's transfer_backend strictly as a fallback when ctx kv.transfer_backend
        # is empty so existing ctx transfer_backend / SignedHandoff is never overwritten.
        fallback_transfer_backend = ""
        if self._caps.capabilities.HasField("disagg"):
            fallback_transfer_backend = self._caps.capabilities.disagg.transfer_backend
        ctx_instance_id = (
            str(getattr(disaggregated_params, "ctx_instance_id", "") or "")
            if disaggregated_params is not None
            else ""
        )
        phase, disagg_proto = disaggregated_params_to_proto(
            disaggregated_params,
            server_role=self._server_role,
            transfer_backend=fallback_transfer_backend,
            ctx_instance_id=ctx_instance_id,
            extra_handoff_attributes=extra_handoff_attributes,
        )

        # If generation_only has orig_elapsed_s, convert to queue_age_us (REQ-07) unless gen-first.
        # Distinguish caller-explicit queue_age_us (always attached so CapabilityCache rejects when
        # caps.sched.queue_age is False) from implicitly derived orig_elapsed_s (only attached when
        # the target engine advertises caps.sched.queue_age).
        explicit_queue_age = queue_age_us is not None
        eff_queue_age_us = queue_age_us
        if (
            not explicit_queue_age
            and disaggregated_params is not None
            and phase == pb.common_pb2.PHASE_GENERATION_ONLY
        ):
            orig_elapsed_s = getattr(disaggregated_params, "orig_elapsed_s", None)
            if orig_elapsed_s is not None:
                is_gen_first = (
                    disagg_proto is not None
                    and disagg_proto.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
                )
                if not is_gen_first:
                    if isinstance(orig_elapsed_s, bool) or not isinstance(
                        orig_elapsed_s, (int, float)
                    ):
                        raise ValueError(f"orig_elapsed_s must be a number, got {orig_elapsed_s!r}")
                    if not math.isfinite(orig_elapsed_s) or orig_elapsed_s < 0:
                        raise ValueError(
                            f"orig_elapsed_s must be finite >= 0, got {orig_elapsed_s!r}"
                        )
                    eff_queue_age_us = int(round(float(orig_elapsed_s) * 1_000_000))

        # Request.handle is proto3 `optional uint64 handle = 1`; setting handle=int(handle)
        # explicitly marks presence even when handle == 0.
        req = pb.request_pb2.Request(
            handle=int(handle),
            request_id=str(request_id)[:128],
            prompt_tokens=prompt_ids,
            phase=phase,
            streaming=bool(streaming),
        )
        if encoder_input_tokens:
            req.encoder_input_tokens.extend(int(t) for t in encoder_input_tokens)
        if eff_queue_age_us is not None:
            if (
                isinstance(eff_queue_age_us, bool)
                or not isinstance(eff_queue_age_us, int)
                or eff_queue_age_us < 0
            ):
                raise ValueError(
                    f"queue_age_us must be a non-negative int, got {eff_queue_age_us!r}"
                )
            queue_age_supported = bool(
                self._caps.capabilities.HasField("sched")
                and self._caps.capabilities.sched.queue_age
            )
            if explicit_queue_age or queue_age_supported:
                req.queue_age_us = int(eff_queue_age_us)
        if arrival_time_ns is not None:
            req.arrival_time_ns = int(arrival_time_ns)

        if disagg_proto is not None:
            req.disagg.CopyFrom(disagg_proto)

        # SamplingParams (REQ-20..35)
        self._fill_sampling(req, sp, logit_bias=logit_bias)

        # StopParams (REQ-40..46)
        stop_entries = self._fill_stop(req, sp, tok, phase=phase)

        # OutputOptions (REQ-47..51, REQ-56)
        self._fill_output(
            req,
            sp,
            return_expanded_prompt=return_expanded_prompt,
            return_time_breakdown=return_time_breakdown,
            return_decoding_stats=return_decoding_stats,
        )

        # Client-side thinking_token_budget (validated and kept on MappedRequest, never on wire)
        thinking_budget_spec = resolve_thinking_budget_spec(
            sp,
            tok,
            reasoning_parser=reasoning_parser or self._reasoning_parser,
            chat_template_kwargs=dict(chat_template_kwargs)
            if isinstance(chat_template_kwargs, Mapping)
            else None,
        )
        if thinking_budget_spec is not None:
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                caps = self._caps.capabilities
                if (
                    caps.HasField("disagg")
                    and caps.disagg.phases
                    and pb.common_pb2.PHASE_AGGREGATED not in caps.disagg.phases
                ):
                    raise ValueError(
                        "thinking_token_budget is not supported on a generation-only engine "
                        "that does not advertise PHASE_AGGREGATED"
                    )
            if sp is not None:
                use_beam_search = bool(getattr(sp, "use_beam_search", False))
                has_bwa = bool(getattr(sp, "beam_width_array", None))
                n = int(getattr(sp, "n", 1) or 1)
                best_of = getattr(sp, "best_of", None)
                if (
                    use_beam_search
                    or has_bwa
                    or n > 1
                    or (best_of is not None and int(best_of) > 1)
                ):
                    raise ValueError(
                        "thinking_token_budget with n > 1, best_of > 1, or beam search "
                        "is not supported on engine gRPC client"
                    )
            if not req.streaming:
                req.streaming = True

        # Named logits_processors (REQ-53)
        if logits_processor_names:
            req.logits_processors.extend(str(name) for name in logits_processor_names)

        # GuidedDecoding (REQ-54)
        self._fill_guided(req, sp)

        # LoraRef (REQ-55)
        if lora_request is not None:
            self._fill_lora(req, lora_request)

        # SchedulingParams (REQ-60..65)
        self._fill_scheduling(
            req,
            priority=priority,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
            phase=phase,
        )

        # KvParams (REQ-66..68)
        self._fill_kv(
            req,
            cache_salt=cache_salt,
            retention=kv_cache_retention_config,
            kv_hints=kv_hints,
        )

        # TraceContext (REQ-69)
        self._fill_trace(req, trace_headers)

        # MultimodalInput (REQ-10..17)
        keepalives: list[object] = []
        pending_uploads: list[PendingBlobUpload] = []
        try:
            if multimodal_input:
                keepalives, pending_uploads = self._prepare_multimodal(
                    req, multimodal_input, handle=handle
                )

            if (
                thinking_budget_spec is not None
                and phase == pb.common_pb2.PHASE_GENERATION_ONLY
                and not (
                    req.HasField("mm") and int(req.mm.mode) != pb.request_pb2.MULTIMODAL_MODE_NONE
                )
                and req.HasField("disagg")
                and req.disagg.HasField("handoff")
            ):
                ho_bytes = req.disagg.handoff.handoff_bytes
                if ho_bytes:
                    ho_check = pb.disagg_pb2.KvHandoff()
                    try:
                        ho_check.ParseFromString(ho_bytes)
                    except (DecodeError, ValueError, TypeError):
                        ho_check = None
                    if ho_check is not None and (
                        ho_check.HasField("multimodal")
                        or (
                            ho_check.HasField("expanded_prompt_tokens")
                            and bool(ho_check.expanded_prompt_tokens.tokens)
                        )
                    ):
                        raise ValueError(
                            "thinking_token_budget is not supported on disaggregated "
                            "generation_only requests carrying multimodal handoff state "
                            "without local multimodal inputs"
                        )

            if validate:
                eff_max = (
                    max(1, max_request_bytes - len(pending_uploads) * 96)
                    if (pending_uploads and max_request_bytes > 0)
                    else max_request_bytes
                )
                self._caps.validate_request(req, max_request_bytes=eff_max)
        except BaseException:
            self._cleanup_prepared_shm(handle, keepalives)
            raise

        mapped = MappedRequest(
            request=req,
            stop_sequence_entries=stop_entries,
            tensor_keepalives=keepalives,
            thinking_budget_spec=thinking_budget_spec,
        )
        return mapped, pending_uploads

    def _cleanup_prepared_shm(self, handle: int, keepalives: Sequence[object]) -> None:
        if self._blob_client is not None and int(handle) != 0:
            self._blob_client.cleanup_handle_shm(handle)
        for ka in keepalives:
            if isinstance(ka, pb.common_pb2.ShmLocation):
                try:
                    wire_codec.unlink_shm(ka)
                except (OSError, ValueError, PermissionError):
                    pass
            else:
                wire_codec.close_cuda_ipc_keepalive(ka)

    @staticmethod
    async def _release_uploaded_blobs_safely(
        client: BlobClient | None, blob_ids: Sequence[int]
    ) -> None:
        """Best-effort rollback of uploaded server blobs even under repeated cancellation."""
        ids = [int(b) for b in blob_ids if int(b) != 0]
        if not ids or client is None:
            return
        task = asyncio.ensure_future(client.release_blobs(blob_ids=ids))
        try:
            await asyncio.shield(task)
        except BaseException:
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    async def complete_request_uploads(
        self,
        mapped: MappedRequest,
        pending_uploads: Sequence[PendingBlobUpload],
        *,
        validate: bool = True,
        max_request_bytes: int = 0,
    ) -> MappedRequest:
        """Execute deferred UploadBlob RPCs for a request prepared by prepare_request()."""
        if pending_uploads:
            client = self._blob_client if self._blob_client is not None else BlobClient(None)
            uploaded_blob_ids: list[int] = []
            try:
                for item in pending_uploads:
                    loc = await client.upload_blob(item.raw)
                    bid = int(getattr(loc, "blob_id", 0) or 0)
                    if bid:
                        uploaded_blob_ids.append(bid)
                    item.attach(loc)
                if validate:
                    self._caps.validate_request(mapped.request, max_request_bytes=max_request_bytes)
            except BaseException:
                if uploaded_blob_ids:
                    await self._release_uploaded_blobs_safely(client, uploaded_blob_ids)
                raise
            if uploaded_blob_ids:
                mapped.uploaded_blob_ids.extend(uploaded_blob_ids)
        return mapped

    async def map_request(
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
        multimodal_input: Mapping[str, object] | None = None,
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
        reasoning_parser: str | None = None,
        chat_template_kwargs: Mapping[str, object] | None = None,
        tokenizer: object | None = None,
        prompt_adapter_request: object | None = None,
        return_expanded_prompt: bool = False,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        extra_handoff_attributes: str | None = None,
        validate: bool = True,
        max_request_bytes: int = 0,
    ) -> MappedRequest:
        """Build and validate a complete trtllm.engine.v1.Request."""
        mapped, pending_uploads = self.prepare_request(
            handle=handle,
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            encoder_input_tokens=encoder_input_tokens,
            sampling_params=sampling_params,
            streaming=streaming,
            lora_request=lora_request,
            disaggregated_params=disaggregated_params,
            multimodal_input=multimodal_input,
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
            extra_handoff_attributes=extra_handoff_attributes,
            validate=validate,
            max_request_bytes=max_request_bytes,
        )
        if pending_uploads:
            try:
                await self.complete_request_uploads(
                    mapped,
                    pending_uploads,
                    validate=validate,
                    max_request_bytes=max_request_bytes,
                )
            except BaseException:
                self._cleanup_prepared_shm(handle, mapped.tensor_keepalives)
                raise
        return mapped

    def _fill_sampling(
        self,
        req: ProtoMessage,
        sp: object | None,
        *,
        logit_bias: Mapping[object, object] | None,
    ) -> None:
        proto = req.sampling
        if sp is None:
            proto.num_sequences = 1
            proto.beam_width = 1
            if logit_bias:
                proto.logit_bias.extend(_materialize_logit_bias(logit_bias, None))
            return

        use_beam = bool(getattr(sp, "use_beam_search", False))
        n = int(getattr(sp, "n", 1) or 1)
        best_of_raw = getattr(sp, "best_of", None)
        best_of = int(best_of_raw) if best_of_raw is not None else n
        if best_of < n:
            raise ValueError(f"best_of ({best_of}) must be >= n ({n})")

        bwa_raw = getattr(sp, "beam_width_array", None)
        bwa_ints: list[int] = []
        if bwa_raw is not None:
            if not isinstance(bwa_raw, Sequence) or isinstance(bwa_raw, (str, bytes, bytearray)):
                raise ValueError(f"sampling.beam_width_array must be a sequence, got {bwa_raw!r}")
            for elem in bwa_raw:
                if isinstance(elem, bool) or not isinstance(elem, int) or elem <= 0:
                    raise ValueError(
                        "sampling.beam_width_array must be positive and non-decreasing"
                    )
                bwa_ints.append(int(elem))
            if any(bwa_ints[i] > bwa_ints[i + 1] for i in range(len(bwa_ints) - 1)):
                raise ValueError("sampling.beam_width_array must be positive and non-decreasing")

        is_beam = use_beam or bool(bwa_ints)
        if is_beam:
            beam_w = max(best_of, max(bwa_ints)) if bwa_ints else best_of
            if n > beam_w:
                raise ValueError(f"n ({n}) must be <= effective beam_width ({beam_w})")
            proto.num_sequences = 1
            proto.beam_width = beam_w
            proto.use_beam_search = True
            if n != beam_w:
                proto.num_return_beams = n
            if bwa_ints:
                proto.beam_width_array.extend(bwa_ints)
        else:
            proto.num_sequences = best_of
            proto.beam_width = 1

        provided = getattr(sp, "_request_provided_fields", None)

        def _should_send(name: str) -> bool:
            val = getattr(sp, name, None)
            if val is None:
                return False
            if provided is not None:
                return name in provided
            return True

        float_map = (
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_p_decay", "top_p_decay"),
            ("top_p_min", "top_p_min"),
            ("min_p", "min_p"),
            ("repetition_penalty", "repetition_penalty"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
            ("length_penalty", "length_penalty"),
            ("beam_search_diversity_rate", "beam_search_diversity_rate"),
        )
        for attr, pfield in float_map:
            if _should_send(attr):
                val = getattr(sp, attr)
                if isinstance(val, bool) or not math.isfinite(float(val)):
                    raise ValueError(f"sampling.{pfield} must be a finite float, got {val!r}")
                setattr(proto, pfield, float(val))

        int_map = (
            ("top_k", "top_k"),
            ("top_p_reset_ids", "top_p_reset_ids"),
            ("seed", "seed"),
            ("prompt_ignore_length", "prompt_ignore_length"),
            ("no_repeat_ngram_size", "no_repeat_ngram_size"),
            ("early_stopping", "early_stopping"),
        )
        for attr, pfield in int_map:
            if _should_send(attr):
                val = getattr(sp, attr)
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"sampling.{pfield} must be an int, got {val!r}")
                if pfield == "prompt_ignore_length" and val == 0 and provided is None:
                    continue
                setattr(proto, pfield, int(val))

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
            mode_str = str(getattr(lp_mode, "value", lp_mode)).lower()
            proto_mode = _LOGPROBS_MODE_TO_PROTO.get(
                mode_str, pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED
            )
            if proto_mode != pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED:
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
        req: ProtoMessage,
        sp: object | None,
        tokenizer: object,
        *,
        phase: int,
    ) -> list[tuple[int | str, tuple[int, ...]]]:
        del phase
        end_id, pad_id = self._resolve_end_and_pad_id(sp)
        stop_proto = req.stop
        stop_proto.end_id = end_id
        stop_proto.pad_id = pad_id

        if sp is None:
            return []

        max_tokens = getattr(sp, "max_tokens", None)
        if max_tokens is not None:
            if isinstance(max_tokens, bool) or int(max_tokens) < 1:
                raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
            stop_proto.max_tokens = int(max_tokens)

        min_tokens = getattr(sp, "min_tokens", None)
        if min_tokens is not None and int(min_tokens) > 0:
            stop_proto.min_tokens = int(min_tokens)

        ignore_eos = bool(getattr(sp, "ignore_eos", False))
        stop_proto.ignore_eos = ignore_eos

        stop_entries: list[tuple[int | str, tuple[int, ...]]] = []
        if not ignore_eos:
            stop_token_ids = getattr(sp, "stop_token_ids", None)
            stop_strs = getattr(sp, "stop", None)
            user_entries = tokenize_stop_sequences(
                tokenizer,
                stop_token_ids=stop_token_ids,
                stop_strings=stop_strs,
            )
            extra_eos = [x for x in self._extra_eos_token_ids if x != end_id]
            if self._caps.capabilities.HasField("stop"):
                max_seq = int(self._caps.capabilities.stop.max_sequences)
                if max_seq <= 0:
                    extra_eos = []
                else:
                    seen_seqs = {seq for _label, seq in user_entries}
                    remaining = max(0, max_seq - len(user_entries))
                    dedup_extra: list[int] = []
                    for tid in extra_eos:
                        if remaining <= 0:
                            break
                        seq = (int(tid),)
                        if seq not in seen_seqs:
                            seen_seqs.add(seq)
                            dedup_extra.append(int(tid))
                            remaining -= 1
                    extra_eos = dedup_extra
            stop_entries = list(user_entries)
            if extra_eos:
                seen_seqs = {seq for _label, seq in stop_entries}
                for tid in extra_eos:
                    tid_i = int(tid)
                    seq = (tid_i,)
                    if seq not in seen_seqs:
                        seen_seqs.add(seq)
                        stop_entries.append((tid_i, seq))
            for _label, seq in stop_entries:
                stop_proto.sequences.append(pb.common_pb2.TokenSeq(tokens=list(seq)))

        bad_token_ids = getattr(sp, "bad_token_ids", None)
        bad_strs = getattr(sp, "bad", None)
        if bad_token_ids or bad_strs:
            bad_entries = tokenize_stop_sequences(
                tokenizer,
                stop_token_ids=bad_token_ids,
                stop_strings=bad_strs,
            )
            for _label, seq in bad_entries:
                stop_proto.bad_sequences.append(pb.common_pb2.TokenSeq(tokens=list(seq)))

        return stop_entries

    def _fill_output(
        self,
        req: ProtoMessage,
        sp: object | None,
        *,
        return_expanded_prompt: bool,
        return_time_breakdown: bool,
        return_decoding_stats: bool,
    ) -> None:
        caps_metrics = (
            self._caps.capabilities.metrics if self._caps.capabilities.HasField("metrics") else None
        )
        perf_supported = bool(caps_metrics is not None and caps_metrics.perf)
        forced_perf = bool(caps_metrics is not None and caps_metrics.forced_perf)
        explicit_perf = bool(getattr(sp, "return_perf_metrics", False)) if sp is not None else False
        # Per CAP-08 forced_perf semantics, the server returns RequestTiming automatically without
        # output.metrics.perf=True (and rejects output.metrics.perf=True when caps.metrics.perf is
        # False). Only emit output.metrics.perf=True when perf is advertised, or when explicit_perf
        # is requested with neither perf nor forced_perf (so validation rejects unsupported perf).
        if forced_perf and not perf_supported:
            emit_perf = False
        else:
            emit_perf = explicit_perf or (self._return_perf_metrics_default and perf_supported)
        want_tb = bool(return_time_breakdown) or (
            (emit_perf or forced_perf)
            and bool(caps_metrics is not None and caps_metrics.time_breakdown)
        )
        if sp is None and not (
            return_expanded_prompt or emit_perf or want_tb or return_decoding_stats
        ):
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
                if int(lp) < 0:
                    raise ValueError(f"logprobs must be >= 0, got {lp}")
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
                if int(plp) < 0:
                    raise ValueError(f"prompt_logprobs must be >= 0, got {plp}")
                out.prompt_logprobs = int(plp)
                if explicit_plp_rank is not None:
                    want_plp_rank = bool(explicit_plp_rank)
                elif not rank_supported or (int(plp) == 0 and plp_simple):
                    want_plp_rank = False
                else:
                    want_plp_rank = True
                # Set prompt_logprob_rank explicitly when explicitly requested or when it differs
                # from the inherited logprob_rank (which defaults to True when unset).
                inherited_rank = True if effective_lp_rank is None else effective_lp_rank
                if explicit_plp_rank is not None or want_plp_rank != inherited_rank:
                    out.prompt_logprob_rank = want_plp_rank
                any_set = True

            ret_ctx = bool(getattr(sp, "return_context_logits", False))
            ret_gen = bool(getattr(sp, "return_generation_logits", False))
            ret_enc = bool(getattr(sp, "return_encoder_output", False))
            ret_re = bool(getattr(sp, "return_routed_experts", False))
            add_outputs = list(getattr(sp, "additional_model_outputs", None) or ())
            if ret_ctx or ret_gen or ret_enc or ret_re or add_outputs:
                tr = out.tensors
                tr.context_logits = ret_ctx
                tr.generation_logits = ret_gen
                tr.encoder_output = ret_enc
                tr.routed_experts = ret_re
                if add_outputs:
                    ctx_names: set[str] = set()
                    gen_names: set[str] = set()
                    if self._caps.capabilities.HasField("outputs"):
                        for spec in self._caps.capabilities.outputs.additional_names:
                            if spec.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT:
                                ctx_names.add(spec.name)
                            elif spec.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION:
                                gen_names.add(spec.name)
                    for name in add_outputs:
                        if name in ctx_names:
                            tr.additional_context.append(name)
                        elif name in gen_names:
                            tr.additional_generation.append(name)
                        else:
                            tr.additional_generation.append(name)
                any_set = True

        if emit_perf or want_tb or return_decoding_stats:
            out.metrics.perf = emit_perf
            out.metrics.time_breakdown = want_tb
            out.metrics.decoding_stats = bool(return_decoding_stats)
            any_set = True

        if return_expanded_prompt:
            out.return_expanded_prompt = True
            any_set = True

        if any_set:
            req.output.CopyFrom(out)

    def _fill_guided(self, req: ProtoMessage, sp: object | None) -> None:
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
            raise ValueError(
                f"Only one guided_decoding kind may be set, got {[c[0] for c in chosen]}"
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
            req.guided.choice.choices.extend(str(c) for c in val)  # type: ignore[union-attr]

    def _fill_lora(self, req: ProtoMessage, lora_request: object) -> None:
        adapter_id = getattr(lora_request, "lora_int_id", None)
        if adapter_id is None:
            adapter_id = getattr(lora_request, "adapter_id", None)
        if isinstance(adapter_id, bool) or not isinstance(adapter_id, int) or adapter_id < 0:
            raise ValueError(
                f"lora_request.lora_int_id must be a non-negative int, got {adapter_id!r}"
            )
        name = str(
            getattr(lora_request, "lora_name", None) or getattr(lora_request, "name", "") or ""
        )
        path = getattr(lora_request, "lora_path", None) or getattr(lora_request, "path", None)
        src = str(getattr(lora_request, "lora_ckpt_source", None) or "").lower()
        fmt = _LORA_FORMAT_TO_PROTO.get(src, pb.common_pb2.LORA_FORMAT_UNSPECIFIED)
        ref = pb.request_pb2.LoraRef(adapter_id=int(adapter_id), name=name, format=fmt)
        if path:
            ref.path = str(path)
        req.lora.CopyFrom(ref)

    def _fill_scheduling(
        self,
        req: ProtoMessage,
        *,
        priority: float | None,
        scheduling_params: object | None,
        conversation_params: object | None,
        phase: int,
    ) -> None:
        sched = pb.request_pb2.SchedulingParams()
        any_set = False

        if priority is not None:
            if isinstance(priority, bool) or not isinstance(priority, (int, float)):
                raise ValueError(f"priority must be a float in [0, 1], got {priority!r}")
            fprio = float(priority)
            if not math.isfinite(fprio) or not (0.0 <= fprio <= 1.0):
                raise ValueError(f"priority must be finite in [0, 1], got {priority!r}")
            sched.priority = fprio
            any_set = True

        if scheduling_params is not None:
            dp_rank = getattr(scheduling_params, "attention_dp_rank", None)
            if dp_rank is not None:
                if int(dp_rank) < 0:
                    raise ValueError(f"attention_dp_rank must be >= 0, got {dp_rank}")
                sched.attention_dp_rank = int(dp_rank)
                any_set = True
            dp_relax = getattr(scheduling_params, "attention_dp_relax", None)
            if dp_relax is False or (dp_relax is not None and dp_rank is not None):
                sched.attention_dp_relax = bool(dp_relax)
                any_set = True
            hierarchy = getattr(scheduling_params, "agent_hierarchy", None)
            if hierarchy:
                for agent_type, node_id in hierarchy:
                    sched.agent_hierarchy.append(
                        pb.request_pb2.AgentHierarchyNode(
                            agent_type=str(agent_type), node_id=int(node_id)
                        )
                    )
                any_set = True
            affinity = getattr(scheduling_params, "subagent_affinity_id", None)
            if affinity is not None and phase != pb.common_pb2.PHASE_GENERATION_ONLY:
                sched.subagent_affinity_id = str(affinity)
                any_set = True

        if conversation_params is not None:
            cid = getattr(conversation_params, "conversation_id", None)
            if isinstance(conversation_params, str):
                cid = conversation_params
            if cid:
                sched.conversation_id = str(cid)
                any_set = True

        if any_set:
            req.sched.CopyFrom(sched)

    def _fill_kv(
        self,
        req: ProtoMessage,
        *,
        cache_salt: str | None,
        retention: object | None,
        kv_hints: object | None,
    ) -> None:
        kv = pb.request_pb2.KvParams()
        any_set = False

        if cache_salt is not None:
            s = str(cache_salt)
            if len(s.encode("utf-8")) > 256:
                raise ValueError("cache_salt must be <= 256 UTF-8 bytes")
            kv.cache_salt = s
            any_set = True

        if retention is not None:
            ret_proto = self._map_kv_retention(retention)
            kv.retention.CopyFrom(ret_proto)
            any_set = True

        if kv_hints is not None:
            hints_proto = self._map_kv_hints(kv_hints)
            if hints_proto is not None:
                kv.hints.CopyFrom(hints_proto)
                any_set = True

        if any_set:
            req.kv.CopyFrom(kv)

    def _map_kv_retention(self, retention: object) -> ProtoMessage:
        decode_prio = getattr(retention, "decode_retention_priority", None)
        if decode_prio is None:
            decode_prio = getattr(retention, "decode_priority", 35)
        decode_dur = getattr(retention, "decode_duration_ms", None)
        tmode = _resolve_kv_transfer_mode(getattr(retention, "transfer_mode", None))
        ret = pb.request_pb2.KvRetention(
            decode_priority=int(decode_prio),
            transfer_mode=tmode,
        )
        if decode_dur is not None:
            ret.decode_duration_ms = _duration_to_ms(decode_dur)
        directory = getattr(retention, "directory", None)
        if directory:
            ret.directory = str(directory)
        ranges = getattr(retention, "token_range_retention_configs", None)
        if ranges is None:
            ranges = getattr(retention, "ranges", ())
        for r in ranges or ():
            r_start = int(getattr(r, "token_start", 0))
            r_end = getattr(r, "token_end", None)
            r_prio = int(getattr(r, "priority", 35))
            r_dur = getattr(r, "duration_ms", None)
            tr = pb.request_pb2.TokenRangeRetention(token_start=r_start, priority=r_prio)
            if r_end is not None:
                tr.token_end = int(r_end)
            if r_dur is not None:
                tr.duration_ms = _duration_to_ms(r_dur)
            ret.ranges.append(tr)
        return ret

    def _map_kv_hints(self, kv_hints: object) -> ProtoMessage:
        """Convert KvHintsEnvelope (Pydantic/dict) to request_pb2.KvHints with version & size admission."""
        model_dump = getattr(kv_hints, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump(mode="json")
            if not isinstance(dumped, Mapping):
                raise ValueError(
                    f"kv_hints.model_dump() must return a mapping, got {type(dumped).__name__}"
                )
            data: dict[str, object] = dict(dumped)
        elif isinstance(kv_hints, Mapping):
            data = dict(kv_hints)
        else:
            raise ValueError(
                f"kv_hints must be a mapping or Pydantic model, got {type(kv_hints).__name__}"
            )

        allowed_versions = KV_HINTS_SUPPORTED_VERSIONS_DEFAULT
        max_bytes = KV_HINTS_MAX_BYTES_DEFAULT
        if self._caps.capabilities.HasField("kv") and self._caps.capabilities.kv.HasField("hints"):
            hc = self._caps.capabilities.kv.hints
            if hc.versions:
                allowed_versions = frozenset(hc.versions)
            if hc.max_bytes > 0:
                max_bytes = int(hc.max_bytes)

        version = str(data.get("protocol_version", ""))
        if version not in allowed_versions:
            raise ValueError(
                f"kv_hints.protocol_version={version!r} is not supported (allowed: {sorted(allowed_versions)})"
            )

        raw_size = len(_canonical_json_bytes(data))
        if raw_size > max_bytes:
            raise ValueError(
                f"kv_hints serialized size {raw_size} exceeds maximum {max_bytes} bytes"
            )

        known_top = {"protocol_version", "message_id", "actions"}
        extra_top = {k: v for k, v in data.items() if k not in known_top}
        hints_proto = pb.request_pb2.KvHints(
            protocol_version=version,
            message_id=str(data.get("message_id", "")),
        )
        if extra_top:
            hints_proto.extra_fields = _canonical_json_bytes(extra_top)

        known_action = {"action_id", "action_type", "action_version", "payload"}
        actions = data.get("actions") or ()
        if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
            raise ValueError("kv_hints.actions must be a sequence")
        for act in actions:
            if not isinstance(act, Mapping):
                raise ValueError("kv_hints.actions entries must be objects")
            extra_act = {k: v for k, v in act.items() if k not in known_action}
            ap = pb.request_pb2.KvHintAction(
                action_id=str(act.get("action_id", "")),
                action_type=str(act.get("action_type", "")),
                action_version=str(act.get("action_version", "")),
                payload=_canonical_json_bytes(act.get("payload", {})),
            )
            if extra_act:
                ap.extra_fields = _canonical_json_bytes(extra_act)
            hints_proto.actions.append(ap)

        if hints_proto.ByteSize() > max_bytes:
            raise ValueError(
                f"kv_hints proto size {hints_proto.ByteSize()} exceeds maximum {max_bytes} bytes"
            )
        return hints_proto

    def _fill_trace(self, req: ProtoMessage, trace_headers: Mapping[str, str] | None) -> None:
        if not trace_headers:
            return
        tp = trace_headers.get("traceparent", "")
        ts = trace_headers.get("tracestate", "")
        if isinstance(tp, str) and tp and tp.isascii() and tp.isprintable():
            req.trace.traceparent = tp
            if isinstance(ts, str) and ts and ts.isascii() and ts.isprintable():
                req.trace.tracestate = ts

    def _prepare_multimodal(
        self, req: ProtoMessage, mm_in: Mapping[str, object], *, handle: int = 0
    ) -> tuple[list[object], list[PendingBlobUpload]]:
        """Populate Request.mm synchronously, collecting any deferred UploadBlob items."""
        keepalives: list[object] = []
        pending_uploads: list[PendingBlobUpload] = []
        mode_raw = mm_in.get("mode")
        if mode_raw is None:
            if (
                mm_in.get("items")
                or mm_in.get("model_inputs")
                or mm_in.get("multimodal_data")
                or mm_in.get("multimodal_input") is not None
                or mm_in.get("multimodal_hashes")
                or mm_in.get("hash_ids")
                or mm_in.get("embeddings")
                or mm_in.get("multi_modal_embeddings")
                or mm_in.get("item_metadata") is not None
                or mm_in.get("multimodal_encoder_item_metadata") is not None
            ):
                mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
            elif mm_in.get("media") or mm_in.get("multi_modal_data"):
                mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
            else:
                return keepalives, pending_uploads
        elif isinstance(mode_raw, str):
            low = mode_raw.lower()
            if low == "media":
                mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
            elif low == "preprocessed":
                mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
            else:
                mode = pb.request_pb2.MULTIMODAL_MODE_NONE
        else:
            mode = int(mode_raw)  # type: ignore[arg-type]

        if mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
            return keepalives, pending_uploads

        mm_proto = pb.request_pb2.MultimodalInput(mode=mode)

        supported_deliv, max_inline = self._effective_tensor_transport()

        # CAP-20 controlled extensions: io_options ("mm.io") & processor_options ("mm.processor")
        io_opts = mm_in.get("io_options") or mm_in.get("media_io_kwargs")
        if (
            isinstance(io_opts, Mapping)
            and io_opts
            and mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA
        ):
            flat_io: dict[str, object] = {}
            for k, v in io_opts.items():
                if isinstance(v, Mapping):
                    for sub_k, sub_v in v.items():
                        flat_io[f"{k}.{sub_k}"] = sub_v
                else:
                    flat_io[str(k)] = v
            mm_proto.io_options.CopyFrom(
                wire_codec.dict_to_typed_extension(
                    "mm.io",
                    flat_io,
                    key_kinds=self._caps._ext_registry.get("mm.io"),
                )
            )

        proc_opts = mm_in.get("processor_options") or mm_in.get("mm_processor_kwargs")
        if (
            isinstance(proc_opts, Mapping)
            and proc_opts
            and mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA
        ):
            mm_proto.processor_options.CopyFrom(
                wire_codec.dict_to_typed_extension(
                    "mm.processor",
                    dict(proc_opts),
                    key_kinds=self._caps._ext_registry.get("mm.processor"),
                )
            )

        media_upload_indices: list[tuple[int, bytes]] = []
        model_input_upload_indices: list[tuple[int, int, list[int], bytes]] = []
        embedding_upload_indices: list[tuple[int, int, list[int], bytes]] = []

        if mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
            media_list = mm_in.get("media")
            if media_list is None and mm_in.get("multi_modal_data"):
                media_list = self._expand_multi_modal_data_to_media_list(mm_in)
            for idx, item in enumerate(media_list or ()):  # type: ignore[arg-type]
                mi, pending_raw = self._prepare_media_item(
                    item, default_placeholder_index=idx, max_inline=max_inline
                )
                mm_proto.media.append(mi)
                if pending_raw is not None:
                    media_upload_indices.append((len(mm_proto.media) - 1, pending_raw))

        elif mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED:
            for m_item in _extract_preprocessed_items(mm_in):
                mm_proto.items.append(m_item)

            extracted_meta: object | None = None
            extracted_embeddings: object | None = None
            merged_model_inputs: dict[str, object] = {}
            mm_data_map = mm_in.get("multimodal_data")
            if isinstance(mm_data_map, Mapping):
                flattened, extracted_meta, extracted_embeddings = _flatten_multimodal_data(
                    mm_data_map
                )
                merged_model_inputs.update(flattened)
            model_inputs_map = mm_in.get("model_inputs")
            if isinstance(model_inputs_map, Mapping):
                for path_key, val in model_inputs_map.items():
                    merged_model_inputs[str(path_key)] = val

            for path_str, val in merged_model_inputs.items():
                mi_proto, ka, pending_raw = self._encode_model_input(
                    path_str,
                    val,
                    supported_deliv=supported_deliv,
                    max_inline=max_inline,
                    handle=handle,
                )
                if ka is not None:
                    keepalives.append(ka)
                if pending_raw is not None:
                    model_input_upload_indices.append(
                        (
                            len(mm_proto.model_inputs),
                            int(mi_proto.tensor.dtype),
                            list(mi_proto.tensor.shape),
                            pending_raw,
                        )
                    )
                mm_proto.model_inputs.append(mi_proto)

            raw_embeddings = mm_in.get("embeddings")
            if raw_embeddings is None:
                mme = mm_in.get("multi_modal_embeddings")
                if mme is None:
                    mme = extracted_embeddings
                if mme is not None:
                    if isinstance(mme, Mapping):
                        flat_embs: list[object] = []
                        for _mod, items in mme.items():
                            if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                                flat_embs.extend(items)
                            else:
                                flat_embs.append(items)
                        raw_embeddings = flat_embs
                    elif isinstance(mme, Sequence) and not isinstance(mme, (str, bytes)):
                        raw_embeddings = list(mme)
                    else:
                        raw_embeddings = [mme]

            for idx, emb in enumerate(raw_embeddings or ()):  # type: ignore[arg-type]
                if isinstance(emb, Mapping):
                    item_index = int(emb.get("item_index", idx))
                    tensor_val = emb["tensor"]
                else:
                    item_index = idx
                    tensor_val = emb
                ref, ka, pending_raw = self._prepare_input_tensor_ref(
                    tensor_val,
                    supported_deliv=supported_deliv,
                    max_inline=max_inline,
                    handle=handle,
                )
                if ka is not None:
                    keepalives.append(ka)
                if pending_raw is not None:
                    embedding_upload_indices.append(
                        (len(mm_proto.embeddings), ref.dtype, list(ref.shape), pending_raw)
                    )
                mm_proto.embeddings.append(
                    pb.request_pb2.PrecomputedEmbedding(item_index=item_index, tensor=ref)
                )

            meta = mm_in.get("item_metadata")
            if meta is None:
                meta = mm_in.get("multimodal_encoder_item_metadata")
            if meta is None:
                meta = extracted_meta
            if meta is not None:
                mm_proto.item_metadata.CopyFrom(_encode_item_metadata_proto(meta))

        req.mm.CopyFrom(mm_proto)
        for media_idx, raw in media_upload_indices:
            target = req.mm.media[media_idx]
            pending_uploads.append(
                PendingBlobUpload(raw=raw, attach=lambda loc, _t=target: _t.blob.CopyFrom(loc))
            )
        for mi_idx, _dt, _shape, raw in model_input_upload_indices:
            target = req.mm.model_inputs[mi_idx].tensor
            pending_uploads.append(
                PendingBlobUpload(raw=raw, attach=lambda loc, _t=target: _t.blob.CopyFrom(loc))
            )
        for emb_idx, _dt, _shape, raw in embedding_upload_indices:
            target = req.mm.embeddings[emb_idx].tensor
            pending_uploads.append(
                PendingBlobUpload(raw=raw, attach=lambda loc, _t=target: _t.blob.CopyFrom(loc))
            )
        return keepalives, pending_uploads

    def _encode_model_input(
        self,
        path: str,
        val: object,
        *,
        supported_deliv: list[int],
        max_inline: int,
        handle: int,
    ) -> tuple[ProtoMessage, object | None, bytes | None]:
        """Encode one preprocessed ModelInput entry honoring CAP-12 ModelInputValueKind."""
        mi_proto = pb.request_pb2.ModelInput(path=path)
        spec = self._caps.model_input_spec(path)
        spec_kind = int(spec.kind) if spec is not None else 0

        if spec_kind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_BOOL:
            if not isinstance(val, bool):
                raise ValueError(
                    f"mm.model_inputs[{path!r}] expects bool, got {type(val).__name__}"
                )
            mi_proto.bool_value = val
            return mi_proto, None, None
        if spec_kind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"mm.model_inputs[{path!r}] expects int, got {type(val).__name__}")
            mi_proto.i64_value = int(val)
            return mi_proto, None, None
        if spec_kind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"mm.model_inputs[{path!r}] expects float, got {type(val).__name__}"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"mm.model_inputs[{path!r}] must be finite, got {val!r}")
            mi_proto.f64_value = fval
            return mi_proto, None, None
        if spec_kind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_STRING:
            if not isinstance(val, str):
                raise ValueError(f"mm.model_inputs[{path!r}] expects str, got {type(val).__name__}")
            mi_proto.string_value = val
            return mi_proto, None, None
        if spec_kind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64_LIST:
            if not isinstance(val, (list, tuple)) or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in val
            ):
                raise ValueError(f"mm.model_inputs[{path!r}] expects int list, got {val!r}")
            mi_proto.i64_list.values.extend(int(x) for x in val)
            return mi_proto, None, None
        if spec_kind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64_LIST:
            if not isinstance(val, (list, tuple)) or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
                for x in val
            ):
                raise ValueError(
                    f"mm.model_inputs[{path!r}] expects finite float list, got {val!r}"
                )
            mi_proto.f64_list.values.extend(float(x) for x in val)
            return mi_proto, None, None

        # Fallback inference when capabilities did not pre-register a spec for `path`.
        if isinstance(val, bool):
            mi_proto.bool_value = val
            return mi_proto, None, None
        if isinstance(val, int):
            mi_proto.i64_value = int(val)
            return mi_proto, None, None
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"mm.model_inputs[{path!r}] must be finite, got {val!r}")
            mi_proto.f64_value = float(val)
            return mi_proto, None, None
        if isinstance(val, str):
            mi_proto.string_value = val
            return mi_proto, None, None
        if (
            isinstance(val, (list, tuple))
            and val
            and all(isinstance(x, int) and not isinstance(x, bool) for x in val)
        ):
            mi_proto.i64_list.values.extend(int(x) for x in val)
            return mi_proto, None, None
        if (
            isinstance(val, (list, tuple))
            and val
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)
        ):
            fvals = [float(x) for x in val]
            if not all(math.isfinite(x) for x in fvals):
                raise ValueError(f"mm.model_inputs[{path!r}] must contain finite floats")
            mi_proto.f64_list.values.extend(fvals)
            return mi_proto, None, None

        ref, ka, pending_raw = self._prepare_input_tensor_ref(
            val, supported_deliv=supported_deliv, max_inline=max_inline, handle=handle
        )
        mi_proto.tensor.CopyFrom(ref)
        return mi_proto, ka, pending_raw

    def _prepare_input_tensor_ref(
        self,
        tensor: object,
        *,
        supported_deliv: list[int],
        max_inline: int,
        handle: int = 0,
    ) -> tuple[ProtoMessage, object | None, bytes | None]:
        """Build a TensorRef synchronously; return pending raw bytes if UploadBlob is needed."""
        if isinstance(tensor, pb.common_pb2.TensorRef):
            return tensor, None, None
        if (
            self._allow_cuda_ipc
            and pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in set(supported_deliv)
            and bool(getattr(tensor, "is_cuda", False))
        ):
            ipc = wire_codec.make_cuda_ipc_ref(tensor)
            if ipc is not None:
                return ipc[0], ipc[1], None

        dt, shape, raw = encode_tensor_raw(tensor)
        delivery = choose_tensor_delivery(
            len(raw),
            supported_deliveries=supported_deliv,
            max_inline_bytes=max_inline,
            prefer_shm=self._prefer_shm,
        )
        if delivery == pb.common_pb2.TENSOR_DELIVERY_INLINE:
            if max_inline > 0 and len(raw) > max_inline:
                raise ValueError(
                    f"Tensor payload size {len(raw)} exceeds max_inline_bytes={max_inline} "
                    f"and no out-of-band delivery (SHM / BLOB_FETCH) is supported"
                )
            return pb.common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw), None, None
        if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
            loc = wire_codec.write_shm_bytes(raw)
            if self._blob_client is not None:
                self._blob_client.register_owned_shm(loc, handle=handle)
            return pb.common_pb2.TensorRef(dtype=dt, shape=shape, shm=loc), loc, None
        if delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
            placeholder = pb.common_pb2.TensorRef(
                dtype=dt,
                shape=shape,
                blob=pb.common_pb2.BlobLocation(size=len(raw)),
            )
            return placeholder, None, raw
        raise ValueError(f"Unsupported tensor delivery mode: {delivery!r}")

    def _expand_multi_modal_data_to_media_list(
        self, mm_in: Mapping[str, object]
    ) -> list[dict[str, object]]:
        data_raw = mm_in.get("multi_modal_data") or {}
        uuids_raw = mm_in.get("multi_modal_uuids") or {}
        if not isinstance(data_raw, Mapping):
            return []
        uuids: Mapping[str, object] = uuids_raw if isinstance(uuids_raw, Mapping) else {}
        order = mm_in.get("mm_item_order")
        pairs: list[tuple[str, int]] = []
        if isinstance(order, Sequence) and not isinstance(order, (str, bytes)):
            pairs = [(str(e["modality"]), int(e["index"])) for e in order]  # type: ignore[index]
        else:
            for mod, items in data_raw.items():
                if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                    for i in range(len(items)):
                        pairs.append((str(mod), i))
        out: list[dict[str, object]] = []
        for placeholder_idx, (mod, i) in enumerate(pairs):
            mod_items = data_raw[mod]
            val = mod_items[i]  # type: ignore[index]
            mod_uuids = uuids.get(mod)
            uid = None
            if (
                isinstance(mod_uuids, Sequence)
                and not isinstance(mod_uuids, str)
                and i < len(mod_uuids)
            ):
                uid = mod_uuids[i]
            entry: dict[str, object] = {
                "modality": mod,
                "placeholder_index": placeholder_idx,
            }
            if uid is not None:
                entry["uuid"] = uid
            if isinstance(val, (bytes, bytearray, memoryview)):
                entry["data"] = bytes(val)
            elif isinstance(val, str):
                entry["url"] = val
            else:
                raise ValueError(f"Unsupported media item type for {mod}: {type(val).__name__}")
            out.append(entry)
        return out

    def _attach_media_bytes(
        self,
        mi: ProtoMessage,
        raw: bytes,
        *,
        max_inline: int,
    ) -> tuple[ProtoMessage, bytes | None]:
        """Attach raw media bytes as inline data or deferred blob upload per CAP-12 media_sources."""
        allowed_sources = (
            set(self._caps.capabilities.mm.media_sources)
            if self._caps.capabilities.HasField("mm")
            else set()
        )
        blob_allowed = pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB in allowed_sources
        data_allowed = pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA in allowed_sources

        if max_inline > 0 and len(raw) > max_inline:
            if not blob_allowed:
                raise ValueError(
                    f"Media payload size {len(raw)} exceeds max_inline_bytes={max_inline} "
                    "and MEDIA_SOURCE_KIND_BLOB is not supported by this engine"
                )
            if self._blob_client is None:
                raise ValueError(
                    f"Media payload size {len(raw)} exceeds max_inline_bytes={max_inline} "
                    "and no BlobClient is configured for MEDIA_SOURCE_KIND_BLOB upload"
                )
            mi.blob.CopyFrom(pb.common_pb2.BlobLocation(size=len(raw)))
            return mi, raw
        if not data_allowed:
            if blob_allowed and self._blob_client is not None:
                mi.blob.CopyFrom(pb.common_pb2.BlobLocation(size=len(raw)))
                return mi, raw
            if not blob_allowed:
                raise ValueError(
                    "MEDIA_SOURCE_KIND_DATA is not supported by this engine and "
                    "MEDIA_SOURCE_KIND_BLOB is not available"
                )
            raise ValueError(
                "MEDIA_SOURCE_KIND_DATA is not supported by this engine and "
                "no BlobClient is configured for MEDIA_SOURCE_KIND_BLOB upload"
            )
        mi.data = raw
        return mi, None

    def _prepare_media_item(
        self,
        item: Mapping[str, object],
        *,
        default_placeholder_index: int,
        max_inline: int,
    ) -> tuple[ProtoMessage, bytes | None]:
        """Build a MediaItem synchronously; return pending raw bytes if UploadBlob is needed."""
        mod_raw = item.get("modality", "image")
        if isinstance(mod_raw, str):
            mod_enum = _MODALITY_TO_PROTO.get(mod_raw.lower(), pb.common_pb2.MODALITY_UNSPECIFIED)
        else:
            mod_enum = int(mod_raw)  # type: ignore[arg-type]
        if mod_enum == pb.common_pb2.MODALITY_UNSPECIFIED:
            raise ValueError(f"Unsupported media modality: {mod_raw!r}")

        mi = pb.request_pb2.MediaItem(
            modality=mod_enum,
            mime_type=str(item.get("mime_type", "")),
            placeholder_index=int(item.get("placeholder_index", default_placeholder_index)),  # type: ignore[arg-type]
        )
        if item.get("uuid") is not None:
            mi.uuid = str(item["uuid"])

        if item.get("blob") is not None:
            mi.blob.CopyFrom(item["blob"])  # type: ignore[arg-type]
            return mi, None

        if item.get("data") is not None:
            raw = bytes(item["data"])  # type: ignore[arg-type]
            return self._attach_media_bytes(mi, raw, max_inline=max_inline)

        url = item.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError("MediaItem requires one of url, data, or blob")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
            raise ValueError("MediaItem URL must not contain ASCII control characters")
        try:
            parsed = urlparse(url)
        except ValueError as exc:
            raise ValueError(f"Malformed media URL: {exc}") from exc
        scheme = parsed.scheme.lower()
        if scheme == "data":
            if ";base64," not in url:
                raise ValueError("Only base64-encoded data: media URLs are supported")
            header, b64_part = url.split(";base64,", 1)
            if not mi.mime_type and header[:5].lower() == "data:":
                mi.mime_type = header[5:]
            max_b64_len = ((_MAX_LOCAL_MEDIA_BYTES + 2) // 3) * 4
            if len(b64_part) > max_b64_len:
                raise ValueError(
                    f"Base64 data URL payload exceeds maximum allowed size of "
                    f"{_MAX_LOCAL_MEDIA_BYTES} bytes"
                )
            try:
                raw = base64.b64decode(b64_part, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"Invalid base64 payload in data: media URL: {exc}") from exc
            if len(raw) > _MAX_LOCAL_MEDIA_BYTES:
                raise ValueError(
                    f"Decoded data URL payload size {len(raw)} exceeds maximum allowed size of "
                    f"{_MAX_LOCAL_MEDIA_BYTES} bytes"
                )
            return self._attach_media_bytes(mi, raw, max_inline=max_inline)
        if scheme in ("http", "https"):
            validate_http_media_url(url, field_label="HTTP(S) media URL")
            mi.url = url
            return mi, None
        if scheme in ("", "file"):
            if not mi.mime_type:
                guessed, _ = mimetypes.guess_type(parsed.path or url)
                if guessed:
                    mi.mime_type = guessed
            raw = _read_allowed_local_media_bytes(url)
            return self._attach_media_bytes(mi, raw, max_inline=max_inline)
        raise ValueError(f"Unsupported media URL scheme: {scheme!r}")


_MEDIA_ALLOWED_INPUT_DIR_ENV = "TRTLLM_MEDIA_ALLOWED_INPUT_DIR"
_FD_LINK_DIR = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else None
_MAX_LOCAL_MEDIA_BYTES = 200 << 20


def _resolve_kv_transfer_mode(mode_raw: object) -> int:
    """Resolve KV retention transfer_mode from None, int, enum, or string; raise on unknown."""
    if mode_raw is None:
        return pb.request_pb2.KV_TRANSFER_MODE_DRAM
    if isinstance(mode_raw, bool):
        raise ValueError(f"Unknown kv_retention.transfer_mode: {mode_raw!r}")
    mode_name = getattr(mode_raw, "name", None)
    if isinstance(mode_name, str) and mode_name:
        norm = mode_name.strip().lower()
        if norm.startswith("kv_transfer_mode_"):
            norm = norm[len("kv_transfer_mode_") :]
        if norm in _KV_TRANSFER_MODE_TO_PROTO:
            return _KV_TRANSFER_MODE_TO_PROTO[norm]
        raise ValueError(f"Unknown kv_retention.transfer_mode: {mode_raw!r}")
    if isinstance(mode_raw, int):
        val = int(mode_raw)
        if val in _KV_TRANSFER_MODE_INT_TO_PROTO:
            return _KV_TRANSFER_MODE_INT_TO_PROTO[val]
        raise ValueError(f"Unknown kv_retention.transfer_mode: {mode_raw!r}")
    if isinstance(mode_raw, str):
        norm = mode_raw.strip().lower()
        if norm.startswith("kv_transfer_mode_"):
            norm = norm[len("kv_transfer_mode_") :]
        if norm in _KV_TRANSFER_MODE_TO_PROTO:
            return _KV_TRANSFER_MODE_TO_PROTO[norm]
        if norm.isdigit():
            val = int(norm)
            if val in _KV_TRANSFER_MODE_INT_TO_PROTO:
                return _KV_TRANSFER_MODE_INT_TO_PROTO[val]
        raise ValueError(f"Unknown kv_retention.transfer_mode: {mode_raw!r}")
    raise ValueError(f"Unknown kv_retention.transfer_mode: {mode_raw!r}")


def _pack_mm_hash(raw_hash: object) -> bytes:
    """Pack a multimodal item hash (bytes or 8 x int32 sequence) into bytes."""
    if raw_hash is None:
        return b""
    if isinstance(raw_hash, (bytes, bytearray, memoryview)):
        return bytes(raw_hash)
    if isinstance(raw_hash, Sequence) and not isinstance(raw_hash, str):
        parts: list[bytes] = []
        for elem in raw_hash:
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise ValueError(f"Multimodal hash element must be an int, got {elem!r}")
            iv = int(elem)
            if -0x80000000 <= iv <= 0x7FFFFFFF:
                parts.append(struct.pack(">i", iv))
            elif 0 <= iv <= 0xFFFFFFFF:
                parts.append(struct.pack(">I", iv))
            else:
                raise ValueError(f"Multimodal hash element out of 32-bit range: {iv}")
        return b"".join(parts)
    raise ValueError(f"Unsupported multimodal hash type: {type(raw_hash).__name__}")


def _get_attr_or_key(obj: object, *names: str) -> object:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _extract_preprocessed_items(mm_in: Mapping[str, object]) -> list[ProtoMessage]:
    """Extract repeated request_pb2.MultimodalItem from dicts or TRT-LLM MultimodalInput."""
    out: list[ProtoMessage] = []
    explicit_items = mm_in.get("items")
    if isinstance(explicit_items, Sequence) and not isinstance(explicit_items, (str, bytes)):
        for item in explicit_items:
            if not isinstance(item, Mapping):
                raise ValueError(f"mm.items entry must be a mapping, got {type(item).__name__}")
            m_item = pb.request_pb2.MultimodalItem(
                hash=_pack_mm_hash(item.get("hash")),
                position=int(item.get("position", 0)),  # type: ignore[arg-type]
                length=int(item.get("length", 0)),  # type: ignore[arg-type]
                run_positions=[int(x) for x in (item.get("run_positions") or ())],  # type: ignore[union-attr]
                run_lengths=[int(x) for x in (item.get("run_lengths") or ())],  # type: ignore[union-attr]
            )
            if item.get("uuid") is not None:
                m_item.uuid = str(item["uuid"])
            out.append(m_item)
        return out

    src = mm_in.get("multimodal_input")
    if src is None:
        src = mm_in
    hashes_raw = _get_attr_or_key(src, "multimodal_hashes", "hash_ids")
    positions_raw = _get_attr_or_key(src, "multimodal_positions", "positions")
    lengths_raw = _get_attr_or_key(src, "multimodal_lengths", "lengths")
    if hashes_raw is None and positions_raw is None and lengths_raw is None:
        return out

    positions = list(positions_raw) if isinstance(positions_raw, Sequence) else []
    lengths = list(lengths_raw) if isinstance(lengths_raw, Sequence) else []
    if hashes_raw is not None:
        if not isinstance(hashes_raw, Sequence) or isinstance(hashes_raw, (str, bytes)):
            raise ValueError("multimodal_hashes must be a sequence")
        hashes: list[object] = list(hashes_raw)
        if not (len(hashes) == len(positions) == len(lengths)):
            raise ValueError(
                "Mismatched multimodal item lengths: "
                f"hashes={len(hashes)}, positions={len(positions)}, lengths={len(lengths)}"
            )
    else:
        if len(positions) != len(lengths):
            raise ValueError(
                f"Mismatched multimodal positions ({len(positions)}) and lengths ({len(lengths)})"
            )
        hashes = [b""] * len(positions)

    uuids_raw = _get_attr_or_key(src, "multimodal_uuids", "uuids")
    uuids = (
        list(uuids_raw)
        if isinstance(uuids_raw, Sequence) and not isinstance(uuids_raw, str)
        else None
    )
    offsets_raw = _get_attr_or_key(src, "multimodal_item_run_cu_offsets")
    offsets = list(offsets_raw) if isinstance(offsets_raw, Sequence) else None
    run_pos_raw = _get_attr_or_key(src, "multimodal_run_positions")
    run_pos = list(run_pos_raw) if isinstance(run_pos_raw, Sequence) else []
    run_len_raw = _get_attr_or_key(src, "multimodal_run_lengths")
    run_len = list(run_len_raw) if isinstance(run_len_raw, Sequence) else []

    for i, raw_h in enumerate(hashes):
        m_item = pb.request_pb2.MultimodalItem(
            hash=_pack_mm_hash(raw_h),
            position=int(positions[i]),
            length=int(lengths[i]),
        )
        if uuids is not None and i < len(uuids) and uuids[i] is not None:
            m_item.uuid = str(uuids[i])
        if offsets is not None and i + 1 < len(offsets):
            r0, r1 = int(offsets[i]), int(offsets[i + 1])
            m_item.run_positions.extend(int(p) for p in run_pos[r0:r1])
            m_item.run_lengths.extend(int(x) for x in run_len[r0:r1])
        out.append(m_item)
    return out


def _flatten_multimodal_data(
    mm_data: Mapping[str, object],
) -> tuple[dict[str, object], object | None, object | None]:
    """Flatten nested TRT-LLM multimodal_data dict into dotted ModelInput paths + metadata/embeddings."""
    flat: dict[str, object] = {}
    extracted_meta: object | None = None
    extracted_embeddings: object | None = None

    def _walk(prefix: str, obj: Mapping[str, object]) -> None:
        nonlocal extracted_meta, extracted_embeddings
        for raw_k, val in obj.items():
            key = str(raw_k)
            if key == "multimodal_encoder_item_metadata":
                if val is not None:
                    extracted_meta = val
                continue
            if not prefix and key == "multimodal_embedding":
                if val is not None:
                    extracted_embeddings = val
                continue
            if val is None:
                continue
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(val, Mapping):
                if {"dtype", "shape", "data"}.issubset(val):
                    flat[path] = val
                elif val:
                    _walk(path, val)
            elif isinstance(val, (list, tuple)):
                if val and not all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) for x in val
                ):
                    raise ValueError(
                        f"multimodal_data[{path!r}] contains a non-numeric list/tuple value, "
                        "which is not supported over trtllm.engine.v1 PREPROCESSED wire format "
                        "(only pure int/float lists are supported as ModelInput list values)"
                    )
                flat[path] = val
            else:
                flat[path] = val

    _walk("", mm_data)
    return flat, extracted_meta, extracted_embeddings


def _encode_item_metadata_proto(meta: object) -> ProtoMessage:
    """Encode a Mapping or TRT-LLM MultimodalItemMetadata dataclass into proto."""
    im_proto = pb.request_pb2.MultimodalItemMetadata()
    item_refs = _get_attr_or_key(meta, "item_refs")
    if isinstance(item_refs, Sequence) and not isinstance(item_refs, (str, bytes)):
        for ref_item in item_refs:
            if isinstance(ref_item, Mapping):
                im_proto.item_refs.append(
                    pb.request_pb2.MultimodalItemRef(
                        modality=str(ref_item["modality"]),
                        index=int(ref_item["index"]),  # type: ignore[arg-type]
                    )
                )
            else:
                im_proto.item_refs.append(
                    pb.request_pb2.MultimodalItemRef(
                        modality=str(ref_item[0]), index=int(ref_item[1])
                    )
                )
    enc_lens = _get_attr_or_key(meta, "encoder_token_lengths")
    if isinstance(enc_lens, Sequence) and not isinstance(enc_lens, (str, bytes)):
        im_proto.encoder_token_lengths.values.extend(int(x) for x in enc_lens)
    out_lens = _get_attr_or_key(meta, "output_embedding_lengths")
    if isinstance(out_lens, Sequence) and not isinstance(out_lens, (str, bytes)):
        im_proto.output_embedding_lengths.values.extend(int(x) for x in out_lens)

    input_partitions = _get_attr_or_key(meta, "input_partitions")
    if isinstance(input_partitions, Mapping):
        for mod, fields_map in input_partitions.items():
            if not isinstance(fields_map, Mapping):
                continue
            for fname, part in fields_map.items():
                p_proto = pb.request_pb2.MultimodalPartition(
                    modality=str(mod),
                    field=str(fname),
                )
                iax = _get_attr_or_key(part, "item_axis")
                if iax is not None:
                    p_proto.item_axis = int(iax)  # type: ignore[arg-type]
                ilens = _get_attr_or_key(part, "item_lengths")
                if isinstance(ilens, Sequence) and not isinstance(ilens, (str, bytes)):
                    p_proto.item_lengths.extend(int(x) for x in ilens)
                im_proto.partitions.append(p_proto)

    partitions = _get_attr_or_key(meta, "partitions")
    if isinstance(partitions, Sequence) and not isinstance(partitions, (str, bytes)):
        for part in partitions:
            if not isinstance(part, Mapping):
                continue
            p_proto = pb.request_pb2.MultimodalPartition(
                modality=str(part["modality"]),
                field=str(part["field"]),
                item_lengths=[int(x) for x in (part.get("item_lengths") or ())],  # type: ignore[union-attr]
            )
            if part.get("item_axis") is not None:
                p_proto.item_axis = int(part["item_axis"])  # type: ignore[arg-type]
            im_proto.partitions.append(p_proto)
    return im_proto


def _duration_to_ms(value: object) -> int:
    """Convert a duration value (datetime.timedelta or numeric milliseconds) to int ms."""
    if isinstance(value, datetime.timedelta):
        return int(round(value.total_seconds() * 1000))
    return int(value)  # type: ignore[arg-type]


def _read_allowed_local_media_bytes(url: str) -> bytes:
    """Read a local media file strictly under TRTLLM_MEDIA_ALLOWED_INPUT_DIR."""
    try:
        from tensorrt_llm.inputs.media_io import open_allowed_local_media

        fd = open_allowed_local_media(url)
    except ImportError:
        fd = _open_allowed_local_media_fallback(url)

    try:
        chunks: list[bytes] = []
        remaining = _MAX_LOCAL_MEDIA_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError as exc:
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if len(raw) > _MAX_LOCAL_MEDIA_BYTES:
        raise ValueError(f"Local media file exceeds maximum allowed size: {url!r}")
    return raw


def _open_allowed_local_media_fallback(url: str) -> int:
    """Pure-stdlib equivalent of media_io.open_allowed_local_media for CPU-only environments."""
    refused = ValueError(
        "Local media paths are not accepted by this server. Send the media as "
        "an http(s) or base64 data URL, or start the server with "
        f"{_MEDIA_ALLOWED_INPUT_DIR_ENV}=<directory> to allow files under "
        "that directory."
    )
    allowed_root = os.environ.get(_MEDIA_ALLOWED_INPUT_DIR_ENV, "")
    if not allowed_root:
        raise refused
    parsed = urlparse(url)
    if parsed.scheme == "file" and parsed.netloc not in ("", "localhost"):
        raise refused
    root = os.path.realpath(allowed_root)
    if not os.path.isdir(root):
        raise refused
    path_str = unquote(parsed.path) if parsed.scheme == "file" else url
    resolved = os.path.realpath(path_str)
    try:
        if os.path.commonpath([root, resolved]) != root:
            raise refused
    except ValueError as exc:
        raise refused from exc
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(resolved, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise refused from exc
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    try:
        if _FD_LINK_DIR is not None:
            opened = os.readlink(f"{_FD_LINK_DIR}/{fd}")
            if not os.path.isabs(opened) or os.path.commonpath([root, opened]) != root:
                raise refused
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Local media path is not a regular file: {url!r}")
        if st.st_size > _MAX_LOCAL_MEDIA_BYTES:
            raise ValueError(f"Local media file exceeds maximum allowed size: {url!r}")
    except OSError as exc:
        os.close(fd)
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd
