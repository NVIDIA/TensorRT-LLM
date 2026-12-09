# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capabilities synthesis (CAP-01..CAP-21) and pre-admission Request validator.

Implements:
  - ``build_capabilities(...)`` / ``CapabilitiesBuilder``: constructs the full
    strongly-typed ``capabilities_pb2.Capabilities`` snapshot from a TRT-LLM
    LLM / AsyncLLM / fake engine instance.
  - ``filter_capabilities_for_minor(caps, minor)``: filters v1.1-only fields when
    a client negotiates effective_minor == 0.
  - ``build_session_limits(...)``: constructs the 15-field ``session_pb2.SessionLimits``.
  - ``validate_request(req, capabilities, limits, ...)``: strict pre-admission gate
    returning ``common_pb2.ErrorInfo | None`` with exact ``ErrorCode``, ``field``,
    and phase-aware ``RetryScope``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import SupportsIndex, SupportsInt
from urllib.parse import urlparse

from google.protobuf.message import DecodeError as ProtoDecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

logger = logging.getLogger(__name__)

# Standard default session limits (15 fields of SessionLimits).
DEFAULT_SESSION_LIMITS: dict[str, int] = {
    "max_rows_per_frame": 1024,
    "max_frame_bytes": 16 * 1024 * 1024,  # 16 MiB
    "max_inflight_requests": 4096,
    "max_submit_batch": 256,
    "max_submit_bytes": 32 * 1024 * 1024,  # 32 MiB
    "max_request_bytes": 16 * 1024 * 1024,  # 16 MiB
    "max_inline_tensor_bytes": 256 * 1024,  # 256 KiB
    "progress_interval_frames": 8,
    "merge_unconsumed_frames": 4,
    "merge_unconsumed_bytes": 4 * 1024 * 1024,  # 4 MiB
    "session_soft_unconsumed_bytes": 32 * 1024 * 1024,  # 32 MiB
    "session_hard_unconsumed_bytes": 128 * 1024 * 1024,  # 128 MiB
    "session_stall_timeout_ms": 30_000,
    "session_blob_quota_bytes": 256 * 1024 * 1024,  # 256 MiB
    "progress_interval_ms": 5_000,
}

# Tokenizer files hashed into the canonical TokenizerFingerprint digest.
_TOKENIZER_FINGERPRINT_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "chat_template.json",
)

_MAX_TOP_LOGPROBS = 100
_MAX_NUM_SEQUENCES = 16
_MAX_STOP_SEQUENCES = 64
_MAX_STOP_SEQUENCE_LEN = 128
_MAX_ONE_MODEL_BAD_WORD_LEN = (
    16  # Matches tensorrt_llm._torch.speculative.logit_edits.MAX_BAD_WORD_LEN
)
_MAX_LOGIT_BIAS_ENTRIES = 300
_MAX_KV_HINTS_BYTES = 64 * 1024
_MAX_EXTENSION_BYTES = 64 * 1024
_MAX_HANDOFF_BYTES = 16 * 1024 * 1024
_MAX_CACHE_SALT_BYTES = 256
_DEFAULT_KV_TRANSFER_TIMEOUT_MS = 60_000
_INT32_MAX = 0x7FFFFFFF
_UINT32_MAX = 0xFFFFFFFF
_DEFAULT_CUDA_GRAPH_MAX_LORAS = 8
_FORBIDDEN_MM_IO_KEYS: frozenset[str] = frozenset({"format", "device"})
_MISSING = object()
_KV_CACHE_HASH_ALGO_AUTO = "auto"
_KV_CACHE_HASH_ALGO_V1 = "v1_block_key"
_KV_CACHE_HASH_ALGO_V2 = "v2_sha256"
_KV_CACHE_HASH_ALGO_V2_64 = "v2_sha256_64"

# Guided backend -> supported GuidedDecodingKind list.
_GUIDED_KINDS_BY_BACKEND: dict[str, tuple[int, ...]] = {
    "xgrammar": (
        pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
    ),
    "llguidance": (
        pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
        pb.capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
    ),
}

_GUIDED_ONEOF_TO_KIND: dict[str, int] = {
    "json_schema": pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
    "json_object": pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
    "regex": pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
    "ebnf_grammar": pb.capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
    "structural_tag": pb.capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
    "choice": pb.capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
}

_MEDIA_ONEOF_TO_SOURCE_KIND: dict[str, int] = {
    "url": pb.capabilities_pb2.MEDIA_SOURCE_KIND_URL,
    "data": pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA,
    "blob": pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB,
}

_TYPED_VALUE_ONEOF_TO_KIND: dict[str, int] = {
    "bool_value": pb.common_pb2.TYPED_VALUE_KIND_BOOL,
    "i64_value": pb.common_pb2.TYPED_VALUE_KIND_I64,
    "f64_value": pb.common_pb2.TYPED_VALUE_KIND_F64,
    "string_value": pb.common_pb2.TYPED_VALUE_KIND_STRING,
    "bytes_value": pb.common_pb2.TYPED_VALUE_KIND_BYTES,
    "i64_list": pb.common_pb2.TYPED_VALUE_KIND_I64_LIST,
    "f64_list": pb.common_pb2.TYPED_VALUE_KIND_F64_LIST,
    "json": pb.common_pb2.TYPED_VALUE_KIND_JSON,
}

_MODEL_INPUT_ONEOF_TO_KIND: dict[str, int] = {
    "tensor": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR,
    "i64_list": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64_LIST,
    "f64_list": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64_LIST,
    "bool_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_BOOL,
    "i64_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64,
    "f64_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64,
    "string_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_STRING,
}

_MODALITY_NAME_TO_ENUM: dict[str, int] = {
    "image": pb.common_pb2.MODALITY_IMAGE,
    "video": pb.common_pb2.MODALITY_VIDEO,
    "audio": pb.common_pb2.MODALITY_AUDIO,
}

# Standard CAP-20 mm.io extension keys supported by VideoMediaIO in MEDIA mode.
# Format and device keys are intentionally omitted so clients cannot override decode target.
_DEFAULT_MM_IO_KEYS: tuple[tuple[int, str, int], ...] = (
    (pb.common_pb2.MODALITY_VIDEO, "video.num_frames", pb.common_pb2.TYPED_VALUE_KIND_I64),
    (pb.common_pb2.MODALITY_VIDEO, "video.fps", pb.common_pb2.TYPED_VALUE_KIND_F64),
    (pb.common_pb2.MODALITY_VIDEO, "video.extract_audio", pb.common_pb2.TYPED_VALUE_KIND_BOOL),
    (
        pb.common_pb2.MODALITY_VIDEO,
        "video.max_decoded_frame_bytes",
        pb.common_pb2.TYPED_VALUE_KIND_I64,
    ),
)


_INT_LIKE_TYPES = (int, float, str, SupportsInt, SupportsIndex)


def _positive_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, _INT_LIKE_TYPES):
        return default
    try:
        n = int(value)
        return n if n > 0 else default
    except (TypeError, ValueError, OverflowError):
        return default


def _nonneg_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, _INT_LIKE_TYPES):
        return default
    try:
        n = int(value)
        return n if n >= 0 else default
    except (TypeError, ValueError, OverflowError):
        return default


def _int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, _INT_LIKE_TYPES):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _token_ids_list(value: object) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [int(v) for v in value if isinstance(v, int) and not isinstance(v, bool)]
    if isinstance(value, int) and not isinstance(value, bool):
        return [int(value)]
    return []


def _sized_len_or_zero(obj: object) -> int:
    if isinstance(obj, Sized):
        try:
            return len(obj)
        except (TypeError, ValueError, AttributeError, NotImplementedError):
            return 0
    return 0


def compute_tokenizer_fingerprint_pb(
    tokenizer: object,
    model_dir: str | os.PathLike[str] | None = None,
    *,
    tokenizer_dir: str | os.PathLike[str] | None = None,
) -> ProtoMessage:
    """Compute the CAP-02 TokenizerFingerprint using canonical SHA-256 hashing."""
    if tokenizer is None:
        return pb.capabilities_pb2.TokenizerFingerprint()

    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    vocab_size = _sized_len_or_zero(hf_tok)
    if vocab_size <= 0:
        vocab_size = _positive_int(getattr(hf_tok, "vocab_size", 0), 0)

    eos_set = set(_token_ids_list(getattr(hf_tok, "eos_token_id", None)))
    files_pairs: list[tuple[str, str]] = []
    tok_root = (
        Path(tokenizer_dir)
        if tokenizer_dir is not None
        else (Path(model_dir) if model_dir is not None else None)
    )
    mdl_root = Path(model_dir) if model_dir is not None else tok_root
    gen_cfg: Path | None = None
    if tok_root is not None:
        cand = tok_root / "generation_config.json"
        if cand.is_file():
            gen_cfg = cand
    if gen_cfg is None and mdl_root is not None and mdl_root != tok_root:
        cand = mdl_root / "generation_config.json"
        if cand.is_file():
            gen_cfg = cand
    if gen_cfg is not None:
        try:
            data = json.loads(gen_cfg.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                eos_set.update(_token_ids_list(data.get("eos_token_id")))
        except (OSError, ValueError):
            pass
    if tok_root is not None:
        for fname in _TOKENIZER_FINGERPRINT_FILES:
            fpath = tok_root / fname
            if fpath.is_file():
                h = hashlib.sha256()
                with fpath.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                files_pairs.append((fname, h.hexdigest()))
        files_pairs.sort(key=lambda kv: kv[0])
    eos_ids = sorted(eos_set)
    bos_id = _int_or_none(getattr(hf_tok, "bos_token_id", None))

    # Canonical 32-byte digest across all hashed tokenizer files (sorted by filename).
    files_digest = b""
    if files_pairs:
        agg = hashlib.sha256()
        for fname, hex_sha in sorted(files_pairs):
            agg.update(fname.encode("utf-8"))
            agg.update(b"\x00")
            agg.update(hex_sha.encode("ascii"))
            agg.update(b"\n")
        files_digest = agg.digest()

    msg = pb.capabilities_pb2.TokenizerFingerprint(
        vocab_size=vocab_size,
        eos_token_ids=eos_ids,
        files_sha256=files_digest,
    )
    if bos_id is not None:
        msg.bos_token_id = bos_id
    return msg


def _detect_speculative_info(
    args: object,
    llm: object | None = None,
) -> tuple[int, int, object, bool]:
    """Return ``(SpeculativeMode enum, max_draft_len, raw_spec_config, has_spec_drafter)``."""
    spec_cfg = getattr(args, "speculative_config", None)
    if spec_cfg is None:
        return pb.capabilities_pb2.SPECULATIVE_MODE_NONE, 0, None, False

    raw_draft = getattr(spec_cfg, "max_draft_len", None)
    if raw_draft is None:
        raw_draft = getattr(spec_cfg, "num_nextn_predict_layers", None)
    if raw_draft is None and llm is not None:
        hf_cfg = getattr(llm, "_hf_model_config", None)
        if hf_cfg is not None:
            for attr in ("num_nextn_predict_layers", "mtp_num_hidden_layers"):
                cand = getattr(hf_cfg, attr, None)
                if cand is not None:
                    raw_draft = cand
                    break
    max_draft_len = _nonneg_int(raw_draft, 0)

    spec_mode_attr = getattr(spec_cfg, "spec_dec_mode", None)
    if spec_mode_attr is not None:
        is_none_fn = getattr(spec_mode_attr, "is_none", None)
        is_save_hidden_fn = getattr(spec_mode_attr, "is_save_hidden_states", None)
        mode_name = str(getattr(spec_mode_attr, "name", "") or "").upper()
        if (
            (callable(is_none_fn) and bool(is_none_fn()))
            or (callable(is_save_hidden_fn) and bool(is_save_hidden_fn()))
            or mode_name in ("NONE", "SAVE_HIDDEN_STATES")
        ):
            return pb.capabilities_pb2.SPECULATIVE_MODE_NONE, 0, spec_cfg, False

        use_one_engine = getattr(spec_mode_attr, "use_one_engine", None)
        if (callable(use_one_engine) and bool(use_one_engine())) or mode_name == "AUTO":
            if mode_name == "AUTO" and max_draft_len == 0:
                max_bs = _positive_int(getattr(args, "max_batch_size", None), 256)
                max_draft_len = 5 if max_bs <= 4 else 3
            return pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL, max_draft_len, spec_cfg, False

        has_drafter_fn = getattr(spec_mode_attr, "has_spec_drafter", None)
        if (callable(has_drafter_fn) and bool(has_drafter_fn())) or mode_name in (
            "NGRAM",
            "USER_PROVIDED",
        ):
            return pb.capabilities_pb2.SPECULATIVE_MODE_TWO_MODEL, max_draft_len, spec_cfg, True

        return pb.capabilities_pb2.SPECULATIVE_MODE_TWO_MODEL, max_draft_len, spec_cfg, False

    # Support duck-typed / mock spec_config in unit tests.
    mode_str = str(getattr(spec_cfg, "mode", getattr(spec_cfg, "decoding_type", "")) or "").lower()
    if mode_str in ("none", "save_hidden_states"):
        return pb.capabilities_pb2.SPECULATIVE_MODE_NONE, 0, spec_cfg, False
    if mode_str == "auto":
        if max_draft_len == 0:
            max_bs = _positive_int(getattr(args, "max_batch_size", None), 256)
            max_draft_len = 5 if max_bs <= 4 else 3
        return pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL, max_draft_len, spec_cfg, False
    if mode_str in ("ngram", "user_provided"):
        return pb.capabilities_pb2.SPECULATIVE_MODE_TWO_MODEL, max_draft_len, spec_cfg, True
    if getattr(spec_cfg, "is_one_model", False) or mode_str in (
        "one_model",
        "mtp",
        "eagle3_one_model",
        "sa",
        "draft_target_one_model",
        "pard",
        "dflash",
        "dspark",
        "medusa",
        "lookahead",
    ):
        return pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL, max_draft_len, spec_cfg, False
    if mode_str in ("two_model", "draft_target", "eagle", "eagle3"):
        return pb.capabilities_pb2.SPECULATIVE_MODE_TWO_MODEL, max_draft_len, spec_cfg, False
    return pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL, max_draft_len, spec_cfg, False


def _one_model_edit_pass_supported(spec_cfg: object) -> bool:
    """Mirror ``spec_sampler_base._edit_pass_limit(spec_cfg) is None`` without importing torch."""
    if spec_cfg is None:
        return False
    spec_dec_mode = getattr(spec_cfg, "spec_dec_mode", None)
    mode_name = str(
        getattr(spec_dec_mode, "name", None)
        or getattr(spec_cfg, "mode", None)
        or getattr(spec_cfg, "decoding_type", "")
        or ""
    ).upper()
    if getattr(spec_cfg, "use_dynamic_tree", False):
        is_eagle3_fn = getattr(spec_dec_mode, "is_eagle3_one_model", None)
        is_eagle3 = (
            bool(is_eagle3_fn()) if callable(is_eagle3_fn) else mode_name == "EAGLE3_ONE_MODEL"
        )
        top_k = getattr(spec_cfg, "dynamic_tree_max_topK", None) or 0
        if not (is_eagle3 and int(top_k) <= 1):
            return False
    if getattr(spec_cfg, "use_relaxed_acceptance_for_thinking", False):
        return False
    is_sa_fn = getattr(spec_dec_mode, "is_sa", None)
    is_sa = (callable(is_sa_fn) and bool(is_sa_fn())) or mode_name in ("SA", "AUTO")
    if is_sa:
        return False
    return True


def _resolve_top_level_model_type(model_config: object) -> str:
    """Return top-level model_type without importing torch via ``tensorrt_llm.inputs``."""
    if model_config is None:
        return ""
    model_type = getattr(type(model_config), "model_type", None) or getattr(
        model_config, "model_type", ""
    )
    return model_type if isinstance(model_type, str) else ""


def _resolve_discovery_endpoint(src: Mapping[str, object]) -> str:
    """Resolve ZMQ endpoint string from an OpenEngine discovery source dict."""
    ep = src.get("endpoint")
    if isinstance(ep, str) and ep.strip():
        return ep.strip()
    addr = src.get("endpoint_addr")
    if addr is None:
        return ""
    if isinstance(addr, Mapping):
        host = str(addr.get("host", "") or "").strip()
        port_raw = addr.get("port")
        protocol = str(addr.get("protocol", "tcp") or "tcp").strip()
    else:
        host = str(getattr(addr, "host", "") or "").strip()
        port_raw = getattr(addr, "port", None)
        protocol = str(getattr(addr, "protocol", "tcp") or "tcp").strip()
    port = _positive_int(port_raw, 0)
    if not host or port <= 0:
        return ""
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        host = f"[{host}]"
    return f"{protocol}://{host}:{port}"


def _resolve_kv_cache_hash_algo(raw_algo: object) -> str:
    """Resolve effective KV cache hash algorithm without requiring torch imports."""
    algo = str(raw_algo or _KV_CACHE_HASH_ALGO_AUTO).strip()
    if not algo or algo == _KV_CACHE_HASH_ALGO_AUTO:
        return _KV_CACHE_HASH_ALGO_V1
    if algo == _KV_CACHE_HASH_ALGO_V2:
        return _KV_CACHE_HASH_ALGO_V2_64
    return algo


def _cuda_graphs_enabled(args: object) -> bool:
    """Return whether CUDA graph capture is enabled on ``args``."""
    if args is None:
        return False
    if hasattr(args, "cuda_graph_config"):
        return bool(getattr(args, "cuda_graph_config"))
    return bool(getattr(args, "use_cuda_graph", False))


def _resolve_kv_transfer_timeout_ms(transceiver_cfg: object) -> int:
    """Resolve CAP-15 kv_transfer_timeout_ms into uint32 ``[1, 0xFFFFFFFF]``.

    Distinguishes an absent field (default 60_000 ms) from an explicit ``None``
    (unbounded -> ``0xFFFFFFFF``), and clamps finite values to ``[1, 0xFFFFFFFF]``.
    """
    if transceiver_cfg is None:
        return _DEFAULT_KV_TRANSFER_TIMEOUT_MS
    if isinstance(transceiver_cfg, Mapping):
        raw = transceiver_cfg.get("kv_transfer_timeout_ms", _MISSING)
    else:
        raw = getattr(transceiver_cfg, "kv_transfer_timeout_ms", _MISSING)
    if raw is _MISSING:
        return _DEFAULT_KV_TRANSFER_TIMEOUT_MS
    if raw is None:
        return _UINT32_MAX
    parsed = _int_or_none(raw)
    if parsed is None:
        return _DEFAULT_KV_TRANSFER_TIMEOUT_MS
    return max(1, min(_UINT32_MAX, parsed))


def _validate_client_shm_name(name: str) -> None:
    """Validate a client-supplied SHM segment name and reject engine-output segments."""
    wire_codec._shm_path_for_name(name)
    clean_name = name[1:] if name.startswith("/") else name
    if clean_name.startswith(wire_codec.SHM_OUTPUT_PREFIX):
        raise ValueError(
            "client input SHM segment name must not use reserved engine output prefix "
            f"{wire_codec.SHM_OUTPUT_PREFIX!r}"
        )


def _validate_media_io_kwargs(media_io_kwargs: object) -> None:
    """Reject forbidden ``format`` and ``device`` media I/O options for every modality."""
    if not media_io_kwargs:
        return
    if not isinstance(media_io_kwargs, Mapping):
        raise ValueError(
            "media_io_kwargs must be a mapping of modality to options, "
            f"got {type(media_io_kwargs).__name__}"
        )
    for modality, opts in media_io_kwargs.items():
        if not isinstance(opts, Mapping):
            continue
        for key in opts:
            key_str = str(key).strip()
            leaf = key_str.rsplit(".", 1)[-1].strip()
            if key_str in _FORBIDDEN_MM_IO_KEYS or leaf in _FORBIDDEN_MM_IO_KEYS:
                full = f"{modality}.{key_str}" if str(modality) else key_str
                raise ValueError(
                    f"media_io_kwargs option {full!r} is not allowed "
                    "(format and device cannot be overridden)"
                )


def _validate_mm_io_flat_keys(keys: Sequence[str] | Mapping[str, object]) -> None:
    """Validate dotted ``mm.io`` keys (e.g. ``'audio.device'``) via ``_validate_media_io_kwargs``."""
    grouped: dict[str, dict[str, object]] = {}
    key_iter = keys.keys() if isinstance(keys, Mapping) else keys
    for raw_key in key_iter:
        key_str = str(raw_key).strip()
        if not key_str:
            continue
        if "." in key_str:
            mod_name, opt_name = key_str.split(".", 1)
            grouped.setdefault(mod_name.strip(), {})[opt_name.strip()] = None
        else:
            grouped.setdefault("", {})[key_str] = None
    if grouped:
        _validate_media_io_kwargs(grouped)


def _query_engine_config(llm: object) -> dict[str, object] | None:
    """Query worker-resolved engine configuration once from ``executor.get_engine_config()``."""
    executor = getattr(llm, "_executor", None)
    getter = getattr(executor, "get_engine_config", None)
    if not callable(getter):
        getter = getattr(llm, "get_engine_config", None)
    if not callable(getter):
        return None
    try:
        res = getter()
    except Exception as exc:
        logger.warning(
            "Failed to query get_engine_config() during capability build; "
            "falling back to args/config probing: %s",
            exc,
        )
        return None
    if isinstance(res, Mapping):
        return dict(res)
    return None


# Neutral override values for generation_config.json sampling defaults (mirrors
# tensorrt_llm.sampling_params._GENERATION_CONFIG_SAMPLING_FIELDS).
_GENERATION_CONFIG_SAMPLING_FIELDS: frozenset[str] = frozenset(
    {
        "early_stopping",
        "length_penalty",
        "min_p",
        "no_repeat_ngram_size",
        "repetition_penalty",
        "temperature",
        "top_k",
        "top_p",
    }
)

_NEUTRAL_SAMPLING_OVERRIDE: dict[str, int | float] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "length_penalty": 0.0,
    "early_stopping": 1,
}


@dataclasses.dataclass(frozen=True)
class UnservableGenerationDefault:
    """Describes a ``generation_config.json`` default that this deploy cannot serve when omitted.

    When ``only_for_multi_sequence`` is True, the default is only unservable for aggregated
    requests with ``num_sequences > 1`` unless ``TLLM_ALLOW_N_GREEDY_DECODING`` is set.
    """

    field_name: str
    configured_value: object
    neutral_value: int | float
    reason: str
    only_for_multi_sequence: bool = False


_UNSERVABLE_GEN_DEFAULTS_LOCK = threading.Lock()
_UNSERVABLE_GEN_DEFAULTS_BY_ID: dict[
    int, tuple[ProtoMessage, tuple[UnservableGenerationDefault, ...]]
] = {}
_UNSERVABLE_GEN_DEFAULTS_CLONES_LRU: OrderedDict[
    int, tuple[ProtoMessage, tuple[UnservableGenerationDefault, ...]]
] = OrderedDict()
_UNSERVABLE_GEN_DEFAULTS_BY_SIG: OrderedDict[bytes, tuple[UnservableGenerationDefault, ...]] = (
    OrderedDict()
)
_UNSERVABLE_GEN_DEFAULTS_CLONES_MAX = 256
_UNSERVABLE_GEN_DEFAULTS_SIG_MAX = 256


def _capabilities_default_signature(capabilities: ProtoMessage) -> bytes | None:
    """Build a compact content signature matching cloned/filtered Capabilities snapshots."""
    if not (capabilities.HasField("model") or capabilities.HasField("sampling")):
        return None
    parts = [
        capabilities.model.SerializeToString(deterministic=True)
        if capabilities.HasField("model")
        else b"",
        capabilities.sampling.SerializeToString(deterministic=True)
        if capabilities.HasField("sampling")
        else b"",
        capabilities.beam.SerializeToString(deterministic=True)
        if capabilities.HasField("beam")
        else b"",
        capabilities.spec.SerializeToString(deterministic=True)
        if capabilities.HasField("spec")
        else b"",
        capabilities.disagg.instance_id.encode("utf-8") if capabilities.HasField("disagg") else b"",
    ]
    return hashlib.sha256(b"\x00".join(parts)).digest()


def _attach_unservable_generation_defaults(
    capabilities: ProtoMessage,
    defaults: Sequence[UnservableGenerationDefault],
    *,
    is_clone: bool = False,
) -> None:
    """Associate unservable ``generation_config.json`` defaults with ``capabilities`` without mutating protos."""
    items = tuple(defaults)
    cap_id = id(capabilities)
    if is_clone:
        with _UNSERVABLE_GEN_DEFAULTS_LOCK:
            _UNSERVABLE_GEN_DEFAULTS_CLONES_LRU[cap_id] = (capabilities, items)
            _UNSERVABLE_GEN_DEFAULTS_CLONES_LRU.move_to_end(cap_id)
            while len(_UNSERVABLE_GEN_DEFAULTS_CLONES_LRU) > _UNSERVABLE_GEN_DEFAULTS_CLONES_MAX:
                _UNSERVABLE_GEN_DEFAULTS_CLONES_LRU.popitem(last=False)
        return
    sig = _capabilities_default_signature(capabilities)
    with _UNSERVABLE_GEN_DEFAULTS_LOCK:
        # Pin every snapshot built by CapabilitiesBuilder.build() — including snapshots with
        # empty defaults () — as (capabilities, items) under id(capabilities) so identity
        # lookups never collide on reused addresses or clobber siblings with identical signatures.
        _UNSERVABLE_GEN_DEFAULTS_BY_ID[cap_id] = (capabilities, items)
        if sig is not None:
            if items:
                _UNSERVABLE_GEN_DEFAULTS_BY_SIG[sig] = items
                _UNSERVABLE_GEN_DEFAULTS_BY_SIG.move_to_end(sig)
                while len(_UNSERVABLE_GEN_DEFAULTS_BY_SIG) > _UNSERVABLE_GEN_DEFAULTS_SIG_MAX:
                    _UNSERVABLE_GEN_DEFAULTS_BY_SIG.popitem(last=False)
            else:
                _UNSERVABLE_GEN_DEFAULTS_BY_SIG.pop(sig, None)


def get_unservable_generation_defaults(
    capabilities: ProtoMessage,
) -> tuple[UnservableGenerationDefault, ...]:
    """Return unservable ``generation_config.json`` defaults registered for ``capabilities``."""
    cap_id = id(capabilities)
    with _UNSERVABLE_GEN_DEFAULTS_LOCK:
        pinned = _UNSERVABLE_GEN_DEFAULTS_BY_ID.get(cap_id)
        if pinned is not None and pinned[0] is capabilities:
            return pinned[1]
        cloned = _UNSERVABLE_GEN_DEFAULTS_CLONES_LRU.get(cap_id)
        if cloned is not None and cloned[0] is capabilities:
            _UNSERVABLE_GEN_DEFAULTS_CLONES_LRU.move_to_end(cap_id)
            return cloned[1]
    sig = _capabilities_default_signature(capabilities)
    if sig is None:
        return ()
    with _UNSERVABLE_GEN_DEFAULTS_LOCK:
        return _UNSERVABLE_GEN_DEFAULTS_BY_SIG.get(sig, ())


def _params_imply_explicit_greedy(
    *,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    min_p: float | None,
) -> bool:
    """Mirror ``SamplingParams.params_imply_explicit_greedy`` without requiring native bindings."""
    try:
        from tensorrt_llm.sampling_params import SamplingParams

        return bool(
            SamplingParams.params_imply_explicit_greedy(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
            )
        )
    except (ImportError, ModuleNotFoundError, AttributeError):
        return top_k == 1 or top_p == 0.0 or min_p == 1.0 or temperature == 0


def _collect_unservable_generation_config_defaults(
    gen_cfg_values: Mapping[str, object],
    cap_sampling: ProtoMessage,
    cap_beam: ProtoMessage,
    *,
    is_one_model_spec: bool,
    penalties_supported: bool,
    min_p_unsupported: bool,
) -> list[UnservableGenerationDefault]:
    """Identify applied ``generation_config.json`` defaults that this deploy cannot serve.

    Checks all fields in ``_GENERATION_CONFIG_SAMPLING_FIELDS`` that ``SamplingParams`` applies
    when omitted by a request.
    """
    unservable: list[UnservableGenerationDefault] = []
    seen_always: set[str] = set()

    def _add(
        field_name: str,
        configured_value: object,
        reason: str,
        *,
        only_for_multi_sequence: bool = False,
    ) -> None:
        if not only_for_multi_sequence:
            if field_name in seen_always:
                return
            seen_always.add(field_name)
        unservable.append(
            UnservableGenerationDefault(
                field_name=field_name,
                configured_value=configured_value,
                neutral_value=_NEUTRAL_SAMPLING_OVERRIDE[field_name],
                reason=reason,
                only_for_multi_sequence=only_for_multi_sequence,
            )
        )

    # 1. repetition_penalty != 1.0 without penalty support (or invalid <= 0 / non-finite).
    raw_rp = gen_cfg_values.get("repetition_penalty")
    if raw_rp is not None and not isinstance(raw_rp, bool) and isinstance(raw_rp, (int, float)):
        rp_val = float(raw_rp)
        if not math.isfinite(rp_val) or rp_val <= 0.0:
            _add(
                "repetition_penalty",
                raw_rp,
                f"invalid repetition_penalty={raw_rp!r} (must be finite and > 0)",
            )
        elif not penalties_supported and not math.isclose(rp_val, 1.0, rel_tol=1e-6, abs_tol=1e-9):
            _add(
                "repetition_penalty",
                raw_rp,
                "repetition_penalty != 1.0 is unsupported on this deploy (penalties disabled)",
            )

    # 2. min_p > 0 where min_p is unsupported (or outside [0, 1] / non-finite).
    raw_mp = gen_cfg_values.get("min_p")
    eff_mp: float | None = None
    if raw_mp is not None and not isinstance(raw_mp, bool) and isinstance(raw_mp, (int, float)):
        mp_val = float(raw_mp)
        eff_mp = mp_val
        if not math.isfinite(mp_val) or not (0.0 <= mp_val <= 1.0):
            _add(
                "min_p",
                raw_mp,
                f"invalid min_p={raw_mp!r} (must be finite in [0.0, 1.0])",
            )
        elif min_p_unsupported and mp_val > 0.0:
            _add(
                "min_p",
                raw_mp,
                "min_p > 0 is unsupported under non-fused one-model speculative decoding",
            )

    # 3. no_repeat_ngram_size > 0 under one-model speculative decoding (or negative).
    raw_nr = gen_cfg_values.get("no_repeat_ngram_size")
    if raw_nr is not None and not isinstance(raw_nr, bool) and isinstance(raw_nr, int):
        if raw_nr < 0 or raw_nr > _UINT32_MAX:
            _add(
                "no_repeat_ngram_size",
                raw_nr,
                f"invalid no_repeat_ngram_size={raw_nr!r}",
            )
        elif is_one_model_spec and raw_nr > 0:
            _add(
                "no_repeat_ngram_size",
                raw_nr,
                "no_repeat_ngram_size > 0 is unsupported under one-model speculative decoding",
            )

    # 4. top_p == 0 or outside (0, 1].
    raw_tp = gen_cfg_values.get("top_p")
    eff_tp: float | None = None
    if raw_tp is not None and not isinstance(raw_tp, bool) and isinstance(raw_tp, (int, float)):
        tp_val = float(raw_tp)
        eff_tp = tp_val
        if not math.isfinite(tp_val) or tp_val == 0.0 or not (0.0 < tp_val <= 1.0):
            _add(
                "top_p",
                raw_tp,
                f"top_p={raw_tp!r} is outside the servable domain (0.0, 1.0]",
            )

    # 5. temperature < 0 or non-finite.
    raw_temp = gen_cfg_values.get("temperature")
    eff_temp: float | None = None
    if (
        raw_temp is not None
        and not isinstance(raw_temp, bool)
        and isinstance(raw_temp, (int, float))
    ):
        temp_val = float(raw_temp)
        eff_temp = temp_val
        if not math.isfinite(temp_val) or temp_val < 0.0:
            _add(
                "temperature",
                raw_temp,
                f"temperature={raw_temp!r} must be finite and >= 0.0",
            )

    # 6. top_k < 0 or > uint32 max.
    raw_tk = gen_cfg_values.get("top_k")
    eff_tk: int | None = None
    if raw_tk is not None and not isinstance(raw_tk, bool) and isinstance(raw_tk, int):
        eff_tk = raw_tk
        if raw_tk < 0 or raw_tk > _UINT32_MAX:
            _add(
                "top_k",
                raw_tk,
                f"top_k={raw_tk!r} must be in [0, {_UINT32_MAX}]",
            )

    # 7. length_penalty < 0 or non-finite.
    raw_lp = gen_cfg_values.get("length_penalty")
    if raw_lp is not None and not isinstance(raw_lp, bool) and isinstance(raw_lp, (int, float)):
        lp_val = float(raw_lp)
        if not math.isfinite(lp_val) or lp_val < 0.0:
            _add(
                "length_penalty",
                raw_lp,
                f"length_penalty={raw_lp!r} must be finite and >= 0.0",
            )

    # 8. Explicit greedy defaults (params_imply_explicit_greedy) reject num_sequences > 1
    # on AGGREGATED requests unless TLLM_ALLOW_N_GREEDY_DECODING is set.
    if _params_imply_explicit_greedy(
        temperature=eff_temp,
        top_p=eff_tp,
        top_k=eff_tk,
        min_p=eff_mp,
    ):
        if eff_temp == 0 and "temperature" not in seen_always:
            _add(
                "temperature",
                raw_temp,
                "temperature=0 implies greedy decoding which is unsupported with num_sequences > 1",
                only_for_multi_sequence=True,
            )
        if eff_tp == 0.0 and "top_p" not in seen_always:
            _add(
                "top_p",
                raw_tp,
                "top_p=0.0 implies greedy decoding which is unsupported with num_sequences > 1",
                only_for_multi_sequence=True,
            )
        if eff_tk == 1 and "top_k" not in seen_always:
            _add(
                "top_k",
                raw_tk,
                "top_k=1 implies greedy decoding which is unsupported with num_sequences > 1",
                only_for_multi_sequence=True,
            )
        if eff_mp == 1.0 and "min_p" not in seen_always:
            _add(
                "min_p",
                raw_mp,
                "min_p=1.0 implies greedy decoding which is unsupported with num_sequences > 1",
                only_for_multi_sequence=True,
            )

    # Keep domain arguments referenced for future domain-coupled checks.
    del cap_sampling, cap_beam
    return unservable


def _apply_generation_config_domain_defaults(
    gen_cfg_values: Mapping[str, object],
    cap_sampling: ProtoMessage,
    cap_beam: ProtoMessage,
    *,
    is_one_model_spec: bool = False,
    penalties_supported: bool = True,
    min_p_unsupported: bool = False,
) -> list[UnservableGenerationDefault]:
    """Populate advertised sampling/beam domain ``default_value`` fields from ``generation_config``.

    Returns a list of applied ``generation_config.json`` defaults that this deploy cannot serve
    when omitted by a request.
    """
    filtered_values = {
        k: v for k, v in gen_cfg_values.items() if k in _GENERATION_CONFIG_SAMPLING_FIELDS
    }
    float_domains: tuple[tuple[str, ProtoMessage], ...] = (
        ("temperature", cap_sampling.temperature),
        ("top_p", cap_sampling.top_p),
        ("min_p", cap_sampling.min_p),
        ("repetition_penalty", cap_sampling.repetition_penalty),
        ("length_penalty", cap_beam.length_penalty),
    )
    for key, dom in float_domains:
        raw = filtered_values.get(key)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        fval = float(raw)
        if _check_float_domain(fval, dom, f"sampling.{key}") is None:
            dom.default_value = fval

    uint32_domains: tuple[tuple[str, ProtoMessage], ...] = (
        ("top_k", cap_sampling.top_k),
        ("no_repeat_ngram_size", cap_sampling.no_repeat_ngram_size),
    )
    for key, dom in uint32_domains:
        raw = filtered_values.get(key)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, int):
            continue
        if not (0 <= raw <= _UINT32_MAX):
            continue
        if _check_int_domain(raw, dom, f"sampling.{key}") is None:
            dom.default_value = raw

    raw_es = filtered_values.get("early_stopping")
    if isinstance(raw_es, bool):
        es_val: int | None = int(raw_es)
    elif isinstance(raw_es, int) and raw_es >= 0:
        es_val = raw_es if raw_es in (0, 1, 2) else 2
    else:
        es_val = None
    if es_val is not None and (
        _check_int_domain(es_val, cap_beam.early_stopping, "sampling.early_stopping") is None
    ):
        cap_beam.early_stopping.default_value = es_val

    return _collect_unservable_generation_config_defaults(
        filtered_values,
        cap_sampling,
        cap_beam,
        is_one_model_spec=is_one_model_spec,
        penalties_supported=penalties_supported,
        min_p_unsupported=min_p_unsupported,
    )


def _is_engine_tracing_active(args: object, *, tracing_enabled: bool | None = None) -> bool:
    """Return whether OpenTelemetry engine span emission is enabled."""
    if tracing_enabled is not None:
        return bool(tracing_enabled)
    tracing_mod = sys.modules.get("tensorrt_llm.llmapi.tracing")
    if tracing_mod is not None:
        try:
            is_enabled = vars(tracing_mod).get("is_tracing_enabled")
            if callable(is_enabled) and bool(is_enabled()):
                return True
        except Exception as exc:
            logger.debug("tracing_mod.is_tracing_enabled probe failed: %s", exc)
    return bool(getattr(args, "otlp_traces_endpoint", None))


_DEFAULT_HOST_BLOB_QUOTA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB


def resolve_effective_session_blob_quota(
    session_quota: int | None,
    host_quota: int | None,
) -> int:
    """Resolve the single effective per-session blob quota enforced by BlobStore.

    Both ``Capabilities.tensor.session_blob_quota_bytes`` and
    ``SessionAccepted.limits.session_blob_quota_bytes`` advertise this value:
      - ``min(effective_session, effective_host)`` when both are positive;
      - the single positive quota when only one is positive;
      - ``0`` (unlimited / no blob quota) only when both are ``0``.
    """
    eff_session = (
        max(0, int(session_quota))
        if session_quota is not None
        else int(DEFAULT_SESSION_LIMITS["session_blob_quota_bytes"])
    )
    eff_host = max(0, int(host_quota)) if host_quota is not None else _DEFAULT_HOST_BLOB_QUOTA_BYTES
    if eff_session > 0 and eff_host > 0:
        return min(eff_session, eff_host)
    if eff_session > 0:
        return eff_session
    if eff_host > 0:
        return eff_host
    return 0


def _collect_strict_oov_ints(
    raw: object,
    vocab_size: int,
    out: set[int],
) -> None:
    """Add strict int token IDs in ``[vocab_size, _INT32_MAX]`` from ``raw`` into ``out``."""
    if raw is None or isinstance(raw, bool):
        return
    if isinstance(raw, int):
        if vocab_size <= raw <= _INT32_MAX:
            out.add(raw)
        return
    tolist_fn = getattr(raw, "tolist", None)
    if callable(tolist_fn):
        try:
            converted = tolist_fn()
        except Exception:
            return
        if converted is not raw:
            _collect_strict_oov_ints(converted, vocab_size, out)
        return
    if isinstance(raw, (str, bytes, bytearray, Mapping)):
        return
    if isinstance(raw, Iterable):
        try:
            for item in raw:
                _collect_strict_oov_ints(item, vocab_size, out)
        except Exception:
            return


def collect_oov_mm_placeholder_token_ids(
    llm: object,
    vocab_size: int,
) -> frozenset[int]:
    """Collect model-declared OOV multimodal placeholder token IDs (>= ``vocab_size``).

    Inspects the LLM input processor (``llm.input_processor``, ``llm._input_processor``,
    ``llm._executor.input_processor``, ``llm._executor._input_processor``) for:
      - ``get_mm_token_ids()`` (safely guarded against tensors, None, iterables, or errors),
      - ``tllm_multimodal_token_id`` and ``_tllm_multimodal_token_id`` attributes.
    Only strict integers in ``[vocab_size, _INT32_MAX]`` are returned.
    """
    v_size = int(vocab_size)
    if v_size <= 0 or llm is None:
        return frozenset()

    executor = getattr(llm, "_executor", None)
    processors: list[object] = []
    seen_proc_ids: set[int] = set()
    for owner in (llm, executor):
        if owner is None:
            continue
        for attr in ("input_processor", "_input_processor"):
            proc = getattr(owner, attr, None)
            if proc is not None and id(proc) not in seen_proc_ids:
                seen_proc_ids.add(id(proc))
                processors.append(proc)

    found: set[int] = set()
    for proc in processors:
        getter = getattr(proc, "get_mm_token_ids", None)
        if callable(getter):
            try:
                raw_ids = getter()
            except Exception as exc:
                logger.debug("input_processor.get_mm_token_ids() probe failed: %s", exc)
                raw_ids = None
            _collect_strict_oov_ints(raw_ids, v_size, found)
        for attr_name in ("tllm_multimodal_token_id", "_tllm_multimodal_token_id"):
            try:
                raw_attr = getattr(proc, attr_name, None)
            except Exception as exc:
                logger.debug("input_processor.%s probe failed: %s", attr_name, exc)
                raw_attr = None
            if isinstance(raw_attr, int) and not isinstance(raw_attr, bool):
                if v_size <= raw_attr <= _INT32_MAX:
                    found.add(raw_attr)
    return frozenset(found)


def _is_valid_token_id(tid: int, vocab_size: int) -> bool:
    return tid >= 0 and (vocab_size <= 0 or tid < vocab_size)


def _extract_preprocessed_mm_placeholder_spans(
    req: ProtoMessage,
    prompt_len: int,
) -> list[tuple[int, int]]:
    """Return sorted ``(start, end)`` placeholder token spans from ``req.mm.items`` (PREPROCESSED)."""
    if not req.HasField("mm") or req.mm.mode != pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED:
        return []
    spans: list[tuple[int, int]] = []
    for it in req.mm.items:
        if it.run_positions and len(it.run_positions) == len(it.run_lengths):
            for rp_raw, rl_raw in zip(it.run_positions, it.run_lengths):
                rp = int(rp_raw)
                rl = int(rl_raw)
                if rl > 0 and 0 <= rp and rp + rl <= prompt_len:
                    spans.append((rp, rp + rl))
        else:
            pos = int(it.position)
            length = int(it.length)
            if length > 0 and 0 <= pos and pos + length <= prompt_len:
                spans.append((pos, pos + length))
    spans.sort()
    return spans


def _validate_token_sequence_with_mm_spans(
    tokens: Sequence[int],
    vocab_size: int,
    *,
    mm_spans: Sequence[tuple[int, int]] = (),
    allow_oov_mm_tokens: bool = False,
    allowed_oov_ids: AbstractSet[int] = frozenset(),
) -> int | None:
    """Validate token IDs in ``tokens``, permitting only model-declared OOV placeholder IDs.

    Returns the first offending token ID, or ``None`` if all tokens are valid.
    When ``allowed_oov_ids`` is empty, every token ID >= ``vocab_size`` is rejected.
    When ``allowed_oov_ids`` is non-empty:
      - if ``mm_spans`` is non-empty, only indices inside those spans may carry IDs from
        ``allowed_oov_ids`` (never arbitrary IDs up to ``_INT32_MAX``);
      - if ``mm_spans`` is empty and ``allow_oov_mm_tokens`` is True, IDs from
        ``allowed_oov_ids`` are permitted at any position.
    """
    if not allowed_oov_ids:
        for raw_tid in tokens:
            tid = int(raw_tid)
            if tid < 0 or tid > _INT32_MAX or not _is_valid_token_id(tid, vocab_size):
                return tid
        return None

    if not mm_spans:
        for raw_tid in tokens:
            tid = int(raw_tid)
            if tid < 0 or tid > _INT32_MAX:
                return tid
            if _is_valid_token_id(tid, vocab_size):
                continue
            if not (allow_oov_mm_tokens and tid in allowed_oov_ids):
                return tid
        return None

    span_idx = 0
    num_spans = len(mm_spans)
    for pos, raw_tid in enumerate(tokens):
        tid = int(raw_tid)
        if tid < 0 or tid > _INT32_MAX:
            return tid
        while span_idx < num_spans and mm_spans[span_idx][1] <= pos:
            span_idx += 1
        in_mm_span = span_idx < num_spans and mm_spans[span_idx][0] <= pos < mm_spans[span_idx][1]
        if _is_valid_token_id(tid, vocab_size):
            continue
        if not (in_mm_span and tid in allowed_oov_ids):
            return tid
    return None


def _make_float_domain(
    kind: int,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_exclusive: bool = False,
    max_exclusive: bool = False,
    values: Sequence[float] = (),
    default_value: float | None = None,
) -> ProtoMessage:
    msg = pb.capabilities_pb2.FloatParamDomain(
        kind=kind,
        min_exclusive=min_exclusive,
        max_exclusive=max_exclusive,
        values=list(values),
    )
    if min_value is not None:
        msg.min_value = float(min_value)
    if max_value is not None:
        msg.max_value = float(max_value)
    if default_value is not None:
        msg.default_value = float(default_value)
    return msg


def _make_int_domain(
    domain_cls: Callable[..., ProtoMessage],
    kind: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    values: Sequence[int] = (),
    default_value: int | None = None,
) -> ProtoMessage:
    msg = domain_cls(kind=kind, values=list(values))
    if min_value is not None:
        msg.min_value = int(min_value)
    if max_value is not None:
        msg.max_value = int(max_value)
    if default_value is not None:
        msg.default_value = int(default_value)
    return msg


def _kv_transfer_backend(args: object) -> str:
    transceiver = getattr(args, "cache_transceiver_config", None)
    if transceiver is None:
        return ""
    backend = (
        transceiver.get("backend")
        if isinstance(transceiver, Mapping)
        else getattr(transceiver, "backend", None)
    )
    if backend is None:
        return ""
    backend_str = str(backend).strip()
    return backend_str


def _vocab_size(llm: object) -> int:
    cfg = getattr(llm, "_hf_model_config", None)
    for cand in (cfg, getattr(cfg, "text_config", None)):
        v = _positive_int(getattr(cand, "vocab_size", None), 0)
        if v > 0:
            return v
    tok = getattr(llm, "tokenizer", None)
    if tok is not None:
        hf_tok = getattr(tok, "tokenizer", None) or tok
        v = _sized_len_or_zero(hf_tok)
        if v > 0:
            return v
        v = _positive_int(getattr(hf_tok, "vocab_size", None), 0)
        if v > 0:
            return v
    return _positive_int(getattr(getattr(llm, "args", None), "vocab_size", None), 0)


def _model_architecture(llm: object) -> str:
    cfg = getattr(llm, "_hf_model_config", None)
    archs = getattr(cfg, "architectures", None)
    if isinstance(archs, (list, tuple)) and archs:
        return str(archs[0])
    arch = getattr(cfg, "architecture", None) or getattr(llm, "architecture", None)
    return str(arch) if arch else ""


def _resolve_modalities(llm: object) -> list[int]:
    """Detect supported multimodal modalities from input_processor or explicit llm metadata."""
    args = getattr(llm, "args", None)
    if getattr(args, "disable_mm_encoder", False):
        return []
    raw = getattr(llm, "supported_modalities", None)
    if raw is None:
        ip = getattr(llm, "input_processor", None)
        raw = getattr(ip, "supported_modalities", None)
    if not raw:
        return []
    out: list[int] = []
    for item in raw:
        if isinstance(item, int) and item in (
            pb.common_pb2.MODALITY_IMAGE,
            pb.common_pb2.MODALITY_VIDEO,
            pb.common_pb2.MODALITY_AUDIO,
        ):
            if item not in out:
                out.append(item)
        else:
            ev = _MODALITY_NAME_TO_ENUM.get(str(item).lower())
            if ev is not None and ev not in out:
                out.append(ev)
    return out


def _image_routing_version(llm: object, modalities: Sequence[int]) -> int:
    """Compute CAP-12 image_routing_version (0 = unsupported)."""
    explicit = getattr(llm, "image_routing_version", None)
    if explicit is not None:
        return _nonneg_int(explicit, 0)
    if pb.common_pb2.MODALITY_IMAGE not in modalities:
        return 0
    args = getattr(llm, "args", None)
    if _kv_transfer_backend(args):
        return 0
    cache = getattr(args, "kv_cache_config", None)
    if not (
        getattr(cache, "use_kv_cache_manager_v2", False) is True
        and getattr(cache, "enable_block_reuse", False) is True
    ):
        return 0
    kv_events = getattr(cache, "kv_events_config", None)
    if (
        kv_events is None
        or not getattr(kv_events, "enable_kv_cache_events", False)
        or getattr(kv_events, "publisher", None) != "zmq"
    ):
        return 0
    cfg = getattr(getattr(llm, "input_processor", None), "config", None) or getattr(
        llm, "_hf_model_config", None
    )
    model_type = _resolve_top_level_model_type(cfg).lower()
    if model_type == "qwen3_vl":
        return 1
    return 0


_MAX_SEQ_LEN_CONFIG_KEYS: tuple[str, ...] = (
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
)
_MAX_SEQ_LEN_SUBCONFIG_KEYS: tuple[str, ...] = (
    "text_config",
    "llm_config",
    "language_config",
)


def _probe_max_seq_len_from_obj_or_dict(
    root: object,
    *,
    sub_keys: Sequence[str] = _MAX_SEQ_LEN_SUBCONFIG_KEYS,
    value_keys: Sequence[str] = _MAX_SEQ_LEN_CONFIG_KEYS,
) -> int:
    """Probe positive ``max_seq_len`` from a config object/mapping and its nested sub-configs."""
    if root is None:
        return 0
    candidates: list[object] = [root]
    is_mapping = isinstance(root, Mapping)
    for sub_name in sub_keys:
        sub = root.get(sub_name) if isinstance(root, Mapping) else getattr(root, sub_name, None)
        if sub is not None:
            candidates.append(sub)
    for cfg_obj in candidates:
        if is_mapping and not isinstance(cfg_obj, Mapping):
            continue
        for key in value_keys:
            raw = cfg_obj.get(key) if isinstance(cfg_obj, Mapping) else getattr(cfg_obj, key, None)
            val = _positive_int(raw, 0)
            if val > 0:
                return val
    return 0


def _build_rendezvous_tickets(
    dparams: object,
    instance_id: str,
    transfer_backend: str,
) -> list[ProtoMessage]:
    """Normalize disaggregated params into ``RendezvousTicket`` messages (CAP-15)."""
    if not isinstance(dparams, Mapping):
        return []
    raw_eps = dparams.get("ctx_info_endpoint")
    if isinstance(raw_eps, str):
        eps: Sequence[object] = (raw_eps,)
    elif isinstance(raw_eps, Sequence) and not isinstance(raw_eps, (bytes, bytearray)):
        eps = raw_eps
    else:
        return []
    ctx_dp_rank = _int_or_none(dparams.get("ctx_dp_rank"))
    tickets: list[ProtoMessage] = []
    for ep_str in eps:
        if ep_str:
            t_msg = pb.disagg_pb2.RendezvousTicket(
                ctx_instance_id=instance_id,
                transfer_backend=transfer_backend,
                endpoint=str(ep_str),
            )
            if ctx_dp_rank is not None:
                t_msg.attention_dp_rank = ctx_dp_rank
            tickets.append(t_msg)
    return tickets


def _sleep_config_enabled(llm_args: object) -> bool:
    """Return whether runtime sleep/wakeup & memory status APIs are enabled by ``llm_args``."""
    return getattr(llm_args, "sleep_config", None) is not None or (
        llm_args is None or not hasattr(llm_args, "sleep_config")
    )


def _resolve_allowed_deliveries(
    negotiated_deliveries: Sequence[int] | None,
    capabilities: ProtoMessage,
) -> set[int]:
    """Resolve the effective set of allowed ``TensorDelivery`` enum values."""
    if negotiated_deliveries is not None:
        return {int(d) for d in negotiated_deliveries}
    if capabilities.HasField("tensor"):
        return {int(d) for d in capabilities.tensor.deliveries}
    return {
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    }


def _derive_effective_max_tokens(
    prompt_len: int,
    *,
    cp_size: int,
    max_seq_len: int,
    req_max_tokens: int | None,
    is_unexpanded_media: bool = False,
    handoff: ProtoMessage | None = None,
    is_gen_only: bool = False,
    max_seq_len_counts_whole_sequence: bool = False,
) -> tuple[int, bool, int]:
    """Derive ``(effective_max_tokens, max_tokens_clamped, derived_max)`` for REQ-40.

    Raises ``ValueError`` when the effective prompt length reaches or exceeds ``max_seq_len``
    (unless ``is_unexpanded_media`` is True) or when ``handoff.effective_max_tokens`` is invalid
    or exceeds the local ``derived_max``.
    """
    eff_cp = 1 if max_seq_len_counts_whole_sequence else max(1, int(cp_size))
    if max_seq_len > 0:
        eff_prompt_len = prompt_len // eff_cp
        remaining = max_seq_len - eff_prompt_len
        if remaining <= 0 and not is_unexpanded_media:
            raise ValueError(
                f"effective prompt length {eff_prompt_len} "
                f"reaches or exceeds max_seq_len ({max_seq_len})"
            )
        derived_max = max(1, remaining) if remaining <= 0 else remaining
    else:
        derived_max = 0

    if req_max_tokens is not None:
        req_max = int(req_max_tokens)
        if derived_max > 0 and req_max > derived_max:
            effective_max_tokens = derived_max
            max_tokens_clamped = True
        else:
            effective_max_tokens = req_max
            max_tokens_clamped = False
    else:
        effective_max_tokens = derived_max if derived_max > 0 else 2048
        max_tokens_clamped = False

    if is_gen_only and handoff is not None and handoff.HasField("effective_max_tokens"):
        ho_max = int(handoff.effective_max_tokens.value)
        if ho_max <= 0:
            raise ValueError("handoff.effective_max_tokens.value must be >= 1")
        if derived_max > 0 and ho_max > derived_max:
            raise ValueError(
                f"handoff.effective_max_tokens.value ({ho_max}) exceeds local max_tokens "
                f"limit ({derived_max})"
            )
        if req_max_tokens is not None:
            req_max = int(req_max_tokens)
            if req_max < ho_max:
                effective_max_tokens = req_max
                max_tokens_clamped = False
            else:
                effective_max_tokens = ho_max
                max_tokens_clamped = bool(handoff.effective_max_tokens.clamped)
        else:
            effective_max_tokens = ho_max
            max_tokens_clamped = bool(handoff.effective_max_tokens.clamped)

    return effective_max_tokens, max_tokens_clamped, derived_max


class CapabilitiesBuilder:
    """Builds and validates a complete CAP-01..CAP-21 ``capabilities_pb2.Capabilities`` snapshot."""

    def __init__(
        self,
        llm: object,
        *,
        model_name: str = "",
        served_names: Sequence[str] = (),
        instance_id: str = "",
        engine_name: str = "trtllm-pytorch",
        engine_build: str = "",
        loaded_loras: Sequence[ProtoMessage] = (),
        registered_logits_processors: Sequence[str] = (),
        additional_outputs: Sequence[ProtoMessage] = (),
        extension_namespaces: Sequence[ProtoMessage] = (),
        kv_event_sources: Sequence[ProtoMessage] = (),
        blob_store: object | None = None,
        enable_shm: bool = True,
        enable_cuda_ipc: bool = False,
        admin_capabilities: Mapping[str, bool] | None = None,
        server_role: object | None = None,
        tracing_enabled: bool | None = None,
    ) -> None:
        self._llm = llm
        self._model_name = model_name
        self._served_names = list(served_names)
        self._instance_id = instance_id
        self._engine_name = engine_name
        self._engine_build = engine_build
        self._loaded_loras = list(loaded_loras)
        self._registered_logits_processors = list(registered_logits_processors)
        self._additional_outputs = list(additional_outputs)
        self._extension_namespaces = list(extension_namespaces)
        self._kv_event_sources = list(kv_event_sources)
        self._blob_store = blob_store
        self._enable_shm = enable_shm
        self._enable_cuda_ipc = enable_cuda_ipc
        self._admin_capabilities = dict(admin_capabilities) if admin_capabilities else {}
        self._server_role = server_role
        self._tracing_enabled = tracing_enabled
        self._max_seq_len_counts_whole_sequence: bool = False
        self._unservable_generation_defaults: tuple[UnservableGenerationDefault, ...] = ()

    @property
    def max_seq_len_counts_whole_sequence(self) -> bool:
        """Whether the worker-resolved ``max_seq_len`` bounds the whole sequence rather than a CP share."""
        return self._max_seq_len_counts_whole_sequence

    @property
    def unservable_generation_defaults(self) -> tuple[UnservableGenerationDefault, ...]:
        """Applied ``generation_config.json`` defaults that this deploy cannot serve when omitted."""
        return self._unservable_generation_defaults

    def build(self) -> ProtoMessage:
        llm = self._llm
        args = getattr(llm, "args", None)
        tokenizer = getattr(llm, "tokenizer", None)
        model_dir = getattr(llm, "_hf_model_dir", None) or getattr(args, "model", None)

        spec_mode, max_draft_len, spec_cfg, has_spec_drafter = _detect_speculative_info(args, llm)
        is_one_model_spec = spec_mode == pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL

        # CAP-02 TokenizerFingerprint: resolve tokenizer_dir separately from model_dir because
        # TorchLlmArgs.validate_and_init_tokenizer() replaces args.tokenizer with a tokenizer
        # object in place, so prefer hf_tok.name_or_path when it points to a local directory.
        hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
        tok_dir_candidates = (
            getattr(hf_tok, "name_or_path", None),
            getattr(args, "tokenizer", None)
            if isinstance(getattr(args, "tokenizer", None), (str, os.PathLike))
            else None,
            model_dir,
        )
        resolved_tok_dir = next(
            (cand for cand in tok_dir_candidates if cand and os.path.isdir(str(cand))),
            None,
        )
        resolved_model_dir = model_dir if (model_dir and os.path.isdir(str(model_dir))) else None
        tok_fp = compute_tokenizer_fingerprint_pb(
            tokenizer,
            resolved_model_dir,
            tokenizer_dir=resolved_tok_dir,
        )

        # CAP-01 ModelCapabilities
        vocab_size = _vocab_size(llm) or int(tok_fp.vocab_size)
        model_name = self._model_name or str(
            getattr(args, "model", "") or getattr(llm, "model", "") or "unknown"
        )
        served_names = self._served_names or [model_name]
        engine_build = self._engine_build
        if not engine_build:
            try:
                import tensorrt_llm

                engine_build = str(getattr(tensorrt_llm, "__version__", "dev"))
            except (ImportError, AttributeError):
                engine_build = "dev"

        engine_cfg = _query_engine_config(llm)
        if engine_cfg is not None and "max_seq_len_counts_whole_sequence" in engine_cfg:
            self._max_seq_len_counts_whole_sequence = bool(
                engine_cfg["max_seq_len_counts_whole_sequence"]
            )
        else:
            _exec_for_whole = getattr(llm, "_executor", None)
            _whole_fn = getattr(_exec_for_whole, "_max_seq_len_counts_whole_sequence", None)
            if callable(_whole_fn):
                try:
                    self._max_seq_len_counts_whole_sequence = bool(_whole_fn())
                except Exception as exc:
                    logger.debug(
                        "executor._max_seq_len_counts_whole_sequence probe failed: %s", exc
                    )
                    self._max_seq_len_counts_whole_sequence = False
            elif isinstance(getattr(llm, "max_seq_len_counts_whole_sequence", None), bool):
                self._max_seq_len_counts_whole_sequence = bool(
                    getattr(llm, "max_seq_len_counts_whole_sequence")
                )
            else:
                self._max_seq_len_counts_whole_sequence = False

        max_seq_len = (
            _positive_int(engine_cfg.get("max_seq_len"), 0) if engine_cfg is not None else 0
        )
        if max_seq_len <= 0:
            max_seq_len = _positive_int(getattr(args, "max_seq_len", None), 0)
        if max_seq_len <= 0:
            hf_cfg = getattr(llm, "_hf_model_config", None)
            if hf_cfg is None:
                hf_cfg = getattr(getattr(llm, "input_processor", None), "config", None)
            max_seq_len = _probe_max_seq_len_from_obj_or_dict(hf_cfg)
        if max_seq_len <= 0:
            # Fallback to executor/model_engine inferred max_seq_len if available.
            _exec = getattr(llm, "_executor", None)
            for _obj in (llm, _exec, getattr(_exec, "engine", None)):
                cand = _positive_int(getattr(_obj, "max_seq_len", None), 0)
                if cand > 0:
                    max_seq_len = cand
                    break
        if max_seq_len <= 0:
            # Also try reading config.json from model_dir when _hf_model_config is absent.
            _mdir = getattr(args, "model", None) or getattr(llm, "_model", None) or self._model_name
            if _mdir and os.path.isdir(str(_mdir)):
                _cfg_path = Path(str(_mdir)) / "config.json"
                if _cfg_path.is_file():
                    try:
                        _raw = json.loads(_cfg_path.read_text(encoding="utf-8"))
                        if isinstance(_raw, dict):
                            max_seq_len = _probe_max_seq_len_from_obj_or_dict(
                                _raw,
                                sub_keys=("text_config", "llm_config"),
                            )
                    except (OSError, ValueError):
                        pass
        max_num_tokens = _positive_int(getattr(args, "max_num_tokens", None), 8192)
        max_batch_size = _positive_int(getattr(args, "max_batch_size", None), 256)
        chunked_prefill = bool(getattr(args, "enable_chunked_prefill", True))
        is_enc_dec = bool(
            getattr(llm, "is_encoder_decoder", False)
            or getattr(getattr(llm, "_hf_model_config", None), "is_encoder_decoder", False)
        )
        stream_interval = _positive_int(getattr(args, "stream_interval", None), 1)
        eos_ids = list(tok_fp.eos_token_ids)
        if not eos_ids:
            eos_ids = _token_ids_list(
                getattr(getattr(llm, "_hf_model_config", None), "eos_token_id", None)
            )
        bos_id = (
            int(tok_fp.bos_token_id)
            if tok_fp.HasField("bos_token_id")
            else _int_or_none(getattr(getattr(llm, "_hf_model_config", None), "bos_token_id", None))
        )
        pad_id = _int_or_none(
            getattr(tokenizer, "pad_token_id", None)
            if tokenizer is not None
            else getattr(getattr(llm, "_hf_model_config", None), "pad_token_id", None)
        )

        cap_model = pb.capabilities_pb2.ModelCapabilities(
            name=model_name,
            served_names=served_names,
            architecture=_model_architecture(llm),
            engine_name=self._engine_name,
            engine_build=engine_build,
            vocab_size=vocab_size,
            is_encoder_decoder=is_enc_dec,
            max_seq_len=max_seq_len,
            max_num_tokens=max_num_tokens,
            max_batch_size=max_batch_size,
            chunked_prefill=chunked_prefill,
            eos_token_ids=eos_ids,
            stream_interval=stream_interval,
        )
        if bos_id is not None:
            cap_model.bos_token_id = bos_id
        if pad_id is not None:
            cap_model.pad_token_id = pad_id
        rp = getattr(args, "reasoning_parser", None)
        if rp:
            cap_model.reasoning_parser = str(rp)
        tcp = getattr(args, "tool_call_parser", None)
        if tcp:
            cap_model.tool_call_parser = str(tcp)

        # CAP-03 SamplingCapabilities (dynamically tightened for one-model speculation and beam)
        max_beam_width = _positive_int(getattr(args, "max_beam_width", None), 1)
        beam_enabled = max_beam_width > 1
        pp_size = _positive_int(getattr(args, "pipeline_parallel_size", None), 1)
        max_num_sequences = min(_MAX_NUM_SEQUENCES, max_batch_size * pp_size)

        adv_mode = getattr(spec_cfg, "advanced_sampling_mode", None) if spec_cfg else None
        skips_top_k = bool(getattr(adv_mode, "skips_top_k", False)) if is_one_model_spec else False
        skips_top_p = bool(getattr(adv_mode, "skips_top_p", False)) if is_one_model_spec else False
        min_p_unsupported = is_one_model_spec and not bool(getattr(adv_mode, "is_fused", False))
        penalties_supported = (not is_one_model_spec) or (
            bool(getattr(spec_cfg, "enable_penalty", False))
            and _one_model_edit_pass_supported(spec_cfg)
        )
        top_p_decay_unsupported = is_one_model_spec or beam_enabled or has_spec_drafter

        PK = pb.capabilities_pb2
        dom_temperature = _make_float_domain(
            PK.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, default_value=1.0
        )
        dom_top_k = (
            _make_int_domain(
                PK.Uint32ParamDomain,
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY,
                values=(0,),
                default_value=0,
            )
            if skips_top_k
            else _make_int_domain(PK.Uint32ParamDomain, PK.PARAM_DOMAIN_KIND_ANY, default_value=0)
        )
        dom_top_p = (
            _make_float_domain(
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=(1.0,), default_value=1.0
            )
            if skips_top_p
            else _make_float_domain(
                PK.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
                default_value=1.0,
            )
        )
        dom_top_p_decay = (
            _make_float_domain(PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
            if top_p_decay_unsupported
            else _make_float_domain(
                PK.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
                default_value=1.0,
            )
        )
        dom_top_p_min = (
            _make_float_domain(PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
            if top_p_decay_unsupported
            else _make_float_domain(
                PK.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
                default_value=1e-6,
            )
        )
        dom_top_p_reset_ids = (
            _make_int_domain(PK.Int32ParamDomain, PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
            if top_p_decay_unsupported
            else _make_int_domain(
                PK.Int32ParamDomain,
                PK.PARAM_DOMAIN_KIND_RANGE,
                min_value=0,
                max_value=min(vocab_size - 1, _INT32_MAX) if vocab_size > 0 else None,
            )
        )
        dom_min_p = (
            _make_float_domain(
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=(0.0,), default_value=0.0
            )
            if min_p_unsupported
            else _make_float_domain(
                PK.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, max_value=1.0, default_value=0.0
            )
        )
        dom_seed = _make_int_domain(PK.Uint64ParamDomain, PK.PARAM_DOMAIN_KIND_ANY, default_value=0)
        dom_rep_pen = (
            _make_float_domain(
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=(1.0,), default_value=1.0
            )
            if not penalties_supported
            else _make_float_domain(
                PK.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                min_exclusive=True,
                default_value=1.0,
            )
        )
        dom_pres_pen = (
            _make_float_domain(
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=(0.0,), default_value=0.0
            )
            if not penalties_supported
            else _make_float_domain(PK.PARAM_DOMAIN_KIND_ANY, default_value=0.0)
        )
        dom_freq_pen = (
            _make_float_domain(
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=(0.0,), default_value=0.0
            )
            if not penalties_supported
            else _make_float_domain(PK.PARAM_DOMAIN_KIND_ANY, default_value=0.0)
        )
        dom_prompt_ignore = (
            _make_int_domain(PK.Uint32ParamDomain, PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
            if not penalties_supported
            else _make_int_domain(PK.Uint32ParamDomain, PK.PARAM_DOMAIN_KIND_ANY, default_value=0)
        )
        dom_no_repeat = (
            _make_int_domain(
                PK.Uint32ParamDomain,
                PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY,
                values=(0,),
                default_value=0,
            )
            if is_one_model_spec
            else _make_int_domain(PK.Uint32ParamDomain, PK.PARAM_DOMAIN_KIND_ANY, default_value=0)
        )

        logit_bias_supported = vocab_size > 0 and penalties_supported and not is_one_model_spec
        cap_sampling = pb.capabilities_pb2.SamplingCapabilities(
            max_num_sequences=max_num_sequences,
            temperature=dom_temperature,
            top_k=dom_top_k,
            top_p=dom_top_p,
            top_p_decay=dom_top_p_decay,
            top_p_min=dom_top_p_min,
            top_p_reset_ids=dom_top_p_reset_ids,
            min_p=dom_min_p,
            seed=dom_seed,
            seed_scope=pb.capabilities_pb2.SEED_SCOPE_BATCH_DEPENDENT,
            repetition_penalty=dom_rep_pen,
            presence_penalty=dom_pres_pen,
            frequency_penalty=dom_freq_pen,
            prompt_ignore_length=dom_prompt_ignore,
            no_repeat_ngram_size=dom_no_repeat,
            logit_bias=pb.capabilities_pb2.LogitBiasCapability(
                supported=logit_bias_supported,
                max_entries=_MAX_LOGIT_BIAS_ENTRIES if logit_bias_supported else 0,
            ),
        )

        # CAP-04 BeamCapabilities (VALUES{max_beam_width} per PyExecutor admission rule)
        cap_beam = pb.capabilities_pb2.BeamCapabilities(
            max_beam_width=max_beam_width,
            beam_width=_make_int_domain(
                PK.Uint32ParamDomain,
                PK.PARAM_DOMAIN_KIND_VALUES,
                values=(max_beam_width,),
                default_value=max_beam_width,
            ),
            width_array=beam_enabled,
            length_penalty=(
                _make_float_domain(PK.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, default_value=0.0)
                if beam_enabled
                else _make_float_domain(
                    PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=(0.0,), default_value=0.0
                )
            ),
            early_stopping=(
                _make_int_domain(
                    PK.Int32ParamDomain,
                    PK.PARAM_DOMAIN_KIND_VALUES,
                    values=(0, 1, 2),
                    default_value=1,
                )
                if beam_enabled
                else _make_int_domain(PK.Int32ParamDomain, PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
            ),
            diversity_rate=(
                _make_float_domain(PK.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, default_value=0.0)
                if beam_enabled
                else _make_float_domain(PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
            ),
        )

        unservable_gen_defaults: list[UnservableGenerationDefault] = []
        if getattr(args, "generation_config", None) == "auto":
            gen_cfg_explicit = getattr(llm, "_generation_config_explicit_values", None)
            if isinstance(gen_cfg_explicit, Mapping) and gen_cfg_explicit:
                unservable_gen_defaults = _apply_generation_config_domain_defaults(
                    gen_cfg_explicit,
                    cap_sampling,
                    cap_beam,
                    is_one_model_spec=is_one_model_spec,
                    penalties_supported=penalties_supported,
                    min_p_unsupported=min_p_unsupported,
                )
        self._unservable_generation_defaults = tuple(unservable_gen_defaults)
        if self._unservable_generation_defaults:
            summary = ", ".join(
                f"{item.field_name}={item.configured_value!r} "
                f"(override with {item.neutral_value!r}"
                f"{'; n>1 only' if item.only_for_multi_sequence else ''})"
                for item in self._unservable_generation_defaults
            )
            logger.warning(
                "generation_config.json defines sampling default(s) that this deploy cannot "
                "serve when omitted: %s. Requests omitting those fields will be rejected "
                "before admission unless explicitly overridden.",
                summary,
            )

        # CAP-05 StopCapabilities
        bad_seq_supported = penalties_supported
        max_bad_seq_len = (
            min(_MAX_STOP_SEQUENCE_LEN, _MAX_ONE_MODEL_BAD_WORD_LEN)
            if is_one_model_spec and bad_seq_supported
            else (_MAX_STOP_SEQUENCE_LEN if bad_seq_supported else 0)
        )
        cap_stop = pb.capabilities_pb2.StopCapabilities(
            min_tokens=(
                _make_int_domain(PK.Uint32ParamDomain, PK.PARAM_DOMAIN_KIND_UNSUPPORTED)
                if is_one_model_spec
                else _make_int_domain(
                    PK.Uint32ParamDomain, PK.PARAM_DOMAIN_KIND_ANY, default_value=1
                )
            ),
            max_sequences=_MAX_STOP_SEQUENCES,
            max_sequence_len=_MAX_STOP_SEQUENCE_LEN,
            bad_sequences=bad_seq_supported,
            max_bad_sequences=_MAX_STOP_SEQUENCES if bad_seq_supported else 0,
            max_bad_sequence_len=max_bad_seq_len,
        )

        # CAP-06 LogprobsCapabilities
        logprobs_supported = not is_one_model_spec
        cap_logprobs = pb.capabilities_pb2.LogprobsCapabilities(
            rank=logprobs_supported,
            prompt=pb.capabilities_pb2.PromptLogprobsCapability(
                supported=logprobs_supported,
                max_top_k=_MAX_TOP_LOGPROBS if logprobs_supported else 0,
                cached_prefix=(
                    pb.capabilities_pb2.PROMPT_LOGPROBS_CACHED_PREFIX_BYPASS_REUSE
                    if logprobs_supported
                    else pb.capabilities_pb2.PROMPT_LOGPROBS_CACHED_PREFIX_UNSPECIFIED
                ),
            ),
            modes=(
                [
                    pb.request_pb2.LOGPROBS_MODE_RAW,
                    pb.request_pb2.LOGPROBS_MODE_PROCESSED,
                ]
                if logprobs_supported
                else []
            ),
        )
        if logprobs_supported:
            # TorchSampler beam search only supports returning the sampled token logprob (top_k=0).
            cap_logprobs.max_top_k = 0 if beam_enabled else _MAX_TOP_LOGPROBS

        # CAP-07 OutputTensorCapabilities
        # PyTorch TorchLlmArgs has no engine-level gather_context_logits toggle (requested per-request),
        # so default True when absent; both context and generation logits are unsupported under one-model spec.
        gather_context_logits = (
            bool(getattr(args, "gather_context_logits", True)) and not is_one_model_spec
        )
        gather_gen_logits = (
            bool(getattr(args, "gather_generation_logits", False)) and not is_one_model_spec
        )
        enable_routed_experts = bool(getattr(args, "enable_return_routed_experts", False))
        cap_outputs = pb.capabilities_pb2.OutputTensorCapabilities(
            context_logits=gather_context_logits,
            generation_logits=gather_gen_logits,
            # RequestOutput / GenerationResult does not expose encoder_output yet.
            encoder_output=False,
            routed_experts=enable_routed_experts,
            routed_experts_streaming=False,
            additional_names=list(self._additional_outputs),
        )

        # CAP-08 MetricsCapabilities
        iter_stats_enabled = bool(getattr(args, "enable_iter_perf_stats", True))
        iter_stats_max = _nonneg_int(getattr(args, "iter_stats_max_iterations", 1000), 1000)
        return_perf_metrics = bool(getattr(args, "return_perf_metrics", False))
        cap_metrics = pb.capabilities_pb2.MetricsCapabilities(
            perf=True,
            time_breakdown=return_perf_metrics,
            decoding_stats=True,
            forced_perf=return_perf_metrics,
            iteration_stats=iter_stats_enabled,
            iteration_stats_max=iter_stats_max if iter_stats_enabled else 0,
            request_stats=bool(getattr(args, "enable_iter_req_stats", False)),
        )

        # CAP-09 ProcessorCapabilities (SpecSampler rejects per-request logits processors)
        reg_names: list[str] = []
        if not is_one_model_spec:
            reg_names = list(self._registered_logits_processors)
            if not reg_names:
                blp_names = getattr(llm, "registered_logits_processors", None)
                if blp_names:
                    reg_names = [str(n) for n in blp_names]
                elif getattr(args, "batched_logits_processor", None) is not None:
                    reg_names = ["default_batched", "default"]
        cap_proc = pb.capabilities_pb2.ProcessorCapabilities(
            registered_names=reg_names,
        )

        # CAP-10 GuidedDecodingCapabilities
        guided_backend = str(getattr(args, "guided_decoding_backend", "") or "").strip()
        guided_kinds = list(_GUIDED_KINDS_BY_BACKEND.get(guided_backend.lower(), ()))
        cap_guided = pb.capabilities_pb2.GuidedDecodingCapabilities(
            kinds=guided_kinds,
            backend=guided_backend,
        )

        # CAP-11 LoraCapabilities
        lora_cfg = getattr(args, "lora_config", None)
        lora_supported = lora_cfg is not None
        if lora_supported:
            raw_lora_max = getattr(lora_cfg, "max_loras", None)
            if raw_lora_max is not None:
                lora_max = _positive_int(raw_lora_max, 0)
            elif _cuda_graphs_enabled(args):
                lora_max = _DEFAULT_CUDA_GRAPH_MAX_LORAS
            else:
                lora_max = 0
        else:
            lora_max = 0
        lora_formats: list[int] = []
        if lora_supported:
            ckpt_src = str(getattr(lora_cfg, "lora_ckpt_source", "hf") or "hf").lower()
            if ckpt_src == "nemo":
                lora_formats = [pb.common_pb2.LORA_FORMAT_NEMO, pb.common_pb2.LORA_FORMAT_HF]
            else:
                lora_formats = [pb.common_pb2.LORA_FORMAT_HF, pb.common_pb2.LORA_FORMAT_NEMO]
        cap_lora = pb.capabilities_pb2.LoraCapabilities(
            supported=lora_supported,
            max_loras=lora_max,
            path_loading=lora_supported,
            preload=lora_supported,
            formats=lora_formats,
            loaded=list(self._loaded_loras),
        )

        # CAP-12 MultimodalCapabilities (includes v1.1 image_routing_version; mm.io and
        # mm.processor keys live exclusively in CAP-20 Capabilities.ext.namespaces).
        input_processor = getattr(llm, "input_processor", None)
        pref_media_io_getter = getattr(input_processor, "get_preferred_media_io_kwargs", None)
        if callable(pref_media_io_getter):
            preferred_media_io = pref_media_io_getter()
            if preferred_media_io:
                _validate_media_io_kwargs(preferred_media_io)
        modalities = _resolve_modalities(llm)
        mm_supported = bool(modalities)
        mm_modes = (
            [
                pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            ]
            if mm_supported
            else []
        )
        # Host advertises MEDIA_SOURCE_KIND_BLOB when BlobService is enabled.
        mm_sources = (
            [
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_URL,
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA,
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB,
            ]
            if mm_supported
            else []
        )
        default_mm_io_keys: list[ProtoMessage] = []
        if mm_supported:
            for mod_enum, key_name, val_kind in _DEFAULT_MM_IO_KEYS:
                if mod_enum in modalities:
                    default_mm_io_keys.append(
                        pb.capabilities_pb2.ExtensionKeySpec(key=key_name, kind=val_kind)
                    )

        model_input_specs = list(getattr(llm, "mm_model_input_specs", None) or ())
        cap_mm = pb.capabilities_pb2.MultimodalCapabilities(
            modes=mm_modes,
            modalities=modalities,
            media_sources=mm_sources,
            model_input_names=model_input_specs,
            item_metadata=bool(getattr(llm, "mm_require_item_metadata", False)),
            precomputed_embeddings=mm_supported,
            max_items=64 if mm_supported else 0,
            image_routing_version=_image_routing_version(llm, modalities),
        )

        # CAP-13 SchedulingCapabilities
        sched_cfg = getattr(args, "scheduler_config", None)
        waiting_policy = str(getattr(sched_cfg, "waiting_queue_policy", "") or "").lower()
        priority_effective = "priority" in waiting_policy
        adp_enabled = bool(getattr(args, "enable_attention_dp", False))
        reorder_cfg = getattr(args, "reorder_policy_config", None)
        agent_hierarchy_supported = bool(
            getattr(getattr(reorder_cfg, "policy_args", None), "agent_types", None)
        )
        adp_cfg = getattr(args, "attention_dp_config", None)
        subagent_affinity_supported = bool(
            adp_enabled and getattr(adp_cfg, "kv_cache_routing_conversation_affinity", False)
        )
        cap_sched = pb.capabilities_pb2.SchedulingCapabilities(
            priority=pb.capabilities_pb2.PriorityCapability(
                supported=True,
                effective=priority_effective,
            ),
            dp_targeting=adp_enabled,
            agent_hierarchy=agent_hierarchy_supported,
            subagent_affinity=subagent_affinity_supported,
            conversation_id=True,
            queue_age=False,
        )

        # CAP-14 KvCapabilities (includes v1.1 kv.events.sources)
        kv_cfg = getattr(args, "kv_cache_config", None)
        executor = getattr(llm, "_executor", None)
        kv_cap_dict: dict[str, object] = {}
        cap_getter = getattr(executor, "get_kv_cache_capacity", None)
        if callable(cap_getter):
            try:
                res = cap_getter()
                if isinstance(res, dict):
                    kv_cap_dict = res
            except Exception as exc:
                logger.debug("get_kv_cache_capacity probe failed: %s", exc)
                kv_cap_dict = {}

        tokens_per_block = _positive_int(
            kv_cap_dict.get("tokensPerBlock"),
            _positive_int(getattr(kv_cfg, "tokens_per_block", None), 32),
        )
        total_blocks = _nonneg_int(kv_cap_dict.get("maxNumBlocks"), 0)
        host_blocks = _nonneg_int(kv_cap_dict.get("hostMaxNumBlocks"), 0)
        block_reuse = bool(getattr(kv_cfg, "enable_block_reuse", True))
        raw_use_v2 = getattr(kv_cfg, "use_kv_cache_manager_v2", True)
        kv_events_cfg = getattr(kv_cfg, "kv_events_config", None)
        kv_events_flag = bool(
            kv_events_cfg is not None and getattr(kv_events_cfg, "enable_kv_cache_events", False)
        )
        kv_events_publisher = (
            getattr(kv_events_cfg, "publisher", "zmq") if kv_events_cfg is not None else None
        )
        has_live_kv_cap = bool(kv_cap_dict)
        if has_live_kv_cap:
            streaming_active = kv_cap_dict.get("kvEventsEnabled") is True
            if raw_use_v2 == "auto":
                # In multi-process mode, parent llm.args can retain "auto" while the worker
                # resolved it to V1/V2. If streaming events were enabled in config, V2 sets
                # kvEventsEnabled=True whereas V1 ignores kv_events_config; otherwise treat
                # unresolved "auto" conservatively as V1 unless live kvEventsEnabled proved V2.
                use_v2 = streaming_active
            else:
                use_v2 = raw_use_v2 is not False
        else:
            use_v2 = raw_use_v2 is True
            # KVCacheManagerV2 constructs StreamingKVCacheEventManager whenever
            # enable_kv_cache_events=True (even if publisher=="null"), suppressing buffered events.
            streaming_active = bool(use_v2 and kv_events_flag)
        event_buf_max = _nonneg_int(getattr(kv_cfg, "event_buffer_max_size", 0), 0)
        buffered_active = event_buf_max > 0 and not streaming_active
        if buffered_active:
            ev_mode = pb.capabilities_pb2.KV_EVENTS_MODE_BOTH
        else:
            ev_mode = pb.capabilities_pb2.KV_EVENTS_MODE_NONE

        event_sources = list(self._kv_event_sources)
        if not event_sources and streaming_active and kv_events_publisher != "null":
            disc_getter = getattr(executor, "get_openengine_discovery", None)
            if callable(disc_getter):
                try:
                    disc = disc_getter()
                    if isinstance(disc, dict):
                        for src in disc.get("sources") or ():
                            if not isinstance(src, Mapping):
                                continue
                            s_msg = pb.capabilities_pb2.KvEventSourceInfo(
                                transport=str(src.get("transport", "zmq")),
                                encoding=str(src.get("encoding", "msgpack")),
                                schema_version=_nonneg_int(src.get("schema_version", 1), 1),
                                endpoint=_resolve_discovery_endpoint(src),
                                topic=str(src.get("topic", "")),
                            )
                            dp_rank_val = _int_or_none(src.get("data_parallel_rank"))
                            if dp_rank_val is None:
                                dp_rank_val = _int_or_none(src.get("dp_rank"))
                            if dp_rank_val is not None:
                                s_msg.dp_rank = dp_rank_val
                            event_sources.append(s_msg)
                except Exception as exc:
                    logger.debug("get_openengine_discovery probe failed: %s", exc)

        if not block_reuse:
            hash_algo = "none"
        elif streaming_active:
            hash_algo = _KV_CACHE_HASH_ALGO_V2_64
        elif not use_v2:
            hash_algo = _KV_CACHE_HASH_ALGO_V1
        else:
            hash_algo = _resolve_kv_cache_hash_algo(
                getattr(kv_cfg, "kv_cache_event_hash_algo", _KV_CACHE_HASH_ALGO_AUTO)
            )

        cap_kv = pb.capabilities_pb2.KvCapabilities(
            tokens_per_block=tokens_per_block,
            total_blocks=total_blocks,
            host_blocks=host_blocks,
            block_reuse=block_reuse,
            hash_algo=hash_algo,
            events=pb.capabilities_pb2.KvEventsCapability(
                mode=ev_mode,
                buffer_max=event_buf_max if buffered_active else 0,
                sources=event_sources,
            ),
            cache_salt=True,
            retention=True,
            hints=pb.capabilities_pb2.KvHintsCapability(
                versions=["0.1"],
                max_bytes=_MAX_KV_HINTS_BYTES,
            ),
        )

        # CAP-15 DisaggCapabilities (integrity=NONE; supports_release reflects executor hooks)
        transfer_backend = _kv_transfer_backend(args)
        disagg_enabled = bool(transfer_backend)
        instance_id = self._instance_id or str(
            getattr(llm, "llm_id", "") or f"trtllm-{os.getpid()}"
        )
        transceiver_cfg = getattr(args, "cache_transceiver_config", None)
        kv_timeout_ms = _resolve_kv_transfer_timeout_ms(transceiver_cfg)
        supports_release = bool(
            callable(getattr(llm, "release_handoffs", None))
            or callable(getattr(executor, "release_handoffs", None))
        )
        if disagg_enabled:
            role_name = ""
            if self._server_role is not None:
                role_name = (
                    str(getattr(self._server_role, "name", self._server_role)).strip().upper()
                )
            if role_name == "CONTEXT":
                phases = [pb.common_pb2.PHASE_CONTEXT_ONLY]
            elif role_name == "GENERATION":
                phases = [pb.common_pb2.PHASE_GENERATION_ONLY]
            else:
                phases = [
                    pb.common_pb2.PHASE_AGGREGATED,
                    pb.common_pb2.PHASE_CONTEXT_ONLY,
                    pb.common_pb2.PHASE_GENERATION_ONLY,
                ]
            schedule_styles = [
                pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
            ]
        else:
            phases = [pb.common_pb2.PHASE_AGGREGATED]
            schedule_styles = []

        rendezvous_list: list[ProtoMessage] = []
        if disagg_enabled:
            try:
                getter = getattr(executor, "get_disaggregated_params", None)
                dparams = getter() if callable(getter) else {}
                rendezvous_list = _build_rendezvous_tickets(dparams, instance_id, transfer_backend)
            except Exception as exc:
                logger.debug("get_disaggregated_params startup probe failed: %s", exc)

        cap_disagg = pb.capabilities_pb2.DisaggCapabilities(
            instance_id=instance_id,
            phases=phases,
            schedule_styles=schedule_styles,
            transfer_backend=transfer_backend,
            rendezvous=rendezvous_list,
            handoff_ttl_ms=kv_timeout_ms if disagg_enabled else 0,
            kv_transfer_timeout_ms=kv_timeout_ms if disagg_enabled else 0,
            gen_max_wait_ms=_UINT32_MAX if disagg_enabled else 0,
            supports_release=supports_release,
            max_beam_width=max_beam_width if disagg_enabled else 1,
            max_num_sequences=1,  # v1 mandate: disagg n>1 always rejected with UNSUPPORTED_IN_DISAGG
            first_gen_logits=bool(disagg_enabled and gather_gen_logits),
            remote_tail=bool(disagg_enabled and getattr(llm, "supports_remote_tail", False)),
            multimodal_pd=bool(disagg_enabled and mm_supported),
            encoder_disagg=False,
            queue_age=disagg_enabled,
            pipelined_transfer=bool(
                disagg_enabled and getattr(transceiver_cfg, "enable_pipelined_transfer", False)
            ),
            gen_first_first_token_logprobs=bool(
                disagg_enabled and getattr(llm, "gen_first_first_token_logprobs", False)
            ),
            routed_experts=bool(disagg_enabled and enable_routed_experts),
            max_handoff_bytes=_MAX_HANDOFF_BYTES if disagg_enabled else 0,
            digest_versions=[],  # trtllm-engine does not compute/verify handoff digests
            uses_engine_state=False,
            ctx_forces_single_token=True,
            integrity=pb.capabilities_pb2.IntegrityCapability(
                scheme=pb.capabilities_pb2.INTEGRITY_SCHEME_NONE,
                key_ids=[],
            ),
            benchmark_gen_only=os.environ.get("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY") == "1",
        )

        # CAP-16 ParallelCapabilities
        tp = _positive_int(getattr(args, "tensor_parallel_size", None), 1)
        pp = _positive_int(getattr(args, "pipeline_parallel_size", None), 1)
        cp = _positive_int(getattr(args, "context_parallel_size", None), 1)
        ep = _positive_int(getattr(args, "moe_expert_parallel_size", None), 1)
        adp_size = tp if adp_enabled else 1
        cap_parallel = pb.capabilities_pb2.ParallelCapabilities(
            tp=tp,
            pp=pp,
            cp=cp,
            ep=ep,
            attention_dp_size=adp_size,
            attention_dp_enabled=adp_enabled,
        )

        # CAP-17 TensorCapabilities
        deliveries = [pb.common_pb2.TENSOR_DELIVERY_INLINE]
        if self._enable_shm:
            deliveries.append(pb.common_pb2.TENSOR_DELIVERY_SHM)
        if self._enable_cuda_ipc:
            deliveries.append(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC)
        deliveries.append(pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH)

        session_quota = (
            getattr(self._blob_store, "session_quota_bytes", None)
            if self._blob_store is not None
            else DEFAULT_SESSION_LIMITS["session_blob_quota_bytes"]
        )
        host_quota = (
            getattr(self._blob_store, "host_quota_bytes", None)
            if self._blob_store is not None
            else _DEFAULT_HOST_BLOB_QUOTA_BYTES
        )
        blob_ttl_ms = (
            getattr(self._blob_store, "blob_ttl_ms", 300_000)
            if self._blob_store is not None
            else 300_000
        )
        effective_session_quota = resolve_effective_session_blob_quota(session_quota, host_quota)
        cap_tensor = pb.capabilities_pb2.TensorCapabilities(
            deliveries=deliveries,
            max_inline_bytes=DEFAULT_SESSION_LIMITS["max_inline_tensor_bytes"],
            blob_ttl_ms=int(blob_ttl_ms),
            session_blob_quota_bytes=effective_session_quota,
            host_blob_quota_bytes=int(
                host_quota if host_quota is not None else _DEFAULT_HOST_BLOB_QUOTA_BYTES
            ),
        )

        # CAP-18 TraceCapabilities
        cap_trace = pb.capabilities_pb2.TraceCapabilities(
            engine_spans=_is_engine_tracing_active(args, tracing_enabled=self._tracing_enabled),
        )

        # CAP-19 AdminCapabilities (explicit opt-in only; default ALL False).
        def _has_callable(*method_names: str) -> bool:
            return all(
                callable(getattr(llm, m, None)) or callable(getattr(executor, m, None))
                for m in method_names
            )

        exec_has_collective_rpc = callable(
            getattr(executor, "collective_rpc_async", None)
        ) or callable(getattr(executor, "collective_rpc", None))
        has_collective_rpc = (
            callable(getattr(llm, "collective_rpc", None))
            or exec_has_collective_rpc
            or (
                callable(getattr(llm, "_collective_rpc", None))
                and (executor is None or exec_has_collective_rpc)
            )
        )
        has_ray_worker_ext = bool(getattr(args, "ray_worker_extension_cls", None))
        sleep_config_ok = _sleep_config_enabled(args)
        has_release_resume = _has_callable("release", "resume") and sleep_config_ok
        has_legacy_sleep_wakeup = (
            (
                callable(getattr(llm, "sleep", None))
                or callable(getattr(executor, "sleep_async", None))
                or callable(getattr(executor, "sleep", None))
            )
            and (
                callable(getattr(llm, "wakeup", None))
                or callable(getattr(executor, "wakeup_async", None))
                or callable(getattr(executor, "wakeup", None))
            )
            and sleep_config_ok
        )

        def _has_admin(cap_key: str, *method_names: str) -> bool:
            if not self._admin_capabilities.get(cap_key, False):
                return False
            return _has_callable(*method_names)

        cap_admin = pb.capabilities_pb2.AdminCapabilities(
            profile=_has_admin("profile", "start_profile", "stop_profile"),
            sleep_wakeup=bool(
                self._admin_capabilities.get("sleep_wakeup", False)
                and (has_release_resume or has_legacy_sleep_wakeup)
            ),
            update_weights=bool(
                self._admin_capabilities.get("update_weights", False)
                and (_has_callable("update_weights") or (has_collective_rpc and has_ray_worker_ext))
            ),
            reset_prefix_cache=bool(
                self._admin_capabilities.get("reset_prefix_cache", False)
                and (
                    _has_callable("reset_prefix_cache")
                    or (has_collective_rpc and has_ray_worker_ext)
                )
            ),
            truncate_kv=bool(
                self._admin_capabilities.get("truncate_kv", False)
                and (
                    _has_callable("truncate_kv_cache")
                    or getattr(executor, "resource_governor_queue", None) is not None
                )
            ),
            memory_status=bool(
                _has_admin("memory_status", "get_memory_status") and sleep_config_ok
            ),
            memory_report=_has_admin("memory_report", "get_memory_report"),
        )

        # CAP-20 ExtensionCapabilities (sole run-time gate for mm.io / mm.processor / diag)
        ext_namespaces: list[ProtoMessage] = []
        ns_by_name: dict[str, ProtoMessage] = {}
        ns_key_kinds: dict[str, dict[str, int]] = {}
        operator_mm_io_keys: list[str] = []
        for ns_spec in self._extension_namespaces:
            ns_name = str(ns_spec.ext_namespace)
            existing_ns = ns_by_name.get(ns_name)
            if existing_ns is None:
                ns_copy = pb.capabilities_pb2.ExtensionNamespaceSpec(ext_namespace=ns_name)
                ns_by_name[ns_name] = ns_copy
                ns_key_kinds[ns_name] = {}
                ext_namespaces.append(ns_copy)
                existing_ns = ns_copy
            key_map = ns_key_kinds[ns_name]
            for key_spec in ns_spec.keys:
                if ns_name == "mm.io":
                    operator_mm_io_keys.append(str(key_spec.key))
                prev_kind = key_map.get(key_spec.key)
                if prev_kind is not None:
                    if prev_kind != int(key_spec.kind):
                        raise ValueError(
                            f"CAP-20 conflict for {ns_name}.{key_spec.key}: "
                            f"{key_spec.kind} vs {prev_kind}"
                        )
                    continue
                existing_ns.keys.add().CopyFrom(key_spec)
                key_map[key_spec.key] = int(key_spec.kind)
        if operator_mm_io_keys:
            _validate_mm_io_flat_keys(operator_mm_io_keys)

        if default_mm_io_keys:
            mm_io_ns = ns_by_name.get("mm.io")
            if mm_io_ns is None:
                mm_io_ns = pb.capabilities_pb2.ExtensionNamespaceSpec(ext_namespace="mm.io")
                ns_by_name["mm.io"] = mm_io_ns
                ns_key_kinds["mm.io"] = {}
                ext_namespaces.append(mm_io_ns)
            mm_io_map = ns_key_kinds["mm.io"]
            for key_spec in default_mm_io_keys:
                if key_spec.key not in mm_io_map:
                    mm_io_ns.keys.add().CopyFrom(key_spec)
                    mm_io_map[key_spec.key] = int(key_spec.kind)

        if "diag" not in ns_by_name:
            ext_namespaces.append(pb.capabilities_pb2.ExtensionNamespaceSpec(ext_namespace="diag"))

        cap_ext = pb.capabilities_pb2.ExtensionCapabilities(
            namespaces=ext_namespaces,
            max_bytes=_MAX_EXTENSION_BYTES,
        )

        # CAP-21 SpeculativeCapabilities
        cap_spec = pb.capabilities_pb2.SpeculativeCapabilities(
            mode=spec_mode,
            max_draft_len=max_draft_len,
        )

        caps = pb.capabilities_pb2.Capabilities(
            model=cap_model,
            tokenizer=tok_fp,
            sampling=cap_sampling,
            beam=cap_beam,
            stop=cap_stop,
            logprobs=cap_logprobs,
            outputs=cap_outputs,
            metrics=cap_metrics,
            proc=cap_proc,
            guided=cap_guided,
            lora=cap_lora,
            mm=cap_mm,
            sched=cap_sched,
            kv=cap_kv,
            disagg=cap_disagg,
            parallel=cap_parallel,
            tensor=cap_tensor,
            trace=cap_trace,
            admin=cap_admin,
            ext=cap_ext,
            spec=cap_spec,
        )
        _attach_unservable_generation_defaults(caps, self._unservable_generation_defaults)
        return caps


def build_capabilities(
    llm: object,
    *,
    model_name: str = "",
    served_names: Sequence[str] = (),
    instance_id: str = "",
    engine_name: str = "trtllm-pytorch",
    engine_build: str = "",
    loaded_loras: Sequence[ProtoMessage] = (),
    registered_logits_processors: Sequence[str] = (),
    additional_outputs: Sequence[ProtoMessage] = (),
    extension_namespaces: Sequence[ProtoMessage] = (),
    kv_event_sources: Sequence[ProtoMessage] = (),
    blob_store: object | None = None,
    enable_shm: bool = True,
    enable_cuda_ipc: bool = False,
    admin_capabilities: Mapping[str, bool] | None = None,
    server_role: object | None = None,
    tracing_enabled: bool | None = None,
) -> ProtoMessage:
    """Convenience wrapper around :class:`CapabilitiesBuilder`."""
    return CapabilitiesBuilder(
        llm,
        model_name=model_name,
        served_names=served_names,
        instance_id=instance_id,
        engine_name=engine_name,
        engine_build=engine_build,
        loaded_loras=loaded_loras,
        registered_logits_processors=registered_logits_processors,
        additional_outputs=additional_outputs,
        extension_namespaces=extension_namespaces,
        kv_event_sources=kv_event_sources,
        blob_store=blob_store,
        enable_shm=enable_shm,
        enable_cuda_ipc=enable_cuda_ipc,
        admin_capabilities=admin_capabilities,
        server_role=server_role,
        tracing_enabled=tracing_enabled,
    ).build()


def filter_capabilities_for_minor(capabilities: ProtoMessage, effective_minor: int) -> ProtoMessage:
    """Return a copy of ``capabilities`` stripped of fields introduced after ``effective_minor``."""
    out = pb.capabilities_pb2.Capabilities()
    out.CopyFrom(capabilities)
    if effective_minor < 1:
        # Strip v1.1-only fields (mm.image_routing_version, kv.events.sources) for v1.0 clients.
        if out.HasField("mm"):
            out.mm.image_routing_version = 0
        if out.HasField("kv") and out.kv.HasField("events"):
            del out.kv.events.sources[:]
    inherited_defaults = get_unservable_generation_defaults(capabilities)
    _attach_unservable_generation_defaults(out, inherited_defaults, is_clone=True)
    return out


def build_session_limits(
    *,
    overrides: Mapping[str, int] | None = None,
    capabilities: ProtoMessage | None = None,
    client_max_inline_bytes: int = 0,
) -> ProtoMessage:
    """Construct the 15-field ``session_pb2.SessionLimits`` message."""
    vals = dict(DEFAULT_SESSION_LIMITS)
    if capabilities is not None and capabilities.HasField("tensor"):
        if capabilities.tensor.max_inline_bytes > 0:
            vals["max_inline_tensor_bytes"] = int(capabilities.tensor.max_inline_bytes)
        vals["session_blob_quota_bytes"] = int(capabilities.tensor.session_blob_quota_bytes)
    if overrides:
        for k, v in overrides.items():
            if k == "session_blob_quota_bytes":
                continue
            if k in vals:
                vals[k] = int(v)
    if client_max_inline_bytes > 0:
        vals["max_inline_tensor_bytes"] = min(
            vals["max_inline_tensor_bytes"], int(client_max_inline_bytes)
        )
    stall_timeout_ms = vals["session_stall_timeout_ms"]
    progress_interval_ms = vals["progress_interval_ms"]
    if stall_timeout_ms > 0 and progress_interval_ms >= stall_timeout_ms:
        # Per session.proto, non-zero progress_interval_ms must be strictly less than
        # session_stall_timeout_ms; for stall_timeout_ms == 1 no positive integer satisfies
        # this, so leave progress_interval_ms unset (0 = frontend default).
        vals["progress_interval_ms"] = max(1, stall_timeout_ms // 4) if stall_timeout_ms > 1 else 0
    return pb.session_pb2.SessionLimits(**vals)


# ============================================================================
# Pre-admission ParamDomain & Request validator
# ============================================================================


def _err(
    code: int,
    message: str,
    *,
    field: str | None = None,
    retry_scope: int = pb.common_pb2.RETRY_SCOPE_NONE,
    engine_fatal: bool = False,
) -> ProtoMessage:
    info = pb.common_pb2.ErrorInfo(
        code=code,
        retry_scope=retry_scope,
        message=message,
        engine_fatal=engine_fatal,
    )
    if field is not None:
        info.field = field
    return info


def _check_float_domain(value: float, domain: ProtoMessage, field: str) -> ProtoMessage | None:
    if not math.isfinite(value):
        return _err(
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            f"{field} must be finite, got {value!r}",
            field=field,
        )
    kind = int(domain.kind)
    PK = pb.capabilities_pb2
    if kind == PK.PARAM_DOMAIN_KIND_UNSUPPORTED:
        return _err(
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            f"{field} is not supported by this engine",
            field=field,
        )
    if kind == PK.PARAM_DOMAIN_KIND_ANY:
        return None
    if kind == PK.PARAM_DOMAIN_KIND_RANGE:
        if domain.HasField("min_value"):
            lo = float(domain.min_value)
            if (value <= lo) if domain.min_exclusive else (value < lo):
                op = ">" if domain.min_exclusive else ">="
                return _err(
                    pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    f"{field}={value} violates declared domain ({op} {lo})",
                    field=field,
                )
        if domain.HasField("max_value"):
            hi = float(domain.max_value)
            if (value >= hi) if domain.max_exclusive else (value > hi):
                op = "<" if domain.max_exclusive else "<="
                return _err(
                    pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    f"{field}={value} violates declared domain ({op} {hi})",
                    field=field,
                )
        return None
    if kind in (PK.PARAM_DOMAIN_KIND_VALUES, PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY):
        allowed = list(domain.values)
        if not allowed and domain.HasField("default_value"):
            allowed = [float(domain.default_value)]
        if not any(math.isclose(value, float(a), rel_tol=1e-6, abs_tol=1e-9) for a in allowed):
            return _err(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                f"{field}={value} is not in allowed values {allowed}",
                field=field,
            )
        return None
    return _err(
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        f"{field} has unknown ParamDomain kind {kind}",
        field=field,
    )


def _check_int_domain(value: int, domain: ProtoMessage, field: str) -> ProtoMessage | None:
    kind = int(domain.kind)
    PK = pb.capabilities_pb2
    if kind == PK.PARAM_DOMAIN_KIND_UNSUPPORTED:
        return _err(
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            f"{field} is not supported by this engine",
            field=field,
        )
    if kind == PK.PARAM_DOMAIN_KIND_ANY:
        return None
    if kind == PK.PARAM_DOMAIN_KIND_RANGE:
        if domain.HasField("min_value") and value < int(domain.min_value):
            return _err(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                f"{field}={value} < min {domain.min_value}",
                field=field,
            )
        if domain.HasField("max_value") and value > int(domain.max_value):
            return _err(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                f"{field}={value} > max {domain.max_value}",
                field=field,
            )
        return None
    if kind in (PK.PARAM_DOMAIN_KIND_VALUES, PK.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY):
        allowed = [int(v) for v in domain.values]
        if not allowed and domain.HasField("default_value"):
            allowed = [int(domain.default_value)]
        if value not in allowed:
            return _err(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                f"{field}={value} is not in allowed values {allowed}",
                field=field,
            )
        return None
    return _err(
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        f"{field} has unknown ParamDomain kind {kind}",
        field=field,
    )


def _has_unknown_fields(msg: ProtoMessage) -> bool:
    """Recursively check whether any protobuf message contains unknown fields."""
    try:
        from google.protobuf import unknown_fields as pb_unknown_fields

        if len(pb_unknown_fields.UnknownFieldSet(msg)) > 0:
            return True
    except (ImportError, AttributeError, TypeError, NotImplementedError):
        if hasattr(msg, "UnknownFields"):
            try:
                if len(msg.UnknownFields()) > 0:
                    return True
            except NotImplementedError:
                pass
    for desc, val in msg.ListFields():
        if desc.type == desc.TYPE_MESSAGE:
            if desc.label == desc.LABEL_REPEATED:
                if hasattr(val, "values"):
                    for sub in val.values():
                        if hasattr(sub, "ListFields") and _has_unknown_fields(sub):
                            return True
                else:
                    for sub in val:
                        if hasattr(sub, "ListFields") and _has_unknown_fields(sub):
                            return True
            else:
                if _has_unknown_fields(val):
                    return True
    return False


def _validate_typed_extension(
    ext: ProtoMessage,
    expected_namespace: str,
    cap_ext: ProtoMessage,
    field_prefix: str,
) -> tuple[ProtoMessage | None, int]:
    """Validate a TypedExtension against CAP-20. Returns ``(ErrorInfo | None, byte_size)``."""
    if ext.ext_namespace != expected_namespace:
        return (
            _err(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                f"{field_prefix}.ext_namespace must be {expected_namespace!r}, got {ext.ext_namespace!r}",
                field=f"{field_prefix}.ext_namespace",
            ),
            0,
        )
    ns_keys: dict[str, int] | None = None
    for ns in cap_ext.namespaces:
        if ns.ext_namespace == expected_namespace:
            ns_keys = {k.key: int(k.kind) for k in ns.keys}
            break
    if ns_keys is None:
        return (
            _err(
                pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                f"extension namespace {expected_namespace!r} is not declared in CAP-20",
                field=expected_namespace,
            ),
            0,
        )
    seen: set[str] = set()
    for entry in ext.entries:
        full_key = f"{expected_namespace}.{entry.key}"
        if entry.key in seen:
            return (
                _err(
                    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    f"duplicate extension key {full_key!r}",
                    field=full_key,
                ),
                0,
            )
        seen.add(entry.key)
        expected_kind = ns_keys.get(entry.key)
        if expected_kind is None:
            return (
                _err(
                    pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    f"unregistered extension key {full_key!r}",
                    field=full_key,
                ),
                0,
            )
        actual_oneof = entry.value.WhichOneof("value")
        actual_kind = _TYPED_VALUE_ONEOF_TO_KIND.get(actual_oneof or "", 0)
        if actual_kind != expected_kind:
            return (
                _err(
                    pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    f"extension key {full_key!r} value kind mismatch: got {actual_kind}, expected {expected_kind}",
                    field=full_key,
                ),
                0,
            )
        if actual_oneof == "json":
            try:
                json.loads(entry.value.json)
            except ValueError as exc:
                return (
                    _err(
                        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        f"extension key {full_key!r} invalid JSON: {exc}",
                        field=full_key,
                    ),
                    0,
                )
    return None, ext.ByteSize()


def _lookup_blob_meta(
    blob_store: object,
    blob_id: int,
    *,
    session_id: int,
) -> tuple[int, bytes] | None:
    """Return ``(size_bytes, digest_bytes)`` via metadata-only lookup when available.

    Prefers ``blob_store.get_blob_meta(...)`` to avoid copying payload bytes under
    ``BlobStore._lock`` during pre-admission validation, falling back to ``get_bytes`` only
    for minimal duck-typed fake stores.
    """
    get_meta = getattr(blob_store, "get_blob_meta", None)
    if callable(get_meta):
        size_raw, digest_raw = get_meta(blob_id, session_id=session_id)
        if isinstance(digest_raw, (bytes, bytearray)):
            digest_bytes = bytes(digest_raw)
        elif isinstance(digest_raw, str) and digest_raw:
            try:
                digest_bytes = bytes.fromhex(digest_raw)
            except ValueError:
                digest_bytes = digest_raw.encode("utf-8")
        else:
            digest_bytes = b""
        return int(size_raw), digest_bytes
    get_bytes = getattr(blob_store, "get_bytes", None)
    if callable(get_bytes):
        raw = get_bytes(blob_id, session_id=session_id)
        if isinstance(raw, (bytes, bytearray)):
            raw_bytes = bytes(raw)
            return len(raw_bytes), hashlib.sha256(raw_bytes).digest()
        return 0, b""
    return None


def _validate_blob_ref(
    blob_msg: ProtoMessage,
    *,
    field: str,
    blob_store: object | None,
    session_id: int,
    expected_bytes: int | None = None,
    label_prefix: str | None = None,
    shape: Sequence[int] | None = None,
    itemsize: int | None = None,
) -> ProtoMessage | None:
    """Validate a ``BlobLocation`` reference's availability, size, and optional digest."""
    EC = pb.common_pb2
    if blob_store is None:
        return None
    prefix = label_prefix or field
    try:
        meta = _lookup_blob_meta(blob_store, int(blob_msg.blob_id), session_id=session_id)
    except Exception as exc:
        return _err(
            EC.ERROR_CODE_BLOB_UNAVAILABLE,
            f"{prefix} unavailable: {exc}",
            field=field,
        )
    if meta is None:
        return None
    stored_size, stored_digest = meta
    if expected_bytes is not None and stored_size != expected_bytes:
        detail = (
            f" for shape {list(shape)} and itemsize {itemsize}"
            if shape is not None and itemsize is not None
            else ""
        )
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{field} stored blob size {stored_size} != expected {expected_bytes}{detail}",
            field=field,
        )
    declared_size = int(blob_msg.size)
    if declared_size > 0 and stored_size != declared_size:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{prefix}.size {declared_size} != stored blob size {stored_size}",
            field=field,
        )
    if blob_msg.digest and stored_digest and bytes(blob_msg.digest) != stored_digest:
        msg = (
            f"{field} blob_id={blob_msg.blob_id} digest mismatch"
            if expected_bytes is not None
            else f"{prefix} digest mismatch"
        )
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            msg,
            field=field,
        )
    return None


def _validate_tensor_ref_location(
    ref: ProtoMessage,
    *,
    field: str,
    allowed_deliveries: set[int],
    blob_store: object | None,
    session_id: int,
    limits: ProtoMessage | None = None,
) -> ProtoMessage | None:
    """Validate a TensorRef's dtype, shape/size consistency, limits, and location."""
    EC = pb.common_pb2
    dtype_val = int(ref.dtype)
    dtype_info = wire_codec.DTYPE_INFO.get(dtype_val)
    if dtype_info is None:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{field} TensorRef has unsupported or unspecified dtype={dtype_val}",
            field=field,
        )
    itemsize = int(dtype_info[2])
    expected_bytes = math.prod(int(d) for d in ref.shape) * itemsize

    loc_kind = ref.WhichOneof("location")
    if loc_kind is None:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{field} TensorRef has no location set",
            field=field,
        )
    if loc_kind == "inline_bytes":
        if allowed_deliveries and EC.TENSOR_DELIVERY_INLINE not in allowed_deliveries:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"{field} uses inline_bytes delivery which is not negotiated",
                field=field,
            )
        inline_len = len(ref.inline_bytes)
        if (
            limits is not None
            and int(limits.max_inline_tensor_bytes) > 0
            and inline_len > int(limits.max_inline_tensor_bytes)
        ):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} inline_bytes size {inline_len} exceeds limits.max_inline_tensor_bytes "
                f"({limits.max_inline_tensor_bytes})",
                field=field,
            )
        if inline_len != expected_bytes:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} inline_bytes size {inline_len} != expected {expected_bytes} "
                f"for shape {list(ref.shape)} and itemsize {itemsize}",
                field=field,
            )
        return None
    if loc_kind == "shm":
        if EC.TENSOR_DELIVERY_SHM not in allowed_deliveries:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"{field} uses shm delivery which is not enabled/negotiated",
                field=field,
            )
        try:
            _validate_client_shm_name(ref.shm.name)
            if int(ref.shm.offset) < 0 or int(ref.shm.size) < 0:
                raise ValueError("negative shm offset or size")
        except ValueError as exc:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} invalid SHM location: {exc}",
                field=field,
            )
        if int(ref.shm.size) != expected_bytes:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} shm.size {ref.shm.size} != expected {expected_bytes} "
                f"for shape {list(ref.shape)} and itemsize {itemsize}",
                field=field,
            )
        return None
    if loc_kind == "cuda_ipc":
        if EC.TENSOR_DELIVERY_CUDA_IPC not in allowed_deliveries:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"{field} uses cuda_ipc delivery which is not enabled/negotiated",
                field=field,
            )
        loc = ref.cuda_ipc
        if len(loc.mem_handle) != 64:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} cuda_ipc.mem_handle must be 64 bytes, got {len(loc.mem_handle)}",
                field=field,
            )
        if len(loc.event_handle) not in (0, 64):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} cuda_ipc.event_handle must be 0 or 64 bytes, got {len(loc.event_handle)}",
                field=field,
            )
        if int(loc.device) < 0 or int(loc.offset) < 0 or int(loc.size) < 0:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} cuda_ipc has negative device/offset/size",
                field=field,
            )
        if int(loc.size) != expected_bytes:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} cuda_ipc.size {loc.size} != expected {expected_bytes} "
                f"for shape {list(ref.shape)} and itemsize {itemsize}",
                field=field,
            )
        return None
    if loc_kind == "blob":
        if allowed_deliveries and EC.TENSOR_DELIVERY_BLOB_FETCH not in allowed_deliveries:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"{field} uses blob delivery which is not negotiated",
                field=field,
            )
        declared_size = int(ref.blob.size)
        if declared_size > 0 and declared_size != expected_bytes:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field} blob.size {declared_size} != expected {expected_bytes} "
                f"for shape {list(ref.shape)} and itemsize {itemsize}",
                field=field,
            )
        return _validate_blob_ref(
            ref.blob,
            field=field,
            blob_store=blob_store,
            session_id=session_id,
            expected_bytes=expected_bytes,
            label_prefix=f"{field} blob",
            shape=list(ref.shape),
            itemsize=itemsize,
        )
    return _err(
        EC.ERROR_CODE_INVALID_ARGUMENT,
        f"{field} unknown TensorRef location {loc_kind!r}",
        field=field,
    )


def _validate_inline_tensor(
    tensor: ProtoMessage,
    *,
    field: str,
    label: str,
    error_code: int = pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
) -> ProtoMessage | None:
    """Validate an ``InlineTensor``'s dtype, shape dimensions, and exact byte length."""
    dtype_val = int(tensor.dtype)
    dtype_info = wire_codec.DTYPE_INFO.get(dtype_val)
    if dtype_info is None:
        return _err(
            error_code,
            f"{label} InlineTensor has unsupported or unspecified dtype={dtype_val}",
            field=field,
        )
    dims: list[int] = []
    for d in tensor.shape:
        dim = int(d)
        if dim < 0:
            return _err(
                error_code,
                f"{label} InlineTensor has negative shape dimension {dim}",
                field=field,
            )
        dims.append(dim)
    itemsize = int(dtype_info[2])
    expected_bytes = math.prod(dims) * itemsize
    actual_bytes = len(tensor.data)
    if actual_bytes != expected_bytes:
        return _err(
            error_code,
            f"{label} InlineTensor data size {actual_bytes} != expected {expected_bytes} "
            f"for shape {dims} and itemsize {itemsize}",
            field=field,
        )
    return None


def _validate_preprocessed_mm_items(items: Sequence[ProtoMessage]) -> ProtoMessage | None:
    """Validate ``MULTIMODAL_MODE_PREPROCESSED`` ``mm.items`` invariants pre-admission.

    Mirrors ``MultimodalInput.from_components`` / ``_validate_multimodal_positions_and_lengths`` /
    ``_validate_multimodal_runs`` so malformed client inputs fail with ``INVALID_ARGUMENT`` before
    acceptance instead of crashing in ``_build_preprocessed_multimodal_params``.
    """
    EC = pb.common_pb2
    for idx, it in enumerate(items):
        if len(it.hash) != 32:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.items[{idx}].hash must be 32 bytes, got {len(it.hash)}",
                field="mm.items",
            )
        pos = int(it.position)
        length = int(it.length)
        if length <= 0:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.items[{idx}].length must be > 0, got {length}",
                field="mm.items",
            )
        if pos > _INT32_MAX or length > _INT32_MAX or pos + length > _INT32_MAX:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.items[{idx}] position/length out of int32 range "
                f"(position={pos}, length={length})",
                field="mm.items",
            )
        if len(it.run_positions) != len(it.run_lengths):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.items[{idx}] run_positions length ({len(it.run_positions)}) != "
                f"run_lengths length ({len(it.run_lengths)})",
                field="mm.items",
            )
        if it.run_positions:
            run_sum = 0
            prev_end: int | None = None
            for r_idx, (rp_raw, rl_raw) in enumerate(zip(it.run_positions, it.run_lengths)):
                rp = int(rp_raw)
                rl = int(rl_raw)
                if rl <= 0:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"mm.items[{idx}].run_lengths[{r_idx}] must be > 0, got {rl}",
                        field="mm.items",
                    )
                if rp > _INT32_MAX or rl > _INT32_MAX or rp + rl > _INT32_MAX:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"mm.items[{idx}] run {r_idx} exceeds int32 range "
                        f"(position={rp}, length={rl})",
                        field="mm.items",
                    )
                if prev_end is not None and rp < prev_end:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"mm.items[{idx}] runs must be ordered and non-overlapping "
                        f"(run {r_idx} starts at {rp} < previous end {prev_end})",
                        field="mm.items",
                    )
                prev_end = rp + rl
                run_sum += rl
            if run_sum != length:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"mm.items[{idx}] run_lengths sum ({run_sum}) != length ({length})",
                    field="mm.items",
                )
    return None


def _validate_preprocessed_item_metadata(md: ProtoMessage) -> ProtoMessage | None:
    """Validate ``MULTIMODAL_MODE_PREPROCESSED`` ``mm.item_metadata`` invariants pre-admission.

    Mirrors ``MultimodalItemMetadata.validate()`` so malformed metadata is rejected before
    acceptance with ``INVALID_ARGUMENT``.
    """
    EC = pb.common_pb2
    indices_by_modality: dict[str, list[int]] = {}
    for idx, ref in enumerate(md.item_refs):
        mod = str(ref.modality)
        if not mod:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.item_metadata.item_refs[{idx}].modality must be non-empty",
                field="mm.item_metadata",
            )
        indices_by_modality.setdefault(mod, []).append(int(ref.index))
    for mod, indices in indices_by_modality.items():
        if sorted(indices) != list(range(len(indices))):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.item_metadata.item_refs for modality {mod!r} must cover 0..{len(indices) - 1} "
                f"once, got {indices}",
                field="mm.item_metadata",
            )

    num_refs = len(md.item_refs)
    if md.HasField("encoder_token_lengths"):
        enc_lens = [int(v) for v in md.encoder_token_lengths.values]
        if len(enc_lens) != num_refs:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.item_metadata.encoder_token_lengths length ({len(enc_lens)}) != "
                f"item_refs length ({num_refs})",
                field="mm.item_metadata",
            )
        if any(v < 1 for v in enc_lens):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "mm.item_metadata.encoder_token_lengths values must be >= 1",
                field="mm.item_metadata",
            )
    if md.HasField("output_embedding_lengths"):
        out_lens = [int(v) for v in md.output_embedding_lengths.values]
        if len(out_lens) != num_refs:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.item_metadata.output_embedding_lengths length ({len(out_lens)}) != "
                f"item_refs length ({num_refs})",
                field="mm.item_metadata",
            )

    for idx, part in enumerate(md.partitions):
        mod = str(part.modality)
        field_name = str(part.field)
        if not mod or not field_name:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.item_metadata.partitions[{idx}] must have non-empty modality and field",
                field="mm.item_metadata",
            )
        if mod not in indices_by_modality:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"mm.item_metadata.partitions[{idx}] references absent modality {mod!r}",
                field="mm.item_metadata",
            )
        if part.item_lengths:
            expected_count = len(indices_by_modality[mod])
            if len(part.item_lengths) != expected_count:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"mm.item_metadata.partitions[{idx}].item_lengths length "
                    f"({len(part.item_lengths)}) != modality {mod!r} item count ({expected_count})",
                    field="mm.item_metadata",
                )
    return None


def _validate_kv_hints_json_object(raw: bytes, label: str) -> ProtoMessage | None:
    """Validate UTF-8 JSON object bytes for ``kv.hints`` fields."""
    EC = pb.common_pb2
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{label} must be valid UTF-8 JSON: {exc}",
            field="kv.hints",
        )
    if not isinstance(parsed, dict):
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{label} must decode to a JSON object, got {type(parsed).__name__}",
            field="kv.hints",
        )
    return None


def _validate_kv_hints_json_fields(hints: ProtoMessage) -> ProtoMessage | None:
    """Validate all JSON-object byte fields on ``KvHints`` and its ``actions``."""
    if hints.HasField("extra_fields") and hints.extra_fields:
        err = _validate_kv_hints_json_object(hints.extra_fields, "kv.hints.extra_fields")
        if err is not None:
            return err
    for idx, act in enumerate(hints.actions):
        if act.HasField("extra_fields") and act.extra_fields:
            err = _validate_kv_hints_json_object(
                act.extra_fields, f"kv.hints.actions[{idx}].extra_fields"
            )
            if err is not None:
                return err
        if act.payload:
            err = _validate_kv_hints_json_object(act.payload, f"kv.hints.actions[{idx}].payload")
            if err is not None:
                return err
    return None


def _normalize_optional_dir(path: str | None) -> str | None:
    """Normalize an optional directory configuration value (blank/whitespace -> None)."""
    if isinstance(path, str):
        stripped = path.strip()
        return stripped or None
    return None


def _validate_http_media_url(raw_url: str, *, field_label: str = "mm.media") -> str | None:
    """Validate that ``raw_url`` is a syntactically valid http(s) URL with a non-empty host.

    Returns ``None`` on success, or a concise error message on rejection. Never raises
    ``ValueError`` on malformed IPv6 brackets or out-of-range ports.
    """
    if not raw_url:
        return f"{field_label}: only http/https media URLs are permitted (must be non-empty)"
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url):
        return f"{field_label}: URL must not contain ASCII control characters"
    try:
        parsed_u = urlparse(raw_url)
        _ = parsed_u.port
    except ValueError as exc:
        return f"{field_label} URL is malformed: {exc}"
    scheme = parsed_u.scheme.lower()
    if scheme not in ("http", "https"):
        return (
            f"{field_label}: only http/https media URLs are permitted (got scheme {scheme!r}); "
            "local media must be loaded by the frontend and sent as data or blob"
        )
    if not parsed_u.hostname:
        return f"{field_label} URL must include a non-empty hostname"
    return None


def _validate_contained_directory(
    directory: str,
    allowed_dir: str | None,
    *,
    field_label: str,
    config_label: str,
    resolve_relative_under_root: bool = False,
) -> tuple[str | None, str | None]:
    """Validate that ``directory`` is non-empty, NUL-free, and contained within ``allowed_dir``.

    Returns ``(resolved_path, None)`` on success or ``(None, error_message)`` on rejection.
    """
    if not directory or not directory.strip():
        return None, f"{field_label} must be a non-empty path"
    if "\x00" in directory:
        return None, f"{field_label} must not contain NUL bytes"
    if not allowed_dir or not allowed_dir.strip():
        return (
            None,
            f"{field_label} is not permitted unless server configures {config_label}",
        )
    if "\x00" in allowed_dir:
        return None, f"{config_label} must not contain NUL bytes"
    try:
        base_real = os.path.realpath(allowed_dir)
        candidate = (
            os.path.join(base_real, directory)
            if resolve_relative_under_root and not os.path.isabs(directory)
            else directory
        )
        target_real = os.path.realpath(candidate)
        if os.path.commonpath([base_real, target_real]) != base_real:
            return None, f"{field_label} escapes {config_label}"
    except ValueError:
        return None, f"{field_label} escapes {config_label}"
    return target_real, None


def _resolve_lora_path(
    raw_path: str,
    allowed_lora_dir: str | None,
    lora_registry: object | None = None,
    *,
    field_label: str = "lora.path",
) -> tuple[str | None, str | None]:
    """Validate and canonicalize a LoRA adapter path against ``allowed_lora_dir``.

    Returns ``(canonical_path, None)`` on success or ``(None, error_message)`` on rejection.
    """
    if not raw_path:
        return None, f"{field_label} must be non-empty when set"
    if "\x00" in raw_path:
        return None, f"{field_label} must not contain NUL bytes"
    effective_lora_dir = _normalize_optional_dir(allowed_lora_dir)
    if effective_lora_dir is None and lora_registry is not None:
        reg_dir = getattr(lora_registry, "allowed_lora_dir", None)
        effective_lora_dir = _normalize_optional_dir(reg_dir)
    if effective_lora_dir is not None:
        resolved_path, lora_dir_err = _validate_contained_directory(
            raw_path,
            effective_lora_dir,
            field_label=field_label,
            config_label="allowed_lora_dir",
        )
        if lora_dir_err is not None or resolved_path is None:
            return None, lora_dir_err or f"invalid {field_label}"
        return resolved_path, None
    return os.path.realpath(raw_path), None


def _validate_token_sequences(
    seqs: Sequence[ProtoMessage],
    *,
    field: str,
    max_seqs: int,
    max_seq_len: int,
    vocab_size: int,
) -> ProtoMessage | None:
    """Validate repeated ``TokenSequence`` entries (stop.sequences / stop.bad_sequences)."""
    EC = pb.common_pb2
    if max_seqs > 0 and len(seqs) > max_seqs:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"{field} has {len(seqs)} items, exceeds max {max_seqs}",
            field=field,
        )
    for idx, seq in enumerate(seqs):
        if not seq.tokens:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field}[{idx}] must be non-empty",
                field=field,
            )
        if max_seq_len > 0 and len(seq.tokens) > max_seq_len:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"{field}[{idx}] length {len(seq.tokens)} exceeds max {max_seq_len}",
                field=field,
            )
        for tid in seq.tokens:
            if not _is_valid_token_id(int(tid), vocab_size):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"{field}[{idx}] token id {tid} out of vocabulary range [0, {vocab_size})",
                    field=field,
                )
    return None


def validate_request(
    req: ProtoMessage,
    capabilities: ProtoMessage,
    limits: ProtoMessage | None = None,
    *,
    effective_minor: int = pb.PROTOCOL_MINOR,
    blob_store: object | None = None,
    session_id: int = 0,
    lora_registry: object | None = None,
    active_disagg_ids: set[int] | None = None,
    negotiated_deliveries: Sequence[int] | None = None,
    allowed_kv_offload_dir: str | None = None,
    allowed_lora_dir: str | None = None,
    max_seq_len_counts_whole_sequence: bool = False,
    unservable_generation_defaults: Sequence[UnservableGenerationDefault] | None = None,
    oov_mm_placeholder_token_ids: AbstractSet[int] | None = None,
) -> ProtoMessage | None:
    """Validate a ``request_pb2.Request`` against CAP-01..CAP-21 and ``SessionLimits``.

    Returns ``None`` if valid, or a ``common_pb2.ErrorInfo`` describing the exact
    rejection reason (``ErrorCode``, ``field``, ``retry_scope``).
    """
    del effective_minor
    EC = pb.common_pb2

    # 1. Unknown fields check (never silently ignore unknown fields on request path).
    if _has_unknown_fields(req):
        return _err(
            EC.ERROR_CODE_UNSUPPORTED,
            "request contains unknown protobuf fields for the negotiated protocol minor",
            field="request",
        )

    # 1b. Explicit handle presence check (request.proto: optional uint64 handle = 1; handle=0 is valid).
    if not req.HasField("handle"):
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            "request.handle is required",
            field="handle",
        )

    # 2. Request byte size check against limits.max_request_bytes.
    if limits is not None and limits.max_request_bytes > 0:
        req_bytes = req.ByteSize()
        if req_bytes > limits.max_request_bytes:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"request size {req_bytes} exceeds limits.max_request_bytes ({limits.max_request_bytes})",
                field="request",
            )

    # 3. Identity & prompt tokens.
    if len(req.request_id.encode("utf-8")) > 128:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            "request_id must be <= 128 bytes",
            field="request_id",
        )
    if not req.prompt_tokens:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            "prompt_tokens must be non-empty",
            field="prompt_tokens",
        )
    vocab_size = int(capabilities.model.vocab_size) if capabilities.HasField("model") else 0
    allowed_oov_ids: frozenset[int] = (
        frozenset(
            tid
            for tid in oov_mm_placeholder_token_ids
            if isinstance(tid, int)
            and not isinstance(tid, bool)
            and vocab_size <= tid <= _INT32_MAX
        )
        if (oov_mm_placeholder_token_ids and vocab_size > 0)
        else frozenset()
    )
    has_preprocessed_mm = (
        req.HasField("mm") and req.mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    )
    prompt_mm_spans: list[tuple[int, int]] = []
    if has_preprocessed_mm:
        prompt_mm_spans = _extract_preprocessed_mm_placeholder_spans(req, len(req.prompt_tokens))
    # Only model-declared OOV multimodal placeholder token IDs (>= vocab_size) in
    # ``allowed_oov_ids`` may appear:
    #   - on PREPROCESSED prompts: inside declared ``mm.items`` spans, or anywhere when no spans
    #     are declared and ``mm.embeddings`` / ``mm.model_inputs`` are supplied;
    #   - on GENERATION_ONLY handoffs: anywhere in ``req.prompt_tokens`` /
    #     ``handoff.expanded_prompt_tokens`` (generation legs do not embed prompts and handoff
    #     spans do not describe sparse placeholder layouts).
    # When ``allowed_oov_ids`` is empty, every token ID >= vocab_size is rejected.
    allow_oov_prompt_mm = (
        has_preprocessed_mm and not req.mm.items and bool(req.mm.embeddings or req.mm.model_inputs)
    )
    if (
        not has_preprocessed_mm
        and int(req.phase) == EC.PHASE_GENERATION_ONLY
        and req.HasField("disagg")
        and req.disagg.HasField("handoff")
        and req.disagg.handoff.handoff_bytes
    ):
        try:
            _ho_preview = pb.disagg_pb2.KvHandoff()
            _ho_preview.ParseFromString(req.disagg.handoff.handoff_bytes)
            if _ho_preview.HasField("multimodal"):
                allow_oov_prompt_mm = True
        except ProtoDecodeError:
            pass
    bad_prompt_tid = _validate_token_sequence_with_mm_spans(
        req.prompt_tokens,
        vocab_size,
        mm_spans=prompt_mm_spans,
        allow_oov_mm_tokens=allow_oov_prompt_mm,
        allowed_oov_ids=allowed_oov_ids,
    )
    if bad_prompt_tid is not None:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"prompt token id {bad_prompt_tid} out of vocabulary range [0, {vocab_size})",
            field="prompt_tokens",
        )
    if req.encoder_input_tokens:
        if not (capabilities.HasField("model") and capabilities.model.is_encoder_decoder):
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                "encoder_input_tokens is only supported for encoder-decoder models",
                field="encoder_input_tokens",
            )
        for tid in req.encoder_input_tokens:
            if not _is_valid_token_id(int(tid), vocab_size):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"encoder_input_tokens id {tid} out of vocabulary range [0, {vocab_size})",
                    field="encoder_input_tokens",
                )

    # 4. Phase validation (CAP-15).
    phase = int(req.phase)
    valid_phases = (
        EC.PHASE_AGGREGATED,
        EC.PHASE_CONTEXT_ONLY,
        EC.PHASE_GENERATION_ONLY,
    )
    if phase not in valid_phases:
        return _err(
            EC.ERROR_CODE_UNSUPPORTED,
            f"unknown phase value {phase}",
            field="phase",
        )
    is_disagg = phase in (EC.PHASE_CONTEXT_ONLY, EC.PHASE_GENERATION_ONLY)
    cap_disagg = capabilities.disagg if capabilities.HasField("disagg") else None
    disagg_available = cap_disagg is not None and bool(cap_disagg.transfer_backend)

    if is_disagg:
        if not disagg_available:
            return _err(
                EC.ERROR_CODE_DISAGG_UNAVAILABLE,
                "engine has no KV cache transceiver configured for disaggregated requests",
                field="phase",
            )
        if phase not in list(cap_disagg.phases):
            return _err(
                EC.ERROR_CODE_PHASE_NOT_SUPPORTED,
                f"phase {phase} is not in declared CAP-15 phases {list(cap_disagg.phases)}",
                field="phase",
            )
    else:
        if cap_disagg is not None and cap_disagg.phases and phase not in list(cap_disagg.phases):
            return _err(
                EC.ERROR_CODE_PHASE_NOT_SUPPORTED,
                f"phase {phase} is not in declared CAP-15 phases",
                field="phase",
            )
        if req.HasField("disagg"):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "disagg field must not be set for PHASE_AGGREGATED",
                field="disagg",
            )

    # 5. queue_age_us (CAP-13 / CAP-15).
    if req.HasField("queue_age_us"):
        if phase == EC.PHASE_GENERATION_ONLY:
            queue_age_supported = bool(cap_disagg is not None and cap_disagg.queue_age)
        else:
            queue_age_supported = bool(
                capabilities.HasField("sched") and capabilities.sched.queue_age
            )
        if not queue_age_supported:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                "queue_age_us is not supported for this phase by this engine",
                field="queue_age_us",
            )

    # 6. StopParams (REQ-40..REQ-46, CAP-05): end_id is mandatory.
    if not req.HasField("stop") or not req.stop.HasField("end_id"):
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            "stop.end_id is required",
            field="stop.end_id",
        )
    stop = req.stop
    if not _is_valid_token_id(int(stop.end_id), vocab_size):
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"stop.end_id {stop.end_id} out of vocabulary range [0, {vocab_size})",
            field="stop.end_id",
        )
    if stop.HasField("pad_id") and not _is_valid_token_id(int(stop.pad_id), vocab_size):
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            f"stop.pad_id {stop.pad_id} out of vocabulary range [0, {vocab_size})",
            field="stop.pad_id",
        )
    if stop.HasField("max_tokens") and stop.max_tokens == 0:
        return _err(
            EC.ERROR_CODE_INVALID_ARGUMENT,
            "stop.max_tokens must be >= 1 when set",
            field="stop.max_tokens",
        )

    # Shared sequence-length & lazy single-parse KvHandoff state for Sections 6, 8, and 15.
    cp_size = max(1, int(capabilities.parallel.cp)) if capabilities.HasField("parallel") else 1
    cp_size_for_max_seq_len = 1 if max_seq_len_counts_whole_sequence else cp_size
    max_seq_len = int(capabilities.model.max_seq_len) if capabilities.HasField("model") else 0
    _handoff_parsed = False
    _cached_handoff: ProtoMessage | None = None
    _handoff_parse_exc: Exception | None = None

    cap_disagg_limit = (
        int(capabilities.disagg.max_handoff_bytes) if capabilities.HasField("disagg") else 0
    )

    def _get_parsed_handoff() -> tuple[ProtoMessage | None, Exception | None]:
        nonlocal _handoff_parsed, _cached_handoff, _handoff_parse_exc
        if not _handoff_parsed:
            _handoff_parsed = True
            if (
                req.HasField("disagg")
                and req.disagg.HasField("handoff")
                and req.disagg.handoff.handoff_bytes
            ):
                if cap_disagg_limit > 0 and req.disagg.handoff.ByteSize() > cap_disagg_limit:
                    return None, None
                ho = pb.disagg_pb2.KvHandoff()
                try:
                    ho.ParseFromString(req.disagg.handoff.handoff_bytes)
                    _cached_handoff = ho
                except (ProtoDecodeError, ValueError, TypeError) as exc:
                    _handoff_parse_exc = exc
        return _cached_handoff, _handoff_parse_exc

    # Prompt length admission check (for non-MEDIA modes where prompt length is already known).
    # For PHASE_GENERATION_ONLY, skip the non-chunked max_num_tokens check (matching
    # BaseLLM._check_arguments: decode workers receive KV cache and do not run prefill), and
    # defer max_seq_len enforcement to the disagg handoff check whenever handoff carries
    # authoritative non-empty expanded_prompt_tokens.
    mm_mode = int(req.mm.mode) if req.HasField("mm") else pb.request_pb2.MULTIMODAL_MODE_NONE
    if mm_mode != pb.request_pb2.MULTIMODAL_MODE_MEDIA and capabilities.HasField("model"):
        max_num_tokens = int(capabilities.model.max_num_tokens)
        eff_prompt_len_seq = len(req.prompt_tokens) // cp_size_for_max_seq_len
        eff_prompt_len_tokens = len(req.prompt_tokens) // cp_size
        defer_gen_only_seq_len = False
        if phase == EC.PHASE_GENERATION_ONLY:
            early_ho, _ = _get_parsed_handoff()
            defer_gen_only_seq_len = (
                early_ho is not None
                and early_ho.HasField("expanded_prompt_tokens")
                and bool(early_ho.expanded_prompt_tokens.tokens)
            )
        if max_seq_len > 0 and not defer_gen_only_seq_len and eff_prompt_len_seq >= max_seq_len:
            return _err(
                EC.ERROR_CODE_CONTEXT_TOO_LONG,
                f"prompt length {len(req.prompt_tokens)} (effective {eff_prompt_len_seq}) >= max_seq_len {max_seq_len}",
                field="prompt_tokens",
            )
        if (
            phase != EC.PHASE_GENERATION_ONLY
            and not capabilities.model.chunked_prefill
            and max_num_tokens > 0
            and eff_prompt_len_tokens > max_num_tokens
        ):
            return _err(
                EC.ERROR_CODE_CONTEXT_TOO_LONG,
                f"prompt length {len(req.prompt_tokens)} exceeds max_num_tokens {max_num_tokens} "
                "without chunked_prefill",
                field="prompt_tokens",
            )

    cap_stop = capabilities.stop if capabilities.HasField("stop") else None
    if stop.HasField("min_tokens"):
        if cap_stop is None:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED, "stop.min_tokens unsupported", field="stop.min_tokens"
            )
        e = _check_int_domain(int(stop.min_tokens), cap_stop.min_tokens, "stop.min_tokens")
        if e is not None:
            return e
    if stop.sequences:
        max_seqs = int(cap_stop.max_sequences) if cap_stop is not None else 0
        max_seq_len_stop = int(cap_stop.max_sequence_len) if cap_stop is not None else 0
        if max_seqs == 0:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                "stop.sequences is not supported by this engine",
                field="stop.sequences",
            )
        e = _validate_token_sequences(
            stop.sequences,
            field="stop.sequences",
            max_seqs=max_seqs,
            max_seq_len=max_seq_len_stop,
            vocab_size=vocab_size,
        )
        if e is not None:
            return e
    if stop.bad_sequences:
        if cap_stop is None or not cap_stop.bad_sequences:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                "stop.bad_sequences is not supported by this engine",
                field="stop.bad_sequences",
            )
        max_bad = int(cap_stop.max_bad_sequences or cap_stop.max_sequences)
        max_bad_len = int(cap_stop.max_bad_sequence_len or cap_stop.max_sequence_len)
        e = _validate_token_sequences(
            stop.bad_sequences,
            field="stop.bad_sequences",
            max_seqs=max_bad,
            max_seq_len=max_bad_len,
            vocab_size=vocab_size,
        )
        if e is not None:
            return e

    # 7. SamplingParams & BeamCapabilities (REQ-20..REQ-35, CAP-03/04/06).
    num_sequences = 1
    beam_width = 1
    cap_beam_outer = capabilities.beam if capabilities.HasField("beam") else None
    if req.HasField("sampling"):
        s = req.sampling
        cap_samp = capabilities.sampling if capabilities.HasField("sampling") else None
        cap_beam = cap_beam_outer

        num_sequences = int(s.num_sequences) if s.num_sequences > 0 else 1
        raw_beam_width = int(s.beam_width) if s.beam_width > 0 else 1
        use_beam_search = bool(s.use_beam_search) if s.HasField("use_beam_search") else False

        arr_max = 0
        if s.beam_width_array:
            if cap_beam is None or not cap_beam.width_array:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sampling.beam_width_array is not supported by this engine",
                    field="sampling.beam_width_array",
                )
            arr = [int(a) for a in s.beam_width_array]
            if any(a == 0 for a in arr) or any(arr[i] > arr[i + 1] for i in range(len(arr) - 1)):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sampling.beam_width_array must be positive and non-decreasing",
                    field="sampling.beam_width_array",
                )
            arr_max = max(arr)
            if arr_max > int(cap_beam.max_beam_width):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"sampling.beam_width_array max {arr_max} exceeds max_beam_width {cap_beam.max_beam_width}",
                    field="sampling.beam_width_array",
                )

        beam_width = max(raw_beam_width, arr_max) if arr_max > 0 else raw_beam_width
        is_beam = use_beam_search or beam_width > 1 or bool(s.beam_width_array)

        if is_beam and num_sequences > 1:
            conflict_field = (
                "sampling.use_beam_search"
                if (use_beam_search and raw_beam_width <= 1 and not s.beam_width_array)
                else "sampling.num_sequences"
            )
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "sampling.num_sequences must be 1 when beam search is enabled",
                field=conflict_field,
            )
        if use_beam_search:
            beam_supported = cap_beam is not None and int(cap_beam.max_beam_width) > 1
            if not beam_supported:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sampling.use_beam_search is not supported by this engine (max_beam_width <= 1)",
                    field="sampling.use_beam_search",
                )

        if cap_samp is not None and num_sequences > max(1, int(cap_samp.max_num_sequences)):
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"sampling.num_sequences={num_sequences} exceeds max_num_sequences={cap_samp.max_num_sequences}",
                field="sampling.num_sequences",
            )

        if cap_beam is not None:
            if beam_width > max(1, int(cap_beam.max_beam_width)):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"sampling.beam_width={beam_width} exceeds max_beam_width={cap_beam.max_beam_width}",
                    field="sampling.beam_width",
                )
            if s.beam_width > 0 or bool(s.beam_width_array) or int(cap_beam.max_beam_width) > 1:
                e = _check_int_domain(beam_width, cap_beam.beam_width, "sampling.beam_width")
                if e is not None:
                    return e

        if s.HasField("num_return_beams"):
            if not is_beam:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sampling.num_return_beams requires beam search",
                    field="sampling.num_return_beams",
                )
            if s.num_return_beams == 0 or s.num_return_beams > beam_width:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"sampling.num_return_beams ({s.num_return_beams}) must be in [1, {beam_width}]",
                    field="sampling.num_return_beams",
                )

        if cap_samp is not None:
            for fname, dom in (
                ("temperature", cap_samp.temperature),
                ("top_p", cap_samp.top_p),
                ("top_p_decay", cap_samp.top_p_decay),
                ("top_p_min", cap_samp.top_p_min),
                ("min_p", cap_samp.min_p),
                ("repetition_penalty", cap_samp.repetition_penalty),
                ("presence_penalty", cap_samp.presence_penalty),
                ("frequency_penalty", cap_samp.frequency_penalty),
            ):
                if s.HasField(fname):
                    e = _check_float_domain(float(getattr(s, fname)), dom, f"sampling.{fname}")
                    if e is not None:
                        return e
            for fname, dom in (
                ("top_k", cap_samp.top_k),
                ("top_p_reset_ids", cap_samp.top_p_reset_ids),
                ("seed", cap_samp.seed),
                ("prompt_ignore_length", cap_samp.prompt_ignore_length),
                ("no_repeat_ngram_size", cap_samp.no_repeat_ngram_size),
            ):
                if s.HasField(fname):
                    if fname == "top_p_reset_ids":
                        if int(dom.kind) == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
                            return _err(
                                EC.ERROR_CODE_UNSUPPORTED,
                                "sampling.top_p_reset_ids is not supported by this engine",
                                field="sampling.top_p_reset_ids",
                            )
                        reset_id = int(s.top_p_reset_ids)
                        if reset_id < 0 or (vocab_size > 0 and reset_id >= vocab_size):
                            bound_desc = f"[0, {vocab_size})" if vocab_size > 0 else ">= 0"
                            return _err(
                                EC.ERROR_CODE_INVALID_ARGUMENT,
                                f"sampling.top_p_reset_ids ({reset_id}) outside valid token id range {bound_desc}",
                                field="sampling.top_p_reset_ids",
                            )
                    e = _check_int_domain(int(getattr(s, fname)), dom, f"sampling.{fname}")
                    if e is not None:
                        return e
        elif s.HasField("top_p_reset_ids"):
            reset_id = int(s.top_p_reset_ids)
            if reset_id < 0 or (vocab_size > 0 and reset_id >= vocab_size):
                bound_desc = f"[0, {vocab_size})" if vocab_size > 0 else ">= 0"
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"sampling.top_p_reset_ids ({reset_id}) outside valid token id range {bound_desc}",
                    field="sampling.top_p_reset_ids",
                )

        if cap_beam is not None:
            for fname, dom in (
                ("length_penalty", cap_beam.length_penalty),
                ("beam_search_diversity_rate", cap_beam.diversity_rate),
            ):
                if s.HasField(fname):
                    e = _check_float_domain(float(getattr(s, fname)), dom, f"sampling.{fname}")
                    if e is not None:
                        return e
            if s.HasField("early_stopping"):
                e = _check_int_domain(
                    int(s.early_stopping), cap_beam.early_stopping, "sampling.early_stopping"
                )
                if e is not None:
                    return e

        if s.logit_bias:
            lb_cap = cap_samp.logit_bias if cap_samp is not None else None
            if lb_cap is None or not lb_cap.supported:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sampling.logit_bias is not supported by this engine",
                    field="sampling.logit_bias",
                )
            if lb_cap.max_entries > 0 and len(s.logit_bias) > lb_cap.max_entries:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"sampling.logit_bias has {len(s.logit_bias)} entries, exceeds max {lb_cap.max_entries}",
                    field="sampling.logit_bias",
                )
            seen_tids: set[int] = set()
            for entry in s.logit_bias:
                tid = int(entry.token_id)
                if tid in seen_tids:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"duplicate token_id {tid} in sampling.logit_bias",
                        field="sampling.logit_bias",
                    )
                seen_tids.add(tid)
                if tid < 0 or (vocab_size > 0 and tid >= vocab_size):
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"sampling.logit_bias token_id {tid} outside [0, {vocab_size})",
                        field="sampling.logit_bias",
                    )
                if not math.isfinite(entry.bias) or not (-100.0 <= entry.bias <= 100.0):
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"sampling.logit_bias bias {entry.bias} must be finite in [-100, 100]",
                        field="sampling.logit_bias",
                    )

        if s.logprobs_mode != pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED:
            valid_modes = (
                list(capabilities.logprobs.modes) if capabilities.HasField("logprobs") else []
            )
            if int(s.logprobs_mode) not in valid_modes:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"sampling.logprobs_mode={s.logprobs_mode} is not in declared CAP-06 modes",
                    field="sampling.logprobs_mode",
                )
    elif cap_beam_outer is not None and int(cap_beam_outer.max_beam_width) > 1:
        e = _check_int_domain(1, cap_beam_outer.beam_width, "sampling.beam_width")
        if e is not None:
            return e

    # 7b. Unservable generation_config.json defaults (TR2-14): checked outside
    # ``if req.HasField("sampling")`` so requests omitting ``sampling`` altogether are still
    # rejected before SubmitAck instead of failing post-admission in generate_async.
    eff_unservable_defaults = (
        tuple(unservable_generation_defaults)
        if unservable_generation_defaults is not None
        else get_unservable_generation_defaults(capabilities)
    )
    if eff_unservable_defaults:
        req_sampling = req.sampling if req.HasField("sampling") else None
        allow_n_greedy = bool(os.environ.get("TLLM_ALLOW_N_GREEDY_DECODING", None))
        for item in eff_unservable_defaults:
            if item.only_for_multi_sequence:
                if phase != EC.PHASE_AGGREGATED or num_sequences <= 1 or allow_n_greedy:
                    continue
            if req_sampling is not None and req_sampling.HasField(item.field_name):
                continue
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"sampling.{item.field_name} default from generation_config.json "
                f"({item.configured_value!r}) cannot be served by this deploy ({item.reason}); "
                f"explicitly pass sampling.{item.field_name}={item.neutral_value!r} to override",
                field=f"sampling.{item.field_name}",
            )

    # 8. OutputOptions (REQ-47..REQ-51, REQ-56, CAP-06/07/08).
    if req.HasField("output"):
        out = req.output
        cap_lp = capabilities.logprobs if capabilities.HasField("logprobs") else None
        if out.HasField("logprobs"):
            if cap_lp is None or not cap_lp.HasField("max_top_k"):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.logprobs is not supported by this engine",
                    field="output.logprobs",
                )
            if int(out.logprobs) > int(cap_lp.max_top_k):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"output.logprobs={out.logprobs} exceeds max_top_k={cap_lp.max_top_k}",
                    field="output.logprobs",
                )
        if out.HasField("logprob_rank") and out.logprob_rank:
            if cap_lp is None or not cap_lp.rank:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.logprob_rank is not supported by this engine",
                    field="output.logprob_rank",
                )
        if out.HasField("prompt_logprobs"):
            if phase == EC.PHASE_GENERATION_ONLY:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    "output.prompt_logprobs is not supported on PHASE_GENERATION_ONLY requests; "
                    "generation legs run no prefill (request prompt_logprobs on the context leg)",
                    field="output.prompt_logprobs",
                )
            if cap_lp is None or not cap_lp.prompt.supported:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.prompt_logprobs is not supported by this engine",
                    field="output.prompt_logprobs",
                )
            if int(out.prompt_logprobs) > int(cap_lp.prompt.max_top_k):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"output.prompt_logprobs={out.prompt_logprobs} exceeds max_top_k={cap_lp.prompt.max_top_k}",
                    field="output.prompt_logprobs",
                )
        if out.HasField("prompt_logprob_rank") and out.prompt_logprob_rank:
            if cap_lp is None or not cap_lp.rank:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.prompt_logprob_rank is not supported by this engine",
                    field="output.prompt_logprob_rank",
                )
        if out.HasField("tensors"):
            treq = out.tensors
            cap_out = capabilities.outputs if capabilities.HasField("outputs") else None
            if treq.context_logits and (cap_out is None or not cap_out.context_logits):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.tensors.context_logits is not supported",
                    field="output.tensors.context_logits",
                )
            if treq.generation_logits and (cap_out is None or not cap_out.generation_logits):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.tensors.generation_logits is not supported",
                    field="output.tensors.generation_logits",
                )
            if treq.generation_logits and req.streaming and beam_width > 1:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "streaming output.tensors.generation_logits is not supported with beam_width > 1",
                    field="output.tensors.generation_logits",
                )
            if treq.encoder_output and (cap_out is None or not cap_out.encoder_output):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.tensors.encoder_output is not supported",
                    field="output.tensors.encoder_output",
                )
            if treq.routed_experts and (cap_out is None or not cap_out.routed_experts):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.tensors.routed_experts is not supported",
                    field="output.tensors.routed_experts",
                )
            ctx_names = {
                a.name
                for a in (cap_out.additional_names if cap_out else ())
                if a.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT
            }
            gen_names = {
                a.name
                for a in (cap_out.additional_names if cap_out else ())
                if a.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION
            }
            for name in treq.additional_context:
                if name not in ctx_names:
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED,
                        f"additional_context output {name!r} is not declared in CAP-07",
                        field="output.tensors.additional_context",
                    )
            for name in treq.additional_generation:
                if name not in gen_names:
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED,
                        f"additional_generation output {name!r} is not declared in CAP-07",
                        field="output.tensors.additional_generation",
                    )
            if req.streaming and (treq.generation_logits or len(treq.additional_generation) > 0):
                cap_has_blob = (
                    not capabilities.HasField("tensor")
                    or EC.TENSOR_DELIVERY_BLOB_FETCH in capabilities.tensor.deliveries
                )
                neg_has_blob = (
                    negotiated_deliveries is None
                    or EC.TENSOR_DELIVERY_BLOB_FETCH in negotiated_deliveries
                )
                if not (cap_has_blob and neg_has_blob):
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED,
                        "streaming output tensors require TENSOR_DELIVERY_BLOB_FETCH delivery",
                        field=(
                            "output.tensors.generation_logits"
                            if treq.generation_logits
                            else "output.tensors.additional_generation"
                        ),
                    )
            # Pre-admission output tensor quota estimate.
            if blob_store is not None and vocab_size > 0:
                check_quota = getattr(blob_store, "check_quota", None)
                inline_lim = int(limits.max_inline_tensor_bytes) if limits is not None else 0
                prefer_inline = negotiated_deliveries is None or (
                    len(negotiated_deliveries) > 0
                    and negotiated_deliveries[0] == EC.TENSOR_DELIVERY_INLINE
                )
                first_non_inline = (
                    next(
                        (d for d in negotiated_deliveries if d != EC.TENSOR_DELIVERY_INLINE),
                        None,
                    )
                    if negotiated_deliveries
                    else None
                )
                # Each non-empty CUDA IPC export allocates a dedicated 2 MiB-aligned buffer and
                # charges blob quota in 2 MiB units; round per-tensor non-streaming export
                # estimates accordingly whenever CUDA IPC is the preferred non-inline delivery.
                use_cuda_ipc_rounding = first_non_inline == EC.TENSOR_DELIVERY_CUDA_IPC
                est_bytes = 0
                if treq.context_logits:
                    ctx_bytes = len(req.prompt_tokens) * vocab_size * 4
                    if not (prefer_inline and ctx_bytes <= inline_lim):
                        est_bytes += (
                            wire_codec.round_up_cuda_ipc_alloc_bytes(ctx_bytes)
                            if use_cuda_ipc_rounding
                            else ctx_bytes
                        )
                if treq.generation_logits:
                    if phase == EC.PHASE_CONTEXT_ONLY and (
                        cap_disagg is None or cap_disagg.ctx_forces_single_token
                    ):
                        est_max = 1
                    else:
                        q_ho = (
                            _get_parsed_handoff()[0] if phase == EC.PHASE_GENERATION_ONLY else None
                        )
                        q_prompt_len = (
                            len(q_ho.expanded_prompt_tokens.tokens)
                            if (
                                q_ho is not None
                                and q_ho.HasField("expanded_prompt_tokens")
                                and q_ho.expanded_prompt_tokens.tokens
                            )
                            else len(req.prompt_tokens)
                        )
                        req_max_opt = int(stop.max_tokens) if stop.HasField("max_tokens") else None
                        ho_for_est = (
                            q_ho
                            if (
                                q_ho is not None
                                and q_ho.HasField("effective_max_tokens")
                                and int(q_ho.effective_max_tokens.value) > 0
                            )
                            else None
                        )
                        try:
                            est_max, _, _ = _derive_effective_max_tokens(
                                q_prompt_len,
                                cp_size=cp_size_for_max_seq_len,
                                max_seq_len=max_seq_len,
                                req_max_tokens=req_max_opt,
                                is_unexpanded_media=True,
                                handoff=ho_for_est,
                                is_gen_only=(phase == EC.PHASE_GENERATION_ONLY),
                            )
                        except ValueError:
                            # Handoff effective_max_tokens exceeds derived_max; Section 15 will
                            # reject with PEER_INCOMPATIBLE. Clamp conservatively for quota check.
                            derived_q = (
                                max(1, max_seq_len - (q_prompt_len // cp_size_for_max_seq_len))
                                if max_seq_len > 0
                                else 0
                            )
                            ho_val = (
                                int(ho_for_est.effective_max_tokens.value)
                                if ho_for_est is not None
                                else 0
                            )
                            est_max = (
                                min(ho_val, req_max_opt)
                                if (ho_val > 0 and req_max_opt is not None)
                                else (ho_val or (req_max_opt if req_max_opt is not None else 2048))
                            )
                            if derived_q > 0:
                                est_max = min(est_max, derived_q)
                    per_seq_gen_bytes = est_max * vocab_size * 4
                    seq_count = max(beam_width, num_sequences)
                    if req.streaming:
                        # Streaming generation_logits always uses BLOB_FETCH (host append-only
                        # segment), never CUDA IPC.
                        est_bytes += per_seq_gen_bytes * seq_count
                    elif not (prefer_inline and per_seq_gen_bytes <= inline_lim):
                        per_seq_charge = (
                            wire_codec.round_up_cuda_ipc_alloc_bytes(per_seq_gen_bytes)
                            if use_cuda_ipc_rounding
                            else per_seq_gen_bytes
                        )
                        est_bytes += per_seq_charge * seq_count
                if (
                    est_bytes > 0
                    and callable(check_quota)
                    and not check_quota(session_id, est_bytes)
                ):
                    if phase == EC.PHASE_CONTEXT_ONLY:
                        quota_retry = EC.RETRY_SCOPE_NEW_DISAGG_ID
                    elif phase == EC.PHASE_GENERATION_ONLY:
                        quota_retry = EC.RETRY_SCOPE_FROM_PREFILL
                    else:
                        quota_retry = EC.RETRY_SCOPE_SAME_REQUEST
                    return _err(
                        EC.ERROR_CODE_OVERLOADED,
                        f"estimated output tensor size ({est_bytes} B) exceeds blob quota",
                        field="output.tensors",
                        retry_scope=quota_retry,
                    )
        if out.HasField("metrics"):
            mreq = out.metrics
            cap_m = capabilities.metrics if capabilities.HasField("metrics") else None
            if mreq.perf and (cap_m is None or not cap_m.perf):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.metrics.perf is not supported",
                    field="output.metrics.perf",
                )
            if mreq.time_breakdown and (cap_m is None or not cap_m.time_breakdown):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.metrics.time_breakdown is not supported",
                    field="output.metrics.time_breakdown",
                )
            if mreq.decoding_stats and (cap_m is None or not cap_m.decoding_stats):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.metrics.decoding_stats is not supported",
                    field="output.metrics.decoding_stats",
                )
        if out.return_expanded_prompt:
            mm_modes = list(capabilities.mm.modes) if capabilities.HasField("mm") else []
            if pb.request_pb2.MULTIMODAL_MODE_MEDIA not in mm_modes:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "output.return_expanded_prompt requires CAP-12 MEDIA mode",
                    field="output.return_expanded_prompt",
                )

    # 9. Named logits_processors (REQ-53, CAP-09).
    cap_proc = capabilities.proc if capabilities.HasField("proc") else None
    if req.logits_processors:
        allowed_procs = set(cap_proc.registered_names) if cap_proc is not None else set()
        for pname in req.logits_processors:
            if pname not in allowed_procs:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"logits_processor {pname!r} is not in CAP-09 registered_names",
                    field="logits_processors",
                )

    # 10. GuidedDecoding (REQ-54, CAP-10).
    if req.HasField("guided"):
        g_oneof = req.guided.WhichOneof("kind")
        if g_oneof is None:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "guided must set oneof kind",
                field="guided",
            )
        g_kind = _GUIDED_ONEOF_TO_KIND.get(g_oneof, 0)
        allowed_kinds = list(capabilities.guided.kinds) if capabilities.HasField("guided") else []
        if g_kind not in allowed_kinds:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"guided.{g_oneof} is not supported by this engine",
                field=f"guided.{g_oneof}",
            )
        if g_oneof == "json_object" and not req.guided.json_object:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "guided.json_object must be true when set",
                field="guided.json_object",
            )
        if g_oneof == "choice" and not req.guided.choice.choices:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "guided.choice.choices must be non-empty",
                field="guided.choice",
            )

    # 11. LoRA (REQ-55, CAP-11).
    if req.HasField("lora"):
        cap_lora = capabilities.lora if capabilities.HasField("lora") else None
        if cap_lora is None or not cap_lora.supported:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                "LoRA is not supported by this engine",
                field="lora",
            )
        lora = req.lora
        if lora.format != pb.common_pb2.LORA_FORMAT_UNSPECIFIED:
            if int(lora.format) not in list(cap_lora.formats):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"lora.format={lora.format} is not in CAP-11 formats",
                    field="lora.format",
                )
        if lora.HasField("path"):
            if not cap_lora.path_loading:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "on-demand lora.path loading is not supported by this engine",
                    field="lora.path",
                )
            canonical_lora_path, lora_dir_err = _resolve_lora_path(
                lora.path,
                allowed_lora_dir,
                lora_registry,
                field_label="lora.path",
            )
            if lora_dir_err is not None or canonical_lora_path is None:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    lora_dir_err or "invalid lora.path",
                    field="lora.path",
                )
            if lora_registry is not None:
                check_conflict = getattr(lora_registry, "check_path_conflict", None)
                if callable(check_conflict):
                    conflict = check_conflict(int(lora.adapter_id), canonical_lora_path)
                    if conflict is not None:
                        return _err(
                            EC.ERROR_CODE_LORA_CONFLICT,
                            conflict,
                            field="lora",
                        )
        else:
            has_adapter = getattr(lora_registry, "has_adapter", None)
            if callable(has_adapter) and not has_adapter(int(lora.adapter_id)):
                return _err(
                    EC.ERROR_CODE_LORA_NOT_LOADED,
                    f"LoRA adapter_id={lora.adapter_id} is not preloaded",
                    field="lora",
                )

    # 12. Multimodal (REQ-10..REQ-17, CAP-12, CAP-20).
    if req.HasField("mm") and req.mm.mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
        mm_none = req.mm
        if (
            mm_none.media
            or mm_none.items
            or mm_none.model_inputs
            or mm_none.embeddings
            or mm_none.HasField("io_options")
            or mm_none.HasField("processor_options")
            or mm_none.HasField("item_metadata")
        ):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "multimodal payload fields must not be set when mm.mode=MULTIMODAL_MODE_NONE",
                field="mm",
            )
    if req.HasField("mm") and req.mm.mode != pb.request_pb2.MULTIMODAL_MODE_NONE:
        mm = req.mm
        cap_mm = capabilities.mm if capabilities.HasField("mm") else None
        cap_ext = (
            capabilities.ext
            if capabilities.HasField("ext")
            else pb.capabilities_pb2.ExtensionCapabilities()
        )
        if cap_mm is None or int(mm.mode) not in list(cap_mm.modes):
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                f"mm.mode={mm.mode} is not supported by this engine",
                field="mm.mode",
            )
        ext_total_bytes = 0
        if mm.HasField("io_options"):
            e, nbytes = _validate_typed_extension(mm.io_options, "mm.io", cap_ext, "mm.io_options")
            if e is not None:
                return e
            ext_total_bytes += nbytes
        if mm.HasField("processor_options"):
            e, nbytes = _validate_typed_extension(
                mm.processor_options, "mm.processor", cap_ext, "mm.processor_options"
            )
            if e is not None:
                return e
            ext_total_bytes += nbytes
        if cap_ext.max_bytes > 0 and ext_total_bytes > cap_ext.max_bytes:
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                f"total extension bytes ({ext_total_bytes}) exceeds CAP-20 max_bytes ({cap_ext.max_bytes})",
                field="mm",
            )

        if mm.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
            if mm.model_inputs or mm.embeddings or mm.items or mm.HasField("item_metadata"):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "mm.model_inputs, mm.embeddings, mm.items, and mm.item_metadata are not permitted in MEDIA mode",
                    field="mm",
                )
            if cap_mm.max_items > 0 and len(mm.media) > cap_mm.max_items:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"mm.media count {len(mm.media)} exceeds max_items {cap_mm.max_items}",
                    field="mm.media",
                )
            for idx, item in enumerate(mm.media):
                if int(item.modality) not in list(cap_mm.modalities):
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED,
                        f"mm.media[{idx}].modality={item.modality} not in CAP-12 modalities",
                        field="mm.media",
                    )
                src_oneof = item.WhichOneof("source")
                src_kind = _MEDIA_ONEOF_TO_SOURCE_KIND.get(src_oneof or "", 0)
                if src_kind not in list(cap_mm.media_sources):
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED,
                        f"mm.media[{idx}] source {src_oneof!r} not in CAP-12 media_sources",
                        field="mm.media",
                    )
                if src_oneof == "url":
                    url_err = _validate_http_media_url(
                        item.url,
                        field_label=f"mm.media[{idx}].url",
                    )
                    if url_err is not None:
                        return _err(
                            EC.ERROR_CODE_INVALID_ARGUMENT,
                            url_err,
                            field="mm.media",
                        )
                elif src_oneof == "blob":
                    blob_err = _validate_blob_ref(
                        item.blob,
                        field="mm.media",
                        blob_store=blob_store,
                        session_id=session_id,
                        label_prefix=f"mm.media[{idx}].blob",
                    )
                    if blob_err is not None:
                        return blob_err
        elif mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED:
            if mm.media:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "mm.media is not permitted in PREPROCESSED mode",
                    field="mm.media",
                )
            if cap_mm.max_items > 0 and len(mm.items) > cap_mm.max_items:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"mm.items count {len(mm.items)} exceeds max_items {cap_mm.max_items}",
                    field="mm.items",
                )
            if cap_mm.max_items > 0 and len(mm.embeddings) > cap_mm.max_items:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"mm.embeddings count {len(mm.embeddings)} exceeds max_items {cap_mm.max_items}",
                    field="mm.embeddings",
                )
            items_err = _validate_preprocessed_mm_items(mm.items)
            if items_err is not None:
                return items_err
            allowed_deliveries = _resolve_allowed_deliveries(negotiated_deliveries, capabilities)
            if cap_mm.item_metadata and not mm.HasField("item_metadata"):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "mm.item_metadata is required in PREPROCESSED mode",
                    field="mm.item_metadata",
                )
            if mm.HasField("item_metadata"):
                meta_err = _validate_preprocessed_item_metadata(mm.item_metadata)
                if meta_err is not None:
                    return meta_err
            if mm.embeddings and not cap_mm.precomputed_embeddings:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "mm.embeddings is not supported by this engine",
                    field="mm.embeddings",
                )
            spec_by_path = {sp.path: sp for sp in cap_mm.model_input_names}
            for mi in mm.model_inputs:
                val_oneof = mi.WhichOneof("value")
                if val_oneof is None:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"mm.model_inputs[{mi.path!r}] has no value set",
                        field="mm.model_inputs",
                    )
                sp = spec_by_path.get(mi.path) if spec_by_path else None
                if spec_by_path:
                    if sp is None:
                        return _err(
                            EC.ERROR_CODE_UNSUPPORTED,
                            f"mm.model_inputs path {mi.path!r} is not declared in CAP-12",
                            field="mm.model_inputs",
                        )
                    if _MODEL_INPUT_ONEOF_TO_KIND.get(val_oneof, 0) != int(sp.kind):
                        return _err(
                            EC.ERROR_CODE_UNSUPPORTED,
                            f"mm.model_inputs[{mi.path!r}] kind mismatch",
                            field="mm.model_inputs",
                        )
                if val_oneof == "tensor":
                    if sp is not None:
                        if int(sp.dtype) != EC.DTYPE_UNSPECIFIED and int(mi.tensor.dtype) != int(
                            sp.dtype
                        ):
                            return _err(
                                EC.ERROR_CODE_UNSUPPORTED,
                                f"mm.model_inputs[{mi.path!r}] dtype {mi.tensor.dtype} != "
                                f"declared dtype {sp.dtype}",
                                field="mm.model_inputs",
                            )
                        if sp.HasField("rank") and len(mi.tensor.shape) != int(sp.rank):
                            return _err(
                                EC.ERROR_CODE_UNSUPPORTED,
                                f"mm.model_inputs[{mi.path!r}] rank {len(mi.tensor.shape)} != "
                                f"declared rank {sp.rank}",
                                field="mm.model_inputs",
                            )
                    t_err = _validate_tensor_ref_location(
                        mi.tensor,
                        field=f"mm.model_inputs[{mi.path!r}]",
                        allowed_deliveries=allowed_deliveries,
                        blob_store=blob_store,
                        session_id=session_id,
                        limits=limits,
                    )
                    if t_err is not None:
                        return t_err
            for emb in mm.embeddings:
                t_err = _validate_tensor_ref_location(
                    emb.tensor,
                    field=f"mm.embeddings[{emb.item_index}]",
                    allowed_deliveries=allowed_deliveries,
                    blob_store=blob_store,
                    session_id=session_id,
                    limits=limits,
                )
                if t_err is not None:
                    return t_err

    # 13. SchedulingParams (REQ-60..REQ-65, CAP-13).
    if req.HasField("sched"):
        sc = req.sched
        cap_sc = capabilities.sched if capabilities.HasField("sched") else None
        if sc.HasField("priority"):
            if cap_sc is None or not cap_sc.priority.supported:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sched.priority is not supported",
                    field="sched.priority",
                )
            if not math.isfinite(sc.priority) or not (0.0 <= sc.priority <= 1.0):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"sched.priority must be in [0, 1], got {sc.priority}",
                    field="sched.priority",
                )
        if sc.HasField("attention_dp_rank"):
            if cap_sc is None or not cap_sc.dp_targeting:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sched.attention_dp_rank is not supported",
                    field="sched.attention_dp_rank",
                )
            dp_size = (
                max(1, int(capabilities.parallel.attention_dp_size))
                if capabilities.HasField("parallel")
                else 1
            )
            if int(sc.attention_dp_rank) >= dp_size:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"sched.attention_dp_rank={sc.attention_dp_rank} >= attention_dp_size={dp_size}",
                    field="sched.attention_dp_rank",
                )
            if num_sequences > 1:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sched.attention_dp_rank cannot be combined with num_sequences > 1",
                    field="sched.attention_dp_rank",
                )
        if sc.HasField("attention_dp_relax"):
            if cap_sc is None or not cap_sc.dp_targeting:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sched.attention_dp_relax is not supported",
                    field="sched.attention_dp_relax",
                )
        if sc.agent_hierarchy:
            if cap_sc is None or not cap_sc.agent_hierarchy:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sched.agent_hierarchy is not supported",
                    field="sched.agent_hierarchy",
                )
        if sc.HasField("subagent_affinity_id"):
            if cap_sc is None or not cap_sc.subagent_affinity:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sched.subagent_affinity_id is not supported",
                    field="sched.subagent_affinity_id",
                )
            parent_id = sc.subagent_affinity_id
            if not parent_id.strip() or parent_id != parent_id.strip():
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sched.subagent_affinity_id must be non-empty and trimmed",
                    field="sched.subagent_affinity_id",
                )
            conv_id = sc.conversation_id if sc.HasField("conversation_id") else ""
            if not conv_id.strip() or conv_id != conv_id.strip():
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sched.subagent_affinity_id requires a non-empty trimmed sched.conversation_id",
                    field="sched.conversation_id",
                )
            if int(req.phase) != EC.PHASE_CONTEXT_ONLY:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sched.subagent_affinity_id is supported on PHASE_CONTEXT_ONLY requests only",
                    field="sched.subagent_affinity_id",
                )
        if sc.HasField("conversation_id"):
            if cap_sc is None or not cap_sc.conversation_id:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "sched.conversation_id is not supported",
                    field="sched.conversation_id",
                )
            if not sc.conversation_id.strip():
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "sched.conversation_id must be non-empty",
                    field="sched.conversation_id",
                )

    # 14. KvParams (REQ-66..REQ-68, CAP-14).
    if req.HasField("kv"):
        kv = req.kv
        cap_kv = capabilities.kv if capabilities.HasField("kv") else None
        if kv.HasField("cache_salt"):
            if cap_kv is None or not cap_kv.cache_salt:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "kv.cache_salt is not supported",
                    field="kv.cache_salt",
                )
            if len(kv.cache_salt.encode("utf-8")) > _MAX_CACHE_SALT_BYTES:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"kv.cache_salt exceeds {_MAX_CACHE_SALT_BYTES} bytes",
                    field="kv.cache_salt",
                )
        if kv.HasField("retention"):
            if cap_kv is None or not cap_kv.retention:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "kv.retention is not supported",
                    field="kv.retention",
                )
            ret = kv.retention
            if ret.decode_priority > 100:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"kv.retention.decode_priority ({ret.decode_priority}) must be in [0, 100]",
                    field="kv.retention.decode_priority",
                )
            for idx, rng in enumerate(ret.ranges):
                if rng.priority > 100:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"kv.retention.ranges[{idx}].priority ({rng.priority}) must be in [0, 100]",
                        field="kv.retention.ranges",
                    )
                if rng.HasField("token_end") and rng.token_end < rng.token_start:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        f"kv.retention.ranges[{idx}] token_end < token_start",
                        field="kv.retention.ranges",
                    )
            tmode = int(ret.transfer_mode)
            if tmode not in (
                pb.request_pb2.KV_TRANSFER_MODE_DRAM,
                pb.request_pb2.KV_TRANSFER_MODE_GDS,
                pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
            ):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"unknown kv.retention.transfer_mode={tmode}",
                    field="kv.retention.transfer_mode",
                )
            if tmode in (
                pb.request_pb2.KV_TRANSFER_MODE_GDS,
                pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
            ):
                eff_kv_offload_dir = _normalize_optional_dir(allowed_kv_offload_dir)
                if not eff_kv_offload_dir:
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED,
                        f"kv.retention.transfer_mode={tmode} is disabled unless server configures "
                        "allowed_kv_offload_dir",
                        field="kv.retention.transfer_mode",
                    )
                if not ret.HasField("directory") or not ret.directory:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT,
                        "kv.retention.directory is required for disk/GDS transfer_mode",
                        field="kv.retention.directory",
                    )
            if ret.HasField("directory") and ret.directory:
                eff_kv_offload_dir = _normalize_optional_dir(allowed_kv_offload_dir)
                _, dir_err = _validate_contained_directory(
                    ret.directory,
                    eff_kv_offload_dir,
                    field_label="kv.retention.directory",
                    config_label="allowed_kv_offload_dir",
                )
                if dir_err is not None:
                    return _err(
                        EC.ERROR_CODE_INVALID_ARGUMENT
                        if eff_kv_offload_dir
                        else EC.ERROR_CODE_UNSUPPORTED,
                        dir_err,
                        field="kv.retention.directory",
                    )
        if kv.HasField("hints"):
            if cap_kv is None or not cap_kv.hints.versions:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "kv.hints is not supported",
                    field="kv.hints",
                )
            if kv.hints.protocol_version not in list(cap_kv.hints.versions):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"kv.hints.protocol_version {kv.hints.protocol_version!r} not in {list(cap_kv.hints.versions)}",
                    field="kv.hints.protocol_version",
                )
            max_hb = int(cap_kv.hints.max_bytes)
            if max_hb > 0 and kv.hints.ByteSize() > max_hb:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    f"kv.hints size {kv.hints.ByteSize()} exceeds max_bytes {max_hb}",
                    field="kv.hints",
                )
            hints_json_err = _validate_kv_hints_json_fields(kv.hints)
            if hints_json_err is not None:
                return hints_json_err

    # 15. DisaggParams & disagg combination gates (REQ-70..REQ-73, CAP-15).
    if is_disagg:
        assert cap_disagg is not None
        # v1 mandate: disagg n>1 always rejected with UNSUPPORTED_IN_DISAGG.
        if num_sequences > max(1, int(cap_disagg.max_num_sequences)):
            return _err(
                EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                f"num_sequences={num_sequences} > 1 is not supported in disaggregated mode",
                field="sampling.num_sequences",
            )
        if beam_width > max(1, int(cap_disagg.max_beam_width)):
            return _err(
                EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                f"beam_width={beam_width} exceeds CAP-15 max_beam_width={cap_disagg.max_beam_width}",
                field="sampling.beam_width",
            )
        if mm_mode != pb.request_pb2.MULTIMODAL_MODE_NONE and not cap_disagg.multimodal_pd:
            return _err(
                EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                "multimodal requests are not supported in disaggregated mode on this engine",
                field="mm",
            )
        if req.HasField("output") and req.output.HasField("tensors"):
            if req.output.tensors.routed_experts and not cap_disagg.routed_experts:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    "routed_experts is not supported in disaggregated mode",
                    field="output.tensors.routed_experts",
                )
            if (
                phase == EC.PHASE_CONTEXT_ONLY
                and req.output.tensors.generation_logits
                and not cap_disagg.first_gen_logits
            ):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    "first_gen_logits is not supported in disaggregated mode",
                    field="output.tensors.generation_logits",
                )

        if not req.HasField("disagg"):
            return _err(
                EC.ERROR_CODE_INVALID_ARGUMENT,
                "disagg field is required for disaggregated requests",
                field="disagg",
            )
        dp = req.disagg

        if phase == EC.PHASE_CONTEXT_ONLY:
            if dp.HasField("handoff"):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "disagg.handoff must not be set on PHASE_CONTEXT_ONLY",
                    field="disagg.handoff",
                )
            style = int(dp.schedule_style)
            if style == EC.SCHEDULE_STYLE_UNSPECIFIED:
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "disagg.schedule_style is required on PHASE_CONTEXT_ONLY",
                    field="disagg.schedule_style",
                )
            if style not in list(cap_disagg.schedule_styles):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"disagg.schedule_style={style} not in CAP-15 schedule_styles",
                    field="disagg.schedule_style",
                )
            if style == EC.SCHEDULE_STYLE_GENERATION_FIRST and not dp.HasField("request_id"):
                return _err(
                    EC.ERROR_CODE_INVALID_ARGUMENT,
                    "disagg.request_id is required for CONTEXT_ONLY + GENERATION_FIRST",
                    field="disagg.request_id",
                )
            if (
                dp.HasField("request_id")
                and active_disagg_ids is not None
                and int(dp.request_id) in active_disagg_ids
            ):
                return _err(
                    EC.ERROR_CODE_ALREADY_EXISTS,
                    f"disagg.request_id={dp.request_id} is already active on this ctx instance",
                    field="disagg.request_id",
                    retry_scope=EC.RETRY_SCOPE_NEW_DISAGG_ID,
                )

        elif phase == EC.PHASE_GENERATION_ONLY:
            if not dp.HasField("handoff") or not dp.handoff.handoff_bytes:
                return _err(
                    EC.ERROR_CODE_HANDOFF_INVALID,
                    "PHASE_GENERATION_ONLY requires non-empty disagg.handoff",
                    field="disagg.handoff",
                )
            if (
                cap_disagg.max_handoff_bytes > 0
                and dp.handoff.ByteSize() > cap_disagg.max_handoff_bytes
            ):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    f"disagg.handoff size {dp.handoff.ByteSize()} exceeds max_handoff_bytes "
                    f"{cap_disagg.max_handoff_bytes}",
                    field="disagg.handoff",
                )
            if (
                cap_disagg.HasField("integrity")
                and cap_disagg.integrity.scheme == pb.capabilities_pb2.INTEGRITY_SCHEME_NONE
                and (dp.handoff.mac or dp.handoff.key_id)
            ):
                return _err(
                    EC.ERROR_CODE_HANDOFF_INVALID,
                    "SignedHandoff carries mac/key_id while engine CAP-15 integrity.scheme=NONE",
                    field="disagg.handoff",
                )
            if dp.handoff.key_id and not dp.handoff.mac:
                return _err(
                    EC.ERROR_CODE_HANDOFF_INVALID,
                    "SignedHandoff carries key_id with empty mac",
                    field="disagg.handoff",
                )
            handoff, handoff_exc = _get_parsed_handoff()
            if handoff is None:
                return _err(
                    EC.ERROR_CODE_HANDOFF_INVALID,
                    f"failed to parse KvHandoff: {handoff_exc}",
                    field="disagg.handoff",
                )
            if _has_unknown_fields(handoff):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    "KvHandoff contains unknown protobuf fields for the negotiated protocol minor",
                    field="disagg.handoff",
                )
            if dp.HasField("request_id"):
                if handoff.disagg_request_id == 0:
                    if int(dp.request_id) != 0:
                        return _err(
                            EC.ERROR_CODE_HANDOFF_INVALID,
                            f"disagg.request_id ({dp.request_id}) cannot be supplied when "
                            "handoff.disagg_request_id is absent/zero",
                            field="disagg.request_id",
                        )
                elif int(dp.request_id) != int(handoff.disagg_request_id):
                    return _err(
                        EC.ERROR_CODE_HANDOFF_INVALID,
                        f"disagg.request_id ({dp.request_id}) != "
                        f"handoff.disagg_request_id ({handoff.disagg_request_id})",
                        field="disagg.request_id",
                    )
            if (
                handoff.transfer_backend
                and cap_disagg.transfer_backend
                and handoff.transfer_backend.lower() != cap_disagg.transfer_backend.lower()
                and handoff.transfer_backend.upper() != "DEFAULT"
                and cap_disagg.transfer_backend.upper() != "DEFAULT"
            ):
                return _err(
                    EC.ERROR_CODE_PEER_INCOMPATIBLE,
                    f"handoff transfer_backend {handoff.transfer_backend!r} incompatible with "
                    f"{cap_disagg.transfer_backend!r}",
                    field="disagg.handoff",
                )
            if (
                not cap_disagg.benchmark_gen_only
                and not handoff.ctx_endpoint
                and not handoff.opaque_state
            ):
                return _err(
                    EC.ERROR_CODE_HANDOFF_INVALID,
                    "handoff carries neither ctx_endpoint nor opaque_state",
                    field="disagg.handoff",
                )
            eff_style = (
                handoff.schedule_style
                if handoff.schedule_style != EC.SCHEDULE_STYLE_UNSPECIFIED
                else dp.schedule_style
            )
            if eff_style != EC.SCHEDULE_STYLE_UNSPECIFIED and int(eff_style) not in list(
                cap_disagg.schedule_styles
            ):
                style_field = (
                    "disagg.handoff"
                    if handoff.schedule_style != EC.SCHEDULE_STYLE_UNSPECIFIED
                    else "disagg.schedule_style"
                )
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"disagg schedule_style={int(eff_style)} not in CAP-15 schedule_styles",
                    field=style_field,
                )
            if (
                eff_style == EC.SCHEDULE_STYLE_GENERATION_FIRST
                and beam_width > 1
                and not cap_disagg.gen_first_first_token_logprobs
            ):
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    "beam_width > 1 with GENERATION_FIRST requires CAP-15 gen_first_first_token_logprobs",
                    field="sampling.beam_width",
                )
            if handoff.HasField("remote_tail_start") and not cap_disagg.remote_tail:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    "remote_tail handoff is not supported by this gen engine",
                    field="disagg.handoff",
                )
            if handoff.engine_state and not cap_disagg.uses_engine_state:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    "handoff.engine_state is not supported by this gen engine",
                    field="disagg.handoff",
                )
            if handoff.first_gen_logits:
                if not cap_disagg.first_gen_logits:
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                        "handoff.first_gen_logits is not supported by this gen engine",
                        field="disagg.handoff",
                    )
                for idx, logit_tensor in enumerate(handoff.first_gen_logits):
                    t_err = _validate_inline_tensor(
                        logit_tensor,
                        field="disagg.handoff",
                        label=f"handoff.first_gen_logits[{idx}]",
                    )
                    if t_err is not None:
                        return t_err
            if handoff.HasField("multimodal"):
                if not cap_disagg.multimodal_pd:
                    return _err(
                        EC.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                        "handoff.multimodal is not supported by this gen engine",
                        field="disagg.handoff",
                    )
                mm_ho = handoff.multimodal
                if len(mm_ho.positions) != len(mm_ho.lengths):
                    return _err(
                        EC.ERROR_CODE_HANDOFF_INVALID,
                        f"handoff.multimodal.positions ({len(mm_ho.positions)}) and "
                        f"lengths ({len(mm_ho.lengths)}) must have equal length",
                        field="disagg.handoff",
                    )
                if any(int(v) <= 0 for v in mm_ho.lengths):
                    return _err(
                        EC.ERROR_CODE_HANDOFF_INVALID,
                        "handoff.multimodal.lengths entries must be > 0",
                        field="disagg.handoff",
                    )
                if mm_ho.HasField("mrope_position_ids") != mm_ho.HasField("mrope_position_deltas"):
                    return _err(
                        EC.ERROR_CODE_HANDOFF_INVALID,
                        "handoff.multimodal.mrope_position_ids and mrope_position_deltas "
                        "must be set together",
                        field="disagg.handoff",
                    )
                if mm_ho.HasField("mrope_position_ids"):
                    t_err = _validate_inline_tensor(
                        mm_ho.mrope_position_ids,
                        field="disagg.handoff",
                        label="handoff.multimodal.mrope_position_ids",
                    )
                    if t_err is not None:
                        return t_err
                    t_err = _validate_inline_tensor(
                        mm_ho.mrope_position_deltas,
                        field="disagg.handoff",
                        label="handoff.multimodal.mrope_position_deltas",
                    )
                    if t_err is not None:
                        return t_err
            has_expanded = handoff.HasField("expanded_prompt_tokens") and bool(
                handoff.expanded_prompt_tokens.tokens
            )
            ho_prompt_len = (
                len(handoff.expanded_prompt_tokens.tokens)
                if has_expanded
                else len(req.prompt_tokens)
            )
            if handoff.HasField("multimodal"):
                mm_ho = handoff.multimodal
                for idx_s, (pos_raw, len_raw) in enumerate(zip(mm_ho.positions, mm_ho.lengths)):
                    pos_i = int(pos_raw)
                    len_i = int(len_raw)
                    if pos_i < 0 or pos_i + len_i > ho_prompt_len:
                        return _err(
                            EC.ERROR_CODE_HANDOFF_INVALID,
                            f"handoff.multimodal span[{idx_s}] [{pos_i}, {pos_i + len_i}) "
                            f"exceeds prompt length {ho_prompt_len}",
                            field="disagg.handoff",
                        )
            if has_expanded:
                exp_tokens = handoff.expanded_prompt_tokens.tokens
                bad_ho_tid = _validate_token_sequence_with_mm_spans(
                    exp_tokens,
                    vocab_size,
                    mm_spans=(),
                    allow_oov_mm_tokens=handoff.HasField("multimodal"),
                    allowed_oov_ids=allowed_oov_ids,
                )
                if bad_ho_tid is not None:
                    return _err(
                        EC.ERROR_CODE_HANDOFF_INVALID,
                        f"handoff.expanded_prompt_tokens id {bad_ho_tid} out of vocabulary range [0, {vocab_size})",
                        field="disagg.handoff",
                    )
            eff_ho_prompt_len = ho_prompt_len // cp_size_for_max_seq_len
            # Decode-only workers receive KV cache from the context worker and do not run
            # prefill, so only max_seq_len (not non-chunked max_num_tokens) constrains the
            # handoff prompt length (matching BaseLLM._check_arguments).
            if capabilities.HasField("model"):
                if max_seq_len > 0 and eff_ho_prompt_len >= max_seq_len:
                    return _err(
                        EC.ERROR_CODE_CONTEXT_TOO_LONG,
                        f"handoff prompt length {ho_prompt_len} (effective {eff_ho_prompt_len}) "
                        f">= max_seq_len {max_seq_len}",
                        field="disagg.handoff" if has_expanded else "prompt_tokens",
                    )
            if handoff.HasField("effective_max_tokens"):
                ho_max = int(handoff.effective_max_tokens.value)
                if ho_max < 1:
                    return _err(
                        EC.ERROR_CODE_HANDOFF_INVALID,
                        f"handoff.effective_max_tokens.value must be >= 1, got {ho_max}",
                        field="disagg.handoff",
                    )
                if max_seq_len > 0:
                    local_derived_max = max_seq_len - eff_ho_prompt_len
                    if ho_max > local_derived_max:
                        return _err(
                            EC.ERROR_CODE_PEER_INCOMPATIBLE,
                            f"handoff.effective_max_tokens ({ho_max}) exceeds local derived limit "
                            f"({local_derived_max})",
                            field="stop.max_tokens",
                        )

    # 16. OOV multimodal placeholder safety gate: PyExecutor indexes logits / token-ban
    # tables with every prompt token ID, so models that use OOV multimodal placeholder IDs
    # (>= vocab_size) cannot safely run:
    #   - prompt_logprobs on MEDIA or PREPROCESSED requests (in MEDIA mode the input processor
    #     writes OOV placeholders after admission; GENERATION_ONLY is already rejected for all
    #     models in section 10 above);
    #   - no_repeat_ngram_size > 0 on MEDIA, PREPROCESSED, or GENERATION_ONLY requests carrying
    #     handoff.multimodal (text-only GENERATION_ONLY legs are restricted to in-vocab IDs).
    if allowed_oov_ids:
        is_mm_mode = mm_mode in (
            pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
        )
        if is_mm_mode and req.HasField("output") and req.output.HasField("prompt_logprobs"):
            return _err(
                EC.ERROR_CODE_UNSUPPORTED,
                "output.prompt_logprobs is not supported on multimodal requests "
                "for models using out-of-vocabulary multimodal placeholder token IDs",
                field="output.prompt_logprobs",
            )
        handoff_has_multimodal = False
        if phase == EC.PHASE_GENERATION_ONLY:
            oov_ho, _ = _get_parsed_handoff()
            handoff_has_multimodal = oov_ho is not None and oov_ho.HasField("multimodal")
        if is_mm_mode or (phase == EC.PHASE_GENERATION_ONLY and handoff_has_multimodal):
            req_sampling_oov = req.sampling if req.HasField("sampling") else None
            if req_sampling_oov is not None and req_sampling_oov.HasField("no_repeat_ngram_size"):
                eff_no_repeat = int(req_sampling_oov.no_repeat_ngram_size)
            elif capabilities.HasField(
                "sampling"
            ) and capabilities.sampling.no_repeat_ngram_size.HasField("default_value"):
                eff_no_repeat = int(capabilities.sampling.no_repeat_ngram_size.default_value)
            else:
                eff_no_repeat = 0
            if eff_no_repeat > 0:
                return _err(
                    EC.ERROR_CODE_UNSUPPORTED,
                    f"sampling.no_repeat_ngram_size={eff_no_repeat} is not supported on "
                    "multimodal requests (or generation-only handoffs with multimodal data) "
                    "for models using out-of-vocabulary multimodal placeholder token IDs; "
                    "pass sampling.no_repeat_ngram_size=0 to override",
                    field="sampling.no_repeat_ngram_size",
                )

    return None


__all__ = [
    "CapabilitiesBuilder",
    "DEFAULT_SESSION_LIMITS",
    "UnservableGenerationDefault",
    "build_capabilities",
    "build_session_limits",
    "collect_oov_mm_placeholder_token_ids",
    "compute_tokenizer_fingerprint_pb",
    "filter_capabilities_for_minor",
    "get_unservable_generation_defaults",
    "resolve_effective_session_blob_quota",
    "validate_request",
]
