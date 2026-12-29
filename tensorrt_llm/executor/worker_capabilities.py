# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ZMQ-free worker capability and model metadata helpers shared by ZMQ and direct gRPC paths."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from tensorrt_llm._tokenizer_metadata import native_tokenizer_dir, tokenizer_metadata_source
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.logger import logger

from .tokenizer_fingerprint import compute_local_tokenizer_fingerprint

__all__ = [
    "apply_one_model_spec_dec_restrictions",
    "populate_generation_capabilities",
    "populate_worker_model_metadata",
    "populate_worker_parallel_and_kv",
    "resolve_worker_vocab_size",
]


def _positive_int(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _tighten_cap(existing: int, limit: int) -> int:
    return min(existing, limit) if existing > 0 else limit


def resolve_worker_vocab_size(worker: object) -> int | None:
    """Resolve the model vocabulary size from a worker, engine, or model object."""
    if worker is None:
        return None
    engine = getattr(worker, "engine", None)
    model = getattr(getattr(engine, "model_engine", None), "model", None)
    for size in (
        getattr(engine, "_num_embeddings", None),
        getattr(model, "embedding_bias_vocab_size", None),
        getattr(worker, "vocab_size", None),
        getattr(engine, "vocab_size", None),
        getattr(model, "vocab_size", None),
    ):
        val = _positive_int(size)
        if val > 0:
            return val
    return None


def _local_config(directory: Path | None, name: str) -> dict[str, object]:
    if directory is None:
        return {}
    try:
        data = json.loads((directory / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning(f"Cannot read {name} for GetInfo: {exc}")
        return {}
    return data if isinstance(data, dict) else {}


def _tokenizer_metadata(root: Path | None) -> dict[str, object]:
    """Resolve special tokens and count added tokens without loading remote code."""
    metadata = _local_config(root, "tokenizer_config.json")
    metadata.pop("vocab_size", None)
    serialized = _local_config(root, "tokenizer.json")
    model = serialized.get("model") or {}
    raw_vocab = model.get("vocab") if isinstance(model, dict) else None
    vocab: dict[str, object] | None = None
    if isinstance(raw_vocab, list):
        # Unigram vocabularies store token and score pairs in token ID order.
        vocab = {str(row[0]): i for i, row in enumerate(raw_vocab) if isinstance(row, list) and row}
    elif isinstance(raw_vocab, dict):
        vocab = dict(raw_vocab)
    if vocab is None:
        return metadata
    added_tokens = serialized.get("added_tokens")
    if isinstance(added_tokens, list):
        for token in added_tokens:
            if isinstance(token, dict) and "content" in token and "id" in token:
                vocab[str(token["content"])] = token["id"]
    if vocab:
        metadata["vocab_size"] = len(vocab)
    for name in ("bos_token", "eos_token", "pad_token"):
        text = metadata.get(name)
        if isinstance(text, dict):
            text = text.get("content")
        if isinstance(text, str) and text in vocab:
            metadata[f"{name}_id"] = vocab[text]
    return metadata


def _load_tekken_backend(path: Path):
    from transformers.tokenization_mistral_common import MistralCommonBackend

    try:
        return MistralCommonBackend(tokenizer_path=path)
    except (AttributeError, KeyError, TypeError) as exc:
        # The native parser indexes the JSON fields before it validates their types.
        raise ValueError(f"Invalid Tekken metadata in {path}: {exc}") from exc


def populate_worker_model_metadata(
    worker: object,
    model: object,
    caps: pb.capabilities_pb2.Capabilities,
    *,
    preserve_existing: bool = False,
) -> None:
    """Populate model metadata, engine runtime flags, and tokenizer fingerprint onto ``caps``.

    When ``preserve_existing`` is ``True`` (direct gRPC overlay mode):
    - Caller-provided ``vocab_size``, ``bos_token_id``, ``pad_token_id``, ``eos_token_ids``,
      and ``tokenizer`` are preserved if already set.
    - Worker/engine-reported ``chunked_prefill``, ``is_encoder_decoder``, and ``stream_interval``
      take precedence when present; otherwise caller values are retained.
    - ``caps.tokenizer`` is not auto-populated in overlay mode (preserving any
      caller-supplied fingerprint and avoiding model-directory file-hash
      mismatches when the worker uses a separate tokenizer directory).
    """
    args = getattr(worker, "llm_args", None)
    model_dir = getattr(worker, "_hf_model_dir", None) or getattr(worker, "hf_model_dir", None)
    model_dir = model_dir or getattr(args, "model", None)
    root = Path(model_dir) if isinstance(model_dir, (str, Path)) else None
    source = getattr(args, "tokenizer", None)
    tok_dir = (
        getattr(worker, "_tokenizer_dir", None)
        or getattr(worker, "tokenizer_dir", None)
        or getattr(args, "tokenizer_dir", None)
    )
    if not tok_dir and isinstance(source, (str, Path)) and Path(source).is_dir():
        tok_dir = source
    tok_root = Path(tok_dir) if isinstance(tok_dir, (str, Path)) and tok_dir else root
    config = _local_config(root, "config.json")
    generation = _local_config(root, "generation_config.json")
    pretrained = getattr(getattr(model, "model_config", None), "pretrained_config", None)
    if pretrained is None:
        pretrained = getattr(model, "config", None)
    if not caps.model.vocab_size:
        text_config = config.get("text_config")
        caps.model.vocab_size = (
            _positive_int(getattr(pretrained, "vocab_size", None))
            or _positive_int(config.get("vocab_size"))
            or _positive_int(getattr(getattr(pretrained, "text_config", None), "vocab_size", None))
            or _positive_int(
                text_config.get("vocab_size") if isinstance(text_config, dict) else None
            )
        )
    engine = getattr(worker, "engine", None)
    features = getattr(getattr(engine, "model_engine", None), "attn_runtime_features", None)
    engine_chunked = getattr(features, "chunked_prefill", None)
    if isinstance(engine_chunked, bool):
        caps.model.chunked_prefill = engine_chunked
    elif isinstance((args_chunked := getattr(args, "enable_chunked_prefill", None)), bool):
        caps.model.chunked_prefill = args_chunked
    elif not preserve_existing:
        caps.model.chunked_prefill = False
    enc_dec = next(
        (
            v
            for v in (
                getattr(engine, "is_encoder_decoder", None),
                getattr(pretrained, "is_encoder_decoder", None),
                config.get("is_encoder_decoder"),
            )
            if v is not None
        ),
        None,
    )
    if enc_dec is not None:
        caps.model.is_encoder_decoder = bool(enc_dec)
    elif not preserve_existing:
        caps.model.is_encoder_decoder = False
    caps.model.stream_interval = (
        _positive_int(getattr(engine, "stream_interval", None))
        or _positive_int(getattr(args, "stream_interval", None))
        or _positive_int(caps.model.stream_interval)
        or 1
    )
    tokenizer = getattr(worker, "_tokenizer", None)
    if tokenizer is None:
        tokenizer = getattr(worker, "tokenizer", None)
    if tokenizer is None and not isinstance(source, (str, Path)):
        tokenizer = source
    files_only = tokenizer is None
    native_dir = native_tokenizer_dir(tokenizer)
    tok_root = native_dir or tok_root
    if files_only:
        metadata = _tokenizer_metadata(tok_root)
        tokenizer = SimpleNamespace(
            vocab_size=metadata.get("vocab_size", 0),
            bos_token_id=metadata.get(
                "bos_token_id",
                config.get("bos_token_id", getattr(pretrained, "bos_token_id", None)),
            ),
            eos_token_id=metadata.get(
                "eos_token_id",
                config.get("eos_token_id", getattr(pretrained, "eos_token_id", None)),
            ),
            pad_token_id=metadata.get("pad_token_id"),
        )
    hf = tokenizer_metadata_source(tokenizer)
    ids = {
        name: getattr(hf, name, None) for name in ("bos_token_id", "eos_token_id", "pad_token_id")
    }
    if native_dir is not None and any(value is None for value in ids.values()):
        metadata = _tokenizer_metadata(native_dir)
        for name, value in ids.items():
            if value is None:
                ids[name] = metadata.get(name)
    for name in ("bos_token_id", "pad_token_id"):
        if caps.model.HasField(name):
            continue
        for value in (
            generation.get(name),
            config.get(name),
            getattr(pretrained, name, None),
            ids[name],
        ):
            if type(value) is int and 0 <= value < (1 << 31):
                setattr(caps.model, name, value)
                break
    if not caps.model.eos_token_ids:
        eos_ids: list[int] = []
        for src in (
            config.get("eos_token_id"),
            getattr(pretrained, "eos_token_id", None),
            generation.get("eos_token_id"),
            ids["eos_token_id"],
        ):
            values = src if isinstance(src, (list, tuple)) else [src]
            eos_ids.extend(value for value in values if type(value) is int)
        caps.model.eos_token_ids.extend(dict.fromkeys(eos_ids))
    if not preserve_existing and not caps.HasField("tokenizer"):
        try:
            if (
                files_only
                and tok_root is not None
                and (tok_root / "tekken.json").is_file()
                and not (tok_root / "tokenizer.json").is_file()
            ):
                # Infer native vocabulary only for the fingerprint. Preserve model stop IDs.
                tokenizer = _load_tekken_backend(tok_root / "tekken.json")
            fingerprint = compute_local_tokenizer_fingerprint(
                tokenizer, root, tokenizer_dir=tok_root
            )
        except (OSError, ValueError) as exc:
            logger.warning(f"Cannot read tokenizer fingerprint: {exc}")
            fingerprint = compute_local_tokenizer_fingerprint(tokenizer)
        caps.tokenizer.CopyFrom(fingerprint.to_proto())


def apply_one_model_spec_dec_restrictions(
    worker: object,
    caps: pb.capabilities_pb2.Capabilities,
) -> bool:
    """Apply one-model speculative decoding sampler restrictions to ``caps`` when active.

    Returns ``True`` iff the worker runs a one-model speculative decoding engine.
    """
    args = getattr(worker, "llm_args", None)
    spec = getattr(args, "speculative_config", None)
    mode = getattr(spec, "spec_dec_mode", None)
    use_one_engine = getattr(mode, "use_one_engine", None)
    if not (callable(use_one_engine) and use_one_engine()):
        return False

    engine = getattr(worker, "engine", None)
    sampler = getattr(engine, "sampler", None)
    get_caps = getattr(sampler, "sampling_capabilities", None)
    features = get_caps() if callable(get_caps) else None

    sampling = caps.sampling
    stop = caps.stop
    lp = caps.logprobs
    sampling.max_num_sequences = 1
    for domain in (stop.min_tokens, sampling.no_repeat_ngram_size):
        domain.Clear()
        domain.kind = pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
        domain.values.append(0)
    for domain in (sampling.top_p_decay, sampling.top_p_min, sampling.top_p_reset_ids):
        domain.Clear()
    if not (features and getattr(features, "min_p", False)):
        sampling.min_p.Clear()
        sampling.min_p.kind = pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
        sampling.min_p.values.append(0)
    edits = bool(features and getattr(features, "logit_edits", False))
    stop.bad_sequences = sampling.logit_bias.supported = edits
    if edits:
        from .._torch.speculative import logit_edits

        sampling.logit_bias.max_entries = _tighten_cap(
            int(sampling.logit_bias.max_entries), logit_edits.MAX_BIAS_TOKENS
        )
        stop.max_bad_sequences = _tighten_cap(
            int(stop.max_bad_sequences) or int(stop.max_sequences), logit_edits.MAX_BAD_WORDS
        )
        stop.max_bad_sequence_len = _tighten_cap(
            int(stop.max_bad_sequence_len) or int(stop.max_sequence_len),
            logit_edits.MAX_BAD_WORD_LEN,
        )
    else:
        sampling.logit_bias.max_entries = 0
        stop.max_bad_sequences = 0
        stop.max_bad_sequence_len = 0
    if not (features and getattr(features, "penalties", False)):
        for domain, default in (
            (sampling.repetition_penalty, 1),
            (sampling.presence_penalty, 0),
            (sampling.frequency_penalty, 0),
        ):
            domain.Clear()
            domain.kind = pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
            domain.default_value = default
    lp.prompt.Clear()
    lp.prompt.supported = False
    lp.rank = False
    del lp.modes[:]
    if features and getattr(features, "raw_logprobs", False):
        # PROCESSED requires temperature-only sampling without penalties or logit edits.
        # The wire domains cannot express this combination.
        lp.max_top_k = 0
        lp.modes.append(pb.request_pb2.LOGPROBS_MODE_RAW)
    else:
        lp.ClearField("max_top_k")
    return True


def populate_generation_capabilities(
    worker: object,
    caps: pb.capabilities_pb2.Capabilities,
    *,
    enable_prompt_logprobs: bool = True,
) -> None:
    """Declare the parameter domains for the active sampler."""
    from ..sampling_params import MAX_TOP_LOGPROBS

    engine = getattr(worker, "engine", None)
    sampling = caps.sampling
    # PyExecutor admits a parent and all its children together in get_from_waiting_queue.
    sampling.max_num_sequences = (
        _positive_int(getattr(engine, "max_num_active_requests", None)) or 1
    )
    any_value = pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    for domain in (
        sampling.temperature,
        sampling.top_k,
        sampling.top_p,
        sampling.min_p,
        sampling.seed,
        sampling.repetition_penalty,
        sampling.presence_penalty,
        sampling.frequency_penalty,
        sampling.prompt_ignore_length,
    ):
        domain.kind = any_value
    sampling.seed_scope = pb.capabilities_pb2.SEED_SCOPE_BATCH_DEPENDENT
    sampling.logit_bias.supported = True
    stop = caps.stop
    # No sampler count limit applies. A protobuf message must fit in a signed 32-bit size.
    # Each nonempty TokenSeq needs two envelope bytes, a field tag and at least one sfixed32.
    stop.max_sequences = (2**31 - 1) // 7
    stop.max_sequence_len = caps.model.max_seq_len
    stop.bad_sequences = True
    lp = caps.logprobs
    if apply_one_model_spec_dec_restrictions(worker, caps):
        return
    lp.prompt.supported = bool(enable_prompt_logprobs)
    if lp.prompt.supported:
        lp.prompt.max_top_k = MAX_TOP_LOGPROBS
        lp.prompt.cached_prefix = pb.capabilities_pb2.PROMPT_LOGPROBS_CACHED_PREFIX_BYPASS_REUSE
    for domain in (
        sampling.top_p_decay,
        sampling.top_p_min,
        sampling.top_p_reset_ids,
        sampling.no_repeat_ngram_size,
        stop.min_tokens,
    ):
        domain.kind = any_value
    lp.max_top_k = MAX_TOP_LOGPROBS
    lp.rank = True
    lp.modes.extend((pb.request_pb2.LOGPROBS_MODE_RAW, pb.request_pb2.LOGPROBS_MODE_PROCESSED))


def populate_worker_parallel_and_kv(
    worker: object,
    caps: pb.capabilities_pb2.Capabilities,
    *,
    capacity: pb.control_pb2.KvCapacityResponse | None = None,
    preserve_existing: bool = False,
) -> tuple[int, bool]:
    """Populate KV capacity and parallelism fields onto ``caps``.

    When ``preserve_existing`` is ``True``, worker-reported non-zero KV/parallel
    fields and explicit ``enable_attention_dp`` flags overwrite caller values, while
    unreported fields retain caller-provided values instead of being zeroed.
    """
    engine = getattr(worker, "engine", None)
    args = getattr(worker, "llm_args", None)
    mapping = getattr(worker, "mapping", None)
    parallel = getattr(args, "parallel_config", None)

    if capacity is not None:
        if capacity.tokens_per_block or not preserve_existing:
            caps.kv.tokens_per_block = int(capacity.tokens_per_block)
        if capacity.max_blocks or not preserve_existing:
            caps.kv.total_blocks = int(capacity.max_blocks)
        if capacity.host_blocks or not preserve_existing:
            caps.kv.host_blocks = int(capacity.host_blocks)

    adp_enabled = bool(
        getattr(mapping, "enable_attention_dp", False)
        or getattr(parallel, "enable_attention_dp", False)
        or getattr(engine, "enable_attention_dp", False)
    )
    tp_size = (
        _positive_int(getattr(mapping, "tp_size", None))
        or _positive_int(getattr(parallel, "tp_size", None))
        or 0
    )
    pp_size = (
        _positive_int(getattr(mapping, "pp_size", None))
        or _positive_int(getattr(parallel, "pp_size", None))
        or 0
    )
    cp_size = (
        _positive_int(getattr(mapping, "cp_size", None))
        or _positive_int(getattr(parallel, "cp_size", None))
        or 0
    )
    ep_size = (
        _positive_int(getattr(mapping, "moe_ep_size", None))
        or _positive_int(getattr(parallel, "moe_ep_size", None))
        or _positive_int(getattr(parallel, "moe_expert_parallel_size", None))
        or 0
    )
    if tp_size > 0 or not preserve_existing:
        caps.parallel.tp = tp_size
    if pp_size > 0 or not preserve_existing:
        caps.parallel.pp = pp_size
    if cp_size > 0 or not preserve_existing:
        caps.parallel.cp = cp_size
    if ep_size > 0 or not preserve_existing:
        caps.parallel.ep = ep_size
    adp_sources = [
        val
        for obj in (mapping, parallel, engine)
        if (val := getattr(obj, "enable_attention_dp", None)) is not None
    ]
    if adp_sources:
        caps.parallel.attention_dp_enabled = any(bool(v) for v in adp_sources)
    elif not preserve_existing:
        caps.parallel.attention_dp_enabled = False
    return tp_size, adp_enabled
