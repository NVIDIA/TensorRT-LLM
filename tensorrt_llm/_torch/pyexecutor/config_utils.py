# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import os
from collections.abc import Mapping as AbcMapping
from typing import (TYPE_CHECKING, Any, List, Optional, Protocol, Sequence,
                    TypeGuard, Union)

import torch
import transformers

from tensorrt_llm._torch.configs.nemotron_shortcut import (
    NemotronShortcutConfig, NemotronShortcutTextConfig)
from tensorrt_llm._utils import normalize_disagg_role, str_dtype_to_torch
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import (CacheTransceiverConfig,
                                          SparseAttentionConfig,
                                          is_speculators_dspark_config,
                                          translate_speculators_dspark_config)
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import (DecodingBaseConfig,
                                              MiniMaxM3SparseAttentionConfig,
                                              TorchLlmArgs)
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig


class _NamedLayerType(Protocol):
    name: str


_LayerType = Union[str, _NamedLayerType]


def configured_disagg_role(llm_args: "TorchLlmArgs | None") -> str | None:
    """Resolve an explicit worker role from argument overrides before the environment."""
    overrides = getattr(llm_args, "env_overrides", None)
    role = (overrides or {}).get("TRTLLM_DISAGG_ROLE")
    if role is None:
        role = os.environ.get("TRTLLM_DISAGG_ROLE")
    return normalize_disagg_role(role)


def disagg_role(llm_args: "TorchLlmArgs | None") -> str:
    """Default to generation when the worker has no recognized role."""
    return configured_disagg_role(llm_args) or "generation"


def resolve_cache_transceiver_config(
        cache_transceiver_config: Optional[CacheTransceiverConfig]) -> None:
    """Resolve defaults and validate runtime-independent configuration."""
    if cache_transceiver_config is None or cache_transceiver_config.backend is None:
        return

    # Paths that skip model defaults treat "auto" as the C++ runtime.
    if cache_transceiver_config.transceiver_runtime == "auto":
        cache_transceiver_config.transceiver_runtime = None

    # Keep "DEFAULT" on the config until in-flight-cancel validation runs.
    effective_backend = cache_transceiver_config.backend
    if effective_backend == "DEFAULT":
        effective_backend, _ = cache_transceiver_config._resolve_default_backend(
        )

    runtime = cache_transceiver_config.transceiver_runtime
    enable_pipelined_transfer = cache_transceiver_config.enable_pipelined_transfer
    if runtime is None and enable_pipelined_transfer:
        if effective_backend != "NIXL":
            raise ValueError(
                f"enable_pipelined_transfer is set but backend "
                f"'{effective_backend}' requires the C++ "
                f"transceiver, which does not support pipelined transfer. Use NIXL backend to "
                f"enable pipelined transfer.")
        logger.warning(
            "enable_pipelined_transfer is set; auto-selecting the Python "
            "transceiver instead of the C++ transceiver to enable "
            "pipelined KV cache transfer. "
            "Set transceiver_runtime='CPP' and "
            "kv_cache_config.use_kv_cache_manager_v2=False to select C++ "
            "with a model that supports V1; disable pipelined transfer too.")
        cache_transceiver_config.transceiver_runtime = "PYTHON"
    elif runtime == "CPP" and enable_pipelined_transfer:
        raise ValueError(
            "enable_pipelined_transfer is set but transceiver_runtime='CPP' "
            "explicitly disables Python auto-selection. Use transceiver_runtime='PYTHON' to enable pipelined transfer."
        )

    if (cache_transceiver_config.transceiver_runtime == "PYTHON"
            and effective_backend != "NIXL"):
        raise ValueError(
            f"Python transceiver currently only supports NIXL backend, "
            f"got {effective_backend}. "
            "Please use transceiver_runtime='CPP' with "
            "kv_cache_config.use_kv_cache_manager_v2=False for MPI, UCX, "
            "or MOONCAKE backends, with a model that supports V1.")


def uses_vswa_kv_cache_layout(
        max_attention_windows: Optional[Sequence[Optional[int]]]) -> bool:
    """Return whether windows require a variable-window KV cache layout.

    Recurrent-state cache sentinels are negative and do not represent
    attention windows, so hybrid linear-attention layouts are not VSWA.
    """
    return (max_attention_windows is not None
            and len(set(max_attention_windows)) > 1
            and all(window is None or window > 0
                    for window in max_attention_windows))


def _is_sliding_attention_layer(layer_type: _LayerType) -> bool:
    """Return whether a config layer type denotes sliding attention."""
    layer_type_name = getattr(layer_type, "name", str(layer_type)).lower()
    return "sliding" in layer_type_name


def get_layer_attention_window(
    config: object,
    layer_idx: int,
) -> Optional[int]:
    """Return the active sliding window for one layer, or ``None``.

    An explicit ``use_sliding_window=False`` disables sliding attention.
    Otherwise, infer it from ``sliding_window`` and ``layer_types`` so legacy
    configs that omit the flag continue to work. Qwen2-style configs that omit
    ``layer_types`` use ``max_window_layers`` as the first sliding-layer index.
    """
    use_sliding_window = getattr(config, "use_sliding_window", None)
    if use_sliding_window is False:
        return None

    sliding_window = getattr(config, "sliding_window", None)
    if isinstance(sliding_window, (list, tuple)):
        raise NotImplementedError(
            "Attention-window derivation assumes a single sliding-window "
            f"size, got multiple: {sliding_window}")
    if sliding_window is None:
        if use_sliding_window is True:
            raise ValueError(
                "use_sliding_window=True requires a positive integer "
                "sliding_window.")
        return None

    layer_types = getattr(config, "layer_types", None)
    if layer_types:
        layer_type = layer_types[layer_idx % len(layer_types)]
        if not _is_sliding_attention_layer(layer_type):
            return None
    else:
        max_window_layers = getattr(config, "max_window_layers", None)
        if (isinstance(max_window_layers, int)
                and not isinstance(max_window_layers, bool)
                and layer_idx < max_window_layers):
            return None

    if (not isinstance(sliding_window, int) or isinstance(sliding_window, bool)
            or sliding_window <= 0):
        raise ValueError(
            "Sliding attention requires a positive integer sliding_window.")
    return sliding_window


def dflash_attention_mask_args(
        config, layer_idx: int, *, is_dflash2: bool, uses_lilicorr: bool,
        sliding_layers_causal: bool) -> tuple[bool, tuple[int, int]]:
    """Resolve the configured draft block mask without constructing a model."""
    layer_types = getattr(config, "layer_types", None)
    is_sliding_layer = False
    if layer_types:
        layer_type = layer_types[layer_idx % len(layer_types)]
        is_sliding_layer = _is_sliding_attention_layer(layer_type)

    sliding_window = get_layer_attention_window(config, layer_idx)
    is_sliding_layer = is_sliding_layer or sliding_window is not None

    # LiLiCorr uses non-causal block attention with symmetric sliding windows.
    # DFlash 2 honors explicit is_causal metadata when present; otherwise,
    # causality follows the layer-type default.
    explicit_causal = getattr(config, "is_causal", None) if is_dflash2 else None
    if uses_lilicorr:
        causal = False
    elif explicit_causal is not None:
        causal = bool(explicit_causal)
    elif not is_sliding_layer:
        return False, (-1, -1)
    else:
        causal = sliding_layers_causal or sliding_window is not None

    if sliding_window is None:
        # Legacy drafters without an explicit window preserve their prior
        # non-windowed behavior.
        return causal, (-1, -1)
    # FlashAttention's bounds are inclusive: W tokens are current + W-1 left.
    # A non-causal sliding layer windows both sides, matching the HF flash
    # path these drafters are trained under (see dspark_layer_window_size).
    if not causal:
        return False, (sliding_window - 1, sliding_window - 1)
    return True, (sliding_window - 1, 0)


def dflash_fp8_window_refusal(layers) -> Optional[str]:
    """The FP8 read kernel supports symmetric, non-causal, finite windows only."""
    for layer_idx, (causal, (window_left, window_right)) in enumerate(layers):
        if causal or window_left < 0 or window_left != window_right:
            return (
                f"draft layer {layer_idx} is not a non-causal windowed layer (causal={causal}, "
                f"window={window_left},{window_right})")
    return None


def dflash_checkpoint_fp8_window_refusal(config) -> Optional[str]:
    """Preflight a Beam DFlash2 drafter with the same mask rules as its worker."""
    from tensorrt_llm.llmapi.llm_args import is_lilicorr_checkpoint

    options = config.dflash_config
    arches = getattr(config, "architectures", None) or []
    layers = getattr(config, "num_hidden_layers", None)
    if type(layers) is not int or layers < 1:
        return "FP8 draft KV needs a positive num_hidden_layers"
    swa_windows = dflash_swa_windows(config, options)
    windows = []
    for i, swa in enumerate(swa_windows):
        causal, window = dflash_attention_mask_args(
            config,
            i,
            is_dflash2=True,
            uses_lilicorr=is_lilicorr_checkpoint(arches, options),
            sliding_layers_causal=any("Laguna" in arch for arch in arches),
        )
        windows.append((causal, window if swa == (-1, -1) else swa))
    return dflash_fp8_window_refusal(windows)


def dflash_swa_windows(config, options):
    """Resolve the optional symmetric window overlay once per draft layer."""
    use_swa = bool(options.get("use_swa", False))
    size = int(options.get("swa_window_size") or 0)
    if use_swa and size < 1:
        raise ValueError(
            f"DFlash drafter sets use_swa but swa_window_size={size} is invalid."
        )
    return [
        dspark_layer_window_size(use_swa, size,
                                 getattr(config, "layer_types", None), i)
        for i in range(getattr(config, "num_hidden_layers", 0))
    ]


def dspark_layer_window_size(use_swa: bool, swa_window: int,
                             layer_types: Optional[Sequence[_LayerType]],
                             layer_idx: int) -> tuple[int, int]:
    """flash-attn ``window_size`` for one draft layer of the block decode.

    Sliding-window block decode was introduced by the DSpark drafters
    (deepseek-ai/DeepSpec) -- hence the name -- but it is an attention
    configuration, not part of the DSpark head set, so it stays in the DFlash
    base: the block decode below indexes the resolved windows directly and must
    not depend on a subclass-only attribute.

    Those drafters run the draft block through HF attention with
    ``sliding_window`` set on 'sliding_attention' layers and is_causal=False.
    HF's flash path (transformers/modeling_flash_attention_utils.py) translates
    that to ``window_size = (sliding_window - 1, sliding_window - 1)``, i.e.
    each query attends keys within ``swa_window - 1`` KV-index distance on both
    sides. In the DFlash pool layout KV index == token position, so this limits
    draft queries to the most recent ``swa_window`` context tokens plus the
    (nearby) draft block. Full-attention layers and drafters that do not enable
    the window keep flash-attn's default ``(-1, -1)`` (no window).

    A drafter that sets `use_swa` but declares no sliding layer is windowed on
    every layer: some DFlash 2 drafters are exported with all `full_attention`
    layer types and the window only in `dflash_config`, and other serving
    stacks window every layer of such a drafter. The per-layer filter applies
    only when the layer types tell sliding layers from full ones, and it reads
    them with `_is_sliding_attention_layer`, as the attention mask does.
    """
    if not use_swa:
        return (-1, -1)
    any_sliding = layer_types is not None and any(
        _is_sliding_attention_layer(layer_type) for layer_type in layer_types)
    if (any_sliding and layer_idx < len(layer_types)
            and not _is_sliding_attention_layer(layer_types[layer_idx])):
        return (-1, -1)
    return (swa_window - 1, swa_window - 1)


def is_nemotron_shortcut(config):
    model_type = getattr(config, "model_type", None)
    return model_type in (NemotronShortcutConfig.model_type,
                          NemotronShortcutTextConfig.model_type)


def get_nemotron_shortcut_layer_masks(config):
    """The two cache masks exclude plain MLP blocks."""
    text = getattr(config, "text_config", None) or config
    return ([kind == "full_attention" for kind in text.layer_types],
            [kind == "linear_attention" for kind in text.layer_types])


def is_kimi_linear(config):
    """True for Kimi K3 ("kimi_linear") hybrid KDA + MLA text models.

    Handles both the flattened text config (model_type "kimi_linear") and the
    composite VLM config (model_type "kimi_k3" or "kimi_k31" with a nested
    text_config).
    """
    model_type = getattr(config, "model_type", None)
    if model_type == "kimi_linear":
        return getattr(config, "linear_attn_config", None) is not None
    if model_type in ("kimi_k3", "kimi_k31"):
        text_config = getattr(config, "text_config", None)
        return text_config is not None and is_kimi_linear(text_config)
    return False


def unwrap_kimi_text_config(config):
    """Return the flattened Kimi text config.

    ``is_kimi_linear`` accepts both the flattened text config and the
    composite "kimi_k3" / "kimi_k31" config with a nested ``text_config``;
    consumers read text-level fields (``linear_attn_config``,
    ``num_hidden_layers``, ...), so they must unwrap the composite form first.
    """
    if getattr(config, "model_type", None) in ("kimi_k3", "kimi_k31"):
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            return text_config
    return config


def get_kimi_linear_layer_masks(config):
    """Return (full_attention_layer_mask, kda_layer_mask) for Kimi K3.

    The config's ``linear_attn_config`` carries 1-indexed ``kda_layers`` and
    ``full_attn_layers`` lists; every decoder layer must be exactly one of
    the two.
    """
    config = unwrap_kimi_text_config(config)
    lin = config.linear_attn_config
    kda_layers = set(lin["kda_layers"])
    full_attn_layers = set(lin["full_attn_layers"])
    full_mask, kda_mask = [], []
    for layer_idx in range(config.num_hidden_layers):
        is_kda = (layer_idx + 1) in kda_layers
        is_full = (layer_idx + 1) in full_attn_layers
        if is_kda == is_full:
            raise ValueError(
                f"Kimi K3 layer {layer_idx} (1-indexed {layer_idx + 1}) must "
                f"be exactly one of KDA / full attention; got is_kda={is_kda} "
                f"is_full={is_full}")
        kda_mask.append(is_kda)
        full_mask.append(is_full)
    return full_mask, kda_mask


def is_glm5_next(config: transformers.PretrainedConfig) -> bool:
    """True for GLM-5.3-Flash ("glm5_next") hybrid KDA + sparse-MLA text models.

    Handles both the flattened text config (model_type "glm5_next_text") and
    the composite VLM config (model_type "glm5_next" with a nested
    text_config).
    """
    return getattr(config, "model_type",
                   None) in ("glm5_next", "glm5_next_text")


def unwrap_glm5_next_text_config(
        config: transformers.PretrainedConfig) -> transformers.PretrainedConfig:
    """Return the flattened GLM-5.3-Flash text config.

    ``is_glm5_next`` accepts both the flattened text config and the composite
    "glm5_next" config with a nested ``text_config``; consumers read
    text-level fields (``layer_types``, ``linear_attn_config``,
    ``kv_lora_rank``, ...), so they must unwrap the composite form first.
    """
    if getattr(config, "model_type", None) == "glm5_next":
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            return text_config
    return config


def get_glm5_next_layer_masks(
        config: transformers.PretrainedConfig) -> tuple[list[bool], list[bool]]:
    """Return (full_attention_layer_mask, kda_layer_mask) for GLM-5.3-Flash.

    The text config's literal ``layer_types`` list names every decoder layer
    as exactly one of ``linear_attention`` (KDA) or
    ``deepseek_sparse_attention`` (sparse MLA + indexer); 34 + 11 on the real
    checkpoint.
    """
    config = unwrap_glm5_next_text_config(config)
    if (getattr(config, "layer_types", None) is None
            or len(config.layer_types) != config.num_hidden_layers):
        raise ValueError(
            "glm5_next layer_types must contain num_hidden_layers entries")
    full_mask, kda_mask = [], []
    for layer_idx, layer_type in enumerate(config.layer_types):
        is_kda = layer_type == "linear_attention"
        is_full = layer_type == "deepseek_sparse_attention"
        if is_kda == is_full:
            raise ValueError(
                f"glm5_next layer {layer_idx} must be exactly one of "
                f"linear_attention / deepseek_sparse_attention; got "
                f"{layer_type!r}")
        kda_mask.append(is_kda)
        full_mask.append(is_full)
    return full_mask, kda_mask


def _coerce_torch_dtype(dtype):
    """Normalize dtype values from HF configs into torch dtype objects.

    HF configs may store dtype fields as torch dtypes, strings, or the sentinel
    value "auto". Returning None for "auto" lets the caller keep its normal
    fallback path instead of treating "auto" as a concrete dtype.
    """
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype == "auto":
        return None
    if isinstance(dtype, str):
        return str_dtype_to_torch(dtype)
    return dtype


def resolve_hf_torch_dtype(config):
    """Return the model's regular tensor dtype from common HF config fields.

    Transformers has used both dtype and torch_dtype across versions and model
    families. This helper checks both names and coerces whichever one is present
    into the form expected by TRT-LLM runtime code. An "auto" value in any
    field is treated the same as missing, so scanning continues to the next
    field instead of stopping with None.
    """
    for attr in ("dtype", "torch_dtype"):
        coerced = _coerce_torch_dtype(getattr(config, attr, None))
        if coerced is not None:
            return coerced
    return None


def resolve_ssm_cache_dtype(config: Any,
                            *,
                            text_config: Any = None) -> Optional[torch.dtype]:
    """Return the dtype to use for hybrid SSM-style state cache allocations.

    Covers all recurrent-state hybrids (Mamba SSM, Qwen3.5 GDN linear
    attention); the "mamba" in the config field name is historical.
    Qwen3.5-style configs may store the field on the top-level config or the
    nested text_config. Wrappers using another field pass their selected
    text config. An "auto" value is treated the same as missing.

    Only the explicit mamba_ssm_cache_dtype field is honored here. The
    checkpoint's mamba_ssm_dtype field expresses the SSM *compute* dtype
    intent, not the cache dtype: honoring it for cache allocation silently
    switches Qwen3.5 GDN state caches to fp32, which disables the FlashInfer
    bf16-state decode kernel and doubles state memory traffic (~20% serving
    throughput loss). Users can opt in explicitly via
    kv_cache_config.mamba_ssm_cache_dtype.
    """
    if text_config is None:
        text_config = getattr(config, "text_config", None)
    for candidate_config in (config, text_config):
        coerced = _coerce_torch_dtype(
            getattr(candidate_config, "mamba_ssm_cache_dtype", None))
        if coerced is not None:
            return coerced
    return None


def resolve_mamba_ssm_cache_dtype(
        pretrained_config: Any,
        requested_dtype: Optional[torch.dtype],
        stochastic_rounding: bool = False) -> Optional[torch.dtype]:
    """Keep an explicit request when the model defers. Only auto reads checkpoint defaults."""
    from ..models.modeling_utils import resolve_recurrent_state_dtype

    dtype = resolve_recurrent_state_dtype(pretrained_config, requested_dtype,
                                          stochastic_rounding)
    return (dtype or resolve_ssm_cache_dtype(pretrained_config)
            or resolve_hf_torch_dtype(pretrained_config))


def resolve_auto_ssm_cache_dtype(config, fallback):
    """Resolve the model's automatic recurrent-state dtype."""
    return resolve_mamba_ssm_cache_dtype(config, None) or fallback


def resolve_vocab_size(config) -> Optional[int]:
    """Return the language model's vocabulary size, or None if absent.

    Multimodal wrappers keep the language model's fields on a nested config
    and leave ``vocab_size`` unset at the top level, so reading
    ``config.vocab_size`` on them yields None. The nested attribute name
    differs per family: ``llm_config`` for Nemotron-H Omni, ``text_config``
    for the Kimi K3 / Qwen composite configs, ``language_config`` for
    HyperCLOVAX, which holds a plain dict rather than a config object.

    The top-level read comes first because a composite config may carry both
    a top-level ``vocab_size`` and a nested one; the top-level value is what
    the cache key generator has always been given, and lowering it would let
    synthetic multimodal ids collide with real token ids.
    """
    vocab_size = getattr(config, "vocab_size", None)
    if vocab_size is not None:
        return vocab_size
    # ``get_text_config`` covers ``text_config``, ``text_encoder``, ``decoder``
    # and ``generator``, plus per-model overrides that install their own. It
    # does not know ``llm_config`` or ``language_config``, so the loop below
    # stays. Not every config here is an HF one, hence the callable check.
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        vocab_size = getattr(get_text_config(), "vocab_size", None)
        if vocab_size is not None:
            return vocab_size
    for attr in ("llm_config", "text_config", "language_config"):
        inner = getattr(config, attr, None)
        if inner is None:
            continue
        if isinstance(inner, AbcMapping):
            vocab_size = inner.get("vocab_size")
        else:
            vocab_size = getattr(inner, "vocab_size", None)
        if vocab_size is not None:
            return vocab_size
    return None


def is_nemotron_hybrid(config):
    if hasattr(config, "hybrid_override_pattern"
               ) and config.hybrid_override_pattern is not None and len(
                   config.hybrid_override_pattern) > 0:
        return True
    return False


def is_mla(config):
    if getattr(config, "kv_lora_rank", None) and getattr(
            config, "qk_rope_head_dim", None):
        return True
    return False


def supports_fp4_mla_attention(model_config: "ModelConfig") -> bool:
    """Whether the model uses the dedicated dense TRTLLM FP4 MLA path.

    Hybrid linear-attention models (Kimi K3) compose the FP4 MLA cache layout
    with their recurrent-state lifecycle in ``KimiK3HybridCacheManager``.
    """
    return (is_mla(model_config.pretrained_config)
            and model_config.attn_backend == "TRTLLM"
            and model_config.sparse_attention_config is None)


def uses_fp4_mla_attention(model_config: "ModelConfig") -> bool:
    """Use the resolved quantization, never the requested cache dtype."""
    quant_config = getattr(model_config, "quant_config", None)
    return (quant_config is not None
            and quant_config.quant_mode.has_fp4_kv_cache()
            and supports_fp4_mla_attention(model_config))


def is_minimax_m3(
    sparse_attention_config: Optional[SparseAttentionConfig]
) -> TypeGuard["MiniMaxM3SparseAttentionConfig"]:
    """True when the sparse attention config selects the MiniMax-M3 algorithm."""
    return sparse_attention_config is not None and sparse_attention_config.algorithm == "minimax_m3"


def is_decode_only(
        sparse_attention_config: Optional[SparseAttentionConfig]) -> bool:
    """True when the sparse attention config restricts the worker to decode.

    Sparse KV cache offload keeps attention history in host memory and admits
    one query token per request per step, so an offloading worker serves the
    decode phase of disaggregated serving and never runs a context batch.
    """
    return (sparse_attention_config is not None and
            sparse_attention_config.get_kv_cache_offload_config() is not None)


def is_qwen3_next(config):
    return hasattr(
        config, 'architectures'
    ) and config.architectures is not None and config.architectures[
        0] == 'Qwen3NextForCausalLM'


def is_qwen3_5(config):
    """True when config was loaded for a Qwen3.5 text checkpoint (MoE or dense)."""
    _QWEN3_5_ARCHS = {
        'Qwen3_5MoeForCausalLM',
        'Qwen3_5ForCausalLM',
    }
    return hasattr(
        config, 'architectures'
    ) and config.architectures is not None and config.architectures[
        0] in _QWEN3_5_ARCHS


def is_qwen3_hybrid(config):
    """True for any Qwen3 hybrid (linear-attention + full-attention) model.

    Both Qwen3Next and Qwen3.5 use the same hybrid layer layout and share
    cache-manager routing (MambaHybridCacheManager) and layer-type derivation.
    """
    return is_qwen3_next(config) or is_qwen3_5(config)


def is_qwen4_exp(config: transformers.PretrainedConfig) -> bool:
    """Return whether this is a Qwen4-Exp text or composite config."""
    architectures = getattr(config, "architectures", None)
    return bool(architectures) and architectures[0] in {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }


def get_qwen3_hybrid_layer_types(config):
    """Return per-layer type list for a Qwen3 hybrid model.

    Accepts either an explicit layer_types list from the config, or derives
    one from full_attention_interval (every Nth layer is full attention,
    all others are linear attention).
    """
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None:
        if len(layer_types) != config.num_hidden_layers:
            raise ValueError(
                f"Expected {config.num_hidden_layers} layer types for "
                f"{config.architectures[0]}, got {len(layer_types)}")
        for layer_type in layer_types:
            if layer_type not in {"full_attention", "linear_attention"}:
                raise ValueError(
                    f"Unsupported Qwen3 hybrid layer type: {layer_type}")
        return layer_types

    full_attention_interval = getattr(config, "full_attention_interval", None)
    if not isinstance(full_attention_interval,
                      int) or full_attention_interval <= 0:
        raise ValueError(
            "Qwen3 hybrid configs must define either layer_types or a valid "
            "full_attention_interval")

    return [
        "linear_attention" if i %
        full_attention_interval != full_attention_interval -
        1 else "full_attention" for i in range(config.num_hidden_layers)
    ]


def get_qwen3_hybrid_layer_masks(config):
    layer_types = get_qwen3_hybrid_layer_types(config)
    layer_mask = [layer_type == "full_attention" for layer_type in layer_types]
    mamba_layer_mask = [
        layer_type == "linear_attention" for layer_type in layer_types
    ]
    return layer_mask, mamba_layer_mask


def kv_cache_tp_size(mapping: "Mapping") -> int:
    """Return the number of ranks across which the mapping splits KV heads."""
    if mapping.enable_attention_dp:
        return 1
    if mapping.has_cp_ulysses():
        return mapping.attn_tp_size
    return mapping.tp_size


def kv_cache_head_widths(mapping: "Mapping",
                         head_dim: int,
                         num_kv_heads: int | Sequence[int],
                         local_layer_ids: Sequence[int],
                         *,
                         round_up: bool = False) -> list[int]:
    """Return the key or value width for each layer on this pipeline stage.

    Args:
        mapping: Parallel layout of the cache.
        head_dim: Number of elements per head.
        num_kv_heads: Global head count or one count per layer.
        local_layer_ids: Global indices of the layers on this stage.
        round_up: Round up scalar head counts for separate draft pools.
            Otherwise, ordinary TP uses the average width divided by TP.
    """
    tp = kv_cache_tp_size(mapping)
    if isinstance(num_kv_heads, int):
        if round_up or mapping.has_cp_ulysses():
            width = head_dim * ((num_kv_heads + tp - 1) // tp)
        else:
            width = head_dim * num_kv_heads // tp
    elif mapping.has_cp_ulysses():
        return [
            head_dim * ((num_kv_heads[i] + tp - 1) // tp)
            for i in local_layer_ids
        ]
    else:
        width = int(head_dim * (sum(num_kv_heads) / len(num_kv_heads)) // tp)
    return [width] * len(local_layer_ids)


def mamba_effective_tp_size(mapping: "Mapping") -> int:
    """TP degree for sizing per-rank mamba/KDA state (budgeting AND allocation).

    Attention-DP replicates the state; helix repurposes CP ranks as plain TP
    for recurrent-state layers, and under helix + attention-DP at tp_size 1
    (Kimi K3 helix_a2a) the CP group still shares every request, so the state
    stays head-sharded across it. Must match the runtime pool construction
    (mamba_cache_manager) or the budget split withholds unsharded-state bytes
    the allocator never uses (observed: 27.2 GiB/rank mis-withheld on a
    helix16 gen worker whose real pool is 1/16-sharded).
    With helix + attention-DP, group-local TP also shards the state across
    the CP group when tp_size > 1. Ulysses CP shards it over its TP x CP ranks.
    """
    if mapping.has_cp_helix():
        if mapping.enable_attention_dp:
            if mapping.tp_size == 1 or mapping.helix_adp_local_tp:
                return mapping.cp_size
            return 1
        return mapping.tp_size * mapping.cp_size
    if mapping.enable_attention_dp:
        return 1
    if mapping.has_cp_ulysses():
        return mapping.attn_tp_size
    return mapping.tp_size


@dataclasses.dataclass
class MambaKVCacheParams:
    """Normalized mamba-related inputs for kv_cache_manager_cls.

    Field naming is consistent across the Nemotron-hybrid and Qwen3-hybrid
    families so call sites don't special-case per family.
    """
    # Mamba / linear-attention state dimensions
    state_size: int  # ssm_state_size      | linear_key_head_dim
    conv_kernel: int  # conv_kernel         | linear_conv_kernel_dim
    num_heads: int  # mamba_num_heads     | linear_num_value_heads
    n_groups: int  # n_groups            | linear_num_key_heads
    head_dim: int  # mamba_head_dim      | linear_value_head_dim

    # Target-layer masks and counts. Appended MTP/draft layers need only a
    # count because every draft layer is full attention.
    mamba_layer_mask: List[bool]
    target_full_attention_layer_mask: List[bool]
    num_mamba_layers: int
    num_draft_layers: int

    # Dtypes
    dtype: torch.dtype  # config.torch_dtype
    mamba_ssm_cache_dtype: Optional[
        torch.dtype]  # quant_config.mamba_ssm_cache_dtype
    ssm_state_encoding: Optional[str] = None
    ssm_state_storage_shape: Optional[tuple[int, int]] = None

    def __post_init__(self) -> None:
        if self.ssm_state_encoding is not None and not self.ssm_state_encoding:
            raise ValueError(
                "ssm_state_encoding must be a non-empty string or None")
        if self.ssm_state_storage_shape is not None:
            if (len(self.ssm_state_storage_shape) != 2
                    or any(d <= 0 for d in self.ssm_state_storage_shape)):
                raise ValueError(
                    "ssm_state_storage_shape must be two positive dimensions")
            if self.ssm_state_encoding is None:
                raise ValueError(
                    "ssm_state_storage_shape requires ssm_state_encoding")

    def get_layer_masks(
        self,
        *,
        is_draft: bool = False,
        use_separate_draft_kv_cache: bool = False,
    ) -> tuple[List[bool], List[bool]]:
        """Return Mamba and attention masks for one cache manager.

        Target masks use target-model layer indices. Appended one-model draft
        layers use indices immediately following the target layers, so a
        draft-only manager receives target-sized false prefixes. A combined
        manager receives the concatenated target and draft layouts.
        """
        from tensorrt_llm._torch.recurrent_state_spec import \
            build_mamba_layer_masks

        return build_mamba_layer_masks(
            self.mamba_layer_mask,
            self.target_full_attention_layer_mask,
            self.num_draft_layers,
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )

    def get_states_bytes_per_layer(self, mapping: Any) -> int:
        """Return the total bytes of Mamba state per layer, used for budgeting."""
        tp_size = mamba_effective_tp_size(mapping)
        d_inner = self.head_dim * self.num_heads
        conv_dim = (d_inner + 2 * self.n_groups * self.state_size) // tp_size
        nheads = self.num_heads // tp_size

        conv_dtype = self.dtype
        ssm_dtype = (self.mamba_ssm_cache_dtype
                     if self.mamba_ssm_cache_dtype is not None else self.dtype)
        conv_bytes = conv_dim * (self.conv_kernel - 1) * conv_dtype.itemsize
        rows, columns = (self.ssm_state_storage_shape
                         if self.ssm_state_storage_shape is not None else
                         (self.head_dim, self.state_size))
        ssm_bytes = nheads * rows * columns * ssm_dtype.itemsize
        state_bytes_per_layer = conv_bytes + ssm_bytes
        return state_bytes_per_layer


def extract_mamba_kv_cache_params(
        config: Any,
        spec_config: Optional["DecodingBaseConfig"] = None,
        quant_config: Optional["QuantConfig"] = None) -> MambaKVCacheParams:
    """Return the cache geometry that the model class declares."""
    # Imported lazily: both modules import this one.
    from ..models.modeling_utils import (get_model_config_recurrent_state_spec,
                                         resolve_model_class,
                                         resolve_recurrent_state_spec)
    from ..recurrent_state_spec import mamba_params_from_recurrent_state_spec

    if hasattr(config, "pretrained_config"):
        pretrained_config = config.pretrained_config
        spec = get_model_config_recurrent_state_spec(config,
                                                     quant_config=quant_config)
    else:
        pretrained_config = config
        spec = resolve_recurrent_state_spec(pretrained_config,
                                            quant_config=quant_config)
    if spec is None:
        if resolve_model_class(pretrained_config) is None:
            raise ValueError(
                f"No model class is registered for {type(pretrained_config).__name__} "
                f"with architectures={getattr(pretrained_config, 'architectures', None)!r}; "
                "no Modeling V2 recurrent-state declaration is available")
        raise ValueError(
            f"{type(pretrained_config).__name__} is not a supported hybrid Mamba config"
        )
    num_draft_layers = 0
    if spec_config is not None:
        from ..speculative.utils import get_num_spec_layers
        num_draft_layers = get_num_spec_layers(spec_config) or 0
    return mamba_params_from_recurrent_state_spec(
        spec, num_draft_layers=num_draft_layers)


def build_mamba_kv_cache_params(config,
                                *,
                                state_size,
                                conv_kernel,
                                num_heads,
                                n_groups,
                                head_dim,
                                mamba_mask,
                                target_full_attn_mask,
                                spec_config=None,
                                quant_config=None) -> MambaKVCacheParams:
    """Normalize dtype and draft layout after model-owned geometry extraction."""
    num_draft_layers = 0
    if spec_config is not None:
        # Imported lazily to avoid a circular dependency between
        # config_utils and tensorrt_llm._torch.speculative.
        from ..speculative.utils import get_num_spec_layers
        num_draft_layers = get_num_spec_layers(spec_config) or 0

    mamba_ssm_cache_dtype = None
    if quant_config is not None:
        mamba_ssm_cache_dtype = _coerce_torch_dtype(
            quant_config.mamba_ssm_cache_dtype)
    mamba_ssm_cache_dtype = resolve_mamba_ssm_cache_dtype(
        config,
        mamba_ssm_cache_dtype,
        stochastic_rounding=getattr(quant_config,
                                    "mamba_ssm_stochastic_rounding",
                                    False)) or torch.bfloat16

    return MambaKVCacheParams(
        state_size=state_size,
        conv_kernel=conv_kernel,
        num_heads=num_heads,
        n_groups=n_groups,
        head_dim=head_dim,
        mamba_layer_mask=mamba_mask,
        target_full_attention_layer_mask=target_full_attn_mask,
        num_mamba_layers=sum(mamba_mask),
        num_draft_layers=num_draft_layers,
        dtype=resolve_hf_torch_dtype(config) or torch.bfloat16,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
    )


def _resolve_composite_torch_dtype(*config_dicts: dict) -> torch.dtype:
    """Resolve a concrete torch dtype from one or more raw config dicts.

    Respects an explicit ``torch_dtype``/``dtype`` declaration (string or
    ``torch.dtype``) from the first dict that provides one, and otherwise falls
    back to ``bfloat16`` (TensorRT-LLM's default, matching the checkpoint).
    """
    for config_dict in config_dicts:
        for key in ("torch_dtype", "dtype"):
            coerced = _coerce_torch_dtype(config_dict.get(key))
            if coerced is not None:
                return coerced
    return torch.bfloat16


def _build_minicpmv4_6_config(
        config_dict: dict) -> transformers.PretrainedConfig:
    """Build the composite MiniCPM-V 4.6 config from a raw config.json dict.

    The top-level ``minicpmv4_6`` model_type is only known to
    ``transformers>=5.7.0``; rebuild it locally so the PyTorch backend loads on
    older releases.  The inner text tower is normalized into a
    ``Qwen3NextConfig`` through the shared ``Qwen35ConfigCompat`` shim (the same
    path standalone Qwen3.5 dense uses), and the top-level ``model_type`` is kept
    as ``minicpmv4_6`` so ``MULTIMODAL_PLACEHOLDER_REGISTRY`` lookup succeeds.

    TODO: this local builder is a transition path for the repo's pinned
    transformers 5.5.4.  Once the pin is bumped to ``>=5.7.0``, drop the
    ``MiniCPMV4_6Config`` shim and build the config from the native
    ``transformers.MiniCPMV4_6Config`` instead.
    """
    from tensorrt_llm._torch.configs.minicpmv4_6 import MiniCPMV4_6Config
    from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen35ConfigCompat

    # Extract + normalize the Qwen3.5 dense text tower (rope flatten,
    # quantization inheritance, architectures -> Qwen3_5ForCausalLM). MiniCPM-V
    # 4.6 always nests its language model under ``text_config``, so force
    # extraction of that nested config.
    text_dict = Qwen35ConfigCompat.normalize(config_dict,
                                             require_text_config=True)
    text_config = transformers.Qwen3NextConfig.from_dict(text_dict)

    # MiniCPM-V 4.6's config.json declares no torch_dtype/dtype (neither at the
    # top level nor inside text_config).  Several engine-build paths read
    # ``pretrained_config.torch_dtype`` directly with no fallback -- the hybrid
    # (mamba) KV-cache byte sizing and ``validate_and_set_mamba_ssm_cache_dtype``
    # -- so a ``None`` dtype crashes with ``None.itemsize``.  Pin a concrete
    # dtype on both the text tower and the composite config so every downstream
    # consumer (config validation before model build, and the post_config swap
    # that replaces pretrained_config with the inner text_config) agrees.
    resolved_dtype = _resolve_composite_torch_dtype(config_dict, text_dict)
    text_config.torch_dtype = resolved_dtype

    composite_config = MiniCPMV4_6Config(
        text_config=text_config,
        vision_config=config_dict.get("vision_config"),
        insert_layer_id=config_dict.get("insert_layer_id", 6),
        image_size=config_dict.get("image_size", 448),
        drop_vision_last_layer=config_dict.get("drop_vision_last_layer", False),
        image_token_id=config_dict.get("image_token_id"),
        video_token_id=config_dict.get("video_token_id"),
        downsample_mode=config_dict.get("downsample_mode", "16x"),
        merge_kernel_size=config_dict.get("merge_kernel_size", (2, 2)),
        merger_times=config_dict.get("merger_times", 1),
        tie_word_embeddings=config_dict.get("tie_word_embeddings", False),
        architectures=config_dict.get("architectures"),
    )
    composite_config.torch_dtype = resolved_dtype
    return composite_config


def is_kimi_k3_multimodal_config(config_dict: dict) -> bool:
    """Detect Kimi K3's composite multimodal VLM checkpoint config.

    The released Kimi K3 VLM checkpoint advertises ``model_type: kimi_k3`` with
    nested ``text_config`` (the ``kimi_linear`` text core) and ``vision_config``
    (the MoonViT-3D tower + projector). When both sub-configs are present and
    multimodal is not explicitly disabled, TRT-LLM keeps the composite
    ``KimiK3Config`` and routes the checkpoint to
    ``KimiK3ForConditionalGeneration``. Text-only ``kimi_linear`` checkpoints (or
    a ``kimi_k3`` config with ``language_model_only: true`` / no vision_config)
    fall through to the text-only flatten path.
    """
    text_config = config_dict.get("text_config")
    vision_config = config_dict.get("vision_config")
    return (config_dict.get("model_type") == "kimi_k3"
            and config_dict.get("language_model_only") is not True
            and isinstance(text_config, dict) and bool(text_config)
            and isinstance(vision_config, dict) and bool(vision_config))


def is_qwen4_exp_multimodal_config(config_dict: dict) -> bool:
    """Return whether a checkpoint contains the composite vision model."""
    text_config = config_dict.get("text_config")
    vision_config = config_dict.get("vision_config")
    return (config_dict.get("model_type") in ("qwen4_exp", "qwen4_moe")
            and config_dict.get("language_model_only") is not True
            and isinstance(text_config, dict) and bool(text_config)
            and isinstance(vision_config, dict) and bool(vision_config))


def _normalize_qwen4_exp_quantization_config(
        config_dict: dict, text_config: dict) -> Optional[dict]:
    """Normalize the text quantization policy in a composite checkpoint."""
    quantization_config = (text_config.get("quantization_config")
                           or config_dict.get("quantization_config"))
    if not isinstance(quantization_config, dict):
        return None

    from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen35ConfigCompat

    normalized = dict(quantization_config)
    modules = normalized.get("modules_to_not_convert")
    if isinstance(modules, list):
        modules = Qwen35ConfigCompat._normalize_exclude_modules(modules)
        modules = Qwen35ConfigCompat._add_qkvz_bf16_workaround(
            text_config, modules)
        normalized["modules_to_not_convert"] = sorted(set(modules))
    return normalized


# TODO: remove this once the transformers can support all of those models in _CONFIG_REGISTRY
class LazyConfigDict(dict):

    def __getitem__(self, key):
        import tensorrt_llm._torch.configs as configs
        return getattr(configs, super().__getitem__(key))


_CONFIG_REGISTRY: dict[str, type[transformers.PretrainedConfig]] = LazyConfigDict(
    beam="BeamConfig",
    cosmos3="Cosmos3Config",
    cosmos3_omni=
    "Cosmos3Config",  # backward-compat alias for pre-rename checkpoints
    cosmos3_edge="Cosmos3EdgeConfig",
    cosmos3_edge_text="Cosmos3EdgeTextConfig",
    cosmos3_edge_vision="Cosmos3EdgeVisionConfig",
    cosmos3_edge_projector="Cosmos3EdgeProjectorConfig",
    deepseek_v32="DeepseekV3Config",
    kimi_k2="DeepseekV3Config",
    glm_moe_dsa="DeepseekV3Config",
    inkling2="Inkling2Config",
    k3_dspark="K3DsparkConfig",
    kimi_k31="KimiK31Config",
    laguna="LagunaConfig",
)  # NOTE: HF config.json uses deepseek_v32 as model_type but with same DSV3 config class

_NEMOTRON_H_LEGACY_LAYER_TYPES = {
    "linear_attention": "mamba",
    "full_attention": "attention",
}


def nemotron_h_legacy_layer_types(config_dict):
    """``config_dict`` respelled with pre-5.13 Nemotron-H layer names, else None.

    transformers 5.13 renamed the per-layer vocabulary and made
    ``hybrid_override_pattern`` a derived property that is no longer serialized,
    so a checkpoint re-saved under a newer transformers cannot be parsed by the
    pinned one. Restoring the legacy spelling regenerates the pattern, which the
    Nemotron-H model path reads for its layer counts and mamba/attention masks.
    """
    if config_dict.get("model_type") != "nemotron_h":
        return None
    patched = dict(config_dict)
    renamed = False
    for field in ("layers_block_type", "mtp_layers_block_type"):
        layer_types = patched.get(field)
        if not isinstance(layer_types, list):
            continue
        renamed |= any(t in _NEMOTRON_H_LEGACY_LAYER_TYPES for t in layer_types)
        patched[field] = [
            _NEMOTRON_H_LEGACY_LAYER_TYPES.get(t, t) for t in layer_types
        ]
    return patched if renamed else None


def match_nemotron_h_layer_types(model_config, layer_types):
    """``layer_types`` respelled to match ``model_config``'s own vocabulary.

    Assigning to a config bypasses ``__init__``, and with it transformers'
    legacy-to-modern remap, so a mismatched spelling is stored unvalidated and
    surfaces only when a pattern is later derived from it.
    """
    native = getattr(model_config, "layers_block_type", None) or []
    if any(t in _NEMOTRON_H_LEGACY_LAYER_TYPES for t in native):
        modern = {v: k for k, v in _NEMOTRON_H_LEGACY_LAYER_TYPES.items()}
        return [modern.get(t, t) for t in layer_types]
    return [_NEMOTRON_H_LEGACY_LAYER_TYPES.get(t, t) for t in layer_types]


MINIMAX_DSPARK_DRAFT_ARCH = "DSparkMiniMaxDraftModel"


def is_mla_dspark_drafter(config: transformers.PretrainedConfig) -> bool:
    """Whether a standalone DSpark drafter config selects the MLA block decode.

    The MiniMax drafter is dispatched by architecture before the attention
    shape is inspected, so its config never counts as MLA here.
    """
    architectures = getattr(config, "architectures", None) or []
    if architectures and architectures[0] == MINIMAX_DSPARK_DRAFT_ARCH:
        return False
    return is_mla(config)


# Keys of the standalone MiniMax DSpark drafter config.json that describe the
# target checkpoint it was exported next to, not the drafter itself. The
# drafter's MXFP8 linears are dequantized to the compute dtype at load, so the
# quantization block is dropped and the backbone is built unquantized.
_MINIMAX_DSPARK_DROPPED_KEYS = frozenset({
    "text_config",
    "vision_config",
    "quantization_config",
    "architectures",
    "model_type",
    "_name_or_path",
})


def build_minimax_dspark_draft_config(
        config_dict: dict) -> transformers.PretrainedConfig:
    """Flat drafter config for a standalone MiniMax-M3 DSpark checkpoint.

    The drafter ships a MiniMax VL-shaped config.json: ``model_type``
    ``minimax_m3_vl`` with the backbone geometry nested under ``text_config``,
    no ``auto_map`` and no modeling code, so ``AutoConfig.from_pretrained``
    cannot resolve it. The drafter's own fields (``dspark_*``,
    ``dflash_config``, ``hidden_size``, ``vocab_size``, ...) are duplicated
    at the top level and inside ``text_config``. The text side wins for other
    fields; window declarations must agree, and null window fields are unset.
    The result is a plain ``PretrainedConfig`` with every field as
    an attribute, which is what ``DFlashForCausalLM`` and the registered
    ``DSparkMiniMaxDraftModel`` backbone read.

    ``dflash_config`` gets ``use_swa`` / ``swa_window_size`` when the drafter
    declares ``sliding_attention`` layers with a ``sliding_window`` but not the
    DFlash spelling: the block decode keys its per-layer window on the former,
    and the HF reference these drafters are distilled with applies the window
    on exactly those layers. An explicit ``use_sliding_window: false`` (the
    DFlash operator switch read by ``get_layer_attention_window``) forces
    ``use_swa`` off, whether it would come from that translation or from the
    checkpoint's own ``dflash_config``, and an explicit ``use_swa: false`` in
    ``dflash_config`` turns ``use_sliding_window`` off when that key is not set
    explicitly, so the context window and the block windows are disabled
    together rather than one at a time.
    """
    flat = {
        k: v
        for k, v in config_dict.items() if k not in _MINIMAX_DSPARK_DROPPED_KEYS
    }
    text = config_dict.get("text_config") or {}
    # Window declarations may be repeated at the top level, under text_config
    # and inside either dflash_config copy (HF or DFlash spelling). Every
    # non-null copy must agree: the context path and the block decode read
    # them from different places, so conflicting declarations are rejected
    # before merging, where precedence would otherwise hide them silently.
    # The error names both sources.
    window_keys = ("layer_types", "sliding_window", "use_sliding_window")
    sources = (
        ("config", config_dict),
        ("text_config", text),
        ("dflash_config", config_dict.get("dflash_config") or {}),
        ("text_config.dflash_config", text.get("dflash_config") or {}),
    )
    declared = {}
    for source_name, source in sources:
        # use_swa / swa_window_size are DFlash keys: only the dflash_config
        # copies declare them, nothing reads them at the outer levels.
        keys = window_keys if source_name in ("config", "text_config") else (
            *window_keys, "use_swa", "swa_window_size")
        for key in keys:
            value = source.get(key)
            if value is None:
                continue
            name = f"{source_name}.{key}"
            canonical = "sliding_window" if key == "swa_window_size" else key
            if canonical in declared:
                other_name, other_value = declared[canonical]
                if value != other_value:
                    raise ValueError(
                        f"Conflicting MiniMax DSpark {canonical}: "
                        f"{other_name}={other_value!r} vs {name}={value!r}.")
            else:
                declared[canonical] = (name, value)

    if "use_swa" in declared and "use_sliding_window" in declared:
        swa_name, use_swa = declared["use_swa"]
        sliding_name, use_sliding_window = declared["use_sliding_window"]
        if use_swa is False and use_sliding_window is True:
            raise ValueError(f"Conflicting MiniMax DSpark switches: "
                             f"{swa_name}={use_swa!r} vs "
                             f"{sliding_name}={use_sliding_window!r}.")

    # A null window field under text_config counts as unset and must not
    # shadow a value given at the top level.
    flat.update({
        k: v
        for k, v in text.items() if k not in _MINIMAX_DSPARK_DROPPED_KEYS
        and not (k in window_keys and v is None)
    })
    if "layer_types" in declared and flat.get("num_hidden_layers") is not None:
        name, types = declared["layer_types"]
        if len(types) != flat["num_hidden_layers"]:
            raise ValueError(
                f"Conflicting MiniMax DSpark layer_types: "
                f"{name} length={len(types)} vs "
                f"num_hidden_layers={flat['num_hidden_layers']!r}.")

    dflash = dict(flat.get("dflash_config") or {})
    # text_config replaces the outer dflash_config as a whole; a window field
    # declared only in the outer copy must survive that replacement (the scan
    # above already made sure the two copies agree wherever both speak).
    outer_dflash = config_dict.get("dflash_config") or {}
    for key in ("layer_types", "sliding_window", "use_swa", "swa_window_size"):
        if outer_dflash.get(key) is not None and dflash.get(key) is None:
            dflash[key] = outer_dflash[key]
    # The operator switch may also be written inside dflash_config; it is read
    # from the top level, so a nested declaration is surfaced there.
    if "use_sliding_window" in declared and flat.get(
            "use_sliding_window") is None:
        flat["use_sliding_window"] = declared["use_sliding_window"][1]
    # A null window field in config.json counts as unset, which is how DFlash
    # and get_layer_attention_window read it; dropping the key here lets the
    # lifts and switches below treat null and missing alike.
    for key in ("layer_types", "sliding_window", "use_sliding_window"):
        if key in flat and flat[key] is None:
            del flat[key]
    for key in ("layer_types", "sliding_window", "use_swa", "swa_window_size"):
        if key in dflash and dflash[key] is None:
            del dflash[key]
    layer_types = dflash.get("layer_types") or flat.get("layer_types") or []
    sliding_window = dflash.get("sliding_window") or flat.get("sliding_window")
    # DFlash and get_layer_attention_window read the per-layer types and the
    # window size from the top level; values the checkpoint keeps only in
    # dflash_config would otherwise window every draft layer, or window the
    # block decode and not the context.
    if layer_types:
        flat.setdefault("layer_types", list(layer_types))
    if sliding_window:
        flat.setdefault("sliding_window", int(sliding_window))
    # Two switches gate the windows: the top-level use_sliding_window (context
    # window) and the DFlash use_swa (block windows). A checkpoint use_swa:
    # false also turns the context window off unless use_sliding_window is set
    # explicitly, and use_sliding_window: false always turns use_swa off, so
    # neither path stays windowed on its own by accident.
    if dflash.get("use_swa") is False:
        flat.setdefault("use_sliding_window", False)
    if flat.get("use_sliding_window") is False:
        dflash["use_swa"] = False
        dflash.pop("swa_window_size", None)
    elif ("use_swa" not in dflash and sliding_window
          and "sliding_attention" in layer_types):
        dflash["use_swa"] = True
        dflash["swa_window_size"] = int(sliding_window)
        dflash.setdefault("layer_types", list(layer_types))
    elif (dflash.get("use_swa") is True and sliding_window
          and dflash.get("swa_window_size") is None):
        # An explicit use_swa without the DFlash window size takes the HF one;
        # DFlash rejects use_swa with no size.
        dflash["swa_window_size"] = int(sliding_window)
    flat["dflash_config"] = dflash
    flat["architectures"] = [MINIMAX_DSPARK_DRAFT_ARCH]
    # Not ``minimax_m3_vl``: that model_type selects the VL target's
    # text_config unwrapping and input-processor registration, neither of
    # which applies to the flattened drafter.
    flat["model_type"] = "minimax_dspark_draft"
    dtype = flat.pop("dtype", None) or flat.pop("torch_dtype",
                                                None) or "bfloat16"
    flat.pop("torch_dtype", None)
    if isinstance(dtype, str):
        dtype = str_dtype_to_torch(dtype)
    config = transformers.PretrainedConfig()
    for key, value in flat.items():
        setattr(config, key, value)
    config.dtype = dtype
    config.torch_dtype = dtype
    return config


def load_pretrained_config(model_name_or_path: str,
                           trust_remote_code: bool = False,
                           checkpoint_format: CheckpointFormat | str
                           | None = None,
                           **kwargs) -> transformers.PretrainedConfig:
    if checkpoint_format in (CheckpointFormat.MISTRAL,
                             CheckpointFormat.MISTRAL_LARGE_3):
        from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import \
            MistralConfigLoader
        return MistralConfigLoader().load_pretrained_config(model_name_or_path)

    config_dict, _ = transformers.PretrainedConfig.get_config_dict(
        model_name_or_path, **kwargs)
    model_type = config_dict.get("model_type")
    architectures = config_dict.get("architectures") or []
    model_kwargs = kwargs.get("model_kwargs") or {}
    requested_architectures = model_kwargs.get("architectures") or architectures

    if is_speculators_dspark_config(config_dict):
        # A DSpark drafter in the vLLM speculators format: no top-level
        # model_type, and its auto_map needs the speculators package. Build
        # the backbone's config from the translation the spec config uses.
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        translated = translate_speculators_dspark_config(config_dict)
        model_config = CONFIG_MAPPING["qwen3"].from_dict(translated)
        logger.info(
            f"{model_name_or_path}: speculators-format DSpark drafter, read as "
            f"qwen3 with target_layer_ids "
            f"{translated['dflash_config']['target_layer_ids']} "
            f"(aux_hidden_state_layer_ids - 1) and no sliding window")
    elif model_type in (NemotronShortcutConfig.model_type,
                        NemotronShortcutTextConfig.model_type):
        # The decoder uses the same config for dense and quantized weights.
        text_dict = (config_dict["text_config"] if model_type
                     == NemotronShortcutConfig.model_type else config_dict)
        model_config = NemotronShortcutTextConfig.from_dict(text_dict, **kwargs)
        if config_dict.get("vision_config"):
            model_config.media_config = {
                key: config_dict[key]
                for key in ("vision_config", "vision_feature_layer",
                            "image_token_id", "multimodal_projector_bias",
                            "projector_hidden_act", "projector_norm_eps",
                            "spatial_merge_size", "video_temporal_patch_size")
                if key in config_dict
            }
        model_config.architectures = [
            NemotronShortcutTextConfig.causal_lm_architecture
        ]
        if model_config.dtype is None:
            model_config.dtype = _resolve_composite_torch_dtype(config_dict)
        if (getattr(model_config, "quantization_config", None) is None
                and "quantization_config" in config_dict):
            model_config.quantization_config = config_dict[
                "quantization_config"]
    elif model_type in ("glm5_next", "glm5_next_text"):
        from tensorrt_llm._torch import configs
        config_name = ("Glm5NextConfig"
                       if model_type == "glm5_next" else "Glm5NextTextConfig")
        config_class = getattr(transformers, config_name,
                               getattr(configs, config_name))
        model_config = config_class.from_dict(config_dict, **kwargs)
    elif model_type == "glm_moe_dsa":
        # GLM-MoE-DSA configs tag every layer with
        # layer_types=['deepseek_sparse_attention', ...] for HF bookkeeping.
        # TRT-LLM never reads it (get_layer_types is Gemma3-only; DSA layer
        # routing is driven by index_topk_freq / index_skip_topk_offset), and
        # transformers' validate_layer_type rejects the unknown entry. Drop the
        # unused field and build from the dict via the registered config class,
        # mirroring the exaone4 handling below.
        config_dict.pop("layer_types", None)
        model_config = _CONFIG_REGISTRY[model_type].from_dict(
            config_dict, **kwargs)
    elif (requested_architectures
          and requested_architectures[0] == "PplxDeciderForDecision"):
        # pplx-decider packages a text-only decision model in a composite
        # Qwen3.5 config. Flatten the nested text config before the generic
        # Qwen3.5 VLM branches preserve the vision config.
        from tensorrt_llm._torch.models.modeling_pplx_decider import \
            PPLX_DECIDER_NUM_LABELS
        from tensorrt_llm._torch.models.modeling_qwen3_5 import \
            Qwen35ConfigCompat
        normalized_config = Qwen35ConfigCompat.normalize(
            config_dict, require_text_config=True)
        normalized_config["architectures"] = ["PplxDeciderForDecision"]
        normalized_config["num_labels"] = PPLX_DECIDER_NUM_LABELS
        model_config = transformers.Qwen3NextConfig.from_dict(normalized_config)
        model_config.torch_dtype = _resolve_composite_torch_dtype(
            config_dict, normalized_config)
    elif (model_type == "qwen3_5_moe" and
          (("text_config" in config_dict and "vision_config" in config_dict) or
           (architectures
            and architectures[0] == "Qwen3_5MoeForConditionalGeneration"))):
        # Qwen3.5-MoE VLM: HF native composite config + model-side normalizer.
        from tensorrt_llm._torch.models.modeling_qwen3_5 import \
            _normalize_qwen35_vl_config
        model_config = transformers.Qwen3_5MoeConfig.from_pretrained(
            model_name_or_path, **kwargs)
        _normalize_qwen35_vl_config(model_config,
                                    inner_arch="Qwen3_5MoeForCausalLM")
    elif (model_type == "qwen3_5" and
          (("text_config" in config_dict and "vision_config" in config_dict) or
           (architectures
            and architectures[0] == "Qwen3_5ForConditionalGeneration"))):
        # Qwen3.5 dense VLM: HF native composite config + model-side normalizer.
        # Must precede the text-only `qwen3_5` branch below so the composite
        # config isn't flattened and vision_config dropped.
        from tensorrt_llm._torch.models.modeling_qwen3_5 import \
            _normalize_qwen35_vl_config
        model_config = transformers.Qwen3_5Config.from_pretrained(
            model_name_or_path, **kwargs)
        _normalize_qwen35_vl_config(model_config,
                                    inner_arch="Qwen3_5ForCausalLM")
    elif is_kimi_k3_multimodal_config(config_dict):
        # Kimi K3 multimodal VLM: keep the composite KimiK3Config so the vision
        # tower, projector, and multimodal token id remain available, and route
        # to KimiK3ForConditionalGeneration. Must precede the text-only flatten
        # branch below so vision_config isn't dropped. Built from the in-tree
        # config classes (no trust_remote_code needed for the config).
        from tensorrt_llm._torch.configs import KimiK3Config
        model_config = KimiK3Config.from_dict(config_dict, **kwargs)
        model_config.architectures = ["KimiK3ForConditionalGeneration"]
        assert model_config.text_config is not None
        model_config.text_config.architectures = ["KimiLinearForCausalLM"]
    elif model_type in ("kimi_k3", "kimi_linear"):
        # Kimi K3 text-only (or multimodal explicitly disabled): flatten to the
        # in-tree KimiLinearConfig and run the text model only (this also avoids
        # trust_remote_code for the config).
        from tensorrt_llm._torch.configs import KimiLinearConfig
        text_dict = dict(config_dict.get("text_config") or config_dict)
        model_config = KimiLinearConfig.from_dict(text_dict)
        model_config.architectures = ["KimiLinearForCausalLM"]
    elif is_qwen4_exp_multimodal_config(config_dict):
        # Preserve the composite config for the VLM wrapper. The text-only
        # branch below deliberately flattens the nested text config.
        from tensorrt_llm._torch.configs import Qwen4ExpConfig
        normalized_config = dict(config_dict)
        text_dict = dict(config_dict["text_config"])
        quantization_config = _normalize_qwen4_exp_quantization_config(
            config_dict, text_dict)
        if quantization_config is not None:
            text_dict["quantization_config"] = dict(quantization_config)
            normalized_config["text_config"] = text_dict
            normalized_config["quantization_config"] = dict(quantization_config)
        resolved_dtype = _resolve_composite_torch_dtype(config_dict, text_dict)
        model_config = Qwen4ExpConfig.from_dict(normalized_config, **kwargs)
        model_config.architectures = ["Qwen4ExpForConditionalGeneration"]
        model_config.text_config.architectures = ["Qwen4ExpForCausalLM"]
        model_config.text_config.torch_dtype = resolved_dtype
        model_config.torch_dtype = resolved_dtype
    elif model_type in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe",
                        "qwen4_moe_text"):
        from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
        text_dict = dict(config_dict.get("text_config") or config_dict)
        quantization_config = _normalize_qwen4_exp_quantization_config(
            config_dict, text_dict)
        if quantization_config is not None:
            text_dict["quantization_config"] = quantization_config
        model_config = Qwen4ExpTextConfig.from_dict(text_dict)
        model_config.architectures = ["Qwen4ExpForCausalLM"]
    elif model_type in ("apertus1p5", "apertus1p5_text"):
        # Apertus 1.5 runs text-only on the Apertus decoder; its image and
        # audio tokenizers are not supported.
        text_dict = dict(config_dict.get("text_config") or config_dict)
        text_dict["model_type"] = "apertus"
        # The input embedding also covers the image and audio codes; the
        # runtime's vocab_size is the output (lm_head) vocabulary.
        output_vocab_size = text_dict.get("output_vocab_size")
        if output_vocab_size is not None:
            text_dict["input_vocab_size"] = text_dict["vocab_size"]
            text_dict["vocab_size"] = output_vocab_size
        if "quantization_config" in config_dict:
            text_dict.setdefault("quantization_config",
                                 config_dict["quantization_config"])
        model_config = transformers.ApertusConfig.from_dict(text_dict)
        model_config.architectures = ["Apertus1p5ForConditionalGeneration"]
    elif model_type in ("deepseek_v41", "deepseek_v41_text"):
        # Preserve the composite config and propagate its dtype to the text tower.
        # Vision checkpoints use the internal ConditionalGeneration dispatch alias.
        from tensorrt_llm._torch.configs import (DeepseekV41Config,
                                                 DeepseekV41TextConfig)
        nested_text = config_dict.get("text_config")
        if isinstance(nested_text, dict) and nested_text:
            resolved_dtype = _resolve_composite_torch_dtype(
                config_dict, nested_text)
            model_config = DeepseekV41Config.from_dict(config_dict, **kwargs)
            model_config.text_config.architectures = ["DeepseekV41ForCausalLM"]
            model_config.text_config.torch_dtype = resolved_dtype
            model_config.torch_dtype = resolved_dtype
        else:
            # ``dict(config_dict)`` already carries the top-level
            # ``quantization_config``, and ``DeepseekV41TextConfig`` propagates it
            # in ``__init__`` (see the note above), so the flat branch needs no
            # hoisting step of its own.
            model_config = DeepseekV41TextConfig.from_dict(
                dict(config_dict), **kwargs)
        model_config.architectures = ["DeepseekV41ForCausalLM"]
        vision_config = getattr(model_config, "vision_config", None)
        if getattr(vision_config, "num_hidden_layers", 0) > 0:
            model_config.architectures = ["DeepseekV41ForConditionalGeneration"]
    elif architectures and architectures[0] == MINIMAX_DSPARK_DRAFT_ARCH:
        # Standalone MiniMax-M3 DSpark drafter: VL-shaped config.json with
        # no auto_map, flattened here (see build_minimax_dspark_draft_config).
        model_config = build_minimax_dspark_draft_config(config_dict)
    elif model_type == "muse_spark":
        # The runtime reads a flat config; the translation from the composite
        # one rejects any value the runtime does not implement.
        from tensorrt_llm._torch.configs import MuseSparkOpenConfig
        model_config = MuseSparkOpenConfig.from_open_format(config_dict)
        model_config.architectures = ["MuseSparkForConditionalGeneration"]
    elif model_type in _CONFIG_REGISTRY:
        config_class = _CONFIG_REGISTRY[model_type]
        model_config = config_class.from_pretrained(model_name_or_path,
                                                    **kwargs)
    elif model_type == "minicpmv4_6" or (
            architectures
            and architectures[0] == "MiniCPMV4_6ForConditionalGeneration"):
        model_config = _build_minicpmv4_6_config(config_dict)
    elif model_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe",
                        "qwen3_5_moe_text") or (
                            architectures and architectures[0] in (
                                "Qwen3_5MoeForCausalLM",
                                "Qwen3_5MoeForConditionalGeneration",
                                "Qwen3_5ForCausalLM",
                                "Qwen3_5ForConditionalGeneration",
                            )):
        # Qwen3.5 text-only: flatten to Qwen3NextConfig via the model-side shim.
        from tensorrt_llm._torch.models.modeling_qwen3_5 import \
            Qwen35ConfigCompat
        model_config = transformers.Qwen3NextConfig.from_dict(
            Qwen35ConfigCompat.normalize(config_dict))
    elif (model_type == "exaone4" and config_dict.get("sliding_window") is None
          and config_dict.get("layer_types") is None):
        # transformers 5.5.x Exaone4Config.__post_init__ first forces
        # `sliding_window_pattern = 0` when `sliding_window is None`, then
        # synthesizes `layer_types` via `(i + 1) % sliding_window_pattern`,
        # which raises ZeroDivisionError. The released EXAONE-4.0 ckpts
        # publish both fields as `null`. Inject layer_types directly into
        # the config dict (all full attention, since sliding_window is null
        # means no sliding) and bypass AutoConfig.from_pretrained's kwargs
        # filtering by going through CONFIG_MAPPING + from_dict.
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        n_layers = config_dict.get("num_hidden_layers") or 32
        patched_dict = {
            **config_dict, "layer_types": ["full_attention"] * n_layers
        }
        model_config = CONFIG_MAPPING[model_type].from_dict(patched_dict)
    else:
        try:
            model_config = transformers.AutoConfig.from_pretrained(
                model_name_or_path, trust_remote_code=trust_remote_code)
        except Exception as exc:
            # Retried only on failure, so a transformers that parses the
            # checkpoint itself never reaches this. Broad by necessity: the
            # vocabulary mismatch surfaces as a strict-dataclass validation
            # error from the built-in config, or as an AssertionError raised
            # by a checkpoint's own remote code.
            renamed = nemotron_h_legacy_layer_types(config_dict)
            if renamed is None:
                raise
            from transformers.models.auto.configuration_auto import \
                CONFIG_MAPPING
            model_config = CONFIG_MAPPING[model_type].from_dict(
                renamed, **kwargs)
            cause = (str(exc).splitlines() or [""])[0]
            logger.warning(
                f"{model_name_or_path} uses the transformers>=5.13 Nemotron-H "
                f"layer vocabulary; rebuilt it with the legacy names after "
                f"{type(exc).__name__}: {cause} -- hybrid_override_pattern="
                f"{getattr(model_config, 'hybrid_override_pattern', None)!r}")

    # Transformers 5.x sets rope_scaling to {"rope_type": "default"} instead
    # of None for models with standard RoPE (no scaling).  Clear it so that
    # downstream code (e.g. RopeParams.from_config) treats it the same as
    # rope_scaling=None, which is what transformers 4.x produced.
    rope_scaling = getattr(model_config, "rope_scaling", None)
    if isinstance(rope_scaling, dict):
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
        has_real_scaling = any(k for k in rope_scaling
                               if k not in ("rope_type", "type", "rope_theta"))
        if rope_type == "default" and not has_real_scaling:
            # Preserve rope_theta before clearing, since rope_parameters
            # (which rope_scaling delegates to) will also become None and
            # rope_theta may only exist there in transformers 5.x.
            # When rope_theta is missing from rope_scaling, no preservation is
            # needed — model_config.rope_theta (if any) is already canonical.
            rope_theta = rope_scaling.get("rope_theta")
            if rope_theta is not None:
                # `rope_scaling.rope_theta` mirrors `rope_parameters.rope_theta`
                # and is the canonical value in transformers 5.x. Adopt it as
                # `model_config.rope_theta` so downstream code can read it.
                # Note: `model_config.rope_theta` may be absent entirely
                # (transformers 5.x dropped it from some configs) or may be a
                # config-class default that does NOT reflect the user's
                # config.json (e.g. DeepseekV3Config default 10000 vs. user's
                # 1000000 — the original bug).
                user_top_level = config_dict.get("rope_theta")
                if user_top_level is not None and user_top_level != rope_theta:
                    # User explicitly set both top-level rope_theta and
                    # rope_parameters.rope_theta to disagreeing values — keep
                    # the top-level value but warn loudly.
                    logger.warning(
                        f"rope_scaling.rope_theta ({rope_theta}) differs from "
                        f"config rope_theta ({user_top_level}); keeping the "
                        f"top-level value.")
                    setattr(model_config, "rope_theta", user_top_level)
                else:
                    setattr(model_config, "rope_theta", rope_theta)
            model_config.rope_scaling = None

    return model_config
