# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register EKA-1 state and cache layout before the runtime constructs the model."""

from typing import Any

import torch

from tensorrt_llm._torch.configs.eka_v1 import EkaV1Config

from ..._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    input_processor_for,
    recurrent_kv_cache_managers,
    recurrent_state_dtypes,
    recurrent_state_specs,
    require_checkpoint_router,
    routes,
)

_ARCHITECTURE = "EkaV1ForCausalLM"
_MAX_LENGTH = 2048


@recurrent_state_dtypes(EkaV1Config.model_type, architectures=(_ARCHITECTURE,))
def recurrent_state_dtype(
    pretrained_config: EkaV1Config, requested_dtype: torch.dtype | None, stochastic_rounding: bool
) -> torch.dtype:
    """Select the precision of the carried Mamba state."""
    if requested_dtype not in (None, torch.bfloat16) or stochastic_rounding:
        raise ValueError("EKA-1 requires BF16 Mamba state without stochastic rounding.")
    return torch.bfloat16


@recurrent_state_specs(_ARCHITECTURE)
def recurrent_state_spec(config: EkaV1Config, *, quant_config: Any = None) -> Any:
    """MoE layers consume neither recurrent slots nor attention pages."""
    from tensorrt_llm._torch.pyexecutor.config_utils import build_mamba_kv_cache_params
    from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params

    pattern = config.hybrid_override_pattern
    params = build_mamba_kv_cache_params(
        config,
        state_size=config.ssm_state_size,
        conv_kernel=config.conv_kernel,
        num_heads=config.mamba_num_heads,
        n_groups=config.n_groups,
        head_dim=config.mamba_head_dim,
        mamba_mask=[kind == "M" for kind in pattern],
        target_full_attn_mask=[kind == "*" for kind in pattern],
        quant_config=quant_config,
    )
    return recurrent_state_spec_from_mamba_params(params, conv_sections="x_b_c")


@recurrent_kv_cache_managers(_ARCHITECTURE)
def recurrent_kv_cache_manager(config: EkaV1Config) -> type:
    from .cache_manager import EkaHybridCacheManager

    return EkaHybridCacheManager


@input_processor_for(_ARCHITECTURE)
def input_processor(config: EkaV1Config) -> None:
    """EKA-1 uses the ordinary tokenizer and the checkpoint's chat template."""
    return None


def _check_checkpoint(cfg: EkaV1Config) -> None:
    expected = {
        "num_hidden_layers": 52,
        "hybrid_override_pattern": EkaV1Config.pattern,
        "vocab_size": 256000,
        "hidden_size": 2688,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "enable_mamba": True,
        "mamba_num_heads": 64,
        "mamba_head_dim": 64,
        "mamba_num_groups": 8,
        "mamba_state_dim": 128,
        "conv_kernel": 4,
        "chunk_size": 128,
        "ep_size": 1,
        "n_routed_experts": 128,
        "n_shared_experts": 2,
        "num_experts_per_tok": 6,
        "moe_latent_size": 1344,
        "moe_intermediate_size": 1856,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "topk_method": "noaux_tc",
        "topk_group": 1,
        "n_group": 1,
        "multi_latent_attention": True,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "q_lora_rank": 512,
        "kv_lora_rank": 256,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
        "qk_layernorm": True,
        "value_residual_subtraction": False,
        "rotary_interleaved": False,
        "attention_bias": False,
    }
    for key, value in expected.items():
        if getattr(cfg, key, None) != value:
            raise NoTarget(f"EKA-1 requires {key}={value!r}.")
    rope = {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 16.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    }
    for key, value in rope.items():
        if cfg.rope_parameters.get(key) != value:
            raise NoTarget(f"EKA-1 requires rope_parameters.{key}={value!r}.")


@routes(_ARCHITECTURE, has_builtin=False)
def route(model_config: Any, llm_args: Any, compute_capability: tuple[int, int]) -> type:
    """Check the launch and model shape before allocating any weights."""
    if compute_capability != (9, 0):
        raise NoTarget("EKA-1 requires an SM90 GPU.")
    mapping = model_config.mapping
    if mapping.world_size != 1 or mapping.enable_attention_dp:
        raise NoTarget(
            "EKA-1 requires a single GPU with tensor_parallel_size=1 and no attention DP."
        )
    _check_checkpoint(model_config.pretrained_config)
    require_checkpoint_router(llm_args)
    if (
        model_config.torch_dtype != torch.bfloat16
        or model_config.quant_config.quant_algo is not None
        or model_config.quant_config_dict
        or engine_kv_cache_quant_algo(model_config, llm_args) is not None
    ):
        raise NoTarget("EKA-1 requires unquantized BF16 weights and BF16 attention cache.")
    if model_config.lora_config is not None or model_config.spec_config is not None:
        raise NoTarget("EKA-1 does not support LoRA or speculative decoding.")
    if llm_args.kv_connector_config is not None or llm_args.cache_transceiver_config is not None:
        raise NoTarget("EKA-1 does not support cache transfer between workers.")
    if llm_args.max_beam_width != 1:
        raise NoTarget("EKA-1 requires max_beam_width=1.")
    if not llm_args.max_batch_size or not 1 <= llm_args.max_batch_size <= 4:
        raise NoTarget("EKA-1 requires max_batch_size between 1 and 4.")
    for key in ("max_seq_len", "max_num_tokens", "max_input_len"):
        limit = getattr(llm_args, key)
        if not limit or not 1 <= limit <= _MAX_LENGTH:
            raise NoTarget(f"EKA-1 requires an explicit {key} between 1 and {_MAX_LENGTH}.")
    if llm_args.max_seq_len > model_config.pretrained_config.max_position_embeddings:
        raise NoTarget("EKA-1 max_seq_len exceeds the checkpoint's max_position_embeddings.")
    if llm_args.attn_backend != "TRTLLM" or llm_args.torch_compile_config is not None:
        raise NoTarget("EKA-1 requires attn_backend='TRTLLM' and torch_compile_config=None.")
    cache = llm_args.kv_cache_config
    if cache.use_kv_cache_manager_v2 is False:
        raise NoTarget("EKA-1 requires KV cache manager V2.")
    if (
        cache.mamba_ssm_cache_dtype not in ("auto", "bfloat16")
        or cache.mamba_ssm_stochastic_rounding
    ):
        raise NoTarget("EKA-1 requires BF16 Mamba state without stochastic rounding.")
    if (
        cache.max_attention_window is not None
        or model_config.sparse_attention_config is not None
        or model_config.kv_cache_compression_config is not None
        or llm_args.enable_locality_domains
    ):
        raise NoTarget("EKA-1 requires dense attention over the full context with one cache pool.")
    from .bf16__sm_90__tp1.modeling import ModelingV2Eka1Bf16Sm90Tp1

    return ModelingV2Eka1Bf16Sm90Tp1
