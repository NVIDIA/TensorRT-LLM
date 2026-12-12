# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select the default text generation target for the checkpoint precision and mapping."""

from __future__ import annotations

import os
from typing import Any

import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    input_processor_for,
    moe_eplb_mode,
    recurrent_kv_cache_managers,
    recurrent_state_specs,
    routes,
)
from .deployment import check_vision_config
from .expert_placement import placement_slots

# (world size, attention DP, MoE TP, MoE EP), all on a single node.
_FOUR_RANK_LAYOUTS = {
    (4, False, 1, 4),
    (4, False, 2, 2),
    (4, False, 4, 1),
    (4, True, 1, 4),
    (4, True, 2, 2),
    (4, True, 4, 1),
}
_EIGHT_RANK_TP_LAYOUTS = {
    (8, False, 1, 8),
    (8, False, 2, 4),
    (8, False, 4, 2),
    (8, False, 8, 1),
}
_EIGHT_RANK_LAYOUTS = _EIGHT_RANK_TP_LAYOUTS | {
    (8, True, 1, 8),
    (8, True, 2, 4),
    (8, True, 4, 2),
    (8, True, 8, 1),
}
_SM90_QUANTIZED_LAYOUTS = _FOUR_RANK_LAYOUTS | _EIGHT_RANK_LAYOUTS
_QUANTIZED_LAYOUTS = _FOUR_RANK_LAYOUTS | {
    (1, False, 1, 1),
    (2, False, 1, 2),
    (2, False, 2, 1),
    (2, True, 1, 2),
    (2, True, 2, 1),
}


@routes(NemotronShortcutTextConfig.causal_lm_architecture, has_builtin=False)
def route(model_config: Any, llm_args: Any, compute_capability: tuple[int, int]) -> type:
    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    cfg = model_config.pretrained_config
    mapping = model_config.mapping
    if compute_capability not in ((9, 0), (10, 0), (10, 3)):
        raise NoTarget("The text decoder requires SM90, SM100 or SM103.")
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget("Nemotron Shortcut requires attn_backend='TRTLLM'.")
    if llm_args.torch_compile_config is not None:
        raise NoTarget(
            "Nemotron Shortcut requires torch_compile_config=None; torch.compile and "
            "piecewise prefill CUDA graphs are not supported."
        )
    if model_config.lora_config is not None:
        if mapping.enable_attention_dp:
            raise NoTarget("The decoder's LoRA projections use tensor-parallel weight shards.")
        if model_config.lora_config.lora_ckpt_source != "hf":
            raise NoTarget("The decoder requires Hugging Face PEFT adapters.")
    spec = model_config.spec_config
    if spec is not None:
        from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

        if (
            not isinstance(spec, MTPDecodingConfig)
            or not spec.spec_dec_mode.is_mtp_eagle_one_model()
            or spec.use_dynamic_tree
            or spec.speculative_model is not None
            or not getattr(cfg, "mtp_use_repeated_layer", False)
            or not getattr(cfg, "moe_shortcut_disable_mtp", False)
            or not getattr(cfg, "num_nextn_predict_layers", 0)
        ):
            raise NoTarget("The checkpoint requires linear MTP with a shared prediction layer.")
        if spec.draft_lm_head_dtype != "auto" or spec.draft_moe_dtype != "auto":
            raise NoTarget("MTP uses the checkpoint dtypes for the shared head and draft experts.")
        if spec.moe_backend not in (None, "AUTO"):
            raise NoTarget("MTP uses the decoder's expert backend.")
        if spec.use_rejection_sampling:
            # The sampler pads the rejected suffix with -1; the draft embeds every input row.
            raise NoTarget("The repeated prediction layer requires token IDs in every draft row.")
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget("The text decoder requires BF16 activations.")
    quant = model_config.quant_config.quant_algo
    if compute_capability == (9, 0):
        # With H200 HBM the checkpoint weights need at least eight ranks for BF16 and four for MXFP8/NVFP4.
        if quant is None and mapping.world_size < 8:
            raise NoTarget(
                "The BF16 Nemotron Shortcut checkpoint requires at least eight GPUs on SM90."
            )
        if quant == QuantAlgo.MXFP8 and mapping.world_size < 4:
            raise NoTarget(
                "The MXFP8 Nemotron Shortcut checkpoint requires at least four GPUs on SM90."
            )
        if quant == QuantAlgo.MIXED_PRECISION and mapping.world_size < 4:
            raise NoTarget(
                "The NVFP4 Nemotron Shortcut checkpoint requires at least four GPUs on SM90."
            )
    if compute_capability == (10, 0):
        # With GB200 HBM the checkpoint weights need two ranks for NVFP4 and four for MXFP8.
        if quant is None:
            raise NoTarget("The BF16 Nemotron Shortcut checkpoint requires four SM103 GPUs.")
        if quant == QuantAlgo.MXFP8 and mapping.world_size < 4:
            raise NoTarget("The MXFP8 Nemotron Shortcut checkpoint requires four GPUs on SM100.")
        if quant == QuantAlgo.MIXED_PRECISION and mapping.world_size < 2:
            raise NoTarget(
                "The NVFP4 Nemotron Shortcut checkpoint requires at least two GPUs on SM100."
            )
    kv_quant = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv_quant is not None and (
        kv_quant != QuantAlgo.NVFP4 or quant != QuantAlgo.MIXED_PRECISION or cfg.index_topk is None
    ):
        raise NoTarget(
            "Quantized KV requires the mixed-precision checkpoint with sparse attention "
            "and NVFP4 pages."
        )
    if cfg.index_topk is not None and cfg.index_topk % 4:
        raise NoTarget("Token-sparse attention requires a positive top-k divisible by four.")
    cache = llm_args.kv_cache_config
    if cache.max_attention_window is not None:
        raise NoTarget(
            "Nemotron Shortcut requires full-context KV retention; set "
            "kv_cache_config.max_attention_window=None."
        )
    if llm_args.enable_locality_domains:
        raise NoTarget(
            "Nemotron Shortcut requires enable_locality_domains=False; its sparse attention "
            "uses an unsplit K/V pool."
        )
    if cache.enable_kv_pool_rebalance:
        raise NoTarget(
            "Nemotron Shortcut binds its GDP state and NVFP4 K/V page views once, at the pool "
            "sizes they start with, and a rebalance can grow the pools past them; set "
            "kv_cache_config.enable_kv_pool_rebalance=False."
        )
    if (
        effective_mamba_ssm_cache_dtype(model_config, cache.mamba_ssm_cache_dtype) != torch.float32
        or cache.mamba_ssm_stochastic_rounding
    ):
        raise NoTarget(
            "The text decoder requires FP32 recurrent state without stochastic rounding."
        )
    sm90_bf16_pp2 = (
        compute_capability == (9, 0)
        and quant is None
        and mapping.pp_size == 2
        and mapping.tp_size == 8
        and mapping.world_size == 16
        and mapping.tp_size <= mapping.gpus_per_node
        and not mapping.enable_attention_dp
    )
    if sm90_bf16_pp2:
        if (
            mapping.attn_cp_size != 1
            or mapping.moe_tp_size * mapping.moe_ep_size != mapping.tp_size
            or mapping.enable_lm_head_tp_in_adp
            or mapping.dwdp_enabled
        ):
            raise NoTarget("The 16-GPU SM90 BF16 decoder requires PP2 x TP8 with MoE TP/EP=8.")
    elif (
        mapping.world_size != mapping.tp_size
        or mapping.attn_cp_size != 1
        or mapping.moe_tp_size * mapping.moe_ep_size != mapping.world_size
        or mapping.enable_lm_head_tp_in_adp
        or mapping.dwdp_enabled
        or mapping.is_multi_node()
    ):
        raise NoTarget("The text decoder requires single-node attention TP or DP with MoE TP/EP.")
    if not mapping.enable_attention_dp and mapping.tp_size > 1:
        for raw in (
            getattr(llm_args, "allreduce_strategy", None),
            getattr(model_config, "allreduce_strategy", None),
        ):
            if raw is None:
                continue
            name = raw.name if isinstance(raw, AllReduceStrategy) else str(raw).upper()
            if name in ("UB", "LOWPRECISION"):
                raise NoTarget(
                    f"allreduce_strategy={name} is not supported by the direct all-reduce path."
                )
    lb = model_config.moe_load_balancer
    if lb is not None and (
        moe_eplb_mode(model_config) == "online" or getattr(lb, "layer_updates_per_iter", 0) > 0
    ):
        raise NoTarget(
            "Online expert placement is not supported for Nemotron Shortcut yet; use static "
            "placement (moe_config.load_balancer.layer_updates_per_iter: 0)."
        )
    try:
        placement_slots(
            model_config,
            cfg.block_types,
            ("shortcut_moe_attn", "shortcut_moe_gdp"),
            cfg.n_routed_experts,
        )
    except (ValueError, KeyError) as error:
        raise NoTarget(f"Invalid expert placement: {error}") from error
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        if mapping.enable_attention_dp and mapping.world_size > 2:
            raise NoTarget(
                "FORCE_DETERMINISTIC=1 does not support attention DP over more than two ranks."
            )
        if model_config.lora_config is not None:
            raise NoTarget("FORCE_DETERMINISTIC=1 does not support LoRA adapters.")
        if lb is not None and lb.num_slots is not None and lb.num_slots > cfg.n_routed_experts:
            raise NoTarget(
                "FORCE_DETERMINISTIC=1 does not support replicated expert placement slots."
            )
    tp = 1 if mapping.enable_attention_dp else mapping.tp_size
    if (
        cfg.num_attention_heads % tp
        or cfg.vocab_size % tp
        or cfg.gdp_num_heads % tp
        or cfg.intermediate_size % tp
        or not cfg.moe_shared_expert_intermediate_size
        or cfg.moe_shared_expert_intermediate_size % tp
        or cfg.n_routed_experts % mapping.moe_ep_size
        or cfg.moe_intermediate_size % mapping.moe_tp_size
    ):
        raise NoTarget(
            "The checkpoint dimensions do not divide across the selected parallel groups."
        )
    if (
        not cfg.residual_in_fp32
        or cfg.moe_router_bias_space != "logit"
        or cfg.gdp_g_clamp_value is None
    ):
        raise NoTarget("The decoder requires FP32 streams, logit-space routing and clamped GDP.")
    if "full_attention" in cfg.block_types or "shortcut_moe_attn" not in cfg.block_types:
        raise NoTarget(
            "The decoder requires at least one shortcut_moe_attn block and no standalone full_attention blocks."
        )
    if (
        cfg.gdp_num_heads != cfg.gdp_num_groups
        or cfg.gdp_head_dim > cfg.gdp_key_head_dim
        or cfg.gdp_key_head_dim != 128
        or cfg.gdp_conv_kernel not in (2, 3, 4)
        or cfg.num_key_value_heads != 1
        or cfg.head_dim not in (64, 128, 256)
        or cfg.tie_word_embeddings
        or cfg.mlp_hidden_act != "relu2"
        or not cfg.activation_clamp_value
        or not cfg.wide_residual_learned_retention
        or not cfg.moe_use_norm_before_up_proj
        or cfg.moe_shortcut_post_norm
    ):
        raise NoTarget("The checkpoint has unsupported mixer, residual or expert settings.")
    layout = (
        mapping.tp_size if sm90_bf16_pp2 else mapping.world_size,
        mapping.enable_attention_dp,
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    media = bool(getattr(cfg, "media_config", None))
    if media and not llm_args.disable_mm_encoder:
        try:
            check_vision_config(cfg.get_media_config())
        except ValueError as error:
            raise NoTarget(str(error)) from error
    if quant is None:
        if compute_capability == (9, 0):
            if layout not in _EIGHT_RANK_TP_LAYOUTS:
                raise NoTarget(f"Unsupported BF16 text decoder mapping: {layout}.")
            if media:
                from .bf16__sm_90__default.multimodal import (
                    ShortcutBf16Sm90ForConditionalGeneration,
                )

                return ShortcutBf16Sm90ForConditionalGeneration
            from .bf16__sm_90__default.modeling import ShortcutBf16Sm90ForCausalLM

            return ShortcutBf16Sm90ForCausalLM
        if layout not in _FOUR_RANK_LAYOUTS:
            raise NoTarget(f"Unsupported BF16 text decoder mapping: {layout}.")
        if media:
            from .bf16__sm_103__default.multimodal import ShortcutBf16ForConditionalGeneration

            return ShortcutBf16ForConditionalGeneration
        from .bf16__sm_103__default.modeling import ShortcutBf16ForCausalLM

        return ShortcutBf16ForCausalLM
    if quant == QuantAlgo.MXFP8:
        recipe = model_config.quant_config
        if "group_size" in recipe.model_fields_set and recipe.group_size not in (None, 32):
            raise NoTarget("The MXFP8 text decoder requires 32-element scale blocks.")
        if compute_capability == (9, 0):
            if layout not in _SM90_QUANTIZED_LAYOUTS:
                raise NoTarget(f"Unsupported MXFP8 text decoder mapping: {layout}.")
            from .mxfp8__sm_90__default.weights import plan_weights

            try:
                plan_weights(model_config)
            except ValueError as error:
                raise NoTarget(str(error)) from error
            if media:
                from .mxfp8__sm_90__default.multimodal import (
                    ShortcutMxfp8Sm90ForConditionalGeneration,
                )

                return ShortcutMxfp8Sm90ForConditionalGeneration
            from .mxfp8__sm_90__default.modeling import ShortcutMxfp8Sm90ForCausalLM

            return ShortcutMxfp8Sm90ForCausalLM
        if layout not in _QUANTIZED_LAYOUTS or mapping.world_size == 1:
            raise NoTarget(f"Unsupported MXFP8 text decoder mapping: {layout}.")
        from .mxfp8__sm_10x__default.weights import plan_weights

        try:
            plan_weights(model_config)
        except ValueError as error:
            raise NoTarget(str(error)) from error
        if media:
            from .mxfp8__sm_10x__default.multimodal import ShortcutMxfp8ForConditionalGeneration

            return ShortcutMxfp8ForConditionalGeneration
        from .mxfp8__sm_10x__default.modeling import ShortcutMxfp8ForCausalLM

        return ShortcutMxfp8ForCausalLM
    if quant == QuantAlgo.MIXED_PRECISION:
        if compute_capability == (9, 0):
            if layout not in _SM90_QUANTIZED_LAYOUTS:
                raise NoTarget(f"Unsupported mixed-precision text decoder mapping: {layout}.")
            from .nvfp4__sm_90__default.weights import plan_weights

            try:
                plan_weights(model_config)
            except ValueError as error:
                raise NoTarget(str(error)) from error
            if media:
                from .nvfp4__sm_90__default.multimodal import (
                    ShortcutNvfp4Sm90ForConditionalGeneration,
                )

                return ShortcutNvfp4Sm90ForConditionalGeneration
            from .nvfp4__sm_90__default.modeling import ShortcutNvfp4Sm90ForCausalLM

            return ShortcutNvfp4Sm90ForCausalLM
        if layout not in _QUANTIZED_LAYOUTS:
            raise NoTarget(f"Unsupported mixed-precision text decoder mapping: {layout}.")
        from .nvfp4__sm_10x__default.weights import plan_weights

        try:
            plan_weights(model_config)
        except ValueError as error:
            raise NoTarget(str(error)) from error
        if media:
            from .nvfp4__sm_10x__default.multimodal import ShortcutNvfp4ForConditionalGeneration

            return ShortcutNvfp4ForConditionalGeneration
        from .nvfp4__sm_10x__default.modeling import ShortcutNvfp4ForCausalLM

        return ShortcutNvfp4ForCausalLM
    raise NoTarget(f"Unsupported checkpoint precision: {quant}.")


@input_processor_for(NemotronShortcutTextConfig.causal_lm_architecture)
def input_processor(config: Any) -> type | None:
    if not config.media_config:
        return None
    # Importing the module registers the image and video placeholders.
    from .multimodal import ShortcutInputProcessor

    return ShortcutInputProcessor


@recurrent_state_specs(NemotronShortcutTextConfig.causal_lm_architecture)
def recurrent_state_spec(config: Any, *, quant_config: Any = None) -> Any:
    from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
        get_nemotron_shortcut_cache_params,
    )
    from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params

    params = get_nemotron_shortcut_cache_params(config, quant_config=quant_config)
    # The convolution plane packs more sections than the two shared orders describe.
    return recurrent_state_spec_from_mamba_params(
        params, conv_sections=tuple(config.gdp_conv_section_widths)
    )


@recurrent_kv_cache_managers(NemotronShortcutTextConfig.causal_lm_architecture)
def recurrent_kv_cache_manager(config: Any) -> type:
    from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
        NemotronShortcutCacheManager,
    )

    return NemotronShortcutCacheManager
