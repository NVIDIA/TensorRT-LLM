# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Routing and runtime capability registration for Mistral 5 Flash Modeling V2."""

from __future__ import annotations

from typing import Any

import torch

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import LoadFormat
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    input_processor_for,
    recurrent_kv_cache_managers,
    recurrent_state_dtypes,
    recurrent_state_specs,
    routes,
)
from . import archs

# Admitted (world_size, enable_attention_dp, moe_tp_size, moe_ep_size) layouts.
# The 240.52 GiB MXFP4-expert checkpoint requires at least 2 GPUs on SM103 / >=240 GiB SM107,
# and at least 4 GPUs on SM100 / <240 GiB SM107.
_ADMITTED_WORLD_SIZES = frozenset({2, 4, 8})
_ADMITTED_LAYOUTS = frozenset(
    {
        (world, dp, moe_tp, world // moe_tp)
        for world in _ADMITTED_WORLD_SIZES
        for dp in (False, True)
        for moe_tp in (1, 2, 4, 8)
        if world % moe_tp == 0
    }
)
# Dedicated SM103 DEP target additionally serves 16-GPU attention-DP + EP16.
_SM103_EXTRA_LAYOUTS = frozenset({(16, True, 1, 16)})
_ADMITTED_KV_CACHE_QUANTS = frozenset({None, QuantAlgo.FP8, "fp8_ds_mla"})


def _device_memory_gib() -> float | None:
    """Return total HBM (GiB) of the current CUDA device, or None on CPU-only hosts."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30


def _min_world_size(compute_capability: tuple[int, int], per_gpu_gib: float | None) -> int:
    """Minimum rank count required for this architecture and per-GPU memory capacity."""
    if compute_capability == archs.SM_100:
        return archs.MIN_WORLD_SIZE_SM100
    if (
        compute_capability == archs.SM_107
        and per_gpu_gib is not None
        and per_gpu_gib < archs.MIN_FULL_LAYOUT_GIB
    ):
        return archs.MIN_WORLD_SIZE_SM100
    return archs.MIN_WORLD_SIZE


def _check_vision_config(vision_config: Any) -> None:
    """Validate Pixtral vision configuration invariants before admitting multimodal targets."""
    if vision_config.patch_size <= 0 or vision_config.spatial_merge_size <= 0:
        raise NoTarget("Vision encoder requires positive patch_size and spatial_merge_size.")
    if vision_config.hidden_size % vision_config.num_attention_heads != 0:
        raise NoTarget("Vision hidden_size must be divisible by num_attention_heads.")
    if vision_config.mm_projector_id != "patch_merge":
        raise NoTarget(
            f"Mistral 5 Flash vision supports mm_projector_id='patch_merge'; "
            f"got {vision_config.mm_projector_id!r}."
        )


def _check_cache_transceiver(llm_args: Any) -> None:
    """Admit disaggregated serving only with the Python NIXL cache transceiver."""
    transceiver = getattr(llm_args, "cache_transceiver_config", None)
    if transceiver is None or getattr(transceiver, "backend", None) is None:
        return
    if hasattr(transceiver, "_resolve_default_backend"):
        backend, _ = transceiver._resolve_default_backend()
    else:
        raw_backend = transceiver.backend
        backend = "NIXL" if raw_backend == "DEFAULT" else raw_backend
    if backend != "NIXL":
        raise NoTarget(
            "Mistral 5 Flash disaggregated serving requires the NIXL cache transceiver backend "
            f"(got backend={backend!r})."
        )
    runtime = getattr(transceiver, "transceiver_runtime", "PYTHON")
    if runtime not in ("PYTHON", "auto"):
        raise NoTarget(
            "Mistral 5 Flash disaggregated serving requires the Python cache transceiver "
            f"runtime (transceiver_runtime='PYTHON' or 'auto'); got {runtime!r}."
        )


def _validate_mistral_5_flash(
    model_config: Any, llm_args: Any, compute_capability: tuple[int, int]
) -> bool:
    """Validate deployment constraints and return whether vision should be enabled."""
    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    cfg = model_config.pretrained_config
    mapping = model_config.mapping

    if not archs.served(compute_capability):
        raise NoTarget(f"Mistral 5 Flash Phase 1 requires {archs.served_names()}.")
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget("Mistral 5 Flash requires attn_backend='TRTLLM'.")
    if llm_args.torch_compile_config is not None:
        raise NoTarget("Mistral 5 Flash requires torch_compile_config=None.")
    load_format = getattr(llm_args, "load_format", LoadFormat.AUTO)
    if load_format is not None and load_format != LoadFormat.AUTO:
        if not (isinstance(load_format, str) and load_format.lower() == "auto"):
            raw_format = getattr(load_format, "name", load_format)
            raise NoTarget(
                f"Mistral 5 Flash requires load_format=AUTO; got load_format={raw_format!r}."
            )
    if (
        getattr(model_config, "lora_config", None) is not None
        or getattr(llm_args, "lora_config", None) is not None
    ):
        raise NoTarget("Mistral 5 Flash does not support LoRA adapters.")

    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget("Mistral 5 Flash requires BF16 activations.")

    quant = model_config.quant_config.quant_algo if model_config.quant_config is not None else None
    if quant not in (None, QuantAlgo.W4A16_MXFP4):
        raise NoTarget(
            f"Mistral 5 Flash Phase 1 supports W4A16_MXFP4 or unquantized config; got {quant}."
        )
    if not getattr(cfg, "mxfp4_routed_experts", False):
        raise NoTarget("Mistral 5 Flash Phase 1 target requires MXFP4 routed experts.")

    per_gpu_gib = _device_memory_gib()
    min_world_size = _min_world_size(compute_capability, per_gpu_gib)
    if mapping.world_size < min_world_size:
        raise NoTarget(
            f"Mistral 5 Flash ({archs.CHECKPOINT_WEIGHT_GIB:.2f} GiB checkpoint) requires at "
            f"least {min_world_size} GPUs on SM{compute_capability[0]}{compute_capability[1]}"
            f"{'' if per_gpu_gib is None else f' ({per_gpu_gib:.1f} GiB/GPU)'}; "
            f"got world_size={mapping.world_size}."
        )
    if per_gpu_gib is not None:
        total_memory_gib = mapping.world_size * per_gpu_gib
        if total_memory_gib < archs.MIN_TOTAL_MEMORY_GIB:
            raise NoTarget(
                f"Mistral 5 Flash requires at least {archs.MIN_TOTAL_MEMORY_GIB:.1f} GiB of "
                f"aggregate device memory; got {total_memory_gib:.1f} GiB across "
                f"world_size={mapping.world_size} ({per_gpu_gib:.1f} GiB/GPU)."
            )
    if (
        mapping.pp_size != 1
        or mapping.world_size != mapping.tp_size
        or mapping.attn_cp_size != 1
        or mapping.moe_tp_size * mapping.moe_ep_size != mapping.world_size
        or getattr(mapping, "enable_lm_head_tp_in_adp", False)
        or getattr(mapping, "dwdp_enabled", False)
    ):
        raise NoTarget(
            "Mistral 5 Flash requires PP1 with TP/ADP attention and moe_tp * moe_ep == world_size."
        )

    layout = (
        mapping.world_size,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    is_sm103 = compute_capability == archs.SM_103
    admitted_layouts = (_ADMITTED_LAYOUTS | _SM103_EXTRA_LAYOUTS) if is_sm103 else _ADMITTED_LAYOUTS
    if layout not in admitted_layouts:
        extra_msg = " (plus DEP16 on SM103)" if is_sm103 else ""
        raise NoTarget(
            f"Unsupported Mistral 5 Flash parallel layout {layout}; "
            f"admitted world sizes are {sorted(_ADMITTED_WORLD_SIZES)}{extra_msg}."
        )

    if not mapping.enable_attention_dp and mapping.tp_size > 1:
        for raw in (
            getattr(llm_args, "allreduce_strategy", None),
            getattr(model_config, "allreduce_strategy", None),
        ):
            if raw is None:
                continue
            name = raw.name if isinstance(raw, AllReduceStrategy) else str(raw).upper()
            if name in ("UB", "LOWPRECISION"):
                raise NoTarget(f"allreduce_strategy={name} is not supported by Mistral 5 Flash.")

    kv_quant = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv_quant == QuantAlgo.NVFP4:
        raise NoTarget(
            "Mistral 5 Flash does not support NVFP4 KV cache; use BF16 (auto), fp8, or fp8_ds_mla."
        )
    if kv_quant not in _ADMITTED_KV_CACHE_QUANTS:
        raise NoTarget(
            "Mistral 5 Flash supports BF16 (auto), fp8, and fp8_ds_mla KV caches; "
            f"got kv_cache_quant={kv_quant!r}."
        )
    if kv_quant is not None and cfg.head_dim != 256:
        raise NoTarget(
            "Mistral 5 Flash FP8 KV cache requires head_dim=256 "
            f"(got head_dim={cfg.head_dim} with kv_cache_quant={kv_quant!r})."
        )
    if cfg.index_topk is not None:
        if cfg.index_topk != 2048:
            raise NoTarget(
                "Mistral 5 Flash sparse DSA fast path requires index_topk=2048 "
                f"(got index_topk={cfg.index_topk})."
            )
        index_head_dim = getattr(cfg, "index_head_dim", None)
        if index_head_dim != 128:
            raise NoTarget(
                "Mistral 5 Flash sparse DSA fast path requires index_head_dim=128 "
                f"(got index_head_dim={index_head_dim})."
            )
        index_n_heads = getattr(cfg, "index_n_heads", None)
        if index_n_heads is None or not (1 <= index_n_heads <= 32):
            raise NoTarget(
                "Mistral 5 Flash sparse DSA fast path requires 1 <= index_n_heads <= 32 "
                f"(got index_n_heads={index_n_heads})."
            )

    _check_cache_transceiver(llm_args)

    cache = llm_args.kv_cache_config
    if cache.max_attention_window is not None:
        raise NoTarget("Mistral 5 Flash requires kv_cache_config.max_attention_window=None.")
    host_cache_size = getattr(cache, "host_cache_size", 0) or 0
    if host_cache_size > 0 and not is_sm103:
        raise NoTarget(
            "Mistral 5 Flash default target does not support KV cache host offload "
            f"(got kv_cache_config.host_cache_size={host_cache_size})."
        )
    disk_cache_size = getattr(cache, "disk_cache_size", 0) or 0
    if disk_cache_size > 0 and not is_sm103:
        raise NoTarget(
            "Mistral 5 Flash default target does not support KV cache disk offload "
            f"(got kv_cache_config.disk_cache_size={disk_cache_size})."
        )
    if getattr(llm_args, "enable_locality_domains", False):
        raise NoTarget("Mistral 5 Flash requires enable_locality_domains=False.")
    if getattr(cache, "enable_kv_pool_rebalance", False):
        raise NoTarget("Mistral 5 Flash requires kv_cache_config.enable_kv_pool_rebalance=False.")
    if (
        effective_mamba_ssm_cache_dtype(model_config, cache.mamba_ssm_cache_dtype) != torch.float32
        or cache.mamba_ssm_stochastic_rounding
    ):
        raise NoTarget(
            "Mistral 5 Flash requires FP32 recurrent GDP state without stochastic rounding."
        )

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
            or not getattr(cfg, "mtp_num_hidden_layers", 0)
        ):
            raise NoTarget(
                "Mistral 5 Flash MTP requires one-model linear MTP with a repeated draft layer."
            )
        if getattr(spec, "draft_lm_head_dtype", "auto") != "auto":
            raise NoTarget(
                "Mistral 5 Flash MTP requires draft_lm_head_dtype='auto' (checkpoint dtype)."
            )
        if getattr(spec, "draft_moe_dtype", "auto") != "auto":
            raise NoTarget(
                "Mistral 5 Flash MTP requires draft_moe_dtype='auto' (checkpoint dtype)."
            )
        if getattr(spec, "moe_backend", None) not in (None, "AUTO"):
            raise NoTarget(
                "Mistral 5 Flash MTP uses the decoder's MXFP4 expert backend "
                "(moe_backend must be None or 'AUTO')."
            )
        if getattr(spec, "use_relaxed_acceptance_for_thinking", False):
            raise NoTarget(
                "Mistral 5 Flash MTP does not support use_relaxed_acceptance_for_thinking."
            )
        if getattr(spec, "draft_len_schedule", None) is not None:
            raise NoTarget(
                "Mistral 5 Flash MTP requires a fixed draft length (draft_len_schedule=None)."
            )
        if spec.use_rejection_sampling:
            raise NoTarget(
                "Mistral 5 Flash repeated MTP layer requires token IDs without rejection-sampling padding."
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
            "Mistral 5 Flash checkpoint dimensions do not divide evenly across parallel ranks."
        )

    if (
        not cfg.residual_in_fp32
        or cfg.moe_router_bias_space != "logit"
        or cfg.gdp_g_clamp_value is None
        or cfg.gdp_num_heads != cfg.gdp_num_groups
        or cfg.gdp_key_head_dim != 128
        or cfg.gdp_head_dim > cfg.gdp_key_head_dim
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
        raise NoTarget(
            "Mistral 5 Flash checkpoint has unsupported mixer, residual, or MoE settings."
        )

    if "full_attention" in cfg.block_types or "shortcut_moe_attn" not in cfg.block_types:
        raise NoTarget(
            "Mistral 5 Flash requires shortcut_moe_attn blocks and no standalone full_attention blocks."
        )

    has_vision = bool(getattr(cfg, "vision_config", None))
    disable_mm = bool(
        getattr(llm_args, "disable_mm_encoder", False)
        or getattr(model_config, "disable_mm_encoder", False)
    )
    if has_vision and not disable_mm:
        _check_vision_config(cfg.vision_config)
    return has_vision


def _route_target_kind(
    model_config: Any, llm_args: Any, compute_capability: tuple[int, int]
) -> tuple[str, bool]:
    """Validate deployment constraints and select ``(target_key, has_vision)``."""
    has_vision = _validate_mistral_5_flash(model_config, llm_args, compute_capability)
    if compute_capability == archs.SM_103:
        target_key = "sm103_dep" if bool(model_config.mapping.enable_attention_dp) else "sm103_tep"
        return target_key, has_vision
    return "default", has_vision


@routes(
    Mistral5FlashConfig.causal_lm_architecture,
    Mistral5FlashConfig.conditional_generation_architecture,
    has_builtin=False,
)
def route(model_config: Any, llm_args: Any, compute_capability: tuple[int, int]) -> type:
    """Route Mistral 5 Flash requests to SM103 TEP/DEP or SM100/SM107 default targets."""
    target_key, has_vision = _route_target_kind(model_config, llm_args, compute_capability)
    if target_key == "sm103_dep":
        if has_vision:
            from .mxfp4__sm_103__dep.multimodal import (
                Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
            )

            return Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2
        from .mxfp4__sm_103__dep.modeling import Mistral5FlashMxfp4Sm103DepForCausalLM

        return Mistral5FlashMxfp4Sm103DepForCausalLM
    if target_key == "sm103_tep":
        if has_vision:
            from .mxfp4__sm_103__tep.multimodal import (
                Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
            )

            return Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
        from .mxfp4__sm_103__tep.modeling import Mistral5FlashMxfp4Sm103TepForCausalLM

        return Mistral5FlashMxfp4Sm103TepForCausalLM
    if has_vision:
        from .mxfp4__sm_10x__default.multimodal import Mistral5FlashMxfp4ForConditionalGenerationV2

        return Mistral5FlashMxfp4ForConditionalGenerationV2
    from .mxfp4__sm_10x__default.modeling import Mistral5FlashMxfp4ForCausalLM

    return Mistral5FlashMxfp4ForCausalLM


route_causal_lm = route
route_conditional_generation = route


@input_processor_for(
    Mistral5FlashConfig.causal_lm_architecture,
    Mistral5FlashConfig.conditional_generation_architecture,
)
def input_processor(config: Any) -> type | None:
    """Return the Tekken v15 multimodal input processor when vision is configured."""
    if getattr(config, "vision_config", None) is None:
        return None
    from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY

    from .input_processor import PLACEHOLDER_METADATA, Mistral5FlashInputProcessor

    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        Mistral5FlashConfig.model_type,
        PLACEHOLDER_METADATA,
        registrant_module=__name__,
    )
    Mistral5FlashInputProcessor._registered_model_type = Mistral5FlashConfig.model_type
    return Mistral5FlashInputProcessor


@recurrent_state_dtypes(
    Mistral5FlashConfig.model_type,
    architectures=(
        Mistral5FlashConfig.causal_lm_architecture,
        Mistral5FlashConfig.conditional_generation_architecture,
    ),
)
def recurrent_state_dtype(
    pretrained_config: Any,
    requested_dtype: torch.dtype | None,
    stochastic_rounding: bool,
) -> torch.dtype:
    """Default Mistral 5 Flash GDP recurrent state to FP32."""
    del stochastic_rounding
    from tensorrt_llm._torch.pyexecutor.config_utils import resolve_ssm_cache_dtype

    return requested_dtype or resolve_ssm_cache_dtype(pretrained_config) or torch.float32


@recurrent_state_specs(
    Mistral5FlashConfig.causal_lm_architecture,
    Mistral5FlashConfig.conditional_generation_architecture,
)
def recurrent_state_spec(config: Any, *, quant_config: Any = None) -> Any:
    """Build GDP recurrent state and Householder conv-section specs."""
    from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params

    from .cache_manager import get_mistral_5_flash_cache_params

    params = get_mistral_5_flash_cache_params(config, quant_config=quant_config)
    return recurrent_state_spec_from_mamba_params(
        params, conv_sections=tuple(config.gdp_conv_section_widths)
    )


@recurrent_kv_cache_managers(
    Mistral5FlashConfig.causal_lm_architecture,
    Mistral5FlashConfig.conditional_generation_architecture,
)
def recurrent_kv_cache_manager(config: Any) -> type:
    """Return the Mistral 5 Flash hybrid KV + FP8 indexer + GDP cache manager class."""
    del config
    from .cache_manager import Mistral5FlashCacheManager

    return Mistral5FlashCacheManager
