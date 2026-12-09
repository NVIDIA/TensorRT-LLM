# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route the mixed NVFP4 Ultra checkpoint to its four-GPU GB200 ModelCore."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes
from .adp_moe_config import compact_moe_enabled

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_ULTRA_GEOMETRY = {
    "hidden_size": 8192,
    "mamba_num_heads": 256,
    "mamba_head_dim": 64,
    "n_groups": 8,
    "ssm_state_size": 128,
    "num_attention_heads": 64,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "n_routed_experts": 512,
    "num_experts_per_tok": 22,
    "moe_intermediate_size": 5120,
    "moe_latent_size": 2048,
    "moe_shared_expert_intermediate_size": 10240,
}
_ULTRA_BLOCK_KINDS = frozenset({"mamba", "attention", "moe"})


@routes("NemotronHForCausalLM")
def route(
    model_config: ModelConfig,
    llm_args: TorchLlmArgs,
    compute_capability: tuple[int, int],
) -> type:
    config = model_config.pretrained_config
    mismatches = {
        name: getattr(config, name, None)
        for name, value in _ULTRA_GEOMETRY.items()
        if getattr(config, name, None) != value
    }
    blocks = frozenset(getattr(config, "layers_block_type", None) or ())
    if mismatches or blocks != _ULTRA_BLOCK_KINDS:
        raise NoTarget(
            f"expected Ultra geometry and block types, got {mismatches}, {sorted(blocks)}"
        )
    if compute_capability != (10, 0):
        raise NoTarget(f"Ultra NVFP4 TP4/EP4 requires sm_100, got {compute_capability}")
    quant_algo = model_config.quant_config.quant_algo
    if quant_algo != QuantAlgo.MIXED_PRECISION:
        raise NoTarget(f"Ultra NVFP4 requires MIXED_PRECISION weights, got {quant_algo}")
    layer_quants = model_config.quant_config_dict or {}
    for layer, kind in enumerate(config.layers_block_type):
        if kind != "moe":
            continue
        prefix = f"backbone.layers.{layer}.mixer.experts"
        group_quant = layer_quants.get(prefix)
        for expert in range(config.n_routed_experts):
            for projection in ("up_proj", "down_proj"):
                name = f"{prefix}.{expert}.{projection}"
                quant = layer_quants.get(name, group_quant)
                if quant is None or quant.quant_algo != QuantAlgo.NVFP4:
                    raise NoTarget(f"Ultra requires NVFP4 main-layer routed experts: {name}")
    if engine_kv_cache_quant_algo(model_config, llm_args) != QuantAlgo.FP8:
        raise NoTarget("Ultra NVFP4 requires an FP8 KV cache")
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget(f"Ultra NVFP4 requires BF16 activations, got {model_config.torch_dtype}")

    mapping = model_config.mapping
    layout = (
        mapping.world_size,
        mapping.tp_size,
        mapping.attn_tp_size,
        mapping.moe_tp_size,
        mapping.moe_ep_size,
        mapping.pp_size,
        mapping.cp_size,
        mapping.moe_cluster_size,
    )
    if layout != (4, 4, 4, 1, 4, 1, 1, 1) or mapping.is_multi_node():
        raise NoTarget(
            "Ultra NVFP4 requires single-node attention TP4 or DP4 and MoE EP4; "
            f"got (world, tp, attn_tp, moe_tp, moe_ep, pp, cp, moe_cluster)={layout}, "
            f"attention_dp={mapping.enable_attention_dp}, multi_node={mapping.is_multi_node()}"
        )
    if mapping.enable_attention_dp and mapping.enable_lm_head_tp_in_adp:
        raise NoTarget("Ultra ADP4 requires a full-vocabulary LM head on each rank")

    if llm_args.lora_config is not None:
        raise NoTarget("Ultra NVFP4 TP4/EP4 does not implement LoRA")
    spec = model_config.spec_config
    if spec is not None:
        if (
            not spec.spec_dec_mode.is_mtp_eagle_one_model()
            or spec.use_dynamic_tree
            or spec.uses_replacement_heads
            or spec.sa_config is not None
            or getattr(config, "num_nextn_predict_layers", None) != 1
            or tuple(getattr(config, "mtp_layers_block_type", None) or ()) != ("attention", "moe")
        ):
            raise NoTarget(
                "Ultra requires linear one-engine MTP with an embedded attention/MoE head"
            )
        if not 1 <= spec.max_draft_len <= 5 or spec.draft_moe_dtype != "auto":
            raise NoTarget(
                "Ultra MTP supports 1–5 draft tokens and the checkpoint's BF16 draft MoE"
            )
    if (llm_args.max_beam_width or 1) != 1 or llm_args.ray_worker_extension_cls is not None:
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires beam width 1 and immutable weights")
    if llm_args.prefill_cuda_graph_backend.value == "piecewise":
        raise NoTarget("Ultra NVFP4 TP4/EP4 does not implement piecewise prefill graphs")
    if llm_args.prefill_cuda_graph_backend.value == "breakable" and not mapping.enable_attention_dp:
        raise NoTarget("Ultra TEP4 does not implement breakable prefill graphs")
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires the TRTLLM attention backend")
    moe_backend = str(model_config.moe_backend_requested).upper()
    if os.environ.get("TRTLLM_ULTRA_ADP4_UNPAD_MOE", "0") == "1" and (
        not mapping.enable_attention_dp
        or moe_backend != "CUTEDSL"
        or not compact_moe_enabled(moe_backend)
        or llm_args.prefill_cuda_graph_backend.value != "disabled"
        or mpi_disabled()
    ):
        raise NoTarget(
            "Ultra unpadded prefill MoE requires MPI ADP4, CUTEDSL, compact MoE exchange and eager prefill"
        )
    allowed_backends = {"AUTO", "TRTLLM"}
    if mapping.enable_attention_dp:
        allowed_backends.add("CUTEDSL")
    if moe_backend not in allowed_backends or llm_args.moe_config.load_balancer is not None:
        raise NoTarget(
            "Ultra NVFP4 uses TRTLLM-Gen, or CuteDSL with ADP4, and fixed contiguous expert windows"
        )

    cache = llm_args.kv_cache_config
    if cache.use_kv_cache_manager_v2 is not True:
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires KV cache manager V2")
    if llm_args.kv_cache_compression_config is not None:
        raise NoTarget("Ultra NVFP4 TP4/EP4 requires uncompressed KV")

    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    state_dtype = effective_mamba_ssm_cache_dtype(model_config, cache.mamba_ssm_cache_dtype)
    if state_dtype not in {torch.float16, torch.float32}:
        raise NoTarget(f"Ultra NVFP4 TP4/EP4 requires FP16 or FP32 SSM state, got {state_dtype}")
    if cache.mamba_ssm_stochastic_rounding and state_dtype != torch.float16:
        raise NoTarget("Ultra Mamba stochastic rounding requires FP16 SSM state")

    if mapping.enable_attention_dp:
        from .nemotron3_ultra_nvfp4__sm_100__dep4.modeling import (
            ModelingV2Nemotron3UltraNvfp4Sm100Dep4,
            ModelingV2Nemotron3UltraNvfp4Sm100Dep4CuteDsl,
        )

        if moe_backend == "CUTEDSL":
            return ModelingV2Nemotron3UltraNvfp4Sm100Dep4CuteDsl
        return ModelingV2Nemotron3UltraNvfp4Sm100Dep4

    from .nemotron3_ultra_nvfp4__sm_100__tep4.modeling import ModelingV2Nemotron3UltraNvfp4Sm100Tep4

    return ModelingV2Nemotron3UltraNvfp4Sm100Tep4
