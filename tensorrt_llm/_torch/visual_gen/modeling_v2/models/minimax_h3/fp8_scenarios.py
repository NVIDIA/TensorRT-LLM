# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission of the fixed static-FP8 H3 deployments."""

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from .kernels.fp8_u1_gate_up_swiglu import AVAILABLE as GATE_UP_AVAILABLE
from .kernels.fp8_u1_projection_residual import AVAILABLE as PROJECTION_AVAILABLE
from .scenario_types import NoScenario


def _check_common(config):
    model_configs = getattr(config, "model_configs", None)
    model = model_configs.get("transformer") if isinstance(model_configs, dict) else None
    quant = getattr(model, "quant_config", None) or getattr(config, "quant_config", None)
    dynamic = getattr(model, "dynamic_weight_quant", None)
    dynamic = getattr(config, "dynamic_weight_quant", False) if dynamic is None else dynamic
    if (
        getattr(quant, "quant_algo", None) != QuantAlgo.FP8
        or dynamic
        or getattr(config, "force_dynamic_quantization", False)
        or getattr(model, "force_dynamic_quantization", False)
        or getattr(quant, "ignore_steps", None)
    ):
        raise NoScenario("FP8 scenarios require a static per-tensor FP8 checkpoint")
    pretrained = getattr(model, "pretrained_config", None)
    if (
        getattr(model, "torch_dtype", None) != torch.bfloat16
        or getattr(pretrained, "num_attention_heads", None) != 56
        or getattr(pretrained, "attention_head_dim", None) != 128
        or getattr(pretrained, "hidden_size", None) != 5376
        or getattr(pretrained, "num_layers", None) != 50
    ):
        raise NoScenario("FP8 scenarios require the 50-block BF16 H3 with 56 heads of width 128")
    attention = config.attention
    recipe = attention.quant_attention_config
    if (
        str(attention.backend).upper() != "CUDNN"
        or attention.sparse_attention_config is not None
        or recipe is None
        or recipe.qk_dtype != "fp8"
        or recipe.v_dtype != "fp8"
        or getattr(recipe, "ignore", None)
        or getattr(recipe, "ignore_steps", None)
    ):
        raise NoScenario("FP8 scenarios require dense CUDNN FP8 Q/K/V in every block and step")
    if (
        config.mapping.tp_size != 1
        or config.parallel.async_ulysses
        or getattr(config.parallel, "ring_size", 1) != 1
    ):
        raise NoScenario("FP8 scenarios require TP=1 and synchronous Ulysses")
    mapping = config.visual_gen_mapping
    if mapping is not None and getattr(mapping, "cp_size", 1) != 1:
        raise NoScenario("FP8 scenarios require CP=1")
    if (
        config.cuda_graph.enable
        or config.torch_compile.enable_fullgraph
        or config.cpu_offload_config.enable
        or config.runtime_lora is not None
        or config.cache is not None
    ):
        raise NoScenario(
            "FP8 scenarios require resident immutable weights and no whole-model graphs"
        )
    return model, quant, mapping


def check_fp8_sm_107_u1(config) -> None:
    """Admit the compiled U1 fusion with whole-block FP8/BF16 exclusions."""
    if not GATE_UP_AVAILABLE or not PROJECTION_AVAILABLE:
        raise NoScenario("FP8 U1 requires Rubin CuTe DSL helpers")
    if not torch.cuda.is_available():
        raise NoScenario("FP8 U1 requires CUDA")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (properties.major, properties.minor, properties.multi_processor_count) != (10, 7, 212):
        raise NoScenario("FP8 U1 requires SM107 with 212 SMs")
    _, quant, mapping = _check_common(config)
    if (
        (mapping is not None and (mapping.ulysses_size != 1 or mapping.world_size != 1))
        or config.parallel.parallel_vae_size != 1
        or not config.torch_compile.enable
    ):
        raise NoScenario("FP8 U1 requires one GPU, one VAE rank and torch.compile")
    main_linears = {
        "attn.qkv_proj": ("attn.to_q", "attn.to_k", "attn.to_v"),
        "attn.to_out.0": ("attn.to_out.0",),
        "ff.gate_up_proj": ("ff.net.0.proj",),
        "ff.down_proj": ("ff.net.2",),
    }
    fused = 0
    for index in range(50):
        prefix = f"transformer_blocks.{index}."
        excluded = []
        for name, members in main_linears.items():
            flags = [quant.is_module_excluded_from_quantization(prefix + m) for m in members]
            whole = quant.is_module_excluded_from_quantization(prefix + name) or all(flags)
            if not whole and any(flags):
                raise NoScenario("FP8 U1 does not serve partially excluded fused projections")
            excluded.append(whole)
        if any(excluded) and not all(excluded):
            raise NoScenario("FP8 U1 requires all four main Linears to share a block precision")
        fused += not any(excluded)
    if not fused:
        raise NoScenario("FP8 U1 requires at least one FP8 block")


def check_fp8_sm_103_107_u4(config) -> None:
    """Admit four synchronous Ulysses ranks on SM103 or SM107."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 3),
        (10, 7),
    ):
        raise NoScenario("FP8 U4 requires SM103 or SM107")
    _, _, mapping = _check_common(config)
    if mapping is None or mapping.ulysses_size != 4 or mapping.world_size != 4:
        raise NoScenario("FP8 U4 requires exactly four Ulysses ranks")
