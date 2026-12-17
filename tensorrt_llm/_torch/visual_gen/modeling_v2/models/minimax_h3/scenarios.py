# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission checks of the MiniMax-H3 pre-quantized scenarios.

A check takes the pipeline config and returns when the scenario serves it; otherwise it raises
:class:`NoScenario` naming the first requirement that failed.
"""

from typing import Optional

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from .fp8_scenarios import check_fp8_sm_103_107_u4, check_fp8_sm_107_u1
from .scenario_types import NoScenario

_NVFP4_ULYSSES_SIZES = (1, 4)


def device_capability() -> Optional[tuple[int, int]]:
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


def _transformer_model_config(config):
    model_configs = getattr(config, "model_configs", None)
    return model_configs.get("transformer") if isinstance(model_configs, dict) else None


def transformer_quant_config(config):
    model_config = _transformer_model_config(config)
    quant_config = getattr(model_config, "quant_config", None)
    return getattr(config, "quant_config", None) if quant_config is None else quant_config


def transformer_dynamic_weight_quant(config) -> bool:
    model_config = _transformer_model_config(config)
    dynamic = getattr(model_config, "dynamic_weight_quant", None)
    return bool(getattr(config, "dynamic_weight_quant", False) if dynamic is None else dynamic)


def ulysses_size(config) -> int:
    mapping = getattr(config, "visual_gen_mapping", None)
    return 1 if mapping is None else int(mapping.ulysses_size or 1)


def check_nvfp4_sm_107_u1_u4(config) -> None:
    """Static NVFP4, SM107, U1/U4 and cuDNN with per-tensor FP8 Q/K/V."""
    capability = device_capability()
    if capability != (10, 7):
        raise NoScenario(f"needs an SM 107 device, found {capability}")
    dynamic = transformer_dynamic_weight_quant(config)
    quant_algo = getattr(transformer_quant_config(config), "quant_algo", None)
    if quant_algo != QuantAlgo.NVFP4 or dynamic:
        raise NoScenario(
            "needs a pre-quantized NVFP4 transformer checkpoint (dynamic_weight_quant=False); "
            f"found quant_algo={quant_algo}, dynamic_weight_quant={dynamic}"
        )
    model = _transformer_model_config(config)
    if getattr(config, "force_dynamic_quantization", False) or getattr(
        model, "force_dynamic_quantization", False
    ):
        raise NoScenario("needs static calibrated activation scales")
    if getattr(getattr(config, "cuda_graph", None), "enable", False):
        raise NoScenario("does not serve whole-model CUDA graphs")
    if getattr(getattr(config, "torch_compile", None), "enable_fullgraph", False):
        raise NoScenario("does not serve fullgraph compilation")
    if getattr(getattr(config, "cpu_offload_config", None), "enable", False):
        raise NoScenario("needs resident transformer weights")
    if getattr(config, "runtime_lora", None) is not None:
        raise NoScenario("does not serve runtime LoRA with packed NVFP4 activations")
    if getattr(config, "cache", None) is not None:
        raise NoScenario("does not serve diffusion cache approximations")
    if getattr(transformer_quant_config(config), "ignore_steps", None):
        raise NoScenario("does not serve per-step Linear quantization exclusions")
    if getattr(model, "torch_dtype", None) != torch.bfloat16:
        raise NoScenario("needs a BF16 transformer activation dtype")
    attention = getattr(config, "attention", None)
    if getattr(attention, "sparse_attention_config", None) is not None:
        raise NoScenario("needs dense attention")
    mapping = getattr(config, "visual_gen_mapping", None)
    if mapping is not None and getattr(mapping, "ring_size", 1) != 1:
        raise NoScenario("does not serve ring parallelism")
    if mapping is not None and getattr(mapping, "cp_size", 1) != 1:
        raise NoScenario("needs CP=1")
    pretrained = getattr(model, "pretrained_config", None)
    hidden = getattr(pretrained, "hidden_size", 0)
    if (
        hidden <= 0
        or hidden > 6144
        or hidden % 64
        or getattr(pretrained, "attention_head_dim", 0) != 128
    ):
        raise NoScenario("needs hidden_size divisible by 64 up to 6144 and head_dim=128")
    backend = str(getattr(attention, "backend", "")).upper()
    if backend != "CUDNN":
        raise NoScenario(f"needs attention.backend=CUDNN, found {backend!r}")
    recipe = getattr(attention, "quant_attention_config", None)
    if (
        recipe is None
        or recipe.qk_dtype != "fp8"
        or recipe.v_dtype != "fp8"
        or getattr(recipe, "ignore", None)
        or getattr(recipe, "ignore_steps", None)
    ):
        raise NoScenario("needs the per-tensor FP8 attention recipe (qk_dtype=v_dtype='fp8')")
    ulysses = ulysses_size(config)
    if ulysses not in _NVFP4_ULYSSES_SIZES or (
        mapping is not None and getattr(mapping, "world_size", ulysses) != ulysses
    ):
        raise NoScenario(f"serves Ulysses 1 or 4, found {ulysses}")
    tp_size = getattr(getattr(config, "mapping", None), "tp_size", 1)
    if tp_size > 1:
        raise NoScenario(f"serves tp_size=1, found {tp_size}")
    if getattr(getattr(config, "parallel", None), "async_ulysses", False):
        raise NoScenario("serves the packed FP8 Ulysses exchange, not async_ulysses")


def select_scenario(config) -> str | None:
    """Select an admitted optimization; unmatched configurations retain the family path."""
    # Every scenario needs cuDNN attention: other backends are settled without a device query.
    backend = str(getattr(getattr(config, "attention", None), "backend", "")).upper()
    if backend != "CUDNN":
        return None
    for name, check in (
        ("nvfp4_sm107_u1_u4", check_nvfp4_sm_107_u1_u4),
        ("fp8_sm107_u1", check_fp8_sm_107_u1),
        ("fp8_sm103_107_u4", check_fp8_sm_103_107_u4),
    ):
        try:
            check(config)
        except NoScenario:
            continue
        return name
    return None
