# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission checks of the MiniMax-H3 pre-quantized scenarios.

A check takes the pipeline config and returns when the scenario serves it; otherwise it raises
:class:`NoScenario` naming the first requirement that failed.
"""

from typing import Optional

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from .checkpoint import is_mixed_precision, load_mixed_precision_quant_configs

_NVFP4_ULYSSES_SIZES = (1, 4)
_NVFP4_LAYER_ALGOS = (QuantAlgo.NVFP4, QuantAlgo.FP8)


class NoScenario(Exception):
    """The scenario does not serve the configuration."""


def device_capability() -> Optional[tuple[int, int]]:
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


def transformer_quant_config(config):
    model_config = config.model_configs.get("transformer")
    quant_config = getattr(model_config, "quant_config", None)
    return config.quant_config if quant_config is None else quant_config


def transformer_dynamic_weight_quant(config) -> bool:
    model_config = config.model_configs.get("transformer")
    dynamic = getattr(model_config, "dynamic_weight_quant", None)
    return bool(config.dynamic_weight_quant if dynamic is None else dynamic)


def transformer_layer_quant(config) -> Optional[dict]:
    """The per-layer table of a MIXED_PRECISION transformer checkpoint, else None.

    The table is parsed from the checkpoint metadata, as the transformer does at construction.
    """
    model_config = config.model_configs.get("transformer")
    pretrained_config = getattr(model_config, "pretrained_config", None)
    checkpoint_quant = getattr(pretrained_config, "quantization_config", None)
    if not is_mixed_precision(checkpoint_quant):
        return None
    try:
        layers, _, _ = load_mixed_precision_quant_configs(checkpoint_quant)
    except ValueError as error:
        raise NoScenario(f"the MIXED_PRECISION checkpoint metadata is invalid: {error}") from error
    return layers


def ulysses_size(config) -> int:
    mapping = config.visual_gen_mapping
    return 1 if mapping is None else int(mapping.ulysses_size or 1)


def check_nvfp4_sm_107_u1_u4(config) -> None:
    """Static NVFP4 Linears, SM 107, Ulysses 1 or 4, cuDNN attention with FP8 Q, K and V.

    A MIXED_PRECISION checkpoint is served when every listed Linear is static NVFP4 or static
    per-tensor FP8, whatever algorithm most of its Linears carry.
    """
    capability = device_capability()
    if capability != (10, 7):
        raise NoScenario(f"needs an SM 107 device, found {capability}")
    layer_quant = transformer_layer_quant(config)
    dynamic = transformer_dynamic_weight_quant(config)
    if layer_quant is not None:
        if dynamic:
            raise NoScenario("a MIXED_PRECISION checkpoint needs dynamic_weight_quant=False")
        other = sorted(
            {
                getattr(layer.quant_algo, "name", "None")
                for layer in layer_quant.values()
                if layer.quant_algo not in _NVFP4_LAYER_ALGOS
            }
        )
        if other or not layer_quant:
            raise NoScenario(
                "a MIXED_PRECISION checkpoint is served only when every Linear is static NVFP4 "
                f"or static per-tensor FP8; found {other or 'no layers'}"
            )
    else:
        quant_algo = getattr(transformer_quant_config(config), "quant_algo", None)
        if quant_algo != QuantAlgo.NVFP4 or dynamic:
            raise NoScenario(
                "needs a pre-quantized NVFP4 transformer checkpoint (dynamic_weight_quant=False); "
                f"found quant_algo={quant_algo}, dynamic_weight_quant={dynamic}"
            )
    backend = str(config.attention.backend).upper()
    if backend != "CUDNN":
        raise NoScenario(f"needs attention.backend=CUDNN, found {backend!r}")
    recipe = config.attention.quant_attention_config
    if recipe is None or recipe.qk_dtype != "fp8" or recipe.v_dtype != "fp8":
        raise NoScenario("needs the per-tensor FP8 attention recipe (qk_dtype=v_dtype='fp8')")
    ulysses = ulysses_size(config)
    if ulysses not in _NVFP4_ULYSSES_SIZES:
        raise NoScenario(f"serves Ulysses 1 or 4, found {ulysses}")
    if config.mapping.tp_size > 1:
        raise NoScenario(f"serves tp_size=1, found {config.mapping.tp_size}")
    if config.parallel.async_ulysses:
        raise NoScenario("serves the packed FP8 Ulysses exchange, not async_ulysses")
