# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration helpers for StepFun Step-5 Modeling V2 targets."""

from __future__ import annotations

import transformers

_STEP5_ARCHITECTURES = ("Step5ForConditionalGeneration", "Step5ForCausalLM")
_STEP5_MODEL_TYPES = ("step5_vl", "step5")


def is_step5(config: transformers.PretrainedConfig) -> bool:
    """Return whether this is a StepFun Step-5 composite or text config.

    True for the published composite (``Step5ForConditionalGeneration``,
    model_type ``step5_vl``) and for its ``step5`` text config.
    """
    architectures = getattr(config, "architectures", None)
    if architectures and architectures[0] in _STEP5_ARCHITECTURES:
        return True
    return getattr(config, "model_type", None) in _STEP5_MODEL_TYPES


def get_step5_text_config(
    config: transformers.PretrainedConfig,
) -> transformers.PretrainedConfig:
    """Return the Step-5 text config of a composite or text config."""
    text_config = getattr(config, "text_config", None)
    return config if text_config is None else text_config


def step5_routed_experts_module(layer_idx: int) -> str:
    """The module name ModelOpt's ``exclude_modules`` uses for a layer's routed experts.

    The checkpoint stores the experts as ``model.layers.<i>.moe.{gate,up,down}_proj``,
    but the exclusions name them ``model.layers.<i>.moe.experts``; matching the
    checkpoint's tensor names instead is wrong both ways, since ``*layers.<i>.moe.gate*``
    (the router exclusion) also matches ``moe.gate_proj``.
    """
    return f"model.layers.{layer_idx}.moe.experts"


def get_step5_nvfp4_expert_layers(
    config: transformers.PretrainedConfig, quant_config
) -> tuple[int, ...]:
    """Decoder layers whose routed experts the checkpoint stores as NVFP4.

    Every other weight -- attention, routers, shared experts, dense MLPs, the routed
    experts of the remaining MoE layers, embeddings and lm_head -- is excluded from
    quantization and stays in the checkpoint's dtype.
    """
    from tensorrt_llm.quantization.mode import QuantAlgo

    text = get_step5_text_config(config)
    if quant_config is None or quant_config.quant_algo != QuantAlgo.NVFP4:
        return ()
    return tuple(
        layer_idx
        for layer_idx in range(text.num_hidden_layers)
        if text.is_moe_layer(layer_idx)
        and not quant_config.is_module_excluded_from_quantization(
            step5_routed_experts_module(layer_idx)
        )
    )


__all__ = [
    "get_step5_nvfp4_expert_layers",
    "get_step5_text_config",
    "is_step5",
    "step5_routed_experts_module",
]
