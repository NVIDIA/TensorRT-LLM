# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic Qwen3.8-27B-NVFP4 configs and LLM args the qwen3_5 CPU tests route with."""

import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

_DUMMY_MODEL = "/tmp/dummy_model"
# The engine settings the target serves: an fp8-e4m3 KV pool and the quantized
# recurrent-state pool (int16 rows in an int8-typed pool).
_SERVED_KV = dict(dtype="fp8", mamba_ssm_cache_dtype="int8")


def _llm_args(mode="auto", kv=None, **kwargs) -> TorchLlmArgs:
    return TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2=mode,
        kv_cache_config=KvCacheConfig(**(_SERVED_KV if kv is None else kv)),
        **kwargs,
    )


# The checkpoint's rope: interleaved mRoPE over a quarter of each 256-wide head, unscaled.
_ROPE = dict(
    rope_type="default",
    rope_theta=10000000,
    partial_rotary_factor=0.25,
    mrope_section=[11, 11, 10],
    mrope_interleaved=True,
)

#: The checkpoint's layer pattern: every fourth layer full attention.
_LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]


def _qwen38_config(**text_overrides):
    """The shape Qwen3.8-27B-NVFP4's config.json declares. Unless overridden, `layer_types`
    repeats the checkpoint's pattern over `num_hidden_layers` (transformers rejects a
    config whose `layer_types` length differs from it)."""
    text = dict(
        num_hidden_layers=64,
        hidden_size=5120,
        intermediate_size=17408,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        vocab_size=248320,
        torch_dtype=torch.bfloat16,
        rope_parameters=dict(_ROPE),
        max_position_embeddings=262144,
        tie_word_embeddings=False,
        attention_bias=False,
        hidden_act="silu",
        attn_output_gate=True,
    )
    text.update(text_overrides)
    text.setdefault("layer_types", _LAYER_TYPES * (text["num_hidden_layers"] // len(_LAYER_TYPES)))
    return PretrainedConfig(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        torch_dtype=text_overrides.get("torch_dtype", torch.bfloat16),
        text_config=PretrainedConfig(**text),
    )


# The checkpoint's per-module assignment (hf_quant_config.json quantized_layers).
_RECIPE = {
    "model.language_model.layers.3.self_attn.q_proj": QuantAlgo.FP8,
    "model.language_model.layers.0.linear_attn.in_proj_qkv": QuantAlgo.FP8,
    "model.language_model.layers.0.mlp.gate_proj": QuantAlgo.NVFP4,
    "lm_head": QuantAlgo.NVFP4,
}


def _model_config(
    pretrained_config, spec_config=None, recipe=True, nvfp4_group_size=None, **mapping_kwargs
):
    """The MIXED_PRECISION recipe: FP8 attention / Gated-DeltaNet projections, NVFP4 MLP.
    `nvfp4_group_size` sets the NVFP4 modules' group_size, as hf_quant_config.json would."""
    if recipe is True:
        layer_algos = _RECIPE
    elif recipe is False:
        layer_algos = {"model.language_model.layers.0.mlp.gate_proj": QuantAlgo.NVFP4}
    else:
        layer_algos = recipe
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**mapping_kwargs) if mapping_kwargs else Mapping(),
        spec_config=spec_config,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION),
        quant_config_dict={
            k: QuantConfig(quant_algo=v)
            if v != QuantAlgo.NVFP4 or nvfp4_group_size is None
            else QuantConfig(quant_algo=v, group_size=nvfp4_group_size)
            for k, v in layer_algos.items()
        },
    )
