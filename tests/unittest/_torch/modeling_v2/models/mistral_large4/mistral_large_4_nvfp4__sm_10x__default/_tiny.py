# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank layouts and a CPU-sized ML4 with a dense layer, MoE, shared KV and indexers."""

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default import (
    ModelingV2MistralLarge4Nvfp4Sm10xDefault,
)
from tensorrt_llm.mapping import Mapping

WORLD = 4
LAYOUTS = {
    "tp4": dict(moe_tp_size=4, moe_ep_size=1),
    "tep4": dict(moe_tp_size=1, moe_ep_size=4),
    "dep4": dict(moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True),
    "dep4_lm_head_tp": dict(
        moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True, enable_lm_head_tp_in_adp=True
    ),
    "tp4_moetp2_ep2": dict(moe_tp_size=2, moe_ep_size=2),
}

LAYERS = 8

TINY = dict(
    num_hidden_layers=LAYERS,
    hidden_size=256,
    num_attention_heads=8,
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=128,
    rms_norm_eps=1e-5,
    indexer_norm_eps=1e-6,
    nope_layer_flags=[i % 4 == 3 for i in range(LAYERS)],
    indexer_nope_layer_flags=[i % 4 == 3 for i in range(LAYERS)],
    kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 3],
    index_sharing=["full", "full", "shared", "full", "full", "shared", "shared", "full"],
    index_n_heads=4,
    index_head_dim=128,
    index_topk=16,
    first_k_dense_replace=1,
    n_routed_experts=8,
    num_experts_per_tok=4,
    moe_intermediate_size=512,
    n_shared_experts=1,
    intermediate_size=1024,
    vocab_size=512,
    softmax_tanh_gating=30.0,
    max_position_embeddings=256,
    tie_word_embeddings=False,
    torch_dtype=torch.bfloat16,
    rope_parameters=dict(
        rope_type="yarn",
        attention_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        factor=2048.0,
        mscale_all_dim=1,
        original_max_position_embeddings=512,
        rope_theta=10000.0,
    ),
)


def mapping(layout: str, rank: int) -> Mapping:
    return Mapping(
        world_size=WORLD, gpus_per_node=WORLD, tp_size=WORLD, rank=rank, **LAYOUTS[layout]
    )


def tiny_model(
    layout: str, rank: int = 0, *, spec_config=None
) -> ModelingV2MistralLarge4Nvfp4Sm10xDefault:
    config = ModelConfig(
        pretrained_config=SimpleNamespace(**TINY),
        mapping=mapping(layout, rank),
        spec_config=spec_config,
        max_num_tokens=256,
        max_seq_len=256,
    )
    return ModelingV2MistralLarge4Nvfp4Sm10xDefault(config)
