# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model geometry compiled into the opt-in GB300 TP16 decoder."""

from __future__ import annotations

REQUIRED_FIELDS = {
    "num_hidden_layers": 78,
    "hidden_size": 6144,
    "num_attention_heads": 64,
    "n_routed_experts": 256,
    "num_experts_per_tok": 8,
    "n_shared_experts": 1,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_topk": 2048,
    "first_k_dense_replace": 3,
    "moe_layer_freq": 1,
    "moe_intermediate_size": 2048,
    "routed_scaling_factor": 2.5,
    "rms_norm_eps": 1e-5,
    "num_nextn_predict_layers": 1,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "hidden_act": "silu",
    "index_topk_freq": 4,
    "index_skip_topk_offset": 3,
    "rope_interleave": True,
    "indexer_rope_interleave": True,
}


def checkpoint_rejection_reasons(config):
    reasons = []
    # The generic engine normalizes GLM's model_type to deepseek_v32. The
    # checkpoint architecture and tensor geometry remain available here.
    if "GlmMoeDsaForCausalLM" not in (getattr(config, "architectures", None) or ()):
        reasons.append("requires the GLM MoE DSA checkpoint architecture")
    for name, value in REQUIRED_FIELDS.items():
        if getattr(config, name, None) != value:
            reasons.append(f"{name} must be {value}")
    expected = tuple("full" if i < 3 or i % 4 == 2 else "shared" for i in range(78))
    if (
        tuple(getattr(config, "indexer_types", None) or ()) != expected
        or getattr(config, "index_topk_pattern", None) is not None
    ):
        reasons.append("requires the GLM-5.3 full/shared indexer schedule")
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    if rope.get("rope_type", "default") != "default":
        reasons.append("requires unscaled interleaved RoPE")
    return reasons


def model_rejection_reasons(config, mapping, tp_size=16):
    reasons = checkpoint_rejection_reasons(config)
    if (
        mapping.tp_size,
        mapping.pp_size,
        mapping.cp_size,
        mapping.moe_tp_size,
        mapping.moe_ep_size,
        mapping.enable_attention_dp,
    ) != (tp_size, 1, 1, tp_size, 1, False):
        reasons.append(f"requires attention TP{tp_size} and MoE TP{tp_size}/EP1, no CP or PP")
    return reasons
