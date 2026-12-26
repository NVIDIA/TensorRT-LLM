# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small random drafter checkpoint (HF tensor names) with the real one's structure, shared by the drafter tests."""

import torch

HF_CONFIG = dict(
    hidden_size=256,
    intermediate_size=512,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=64,
    num_hidden_layers=3,
    layer_types=["sliding_attention", "sliding_attention", "full_attention"],
    rms_norm_eps=1e-6,
    rope_theta=10000000,
    block_size=16,
    vocab_size=1000,
    max_position_embeddings=4096,
    dflash_config=dict(
        mask_token_id=7, target_layer_ids=[1, 3, 5], use_swa=True, swa_window_size=48
    ),
)


def checkpoint(seed=0, device="cpu"):
    c = HF_CONFIG
    h, d, i = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    hq, hkv = c["num_attention_heads"], c["num_key_value_heads"]
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, scale):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    def norm(n):
        return (1 + 0.1 * torch.randn(n, generator=g)).to(torch.bfloat16)

    w = {
        "fc.weight": rnd(h, 3 * h, scale=3 * h**-0.5 / 3),
        "hidden_norm.weight": norm(h),
        "norm.weight": norm(h),
    }
    for li in range(c["num_hidden_layers"]):
        p = f"layers.{li}."
        w[p + "input_layernorm.weight"] = norm(h)
        w[p + "post_attention_layernorm.weight"] = norm(h)
        w[p + "self_attn.q_proj.weight"] = rnd(hq * d, h, scale=h**-0.5)
        w[p + "self_attn.k_proj.weight"] = rnd(hkv * d, h, scale=h**-0.5)
        w[p + "self_attn.v_proj.weight"] = rnd(hkv * d, h, scale=h**-0.5)
        w[p + "self_attn.o_proj.weight"] = rnd(h, hq * d, scale=(hq * d) ** -0.5)
        w[p + "self_attn.q_norm.weight"] = norm(d)
        w[p + "self_attn.k_norm.weight"] = norm(d)
        w[p + "mlp.gate_proj.weight"] = rnd(i, h, scale=h**-0.5)
        w[p + "mlp.up_proj.weight"] = rnd(i, h, scale=h**-0.5)
        w[p + "mlp.down_proj.weight"] = rnd(h, i, scale=i**-0.5)
    return {k: v.to(device) for k, v in w.items()}
