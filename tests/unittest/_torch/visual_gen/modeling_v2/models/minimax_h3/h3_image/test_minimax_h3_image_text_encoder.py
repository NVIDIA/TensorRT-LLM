# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel,
    Qwen3VLTextRotaryEmbedding,
)

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image.text_encoder import (
    MiniMaxH3ImageTextEncoder,
    _normalize,
    _rotate,
)
from tensorrt_llm.mapping import Mapping


@pytest.mark.cpu_only
def test_conditioning_norm_rounds_before_scale():
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(17, 128, generator=gen).bfloat16()
    scale = torch.randn(128, generator=gen).bfloat16()
    unit = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    expected = unit.bfloat16() * scale
    assert not torch.equal(expected, (unit * scale.float()).bfloat16())
    torch.testing.assert_close(_normalize(x, scale, 1e-6), expected, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_conditioning_rotary_rounds_each_product():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(11, 4, 128, generator=gen).bfloat16()
    angles = torch.randn(11, 1, 64, generator=gen).repeat(1, 1, 2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    a, b = x.chunk(2, -1)
    c, s = cos[..., :64], sin[..., :64]
    expected = torch.cat((a * c - b * s, b * c + a * s), -1)
    torch.testing.assert_close(_rotate(x, cos, sin), expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 conditioning parity requires CUDA")
@pytest.mark.parametrize("tokens", [3, 17])
@torch.inference_mode()
def test_image_text_encoder_matches_hf_layer50(tokens):
    torch.manual_seed(42)
    config = Qwen3VLTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=51,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        attention_dropout=0.0,
        rope_scaling={
            "rope_type": "default",
            "mrope_section": [8, 4, 4],
            "mrope_interleaved": True,
        },
    )
    config._attn_implementation = "sdpa"
    reference = Qwen3VLTextModel(config)
    torch.nn.Module.to(reference, device="cuda", dtype=torch.bfloat16)
    torch.nn.Module.eval(reference)
    for name, parameter in reference.named_parameters():
        if "norm" in name and name.endswith("weight"):
            parameter.uniform_(0.5, 1.5)
    # Casting the randomly initialized model also rounds nonpersistent RoPE
    # frequencies; keep them in FP32 as in pretrained checkpoint loading.
    reference.rotary_emb = Qwen3VLTextRotaryEmbedding(config, device="cuda")
    candidate = MiniMaxH3ImageTextEncoder(config, Mapping(), torch.device("cuda"))
    candidate.load_weights(reference.state_dict())
    ids = torch.randint(0, config.vocab_size, (1, tokens), device="cuda")
    expected = reference(ids, use_cache=False, output_hidden_states=True).hidden_states[50]
    actual = candidate.encode(ids)
    # Exercise real weight loading and all 50 blocks, not a fake encoder.
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-2)
