# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.configs.nemotron_shortcut import (
    NemotronShortcutConfig,
    NemotronShortcutTextConfig,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
    ShortcutVisionFrontend,
    _apply_rotary_pos_emb,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()}",
)


def _gpu_media_config() -> NemotronShortcutConfig:
    text = NemotronShortcutTextConfig(hidden_size=128, dtype=torch.bfloat16)
    return NemotronShortcutConfig(
        text_config=text,
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 64,
            "patch_size": 2,
            "image_size": 16,
            "num_channels": 3,
            "hidden_act": "silu",
            "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
        },
        vision_feature_layer=-1,
        multimodal_projector_bias=False,
        projector_hidden_act="gelu",
        projector_norm_eps=1e-5,
        spatial_merge_size=2,
        image_token_id=1,
        dtype=torch.bfloat16,
    )


def _reference_per_segment(
    frontend: ShortcutVisionFrontend,
    patches: torch.Tensor,
    grid: list[tuple[int, int, int]],
    seq_lens: list[int],
) -> torch.Tensor:
    def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight

    cosine, sine = frontend._rope_for_grid(grid, patches.device, torch.float32)
    x = ref_rms_norm(
        F.linear(patches.float(), frontend.w["patch"].float()), frontend.w["ln_pre"].float()
    )
    norm_x = ref_rms_norm(x, frontend.w["l0_attn_norm"].float())
    q, k, v = F.linear(norm_x, frontend.w["l0_qkv"].float()).chunk(3, dim=-1)
    q, k = _apply_rotary_pos_emb(
        q.view(-1, frontend.num_heads, frontend.head_dim),
        k.view(-1, frontend.num_heads, frontend.head_dim),
        cosine,
        sine,
    )
    v = v.view(-1, frontend.num_heads, frontend.head_dim)
    outputs = []
    for qi, ki, vi in zip(q.split(seq_lens), k.split(seq_lens), v.split(seq_lens), strict=True):
        out = F.scaled_dot_product_attention(
            qi.transpose(0, 1).unsqueeze(0),
            ki.transpose(0, 1).unsqueeze(0),
            vi.transpose(0, 1).unsqueeze(0),
            is_causal=False,
        )
        outputs.append(out.squeeze(0).transpose(0, 1).reshape(len(qi), -1))
    x = x + F.linear(torch.cat(outputs, dim=0), frontend.w["l0_o"].float())
    norm_ffn = ref_rms_norm(x, frontend.w["l0_ffn_norm"].float())
    gate, up = F.linear(norm_ffn, frontend.w["l0_gate_up"].float()).chunk(2, dim=-1)
    return x + F.linear(F.silu(gate) * up, frontend.w["l0_down"].float())


def test_cuda_thop_attention_matches_per_segment_reference_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    frontend = ShortcutVisionFrontend(_gpu_media_config()).to(device)
    generator = torch.Generator().manual_seed(29)
    with torch.no_grad():
        for name, parameter in frontend.w.items():
            base = (
                torch.ones(parameter.shape, dtype=torch.float32)
                if name == "ln_pre" or name.endswith("norm")
                else torch.zeros(parameter.shape, dtype=torch.float32)
            )
            noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32) * 0.05
            parameter.copy_((base + noise).to(dtype=torch.bfloat16, device=device))
    frontend.cache_derived_state()

    grid = [(1, 4, 4), (1, 4, 8), (2, 4, 4)]
    seq_lens = [16, 32, 16, 16]
    patches = torch.randn((sum(seq_lens), 12), generator=generator, dtype=torch.float32).to(
        dtype=torch.bfloat16, device=device
    )

    actual = frontend.encode_tower_batched(patches, grid, seq_lens)
    expected = _reference_per_segment(frontend, patches, grid, seq_lens)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

    monkeypatch.setattr(frontend, "max_call_tokens", 32)
    chunked = frontend.encode_tower_batched(patches, grid, seq_lens)
    torch.testing.assert_close(chunked, actual, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(chunked.float(), expected, rtol=2e-2, atol=2e-2)
