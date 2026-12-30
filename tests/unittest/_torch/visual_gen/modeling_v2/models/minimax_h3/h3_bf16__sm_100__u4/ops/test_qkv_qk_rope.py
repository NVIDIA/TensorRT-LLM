# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops import (
    qkv_qk_rope,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", qkv_qk_rope.h3_qkv_qk_norm_rope_p2p.CELLS, ids=lambda c: c.why)
def test_u4_qkv_qk_rope_p2p_cells_contract_and_reference(cell) -> None:
    torch.manual_seed(0)
    world_size = cell.spec["world_size"]
    tokens = 4
    w = torch.randn(N_QKV, K_DIM, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    cos = torch.ones(tokens, ROT, dtype=torch.float32)
    sin = torch.zeros(tokens, ROT, dtype=torch.float32)
    per_rank = [
        (torch.randn(tokens, K_DIM, dtype=torch.bfloat16) * 0.1, cos, sin)
        for _ in range(world_size)
    ]
    with pytest.raises(AssertionError):
        qkv_qk_rope.h3_qkv_qk_norm_rope_p2p.is_valid(
            per_rank[0][0], w, nq, nk, cos, sin, "g", world_size=world_size
        )
    ref = qkv_qk_rope.h3_qkv_qk_norm_rope_p2p.reference(
        per_rank, w, nq, nk, rank=0, heads_first=True
    )
    assert ref.shape == (3, 1, NUM_HEADS // world_size, world_size * tokens, HEAD_DIM)
    assert torch.isfinite(ref).all()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS, ids=lambda c: c.why)
def test_u4_qkv_qk_rope_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    tokens = cell.spec["tokens"]
    qx = torch.randn(tokens, K_DIM, device=dev, dtype=torch.bfloat16) * 0.1
    qw = torch.randn(N_QKV, K_DIM, device=dev, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    ang = torch.linspace(0.0, 1.0, tokens * ROT, device=dev, dtype=torch.float32).view(tokens, ROT)
    cos, sin = torch.cos(ang), torch.sin(ang)

    qkv_qk_rope.h3_qkv_qk_norm_rope.is_valid(qx, qw, nq, nk, cos, sin)
    q_o, k_o, v_o = qkv_qk_rope.h3_qkv_qk_norm_rope(qx, qw, nq, nk, cos, sin)
    q_r, k_r, v_r = qkv_qk_rope.h3_qkv_qk_norm_rope.reference(qx, qw, nq, nk, cos, sin)
    torch.testing.assert_close(q_o, q_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_o, k_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_o, v_r, atol=3e-2, rtol=3e-2)
