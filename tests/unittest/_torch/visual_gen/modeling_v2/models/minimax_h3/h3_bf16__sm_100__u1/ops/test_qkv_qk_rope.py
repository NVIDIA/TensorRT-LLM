# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
    ffn_swiglu_cute as ffn_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
    gemm_gated_res_cute as ggr_cute_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
    gemm_gated_res_persistent as persistent_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.ops import (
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
def test_u1_qkv_qk_rope_contracts_and_reference() -> None:
    qkv_op = qkv_qk_rope.h3_qkv_qk_norm_rope
    x = torch.randn(2, K_DIM, dtype=torch.bfloat16)
    w = torch.randn(N_QKV, K_DIM, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    cos = torch.ones(2, ROT, dtype=torch.float32)
    sin = torch.zeros(2, ROT, dtype=torch.float32)

    assert (
        qkv_op.can_use(
            enabled=False,
            weight=w,
            norm_q_weight=nq,
            norm_k_weight=nk,
            hidden_states=x.unsqueeze(0),
            rotary_emb=(cos, sin),
        )
        is False
    )
    assert (
        qkv_op.can_use(
            enabled=True,
            weight=w,
            norm_q_weight=nq,
            norm_k_weight=nk,
            hidden_states=x.unsqueeze(0),
            rotary_emb=None,
        )
        is False
    )
    with pytest.raises(AssertionError):
        qkv_op.is_valid(x, w, nq, nk, cos, sin)

    q_ref, k_ref, v_ref = qkv_op.reference(x, w, nq, nk, cos, sin)
    assert q_ref.shape == (2, NUM_HEADS * HEAD_DIM)
    assert k_ref.shape == q_ref.shape and v_ref.shape == q_ref.shape
    assert torch.isfinite(q_ref).all() and torch.isfinite(v_ref).all()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS, ids=lambda cell: cell.why)
def test_u1_qkv_qk_rope_cells_cuda(cell) -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    tokens = cell.spec["tokens"]
    x = torch.randn(tokens, K_DIM, device=dev, dtype=torch.bfloat16) * 0.1
    w = torch.randn(N_QKV, K_DIM, device=dev, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    ang = torch.linspace(0.0, 1.0, tokens * ROT, device=dev, dtype=torch.float32).view(tokens, ROT)
    cos, sin = torch.cos(ang), torch.sin(ang)

    qkv_qk_rope.h3_qkv_qk_norm_rope.is_valid(x, w, nq, nk, cos, sin)
    q_o, k_o, v_o = qkv_qk_rope.h3_qkv_qk_norm_rope(x, w, nq, nk, cos, sin)
    q_r, k_r, v_r = qkv_qk_rope.h3_qkv_qk_norm_rope.reference(x, w, nq, nk, cos, sin)
    torch.testing.assert_close(q_o, q_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_o, k_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_o, v_r, atol=3e-2, rtol=3e-2)

    q_n, k_n, v_n, head_norm_max = qkv_qk_rope.h3_qkv_qk_norm_rope.with_norm(x, w, nq, nk, cos, sin)
    torch.testing.assert_close(q_n, q_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_n, k_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_n, v_r, atol=3e-2, rtol=3e-2)
    assert torch.isfinite(head_norm_max).all()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u1_dit_ffn_and_gemm_gated_res_kernels_cuda() -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")

    assert ffn_mod.ffn_swiglu_cute_available()
    ffn_mod._compiled.clear()
    fx = torch.randn(256, 5376, device=dev, dtype=torch.bfloat16) * 0.1
    fw = torch.randn(28672, 5376, device=dev, dtype=torch.bfloat16) * 0.02
    ffn_out = ffn_mod.ffn_swiglu_cute_fast(fx, fw)
    assert len(ffn_mod._compiled) > 0
    f_g, f_u = F.linear(fx.float(), fw.float()).chunk(2, dim=-1)
    torch.testing.assert_close(
        ffn_out, (F.silu(f_g) * f_u).to(torch.bfloat16), atol=4e-2, rtol=4e-2
    )

    assert persistent_mod.gemm_gated_res_persistent_available(dev)
    persistent_mod._COMPILED_PERSISTENT.clear()
    for k_dim in (persistent_mod.TO_OUT_K_DIM, persistent_mod.DOWN_PROJ_K_DIM):
        gx = torch.randn(256, k_dim, device=dev, dtype=torch.bfloat16) * 0.1
        gw = torch.randn(persistent_mod.N_DIM, k_dim, device=dev, dtype=torch.bfloat16) * 0.02
        gres = torch.randn(256, persistent_mod.N_DIM, device=dev, dtype=torch.bfloat16) * 0.1
        ggate = torch.randn(2, persistent_mod.N_DIM, device=dev, dtype=torch.bfloat16) * 0.1
        gidx = torch.zeros(256, device=dev, dtype=torch.int32)
        go = persistent_mod.h3_gemm_gated_res_persistent(gx, gw, gres, ggate, gidx)
        gr = (gres.float() + ggate[gidx].float() * F.linear(gx.float(), gw.float())).to(
            torch.bfloat16
        )
        torch.testing.assert_close(go, gr, atol=4e-2, rtol=4e-2)
    assert len(persistent_mod._COMPILED_PERSISTENT) > 0

    assert ggr_cute_mod.gemm_gated_res_cute_available()
    ggr_cute_mod._compiled.clear()
    dx = torch.randn(256, 14336, device=dev, dtype=torch.bfloat16) * 0.1
    dw = torch.randn(5376, 14336, device=dev, dtype=torch.bfloat16) * 0.02
    dres = torch.randn(256, 5376, device=dev, dtype=torch.bfloat16) * 0.1
    dgate = torch.randn(2, 5376, device=dev, dtype=torch.bfloat16) * 0.1
    didx = torch.zeros(256, device=dev, dtype=torch.int32)
    do_c = ggr_cute_mod.gemm_gated_res_cute(dx, dw, dres, dgate, didx)
    assert len(ggr_cute_mod._compiled) > 0
    dr_c = (dres.float() + dgate[didx].float() * F.linear(dx.float(), dw.float())).to(
        torch.bfloat16
    )
    torch.testing.assert_close(do_c, dr_c, atol=4e-2, rtol=4e-2)
