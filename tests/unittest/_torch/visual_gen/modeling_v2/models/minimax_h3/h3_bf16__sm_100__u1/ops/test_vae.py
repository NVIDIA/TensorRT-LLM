# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
    vae_ffn_cute as vffn_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.ops import vae
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
def test_u1_vae_contracts_and_cpu_references() -> None:
    assert (
        vae.h3_vae_qkv_qk_rope.can_use(
            enabled=False,
            weight_device=torch.device("cpu"),
            hidden_states=torch.zeros(1, 4, vae.VAE_QKV_HIDDEN_DIM, dtype=torch.float16),
            rotary_emb=None,
        )
        is False
    )
    with pytest.raises(AssertionError):
        vae.h3_vae_rmsnorm.is_valid(torch.ones(2, 16, dtype=torch.float16), torch.ones(16), 1e-6)

    video = torch.tensor([0.0, 0.5, -1.0], dtype=torch.float16).view(1, 3, 1, 1, 1)
    out_u8 = vae.h3_vae_pixel_to_uint8.reference(video, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert out_u8.dtype == torch.uint8 and out_u8.shape == (1, 1, 1, 1, 3)
    assert out_u8[0, 0, 0, 0].tolist() == [128, 191, 0]

    y = torch.randn(2, 8, 16, dtype=torch.float16)
    sw = vae.h3_vae_swiglu.reference(y)
    up, gate = y.float().chunk(2, dim=-1)
    torch.testing.assert_close(sw, (up * F.silu(gate)).to(torch.float16), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qkv_qk_rope.CELLS, ids=lambda c: c.why)
def test_u1_vae_qkv_qk_rope_cells_cuda(cell) -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    batch = cell.spec["batch"]
    x = (
        torch.randn(
            batch, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16
        )
        * 0.1
    )
    w = (
        torch.randn(vae.VAE_QKV_QKV_DIM, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16)
        * 0.02
    )
    b = torch.randn(vae.VAE_QKV_QKV_DIM, device=dev, dtype=torch.float16) * 0.01
    ang = (
        torch.linspace(
            0.0, 1.0, vae.VAE_QKV_SEQ_LEN * vae.VAE_QKV_ROTARY_DIM, device=dev, dtype=torch.float32
        )
        .view(1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_ROTARY_DIM)
        .expand(batch, -1, -1)
        .contiguous()
    )
    cos, sin = torch.cos(ang), torch.sin(ang)

    vae.h3_vae_qkv_qk_rope.is_valid(x, w, b, cos, sin)
    q_o, k_o, v_o = vae.h3_vae_qkv_qk_rope(x, w, b, cos, sin)
    q_r, k_r, v_r = vae.h3_vae_qkv_qk_rope.reference(x, w, b, cos, sin)
    torch.testing.assert_close(q_o, q_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_o, k_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_o, v_r, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_attn.CELLS, ids=lambda c: c.why)
def test_u1_vae_attn_cells_cuda(cell) -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")
    batch, seq = cell.spec["batch"], cell.spec["seq"]
    q = torch.randn(batch, seq, 32, 64, device=dev, dtype=torch.float16) * 2.0
    k = torch.randn(batch, seq, 32, 64, device=dev, dtype=torch.float16) * 2.0
    v = torch.randn(batch, seq, 32, 64, device=dev, dtype=torch.float16)
    vae.h3_vae_attn.is_valid(q, k, v)
    out = vae.h3_vae_attn(q, k, v).float()
    ref = vae.h3_vae_attn.reference(q, k, v).float()
    assert out.shape == ref.shape
    assert ((out - ref).norm() / ref.norm()).item() < 1e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_ffn_swiglu.CELLS, ids=lambda c: c.why)
def test_u1_vae_ffn_swiglu_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    rows, k_dim, i_dim = cell.spec["rows"], cell.spec["k_dim"], cell.spec["i_dim"]
    x = torch.randn(1, rows, k_dim, device=dev, dtype=torch.float16)
    w = torch.randn(2 * i_dim, k_dim, device=dev, dtype=torch.float16) * 0.02
    b = torch.randn(2 * i_dim, device=dev, dtype=torch.float16) * 0.5
    vffn_mod._compiled.clear()
    vae.h3_vae_ffn_swiglu.is_valid(x, w, b, gate_first=False)
    out = vae.h3_vae_ffn_swiglu(x, w, b, gate_first=False)
    assert len(vffn_mod._compiled) > 0
    ref = vae.h3_vae_ffn_swiglu.reference(x, w, b, gate_first=False)
    assert ((out.float() - ref.float()).norm() / ref.float().norm()).item() < 1e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_gemm_res_norm.CELLS, ids=lambda c: c.why)
def test_u1_vae_gemm_res_norm_cells_cuda(cell) -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    rows, k_dim, n_dim = cell.spec["rows"], cell.spec["k_dim"], cell.spec["n_dim"]
    inp = torch.randn(1, rows, k_dim, device=dev, dtype=torch.float16)
    w = torch.randn(n_dim, k_dim, device=dev, dtype=torch.float16) * 0.02
    b = torch.randn(n_dim, device=dev, dtype=torch.float16) * 0.5
    res = torch.randn(1, rows, n_dim, device=dev, dtype=torch.float32)
    scale = torch.linspace(0.25, 1.75, n_dim, device=dev, dtype=torch.float32)
    nw = torch.linspace(0.75, 1.25, n_dim, device=dev, dtype=torch.float32)
    vae.h3_vae_gemm_res_norm.is_valid(inp, w, b, res, scale, nw, 1e-6)
    out, normed = vae.h3_vae_gemm_res_norm(inp, w, b, res, scale, nw, 1e-6)
    out_r, normed_r = vae.h3_vae_gemm_res_norm.reference(inp, w, b, res, scale, nw, 1e-6)
    assert ((out.float() - out_r.float()).norm() / out_r.float().norm()).item() < 1e-2
    assert ((normed.float() - normed_r.float()).norm() / normed_r.float().norm()).item() < 1e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_gemm_res_add.CELLS, ids=lambda c: c.why)
def test_u1_vae_gemm_res_add_cells_cuda(cell) -> None:
    torch.manual_seed(4)
    dev = torch.device("cuda")
    rows, k_dim, n_dim = cell.spec["rows"], cell.spec["k_dim"], cell.spec["n_dim"]
    inp = torch.randn(1, rows, k_dim, device=dev, dtype=torch.float16)
    w = torch.randn(n_dim, k_dim, device=dev, dtype=torch.float16) * 0.02
    b = torch.randn(n_dim, device=dev, dtype=torch.float16) * 0.5
    res = torch.randn(1, rows, n_dim, device=dev, dtype=torch.float32)
    scale = torch.linspace(0.25, 1.75, n_dim, device=dev, dtype=torch.float32)
    vae.h3_vae_gemm_res_add.is_valid(inp, w, b, res, scale)
    out = vae.h3_vae_gemm_res_add(inp, w, b, res, scale)
    ref = vae.h3_vae_gemm_res_add.reference(inp, w, b, res, scale)
    assert ((out.float() - ref.float()).norm() / ref.float().norm()).item() < 1e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qk_norm_rope.CELLS, ids=lambda c: c.why)
def test_u1_vae_qk_norm_rope_cells_cuda(cell) -> None:
    torch.manual_seed(5)
    dev = torch.device("cuda")
    b, s, h = cell.spec["batch"], cell.spec["seq_len"], cell.spec["num_heads"]
    d = 64
    qkv = torch.randn(b, s, 3 * h * d, device=dev, dtype=torch.float16) * 0.2
    ang = torch.linspace(
        0.0, 1.0, s * vae.VAE_QKV_ROTARY_DIM, device=dev, dtype=torch.float32
    ).view(1, s, vae.VAE_QKV_ROTARY_DIM)
    cos, sin = torch.cos(ang), torch.sin(ang)
    vae.h3_vae_qk_norm_rope.is_valid(qkv, cos, sin, 1e-6, h, d)
    q_o, k_o = vae.h3_vae_qk_norm_rope(qkv, cos, sin, 1e-6, h, d)
    q_r, k_r = vae.h3_vae_qk_norm_rope.reference(qkv, cos, sin, 1e-6, h, d)
    torch.testing.assert_close(q_o, q_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_o, k_r, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_scale_res_rmsnorm.CELLS, ids=lambda c: c.why)
def test_u1_vae_scale_res_rmsnorm_cells_cuda(cell) -> None:
    torch.manual_seed(6)
    dev = torch.device("cuda")
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    x = torch.randn(1, rows, hidden, device=dev, dtype=torch.float32) * 0.2
    a = torch.randn(1, rows, hidden, device=dev, dtype=torch.float16) * 0.2
    scale = torch.ones(hidden, device=dev, dtype=torch.float32) * 0.5
    w = torch.ones(hidden, device=dev, dtype=torch.float32)
    vae.h3_vae_scale_res_rmsnorm.is_valid(x, a, scale, w, 1e-6)
    x1_o, m_o = vae.h3_vae_scale_res_rmsnorm(x, a, scale, w, 1e-6)
    x1_r, m_r = vae.h3_vae_scale_res_rmsnorm.reference(x, a, scale, w, 1e-6)
    torch.testing.assert_close(x1_o, x1_r, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_scale_res_add.CELLS, ids=lambda c: c.why)
def test_u1_vae_scale_res_add_cells_cuda(cell) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    x = torch.randn(1, rows, hidden, device=dev, dtype=torch.float32) * 0.2
    a = torch.randn(1, rows, hidden, device=dev, dtype=torch.float16) * 0.2
    scale = torch.ones(hidden, device=dev, dtype=torch.float32) * 0.5
    vae.h3_vae_scale_res_add.is_valid(x, a, scale)
    torch.testing.assert_close(
        vae.h3_vae_scale_res_add(x, a, scale),
        vae.h3_vae_scale_res_add.reference(x, a, scale),
        atol=1e-3,
        rtol=1e-3,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_rmsnorm.CELLS, ids=lambda c: c.why)
def test_u1_vae_rmsnorm_cells_cuda(cell) -> None:
    torch.manual_seed(8)
    dev = torch.device("cuda")
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    x = torch.randn(1, rows, hidden, device=dev, dtype=torch.float32) * 0.2
    w = torch.ones(hidden, device=dev, dtype=torch.float32)
    vae.h3_vae_rmsnorm.is_valid(x, w, 1e-6)
    torch.testing.assert_close(
        vae.h3_vae_rmsnorm(x, w, 1e-6),
        vae.h3_vae_rmsnorm.reference(x, w, 1e-6),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_swiglu.CELLS, ids=lambda c: c.why)
def test_u1_vae_swiglu_cells_cuda(cell) -> None:
    torch.manual_seed(9)
    dev = torch.device("cuda")
    rows, inter = cell.spec["rows"], cell.spec["intermediate"]
    y = torch.randn(1, rows, 2 * inter, device=dev, dtype=torch.float16) * 0.2
    vae.h3_vae_swiglu.is_valid(y)
    torch.testing.assert_close(
        vae.h3_vae_swiglu(y), vae.h3_vae_swiglu.reference(y), atol=2e-2, rtol=2e-2
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_pixel_to_uint8.CELLS, ids=lambda c: c.why)
def test_u1_vae_pixel_to_uint8_cells_cuda(cell) -> None:
    torch.manual_seed(10)
    dev = torch.device("cuda")
    vid = torch.randn(1, 3, 16, 128, 128, device=dev, dtype=cell.spec["dtype"])
    vae.h3_vae_pixel_to_uint8.is_valid(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_o = vae.h3_vae_pixel_to_uint8(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_r = vae.h3_vae_pixel_to_uint8.reference(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert (u8_o.int() - u8_r.int()).abs().max().item() <= 1
