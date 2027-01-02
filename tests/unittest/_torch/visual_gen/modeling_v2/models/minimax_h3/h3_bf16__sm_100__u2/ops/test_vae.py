# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import vae
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
def test_u2_vae_attn_contracts_and_prescaled_reference() -> None:
    vq = torch.randn(1, 16, 4, vae.VAE_QKV_HEAD_DIM, dtype=torch.float16) * 0.2
    vk = torch.randn(1, 16, 4, vae.VAE_QKV_HEAD_DIM, dtype=torch.float16) * 0.2
    vv = torch.randn(1, 16, 4, vae.VAE_QKV_HEAD_DIM, dtype=torch.float16) * 0.2
    assert vae.h3_vae_attn_cute.can_use(vq, vk, vv, enabled=False) is False
    with pytest.raises(AssertionError):
        vae.h3_vae_attn_cute.is_valid(vq, vk, vv)
    scale = 1.0 / math.sqrt(vae.VAE_QKV_HEAD_DIM)
    out_plain = vae.h3_vae_attn_cute.reference(vq, vk, vv, softmax_scale=scale, prescaled_q=False)
    out_pre = vae.h3_vae_attn_cute.reference(
        (vq.float() * (scale * math.log2(math.e))).to(torch.float16),
        vk,
        vv,
        prescaled_q=True,
    )
    torch.testing.assert_close(out_plain, out_pre, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qkv_qk_rope.CELLS, ids=lambda c: c.why)
def test_u2_vae_qkv_qk_rope_cells_cuda(cell) -> None:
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

    for prescale in (False, True):
        vae.h3_vae_qkv_qk_rope.is_valid(x, w, b, cos, sin, prescale_q_log2=prescale)
        q_o, k_o, v_o = vae.h3_vae_qkv_qk_rope(x, w, b, cos, sin, prescale_q_log2=prescale)
        q_r, k_r, v_r = vae.h3_vae_qkv_qk_rope.reference(
            x, w, b, cos, sin, prescale_q_log2=prescale
        )
        torch.testing.assert_close(q_o, q_r, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(k_o, k_r, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(v_o, v_r, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_attn_cute.CELLS, ids=lambda c: c.why)
def test_u2_vae_attn_cute_cells_cuda(cell) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
        vae_attn_persistent_cute,
    )

    torch.manual_seed(1)
    dev = torch.device("cuda")
    b, s, h, d = (
        cell.spec["batch"],
        cell.spec["seq_len"],
        cell.spec["num_heads"],
        cell.spec["head_dim"],
    )
    q_raw = torch.randn(b, s, h, d, device=dev, dtype=torch.float32)
    k_raw = torch.randn(b, s, h, d, device=dev, dtype=torch.float32)
    q = (q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.float16)
    k = (k_raw * torch.rsqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.float16)
    v = torch.randn(b, s, h, d, device=dev, dtype=torch.float16)

    vae_attn_persistent_cute._COMPILED_PERSISTENT_ATTN.clear()
    vae.h3_vae_attn_cute.is_valid(
        q, k, v, persistent=True, bounded_qk=True, fma_pairs=3, poly_mode="v2_deg3"
    )
    va = vae.h3_vae_attn_cute(
        q, k, v, persistent=True, bounded_qk=True, fma_pairs=3, poly_mode="v2_deg3"
    )
    var = vae.h3_vae_attn_cute.reference(q, k, v)
    rel_l2 = ((va.float() - var.float()).norm() / var.float().norm()).item()
    assert rel_l2 < 2e-3, f"u2 persistent VAE attention rel_l2={rel_l2:.5f}"

    scale = 1.0 / math.sqrt(d)
    q_pre = (q.float() * (scale * math.log2(math.e))).to(torch.float16)
    va_pre = vae.h3_vae_attn_cute(
        q_pre,
        k,
        v,
        persistent=True,
        bounded_qk=True,
        fma_pairs=3,
        poly_mode="v2_deg3",
        prescaled_q=True,
    )
    rel_l2_pre = ((va_pre.float() - var.float()).norm() / var.float().norm()).item()
    assert rel_l2_pre < 2e-3, f"u2 prescaled persistent VAE attention rel_l2={rel_l2_pre:.5f}"
    assert len(vae_attn_persistent_cute._COMPILED_PERSISTENT_ATTN) == 2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_fa4.CELLS, ids=lambda c: c.why)
def test_u2_vae_fa4_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    b, s, h, d = (
        cell.spec["batch"],
        cell.spec["seq_len"],
        cell.spec["num_heads"],
        cell.spec["head_dim"],
    )
    q = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 0.2
    k = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 0.2
    v = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 0.2
    vae.h3_vae_fa4.is_valid(q, k, v)
    torch.testing.assert_close(
        vae.h3_vae_fa4(q, k, v), vae.h3_vae_fa4.reference(q, k, v), atol=2e-2, rtol=2e-2
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qk_norm_rope.CELLS, ids=lambda c: c.why)
def test_u2_vae_qk_norm_rope_cells_cuda(cell) -> None:
    torch.manual_seed(3)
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
def test_u2_vae_scale_res_rmsnorm_cells_cuda(cell) -> None:
    torch.manual_seed(4)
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
def test_u2_vae_scale_res_add_cells_cuda(cell) -> None:
    torch.manual_seed(5)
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
def test_u2_vae_rmsnorm_cells_cuda(cell) -> None:
    torch.manual_seed(6)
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
def test_u2_vae_swiglu_cells_cuda(cell) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    rows, inter = cell.spec["rows"], cell.spec["intermediate"]
    y = torch.randn(1, rows, 2 * inter, device=dev, dtype=torch.float16) * 0.2
    vae.h3_vae_swiglu.is_valid(y)
    torch.testing.assert_close(
        vae.h3_vae_swiglu(y), vae.h3_vae_swiglu.reference(y), atol=2e-2, rtol=2e-2
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_cudnn_sdpa.CELLS, ids=lambda c: c.why)
def test_u2_vae_cudnn_sdpa_cells_cuda(cell) -> None:
    if not vae.h3_vae_cudnn_sdpa.available():
        pytest.skip("Requires cuDNN SDPA support")
    torch.manual_seed(8)
    dev = torch.device("cuda")
    b, seq, h, d = cell.spec["batch"], cell.spec["seq"], cell.spec["heads"], cell.spec["dim"]
    q = torch.randn(b, seq, h, d, device=dev, dtype=torch.float16) * 0.5
    k = torch.randn(b, seq, h, d, device=dev, dtype=torch.float16) * 0.5
    v = torch.randn(b, seq, h, d, device=dev, dtype=torch.float16) * 0.5
    assert vae.h3_vae_cudnn_sdpa.can_use(q, k, v)
    vae.h3_vae_cudnn_sdpa.is_valid(q, k, v)
    torch.testing.assert_close(
        vae.h3_vae_cudnn_sdpa(q, k, v),
        vae.h3_vae_cudnn_sdpa.reference(q, k, v),
        atol=2e-2,
        rtol=2e-2,
    )
