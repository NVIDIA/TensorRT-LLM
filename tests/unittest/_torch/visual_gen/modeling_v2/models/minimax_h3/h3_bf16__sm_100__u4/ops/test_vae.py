# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
    vae_qkv_qk_rope_cute as u4_vae_qkv_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
    vae_sdpa_d64_cute as u4_vae_d64_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops import vae
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


def _make_stitch_inputs(spec: dict[str, int], device: torch.device):
    batch, channels, t_kept = spec["batch"], spec["channels"], spec["t_kept"]
    tile_h, tile_w = spec["tile_h"], spec["tile_w"]
    height, width = spec["height"], spec["width"]
    ov_h = 2 * tile_h - height
    ov_w = 2 * tile_w - width
    gathered = torch.randn(
        8, batch, channels, t_kept, tile_h, tile_w, device=device, dtype=torch.float16
    )
    tile_lut = torch.arange(8, device=device, dtype=torch.int32)
    box_luts = (
        torch.tensor([0, 0, tile_h - ov_h, tile_h - ov_h], device=device, dtype=torch.int32),
        torch.tensor(
            [tile_h - ov_h, tile_h - ov_h, tile_h, tile_h], device=device, dtype=torch.int32
        ),
        torch.tensor([0, tile_w - ov_w, 0, tile_w - ov_w], device=device, dtype=torch.int32),
        torch.tensor(
            [tile_w - ov_w, tile_w, tile_w - ov_w, tile_w], device=device, dtype=torch.int32
        ),
        torch.tensor([0, 0, ov_h, ov_h], device=device, dtype=torch.int32),
        torch.tensor([-1, -1, 0, 1], device=device, dtype=torch.int32),
        torch.tensor([0, ov_w, 0, ov_w], device=device, dtype=torch.int32),
        torch.tensor([-1, 0, -1, 2], device=device, dtype=torch.int32),
    )
    t_luts = (
        torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.int32),
        torch.tensor([0, 1, 2, 0, 1, 2], device=device, dtype=torch.int32),
        torch.tensor([-1, -1, -1, 0, -1, -1], device=device, dtype=torch.int32),
        torch.tensor([0, 0, 0, 3, 0, 0], device=device, dtype=torch.int32),
        torch.tensor([0.0, 0.0, 0.0, 0.5, 0.0, 0.0], device=device, dtype=torch.float32),
    )
    return gathered, tile_lut, box_luts, t_luts, height, width, tile_h, tile_w


@pytest.mark.cpu_only
def test_u4_vae_contracts_and_cpu_references() -> None:
    x = torch.randn(2, 4, 16, dtype=torch.float16)
    weight = torch.randn(32, 16, dtype=torch.float16)
    bias = torch.randn(32, dtype=torch.float16)
    out = vae.h3_vae_gate_up_swiglu.reference(x, weight, bias)
    up, gate = F.linear(x.float(), weight.float(), bias.float()).chunk(2, dim=-1)
    torch.testing.assert_close(out, (up * F.silu(gate)).to(torch.float16), atol=1e-3, rtol=1e-3)
    with pytest.raises(AssertionError):
        vae.h3_vae_gate_up_swiglu.is_valid(x, weight, bias)

    u_in = torch.randn(1, 4, 3 * 2 * 2 * 2, dtype=torch.float16)
    u_out = vae.h3_vae_unpatchify_fp16.reference(u_in, 1, 2, 2, 3, 2, 2, 2)
    assert u_out.shape == (1, 3, 2, 4, 4) and u_out.dtype == torch.float16
    assert vae.h3_vae_video_to_uint8.can_use(u_out) is False


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qkv_qk_rope.CELLS, ids=lambda c: c.why)
def test_u4_vae_qkv_qk_rope_cells_cuda(cell) -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    batch = cell.spec["batch"]
    vqx = (
        torch.randn(
            batch, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16
        )
        * 0.1
    )
    vqw = (
        torch.randn(vae.VAE_QKV_QKV_DIM, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16)
        * 0.02
    )
    vqb = torch.randn(vae.VAE_QKV_QKV_DIM, device=dev, dtype=torch.float16) * 0.01
    vang = (
        torch.linspace(
            0.0, 1.0, vae.VAE_QKV_SEQ_LEN * vae.VAE_QKV_ROTARY_DIM, device=dev, dtype=torch.float32
        )
        .view(1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_ROTARY_DIM)
        .expand(batch, -1, -1)
        .contiguous()
    )
    vcos, vsin = torch.cos(vang), torch.sin(vang)

    assert vae.h3_vae_qkv_qk_rope.can_use(
        enabled=True, weight_device=vqw.device, hidden_states=vqx, rotary_emb=(vcos, vsin)
    )
    u4_vae_qkv_k._compiled.clear()
    vae.h3_vae_qkv_qk_rope.is_valid(vqx, vqw, vqb, vcos, vsin)
    vq_o, vk_o, vv_o = vae.h3_vae_qkv_qk_rope(vqx, vqw, vqb, vcos, vsin)
    assert len(u4_vae_qkv_k._compiled) > 0
    vq_r, vk_r, vv_r = vae.h3_vae_qkv_qk_rope.reference(vqx, vqw, vqb, vcos, vsin)
    torch.testing.assert_close(vq_o, vq_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(vk_o, vk_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(vv_o, vv_r, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qk_norm_rope.CELLS, ids=lambda c: c.why)
def test_u4_vae_qk_norm_rope_cells_cuda(cell) -> None:
    torch.manual_seed(1)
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
def test_u4_vae_norm_and_res_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    x = torch.randn(1, rows, hidden, device=dev, dtype=torch.float32) * 0.2
    a = torch.randn(1, rows, hidden, device=dev, dtype=torch.float16) * 0.2
    scale = torch.ones(hidden, device=dev, dtype=torch.float32) * 0.5
    w = torch.ones(hidden, device=dev, dtype=torch.float32)

    for op in (vae.h3_vae_scale_res_rmsnorm, vae.h3_vae_scale_res_rmsnorm_fast):
        op.is_valid(x, a, scale, w, 1e-6)
        x1_o, m_o = op(x, a, scale, w, 1e-6)
        x1_r, m_r = op.reference(x, a, scale, w, 1e-6)
        torch.testing.assert_close(x1_o, x1_r, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)

    vae.h3_vae_scale_res_add.is_valid(x, a, scale)
    torch.testing.assert_close(
        vae.h3_vae_scale_res_add(x, a, scale),
        vae.h3_vae_scale_res_add.reference(x, a, scale),
        atol=1e-3,
        rtol=1e-3,
    )

    vae.h3_vae_rmsnorm.is_valid(x, w, 1e-6)
    torch.testing.assert_close(
        vae.h3_vae_rmsnorm(x, w, 1e-6),
        vae.h3_vae_rmsnorm.reference(x, w, 1e-6),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_swiglu.CELLS, ids=lambda c: c.why)
def test_u4_vae_swiglu_cells_cuda(cell) -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    rows, inter = cell.spec["rows"], cell.spec["intermediate"]
    y = torch.randn(1, rows, 2 * inter, device=dev, dtype=torch.float16) * 0.2
    vae.h3_vae_swiglu.is_valid(y)
    torch.testing.assert_close(
        vae.h3_vae_swiglu(y), vae.h3_vae_swiglu.reference(y), atol=2e-2, rtol=2e-2
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_gate_up_swiglu.CELLS, ids=lambda c: c.why)
def test_u4_vae_gate_up_swiglu_cells_cuda(cell) -> None:
    torch.manual_seed(4)
    dev = torch.device("cuda")
    rows, hidden, inter = cell.spec["rows"], cell.spec["hidden"], cell.spec["intermediate"]
    x = torch.randn(1, rows, hidden, device=dev, dtype=torch.float16) * 0.1
    w = torch.randn(2 * inter, hidden, device=dev, dtype=torch.float16) * 0.02
    b = torch.randn(2 * inter, device=dev, dtype=torch.float16) * 0.01
    vae.h3_vae_gate_up_swiglu.is_valid(x, w, b)
    torch.testing.assert_close(
        vae.h3_vae_gate_up_swiglu(x, w, b),
        vae.h3_vae_gate_up_swiglu.reference(x, w, b),
        atol=3e-2,
        rtol=3e-2,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_attention_d64_cute.CELLS, ids=lambda c: c.why)
def test_u4_vae_attention_cells_cuda(cell) -> None:
    torch.manual_seed(5)
    dev = torch.device("cuda")
    b, s, h, d = cell.spec["batch"], cell.spec["seq"], cell.spec["heads"], cell.spec["dim"]
    q = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 2.0
    k = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 2.0
    v = torch.randn(b, s, h, d, device=dev, dtype=torch.float16)

    assert vae.h3_vae_attention_d64_cute.can_use(q, k, v)
    u4_vae_d64_k._VAE_SDPA_D64_COMPILED.clear()
    vae.h3_vae_attention_d64_cute.is_valid(q, k, v)
    ref = vae.h3_vae_attention_d64_cute.reference(q, k, v).float()
    out_d64 = vae.h3_vae_attention_d64_cute(q, k, v).float()
    assert ((out_d64 - ref).norm() / ref.norm()).item() < 1e-2
    assert len(u4_vae_d64_k._VAE_SDPA_D64_COMPILED) > 0

    vae.h3_vae_attention.is_valid(q, k, v)
    out_att = vae.h3_vae_attention(q, k, v).float()
    assert ((out_att - ref).norm() / ref.norm()).item() < 1e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_stitch_boxes.CELLS, ids=lambda c: c.why)
def test_u4_vae_stitch_boxes_cells_cuda(cell) -> None:
    torch.manual_seed(6)
    dev = torch.device("cuda")
    gathered, tile_lut, box_luts, t_luts, height, width, tile_h, tile_w = _make_stitch_inputs(
        cell.spec, dev
    )
    vae.h3_vae_stitch_boxes.is_valid(
        gathered, tile_lut, box_luts, t_luts, height, width, tile_h, tile_w
    )
    torch.testing.assert_close(
        vae.h3_vae_stitch_boxes(
            gathered, tile_lut, box_luts, t_luts, height, width, tile_h, tile_w
        ),
        vae.h3_vae_stitch_boxes.reference(
            gathered, tile_lut, box_luts, t_luts, height, width, tile_h, tile_w
        ),
        atol=2e-2,
        rtol=2e-2,
    )
    vae.h3_vae_stitch_boxes_to_uint8.is_valid(
        gathered,
        tile_lut,
        box_luts,
        t_luts,
        height,
        width,
        tile_h,
        tile_w,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    )
    u8_o = vae.h3_vae_stitch_boxes_to_uint8(
        gathered,
        tile_lut,
        box_luts,
        t_luts,
        height,
        width,
        tile_h,
        tile_w,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    )
    u8_r = vae.h3_vae_stitch_boxes_to_uint8.reference(
        gathered,
        tile_lut,
        box_luts,
        t_luts,
        height,
        width,
        tile_h,
        tile_w,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    )
    assert (u8_o.int() - u8_r.int()).abs().max().item() <= 1


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_video_to_uint8.CELLS, ids=lambda c: c.why)
def test_u4_vae_video_to_uint8_cells_cuda(cell) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    vid = torch.randn(
        1,
        3,
        cell.spec["frames"],
        cell.spec["height"],
        cell.spec["width"],
        device=dev,
        dtype=torch.float16,
    )
    vae.h3_vae_video_to_uint8.is_valid(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_o = vae.h3_vae_video_to_uint8(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_r = vae.h3_vae_video_to_uint8.reference(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert (u8_o.int() - u8_r.int()).abs().max().item() <= 1


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_audio_activation1d_snake_beta.CELLS, ids=lambda c: c.why)
def test_u4_audio_activation1d_snake_beta_cells_cuda(cell) -> None:
    torch.manual_seed(8)
    dev = torch.device("cuda")
    b, c, length = cell.spec["batch"], cell.spec["channels"], cell.spec["length"]
    x = torch.randn(b, c, length, device=dev, dtype=torch.float32) * 0.5
    alpha_exp = torch.ones(c, device=dev, dtype=torch.float32) * 1.2
    inv_beta = torch.ones(c, device=dev, dtype=torch.float32) * 0.8
    up_f = torch.randn(12, device=dev, dtype=torch.float32) * 0.1
    down_f = torch.randn(12, device=dev, dtype=torch.float32) * 0.1
    vae.h3_audio_activation1d_snake_beta.is_valid(x, alpha_exp, inv_beta, up_f, down_f)
    torch.testing.assert_close(
        vae.h3_audio_activation1d_snake_beta(x, alpha_exp, inv_beta, up_f, down_f),
        vae.h3_audio_activation1d_snake_beta.reference(x, alpha_exp, inv_beta, up_f, down_f),
        atol=1e-3,
        rtol=1e-3,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_prologue_cat_rmsnorm.CELLS, ids=lambda c: c.why)
def test_u4_vae_prologue_cat_rmsnorm_cells_cuda(cell) -> None:
    torch.manual_seed(9)
    dev = torch.device("cuda")
    b, p, reg = cell.spec["batch"], cell.spec["patches"], cell.spec["reg"]
    proj_in = torch.randn(b, p, 2048, device=dev, dtype=torch.float16) * 0.2
    reg_tok = torch.randn(1, reg, 2048, device=dev, dtype=torch.float16) * 0.2
    w = torch.ones(2048, device=dev, dtype=torch.float32)
    vae.h3_vae_prologue_cat_rmsnorm.is_valid(proj_in, reg_tok, w, 1e-6)
    x_o, m_o = vae.h3_vae_prologue_cat_rmsnorm(proj_in, reg_tok, w, 1e-6)
    x_r, m_r = vae.h3_vae_prologue_cat_rmsnorm.reference(proj_in, reg_tok, w, 1e-6)
    torch.testing.assert_close(x_o, x_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_scale_res_layernorm.CELLS, ids=lambda c: c.why)
def test_u4_vae_scale_res_layernorm_cells_cuda(cell) -> None:
    torch.manual_seed(10)
    dev = torch.device("cuda")
    b, total, keep = cell.spec["batch"], cell.spec["total"], cell.spec["keep"]
    x = torch.randn(b, total, 2048, device=dev, dtype=torch.float32) * 0.2
    a = torch.randn(b, total, 2048, device=dev, dtype=torch.float16) * 0.2
    scale = torch.ones(2048, device=dev, dtype=torch.float32) * 0.5
    w = torch.ones(2048, device=dev, dtype=torch.float32)
    bias = torch.zeros(2048, device=dev, dtype=torch.float32)
    vae.h3_vae_scale_res_layernorm.is_valid(x, a, scale, w, bias, 1e-6, keep)
    torch.testing.assert_close(
        vae.h3_vae_scale_res_layernorm(x, a, scale, w, bias, 1e-6, keep),
        vae.h3_vae_scale_res_layernorm.reference(x, a, scale, w, bias, 1e-6, keep),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_unpatchify_fp16.CELLS, ids=lambda c: c.why)
def test_u4_vae_unpatchify_fp16_cells_cuda(cell) -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda")
    b, f, h, w = cell.spec["batch"], cell.spec["f"], cell.spec["h"], cell.spec["w"]
    c, pt, ph, pw = 3, 4, 16, 16
    x = torch.randn(b, f * h * w, c * pt * ph * pw, device=dev, dtype=torch.float16)
    vae.h3_vae_unpatchify_fp16.is_valid(x, f, h, w, c, pt, ph, pw)
    torch.testing.assert_close(
        vae.h3_vae_unpatchify_fp16(x, f, h, w, c, pt, ph, pw),
        vae.h3_vae_unpatchify_fp16.reference(x, f, h, w, c, pt, ph, pw),
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u4_vae_attention_d64_multi_task_repair_cuda() -> None:
    torch.manual_seed(12)
    dev = torch.device("cuda")
    # 2 * 32 * ceil(1797 / 128) = 960 tasks > SM count on SM100; high scale triggers repair path.
    q = torch.randn(2, 1797, 32, 64, device=dev, dtype=torch.float16) * 12.0
    k = torch.randn(2, 1797, 32, 64, device=dev, dtype=torch.float16) * 12.0
    v = torch.randn(2, 1797, 32, 64, device=dev, dtype=torch.float16)
    vae.h3_vae_attention_d64_cute.is_valid(q, k, v)
    out = vae.h3_vae_attention_d64_cute(q, k, v).float()
    assert torch.isfinite(out).all()
    ref = vae.h3_vae_attention_d64_cute.reference(q, k, v).float()
    assert ((out - ref).norm() / ref.norm()).item() < 1.5e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_attention.CELLS, ids=lambda c: c.why)
def test_u4_vae_attention_wrapper_cells_cuda(cell) -> None:
    torch.manual_seed(15)
    dev = torch.device("cuda")
    b, seq, h, d = cell.spec["batch"], cell.spec["seq"], cell.spec["heads"], cell.spec["dim"]
    q = torch.randn(b, seq, h, d, device=dev, dtype=torch.float16) * 0.5
    k = torch.randn(b, seq, h, d, device=dev, dtype=torch.float16) * 0.5
    v = torch.randn(b, seq, h, d, device=dev, dtype=torch.float16) * 0.5
    vae.h3_vae_attention.is_valid(q, k, v)
    actual = vae.h3_vae_attention(q, k, v)
    expected = vae.h3_vae_attention.reference(q, k, v)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
