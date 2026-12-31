# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
    vae_proj_res_cute as vae_proj_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops import vae
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.target_policy import (
    target_policy_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.policy import (
    TARGET_POLICY,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
    U8RuntimeState,
    u8_runtime_state_context,
)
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
def test_u8_vae_contracts_and_cpu_references() -> None:
    x1 = torch.randn(1, 8, 2048, dtype=torch.float32)
    vw = torch.ones(2048, dtype=torch.float16)
    ss = (x1.reshape(-1, 2, 1024) ** 2).sum(dim=-1)
    rn_ref = vae.h3_vae_rmsnorm_from_partial_sq.reference(x1, ss, vw, 1e-6)
    expected = (x1 * torch.rsqrt((x1 * x1).mean(dim=-1, keepdim=True) + 1e-6) * vw.float()).to(
        torch.float16
    )
    torch.testing.assert_close(rn_ref, expected, atol=1e-3, rtol=1e-3)
    q = torch.randn(1, 16, 7, 128, dtype=torch.float16)
    assert vae.h3_vae_attention.can_use(q, q, q) is False


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_qkv_qk_rope.CELLS, ids=lambda c: c.why)
def test_u8_vae_qkv_qk_rope_cells_cuda(cell) -> None:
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
@pytest.mark.parametrize("cell", vae.h3_vae_qk_norm_rope.CELLS, ids=lambda c: c.why)
def test_u8_vae_qk_norm_rope_cells_cuda(cell) -> None:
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
def test_u8_vae_norm_and_res_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    x = torch.randn(1, rows, hidden, device=dev, dtype=torch.float32) * 0.2
    a = torch.randn(1, rows, hidden, device=dev, dtype=torch.float16) * 0.2
    scale = torch.ones(hidden, device=dev, dtype=torch.float32) * 0.5
    w = torch.ones(hidden, device=dev, dtype=torch.float32)

    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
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
    st_u8.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_swiglu.CELLS, ids=lambda c: c.why)
def test_u8_vae_swiglu_cells_cuda(cell) -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    rows, inter = cell.spec["rows"], cell.spec["intermediate"]
    y = torch.randn(1, rows, 2 * inter, device=dev, dtype=torch.float16) * 0.2
    vae.h3_vae_swiglu.is_valid(y)
    torch.testing.assert_close(
        vae.h3_vae_swiglu(y), vae.h3_vae_swiglu.reference(y), atol=2e-2, rtol=2e-2
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_proj_res_sumsq.CELLS, ids=lambda c: c.why)
def test_u8_vae_proj_res_sumsq_and_rmsnorm_from_partial_sq_cells_cuda(cell) -> None:
    torch.manual_seed(4)
    dev = torch.device("cuda")
    rows, k_dim = cell.spec["rows"], cell.spec["k"]
    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        pa = torch.randn(1, rows, k_dim, device=dev, dtype=torch.float16) * 0.1
        pw = torch.randn(2048, k_dim, device=dev, dtype=torch.float16) * 0.02
        pb = torch.randn(2048, device=dev, dtype=torch.float16) * 0.01
        px_res = torch.randn(1, rows, 2048, device=dev, dtype=torch.float32) * 0.1
        pscale = torch.ones(2048, device=dev, dtype=torch.float32) * 0.5
        pnorm_w = torch.ones(2048, device=dev, dtype=torch.float32)
        proj_lin = torch.nn.Linear(k_dim, 2048, bias=True, device=dev, dtype=torch.float16)
        proj_lin.weight.data.copy_(pw)
        proj_lin.bias.data.copy_(pb)

        assert vae.h3_vae_proj_res_sumsq.can_use(pa, proj_lin, px_res, pscale, min_rows=1)
        vae_proj_k._compiled_proj.clear()
        vae.h3_vae_proj_res_sumsq.is_valid(pa, pw, pb, px_res, pscale)
        x1_o, ss_o = vae.h3_vae_proj_res_sumsq(pa, pw, pb, px_res, pscale)
        assert len(vae_proj_k._compiled_proj) > 0
        x1_r, ss_r = vae.h3_vae_proj_res_sumsq.reference(pa, pw, pb, px_res, pscale)
        torch.testing.assert_close(x1_o, x1_r, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(ss_o, ss_r, atol=1e-1, rtol=3e-2)

        assert vae.h3_vae_rmsnorm_from_partial_sq.can_use(x1_o, ss_o, pnorm_w)
        vae_proj_k._compiled_norm.clear()
        vae.h3_vae_rmsnorm_from_partial_sq.is_valid(x1_o, ss_o, pnorm_w, 1e-6)
        m_o = vae.h3_vae_rmsnorm_from_partial_sq(x1_o, ss_o, pnorm_w, 1e-6)
        assert len(vae_proj_k._compiled_norm) > 0
        m_r = vae.h3_vae_rmsnorm_from_partial_sq.reference(x1_o, ss_o, pnorm_w, 1e-6)
        torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)
    st_u8.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_attention.CELLS, ids=lambda c: c.why)
def test_u8_vae_attention_cells_cuda(cell) -> None:
    torch.manual_seed(5)
    dev = torch.device("cuda")
    b, s, h, d = cell.spec["batch"], cell.spec["seq"], cell.spec["heads"], cell.spec["dim"]
    q = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 2.0
    k = torch.randn(b, s, h, d, device=dev, dtype=torch.float16) * 2.0
    v = torch.randn(b, s, h, d, device=dev, dtype=torch.float16)
    vae.h3_vae_attention.is_valid(q, k, v)
    out = vae.h3_vae_attention(q, k, v).float()
    ref = vae.h3_vae_attention.reference(q, k, v).float()
    assert out.shape == ref.shape
    assert ((out - ref).norm() / ref.norm()).item() < 2e-2


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_stitch_boxes.CELLS, ids=lambda c: c.why)
def test_u8_vae_stitch_boxes_cells_cuda(cell) -> None:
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
def test_u8_vae_video_to_uint8_cells_cuda(cell) -> None:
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
def test_u8_audio_activation1d_snake_beta_cells_cuda(cell) -> None:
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
@pytest.mark.parametrize("cell", vae.h3_vae_proj_in_pad_rmsnorm.CELLS, ids=lambda c: c.why)
def test_u8_vae_proj_in_pad_rmsnorm_cells_cuda(cell) -> None:
    torch.manual_seed(9)
    dev = torch.device("cuda")
    b, p = cell.spec["batch"], cell.spec["patches"]
    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        y_raw = torch.randn(b, p, 2048, device=dev, dtype=torch.float16) * 0.2
        bias = torch.randn(2048, device=dev, dtype=torch.float16) * 0.05
        reg = torch.randn(1, 4, 2048, device=dev, dtype=torch.float32) * 0.2
        w = torch.ones(2048, device=dev, dtype=torch.float32)
        vae.h3_vae_proj_in_pad_rmsnorm.is_valid(y_raw, bias, reg, w, 1e-6)
        x_o, m_o = vae.h3_vae_proj_in_pad_rmsnorm(y_raw, bias, reg, w, 1e-6)
        x_r, m_r = vae.h3_vae_proj_in_pad_rmsnorm.reference(y_raw, bias, reg, w, 1e-6)
        torch.testing.assert_close(x_o, x_r, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)
    st_u8.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_scale_res_layernorm_slice.CELLS, ids=lambda c: c.why)
def test_u8_vae_scale_res_layernorm_slice_cells_cuda(cell) -> None:
    torch.manual_seed(10)
    dev = torch.device("cuda")
    b, patches = cell.spec["batch"], cell.spec["patches"]
    total = patches + 5
    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        x = torch.randn(b, total, 2048, device=dev, dtype=torch.float32) * 0.2
        a = torch.randn(b, total, 2048, device=dev, dtype=torch.float16) * 0.2
        scale = torch.ones(2048, device=dev, dtype=torch.float32) * 0.5
        w = torch.ones(2048, device=dev, dtype=torch.float32)
        bias = torch.zeros(2048, device=dev, dtype=torch.float32)
        vae.h3_vae_scale_res_layernorm_slice.is_valid(x, a, scale, w, bias, 1e-6, patches)
        torch.testing.assert_close(
            vae.h3_vae_scale_res_layernorm_slice(x, a, scale, w, bias, 1e-6, patches),
            vae.h3_vae_scale_res_layernorm_slice.reference(x, a, scale, w, bias, 1e-6, patches),
            atol=2e-2,
            rtol=2e-2,
        )
    st_u8.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", vae.h3_vae_unpatchify.CELLS, ids=lambda c: c.why)
def test_u8_vae_unpatchify_cells_cuda(cell) -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda")
    b = cell.spec["batch"]
    f, h, w, c, pt, p = 7, 16, 16, 3, 4, 16
    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        hidden = torch.randn(b, f * h * w, c * pt * p * p, device=dev, dtype=torch.float16)
        vae.h3_vae_unpatchify.is_valid(hidden, b, f, h, w, c, pt, p)
        torch.testing.assert_close(
            vae.h3_vae_unpatchify(hidden, b, f, h, w, c, pt, p),
            vae.h3_vae_unpatchify.reference(hidden, b, f, h, w, c, pt, p),
            atol=0,
            rtol=0,
        )
    st_u8.cleanup()
