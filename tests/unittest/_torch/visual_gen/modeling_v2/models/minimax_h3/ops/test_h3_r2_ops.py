# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MiniMax-H3 R2 OpWrapper contracts (AdaLN U8, VAE R2, FA4-1CTA-P2P)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.adaln_cute_u8 import (
    U8_MAX_ROWS,
    U8_MIN_ROWS,
    adaln_cute_u8_rows_ok,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import adaln_u8 as adaln_ops
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vae import (
    h3_vae_scale_res_rmsnorm,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vae_u8 import (
    H3AudioActivation1dSnakeBeta,
    H3VaeAttention,
    H3VaeScaleResRmsNormFast,
    H3VaeStitchBoxesToUint8,
    h3_audio_activation1d_snake_beta,
    h3_vae_attention,
    h3_vae_scale_res_rmsnorm_fast,
    h3_vae_stitch_boxes,
    h3_vae_stitch_boxes_to_uint8,
    h3_vae_video_to_uint8,
)

pytestmark = pytest.mark.cpu_only


def test_adaln_u8_opwrapper_contracts_and_row_bounds() -> None:
    """Verify H3U8NormMod / H3U8GateResNormModExt OpWrapper contracts, row bounds, and references."""
    assert isinstance(adaln_ops.h3_u8_norm_mod, OpWrapper)
    assert isinstance(adaln_ops.h3_u8_gate_res_norm_mod_ext, OpWrapper)
    assert adaln_ops.h3_u8_norm_mod.ARCHS and adaln_ops.h3_u8_norm_mod.CELLS
    assert (
        adaln_ops.h3_u8_gate_res_norm_mod_ext.ARCHS and adaln_ops.h3_u8_gate_res_norm_mod_ext.CELLS
    )

    # Row-regime gate for U8 standalone CuTe AdaLN: [1024, 8192].
    assert U8_MIN_ROWS == 1024 and U8_MAX_ROWS == 8192
    for rows in (1024, 4720, 8192):
        assert adaln_cute_u8_rows_ok(rows)
    for rows in (0, 512, 1023, 8193, 37757):
        assert not adaln_cute_u8_rows_ok(rows)

    gen = torch.Generator().manual_seed(7)
    rows, hidden = 16, 64
    x = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    a = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    w = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16)
    mod = torch.randn((6, 6 * hidden), generator=gen, dtype=torch.bfloat16)
    gate = torch.randn((6, hidden), generator=gen, dtype=torch.bfloat16)
    idx = torch.randint(0, 6, (rows,), generator=gen, dtype=torch.int32)
    eps = 1e-5

    # CPU tensors must be rejected by the CUDA U8 fast-path predicate.
    assert not adaln_ops._can_use_u8_common(x, w, mod, idx, 1, 0)

    # Validate H3U8NormMod is_valid + reference.
    adaln_ops.h3_u8_norm_mod.is_valid(x, w, mod, idx, eps, 1, 0)
    ref_nm = adaln_ops.h3_u8_norm_mod.reference(x, w, mod, idx, eps, 1, 0)
    xf = x.float()
    norm = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).bfloat16()
    mod6 = mod.reshape(6, 6, hidden)
    scale = mod6[:, 1].index_select(0, idx).float()
    shift = mod6[:, 0].index_select(0, idx).float()
    expected_nm = norm.float() * (1.0 + scale) + shift
    torch.testing.assert_close(ref_nm, expected_nm, rtol=0, atol=0)

    # Validate H3U8GateResNormModExt is_valid + reference.
    adaln_ops.h3_u8_gate_res_norm_mod_ext.is_valid(x, a, gate, w, mod, idx, eps, 1, 0)
    res_ext, m_ext = adaln_ops.h3_u8_gate_res_norm_mod_ext.reference(
        x, a, gate, w, mod, idx, eps, 1, 0
    )
    expected_res = (x.float() + gate.index_select(0, idx).float() * a.float()).bfloat16()
    expected_m = adaln_ops.h3_u8_norm_mod.reference(expected_res, w, mod, idx, eps, 1, 0)
    torch.testing.assert_close(res_ext, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(m_ext, expected_m, rtol=0, atol=0)


def test_vae_r2_opwrappers_contracts_and_references() -> None:
    """Verify H3VaeStitchBoxesToUint8, H3AudioActivation1dSnakeBeta, H3VaeAttention, and RMSNormFast."""
    for op, cls in (
        (h3_vae_stitch_boxes_to_uint8, H3VaeStitchBoxesToUint8),
        (h3_audio_activation1d_snake_beta, H3AudioActivation1dSnakeBeta),
        (h3_vae_attention, H3VaeAttention),
        (h3_vae_scale_res_rmsnorm_fast, H3VaeScaleResRmsNormFast),
    ):
        assert isinstance(op, OpWrapper)
        assert isinstance(op, cls)
        assert op.ARCHS and op.CELLS

    gen = torch.Generator().manual_seed(19)

    # 1. H3VaeStitchBoxesToUint8: CPU guard + reference matches stitch_boxes -> video_to_uint8.
    tiles = torch.randn((4, 1, 3, 2, 4, 4), generator=gen, dtype=torch.float16)
    tile_lut = torch.arange(4, dtype=torch.int32)
    box_luts = (
        torch.tensor([0, 0, 4, 4], dtype=torch.int32),
        torch.tensor([4, 4, 8, 8], dtype=torch.int32),
        torch.tensor([0, 4, 0, 4], dtype=torch.int32),
        torch.tensor([4, 8, 4, 8], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        torch.tensor([-1, -1, 0, 1], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        torch.tensor([-1, 0, -1, 2], dtype=torch.int32),
    )
    t_luts = (
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([-1, -1], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([1.0, 1.0], dtype=torch.float32),
    )
    mean = (0.5, 0.5, 0.5)
    std = (0.5, 0.5, 0.5)
    assert not h3_vae_stitch_boxes_to_uint8.can_use(tiles, tile_lut, box_luts, t_luts)
    u8_fused_ref = h3_vae_stitch_boxes_to_uint8.reference(
        tiles, tile_lut, box_luts, t_luts, 8, 8, 8, 8, mean, std
    )
    stitched_ref = h3_vae_stitch_boxes.reference(tiles, tile_lut, box_luts, t_luts, 8, 8, 8, 8)
    u8_two_stage = h3_vae_video_to_uint8.reference(stitched_ref, mean, std)
    assert u8_fused_ref.dtype == torch.uint8 and u8_fused_ref.shape == (1, 2, 8, 8, 3)
    torch.testing.assert_close(u8_fused_ref, u8_two_stage, rtol=0, atol=0)

    # 2. H3AudioActivation1dSnakeBeta: CPU guard + reference matches BigVGAN SnakeBeta Activation1d.
    x_aud = torch.randn((2, 8, 32), generator=gen, dtype=torch.float32)
    alpha_exp = torch.exp(torch.randn((8,), generator=gen, dtype=torch.float32) * 0.2)
    inv_beta = torch.exp(-torch.randn((8,), generator=gen, dtype=torch.float32) * 0.2)
    up_f = torch.randn((12,), generator=gen, dtype=torch.float32) * 0.1
    dn_f = torch.randn((12,), generator=gen, dtype=torch.float32) * 0.1
    assert not h3_audio_activation1d_snake_beta.can_use(x_aud, alpha_exp, inv_beta, up_f, dn_f)
    out_aud = h3_audio_activation1d_snake_beta.reference(x_aud, alpha_exp, inv_beta, up_f, dn_f)
    assert out_aud.shape == x_aud.shape and out_aud.dtype == x_aud.dtype

    x_pad = F.pad(x_aud, (5, 5), mode="replicate")
    u = F.conv_transpose1d(x_pad, up_f.reshape(1, 1, 12).expand(8, -1, -1), stride=2, groups=8)[
        ..., 15:-15
    ]
    s = u + inv_beta.view(1, 8, 1) * torch.sin(alpha_exp.view(1, 8, 1) * u).pow(2)
    exp_aud = F.conv1d(
        F.pad(s, (5, 6), mode="replicate"),
        dn_f.reshape(1, 1, 12).expand(8, -1, -1),
        stride=2,
        groups=8,
    )
    torch.testing.assert_close(out_aud, exp_aud, rtol=1e-6, atol=1e-6)

    # 3. H3VaeAttention: CPU guard + reference matches FP32 SDPA.
    q = torch.randn((2, 16, 4, 64), generator=gen, dtype=torch.float16)
    k = torch.randn((2, 16, 4, 64), generator=gen, dtype=torch.float16)
    v = torch.randn((2, 16, 4, 64), generator=gen, dtype=torch.float16)
    assert not h3_vae_attention.can_use(q, k, v)
    att_ref = h3_vae_attention.reference(q, k, v)
    att_exp = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
        )
        .transpose(1, 2)
        .to(torch.float16)
    )
    torch.testing.assert_close(att_ref, att_exp, rtol=0, atol=0)

    # 4. H3VaeScaleResRmsNormFast: CPU guard + reference matches H3VaeScaleResRmsNorm.
    xr = torch.randn((12, 32), generator=gen, dtype=torch.float16)
    ar = torch.randn((12, 32), generator=gen, dtype=torch.float16)
    sc = torch.randn((32,), generator=gen, dtype=torch.float16)
    wr = torch.randn((32,), generator=gen, dtype=torch.float16)
    assert not h3_vae_scale_res_rmsnorm_fast.can_use(xr, ar, sc, wr, 1e-6)
    x1_f, m_f = h3_vae_scale_res_rmsnorm_fast.reference(xr, ar, sc, wr, 1e-6)
    x1_s, m_s = h3_vae_scale_res_rmsnorm.reference(xr, ar, sc, wr, 1e-6)
    torch.testing.assert_close(x1_f, x1_s, rtol=0, atol=0)
    torch.testing.assert_close(m_f, m_s, rtol=0, atol=0)


def test_fa4_p2p_opwrapper_contract_and_collective_reference() -> None:
    """Verify H3Fa4P2P OpWrapper contract, CPU guards, and collective BHSD/BSHD reference."""
    fa4_ops = pytest.importorskip(
        "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fa4_p2p"
    )
    fa4_kern = pytest.importorskip(
        "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.fa4_p2p_cute"
    )
    op = fa4_ops.h3_fa4_p2p
    assert isinstance(op, OpWrapper)
    assert op.ARCHS and op.CELLS
    assert fa4_kern.default_fa4_ex2_emu() is True

    world_size = 2
    local_rows = 6
    s_pad = world_size * local_rows
    valid_seq_len = 10
    local_heads = 2
    head_dim = 128
    sm_scale = head_dim**-0.5

    gen = torch.Generator().manual_seed(31)
    per_rank_bhsd = []
    per_rank_bshd = []
    for _ in range(world_size):
        q = torch.randn((1, local_heads, s_pad, head_dim), generator=gen, dtype=torch.bfloat16)
        k = torch.randn((1, local_heads, s_pad, head_dim), generator=gen, dtype=torch.bfloat16)
        v = torch.randn((1, local_heads, s_pad, head_dim), generator=gen, dtype=torch.bfloat16)
        # Poison trailing padded tokens to verify valid_seq_len trimming ignores them.
        v[:, :, valid_seq_len:, :] = 1e3
        per_rank_bhsd.append((q, k, v))
        per_rank_bshd.append(
            (
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
            )
        )

    # CPU tensors must fail can_use cleanly.
    q0, k0, v0 = per_rank_bhsd[0]
    assert not op.can_use(
        q0,
        k0,
        v0,
        group_name="ulysses",
        world_size=world_size,
        local_rows=local_rows,
        valid_seq_len=valid_seq_len,
        heads_first=True,
    )

    # BHSD and BSHD collective references must match bit-exactly across all ranks.
    for rank in range(world_size):
        out_bhsd = op.reference(
            per_rank_bhsd, rank, local_rows, valid_seq_len, sm_scale, heads_first=True
        )
        out_bshd = op.reference(
            per_rank_bshd, rank, local_rows, valid_seq_len, sm_scale, heads_first=False
        )
        assert out_bhsd.shape == (1, local_rows, world_size * local_heads, head_dim)
        torch.testing.assert_close(out_bhsd, out_bshd, rtol=0, atol=0)
        if rank == 1:
            # Rows 10..11 (indices 4..5 on rank 1) are trailing padding -> zeroed.
            assert torch.count_nonzero(out_bhsd[:, 4:, :, :]) == 0

    # valid_seq_len == 0 edge case returns exact zeros.
    out_zero = op.reference(per_rank_bhsd, 0, local_rows, 0, sm_scale, heads_first=True)
    assert out_zero.shape == (1, local_rows, world_size * local_heads, head_dim)
    assert torch.count_nonzero(out_zero) == 0
