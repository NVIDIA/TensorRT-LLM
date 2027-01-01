# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and SM103 GPU parity tests for FP8 DeepGEMM prologue OpWrappers."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_dg_prologues import (
    SCALE_LD_ALIGN,
    layer_norm_fp8_quantize_dg,
    v_up_fp8_quantize_dg,
    v_up_fp8_quantize_into,
)
from tensorrt_llm._utils import get_sm_version

_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="requires GB300/SM103",
)


@pytest.mark.cpu_only
def test_fp8_dg_prologues_is_valid_contracts() -> None:
    """Validate ``is_valid`` acceptance and refusal on CPU tensors."""
    x = torch.randn((4, 256), dtype=torch.bfloat16)
    w = torch.ones((256,), dtype=torch.bfloat16)
    b = torch.zeros((256,), dtype=torch.bfloat16)
    layer_norm_fp8_quantize_dg.is_valid(x, w, b, 1e-6)
    with pytest.raises(ValueError):
        layer_norm_fp8_quantize_dg.is_valid(x.float(), w, b, 1e-6)
    with pytest.raises(ValueError):
        layer_norm_fp8_quantize_dg.is_valid(x, w[:128], b, 1e-6)

    lat = torch.randn((4, 4, 64), dtype=torch.bfloat16)
    v_b_t = torch.randn((4, 64, 128), dtype=torch.bfloat16)
    v_up_fp8_quantize_dg.is_valid(lat, v_b_t)
    with pytest.raises(ValueError):
        v_up_fp8_quantize_dg.is_valid(lat, v_b_t[:, :, :64])
    with pytest.raises(ValueError):
        v_up_fp8_quantize_dg.is_valid(lat[:, :, :0], v_b_t[:, :0, :])
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
        _fp8_dg_prologue_kernels as _pk,
    )

    assert all(_pk._v_up_launch_config(r, 64)[1] == 64 for r in (1, 4, 32, 128, 256))
    assert all(512 % _pk._v_up_launch_config(r, 512)[1] == 0 for r in (1, 4, 32, 128, 256))

    codes = torch.empty((8, 512), dtype=torch.float8_e4m3fn)
    scale_buf = torch.empty((1, 2 * SCALE_LD_ALIGN), dtype=torch.int32)
    v_up_fp8_quantize_into.is_valid(lat, v_b_t, codes, scale_buf, 2, 8)
    with pytest.raises(ValueError):
        v_up_fp8_quantize_into.is_valid(lat, v_b_t, codes, scale_buf, 6, 8)
    strided_backing = torch.empty((8, 1024), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        v_up_fp8_quantize_into.is_valid(lat, v_b_t, strided_backing[:, ::2], scale_buf, 2, 8)


@_SM103
@pytest.mark.parametrize("width", (128, 256, 512))
def test_layer_norm_fp8_quantize_dg_small_widths(width: int) -> None:
    """Small widths (< 512) pad BLOCK_N to 512 so 4-block UE8M0 scale packing stays valid."""
    rows, eps = 4, 1e-6
    g = torch.Generator(device="cuda").manual_seed(900 + width)
    x = torch.randn((rows, width), generator=g, device="cuda", dtype=torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn((width,), generator=g, device="cuda")).to(torch.bfloat16)
    b = (0.05 * torch.randn((width,), generator=g, device="cuda")).to(torch.bfloat16)
    layer_norm_fp8_quantize_dg.is_valid(x, w, b, eps)
    got_q, got_s = layer_norm_fp8_quantize_dg(x, w, b, eps, use_pdl=True)
    ref_q, ref_s = layer_norm_fp8_quantize_dg.reference(x, w, b, eps)
    assert torch.equal(got_s, ref_s)
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=0.125, rtol=0.125)


@_SM103
@pytest.mark.parametrize("cell", layer_norm_fp8_quantize_dg.CELLS, ids=lambda c: c.why)
def test_layer_norm_fp8_quantize_dg_cells(cell) -> None:
    """Verify ``layer_norm_fp8_quantize_dg`` matches its reference across every cell."""
    rows, width, eps = cell.spec["rows"], cell.spec["width"], cell.spec["eps"]
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + width)
    x = torch.randn((rows, width), generator=g, device="cuda", dtype=torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn((width,), generator=g, device="cuda")).to(torch.bfloat16)
    b = (0.05 * torch.randn((width,), generator=g, device="cuda")).to(torch.bfloat16)
    layer_norm_fp8_quantize_dg.is_valid(x, w, b, eps)
    got_q, got_s = layer_norm_fp8_quantize_dg(x, w, b, eps, use_pdl=True)
    ref_q, ref_s = layer_norm_fp8_quantize_dg.reference(x, w, b, eps)
    assert torch.equal(got_s, ref_s)
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=0.125, rtol=0.125)


@_SM103
@pytest.mark.parametrize("cell", v_up_fp8_quantize_dg.CELLS, ids=lambda c: c.why)
def test_v_up_fp8_quantize_dg_cells(cell) -> None:
    """Verify ``v_up_fp8_quantize_dg`` matches its reference across every cell."""
    rows = cell.spec["rows"]
    heads = cell.spec["heads"]
    kv = cell.spec["kv"]
    v_dim = cell.spec["v_dim"]
    g = torch.Generator(device="cuda").manual_seed(rows * 17 + heads)
    lat = (torch.randn((rows, heads, kv), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    v_b_t = (torch.randn((heads, kv, v_dim), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    v_up_fp8_quantize_dg.is_valid(lat, v_b_t)
    got_q, got_s = v_up_fp8_quantize_dg(lat, v_b_t, use_pdl=True)
    ref_q, ref_s = v_up_fp8_quantize_dg.reference(lat, v_b_t)
    assert torch.equal(got_s, ref_s)
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=0.125, rtol=0.125)


@_SM103
@pytest.mark.parametrize("cell", v_up_fp8_quantize_into.CELLS, ids=lambda c: c.why)
def test_v_up_fp8_quantize_into_cells(cell) -> None:
    """Verify ``v_up_fp8_quantize_into`` matches its reference slice and alignment zeroing."""
    total_rows = cell.spec["total_rows"]
    slice_rows = cell.spec["slice_rows"]
    row_offset = cell.spec["row_offset"]
    heads = cell.spec["heads"]
    kv = cell.spec["kv"]
    v_dim = cell.spec["v_dim"]
    scale_ld = ((total_rows + SCALE_LD_ALIGN - 1) // SCALE_LD_ALIGN) * SCALE_LD_ALIGN
    g = torch.Generator(device="cuda").manual_seed(total_rows * 13 + row_offset)
    lat = (torch.randn((slice_rows, heads, kv), generator=g, device="cuda") * 0.1).to(
        torch.bfloat16
    )
    v_b_t = (torch.randn((heads, kv, v_dim), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    codes = torch.zeros((total_rows, heads * v_dim), dtype=torch.float8_e4m3fn, device="cuda")
    scale_buf = torch.full((heads // 4, scale_ld), 7, dtype=torch.int32, device="cuda")
    v_up_fp8_quantize_into.is_valid(lat, v_b_t, codes, scale_buf, row_offset, scale_ld)
    ref_codes, ref_scale = v_up_fp8_quantize_into.reference(
        lat, v_b_t, codes, scale_buf, row_offset, scale_ld
    )
    v_up_fp8_quantize_into(lat, v_b_t, codes, scale_buf, row_offset, scale_ld, use_pdl=True)
    assert torch.equal(scale_buf, ref_scale)
    torch.testing.assert_close(
        codes[row_offset : row_offset + slice_rows].float(),
        ref_codes[row_offset : row_offset + slice_rows].float(),
        atol=0.125,
        rtol=0.125,
    )


@_SM103
@pytest.mark.parametrize("kv", (64, 128))
def test_v_up_fp8_quantize_short_kv_parity(kv: int) -> None:
    """Short 64-aligned KV selects BLOCK_K=64 without over-read on both dg and into wrappers."""
    rows, heads, v_dim = 4, 4, 128
    g = torch.Generator(device="cuda").manual_seed(700 + kv)
    lat = (torch.randn((rows, heads, kv), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    v_b_t = (torch.randn((heads, kv, v_dim), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    got_q, got_s = v_up_fp8_quantize_dg(lat, v_b_t, use_pdl=True)
    ref_q, ref_s = v_up_fp8_quantize_dg.reference(lat, v_b_t)
    assert torch.equal(got_s, ref_s)
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=0.125, rtol=0.125)
    codes = torch.zeros((rows, heads * v_dim), dtype=torch.float8_e4m3fn, device="cuda")
    scale_buf = torch.full((heads // 4, SCALE_LD_ALIGN), 7, dtype=torch.int32, device="cuda")
    ref_c, ref_sb = v_up_fp8_quantize_into.reference(
        lat, v_b_t, codes, scale_buf, 0, SCALE_LD_ALIGN
    )
    v_up_fp8_quantize_into(lat, v_b_t, codes, scale_buf, 0, SCALE_LD_ALIGN, use_pdl=True)
    assert torch.equal(scale_buf, ref_sb)
    torch.testing.assert_close(codes.float(), ref_c.float(), atol=0.125, rtol=0.125)
