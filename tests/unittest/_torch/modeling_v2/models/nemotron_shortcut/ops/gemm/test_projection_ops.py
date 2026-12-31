# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive every precision-specific GEMM contract against its plain-Torch reference."""

import math
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8 import (
    fp8_projection,
    fp8_projection_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.grouped_mm_sm90 import (
    grouped_mm_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.mxfp8 import (
    mxfp8_gemm,
    mxfp8_masked_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.mxfp8_w8a16 import (
    mxfp8_w8a16_experts,
    mxfp8_w8a16_mm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4 import (
    nvfp4_fixed_cutlass_gemm,
    nvfp4_masked_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_w4a16 import (
    nvfp4_w4a16_experts,
    nvfp4_w4a16_mm,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} GPU",
)

_BLACKWELL_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.sm10x_served(torch.cuda.get_device_capability()),
    reason=f"block-scaled grouped GEMMs require {archs.sm10x_names()}",
)
_HOPPER_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Hopper FP8 accumulation path targets SM90",
)


def _input(*shape: int) -> torch.Tensor:
    # Exactly representable values avoid the FP4 quantizer's documented tie window.
    return ((torch.arange(math.prod(shape), device="cuda").reshape(shape) % 31 - 15) / 8).bfloat16()


def _weights(nvfp4: bool, k: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    experts, width = 3, 256
    row = torch.arange(width, device="cuda")
    block = torch.arange(k // (16 if nvfp4 else 32), device="cuda")
    weights, scales = [], []
    for expert in range(experts):
        columns = (row + 13 * expert) % k
        if nvfp4:
            weight = torch.zeros(width, k // 2, dtype=torch.uint8, device="cuda")
            weight[row, columns // 2] = (2 << (4 * (columns % 2))).byte()
            sf = (0.5 + ((row[:, None] + block + expert) % 4) / 4).to(torch.float8_e4m3fn)
            scale = fp4_quantize._swizzle(sf.view(torch.uint8))
        else:
            weight = torch.zeros(width, k, device="cuda")
            weight[row, columns] = 1
            weight = weight.to(torch.float8_e4m3fn)
            sf = ((row[:, None] + block + expert) % 4 + 125).byte()
            scale = mxfp8_quantize._swizzle(sf)
        weights.append(weight)
        scales.append(scale)
    return torch.stack(weights), torch.stack(scales)


def _assert_active(actual: torch.Tensor, expected: torch.Tensor, counts: torch.Tensor) -> None:
    # Both references accumulate in true FP32. A single BF16 output rounding can
    # straddle a quantization boundary, so permit two BF16 ulps at unit magnitude.
    for group, count in enumerate(counts.tolist()):
        torch.testing.assert_close(
            actual[group, :count], expected[group, :count], rtol=0.015625, atol=0.015625
        )


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", fp8_projection.CELLS, ids=lambda cell: cell.why)
def test_fp8_projection_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    x = _input(rows, 128)
    weight = torch.eye(128, device="cuda").to(torch.float8_e4m3fn)
    args = x, weight, torch.tensor(0.125, device="cuda"), torch.tensor(0.75, device="cuda")
    certifying(fp8_projection)
    with true_fp32_matmul():
        actual, expected = fp8_projection(*args), fp8_projection.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", fp8_projection_sm90.CELLS, ids=lambda cell: cell.why)
def test_fp8_projection_sm90_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    certifying(fp8_projection_sm90)
    if cell.spec.get("random"):
        n, k = cell.spec["n"], cell.spec["k"]
        batch_check_rows = cell.spec["batch_check_rows"]
        gen = torch.Generator(device="cuda").manual_seed(17)
        x_full = (
            torch.randn((batch_check_rows, k), generator=gen, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        weight = (torch.randn((n, k), generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        input_scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        weight_scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
        with true_fp32_matmul():
            actual = fp8_projection_sm90(x_full[:rows], weight, input_scale, weight_scale)
            expected = fp8_projection_sm90.reference(
                x_full[:rows], weight, input_scale, weight_scale
            )
            empty_out = fp8_projection_sm90(x_full[:0], weight, input_scale, weight_scale)
        assert empty_out.shape == (0, n) and empty_out.dtype == x_full.dtype
        rel_rms = float(
            (actual.float() - expected.float()).pow(2).mean().sqrt()
            / expected.float().pow(2).mean().sqrt().clamp_min(1e-9)
        )
        assert rel_rms <= 1e-3, f"unexpected FP8 accumulation error: rel_rms={rel_rms:.6f}"
        # Verify exact bitwise row-level invariance across the 128-row fixed-bucket boundaries.
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutDecoder

        def _fixed_fp8(inp: torch.Tensor) -> torch.Tensor:
            return ShortcutDecoder._fixed_rows(
                fp8_projection_sm90, inp, weight, input_scale, weight_scale
            )

        fixed_full = _fixed_fp8(x_full)
        for m in (1, 127, 128, 129):
            assert torch.equal(_fixed_fp8(x_full[:m]), fixed_full[:m])
        assert _fixed_fp8(x_full[:0]).shape == (0, n)
        return
    x = _input(rows, 128)
    weight = torch.eye(128, device="cuda").to(torch.float8_e4m3fn)
    args = x, weight, torch.tensor(0.125, device="cuda"), torch.tensor(0.75, device="cuda")
    with true_fp32_matmul():
        actual, expected = fp8_projection_sm90(*args), fp8_projection_sm90.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", mxfp8_gemm.CELLS, ids=lambda cell: cell.why)
def test_mxfp8_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    weight, scales = _weights(False)
    act, act_scale = mxfp8_quantize(_input(cell.spec["rows"], 256), alignment=128)
    args = act, act_scale, weight[1], scales[1], torch.bfloat16
    certifying(mxfp8_gemm)
    with true_fp32_matmul():
        actual, expected = mxfp8_gemm(*args), mxfp8_gemm.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", mxfp8_masked_gemm.CELLS, ids=lambda cell: cell.why)
def test_mxfp8_masked_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    counts = torch.tensor([rows, 0, rows // 2], device="cuda", dtype=torch.int32)
    weight, scales = _weights(False)
    args = _input(3, rows, 160), counts, weight, scales
    certifying(mxfp8_masked_gemm)
    with true_fp32_matmul():
        actual, expected = mxfp8_masked_gemm(*args), mxfp8_masked_gemm.reference(*args)
    _assert_active(actual, expected, counts)


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", nvfp4_fixed_cutlass_gemm.CELLS, ids=lambda cell: cell.why)
def test_nvfp4_fixed_cutlass_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    gen = torch.Generator(device="cuda").manual_seed(607 + rows)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    w_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    unit = torch.ones((1,), device="cuda", dtype=torch.float32)
    packed, scales = fp4_quantize(x, unit, 16)
    weight, block_scales = fp4_quantize(w_bf16, unit, 16)
    args = (packed, weight, scales, block_scales, unit, torch.bfloat16)
    certifying(nvfp4_fixed_cutlass_gemm)
    with true_fp32_matmul():
        actual = nvfp4_fixed_cutlass_gemm(*args)
        expected = nvfp4_fixed_cutlass_gemm.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", nvfp4_masked_gemm.CELLS, ids=lambda cell: cell.why)
def test_nvfp4_masked_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    counts = torch.tensor([rows, 0, rows // 2], device="cuda", dtype=torch.int32)
    k = cell.spec.get("k", 256)
    weight, scales = _weights(True, k)
    inverse = torch.tensor([8, 16, 4], device="cuda", dtype=torch.float32)
    alpha = torch.tensor([0.125, 0.0625, 0.25], device="cuda")
    args = _input(3, rows, min(160, k)), counts, weight, scales, inverse, alpha
    certifying(nvfp4_masked_gemm)
    with true_fp32_matmul():
        actual, expected = nvfp4_masked_gemm(*args), nvfp4_masked_gemm.reference(*args)
    _assert_active(actual, expected, counts)


def _nvfp4_linear(
    shape: tuple[int, ...], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    *bank, n, k = shape
    packed = torch.randint(
        0, 256, (*bank, n, k // 2), generator=gen, dtype=torch.uint8, device="cuda"
    )
    sf = (0.5 + torch.randint(0, 4, (*bank, n, k // 16), generator=gen, device="cuda") / 4).to(
        torch.float8_e4m3fn
    )
    s2 = (
        torch.linspace(0.125, 0.5, bank[0], dtype=torch.float32, device="cuda")
        if bank
        else torch.full([1], 0.25, dtype=torch.float32, device="cuda")
    )
    return packed, sf.view(torch.uint8), s2


def _mxfp8_linear(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    *bank, n, k = shape
    w = (torch.randn((*bank, n, k), generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sf = torch.randint(
        124, 130, (*bank, n, k // 32), generator=gen, dtype=torch.uint8, device="cuda"
    )
    return w, sf


def _expert_routing(
    tokens: int, num_local: int, ep_rank: int, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    total_experts = num_local * (ep_rank + 1)
    # Leave at least one local expert inactive when ep_rank > 0 to exercise active-only dequant.
    active_span = total_experts - 1 if ep_rank > 0 and num_local > 1 else total_experts
    expert_ids = torch.stack(
        [
            torch.tensor([(t * 3 + k) % active_span for k in range(topk)], dtype=torch.int32)
            for t in range(tokens)
        ]
    ).cuda()
    scores = torch.linspace(0.15, 0.85, tokens * topk, dtype=torch.float32, device="cuda").reshape(
        tokens, topk
    )
    return expert_ids, scores


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", grouped_mm_sm90.CELLS, ids=lambda c: c.why)
def test_grouped_mm_sm90_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    counts = s["counts"]
    k_dim, n_dim, trailing = s["k"], s["n"], s["trailing"]
    num_groups = len(counts)
    active_rows = sum(counts)
    m_total = active_rows + trailing
    gen = torch.Generator(device="cuda").manual_seed(701 + m_total + num_groups)
    a = (torch.randn((m_total, k_dim), generator=gen, device="cuda") * 0.25).bfloat16()
    b_nk = (torch.randn((num_groups, n_dim, k_dim), generator=gen, device="cuda") * 0.25).bfloat16()
    if s.get("nan_inactive"):
        for g, count in enumerate(counts):
            if count == 0:
                b_nk[g].fill_(float("nan"))
    b = b_nk.transpose(1, 2)
    offs = torch.tensor(counts, dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    certifying(grouped_mm_sm90)
    with true_fp32_matmul():
        actual = grouped_mm_sm90(a, b, offs)
        expected = grouped_mm_sm90.reference(a, b, offs)
    assert not bool(actual.isnan().any())
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    if trailing:
        assert torch.equal(actual[active_rows:], torch.zeros_like(actual[active_rows:]))

    if s.get("batch_check"):
        assert active_rows / num_groups > 128
        # Verify exact row-level batch invariance vs single-row launches across group boundaries.
        start = 0
        for g, count in enumerate(counts):
            if count == 0:
                continue
            for offset in (0, count // 2, count - 1):
                row_idx = start + offset
                solo_offs = torch.tensor(
                    [0] * g + [1] * (num_groups - g), dtype=torch.int32, device="cuda"
                )
                solo = grouped_mm_sm90(a[row_idx : row_idx + 1], b, solo_offs)
                assert torch.equal(actual[row_idx : row_idx + 1], solo)
            start += count
        # Reject offs that exceed a.shape[0] (including int32-max overflow candidates).
        bad_offs = torch.full((num_groups,), 2**31 - 1, dtype=torch.int32, device="cuda")
        with pytest.raises(AssertionError, match="must not exceed"):
            grouped_mm_sm90.is_valid(a, b, bad_offs)


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", nvfp4_w4a16_mm.CELLS, ids=lambda c: c.why)
def test_nvfp4_w4a16_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    x = _input(rows, k)
    w, sf, s2 = _nvfp4_linear((n, k), seed=101 + rows)
    certifying(nvfp4_w4a16_mm)
    with true_fp32_matmul():
        actual, expected = nvfp4_w4a16_mm(x, w, sf, s2), nvfp4_w4a16_mm.reference(x, w, sf, s2)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    # Zero-memory meta checks: reject 2D geometries or strides that overflow int32 dequant offsets.
    meta_x = torch.empty((1, 65536), dtype=torch.bfloat16, device="meta")
    meta_w = torch.empty((65536, 32768), dtype=torch.uint8, device="meta")
    meta_sf = torch.empty((65536, 4096), dtype=torch.uint8, device="meta")
    meta_s2 = torch.empty((1,), dtype=torch.float32, device="meta")
    with pytest.raises(AssertionError):
        nvfp4_w4a16_mm.is_valid(meta_x, meta_w, meta_sf, meta_s2)
    huge_stride_w = torch.empty_strided((64, 64), (1 << 26, 1), dtype=torch.uint8, device="meta")
    small_x = torch.empty((1, 128), dtype=torch.bfloat16, device="meta")
    small_sf = torch.empty((64, 8), dtype=torch.uint8, device="meta")
    with pytest.raises(AssertionError):
        nvfp4_w4a16_mm.is_valid(small_x, huge_stride_w, small_sf, meta_s2)


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", nvfp4_w4a16_experts.CELLS, ids=lambda c: c.why)
def test_nvfp4_w4a16_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    tokens, num_local, ep_rank, topk = s["tokens"], s["num_local"], s["ep_rank"], s["topk"]
    inter, latent = s["inter"], s["latent"]
    batch_invariant = s.get("batch_invariant", False)
    x = _input(tokens, latent)
    if "expert_ids" in s:
        expert_ids = torch.tensor(s["expert_ids"], dtype=torch.int32, device="cuda")
        scores = torch.tensor(s["scores"], dtype=torch.float32, device="cuda")
    else:
        expert_ids, scores = _expert_routing(tokens, num_local, ep_rank, topk)
    up_w, up_sf, up_s2 = _nvfp4_linear((num_local, inter, latent), seed=201 + tokens)
    dn_w, dn_sf, dn_s2 = _nvfp4_linear((num_local, latent, inter), seed=301 + tokens)
    certifying(nvfp4_w4a16_experts)
    args = (x, expert_ids, scores, up_w, up_sf, up_s2, dn_w, dn_sf, dn_s2, ep_rank, 10.0)
    with true_fp32_matmul():
        actual = nvfp4_w4a16_experts(*args, batch_invariant=batch_invariant)
        expected = nvfp4_w4a16_experts.reference(*args, batch_invariant=batch_invariant)
        if num_local > 64:
            chunk1_only_ids = torch.where(expert_ids >= 64, expert_ids, num_local)
            chunk1_only = nvfp4_w4a16_experts.reference(
                x, chunk1_only_ids, scores, up_w, up_sf, up_s2, dn_w, dn_sf, dn_s2, ep_rank, 10.0
            )
            assert float((actual - chunk1_only).abs().max()) > 1e-2
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    if batch_invariant:
        for tok in (0, tokens // 2, tokens - 1):
            solo = nvfp4_w4a16_experts(
                x[tok : tok + 1],
                expert_ids[tok : tok + 1],
                scores[tok : tok + 1],
                up_w,
                up_sf,
                up_s2,
                dn_w,
                dn_sf,
                dn_s2,
                ep_rank,
                10.0,
                batch_invariant=True,
            )
            assert torch.equal(actual[tok : tok + 1], solo)
        # Non-contiguous secondary scales would read wrong expert slots in Triton dequant.
        strided_s2 = torch.linspace(0.1, 0.8, num_local * 2, dtype=torch.float32, device="cuda")[
            ::2
        ]
        with pytest.raises(AssertionError):
            nvfp4_w4a16_experts.is_valid(
                x, expert_ids, scores, up_w, up_sf, strided_s2, dn_w, dn_sf, dn_s2, ep_rank, 10.0
            )
        with pytest.raises(AssertionError):
            nvfp4_w4a16_experts.is_valid(
                x, expert_ids, scores, up_w, up_sf, up_s2, dn_w, dn_sf, strided_s2, ep_rank, 10.0
            )
        # Zero-memory meta checks: reject 64-expert chunks or strides that overflow int32 offsets.
        meta_ex = torch.empty((1, 8192), dtype=torch.bfloat16, device="meta")
        meta_ids = torch.empty((1, 2), dtype=torch.int32, device="meta")
        meta_sc = torch.empty((1, 2), dtype=torch.float32, device="meta")
        meta_up = torch.empty((64, 8192, 4096), dtype=torch.uint8, device="meta")
        meta_up_sf = torch.empty((64, 8192, 512), dtype=torch.uint8, device="meta")
        meta_s2_64 = torch.empty((64,), dtype=torch.float32, device="meta")
        with pytest.raises(AssertionError):
            nvfp4_w4a16_experts.is_valid(
                meta_ex,
                meta_ids,
                meta_sc,
                meta_up,
                meta_up_sf,
                meta_s2_64,
                meta_up,
                meta_up_sf,
                meta_s2_64,
                0,
                10.0,
            )
        huge_stride_up = torch.empty_strided(
            (4, 128, 64), (1 << 30, 64, 1), dtype=torch.uint8, device="meta"
        )
        small_ex = torch.empty((1, 128), dtype=torch.bfloat16, device="meta")
        small_up_sf = torch.empty((4, 128, 8), dtype=torch.uint8, device="meta")
        small_s2 = torch.empty((4,), dtype=torch.float32, device="meta")
        with pytest.raises(AssertionError):
            nvfp4_w4a16_experts.is_valid(
                small_ex,
                meta_ids,
                meta_sc,
                huge_stride_up,
                small_up_sf,
                small_s2,
                torch.empty((4, 128, 64), dtype=torch.uint8, device="meta"),
                small_up_sf,
                small_s2,
                0,
                10.0,
            )


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", mxfp8_w8a16_mm.CELLS, ids=lambda c: c.why)
def test_mxfp8_w8a16_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    x = _input(rows, k)
    w, sf = _mxfp8_linear((n, k), seed=401 + rows)
    certifying(mxfp8_w8a16_mm)
    with true_fp32_matmul():
        actual, expected = mxfp8_w8a16_mm(x, w, sf), mxfp8_w8a16_mm.reference(x, w, sf)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", mxfp8_w8a16_experts.CELLS, ids=lambda c: c.why)
def test_mxfp8_w8a16_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    tokens, num_local, ep_rank, topk = s["tokens"], s["num_local"], s["ep_rank"], s["topk"]
    inter, latent = s["inter"], s["latent"]
    batch_invariant = s.get("batch_invariant", False)
    x = _input(tokens, latent)
    if "expert_ids" in s:
        expert_ids = torch.tensor(s["expert_ids"], dtype=torch.int32, device="cuda")
        scores = torch.tensor(s["scores"], dtype=torch.float32, device="cuda")
    else:
        expert_ids, scores = _expert_routing(tokens, num_local, ep_rank, topk)
    up_w, up_sf = _mxfp8_linear((num_local, inter, latent), seed=501 + tokens)
    dn_w, dn_sf = _mxfp8_linear((num_local, latent, inter), seed=601 + tokens)
    certifying(mxfp8_w8a16_experts)
    args = (x, expert_ids, scores, up_w, up_sf, dn_w, dn_sf, ep_rank, 10.0)
    with true_fp32_matmul():
        actual = mxfp8_w8a16_experts(*args, batch_invariant=batch_invariant)
        expected = mxfp8_w8a16_experts.reference(*args, batch_invariant=batch_invariant)
        if num_local > 64:
            chunk1_only_ids = torch.where(expert_ids >= 64, expert_ids, num_local)
            chunk1_only = mxfp8_w8a16_experts.reference(
                x, chunk1_only_ids, scores, up_w, up_sf, dn_w, dn_sf, ep_rank, 10.0
            )
            assert float((actual - chunk1_only).abs().max()) > 1e-2
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    if batch_invariant:
        for tok in (0, tokens // 2, tokens - 1):
            solo = mxfp8_w8a16_experts(
                x[tok : tok + 1],
                expert_ids[tok : tok + 1],
                scores[tok : tok + 1],
                up_w,
                up_sf,
                dn_w,
                dn_sf,
                ep_rank,
                10.0,
                batch_invariant=True,
            )
            assert torch.equal(actual[tok : tok + 1], solo)
