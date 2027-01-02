# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the SM90 W8A8 ops over their CELLS against their plain-Torch references."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.kernels.w8a8 import (
    EXPERT_BLOCK_M,
    grouped_block128_gemm,
    moe_up_aligned,
    moe_up_fused,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.w8a8 import (
    EXPERT_TABLE,
    GROUP_AMAX_FLOOR,
    _aligned_experts,
    _fused_experts,
    _quantize_groups_reference,
    _quantize_tokens_reference,
    fp8_block128_experts,
    fp8_rowwise_mm,
    rowwise_rows,
)
from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton_fp8_block_scale import _moe_align_small

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the W8A8 kernels target SM90",
)

# 175/128 against an amax of 49 lands on 12.5 by division, but on 12.500001 when multiplied by
# the rounded factor 448/49. The per-token and the 1 x 128 quantizations round it to 12 and 13.
_TIE = (49.0, 175.0 / 128.0)


def _with_tie(row: torch.Tensor) -> None:
    row.zero_()
    row[0], row[1] = _TIE


def _rowwise_weight(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    padded = rowwise_rows(n)
    weight = torch.zeros((padded, k), dtype=torch.float8_e4m3fn, device="cuda")
    weight[:n] = (torch.randn((n, k), generator=gen, device="cuda") * 64).to(torch.float8_e4m3fn)
    # Power-of-two row scales near 1 / (64 * sqrt(K)) keep the outputs near unit size.
    exponents = torch.randint(-3, 1, (n,), generator=gen, device="cuda").float()
    scales = torch.ones((1, padded), dtype=torch.float32, device="cuda")
    scales[0, :n] = torch.exp2(exponents) / (64 * k**0.5)
    return weight, scales


def _rel_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.float() - expected.float()).pow(2).mean().sqrt()
    return float(error / expected.float().pow(2).mean().sqrt().clamp_min(1e-9))


# The family's contract for an SM90 FP8 GEMM with full FP32 accumulation. The relative RMS
# against the FP32 reference stays within 1e-3 at long K, where Hopper's fast accumulation
# drifts (test_projection_ops.py::test_fp8_projection_sm90_cells).
_FP32_ACCUMULATION_REL_RMS = 1e-3


@pytest.mark.parametrize("cell", fp8_rowwise_mm.CELLS, ids=lambda c: c.why)
def test_fp8_rowwise_projection_cells(
    cell: Cell,
    certifying: Callable[..., None],  # noqa: F811
    record_property: Callable[[str, object], None],
) -> None:
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    gen = torch.Generator(device="cuda").manual_seed(11 + rows)
    x = torch.randn((rows, k), generator=gen, device="cuda").bfloat16()
    if cell.spec.get("edges"):
        # Row 0 sits below the per-token scale floor and quantizes to zero; row 1 holds a tie.
        x[0] = 2.0**-30
        _with_tie(x[1])
        q, scale = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(x)
        assert torch.equal(q.float() * scale, _quantize_tokens_reference(x))
        assert not q[0].float().any() and q[1, 1].float().item() == 12.0
    weight, scales = _rowwise_weight(n, k, seed=17 + rows)
    certifying(fp8_rowwise_mm)
    with true_fp32_matmul():
        actual = fp8_rowwise_mm(x, weight, scales, n)
        expected = fp8_rowwise_mm.reference(x, weight, scales, n)
        again = fp8_rowwise_mm(x, weight, scales, n)
    assert actual.shape == (rows, n) and actual.is_contiguous()
    # No kernel accumulates with atomics: the split partial sums add in split order, so the
    # same input gives the same bits.
    assert torch.equal(again, actual)
    if cell.spec.get("edges"):
        assert not actual[0].any() and not expected[0].any()
        # Two non-zero products leave only the BF16 output rounding.
        torch.testing.assert_close(actual[1], expected[1], rtol=2**-7, atol=1e-6)
    if cell.spec.get("drift"):
        # torch._scaled_mm without fast accumulation, on the same quantized operands, is the
        # control that shows the band is reachable at this K. The op's value is recorded as
        # small_m_rel_rms whichever kernel the cell runs.
        q, x_scales = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(x)
        exact = torch._scaled_mm(
            q,
            weight.t(),
            scale_a=x_scales,
            scale_b=scales,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )[:, :n]
        small_m, control = _rel_rms(actual, expected), _rel_rms(exact, expected)
        record_property("small_m_rel_rms", small_m)
        record_property("scaled_mm_rel_rms", control)
        assert control <= _FP32_ACCUMULATION_REL_RMS, control
        assert small_m <= _FP32_ACCUMULATION_REL_RMS, (small_m, control)
    # Both sides use the same per-token E4M3 activations; the rest is FP32 accumulation
    # order and one BF16 output rounding.
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


def _expert_bank(experts: int, n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = (torch.randn((experts, n, k), generator=gen, device="cuda") * 64).to(
        torch.float8_e4m3fn
    )
    exponents = torch.randint(-2, 1, (experts, n // 128, k // 128), generator=gen, device="cuda")
    return weight, torch.exp2(exponents.float()) / (64 * k**0.5)


def _quantize_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quantize_1x128`` with its SM90 scales viewed as [tokens, K // 128]."""
    tokens, latent = x.shape
    q, scales = torch.ops.trtllm.fp8_quantize_1x128(x, False)
    groups, padded = latent // 128, -(-tokens // 4) * 4
    return q, scales[: groups * padded].view(groups, padded).t()


# FC2 quantization rows (hidden value, routing weight) at clamp 8. The expected values are
# written out rather than taken from the module, so a floor or rounding changed on both sides fails.
# Row 0 has weight 0 and stores zeros with scale 1.
# Row 1 is 2^-20, where 8 tanh(x / 8) is x. Its square 2^-40 sits below the FP32 floor 1e-10,
# and 2^-40 * 448 / 1e-10 = 4.07 rounds to 4.
# Row 2 is 1.0390625 at weight 0.7. Its limit 1.03325880 rounds to BF16 1.03125, far from a tie,
# its square 1.06347656 to 1.0625 and the weighted 0.74374998 to 0.7421875. Skipping any of
# the three BF16 roundings moves the amax and the scale 1 / (448 / 0.7421875).
_FC2_ROWS = ((0.0, 0.0), (2.0**-20, 1.0), (1.0390625, 0.7))
_FC2_FLOOR_SCALE = float.fromhex("0x1.f6a246p-43")  # FP32 1 / (448 / FP32(1e-10))
_FC2_ROW2_SCALE = float.fromhex("0x1.b24926p-10")  # FP32 1 / (448 / 0.7421875)


def _assert_fc2_quantization(inter: int) -> None:
    """FC1's epilogue quantizes chosen hidden values to the written-out FC2 rows.

    Each pair has one non-zero E4M3 activation, 1 with the hidden value as its scale, against
    weight 1 in column 0.
    """
    pairs = len(_FC2_ROWS)
    x_q = torch.zeros((pairs, 128), device="cuda")
    x_q[:, 0] = 1.0
    x_scales = torch.tensor([[h] for h, _ in _FC2_ROWS], dtype=torch.float32, device="cuda")
    weights = torch.tensor([[w] for _, w in _FC2_ROWS], dtype=torch.float32, device="cuda")
    up_w = torch.zeros((1, inter, 128), device="cuda")
    up_w[0, 0, 0] = 1.0
    up_s = torch.ones((1, inter // 128, 1), device="cuda")
    sorted_ids = torch.full((EXPERT_BLOCK_M,), pairs, dtype=torch.int32, device="cuda")
    sorted_ids[:pairs] = torch.arange(pairs, dtype=torch.int32, device="cuda")
    block_experts = torch.zeros((1,), dtype=torch.int32, device="cuda")
    used_rows = torch.full((1,), EXPERT_BLOCK_M, dtype=torch.int32, device="cuda")
    q = torch.empty((pairs, inter), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty((pairs, inter // 128), dtype=torch.float32, device="cuda")
    moe_up_aligned(
        x_q.to(torch.float8_e4m3fn),
        x_scales,
        weights,
        up_w.to(torch.float8_e4m3fn),
        up_s,
        sorted_ids,
        block_experts,
        used_rows,
        1,
        1,
        8.0,
        q,
        scales,
    )
    expected_q = torch.zeros((len(_FC2_ROWS), inter), device="cuda")
    expected_q[1, 0], expected_q[2, 0] = 4.0, 448.0
    # Groups with nothing but zeros take the floor as well.
    expected_scales = torch.full((len(_FC2_ROWS), inter // 128), _FC2_FLOOR_SCALE, device="cuda")
    expected_scales[0] = 1.0
    expected_scales[2, 0] = _FC2_ROW2_SCALE
    assert torch.equal(q.float(), expected_q)
    assert torch.equal(scales, expected_scales)


def _assert_remote_blocks_write_nothing(
    x: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    up_w: torch.Tensor,
    up_s: torch.Tensor,
    ep_rank: int,
    topk: int,
) -> None:
    """FC1 and the grouped GEMM skip sentinel-bin blocks even when memory past the bank is readable.

    The bank sits in front of a guard slot of weights and the outputs start at a sentinel.
    Without the expert bound checks the blocks would read the guard slot and overwrite rows,
    which the top-k sum over local slots would hide. The fused FC1 leads no block with a
    remote pair.
    """
    num_local, inter, latent = up_w.shape
    pairs = x.shape[0] * topk
    bins = torch.full((pairs,), num_local, dtype=torch.int32, device="cuda")
    num_m_blocks = min(pairs, pairs // EXPERT_BLOCK_M + num_local + 1)
    sorted_ids, block_experts, used_rows = _moe_align_small(
        bins, EXPERT_BLOCK_M, num_local + 1, num_m_blocks
    )
    x_q, x_scales = _quantize_1x128(x)
    bank = torch.ones((num_local + 1, inter, latent), device="cuda").to(torch.float8_e4m3fn)
    bank[:num_local] = up_w
    bank_scales = torch.ones((num_local + 1, *up_s.shape[1:]), device="cuda")
    bank_scales[:num_local] = up_s
    sentinel = -7.0
    out = torch.full((pairs, inter), sentinel, dtype=torch.bfloat16, device="cuda")
    grouped_block128_gemm(
        x_q,
        x_scales,
        bank[:num_local],
        bank_scales[:num_local],
        out,
        sorted_ids,
        block_experts,
        used_rows,
        num_m_blocks,
        topk,
    )
    assert bool((out == sentinel).all())
    q = torch.full((pairs, inter), sentinel, device="cuda").to(torch.float8_e4m3fn)
    q_scales = torch.full((pairs, inter // 128), sentinel, device="cuda")
    moe_up_aligned(
        x_q,
        x_scales,
        scores,
        bank[:num_local],
        bank_scales[:num_local],
        sorted_ids,
        block_experts,
        used_rows,
        num_m_blocks,
        topk,
        8.0,
        q,
        q_scales,
    )
    assert bool((q.float() == sentinel).all()) and bool((q_scales == sentinel).all())
    fused = moe_up_fused(
        x,
        ids,
        scores,
        bank[:num_local],
        bank_scales[:num_local],
        ep_rank * num_local,
        8.0,
        GROUP_AMAX_FLOOR,
    )
    assert bool((fused[3] == num_local).all())


@pytest.mark.parametrize("cell", fp8_block128_experts.CELLS, ids=lambda c: c.why)
def test_fp8_block128_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    tokens, num_local, ep_rank, topk = s["tokens"], s["num_local"], s["ep_rank"], s["topk"]
    inter, latent = s["inter"], s["latent"]
    gen = torch.Generator(device="cuda").manual_seed(29 + tokens)
    x = torch.randn((tokens, latent), generator=gen, device="cuda").bfloat16()
    if s.get("edges"):
        # Token 0 has a tie in its first 1 x 128 group. The first group of token 1 sits below
        # the amax floor and quantizes to the smallest subnormal.
        _with_tie(x[0, :128])
        x[1, :128] = 2.0**-51
        q, scale = _quantize_1x128(x)
        dequant = q.float().view(tokens, latent // 128, 128) * scale[:tokens, :, None]
        assert torch.equal(
            dequant.view(tokens, latent), _quantize_groups_reference(x, GROUP_AMAX_FLOOR)
        )
        assert q[0, 1].float().item() == 13.0 and q[1, 0].float().item() == 2.0**-9
        _assert_fc2_quantization(inter)
    total = s.get("experts", num_local * (ep_rank + 2))
    # The window starts at this rank's slots, so the edge tokens 0 and 1 reach local experts.
    first = ep_rank * num_local if not s.get("all_remote") else (ep_rank + 1) * num_local
    # Distinct experts per token, spread over local and remote windows.
    ids = torch.stack([(first + torch.arange(topk) * 3 + t) % total for t in range(tokens)]).to(
        device="cuda", dtype=torch.int32
    )
    if s.get("all_remote"):
        ids = torch.where(ids // num_local == ep_rank, ids + num_local, ids)
    if s.get("edges"):
        assert bool((ids[:2] // num_local == ep_rank).any(dim=1).all())
    scores = torch.rand((tokens, topk), generator=gen, device="cuda")
    up_w, up_s = _expert_bank(num_local, inter, latent, seed=31 + tokens)
    down_w, down_s = _expert_bank(num_local, latent, inter, seed=37 + tokens)
    args = (x, ids, scores, up_w, up_s, down_w, down_s, ep_rank, 8.0)
    certifying(fp8_block128_experts)
    with true_fp32_matmul():
        actual = fp8_block128_experts(*args)
        expected = fp8_block128_experts.reference(*args)
        again = fp8_block128_experts(*args)
    assert actual.shape == (tokens, latent) and actual.dtype == torch.float32
    # No kernel accumulates with atomics: the same input gives the same bits.
    assert torch.equal(again, actual)
    fused = tokens * topk <= EXPERT_TABLE.fused_max_pairs
    if fused or s.get("force_fused"):
        # MV2-EXCEPTION(unit-test): the fused path's in-kernel alignment and 1 x 128
        # quantization must give the blocks of moe_align_block_size and the bits of
        # fp8_quantize_1x128, so the other path must return the same output. A cell past the
        # op's fused bound runs the fused path itself, for the later steps of its alignment.
        other = torch.full_like(actual, float("nan"))
        if fused:
            _aligned_experts(*args, other)
        else:
            _fused_experts(*args, other)
        assert torch.equal(actual, other)
    if s.get("all_remote"):
        assert not bool(((ids - ep_rank * num_local) // num_local == 0).any())
        assert not bool(actual.any())
        _assert_remote_blocks_write_nothing(x, ids, scores, up_w, up_s, ep_rank, topk)
    # The roundings of each stage match the reference; FP32 accumulation order and rare
    # quantization ties remain.
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    # Every token's row is computed. A skipped or misplaced row stands out against the row's
    # norm, where the elementwise tolerance would pass a row of small values.
    row_error = (actual - expected).norm(dim=1)
    assert bool((row_error <= 0.1 * expected.norm(dim=1) + 1e-6).all())
