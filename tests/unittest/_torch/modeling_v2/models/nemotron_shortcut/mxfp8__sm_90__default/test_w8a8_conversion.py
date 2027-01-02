# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the SM90 W8A8 formats.

They cover the weight conversions from MXFP8, the activation quantization of the op references
and the input guard of the routed experts.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import w8a8
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.kernels import (
    w8a8 as w8a8_kernels,
)

pytestmark = pytest.mark.cpu_only

_E4M3_MIN_NORMAL = 2.0**-6
# Half the spacing of the E4M3 subnormal grid (2^-9).
_E4M3_SUBNORMAL_HALF_STEP = 2.0**-10


def _mxfp8(shape: tuple[int, ...], seed: int, exponents: tuple[int, int] = (122, 131)):
    gen = torch.Generator().manual_seed(seed)
    weight = (torch.randn(shape, generator=gen) * 96).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(
        exponents[0], exponents[1], (*shape[:-1], shape[-1] // 32), generator=gen
    ).to(torch.uint8)
    return weight, scales


def _dequantize_mxfp8(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    factor = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    return weight.float() * factor


def _assert_power_of_two_shift(
    converted: torch.Tensor, original: torch.Tensor, scale: torch.Tensor
) -> None:
    """Elements stay exact unless the shift takes them below the E4M3 normal range."""
    shifted = original / scale
    normal = shifted.abs() >= _E4M3_MIN_NORMAL
    assert bool(normal.any() and (~normal).any()), "the cell must exercise both cases"
    torch.testing.assert_close(converted[normal], original[normal], rtol=0, atol=0)
    error = (converted - original).abs() / scale
    assert bool((error[~normal] <= _E4M3_SUBNORMAL_HALF_STEP).all())


def test_rowwise_conversion_shifts_blocks_by_powers_of_two() -> None:
    weight, scales = _mxfp8((21, 256), seed=3)
    # Row 0 has one exponent: its bytes and scale carry over unchanged.
    scales[0] = 125
    q, row_scales = w8a8.fp8_rowwise_from_mxfp8(weight, scales, w8a8.rowwise_rows(21))

    assert q.shape == (32, 256) and row_scales.shape == (1, 32)
    assert torch.equal(q[0].view(torch.uint8), weight[0].view(torch.uint8))
    assert row_scales[0, 0].item() == 2.0**-2
    expected_scales = torch.exp2(scales.float().amax(1) - 127)
    assert torch.equal(row_scales[0, :21], expected_scales)
    # Padding rows are zero with scale 1, so the GEMM writes zeros there.
    assert not q[21:].float().any() and torch.equal(row_scales[0, 21:], torch.ones(11))

    original = _dequantize_mxfp8(weight, scales)
    converted = q[:21].float() * row_scales[0, :21, None]
    _assert_power_of_two_shift(converted, original, row_scales[0, :21, None])


def test_block128_conversion_shifts_blocks_by_powers_of_two() -> None:
    weight, scales = _mxfp8((2, 256, 384), seed=5)
    q, block_scales = w8a8.fp8_block128_from_mxfp8(weight, scales)

    assert q.shape == weight.shape and block_scales.shape == (2, 2, 3)
    tiles = scales.float().reshape(2, 2, 128, 3, 4)
    assert torch.equal(block_scales, torch.exp2(tiles.amax(dim=(2, 4)) - 127))
    expanded = block_scales.repeat_interleave(128, 1).repeat_interleave(128, 2)
    _assert_power_of_two_shift(q.float() * expanded, _dequantize_mxfp8(weight, scales), expanded)


def test_ue8m0_nan_exponent_stays_nan() -> None:
    weight, scales = _mxfp8((16, 128), seed=7)
    scales[2, 1] = 255
    _, row_scales = w8a8.fp8_rowwise_from_mxfp8(weight, scales, 16)
    assert math.isnan(row_scales[0, 2].item()) and not row_scales[0, 3].isnan()


def test_reference_activation_quantization_follows_the_kernels() -> None:
    """The references reproduce the scale floors and the rounding of both quantizers.

    A per-token row divides by max(amax / 448, 1 / (448 * 512)). A 1 x 128 group multiplies by
    448 / max(amax, BF16(1e-10)). So 175/128 against an amax of 49 rounds to 12 in the first
    and to 13 in the second. The GPU op test checks the kernels against the same values.
    """
    tie = torch.zeros((1, 128), dtype=torch.bfloat16)
    tie[0, :2] = torch.tensor([49.0, 175.0 / 128.0])
    token = w8a8._quantize_tokens_reference(tie)
    group = w8a8._quantize_groups_reference(tie, w8a8.GROUP_AMAX_FLOOR)
    assert token[0, 1].item() == 12 * 49 / 448
    assert torch.equal(group[0, 1], torch.ones(()) / (torch.full((), 448.0) / 49) * 13)
    # Below the per-token floor the whole row quantizes to zero.
    assert not w8a8._quantize_tokens_reference(torch.full((1, 128), 2.0**-30)).any()
    # Below the group amax floor the values land on the smallest E4M3 subnormal.
    tiny = w8a8._quantize_groups_reference(torch.full((1, 128), 2.0**-51), w8a8.GROUP_AMAX_FLOOR)
    factor = torch.full((), 448.0) / w8a8.GROUP_AMAX_FLOOR
    assert torch.equal(tiny, torch.full((1, 128), 2.0**-9) * (torch.ones(()) / factor))


@pytest.mark.parametrize("default", ["float16", "bfloat16", "meta"])
def test_reference_floors_ignore_torch_defaults_at_import(default: str) -> None:
    """The floors keep their FP32 and BF16 values whatever torch's defaults are at import.

    A target that runs W8A16 imports w8a8.py and its kernels as well. Computed in the default
    dtype, the per-token floor would be 0 under FP16 (448 * 512 overflows) and rounded under
    BF16. On the meta device the modules would not import. Fresh copies of both modules run
    under those defaults, and so do the references.
    """
    copies = []
    for source in (w8a8_kernels, w8a8):
        spec = importlib.util.spec_from_file_location(
            f"{source.__package__}._import_check_{source.__name__.rsplit('.', 1)[-1]}",
            source.__file__,
        )
        copies.append((spec, importlib.util.module_from_spec(spec)))
    (_, kernels_copy), (_, module) = copies
    rows = torch.zeros((2, 128), dtype=torch.bfloat16)
    rows[0, :2] = torch.tensor([49.0, 175.0 / 128.0])
    rows[1] = 2.0**-30

    def load_and_quantize() -> tuple[torch.Tensor, torch.Tensor]:
        try:
            for spec, copy in copies:
                # A dataclass under postponed annotations looks its module up in sys.modules.
                sys.modules[spec.name] = copy
                spec.loader.exec_module(copy)
            tokens = module._quantize_tokens_reference(rows)
            return tokens, module._quantize_groups_reference(rows, module.GROUP_AMAX_FLOOR)
        finally:
            for spec, _ in copies:
                sys.modules.pop(spec.name, None)

    previous = torch.get_default_dtype()
    try:
        if default == "meta":
            with torch.device("meta"):
                tokens, groups = load_and_quantize()
        else:
            torch.set_default_dtype(getattr(torch, default))
            tokens, groups = load_and_quantize()
    finally:
        torch.set_default_dtype(previous)
    # FP32 1 / 229376 and BF16(FP32(1e-10)), written out.
    assert kernels_copy.TOKEN_SCALE_FLOOR == w8a8_kernels.TOKEN_SCALE_FLOOR
    assert (
        w8a8.TOKEN_SCALE_FLOOR == w8a8_kernels.TOKEN_SCALE_FLOOR == float.fromhex("0x1.24924ap-18")
    )
    assert module.GROUP_AMAX_FLOOR == w8a8.GROUP_AMAX_FLOOR == float.fromhex("0x1.b8p-34")
    assert torch.equal(tokens, w8a8._quantize_tokens_reference(rows))
    assert torch.equal(groups, w8a8._quantize_groups_reference(rows, w8a8.GROUP_AMAX_FLOOR))


def _expert_args(x: torch.Tensor) -> tuple[Any, ...]:
    tokens, latent = x.shape
    experts, inter, topk = 2, 128, 2
    bank = torch.zeros((experts, inter, latent), dtype=torch.float8_e4m3fn)
    scales = torch.ones((experts, 1, latent // 128))
    ids = torch.zeros((tokens, topk), dtype=torch.int32)
    return (
        x,
        ids,
        torch.ones((tokens, topk)),
        bank,
        scales,
        bank.transpose(1, 2).contiguous(),
        scales.transpose(1, 2).contiguous(),
        0,
        8.0,
    )


def test_experts_reject_a_misaligned_quantization_input() -> None:
    """A contiguous input that starts on an odd BF16 element fails the guard before any launch.

    ``fp8_quantize_1x128`` reads such an input in BF16 pairs and would read it misaligned.
    Inputs starting on an even element, or a non-contiguous view that the op copies first,
    are accepted.
    """
    tokens, latent = 2, 128
    storage = torch.zeros(tokens * latent + 2, dtype=torch.bfloat16)
    odd = storage[1 : 1 + tokens * latent].view(tokens, latent)
    even = storage[2:].view(tokens, latent)
    assert odd.is_contiguous() and odd.data_ptr() % 4 == 2 and even.data_ptr() % 4 == 0
    with pytest.raises(AssertionError, match="4-byte aligned"):
        w8a8.fp8_block128_experts.is_valid(*_expert_args(odd))
    w8a8.fp8_block128_experts.is_valid(*_expert_args(even))
    strided = torch.zeros((tokens, latent + 1), dtype=torch.bfloat16)[:, 1:]
    assert not strided.is_contiguous() and strided.data_ptr() % 4 == 2
    w8a8.fp8_block128_experts.is_valid(*_expert_args(strided))


@pytest.mark.parametrize("strided", ["expert_ids", "scores"])
def test_experts_reject_strided_ids_and_scores(strided: str) -> None:
    """IDs or routing weights of stride 2 fail the guard before any launch.

    The kernels flatten both and read them with unit stride. ``wide[:, ::2]`` flattens to a view
    of stride 2, so the kernels would read the slots of other pairs.
    """
    args = list(_expert_args(torch.zeros((2, 128), dtype=torch.bfloat16)))
    index = 1 if strided == "expert_ids" else 2
    wide = torch.zeros((2, 4), dtype=args[index].dtype)
    args[index] = wide[:, ::2]
    assert args[index].reshape(-1).stride() == (2,)
    with pytest.raises(AssertionError, match="with unit stride"):
        w8a8.fp8_block128_experts.is_valid(*args)
