# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the nvfp4_gemm catalog entry."""

import zlib
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import Nvfp4Gemm
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm as op
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import (  # noqa: E501
    fp4_quantize,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights

__extra_import_path__ = [".."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402 — needs the path declared above
    ULP,
    assert_within_ulp,
    validating,
)

assert torch.cuda.is_available(), "nvfp4_gemm requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Two fp4 operands accumulated over K, so the band is the operands'.

    The values are exact on both sides -- e2m1 codes and e4m3 scales decode
    to the same numbers -- and the only difference is the order K is summed
    in. Over a K of 7168 a few outputs cancel toward zero, where torch's
    per-element rtol is meaningless. Scored in bf16 ulp because that is what
    the output is asked to hold; 8 ulp element-wise and 4 of relative RMS,
    the same band a two-GEMM chain gets, because the fp4 operands make each
    product coarser than a bf16 one.
    """
    assert_within_ulp(out, ref, element_ulp=8.0, rms_ulp=4.0, ulp=ULP[torch.bfloat16])


def _operand(rows, k, seed):
    """Quantize a random operand the way a target does, via the fp4_quantize entry.

    Building operands with the sibling entry rather than by hand is deliberate:
    it is how a target produces them, so a disagreement between the two entries
    about the scale layout shows up here instead of in a model.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, k, generator=g, device="cuda").to(torch.bfloat16)
    gs = (448.0 * 6.0 / x.abs().max().float()).reshape(1)
    packed, sf = fp4_quantize(x, gs, 16, False, True)
    return packed, sf, gs


# The shapes each shipped target calls this entry with, by target directory
# under `models/`. The entry's own `CELLS` are the op's whoever calls it.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "deepseek_v3/r1_0528_nvfp4__sm_10x__default": (
        Cell(
            why="deepseek default at attention TP8, shared expert gate+up: 2 x 2048/8 rows",
            spec=dict(m=16, k=7168, n=512, bias=False),
        ),
        Cell(
            why="deepseek default at attention TP8, shared expert down: K = 2048/8",
            spec=dict(m=16, k=256, n=7168, bias=False),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % 2**31
    act, act_sf, act_gs = _operand(spec["m"], spec["k"], seed)
    weight, weight_sf, weight_gs = _operand(spec["n"], spec["k"], seed + 1)
    # alpha folds both global scales back out of the product.
    alpha = (1.0 / (act_gs * weight_gs)).float().reshape(1)

    with validating(op):
        out = op(
            act,
            weight,
            act_sf,
            weight_sf,
            alpha,
            torch.bfloat16,
            allowed_backends=spec.get("backend", "cutlass,cublaslt,cuda_core"),
        )
    assert out.shape == (spec["m"], spec["n"])
    _compare(out, op.reference(act, weight, act_sf, weight_sf, alpha, torch.bfloat16))


def _ok():
    act, act_sf, act_gs = _operand(128, 512, 5)
    weight, weight_sf, weight_gs = _operand(256, 512, 6)
    alpha = (1.0 / (act_gs * weight_gs)).float().reshape(1)
    return act, weight, act_sf, weight_sf, alpha


def test_guard_refuses_a_strided_operand() -> None:
    """cublaslt ignores strides; cutlass raises. Which one answers is the op's choice."""
    act, weight, act_sf, weight_sf, alpha = _ok()
    strided = torch.zeros(128, 512, dtype=act.dtype, device="cuda")[:, ::2]
    with pytest.raises(AssertionError, match="must be contiguous"):
        with validating(op):
            op(strided, weight, act_sf, weight_sf, alpha, torch.bfloat16)


def test_guard_refuses_a_multi_element_alpha() -> None:
    """Silently ignored past the first element; this build has no per-token alpha."""
    act, weight, act_sf, weight_sf, _ = _ok()
    with pytest.raises(AssertionError, match="exactly one element"):
        with validating(op):
            op(act, weight, act_sf, weight_sf, torch.ones(128, device="cuda"), torch.bfloat16)


def test_guard_refuses_a_short_scale_buffer() -> None:
    """Read past its end: the kernel indexes the padded rectangle, not the real one."""
    act, weight, act_sf, weight_sf, alpha = _ok()
    with pytest.raises(AssertionError, match="act_sf must hold at least"):
        with validating(op):
            op(act, weight, act_sf[:-4], weight_sf, alpha, torch.bfloat16)


def test_weight_bundle_and_layout_mismatch_guard() -> None:
    act, weight, act_sf, weight_sf, alpha = _ok()
    layout = Nvfp4Gemm.weight_layout()
    bundle = GemmWeights(
        weight=weight,
        weight_scale=weight_sf,
        alpha=alpha,
        hidden_size=512,
        out_features=256,
        layout=layout,
    )
    with validating(op):
        out = op(act, None, act_sf, None, None, torch.bfloat16, weights=bundle)
    _compare(out, op.reference(act, None, act_sf, None, None, torch.bfloat16, weights=bundle))
    bad_bundle = replace(bundle, layout=replace(layout, weight_order="up_gate"))
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(act, None, act_sf, None, None, torch.bfloat16, weights=bad_bundle)
    # Explicit bias paired with bundle(bias=None, layout=None) must pass validation.
    no_bias_bundle = GemmWeights(
        weight=weight, weight_scale=weight_sf, alpha=alpha, hidden_size=512, out_features=256
    )
    explicit_bias = torch.randn(256, dtype=torch.bfloat16, device="cuda")
    op.is_valid(
        act, None, act_sf, None, None, torch.bfloat16, bias=explicit_bias, weights=no_bias_bundle
    )
