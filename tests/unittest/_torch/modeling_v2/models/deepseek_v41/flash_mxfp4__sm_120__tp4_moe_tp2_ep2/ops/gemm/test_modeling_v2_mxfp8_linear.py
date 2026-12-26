# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM120 ModelCore's dense MXFP8 projections (`ops/gemm/mxfp8_linear`) against their reference on every cell.

Weights are random E4M3 bytes with 32x32 UE8M0 block scales expanded per row (as the loader does) and swizzled by
`mxfp8_weight_scales`; activations are rows whose RMS spans three decades, as real hidden states do, so every row gets
its own quantization scales.

Band: the reference quantizes the activation with the kernel's own rule (bit for bit, see the catalog's
`mxfp8_quantize` test), so op and reference differ in the FP32 accumulation order (far below a bf16 step) and in the
one rounding to bf16 it can tip: at most one bf16 step of an element, i.e. 2 units of 2^-8 of the row's largest value,
and well under half a unit in relative RMS.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_linear import (  # noqa: E501
    mxfp8_linear,
    mxfp8_weight_scales,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


def _weights(groups, n, k, gen):
    """E4M3 `[n, k]` (grouped: `[groups, n, k]`), per-row 1x32 UE8M0 scales expanded from 32x32 blocks, swizzled."""
    rows = max(groups, 1) * n
    w = (torch.randn(rows, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (rows // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )  # 2^-6 .. 2^-1
    scale = blocks.repeat_interleave(32, 0).contiguous()
    if groups:
        w, scale = w.view(groups, n, k), scale.view(groups, n, k // 32)
    return w, mxfp8_weight_scales(scale)


@pytest.mark.parametrize("cell", mxfp8_linear.CELLS, ids=[c.why[:56] for c in mxfp8_linear.CELLS])
def test_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_linear)
    s, gen = cell.spec, gen_for(cell)
    m, n, k, groups = s["m"], s["n"], s["k"], s.get("groups", 0)
    w, sw = _weights(groups, n, k, gen)
    rms = torch.logspace(-1.5, 1.5, m, device=DEV)[torch.randperm(m, generator=gen, device=DEV)]
    x = (torch.randn(m, max(groups, 1) * k, generator=gen, device=DEV) * rms[:, None]).bfloat16()
    got = mxfp8_linear(x, w, sw)
    ref = mxfp8_linear.reference(x, w, sw)
    assert got.shape == (m, max(groups, 1) * n) and got.dtype == torch.bfloat16
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)


def test_rejects_a_strided_weight():
    """A column slice of a weight is read by the GEMM as dense rows (a wrong product, no error)."""
    gen = torch.Generator(device=DEV).manual_seed(0)
    w, _ = _weights(0, 256, 1024, gen)
    sliced = w[:, :512]
    sw = mxfp8_weight_scales(torch.full((256, 16), 127, dtype=torch.uint8, device=DEV))
    x = torch.randn(4, 512, generator=gen, device=DEV).bfloat16()
    with validating(mxfp8_linear), pytest.raises(AssertionError, match="contiguous"):
        mxfp8_linear(x, sliced, sw)
