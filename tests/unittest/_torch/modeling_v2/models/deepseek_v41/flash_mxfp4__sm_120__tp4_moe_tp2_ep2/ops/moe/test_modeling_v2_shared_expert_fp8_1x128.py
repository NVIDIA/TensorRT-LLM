# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the shared_expert_fp8_1x128 entry: this rank's shared-expert piece on the SM120 FP8 block-scale GEMMs
against the fp32 product over the dequantized weights and unquantized activations.

Weights are random E4M3 codes with random power-of-two per-row 1x128 scales (exact operands on both sides), laid out
as the target holds them: the 576-row piece zero-padded to 640 (each half of `w13`, and the columns of `w2`). The gate
is a relative RMS error of 6%: both activations are quantized to E4M3 per 1x128 block with a rounded-up power-of-two
scale (3 mantissa bits), which the reference keeps exact -- the family's SM100 shared-expert entries take the same two
quantizations and measured 4.2-4.4% under the same gate; not yet measured on SM120.

The rank-aligned loader and decode checks live in test_modeling_v2_shared_scale.py.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.shared_expert_fp8_1x128 import (  # noqa: E501
    packed_row_scales,
    row_scales,
    shared_expert_fp8_1x128,
)

sm120_only = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's entry (SM120 FP8 block-scale GEMM)",
)
E4M3 = torch.float8_e4m3fn


def _rel(y, ref):
    return (
        (y.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()
    ).item()


def _proj(rows, k, gen, live_rows=None, live_cols=None):
    """E4M3 `[rows, k]` (codes of standard deviation 32) with per-row 1x128 scales `2**[-12, -8)`, so the FC1 outputs
    of the cells' inputs sit near a standard deviation of 4 and the SwiGLU limit of 10 clamps a few percent of them;
    rows / columns past `live_*` are zero."""
    w = (torch.randn(rows, k, generator=gen, device=DEV) * 32).clamp(-448, 448)
    if live_rows is not None:
        w[live_rows:] = 0
    if live_cols is not None:
        w[:, live_cols:] = 0
    exps = torch.randint(-12, -8, (rows, k // 128), generator=gen, device=DEV).float()
    return w.to(E4M3), packed_row_scales(torch.exp2(exps))


@pytest.mark.parametrize(
    "cell", shared_expert_fp8_1x128.CELLS, ids=[c.why[:44] for c in shared_expert_fp8_1x128.CELLS]
)
@sm120_only
def test_shared_expert_fp8_1x128_cells(cell, certifying):  # noqa: F811
    certifying(shared_expert_fp8_1x128)
    s = cell.spec
    gen = gen_for(cell)
    h, part, pp, n, lim = s["hidden"], s["part"], s["part_p"], s["n"], s["limit"]
    gate, gsf = _proj(pp, h, gen, live_rows=part)
    up, usf = _proj(pp, h, gen, live_rows=part)
    w13 = torch.cat([gate, up])
    sf13 = packed_row_scales(torch.cat([row_scales(gsf, h), row_scales(usf, h)]))
    w2, sf2 = _proj(h, pp, gen, live_cols=part)
    x = (torch.randn(n, h, generator=gen, device=DEV) * 2).bfloat16()
    y = shared_expert_fp8_1x128(x, w13, sf13, w2, sf2, lim)
    ref = shared_expert_fp8_1x128.reference(x, w13, sf13, w2, sf2, lim)
    assert y.shape == ref.shape == (n, h) and y.dtype == torch.bfloat16
    assert _rel(y, ref) < 0.06, _rel(y, ref)
