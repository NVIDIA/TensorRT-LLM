# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`csa2_index_query_pack` against its reference on every cell (at most 1% of bytes one E2M1 step off); the unfolded
`sm107_ll` cells also give the plain call's bytes."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_index_query_pack import (  # noqa: E501
    csa2_index_query_pack,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="sm_103 (GB300) or sm_107 (VR200)",
)


@pytest.mark.parametrize(
    "cell", csa2_index_query_pack.CELLS, ids=[c.why[:48] for c in csa2_index_query_pack.CELLS]
)
def test_cells(cell, certifying):  # noqa: F811
    s, gen = cell.spec, gen_for(cell)
    if s["ll"] and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the SM107 LL kernel")
    certifying(csa2_index_query_pack)
    m, heads, k = s["m"], s["heads"], s["k"]
    n = heads * 128
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, ((n + 31) // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    scale = mxfp8_row_scales(blocks, (n, k))
    x = torch.randn(m, k, generator=gen, device=DEV).bfloat16()
    table = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV)).view(
        -1, 2, 32
    )
    pos = torch.randint(0, 4000, (m,), generator=gen, device=DEV, dtype=torch.int32)
    args = (x, w, scale, mxfp8_swizzled_scales(scale), pos, table)
    kw = dict(sm107_ll=s["ll"], rope_ready=s.get("rope_ready", False))
    if s.get("rms"):
        spread = torch.logspace(-2, 2, m, device=DEV).unsqueeze(1)  # rows of RMS 0.01 .. 100
        x.mul_(spread.bfloat16())
        gamma = (torch.rand(k, generator=gen, device=DEV) * 2 + 0.05).bfloat16()
        kw["rms_norm"] = (gamma, 1e-6)
    with validating(csa2_index_query_pack):
        data, scales = csa2_index_query_pack(*args, **kw)
    ref_args, ref_kw = args, kw
    if s.get("rms"):
        # the fold's own rounding (the op's note): x * gamma rounded to BF16, then the row's 1/rms in FP32
        a = x.float()
        inv_rms = torch.rsqrt(a.square().mean(-1, keepdim=True) + kw["rms_norm"][1])
        ref_args = ((a * gamma.float()).bfloat16().float() * inv_rms, *args[1:])
        ref_kw = dict(sm107_ll=s["ll"])
    ref_data, ref_scales = csa2_index_query_pack.reference(*ref_args, **ref_kw)
    assert data.shape == ref_data.shape == (m, heads, 64)
    assert scales.shape == ref_scales.shape == (m, heads, 4)
    assert (data.view(torch.uint8) != ref_data.view(torch.uint8)).float().mean() < 0.01
    assert (scales != ref_scales).float().mean() < 0.01
    if not s["ll"] or s.get("rms"):
        return
    # `sm107_ll` gives the plain call's bytes, also on zero, tiny, huge, NaN and infinite rows
    g = torch.Generator(device=DEV).manual_seed(1)
    x.copy_(torch.randn(m, k, generator=g, device=DEV))
    for row, v in zip(range(1, m), (0.0, 1e-30, 1e30, float("nan"), float("inf"))):
        x[row] *= v
    plain = csa2_index_query_pack(*args)
    for got, want in zip(csa2_index_query_pack(*args, **kw), plain):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
