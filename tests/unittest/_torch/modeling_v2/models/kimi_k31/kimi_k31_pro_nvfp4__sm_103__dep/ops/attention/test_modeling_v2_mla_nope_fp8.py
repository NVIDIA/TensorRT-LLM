# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every live and padded no-PE byte must match the unit-scale FP8 conversion."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.attention import (
    mla_nope_fp8,
)

__extra_import_path__ = ["../../.."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103)
op = mla_nope_fp8.dep24_mla_nope_fp8


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_dep24_mla_nope_fp8(cell):
    m = cell.spec["rows"]
    source = torch.randn(m, 128, 576, device="cuda", dtype=torch.bfloat16)
    # Place all 65,536 BF16 bit patterns (including +/-inf, +/-NaN, subnormals, +/-448) in live
    # no-PE columns (2 * 64 * 512 == 65,536).
    source.view(torch.int16)[:2, :64, :512].copy_(
        torch.arange(-32768, 32768, device="cuda", dtype=torch.int32)
        .to(torch.int16)
        .view(2, 64, 512)
    )
    q_pe = torch.randn(m, 96, 192, device="cuda", dtype=torch.bfloat16)[..., 128:]
    output = torch.full(source.shape, 91, dtype=torch.uint8, device="cuda")
    expected = output.clone()
    op.is_valid(source, q_pe, output, use_pdl=True)
    p, unit = op(source, q_pe, output, use_pdl=True)
    ref, ref_unit = op.reference(source, q_pe, expected, use_pdl=True)
    assert torch.equal(output, expected)
    assert torch.equal(p.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(unit, ref_unit)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        p, unit = op(source, q_pe, output, use_pdl=True)
    for _ in range(2):
        source.normal_()
        q_pe.normal_()
        output.fill_(17)
        expected.copy_(output)
        ref, ref_unit = op.reference(source, q_pe, expected, use_pdl=True)
        g.replay()
        assert torch.equal(output, expected)
        assert torch.equal(p.view(torch.int16), ref.view(torch.int16))
        assert torch.equal(unit, ref_unit)


def test_dep24_mla_nope_fp8_rejects_zero_rows():
    source = torch.empty((0, 128, 576), device="cuda", dtype=torch.bfloat16)
    q_pe = torch.empty((0, 96, 64), device="cuda", dtype=torch.bfloat16)
    output = torch.empty((0, 128, 576), device="cuda", dtype=torch.uint8)
    with pytest.raises(AssertionError):
        op.is_valid(source, q_pe, output, use_pdl=True)
    with pytest.raises(ValueError):
        op(source, q_pe, output, use_pdl=True)
