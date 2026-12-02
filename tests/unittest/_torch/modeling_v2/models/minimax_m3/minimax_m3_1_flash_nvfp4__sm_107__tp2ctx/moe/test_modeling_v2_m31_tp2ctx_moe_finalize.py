# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe/m31_tp2ctx_moe_finalize entry of the MiniMax-M3.1-Flash sm_107 tp2ctx target: the routed
finalize + shared add (TP2CTX_GEN_FINALIZE) into a new tensor (the family's native op) and into the SP slot (the NVRTC
build of the same source), against the runner-order reference within BF16 rounding. The operands are the runner's
layout: FC2 rows padded past rows * top_k, a few dropped (-1) slots, BF16 expert weights."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2ctx.ops.moe.m31_tp2ctx_moe_finalize import (  # noqa: E501
        m31_tp2ctx_moe_finalize as op,
    )
except NoTarget as exc:  # an installation without the family library
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

CFG = 4  # the modeling's work split (_GEN_FINALIZE_CFG)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    rows, top_k, hidden = cell.spec["rows"], cell.spec["top_k"], cell.spec["hidden"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    padded = rows * top_k + 256
    fc2 = torch.randn(padded, hidden, generator=g, device="cuda").bfloat16()
    idx = torch.randperm(padded, generator=g, device="cuda")[: rows * top_k].view(rows, top_k)
    idx = idx.to(torch.int32).contiguous()
    drop = torch.rand(rows, top_k, generator=g, device="cuda") < 0.02
    idx[drop] = -1
    weights = torch.rand(rows, top_k, generator=g, device="cuda").bfloat16()
    shared = torch.randn(rows, hidden, generator=g, device="cuda").bfloat16()
    out = (
        torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        if cell.spec["into_slot"]
        else None
    )
    certifying(op)
    got = op(fc2, weights, idx, shared, out, CFG)
    ref = op.reference(fc2, weights, idx, shared, out, CFG)
    if out is not None:
        assert got.data_ptr() == out.data_ptr(), "the slot kernel wrote into the slot"
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape
    # Tolerance: element_ulp=4, rms_ulp=0.5 (units of 2^-8 of each row's largest magnitude): the BF16 x BF16 products
    # are exact in fp32; the k weighted rows are summed in fp32 and rounded to BF16, then the shared row is added with a
    # second BF16 rounding. A kernel whose fp32 order differs from the reference's moves each sum by at most k * 2^-24
    # of the row scale, which can move each of the two roundings by one ulp of the element (up to 2^-7 relative, two
    # units each). A dropped or misrouted row is a whole term (tens of units).
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=0.5)
