# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mhc_big_fuse catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.residual.mhc_big_fuse import mhc_big_fuse as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mhc_big_fuse requires a CUDA device"


def _make_args(rows: int, hidden: int, norm: bool, block_size: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    res = torch.randn((rows, 4, hidden), generator=g, device="cuda").bfloat16()
    fn = torch.randn((24, 4 * hidden), generator=g, device="cuda") * (2.0 / (4 * hidden) ** 0.5)
    mixes = res.float().view(rows, -1) @ fn.t()
    sqrsum = res.float().view(rows, -1).square().sum(-1)
    scale = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device="cuda")
    base = torch.randn((24,), generator=g, device="cuda") * 0.1
    nw = (
        (1.0 + 0.1 * torch.randn((hidden,), generator=g, device="cuda")).bfloat16()
        if norm
        else None
    )
    return (mixes, sqrsum, res, scale, base, nw, 20, 1e-5, 1e-6, 1e-6, 2.0, 1e-5, block_size)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    args = _make_args(
        s["rows"], s["hidden"], s["norm"], s["block_size"], zlib.crc32(cell.why.encode()) % 2**31
    )
    post, comb, li = op(*args)
    r_post, r_comb, r_li = op.reference(*args)
    torch.testing.assert_close(post, r_post, rtol=0.0, atol=1e-4)
    torch.testing.assert_close(comb, r_comb, rtol=0.0, atol=1e-4)
    assert_within_ulp(
        li, r_li, element_ulp=4.0 if s["norm"] else 3.0, rms_ulp=0.5, ulp=ULP[torch.bfloat16]
    )


def test_guards_refuse_bad_block_size_and_unaligned_hidden() -> None:
    args = list(_make_args(4, 64, False, 128, 7))
    args[-1] = 64
    with pytest.raises(AssertionError, match="block_size"):
        with validating(op):
            op(*args)
    bad_res = torch.randn((4, 4, 60), dtype=torch.bfloat16, device="cuda")
    args2 = list(_make_args(4, 64, False, 128, 9))
    args2[2] = bad_res
    with pytest.raises(AssertionError, match="hidden % 8 == 0"):
        with validating(op):
            op(*args2)
