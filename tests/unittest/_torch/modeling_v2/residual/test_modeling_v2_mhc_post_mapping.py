# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mhc_post_mapping catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.residual.mhc_post_mapping import mhc_post_mapping as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mhc_post_mapping requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, d = s["m"], s["d"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn((m, d), generator=g, device="cuda").bfloat16()
    res = torch.randn((m, 4, d), generator=g, device="cuda").bfloat16()
    post = 2.0 * torch.rand((m, 4), generator=g, device="cuda")
    comb = torch.softmax(torch.randn((m, 4, 4), generator=g, device="cuda"), dim=-1)
    got = op(x, res, post, comb)
    ref = op.reference(x, res, post, comb)
    assert got.shape == res.shape and got.dtype == torch.bfloat16
    if m > 0:
        assert_within_ulp(
            got.view(m, -1), ref.view(m, -1), element_ulp=2.0, rms_ulp=0.5, ulp=ULP[torch.bfloat16]
        )


def test_guards_refuse_wrong_streams_and_unaligned_d() -> None:
    x = torch.randn((4, 60), dtype=torch.bfloat16, device="cuda")
    res = torch.randn((4, 4, 60), dtype=torch.bfloat16, device="cuda")
    post = torch.ones((4, 4), dtype=torch.float32, device="cuda")
    comb = torch.ones((4, 4, 4), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="divisible by 8"):
        with validating(op):
            op(x, res, post, comb)
    with pytest.raises(AssertionError, match="residual must be"):
        with validating(op):
            op(
                torch.randn((4, 64), dtype=torch.bfloat16, device="cuda"),
                torch.randn((4, 2, 64), dtype=torch.bfloat16, device="cuda"),
                post,
                comb,
            )
