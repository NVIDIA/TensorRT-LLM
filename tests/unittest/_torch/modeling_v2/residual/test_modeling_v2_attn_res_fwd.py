# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attn_res_fwd catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.residual.attn_res_fwd import attn_res_fwd as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "attn_res_fwd requires CUDA"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
    pytest.skip("requires Blackwell", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    t, n, h, eps = s["tokens"], s["candidates"], s["hidden"], s["eps"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    layer = (torch.randn((t, 1, h), generator=g, device="cuda") * 0.5).bfloat16()
    block = (torch.randn((n - 1, t, 1, h), generator=g, device="cuda") * 0.5).bfloat16()
    res_w = (torch.randn((h,), generator=g, device="cuda") * 0.1).bfloat16()
    rms_w = (1.0 + 0.1 * torch.randn((h,), generator=g, device="cuda")).bfloat16()

    got = op(layer, block, res_w, rms_w, eps)
    ref = op.reference(layer, block, res_w, rms_w, eps)
    assert_within_ulp(got[0], ref[0], element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])
    for g_t, r_t in zip(got[1:], ref[1:]):
        torch.testing.assert_close(g_t, r_t, rtol=1e-2, atol=1e-3)


def test_guards_refuse_shape_and_eps() -> None:
    layer = torch.randn((4, 1, 7168), dtype=torch.bfloat16, device="cuda")
    block = torch.randn((3, 5, 1, 7168), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((7168,), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="block_residual must be"):
        with validating(op):
            op(layer, block, w, w, 1e-6)
    with pytest.raises(AssertionError, match="rms_eps"):
        with validating(op):
            op(layer, block[:, :4].contiguous(), w, w, 0.0)
