# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mhc_boundary catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.residual.mhc_boundary import mhc_boundary as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mhc_boundary requires a CUDA device"


def _make_args(n: int, d: int, post: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    res = torch.randn((n, 4, d), generator=g, device="cuda").bfloat16()
    fn = torch.randn((24, 4 * d), generator=g, device="cuda") * (2.0 / (4 * d) ** 0.5)
    bw = op.prepare_weight(fn)
    scale = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device="cuda")
    base = torch.randn((24,), generator=g, device="cuda") * 0.1
    pre_mix = torch.rand((n, 4), generator=g, device="cuda") + 0.05
    nw = (1.0 + 0.1 * torch.randn((d,), generator=g, device="cuda")).bfloat16()
    x_prev = post_p = comb_p = None
    if post:
        x_prev = torch.randn((n, d), generator=g, device="cuda").bfloat16()
        post_p = 2.0 * torch.rand((n, 4), generator=g, device="cuda")
        comb_p = torch.softmax(torch.randn((n, 4, 4), generator=g, device="cuda"), dim=-1)
    return (
        x_prev,
        res,
        post_p,
        comb_p,
        pre_mix,
        fn,
        bw,
        scale,
        base,
        nw,
        4,
        20,
        1e-6,
        1e-6,
        1e-6,
        2.0,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    args = _make_args(s["n"], s["d"], s["post"], zlib.crc32(cell.why.encode()) % 2**31)
    res_cur, pre, post, comb, h = op(*args)
    r_res, r_pre, r_post, r_comb, r_h = op.reference(*args)
    n = s["n"]
    assert_within_ulp(
        res_cur.view(n, -1),
        r_res.view(n, -1),
        element_ulp=2.0,
        rms_ulp=0.2,
        ulp=ULP[torch.bfloat16],
    )
    torch.testing.assert_close(pre, r_pre, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(post, r_post, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(comb, r_comb, rtol=1e-3, atol=5e-3)
    assert_within_ulp(h, r_h, element_ulp=3.0, rms_ulp=0.5, ulp=ULP[torch.bfloat16])


def test_guards_refuse_unaligned_d_and_too_many_post_rows() -> None:
    args = list(_make_args(4, 2560, True, 5))
    args[1] = torch.randn((4, 4, 256), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="multiple of 512"):
        with validating(op):
            op(*args)
    args_4096 = list(_make_args(4, 4096, True, 7))
    with pytest.raises(AssertionError, match="does not support hidden=4096"):
        with validating(op):
            op(*args_4096)
    args2 = list(_make_args(4, 2560, True, 6))
    args2[2] = None
    with pytest.raises(AssertionError, match="go together"):
        with validating(op):
            op(*args2)

    args_mx = list(_make_args(256, 5120, False, 8))
    with pytest.raises(AssertionError, match="mxfp8=True requires"):
        with validating(op):
            op(*args_mx, mxfp8=True)
