# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mxfp8_lowm_linear catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_lowm_linear import mxfp8_lowm_linear as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mxfp8_lowm_linear requires a CUDA device"


def _make_weights(n: int, k: int, swizzled: bool, g: torch.Generator):
    w = (torch.randn(n, k, generator=g, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    lin = torch.randint(121, 127, (n, k // 32), generator=g, device="cuda", dtype=torch.uint8)
    scale = torch.ops.trtllm.block_scale_interleave(lin).reshape(-1) if swizzled else lin
    return w, scale


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(s["m"], s["k"], generator=g, device="cuda").bfloat16()
    w, scale = _make_weights(s["n"], s["k"], s["scale_swizzled"], g)
    rms_norm = (
        (torch.randn(s["k"], generator=g, device="cuda").bfloat16(), 1e-6)
        if s.get("rms_norm")
        else None
    )
    kw = dict(
        split_n=s.get("split_n", 0),
        scale_swizzled=s["scale_swizzled"],
        rms_norm=rms_norm,
        swiglu_out_limit=s.get("swiglu_limit"),
    )
    got = op(x, w, scale, **kw)
    ref = op.reference(x, w, scale, **kw)
    if s.get("split_n"):
        assert isinstance(got, tuple) and len(got) == 2
        for g_part, r_part in zip(got, ref):
            assert_within_ulp(g_part, r_part, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])
    else:
        assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_bad_scale_shape_and_split() -> None:
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    w, scale = _make_weights(64, 128, False, g)
    with pytest.raises(AssertionError, match="linear scale_lin"):
        with validating(op):
            op(x, w, scale[:, :-1].contiguous())
    with pytest.raises(AssertionError, match="split_n"):
        with validating(op):
            op(x, w, scale, split_n=7)
