# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The body of the tests of gemm/m3_mx_gemv_bf16 (the decode MXFP8 GEMV quantizing a bf16 activation in its
prologue), for the ModelCores that each own a copy of the entry: each test file passes its own entries in.

The weight as the MXFP8 linear method stores it (mxfp8_quantize, swizzled scales). The reference quantizes x with
the MXFP8 round trip itself, so a prologue that quantized differently fails its band.
"""

import zlib

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

# The element band of test_modeling_v2_m3_mx_gemv.compare (derived there): the same fp32 sums against fp64.
ELEMENT_ULP = 1.5


def build(n: int, k: int, m: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    return x, wq.view(n, k), wsf


def check_certified_cell(op, gemv, cell) -> None:
    """``op``: the ModelCore's m3_mx_gemv_bf16; ``gemv``: its m3_mx_gemv (unused; kept for the callers)."""
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    x, w, wsf = build(n, k, m, seed=zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out = op(x, w, wsf, use_pdl=True)  # the target launches with PDL
    assert out is not None, "a certified shape must be served"
    assert out.shape == (m, n) and out.dtype is torch.bfloat16
    # Tolerance: the band of test_modeling_v2_m3_mx_gemv.compare (derived there): the quantized operands are the
    # reference's (the reference applies the same MXFP8 round trip to x: an exact UE8M0 scale from the exact amax and
    # one E4M3 rounding per element), the fp32 sums differ only in order.
    assert_within_ulp(out, op.reference(x, w, wsf), element_ulp=ELEMENT_ULP, rms_ulp=0.1)


def check_strided_activation_declined(
    op, n: int, k: int, *, contiguous_served: bool = False
) -> None:
    """A strided x (the first ``k`` columns of a ``2 k`` wide buffer) on an ``n x k`` weight is declined (None);
    ``contiguous_served``: the same x, contiguous, is computed."""
    x, w, wsf = build(n, k, 2, seed=1)
    wide = torch.zeros(2, 2 * k, dtype=torch.bfloat16, device="cuda")
    wide[:, :k] = x
    assert op(wide[:, :k], w, wsf) is None
    if contiguous_served:
        assert op(wide[:, :k].contiguous(), w, wsf) is not None
