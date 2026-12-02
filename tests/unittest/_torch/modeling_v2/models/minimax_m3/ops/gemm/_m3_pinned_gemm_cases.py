# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The body of the tests of the pinned decode-graph MXFP8 quantize + GEMM (MX-TAC), for the ModelCores whose modeling
defines its own ``_pinned_mxfp8_quantize`` / ``_pinned_mxfp8_gemm``: each test file passes its own functions in.

The quantize is held to the stock one within one E4M3 code (the scale code within one), the GEMM within the certified
MXFP8 band of the dequantized reference on every call (both derived at the comparisons).
"""

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_linear import (
    mxfp8_reference,
)

__extra_import_path__ = [
    "~/tests/unittest/_torch/modeling_v2",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import assert_within_ulp  # noqa: E402 — needs the path declared above


def _scale_index(m: int, nb: int, device) -> torch.Tensor:
    """Flat positions of the [m, nb] blocks in the 128x4-swizzled UE8M0 layout of ``mxfp8_quantize(x, True)``."""
    nbp = (nb + 3) // 4 * 4
    r = torch.arange(m, device=device).view(-1, 1)
    c = torch.arange(nb, device=device).view(1, -1)
    return (
        (c % 4) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (r // 128) * (128 * nbp)
    )


def check_pinned_gemm_within_band(quantize, gemm, nk, m: int, scale: float) -> None:
    """``quantize``, ``gemm``: the ModelCore's ``_pinned_mxfp8_quantize`` and ``_pinned_mxfp8_gemm``; ``nk``: the
    weight's (N, K); ``m`` activation rows at ``scale``."""
    n, k = nk
    g = torch.Generator(device="cuda").manual_seed(n + k + m)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    x = (torch.randn(m, k, generator=g, device="cuda") * scale).to(torch.bfloat16)
    x[0, ::32] *= 1e3  # one outlier per 32-element block on the first row
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    wq = wq.view(n, k)
    xq, xsf = quantize(x)
    tq, tsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    nb = k // 32
    idx = _scale_index(m, nb, x.device)
    sf, rsf = xsf.view(torch.uint8).flatten(), tsf.view(torch.uint8).flatten()
    e, re = sf[idx].float(), rsf[idx].float()
    # Tolerance: the block amax of bf16 inputs is exact and dividing by a power-of-two scale is exact, so both sides
    # round the same x / scale once to E4M3; the scale code (UE8M0 of amax / 448, rounded up) may still be one
    # higher on a tactic that forms amax / 448 with rcp.approx(448) where amax / 448 sits at a power of two: atol 1.
    assert_close_to_reference(e, re, atol=1.0, rtol=0.0, what="scale code")
    # Tolerance: in units of the reference's block scale, rtol=2**-3 (one E4M3 code, 3 mantissa bits) and atol=2**-8
    # (the subnormal step 2**-9, doubled for a scale one code higher). A wrong layout or scale is many codes off.
    got = xq.float().view(m, nb, 32) * torch.exp2(e - re).unsqueeze(-1)
    want = tq.float().view(m, nb, 32)
    assert_close_to_reference(got, want, atol=2**-8, rtol=2**-3, what="xq at the reference scale")
    # Tolerance: exact; the scale bytes past the live blocks are a constant zero fill (no arithmetic).
    live = torch.zeros(rsf.numel(), dtype=torch.bool, device=x.device)
    live[idx] = True
    assert sf.numel() == rsf.numel(), "the scale buffer has the stock size"
    assert torch.equal(sf[~live], rsf[~live]), "padding scale bytes"
    xq = xq.view(m, k)
    out = gemm(xq, xsf, wq, wsf, torch.bfloat16)
    ref = mxfp8_reference(xq, xsf, wq, wsf).to(torch.bfloat16)
    # Tolerance: 2 bf16 ulp of the row's largest output per element, 0.25 ulp relative RMS (the certified MXFP8 GEMM
    # bounds): the GEMM and the reference multiply the same quantized operands; the GEMM accumulates in fp32 in its own
    # order against the reference's true-fp32 matmul and rounds once to bf16.
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.25)
    # A repeated call computes the product again: held to the same reference and band.
    again = gemm(xq, xsf, wq, wsf, torch.bfloat16)
    assert_within_ulp(again, ref, element_ulp=2.0, rms_ulp=0.25)
