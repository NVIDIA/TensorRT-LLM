# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP2CTX_SWIGLU_MXFP8: the swigluoai activation and down_proj's MXFP8 quantize as one C++ kernel.

The family op minimax_m31_swiglu_oai_mxfp8 is held to its reference, the stock pair, the Triton silu_and_mul (limit 7,
alpha 1.702, beta 1) followed by mxfp8_quantize(h, True): the E4M3 values and swizzled UE8M0 scales (padding rows
zeroed) and the optional bf16 activation, within the tolerances derived at the comparison. The GPU tests run on SM107,
where the family library carries the op.

From 1024 rows the op launches its rows form (4 rows in flight per CTA on an occupancy-true grid); the cases sit on
both sides of that threshold.

(A family native op, run by the MiniMax-M3.1-Flash tp2ctx and dep2ctx targets; moved here from the tp2ctx test
directory.)
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402


def _op():
    if not torch.cuda.is_available() or get_sm_version() != 107:
        pytest.skip("SM107 (Rubin) only")
    op = getattr(family_ops(), "minimax_m31_swiglu_oai_mxfp8", None)
    assert op is not None, "the family library lacks minimax_m31_swiglu_oai_mxfp8"
    return op


def _inputs(rows, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, 2 * d, generator=g, device="cuda") * 3.0
    if rows >= 4:
        x[1] = 0.0  # an all-zero row: zero scales and zero values
        x[2, :d] = torch.linspace(
            -12.0, 12.0, d, device="cuda"
        )  # gates across both sides of the clamp
        x[2, d:] = torch.linspace(-12.0, 12.0, d, device="cuda")
        x[3] *= 1e-30  # subnormal-range activations
    return x.to(torch.bfloat16).contiguous()


def _reference(x):
    h = torch.ops.trtllm.silu_and_mul(x, swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0)
    q, sf = torch.ops.trtllm.mxfp8_quantize(h, True)
    return h, q, sf.view(torch.uint8).flatten()


def _scale_index(rows: int, nb: int) -> torch.Tensor:
    """Flat positions of the [rows, nb] blocks in the 128x4-swizzled UE8M0 layout (nb a multiple of 4)."""
    r = torch.arange(rows, device="cuda").view(-1, 1)
    c = torch.arange(nb, device="cuda").view(1, -1)
    return (
        (c % 4) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (r // 128) * (128 * nb)
    )


# (rows, d): both sides of the rows form's 1024-row threshold.
_CASES = [(rows, d) for d in (256, 3072) for rows in (1, 1024, 1160)]


@pytest.mark.parametrize("rows,d", _CASES, ids=[f"{r}x{d}" for r, d in _CASES])
def test_against_silu_and_mul_then_mxfp8_quantize(rows, d):
    op = _op()
    x = _inputs(rows, d, seed=rows * 7 + d)
    x_before = x.clone()
    h_ref, q_ref, sf_ref = _reference(x)
    padded = (rows + 127) // 128 * 128
    h = torch.full((rows, d), float("nan"), dtype=torch.bfloat16, device="cuda")
    q = torch.full((rows, d), 0x7F, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    sf = torch.full(
        (padded * d // 32,), 0xAB, dtype=torch.uint8, device="cuda"
    )  # padding must be rewritten to 0
    op(x, q, sf, h)
    torch.cuda.synchronize()
    assert torch.equal(x, x_before), "the op wrote its input"
    assert sf_ref.numel() == sf.numel()
    # Tolerance: atol=0, rtol=2**-7 (one bf16 ulp): both clamp the same bf16 inputs and compute
    # gate * sigmoid(1.702 gate) * (up + 1) in fp32 with one rounding to bf16; only their exp / sigmoid differ, by a
    # few fp32 ulps (relative ~2**-21), which the products keep relative.
    assert_close_to_reference(h, h_ref, atol=0.0, rtol=2**-7, what="h")
    # Tolerance: h moving by one bf16 ulp moves a block's amax by at most one ulp, so the scale code (UE8M0 of
    # amax / 448, rounded up) is the reference's or one off; in units of the reference's block scale each value is
    # within one E4M3 code (rtol 2**-3; atol 2**-8: the subnormal step 2**-9, doubled for a scale one code higher).
    # A wrong layout, a wrong scale exponent or a dropped term is many codes off.
    nb = d // 32
    idx = _scale_index(rows, nb)
    e, re = sf[idx].float(), sf_ref[idx].float()
    assert_close_to_reference(e, re, atol=1.0, rtol=0.0, what="scale code")
    got = q.float().view(rows, nb, 32) * torch.exp2(e - re).unsqueeze(-1)
    want = q_ref.float().view(rows, nb, 32)
    assert_close_to_reference(got, want, atol=2**-8, rtol=2**-3, what="q at the reference scale")
    # Tolerance: exact; the padding scale bytes are a constant zero fill (no arithmetic).
    live = torch.zeros(sf.numel(), dtype=torch.bool, device="cuda")
    live[idx] = True
    assert not bool(sf[~live].any()), "padding scale bytes are zero"
