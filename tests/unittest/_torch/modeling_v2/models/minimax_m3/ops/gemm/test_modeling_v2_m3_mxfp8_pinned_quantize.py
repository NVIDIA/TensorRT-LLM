# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_mxfp8_pinned_quantize entry (MX-TAC) of the MiniMax-M3 sm_107 tp4 target: the pinned
decode-graph MXFP8 activation quantize, at the tactic the target pins (CuTe DSL), against its reference, the stock
quantize, within one E4M3 code (derived at the comparison)."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8QuantizeRunner
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_pinned_quantize import (  # noqa: E501
    m3_mxfp8_pinned_quantize as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_mxfp8_pinned_quantize requires a CUDA device", allow_module_level=True)

# The tactic the sm_107 tp4 target pins (its modeling.MXFP8_DECODE_QUANT_TACTIC).
TACTIC = MXFP8QuantizeRunner.CUTE_DSL


def _scale_index(m: int, nb: int, device) -> torch.Tensor:
    """Flat positions of the [m, nb] blocks in the 128x4-swizzled UE8M0 layout of ``mxfp8_quantize(x, True)``."""
    nbp = (nb + 3) // 4 * 4
    r = torch.arange(m, device=device).view(-1, 1)
    c = torch.arange(nb, device=device).view(1, -1)
    return (
        (c % 4) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (r // 128) * (128 * nbp)
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(spec["m"], spec["k"], generator=g, device="cuda").to(torch.bfloat16)
    x[0, ::32] *= 1e3  # one outlier per 32-element block on the first row
    m, k = x.shape
    nb = k // 32
    with validating(op):
        xq, xsf = op(x, TACTIC)
    tq, tsf = op.reference(x, TACTIC)
    idx = _scale_index(m, nb, x.device)
    sf, rsf = xsf.view(torch.uint8).flatten(), tsf.view(torch.uint8).flatten()
    e, re = sf[idx].float(), rsf[idx].float()
    # Tolerance: the block amax of bf16 inputs is exact, and dividing by a power-of-two scale is exact, so both
    # sides round the same x / scale once to E4M3; the scale code (UE8M0 of amax / 448, rounded up) may still be one
    # higher on a side that forms amax / 448 with rcp.approx(448) where amax / 448 sits at a power of two: atol 1.
    assert_close_to_reference(e, re, atol=1.0, rtol=0.0, what="scale code")
    # Tolerance: in units of the reference's block scale, rtol=2**-3 (one E4M3 code, 3 mantissa bits) and
    # atol=2**-8 (the subnormal step 2**-9, doubled for a scale one code higher). A wrong layout or scale is many
    # codes off.
    got = xq.float().view(m, nb, 32) * torch.exp2(e - re).unsqueeze(-1)
    want = tq.float().view(m, nb, 32)
    assert_close_to_reference(got, want, atol=2**-8, rtol=2**-3, what="xq at the reference scale")
    # Tolerance: exact; the scale bytes past the live blocks are a constant zero fill (no arithmetic).
    live = torch.zeros(rsf.numel(), dtype=torch.bool, device=x.device)
    live[idx] = True
    assert sf.numel() == rsf.numel(), "the scale buffer has the stock size"
    assert torch.equal(sf[~live], rsf[~live]), "padding scale bytes"
