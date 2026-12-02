# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the norm/m31_dep_norm_mxfp8 entry of the MiniMax-M3.1-Flash sm_107 dep target: the boundary add +
RMSNorm that also writes the next qkv_proj's MXFP8 rows, at the row counts this target runs it on."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops.norm.m31_dep_norm_mxfp8 import (  # noqa: E501
    m31_dep_norm_mxfp8 as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops.norm.m31_dep_norm_mxfp8 import (  # noqa: E501
    scale_bytes,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

#: The hand-off buffers' rows (merge_mxfp8.MAX_ROWS) and the qkv_proj the boundary feeds (N 9856, K 6144).
MAX_ROWS = 448
QKV_N = 9856


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The norm as the catalog fused add + RMSNorm entry gates FlashInfer's (torch's default BF16 band against the
    fp32 reference; the residual is one rounding of the same fp32 sum); the hand-off, where written, is the
    MXFP8 quantize of the op's own rows (the catalog reference: every scale byte, codes within one code)."""
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn((rows, hidden), generator=g, device="cuda").to(torch.bfloat16)
    residual = (torch.randn((rows, hidden), generator=g, device="cuda") * 4).to(torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(hidden, generator=g, device="cuda")).to(torch.bfloat16)
    q8 = torch.empty((MAX_ROWS, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.zeros((scale_bytes(MAX_ROWS, hidden),), dtype=torch.uint8, device="cuda")
    qkv_weight = torch.randn((QKV_N, hidden), generator=g, device="cuda").to(torch.float8_e4m3fn)
    qkv_scale = torch.full((scale_bytes(QKV_N, hidden),), 121, dtype=torch.uint8, device="cuda")
    prefetch = (qkv_weight, qkv_scale) if cell.spec["prefetch"] else (None, None)
    args = (x, residual, weight, 1e-6, q8, sf, *prefetch, True)
    certifying(op)
    ref_x, ref_residual, ref_handoff = op.reference(*args)
    out_x, out_residual, handoff = op(*args)
    assert out_x is x and out_residual is residual, "the op writes in place"
    torch.testing.assert_close(out_residual, ref_residual)
    torch.testing.assert_close(out_x, ref_x)
    assert (handoff is None) == (ref_handoff is None) == (rows > MAX_ROWS), rows
    if handoff is not None:
        q, s = handoff
        want_q, want_s = Mxfp8Quantize().reference(out_x, True, 32)
        # Tolerance: exact on the scales; each UE8M0 scale is chosen from the exact amax of its 32 BF16 values (a
        # power of two, no rounding).
        assert_close_to_reference(
            s.view(torch.uint8), want_s.view(torch.uint8), atol=0, rtol=0, what="swizzled scales"
        )
        # Tolerance: one E4M3 code (rtol=2**-3, atol=2**-9 the subnormal step) on the codes, which share those
        # scales: x / 2^k is exact, so both sides round the same value to E4M3 and differ by at most one code if one
        # of them does not round to nearest even.
        assert_close_to_reference(
            q.view(torch.float8_e4m3fn).float(),
            want_q.view(torch.float8_e4m3fn).float(),
            atol=2.0**-9,
            rtol=2.0**-3,
            what="E4M3 rows",
        )
