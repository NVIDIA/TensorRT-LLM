# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the norm/m31_dep_norm_router_operand entry of the MiniMax-M3.1-Flash sm_107 dep target: a MoE layer's
post-attention add + RMSNorm that also writes the router's replicated operand and the shared gate_up_proj's MXFP8
rows, at the row counts this target runs it on."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops.norm.m31_dep_norm_mxfp8 import (  # noqa: E501
    scale_bytes,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops.norm.m31_dep_norm_router_operand import (  # noqa: E501
    m31_dep_norm_router_operand as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

#: The buffers' rows (merge_mxfp8.MAX_ROWS).
MAX_ROWS = 448


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The norm within torch's default BF16 band of the fp32 reference (the residual one rounding of the same sum);
    where written, the operand is exactly ``terms`` copies of the op's own output rows (a copy, no arithmetic) and the
    hand-off the MXFP8 quantize of them (the catalog reference: every scale byte, codes within one code)."""
    rows, hidden, terms = cell.spec["rows"], cell.spec["hidden"], cell.spec["terms"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn((rows, hidden), generator=g, device="cuda").to(torch.bfloat16)
    residual = (torch.randn((rows, hidden), generator=g, device="cuda") * 4).to(torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(hidden, generator=g, device="cuda")).to(torch.bfloat16)
    replicas = torch.empty((MAX_ROWS, terms * hidden), dtype=torch.bfloat16, device="cuda")
    q8 = torch.empty((MAX_ROWS, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.zeros((scale_bytes(MAX_ROWS, hidden),), dtype=torch.uint8, device="cuda")
    args = (x, residual, weight, 1e-6, replicas, q8, sf, True)
    certifying(op)
    ref_x, ref_residual, ref_operand, ref_handoff = op.reference(*args)
    out_x, out_residual, operand, handoff = op(*args)
    assert out_x is x and out_residual is residual, "the op writes in place"
    torch.testing.assert_close(out_residual, ref_residual)
    torch.testing.assert_close(out_x, ref_x)
    written = rows <= MAX_ROWS
    assert (operand is None) == (ref_operand is None) == (handoff is None) == (not written), rows
    if written:
        assert operand.shape == ref_operand.shape and operand.is_contiguous()
        want = torch.cat([out_x] * terms, dim=-1)
        # Tolerance: exact; the operand is a copy of the op's own rows (no arithmetic).
        assert torch.equal(operand.view(torch.int16), want.view(torch.int16)), "replicated operand"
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
