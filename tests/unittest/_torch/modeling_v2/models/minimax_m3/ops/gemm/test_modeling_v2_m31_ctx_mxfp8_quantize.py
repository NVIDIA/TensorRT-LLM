# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m31_ctx_mxfp8_quantize entry of the MiniMax-M3.1-Flash sm_107 dep2ctx and tp2ctx targets:
the MXFP8 activation quantize (swizzled scales) at the shapes this target's prefill GEMMs feed it, against the catalog's
reference: the power-of-two scales exactly, the E4M3 codes within one code."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m31_ctx_mxfp8_quantize import (  # noqa: E501
    m31_ctx_mxfp8_quantize as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 dep2ctx and tp2ctx targets run on SM107 only", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(spec["shape"], generator=g, device="cuda").to(spec["dtype"])
    certifying(op)
    data, scales = op(x, spec["swizzled"], spec["alignment"])
    ref_data, ref_scales = op.reference(x, spec["swizzled"], spec["alignment"])
    for out, ref in ((data, ref_data), (scales, ref_scales)):
        assert out.dtype == ref.dtype and out.shape == ref.shape, (
            out.dtype,
            ref.dtype,
            out.shape,
            ref.shape,
        )
    # Tolerance: exact on the scales; each UE8M0 scale is chosen from the exact amax of its 32 BF16 values (a power of
    # two, no rounding).
    assert_close_to_reference(
        scales.view(torch.uint8), ref_scales.view(torch.uint8), atol=0, rtol=0, what="scales"
    )
    # Tolerance: one E4M3 code (rtol=2**-3, atol=2**-9 the subnormal step) on the codes, which share those scales:
    # x / 2^k is exact, so both sides round the same value to E4M3 and differ by at most one code if one of them does
    # not round to nearest even.
    assert_close_to_reference(
        data.view(torch.float8_e4m3fn).float(),
        ref_data.view(torch.float8_e4m3fn).float(),
        atol=2.0**-9,
        rtol=2.0**-3,
        what="E4M3 codes",
    )
