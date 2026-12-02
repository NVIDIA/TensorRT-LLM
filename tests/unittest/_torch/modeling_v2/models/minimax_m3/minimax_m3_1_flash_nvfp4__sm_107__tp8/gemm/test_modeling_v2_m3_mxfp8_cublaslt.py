# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_mxfp8_cublaslt entry of the MiniMax-M3.1-Flash sm_107 tp8 target: cuBLASLt's MXFP8 GEMM
on every projection it takes (``SHAPES``) at every row 33..64, on an MXFP8 activation and on a bf16 one it quantizes
first, against the dequantized fp32 product."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.gemm.m3_mxfp8_cublaslt import (  # noqa: E501
        m3_mxfp8_cublaslt as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.gemm.m3_mxfp8_cublaslt import (  # noqa: E501
        mxfp8_quantize,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_mxfp8_operands import mxfp8  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The activation's MXFP8 form is the reference's too; what is left is the accumulation order and one bf16
    rounding: at most 2 units of ULP[bf16] of the row, RMS well under one (the band of the family MXFP8 GEMM tests)."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(spec["m"], spec["k"], generator=g, device="cuda").to(torch.bfloat16)
    w, w_sf = mxfp8(spec["n"], spec["k"], g)
    act, act_scale = mxfp8_quantize(x) if spec["prequant"] else (x, None)
    with validating(op):
        out = op(act, act_scale, w, w_sf)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == torch.bfloat16
    assert_within_ulp(out, op.reference(act, act_scale, w, w_sf), element_ulp=2.0, rms_ulp=0.25)
