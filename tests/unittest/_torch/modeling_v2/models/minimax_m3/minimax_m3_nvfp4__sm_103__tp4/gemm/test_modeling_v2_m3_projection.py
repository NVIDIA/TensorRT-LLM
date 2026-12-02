# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's MXFP8 projection entry (gemm/m3_projection): every path its dispatch takes (the engine-
tuned quantize + GEMM, the GEMV and FlashInfer's GEMM on a prequantized activation, the GEMV quantizing a bf16
activation) against the dequantized product, and the path each cell names is the one the dispatch picks."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.gemm import (  # noqa: E501
    m3_mx_gemv as gemv_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.gemm.m3_projection import (  # noqa: E501
    ENGINE_PATH,
    linear_path,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.gemm.m3_projection import (  # noqa: E501
    m3_projection as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_mxfp8_operands import mxfp8  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the paths declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Same MXFP8 operands on both sides (the activation's quantization is the same block rule in every kernel); the
    accumulation order and one bf16 rounding: at most 2 units of ULP[bf16] of the row, RMS 0.25 (the band of the
    MXFP8 GEMM and linear entries, which covers the GEMV's 1.5 / 0.1)."""
    spec = cell.spec
    n, k = getattr(gemv_entry, spec["nk"])
    m = spec["m"]
    want = (
        ENGINE_PATH
        if not spec["graph"]
        else linear_path(n, k, m, spec["prequant"], low_m_gemm=False)
    )
    assert want == spec["path"], f"the dispatch takes {want} for this cell, not {spec['path']}"
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    w, w_sf = mxfp8(n, k, g)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    xq = xsf = None
    if spec["prequant"]:
        xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
        xq = xq.view(m, k)
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    args = (
        x,
        xq,
        xsf,
        w,
        w_sf,
        alpha,
        False,
        spec["graph"],
        False,
        False,
        False,
        False,
        True,
        True,
    )
    with validating(op):
        out = op(*args)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert_within_ulp(out, op.reference(*args), element_ulp=2.0, rms_ulp=0.25)
