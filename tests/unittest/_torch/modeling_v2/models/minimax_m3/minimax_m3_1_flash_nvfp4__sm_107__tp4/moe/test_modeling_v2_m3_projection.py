# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's MXFP8 projection entry (ops/gemm/m3_projection; here beside the other entries of this
target's tests, which CI lists by directory): every path its dispatch takes (the GEMV and the GEMM on a prequantized
activation, the GEMV quantizing a bf16 activation, the pinned and the engine-tuned quantize + GEMM on a decode graph,
the engine's quantize + GEMM off one) against the dequantized product, and the path each cell names is the one the
dispatch picks."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import m3_report
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.gemm import (  # noqa: E501
    m3_projection as projection,
)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_mxfp8_operands import mxfp8  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the paths declared above

op = projection.m3_projection

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


def _declined(path, rows, reason) -> None:
    raise AssertionError(f"{path} declined its own cell at {rows} rows: {reason}")


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, monkeypatch) -> None:
    """Same MXFP8 operands on both sides (the activation's quantization is the same block rule in every kernel); the
    accumulation order and one bf16 rounding: at most 2 units of ULP[bf16] of the row, RMS 0.25 (the band of the
    MXFP8 GEMM and linear entries, which covers the GEMV's). A GEMV that declined its cell would fall back to a GEMM
    the cell does not name: the miss raises here."""
    spec = cell.spec
    n, k = getattr(projection, spec["nk"])
    m = spec["m"]
    want = (
        projection.linear_path(n, k, m, spec["prequant"])
        if spec["graph"]
        else projection.ENGINE_LINEAR_PATH
    )
    assert want == spec["path"], f"the dispatch takes {want} for this cell, not {spec['path']}"
    monkeypatch.setattr(m3_report, "missed", _declined)
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    w, w_sf = mxfp8(n, k, g)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    xq = xsf = None
    if spec["prequant"]:
        xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
        xq = xq.view(m, k)
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    args = (x, xq, xsf, w, w_sf, alpha, spec["graph"], spec["tuned"], False, False, False, True)
    with validating(op):
        out, pushed_or_folded = op(*args)
    assert not pushed_or_folded, "no cell pushes or folds"
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert_within_ulp(out, op.reference(*args), element_ulp=2.0, rms_ulp=0.25)
