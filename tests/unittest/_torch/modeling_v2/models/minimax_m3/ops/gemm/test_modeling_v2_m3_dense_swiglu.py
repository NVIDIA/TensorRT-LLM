# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_dense_swiglu entry of the MiniMax-M3 sm_107 targets (tp2, tp4, tp8): the dense MLP's
swigluoai C++ op (each target's library: trtllm::minimax_m3_sm107_tp{2,4,8}_swiglu_oai) against its reference, the
Triton silu_and_mul kernel the dense MLP ran before it (modules/swiglu.py at limit 7, alpha 1.702, beta 1), on every
target's cells within one bf16 ulp; and the parameters and layouts the op must decline."""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.silu_and_mul
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_dense_swiglu import (  # noqa: E501
    ALPHA,
    BETA,
    LIMIT,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_dense_swiglu import (  # noqa: E501
    m3_dense_swiglu as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import has_op

if not torch.cuda.is_available():
    pytest.skip("the dense swigluoai op requires a CUDA device", allow_module_level=True)

TPS = sorted(op.CELLS_BY_TP)
CELLS = [(tp, cell) for tp, cells in op.CELLS_BY_TP.items() for cell in cells]


def _library(tp: int) -> None:
    if not has_op(f"minimax_m3_sm107_tp{tp}_swiglu_oai"):
        pytest.skip(f"needs the TP{tp} op library with minimax_m3_sm107_tp{tp}_swiglu_oai")


def _run(x: torch.Tensor, tp: int) -> torch.Tensor:
    out = op(x, LIMIT, ALPHA, BETA, True, tp_size=tp)
    assert out is not None, "the op declined a contiguous bf16 [rows, 2d] input"
    return out


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    """Each target's dense MLP activation at its decode rows, on gate_up rows in a GEMV output's range plus values
    past the clamps."""
    _library(tp)
    rows, d = cell.spec["rows"], cell.spec["d"]
    g = torch.Generator(device="cuda").manual_seed(3000 + rows)
    x = (3.0 * torch.randn(rows, 2 * d, generator=g, device="cuda")).to(torch.bfloat16)
    x[:, :8] = torch.tensor([8.0, -8.0, 7.0, -7.0, 0.0, -0.0, 50.0, -50.0], dtype=torch.bfloat16)
    x[:, d : d + 8] = x[:, :8]
    # Tolerance: atol=0, rtol=2**-7 (one bf16 ulp): kernel and reference clamp the same bf16 inputs and compute
    # gate * sigmoid(alpha * gate) * (up + beta) in fp32 with one rounding to bf16; only their exp / sigmoid differ, by
    # a few fp32 ulps (relative ~2**-21), and the multiplications keep that relative, so the bf16 rounding moves by at
    # most one ulp (2**-7 of the value at most). A missed clamp or a swapped gate / up half is far outside it.
    assert_close_to_reference(
        _run(x, tp), op.reference(x, LIMIT, ALPHA, BETA, True, tp), atol=0.0, rtol=2**-7, what="h"
    )


@pytest.mark.parametrize(
    "limit,alpha,beta,dtype,width",
    [
        (8.0, ALPHA, BETA, torch.bfloat16, None),
        (LIMIT, 1.0, BETA, torch.bfloat16, None),
        (LIMIT, ALPHA, 0.0, torch.bfloat16, None),
        (LIMIT, ALPHA, BETA, torch.float32, None),
        (LIMIT, ALPHA, BETA, torch.bfloat16, -2),
    ],
    ids=["limit", "alpha", "beta", "fp32", "odd-half-width"],
)
def test_the_op_declines_what_its_kernel_does_not_compute(limit, alpha, beta, dtype, width) -> None:
    """The kernel hard-codes the dense layers' parameters and layout: any other one must fall back (None) to the
    Triton op, or it would silently compute the wrong activation."""
    d = op.CELLS_BY_TP[TPS[0]][0].spec["d"]
    x = torch.zeros(2, 2 * d, dtype=dtype, device="cuda")
    if width is not None:
        x = x[:, : 2 * d + width]
    assert op(x, limit, alpha, beta, True, tp_size=TPS[0]) is None
