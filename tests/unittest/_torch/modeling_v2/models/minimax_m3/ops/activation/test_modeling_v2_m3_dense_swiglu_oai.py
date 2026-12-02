# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/activation/m3_dense_swiglu_oai, the dense MLP activation of the MiniMax-M3 sm_107 TP2 and TP4
targets: at each cell's TP width (the width that target binds), the C++ swiglu_oai launch up to its certified
rows, the Triton silu_and_mul beyond, each within one bf16 step of the fp32 reference."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m3_dense_swiglu_oai import (  # noqa: E501
    m3_dense_swiglu_oai as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)

LIMIT, ALPHA, BETA = 7.0, 1.702, 1.0


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    gu = (torch.randn(spec["rows"], 2 * spec["d"], generator=g, device="cuda") * 3).to(
        torch.bfloat16
    )
    args = (gu, LIMIT, ALPHA, BETA, True, spec["tp"])
    with validating(op):
        out = op(*args)
    assert out.shape == (spec["rows"], spec["d"]) and out.dtype == torch.bfloat16
    # Tolerance: one bf16 ulp of the row's largest output per element, 0.1 ulp in relative RMS: both kernels and the
    # reference compute gate * sigmoid(alpha * gate) * (up + beta) in fp32 from the same bf16 inputs and round once to
    # bf16; their fp32 values differ only by the sigmoid's few-ulp approximation (relative ~2**-21), which moves the
    # bf16 rounding by at most one ulp on the few elements that sit near a rounding boundary.
    assert_within_ulp(out, op.reference(*args), element_ulp=1.0, rms_ulp=0.1)
