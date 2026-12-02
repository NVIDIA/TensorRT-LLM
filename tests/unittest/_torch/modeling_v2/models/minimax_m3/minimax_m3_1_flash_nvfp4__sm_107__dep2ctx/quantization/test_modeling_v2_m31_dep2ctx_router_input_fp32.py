# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the quantization/m31_dep2ctx_router_input_fp32 entry of the MiniMax-M3.1-Flash sm_107 dep2ctx target:
the TF32 router's BF16 -> FP32 input cast on each kernel it picks by rows, over its CELLS."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx.ops.quantization.m31_dep2ctx_router_input_fp32 import (  # noqa: E501
    m31_dep2ctx_router_input_fp32 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

H = 6144


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(cell.spec["rows"], H, generator=g, device="cuda") * 64).to(torch.bfloat16)
    certifying(op)
    ref = op.reference(x)
    out = op(x)
    # Tolerance: exact; the op does no floating point arithmetic (an exact BF16 -> FP32 widening).
    assert out.dtype == torch.float32 and out.shape == x.shape and out.is_contiguous()
    assert torch.equal(out, ref)
