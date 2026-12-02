# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe/m31_tp2ctx_router_input_fp32 entry of the MiniMax-M3.1-Flash sm_107 tp2ctx target: the
router's BF16 rows widened to float32, aten's copy below 1024 rows and the vectorized pass from 1024. The rows carry NaN
payloads, infinities, signed zeros and subnormals."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2ctx.ops.moe.m31_tp2ctx_router_input_fp32 import (  # noqa: E501
        m31_tp2ctx_router_input_fp32 as op,
    )
except NoTarget as exc:  # an installation without the family library
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

# bf16 bit patterns planted into the rows: -0.0, +inf, -inf, NaN payloads, subnormals.
SPECIAL_BITS = (-32768, 0x7F80, -128, 0x7FC1, -63, 0x0001, -32767)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(rows, hidden, generator=g, device="cuda") * 4).bfloat16()
    bits = x.view(torch.int16).view(-1)
    picks = torch.randint(0, bits.numel(), (len(SPECIAL_BITS),), generator=g, device="cuda")
    bits[picks] = torch.tensor(SPECIAL_BITS, dtype=torch.int16, device="cuda")
    certifying(op)
    out = op(x)
    ref = op.reference(x)
    assert out.dtype == torch.float32 and out.shape == ref.shape
    # Tolerance: exact; the op does no floating point arithmetic (it widens BF16 to FP32, which no value rounds in,
    # NaN payloads included).
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), "the widening cast is exact"
