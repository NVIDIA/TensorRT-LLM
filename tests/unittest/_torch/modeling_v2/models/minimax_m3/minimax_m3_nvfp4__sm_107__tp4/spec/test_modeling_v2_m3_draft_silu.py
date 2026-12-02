# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_draft_silu entry (the drafter MLP's plain SwiGLU as one C++ launch): every cell within one BF16
ulp of the entry's reference."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_draft_silu_sm107 import (  # noqa: E501
    m3_draft_silu as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401


def seed_of(why: str) -> int:
    return zlib.crc32(why.encode()) % 2**31


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


if not torch.cuda.is_available():
    pytest.skip("m3_draft_silu requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The drafter's gate_up output range (and past it)."""
    g = gen(seed_of(cell.why))
    rows, d = cell.spec["rows"], cell.spec["d"]
    x = (4.0 * torch.randn(rows, 2 * d, generator=g, device="cuda")).to(torch.bfloat16)
    x[:, :6] = torch.tensor([60.0, -60.0, 0.0, -0.0, 88.0, -88.0], dtype=torch.bfloat16)
    certifying(op)
    ref = op.reference(x)
    out = op(x)
    torch.cuda.synchronize()
    # Tolerance: atol=2**-114, rtol=2**-7 (one BF16 ulp): both compute silu(gate) * up in fp32 and round once to
    # BF16; their exp / reciprocal approximations differ by a few fp32 ulps (~2**-21 relative), which moves the BF16
    # rounding by at most one ulp (at most 2**-7 of the value). The atol covers a flushed fp32 subnormal: at gate -88,
    # sigmoid(gate) < 2**-126 may flush to zero on one side, zeroing an output below |gate| * 2**-126 * |up| <=
    # 2**7 * 2**-126 * 2**5 (|up| <= 32 for 4 * randn). A swapped gate / up half or a wrong column is far off.
    assert_close_to_reference(out, ref, atol=2**-114, rtol=2**-7, what="silu_and_mul")


def test_declines_what_it_does_not_cover() -> None:
    x = torch.zeros(2, 2 * 4608, dtype=torch.bfloat16, device="cuda")
    assert op(x[:, 8:]) is None  # strided rows
    assert (
        op(torch.zeros(2, 2 * 12, dtype=torch.bfloat16, device="cuda")) is None
    )  # d not a multiple of 8
    assert op(x.float()) is None
