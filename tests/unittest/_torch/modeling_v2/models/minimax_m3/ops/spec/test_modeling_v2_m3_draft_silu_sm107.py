# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family op spec/m3_draft_silu_sm107 (the drafter MLP's plain SwiGLU as one C++ launch) on the op's
``CELLS``, the TP8, TP4 and TP2 drafter shards of the MiniMax-M3 sm_107 targets (each shard width calls its target's
registration of the one kernel), against its reference, the Triton ``silu_and_mul``, within the tolerance derived at the
comparison.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_draft_silu_sm107 import (  # noqa: E501
    m3_draft_silu as op,
)

__extra_import_path__ = [
    "../../../..",
    "../..",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_test_inputs import gen, seed_of  # noqa: E402
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_draft_silu requires a CUDA device", allow_module_level=True)

#: The TP8 drafter MLP shard (intermediate 18432 / 8).
D = 2304


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The drafter's gate_up output range (and past it, up to +-88)."""
    g = gen(seed_of(cell.why))
    rows, d = cell.spec["rows"], cell.spec["d"]
    x = (4.0 * torch.randn(rows, 2 * d, generator=g, device="cuda")).to(torch.bfloat16)
    x[:, :6] = torch.tensor([60.0, -60.0, 0.0, -0.0, 88.0, -88.0], dtype=torch.bfloat16)
    certifying(op)
    ref = op.reference(x)
    out = op(x)
    torch.cuda.synchronize()
    # Tolerance: rtol=2**-7 (one bf16 ulp), atol=2**-117. Kernel and reference compute silu(gate) * up in fp32 from
    # the same bf16 inputs and round once to bf16; their exp / reciprocal may differ by a few fp32 ulps (relative
    # ~2**-21), which the products keep relative, so the bf16 rounding moves by at most one ulp. At gate -88 the
    # sigmoid 1 / (1 + e^88) = 6e-39 is an fp32 subnormal that a flush-to-zero exp / reciprocal may drop; the output
    # there is below 88 * 2**-126 * 16 < 2**-117 (|up| < 16 for these inputs), hence atol. A wrong half or a dropped
    # factor is far outside both.
    assert_close_to_reference(out, ref, atol=2**-117, rtol=2**-7, what="h")


def _strided_rows():
    return torch.zeros(2, 2 * D, dtype=torch.bfloat16, device="cuda")[:, 8:]


def _narrow_rows():
    return torch.zeros(2, 2 * 12, dtype=torch.bfloat16, device="cuda")


def _fp32_rows():
    return torch.zeros(2, 2 * D, dtype=torch.float32, device="cuda")


@pytest.mark.parametrize(
    "make",
    [_strided_rows, _narrow_rows, _fp32_rows],
    ids=["strided rows", "d not a multiple of 8", "fp32"],
)
def test_declines_what_it_does_not_cover(make) -> None:
    """The kernel reads dense, 16-byte aligned bf16 rows with d a multiple of 8: anything else is declined (the
    caller runs the Triton op) rather than read wrong."""
    assert op(make()) is None
