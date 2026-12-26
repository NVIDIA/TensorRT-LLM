# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the ergo_mnnvl_sum entry: its reference and its guard.

Neither calls the op, so neither needs a GPU.

The call itself is a collective over a TP group that spans GB300 trays, so its cells are
certified by `_ergo_mnnvl_sum_op_matrix.py`, one srun task per rank over two trays.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_mnnvl_sum import (  # noqa: E402
    ergo_mnnvl_sum as op,
)

pytestmark = pytest.mark.cpu_only

BF16 = torch.bfloat16
HIDDEN = 8192
WORLD = 8


def _parts(rows: int, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(rows, HIDDEN, generator=gen).to(BF16) for _ in range(WORLD)]


def _workspace(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A buffer of the size a call over `rows` needs, and the flags: the guard reads sizes only."""
    need = workspace_bytes(rows, HIDDEN, WORLD, BF16)
    return torch.empty(1, need, dtype=torch.uint8), torch.zeros(4, dtype=torch.int32)


@pytest.mark.parametrize("rows", [1, 2, 64])
def test_reference_is_the_fp32_sum_rounded_once(rows) -> None:
    parts = _parts(rows, 11 + rows)
    ref = op.reference(parts)
    assert ref.dtype == BF16 and ref.shape == (rows, HIDDEN)
    exact = torch.stack([p.double() for p in parts]).sum(0)
    # The fp32 sum of eight bf16 values is exact up to fp32 rounding of the partial sums, so
    # the one rounding to bf16 is the error: half a bf16 ulp of the result.
    torch.testing.assert_close(ref.double(), exact, rtol=2.0**-8, atol=1e-5)
    # A partial sum rounded per rank is not this value.
    stepwise = parts[0]
    for part in parts[1:]:
        stepwise = (stepwise.float() + part.float()).to(BF16)
    assert not torch.equal(ref, stepwise)


def test_reference_leaves_its_inputs_untouched() -> None:
    parts = _parts(8, 3)
    before = [p.clone() for p in parts]
    op.reference(parts)
    assert all(torch.equal(p, b) for p, b in zip(parts, before))


def test_guard_admits_a_call_the_workspace_holds() -> None:
    rows = 64
    comm_buffer, flags = _workspace(rows)
    op.is_valid(_parts(rows, 5)[0], comm_buffer, flags, WORLD)


def test_guard_refuses_a_call_past_the_workspace() -> None:
    """The kernel does not check the row count against its buffer."""
    comm_buffer, flags = _workspace(64)
    with pytest.raises(AssertionError, match="workspace"):
        # The guard reads the shape only.
        op.is_valid(
            torch.empty((4096, HIDDEN), dtype=BF16, device="meta"), comm_buffer, flags, WORLD
        )


def test_guard_refuses_strided_rows() -> None:
    comm_buffer, flags = _workspace(64)
    wide = torch.zeros(64, 2 * HIDDEN, dtype=BF16)
    with pytest.raises(AssertionError, match="contiguous"):
        op.is_valid(wide[:, ::2], comm_buffer, flags, WORLD)


def test_guard_refuses_a_batched_input() -> None:
    comm_buffer, flags = _workspace(64)
    with pytest.raises(AssertionError, match="contiguous"):
        op.is_valid(torch.zeros(2, 32, HIDDEN, dtype=BF16), comm_buffer, flags, WORLD)
