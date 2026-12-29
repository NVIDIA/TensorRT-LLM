# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Ergo collective references, guards and timeouts.

The rank jobs in this directory certify the CUDA collectives on GB300 trays.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes
from tensorrt_llm._torch.modeling_v2.models.ergo.comm_timeout import CommTimeout
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_collective_join import (
    ergo_collective_join,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_mnnvl_sum import ergo_mnnvl_sum as op
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_reduce_scatter import (
    ergo_reduce_scatter,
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


@pytest.mark.parametrize("cell", ergo_reduce_scatter.CELLS, ids=lambda c: c.why)
def test_reduce_scatter_accumulates_bf16_parts_in_fp32(cell, monkeypatch):
    world, rows = cell.spec["world"], cell.spec["rows"]
    group = list(range(world, 2 * world))
    counts = [rows] * world if rows else [0, 3, 1, 8, 2, 7, 6, 4]
    sizes = None if rows else counts
    x = torch.empty(sum(counts), 32, dtype=BF16)
    # Rounding a running sum to BF16 would lose the unit term between opposite contributions.
    parts = torch.ones(world, sum(counts), 32, dtype=BF16)
    parts[0] = 512
    parts[-1] = -512

    def exchange(data, splits, peers, rank):
        assert data is x and splits == counts and peers == group
        return parts.narrow(1, sum(splits[:rank]), splits[rank]).contiguous()

    monkeypatch.setattr(torch.ops.trtllm, "alltoallv_tokens", exchange, raising=False)
    defer_sum = cell.spec.get("defer_sum", False)
    for rank, block in enumerate(parts.split(counts, dim=1)):
        ergo_reduce_scatter.is_valid(x, sizes, group, rank, defer_sum=defer_sum)
        result = ergo_reduce_scatter(x, sizes, group, rank, defer_sum=defer_sum)
        expected = ergo_reduce_scatter.reference(block.unbind(), defer_sum=defer_sum)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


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


def test_collective_join_reference() -> None:
    # A BF16 partial sum would lose the middle term. Both normalizations use RMS = 2.
    plan = SimpleNamespace(ranks=WORLD, eps=3.0)
    parts = torch.zeros(WORLD, 1, HIDDEN, dtype=BF16)
    parts[0].fill_(256)
    parts[1].fill_(1)
    parts[2].fill_(-256)
    ones = torch.ones(HIDDEN)
    h, x = ergo_collective_join.reference(
        plan,
        parts.unbind(),
        -ones[None, :],
        ones,
        4 * ones,
        ones,
        3 * ones,
    )
    torch.testing.assert_close(h, ones[None, :], rtol=0, atol=0)
    torch.testing.assert_close(x, torch.full((1, HIDDEN), 1.5, dtype=BF16), rtol=0, atol=0)


def test_comm_timeouts() -> None:
    for name, default in (("ErgoCollectiveResidual", 30), ("ErgoFilteredMarkov", 20)):
        timeout = CommTimeout(name, default)
        timeout.set_timeout_seconds(18)
        assert timeout.timeout_ns == 18_000_000_000
        timeout.set_timeout_seconds(None)
        assert timeout.timeout_ns == default * 1_000_000_000
