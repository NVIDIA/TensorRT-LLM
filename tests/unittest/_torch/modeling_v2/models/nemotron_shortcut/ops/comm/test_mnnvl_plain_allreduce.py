# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify MnnvlPlainAllreduce reference, input contract, and multi-GPU execution."""

from __future__ import annotations

import pickle
import sys

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.comm.mnnvl_plain_allreduce import (
    mnnvl_plain_allreduce,
)

try:
    import cloudpickle
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
except ImportError:
    pass


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", mnnvl_plain_allreduce.CELLS, ids=lambda cell: cell.why)
def test_mnnvl_plain_allreduce_reference_cells(cell: Cell) -> None:
    tokens, hidden, world = cell.spec["tokens"], cell.spec["hidden"], cell.spec["world"]
    gen = torch.Generator().manual_seed(303 + tokens)
    parts = [
        torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen) for _ in range(world)
    ]
    actual = mnnvl_plain_allreduce.reference(parts)
    expected = sum(p.float() for p in parts).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not archs.is_sm10x(),
    reason=f"MnnvlPlainAllreduce requires {archs.sm10x_names()}",
)
def test_mnnvl_plain_allreduce_is_valid_contract() -> None:
    from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes

    tokens, hidden, world = 64, 512, 2
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    need_elems = workspace_bytes(tokens, hidden, world, torch.bfloat16) // 2
    comm_buf = torch.empty((3, need_elems), device="cuda", dtype=torch.bfloat16)
    flags = torch.zeros((9,), device="cuda", dtype=torch.uint32)
    mnnvl_plain_allreduce.is_valid(x, comm_buf, flags, world)
    with pytest.raises(AssertionError, match="buffer_flags"):
        mnnvl_plain_allreduce.is_valid(x, comm_buf, flags[:4], world)
    with pytest.raises(AssertionError, match="contiguous"):
        mnnvl_plain_allreduce.is_valid(x, comm_buf[:, :1], flags, world)
    with pytest.raises(AssertionError, match="workspace"):
        mnnvl_plain_allreduce.is_valid(x, comm_buf[:, :1].contiguous(), flags, world)


def _rank_run_mnnvl_plain(spec: dict) -> str:
    """Execute multi-rank MnnvlPlainAllreduce on one MPI worker and compare against reference."""
    from mpi4py import MPI

    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import mnnvl_workspace_args
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    tokens, hidden, world = spec["tokens"], spec["hidden"], spec["world"]
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    if not all(comm.allgather(archs.sm10x_served(torch.cuda.get_device_capability(dev)))):
        return f"SKIP: MnnvlPlainAllreduce requires {archs.sm10x_names()} on all ranks"
    if not all(comm.allgather(bool(MnnvlMemory.supports_mnnvl()))):
        return "SKIP: MNNVL multicast memory is unsupported on this host"
    mapping = Mapping(world_size=world, tp_size=world, rank=rank, gpus_per_node=world)
    ws = mnnvl_workspace_args(mapping, max_rows=tokens, hidden=hidden, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(303 + tokens)
    parts = [
        torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(dev)
        for _ in range(world)
    ]
    local_x = parts[rank]
    mnnvl_plain_allreduce.is_valid(local_x, **ws)
    comm.Barrier()
    got = mnnvl_plain_allreduce(local_x, **ws)
    torch.cuda.synchronize(dev)
    ref = mnnvl_plain_allreduce.reference(parts)
    try:
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
        local_err = ""
    except AssertionError as exc:
        local_err = str(exc)
    if any(comm.allgather(local_err)):
        return local_err
    return ""


@pytest.mark.gpu4
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    ("mpi_pool_executor", "cell"),
    [
        pytest.param(cell.spec["world"], cell, id=cell.why)
        for cell in mnnvl_plain_allreduce.CELLS
        if cell.spec["world"] == 4
    ],
    indirect=["mpi_pool_executor"],
)
def test_mnnvl_plain_allreduce_multirank_cells_gpu4(mpi_pool_executor, cell: Cell) -> None:
    world = mpi_pool_executor.num_workers
    reports = list(mpi_pool_executor.map(_rank_run_mnnvl_plain, [cell.spec] * world))
    if any(msg.startswith("SKIP:") for msg in reports):
        pytest.skip(next(msg for msg in reports if msg.startswith("SKIP:")))
    failed = [f"rank {r}: {msg}" for r, msg in enumerate(reports) if msg]
    assert not failed, "\n".join(failed)
