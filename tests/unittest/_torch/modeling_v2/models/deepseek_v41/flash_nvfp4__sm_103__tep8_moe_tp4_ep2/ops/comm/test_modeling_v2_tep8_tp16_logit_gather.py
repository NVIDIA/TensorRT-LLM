# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 multicast logit gather on a real 16-rank MNNVL group, bit for bit against every rank's shard at its
vocabulary shard: eager, and in CUDA-graph replays with each rank arriving late by its own delay.

Run 16 ranks, four per tray: `srun -N 4 --ntasks-per-node 4 --mpi pmix python -m pytest <this file>`."""

import functools
import importlib
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

TARGET = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2"
_OP = importlib.import_module(f"{TARGET}.ops.comm.tp16_logit_gather")
_KERNEL = importlib.import_module(f"{TARGET}.kernels.tp16_logit_gather")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or MPI.COMM_WORLD.Get_size() != 16,
    reason="SM103, an MPI job of 16 ranks, four per tray",
)


@functools.cache
def _gather():
    """This rank's gather, prepared once, collectively, for every cell."""
    rank = MPI.COMM_WORLD.Get_rank()
    gpn = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpn)
    mapping = Mapping(world_size=16, tp_size=16, rank=rank, gpus_per_node=gpn)
    assert mapping.is_multi_node(), "a group over trays"
    gather = _KERNEL.prepare_tp16_logit_gather(mapping, _KERNEL.logical_shard(rank))
    assert gather is not None, "every rank takes the multicast gather"
    return gather


def _shard(rows: int, seed: int) -> torch.Tensor:
    """Random BF16 bits: NaNs, infinities and both signed zeros included."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    bits = torch.randint(-(2**15), 2**15, (rows, _KERNEL.WIDTH), generator=g, device="cuda")
    bits[:, 0], bits[:, 1] = 0, -(2**15)
    return bits.to(torch.int16).view(torch.bfloat16)


def _check(gather, shard: torch.Tensor, out: torch.Tensor) -> None:
    parts = MPI.COMM_WORLD.allgather(shard.view(torch.int16).cpu())
    gather.reference_inputs = [p.cuda().view(torch.bfloat16) for p in parts]
    want = _OP.tp16_logit_gather.reference(gather, shard)
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize(
    "cell", _OP.Tp16LogitGatherOp.CELLS, ids=[c.why[:40] for c in _OP.Tp16LogitGatherOp.CELLS]
)
def test_tp16_logit_gather_cells(cell):
    """Each cell's gather against the rank-order shards at their vocabulary shards, bit for bit."""
    rows = cell.spec["rows"]
    assert cell.spec["world"] == MPI.COMM_WORLD.Get_size()
    rank = MPI.COMM_WORLD.Get_rank()
    seed = cell.seed_base()
    op = _OP.tp16_logit_gather
    try:
        gather = _gather()
        # Three calls: both slots, then the first slot again under the next tag
        for step in range(3):
            shard = _shard(rows, seed + 100 * step + rank)
            _check(gather, shard, op(gather, shard))
        shard = _shard(rows, seed + rank)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(gather, shard)
        for step in range(8):
            shard.copy_(_shard(rows, seed + 1000 * (step + 1) + rank))
            torch.cuda.synchronize()
            MPI.COMM_WORLD.Barrier()
            torch.cuda._sleep(((rank * 7 + step * 5) % 16) * 4000)  # up to ~60 us of skew
            graph.replay()
            torch.cuda.synchronize()
            _check(gather, shard, out)
    except Exception:
        traceback.print_exc()
        raise
