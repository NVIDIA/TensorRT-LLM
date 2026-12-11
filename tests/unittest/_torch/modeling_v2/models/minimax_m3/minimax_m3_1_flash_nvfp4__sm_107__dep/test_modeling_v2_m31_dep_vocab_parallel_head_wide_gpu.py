# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multi-node vocab-parallel head (``ops/vocab_parallel_head_wide``) over its CELLS: each cell's group of 8 or 16
ranks (2 or 4 nodes of 4 ranks, fabric memory), eager and replayed from a CUDA graph. BF16 cells are bit for bit
``F.linear``; the MXFP8 cell is bit for bit the node-local head's MXFP8 verify path (``ops/vocab_parallel_head``).

The cells need whole nodes of 4 ranks over a multi-node NVLink domain, so no single-node stage can run them. Launch
one pytest process a rank (rank-major over nodes) with the torch.distributed environment set, e.g.::

    srun -N4 --ntasks-per-node=4 --export=ALL,MASTER_ADDR=<first node>,MASTER_PORT=29511 \\
        python -m pytest test_modeling_v2_m31_dep_vocab_parallel_head_wide_gpu.py

A cell whose group does not divide the launched world is skipped on every rank (2 nodes run the 8-rank cell, 4 nodes
run all three).
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    vocab_parallel_head as vph,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    vocab_parallel_head_wide as vpw,
)

_CELLS = vpw.M31WideVocabParallelHead.CELLS


def _env_int(*names):
    for n in names:
        if os.environ.get(n) is not None:
            return int(os.environ[n])
    return None


_WORLD = _env_int("WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE")
_RANK = _env_int("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK")
_LOCAL = _env_int("LOCAL_RANK", "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or _WORLD is None
    or _WORLD < 8
    or "MASTER_ADDR" not in os.environ,
    reason="needs a multi-node launch of at least 8 ranks (2 nodes of 4) with MASTER_ADDR / MASTER_PORT set",
)


@pytest.fixture(scope="module")
def head():
    """The same BF16 head weight on every rank, and the node-local head with its MXFP8 verify copy (the MXFP8 cell's
    reference and the wide MXFP8 set-up's ``mx_ref``)."""
    torch.cuda.set_device(_LOCAL)
    dev = torch.device("cuda", _LOCAL)
    if not dist.is_initialized():
        dist.init_process_group("cpu:gloo,cuda:nccl", rank=_RANK, world_size=_WORLD, device_id=dev)
    g = torch.Generator(device="cpu").manual_seed(0)
    w = torch.nn.Parameter((torch.randn(4160, 512, generator=g) * 0.05).to(torch.bfloat16).to(dev))
    ref = lambda x: F.linear(x, w).detach()  # noqa: E731
    mx, text = vph.setup(w, ref, 32, mx_copy=True, preq=True)
    assert mx is not None and all(mx.ok[1:]), text
    yield dev, w, ref, mx
    dist.barrier()


def _graphed(fn):
    """``fn()`` eager (on a side stream, as capture warm-up) and replayed from a CUDA graph: (eager, replayed)."""
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        eager = fn().clone()
    torch.cuda.current_stream().wait_stream(st)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = fn()
    o.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    return eager, o


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why for c in _CELLS])
def test_wide_vocab_parallel_head_cells(cell, head):
    c = cell.spec
    group, rows, mxfp8 = c["group"], c["rows"], c.get("mxfp8", False)
    if _WORLD % group:
        pytest.skip(f"world {_WORLD} is not a multiple of the cell's group {group}")
    dev, w, ref, mx = head
    h, text = vpw.setup(
        w, ref, rows, group=group, selftest_rows=(1, rows), mx_ref=mx if mxfp8 else None
    )
    assert h is not None, text
    assert h.takes_mxfp8(rows) if mxfp8 else h.takes(rows), (cell.why, text)
    op = vpw.m31_wide_vocab_parallel_head
    gen = torch.Generator(device=dev).manual_seed(53 + _RANK)
    with torch.inference_mode():
        x = vph._adversarial("randn" if mxfp8 else "heavy", rows, w.shape[1], gen, dev)
        eager, o = _graphed(lambda: op(x, w, h, mxfp8=mxfp8))
        assert torch.equal(o.view(torch.int16), eager.view(torch.int16)), cell.why
        if mxfp8:
            _, want = _graphed(lambda: vph.m31_vocab_parallel_head(x, w, mx, slot=1, mxfp8=True))
        else:
            want = op.reference(x, w, h).detach()
        assert torch.equal(o.view(torch.int16), want.view(torch.int16)), cell.why
    dist.barrier()
