# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP ModelCore's vocab-parallel LM head (`spec.lmhead_tp`) on four ranks of one tray.

Every rank runs the collective setup on the same [200064, 6144] head, then the node-local path (push, barrier, shard
GEMM, barrier, pull) with its own rows, at a few served row counts: eagerly, with the per-position pull the DSpark
drafter block arms, and replayed from a CUDA graph on new rows. Each rank's fp32 logits must equal
`F.linear(x, w).float()` on the full head bit for bit.

Needs 4 visible SM103 GPUs of one tray; runs under the repo's `mpi_pool_executor` fixture.
"""

import os
import pickle
import socket
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        lmhead_tp,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

WORLD = 4
VOCAB, HIDDEN = 200064, 6144
#: Row counts per rank: one row (the full GEMM's split-K configuration), the target verify head of one request
#: (8 rows) and the largest, MCAP.
ROWS = (1, 8, lmhead_tp.MCAP)
#: Requests x positions of the per-position pull case.
POSITIONS = 7
PULL_ROWS = 8 * POSITIONS

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < WORLD
        or torch.cuda.get_device_capability() != (10, 3),
        reason="needs 4 SM103 GPUs",
    ),
]


def _rows(rank: int, m: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(1000 * salt + 10 * m + rank)
    return torch.randn(m, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)


def _exact(got: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> bool:
    ref = torch.nn.functional.linear(x, w).float()
    return got.shape == ref.shape and torch.equal(got.view(torch.int32), ref.view(torch.int32))


def _rank_body(world: int, port: int):
    import tensorrt_llm

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    failures = []
    try:
        from types import SimpleNamespace

        import torch.distributed as dist

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(
            "nccl",
            init_method="env://",
            world_size=world,
            rank=rank,
            device_id=torch.device("cuda", rank),
        )
        gen = torch.Generator(device="cuda").manual_seed(0)
        w = (0.02 * torch.randn(VOCAB, HIDDEN, generator=gen, device="cuda")).to(torch.bfloat16)
        lm_head = SimpleNamespace(weight=w)
        lmhead_tp.configure(16)
        with torch.inference_mode():
            lmhead_tp.setup(lm_head)
            s = lmhead_tp.node_state()
            if s is None:
                return dict(rank=rank, failures=["the node-local head was not set up"])
            served = [m for m in ROWS if s.ok[m]]
            if served != list(ROWS):
                failures.append(f"row counts not served: {sorted(set(ROWS) - set(served))}")

            # Eager, every rank with its own rows and the same row count (as the captured decode graphs are).
            for m in served:
                x = _rows(rank, m, 0)
                if not _exact(lmhead_tp._run_tp(x, s), x, w):
                    failures.append(f"eager rows={m}")

            # The DSpark drafter block's per-position pull: position k is ready once events[k] completes.
            if not s.ok[PULL_ROWS]:
                failures.append(f"pull row count {PULL_ROWS} not served")
            else:
                x = _rows(rank, PULL_ROWS, 1)
                lmhead_tp._POS_PULL[0] = POSITIONS
                try:
                    out = lmhead_tp._run_tp(x, s)
                finally:
                    lmhead_tp._POS_PULL[0] = 0
                events = lmhead_tp.take_pending(out) or ()
                for ev in events:
                    torch.cuda.current_stream().wait_event(ev)
                if len(events) != POSITIONS or not _exact(out, x, w):
                    failures.append(f"pull by position rows={PULL_ROWS} ({len(events)} events)")

            # Captured once, replayed on new rows.
            m = 8
            if s.ok[m]:
                static = _rows(rank, m, 2)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    lmhead_tp._run_tp(static, s)
                torch.cuda.current_stream().wait_stream(side)
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = lmhead_tp._run_tp(static, s)
                for replay in range(3):
                    static.copy_(_rows(rank, m, 3 + replay))
                    graph.replay()
                    if not _exact(captured, static, w):
                        failures.append(f"graph replay {replay} rows={m}")
            torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # report every rank's failure to the test process instead of hanging the pool
        failures.append(traceback.format_exc())
    return dict(rank=rank, failures=failures)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_vocab_parallel_head_matches_replicated_head(mpi_pool_executor):
    world = mpi_pool_executor.num_workers
    port = _free_port()
    results = list(mpi_pool_executor.map(_rank_body, *zip(*[(world, port)] * world)))
    assert sorted(r["rank"] for r in results) == list(range(world))
    for r in results:
        assert not r["failures"], f"rank {r['rank']}: {r['failures']}"
