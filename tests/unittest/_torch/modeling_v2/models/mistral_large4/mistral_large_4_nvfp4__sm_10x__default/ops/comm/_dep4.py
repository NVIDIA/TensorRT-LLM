# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank launch and decode graph checks for ML4's two attention-DP collectives."""

import os
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist

# These scripts run by file path in fresh interpreters, outside pytest's import hook.
_TESTS = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(_TESTS / "comm"), str(_TESTS)]
import _rank_job  # noqa: E402
from _collective_graphs import CollectiveGraphs, warm_up  # noqa: E402

HIDDEN = 6144
BATCH_SIZES = (1, 2, 4, 8, 16)
MOE_LAYERS = 71
WORLD = 4


@dataclass
class Rank:
    index: int
    group: list[int]
    process_group: object | None
    barrier: Callable[[], None]

    def call(self, op, x, sizes=None):
        return op(x, sizes, self.group, process_group=self.process_group)


def assert_exact(actual, expected, where):
    torch.testing.assert_close(
        actual, expected, atol=0, rtol=0, msg=lambda detail: f"{where}: {detail}"
    )


def check_fresh_output(make_input, collective, reference):
    rows, seed = 16, 4100
    x = make_input(rows, seed)
    before = x.clone()
    out = collective(x)
    assert out.data_ptr() != x.data_ptr()
    assert_exact(x, before, "input after the collective")
    x.fill_(-7)
    assert_exact(out, reference(rows, seed), "output after input clobber")


def check_first_capture(rank, make_input, collective, reference):
    """c10d supports cold capture; MPI creates its communicator on the first eager call."""
    x = make_input(16, 100)
    if rank.process_group is None:
        warm_up(lambda: collective(x), rank.barrier, reps=1)
    else:
        rank.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = collective(x)
    for seed in (100, 600):
        if seed != 100:
            x.copy_(make_input(16, seed))
            torch.cuda.synchronize()
            rank.barrier()
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(output, reference(16, seed), "first capture")
    rank.barrier()


def check_decode_graphs(rank, make_input, collective, reference, output_shape, eager_step=None):
    def capture(sites, seed):
        return CollectiveGraphs(
            BATCH_SIZES,
            sites,
            seed,
            make_input=make_input,
            collective=collective,
            output_shape=output_shape,
            reference=reference,
            barrier=rank.barrier,
        )

    graphs = capture(1, 11000)
    seed = graphs.check_orders(110000, all_orders=True)
    margin = (reference(16, seed).float() - reference(16, seed - 1000).float()).abs().max().item()
    assert margin > 8.0, f"stale-replay margin {margin}"
    del graphs

    graphs = capture(MOE_LAYERS, 21000)
    graphs.check_orders(310000, all_orders=False)
    del graphs

    if eager_step is not None:
        graphs = capture(1, 41000)
        for i, rows in enumerate(reversed(BATCH_SIZES)):
            eager_step(i)
            graphs.replay_checked(rows, 511000 + i * 1000, f"after-eager@{i}")
            rank.barrier()


def _worker(checks, *, mpi, device=None):
    if mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        index, world = comm.Get_rank(), comm.Get_size()
        torch.cuda.set_device(index)
        rank = Rank(index, list(range(world)), None, comm.Barrier)
    else:
        os.environ.setdefault("TLLM_DISABLE_MPI", "1")
        index, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        device = index if device is None else device
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl", init_method="env://", device_id=torch.device("cuda", device)
        )
        group = dist.distributed_c10d._get_default_group().boxed()
        rank = Rank(index, list(range(world)), group, dist.barrier)
    try:
        assert world == WORLD, f"ML4 dep4 needs {WORLD} ranks, got {world}"
        checks(rank)
        torch.cuda.synchronize()
        rank.barrier()
        print(f"[{'mpi' if mpi else 'pg'} rank {index}] passed", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        if mpi:
            comm.Abort(13)
        os._exit(13)
    if not mpi:
        # NCCL teardown can hang after collectives have been captured in graphs.
        os._exit(0)


def run(launcher, deadline_s, checks):
    if "--rank-worker" in sys.argv:
        return _worker(checks, mpi=False)
    if "--mpi-rank-worker" in sys.argv:
        return _worker(checks, mpi=True)
    if "--srun" in sys.argv:
        return _worker(checks, mpi=False, device=_rank_job.adopt_srun_env())

    deadline = time.monotonic() + deadline_s
    _rank_job.spawn_pg(launcher, deadline_s, world_size=WORLD)
    # The nested MPI job needs its own namespace, independent of the outer Slurm step.
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "TLLM_DISABLE_MPI"
        and not k.startswith(("PMIX_", "PMI_", "OMPI_", "PRTE_", "SLURM_"))
    }
    env["CUDA_VISIBLE_DEVICES"] = _rank_job.visible_devices(WORLD)
    cmd = [
        "mpirun",
        "--allow-run-as-root",
        "--oversubscribe",
        "-n",
        str(WORLD),
        sys.executable,
        str(Path(launcher).resolve()),
        "--mpi-rank-worker",
    ]
    worker = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        code = worker.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid, signal.SIGKILL)
        worker.wait()
        raise AssertionError(f"ML4 MPI matrix exceeded the {deadline_s}s deadline") from None
    assert code == 0, f"ML4 MPI matrix exited {code}"
