# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the catalog gather and reduce-scatter pair on four ranks with c10d and MPI."""

import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

DEADLINE_S = 1200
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

    def call(self, op: Callable, x: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
        return op(x, sizes, self.group, process_group=self.process_group)


def assert_exact(actual: torch.Tensor, expected: torch.Tensor, where: str) -> None:
    torch.testing.assert_close(
        actual, expected, atol=0, rtol=0, msg=lambda detail: f"{where}: {detail}"
    )


def _check_bf16_reduction(rank: Rank, scatter: Callable) -> None:
    def chunk(src: int, dest: int, rows: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cuda").manual_seed((seed * 977 + src) * 131 + dest + 1)
        return torch.randn(
            (rows, HIDDEN), generator=gen, device="cuda", dtype=torch.float32
        ).bfloat16()

    def input_for(rows: int, seed: int) -> torch.Tensor:
        return torch.cat([chunk(rank.index, d, rows, seed) for d in rank.group])

    for rows in (1, 16, 2048, 32768):
        seed = 8000 + rows
        x = input_for(rows, seed)
        out = scatter(x).clone()
        for _ in range(3 if rows <= 2048 else 1):
            assert_exact(scatter(x), out, f"repeat at {rows} rows")

        exact = torch.zeros((rows, HIDDEN), device="cuda", dtype=torch.float32)
        abs_sum = torch.zeros_like(exact)
        for src in rank.group:
            contribution = chunk(src, rank.index, rows, seed).float()
            exact += contribution
            abs_sum += contribution.abs()
            del contribution
        # Sequential sums in bf16 can differ from rounding the fp32 sum once.
        error = out.float() - exact
        assert (error.abs() <= (WORLD - 1) * 2.0**-8 * abs_sum).all(), rows
        rel_l2 = error.norm() / exact.norm()
        cosine = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), exact.reshape(-1), dim=0
        )
        assert rel_l2 < 5e-3 and cosine > 0.99999, (rows, rel_l2, cosine)
        del x, out, exact, abs_sum, error
        rank.barrier()


def _check_round_trip(rank: Rank, gather: Callable, scatter: Callable) -> None:
    """Capture the pair used for each MoE layer, with different contributions on each rank."""
    from _collective_graphs import CollectiveGraphs, warm_up
    from _collective_inputs import scatter_block

    def make_input(rows: int, seed: int) -> torch.Tensor:
        return scatter_block(rank.index, 0, rows, seed, torch.bfloat16, (HIDDEN,), amp=7)

    def step(x: torch.Tensor) -> torch.Tensor:
        return scatter(gather(x) * ((rank.index + 1) / WORLD))

    def reference(rows: int, seed: int) -> torch.Tensor:
        # Small multiples of 1/8 keep every intermediate exactly representable in BF16.
        return make_input(rows, seed) * (sum(range(1, WORLD + 1)) / WORLD)

    # c10d supports cold capture. The MPI communicator needs one eager call.
    x = make_input(16, 100)
    if rank.process_group is None:
        warm_up(lambda: step(x), rank.barrier, reps=1)
    rank.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(x)
    x.copy_(make_input(16, 600))
    torch.cuda.synchronize()
    rank.barrier()
    graph.replay()
    assert_exact(captured, step(x), "fresh replay vs eager")
    assert_exact(captured, reference(16, 600), "fresh replay vs reference")

    rank.barrier()
    graphs = CollectiveGraphs(
        BATCH_SIZES,
        MOE_LAYERS,
        21000,
        make_input=make_input,
        collective=step,
        output_shape=lambda rows: (rows, HIDDEN),
        reference=reference,
        barrier=rank.barrier,
    )
    graphs.check_orders(310000, all_orders=True)

    # Interleave replay with eager, padded prefills and check the inactive rows.
    host = dist.new_group(backend="gloo") if rank.process_group is not None else None
    for i, rows in enumerate(reversed(BATCH_SIZES)):
        counts = [1, 4, 13, 16] if i == 0 else [3, 8, 5, 2]
        if i == 1:
            counts = [2048, 8192, 1, 32768]
        count = counts[rank.index]
        if host is not None:
            observed = [None] * WORLD
            dist.all_gather_object(observed, count, group=host)
            assert observed == counts
        x = make_input(count, 10500 + i)
        padded = torch.nn.functional.pad(x, (0, 0, 0, max(counts) - count))
        out = step(padded)
        assert_exact(out[:count], reference(count, 10500 + i), "padded MoE round trip")
        assert out[count:].count_nonzero().item() == 0
        graphs.replay_checked(rows, 511000 + i * 1000, f"after eager prefill {i}")
        rank.barrier()


def _checks(rank: Rank) -> None:
    from _allgather_op_matrix import _target_cells as gather_cells
    from _collective_inputs import gather_payload, scatter_block, scatter_input
    from _reducescatter_op_matrix import _target_cells as scatter_cells
    from _validating import validating

    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
    from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter

    def gather(x: torch.Tensor) -> torch.Tensor:
        return rank.call(allgather, x)

    def scatter(x: torch.Tensor) -> torch.Tensor:
        return rank.call(reducescatter, x)

    _check_round_trip(rank, gather, scatter)
    _check_bf16_reduction(rank, scatter)
    if rank.process_group is not None:
        # The individual catalog matrices cover c10d. Include an empty rank here.
        sizes = [0, 3, 6, 9]
        inputs = [
            gather_payload(r, n, 610000, torch.bfloat16, (HIDDEN,)) for r, n in enumerate(sizes)
        ]
        assert_exact(
            rank.call(allgather, inputs[rank.index], sizes),
            allgather.reference(inputs),
            "ragged prefill",
        )
        return

    # Exercise the same cells through the MPI communicator.
    target = "mistral_large4/mistral_large_4_nvfp4__sm_10x__default"
    with validating(allgather, reducescatter):
        for cell in gather_cells()[target]:
            spec = cell.spec
            args = spec["rows"], cell.seed_base() % 1_000_000, spec["dtype"], spec["trailing"]
            inputs = [gather_payload(r, *args) for r in rank.group]
            assert_exact(gather(inputs[rank.index]), allgather.reference(inputs), cell.why)
            del inputs
        for cell in scatter_cells()[target]:
            spec = cell.spec
            rows = spec["rows_per_rank"]
            args = cell.seed_base() % 1_000_000, spec["dtype"], spec["trailing"]
            x = scatter_input(rank.index, [rows] * WORLD, *args)
            parts = [scatter_block(r, rank.index, rows, *args) for r in rank.group]
            assert_exact(scatter(x), reducescatter.reference(parts), cell.why)
            del x, parts


def _worker(*, mpi: bool, device: int | None = None) -> None:
    if mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        index, world = comm.Get_rank(), comm.Get_size()
        torch.cuda.set_device(index)
        rank = Rank(index, list(range(world)), None, comm.Barrier)
    else:
        comm = None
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
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        _checks(rank)
        torch.cuda.synchronize()
        rank.barrier()
        print(f"[{'mpi' if mpi else 'pg'} rank {index}] passed", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        if comm is not None:
            comm.Abort(13)
        os._exit(13)
    if not mpi:
        # NCCL teardown can hang after collectives have been captured in graphs.
        os._exit(0)


def _launch() -> None:
    import _rank_job

    if "--rank-worker" in sys.argv:
        return _worker(mpi=False)
    if "--mpi-rank-worker" in sys.argv:
        return _worker(mpi=True)
    if "--srun" in sys.argv:
        return _worker(mpi=False, device=_rank_job.adopt_srun_env())

    deadline = time.monotonic() + DEADLINE_S
    _rank_job.spawn_pg(__file__, DEADLINE_S, world_size=WORLD)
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
        str(Path(__file__).resolve()),
        "--mpi-rank-worker",
    ]
    worker = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        code = worker.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        raise AssertionError(f"ML4 MPI matrix exceeded the {DEADLINE_S}s deadline") from None
    finally:
        if worker.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait()
    assert code == 0, f"ML4 MPI matrix exited {code}"


if __name__ == "__main__":
    _launch()
