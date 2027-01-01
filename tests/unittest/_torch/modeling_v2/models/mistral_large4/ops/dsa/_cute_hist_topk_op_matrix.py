# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank GPU certification matrix for ML4 SM103 ISS `cute_hist_topk` (exact global Top-2048).

Exercises every distributed ``CuteHistTopk.CELLS`` entry (``group_size=8``) over a real MNNVL
multicast workspace (``mc_ptr != 0``, no length clamping) against the global multi-rank
``cute_hist_topk.reference``.

Not a pytest module; the collected entry point is `test_modeling_v2_cute_hist_topk_op_matrix.py`.
Only torch and the standard library are imported at module scope.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

_WORKER_FLAG = "--rank-worker"
_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 1200
MPI_DEADLINE_S = 1200
WORLD_SIZE = 8
WORLD_SIZES = (4, 8)
MPI_WORLD_SIZES = (4, 8)

op: Any = None
canonical_rows: Any = None
shard_size: Any = None
shard_capacity: Any = None
default_l_thresh: Any = None
validating: Any = None
WORKSPACE: Any = None
RANK = 0
WORLD = 1


def _assert_same_on_every_rank(t: torch.Tensor, where: str) -> None:
    lo, hi = t.clone(), t.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    assert torch.equal(lo, hi), f"{where}: ranks produced different outputs"


def _build_sharded_logits(
    kv_lens: tuple[int, ...],
    next_n: int,
    pattern: str,
    l_thresh: int,
    seed: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build deterministic full logits on every rank and slice each rank's exact ISS shard."""
    max_len = max(kv_lens)
    max_bypass = max((v for v in kv_lens if v <= l_thresh), default=0)
    width = max(shard_capacity(max_len, WORLD), max_bypass)
    rows = len(kv_lens) * next_n
    shards = [
        torch.full((rows, width), float("nan"), dtype=torch.float32, device="cuda")
        for _ in range(WORLD)
    ]
    for b, kv_len in enumerate(kv_lens):
        gen = torch.Generator(device="cuda").manual_seed(seed * 131 + b * 17 + 1)
        full_b = torch.randn((next_n, kv_len), dtype=torch.float32, device="cuda", generator=gen)
        if pattern == "ties":
            full_b = (full_b * 4.0).round() / 4.0
        r0, r1 = b * next_n, (b + 1) * next_n
        if kv_len > l_thresh:
            size = shard_size(kv_len, WORLD)
            for r in range(WORLD):
                n = min(max(kv_len - r * size, 0), size)
                if n > 0:
                    shards[r][r0:r1, :n] = full_b[:, r * size : r * size + n]
        else:
            for r in range(WORLD):
                shards[r][r0:r1, :kv_len] = full_b
    return shards, torch.tensor(kv_lens, dtype=torch.int32, device="cuda")


def _mine():
    exact = [c for c in op.CELLS if c.spec["group_size"] == WORLD]
    if exact:
        return exact
    if WORLD == 4:
        return [c for c in op.CELLS if c.spec["group_size"] > 1]
    return []


def check_distributed_iss_cells() -> None:
    mine = _mine()
    assert mine, f"no CuteHistTopk.CELLS entry for group_size={WORLD}"
    assert WORKSPACE.mc_ptr != 0, (
        "distributed ISS test requires active MNNVL multicast (mc_ptr != 0)"
    )
    l_thresh = default_l_thresh(WORLD)
    for cell in mine:
        spec = cell.spec
        kv_lens_tuple = tuple(int(v) for v in spec["kv_lens"])
        next_n = int(spec["next_n"])
        pattern = str(spec["pattern"])
        shards, kv_lens = _build_sharded_logits(
            kv_lens_tuple, next_n, pattern, l_thresh, cell.seed_base()
        )
        rows = len(kv_lens_tuple) * next_n
        out = torch.full((rows, 2048), -7, dtype=torch.int32, device="cuda")
        with validating(op):
            got = op(shards[RANK], kv_lens, out, WORKSPACE, next_n=next_n, l_thresh=l_thresh)
        torch.cuda.synchronize()
        assert got is out
        _assert_same_on_every_rank(out, cell.why)
        expected = op.reference(
            shards, kv_lens, out, next_n=next_n, group_size=WORLD, l_thresh=l_thresh
        )
        assert torch.equal(canonical_rows(out), expected), (
            f"{cell.why}: global exact top-2048 mismatch on rank {RANK}"
        )


CHECKS = (check_distributed_iss_cells,)


def _run_one_rank(mpi: bool) -> int:
    global \
        RANK, \
        WORLD, \
        WORKSPACE, \
        op, \
        canonical_rows, \
        shard_size, \
        shard_capacity, \
        default_l_thresh, \
        validating
    if mpi:
        faulthandler.dump_traceback_later(MPI_DEADLINE_S, exit=True)
        for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
            os.environ.pop(key, None)
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank, world = comm.Get_rank(), comm.Get_size()
        local = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    else:
        os.environ.setdefault("TLLM_DISABLE_MPI", "1")
        rank = local = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local)

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from _validating import validating as _validating

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dsa import cute_hist_topk as mod

    RANK, WORLD = rank, world
    expected_worlds = MPI_WORLD_SIZES if mpi else WORLD_SIZES
    assert WORLD in expected_worlds, f"expected world in {expected_worlds}, got {WORLD}"
    op = mod.cute_hist_topk
    canonical_rows = mod.canonical_rows
    shard_size = mod.shard_size
    shard_capacity = mod.shard_capacity
    default_l_thresh = mod.default_l_thresh
    validating = _validating

    _lamport.ensure_process_group(rank, world)
    assert dist.is_initialized() and dist.get_world_size() == world
    WORKSPACE = mod.build_hist_topk_workspace(rank, world, next_n_variants=(4,))
    assert WORKSPACE is not None, f"build_hist_topk_workspace returned None on rank {rank}/{world}"
    torch.cuda.synchronize()

    for check in CHECKS:
        try:
            check()
        except BaseException:
            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    if mpi:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()
        comm.Barrier()
        MPI.Finalize()
    os._exit(0)


def _spawn_ranks() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to 4 or 8 SM103 devices"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size in WORLD_SIZES, f"need world size in {WORLD_SIZES}, got {world_size}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
    )
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children: list[subprocess.Popen] = []

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    deadline = time.monotonic() + DEADLINE_S
    live = set(range(world_size))
    failure = None
    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
                    env=dict(env, RANK=str(r)),
                    start_new_session=True,
                )
            )
        while live and failure is None:
            if time.monotonic() > deadline:
                failure = f"did not finish in {DEADLINE_S}s (wedged)"
                break
            for r in sorted(live):
                code = children[r].poll()
                if code is None:
                    continue
                live.discard(r)
                if code != 0:
                    failure = f"rank {r} exited {code}"
                    break
            time.sleep(0.5)
    except BaseException:
        _kill_all()
        raise
    if failure is not None:
        _kill_all()
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


if __name__ == "__main__":
    if _MPI_WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank(mpi=True))
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank(mpi=False))
    _spawn_ranks()
    print("OK")
