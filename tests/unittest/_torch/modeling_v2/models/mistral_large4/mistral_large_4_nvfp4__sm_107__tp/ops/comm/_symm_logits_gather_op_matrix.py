# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the sm_107 tp target's `symm_logits_gather_softcap`.

Not a pytest module; the collected entry point is `test_modeling_v2_symm_logits_gather.py`.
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
from typing import Any, Dict

import torch
import torch.distributed as dist

_WORKER_FLAG = "--rank-worker"
_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 600
MPI_DEADLINE_S = 600
WORLD_SIZE = 4
MPI_WORLD_SIZES = (8, 16)
ROWS = 64
TARGET_SLOT, DRAFT_SLOT = 0, 1
DRAWS = 2
GRAPH_REPLAYS = 5

op: Any = None
build_workspace: Any = None
RANK = 0
WORLD = 1
WORKSPACES: Dict[int, Any] = {}


def _logits(rows: int, shard: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed * 1009 + RANK)
    return (torch.randn(rows, shard, device="cuda", generator=gen) * 20).to(torch.bfloat16)


def _with_every_finite_bf16(local: torch.Tensor) -> torch.Tensor:
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda").to(torch.int16)
    values = bits.view(torch.bfloat16)
    values = values[values.isfinite()]
    flat = local.view(-1)
    n = min(flat.numel(), values.numel())
    flat[:n] = torch.roll(values, RANK * 997)[:n]
    return local


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    assert out.dtype == ref.dtype == torch.float32, (where, out.dtype, ref.dtype)
    assert out.shape == ref.shape, (where, out.shape, ref.shape)
    differ = out.view(torch.int32) != ref.view(torch.int32)
    assert not differ.any(), f"{where}: {int(differ.sum())} of {out.numel()} values differ"


def _mine():
    return [cell for cell in op.CELLS if cell.spec["world"] == WORLD]


def check_every_cell_against_the_reference() -> None:
    for cell in _mine():
        spec = cell.spec
        ws = WORKSPACES[spec["shard"]]
        for slot in (TARGET_SLOT, DRAFT_SLOT):
            for draw in range(DRAWS):
                local = _logits(spec["rows"], spec["shard"], cell.seed_base() + 2 * draw + slot)
                if draw == 0:
                    _with_every_finite_bf16(local)
                op.is_valid(local, ws, slot, spec["cap"])
                out = op(local, ws, slot, spec["cap"])
                ref = op.reference(local, ws, slot, spec["cap"])
                _assert_bitwise(out, ref, f"{cell.why}, slot {slot}, draw {draw}")


def check_graph_replays_both_slots() -> None:
    shard = _mine()[0].spec["shard"]
    cap = _mine()[0].spec["cap"]
    ws = WORKSPACES[shard]
    target = torch.zeros(16, shard, dtype=torch.bfloat16, device="cuda")
    draft = torch.zeros(12, shard, dtype=torch.bfloat16, device="cuda")
    op(target, ws, TARGET_SLOT, cap)
    op(draft, ws, DRAFT_SLOT, cap)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        target_out = op(target, ws, TARGET_SLOT, cap)
        draft_out = op(draft, ws, DRAFT_SLOT, cap)
    dist.barrier()
    for replay in range(GRAPH_REPLAYS):
        target.copy_(_logits(16, shard, 900 + 2 * replay))
        draft.copy_(_logits(12, shard, 901 + 2 * replay))
        graph.replay()
        _assert_bitwise(target_out, op.reference(target, ws, TARGET_SLOT, cap), f"replay {replay}")
        _assert_bitwise(draft_out, op.reference(draft, ws, DRAFT_SLOT, cap), f"replay {replay}")


CHECKS = (
    check_every_cell_against_the_reference,
    check_graph_replays_both_slots,
)


def _run_one_rank(mpi: bool) -> int:
    global RANK, WORLD, op, build_workspace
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

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.comm import (  # noqa: E501
        symm_logits_gather,
    )

    RANK, WORLD = rank, world
    expected_worlds = MPI_WORLD_SIZES if mpi else (WORLD_SIZE,)
    assert WORLD in expected_worlds, f"expected world in {expected_worlds}, got {WORLD}"
    op = symm_logits_gather.symm_logits_gather_softcap
    build_workspace = symm_logits_gather.build_workspace
    _lamport.ensure_process_group(rank, world)
    assert dist.is_initialized() and dist.get_world_size() == world
    mine = _mine()
    assert mine, f"SymmLogitsGatherSoftcap.CELLS has no entries for world={WORLD}"
    for shard in sorted({cell.spec["shard"] for cell in mine}):
        WORKSPACES[shard] = build_workspace(ROWS, shard, rank, world)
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
    assert visible, "set CUDA_VISIBLE_DEVICES to the devices this run owns, e.g. 0,1,2,3"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size == WORLD_SIZE, f"need {WORLD_SIZE} devices, got {world_size}"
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
    children = [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
            env=dict(env, RANK=str(r)),
            start_new_session=True,
        )
        for r in range(world_size)
    ]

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
