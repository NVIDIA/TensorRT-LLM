# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certification matrix for the FP8 target's `lamport_tp_sum__tp_sum` under mpirun on 4 ranks:
every sum is bitwise the MNNVL one-shot op's (the sum it replaces) and the fp32 rank-order sum
rounded once, eagerly, graph-replayed and over a decode step's interleaved sequence of row
counts; the build's own check passes; nothing compiles after the build."""

import argparse
import functools
import os
import sys
from pathlib import Path
from typing import Any

import torch

_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 900
CERTIFIED_WORLDS = (4,)

#: tests/unittest/_torch/modeling_v2: `_validating` and the shared `comm/` helpers.
_MODELING_V2_TESTS = Path(__file__).resolve().parents[4]

# Bound inside the rank body: module scope imports only torch and the standard library, since
# `_rank_job` executes it to read `DEADLINE_S`.
entry: Any = None
mnnvl_entry: Any = None
validating: Any = None
MPI_RANK: Any = None
RANK = 0
WORLD = 1
LAMPORT: dict = {}
MNNVL: dict = {}

#: Row counts a captured `tp_sum` meets at Qwen4-35B-A3B tp4: draft steps of 1..8 requests and
#: MTP-3 verify steps of 1..8 requests (4..32 rows).
GRAPH_ROWS = (1, 2, 3, 4, 8, 12, 16, 24, 32)


def _payload(rank: int, rows: int, hidden: int, seed: int) -> torch.Tensor:
    """One rank's partial: every rank can regenerate every other rank's from the seed."""
    return entry.check_partial(rows, hidden, rank, seed, torch.device("cuda"))


def _reference(rows: int, hidden: int, seed: int) -> torch.Tensor:
    return entry.reference([_payload(r, rows, hidden, seed) for r in range(WORLD)])


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def _ops(hidden: int):
    return LAMPORT[hidden], functools.partial(mnnvl_entry.mnnvl_tp_sum, **MNNVL[hidden])


def check_build_self_check() -> None:
    """The check the target runs at load, over every row count each build serves."""
    for hidden, lam in LAMPORT.items():
        _, mnnvl = _ops(hidden)
        diffs = entry.self_check(lam, mnnvl, MPI_RANK.mapping)
        assert not any(diffs["stock"]) and not any(diffs["reference"]), (hidden, diffs)
        if RANK == 0:
            print(f"[world {WORLD}] hidden {hidden}: self_check over 1..{lam.max_rows} rows clean")
        MPI_RANK.barrier()


def check_certified_cells() -> None:
    cells = [c for c in entry.lamport_tp_sum.CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        hidden, rows = cell.spec["hidden"], cell.spec["rows"]
        lam, mnnvl = _ops(hidden)
        assert rows <= lam.max_rows, (cell.why, lam.max_rows)
        for s in range(3):
            seed = 6000 + 31 * i + 1000 * s
            x = _payload(RANK, rows, hidden, seed)
            with validating(entry.lamport_tp_sum):
                out = entry.lamport_tp_sum(x, lam)
            twin = mnnvl(x)
            ref = _reference(rows, hidden, seed)
            torch.cuda.synchronize()
            assert out.shape == x.shape and out.dtype == x.dtype, (out.shape, out.dtype)
            assert torch.equal(_bits(out), _bits(twin)), f"{cell.why}: not the MNNVL op's bits"
            assert torch.equal(_bits(out), _bits(ref)), f"{cell.why}: not the reference's bits"
            if RANK == 0 and s == 0:
                print(f"[world {WORLD}] {cell.why}: bitwise the MNNVL op and the reference")
            MPI_RANK.barrier()


def check_cuda_graph_replay_matches_eager() -> None:
    """Captured once per row count, refilled and replayed with eager calls of other row counts
    in between (the slot counters move in both): bitwise the eager call and the MNNVL op."""
    hidden = 2048
    lam, mnnvl = _ops(hidden)
    for rows in (r for r in GRAPH_ROWS if r <= lam.max_rows):
        static = _payload(RANK, rows, hidden, 900 + rows)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                entry.lamport_tp_sum(static, lam)
        torch.cuda.current_stream().wait_stream(side)
        MPI_RANK.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = entry.lamport_tp_sum(static, lam)
        MPI_RANK.barrier()
        for step in range(4):
            fresh = _payload(RANK, rows, hidden, 1900 + 10 * rows + step)
            static.copy_(fresh)
            graph.replay()
            other = _payload(RANK, 1 + (rows + step) % lam.max_rows, hidden, 77 + step)
            between = entry.lamport_tp_sum(other, lam)
            eager = entry.lamport_tp_sum(fresh, lam)
            twin = mnnvl(fresh)
            torch.cuda.synchronize()
            assert torch.equal(_bits(captured), _bits(eager)), f"{rows} rows step {step}"
            assert torch.equal(_bits(captured), _bits(twin)), f"{rows} rows step {step}: MNNVL"
            assert torch.equal(_bits(between), _bits(mnnvl(other))), f"{rows} rows step {step}"
            MPI_RANK.barrier()
        if RANK == 0:
            print(f"[world {WORLD}] captured {rows} rows: replay == eager == MNNVL op", flush=True)
        del graph


def check_decode_step_sequence() -> None:
    """A Qwen4-35B-A3B tp4 MTP-3 decode step's sums in one graph (40 layers x 2 at 4b rows, the
    draft-extend pass's 2 at 4b, two draft passes' 2 at b), b = 1..4 requests, each sum on its own
    input; replayed three times with fresh inputs: every output bitwise the MNNVL op's."""
    hidden = 2048
    lam, mnnvl = _ops(hidden)
    for b in (1, 2, 3, 4):
        rows = [4 * b] * 82 + [b] * 4
        inputs = [_payload(RANK, r, hidden, 50 * b + i) for i, r in enumerate(rows)]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            [entry.lamport_tp_sum(x, lam) for x in inputs]
        torch.cuda.current_stream().wait_stream(side)
        MPI_RANK.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [entry.lamport_tp_sum(x, lam) for x in inputs]
        MPI_RANK.barrier()
        for trial in range(3):
            for i, x in enumerate(inputs):
                x.copy_(_payload(RANK, x.shape[0], hidden, 7000 + 1000 * trial + 100 * b + i))
            graph.replay()
            torch.cuda.synchronize()
            bad = [
                i
                for i, (x, o) in enumerate(zip(inputs, outs))
                if not torch.equal(_bits(o), _bits(mnnvl(x)))
            ]
            assert not bad, f"{b} requests trial {trial}: sums {bad} differ from the MNNVL op"
            MPI_RANK.barrier()
        if RANK == 0:
            print(f"[world {WORLD}] decode step of {b} request(s): 86 sums bitwise the MNNVL op")
        del graph


def check_nothing_compiles_after_build() -> None:
    assert len(entry._COMPILED) == len(LAMPORT), entry._COMPILED.keys()


CHECKS = (
    check_build_self_check,
    check_certified_cells,
    check_cuda_graph_replay_matches_eager,
    check_decode_step_sequence,
    check_nothing_compiles_after_build,
)


def _run_one_mpi_rank() -> int:
    global entry, mnnvl_entry, validating, MPI_RANK, RANK, WORLD
    os.environ.pop("TLLM_DISABLE_MPI", None)
    sys.path.insert(0, str(_MODELING_V2_TESTS))
    sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
    import _lockstep
    from _validating import validating as _validating_cm

    MPI_RANK = _lockstep.Rank(_lockstep.parse_args(sys.argv[1:]))
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        lamport_tp_sum__tp_sum as _entry,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        mnnvl_allreduce__tp_sum as _mnnvl_entry,
    )

    entry, mnnvl_entry, validating = _entry, _mnnvl_entry, _validating_cm
    RANK, WORLD = MPI_RANK.rank, MPI_RANK.world
    assert WORLD in CERTIFIED_WORLDS, WORLD
    hiddens = sorted({c.spec["hidden"] for c in entry.lamport_tp_sum.CELLS})
    mnnvl_ws = mnnvl_entry.mnnvl_workspace_args(MPI_RANK.mapping, 32, max(hiddens), torch.bfloat16)
    for hidden in hiddens:
        MNNVL[hidden] = mnnvl_ws
        LAMPORT[hidden] = entry.build(MPI_RANK.mapping, hidden, get_env_enable_pdl())

    code = _lockstep.run_checks(MPI_RANK, list(CHECKS))
    torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    MPI_RANK.MPI.Finalize()
    os._exit(code)


if __name__ == "__main__":
    if _MPI_WORKER_FLAG in sys.argv:
        sys.exit(_run_one_mpi_rank())
    import _launch  # beside this file

    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=None)
    world_size = parser.parse_args().world_size or len(_launch.visible_devices())
    _launch.mpirun_ranks(
        __file__, world_size, [_MPI_WORKER_FLAG, "--world-size", str(world_size)], DEADLINE_S
    )
    print("OK: MPI session (lamport_tp_sum, 4 ranks)", flush=True)
    print("OK")
