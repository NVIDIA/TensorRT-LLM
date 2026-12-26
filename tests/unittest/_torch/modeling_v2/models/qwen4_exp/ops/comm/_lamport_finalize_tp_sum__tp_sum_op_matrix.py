# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certification matrix for the NVFP4 target's `lamport_finalize_tp_sum__tp_sum` under mpirun on 4
ranks: every launch is bitwise `lamport_tp_sum(finalize(...))` (the runner's finalize as
`reference_partial`) and the fp32 rank-order sum of the four finalized partials, eagerly and
graph-replayed, interleaved with plain `lamport_tp_sum` calls over the same slot buffers; the
build's own check passes; nothing compiles after the build."""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import torch

_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 900
CERTIFIED_WORLDS = (4,)
HIDDEN = 2048
TOP_K = 8

_MODELING_V2_TESTS = Path(__file__).resolve().parents[4]

entry: Any = None
lam_entry: Any = None
MPI_RANK: Any = None
RANK = 0
WORLD = 1
STATE: dict = {}


def _operands(rank: int, rows: int, seed: int):
    """One rank's un-finalized MoE output: FC2 rows (row 0 NaN, read only by dropped entries),
    top-k weights and the expanded -> permuted index with about 70 % of entries on other ranks."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed * 977 + rank)
    fc2 = torch.randn((rows * TOP_K + 1, HIDDEN), generator=g, device=dev)
    fc2 *= torch.exp2(torch.randint(-10, 6, fc2.shape, generator=g, device=dev).float())
    fc2 = fc2.to(torch.bfloat16)
    fc2[0] = float("nan")
    order = torch.randperm(rows * TOP_K, generator=g, device=dev).to(torch.int32) + 1
    drop = torch.rand(rows * TOP_K, generator=g, device=dev) < 0.7
    perm = torch.where(drop, torch.full_like(order, -1), order).contiguous()
    w = torch.rand((rows, TOP_K), generator=g, device=dev).to(torch.bfloat16).contiguous()
    return fc2, w, perm


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def _want(rows: int, seed: int) -> torch.Tensor:
    parts = [entry.reference_partial(*_operands(r, rows, seed)) for r in range(WORLD)]
    return lam_entry.reference(parts)


def check_build_self_check() -> None:
    diffs = entry.self_check(STATE["fin"], MPI_RANK.mapping)
    assert not any(diffs), diffs
    if RANK == 0:
        print(f"[world {WORLD}] self_check over 1..{STATE['fin'].max_rows} rows clean", flush=True)
    MPI_RANK.barrier()


def check_eager_rows() -> None:
    fin, lam = STATE["fin"], STATE["lam"]
    for rows in range(1, fin.max_rows + 1):
        fc2, w, perm = _operands(RANK, rows, 100 + rows)
        assert fin.takes(fc2, w, perm)
        got = entry.lamport_finalize_tp_sum(fc2, w, perm, fin)
        two = lam_entry.lamport_tp_sum(entry.reference_partial(fc2, w, perm), lam)
        torch.cuda.synchronize()
        assert torch.equal(_bits(got), _bits(two)), f"{rows} rows: not finalize + lamport_tp_sum"
        assert torch.equal(_bits(got), _bits(_want(rows, 100 + rows))), f"{rows} rows: reference"
        MPI_RANK.barrier()
    if RANK == 0:
        print(f"[world {WORLD}] 1..{fin.max_rows} rows: bitwise finalize + lamport_tp_sum")


def check_cuda_graph_interleaved() -> None:
    """One graph of a decode step's MoE sums (40 at 4b rows) interleaved with plain sums, b = 1..4:
    replayed three times with fresh inputs, each output bitwise the reference."""
    fin, lam = STATE["fin"], STATE["lam"]
    for b in (1, 4):
        rows = 4 * b
        dev = torch.device("cuda")
        ops = [_operands(RANK, rows, 300 * b + i) for i in range(8)]
        plain = [lam_entry.check_partial(rows, HIDDEN, RANK, 500 * b + i, dev) for i in range(8)]

        def step():
            outs = []
            for (fc2, w, perm), x in zip(ops, plain):
                outs.append(entry.lamport_finalize_tp_sum(fc2, w, perm, fin))
                outs.append(lam_entry.lamport_tp_sum(x, lam))
            return outs

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        MPI_RANK.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = step()
        MPI_RANK.barrier()
        for trial in range(3):
            seeds = [9000 + 1000 * trial + 100 * b + i for i in range(8)]
            p_seeds = [15000 + 1000 * trial + 100 * b + i for i in range(8)]
            for (fc2, w, perm), x, s, ps in zip(ops, plain, seeds, p_seeds):
                f2, w2, p2 = _operands(RANK, rows, s)
                fc2.copy_(f2)
                w.copy_(w2)
                perm.copy_(p2)
                x.copy_(lam_entry.check_partial(rows, HIDDEN, RANK, ps, dev))
            graph.replay()
            torch.cuda.synchronize()
            bad = [
                i
                for i, (s, ps) in enumerate(zip(seeds, p_seeds))
                if not torch.equal(_bits(outs[2 * i]), _bits(_want(rows, s)))
                or not torch.equal(
                    _bits(outs[2 * i + 1]),
                    _bits(
                        lam_entry.reference(
                            [
                                lam_entry.check_partial(rows, HIDDEN, r, ps, dev)
                                for r in range(WORLD)
                            ]
                        )
                    ),
                )
            ]
            assert not bad, f"{b} requests trial {trial}: launches {bad} differ"
            MPI_RANK.barrier()
        if RANK == 0:
            print(f"[world {WORLD}] graph of {b} request(s): 8 fused sums bitwise the reference")
        del graph


CHECKS = (
    check_build_self_check,
    check_eager_rows,
    check_cuda_graph_interleaved,
)


def _run_one_mpi_rank() -> int:
    global entry, lam_entry, MPI_RANK, RANK, WORLD
    os.environ.pop("TLLM_DISABLE_MPI", None)
    sys.path.insert(0, str(_MODELING_V2_TESTS))
    sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
    import _lockstep

    MPI_RANK = _lockstep.Rank(_lockstep.parse_args(sys.argv[1:]))
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        lamport_finalize_tp_sum__tp_sum as _entry,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        lamport_tp_sum__tp_sum as _lam_entry,
    )

    entry, lam_entry = _entry, _lam_entry
    RANK, WORLD = MPI_RANK.rank, MPI_RANK.world
    assert WORLD in CERTIFIED_WORLDS, WORLD
    lam = lam_entry.build(MPI_RANK.mapping, HIDDEN, get_env_enable_pdl())
    STATE["lam"] = lam
    STATE["fin"] = entry.build(lam, TOP_K, get_env_enable_pdl())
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
    print("OK: MPI session (lamport_finalize_tp_sum, 4 ranks)", flush=True)
    print("OK")
