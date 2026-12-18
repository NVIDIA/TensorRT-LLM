# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certification matrix for the FP8 target's `out_proj_tp_sum__tp_sum` under mpirun on 4 ranks:
every fused output projection + TP sum is bitwise equal to `low_m_bf16_mm` followed by
`lamport_tp_sum` / `mnnvl_tp_sum` and to the fp32 rank-order sum rounded once, eagerly,
graph-replayed and over a 43-call Qwen4-35B-A3B tp4 MTP-3 decode step sequence interleaved with
43 standalone `lamport_tp_sum` calls; the build's self-check passes; nothing compiles after
`build`."""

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

_MODELING_V2_TESTS = Path(__file__).resolve().parents[4]

entry: Any = None
lamport_entry: Any = None
lowm_entry: Any = None
mnnvl_entry: Any = None
validating: Any = None
MPI_RANK: Any = None
RANK = 0
WORLD = 1
FUSED: dict = {}
LAMPORT: dict = {}
MNNVL: dict = {}
COMPILED_AT_BUILD = 0

#: Row counts spanning both warp split-K output-tile regimes (`1..8` at 16-wide and `9..16` at
#: 32-wide), including ragged token tiles (`3, 9, 12`).
GRAPH_ROWS = (1, 2, 3, 4, 8, 9, 12, 16)


def _payload(rank: int, rows: int, k_in: int, hidden: int, seed: int):
    return entry.check_operands(rows, k_in, hidden, rank, seed, torch.device("cuda"))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def _ops(hidden: int, k_in: int):
    op = FUSED[(hidden, k_in)]
    lam = LAMPORT[hidden]
    mnnvl = functools.partial(mnnvl_entry.mnnvl_tp_sum, **MNNVL[hidden])

    def stock_lam(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return lamport_entry.lamport_tp_sum(lowm_entry.low_m_bf16_mm(x, w, op.use_pdl), lam)

    def stock_mnnvl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return mnnvl(lowm_entry.low_m_bf16_mm(x, w, op.use_pdl))

    return op, lam, stock_lam, stock_mnnvl


def check_build_self_check() -> None:
    """The check the target runs at load across all reachable rows twice (wrapping the 3 slots)."""
    for (hidden, k_in), op in FUSED.items():
        _, _, stock_lam, stock_mnnvl = _ops(hidden, k_in)
        for name, stock in (("lamport", stock_lam), ("mnnvl", stock_mnnvl)):
            diffs = entry.self_check(op, stock, MPI_RANK.mapping)
            assert not any(diffs["stock"]) and not any(diffs["reference"]), (
                hidden,
                k_in,
                name,
                diffs,
            )
        if RANK == 0:
            print(
                f"[world {WORLD}] ({hidden}, {k_in}): self_check over 1..{op.max_rows} rows x2 clean"
            )
        MPI_RANK.barrier()


def check_certified_cells() -> None:
    cells = [c for c in entry.out_proj_tp_sum.CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        hidden, k_in, rows = cell.spec["hidden"], cell.spec["k_in"], cell.spec["rows"]
        op, _, stock_lam, stock_mnnvl = _ops(hidden, k_in)
        assert op.tactic(rows, k_in) is not None, (cell.why, op.max_rows, op.sms)
        for s in range(3):
            seed = 8000 + 37 * i + 1000 * s
            x, w = _payload(RANK, rows, k_in, hidden, seed)
            with validating(entry.out_proj_tp_sum):
                out = entry.out_proj_tp_sum(x, w, op)
            twin_lam = stock_lam(x, w)
            twin_mnnvl = stock_mnnvl(x, w)
            parts = [
                lowm_entry.low_m_bf16_mm(
                    *_payload(r, rows, k_in, hidden, seed),
                    op.use_pdl,
                )
                for r in range(WORLD)
            ]
            ref = entry.reference(parts)
            torch.cuda.synchronize()
            assert out.shape == (rows, hidden) and out.dtype == torch.bfloat16
            assert torch.equal(_bits(out), _bits(twin_lam)), f"{cell.why}: not low_m + lamport"
            assert torch.equal(_bits(out), _bits(twin_mnnvl)), f"{cell.why}: not low_m + mnnvl"
            assert torch.equal(_bits(out), _bits(ref)), f"{cell.why}: not fp32 rank-order ref"
            if RANK == 0 and s == 0:
                print(f"[world {WORLD}] {cell.why}: bitwise low_m + lamport/mnnvl and reference")
            MPI_RANK.barrier()


def check_cuda_graph_replay_matches_eager() -> None:
    """Captured per row count across both output-tile regimes, replayed with eager calls at other
    row counts (including 16 <-> 32 tile transitions) in between: bitwise on every call."""
    hidden, k_in = 2048, 1024
    op, _, stock_lam, stock_mnnvl = _ops(hidden, k_in)
    for rows in (r for r in GRAPH_ROWS if op.tactic(r, k_in) is not None):
        sx, sw = _payload(RANK, rows, k_in, hidden, 1200 + rows)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                entry.out_proj_tp_sum(sx, sw, op)
        torch.cuda.current_stream().wait_stream(side)
        MPI_RANK.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = entry.out_proj_tp_sum(sx, sw, op)
        MPI_RANK.barrier()
        for step in range(4):
            fx, fw = _payload(RANK, rows, k_in, hidden, 2200 + 10 * rows + step)
            sx.copy_(fx)
            sw.copy_(fw)
            graph.replay()
            other_rows = 1 + (rows + 7 + step) % op.max_rows
            ox, ow = _payload(RANK, other_rows, k_in, hidden, 330 + step)
            between = entry.out_proj_tp_sum(ox, ow, op)
            eager = entry.out_proj_tp_sum(fx, fw, op)
            torch.cuda.synchronize()
            assert torch.equal(_bits(captured), _bits(eager)), f"{rows} rows step {step}: eager"
            assert torch.equal(_bits(captured), _bits(stock_lam(fx, fw))), f"{rows} step {step}"
            assert torch.equal(_bits(captured), _bits(stock_mnnvl(fx, fw))), f"{rows} step {step}"
            assert torch.equal(_bits(between), _bits(stock_lam(ox, ow))), f"other {other_rows}"
            MPI_RANK.barrier()
        if RANK == 0:
            print(f"[world {WORLD}] captured {rows} rows: replay == eager == stock", flush=True)
        del graph


def check_decode_step_sequence() -> None:
    """A full Qwen4-35B-A3B tp4 MTP-3 decode step's 43 fused output projections (`40` trunk at
    `4b` rows + `3` MTP at `b` rows) interleaved with 43 standalone `lamport_tp_sum` MoE sums in
    one CUDA graph, for `b = 1..4` requests; replayed 3 times with fresh inputs."""
    hidden, k_in = 2048, 1024
    op, lam, stock_lam, _ = _ops(hidden, k_in)
    for b in (1, 2, 3, 4):
        rows = [4 * b] * 40 + [b] * 3
        xs, ws, moe_parts = [], [], []
        for i, r in enumerate(rows):
            x, w = _payload(RANK, r, k_in, hidden, 90 * b + i)
            xs.append(x)
            ws.append(w)
            moe_parts.append(
                lamport_entry.check_partial(r, hidden, RANK, 300 * b + i, torch.device("cuda"))
            )
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for x, w, mp in zip(xs, ws, moe_parts):
                entry.out_proj_tp_sum(x, w, op)
                lamport_entry.lamport_tp_sum(mp, lam)
        torch.cuda.current_stream().wait_stream(side)
        MPI_RANK.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = []
            moe_outs = []
            for x, w, mp in zip(xs, ws, moe_parts):
                outs.append(entry.out_proj_tp_sum(x, w, op))
                moe_outs.append(lamport_entry.lamport_tp_sum(mp, lam))
        MPI_RANK.barrier()
        mnnvl = functools.partial(mnnvl_entry.mnnvl_tp_sum, **MNNVL[hidden])
        for trial in range(3):
            for i, r in enumerate(rows):
                nx, nw = _payload(RANK, r, k_in, hidden, 9000 + 1000 * trial + 100 * b + i)
                xs[i].copy_(nx)
                ws[i].copy_(nw)
                moe_parts[i].copy_(
                    lamport_entry.check_partial(
                        r, hidden, RANK, 12000 + 1000 * trial + 100 * b + i, torch.device("cuda")
                    )
                )
            graph.replay()
            torch.cuda.synchronize()
            bad_proj = [
                i
                for i, (x, w, o) in enumerate(zip(xs, ws, outs))
                if not torch.equal(_bits(o), _bits(stock_lam(x, w)))
            ]
            bad_moe = [
                i
                for i, (mp, mo) in enumerate(zip(moe_parts, moe_outs))
                if not torch.equal(_bits(mo), _bits(mnnvl(mp)))
            ]
            assert not bad_proj and not bad_moe, (b, trial, bad_proj, bad_moe)
            MPI_RANK.barrier()
        if RANK == 0:
            print(
                f"[world {WORLD}] decode step b={b}: 43 out_proj_tp_sum + 43 lamport_tp_sum bitwise"
            )
        del graph


def check_nothing_compiles_after_build() -> None:
    assert len(entry._COMPILED) == COMPILED_AT_BUILD, (len(entry._COMPILED), COMPILED_AT_BUILD)


CHECKS = (
    check_build_self_check,
    check_certified_cells,
    check_cuda_graph_replay_matches_eager,
    check_decode_step_sequence,
    check_nothing_compiles_after_build,
)


def _run_one_mpi_rank() -> int:
    global entry, lamport_entry, lowm_entry, mnnvl_entry, validating
    global MPI_RANK, RANK, WORLD, COMPILED_AT_BUILD
    os.environ.pop("TLLM_DISABLE_MPI", None)
    sys.path.insert(0, str(_MODELING_V2_TESTS))
    sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
    import _lockstep
    from _validating import validating as _validating_cm

    MPI_RANK = _lockstep.Rank(_lockstep.parse_args(sys.argv[1:]))
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        lamport_tp_sum__tp_sum as _lamport_entry,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        mnnvl_allreduce__tp_sum as _mnnvl_entry,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        out_proj_tp_sum__tp_sum as _entry,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import (  # noqa: E501
        low_m_bf16_mm__decode as _lowm_entry,
    )

    entry = _entry
    lamport_entry = _lamport_entry
    lowm_entry = _lowm_entry
    mnnvl_entry = _mnnvl_entry
    validating = _validating_cm
    RANK, WORLD = MPI_RANK.rank, MPI_RANK.world
    assert WORLD in CERTIFIED_WORLDS, WORLD
    pdl = get_env_enable_pdl()
    pairs = sorted({(c.spec["hidden"], c.spec["k_in"]) for c in entry.out_proj_tp_sum.CELLS})
    for hidden, k_in in pairs:
        if hidden not in MNNVL:
            MNNVL[hidden] = mnnvl_entry.mnnvl_workspace_args(
                MPI_RANK.mapping, 32, hidden, torch.bfloat16
            )
            LAMPORT[hidden] = lamport_entry.build(MPI_RANK.mapping, hidden, pdl)
        built = entry.build(MPI_RANK.mapping, hidden, k_in, pdl)
        assert built is not None, (hidden, k_in)
        FUSED[(hidden, k_in)] = built
    COMPILED_AT_BUILD = len(entry._COMPILED)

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
    print("OK: MPI session (out_proj_tp_sum, 4 ranks)", flush=True)
    print("OK")
