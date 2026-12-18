# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certification matrix for the FP8 target's `moe_tpb_decode` fused 4-rank Lamport TP-sum epilogue
under mpirun on 4 ranks: every `moe_tpb_decode(..., lamport=lam)` call is bitwise equal to
`moe_tpb_decode` followed by `lamport_tp_sum` / `mnnvl_tp_sum` and to the fp32 rank-order sum
rounded once, across `rows=1..8` (unfolded and with `SharedBlocks` folded), with genuine `-0.0bf16`
lanes, subnormals and cancelling columns, eagerly, across 12 CUDA-graph replays (wrapping the 3
slots 4 times) and over a full 43-call Qwen4-35B-A3B tp4 MTP-3 decode step sequence.
"""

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
mnnvl_entry: Any = None
validating: Any = None
MPI_RANK: Any = None
RANK = 0
WORLD = 1
FUSED: dict = {}
LAMPORT: dict = {}
MNNVL: dict = {}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def _ops(hidden: int):
    lam_tpb = FUSED[hidden]
    lam_sum = LAMPORT[hidden]
    mnnvl = functools.partial(mnnvl_entry.mnnvl_tp_sum, **MNNVL[hidden])

    def stock_lam(logits, xq, xsf, blocks, shared=None) -> torch.Tensor:
        return lamport_entry.lamport_tp_sum(
            entry.moe_tpb_decode(logits, xq, xsf, blocks, shared), lam_sum
        )

    def stock_mnnvl(logits, xq, xsf, blocks, shared=None) -> torch.Tensor:
        return mnnvl(entry.moe_tpb_decode(logits, xq, xsf, blocks, shared))

    return lam_tpb, stock_lam, stock_mnnvl


def check_build_self_check() -> None:
    """The check the target runs at load across `rows=1..8` twice (wrapping the 3 slots)."""
    for geo in (entry.QWEN4_A3B, entry.QWEN38_FLASH):
        lam_tpb, stock_lam, stock_mnnvl = _ops(geo.hidden)
        for name, stock in (("lamport", stock_lam), ("mnnvl", stock_mnnvl)):
            diffs = entry.self_check(lam_tpb, stock, MPI_RANK.mapping, geo)
            assert not any(diffs["stock"]) and not any(diffs["reference"]), (
                geo,
                name,
                diffs,
            )
        if RANK == 0:
            print(
                f"[world {WORLD}] ({geo.hidden}, {geo.experts}): self_check 1..{lam_tpb.max_rows} x2 clean"
            )
        MPI_RANK.barrier()


def check_neg_zero_and_all_rows_eager() -> None:
    """Verify `-0.0bf16` lanes in local partials (single-rank and all-4-rank, low and high halves
    of 32-bit words) and bitwise equality across `rows=1..8` x 4 slot-wrapping iterations.
    """
    dev = torch.device("cuda")
    for geo in (entry.QWEN4_A3B, entry.QWEN38_FLASH):
        lam_tpb, stock_lam, stock_mnnvl = _ops(geo.hidden)
        blocks, sh_gu, sh_gl, sh_dn = entry.check_lamport_blocks(geo, RANK, 7300 + geo.hidden, dev)
        logits1, xq1, xsf1, _ = entry.check_lamport_step(4, geo, 7400 + geo.hidden, dev)
        local_part = entry.moe_tpb_decode(logits1, xq1, xsf1, blocks)
        u16 = local_part.view(torch.uint16)
        # All-4-rank `-0.0bf16` in both even (low) and odd (high) bf16 lanes, plus single-rank `-0.0bf16`.
        assert (u16[:, 0] == 0x8000).all() and (u16[:, 1] == 0x8000).all(), u16[:, :4]
        assert (u16[:, 16 + RANK] == 0x8000).all(), u16[:, 16 : 16 + 4]

        for rows in range(1, entry.MAX_ROWS + 1):
            modes = (False, True) if rows >= 3 else (False,)
            for fold in modes:
                for it in range(4):
                    seed = 8100 + 100 * it + 13 * rows + int(fold)
                    logits, xq, xsf, sh_x = entry.check_lamport_step(rows, geo, seed, dev)
                    shared = entry.SharedBlocks(sh_x, sh_gu, sh_gl, sh_dn) if fold else None
                    with validating(entry.moe_tpb_decode):
                        got = entry.moe_tpb_decode(logits, xq, xsf, blocks, shared, lam_tpb)
                    twin_lam = stock_lam(logits, xq, xsf, blocks, shared)
                    twin_mnnvl = stock_mnnvl(logits, xq, xsf, blocks, shared)
                    part = entry.moe_tpb_decode(logits, xq, xsf, blocks, shared)
                    parts = [p.to(dev) for p in MPI_RANK.comm.allgather(part.cpu())]
                    ref = entry.lamport_reference(parts)
                    torch.cuda.synchronize()
                    assert torch.equal(_bits(got), _bits(twin_lam)), (geo.hidden, rows, fold, it)
                    assert torch.equal(_bits(got), _bits(twin_mnnvl)), (geo.hidden, rows, fold, it)
                    assert torch.equal(_bits(got), _bits(ref)), (geo.hidden, rows, fold, it)
                    # All-4-rank `-0.0bf16` columns sum to `+0.0bf16` (`0x0000`), never `-0.0bf16`.
                    assert (got.view(torch.uint16)[:, :4] == 0).all()
                    MPI_RANK.barrier()
        if RANK == 0:
            print(
                f"[world {WORLD}] ({geo.hidden}, {geo.experts}): eager rows=1..8 x4 + -0.0bf16 bitwise"
            )


def check_cuda_graph_replay_matches_eager() -> None:
    """Capture `rows=1..8` (unfolded and shared-folded) and replay 12 times (wrapping mod-3 slots 4
    full cycles) with interleaved eager calls at other row counts.
    """
    dev = torch.device("cuda")
    geo = entry.QWEN4_A3B
    lam_tpb, stock_lam, stock_mnnvl = _ops(geo.hidden)
    blocks, sh_gu, sh_gl, sh_dn = entry.check_lamport_blocks(geo, RANK, 9100, dev)
    for rows in range(1, entry.MAX_ROWS + 1):
        for fold in (False, True) if rows >= 3 else (False,):
            s_log, s_xq, s_xsf, s_shx = entry.check_lamport_step(rows, geo, 9200 + rows, dev)
            shared = entry.SharedBlocks(s_shx, sh_gu, sh_gl, sh_dn) if fold else None
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    entry.moe_tpb_decode(s_log, s_xq, s_xsf, blocks, shared, lam_tpb)
            torch.cuda.current_stream().wait_stream(side)
            MPI_RANK.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = entry.moe_tpb_decode(s_log, s_xq, s_xsf, blocks, shared, lam_tpb)
            MPI_RANK.barrier()
            for step in range(12):
                f_log, f_xq, f_xsf, f_shx = entry.check_lamport_step(
                    rows, geo, 9500 + 20 * rows + step, dev
                )
                s_log.copy_(f_log)
                s_xq.copy_(f_xq)
                s_xsf.copy_(f_xsf)
                s_shx.copy_(f_shx)
                graph.replay()
                other_rows = 1 + (rows + step) % entry.MAX_ROWS
                o_log, o_xq, o_xsf, _ = entry.check_lamport_step(other_rows, geo, 9800 + step, dev)
                between = entry.moe_tpb_decode(o_log, o_xq, o_xsf, blocks, None, lam_tpb)
                f_sh = entry.SharedBlocks(f_shx, sh_gu, sh_gl, sh_dn) if fold else None
                eager = entry.moe_tpb_decode(f_log, f_xq, f_xsf, blocks, f_sh, lam_tpb)
                torch.cuda.synchronize()
                assert torch.equal(_bits(captured), _bits(eager)), (rows, fold, step)
                assert torch.equal(
                    _bits(captured), _bits(stock_lam(f_log, f_xq, f_xsf, blocks, f_sh))
                )
                assert torch.equal(
                    _bits(captured), _bits(stock_mnnvl(f_log, f_xq, f_xsf, blocks, f_sh))
                )
                assert torch.equal(
                    _bits(between), _bits(stock_lam(o_log, o_xq, o_xsf, blocks, None))
                )
                MPI_RANK.barrier()
            del graph
    if RANK == 0:
        print(f"[world {WORLD}] captured rows=1..8 (unfolded + folded) x12 replays: bitwise")


def check_decode_step_sequence() -> None:
    """Full 43-call Qwen4-35B-A3B tp4 MTP-3 decode step (`40` trunk shared-folded at `4b` rows +
    `3` MTP draft unfolded at `b` rows) in one CUDA graph for `b = 1, 2`, replayed 4 times.
    """
    dev = torch.device("cuda")
    geo = entry.QWEN4_A3B
    lam_tpb, stock_lam, stock_mnnvl = _ops(geo.hidden)
    blocks, sh_gu, sh_gl, sh_dn = entry.check_lamport_blocks(geo, RANK, 10100, dev)
    for b in (1, 2):
        spec = [(4 * b, True)] * 40 + [(b, False)] * 3
        steps = [
            list(entry.check_lamport_step(r, geo, 10200 + 100 * b + i, dev))
            for i, (r, _) in enumerate(spec)
        ]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for (r, fold), (lg, xq, xsf, shx) in zip(spec, steps):
                sh = entry.SharedBlocks(shx, sh_gu, sh_gl, sh_dn) if fold else None
                entry.moe_tpb_decode(lg, xq, xsf, blocks, sh, lam_tpb)
        torch.cuda.current_stream().wait_stream(side)
        MPI_RANK.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = []
            for (r, fold), (lg, xq, xsf, shx) in zip(spec, steps):
                sh = entry.SharedBlocks(shx, sh_gu, sh_gl, sh_dn) if fold else None
                outs.append(entry.moe_tpb_decode(lg, xq, xsf, blocks, sh, lam_tpb))
        MPI_RANK.barrier()
        for trial in range(4):
            for i, (r, _) in enumerate(spec):
                n_lg, n_xq, n_xsf, n_shx = entry.check_lamport_step(
                    r, geo, 11000 + 1000 * trial + 100 * b + i, dev
                )
                steps[i][0].copy_(n_lg)
                steps[i][1].copy_(n_xq)
                steps[i][2].copy_(n_xsf)
                steps[i][3].copy_(n_shx)
            graph.replay()
            torch.cuda.synchronize()
            bad = []
            for i, ((_, fold), (lg, xq, xsf, shx), o) in enumerate(zip(spec, steps, outs)):
                sh = entry.SharedBlocks(shx, sh_gu, sh_gl, sh_dn) if fold else None
                if not torch.equal(_bits(o), _bits(stock_lam(lg, xq, xsf, blocks, sh))):
                    bad.append((i, "lamport"))
                if not torch.equal(_bits(o), _bits(stock_mnnvl(lg, xq, xsf, blocks, sh))):
                    bad.append((i, "mnnvl"))
            assert not bad, (b, trial, bad)
            MPI_RANK.barrier()
        if RANK == 0:
            print(f"[world {WORLD}] decode step b={b}: 43 fused moe_tpb_decode calls bitwise")
        del graph


CHECKS = (
    check_build_self_check,
    check_neg_zero_and_all_rows_eager,
    check_cuda_graph_replay_matches_eager,
    check_decode_step_sequence,
)


def _run_one_mpi_rank() -> int:
    global entry, lamport_entry, mnnvl_entry, validating, MPI_RANK, RANK, WORLD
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
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (  # noqa: E501
        moe_tpb_decode__decode as _entry,
    )

    entry = _entry
    lamport_entry = _lamport_entry
    mnnvl_entry = _mnnvl_entry
    validating = _validating_cm
    RANK, WORLD = MPI_RANK.rank, MPI_RANK.world
    assert WORLD in CERTIFIED_WORLDS, WORLD
    pdl = get_env_enable_pdl()
    # Size the shared MNNVL workspace for the widest geometry first so the smaller one reuses it.
    for geo in (entry.QWEN38_FLASH, entry.QWEN4_A3B):
        MNNVL[geo.hidden] = mnnvl_entry.mnnvl_workspace_args(
            MPI_RANK.mapping, 32, geo.hidden, torch.bfloat16
        )
        LAMPORT[geo.hidden] = lamport_entry.build(MPI_RANK.mapping, geo.hidden, pdl)
        FUSED[geo.hidden] = entry.build_lamport(MPI_RANK.mapping, geo.hidden, pdl)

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
    print("OK: MPI session (moe_tpb_tp_sum, 4 ranks)", flush=True)
    print("OK")
