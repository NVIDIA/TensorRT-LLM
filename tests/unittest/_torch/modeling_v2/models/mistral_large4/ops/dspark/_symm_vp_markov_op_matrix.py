# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank GPU certification matrix for `symm_pair_exchange_reduce` and `symm_fused_markov_step`.

Not a pytest module; the collected entry point is `test_modeling_v2_symm_vp_markov_ops.py`.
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
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

_WORKER_FLAG = "--rank-worker"
_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 600
MPI_DEADLINE_S = 600
WORLD_SIZE = 4
MPI_WORLD_SIZES = (8,)
VOCAB = 204800
MARKOV_RANK = 512

reduce_op: Any = None
fused_op: Any = None
validating: Any = None
EXCHANGE: Any = None
RANK = 0
WORLD = 1


def _assert_same_on_every_rank(t: torch.Tensor, where: str) -> None:
    if t.is_floating_point():
        raw = t.view(torch.int32) if t.element_size() == 4 else t.view(torch.int16).to(torch.int32)
    else:
        raw = t.to(torch.int64)
    lo, hi = raw.clone(), raw.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    assert torch.equal(lo, hi), f"{where}: ranks produced different outputs"


def _make_local_pairs(rows: int, splits: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed * 997 + RANK * 31 + 1)
    shard = VOCAB // WORLD
    vals = torch.randn((rows, splits), device="cuda", generator=gen, dtype=torch.float32) * 4.0
    idxs = (
        RANK * shard
        + torch.randint(0, shard, (rows, splits), device="cuda", generator=gen, dtype=torch.int32)
    ).to(torch.float32)
    # Row 0: force numeric FP32 token ID 7.0 on rank 0 to win globally (catches view(int32) bugs).
    if RANK == 0:
        vals[0, 0] = 50.0
        idxs[0, 0] = 7.0
    # Row 1: force cross-rank exact value tie where lower index on rank 1 beats higher index on rank 2.
    if rows > 1:
        if RANK == 1:
            vals[1, 0] = 40.0
            idxs[1, 0] = 123.0
        elif RANK == 2 % WORLD:
            vals[1, 0] = 40.0
            idxs[1, 0] = 99999.0
    # Row 2: large vocab token ID near end of vocabulary.
    if rows > 2 and RANK == WORLD - 1:
        vals[2, splits - 1] = 60.0
        idxs[2, splits - 1] = float(VOCAB - 1)
    return torch.stack((vals, idxs), dim=-1).reshape(rows, 2 * splits).contiguous()


def check_symm_pair_exchange_reduce_cells() -> None:
    mine = [c for c in reduce_op.CELLS if c.spec["world"] == WORLD]
    assert mine, f"no SymmPairExchangeReduce.CELLS entry for world={WORLD}"
    for cell in mine:
        spec = cell.spec
        rows, splits, mode = spec["rows"], spec["splits"], spec["mode"]
        col = 2
        local_pairs = _make_local_pairs(rows, splits, cell.seed_base())
        out_pairs = torch.full((rows, 2), -1.0, dtype=torch.float32, device="cuda")
        out_tok = torch.full((rows,), -1, dtype=torch.int64, device="cuda")
        tokens_i32 = torch.full((rows, 4), -1, dtype=torch.int32, device="cuda")
        ref_pairs, ref_tok, ref_tok_i32 = reduce_op.reference(
            EXCHANGE, local_pairs, splits, out_pairs, out_tok, tokens_i32, col, mode
        )
        with validating(reduce_op):
            reduce_op(EXCHANGE, local_pairs, splits, out_pairs, out_tok, tokens_i32, col, mode)
        torch.cuda.synchronize()
        assert torch.equal(out_pairs.view(torch.int32), ref_pairs.view(torch.int32)), (
            f"{cell.why}: out_pairs mismatch"
        )
        assert torch.equal(out_tok, ref_tok), f"{cell.why}: out_tok mismatch"
        assert torch.equal(tokens_i32, ref_tok_i32), f"{cell.why}: tokens_i32 mismatch"
        _assert_same_on_every_rank(out_pairs, f"{cell.why} out_pairs")
        _assert_same_on_every_rank(out_tok, f"{cell.why} out_tok")
        _assert_same_on_every_rank(tokens_i32, f"{cell.why} tokens_i32")

    # Non-canonical NaN payload (0x7FC00001) preserved bitwise and sentinel (0xFFFFFFFF) normalized.
    nan_rows, nan_splits = 2, 8
    nan_pairs = _make_local_pairs(nan_rows, nan_splits, 777)
    if RANK == 0:
        nan_pairs[0, 0] = torch.tensor(0x7FC00001, dtype=torch.int32, device="cuda").view(
            torch.float32
        )
        nan_pairs[0, 1] = 19.0
        nan_pairs[1, 0] = torch.tensor(-1, dtype=torch.int32, device="cuda").view(torch.float32)
        nan_pairs[1, 1] = 23.0
    out_pairs = torch.full((nan_rows, 2), -1.0, dtype=torch.float32, device="cuda")
    out_tok = torch.full((nan_rows,), -1, dtype=torch.int64, device="cuda")
    tokens_i32 = torch.full((nan_rows, 4), -1, dtype=torch.int32, device="cuda")
    ref_pairs, ref_tok, _ = reduce_op.reference(
        EXCHANGE, nan_pairs, nan_splits, out_pairs, out_tok, tokens_i32, 0, 0
    )
    with validating(reduce_op):
        reduce_op(EXCHANGE, nan_pairs, nan_splits, out_pairs, out_tok, tokens_i32, 0, 0)
    torch.cuda.synchronize()
    assert torch.equal(out_pairs.view(torch.int32), ref_pairs.view(torch.int32)), (
        "NaN payload / sentinel canonicalization bitwise mismatch"
    )
    assert out_pairs[0, 0].view(torch.int32).item() == 0x7FC00001
    assert out_pairs[1, 0].view(torch.int32).item() == 0x7FC00000
    assert torch.equal(out_tok, ref_tok)
    _assert_same_on_every_rank(out_pairs, "nan_payload out_pairs")


def check_symm_fused_markov_step_cells() -> None:
    mine = [c for c in fused_op.CELLS if c.spec["world"] == WORLD]
    assert mine, f"no SymmFusedMarkovStep.CELLS entry for world={WORLD}"
    for cell in mine:
        spec = cell.spec
        rows, splits, rank_dim, do_exchange = (
            spec["rows"],
            spec["splits"],
            spec["rank"],
            spec["do_exchange"],
        )
        assert rank_dim == MARKOV_RANK
        shared_gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        emb_w = (torch.randn(VOCAB, rank_dim, device="cuda", generator=shared_gen) * 0.1).to(
            torch.bfloat16
        )
        state_in = (torch.randn(rows, rank_dim, device="cuda", generator=shared_gen) * 0.25).to(
            torch.bfloat16
        )
        w_se = (
            torch.randn(3 * rank_dim, 2 * rank_dim, device="cuda", generator=shared_gen) * 0.05
        ).to(torch.bfloat16)
        h_proj = (torch.randn(rows, 3 * rank_dim, device="cuda", generator=shared_gen) * 0.3).to(
            torch.bfloat16
        )
        joint_bias = (torch.randn(3 * rank_dim, device="cuda", generator=shared_gen) * 0.5).to(
            torch.bfloat16
        )
        anchor_tok = torch.randint(
            0, VOCAB, (rows,), dtype=torch.int64, device="cuda", generator=shared_gen
        )
        anchor_tok[0] = 7
        if rows > 1:
            anchor_tok[-1] = -1
        local_pairs = _make_local_pairs(rows, splits, cell.seed_base() + 13)
        tokens_out = torch.full((rows, 4), -7, dtype=torch.int32, device="cuda")
        write_col = 1
        state_out = torch.empty_like(state_in)
        emitted_out = torch.empty_like(state_in)

        ref_state, ref_emitted, ref_tokens = fused_op.reference(
            EXCHANGE,
            do_exchange=do_exchange,
            local_pairs=local_pairs,
            splits=splits,
            anchor_tok=anchor_tok,
            tokens_out=tokens_out,
            write_col=write_col,
            emb_w=emb_w,
            state_in=state_in,
            w_se=w_se,
            h_proj=h_proj,
            joint_bias=joint_bias,
            state_out=state_out,
            emitted_out=emitted_out,
        )
        with validating(fused_op):
            fused_op(
                EXCHANGE,
                do_exchange=do_exchange,
                local_pairs=local_pairs,
                splits=splits,
                anchor_tok=anchor_tok,
                tokens_out=tokens_out,
                write_col=write_col,
                emb_w=emb_w,
                state_in=state_in,
                w_se=w_se,
                h_proj=h_proj,
                joint_bias=joint_bias,
                state_out=state_out,
                emitted_out=emitted_out,
            )
        torch.cuda.synchronize()
        assert torch.equal(tokens_out, ref_tokens), f"{cell.why}: tokens_out mismatch"
        torch.testing.assert_close(state_out, ref_state, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(emitted_out, ref_emitted, atol=3e-2, rtol=3e-2)
        _assert_same_on_every_rank(tokens_out, f"{cell.why} tokens_out")
        _assert_same_on_every_rank(state_out, f"{cell.why} state_out")
        _assert_same_on_every_rank(emitted_out, f"{cell.why} emitted_out")


CHECKS = (
    check_symm_pair_exchange_reduce_cells,
    check_symm_fused_markov_step_cells,
)


def _run_one_rank(mpi: bool) -> int:
    global RANK, WORLD, EXCHANGE, reduce_op, fused_op, validating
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

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.vp_markov import (
        build_symm_pair_exchange,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark import vp_markov_ops
    from tensorrt_llm._torch.speculative import vocab_parallel as vp

    RANK, WORLD = rank, world
    expected_worlds = MPI_WORLD_SIZES if mpi else (WORLD_SIZE,)
    assert WORLD in expected_worlds, f"expected world in {expected_worlds}, got {WORLD}"
    reduce_op = vp_markov_ops.symm_pair_exchange_reduce
    fused_op = vp_markov_ops.symm_fused_markov_step
    validating = _validating

    _lamport.ensure_process_group(rank, world)
    assert dist.is_initialized() and dist.get_world_size() == world
    mapping = SimpleNamespace(
        tp_size=world,
        tp_rank=rank,
        world_size=world,
        enable_attention_dp=False,
        has_cp=lambda: False,
    )
    fallback = vp._PairExchange(None, world, rank)
    EXCHANGE = build_symm_pair_exchange(mapping, fallback)
    assert EXCHANGE is not None, f"build_symm_pair_exchange returned None on rank {rank}/{world}"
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
