# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-GPU SM103 certification matrix for `sharp_dual_allreduce_add_rmsnorm`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

DEADLINE_S = 300
WORLD_SIZE = 4
HIDDEN = 6144
EPS = 1e-5
MAX_ROWS = 8192


def _make_inputs(rows: int, rank: int, seed: int, device: torch.device):
    g_common = torch.Generator(device=device).manual_seed(seed)
    residual = (torch.randn((rows, HIDDEN), generator=g_common, device=device) * 0.5).to(
        torch.bfloat16
    )
    weight = (torch.randn((HIDDEN,), generator=g_common, device=device) * 0.25 + 1.0).to(
        torch.bfloat16
    )
    routed_all = []
    shared_all = []
    for r in range(WORLD_SIZE):
        gr = torch.Generator(device=device).manual_seed(seed + 1009 * (r + 1))
        routed_all.append(
            (torch.randn((rows, HIDDEN), generator=gr, device=device) * 0.25).to(torch.bfloat16)
        )
        shared_all.append(
            (torch.randn((rows, HIDDEN), generator=gr, device=device) * 0.25).to(torch.bfloat16)
        )
    return routed_all, shared_all, residual, weight


def _assert_close(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    diff = (actual.float() - ref.float()).abs()
    max_err = float(diff.max().item())
    mean_err = float(diff.mean().item())
    assert max_err < 0.08 and mean_err < 0.008, (
        f"{label}: max_err={max_err:.5f}, mean_err={mean_err:.5f}"
    )


def _run_one_rank() -> None:
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport import (
        ensure_process_group,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (  # noqa: E501
        build_sharp_ar_workspace,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (
        sharp_dual_allreduce_add_rmsnorm as op,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == WORLD_SIZE, f"expected world={WORLD_SIZE}, got {world}"
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    # Warm up NCCL process group before measuring incremental workspace HBM.
    ensure_process_group(rank, world)
    _warm = torch.ones((1,), dtype=torch.int32, device=dev)
    dist.all_reduce(_warm, op=dist.ReduceOp.SUM)
    del _warm
    torch.cuda.synchronize()
    dist.barrier()

    free_before, _ = torch.cuda.mem_get_info(rank)
    ws = build_sharp_ar_workspace(rank, world, max_rows=MAX_ROWS, eps=EPS, use_pdl=True)
    assert ws is not None, f"rank {rank}: build_sharp_ar_workspace returned None on 4x SM103"
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info(rank)
    hbm_mib = (free_before - free_after) / (1024 * 1024)
    # 96 MiB tiled SHARP data_buf + 36 MiB Lamport buf + driver/JIT overhead stays under 250 MiB.
    assert hbm_mib < 250.0, f"rank {rank}: unexpected HBM delta {hbm_mib:.1f} MiB for max_rows=8192"

    # 1. Drive every declared Cell in op.CELLS.
    for idx, cell in enumerate(op.CELLS):
        rows = cell.spec["rows"]
        routed_all, shared_all, residual, weight = _make_inputs(rows, rank, 2000 + idx * 31, dev)
        out = torch.empty_like(residual)
        assert op.is_valid(routed_all[rank], shared_all[rank], residual, weight, out, ws)
        ref_out, ref_res = op.reference(routed_all, shared_all, residual.clone(), weight, eps=EPS)
        op(routed_all[rank], shared_all[rank], residual, weight, out, ws)
        torch.cuda.synchronize()
        _assert_close(out, ref_out, f"cell[{idx}] rows={rows} out")
        _assert_close(residual, ref_res, f"cell[{idx}] rows={rows} residual")

    # 2. Verify Lamport -0.0 scrubbing does not hang when routed + shared == -0.0.
    neg_zero = torch.full((32, HIDDEN), -0.0, dtype=torch.bfloat16, device=dev)
    res_z = torch.ones((32, HIDDEN), dtype=torch.bfloat16, device=dev)
    w_z = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=dev)
    out_z = torch.empty_like(res_z)
    op(neg_zero, neg_zero, res_z, w_z, out_z, ws)
    torch.cuda.synchronize()
    _assert_close(out_z, torch.ones_like(out_z), "neg_zero scrub")

    # 3. Epoch wraparound across signed/unsigned int32 boundaries on 2-shot tiled SHARP.
    for start_ep in (0x1FFFFFFE, 0x3FFFFFFE, 0x7FFFFFFE):
        dist.barrier()
        ws.state_sharp.zero_()
        ws.state_sharp[0] = start_ep
        flag_base = (start_ep * 4) & 0xFFFFFFFF
        flag_i32 = flag_base - 0x100000000 if flag_base >= 0x80000000 else flag_base
        ws.flag_buf.zero_()
        ws.flag_buf[0] = flag_i32
        ws.flag_buf[1] = flag_i32
        torch.cuda.synchronize()
        dist.barrier()

        for step in range(4):
            rows = 512 if (step % 2 == 0) else 2560
            routed_all, shared_all, residual, weight = _make_inputs(
                rows, rank, 5000 + (start_ep & 0xFF) * 17 + step, dev
            )
            out = torch.empty_like(residual)
            ref_out, ref_res = op.reference(
                routed_all, shared_all, residual.clone(), weight, eps=EPS
            )
            op(routed_all[rank], shared_all[rank], residual, weight, out, ws)
            torch.cuda.synchronize()
            _assert_close(out, ref_out, f"wrap start={hex(start_ep)} step={step} rows={rows} out")
            _assert_close(
                residual, ref_res, f"wrap start={hex(start_ep)} step={step} rows={rows} res"
            )

    # 4. Reset clean epoch and verify CUDA graph capture + multi-round replay across both paths.
    dist.barrier()
    ws.state_sharp.zero_()
    ws.flag_buf.zero_()
    torch.cuda.synchronize()
    dist.barrier()

    for rows in (32, 64, 512, 2048):
        routed_all, shared_all, residual0, weight = _make_inputs(rows, rank, 9000 + rows, dev)
        res_buf = residual0.clone()
        out_buf = torch.empty_like(residual0)
        # Warmup eager before capture.
        op(routed_all[rank], shared_all[rank], res_buf.clone(), weight, out_buf, ws)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            op(routed_all[rank], shared_all[rank], res_buf, weight, out_buf, ws)
        torch.cuda.synchronize()
        dist.barrier()

        ref_out, ref_res = op.reference(routed_all, shared_all, residual0.clone(), weight, eps=EPS)
        for rep in range(4):
            res_buf.copy_(residual0)
            out_buf.zero_()
            g.replay()
            torch.cuda.synchronize()
            _assert_close(out_buf, ref_out, f"graph rows={rows} rep={rep} out")
            _assert_close(res_buf, ref_res, f"graph rows={rows} rep={rep} res")

    # 5. Verify use_pdl=False parity on both paths.
    ws_nopdl = build_sharp_ar_workspace(rank, world, max_rows=1024, eps=EPS, use_pdl=False)
    assert ws_nopdl is not None, f"rank {rank}: use_pdl=False workspace returned None"
    for rows in (32, 512):
        routed_all, shared_all, residual, weight = _make_inputs(rows, rank, 12000 + rows, dev)
        out = torch.empty_like(residual)
        ref_out, ref_res = op.reference(routed_all, shared_all, residual.clone(), weight, eps=EPS)
        op(routed_all[rank], shared_all[rank], residual, weight, out, ws_nopdl)
        torch.cuda.synchronize()
        _assert_close(out, ref_out, f"nopdl rows={rows} out")
        _assert_close(residual, ref_res, f"nopdl rows={rows} res")

    # 6. Negative is_valid checks.
    bad_rows = torch.empty((MAX_ROWS + 1, HIDDEN), dtype=torch.bfloat16, device=dev)
    w_ok = torch.empty((HIDDEN,), dtype=torch.bfloat16, device=dev)
    assert not op.is_valid(bad_rows, bad_rows, bad_rows, w_ok, bad_rows, ws)
    bad_h = torch.empty((32, HIDDEN - 64), dtype=torch.bfloat16, device=dev)
    assert not op.is_valid(bad_h, bad_h, bad_h, w_ok, bad_h, ws)

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    if "--rank-worker" in sys.argv:
        _run_one_rank()
        return
    comm_dir = Path(__file__).resolve().parents[4] / "comm"
    sys.path.insert(0, str(comm_dir))
    import _rank_job

    _rank_job.spawn_pg(__file__, DEADLINE_S, world_size=WORLD_SIZE)


if __name__ == "__main__":
    main()
