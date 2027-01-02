# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-GPU SM103 certification matrix for `persistent_tp4_moe_op` (5 <= M <= 24)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

DEADLINE_S = 300
WORLD_SIZE = 4
HIDDEN = 6144
NUM_EXPERTS = 128
TOP_K = 4
INTER = 1536
EPS = 1e-5


def _make_weights(rank: int, device: torch.device, seed: int = 42):
    g_rep = torch.Generator(device=device).manual_seed(seed)
    router = (torch.randn((NUM_EXPERTS, HIDDEN), generator=g_rep, device=device) * 0.05).to(
        torch.bfloat16
    )
    norm_w = (torch.randn((HIDDEN,), generator=g_rep, device=device) * 0.25 + 1.0).to(
        torch.bfloat16
    )
    gscale = torch.tensor([16.0], dtype=torch.float32, device=device)

    g_rank = torch.Generator(device=device).manual_seed(seed + 7919 * (rank + 1))
    fc1_w = torch.randint(
        0,
        256,
        (NUM_EXPERTS, 2 * INTER, HIDDEN // 2),
        generator=g_rank,
        device=device,
        dtype=torch.uint8,
    )
    fc1_s = (
        torch.rand((NUM_EXPERTS, 2 * INTER, HIDDEN // 16), generator=g_rank, device=device) * 0.5
        + 0.25
    ).to(torch.float8_e4m3fn)
    fc2_w = torch.randint(
        0,
        256,
        (NUM_EXPERTS, HIDDEN, INTER // 2),
        generator=g_rank,
        device=device,
        dtype=torch.uint8,
    )
    fc2_s = (
        torch.rand((NUM_EXPERTS, HIDDEN, INTER // 16), generator=g_rank, device=device) * 0.5 + 0.25
    ).to(torch.float8_e4m3fn)
    scale_c = torch.full((NUM_EXPERTS,), 2e-3, dtype=torch.float32, device=device)
    alpha1 = torch.full((NUM_EXPERTS,), 2e-3, dtype=torch.float32, device=device)
    alpha2 = torch.full((NUM_EXPERTS,), 1e-3, dtype=torch.float32, device=device)
    return dict(
        router=router,
        norm_w=norm_w,
        gscale=gscale,
        fc1_w=fc1_w,
        fc1_s=fc1_s,
        fc2_w=fc2_w,
        fc2_s=fc2_s,
        scale_c=scale_c,
        alpha1=alpha1,
        alpha2=alpha2,
    )


def _reference_tp4(o, shared, residual, weights):
    from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        fp4_block_scale_moe_runner,
    )
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.low_m_cublas_mm import (
        low_m_cublas_mm as cublas_mm,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
        renorm_moe_routing_op,
    )

    logits = cublas_mm(o, weights["router"].t(), None, torch.float32)
    ids, topk_w = renorm_moe_routing_op(logits, TOP_K, torch.bfloat16)
    xq, xs = fp4_quantize(o, weights["gscale"], 16, False, False)
    routed = fp4_block_scale_moe_runner(
        None,
        None,
        xq,
        xs.view(torch.float8_e4m3fn),
        weights["fc1_w"],
        weights["fc1_s"],
        None,
        None,
        None,
        None,
        weights["fc2_w"],
        weights["fc2_s"],
        None,
        weights["scale_c"],
        weights["alpha1"],
        weights["alpha2"],
        NUM_EXPERTS,
        TOP_K,
        None,
        None,
        INTER,
        0,
        NUM_EXPERTS,
        None,
        1,
        True,
        0,
        topk_weights=topk_w,
        topk_ids=ids,
        tune_max_num_tokens=24,
    )[0]
    partial = (routed.float() + shared.float()).to(torch.bfloat16).float()
    dist.all_reduce(partial, op=dist.ReduceOp.SUM)
    new_res = (partial + residual.float()).to(torch.bfloat16)
    x = new_res.double()
    inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    out = (x * inv_rms * weights["norm_w"].double()).to(torch.bfloat16)
    return out, new_res


def _assert_close(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    diff = (actual.float() - ref.float()).abs()
    cos = float(
        torch.nn.functional.cosine_similarity(
            actual.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
    )
    rel = float(diff.norm().item() / max(ref.float().norm().item(), 1e-6))
    assert cos > 0.995 and rel < 0.08, f"{label}: cos={cos:.6f}, rel_l2={rel:.5f}"


def _run_one_rank() -> None:
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
        build_persistent_tp4_workspace,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
        persistent_tp4_moe_op as op,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == WORLD_SIZE, f"expected world={WORLD_SIZE}, got {world}"
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    ws = build_persistent_tp4_workspace(
        rank, world, NUM_EXPERTS, INTER, max_m=24, eps=EPS, use_pdl=True, device=dev
    )
    assert ws is not None, f"rank {rank}: build_persistent_tp4_workspace returned None on 4x SM103"
    weights = _make_weights(rank, dev)

    # 1. Drive all declared CELLS (rows = 5, 8, 16, 24) and check numerical parity vs reference.
    for idx, cell in enumerate(op.CELLS):
        rows = cell.spec["rows"]
        g_rep = torch.Generator(device=dev).manual_seed(3000 + idx * 17)
        o = (torch.randn((rows, HIDDEN), generator=g_rep, device=dev) * 0.4).to(torch.bfloat16)
        residual = (torch.randn((rows, HIDDEN), generator=g_rep, device=dev) * 0.5).to(
            torch.bfloat16
        )
        g_rank = torch.Generator(device=dev).manual_seed(4000 + idx * 17 + rank)
        shared = (torch.randn((rows, HIDDEN), generator=g_rank, device=dev) * 0.2).to(
            torch.bfloat16
        )
        out = torch.empty_like(o)
        assert op.is_valid(
            o,
            weights["router"],
            weights["gscale"],
            weights["fc1_w"],
            weights["fc1_s"],
            weights["fc2_w"],
            weights["fc2_s"],
            weights["scale_c"],
            weights["alpha1"],
            weights["alpha2"],
            shared,
            residual,
            weights["norm_w"],
            out,
            ws,
        )
        ref_out, ref_res = _reference_tp4(o, shared, residual.clone(), weights)
        op(
            o,
            weights["router"],
            weights["gscale"],
            weights["fc1_w"],
            weights["fc1_s"],
            weights["fc2_w"],
            weights["fc2_s"],
            weights["scale_c"],
            weights["alpha1"],
            weights["alpha2"],
            shared,
            residual,
            weights["norm_w"],
            out,
            ws,
        )
        torch.cuda.synchronize()
        _assert_close(out, ref_out, f"cell[{idx}] rows={rows} out")
        _assert_close(residual, ref_res, f"cell[{idx}] rows={rows} res")

    # 2. Multi-slot Lamport ring cycling with varying M (prev_m > m_rows) across >= 9 calls.
    for step, rows in enumerate((24, 5, 16, 8, 24, 6, 12, 20, 5)):
        g_rep = torch.Generator(device=dev).manual_seed(7000 + step)
        o = (torch.randn((rows, HIDDEN), generator=g_rep, device=dev) * 0.4).to(torch.bfloat16)
        residual = (torch.randn((rows, HIDDEN), generator=g_rep, device=dev) * 0.5).to(
            torch.bfloat16
        )
        shared = torch.full(
            (rows, HIDDEN), -0.0 if step == 1 else 0.05, dtype=torch.bfloat16, device=dev
        )
        out = torch.empty_like(o)
        ref_out, ref_res = _reference_tp4(o, shared, residual.clone(), weights)
        op(
            o,
            weights["router"],
            weights["gscale"],
            weights["fc1_w"],
            weights["fc1_s"],
            weights["fc2_w"],
            weights["fc2_s"],
            weights["scale_c"],
            weights["alpha1"],
            weights["alpha2"],
            shared,
            residual,
            weights["norm_w"],
            out,
            ws,
        )
        torch.cuda.synchronize()
        _assert_close(out, ref_out, f"ring step={step} rows={rows} out")
        _assert_close(residual, ref_res, f"ring step={step} rows={rows} res")

    # 3. CUDA graph capture + multi-round replay with side-stream event overlap at M=8 and M=16.
    side = torch.cuda.Stream()
    fork_ev = torch.cuda.Event()
    join_ev = torch.cuda.Event()
    for rows in (8, 16):
        g_rep = torch.Generator(device=dev).manual_seed(9000 + rows)
        o = (torch.randn((rows, HIDDEN), generator=g_rep, device=dev) * 0.4).to(torch.bfloat16)
        res0 = (torch.randn((rows, HIDDEN), generator=g_rep, device=dev) * 0.5).to(torch.bfloat16)
        g_rank = torch.Generator(device=dev).manual_seed(9500 + rows + rank)
        shared_in = (torch.randn((rows, HIDDEN), generator=g_rank, device=dev) * 0.2).to(
            torch.bfloat16
        )
        res_buf = res0.clone()
        out_buf = torch.empty_like(o)
        shared_buf = torch.empty_like(shared_in)

        # Warmup eager before capture.
        shared_buf.copy_(shared_in)
        op(
            o,
            weights["router"],
            weights["gscale"],
            weights["fc1_w"],
            weights["fc1_s"],
            weights["fc2_w"],
            weights["fc2_s"],
            weights["scale_c"],
            weights["alpha1"],
            weights["alpha2"],
            shared_buf,
            res_buf.clone(),
            weights["norm_w"],
            out_buf,
            ws,
        )
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fork_ev.record()
            with torch.cuda.stream(side):
                fork_ev.wait()
                shared_buf.copy_(shared_in)
                join_ev.record()
            op(
                o,
                weights["router"],
                weights["gscale"],
                weights["fc1_w"],
                weights["fc1_s"],
                weights["fc2_w"],
                weights["fc2_s"],
                weights["scale_c"],
                weights["alpha1"],
                weights["alpha2"],
                shared_buf,
                res_buf,
                weights["norm_w"],
                out_buf,
                ws,
                shared_ready_event=join_ev,
            )
        torch.cuda.synchronize()
        dist.barrier()

        ref_out, ref_res = _reference_tp4(o, shared_in, res0.clone(), weights)
        for rep in range(4):
            res_buf.copy_(res0)
            out_buf.zero_()
            g.replay()
            torch.cuda.synchronize()
            _assert_close(out_buf, ref_out, f"graph rows={rows} rep={rep} out")
            _assert_close(res_buf, ref_res, f"graph rows={rows} rep={rep} res")

    # 4. Verify use_pdl=False parity.
    ws_nopdl = build_persistent_tp4_workspace(
        rank, world, NUM_EXPERTS, INTER, max_m=16, eps=EPS, use_pdl=False, device=dev
    )
    assert ws_nopdl is not None, f"rank {rank}: use_pdl=False workspace returned None"
    g_rep = torch.Generator(device=dev).manual_seed(11000)
    o = (torch.randn((8, HIDDEN), generator=g_rep, device=dev) * 0.4).to(torch.bfloat16)
    res = (torch.randn((8, HIDDEN), generator=g_rep, device=dev) * 0.5).to(torch.bfloat16)
    shared = (torch.randn((8, HIDDEN), generator=g_rep, device=dev) * 0.2).to(torch.bfloat16)
    out = torch.empty_like(o)
    ref_out, ref_res = _reference_tp4(o, shared, res.clone(), weights)
    op(
        o,
        weights["router"],
        weights["gscale"],
        weights["fc1_w"],
        weights["fc1_s"],
        weights["fc2_w"],
        weights["fc2_s"],
        weights["scale_c"],
        weights["alpha1"],
        weights["alpha2"],
        shared,
        res,
        weights["norm_w"],
        out,
        ws_nopdl,
    )
    torch.cuda.synchronize()
    _assert_close(out, ref_out, "nopdl rows=8 out")
    _assert_close(res, ref_res, "nopdl rows=8 res")

    # 5. Negative is_valid checks.
    bad_o = torch.empty((25, HIDDEN), dtype=torch.bfloat16, device=dev)
    assert not op.is_valid(
        bad_o,
        weights["router"],
        weights["gscale"],
        weights["fc1_w"],
        weights["fc1_s"],
        weights["fc2_w"],
        weights["fc2_s"],
        weights["scale_c"],
        weights["alpha1"],
        weights["alpha2"],
        bad_o,
        bad_o,
        weights["norm_w"],
        bad_o,
        ws,
    )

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
