# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's CUDA-IPC decode collectives (ops/comm/ipc.py, csrc/ipcComm*) on 2 and 4 GPUs.

Each case spawns one process per rank with an NCCL torch.distributed group and checks, against
torch.distributed (all_gather of every rank's input, then the reference arithmetic in PyTorch, and all_reduce):
  * FP32 all-reduce: bitwise the rank-order sum ((x0 + x1) + x2) + x3 in every mode, close to NCCL's all_reduce;
  * BF16 wire: bitwise bf16_rn(rank-order FP32 sum of bf16(x_r)) for BF16 and FP32 inputs, bitwise
    bf16(FP32 all-reduce) for a BF16 partial (the wo_b claim), the + add form, the MoE precision class vs NCCL;
  * byte all-gather and the one-owner sum: bitwise all_gather_into_tensor / all_reduce;
  * the pair-reduce fold: bitwise the BF16 wire of the PyTorch pair reduce;
  * CUDA-graph capture on the noted forward stream and replays of several graphs in turn (epochs keep advancing),
    the gate (None outside capture / on a side stream), and calls across the 2^32 epoch wraparound.
"""

import os
import socket
import traceback
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4."
    "v41_flash_1017__sm_120__tp4_moetp2ep2"
)
HIDDEN = 4096
MAX_ROWS = 128


def _ipc():
    import importlib

    return importlib.import_module(f"{_TARGET}.ops.comm.ipc")


def _kernels_available() -> bool:
    try:
        import importlib

        native = importlib.import_module(f"{_TARGET}.native").native_ops
        return hasattr(native, "ipc_all_reduce_f32")
    except Exception:  # noqa: BLE001 - the library or the target is not built here
        return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---- references -------------------------------------------------------------------------------------------------


def _gather(x: torch.Tensor, world: int) -> list:
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    return parts


def _rank_order_sum(parts: list) -> torch.Tensor:
    acc = parts[0].float().clone()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc


def _bf16_wire_ref(parts: list, add=None) -> torch.Tensor:
    acc = _rank_order_sum([p.to(torch.bfloat16) for p in parts])
    if add is not None:
        acc = acc + add.float()
    return acc.to(torch.bfloat16)


def _pair_reduce_ref(c, pos, ktop, rows, pre):
    big = 1 << 30
    p = pos.view(rows, ktop).to(torch.int64)
    p = torch.where(p < 0, torch.full_like(p, big), p).sort(dim=1).values
    y = torch.zeros(rows, c.shape[1], dtype=torch.float32, device=c.device)
    for k in range(ktop):
        col = p[:, k]
        valid = col < big
        rows_c = c[col.clamp(max=c.shape[0] - 1)].float()
        y = y + torch.where(valid[:, None], rows_c, torch.zeros_like(rows_c))
    if pre is not None:
        y = y + pre
    return y


# ---- cases (run on every rank) ----------------------------------------------------------------------------------


def _case_eager(ipc, rank, world):
    dev = torch.device("cuda", rank)
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    shared = torch.Generator(device=dev).manual_seed(7)
    f32_one_cap = ipc.ipc_route()["f32"]["cap"][0]
    bf16_one_cap = ipc.ipc_route()["bf16"]["cap"][0]
    for rows in (1, 2, 3, 4, 8, 16, 23, 24, 32, 64, 128):
        x = torch.randn(rows, HIDDEN, device=dev, generator=g)
        parts = _gather(x, world)
        ref = _rank_order_sum(parts)
        got = ipc.all_reduce_f32_raw(x)
        assert torch.equal(got, ref), ("f32", rows)
        nccl = x.clone()
        dist.all_reduce(nccl)
        torch.testing.assert_close(got, nccl, rtol=1e-5, atol=1e-5)
        for mode in (0, 1, 2):
            if mode == 0 and x.numel() > f32_one_cap:
                continue
            assert torch.equal(ipc.all_reduce_f32_raw(x, mode), ref), ("f32 mode", mode, rows)
        xi = x.clone()
        ipc.all_reduce_f32_raw(xi, inplace=True)
        assert torch.equal(xi, ref), ("f32 in place", rows)

        y = x.to(torch.bfloat16)
        want = _bf16_wire_ref(parts)
        for mode in (0, 1):
            if mode == 0 and y.numel() > bf16_one_cap:
                continue
            assert torch.equal(ipc.sum_bf16_raw(y, mode), want), ("bf16", mode, rows)
            # an FP32 partial is rounded once (RNE) in the copy-in: the same wire bits
            assert torch.equal(ipc.sum_bf16_raw(x, mode), want), ("bf16 f32-in", mode, rows)
        # the wo_b claim: BF16 wire of a BF16 partial == bf16(FP32 all-reduce of it)
        assert torch.equal(ipc.sum_bf16_raw(y), ipc.all_reduce_f32_raw(y.float()).to(torch.bfloat16)), rows
        # the MoE precision class against NCCL's FP32 all_reduce
        rel = (ipc.sum_bf16_raw(x).float() - nccl).norm() / nccl.norm()
        assert rel < 1e-2, ("moe rel_l2", rows, float(rel))
        add = torch.randn(rows, HIDDEN, device=dev, generator=shared).to(torch.bfloat16)
        assert torch.equal(ipc.sum_bf16_raw(y, add=add), _bf16_wire_ref(parts, add)), ("bf16 + add", rows)

    for b in (4, 8, 33, 128):
        t = torch.randint(0, 1 << 40, (-(-b // world), 64), device=dev, generator=g, dtype=torch.int64)
        ref = torch.empty((world * t.shape[0], 64), dtype=t.dtype, device=dev)
        dist.all_gather_into_tensor(ref, t)
        assert torch.equal(ipc.all_gather_bytes_raw(t), ref), ("all_gather", b)

    for rows in (4, 8, 64):
        full = torch.randn(rows, HIDDEN, device=dev, generator=shared).to(torch.bfloat16)
        owner = (torch.arange(HIDDEN, device=dev) % world == rank)[None, :]
        local = torch.where(owner, full, torch.zeros_like(full))
        nccl = local.clone()
        dist.all_reduce(nccl)
        got = ipc.sum_bf16_raw(local)
        assert torch.equal(got, full) and torch.equal(got, nccl), ("one owner", rows)

    ktop = 6
    for rows in (8, 16):
        for cdt in (torch.float32, torch.bfloat16):
            for with_pre in (False, True):
                npairs = rows * ktop
                c = torch.randn(npairs, HIDDEN, device=dev, generator=g).to(cdt)
                pos = torch.randperm(npairs, device=dev, generator=g).to(torch.int32)
                pos[::5] = -1  # absent slots
                pre = torch.randn(rows, HIDDEN, device=dev, generator=g) if with_pre else None
                y = _pair_reduce_ref(c, pos, ktop, rows, pre)
                for mode in (0, 1):
                    if mode == 0 and y.numel() > bf16_one_cap:
                        continue
                    got = ipc.sum_bf16_pr_raw(c, pos, ktop, rows, pre, mode)
                    assert torch.equal(got, ipc.sum_bf16_raw(y, mode)), ("pair fold", rows, cdt, with_pre, mode)


def _case_graph(ipc, rank, world):
    dev = torch.device("cuda", rank)
    graphs = {}
    for rows in (2, 8, 32):
        bufs = {
            "attn": torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev),
            "f32": torch.zeros(rows, HIDDEN, dtype=torch.float32, device=dev),
            "moe": torch.zeros(rows, HIDDEN, dtype=torch.float32, device=dev),
            "idx": torch.zeros(-(-rows // world) if rows >= 4 else 4, 64, dtype=torch.int64, device=dev),
        }
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ipc.note_forward()
            outs = {k: ipc.ipc_combine(bufs[k], k) for k in ("attn", "f32", "moe")}
            outs["idx"] = ipc.ipc_all_gather_rows(bufs["idx"], batch=max(rows, 4))
            assert all(v is not None for v in outs.values()), rows
            cur = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                assert ipc.ipc_combine(bufs["f32"], "f32") is None  # never on a side stream
            cur.wait_stream(side)
        graphs[rows] = (graph, bufs, outs)
    ipc.note_forward()  # an eager forward clears the noted stream
    assert ipc.ipc_combine(graphs[8][1]["f32"], "f32") is None  # eager, outside ipc_eager()

    order = [2, 8, 32, 8, 2, 32, 32, 8]  # the same order on every rank
    for step, rows in enumerate(order):
        graph, bufs, outs = graphs[rows]
        g = torch.Generator(device=dev).manual_seed(100 * step + rank)
        for k in ("attn", "f32", "moe"):
            bufs[k].copy_(torch.randn(bufs[k].shape, device=dev, generator=g))
        bufs["idx"].copy_(torch.randint(0, 1 << 40, bufs["idx"].shape, device=dev, generator=g))
        graph.replay()
        torch.cuda.synchronize()
        attn_parts = _gather(bufs["attn"], world)
        f32_parts = _gather(bufs["f32"], world)
        moe_parts = _gather(bufs["moe"], world)
        assert torch.equal(outs["attn"], _bf16_wire_ref(attn_parts)), ("attn", step)
        assert torch.equal(outs["f32"], _rank_order_sum(f32_parts)), ("f32", step)
        lo, hi = ipc.MOE_BF16_BAND
        want_moe = (
            _bf16_wire_ref(moe_parts)
            if lo <= rows <= hi
            else _rank_order_sum(moe_parts).to(torch.bfloat16)
        )
        assert torch.equal(outs["moe"], want_moe), ("moe", step)
        ref_idx = torch.empty_like(outs["idx"])
        dist.all_gather_into_tensor(ref_idx, bufs["idx"])
        assert torch.equal(outs["idx"], ref_idx), ("idx", step)


def _case_gates_and_wraparound(ipc, rank, world):
    dev = torch.device("cuda", rank)
    x = torch.randn(8, HIDDEN, device=dev)
    assert ipc.ipc_combine(x, "f32") is None  # not capturing
    with ipc.ipc_eager():
        assert ipc.ipc_combine(x, "f32") is not None
        assert ipc.ipc_combine(torch.randn(MAX_ROWS + 1, HIDDEN, device=dev), "f32") is None
        assert ipc.ipc_combine(x.t(), "f32") is None  # not contiguous
        assert ipc.ipc_combine(x.to(torch.bfloat16), "f32") is None  # FP32 only
        assert ipc.ipc_combine(x, "moe", add=torch.zeros_like(x)) is None  # add must be BF16
        assert ipc.ipc_one_owner_sum(x.to(torch.bfloat16), batch=2) is None  # below the small band
        assert ipc.ipc_moe_pair_combine(x, torch.zeros(4, dtype=torch.int32, device=dev), 1, 4) is None  # band 8
        with pytest.raises(ValueError):
            ipc.ipc_combine(x, "nope")
    ipc.seed_epoch((1 << 32) - 3)
    g = torch.Generator(device=dev).manual_seed(rank)
    for step in range(6):
        rows = (1, 8, 32)[step % 3]
        x = torch.randn(rows, HIDDEN, device=dev, generator=g)
        parts = _gather(x, world)
        assert torch.equal(ipc.all_reduce_f32_raw(x), _rank_order_sum(parts)), ("wrap f32", step)
        assert torch.equal(ipc.sum_bf16_raw(x), _bf16_wire_ref(parts)), ("wrap bf16", step)
        t = torch.full((4, 4), rank * 10 + step, dtype=torch.int32, device=dev)
        ref = torch.empty((world * 4, 4), dtype=torch.int32, device=dev)
        dist.all_gather_into_tensor(ref, t)
        assert torch.equal(ipc.all_gather_bytes_raw(t), ref), ("wrap ag", step)


CASES = {
    "eager": _case_eager,
    "graph": _case_graph,
    "gates_and_wraparound": _case_gates_and_wraparound,
}


def _worker(rank, world, port, case):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TLLM_DISABLE_MPI"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, timeout=timedelta(seconds=300), device_id=torch.device("cuda", rank)
    )
    ipc = None
    try:
        ipc = _ipc()
        route = ipc.init_ipc_collectives(group=dist.group.WORLD, hidden=HIDDEN, max_rows=MAX_ROWS)
        assert route["route"] == "ipc" and route.get("self_check") == "ok", route
        with torch.inference_mode():
            CASES[case](ipc, rank, world)
        torch.cuda.synchronize()
        dist.barrier()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if ipc is not None and ipc.ipc_ready():
            ipc.close_ipc_collectives()
        dist.destroy_process_group()


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("world", [2, 4])
def test_ipc_collectives(world, case):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    if any(torch.cuda.get_device_capability(d)[0] != 12 for d in range(world)):
        pytest.skip("the target's kernels are built for SM120")
    if any(
        not torch.cuda.can_device_access_peer(a, b) for a in range(world) for b in range(world) if a != b
    ):
        pytest.skip("needs GPU peer access between all ranks")
    if not _kernels_available():
        pytest.skip("the target's native library (with csrc/ipcComm*) is not built")
    mp.spawn(_worker, args=(world, _free_port(), case), nprocs=world, join=True)
