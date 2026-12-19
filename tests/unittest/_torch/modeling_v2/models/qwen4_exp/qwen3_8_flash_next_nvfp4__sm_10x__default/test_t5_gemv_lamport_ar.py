# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track T5 unit & 4-GPU SM103 verification tests for `bf16_gemv_lamport_ar`.

Covers:
  1. CPU-only geometry / deadlock-safety invariant (`grid_ctas <= sms - 4`, `<= 148` on 152-SM
     GB300), operand validation (`takes()`), SM-count safety rejection, and pure-FP32 reference.
  2. Real 4-GPU SM103 NVLink (TEP4, `world=4, K=1536`) bitwise parity vs `TepTpSum(bf16_gemv_pdl)`:
     - Eager M=1, 2, 3, 4 multi-scale + `-0.0` lanes + cross-rank equality.
     - Edge cases: all-zero, all `-0.0`, exact cross-rank cancellation to 0.0.
     - Mixed-M eager sequence (`4, 1, 1, 1, 4, 2, 3, 1`).
     - Non-multiple-of-3 CUDA graph seams (1, 2, 4, 5 launches) replayed 200x with rotating
       per-rank GPU skew (`torch.cuda._sleep`) and explicit hang deadline.
     - 51-layer chained cold-weight CUDA graph replayed 500x at M=1 and M=4 (0 bit diffs).
     - PDL modes (`use_pdl=True` with `early=False/True`, and `use_pdl=False`).
"""

from __future__ import annotations

import os
import socket
import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import bf16_gemv_pdl
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import bf16_gemv_lamport_ar as op
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import tep_finalize_allreduce as finar

pytestmark = pytest.mark.no_xdist

_GPUS_4 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or torch.cuda.get_device_capability() != (10, 3),
    reason="TEP4 fused GEMV+Lamport AR requires 4 SM103 GPUs in one NVLink domain",
)


# ---------------------------------------------------------------------------- CPU-only tests ---
@pytest.mark.cpu_only
def test_geometry_and_deadlock_safety_invariants():
    """Every supported `(k, cols_per_cta)` keeps `grid_ctas <= 148`, `threads <= 1024`,
    `MAX_ROWS * vecs_per_row <= 32` (fits in Warp 0), and 128B cache-line-isolated peer strides."""
    for k in op.SUPPORTED_K:
        for cols in op.SUPPORTED_COLS_PER_CTA:
            cpg = op.DEFAULT_COLS_PER_GROUP[(k, cols)]
            sc = op.DEFAULT_SMEM_COLS[(k, cols)]
            assert 0 <= sc <= cpg
            grid = op._grid_ctas_for_cols(cols)
            assert grid <= 148, f"K={k} cols={cols}: grid={grid} exceeds 148-CTA GB300 safety cap"
            g_threads = op._g_threads_for_k(k)
            assert cols % cpg == 0
            threads = (cols // cpg) * g_threads
            assert 32 <= threads <= 1024, f"K={k} cols={cols}: threads={threads}"
            lvec = op._lamport_vec_for_cols(cols)
            assert cols % lvec == 0
            vecs_per_row = cols // lvec
            assert op.MAX_ROWS * vecs_per_row <= 32, "Warp-0 scatter invariant violated"
            stride_b = op._peer_stride_bytes(cols)
            assert stride_b % 128 == 0 and stride_b >= op.MAX_ROWS * cols * 2
    # Rotated peer order must be a valid bijection over peers for world=4 and world=8
    for world in op.SUPPORTED_WORLDS:
        for d in range(world - 1):
            targets = [op._rotated_peers(r, world)[d] for r in range(world)]
            assert sorted(targets) == list(range(world)), f"incast at world={world} step={d}"
        for r in range(world):
            ps = op._rotated_peers(r, world)
            assert len(ps) == world - 1 and r not in ps and sorted(ps + [r]) == list(range(world))


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", op.SUPPORTED_K)
def test_takes_operand_validation(k: int):
    stub = object.__new__(op.TepGemvLamportAr)
    stub.k = k
    w_row = torch.empty((op.HIDDEN, k), dtype=torch.bfloat16)
    w_col = w_row.t()

    for m in range(1, op.MAX_ROWS + 1):
        a = torch.empty((m, k), dtype=torch.bfloat16)
        assert stub.takes(a, w_col)

    # Row-pitched mat_a with 16B-aligned row stride is accepted
    a_pitched = torch.empty((2, k + 16), dtype=torch.bfloat16)[:, :k]
    assert stub.takes(a_pitched, w_col)

    # Invalid row counts
    assert not stub.takes(torch.empty((0, k), dtype=torch.bfloat16), w_col)
    assert not stub.takes(torch.empty((op.MAX_ROWS + 1, k), dtype=torch.bfloat16), w_col)
    # Wrong K or N
    assert not stub.takes(torch.empty((1, k + 8), dtype=torch.bfloat16), w_col)
    assert not stub.takes(
        torch.empty((1, k), dtype=torch.bfloat16),
        torch.empty((op.HIDDEN + 16, k), dtype=torch.bfloat16).t(),
    )
    # Wrong layout (row-major mat_b instead of col-major weight.t())
    assert not stub.takes(
        torch.empty((1, k), dtype=torch.bfloat16),
        torch.empty((k, op.HIDDEN), dtype=torch.bfloat16),
    )
    # Wrong dtype
    assert not stub.takes(torch.empty((1, k), dtype=torch.float32), w_col)
    assert not stub.takes(
        torch.empty((1, k), dtype=torch.bfloat16),
        torch.empty((op.HIDDEN, k), dtype=torch.float16).t(),
    )


@pytest.mark.cpu_only
def test_build_refuses_insufficient_sms(monkeypatch):
    """`build()` fails fast if `grid_ctas > sms - 4` (collective deadlock guard)."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=100),
    )
    with pytest.raises(RuntimeError, match="deadlock-safe limit"):
        op.build(rank=0, k=1536, world=4, cols_per_cta=20, use_pdl=False)


@pytest.mark.cpu_only
def test_pdl_hoist_ordering_in_kernel_source():
    """Verify static weights stream before `griddepcontrol_wait()` and activations are read only
    after `griddepcontrol_wait()` (no producer race under PDL)."""
    import inspect

    src = inspect.getsource(op._GemvLamportArKernel.kernel)
    pos_prefetch = src.index("_prefetch_weights(")
    pos_wait = src.index("griddepcontrol_wait()")
    pos_gemv = src.index("_gemv_and_warp_reduce(")
    assert pos_prefetch < pos_wait < pos_gemv, (
        "PDL ordering violated: weights must stream before griddepcontrol_wait() and "
        "activations must be read only after griddepcontrol_wait()"
    )


@pytest.mark.cpu_only
def test_true_fp32_reference_sanitizes_neg_zero():
    """Reference turns all `-0.0` partials into `+0.0` (matching Lamport sentinel)."""
    a_list = [torch.full((2, 768), -0.0, dtype=torch.bfloat16) for _ in range(4)]
    b_list = [torch.full((op.HIDDEN, 768), -0.0, dtype=torch.bfloat16).t() for _ in range(4)]
    ref = op.true_fp32_gemv_ar_reference(a_list, b_list)
    assert ref.shape == (2, op.HIDDEN) and ref.dtype == torch.bfloat16
    assert bool((ref.view(torch.int16) == 0).all())


# ---------------------------------------------------------------------------- 4-GPU SM103 tests ---
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_stream(what: str, seconds: float = 120.0) -> None:
    done = torch.cuda.Event()
    done.record()
    deadline = time.monotonic() + seconds
    while not done.query():
        assert time.monotonic() < deadline, f"{what}: timed out after {seconds:.0f}s (hang)"
        time.sleep(0.005)


def _assert_bitwise(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    same = got.view(torch.int16) == want.view(torch.int16)
    assert bool(same.all()), f"{name}: {int((~same).sum())} of {same.numel()} lanes differ"


def _tep4_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    world = 4
    k = 1536
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    try:
        dev = torch.device("cuda", rank)
        gen = torch.Generator(device=dev).manual_seed(20261216 + rank * 73)
        tpsum = finar.build_tp_sum(rank, use_pdl=True, early=True, world=world)
        fused = op.build(rank=rank, k=k, world=world)

        # 1. Eager bitwise parity across M=1..4 with -0.0 lanes + cross-rank equality
        for m in range(1, op.MAX_ROWS + 1):
            for step in range(4):
                sc = 2.0 ** (step - 2)
                x = (torch.randn((m, k), generator=gen, device=dev) * sc).to(torch.bfloat16)
                w = (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * sc).to(torch.bfloat16)
                x[:, ::29] = -0.0
                w[::31, ::37] = -0.0
                w_t = w.t()
                ref = tpsum(bf16_gemv_pdl(x, w_t, pdl=True))
                got = fused(x, w_t)
                _assert_bitwise(f"eager M={m} step={step}", got, ref)
                everyone = [torch.empty_like(got) for _ in range(world)]
                dist.all_gather(everyone, got)
                for p, other in enumerate(everyone):
                    _assert_bitwise(f"rank-agree M={m} step={step} p={p}", got, other)

        # 2. Edge cases: zeros, -0.0, exact cross-rank cancellation
        for m in (1, 4):
            w_ones = torch.ones((op.HIDDEN, k), dtype=torch.bfloat16, device=dev).t()
            x_z = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
            x_nz = torch.full((m, k), -0.0, dtype=torch.bfloat16, device=dev)
            w_nz = torch.full((op.HIDDEN, k), -0.0, dtype=torch.bfloat16, device=dev).t()
            for cname, xa, wb in (
                ("zero", x_z, w_ones),
                ("x_negz", x_nz, w_ones),
                ("both_negz", x_nz, w_nz),
            ):
                _assert_bitwise(
                    f"edge {cname} M={m}",
                    fused(xa, wb),
                    tpsum(bf16_gemv_pdl(xa, wb, pdl=False)),
                )
            g_sh = torch.Generator(device=dev).manual_seed(555 + m)
            xb = torch.randn((m, k), generator=g_sh, device=dev).to(torch.bfloat16)
            wb = torch.randn((op.HIDDEN, k), generator=g_sh, device=dev).to(torch.bfloat16).t()
            xs = xb if (rank % 2 == 0) else -xb
            _assert_bitwise(
                f"edge cancel M={m}",
                fused(xs, wb),
                tpsum(bf16_gemv_pdl(xs, wb, pdl=False)),
            )

        # 3. Mixed-M eager sequence (verify M=4 + 3 draft M=1 + M=2, 3)
        for m in (4, 1, 1, 1, 4, 2, 3, 1, 4):
            x = (torch.randn((m, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            w_t = (
                (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * 0.25)
                .to(torch.bfloat16)
                .t()
            )
            _assert_bitwise(f"mixed M={m}", fused(x, w_t), tpsum(bf16_gemv_pdl(x, w_t, pdl=True)))

        # 4. Non-multiple-of-3 CUDA graph seams (1, 2, 4, 5 launches) replayed 200x with skew
        stream = torch.cuda.Stream(device=dev)
        for n in (1, 2, 4, 5):
            m = 4 if n % 2 == 0 else 1
            xs, ws, refs = [], [], []
            for _ in range(n):
                x = (torch.randn((m, k), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
                w_t = (
                    (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * 0.1)
                    .to(torch.bfloat16)
                    .t()
                )
                xs.append(x)
                ws.append(w_t)
                refs.append(tpsum(bf16_gemv_pdl(x, w_t, pdl=True)))
            torch.cuda.synchronize(dev)
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
                outs = []
                for idx in range(n):
                    if idx % world == rank:
                        torch.cuda._sleep(6000)
                    outs.append(fused(xs[idx], ws[idx]))
            torch.cuda.current_stream(dev).wait_stream(stream)
            bad = torch.zeros((), dtype=torch.int64, device=dev)
            for _ in range(200):
                g.replay()
                for got, ref in zip(outs, refs):
                    bad += (got.view(torch.int16) != ref.view(torch.int16)).sum()
            _wait_stream(f"seam n={n}")
            assert int(bad.item()) == 0, f"seam n={n}: {int(bad.item())} lanes differ"

        # 5. 51-layer chained cold-weight CUDA graph replayed 500x at M=1 and M=4
        n_layers = 51
        scale = (world * k) ** -0.5
        for m in (1, 4):
            x0 = (torch.randn((m, k), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
            ws = [
                (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * scale)
                .to(torch.bfloat16)
                .t()
                for _ in range(n_layers)
            ]
            cur = x0
            refs = []
            for i in range(n_layers):
                y = tpsum(bf16_gemv_pdl(cur, ws[i], pdl=True))
                refs.append(y)
                cur = y.reshape(-1)[: m * k].view(m, k)
            torch.cuda.synchronize(dev)
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
                cur_f = x0
                outs = []
                for i in range(n_layers):
                    y = fused(cur_f, ws[i])
                    outs.append(y)
                    cur_f = y.reshape(-1)[: m * k].view(m, k)
            torch.cuda.current_stream(dev).wait_stream(stream)
            for _ in range(500):
                g.replay()
            _wait_stream(f"51-layer chain M={m}")
            for i in range(n_layers):
                _assert_bitwise(f"51-layer M={m} layer={i}", outs[i], refs[i])

        # 6. Drive world==4 certified CELLS of bf16_gemv_lamport_ar (incl. explicit out= buffer)
        for cell in op.bf16_gemv_lamport_ar.CELLS:
            if cell.spec["world"] != world:
                continue
            cm = cell.spec["m"]
            ck = cell.spec["k"]
            assert ck == k
            x = (torch.randn((cm, ck), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            w_t = (
                (torch.randn((op.HIDDEN, ck), generator=gen, device=dev) * 0.25)
                .to(torch.bfloat16)
                .t()
            )
            op.bf16_gemv_lamport_ar.is_valid(x, w_t, fused)
            out_buf = torch.empty((cm, op.HIDDEN), dtype=torch.bfloat16, device=dev)
            got = fused(x, w_t, out=out_buf)
            assert got.data_ptr() == out_buf.data_ptr()
            _assert_bitwise(f"CELLS({cell.why})", got, tpsum(bf16_gemv_pdl(x, w_t, pdl=True)))

        # 7. Verify non-early PDL and PDL-off modes
        for use_pdl, early in ((True, False), (False, False)):
            alt = op.build(rank=rank, k=k, use_pdl=use_pdl, early=early, world=world)
            x = (torch.randn((4, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            w_t = (
                (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * 0.25)
                .to(torch.bfloat16)
                .t()
            )
            _assert_bitwise(
                f"pdl={use_pdl} early={early}",
                alt(x, w_t),
                tpsum(bf16_gemv_pdl(x, w_t, pdl=use_pdl)),
            )

        torch.cuda.synchronize(dev)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", op.bf16_gemv_lamport_ar.CELLS, ids=lambda c: c.why)
def test_bf16_gemv_lamport_ar_cells_spec(cell):
    spec = cell.spec
    assert spec["world"] in (4, 8)
    assert spec["k"] == (1536 if spec["world"] == 4 else 768)
    assert spec["n"] == op.HIDDEN
    assert 1 <= spec["m"] <= op.MAX_ROWS


@_GPUS_4
def test_tep4_bitwise_parity_and_graph_replays():
    import torch.multiprocessing as mp

    ctx = mp.spawn(_tep4_worker, args=(_free_port(),), nprocs=4, join=False)
    deadline = time.monotonic() + 360.0
    while not ctx.join(timeout=1.0):
        if time.monotonic() >= deadline:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
            raise TimeoutError("_tep4_worker timed out after 360s")
