# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-3 Track W3-A unit & 4-GPU SM103 NVLS verification tests for `nvls_multimem_gemv_finar`.

Covers:
  1. CPU-only tests:
     - Default-off env switch (`TRTLLM_QWEN4_EXP_TEP_NVLS_MULTIMEM`).
     - Geometry, deadlock-safety (`<= 148` CTAs on 152-SM GB300), and shared-arena slice sizing.
     - Operand validation (`takes` / `takes_shared`) across all 3 ops.
     - SM-count safety rejection on `build_gemv_ar`, `build_finar`, `build_tp_sum`.
     - PDL hoist ordering (`_prefetch_weights` < `griddepcontrol_wait` < `_gemv_and_warp_reduce`)
       and alias-free zero-`fence.proxy.alias` epilogue invariants.
  2. Real 4-GPU SM103 NVLS multicast (`world=4, K=1536`) tests via shared `build_bundle()`:
     - Bitwise parity (`0` bit diffs) for `TepNvlsGemvAr` (M=1..4, incl. disjoint M=1 C=24 slice),
       `TepNvlsFinar` (sh=0 & sh=1, empty FC2 window, 2B-shifted wts, small & mid regimes), and
       `TepNvlsTpSum` (M=1, 4, 16, 32, 64 across small & mid regimes).
     - Non-multiple-of-3 CUDA-graph seams (1, 2, 4, 5 launches) replayed 1,000x with rotating
       per-rank skew (`torch.cuda._sleep`) and explicit hang deadline -> 0 bit diffs.
     - Full 102-collective b=1 k=3 step graph (48x Finar M=4 + 48x GemvAr M=4 + 3x GemvAr M=1 +
       3x TpSum M=1) replayed 1,000x -> 0 bit diffs.
"""

from __future__ import annotations

import inspect
import os
import socket
import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import bf16_gemv_pdl
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import bf16_gemv_lamport_ar as t5_mod
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import nvls_multimem_gemv_finar as op
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    tep_finalize_allreduce as finar_mod,
)

pytestmark = pytest.mark.no_xdist

_GPUS_4 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or torch.cuda.get_device_capability() != (10, 3)
    or not op.is_nvls_multicast_supported(0),
    reason="W3-A NVLS tests require 4 SM103 GPUs with NVLink Switch multicast support",
)


# ---------------------------------------------------------------------------- CPU-only tests ---
@pytest.mark.cpu_only
def test_default_off_env_switch(monkeypatch):
    monkeypatch.delenv(op.TEP_NVLS_MULTIMEM_ENV, raising=False)
    assert not op.nvls_multimem_enabled()
    monkeypatch.setenv(op.TEP_NVLS_MULTIMEM_ENV, "0")
    assert not op.nvls_multimem_enabled()
    monkeypatch.setenv(op.TEP_NVLS_MULTIMEM_ENV, "1")
    assert op.nvls_multimem_enabled()


@pytest.mark.cpu_only
def test_geometry_deadlock_and_shared_arena_invariants():
    safe_ctas = 152 - 4  # 148 on GB300
    for world in op.SUPPORTED_WORLDS:
        k = 1536 if world == 4 else 768
        for cols in t5_mod.SUPPORTED_COLS_PER_CTA:
            assert t5_mod._grid_ctas_for_cols(cols) <= safe_ctas
        # Finar small & mid regimes strictly <= safe_ctas
        assert op._FINAR_SMALL_MAX * (op.HIDDEN // op.FINAR_DEFAULT_CHUNK) <= safe_ctas
        assert op.FINAR_MAX_ROWS * (op.HIDDEN // op.FINAR_MID_CHUNK) <= safe_ctas
        assert op._FINAR_MID_BASE + op.FINAR_MAX_ROWS <= op._FINAR_TOTAL_ROWS
        # TpSum small & mid regimes strictly <= safe_ctas
        assert op._TPSUM_SMALL_MAX * (op.HIDDEN // op.TPSUM_DEFAULT_CHUNK) <= safe_ctas
        assert op.TPSUM_MAX_ROWS * (op.HIDDEN // op.TPSUM_MID_CHUNK) <= safe_ctas
        assert op._TPSUM_MID_BASE + op.TPSUM_MAX_ROWS <= op._TPSUM_TOTAL_ROWS
        # Shared arena budget covers all 3 disjoint slices
        budget = op.recommended_shared_arena_bytes(world, k)
        need = (
            op._align_up(op._gemv_slice_bytes(20, world), 4096)
            + (op._align_up(op._gemv_slice_bytes(24, world), 4096) if k == 1536 else 0)
            + op._align_up(op._finar_slice_bytes(world, op._FINAR_TOTAL_ROWS), 4096)
            + op._align_up(op._finar_slice_bytes(world, op._TPSUM_TOTAL_ROWS), 4096)
        )
        assert budget >= need


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", op.SUPPORTED_K)
def test_takes_operand_validation(k: int):
    # GemvAr
    g = object.__new__(op.TepNvlsGemvAr)
    g.k = k
    w_col = torch.empty((op.HIDDEN, k), dtype=torch.bfloat16).t()
    for m in range(1, op.GEMV_MAX_ROWS + 1):
        assert g.takes(torch.empty((m, k), dtype=torch.bfloat16), w_col)
    assert not g.takes(torch.empty((0, k), dtype=torch.bfloat16), w_col)
    assert not g.takes(torch.empty((op.GEMV_MAX_ROWS + 1, k), dtype=torch.bfloat16), w_col)
    assert not g.takes(torch.empty((1, k), dtype=torch.float32), w_col)
    assert not g.takes(
        torch.empty((1, k), dtype=torch.bfloat16), torch.empty((k, op.HIDDEN), dtype=torch.bfloat16)
    )

    # Finar
    f = object.__new__(op.TepNvlsFinar)
    f.max_rows = op.FINAR_MAX_ROWS
    f.fn_shared = object()
    fc2 = torch.empty((12, op.HIDDEN), dtype=torch.bfloat16)
    wts = torch.empty((4, op.TOP_K), dtype=torch.bfloat16)
    perm = torch.empty((4, op.TOP_K), dtype=torch.int32)
    assert f.takes(fc2, wts, perm, 4)
    assert not f.takes(fc2, wts, perm, 0)
    assert not f.takes(fc2, wts, perm, op.FINAR_MAX_ROWS + 1)
    sh = torch.empty((4, op.HIDDEN), dtype=torch.float32)
    gt = torch.empty((4, 1), dtype=torch.bfloat16)
    assert f.takes_shared(sh, gt, 4)
    assert not f.takes_shared(sh.to(torch.bfloat16), gt, 4)

    # TpSum
    t = object.__new__(op.TepNvlsTpSum)
    t.max_rows = op.TPSUM_MAX_ROWS
    assert t.takes(torch.empty((4, op.HIDDEN), dtype=torch.bfloat16))
    assert t.takes(torch.empty((4, op.HIDDEN + 16), dtype=torch.bfloat16)[:, : op.HIDDEN])
    assert not t.takes(torch.empty((0, op.HIDDEN), dtype=torch.bfloat16))
    assert not t.takes(torch.empty((op.TPSUM_MAX_ROWS + 1, op.HIDDEN), dtype=torch.bfloat16))
    assert not t.takes(torch.empty((4, op.HIDDEN), dtype=torch.float32))


@pytest.mark.cpu_only
def test_build_refuses_insufficient_sms(monkeypatch):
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
        op.build_gemv_ar(rank=0, k=1536, world=4, cols_per_cta=20, use_pdl=False)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=8),
    )
    with pytest.raises(RuntimeError, match="insufficient SMs"):
        op.build_finar(rank=0, world=4, use_pdl=False)
    with pytest.raises(RuntimeError, match="insufficient SMs"):
        op.build_tp_sum(rank=0, world=4, use_pdl=False)


@pytest.mark.cpu_only
def test_pdl_hoist_and_alias_free_invariants():
    src_g = inspect.getsource(op._NvlsGemvArKernel.kernel)
    assert (
        src_g.index("_prefetch_weights(")
        < src_g.index("griddepcontrol_wait()")
        < src_g.index("_gemv_and_warp_reduce(")
    )
    # Verify zero fence.proxy.alias in hot epilogues (alias-free rank-partitioned UC/MC design)
    assert "fence.proxy.alias" not in inspect.getsource(op._gemv_mcst_epilogue)
    assert "fence.proxy.alias" not in inspect.getsource(op._finar_mcst_epilogue)


# ---------------------------------------------------------------------------- 4-GPU SM103 NVLS tests ---
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_stream(what: str, seconds: float = 180.0) -> None:
    done = torch.cuda.Event()
    done.record()
    deadline = time.monotonic() + seconds
    while not done.query():
        assert time.monotonic() < deadline, f"{what}: timed out after {seconds:.0f}s (hang)"
        time.sleep(0.005)


def _assert_bitwise(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    same = got.view(torch.int16) == want.view(torch.int16)
    assert bool(same.all()), f"{name}: {int((~same).sum())} of {same.numel()} lanes differ"


def _make_finar_ops(gen, rank: int, world: int, rows: int, dev: torch.device, shared: bool):
    owner = (torch.arange(rows).unsqueeze(1) * 3 + torch.arange(op.TOP_K).unsqueeze(0)) % world
    mine = owner == rank
    cnt = int(mine.sum())
    perm = torch.full((rows, op.TOP_K), -1, dtype=torch.int32)
    perm[mine] = torch.randperm(cnt + 4)[:cnt].to(torch.int32)
    fc2 = (torch.randn((cnt + 4, op.HIDDEN), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
    fc2[:, ::37] = -0.0
    wts = (torch.rand((rows, op.TOP_K), generator=gen, device=dev) * 0.2 + 0.05).to(torch.bfloat16)
    if not shared:
        return fc2, wts, perm.to(dev), None, None
    sh = torch.randn((rows, op.HIDDEN), generator=gen, device=dev) * 0.25
    gt = torch.randn((rows, 8), generator=gen, device=dev).to(torch.bfloat16)[:, 3:4]
    return fc2, wts, perm.to(dev), sh, gt


def _tep4_nvls_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    world = 4
    k = 1536
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    arena = None
    try:
        dev = torch.device("cuda", rank)
        gen = torch.Generator(device=dev).manual_seed(20261216 + rank * 97)

        # Baselines
        base_tpsum = finar_mod.build_tp_sum(rank, use_pdl=True, early=True, world=world)
        base_finar = finar_mod.build(rank, use_pdl=True, early=False, with_shared=True, world=world)
        base_gemv = t5_mod.build(rank=rank, k=k, world=world)

        # Shared single-arena NVLS bundle
        arena, gemv_nvls, finar_nvls, tpsum_nvls = op.build_bundle(
            rank=rank, k=k, world=world, use_pdl=True, with_shared=True
        )
        assert gemv_nvls.m1_cols_per_cta == 24 and gemv_nvls.m1_counters is not None

        # 1. GemvAr eager parity M=1..4 + edge cases + mixed-M sequence
        for m in range(1, op.GEMV_MAX_ROWS + 1):
            for step in range(3):
                sc = 2.0 ** (step - 1)
                x = (torch.randn((m, k), generator=gen, device=dev) * sc).to(torch.bfloat16)
                w = (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * sc).to(torch.bfloat16)
                x[:, ::29] = -0.0
                w[::31, ::37] = -0.0
                w_t = w.t()
                ref = base_tpsum(bf16_gemv_pdl(x, w_t, pdl=True))
                got = gemv_nvls(x, w_t)
                _assert_bitwise(f"gemv eager M={m} step={step}", got, ref)
                everyone = [torch.empty_like(got) for _ in range(world)]
                dist.all_gather(everyone, got)
                for p, other in enumerate(everyone):
                    _assert_bitwise(f"gemv rank-agree M={m} p={p}", got, other)

        # Edge cases: zero, -0.0, exact cancellation
        for m in (1, 4):
            w_ones = torch.ones((op.HIDDEN, k), dtype=torch.bfloat16, device=dev).t()
            x_nz = torch.full((m, k), -0.0, dtype=torch.bfloat16, device=dev)
            _assert_bitwise(f"gemv negz M={m}", gemv_nvls(x_nz, w_ones), base_gemv(x_nz, w_ones))
            g_sh = torch.Generator(device=dev).manual_seed(4242 + m)
            xb = torch.randn((m, k), generator=g_sh, device=dev).to(torch.bfloat16)
            wb = torch.randn((op.HIDDEN, k), generator=g_sh, device=dev).to(torch.bfloat16).t()
            xs = xb if (rank % 2 == 0) else -xb
            _assert_bitwise(f"gemv cancel M={m}", gemv_nvls(xs, wb), base_gemv(xs, wb))

        # Mixed-M sequence hitting both C=24 (M=1) and C=20 (M=2..4) disjoint slices
        for m in (4, 1, 1, 1, 4, 2, 3, 1, 4, 1, 4):
            x = (torch.randn((m, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            w_t = (
                (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * 0.25)
                .to(torch.bfloat16)
                .t()
            )
            _assert_bitwise(f"gemv mixed M={m}", gemv_nvls(x, w_t), base_gemv(x, w_t))

        # 2. Finar eager parity across small (M=1,4) & mid (M=16,32) regimes, sh=0/1, empty FC2, shifted wts
        for rows in (1, 4, 16, 32):
            for sh_flag in (False, True):
                for slot in range(op.SLOTS):
                    fc2, wts, perm, sh, gt = _make_finar_ops(gen, rank, world, rows, dev, sh_flag)
                    got = finar_nvls(fc2, wts, perm, rows, slot, shared=sh, gate=gt)
                    ref = base_finar(fc2, wts, perm, rows, slot, shared=sh, gate=gt)
                    _assert_bitwise(f"finar M={rows} sh={sh_flag} slot={slot}", got, ref)

        # Empty FC2 window on rank 0 + 2-byte offset wts on ranks 1..3
        for slot in range(op.SLOTS):
            fc2, wts, perm, _, _ = _make_finar_ops(gen, rank, world, 4, dev, False)
            if rank == 0:
                fc2 = torch.empty((0, op.HIDDEN), dtype=torch.bfloat16, device=dev)
                perm = torch.full_like(perm, -1)
            else:
                st = torch.empty(wts.numel() + 1, dtype=torch.bfloat16, device=dev)
                shifted = st[1:].view(4, op.TOP_K)
                shifted.copy_(wts)
                assert shifted.data_ptr() % 4 == 2
                wts = shifted
            got = finar_nvls(fc2, wts, perm, 4, slot)
            ref = base_finar(fc2, wts, perm, 4, slot)
            _assert_bitwise(f"finar empty+shifted slot={slot}", got, ref)

        # 3. TpSum eager parity across small (1,4,16) & mid (32,64) regimes + pitched view
        for rows in (1, 4, 16, 32, 64):
            wide = (torch.randn((rows, op.HIDDEN + 32), generator=gen, device=dev) * 0.25).to(
                torch.bfloat16
            )
            wide[:, ::37] = -0.0
            x = wide[:, : op.HIDDEN]
            got = tpsum_nvls(x)
            ref = base_tpsum(x)
            _assert_bitwise(f"tpsum M={rows}", got, ref)

        # 4. Non-multiple-of-3 CUDA-graph seams (1, 2, 4, 5) x 1,000 replays with rotating skew
        stream = torch.cuda.Stream(device=dev)
        for n_seam in (1, 2, 4, 5):
            m = 4 if n_seam % 2 == 0 else 1
            xs = [
                (torch.randn((m, k), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
                for _ in range(n_seam)
            ]
            ws = [
                (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * 0.1)
                .to(torch.bfloat16)
                .t()
                for _ in range(n_seam)
            ]
            refs = [base_gemv(xs[i], ws[i]) for i in range(n_seam)]
            ts_xs = [
                (torch.randn((m, op.HIDDEN), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
                for _ in range(n_seam)
            ]
            ts_refs = [base_tpsum(ts_xs[i]) for i in range(n_seam)]
            torch.cuda.synchronize(dev)
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
                outs_g, outs_t = [], []
                for idx in range(n_seam):
                    if idx % world == rank:
                        torch.cuda._sleep(6000)
                    outs_g.append(gemv_nvls(xs[idx], ws[idx]))
                    outs_t.append(tpsum_nvls(ts_xs[idx]))
            torch.cuda.current_stream(dev).wait_stream(stream)
            bad = torch.zeros((), dtype=torch.int64, device=dev)
            for _ in range(1000):
                g.replay()
                for got, ref in zip(outs_g, refs):
                    bad += (got.view(torch.int16) != ref.view(torch.int16)).sum()
                for got, ref in zip(outs_t, ts_refs):
                    bad += (got.view(torch.int16) != ref.view(torch.int16)).sum()
            _wait_stream(f"seam n={n_seam} x1000")
            assert int(bad.item()) == 0, f"seam n={n_seam}: {int(bad.item())} bad lanes"

        # 5. Full 102-collective b=1 k=3 step graph replayed 1,000x -> 0 bit diffs!
        scale = (world * k) ** -0.5
        x4_0 = (torch.randn((4, k), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        w_trunk = [
            (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * scale).to(torch.bfloat16).t()
            for _ in range(48)
        ]
        w_draft = [
            (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * scale).to(torch.bfloat16).t()
            for _ in range(3)
        ]
        fin_layers = [_make_finar_ops(gen, rank, world, 4, dev, True) for _ in range(48)]
        draft_moe_xs = [
            (torch.randn((1, op.HIDDEN), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            for _ in range(3)
        ]

        # Eager reference step
        ref_all = []
        cur4 = x4_0
        for i in range(48):
            y = base_gemv(cur4, w_trunk[i])
            ref_all.append(y)
            cur4 = y.reshape(-1)[: 4 * k].view(4, k)
            fc, wt, pm, sh, gt = fin_layers[i]
            ref_all.append(base_finar(fc, wt, pm, 4, i % 3, shared=sh, gate=gt))
        cur1 = cur4[:1, :].contiguous()
        for i in range(3):
            y = base_gemv(cur1, w_draft[i])
            ref_all.append(y)
            cur1 = y.reshape(-1)[:k].view(1, k)
            ref_all.append(base_tpsum(draft_moe_xs[i]))
        torch.cuda.synchronize(dev)
        dist.barrier()

        g_step = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream), torch.cuda.graph(g_step, stream=stream):
            got_all = []
            cur4_n = x4_0
            for i in range(48):
                y = gemv_nvls(cur4_n, w_trunk[i])
                got_all.append(y)
                cur4_n = y.reshape(-1)[: 4 * k].view(4, k)
                fc, wt, pm, sh, gt = fin_layers[i]
                got_all.append(finar_nvls(fc, wt, pm, 4, i % 3, shared=sh, gate=gt))
            cur1_n = cur4_n[:1, :].contiguous()
            for i in range(3):
                y = gemv_nvls(cur1_n, w_draft[i])
                got_all.append(y)
                cur1_n = y.reshape(-1)[:k].view(1, k)
                got_all.append(tpsum_nvls(draft_moe_xs[i]))
        torch.cuda.current_stream(dev).wait_stream(stream)

        for _ in range(1000):
            g_step.replay()
        _wait_stream("102-collective b1k3 x1000")
        for idx, (got, ref) in enumerate(zip(got_all, ref_all)):
            _assert_bitwise(f"102-collective site={idx} after 1000x", got, ref)

        # Drive world==4 certified CELLS of nvls_gemv_ar, nvls_finar, nvls_tp_sum
        for cell in op.nvls_gemv_ar.CELLS:
            if cell.spec["world"] != world:
                continue
            cm = cell.spec["m"]
            x = (torch.randn((cm, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            w_t = (
                (torch.randn((op.HIDDEN, k), generator=gen, device=dev) * 0.25)
                .to(torch.bfloat16)
                .t()
            )
            op.nvls_gemv_ar.is_valid(x, w_t, gemv_nvls)
            out_buf = torch.empty((cm, op.HIDDEN), dtype=torch.bfloat16, device=dev)
            got = gemv_nvls(x, w_t, out=out_buf)
            assert got.data_ptr() == out_buf.data_ptr()
            _assert_bitwise(
                f"nvls_gemv_ar.CELLS({cell.why})", got, base_tpsum(bf16_gemv_pdl(x, w_t, pdl=True))
            )
        for cell in op.nvls_tp_sum.CELLS:
            if cell.spec["world"] != world:
                continue
            cr = cell.spec["rows"]
            x = (torch.randn((cr, op.HIDDEN), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
            op.nvls_tp_sum.is_valid(x, tpsum_nvls)
            out_buf = torch.empty((cr, op.HIDDEN), dtype=torch.bfloat16, device=dev)
            got = tpsum_nvls(x, out=out_buf)
            assert got.data_ptr() == out_buf.data_ptr()
            _assert_bitwise(f"nvls_tp_sum.CELLS({cell.why})", got, base_tpsum(x))
        for cell in op.nvls_finar.CELLS:
            if cell.spec["world"] != world:
                continue
            fc, wt, pm, sh, gt = fin_layers[0]
            use_sh = cell.spec["shared"]
            op.nvls_finar.is_valid(
                fc,
                wt,
                pm,
                cell.spec["rows"],
                0,
                finar_nvls,
                shared=sh if use_sh else None,
                gate=gt if use_sh else None,
            )

        torch.cuda.synchronize(dev)
        dist.barrier()
    finally:
        if arena is not None:
            arena.close()
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "wrapper, cell",
    [
        *((op.nvls_gemv_ar, c) for c in op.nvls_gemv_ar.CELLS),
        *((op.nvls_finar, c) for c in op.nvls_finar.CELLS),
        *((op.nvls_tp_sum, c) for c in op.nvls_tp_sum.CELLS),
    ],
    ids=lambda x: x.why if hasattr(x, "why") else type(x).__name__,
)
def test_nvls_multimem_cells_spec(wrapper, cell):
    assert cell.spec["world"] in (4, 8)
    assert wrapper.ARCHS == frozenset({op.Arch.SM_103})


@_GPUS_4
def test_tep4_nvls_bundle_bitwise_parity_and_1000x_aba():
    import torch.multiprocessing as mp

    ctx = mp.spawn(_tep4_nvls_worker, args=(_free_port(),), nprocs=4, join=False)
    deadline = time.monotonic() + 360.0
    while not ctx.join(timeout=1.0):
        if time.monotonic() >= deadline:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
            raise TimeoutError("_tep4_nvls_worker timed out after 360s")
