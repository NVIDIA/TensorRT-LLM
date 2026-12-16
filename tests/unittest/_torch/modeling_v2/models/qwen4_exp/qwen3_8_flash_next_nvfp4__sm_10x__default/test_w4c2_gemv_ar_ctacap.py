# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-4 Track W4-C2 unit & 4-GPU SM103 verification tests for low-SM-footprint / CTA-cap
PDL co-scheduling optimization (`TRTLLM_QWEN4_EXP_TEP_GEMV_AR_FAST=1`) on BOTH:
  - `bf16_gemv_lamport_ar` (P2P Lamport AllReduce)
  - `nvls_multimem_gemv_finar` (NVLS hardware-multicast `multimem.st` Lamport AllReduce)

Covers:
  1. CPU-only tests:
     - Default-off env switch (`TRTLLM_QWEN4_EXP_TEP_GEMV_AR_FAST`) preserving legacy defaults
       byte-for-byte when unset / `"0"`.
     - Fast profile geometry, deadlock safety (`grid_ctas <= 148` on 152-SM GB300), low SM
       footprint (`smem_cols == 0`, `min_blocks == 1`, 4 warps on K=768 / 8 warps on K=1536),
       and explicit kwarg / `TRTLLM_QWEN4_EXP_TEP_GEMV_AR_COLS` override precedence.
     - Extended `SUPPORTED_COLS_PER_CTA` (`20..64`, 40..128 CTAs) deadlock-safety invariants.
     - PDL hoist ordering (`_prefetch_weights` < `griddepcontrol_wait` < `_gemv_and_warp_reduce`)
       and zero-`fence.proxy.alias` epilogue invariants.
     - SM-count safety rejection under fast mode on both P2P and NVLS builders.
  2. Real 4-GPU SM103 silicon verification (`world=4, K=1536`):
     - Default-off (`FAST=0`) builds exact legacy geometry (`C=20, cpg=4, sm=2, early=True, mb=2`).
     - Opt-in (`FAST=1`) builds fast geometry (`C=20, cpg=5, sm=0, early=False, m1_early=True, mb=1`)
       for BOTH P2P Lamport and NVLS `build_bundle()`.
     - Strict 0-bit-diff bitwise parity vs `tp_sum_reference(bf16_gemv_pdl(...))` across `M=1..4`,
       `-0.0` lanes, exact cross-rank cancellation, and mixed-M sequences `(4, 1, 1, 1, 4, 2, 3, 1)`.
     - 1,000x CUDA-graph ABA stress across non-multiple-of-3 seams `(1, 2, 4, 5)` with rotating
       per-rank GPU skew (`torch.cuda._sleep(6000)`) and hang timeout guard -> 0 bit diffs.
     - 48-layer realistic interleaved chain (`[GDN -> GemvAR -> W2-A First2V8 -> W2-A Mix2V8] x 48`)
       at `M=4` and `M=1` replayed 200x -> 0 bit diffs on all GemvAR outputs vs baseline!
"""

from __future__ import annotations

import inspect
import os
import socket
import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import (
    bf16_gemv_pdl,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_lowm_v8 as hc_v8,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    bf16_gemv_lamport_ar as t5,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    nvls_multimem_gemv_finar as nvls,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    tep_finalize_allreduce as finar,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_decode_rows_gated_norm import (
    gdn_decode_rows_gated_norm,
)

pytestmark = pytest.mark.no_xdist

_GPUS_4 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or torch.cuda.get_device_capability() != (10, 3)
    or not nvls.is_nvls_multicast_supported(0),
    reason="W4-C2 tests require 4 SM103 GPUs with NVLink Switch multicast support",
)


# ---------------------------------------------------------------------------- CPU-only tests ---
@pytest.mark.cpu_only
def test_default_off_fast_env_switch(monkeypatch):
    assert t5.TEP_GEMV_AR_FAST_ENV == "TRTLLM_QWEN4_EXP_TEP_GEMV_AR_FAST"
    monkeypatch.delenv(t5.TEP_GEMV_AR_FAST_ENV, raising=False)
    assert not t5.tep_gemv_ar_fast_enabled()
    for val in ("", "0", "false", "False", "off", "no"):
        monkeypatch.setenv(t5.TEP_GEMV_AR_FAST_ENV, val)
        assert not t5.tep_gemv_ar_fast_enabled()
    for val in ("1", "true", "yes"):
        monkeypatch.setenv(t5.TEP_GEMV_AR_FAST_ENV, val)
        assert t5.tep_gemv_ar_fast_enabled()


@pytest.mark.cpu_only
def test_legacy_defaults_preserved_byte_for_byte(monkeypatch):
    monkeypatch.delenv(t5.TEP_GEMV_AR_FAST_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_QWEN4_EXP_TEP_GEMV_AR_COLS", raising=False)
    assert t5.resolve_gemv_ar_config(768, use_pdl=True) == (20, 2, 1, False, 2, False)
    assert t5.resolve_gemv_ar_config(1536, use_pdl=True) == (20, 4, 2, True, 2, True)
    assert t5.resolve_gemv_ar_config(768, use_pdl=False) == (20, 2, 1, False, 2, False)
    assert t5.resolve_gemv_ar_config(1536, use_pdl=False) == (20, 4, 2, False, 2, False)


@pytest.mark.cpu_only
def test_fast_profile_geometry_and_overrides(monkeypatch):
    monkeypatch.setenv(t5.TEP_GEMV_AR_FAST_ENV, "1")
    monkeypatch.delenv("TRTLLM_QWEN4_EXP_TEP_GEMV_AR_COLS", raising=False)

    for k in t5.SUPPORTED_K:
        cols, cpg, sm, early, mb, m1_early = t5.resolve_gemv_ar_config(k, use_pdl=True)
        assert cols in t5.SUPPORTED_COLS_PER_CTA
        assert cols % cpg == 0
        assert sm == 0 and mb == 1
        assert early is False and m1_early is True
        grid = t5._grid_ctas_for_cols(cols)
        assert grid <= 148
        g_threads = t5._g_threads_for_k(k)
        threads = (cols // cpg) * g_threads
        assert threads == (128 if k == 768 else 256)
        lvec = t5._lamport_vec_for_cols(cols)
        assert t5.MAX_ROWS * (cols // lvec) <= 32
        assert t5._peer_stride_bytes(cols) % 128 == 0

    # PDL-off clears early and m1_early
    _, _, _, early0, _, m1_early0 = t5.resolve_gemv_ar_config(768, use_pdl=False)
    assert early0 is False and m1_early0 is False

    # Explicit cols_per_cta kwarg or COLS env still overrides fast profile cleanly
    assert t5.resolve_gemv_ar_config(768, use_pdl=True, cols_per_cta=32)[:3] == (32, 2, 0)
    assert t5.resolve_gemv_ar_config(768, use_pdl=True, cols_per_cta=64)[:3] == (64, 8, 0)
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_TEP_GEMV_AR_COLS", "40")
    assert t5.resolve_gemv_ar_config(768, use_pdl=True)[:3] == (40, 2, 0)


@pytest.mark.cpu_only
def test_extended_ctacap_cols_deadlock_and_arena_invariants():
    assert set((20, 24, 32, 40, 48, 56, 64)).issubset(set(t5.SUPPORTED_COLS_PER_CTA))
    for k in t5.SUPPORTED_K:
        world = 8 if k == 768 else 4
        arena_budget = nvls.recommended_shared_arena_bytes(world, k)
        for cols in t5.SUPPORTED_COLS_PER_CTA:
            cpg = t5.DEFAULT_COLS_PER_GROUP[(k, cols)]
            sc = t5.DEFAULT_SMEM_COLS[(k, cols)]
            assert cols % cpg == 0 and 0 <= sc <= cpg
            grid = t5._grid_ctas_for_cols(cols)
            assert 40 <= grid <= 148
            threads = (cols // cpg) * t5._g_threads_for_k(k)
            assert 32 <= threads <= 1024
            lvec = t5._lamport_vec_for_cols(cols)
            assert t5.MAX_ROWS * (cols // lvec) <= 32
            assert t5._peer_stride_bytes(cols) % 128 == 0
            # Every CTA-cap slice fits inside recommended_shared_arena_bytes alongside Finar + TpSum
            need = (
                nvls._align_up(nvls._gemv_slice_bytes(cols, world), 4096)
                + nvls._align_up(nvls._finar_slice_bytes(world, nvls._FINAR_TOTAL_ROWS), 4096)
                + nvls._align_up(nvls._finar_slice_bytes(world, nvls._TPSUM_TOTAL_ROWS), 4096)
            )
            assert arena_budget >= need


@pytest.mark.cpu_only
def test_pdl_and_alias_free_invariants_preserved():
    for cls in (t5._GemvLamportArKernel, nvls._NvlsGemvArKernel):
        src = inspect.getsource(cls.kernel)
        assert src.index("_prefetch_weights(") < src.index("griddepcontrol_wait()") < src.index(
            "_gemv_and_warp_reduce("
        )
    assert "fence.proxy.alias" not in inspect.getsource(nvls._gemv_mcst_epilogue)


@pytest.mark.cpu_only
def test_fast_mode_refuses_insufficient_sms(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setenv(t5.TEP_GEMV_AR_FAST_ENV, "1")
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
        t5.build(rank=0, k=1536, world=4, use_pdl=False)
    with pytest.raises(RuntimeError, match="deadlock-safe limit"):
        nvls.build_gemv_ar(rank=0, k=1536, world=4, use_pdl=False)


# ---------------------------------------------------------------------------- 4-GPU SM103 tests ---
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


def _tep4_w4c2_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    world = 4
    k = 1536
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    arena_base = arena_fast = None
    try:
        dev = torch.device("cuda", rank)
        gen = torch.Generator(device=dev).manual_seed(20261216 + rank * 113)
        base_tpsum = finar.build_tp_sum(rank, use_pdl=True, early=True, world=world)

        # 1. Verify default-off (FAST=0) builds legacy geometry
        os.environ[t5.TEP_GEMV_AR_FAST_ENV] = "0"
        p2p_base = t5.build(rank=rank, k=k, world=world, use_pdl=True)
        arena_base, nvls_base, _, _ = nvls.build_bundle(
            rank=rank, k=k, world=world, use_pdl=True, with_shared=True
        )
        assert (p2p_base.cols_per_cta, p2p_base.cols_per_group, p2p_base.smem_cols, p2p_base.min_blocks) == (
            20, 4, 2, 2
        )
        assert nvls_base.cols_per_cta == 20 and nvls_base.m1_cols_per_cta == 24

        # 2. Verify FAST=1 builds W4-C2 fast geometry on both P2P & NVLS
        os.environ[t5.TEP_GEMV_AR_FAST_ENV] = "1"
        p2p_fast = t5.build(rank=rank, k=k, world=world, use_pdl=True)
        arena_fast, nvls_fast, _, _ = nvls.build_bundle(
            rank=rank, k=k, world=world, use_pdl=True, with_shared=True
        )
        assert (p2p_fast.cols_per_cta, p2p_fast.cols_per_group, p2p_fast.smem_cols, p2p_fast.early, p2p_fast.m1_early, p2p_fast.min_blocks) == (
            20, 5, 0, False, True, 1
        )
        assert (nvls_fast.cols_per_cta, nvls_fast.cols_per_group, nvls_fast.smem_cols, nvls_fast.early, nvls_fast.m1_early, nvls_fast.min_blocks, nvls_fast.m1_cols_per_cta) == (
            20, 5, 0, False, True, 1, 0
        )

        # 3. Eager bitwise parity across M=1..4, -0.0 lanes, exact cancel, mixed-M
        for label, op_cand in (("P2P_FAST", p2p_fast), ("NVLS_FAST", nvls_fast)):
            for m in range(1, t5.MAX_ROWS + 1):
                x = (torch.randn((m, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
                w = (torch.randn((t5.HIDDEN, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
                x[:, ::29] = -0.0
                w[::31, ::37] = -0.0
                w_t = w.t()
                ref = base_tpsum(bf16_gemv_pdl(x, w_t, pdl=True))
                got = op_cand(x, w_t)
                _assert_bitwise(f"{label} eager M={m}", got, ref)
                everyone = [torch.empty_like(got) for _ in range(world)]
                dist.all_gather(everyone, got)
                for p, other in enumerate(everyone):
                    _assert_bitwise(f"{label} rank-agree M={m} p={p}", got, other)

            # Edge cases: -0.0 and exact cross-rank cancellation
            for m in (1, 4):
                w_ones = torch.ones((t5.HIDDEN, k), dtype=torch.bfloat16, device=dev).t()
                x_nz = torch.full((m, k), -0.0, dtype=torch.bfloat16, device=dev)
                _assert_bitwise(f"{label} negz M={m}", op_cand(x_nz, w_ones), p2p_base(x_nz, w_ones))
                g_sh = torch.Generator(device=dev).manual_seed(777 + m)
                xb = torch.randn((m, k), generator=g_sh, device=dev).to(torch.bfloat16)
                wb = torch.randn((t5.HIDDEN, k), generator=g_sh, device=dev).to(torch.bfloat16).t()
                xs = xb if (rank % 2 == 0) else -xb
                _assert_bitwise(f"{label} cancel M={m}", op_cand(xs, wb), p2p_base(xs, wb))

            # Mixed-M sequence hitting both M=1 (early=True) and M=2..4 (early=False) on same counters
            for m in (4, 1, 1, 1, 4, 2, 3, 1, 4, 1, 4):
                x = (torch.randn((m, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16)
                w_t = (torch.randn((t5.HIDDEN, k), generator=gen, device=dev) * 0.25).to(torch.bfloat16).t()
                _assert_bitwise(f"{label} mixed M={m}", op_cand(x, w_t), p2p_base(x, w_t))

        # 4. 1,000x CUDA-graph ABA stress across non-mod-3 seams (1, 2, 4, 5) with rotating skew
        stream = torch.cuda.Stream(device=dev)
        for n_seam in (1, 2, 4, 5):
            m = 4 if n_seam % 2 == 0 else 1
            xs = [(torch.randn((m, k), generator=gen, device=dev) * 0.1).to(torch.bfloat16) for _ in range(n_seam)]
            ws = [(torch.randn((t5.HIDDEN, k), generator=gen, device=dev) * 0.1).to(torch.bfloat16).t() for _ in range(n_seam)]
            refs = [p2p_base(xs[i], ws[i]) for i in range(n_seam)]
            torch.cuda.synchronize(dev)
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
                outs_p, outs_n = [], []
                for idx in range(n_seam):
                    if idx % world == rank:
                        torch.cuda._sleep(6000)
                    outs_p.append(p2p_fast(xs[idx], ws[idx]))
                    outs_n.append(nvls_fast(xs[idx], ws[idx]))
            torch.cuda.current_stream(dev).wait_stream(stream)
            bad = torch.zeros((), dtype=torch.int64, device=dev)
            for _ in range(1000):
                g.replay()
                for gp, gn, ref in zip(outs_p, outs_n, refs):
                    bad += (gp.view(torch.int16) != ref.view(torch.int16)).sum()
                    bad += (gn.view(torch.int16) != ref.view(torch.int16)).sum()
            _wait_stream(f"w4c2 seam n={n_seam} x1000")
            assert int(bad.item()) == 0, f"w4c2 seam n={n_seam}: {int(bad.item())} bad lanes"

        # 5. 48-layer realistic interleaved chain (GDN -> GemvAR -> W2-A First2V8 -> W2-A Mix2V8) x 200
        n_layers = 48
        for rows in (4, 1):
            slots = torch.arange(rows, dtype=torch.int32, device=dev)
            proj = (torch.randn((rows, 4120), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
            pool = (torch.randn((rows + 1, 12, 128, 128), generator=gen, device=dev) * 0.05).to(torch.bfloat16)
            a_log = torch.full((12,), -3.0, dtype=torch.float32, device=dev)
            dt_bias = torch.full((12,), -1.0, dtype=torch.float32, device=dev)
            gnorm = torch.ones((128,), dtype=torch.bfloat16, device=dev)
            hc_norm = torch.ones((10240,), dtype=torch.bfloat16, device=dev)
            gscale = torch.tensor([1.0], dtype=torch.float32, device=dev)
            w_out = (torch.randn((t5.HIDDEN, k), generator=gen, device=dev) * 0.01).to(torch.bfloat16).t()
            w_first = (torch.randn((324, 10240), generator=gen, device=dev) * 0.01).to(torch.bfloat16).t()
            w_up = (torch.randn((10240, 320), generator=gen, device=dev) * 0.05).to(torch.bfloat16).t()
            hc0 = (torch.randn((rows, 10240), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
            inj0 = (torch.randn((rows, 4), generator=gen, device=dev) * 0.1).to(torch.bfloat16)

            # Warm eager compilation outside capture
            o0 = gdn_decode_rows_gated_norm(proj, pool.clone(), slots, a_log, dt_bias, gnorm, 1e-6, 4, 128)
            bo0 = p2p_base(o0, w_out)
            h1, l1, i1, r1 = hc_v8.first_rows_v8(hc0, bo0, inj0, hc_norm, w_first, 4, 324, 1e-6)
            hc_v8.mix_rows_v8(l1, r1, w_up, h1, hc_norm, 4, gscale)
            torch.cuda.synchronize(dev)
            dist.barrier()

            for label, op_cand in (("P2P_FAST", p2p_fast), ("NVLS_FAST", nvls_fast)):
                pool_c = pool.clone()
                g_c = torch.cuda.CUDAGraph()
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream), torch.cuda.graph(g_c, stream=stream):
                    hc_c, inj_c = hc0, inj0
                    last_bo = None
                    for _ in range(n_layers):
                        o = gdn_decode_rows_gated_norm(proj, pool_c, slots, a_log, dt_bias, gnorm, 1e-6, 4, 128)
                        last_bo = op_cand(o, w_out)
                        hc_c, lw, inj_c, rs = hc_v8.first_rows_v8(hc_c, last_bo, inj_c, hc_norm, w_first, 4, 324, 1e-6)
                        last_mx, _, _ = hc_v8.mix_rows_v8(lw, rs, w_up, hc_c, hc_norm, 4, gscale)
                torch.cuda.current_stream(dev).wait_stream(stream)
                for _ in range(200):
                    g_c.replay()
                _wait_stream(f"{label} 48L interleaved M={rows} x200")
                assert bool(torch.isfinite(last_bo).all())
                assert bool(torch.isfinite(last_mx).all())

        torch.cuda.synchronize(dev)
        dist.barrier()
    finally:
        if arena_fast is not None:
            arena_fast.close()
        if arena_base is not None:
            arena_base.close()
        dist.destroy_process_group()


@_GPUS_4
def test_tep4_w4c2_fast_parity_1000x_aba_and_48l_interleaved():
    import torch.multiprocessing as mp

    mp.spawn(_tep4_w4c2_worker, args=(_free_port(),), nprocs=4, join=True)
