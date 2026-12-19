# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track T2: Single-wave 4-warp transposed-MMA `_Mix2` (`TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE=1`)
and SM-spreading low-M `_First2` (`TRTLLM_QWEN4_EXP_HC_FIRST2_FAST=1`) tests & ABBA microbench.

Covers both `qwen4_exp_hc_decode_rows_tc` (NVFP4 + plain) and
`qwen4_exp_hc_decode_rows_tc__decode` (plain BF16):
  1. CPU-only default-OFF invariants and AST PDL pre-wait static safety audits.
  2. Strict bitwise parity (`torch.equal`) across `M = 1, 2, 4, 7, 8, 12, 16`,
     `plain` + `fp4=True`, `with_inject=True/False`, `combine`, `fold`, non-contiguous
     strides, fallback shapes (`rows=24, 32`, `rank=64`), and CUDA-graph replay.
  3. Standalone 98-site cold-weight chained CUDA-graph ABBA microbench with PDL enabled
     (`warmup=200`, `timed=500`, A-B-B-A interleaved) across `M = 4, 8, 12, 16`.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import os
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_rows_tc as hc_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_rows_tc__decode as hc_dec_mod,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Track T2 GPU tests require SM103 (GB300)",
)

HIDDEN = 2560
HC_COUNT = 4
WIDTH = HIDDEN * HC_COUNT
RANK = 320
N_WROWS = 384
EPS = 1e-6


@contextlib.contextmanager
def _temp_env(**overrides: str | None):
    saved = {k: os.environ.get(k) for k in overrides}
    for k, v in overrides.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# =============================================================================
# 1. CPU-only Default-OFF Invariant & PDL Pre-Wait AST Audits
# =============================================================================


@pytest.mark.cpu_only
def test_t2_default_off_invariants(monkeypatch):
    """Both Track T2 switches must default OFF when unset or '0' in both HC modules."""
    for env_name in (
        hc_mod.HC_MIX2_1WAVE_ENV,
        hc_mod.HC_FIRST2_FAST_ENV,
        hc_mod.HC_MIX2_128CTA_ENV,
    ):
        monkeypatch.delenv(env_name, raising=False)

    assert hc_mod._hc_mix2_1wave_enabled() is False
    assert hc_mod._hc_first2_fast_enabled() is False
    assert hc_mod._hc_mix2_128cta_enabled() is False
    assert hc_dec_mod._hc_mix2_1wave_enabled() is False
    assert hc_dec_mod._hc_first2_fast_enabled() is False

    for bad in ("0", "false", "no", "off", ""):
        monkeypatch.setenv(hc_mod.HC_MIX2_1WAVE_ENV, bad)
        monkeypatch.setenv(hc_mod.HC_FIRST2_FAST_ENV, bad)
        assert hc_mod._hc_mix2_1wave_enabled() is False
        assert hc_mod._hc_first2_fast_enabled() is False
        assert hc_dec_mod._hc_mix2_1wave_enabled() is False
        assert hc_dec_mod._hc_first2_fast_enabled() is False

    monkeypatch.setenv(hc_mod.HC_MIX2_1WAVE_ENV, "1")
    monkeypatch.setenv(hc_mod.HC_FIRST2_FAST_ENV, "1")
    assert hc_mod._hc_mix2_1wave_enabled() is True
    assert hc_mod._hc_first2_fast_enabled() is True
    assert hc_dec_mod._hc_mix2_1wave_enabled() is True
    assert hc_dec_mod._hc_first2_fast_enabled() is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("mod", [hc_mod, hc_dec_mod], ids=["family", "decode"])
def test_t2_mix2_transposed4w_reads_zero_activations_before_pdl_wait(mod):
    """Static AST audit: `_Mix2Transposed4W.kernel` must touch ZERO post-wait activation tensors
    (`mLow`, `mRstd`, `mHc`) before `griddepcontrol_wait()`."""
    src_path = Path(inspect.getsourcefile(mod))
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    mix_kernel = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_Mix2Transposed4W":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    mix_kernel = item
    assert mix_kernel is not None, f"_Mix2Transposed4W.kernel missing in {src_path}"

    wait_lines = [
        n.lineno
        for n in ast.walk(mix_kernel)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "cute.arch.griddepcontrol_wait"
    ]
    assert len(wait_lines) == 1, f"expected 1 griddepcontrol_wait, got {wait_lines}"
    wait_line = wait_lines[0]

    act_names = {"mLow", "mRstd", "mHc"}
    pre_wait_refs = [
        (n.lineno, n.id)
        for n in ast.walk(mix_kernel)
        if isinstance(n, ast.Name) and n.id in act_names and n.lineno < wait_line
    ]
    assert not pre_wait_refs, (
        f"_Mix2Transposed4W.kernel touches activations before griddepcontrol_wait() "
        f"(line {wait_line}): {pre_wait_refs}"
    )


@pytest.mark.cpu_only
def test_t2_first2_smem_floor_spreads_clusters():
    """`smem_floor=115 KiB` exceeds half of GB300's 228 KiB SMEM/SM while leaving >=113 KiB
    for 2x 43 KiB `_Mix2Transposed4W` CTAs to co-reside under PDL."""
    k_first_stock = hc_mod._First2(
        hidden=HIDDEN, rank=RANK, n_cols=RANK + 4, rows=4, inject=True, combine=False, pdl=True
    )
    k_first_fast = hc_mod._First2(
        hidden=HIDDEN,
        rank=RANK,
        n_cols=RANK + 4,
        rows=4,
        inject=True,
        combine=False,
        pdl=True,
        smem_floor=hc_mod._FIRST2_SMEM_FLOOR,
    )
    k_mix_1w = hc_mod._Mix2Transposed4W(
        hidden=HIDDEN, streams=HC_COUNT, rank=RANK, rows=16, fp4=True, pdl=True
    )
    assert k_first_stock.smem_bytes() < 114 * 1024
    assert k_first_fast.smem_bytes() >= 115 * 1024
    assert k_first_fast.smem_bytes() + 2 * k_mix_1w.smem_bytes() <= 228 * 1024


# =============================================================================
# 2. GPU Bitwise Parity Tests (SM103 / Blackwell)
# =============================================================================


def _build_operands(rows: int, seed: int, *, rank: int = RANK, extra_hc_stride: int = 0):
    dev, bf = "cuda", torch.bfloat16
    topk = 10
    g = torch.Generator(device=dev).manual_seed(seed)
    rnd = lambda *s, sc=1.0: (torch.randn(*s, generator=g, device=dev) * sc).to(bf)  # noqa: E731
    order = torch.randperm(rows * topk + 37, generator=g, device=dev)[: rows * topk]
    slot_map = order.reshape(rows, topk).to(torch.int32)
    slot_map[1::2, -3:] = -1
    hc_buf = rnd(rows, WIDTH + extra_hc_stride, sc=0.5)
    gug = rnd(rows, 1288, sc=0.5)
    return dict(
        first=rnd(N_WROWS, WIDTH, sc=0.01).t(),
        up=rnd(WIDTH, rank, sc=0.05).t(),
        norm=rnd(WIDTH, sc=0.1),
        hc=hc_buf[:, :WIDTH],
        block=rnd(rows, HIDDEN, sc=0.5),
        shared=rnd(rows, HIDDEN, sc=0.5),
        gate=gug[:, 1280:1281],
        inject=(torch.rand(rows, HC_COUNT, generator=g, device=dev) * 2).to(bf),
        gscale=torch.tensor([448.0 * 6.0 / 4.0], device=dev, dtype=torch.float32),
        perm=rnd(rows * topk + 37, HIDDEN, sc=0.5),
        topk_rows=slot_map.contiguous(),
        topk_w=torch.softmax(torch.randn(rows, topk, generator=g, device=dev), -1).to(bf),
    )


@_GPU
@pytest.mark.parametrize("rows", [1, 2, 4, 7, 8, 12, 16])
@pytest.mark.parametrize("site", ["inject", "combine", "fold", "norm"])
@pytest.mark.parametrize("fp4", [False, True])
def test_t2_bitwise_parity_family_all_modes(rows: int, site: str, fp4: bool):
    """Strict bitwise equality (`torch.equal`) across `M = 1, 2, 4, 7, 8, 12, 16`,
    `plain` + `fp4=True`, `with_inject=True/False`, `combine`, and `fold` for
    `MIX2_1WAVE=1`, `FIRST2_FAST=1`, and BOTH ON vs Stock (`0/0`)."""
    o = _build_operands(rows, seed=7000 + rows * 17 + len(site) * 3 + int(fp4))
    blk, inj = (None, None) if site == "norm" else (o["block"], o["inject"])
    kw = dict(shared=o["shared"], gate_logits=o["gate"]) if site in ("combine", "fold") else {}
    if site == "fold":
        blk = o["perm"]
        kw.update(topk_weights=o["topk_w"], topk_rows=o["topk_rows"])
    n_cols = RANK if site == "norm" else RANK + HC_COUNT
    gs = o["gscale"] if fp4 else None

    def _run():
        hc_out, low, inj_out, rstd = hc_mod.first_rows(
            o["hc"], blk, inj, o["norm"], o["first"], HC_COUNT, n_cols, EPS, **kw
        )
        mixed, xq, xsf = hc_mod.mix_rows(low, rstd, o["up"], hc_out, o["norm"], HC_COUNT, gs)
        return hc_out, low, inj_out, rstd, mixed, xq, xsf

    with _temp_env(
        **{
            hc_mod.HC_MIX2_1WAVE_ENV: "0",
            hc_mod.HC_FIRST2_FAST_ENV: "0",
            hc_mod.HC_MIX2_128CTA_ENV: "0",
        }
    ):
        ref = _run()

    names = ("hc_out", "low", "inj_out", "rstd", "mixed", "xq", "xsf")
    for m_env, f_env in [("1", "0"), ("0", "1"), ("1", "1")]:
        env_map = {
            hc_mod.HC_MIX2_1WAVE_ENV: m_env,
            hc_mod.HC_FIRST2_FAST_ENV: f_env,
            hc_mod.HC_MIX2_128CTA_ENV: "0",
        }
        with _temp_env(**env_map):
            got = _run()
        for name, a, b in zip(names, got, ref):
            if b is None:
                assert a is None, f"{name} expected None"
            else:
                assert torch.equal(a, b), (
                    f"Mismatch on {name} (rows={rows}, site={site}, fp4={fp4}, "
                    f"mix={m_env}, first={f_env}): max_diff={(a.float() - b.float()).abs().max().item()}"
                )


@_GPU
@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("site", ["inject", "combine", "norm"])
def test_t2_bitwise_parity_decode_module(rows: int, site: str):
    """Strict bitwise parity for `qwen4_exp_hc_decode_rows_tc__decode` (plain BF16 target)."""
    o = _build_operands(rows, seed=8000 + rows * 13 + len(site), extra_hc_stride=64)
    blk, inj = (None, None) if site == "norm" else (o["block"], o["inject"])
    sh, gate = (o["shared"], o["gate"]) if site == "combine" else (None, None)
    n_cols = RANK if site == "norm" else RANK + HC_COUNT

    def _run():
        hc_out, low, inj_out, rstd = hc_dec_mod.first_rows(
            o["hc"], blk, inj, o["norm"], o["first"], HC_COUNT, n_cols, EPS, sh, gate
        )
        mixed = hc_dec_mod.mix_rows(low, rstd, o["up"], hc_out, o["norm"], HC_COUNT)
        return hc_out, low, inj_out, rstd, mixed

    with _temp_env(**{hc_dec_mod.HC_MIX2_1WAVE_ENV: "0", hc_dec_mod.HC_FIRST2_FAST_ENV: "0"}):
        ref = _run()
    with _temp_env(**{hc_dec_mod.HC_MIX2_1WAVE_ENV: "1", hc_dec_mod.HC_FIRST2_FAST_ENV: "1"}):
        got = _run()
    for name, a, b in zip(("hc_out", "low", "inj_out", "rstd", "mixed"), got, ref):
        if b is None:
            assert a is None
        else:
            assert torch.equal(a, b), f"__decode mismatch on {name} (rows={rows}, site={site})"


@_GPU
def test_t2_fallback_shapes_and_cuda_graph_replay():
    """Verify clean fallback on rows>16 / small rank=64 / strided hc, plus CUDA-graph replay parity."""
    # Fallback on rows=32 (groups=2) and rank=64
    for rows, rank, groups in [(24, RANK, 2), (32, RANK, 2), (32, 64, 1), (8, RANK, 1)]:
        o = _build_operands(rows, seed=9000 + rows + rank, rank=rank, extra_hc_stride=32)
        if rank == RANK:
            with _temp_env(**{hc_mod.HC_MIX2_1WAVE_ENV: "0", hc_mod.HC_FIRST2_FAST_ENV: "0"}):
                hc0, low0, inj0, rs0 = hc_mod.first_rows(
                    o["hc"],
                    o["block"],
                    o["inject"],
                    o["norm"],
                    o["first"],
                    HC_COUNT,
                    RANK + 4,
                    EPS,
                    groups=groups,
                )
                m0, q0, s0 = hc_mod.mix_rows(
                    low0, rs0, o["up"], hc0, o["norm"], HC_COUNT, o["gscale"]
                )
            with _temp_env(**{hc_mod.HC_MIX2_1WAVE_ENV: "1", hc_mod.HC_FIRST2_FAST_ENV: "1"}):
                hc1, low1, inj1, rs1 = hc_mod.first_rows(
                    o["hc"],
                    o["block"],
                    o["inject"],
                    o["norm"],
                    o["first"],
                    HC_COUNT,
                    RANK + 4,
                    EPS,
                    groups=groups,
                )
                m1, q1, s1 = hc_mod.mix_rows(
                    low1, rs1, o["up"], hc1, o["norm"], HC_COUNT, o["gscale"]
                )
            pairs = [
                (hc1, hc0),
                (low1, low0),
                (inj1, inj0),
                (rs1, rs0),
                (m1, m0),
                (q1, q0),
                (s1, s0),
            ]
            assert all(torch.equal(a, b) for a, b in pairs)
        else:
            low = torch.randn(rows, rank, device="cuda", dtype=torch.bfloat16)
            rs = torch.ones(rows, HC_COUNT, device="cuda", dtype=torch.float32)
            with _temp_env(**{hc_mod.HC_MIX2_1WAVE_ENV: "0"}):
                m0, q0, s0 = hc_mod.mix_rows(
                    low, rs, o["up"], o["hc"], o["norm"], HC_COUNT, o["gscale"]
                )
            with _temp_env(**{hc_mod.HC_MIX2_1WAVE_ENV: "1"}):
                m1, q1, s1 = hc_mod.mix_rows(
                    low, rs, o["up"], o["hc"], o["norm"], HC_COUNT, o["gscale"]
                )
            assert torch.equal(m1, m0) and torch.equal(q1, q0) and torch.equal(s1, s0)

    # CUDA-graph replay over refilled operands matches eager bitwise
    o = _build_operands(4, seed=9500)
    with _temp_env(**{hc_mod.HC_MIX2_1WAVE_ENV: "1", hc_mod.HC_FIRST2_FAST_ENV: "1"}):

        def _site():
            hc_out, low, inj_out, rstd = hc_mod.first_rows(
                o["hc"], o["block"], o["inject"], o["norm"], o["first"], HC_COUNT, RANK + 4, EPS
            )
            mixed, xq, xsf = hc_mod.mix_rows(
                low, rstd, o["up"], hc_out, o["norm"], HC_COUNT, o["gscale"]
            )
            return hc_out, inj_out, mixed, xq, xsf

        _site()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = _site()
        fresh = _build_operands(4, seed=9501)
        o["hc"].copy_(fresh["hc"])
        o["block"].copy_(fresh["block"])
        g.replay()
        torch.cuda.synchronize()
        eager = _site()
        for a, b in zip(captured, eager):
            assert torch.equal(a, b)


# =============================================================================
# 3. Standalone 98-Site Cold-Weight Chained CUDA-Graph ABBA Microbench (PDL=1)
# =============================================================================


def _capture_graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _bench_abba(g_a, g_b, *, warmup: int = 200, iters_per_block: int = 250):
    """Alternating A-B-B-A CUDA-event timing (500 timed graph replays each after 200 warmup)."""
    for _ in range(warmup):
        g_a.replay()
        g_b.replay()
    torch.cuda.synchronize()

    def _run(gr):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters_per_block):
            gr.replay()
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) * 1e3 / iters_per_block

    a1 = _run(g_a)
    b1 = _run(g_b)
    b2 = _run(g_b)
    a2 = _run(g_a)
    return 0.5 * (a1 + a2), 0.5 * (b1 + b2), (a1, a2), (b1, b2)


def _run_98site_abba_microbench() -> None:
    os.environ["TRTLLM_ENABLE_PDL"] = "1"
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    if hasattr(get_env_enable_pdl, "cache_clear"):
        get_env_enable_pdl.cache_clear()
    assert get_env_enable_pdl(), "PDL must be enabled for chained microbench"

    n_sites = 98
    dev, bf = "cuda", torch.bfloat16
    print(f"Device: {torch.cuda.get_device_name(0)} (PDL={get_env_enable_pdl()})")
    print(f"Allocating {n_sites} distinct cold-weight sites (~1.41 GiB > 129 MiB L2)...")
    g_rng = torch.Generator(device=dev).manual_seed(1234)
    first_slab = (torch.randn(n_sites, N_WROWS, WIDTH, generator=g_rng, device=dev) * 0.01).to(bf)
    up_slab = (torch.randn(n_sites, WIDTH, RANK, generator=g_rng, device=dev) * 0.05).to(bf)
    norm_slab = (torch.randn(n_sites, WIDTH, generator=g_rng, device=dev) * 0.1).to(bf)
    gscale = torch.tensor([448.0 * 6.0 / 4.0], device=dev, dtype=torch.float32)
    sites = [(first_slab[i].t(), up_slab[i].t(), norm_slab[i]) for i in range(n_sites)]

    for mode_name in ("plain", "fp4", "qwen38_mixed98"):
        print(
            f"\n=== 98-Site Cold-Weight Chained ABBA ({mode_name}, warmup=200, timed=500, PDL=1) ==="
        )
        for rows in (4, 8, 12, 16):
            g = torch.Generator(device=dev).manual_seed(42 + rows)
            hc0 = (torch.randn(rows, WIDTH, generator=g, device=dev) * 0.5).to(bf)
            blk = (torch.randn(rows, HIDDEN, generator=g, device=dev) * 0.5).to(bf)
            sh = (torch.randn(rows, HIDDEN, generator=g, device=dev) * 0.5).to(bf)
            gt = torch.randn(rows, 1, generator=g, device=dev).to(bf)
            inj0 = (torch.rand(rows, HC_COUNT, generator=g, device=dev) * 2).to(bf)

            def _make_graph(mix_env: str, first_env: str):
                with _temp_env(
                    **{
                        hc_mod.HC_MIX2_1WAVE_ENV: mix_env,
                        hc_mod.HC_FIRST2_FAST_ENV: first_env,
                        hc_mod.HC_MIX2_128CTA_ENV: "0",
                    }
                ):

                    def _chain():
                        hc, inj = hc0, inj0
                        for i in range(n_sites):
                            wf, wu, wn = sites[i]
                            if mode_name == "qwen38_mixed98":
                                if i % 2 == 0:
                                    # Post-MoE site: combine + plain mix
                                    hc, low, inj, rstd = hc_mod.first_rows(
                                        hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, EPS, sh, gt
                                    )
                                    mixed, _, _ = hc_mod.mix_rows(
                                        low, rstd, wu, hc, wn, HC_COUNT, None
                                    )
                                else:
                                    # MoE-input site: inject + NVFP4 mix
                                    hc, low, inj, rstd = hc_mod.first_rows(
                                        hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, EPS
                                    )
                                    mixed, _, _ = hc_mod.mix_rows(
                                        low, rstd, wu, hc, wn, HC_COUNT, gscale
                                    )
                            else:
                                gs = gscale if mode_name == "fp4" else None
                                hc, low, inj, rstd = hc_mod.first_rows(
                                    hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, EPS
                                )
                                mixed, _, _ = hc_mod.mix_rows(low, rstd, wu, hc, wn, HC_COUNT, gs)
                        return mixed

                    return _capture_graph(_chain)

            g_base = _make_graph("0", "0")
            g_mix = _make_graph("1", "0")
            g_f2 = _make_graph("0", "1")
            g_both = _make_graph("1", "1")

            tb_m, tm, _, _ = _bench_abba(g_base, g_mix)
            tb_f, tf, _, _ = _bench_abba(g_base, g_f2)
            tb_b, tb2, (a1, a2), (b1, b2) = _bench_abba(g_base, g_both)
            print(
                f"  M={rows:2d} | Base: {tb_b:5.1f} us [{a1:.1f},{a2:.1f}] "
                f"| MIX2_1WAVE: {tm:5.1f} ({tb_m - tm:+6.1f} us, {tb_m / tm:.3f}x) "
                f"| FIRST2_FAST: {tf:5.1f} ({tb_f - tf:+6.1f} us, {tb_f / tf:.3f}x) "
                f"| BOTH: {tb2:5.1f} [{b1:.1f},{b2:.1f}] ({tb_b - tb2:+6.1f} us, {tb_b / tb2:.3f}x)",
                flush=True,
            )


if __name__ == "__main__":
    _run_98site_abba_microbench()
