# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-2 Track W2-A unit, AST safety, numerical parity, CUDA-graph, and 98-site cold-L2 ABBA
verification suite for `qwen4_exp_hc_lowm_v8` (`TRTLLM_QWEN4_EXP_HC_LOWM_V8=1`).

Covers:
  1. CPU-only default-OFF switch invariants, static AST PDL pre-wait activation-isolation audits
     for BOTH `_First2ClusterV8Direct` and `_Mix2V8Reg5Kernel`, static AST cluster-scope mailbox
     ordering audit (`mbarrier_try_wait_parity(CLUSTER, RELAXED)` + `fence_sync_restrict(ACQUIRE)`),
     and GB300 SMEM PDL co-residency budget checks.
  2. Real GB300 SM103 strict numerical parity across `M = 1, 2, 3, 4, 7, 8`, all 4 site kinds
     (`norm`, `inject`, `combine`, `fold` with `-1` dropped slots), `with_inject=True/False`
     (`n_cols=324` vs `320`), `fp4=True/False`, non-contiguous row strides (`hc`, `gate_logits`),
     and determinism checks:
       - `hc_out`: bitwise identical (`torch.equal`) to stock `_First2`
       - `low`, `inject_out`, `mixed`: <= 2 BF16 ULP vs stock TC & within float64 MMA band
       - `rstd`: < 1e-5 abs diff vs stock & float64
       - `xq`, `xsf`: bitwise identical (`torch.equal`) to `fp4_quantize(mixed, gs, 16, False, False)`
  3. Clean fallback checks (`rows=0`, `rows=12/16/32`, `groups=2`, `rank=64`, default-OFF dispatch)
     and CUDA-graph replay parity under `PDL=1` and `PDL=0`.
  4. Standalone `__main__` 98-site 1.41 GiB cold-L2 chained ABBA microbench (`warmup=200`,
     `timed=500`, A-B-B-A) comparing Stock (`0/0`), T2 (`1/0`, `0/1`, `1/1`), 1-row CuTe GEMV
     (at `M=1`), and W2-A (`HC_LOWM_V8=1`) across `plain`, `fp4`, and `qwen38_mixed98` at
     `M = 1, 2, 4, 8` (plus `PDL=0` raw non-overlapping check at `M=4`).
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import os
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_first_cute as first1_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_mix_fp4_cute as mix1_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_rows_tc as hc_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import qwen4_exp_hc_lowm_v8 as v8_mod

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Wave-2 Track W2-A kernels target SM103 (GB300)",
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


def _bf16_ulp_tensor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    oa = torch.where(ia < 0, 0x8000 - (ia & 0xFFFF), ia)
    ob = torch.where(ib < 0, 0x8000 - (ib & 0xFFFF), ib)
    return (oa - ob).abs()


def _assert_bf16_elem_parity(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    max_ulp: int = 2,
    near_zero_abs: float = 2e-4,
    label: str = "bf16",
) -> None:
    """Every element must be within `max_ulp` BF16 ULP OR within `near_zero_abs` near zero."""
    ulp_t = _bf16_ulp_tensor(got, ref)
    abs_t = (got.float() - ref.float()).abs()
    bad = (ulp_t > max_ulp) & (abs_t > near_zero_abs)
    assert not bad.any(), (
        f"{label}: {int(bad.sum().item())} bad elems, "
        f"worst_ulp={int(ulp_t[bad].max().item())}, worst_abs={float(abs_t[bad].max().item()):.2e}"
    )


# =============================================================================
# 1. CPU-only Default-OFF, PDL Pre-Wait AST, Cluster Sync AST, & SMEM Audits
# =============================================================================


@pytest.mark.cpu_only
def test_w2a_default_off_invariant(monkeypatch):
    """`TRTLLM_QWEN4_EXP_HC_LOWM_V8` must default OFF when unset or falsy."""
    monkeypatch.delenv(v8_mod.HC_LOWM_V8_ENV, raising=False)
    assert v8_mod.hc_lowm_v8_enabled() is False

    for bad in ("", "0", "false", "FALSE", "no", "off", "  0  "):
        monkeypatch.setenv(v8_mod.HC_LOWM_V8_ENV, bad)
        assert v8_mod.hc_lowm_v8_enabled() is False

    for good in ("1", "true", "yes", "on"):
        monkeypatch.setenv(v8_mod.HC_LOWM_V8_ENV, good)
        assert v8_mod.hc_lowm_v8_enabled() is True


def _get_kernel_ast(cls_name: str) -> ast.FunctionDef:
    src_path = Path(inspect.getsourcefile(v8_mod))
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    return item
    raise AssertionError(f"{cls_name}.kernel not found in {src_path}")


@pytest.mark.cpu_only
def test_w2a_first2_reads_zero_activations_before_pdl_wait():
    """Static AST audit: `_First2ClusterV8Direct.kernel` must touch ZERO activation pointers
    (`hc_ptr`, `blk_ptr`, `inj_ptr`, `sh_ptr`, `gate_ptr`, `topw_ptr`, `topr_ptr`) before
    `_gdc_wait_token()`."""
    kern = _get_kernel_ast("_First2ClusterV8Direct")
    wait_lines = [
        n.lineno
        for n in ast.walk(kern)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "_gdc_wait_token"
    ]
    assert len(wait_lines) == 1, f"expected 1 _gdc_wait_token, got {wait_lines}"
    wait_line = wait_lines[0]

    act_names = {"hc_ptr", "blk_ptr", "inj_ptr", "sh_ptr", "gate_ptr", "topw_ptr", "topr_ptr"}
    pre_wait = [
        (n.lineno, n.id)
        for n in ast.walk(kern)
        if isinstance(n, ast.Name) and n.id in act_names and n.lineno < wait_line
    ]
    assert not pre_wait, f"_First2ClusterV8Direct touches activations before wait: {pre_wait}"


@pytest.mark.cpu_only
def test_w2a_mix2_reads_zero_activations_before_pdl_wait():
    """Static AST audit: `_Mix2V8Reg5Kernel.kernel` must touch ZERO activation pointers
    (`low_ptr`, `rstd_ptr`, `hc_ptr`) before `_gdc_wait()`."""
    kern = _get_kernel_ast("_Mix2V8Reg5Kernel")
    wait_lines = [
        n.lineno
        for n in ast.walk(kern)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "_gdc_wait"
    ]
    assert len(wait_lines) == 1, f"expected 1 _gdc_wait, got {wait_lines}"
    wait_line = wait_lines[0]

    act_names = {"low_ptr", "rstd_ptr", "hc_ptr"}
    pre_wait = [
        (n.lineno, n.id)
        for n in ast.walk(kern)
        if isinstance(n, ast.Name) and n.id in act_names and n.lineno < wait_line
    ]
    assert not pre_wait, f"_Mix2V8Reg5Kernel touches activations before wait: {pre_wait}"


@pytest.mark.cpu_only
def test_w2a_cluster_mailbox_acquires_at_cluster_scope():
    """Static AST audit: `_First2ClusterV8Direct.kernel` uses relaxed cluster-scope
    `prims.mbarrier_try_wait_parity` followed by `prims.fence_sync_restrict(ACQUIRE)`,
    and never touches `rbar` with CTA-scope `cute.arch.mbarrier_wait`."""
    kern = _get_kernel_ast("_First2ClusterV8Direct")
    calls = sorted((n for n in ast.walk(kern) if isinstance(n, ast.Call)), key=lambda c: c.lineno)
    cta_waits = [
        c
        for c in calls
        if ast.unparse(c.func) in ("cute.arch.mbarrier_wait", "cute.arch.mbarrier_try_wait")
    ]
    assert not cta_waits, f"CTA-scope mbarrier wait forbidden on cluster mailbox: {cta_waits}"

    waits = [c for c in calls if ast.unparse(c.func) == "prims.mbarrier_try_wait_parity"]
    assert len(waits) == 1
    kw = {k.arg: ast.unparse(k.value) for k in waits[0].keywords}
    assert kw.get("scope") == "prims.MBarrierScope.CLUSTER"
    assert kw.get("order") == "prims.MemOrder.RELAXED"

    fences = [
        c
        for c in calls
        if ast.unparse(c.func) == "prims.fence_sync_restrict"
        and c.args
        and ast.unparse(c.args[0]) == "prims.MemOrder.ACQUIRE"
        and c.lineno > waits[0].lineno
    ]
    assert fences, "missing prims.fence_sync_restrict(prims.MemOrder.ACQUIRE) after cluster wait"


@pytest.mark.cpu_only
def test_w2a_smem_pdl_coresidency_budget():
    """First2 + 4x Mix2 CTAs fit comfortably inside GB300's 228 KiB SMEM/SM across M=1..8."""
    for rows in range(1, v8_mod.MAX_ROWS + 1):
        n_per, smem_floor, _ = v8_mod.first2_plan(rows)
        kf = v8_mod._First2ClusterV8Direct(
            rows=rows, n_cols=RANK + HC_COUNT, n_per=n_per, smem_floor=smem_floor
        )
        km_plain = v8_mod._Mix2V8Reg5Kernel(rows=rows, fp4=False, pdl=True)
        km_fp4 = v8_mod._Mix2V8Reg5Kernel(rows=rows, fp4=True, pdl=True)
        assert km_plain.smem_bytes() == 0
        assert km_fp4.smem_bytes() <= 1024
        assert kf.smem_bytes() + 4 * km_fp4.smem_bytes() <= 228 * 1024
        if rows >= 2:
            assert kf.smem_bytes() <= 48 * 1024


# =============================================================================
# 2. GPU Strict Parity, Determinism, Fallback, & CUDA-Graph Tests (SM103)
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
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 8])
@pytest.mark.parametrize("site", ["norm", "inject", "combine", "fold"])
@pytest.mark.parametrize("with_inject", [False, True])
@pytest.mark.parametrize("fp4", [False, True])
def test_w2a_parity_all_modes(rows: int, site: str, with_inject: bool, fp4: bool):
    """Verify strict numerical parity + determinism across M=1..8, all 4 site kinds,
    n_cols=320/324, plain + fp4, strided hc & gate_logits, and -1 dropped fold slots."""
    o = _build_operands(
        rows,
        seed=11000 + rows * 31 + len(site) * 7 + int(with_inject) * 3 + int(fp4),
        extra_hc_stride=64,
    )
    blk, inj = (None, None) if site == "norm" else (o["block"], o["inject"])
    kw = dict(shared=o["shared"], gate_logits=o["gate"]) if site in ("combine", "fold") else {}
    if site == "fold":
        blk = o["perm"]
        kw.update(topk_weights=o["topk_w"], topk_rows=o["topk_rows"])
    n_cols = RANK + HC_COUNT if with_inject else RANK
    gs = o["gscale"] if fp4 else None

    # Reference 1: Stock TC (same BF16-MMA precision)
    with _temp_env(
        TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE="0",
        TRTLLM_QWEN4_EXP_HC_FIRST2_FAST="0",
        TRTLLM_QWEN4_EXP_HC_MIX2_128CTA="0",
    ):
        hc_ref, low_ref, inj_ref, rs_ref = hc_mod.first_rows(
            o["hc"], blk, inj, o["norm"], o["first"], HC_COUNT, n_cols, EPS, **kw
        )
        m_ref, _, _ = hc_mod.mix_rows(low_ref, rs_ref, o["up"], hc_ref, o["norm"], HC_COUNT, gs)

    # Reference 2: Float64 mathematical reference
    hc_f64, low_f64, inj_f64, rs_f64 = hc_mod._reference_first(
        o["hc"], blk, inj, o["norm"], o["first"], HC_COUNT, n_cols, EPS, **kw
    )

    # Candidate: W2-A V8 (run twice to verify bitwise determinism)
    hc_v8, low_v8, inj_v8, rs_v8 = v8_mod.first_rows_v8(
        o["hc"], blk, inj, o["norm"], o["first"], HC_COUNT, n_cols, EPS, **kw
    )
    m_v8, xq_v8, xsf_v8 = v8_mod.mix_rows_v8(low_v8, rs_v8, o["up"], hc_v8, o["norm"], HC_COUNT, gs)

    hc_v8_2, low_v8_2, inj_v8_2, rs_v8_2 = v8_mod.first_rows_v8(
        o["hc"], blk, inj, o["norm"], o["first"], HC_COUNT, n_cols, EPS, **kw
    )
    m_v8_2, xq_v8_2, xsf_v8_2 = v8_mod.mix_rows_v8(
        low_v8_2, rs_v8_2, o["up"], hc_v8_2, o["norm"], HC_COUNT, gs
    )

    # Bitwise determinism across consecutive launches
    assert torch.equal(hc_v8, hc_v8_2)
    assert torch.equal(low_v8, low_v8_2)
    assert torch.equal(rs_v8, rs_v8_2)
    assert torch.equal(m_v8, m_v8_2)
    if with_inject:
        assert torch.equal(inj_v8, inj_v8_2)
    if fp4:
        assert torch.equal(xq_v8, xq_v8_2) and torch.equal(xsf_v8, xsf_v8_2)

    # Strict numerical parity
    assert torch.equal(hc_v8, hc_ref), "hc_out must be bitwise identical to stock"
    if site == "norm":
        assert hc_v8 is o["hc"], "norm-only site must return hyper_input without copy"

    _assert_bf16_elem_parity(low_v8, low_ref, max_ulp=2, near_zero_abs=2e-4, label="low")
    assert (low_v8.float() - low_f64.float()).abs().max().item() <= 2e-2

    assert (rs_v8 - rs_ref).abs().max().item() < 1e-5
    assert (rs_v8 - rs_f64).abs().max().item() < 1e-5

    if with_inject:
        _assert_bf16_elem_parity(inj_v8, inj_ref, max_ulp=1, near_zero_abs=2e-4, label="inject_out")
        assert (inj_v8.float() - inj_f64.float()).abs().max().item() <= 2e-2
    else:
        assert inj_v8 is None

    # Isolated Mix2 parity on identical (low_ref, rs_ref) inputs: per-element <= 2 BF16 ULP or <= 2e-4 near zero
    m_iso, xq_iso, xsf_iso = v8_mod.mix_rows_v8(
        low_ref, rs_ref, o["up"], hc_ref, o["norm"], HC_COUNT, gs
    )
    _assert_bf16_elem_parity(m_iso, m_ref, max_ulp=2, near_zero_abs=2e-4, label="isolated_mix")

    # Chained First2->Mix2 parity (row-scaled BF16 ULP, accounting for 1-ULP input perturbation on low)
    m_diff = (m_v8.float() - m_ref.float()).abs()
    row_scale = m_ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_row_ulp = float((m_diff / (row_scale * (2.0**-7))).max().item())
    rms_row_ulp = float(
        (m_diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * (2.0**-7))).max().item()
    )
    m_abs = float(m_diff.max().item())
    assert max_row_ulp <= 1.0 and rms_row_ulp <= 0.25 and m_abs <= 5e-3, (
        f"chained mixed diff: max_row_ulp={max_row_ulp:.3f}, rms_row_ulp={rms_row_ulp:.3f}, abs={m_abs:.2e}"
    )

    if fp4:
        xq_chk, xsf_chk = fp4_quantize(m_v8, gs, 16, False, False)
        assert torch.equal(xq_v8, xq_chk), "xq must be bitwise identical to fp4_quantize(mixed)"
        assert torch.equal(xsf_v8, xsf_chk), "xsf must be bitwise identical to fp4_quantize(mixed)"
        xq_iso_c, xsf_iso_c = fp4_quantize(m_iso, gs, 16, False, False)
        assert torch.equal(xq_iso, xq_iso_c) and torch.equal(xsf_iso, xsf_iso_c)
    else:
        assert xq_v8 is None and xsf_v8 is None


@_GPU
def test_w2a_fallback_switch_and_edge_cases():
    """Verify default-OFF delegation, rows=0, rows>8 / groups=2 / rank=64 fallbacks."""
    # Precompile helper smoke check
    v8_mod.precompile_lowm_v8((4,), include_fold=True)

    # rows == 0
    o0 = _build_operands(1, seed=12000)
    hc0, low0, inj0, rs0 = v8_mod.first_rows_v8(
        o0["hc"][:0],
        o0["block"][:0],
        o0["inject"][:0],
        o0["norm"],
        o0["first"],
        HC_COUNT,
        RANK + 4,
        EPS,
    )
    assert (
        hc0.shape == (0, WIDTH)
        and low0.shape == (0, RANK)
        and inj0.shape == (0, HC_COUNT)
        and rs0.shape == (0, HC_COUNT)
    )
    m0, q0, s0 = v8_mod.mix_rows_v8(low0, rs0, o0["up"], hc0, o0["norm"], HC_COUNT, o0["gscale"])
    assert m0.shape == (0, HIDDEN) and q0.shape == (0, HIDDEN // 2) and s0.shape == (0,)

    # Default-OFF vs ON via hc_site_lowm_v8
    o4 = _build_operands(4, seed=12004)
    with _temp_env(
        TRTLLM_QWEN4_EXP_HC_LOWM_V8="0",
        TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE="0",
        TRTLLM_QWEN4_EXP_HC_FIRST2_FAST="0",
    ):
        hc_off, m_off, inj_off, fp4_off = v8_mod.hc_site_lowm_v8(
            o4["hc"],
            o4["block"],
            o4["inject"],
            o4["norm"],
            o4["first"],
            o4["up"],
            HC_COUNT,
            True,
            EPS,
            shared=o4["shared"],
            gate_logits=o4["gate"],
            global_scale=o4["gscale"],
        )
    with _temp_env(TRTLLM_QWEN4_EXP_HC_LOWM_V8="1"):
        hc_on, m_on, inj_on, fp4_on = v8_mod.hc_site_lowm_v8(
            o4["hc"],
            o4["block"],
            o4["inject"],
            o4["norm"],
            o4["first"],
            o4["up"],
            HC_COUNT,
            True,
            EPS,
            shared=o4["shared"],
            gate_logits=o4["gate"],
            global_scale=o4["gscale"],
        )
    assert torch.equal(hc_on, hc_off)
    _assert_bf16_elem_parity(m_on, m_off, max_ulp=2, near_zero_abs=1e-3, label="hc_site_mixed")
    _assert_bf16_elem_parity(inj_on, inj_off, max_ulp=1, near_zero_abs=2e-4, label="hc_site_inj")
    xq_c, xsf_c = fp4_quantize(m_on, o4["gscale"], 16, False, False)
    assert torch.equal(fp4_on[0], xq_c) and torch.equal(fp4_on[1], xsf_c)

    # Fallback shapes: rows=12 (groups=1), rows=24 (groups=2), rank=64
    for rows, rank, groups in ((12, RANK, 1), (24, RANK, 2), (4, 64, 1)):
        o = _build_operands(rows, seed=12100 + rows + rank, rank=rank, extra_hc_stride=32)
        if rank == RANK:
            hc_f, low_f, inj_f, rs_f = v8_mod.first_rows_v8(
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
            m_f, q_f, s_f = v8_mod.mix_rows_v8(
                low_f, rs_f, o["up"], hc_f, o["norm"], HC_COUNT, o["gscale"]
            )
            hc_r, low_r, inj_r, rs_r = hc_mod.first_rows(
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
            m_r, q_r, s_r = hc_mod.mix_rows(
                low_r, rs_r, o["up"], hc_r, o["norm"], HC_COUNT, o["gscale"]
            )
            assert all(
                torch.equal(a, b)
                for a, b in (
                    (hc_f, hc_r),
                    (low_f, low_r),
                    (inj_f, inj_r),
                    (rs_f, rs_r),
                    (m_f, m_r),
                    (q_f, q_r),
                    (s_f, s_r),
                )
            )
        else:
            low = torch.randn(rows, rank, device="cuda", dtype=torch.bfloat16)
            rs = torch.ones(rows, HC_COUNT, device="cuda", dtype=torch.float32)
            assert not v8_mod.can_use_mix_v8(
                low, rs, o["up"], o["hc"], o["norm"], HC_COUNT, o["gscale"]
            )
            m_f, q_f, s_f = v8_mod.mix_rows_v8(
                low, rs, o["up"], o["hc"], o["norm"], HC_COUNT, o["gscale"]
            )
            m_r, q_r, s_r = hc_mod.mix_rows(
                low, rs, o["up"], o["hc"], o["norm"], HC_COUNT, o["gscale"]
            )
            assert torch.equal(m_f, m_r) and torch.equal(q_f, q_r) and torch.equal(s_f, s_r)


@_GPU
@pytest.mark.parametrize("pdl_env", ["1", "0"])
def test_w2a_cuda_graph_replay(pdl_env: str):
    """CUDA-graph replay over refilled operands matches eager bitwise under PDL=1 and PDL=0."""
    o = _build_operands(4, seed=13000 + int(pdl_env))
    with _temp_env(TRTLLM_ENABLE_PDL=pdl_env, TRTLLM_QWEN4_EXP_HC_LOWM_V8="1"):
        if hasattr(get_env_enable_pdl, "cache_clear"):
            get_env_enable_pdl.cache_clear()

        def _site():
            hc_out, mixed, inj_out, fp4_out = v8_mod.hc_site_lowm_v8(
                o["hc"],
                o["block"],
                o["inject"],
                o["norm"],
                o["first"],
                o["up"],
                HC_COUNT,
                True,
                EPS,
                shared=o["shared"],
                gate_logits=o["gate"],
                global_scale=o["gscale"],
            )
            return hc_out, mixed, inj_out, fp4_out[0], fp4_out[1]

        _site()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = _site()
        fresh = _build_operands(4, seed=13100 + int(pdl_env))
        o["hc"].copy_(fresh["hc"])
        o["block"].copy_(fresh["block"])
        o["shared"].copy_(fresh["shared"])
        o["gate"].copy_(fresh["gate"])
        g.replay()
        torch.cuda.synchronize()
        eager = _site()
        for a, b in zip(captured, eager):
            assert torch.equal(a, b)


# =============================================================================
# 3. Standalone 98-Site 1.41 GiB Cold-L2 Chained CUDA-Graph ABBA Microbench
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
    if hasattr(get_env_enable_pdl, "cache_clear"):
        get_env_enable_pdl.cache_clear()
    assert get_env_enable_pdl(), "PDL must be enabled"

    n_sites = 98
    dev, bf = "cuda", torch.bfloat16
    print(f"Device: {torch.cuda.get_device_name(0)} (PDL={get_env_enable_pdl()})", flush=True)
    print(
        f"Allocating {n_sites} distinct cold-weight sites (~1.41 GiB > 129 MiB L2)...", flush=True
    )
    g_rng = torch.Generator(device=dev).manual_seed(1234)
    first_slab = (torch.randn(n_sites, N_WROWS, WIDTH, generator=g_rng, device=dev) * 0.01).to(bf)
    up_slab = (torch.randn(n_sites, WIDTH, RANK, generator=g_rng, device=dev) * 0.05).to(bf)
    norm_slab = (torch.randn(n_sites, WIDTH, generator=g_rng, device=dev) * 0.1).to(bf)
    gscale = torch.tensor([448.0 * 6.0 / 4.0], device=dev, dtype=torch.float32)
    sites = [(first_slab[i].t(), up_slab[i].t(), norm_slab[i]) for i in range(n_sites)]

    for mode_name in ("qwen38_mixed98", "plain", "fp4"):
        print(
            f"\n=== 98-Site Cold-L2 Chained ABBA ({mode_name}, warmup=200, timed=500, PDL=1) ===",
            flush=True,
        )
        for rows in (1, 2, 4, 8):
            g = torch.Generator(device=dev).manual_seed(42 + rows)
            hc0 = (torch.randn(rows, WIDTH, generator=g, device=dev) * 0.5).to(bf)
            blk = (torch.randn(rows, HIDDEN, generator=g, device=dev) * 0.5).to(bf)
            sh = (torch.randn(rows, HIDDEN, generator=g, device=dev) * 0.5).to(bf)
            gt = torch.randn(rows, 1, generator=g, device=dev).to(bf)
            inj0 = (torch.rand(rows, HC_COUNT, generator=g, device=dev) * 2).to(bf)

            def _make_tc(m_env: str, f_env: str):
                with _temp_env(
                    TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE=m_env,
                    TRTLLM_QWEN4_EXP_HC_FIRST2_FAST=f_env,
                    TRTLLM_QWEN4_EXP_HC_MIX2_128CTA="0",
                ):

                    def _chain():
                        hc, inj = hc0, inj0
                        for i in range(n_sites):
                            wf, wu, wn = sites[i]
                            if mode_name == "qwen38_mixed98":
                                if i % 2 == 0:
                                    hc, low, inj, rstd = hc_mod.first_rows(
                                        hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, EPS, sh, gt
                                    )
                                    mixed, _, _ = hc_mod.mix_rows(
                                        low, rstd, wu, hc, wn, HC_COUNT, None
                                    )
                                else:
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

            def _make_v8():
                with _temp_env(TRTLLM_QWEN4_EXP_HC_LOWM_V8="1"):

                    def _chain():
                        hc, inj = hc0, inj0
                        for i in range(n_sites):
                            wf, wu, wn = sites[i]
                            if mode_name == "qwen38_mixed98":
                                if i % 2 == 0:
                                    hc, mixed, inj, _ = v8_mod.hc_site_lowm_v8(
                                        hc,
                                        blk,
                                        inj,
                                        wn,
                                        wf,
                                        wu,
                                        HC_COUNT,
                                        True,
                                        EPS,
                                        shared=sh,
                                        gate_logits=gt,
                                        global_scale=None,
                                    )
                                else:
                                    hc, mixed, inj, _ = v8_mod.hc_site_lowm_v8(
                                        hc,
                                        blk,
                                        inj,
                                        wn,
                                        wf,
                                        wu,
                                        HC_COUNT,
                                        True,
                                        EPS,
                                        global_scale=gscale,
                                    )
                            else:
                                gs = gscale if mode_name == "fp4" else None
                                hc, mixed, inj, _ = v8_mod.hc_site_lowm_v8(
                                    hc, blk, inj, wn, wf, wu, HC_COUNT, True, EPS, global_scale=gs
                                )
                        return mixed

                    return _capture_graph(_chain)

            g_stock = _make_tc("0", "0")
            g_f1m0 = _make_tc("0", "1")
            g_t2 = _make_tc("1", "1")
            g_v8 = _make_v8()

            ts, tv_s, (sa1, sa2), (vb1, vb2) = _bench_abba(g_stock, g_v8)
            tf10, tv_f10, _, _ = _bench_abba(g_f1m0, g_v8)
            tt2, tv_t2, (ta1, ta2), (vb3, vb4) = _bench_abba(g_t2, g_v8)
            extra = ""
            if rows == 1:

                def _chain_cute1():
                    hc, inj = hc0, inj0
                    for i in range(n_sites):
                        wf, wu, wn = sites[i]
                        if mode_name == "qwen38_mixed98":
                            if i % 2 == 0:
                                hc, part, ss = first1_mod.launch(
                                    hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, sh, gt
                                )
                                mixed, inj, _, _ = mix1_mod.launch(
                                    part, ss, wu, hc, wn, EPS, HC_COUNT, True, None
                                )
                            else:
                                hc, part, ss = first1_mod.launch(
                                    hc, blk, inj, wn, wf, HC_COUNT, RANK + 4
                                )
                                mixed, inj, _, _ = mix1_mod.launch(
                                    part, ss, wu, hc, wn, EPS, HC_COUNT, True, gscale
                                )
                        else:
                            gs = gscale if mode_name == "fp4" else None
                            hc, part, ss = first1_mod.launch(
                                hc, blk, inj, wn, wf, HC_COUNT, RANK + 4
                            )
                            mixed, inj, _, _ = mix1_mod.launch(
                                part, ss, wu, hc, wn, EPS, HC_COUNT, True, gs
                            )
                    return mixed

                g_c1 = _capture_graph(_chain_cute1)
                tc1, tv_c1, _, _ = _bench_abba(g_c1, g_v8)
                extra = f" | 1row-CuTe: {tc1:5.1f} ({tc1 - tv_c1:+6.1f}, {tc1 / tv_c1:.3f}x)"
            print(
                f"  M={rows} | Stock(0/0): {ts:5.1f} [{sa1:.1f},{sa2:.1f}] "
                f"| T2(1/0): {tf10:5.1f} | T2(1/1): {tt2:5.1f} [{ta1:.1f},{ta2:.1f}] "
                f"| W2A_V8: {tv_t2:5.1f} [{vb3:.1f},{vb4:.1f}] ({tv_t2 / 98:.2f}/s) "
                f"| vs Stock: {ts - tv_s:+6.1f} ({ts / tv_s:.3f}x) "
                f"| vs T2(1/1): {tt2 - tv_t2:+6.1f} ({tt2 / tv_t2:.3f}x){extra}",
                flush=True,
            )

    # Also measure raw non-overlapping PDL=0 at M=4 qwen38_mixed98
    print(
        "\n=== 98-Site Cold-L2 Raw Non-Overlapping ABBA (qwen38_mixed98, M=4, PDL=0) ===",
        flush=True,
    )
    os.environ["TRTLLM_ENABLE_PDL"] = "0"
    if hasattr(get_env_enable_pdl, "cache_clear"):
        get_env_enable_pdl.cache_clear()
    g = torch.Generator(device=dev).manual_seed(46)
    hc0 = (torch.randn(4, WIDTH, generator=g, device=dev) * 0.5).to(bf)
    blk = (torch.randn(4, HIDDEN, generator=g, device=dev) * 0.5).to(bf)
    sh = (torch.randn(4, HIDDEN, generator=g, device=dev) * 0.5).to(bf)
    gt = torch.randn(4, 1, generator=g, device=dev).to(bf)
    inj0 = (torch.rand(4, HC_COUNT, generator=g, device=dev) * 2).to(bf)

    def _mk0(m_env, f_env):
        with _temp_env(
            TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE=m_env,
            TRTLLM_QWEN4_EXP_HC_FIRST2_FAST=f_env,
            TRTLLM_QWEN4_EXP_HC_MIX2_128CTA="0",
        ):

            def _ch():
                hc, inj = hc0, inj0
                for i in range(n_sites):
                    wf, wu, wn = sites[i]
                    if i % 2 == 0:
                        hc, low, inj, rstd = hc_mod.first_rows(
                            hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, EPS, sh, gt
                        )
                        mixed, _, _ = hc_mod.mix_rows(low, rstd, wu, hc, wn, HC_COUNT, None)
                    else:
                        hc, low, inj, rstd = hc_mod.first_rows(
                            hc, blk, inj, wn, wf, HC_COUNT, RANK + 4, EPS
                        )
                        mixed, _, _ = hc_mod.mix_rows(low, rstd, wu, hc, wn, HC_COUNT, gscale)
                return mixed

            return _capture_graph(_ch)

    with _temp_env(TRTLLM_QWEN4_EXP_HC_LOWM_V8="1"):

        def _ch_v8_0():
            hc, inj = hc0, inj0
            for i in range(n_sites):
                wf, wu, wn = sites[i]
                if i % 2 == 0:
                    hc, mixed, inj, _ = v8_mod.hc_site_lowm_v8(
                        hc,
                        blk,
                        inj,
                        wn,
                        wf,
                        wu,
                        HC_COUNT,
                        True,
                        EPS,
                        shared=sh,
                        gate_logits=gt,
                        global_scale=None,
                    )
                else:
                    hc, mixed, inj, _ = v8_mod.hc_site_lowm_v8(
                        hc, blk, inj, wn, wf, wu, HC_COUNT, True, EPS, global_scale=gscale
                    )
            return mixed

        g_v8_0 = _capture_graph(_ch_v8_0)

    g_s0 = _mk0("0", "0")
    g_t0 = _mk0("1", "1")
    ts0, tv0_s, _, _ = _bench_abba(g_s0, g_v8_0)
    tt0, tv0_t, _, _ = _bench_abba(g_t0, g_v8_0)
    print(
        f"  M=4 PDL=0 | Stock: {ts0:5.1f} | T2(1/1): {tt0:5.1f} | W2A_V8: {tv0_t:5.1f} ({tv0_t / 98:.2f}/s) "
        f"| vs Stock: {ts0 - tv0_s:+6.1f} ({ts0 / tv0_s:.3f}x) | vs T2(1/1): {tt0 - tv0_t:+6.1f} ({tt0 / tv0_t:.3f}x)",
        flush=True,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "wrapper, cell",
    [
        *((v8_mod.qwen4_exp_hc_lowm_v8_first, c) for c in v8_mod.qwen4_exp_hc_lowm_v8_first.CELLS),
        *((v8_mod.qwen4_exp_hc_lowm_v8_mix, c) for c in v8_mod.qwen4_exp_hc_lowm_v8_mix.CELLS),
    ],
    ids=lambda x: x.why if hasattr(x, "why") else type(x).__name__,
)
def test_hc_lowm_v8_cells_spec(wrapper, cell):
    """Verify every certified cell of `qwen4_exp_hc_lowm_v8_{first,mix}.CELLS`."""
    assert 1 <= cell.spec["rows"] <= v8_mod.MAX_ROWS
    assert wrapper.ARCHS == frozenset({v8_mod.Arch.SM_103})


if __name__ == "__main__":
    _run_98site_abba_microbench()
