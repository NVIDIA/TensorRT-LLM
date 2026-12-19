# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-3 Track W3-B2 unit tests, static PDL safety audit, strict FP32/BF16 parity checks,
CUDA-graph PDL replay tests, and 48-layer cold-L2 chained ABBA microbenchmark vs Track T3
for `bf16_sharded_shared_fused_pdl` (`TRTLLM_QWEN4_EXP_SHARED_1LAUNCH=1`).
"""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import (
    bf16_sharded_shared_fused_pdl as fused_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import (
    bf16_sharded_down_fp32_pdl,
    bf16_sharded_gate_up_silu_pdl,
    precompile_sharded_shared_pdl,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_sharded_shared_fused_pdl import (
    SHARDED_SHARED_INTER_QS,
    SHARDED_SHARED_K,
    SHARDED_SHARED_MAX_ROWS,
    SHARED_1LAUNCH_ENV,
    bf16_sharded_shared_fused_pdl,
    precompile_sharded_shared_fused,
    sharded_shared_dn_tiling,
    sharded_shared_gu_tiling,
    shared_1launch_enabled,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Track W3-B2 GPU tests require SM103 (GB300)",
)

_BF16_ULP = 2.0**-7
_HIDDEN = SHARDED_SHARED_K  # 2560
_FULL_INTER = 640


def _assert_bf16_ulp(
    out: torch.Tensor, ref: torch.Tensor, *, element_ulp: float = 4.0, rms_ulp: float = 2.0
) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    diff = (out.float() - ref.float()).abs()
    row_scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_ulp = float((diff / (row_scale * _BF16_ULP)).max().item())
    rms = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_ulp <= element_ulp and rms <= rms_ulp, (
        f"BF16 parity exceeded band: max_ulp={max_ulp:.2f} (<= {element_ulp}), "
        f"rms_ulp={rms:.2f} (<= {rms_ulp})"
    )


def _assert_fp32_parity(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    element_bf16_ulp: float = 4.0,
    rms_bf16_ulp: float = 2.0,
) -> None:
    assert out.shape == ref.shape and out.dtype == torch.float32 and out.is_contiguous()
    diff = (out - ref).abs()
    row_scale = ref.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_bf16_ulp = float((diff / (row_scale * _BF16_ULP)).max().item())
    rms_ulp = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_bf16_ulp <= element_bf16_ulp and rms_ulp <= rms_bf16_ulp, (
        f"FP32 parity exceeded band: max_bf16_ulp={max_bf16_ulp:.3f} (<= {element_bf16_ulp}), "
        f"rms_bf16_ulp={rms_ulp:.3f} (<= {rms_bf16_ulp})"
    )


# =============================================================================
# 1. CPU-only Default-OFF Invariants, Guard Checks & Static PDL Safety Audit
# =============================================================================


@pytest.mark.cpu_only
def test_default_off_switch(monkeypatch):
    monkeypatch.delenv(SHARED_1LAUNCH_ENV, raising=False)
    assert shared_1launch_enabled() is False
    for val in ("", "0", "off", "false", "no", " FALSE "):
        monkeypatch.setenv(SHARED_1LAUNCH_ENV, val)
        assert shared_1launch_enabled() is False
    for val in ("1", "on", "true", "yes"):
        monkeypatch.setenv(SHARED_1LAUNCH_ENV, val)
        assert shared_1launch_enabled() is True


@pytest.mark.cpu_only
def test_tiling_tables_and_constants():
    assert SHARDED_SHARED_MAX_ROWS == 16
    assert SHARDED_SHARED_K == 2560
    assert SHARDED_SHARED_INTER_QS == (80, 160)
    for inter_q in SHARDED_SHARED_INTER_QS:
        for m in range(1, SHARDED_SHARED_MAX_ROWS + 1):
            nw, mr = sharded_shared_gu_tiling(m, inter_q)
            assert 40 % nw == 0 and mr in (64, 80)
            warps, n16_w, dn_mr = sharded_shared_dn_tiling(m, inter_q)
            assert 2560 % (warps * n16_w * 16) == 0 and dn_mr in (64, 80)
    with pytest.raises(ValueError):
        sharded_shared_gu_tiling(4, 64)
    with pytest.raises(ValueError):
        sharded_shared_gu_tiling(17, 80)
    with pytest.raises(ValueError):
        sharded_shared_dn_tiling(4, 64)


@pytest.mark.cpu_only
def test_is_valid_guards():
    for inter_q in SHARDED_SHARED_INTER_QS:
        width = -(-(2 * inter_q + 1) // 8) * 8
        a = torch.zeros(4, _HIDDEN, dtype=torch.bfloat16)
        gu_padded = torch.zeros(width, _HIDDEN, dtype=torch.bfloat16).t()
        gu_exact = torch.zeros(2 * inter_q, _HIDDEN, dtype=torch.bfloat16).t()
        dn_t = torch.zeros(_HIDDEN, inter_q, dtype=torch.bfloat16).t()

        bf16_sharded_shared_fused_pdl.is_valid(a, gu_padded, dn_t, inter_q, True, False, True)
        bf16_sharded_shared_fused_pdl.is_valid(a, gu_padded, dn_t, inter_q, True, True, True)
        bf16_sharded_shared_fused_pdl.is_valid(a, gu_exact, dn_t, inter_q, False, False, True)

        # Narrow gu_t refused when gate_logit is required
        with pytest.raises(AssertionError):
            bf16_sharded_shared_fused_pdl.is_valid(a, gu_exact, dn_t, inter_q, True, False, True)
        with pytest.raises(AssertionError):
            bf16_sharded_shared_fused_pdl.is_valid(a, gu_exact, dn_t, inter_q, False, True, True)
        # Row-major weights refused
        with pytest.raises(AssertionError):
            bf16_sharded_shared_fused_pdl.is_valid(a, gu_padded.contiguous(), dn_t, inter_q, True)
        with pytest.raises(AssertionError):
            bf16_sharded_shared_fused_pdl.is_valid(a, gu_padded, dn_t.contiguous(), inter_q, True)

    gu80 = torch.zeros(168, _HIDDEN, dtype=torch.bfloat16).t()
    dn80 = torch.zeros(_HIDDEN, 80, dtype=torch.bfloat16).t()
    for bad_m in (0, SHARDED_SHARED_MAX_ROWS + 1):
        with pytest.raises(AssertionError):
            bf16_sharded_shared_fused_pdl.is_valid(
                torch.zeros(bad_m, _HIDDEN, dtype=torch.bfloat16), gu80, dn80, 80, True
            )
    with pytest.raises(AssertionError):
        bf16_sharded_shared_fused_pdl.is_valid(
            torch.zeros(4, _HIDDEN, dtype=torch.float16),
            torch.zeros(168, _HIDDEN, dtype=torch.float16).t(),
            torch.zeros(_HIDDEN, 80, dtype=torch.float16).t(),
            80,
            True,
        )


@pytest.mark.cpu_only
def test_static_pdl_safety_ast_audit():
    """AST audit: in BOTH kernels, all activation/gate/output loads & stores execute strictly
    after `_gdc_wait()`, only static weight loads execute before `_gdc_wait()`, and zero CTA
    cluster barriers are emitted."""
    post_wait_ops = {
        "_ld_ca_v8",
        "_ld_ca_v4",
        "_ld_ca_v2",
        "_ld_bf16_f32",
        "_st_g_bf16",
        "_st_g_f32",
    }
    for cls in (fused_mod._GateUpV8ZeroClusterKernel, fused_mod._DownV8TransposedMmaFp32Kernel):
        src = textwrap.dedent(inspect.getsource(cls.kernel))
        tree = ast.parse(src)
        wait_lines = []
        post_lines = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "_gdc_wait":
                    wait_lines.append(node.lineno)
                elif node.func.id in post_wait_ops:
                    post_lines.append((node.func.id, node.lineno))
        assert len(wait_lines) == 1, f"{cls.__name__} must call _gdc_wait exactly once"
        assert post_lines, f"{cls.__name__} missing post-wait activation/output ops"
        earliest_post = min(ln for _, ln in post_lines)
        assert earliest_post > wait_lines[0], (
            f"{cls.__name__} touched dynamic tensor at line {earliest_post} before _gdc_wait at line {wait_lines[0]}"
        )
        cls_src = inspect.getsource(cls)
        assert "barrier.cluster" not in cls_src and "cluster=[" not in cls_src, (
            f"{cls.__name__} must remain zero-cluster"
        )


# =============================================================================
# 2. GPU Numerical Parity, Edge Cases, Sharded Reconstruction & CUDA-Graph Replay
# =============================================================================


@_GPU
@pytest.mark.parametrize(
    "cell",
    bf16_sharded_shared_fused_pdl.CELLS,
    ids=[c.why[:52] for c in bf16_sharded_shared_fused_pdl.CELLS],
)
def test_certified_cells(cell):
    s = cell.spec
    m, inter_q = s["m"], s["inter_q"]
    ret_gate, apply_sig, pdl = s["ret_gate"], s["apply_sig"], s["pdl"]
    need_gate = ret_gate or apply_sig
    width = -(-(2 * inter_q + 1) // 8) * 8 if need_gate else 2 * inter_q

    g = torch.Generator(device="cuda").manual_seed(cell.seed_base() % 2**31)
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    gu = (torch.randn(width, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5)).to(
        torch.bfloat16
    )
    if need_gate:
        gu[2 * inter_q + 1 :] = 0
    dn = (torch.randn(_HIDDEN, inter_q, generator=g, device="cuda") * (inter_q**-0.5)).to(
        torch.bfloat16
    )

    bf16_sharded_shared_fused_pdl.is_valid(x, gu.t(), dn.t(), inter_q, ret_gate, apply_sig, pdl)
    got = bf16_sharded_shared_fused_pdl(x, gu.t(), dn.t(), inter_q, ret_gate, apply_sig, pdl)
    ref = bf16_sharded_shared_fused_pdl.reference(
        x, gu.t(), dn.t(), inter_q, ret_gate, apply_sig, pdl
    )
    if ret_gate:
        _assert_fp32_parity(got[0], ref[0])
        _assert_bf16_ulp(got[1], ref[1])
    else:
        _assert_fp32_parity(got, ref)


@_GPU
@pytest.mark.parametrize("inter_q", [80, 160])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 11, 12, 16])
@pytest.mark.parametrize("apply_sig", [False, True])
@pytest.mark.parametrize("pdl", [True, False])
def test_parity_matrix(inter_q: int, m: int, apply_sig: bool, pdl: bool):
    width = -(-(2 * inter_q + 1) // 8) * 8
    g = torch.Generator(device="cuda").manual_seed(11000 + inter_q * 37 + m * 11 + int(apply_sig))
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    gu = (torch.randn(width, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5)).to(
        torch.bfloat16
    )
    gu[2 * inter_q + 1 :] = 0
    dn = (torch.randn(_HIDDEN, inter_q, generator=g, device="cuda") * (inter_q**-0.5)).to(
        torch.bfloat16
    )

    part, gl = bf16_sharded_shared_fused_pdl(x, gu.t(), dn.t(), inter_q, True, apply_sig, pdl)
    part_ref, gl_ref = bf16_sharded_shared_fused_pdl.reference(
        x, gu.t(), dn.t(), inter_q, True, apply_sig, pdl
    )
    _assert_fp32_parity(part, part_ref)
    _assert_bf16_ulp(gl, gl_ref)


@_GPU
@pytest.mark.parametrize("inter_q", [80, 160])
def test_zero_rows_and_extremes(inter_q: int):
    width = -(-(2 * inter_q + 1) // 8) * 8
    gu = torch.zeros(width, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    dn = torch.zeros(_HIDDEN, inter_q, dtype=torch.bfloat16, device="cuda")

    # M = 0 empty call
    x0 = torch.empty(0, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    p0, g0 = bf16_sharded_shared_fused_pdl(x0, gu.t(), dn.t(), inter_q, True, False, True)
    assert p0.shape == (0, _HIDDEN) and p0.dtype == torch.float32
    assert g0.shape == (0, 1) and g0.dtype == torch.bfloat16

    # Extreme SiLU & sigmoid values: gate in {0, -0, +60, +88, -100, -200}, logit in {0, 60, -200, 1.25}
    x = torch.zeros(6, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1.0
    x[:, 1] = torch.tensor(
        [0.0, 60.0, -200.0, 1.25, -5.0, 88.0], dtype=torch.bfloat16, device="cuda"
    )
    vals = torch.tensor(
        [0.0, -0.0, 60.0, 88.0, -100.0, -200.0], dtype=torch.bfloat16, device="cuda"
    )
    for j in range(6):
        gu[j, 0] = vals[j]
        gu[inter_q + j, 0] = torch.tensor(1.5, dtype=torch.bfloat16, device="cuda")
        dn[j, j] = torch.tensor(0.5, dtype=torch.bfloat16, device="cuda")
    gu[2 * inter_q, 1] = torch.tensor(1.0, dtype=torch.bfloat16, device="cuda")

    part, gl = bf16_sharded_shared_fused_pdl(x, gu.t(), dn.t(), inter_q, True, True, True)
    part_ref, gl_ref = bf16_sharded_shared_fused_pdl.reference(
        x, gu.t(), dn.t(), inter_q, True, True, True
    )
    assert torch.isfinite(part).all() and torch.isfinite(gl).all()
    assert torch.all(part[2] == 0.0)  # sigmoid(-200) == 0.0
    _assert_fp32_parity(part, part_ref)
    _assert_bf16_ulp(gl, gl_ref, element_ulp=1.0, rms_ulp=1.0)


@_GPU
@pytest.mark.parametrize("world", [8, 4])
@pytest.mark.parametrize("m", [4, 8, 12, 16])
def test_sharded_reconstructs_full_shared_expert(world: int, m: int):
    """Splitting a full [1288, 2560] gate|up|logit and [2560, 640] down weight into `world` shards
    identically to `modeling.py:_tep_finar_quarter_weights` and summing the `world` fp32 partials
    reproduces the full gated shared expert within <= 4 BF16 ULP."""
    inter_q = _FULL_INTER // world
    width_q = -(-(2 * inter_q + 1) // 8) * 8

    g = torch.Generator(device="cuda").manual_seed(18000 + world * 100 + m)
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    sh_gu = (
        torch.randn(2 * _FULL_INTER + 8, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5)
    ).to(torch.bfloat16)
    sh_gu[2 * _FULL_INTER + 1 :] = 0
    sh_dn = (
        torch.randn(_HIDDEN, _FULL_INTER, generator=g, device="cuda") * (_FULL_INTER**-0.5)
    ).to(torch.bfloat16)

    with true_fp32_matmul():
        g_full = x.float() @ sh_gu[:_FULL_INTER].float().t()
        u_full = x.float() @ sh_gu[_FULL_INTER : 2 * _FULL_INTER].float().t()
        act_full = (F.silu(g_full) * u_full).to(torch.bfloat16)
        logit_full = (x.float() @ sh_gu[2 * _FULL_INTER : 2 * _FULL_INTER + 1].float().t()).to(
            torch.bfloat16
        )
        full_gated_ref = (
            torch.sigmoid(logit_full.float()) * (act_full.float() @ sh_dn.float().t())
        ).to(torch.bfloat16)

    sum_ext_sig = torch.zeros(m, _HIDDEN, dtype=torch.float32, device="cuda")
    sum_fused_sig = torch.zeros(m, _HIDDEN, dtype=torch.float32, device="cuda")
    for rank in range(world):
        rows = torch.cat(
            [
                sh_gu[rank * inter_q : (rank + 1) * inter_q],
                sh_gu[_FULL_INTER + rank * inter_q : _FULL_INTER + (rank + 1) * inter_q],
                sh_gu[2 * _FULL_INTER : 2 * _FULL_INTER + 1],
            ]
        )
        gu_q = torch.zeros(width_q, _HIDDEN, dtype=torch.bfloat16, device="cuda")
        gu_q[: 2 * inter_q + 1] = rows
        dn_q = sh_dn[:, rank * inter_q : (rank + 1) * inter_q].contiguous()

        part_u, logit_q = bf16_sharded_shared_fused_pdl(
            x, gu_q.t(), dn_q.t(), inter_q, True, False, True
        )
        part_g, _ = bf16_sharded_shared_fused_pdl(x, gu_q.t(), dn_q.t(), inter_q, True, True, True)
        sum_ext_sig += torch.sigmoid(logit_q.float()) * part_u
        sum_fused_sig += part_g

    _assert_bf16_ulp(sum_ext_sig.to(torch.bfloat16), full_gated_ref, element_ulp=4.0, rms_ulp=2.0)
    _assert_bf16_ulp(sum_fused_sig.to(torch.bfloat16), full_gated_ref, element_ulp=4.0, rms_ulp=2.0)


@_GPU
@pytest.mark.parametrize("inter_q", [80, 160])
@pytest.mark.parametrize("m", [4, 8, 12, 16])
def test_pdl_chain_under_cuda_graph_replay(inter_q: int, m: int):
    """Capture an 8-layer PDL chain under a CUDA graph sharing the persistent 5 KiB `act` scratch
    and replay with fresh random inputs across 3 trials. Any premature activation or scratch read
    before `griddepcontrol.wait()` would observe stale values and fail."""
    n_chain = 8
    width = -(-(2 * inter_q + 1) // 8) * 8
    precompile_sharded_shared_fused([m], inter_q, hidden=_HIDDEN, pdl=True, return_gate_logit=True)

    g = torch.Generator(device="cuda").manual_seed(19100 + inter_q + m)
    gu_ws = [
        (torch.randn(width, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5))
        .to(torch.bfloat16)
        .t()
        for _ in range(n_chain)
    ]
    dn_ws = [
        (torch.randn(_HIDDEN, inter_q, generator=g, device="cuda") * (inter_q**-0.5))
        .to(torch.bfloat16)
        .t()
        for _ in range(n_chain)
    ]
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)

    def chain():
        h = x
        outs = []
        for gu_t, dn_t in zip(gu_ws, dn_ws):
            part, gl = bf16_sharded_shared_fused_pdl(h, gu_t, dn_t, inter_q, True, False, True)
            outs.append((part, gl))
            h = part.to(torch.bfloat16)
        return outs

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            chain()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = chain()

    for trial in range(3):
        gt = torch.Generator(device="cuda").manual_seed(19500 + trial * 17 + m)
        x.copy_(torch.randn(m, _HIDDEN, generator=gt, device="cuda").to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        h_ref = x
        for (gu_t, dn_t), (part, gl) in zip(zip(gu_ws, dn_ws), captured):
            part_ref, gl_ref = bf16_sharded_shared_fused_pdl.reference(
                h_ref, gu_t, dn_t, inter_q, True, False, True
            )
            _assert_fp32_parity(part, part_ref)
            _assert_bf16_ulp(gl, gl_ref, element_ulp=4.0, rms_ulp=2.0)
            h_ref = part.to(torch.bfloat16)


# =============================================================================
# 3. Standalone 48-Layer Cold-L2 Chained PDL=1 CUDA-Graph ABBA vs Track T3
# =============================================================================


def _capture_verified(fn, probe_tensor: torch.Tensor) -> torch.cuda.CUDAGraph:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    probe_tensor.zero_()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    assert probe_tensor.abs().max().item() > 0.0, "Captured CUDA graph was empty!"
    return g


def _time_graph(g: torch.cuda.CUDAGraph, *, warmup: int = 200, iters: int = 500) -> float:
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) * 1e3 / iters


def _abba(
    ga: torch.cuda.CUDAGraph, gb: torch.cuda.CUDAGraph, *, warmup: int = 200, iters: int = 500
):
    for _ in range(warmup):
        ga.replay()
        gb.replay()
    torch.cuda.synchronize()
    a1 = _time_graph(ga, warmup=50, iters=iters)
    b1 = _time_graph(gb, warmup=50, iters=iters)
    b2 = _time_graph(gb, warmup=50, iters=iters)
    a2 = _time_graph(ga, warmup=50, iters=iters)
    return 0.5 * (a1 + a2), 0.5 * (b1 + b2), (a1, a2), (b1, b2)


def run_microbench() -> None:
    assert torch.cuda.is_available(), "Microbench requires a CUDA GPU"
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name} | SMs: {props.multi_processor_count} | "
        f"L2: {props.L2_cache_size / 1024 / 1024:.1f} MiB | CC: {props.major}.{props.minor}"
    )

    n_layers = 48
    print(
        "\n=== 48-LAYER COLD-L2 CHAINED PDL=1 CUDA-GRAPH ABBA: W3-B2 vs T3 (warmup=200, timed=500) ==="
    )
    for inter_q in (80, 160):
        label = "TEP8" if inter_q == 80 else "TEP4"
        width = -(-(2 * inter_q + 1) // 8) * 8
        n_banks = 5 if inter_q == 80 else 3
        tot_layers = n_banks * n_layers
        gu_ws = [
            (torch.randn(width, _HIDDEN, device="cuda") * (_HIDDEN**-0.5)).to(torch.bfloat16).t()
            for _ in range(tot_layers)
        ]
        dn_ws = [
            (torch.randn(_HIDDEN, inter_q, device="cuda") * (inter_q**-0.5)).to(torch.bfloat16).t()
            for _ in range(tot_layers)
        ]
        precompile_sharded_shared_pdl([4, 8, 12, 16], inter_q, hidden=_HIDDEN, pdl=True)
        precompile_sharded_shared_fused([4, 8, 12, 16], inter_q, hidden=_HIDDEN, pdl=True)

        print(f"\n--- {label} (inter_q={inter_q}, cold-L2={tot_layers}L = {n_banks}x48L) ---")
        for m in (4, 8, 12, 16):
            x = torch.randn(m, _HIDDEN, device="cuda", dtype=torch.bfloat16)
            probe_t3 = torch.empty(m, _HIDDEN, device="cuda", dtype=torch.float32)
            probe_w3 = torch.empty(m, _HIDDEN, device="cuda", dtype=torch.float32)

            # Verify strict parity against exact FP32 reference before timing
            p_w3, g_w3 = bf16_sharded_shared_fused_pdl(
                x, gu_ws[0], dn_ws[0], inter_q, True, False, True
            )
            p_ref, g_ref = bf16_sharded_shared_fused_pdl.reference(
                x, gu_ws[0], dn_ws[0], inter_q, True, False, True
            )
            _assert_fp32_parity(p_w3, p_ref)
            _assert_bf16_ulp(g_w3, g_ref)

            def run_t3():
                for i in range(tot_layers):
                    act, _ = bf16_sharded_gate_up_silu_pdl(x, gu_ws[i], inter_q, True, True)
                    res = bf16_sharded_down_fp32_pdl(act, dn_ws[i], None, True)
                    if i == tot_layers - 1:
                        probe_t3.copy_(res)

            def run_w3():
                for i in range(tot_layers):
                    res, _ = bf16_sharded_shared_fused_pdl(
                        x, gu_ws[i], dn_ws[i], inter_q, True, False, True
                    )
                    if i == tot_layers - 1:
                        probe_w3.copy_(res)

            g_t3 = _capture_verified(run_t3, probe_t3)
            g_w3_graph = _capture_verified(run_w3, probe_w3)

            t3_raw, w3_raw, a_ab, b_ab = _abba(g_t3, g_w3_graph, warmup=200, iters=500)
            t3 = t3_raw / n_banks
            w3 = w3_raw / n_banks
            print(
                f"  M={m:2d}: T3={t3:6.1f}us (A1={a_ab[0] / n_banks:.1f}, A2={a_ab[1] / n_banks:.1f}) | "
                f"W3-B2={w3:6.1f}us (B1={b_ab[0] / n_banks:.1f}, B2={b_ab[1] / n_banks:.1f}) | "
                f"save={t3 - w3:+6.1f}us ({t3 / w3:.2f}x)"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    run_microbench()
