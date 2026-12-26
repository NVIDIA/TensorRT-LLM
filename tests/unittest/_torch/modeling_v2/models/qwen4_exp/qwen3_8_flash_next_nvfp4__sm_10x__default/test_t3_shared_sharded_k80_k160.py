# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track T3 unit tests, parity checks, CUDA-graph PDL replay tests, and 48-layer
chained ABBA microbenchmark for TP8/TP4 sharded shared-expert PDL kernels
(`bf16_sharded_gate_up_silu_pdl` and `bf16_sharded_down_fp32_pdl`) at K=80/160 & N=160/320.
"""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.activation.silu_and_mul_rows import (
    silu_and_mul_rows,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import bf16_gemv_pdl as gemv_mod
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import (
    MAX_ROWS,
    SHARDED_SHARED_INTER_QS,
    SHARDED_SHARED_K,
    SHARDED_SHARED_MAX_ROWS,
    SOUTS,
    TEP_FINAR_SHARED_PDL_ENV,
    TILING,
    bf16_gemv_pdl,
    bf16_sharded_down_fp32_pdl,
    bf16_sharded_gate_up_silu_pdl,
    precompile_sharded_shared_pdl,
    tep_finar_shared_pdl_enabled,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import low_m_bf16_mm

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Track T3 GPU tests require SM103 (GB300)",
)

_BF16_ULP = 2.0**-7  # 1 bf16 mantissa unit (matches test_wave1a_lowlat_kernels.py)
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
    out: torch.Tensor, ref: torch.Tensor, *, atol: float = 1e-4, rel_rms_tol: float = 1e-5
) -> None:
    assert out.shape == ref.shape and out.dtype == torch.float32 and out.is_contiguous()
    diff = (out - ref).abs()
    max_abs = float(diff.max().item())
    rel_rms = float((diff.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp(min=1e-9)).item())
    assert max_abs <= atol and rel_rms <= rel_rms_tol, (
        f"FP32 parity exceeded band: max_abs={max_abs:.3e} (<= {atol}), "
        f"rel_rms={rel_rms:.3e} (<= {rel_rms_tol})"
    )


# =============================================================================
# 1. CPU-only Default-OFF Invariants, Backward Compatibility & Guard Checks
# =============================================================================


@pytest.mark.cpu_only
def test_default_off_switch(monkeypatch):
    monkeypatch.delenv(TEP_FINAR_SHARED_PDL_ENV, raising=False)
    assert tep_finar_shared_pdl_enabled() is False
    for val in ("", "0", "off", "false", "no", " FALSE "):
        monkeypatch.setenv(TEP_FINAR_SHARED_PDL_ENV, val)
        assert tep_finar_shared_pdl_enabled() is False
    for val in ("1", "on", "true", "yes"):
        monkeypatch.setenv(TEP_FINAR_SHARED_PDL_ENV, val)
        assert tep_finar_shared_pdl_enabled() is True


@pytest.mark.cpu_only
def test_backward_compat_existing_bf16_gemv_pdl():
    assert MAX_ROWS == 4
    assert SOUTS == {6144: 2}
    for k in (2560, 6144, 640, 1536, 768):
        assert k in TILING
    assert bf16_gemv_pdl is gemv_mod.bf16_gemv_pdl
    assert SHARDED_SHARED_MAX_ROWS == 16
    assert SHARDED_SHARED_INTER_QS == (80, 160)


@pytest.mark.cpu_only
def test_gate_up_silu_is_valid_guards():
    for inter_q in (80, 160):
        width = -(-(2 * inter_q + 1) // 8) * 8
        a = torch.zeros(4, _HIDDEN, dtype=torch.bfloat16)
        w_padded = torch.zeros(width, _HIDDEN, dtype=torch.bfloat16).t()
        w_exact = torch.zeros(2 * inter_q, _HIDDEN, dtype=torch.bfloat16).t()
        bf16_sharded_gate_up_silu_pdl.is_valid(a, w_padded, inter_q, return_gate_logit=True)
        bf16_sharded_gate_up_silu_pdl.is_valid(a, w_exact, inter_q, return_gate_logit=False)

        # Too narrow when return_gate_logit=True
        with pytest.raises(AssertionError):
            bf16_sharded_gate_up_silu_pdl.is_valid(a, w_exact, inter_q, return_gate_logit=True)
        # Row-major mat_b refused
        with pytest.raises(AssertionError):
            bf16_sharded_gate_up_silu_pdl.is_valid(a, w_padded.contiguous(), inter_q, True)

    # M out of bounds
    w80 = torch.zeros(168, _HIDDEN, dtype=torch.bfloat16).t()
    for bad_m in (0, SHARDED_SHARED_MAX_ROWS + 1):
        with pytest.raises(AssertionError):
            bf16_sharded_gate_up_silu_pdl.is_valid(
                torch.zeros(bad_m, _HIDDEN, dtype=torch.bfloat16), w80, 80, True
            )
    # Unsupported inter_q
    with pytest.raises(AssertionError):
        bf16_sharded_gate_up_silu_pdl.is_valid(
            torch.zeros(4, _HIDDEN, dtype=torch.bfloat16),
            torch.zeros(136, _HIDDEN, dtype=torch.bfloat16).t(),
            64,
            False,
        )
    # Non-bf16 dtype
    with pytest.raises(AssertionError):
        bf16_sharded_gate_up_silu_pdl.is_valid(
            torch.zeros(4, _HIDDEN, dtype=torch.float16),
            torch.zeros(168, _HIDDEN, dtype=torch.float16).t(),
            80,
            False,
        )


@pytest.mark.cpu_only
def test_down_fp32_is_valid_guards():
    for k in (80, 160):
        a = torch.zeros(4, k, dtype=torch.bfloat16)
        w = torch.zeros(_HIDDEN, k, dtype=torch.bfloat16).t()
        gl_bf16 = torch.zeros(4, 1, dtype=torch.bfloat16)
        gl_strided = torch.zeros(4, 168, dtype=torch.bfloat16)[:, 160:161]
        gl_fp32 = torch.zeros(4, dtype=torch.float32)
        bf16_sharded_down_fp32_pdl.is_valid(a, w)
        bf16_sharded_down_fp32_pdl.is_valid(a, w, gl_bf16)
        bf16_sharded_down_fp32_pdl.is_valid(a, w, gl_strided)
        bf16_sharded_down_fp32_pdl.is_valid(a, w, gl_fp32)

        with pytest.raises(AssertionError):
            bf16_sharded_down_fp32_pdl.is_valid(a, w.contiguous())
        with pytest.raises(AssertionError):
            bf16_sharded_down_fp32_pdl.is_valid(a, w, torch.zeros(5, 1, dtype=torch.bfloat16))
        with pytest.raises(AssertionError):
            bf16_sharded_down_fp32_pdl.is_valid(a, w, torch.zeros(4, 1, dtype=torch.float16))

    with pytest.raises(AssertionError):
        bf16_sharded_down_fp32_pdl.is_valid(
            torch.zeros(4, 64, dtype=torch.bfloat16),
            torch.zeros(_HIDDEN, 64, dtype=torch.bfloat16).t(),
        )
    with pytest.raises(AssertionError):
        bf16_sharded_down_fp32_pdl.is_valid(
            torch.zeros(17, 80, dtype=torch.bfloat16),
            torch.zeros(_HIDDEN, 80, dtype=torch.bfloat16).t(),
        )


# =============================================================================
# 2. GPU Numerical Parity, Sharded Reconstruction, Edge Cases & CUDA-Graph Replay
# =============================================================================


@_GPU
@pytest.mark.parametrize(
    "cell",
    bf16_sharded_gate_up_silu_pdl.CELLS,
    ids=[c.why[:48] for c in bf16_sharded_gate_up_silu_pdl.CELLS],
)
def test_certified_gate_up_silu_cells(cell):
    s = cell.spec
    inter_q, m, gate, pdl = s["inter_q"], s["m"], s["gate"], s["pdl"]
    width = -(-(2 * inter_q + 1) // 8) * 8 if gate else 2 * inter_q
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base() % 2**31)
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(width, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5)).to(
        torch.bfloat16
    )
    if gate:
        w[2 * inter_q + 1 :] = 0
    bf16_sharded_gate_up_silu_pdl.is_valid(x, w.t(), inter_q, gate, pdl)
    got = bf16_sharded_gate_up_silu_pdl(x, w.t(), inter_q, gate, pdl)
    ref = bf16_sharded_gate_up_silu_pdl.reference(x, w.t(), inter_q, gate, pdl)
    if gate:
        _assert_bf16_ulp(got[0], ref[0])
        _assert_bf16_ulp(got[1], ref[1])
    else:
        _assert_bf16_ulp(got, ref)


@_GPU
@pytest.mark.parametrize(
    "cell",
    bf16_sharded_down_fp32_pdl.CELLS,
    ids=[c.why[:48] for c in bf16_sharded_down_fp32_pdl.CELLS],
)
def test_certified_down_fp32_cells(cell):
    s = cell.spec
    m, n, k, gate, pdl = s["m"], s["n"], s["k"], s["gate"], s["pdl"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base() % 2**31)
    a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device="cuda") * (k**-0.5)).to(torch.bfloat16)
    gl = torch.randn(m, 1, generator=g, device="cuda").to(torch.bfloat16) if gate else None
    bf16_sharded_down_fp32_pdl.is_valid(a, w.t(), gl, pdl)
    got = bf16_sharded_down_fp32_pdl(a, w.t(), gl, pdl)
    ref = bf16_sharded_down_fp32_pdl.reference(a, w.t(), gl, pdl)
    _assert_fp32_parity(got, ref)


@_GPU
@pytest.mark.parametrize("inter_q", [80, 160])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("return_gate_logit", [False, True])
@pytest.mark.parametrize("pdl", [True, False])
def test_gate_up_silu_parity(inter_q: int, m: int, return_gate_logit: bool, pdl: bool):
    width = -(-(2 * inter_q + 1) // 8) * 8 if return_gate_logit else 2 * inter_q
    g = torch.Generator(device="cuda").manual_seed(
        5000 + inter_q * 31 + m * 7 + int(return_gate_logit)
    )
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(width, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5)).to(
        torch.bfloat16
    )
    if return_gate_logit:
        w[2 * inter_q + 1 :] = 0
    b = w.t()

    bf16_sharded_gate_up_silu_pdl.is_valid(x, b, inter_q, return_gate_logit, pdl)
    got = bf16_sharded_gate_up_silu_pdl(x, b, inter_q, return_gate_logit, pdl)
    ref = bf16_sharded_gate_up_silu_pdl.reference(x, b, inter_q, return_gate_logit, pdl)

    if return_gate_logit:
        act, gl = got
        act_ref, gl_ref = ref
        _assert_bf16_ulp(act, act_ref, element_ulp=4.0, rms_ulp=2.0)
        _assert_bf16_ulp(gl, gl_ref, element_ulp=4.0, rms_ulp=2.0)
    else:
        _assert_bf16_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


@_GPU
def test_gate_up_silu_zero_rows_and_extremes():
    # m=0 empty call
    w = torch.zeros(168, _HIDDEN, dtype=torch.bfloat16, device="cuda").t()
    x0 = torch.empty(0, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    act0, gl0 = bf16_sharded_gate_up_silu_pdl(x0, w, 80, return_gate_logit=True, pdl=True)
    assert act0.shape == (0, 80) and gl0.shape == (0, 1)

    # Extreme SiLU inputs: 0, -0, +60, +88, -100, -200
    x = torch.zeros(6, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1.0
    w_ex = torch.zeros(168, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    vals = torch.tensor(
        [0.0, -0.0, 60.0, 88.0, -100.0, -200.0], dtype=torch.bfloat16, device="cuda"
    )
    # Put extreme values on column 0..5 of gate, and 1.5 on up
    for j in range(6):
        w_ex[j, 0] = vals[j]
        w_ex[80 + j, 0] = torch.tensor(1.5, dtype=torch.bfloat16, device="cuda")
    w_ex[160, 0] = torch.tensor(60.0, dtype=torch.bfloat16, device="cuda")
    act, gl = bf16_sharded_gate_up_silu_pdl(x, w_ex.t(), 80, return_gate_logit=True, pdl=True)
    act_ref, gl_ref = bf16_sharded_gate_up_silu_pdl.reference(x, w_ex.t(), 80, True, True)
    assert torch.isfinite(act).all() and torch.isfinite(gl).all()
    _assert_bf16_ulp(act, act_ref, element_ulp=2.0, rms_ulp=1.0)
    _assert_bf16_ulp(gl, gl_ref, element_ulp=1.0, rms_ulp=1.0)


@_GPU
@pytest.mark.parametrize("k", [80, 160])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("gate_mode", ["none", "bf16_contig", "bf16_strided", "fp32_1d"])
@pytest.mark.parametrize("pdl", [True, False])
def test_down_fp32_parity(k: int, m: int, gate_mode: str, pdl: bool):
    g = torch.Generator(device="cuda").manual_seed(7000 + k * 29 + m * 13 + int(pdl))
    a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(_HIDDEN, k, generator=g, device="cuda") * (k**-0.5)).to(torch.bfloat16)
    b = w.t()

    if gate_mode == "none":
        gl = None
    elif gate_mode == "bf16_contig":
        gl = torch.randn(m, 1, generator=g, device="cuda").to(torch.bfloat16)
    elif gate_mode == "bf16_strided":
        buf = torch.randn(m, 168, generator=g, device="cuda").to(torch.bfloat16)
        gl = buf[:, 160:161]
    else:
        gl = torch.randn(m, generator=g, device="cuda", dtype=torch.float32)

    bf16_sharded_down_fp32_pdl.is_valid(a, b, gl, pdl)
    out = bf16_sharded_down_fp32_pdl(a, b, gl, pdl)
    ref = bf16_sharded_down_fp32_pdl.reference(a, b, gl, pdl)
    _assert_fp32_parity(out, ref)


@_GPU
@pytest.mark.parametrize("k", [80, 160])
def test_down_fp32_zero_rows_and_extreme_gate_logits(k: int):
    w = torch.randn(_HIDDEN, k, device="cuda").to(torch.bfloat16).t()
    out0 = bf16_sharded_down_fp32_pdl(
        torch.empty(0, k, dtype=torch.bfloat16, device="cuda"), w, None, True
    )
    assert out0.shape == (0, _HIDDEN) and out0.dtype == torch.float32

    # Exact sigmoid points: 0.0 -> 0.5, +60.0 -> 1.0, -200.0 -> 0.0 (matching _tep_finar_selfcheck)
    g = torch.Generator(device="cuda").manual_seed(99 + k)
    a = torch.randn(4, k, generator=g, device="cuda").to(torch.bfloat16)
    gl = torch.tensor([[0.0], [60.0], [-200.0], [1.25]], dtype=torch.bfloat16, device="cuda")
    out = bf16_sharded_down_fp32_pdl(a, w, gl, pdl=True)
    ref = bf16_sharded_down_fp32_pdl.reference(a, w, gl, pdl=True)
    assert torch.isfinite(out).all()
    assert torch.all(out[2] == 0.0)
    _assert_fp32_parity(out, ref)


@_GPU
@pytest.mark.parametrize("world", [8, 4])
@pytest.mark.parametrize("m", [4, 8, 12, 16])
def test_sharded_reconstructs_full_shared_expert(world: int, m: int):
    """Splitting a full [1288, 2560] gate|up|gate_logit and [2560, 640] down weight into `world`
    shards identically to `modeling.py:_tep_finar_quarter_weights`, running our PDL kernels per
    rank, and summing the `world` fp32 partials reproduces the full gated shared expert within
    BF16 accumulation ULP (both ungated + external sigmoid, and down-fused sigmoid)."""
    inter_q = _FULL_INTER // world
    width_q = -(-(2 * inter_q + 1) // 8) * 8

    g = torch.Generator(device="cuda").manual_seed(8000 + world * 100 + m)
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

        act_q, logit_q = bf16_sharded_gate_up_silu_pdl(
            x, gu_q.t(), inter_q, return_gate_logit=True, pdl=True
        )
        part_ungated = bf16_sharded_down_fp32_pdl(act_q, dn_q.t(), gate_logit=None, pdl=True)
        part_gated = bf16_sharded_down_fp32_pdl(act_q, dn_q.t(), gate_logit=logit_q, pdl=True)
        sum_ext_sig += torch.sigmoid(logit_q.float()) * part_ungated
        sum_fused_sig += part_gated

    _assert_bf16_ulp(sum_ext_sig.to(torch.bfloat16), full_gated_ref, element_ulp=4.0, rms_ulp=2.0)
    _assert_bf16_ulp(sum_fused_sig.to(torch.bfloat16), full_gated_ref, element_ulp=4.0, rms_ulp=2.0)


@_GPU
@pytest.mark.parametrize("inter_q", [80, 160])
@pytest.mark.parametrize("m", [4, 8, 12, 16])
def test_pdl_chain_under_cuda_graph_replay(inter_q: int, m: int):
    """Capture a 4-layer PDL chain (gate_up_silu -> down_fp32) under a CUDA graph and replay with
    fresh inputs across 3 trials. If any kernel read its activation before `griddepcontrol.wait`,
    the second replay would observe stale values and fail."""
    width = -(-(2 * inter_q + 1) // 8) * 8
    precompile_sharded_shared_pdl([m], inter_q, hidden=_HIDDEN, pdl=True, return_gate_logit=True)

    g = torch.Generator(device="cuda").manual_seed(9100 + inter_q + m)
    gu_ws = [
        (torch.randn(width, _HIDDEN, generator=g, device="cuda") * (_HIDDEN**-0.5))
        .to(torch.bfloat16)
        .t()
        for _ in range(4)
    ]
    dn_ws = [
        (torch.randn(_HIDDEN, inter_q, generator=g, device="cuda") * (inter_q**-0.5))
        .to(torch.bfloat16)
        .t()
        for _ in range(4)
    ]
    x = torch.randn(m, _HIDDEN, generator=g, device="cuda").to(torch.bfloat16)

    def chain():
        h = x
        outs = []
        for gu_t, dn_t in zip(gu_ws, dn_ws):
            act, gl = bf16_sharded_gate_up_silu_pdl(
                h, gu_t, inter_q, return_gate_logit=True, pdl=True
            )
            part = bf16_sharded_down_fp32_pdl(act, dn_t, gate_logit=None, pdl=True)
            outs.append((act, gl, part))
            h = part.to(torch.bfloat16)
        return outs

    # Warmup on side stream before graph capture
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
        gt = torch.Generator(device="cuda").manual_seed(9500 + trial * 17 + m)
        x.copy_(torch.randn(m, _HIDDEN, generator=gt, device="cuda").to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        h_ref = x
        for (gu_t, dn_t), (act, gl, part) in zip(zip(gu_ws, dn_ws), captured):
            act_ref, gl_ref = bf16_sharded_gate_up_silu_pdl.reference(
                h_ref, gu_t, inter_q, True, True
            )
            _assert_bf16_ulp(act, act_ref, element_ulp=4.0, rms_ulp=2.0)
            _assert_bf16_ulp(gl, gl_ref, element_ulp=4.0, rms_ulp=2.0)
            part_ref = bf16_sharded_down_fp32_pdl.reference(act, dn_t, None, True)
            _assert_fp32_parity(part, part_ref)
            h_ref = part.to(torch.bfloat16)


# =============================================================================
# 3. Standalone 48-Layer Chained CUDA-Graph ABBA Microbenchmark on GB300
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
    w_full_gu = [
        (torch.randn(1296, _HIDDEN, device="cuda") * (_HIDDEN**-0.5)).to(torch.bfloat16).t()
        for _ in range(n_layers)
    ]
    w_full_dn = [
        (torch.randn(_HIDDEN, _FULL_INTER, device="cuda") * (_FULL_INTER**-0.5))
        .to(torch.bfloat16)
        .t()
        for _ in range(n_layers)
    ]

    print("\n=== 48-LAYER CHAINED CUDA-GRAPH ABBA MICROBENCH (warmup=200, timed=500, A-B-B-A) ===")
    for inter_q in (80, 160):
        label = "TEP8" if inter_q == 80 else "TEP4"
        width = -(-(2 * inter_q + 1) // 8) * 8
        # Multi-bank cold-L2 (> 260 MiB > 129 MiB GB300 L2)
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
        precompile_sharded_shared_pdl(
            [4, 8, 12, 16], inter_q, hidden=_HIDDEN, pdl=True, down_with_gate=True
        )

        print(f"\n--- {label} (inter_q={inter_q}, cold-L2={tot_layers}L / {n_banks} banks) ---")
        for m in (4, 8, 12, 16):
            x = torch.randn(m, _HIDDEN, device="cuda", dtype=torch.bfloat16)
            probe_ctrl = torch.empty(m, _HIDDEN, device="cuda", dtype=torch.float32)
            probe_shcb = torch.empty(m, _HIDDEN, device="cuda", dtype=torch.float32)
            probe_cand = torch.empty(m, _HIDDEN, device="cuda", dtype=torch.float32)
            probe_gate = torch.empty(m, _HIDDEN, device="cuda", dtype=torch.float32)

            def ctrl_full():
                for i in range(n_layers):
                    gug = low_m_bf16_mm(x, w_full_gu[i], True, 2)
                    a = silu_and_mul_rows(gug, _FULL_INTER)
                    res = torch.ops.trtllm.cublas_mm(a, w_full_dn[i], None, torch.float32)
                    if i == n_layers - 1:
                        probe_ctrl.copy_(res)

            def ctrl_shard_cublas():
                for i in range(n_layers):
                    gug = low_m_bf16_mm(x, gu_ws[i], True, 2)
                    a = silu_and_mul_rows(gug, inter_q)
                    res = torch.ops.trtllm.cublas_mm(a, dn_ws[i], None, torch.float32)
                    if i == n_layers - 1:
                        probe_shcb.copy_(res)

            def cand_warm48():
                for i in range(n_layers):
                    act, _ = bf16_sharded_gate_up_silu_pdl(x, gu_ws[i], inter_q, True, True)
                    res = bf16_sharded_down_fp32_pdl(act, dn_ws[i], None, True)
                    if i == n_layers - 1:
                        probe_cand.copy_(res)

            def cand_coldL2():
                for i in range(tot_layers):
                    act, _ = bf16_sharded_gate_up_silu_pdl(x, gu_ws[i], inter_q, True, True)
                    res = bf16_sharded_down_fp32_pdl(act, dn_ws[i], None, True)
                    if i == tot_layers - 1:
                        probe_cand.copy_(res)

            def cand_gated_coldL2():
                for i in range(tot_layers):
                    act, gl = bf16_sharded_gate_up_silu_pdl(x, gu_ws[i], inter_q, True, True)
                    res = bf16_sharded_down_fp32_pdl(act, dn_ws[i], gl, True)
                    if i == tot_layers - 1:
                        probe_gate.copy_(res)

            g_ctrl = _capture_verified(ctrl_full, probe_ctrl)
            g_shcb = _capture_verified(ctrl_shard_cublas, probe_shcb)
            g_cw = _capture_verified(cand_warm48, probe_cand)
            g_cc = _capture_verified(cand_coldL2, probe_cand)
            g_cg = _capture_verified(cand_gated_coldL2, probe_gate)

            t_ctrl_w, t_cand_w, a_w, b_w = _abba(g_ctrl, g_cw, warmup=200, iters=500)
            t_ctrl_c, t_cand_c_raw, a_c, b_c = _abba(g_ctrl, g_cc, warmup=200, iters=500)
            t_cand_c = t_cand_c_raw / n_banks
            t_shcb = _time_graph(g_shcb, warmup=200, iters=500)
            t_cg = _time_graph(g_cg, warmup=200, iters=500) / n_banks

            print(
                f"  M={m:2d}: CTRL_FULL={t_ctrl_w:6.1f}us (A1={a_w[0]:.1f},A2={a_w[1]:.1f}) | "
                f"CTRL_SHARD_CB={t_shcb:6.1f}us\n"
                f"        CAND_WARM48={t_cand_w:6.1f}us (B1={b_w[0]:.1f},B2={b_w[1]:.1f}) "
                f"-> save {t_ctrl_w - t_cand_w:+6.1f}us ({t_ctrl_w / t_cand_w:.2f}x)\n"
                f"        CAND_COLDL2={t_cand_c:6.1f}us (B1={b_c[0] / n_banks:.1f},B2={b_c[1] / n_banks:.1f}) "
                f"-> save {t_ctrl_c - t_cand_c:+6.1f}us ({t_ctrl_c / t_cand_c:.2f}x) | "
                f"GATED_COLDL2={t_cg:6.1f}us"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    run_microbench()
