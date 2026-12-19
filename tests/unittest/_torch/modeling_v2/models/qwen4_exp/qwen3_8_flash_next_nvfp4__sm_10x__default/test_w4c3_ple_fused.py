# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-4 Closer W4-C3 unit, AST safety, numerical parity, rollback/promotion, and CUDA-graph
tests for `ple_lowlat_fused` (`TRTLLM_QWEN4_EXP_PLE_LOWLAT_FUSED=1`).

Covers:
  1. CPU-only tests:
     - Default-OFF env switch invariant (`TRTLLM_QWEN4_EXP_PLE_LOWLAT_FUSED`)
     - `supports_ple_kv_proj` / `supports_ple_tail` bounds & plan SM103 resource invariants
     - Static AST PDL pre-wait audits for `_PleKvProjV8PdlKernel` and `_PleTailFusedPdlKernel`
  2. Real GB300 SM103 GPU tests:
     - `ple_kv_proj_v8_pdl` strict BF16 ULP parity across M = 1..16, non-aligned tail N,
       unaligned activation strides, custom out buffers, PDL on/off
     - `ple_tail_fused_pdl` strict parity vs float64 `PleGateConvInjectNorm.reference` & stock
       Triton across M = 1..16, cluster sizes {1, 4, 8}, all 3 inject modes, col-slice strides,
       zero-dot gate edge case, extreme negative conv values
     - Full speculative rollback & promotion verification: `spec_rollback_stage` ->
       `ple_tail_fused_pdl(conv_input=...)` -> `spec_rollback_commit` for every acceptance
       length a = 1..4 matches sequential step-by-step execution; `pad_slot_id`,
       `has_initial_states`, `publish_end`, ragged/zero-length sequences, int32/int64 metadata
     - Clean fallback on unsupported shapes & CUDA-graph capture/replay parity including
       concurrent `_ple_stream` fork + join.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.spec_rollback_commit import (
    spec_rollback_stage,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple import ple_lowlat_fused as ple_mod
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_gate_conv_inject_norm import (
    CKPT_CLAMP_MIN,
    CKPT_DILATION,
    CKPT_HC_COUNT,
    CKPT_HIDDEN,
    ple_gate_conv_inject_norm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_lowlat_fused import (
    MAX_ROWS,
    PLE_CONV_KSIZE,
    PLE_CONV_STATE,
    PLE_K,
    PLE_LOWLAT_FUSED_ENV,
    PLE_N_KEY,
    PLE_N_VAL,
    plan_ple_kv_proj,
    plan_ple_tail,
    ple_kv_proj_v8_pdl,
    ple_lowlat_fused_enabled,
    ple_tail_fused_pdl,
    precompile_ple_lowlat_fused,
    supports_ple_kv_proj,
    supports_ple_tail,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Wave-4 W4-C3 PLE kernels are certified on SM103 (GB300)",
)

_BF16_ULP = 2.0**-7
WIDTH = CKPT_HC_COUNT * CKPT_HIDDEN
EPS = 1e-6


def _assert_bf16_ulp(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    element_ulp: float = 4.0,
    rms_ulp: float = 2.0,
    label: str = "",
) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    diff = (out.float() - ref.float()).abs()
    row_scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_ulp = float((diff / (row_scale * _BF16_ULP)).max().item())
    rms = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_ulp <= element_ulp and rms <= rms_ulp, (
        f"{label} BF16 parity exceeded: max_ulp={max_ulp:.2f} (<= {element_ulp}), "
        f"rms_ulp={rms:.2f} (<= {rms_ulp})"
    )


# =============================================================================
# 1. CPU-only tests: default-OFF switch, plans, guards, static PDL AST audits
# =============================================================================


@pytest.mark.cpu_only
def test_default_off_env_switch(monkeypatch):
    monkeypatch.delenv(PLE_LOWLAT_FUSED_ENV, raising=False)
    assert ple_lowlat_fused_enabled() is False
    for val in ("", "0", "off", "false", "no", " OFF "):
        monkeypatch.setenv(PLE_LOWLAT_FUSED_ENV, val)
        assert ple_lowlat_fused_enabled() is False
    for val in ("1", "on", "true", "yes"):
        monkeypatch.setenv(PLE_LOWLAT_FUSED_ENV, val)
        assert ple_lowlat_fused_enabled() is True


@pytest.mark.cpu_only
def test_supports_and_plan_invariants():
    for m in range(1, MAX_ROWS + 1):
        assert supports_ple_kv_proj(m, PLE_K, PLE_N_KEY, PLE_N_VAL)
        warps, gc, maxr = plan_ple_kv_proj(m, PLE_K, PLE_N_KEY, PLE_N_VAL)
        assert 1 <= warps <= 32
        assert 1 <= gc <= 100, f"grid_ctas={gc} outside low-CTA de-contention envelope"
        assert warps * 32 * maxr <= 65536, f"CTA reg budget exceeded: {warps * 32 * maxr}"
    assert not supports_ple_kv_proj(0, PLE_K, PLE_N_KEY, PLE_N_VAL)
    assert not supports_ple_kv_proj(MAX_ROWS + 1, PLE_K, PLE_N_KEY, PLE_N_VAL)
    assert not supports_ple_kv_proj(4, 96, PLE_N_KEY, PLE_N_VAL)

    for num_seqs in range(1, MAX_ROWS + 1):
        for mr in (1, 2, 3, 4, 8):
            if num_seqs * mr <= MAX_ROWS:
                assert supports_ple_tail(
                    num_seqs * mr,
                    WIDTH,
                    CKPT_HC_COUNT,
                    PLE_CONV_KSIZE,
                    CKPT_DILATION,
                    PLE_CONV_STATE,
                    mr,
                )
            max_p, cs, vec, maxr = plan_ple_tail(num_seqs, mr)
            assert max_p >= mr and max_p in (1, 2, 4, 8)
            assert cs in (1, 2, 4, 8) and vec in (2, 4)
            threads = (CKPT_HIDDEN // cs) // vec
            assert threads % 32 == 0 and threads <= 1024
            assert threads * maxr <= 65536
    assert not supports_ple_tail(0, WIDTH, CKPT_HC_COUNT, 4, 3, 9, 4)
    assert not supports_ple_tail(MAX_ROWS + 1, WIDTH, CKPT_HC_COUNT, 4, 3, 9, 4)
    assert not supports_ple_tail(4, 512 * 4, CKPT_HC_COUNT, 4, 3, 9, 4)


@pytest.mark.cpu_only
def test_ast_pdl_prewait_ordering():
    """Verify static weights preload strictly BEFORE _gdc_wait_token and dynamic loads occur AFTER."""
    for cls, pre_fn, post_fn in (
        (ple_mod._PleKvProjV8PdlKernel, "_ld_v8_evict_pinned", "_ld_v8_ca_tok"),
        (ple_mod._PleTailFusedPdlKernel, "_load_vec_nc_pinned", "_load_vec_ca_tok"),
    ):
        src = textwrap.dedent(inspect.getsource(cls.kernel))
        tree = ast.parse(src)
        wait_lines = []
        pre_lines = []
        post_lines = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if name in ("_gdc_wait", "_gdc_wait_token"):
                    wait_lines.append(node.lineno)
                elif name == pre_fn:
                    pre_lines.append(node.lineno)
                elif name == post_fn:
                    post_lines.append(node.lineno)
        assert len(wait_lines) == 1, (
            f"{cls.__name__} must have exactly one _gdc_wait/_gdc_wait_token"
        )
        wline = wait_lines[0]
        assert pre_lines and all(ln < wline for ln in pre_lines), (
            f"{cls.__name__}: static preload {pre_lines} must precede wait at line {wline}"
        )
        assert post_lines and all(ln > wline for ln in post_lines), (
            f"{cls.__name__}: dynamic activation load {post_lines} must follow wait at line {wline}"
        )


# =============================================================================
# 2. GPU SM103 Parity Tests: ple_kv_proj_v8_pdl
# =============================================================================


@_GPU
@pytest.mark.parametrize("m", [1, 2, 3, 4, 7, 8, 9, 12, 15, 16])
@pytest.mark.parametrize("pdl", [True, False])
def test_kv_proj_ckpt_parity(m: int, pdl: bool):
    dev = torch.device("cuda")
    torch.manual_seed(100 + m)
    ng = torch.randn(m, PLE_K, dtype=torch.bfloat16, device=dev)
    wk = (torch.randn(PLE_N_KEY, PLE_K, dtype=torch.bfloat16, device=dev) * 0.02).t()
    wv = (torch.randn(PLE_N_VAL, PLE_K, dtype=torch.bfloat16, device=dev) * 0.02).t()
    with true_fp32_matmul():
        ref_k = (ng.float() @ wk.float()).to(torch.bfloat16)
        ref_v = (ng.float() @ wv.float()).to(torch.bfloat16)
    got_k, got_v = ple_kv_proj_v8_pdl(ng, wk, wv, pdl=pdl)
    torch.cuda.synchronize()
    _assert_bf16_ulp(got_k, ref_k, element_ulp=2.5, rms_ulp=1.0, label=f"key M={m}")
    _assert_bf16_ulp(got_v, ref_v, element_ulp=2.5, rms_ulp=1.0, label=f"val M={m}")


@_GPU
def test_kv_proj_odd_n_unaligned_and_custom_out():
    dev = torch.device("cuda")
    torch.manual_seed(7)
    # Odd N not divisible by 8 or 16, strided ngram input, caller-provided out buffers
    ng_wide = torch.randn(6, PLE_K + 16, dtype=torch.bfloat16, device=dev)
    ng = ng_wide[:, :PLE_K]
    wk = (torch.randn(103, PLE_K, dtype=torch.bfloat16, device=dev) * 0.02).t()
    wv = (torch.randn(37, PLE_K, dtype=torch.bfloat16, device=dev) * 0.02).t()
    out_k = torch.empty((6, 103), dtype=torch.bfloat16, device=dev)
    out_v = torch.empty((6, 37), dtype=torch.bfloat16, device=dev)
    with true_fp32_matmul():
        ref_k = (ng.float() @ wk.float()).to(torch.bfloat16)
        ref_v = (ng.float() @ wv.float()).to(torch.bfloat16)
    got_k, got_v = ple_kv_proj_v8_pdl(ng, wk, wv, out_key=out_k, out_val=out_v, pdl=True)
    torch.cuda.synchronize()
    assert got_k.data_ptr() == out_k.data_ptr() and got_v.data_ptr() == out_v.data_ptr()
    _assert_bf16_ulp(got_k, ref_k, element_ulp=2.5, rms_ulp=1.0, label="odd_key")
    _assert_bf16_ulp(got_v, ref_v, element_ulp=2.5, rms_ulp=1.0, label="odd_val")


# =============================================================================
# 3. GPU SM103 Parity Tests: ple_tail_fused_pdl (All Modes & Edge Cases)
# =============================================================================


def _make_tail_weights(dev, seed=123):
    torch.manual_seed(seed)
    return (
        torch.randn(WIDTH, dtype=torch.bfloat16, device=dev) * 0.1,
        torch.randn(WIDTH, dtype=torch.bfloat16, device=dev) * 0.1,
        torch.randn(WIDTH, dtype=torch.bfloat16, device=dev) * 0.1,
        torch.randn(WIDTH, dtype=torch.bfloat16, device=dev) * 0.1,
        torch.randn(WIDTH, 1, PLE_CONV_KSIZE, dtype=torch.bfloat16, device=dev) * 0.2,
    )


@_GPU
@pytest.mark.parametrize(
    "lengths, inject_mode, stage_ci, plan",
    [
        ((1,), "none", False, (1, 8, 2, 128)),
        ((4,), "post", True, (4, 8, 2, 128)),
        ((4,), "post", True, (4, 4, 4, 128)),
        ((4,), "post", True, (4, 1, 4, 96)),
        ((4, 4), "shared", True, (4, 8, 2, 128)),
        ((4, 4, 4), "post", True, (4, 8, 2, 128)),
        ((4, 4, 4, 4), "post", True, (4, 4, 4, 128)),
        ((2,) * 8, "none", True, (2, 4, 4, 128)),
        ((1,) * 16, "post", False, (1, 1, 4, 96)),
        ((8,), "post", True, (8, 8, 2, 128)),
    ],
)
def test_tail_parity_all_shapes_and_modes(lengths, inject_mode, stage_ci, plan):
    dev = torch.device("cuda")
    nk, nq, nc, nx, cw = _make_tail_weights(dev, seed=200 + len(lengths))
    num_seqs = len(lengths)
    T = sum(lengths)
    qsl = torch.tensor(
        [0] + [sum(lengths[: i + 1]) for i in range(num_seqs)], dtype=torch.int64, device=dev
    )
    si = torch.tensor([(i * 7 + 3) % 64 for i in range(num_seqs)], dtype=torch.int32, device=dev)
    # Test col-slice non-contiguous strides on hc & out buffers
    hc_big = torch.randn(T, WIDTH * 2, dtype=torch.bfloat16, device=dev)
    hc = hc_big[:, :WIDTH]
    key = torch.randn(T, WIDTH, dtype=torch.bfloat16, device=dev)
    val = torch.randn(T, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
    st0 = torch.randn(64, WIDTH, PLE_CONV_STATE, dtype=torch.bfloat16, device=dev)

    inj_blk = None
    if inject_mode != "none":
        blk = torch.randn(T, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
        inj = torch.rand(T, CKPT_HC_COUNT, dtype=torch.bfloat16, device=dev) * 2.0
        if inject_mode == "shared":
            sh = torch.randn(T, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
            gl = torch.randn(T, 1, dtype=torch.bfloat16, device=dev)
            inj_blk = (blk, inj, sh, gl)
        else:
            inj_blk = (blk, inj, None, None)

    ref_hc, ref_nm, ref_st = ple_gate_conv_inject_norm.reference(
        hc,
        key,
        val,
        nk,
        nq,
        nc,
        cw,
        st0.clone(),
        si,
        qsl,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        max(lengths),
        inject_block=inj_blk,
    )
    st_tr = st0.clone()
    ci_tr = torch.empty((T, WIDTH), dtype=torch.bfloat16, device=dev) if stage_ci else None
    ple_gate_conv_inject_norm(
        hc,
        key,
        val,
        nk,
        nq,
        nc,
        cw,
        st_tr,
        si,
        qsl,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        max(lengths),
        conv_input=ci_tr,
        inject_block=inj_blk,
        pdl=True,
    )
    st_fu = st0.clone()
    ci_fu = torch.empty((T, WIDTH), dtype=torch.bfloat16, device=dev) if stage_ci else None
    ho_big = torch.empty(T, WIDTH * 2, dtype=torch.bfloat16, device=dev)
    nm_big = torch.empty(T, WIDTH * 2, dtype=torch.bfloat16, device=dev)
    fu_hc, fu_nm = ple_tail_fused_pdl(
        hc,
        key,
        val,
        nk,
        nq,
        nc,
        cw,
        st_fu,
        si,
        qsl,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        max(lengths),
        conv_input=ci_fu,
        out=(ho_big[:, :WIDTH], nm_big[:, :WIDTH]),
        inject_block=inj_blk,
        pdl=True,
        plan_override=plan,
    )
    torch.cuda.synchronize()
    _assert_bf16_ulp(fu_hc, ref_hc, element_ulp=4.0, rms_ulp=1.0, label="hc_out")
    _assert_bf16_ulp(fu_nm, ref_nm, element_ulp=4.0, rms_ulp=1.0, label="normed")
    _assert_bf16_ulp(
        st_fu[si.long()], ref_st[si.long()], element_ulp=3.0, rms_ulp=1.0, label="state"
    )
    if stage_ci:
        _assert_bf16_ulp(ci_fu, ci_tr, element_ulp=2.5, rms_ulp=1.0, label="conv_input")

    # Verify skip_next_norm=True produces bitwise identical hc_out, conv_input, and conv_states!
    st_sn = st0.clone()
    ci_sn = torch.empty((T, WIDTH), dtype=torch.bfloat16, device=dev) if stage_ci else None
    sn_hc, sn_nm = ple_tail_fused_pdl(
        hc,
        key,
        val,
        nk,
        nq,
        nc,
        cw,
        st_sn,
        si,
        qsl,
        None,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        max(lengths),
        conv_input=ci_sn,
        inject_block=inj_blk,
        pdl=True,
        skip_next_norm=True,
        plan_override=plan,
    )
    torch.cuda.synchronize()
    assert sn_nm is None
    assert torch.equal(sn_hc, fu_hc), "skip_next_norm=True hc_out diverged from full mode"
    assert torch.equal(st_sn, st_fu), "skip_next_norm=True conv_states diverged from full mode"
    if stage_ci:
        assert torch.equal(ci_sn, ci_fu), "skip_next_norm=True conv_input diverged from full mode"


@_GPU
def test_tail_rollback_promotion_pad_carry_ragged_and_zero_gate():
    """Verify pad_slot_id, has_initial_states, publish_end, zero-length seqs, int32 qsl,
    zero-dot gate (sign(0)==0), and full spec_rollback_stage -> ple_tail_fused_pdl ->
    spec_rollback_commit round-trip for every accepted length a in 1..4."""
    dev = torch.device("cuda")
    nk, nq, nc, nx, cw = _make_tail_weights(dev, seed=555)

    # 1. Ragged + pad_slot + mixed carry + publish_end + int32 qsl + int64 slots
    lengths = (4, 0, 2, 3)
    T = sum(lengths)
    qsl32 = torch.tensor([0, 4, 4, 6, 9], dtype=torch.int32, device=dev)
    si64 = torch.tensor([5, 11, -1, 22], dtype=torch.int64, device=dev)
    carries = torch.tensor([True, False, True, False], dtype=torch.bool, device=dev)
    hc = torch.randn(T, WIDTH, dtype=torch.bfloat16, device=dev)
    key = torch.randn(T, WIDTH, dtype=torch.bfloat16, device=dev)
    key[0].zero_()  # exact g == 0 -> sg == 0 -> sigmoid(0) == 0.5 edge case!
    val = torch.randn(T, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
    st0 = torch.randn(32, WIDTH, PLE_CONV_STATE, dtype=torch.bfloat16, device=dev)
    pub_end = 2

    ref_hc, ref_nm, ref_st = ple_gate_conv_inject_norm.reference(
        hc,
        key,
        val,
        nk,
        nq,
        nc,
        cw,
        st0.clone(),
        si64,
        qsl32,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        4,
        has_initial_states=carries,
        publish_end=pub_end,
    )
    st_fu = st0.clone()
    ci_fu = torch.empty_like(hc)
    fu_hc, fu_nm = ple_tail_fused_pdl(
        hc,
        key,
        val,
        nk,
        nq,
        nc,
        cw,
        st_fu,
        si64,
        qsl32,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        4,
        has_initial_states=carries,
        conv_input=ci_fu,
        pdl=True,
        publish_end=pub_end,
    )
    torch.cuda.synchronize()
    _assert_bf16_ulp(fu_hc, ref_hc, element_ulp=4.0, rms_ulp=1.0, label="edge_hc")
    _assert_bf16_ulp(fu_nm, ref_nm, element_ulp=4.0, rms_ulp=1.0, label="edge_nm")
    # Sequence 3 (slot 22, >= pub_end) must remain BITWISE untouched!
    assert torch.equal(st_fu[22], st0[22]), "publish_end violated on slot 22"
    # Sequence 1 (slot 11, length=0, carry=False, < pub_end) must publish all zeros!
    assert torch.equal(st_fu[11], torch.zeros_like(st_fu[11])), "fresh length=0 slot not zeroed"
    # Sequence 0 (slot 5) must match reference!
    _assert_bf16_ulp(st_fu[5], ref_st[5], element_ulp=3.0, rms_ulp=1.0, label="edge_slot5")

    # 2. Full speculative rollback commit round-trip for a = 1, 2, 3, 4 on 4 sequences (M=16)
    n, p = 4, 4
    slots = torch.tensor([2, 7, 13, 19], dtype=torch.int32, device=dev)
    qsl = torch.arange(0, n * p + 1, p, dtype=torch.int64, device=dev)
    ids = torch.randint(10, 1000, (n * p,), dtype=torch.int32, device=dev)
    ng_pool = torch.randint(10, 1000, (32, 2), dtype=torch.int64, device=dev)
    conv_pool0 = torch.randn(32, WIDTH, PLE_CONV_STATE, dtype=torch.bfloat16, device=dev)
    hc_v = torch.randn(n * p, WIDTH, dtype=torch.bfloat16, device=dev)
    key_v = torch.randn(n * p, WIDTH, dtype=torch.bfloat16, device=dev)
    val_v = torch.randn(n * p, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
    blk_v = torch.randn(n * p, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
    inj_v = torch.rand(n * p, CKPT_HC_COUNT, dtype=torch.bfloat16, device=dev) * 2.0

    conv_pool = conv_pool0.clone()
    ng_stream, conv_prev = spec_rollback_stage(ng_pool, conv_pool, slots, ids, p)
    ci_staged = torch.empty_like(hc_v)
    ple_tail_fused_pdl(
        hc_v,
        key_v,
        val_v,
        nk,
        nq,
        nc,
        cw,
        conv_pool,
        slots,
        qsl,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        p,
        conv_input=ci_staged,
        inject_block=(blk_v, inj_v, None, None),
        pdl=True,
    )
    accepted = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
    # Reconstruct ground truth for each sequence s with only its first `accepted[s]` rows!
    conv_truth = conv_pool0.clone()
    for s_idx in range(n):
        a = int(accepted[s_idx].item())
        s_qsl = torch.tensor([0, a], dtype=torch.int64, device=dev)
        s_si = slots[s_idx : s_idx + 1]
        b0 = s_idx * p
        ple_tail_fused_pdl(
            hc_v[b0 : b0 + a],
            key_v[b0 : b0 + a],
            val_v[b0 : b0 + a],
            nk,
            nq,
            nc,
            cw,
            conv_truth,
            s_si,
            s_qsl,
            nx,
            EPS,
            CKPT_HC_COUNT,
            CKPT_CLAMP_MIN,
            CKPT_DILATION,
            -1,
            a,
            inject_block=(blk_v[b0 : b0 + a], inj_v[b0 : b0 + a], None, None),
            pdl=True,
        )
    # Apply rollback commit formula (exact match to SpeculativeRollback.commit_speculative_states)
    conv_x = ci_staged.reshape(n, p, WIDTH)
    history = torch.cat([conv_prev, conv_x.transpose(1, 2)], dim=2)
    rows_idx = torch.arange(n, device=dev)
    conv_pool[slots.long()] = history.unfold(2, PLE_CONV_STATE, 1)[rows_idx, :, accepted.long()]
    torch.cuda.synchronize()
    assert torch.equal(conv_pool, conv_truth), (
        "Speculative rollback conv_pool != ground-truth accepted prefix!"
    )


@_GPU
def test_fallback_and_cuda_graph_concurrent_fork_join():
    """Verify fallback on unsupported rows and exact CUDA-graph replay parity for concurrent fork/join."""
    dev = torch.device("cuda")
    nk, nq, nc, nx, cw = _make_tail_weights(dev, seed=777)
    wk = (torch.randn(PLE_N_KEY, PLE_K, dtype=torch.bfloat16, device=dev) * 0.02).t()
    wv = (torch.randn(PLE_N_VAL, PLE_K, dtype=torch.bfloat16, device=dev) * 0.02).t()

    # Fallback check: rows=32 (> MAX_ROWS=16) delegates cleanly to ple_gate_conv_inject_norm
    hc32 = torch.randn(32, WIDTH, dtype=torch.bfloat16, device=dev)
    k32 = torch.randn(32, WIDTH, dtype=torch.bfloat16, device=dev)
    v32 = torch.randn(32, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
    st32 = torch.randn(16, WIDTH, PLE_CONV_STATE, dtype=torch.bfloat16, device=dev)
    si8 = torch.arange(8, dtype=torch.int32, device=dev)
    qsl8 = torch.arange(0, 33, 4, dtype=torch.int64, device=dev)
    ho32, nm32 = ple_tail_fused_pdl(
        hc32,
        k32,
        v32,
        nk,
        nq,
        nc,
        cw,
        st32.clone(),
        si8,
        qsl8,
        nx,
        EPS,
        CKPT_HC_COUNT,
        CKPT_CLAMP_MIN,
        CKPT_DILATION,
        -1,
        4,
    )
    assert ho32.shape == (32, WIDTH) and nm32.shape == (32, WIDTH)

    # Precompile + CUDA-graph capture/replay of concurrent ple_stream front + main_stream tail
    precompile_ple_lowlat_fused(rows=(4,), max_ps=(4,), pdl=True)
    m = 4
    ng = torch.randn(m, PLE_K, dtype=torch.bfloat16, device=dev)
    hc = torch.randn(m, WIDTH, dtype=torch.bfloat16, device=dev)
    blk = torch.randn(m, CKPT_HIDDEN, dtype=torch.bfloat16, device=dev)
    inj = torch.rand(m, CKPT_HC_COUNT, dtype=torch.bfloat16, device=dev) * 2.0
    si = torch.tensor([3], dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, 4], dtype=torch.int64, device=dev)
    st_init = torch.randn(16, WIDTH, PLE_CONV_STATE, dtype=torch.bfloat16, device=dev)
    st_eager = st_init.clone()
    st_graph = st_init.clone()
    ci_eager = torch.empty_like(hc)
    ci_graph = torch.empty_like(hc)
    ho_graph = torch.empty_like(hc)
    nm_graph = torch.empty_like(hc)
    k_graph = torch.empty((m, PLE_N_KEY), dtype=torch.bfloat16, device=dev)
    v_graph = torch.empty((m, PLE_N_VAL), dtype=torch.bfloat16, device=dev)

    # 2 back-to-back eager steps to verify stateful back-to-back PDL conv_states ordering
    for _ in range(2):
        ke, ve = ple_kv_proj_v8_pdl(ng, wk, wv, pdl=True)
        ho_e, nm_e = ple_tail_fused_pdl(
            hc,
            ke,
            ve,
            nk,
            nq,
            nc,
            cw,
            st_eager,
            si,
            qsl,
            nx,
            EPS,
            CKPT_HC_COUNT,
            CKPT_CLAMP_MIN,
            CKPT_DILATION,
            -1,
            4,
            conv_input=ci_eager,
            inject_block=(blk, inj, None, None),
            pdl=True,
        )

    ple_stream = torch.cuda.Stream(device=dev)
    st_warm = st_init.clone()
    for _ in range(3):
        main = torch.cuda.current_stream()
        ple_stream.wait_stream(main)
        with torch.cuda.stream(ple_stream):
            ple_kv_proj_v8_pdl(ng, wk, wv, out_key=k_graph, out_val=v_graph, pdl=True)
        main.wait_stream(ple_stream)
        ple_tail_fused_pdl(
            hc,
            k_graph,
            v_graph,
            nk,
            nq,
            nc,
            cw,
            st_warm,
            si,
            qsl,
            nx,
            EPS,
            CKPT_HC_COUNT,
            CKPT_CLAMP_MIN,
            CKPT_DILATION,
            -1,
            4,
            conv_input=ci_graph,
            out=(ho_graph, nm_graph),
            inject_block=(blk, inj, None, None),
            pdl=True,
        )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        main = torch.cuda.current_stream()
        ple_stream.wait_stream(main)
        with torch.cuda.stream(ple_stream):
            ple_kv_proj_v8_pdl(ng, wk, wv, out_key=k_graph, out_val=v_graph, pdl=True)
        main.wait_stream(ple_stream)
        ple_tail_fused_pdl(
            hc,
            k_graph,
            v_graph,
            nk,
            nq,
            nc,
            cw,
            st_graph,
            si,
            qsl,
            nx,
            EPS,
            CKPT_HC_COUNT,
            CKPT_CLAMP_MIN,
            CKPT_DILATION,
            -1,
            4,
            conv_input=ci_graph,
            out=(ho_graph, nm_graph),
            inject_block=(blk, inj, None, None),
            pdl=True,
        )
    # Restore initial state before 2 graph replays
    st_graph.copy_(st_init)
    g.replay()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(ho_graph, ho_e), "CUDA-graph replay hc_out diverged from eager"
    assert torch.equal(nm_graph, nm_e), "CUDA-graph replay normed diverged from eager"
    assert torch.equal(ci_graph, ci_eager), "CUDA-graph replay conv_input diverged from eager"
    assert torch.equal(st_graph, st_eager), "CUDA-graph replay conv_states diverged from eager"


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ple_mod.ple_kv_proj_v8_pdl_op.CELLS, ids=lambda c: c.why)
def test_ple_kv_proj_v8_pdl_cells_spec(cell):
    """Verify every certified cell of `ple_kv_proj_v8_pdl_op.CELLS`."""
    spec = cell.spec
    assert ple_mod.supports_ple_kv_proj(spec["m"], spec["k"], spec["n_key"], spec["n_val"])


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ple_mod.ple_tail_fused_pdl_op.CELLS, ids=lambda c: c.why)
def test_ple_tail_fused_pdl_cells_spec(cell):
    """Verify every certified cell of `ple_tail_fused_pdl_op.CELLS`."""
    spec = cell.spec
    assert 1 <= sum(spec["lengths"]) <= 16
    assert ple_mod.ple_tail_fused_pdl_op.ARCHS == frozenset({ple_mod.Arch.SM_103})
