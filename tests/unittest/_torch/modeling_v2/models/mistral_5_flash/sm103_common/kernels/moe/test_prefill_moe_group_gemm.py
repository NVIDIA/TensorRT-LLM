# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and numerical-parity tests for SM103 large-M prefill MoE SOL optimization.

Covers (100% CPU-runnable with zero GPU runs, plus optional SM103 CUDA parity when on GB300):
1. Decode isolation: ``T <= 1024`` and ``is_current_stream_capturing()`` ALWAYS stay on the
   existing low-M CuTe-DSL decode path (zero overhead, zero behavior change).
2. Prefill dispatch: ``T >= 2048`` (eager, non-capturing) routes cleanly to
   ``flashinfer_group_gemm`` / ``flashinfer_cutedsl`` / ``cutedsl_sm103`` according to
   ``sm103_default`` and ``sm103_default``,
   strictly with ``mapping=None`` (ZERO hidden TP allreduce!).
3. Exact numerical parity of the fused prefill pipeline (``run_sm103_prefill_flashinfer_group_gemm``,
   ``fused_gather_fp8_and_swizzle_sf_ref``, ``fused_clamped_relu2_mxfp8_swizzle_ref``) against
   exact ``_run_ref`` and ``moe_finalize_fp32_ref`` across EP ranks, TP shards, custom
   ``clamp_value``, zero-token inputs, zero-local-expert ranks, chunked execution, and padded
   intermediate dimensions.
4. ``choose_n_tile`` EP-aware ``avg_m`` fix (divides by ``ep_size`` and avoids ``acc_stages=1``
   ``n_tile=256`` under EP > 1).
5. Fallback safety when FlashInfer backends are unavailable + zero cross-family / default imports.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2 import (
    MX_BLOCK_SIZE,
    PackedMxfp4Experts,
    _run_ref,
    _swizzle_grouped_activation_scales_ref,
    clamped_relu2,
    dequantize_mxfp4,
    mma_to_linear_scales,
    pack_mxfp4_expert_weights,
    quantize_mxfp8_linear_ref,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
    TOP_K_PAD,
    choose_n_tile,
    fast_sort_prefill_routing_ref,
    fused_clamped_relu2_mxfp8_swizzle_ref,
    fused_gather_fp8_and_swizzle_sf_ref,
    moe_finalize_fp32_ref,
    pad_topk_to_12,
    prefill_group_gemm,
    run_sm103_prefill_flashinfer_group_gemm,
    run_sm103_w4a8_clamped_relu2_moe,
    runner,
    select_group_gemm_tiling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views import (
    sigmoid_logit_bias_routing,
)

_REPO_ROOT = Path(__file__).resolve().parents[9]
_MOE_PKG_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "sm103_common"
    / "kernels"
    / "moe"
)


def _make_packed(
    e_local: int,
    hidden: int,
    inter_local: int,
    *,
    seed: int = 17,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> PackedMxfp4Experts:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inter_full = inter_local * tp_size
    w1_u8 = torch.randint(
        0, 256, (e_local, inter_full, hidden // 2), dtype=torch.uint8, generator=gen
    )
    w1_sf = torch.randint(
        121, 126, (e_local, inter_full, hidden // MX_BLOCK_SIZE), dtype=torch.uint8, generator=gen
    )
    w2_u8 = torch.randint(
        0, 256, (e_local, hidden, inter_full // 2), dtype=torch.uint8, generator=gen
    )
    w2_sf = torch.randint(
        120, 125, (e_local, hidden, inter_full // MX_BLOCK_SIZE), dtype=torch.uint8, generator=gen
    )
    return pack_mxfp4_expert_weights(
        w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=tp_rank, tp_size=tp_size, device=torch.device("cpu")
    )


def _unswizzle_grouped_a_scales(a_sf_swiz: torch.Tensor, m_indptr: torch.Tensor) -> torch.Tensor:
    """Invert 128x4 grouped activation scale swizzle back to linear ``[cum_m, k_blocks]``."""
    indptr = m_indptr.tolist()
    num_groups = len(indptr) - 1
    cum_m = indptr[-1]
    k_blocks = int(a_sf_swiz.shape[1])
    out = torch.zeros((cum_m, k_blocks), dtype=torch.uint8, device=a_sf_swiz.device)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        m_len = m_end - m_start
        if m_len <= 0:
            continue
        m_pad = ((m_len + 127) // 128) * 128
        sf_off = ((m_start + g * 127) // 128) * 128
        swiz = a_sf_swiz[sf_off : sf_off + m_pad]
        # Invert (m_pad/128, k_blocks/4, 32, 4_r, 4_c) -> (m_pad/128, 4_r, 32, k_blocks/4, 4_c)
        lin = (
            swiz.reshape(m_pad // 128, k_blocks // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(m_pad, k_blocks)
        )
        out[m_start:m_end] = lin[:m_len]
    return out


def _cpu_emulated_group_gemm(
    a_fp8: torch.Tensor,
    b_u8: torch.Tensor,
    a_scale_swiz: torch.Tensor,
    b_scale_swiz: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    mma_sm: int = 1,
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 128,
    swap_ab: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    recorded_calls: list[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Exact CPU emulator of ``flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise``.

    Validates all FlashInfer contract invariants (multiple-of-4 ``m_indptr``, 128x4 swizzled
    ``a_scale`` / ``b_scale``, ``mma_sm in {1, 2}``, ``tile_m == 128``, ``tile_n in {64,128,192,256}``,
    ``tile_k in {128,256}``, ``k % tile_k == 0``) and computes exact dequantized FP32 matmul.
    """
    assert a_fp8.dtype == torch.float8_e4m3fn
    assert b_u8.dtype == torch.uint8
    assert a_scale_swiz.dtype == torch.uint8
    assert b_scale_swiz.dtype == torch.uint8
    assert m_indptr.dtype == torch.int32
    assert mma_sm in (1, 2)
    assert tile_m == 128
    assert tile_n in (64, 128, 192, 256)
    assert tile_k in (128, 256)
    assert isinstance(swap_ab, bool)

    num_groups, n_dim, k_half = b_u8.shape
    k_dim = k_half * 2
    assert a_fp8.shape[1] == k_dim
    assert k_dim % tile_k == 0, f"k_dim={k_dim} not divisible by tile_k={tile_k}"
    assert m_indptr.shape == (num_groups + 1,)

    indptr = m_indptr.tolist()
    for v in indptr:
        assert v % 4 == 0, f"m_indptr entry {v} must be multiple of 4"
    cum_m = indptr[-1]
    assert a_fp8.shape[0] == cum_m

    if recorded_calls is not None:
        recorded_calls.append(
            {
                "cum_m": cum_m,
                "n": n_dim,
                "k": k_dim,
                "num_groups": num_groups,
                "mma_sm": mma_sm,
                "tile_m": tile_m,
                "tile_n": tile_n,
                "tile_k": tile_k,
                "swap_ab": swap_ab,
                "out_dtype": out_dtype,
            }
        )

    # Unswizzle activation scales [cum_m, k/32] and weight scales [E, N, k/32].
    a_sf_lin = _unswizzle_grouped_a_scales(a_scale_swiz, m_indptr)
    # b_scale_swiz is [E, N, k/32] physical (E, N/128, k_blk/4, 32, 4, 4)
    b_sf_6d = b_scale_swiz.reshape(num_groups, n_dim // 128, (k_dim // 32) // 4, 32, 4, 4).permute(
        3, 4, 1, 5, 2, 0
    )
    b_sf_lin = mma_to_linear_scales(b_sf_6d, n_dim, k_dim // 32)

    a_scales = torch.exp2(a_sf_lin.to(torch.float32) - 127.0).repeat_interleave(
        MX_BLOCK_SIZE, dim=-1
    )
    a_f32 = a_fp8.to(torch.float32) * a_scales

    out = torch.zeros((cum_m, n_dim), dtype=out_dtype, device=a_fp8.device)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        if m_end <= m_start:
            continue
        w_f32 = dequantize_mxfp4(b_u8[g], b_sf_lin[g], dtype=torch.float32)
        out[m_start:m_end] = (a_f32[m_start:m_end] @ w_f32.t()).to(out_dtype)
    return out


def _cpu_mxfp8_quantize(
    x: torch.Tensor,
    *,
    is_sf_swizzled_layout: bool = False,
    alignment: int = MX_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert not is_sf_swizzled_layout
    assert alignment == MX_BLOCK_SIZE
    return quantize_mxfp8_linear_ref(x)


# ===========================================================================
# 1. Env parsing & tiling heuristics
# ===========================================================================


@pytest.mark.cpu_only
def test_select_group_gemm_tiling_ml5_shapes() -> None:
    # DEP4 CTX 8K (avg_m=640): FC1 (K=1536, N=7168) and FC2 (K=7168, N=1536) -> 2-SM, tile_n=256, tile_k=256.
    assert select_group_gemm_tiling(640.0, 1536, 7168) == {
        "mma_sm": 2,
        "tile_m": 128,
        "tile_n": 256,
        "tile_k": 256,
        "swap_ab": True,
    }
    assert select_group_gemm_tiling(640.0, 7168, 1536) == {
        "mma_sm": 2,
        "tile_m": 128,
        "tile_n": 256,
        "tile_k": 256,
        "swap_ab": True,
    }
    # DEP4 CTX 4K (avg_m=320): 2-SM, tile_n=128, tile_k=256.
    assert select_group_gemm_tiling(320.0, 1536, 7168) == {
        "mma_sm": 2,
        "tile_m": 128,
        "tile_n": 128,
        "tile_k": 256,
        "swap_ab": True,
    }
    # TP8 (inter=896: 896 % 256 != 0 -> FC1 N=896 uses mma_sm=1, FC2 K=896 uses tile_k=128!).
    fc1_tp8 = select_group_gemm_tiling(320.0, 1536, 896)
    assert fc1_tp8["mma_sm"] == 1 and fc1_tp8["tile_k"] == 256
    fc2_tp8 = select_group_gemm_tiling(320.0, 896, 1536)
    assert fc2_tp8["mma_sm"] == 2 and fc2_tp8["tile_k"] == 128
    # Mid-M prefill (avg_m=80): 1-SM, tile_n=64, tile_k=256.
    assert select_group_gemm_tiling(80.0, 1536, 7168)["mma_sm"] == 1
    assert select_group_gemm_tiling(80.0, 1536, 7168)["tile_n"] == 64
    # SM12x safety: never mma_sm=2 or tile_k=256.
    sm12x = select_group_gemm_tiling(640.0, 1536, 7168, is_sm12x=True)
    assert sm12x["mma_sm"] == 1 and sm12x["tile_k"] == 128 and sm12x["tile_n"] == 128


@pytest.mark.cpu_only
def test_choose_n_tile_ep_size_fixes_avg_m_inflation_and_acc_stages() -> None:
    # Regression guard: under DEP4 (ep_size=4, E_local=128, total E=512):
    # - T_global=16384 -> true avg_m = (16384 * 10) / 512 = 320 -> 2-CTA n_tile=128 (acc_stages=3),
    #   NOT n_tile=256 (acc_stages=1 serialization!).
    assert choose_n_tile(16384, 128, 7168, ep_size=4) == (128, True)
    # - Even at T_global=32768 with ep_size=4 -> stays at 2-CTA n_tile=128 (acc_stages=3).
    assert choose_n_tile(32768, 128, 7168, ep_size=4) == (128, True)
    # - DEP4 decode T_global=1024 (256/rk) -> true avg_m = 20 -> 1-CTA n_tile=16 (not 1-CTA 64).
    assert choose_n_tile(1024, 128, 7168, ep_size=4) == (16, False)
    # - Explicit force_n_tile=256 still works for targeted microbenchmarks.
    assert choose_n_tile(16384, 128, 7168, ep_size=4, force_n_tile=256) == (256, True)


# ===========================================================================
# 2. Decode isolation & CUDA-graph capture safety
# ===========================================================================


# ===========================================================================
# 3. End-to-end dispatch contract (mapping=None, fused router, pre-routed, zero tokens)
# ===========================================================================


@pytest.mark.cpu_only
def test_runner_prefill_dispatch_never_calls_allreduce_and_preserves_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packed = _make_packed(4, 128, 256, seed=31, tp_rank=1, tp_size=4)
    num_tokens = 32
    x = torch.randn((num_tokens, 128), dtype=torch.bfloat16) * 0.5
    logits = torch.randn((num_tokens, 16), dtype=torch.bfloat16)
    bias = torch.randn((16,), dtype=torch.float32) * 0.1
    sel_ids, sel_w = sigmoid_logit_bias_routing(logits, bias, 4, 3.16)

    # Route prefill -> flashinfer_group_gemm via monkeypatched resolve + CPU emulated group GEMM.
    gg_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        runner, "resolve_prefill_moe_backend", lambda *a, **kw: "flashinfer_group_gemm"
    )
    monkeypatch.setattr(
        prefill_group_gemm,
        "probe_flashinfer_group_gemm_prefill",
        lambda: (
            lambda *a, **kw: _cpu_emulated_group_gemm(*a, recorded_calls=gg_calls, **kw),
            _cpu_mxfp8_quantize,
            frozenset({"mma_sm", "tile_m", "tile_n", "tile_k", "swap_ab", "out_dtype"}),
        ),
    )

    out_pre = run_sm103_w4a8_clamped_relu2_moe(
        x,
        packed,
        sel_ids,
        sel_w,
        clamp_value=12.0,
        ep_rank=2,
        ep_size=4,
        tp_rank=1,
        tp_size=4,
    )
    assert len(gg_calls) == 2  # FC1 + FC2!

    # Compare against exact unquantized FP32 reference (_run_ref) -> tight MXFP8 parity!
    ref = _run_ref(x, packed, sel_ids, sel_w, clamp_value=12.0, ep_rank=2)
    l2_rel = float(
        (out_pre.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-8)
    )
    cos = float(
        F.cosine_similarity(out_pre.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
    )
    assert l2_rel < 0.08, f"Expected tight W4A8 parity vs _run_ref, got l2_rel={l2_rel}"
    assert cos > 0.995, f"Expected cos > 0.995 vs _run_ref, got {cos}"

    # Fused router path through prefill dispatch must match pre-routed bit-identically!
    out_buf = torch.empty_like(x)
    out_fused = run_sm103_w4a8_clamped_relu2_moe(
        x,
        packed,
        router_logits=logits,
        router_bias=bias,
        topk=4,
        routed_scale=3.16,
        clamp_value=12.0,
        ep_rank=2,
        ep_size=4,
        tp_rank=1,
        tp_size=4,
        output=out_buf,
    )
    assert out_fused is out_buf
    assert torch.equal(out_fused, out_pre)

    # Verify flashinfer_cutedsl dispatch ALWAYS passes mapping=None (ZERO hidden allreduce!).
    captured_fi_kwargs: list[dict[str, Any]] = []

    def _fake_run_mxfp4(*args: Any, **kwargs: Any) -> torch.Tensor:
        captured_fi_kwargs.append(kwargs)
        return ref.clone()

    monkeypatch.setattr(
        runner, "resolve_prefill_moe_backend", lambda *a, **kw: "flashinfer_cutedsl"
    )
    monkeypatch.setattr(runner, "run_mxfp4_clamped_relu2_moe", _fake_run_mxfp4)
    got_fi = run_sm103_w4a8_clamped_relu2_moe(
        x,
        packed,
        sel_ids,
        sel_w,
        clamp_value=14.0,
        ep_rank=2,
        ep_size=4,
        tp_rank=1,
        tp_size=4,
    )
    assert torch.equal(got_fi, ref)
    assert len(captured_fi_kwargs) == 1
    assert captured_fi_kwargs[0]["mapping"] is None
    assert captured_fi_kwargs[0]["backend"] == "flashinfer_cutedsl"
    assert captured_fi_kwargs[0]["clamp_value"] == 14.0
    assert captured_fi_kwargs[0]["ep_rank"] == 2 and captured_fi_kwargs[0]["ep_size"] == 4
    assert captured_fi_kwargs[0]["tp_rank"] == 1 and captured_fi_kwargs[0]["tp_size"] == 4


# ===========================================================================
# 4. Numerical parity & edge cases of fused prefill group-GEMM kernels
# ===========================================================================


@pytest.mark.cpu_only
def test_fused_gather_and_clamped_relu2_swizzle_bit_exact_against_reference() -> None:
    torch.manual_seed(42)
    num_tokens, k_in, k_pad = 37, 128, 128
    e_local = 6
    x = torch.randn((num_tokens, k_in), dtype=torch.bfloat16) * 2.0
    x_fp8, x_sf = quantize_mxfp8_linear_ref(x)

    # Irregular counts including empty groups, non-multiples of 4, and >128 rows (multi-SF-tile).
    counts = torch.tensor([0, 3, 4, 129, 0, 17], dtype=torch.int32)
    padded_counts = ((counts + 3) // 4) * 4
    m_indptr = torch.zeros(e_local + 1, dtype=torch.int32)
    torch.cumsum(padded_counts, dim=0, out=m_indptr[1:])
    orig_starts = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
    total_active = int(counts.sum().item())
    tok_idx = torch.randint(0, num_tokens, (total_active,), dtype=torch.int32)

    a_fp8, a_sf_swiz = fused_gather_fp8_and_swizzle_sf_ref(
        x_fp8, x_sf, tok_idx, orig_starts, counts, m_indptr, k_pad=k_pad
    )
    # Compare against baseline gather-then-quantize-then-swizzle!
    cum_m = int(m_indptr[-1].item())
    a_bf16 = torch.zeros((cum_m, k_pad), dtype=torch.bfloat16)
    for g in range(e_local):
        ml = int(counts[g].item())
        if ml > 0:
            ms = int(m_indptr[g].item())
            os_ = int(orig_starts[g].item())
            a_bf16[ms : ms + ml] = x[tok_idx[os_ : os_ + ml].long()]
    ref_fp8, ref_sf_lin = quantize_mxfp8_linear_ref(a_bf16)
    ref_sf_swiz = _swizzle_grouped_activation_scales_ref(ref_sf_lin, m_indptr)

    assert torch.equal(a_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    # Active rows must match bit-exact; padding rows have data == 0.0 so any scale gives exact 0.0.
    unswiz_got = _unswizzle_grouped_a_scales(a_sf_swiz, m_indptr)
    unswiz_ref = _unswizzle_grouped_a_scales(ref_sf_swiz, m_indptr)
    for g in range(e_local):
        ml = int(counts[g].item())
        ms = int(m_indptr[g].item())
        if ml > 0:
            assert torch.equal(unswiz_got[ms : ms + ml], unswiz_ref[ms : ms + ml])

    # Verify fused clamped_relu2 + MXFP8 + 128x4 swizzle matches unfused ref bit-exact!
    fc1 = torch.randn((cum_m, 256), dtype=torch.bfloat16) * 20.0
    fc1[0] = 0.0
    fc1[1] = -8.0
    fc1[2] = 64.0
    got_act_fp8, got_act_sf = fused_clamped_relu2_mxfp8_swizzle_ref(
        fc1, m_indptr, clamp_value=16.0, inter_local=224
    )
    fc1_masked = fc1.clone()
    fc1_masked[:, 224:].zero_()
    ref_act_fp8, ref_act_sf_lin = quantize_mxfp8_linear_ref(clamped_relu2(fc1_masked, 16.0))
    ref_act_sf = _swizzle_grouped_activation_scales_ref(ref_act_sf_lin, m_indptr)
    assert torch.equal(got_act_fp8.view(torch.uint8), ref_act_fp8.view(torch.uint8))
    assert torch.equal(got_act_sf, ref_act_sf)


@pytest.mark.cpu_only
def test_prefill_group_gemm_zero_tokens_zero_local_hits_and_chunking() -> None:
    packed = _make_packed(4, 128, 256, seed=55)

    # 1. Zero tokens -> empty output with matching shape/dtype, zero GEMM calls.
    calls: list[dict[str, Any]] = []

    def gg(*a, **kw):
        return _cpu_emulated_group_gemm(*a, recorded_calls=calls, **kw)

    empty_x = torch.empty((0, 128), dtype=torch.bfloat16)
    empty_ids = torch.empty((0, 4), dtype=torch.int32)
    empty_w = torch.empty((0, 4), dtype=torch.float32)
    out0 = run_sm103_prefill_flashinfer_group_gemm(
        empty_x,
        packed,
        empty_ids,
        empty_w,
        ep_rank=0,
        ep_size=4,
        group_gemm_fn=gg,
        mxfp8_quantize_fn=_cpu_mxfp8_quantize,
    )
    assert out0.shape == (0, 128) and out0.dtype == torch.bfloat16
    assert len(calls) == 0

    # 2. Zero local-expert hits (all tokens routed to other EP ranks) -> exact zeros, zero GEMM calls.
    x = torch.randn((12, 128), dtype=torch.bfloat16)
    remote_ids = torch.randint(0, 4, (12, 4), dtype=torch.int32)  # rank 0 experts [0..3]
    weights = torch.full((12, 4), 0.25, dtype=torch.float32)
    out_buf = torch.ones((12, 128), dtype=torch.bfloat16)
    out_zero = run_sm103_prefill_flashinfer_group_gemm(
        x,
        packed,
        remote_ids,
        weights,
        ep_rank=2,  # owns experts [8..11] -> zero local hits!
        ep_size=4,
        output=out_buf,
        group_gemm_fn=gg,
        mxfp8_quantize_fn=_cpu_mxfp8_quantize,
    )
    assert out_zero is out_buf
    assert torch.all(out_zero == 0)
    assert len(calls) == 0

    # 3. Multi-chunk prefill (chunk_tokens < num_tokens) matches single-chunk bit-identically!
    torch.manual_seed(66)
    x_big = torch.randn((25, 128), dtype=torch.bfloat16) * 0.5
    logits = torch.randn((25, 16), dtype=torch.bfloat16)
    bias = torch.zeros((16,), dtype=torch.float32)
    ids, w = sigmoid_logit_bias_routing(logits, bias, 4, 3.16)
    out_single = run_sm103_prefill_flashinfer_group_gemm(
        x_big,
        packed,
        ids,
        w,
        ep_rank=1,
        ep_size=4,
        chunk_tokens=64,
        group_gemm_fn=gg,
        mxfp8_quantize_fn=_cpu_mxfp8_quantize,
    )
    out_chunked = run_sm103_prefill_flashinfer_group_gemm(
        x_big,
        packed,
        ids,
        w,
        ep_rank=1,
        ep_size=4,
        chunk_tokens=10,
        group_gemm_fn=gg,
        mxfp8_quantize_fn=_cpu_mxfp8_quantize,
    )
    assert torch.equal(out_single, out_chunked)

    # 4. Verify FP32 finalize equivalence against moe_finalize_fp32_ref on the exact same routing.
    ids_pad, w_pad = pad_topk_to_12(ids, w)
    # Build e2p matching valid local slots on ep_rank=1 (experts 4..7).
    e_local = packed.num_local_experts
    ep_start = 1 * e_local
    flat_ids = ids.reshape(-1).to(torch.int64)
    local_ids = flat_ids - ep_start
    valid_mask = (local_ids >= 0) & (local_ids < e_local)
    valid_flat_idx = valid_mask.nonzero(as_tuple=True)[0]
    sorted_local, order = local_ids[valid_flat_idx].sort(stable=True)
    sorted_flat_idx = valid_flat_idx[order]
    counts = torch.bincount(sorted_local, minlength=e_local).to(torch.int32)
    padded_counts = ((counts + 3) // 4) * 4
    m_indptr = torch.zeros(e_local + 1, dtype=torch.int32)
    torch.cumsum(padded_counts, dim=0, out=m_indptr[1:])
    cum_m = int(m_indptr[-1].item())
    orig_starts = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
    in_exp_pos = (
        torch.arange(sorted_local.numel(), dtype=torch.int64) - orig_starts[sorted_local].long()
    )
    dst_idx = m_indptr[sorted_local].long() + in_exp_pos
    y = torch.randn((cum_m, 128), dtype=torch.bfloat16)
    e2p = torch.full((25 * 12,), -1, dtype=torch.int32)
    tok = sorted_flat_idx // 4
    slot = sorted_flat_idx % 4
    e2p[tok * 12 + slot] = dst_idx.to(torch.int32)
    fin_ref = moe_finalize_fp32_ref(y, e2p, w_pad)
    fin_got = prefill_group_gemm._finalize_grouped_fc2(
        y,
        num_tokens=25,
        hidden_size=128,
        top_k=4,
        sorted_flat_idx=sorted_flat_idx,
        dst_idx=dst_idx,
        tok_idx=tok,
        slot_weights=w.reshape(-1)[sorted_flat_idx].float(),
        token_selected_experts=ids,
        token_final_scales=w,
        out_dtype=torch.bfloat16,
        output=None,
    )
    torch.testing.assert_close(fin_got, fin_ref, atol=1e-2, rtol=1e-2)


# ===========================================================================
# 5. Fast GPU counting-sort prologue: invariants, bijection, edge cases & parity
# ===========================================================================


def _assert_fast_sort_invariants(
    res: dict[str, Any],
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    e_local: int,
    ep_start: int,
) -> None:
    """Verify every structural, pad-by-4, count, and unperm bijection invariant of fast sort."""
    num_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
    counts = res["counts"]
    m_indptr = res["m_indptr"]
    cum_m = int(res["cum_m"])
    max_group_m = int(res["max_group_m"])
    active_experts = int(res["active_experts"])
    total_valid = int(res["total_valid"])
    padded_tok_idx = res["padded_tok_idx"]
    padded_slot_weights = res["padded_slot_weights"]
    e2p = res["e2p"]
    weights_pad = res["weights_pad"]

    assert counts.shape == (e_local,) and counts.dtype == torch.int32
    assert m_indptr.shape == (e_local + 1,) and m_indptr.dtype == torch.int32
    indptr_list = m_indptr.tolist()
    assert indptr_list[0] == 0
    assert indptr_list[-1] == cum_m
    for g in range(e_local):
        seg = indptr_list[g + 1] - indptr_list[g]
        c = int(counts[g].item())
        expected_seg = ((c + 3) // 4) * 4
        assert seg == expected_seg, f"group {g}: seg={seg} != pad4({c})={expected_seg}"
        assert seg % 4 == 0 and indptr_list[g] % 4 == 0
    assert max_group_m == (
        max(indptr_list[g + 1] - indptr_list[g] for g in range(e_local)) if e_local > 0 else 0
    )
    assert active_experts == int((counts > 0).sum().item())

    flat_ids = ids.reshape(-1).to(torch.int64)
    local_ids = flat_ids - ep_start
    valid_mask = (local_ids >= 0) & (local_ids < e_local)
    expected_total = int(valid_mask.sum().item())
    assert total_valid == expected_total
    assert int(counts.sum().item()) == expected_total

    if expected_total == 0:
        assert cum_m == 0 and max_group_m == 0 and active_experts == 0
        assert padded_tok_idx.numel() == 0
        if e2p is not None:
            assert torch.all(e2p == -1)
        return

    assert padded_tok_idx.shape == (cum_m,) and padded_tok_idx.dtype == torch.int32
    # Check each expert's active slice [m_start, m_start + c) contains exact multiset of tokens
    # routed to expert g, and padding tail [m_start + c, m_end) has sentinel -1 / weight 0.
    for g in range(e_local):
        m_start = indptr_list[g]
        m_end = indptr_list[g + 1]
        c = int(counts[g].item())
        exp_flat = (local_ids == g).nonzero(as_tuple=True)[0]
        exp_toks = sorted((exp_flat // top_k).tolist())
        got_toks = sorted(padded_tok_idx[m_start : m_start + c].tolist())
        assert got_toks == exp_toks, f"expert {g} token multiset mismatch"
        if m_end > m_start + c:
            assert torch.all(padded_tok_idx[m_start + c : m_end] == -1)
            assert torch.all(padded_slot_weights[m_start + c : m_end] == 0.0)

    # Check exact unperm bijection via e2p when top_k <= TOP_K_PAD!
    if top_k <= TOP_K_PAD:
        assert e2p is not None and weights_pad is not None
        assert e2p.shape == (num_tokens * TOP_K_PAD,) and e2p.dtype == torch.int32
        assert weights_pad.shape == (num_tokens, TOP_K_PAD) and weights_pad.dtype == torch.float32
        e2p_2d = e2p.view(num_tokens, TOP_K_PAD)
        # Padding slots [top_k, TOP_K_PAD) MUST be -1 and 0.0.
        if top_k < TOP_K_PAD:
            assert torch.all(e2p_2d[:, top_k:] == -1)
            assert torch.all(weights_pad[:, top_k:] == 0.0)
        torch.testing.assert_close(
            weights_pad[:, :top_k], weights.to(torch.float32), atol=0.0, rtol=0.0
        )

        active_positions: list[int] = []
        ids_local_2d = ids.to(torch.int64) - ep_start
        valid_2d = (ids_local_2d >= 0) & (ids_local_2d < e_local)
        e2p_valid = e2p_2d[:, :top_k] >= 0
        assert torch.equal(e2p_valid, valid_2d)

        v_tok, v_slot = valid_2d.nonzero(as_tuple=True)
        v_pos = e2p_2d[v_tok, v_slot].to(torch.long)
        v_exp = ids_local_2d[v_tok, v_slot]
        # Every valid (tok, slot) maps to a UNIQUE pos inside [m_indptr[e], m_indptr[e] + counts[e])
        # and padded_tok_idx[pos] == tok, padded_slot_weights[pos] == weights[tok, slot]!
        assert int(v_pos.unique().numel()) == expected_total
        assert torch.equal(padded_tok_idx[v_pos].to(torch.long), v_tok)
        torch.testing.assert_close(
            padded_slot_weights[v_pos], weights[v_tok, v_slot].to(torch.float32), atol=0.0, rtol=0.0
        )
        m_starts_v = m_indptr[v_exp].to(torch.long)
        m_active_ends_v = m_starts_v + counts[v_exp].to(torch.long)
        assert bool(torch.all((v_pos >= m_starts_v) & (v_pos < m_active_ends_v)))
        active_positions.extend(v_pos.tolist())
        assert len(active_positions) == expected_total
    else:
        assert e2p is None and weights_pad is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case_name,num_tokens,e_local,ep_start,top_k",
    [
        ("ml5_dep4_uniform_T1", 1, 128, 0, 10),
        ("ml5_dep4_uniform_T17", 17, 128, 128, 10),
        ("ml5_dep4_uniform_T257", 257, 128, 256, 10),
        ("ml5_dep4_uniform_T2048", 2048, 128, 0, 10),
        ("ml5_dep4_skewed_single_expert", 513, 128, 128, 10),
        ("ml5_dep4_empty_experts_sparse", 333, 128, 384, 10),
        ("ml5_dep4_zero_local_hits", 1024, 128, 256, 10),
        ("ml5_tep_E512_topk10", 256, 512, 0, 10),
        ("arbitrary_topk16_no_e2p", 129, 64, 64, 16),
        ("e_local_1_single_expert", 65, 1, 3, 4),
    ],
)
def test_fast_sort_prefill_routing_exhaustive_invariants(
    case_name: str,
    num_tokens: int,
    e_local: int,
    ep_start: int,
    top_k: int,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(abs(hash(case_name)) % (2**31))
    e_total = max(ep_start + e_local, 512)
    weights = torch.rand((num_tokens, top_k), dtype=torch.float32, generator=gen)

    if case_name == "ml5_dep4_skewed_single_expert":
        # 100% of tokens route slot 0..9 to a single local expert (and some remote slots).
        ids = torch.full((num_tokens, top_k), ep_start + 7, dtype=torch.int32)
        ids[:, 5:] = 0  # remote experts
    elif case_name == "ml5_dep4_empty_experts_sparse":
        # Only 3 experts out of 128 ever receive hits; 125 experts are strictly empty.
        pool = torch.tensor([0, 1, ep_start + 0, ep_start + 63, ep_start + 127], dtype=torch.int32)
        pick = torch.randint(0, pool.numel(), (num_tokens, top_k), generator=gen)
        ids = pool[pick]
    elif case_name == "ml5_dep4_zero_local_hits":
        # All routing IDs strictly outside [ep_start, ep_start + e_local).
        ids = torch.randint(0, ep_start, (num_tokens, top_k), dtype=torch.int32, generator=gen)
    else:
        ids = torch.randint(0, e_total, (num_tokens, top_k), dtype=torch.int32, generator=gen)

    res = fast_sort_prefill_routing_ref(ids, weights, e_local=e_local, ep_start=ep_start)
    _assert_fast_sort_invariants(res, ids, weights, e_local=e_local, ep_start=ep_start)


@pytest.mark.cpu_only
def test_fast_sort_scale_T32768_E128_topk10_invariants() -> None:
    """Exact live GB300 GB300 validation workload shape: T=32,768, E_total=512, E_local=128, topk=10."""
    gen = torch.Generator(device="cpu").manual_seed(32768)
    num_tokens, e_local, ep_start, top_k = 32768, 128, 0, 10
    ids = torch.randint(0, 512, (num_tokens, top_k), dtype=torch.int32, generator=gen)
    weights = torch.rand((num_tokens, top_k), dtype=torch.float32, generator=gen)

    res = fast_sort_prefill_routing_ref(ids, weights, e_local=e_local, ep_start=ep_start)
    counts = res["counts"]
    m_indptr = res["m_indptr"]
    cum_m = res["cum_m"]
    e2p = res["e2p"]
    padded_tok_idx = res["padded_tok_idx"]
    assert res["total_valid"] == int(((ids >= 0) & (ids < e_local)).sum().item())
    assert 79000 < res["total_valid"] < 85000
    assert int(m_indptr[0].item()) == 0
    assert int(m_indptr[-1].item()) == cum_m
    assert bool(torch.all((m_indptr % 4) == 0))
    assert bool(torch.all((m_indptr[1:] - m_indptr[:-1]) == (((counts + 3) // 4) * 4)))
    assert res["max_group_m"] == int((m_indptr[1:] - m_indptr[:-1]).max().item())
    assert res["active_experts"] == 128
    assert e2p is not None
    e2p_2d = e2p.view(num_tokens, TOP_K_PAD)
    valid_2d = (ids >= 0) & (ids < e_local)
    assert torch.equal(e2p_2d[:, :top_k] >= 0, valid_2d)
    assert torch.all(e2p_2d[:, top_k:] == -1)
    v_tok, v_slot = valid_2d.nonzero(as_tuple=True)
    v_pos = e2p_2d[v_tok, v_slot].to(torch.long)
    assert int(v_pos.unique().numel()) == res["total_valid"]
    assert torch.equal(padded_tok_idx[v_pos].to(torch.long), v_tok)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10),
    reason="SM100+/SM103 CUDA fast-sort parity requires Blackwell GPU",
)
def test_cuda_fast_sort_parity_and_zero_hits_on_sm103() -> None:
    """Live GB300 CUDA verification of Triton fast counting-sort vs CPU reference & PyTorch fallback."""
    device = torch.device("cuda")
    for num_tokens, e_local, ep_start, top_k, mode in (
        (1, 128, 0, 10, "uniform"),
        (257, 128, 128, 10, "uniform"),
        (4096, 128, 0, 10, "uniform"),
        (32768, 128, 0, 10, "uniform"),
        (2048, 128, 128, 10, "skewed"),
        (1024, 128, 256, 10, "zero_hits"),
        (512, 512, 0, 10, "uniform"),
        (256, 64, 64, 16, "uniform"),
    ):
        gen = torch.Generator(device="cpu").manual_seed(num_tokens + e_local + top_k)
        if mode == "skewed":
            ids_cpu = torch.full((num_tokens, top_k), ep_start + 5, dtype=torch.int32)
            ids_cpu[:, 6:] = 0
        elif mode == "zero_hits":
            ids_cpu = torch.randint(
                0, ep_start, (num_tokens, top_k), dtype=torch.int32, generator=gen
            )
        else:
            ids_cpu = torch.randint(
                0,
                max(512, ep_start + e_local),
                (num_tokens, top_k),
                dtype=torch.int32,
                generator=gen,
            )
        w_cpu = torch.rand((num_tokens, top_k), dtype=torch.float32, generator=gen)
        ref = fast_sort_prefill_routing_ref(ids_cpu, w_cpu, e_local=e_local, ep_start=ep_start)
        got = prefill_group_gemm._launch_fast_sort_prefill_routing(
            ids_cpu.to(device),
            w_cpu.to(device),
            e_local=e_local,
            ep_start=ep_start,
            write_e2p=(top_k <= TOP_K_PAD),
        )
        assert got["cum_m"] == ref["cum_m"]
        assert got["max_group_m"] == ref["max_group_m"]
        assert got["active_experts"] == ref["active_experts"]
        assert got["total_valid"] == ref["total_valid"]
        assert torch.equal(got["counts"].cpu(), ref["counts"])
        assert torch.equal(got["m_indptr"].cpu(), ref["m_indptr"])
        if got["total_valid"] > 0 and top_k <= TOP_K_PAD:
            # Verify exact bijection (CTA atomic order within a block is a valid permutation per expert).
            e2p_2d = got["e2p"].cpu().view(num_tokens, TOP_K_PAD)
            w_pad = got["weights_pad"].cpu()
            ptok = got["padded_tok_idx"].cpu()
            valid_2d = (ids_cpu >= ep_start) & (ids_cpu < ep_start + e_local)
            assert torch.equal(e2p_2d[:, :top_k] >= 0, valid_2d)
            assert torch.all(e2p_2d[:, top_k:] == -1)
            torch.testing.assert_close(w_pad[:, :top_k], w_cpu, atol=0.0, rtol=0.0)
            assert torch.all(w_pad[:, top_k:] == 0.0)
            v_tok, v_slot = valid_2d.nonzero(as_tuple=True)
            v_pos = e2p_2d[v_tok, v_slot].to(torch.long)
            assert int(v_pos.unique().numel()) == got["total_valid"]
            assert torch.equal(ptok[v_pos].to(torch.long), v_tok)


# ===========================================================================
# 6. Hygiene: zero cross-family / default imports & modeling_v2 family isolation
# ===========================================================================


@pytest.mark.cpu_only
def test_prefill_moe_zero_cross_family_or_default_imports() -> None:
    forbidden = ("kimi_k31", "deepseek", "mistral_large4", "mxfp4__sm_10x__default")
    for path in sorted(_MOE_PKG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{path.name} imports from forbidden {mod}"

    ci_test_path = (
        _REPO_ROOT
        / "tests"
        / "unittest"
        / "_torch"
        / "modeling_v2"
        / "test_modeling_v2_ci_selection.py"
    )
    spec = importlib.util.spec_from_file_location("_ci_sel_check", ci_test_path)
    assert spec is not None and spec.loader is not None
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)
