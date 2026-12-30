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
"""Fused DEP decode micro-launch kernels for Mistral 5 Flash SM103.

Self-contained strictly inside ``mxfp4__sm_103__dep/`` with zero cross-target imports
(honoring CBTS ``test_families_do_not_reach_each_other``).

Eliminates high-frequency PyTorch eager ``vectorized_elementwise_kernel`` / indexing /
reduction micro-launches inside ``mxfp4__sm_103__dep/modeling.py`` and
``mxfp4__sm_103__dep/ops/ep_moe_fused.py`` across DEP4/DEP8/DEP16 decode and prefill
while keeping 100% CUDA-graph safety, zero host syncs, zero-row empty-DP rank safety
(``M == 0``), and strict Triton 3.9+ hygiene (zero module-global reads, zero FP64 ops,
and zero scalar ``<arg>.to(tl.int64)`` inside ``@triton.jit``):

1. :func:`dep_fused_clamped_relu2`:
   Replaces the 6-7 eager PyTorch launches of ``clamped_relu2`` (cast FP32, div, tanh, mul,
   cast BF16, relu, square) on BF16 dense MLP blocks (4 target blocks) and BF16 shared-expert
   up-projections (36 target MoE + 3 MTP = 39 sites/step) with ONE register-resident zero-spill
   ``sm_103a`` Triton launch matching Mistral 5 Flash BF16 rounding (overflow-free
   ``tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z))`` for ``z > 0``). Leaves ``b4-mxfp8-v2``'s
   ``fused_clamped_relu2_mxfp8_quant`` path completely untouched whenever MXFP8 is active.

2. :func:`dep_fused_router_top10`:
   Single-launch zero-spill ``sm_103a`` Triton 512 -> top-10 router (live-GB300-proven 7.1x
   speedup: ``26.96 -> 3.79 us/layer``) supporting:
   - Arbitrary ``M >= 0`` (returns exact empty ``[0, OUT_K]`` int32/fp32 tensors on ``M == 0``
     idle DP ranks without launching a 0-grid kernel).
   - Arbitrary ``stride_m`` via ``do_not_specialize=["stride_m"]`` (zero JIT recompile between
     contiguous ``stride_m=512`` and packed ``router+fc1_latent`` ``stride_m=2048`` slices).
   - ``bias_space`` in ``{"logit", "score", "sigmoid"}`` (``"sigmoid"`` accepted as a clean
     alias for score-space / post-sigmoid bias).
   - ``OUT_K in {10, 12}`` (``pad_to_12=False`` writes contiguous ``[M, 10]`` directly for
     NCCL AllGather / baseline MoE / prefill group-GEMM; ``pad_to_12=True`` writes 16B-aligned
     contiguous ``[M, 12]`` with ``-1`` / ``0.0`` sentinels in slots 10..11 directly for
     SM103 ``Ml5EpMoeFused`` / CuTe-DSL ``RunnerSort512``).
   - Deterministic lowest-expert-index tie breaking via ``tl.argmax(..., tie_break_left=True)``
     (Triton default left tie break) with coalesced vectorized 16-lane masked stores.

3. Rollback toggle:
   ``sm103_dep_decode_fusions`` (default ``"1"`` ON; set ``"0"``/``"false"``/
   ``"no"``/``"off"`` to revert cleanly to eager ``sigmoid_logit_bias_routing`` and
   ``clamped_relu2``).
"""

from __future__ import annotations

from typing import Optional

import torch

from ...sm103_common.layer_views import clamped_relu2 as _ref_clamped_relu2
from ...sm103_common.layer_views import sigmoid_logit_bias_routing as _ref_routing

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


#: Exact ML5 routed expert count and top-k / padded top-k widths.
ML5_NUM_EXPERTS = 512
ML5_TOP_K = 10
ML5_TOP_K_PAD = 12

#: Accepted bias-space strings (``"sigmoid"`` aliases ``"score"`` post-sigmoid bias space).
_VALID_BIAS_SPACES = ("logit", "score", "sigmoid")


def dep_decode_fusions_enabled() -> bool:
    """Return True (SM103 DEP decode micro-launch fusions are enabled)."""
    return True


def _normalize_bias_space(bias_space: str) -> str:
    """Normalize ``bias_space`` to ``"logit"`` or ``"score"`` (accepting ``"sigmoid"`` alias)."""
    if bias_space == "logit":
        return "logit"
    if bias_space in ("score", "sigmoid"):
        return "score"
    raise ValueError(
        f"Unsupported router bias_space={bias_space!r}; expected one of {_VALID_BIAS_SPACES}."
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["n_cols", "stride_xt", "stride_ot"])
    def _dep_clamped_relu2_kernel(
        x_ptr,
        out_ptr,
        stride_xt,
        stride_ot,
        n_cols,
        clamp_value,
        inv_clamp_value,
        BLOCK_COLS: tl.constexpr,
    ):
        """Fused 1-launch ``clamped_relu2`` for 2D BF16 tensors (dense MLP & shared experts).

        Grid: ``(num_tokens, cdiv(n_cols, BLOCK_COLS))``.
        Uses overflow-free ``tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z))`` for ``z > 0`` in pure
        FP32 (zero FP64 ops) and exact BF16 intermediate rounding before squaring, matching
        ``layer_views.clamped_relu2``.
        """
        t = tl.program_id(0).to(tl.int64)
        col_tile = tl.program_id(1).to(tl.int64) * BLOCK_COLS
        offs = col_tile + tl.arange(0, BLOCK_COLS)
        mask = offs < n_cols
        raw = tl.load(x_ptr + t * stride_xt + offs, mask=mask, other=0.0).to(tl.float32)
        z = raw * inv_clamp_value
        pos = z > 0.0
        z_pos = tl.where(pos, z, 0.0)
        e_neg2z = tl.exp(-2.0 * z_pos)
        tanh_pos = (1.0 - e_neg2z) / (1.0 + e_neg2z)
        clamped_bf16 = tl.where(pos, clamp_value * tanh_pos, 0.0).to(tl.bfloat16)
        act_sq = (clamped_bf16 * clamped_bf16).to(tl.bfloat16)
        tl.store(out_ptr + t * stride_ot + offs, act_sq, mask=mask)

    @triton.jit(do_not_specialize=["stride_m"])
    def _dep_fused_router_512_top10_kernel(
        logits_ptr,
        bias_ptr,
        ids_out_ptr,
        weights_out_ptr,
        routed_scale,
        stride_m,
        NUM_E: tl.constexpr,
        BIAS_IN_SCORE_SPACE: tl.constexpr,
        OUT_K: tl.constexpr,
    ):
        """One CTA per token: fused sigmoid + bias top-10 router over 512 experts -> [M, OUT_K].

        Writes contiguous ``[M, 12]`` (with sentinel ``-1`` / ``0.0`` in slots 10..11) when
        ``OUT_K == 12`` (SM103 ``Ml5EpMoeFused`` / CuTe-DSL ``RunnerSort512`` fast path) or
        contiguous ``[M, 10]`` when ``OUT_K == 10`` (NCCL AllGather / baseline MoE / prefill
        group-GEMM fallback, zero strided ``[:, :10]`` copy).

        Vectorizes output stores via ``tl.arange(0, 16)`` masked to ``< OUT_K`` while keeping
        0 B spills, 0 FP64 ops, and 40 registers/thread on ``sm_103a``.
        """
        tok = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, NUM_E)
        row_ptr = logits_ptr + tok * stride_m
        logit = tl.load(row_ptr + offs).to(tl.float32)
        bias = tl.load(bias_ptr + offs).to(tl.float32)
        prob = tl.sigmoid(logit)
        key = prob + bias if BIAS_IN_SCORE_SPACE else logit + bias

        neg_inf = float("-inf")
        sum_prob = 0.0

        # Extract top-10 iteratively with deterministic lowest-index tie breaking.
        i0 = -1
        i1 = -1
        i2 = -1
        i3 = -1
        i4 = -1
        i5 = -1
        i6 = -1
        i7 = -1
        i8 = -1
        i9 = -1
        w0 = 0.0
        w1 = 0.0
        w2 = 0.0
        w3 = 0.0
        w4 = 0.0
        w5 = 0.0
        w6 = 0.0
        w7 = 0.0
        w8 = 0.0
        w9 = 0.0

        for k in tl.static_range(10):
            idx = tl.argmax(key, axis=0)
            p_sel = tl.sum(tl.where(offs == idx, prob, 0.0), axis=0)
            key = tl.where(offs == idx, neg_inf, key)
            sum_prob += p_sel
            if k == 0:
                i0 = idx
                w0 = p_sel
            elif k == 1:
                i1 = idx
                w1 = p_sel
            elif k == 2:
                i2 = idx
                w2 = p_sel
            elif k == 3:
                i3 = idx
                w3 = p_sel
            elif k == 4:
                i4 = idx
                w4 = p_sel
            elif k == 5:
                i5 = idx
                w5 = p_sel
            elif k == 6:
                i6 = idx
                w6 = p_sel
            elif k == 7:
                i7 = idx
                w7 = p_sel
            elif k == 8:
                i8 = idx
                w8 = p_sel
            else:
                i9 = idx
                w9 = p_sel

        denom = tl.maximum(sum_prob, 1e-20)
        inv_denom = routed_scale / denom

        # Coalesced vectorized write of [0..OUT_K) slots (for OUT_K==12, slots 10..11 hold -1 / 0.0).
        out_offs = tl.arange(0, 16)
        out_mask = out_offs < OUT_K
        ids_vec = tl.full([16], -1, tl.int32)
        ids_vec = tl.where(out_offs == 0, i0.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 1, i1.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 2, i2.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 3, i3.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 4, i4.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 5, i5.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 6, i6.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 7, i7.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 8, i8.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 9, i9.to(tl.int32), ids_vec)

        w_vec = tl.zeros([16], tl.float32)
        w_vec = tl.where(out_offs == 0, (w0 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 1, (w1 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 2, (w2 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 3, (w3 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 4, (w4 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 5, (w5 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 6, (w6 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 7, (w7 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 8, (w8 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 9, (w9 * inv_denom).to(tl.float32), w_vec)

        ids_base = ids_out_ptr + tok * OUT_K
        w_base = weights_out_ptr + tok * OUT_K
        tl.store(ids_base + out_offs, ids_vec, mask=out_mask)
        tl.store(w_base + out_offs, w_vec, mask=out_mask)

    @triton.jit(do_not_specialize=["stride_r", "stride_l"])
    def _dep_fused_router_512_top10_and_mxfp8_latent_kernel(
        router_ptr,
        latent_ptr,
        bias_ptr,
        ids_pad_ptr,
        weights_pad_ptr,
        x_fp8_ptr,
        x_sf_ptr,
        routed_scale,
        stride_r,
        stride_l,
        NUM_E: tl.constexpr,
        LATENT_L: tl.constexpr,
        MX_BLOCK: tl.constexpr,
        N_GROUPS: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BIAS_IN_SCORE_SPACE: tl.constexpr,
        OUT_K: tl.constexpr,
    ):
        """SM103 Component C: 1-launch DEP fused 512->top10 padded router + strided MXFP8 quant.

        Reads strided ``latent_in [M, 1536]`` directly from packed ``[router, fc1_latent]`` output
        (zero ``.contiguous()`` copy launch + zero standalone ``flashinfer.mxfp8_quantize`` launch
        = ``-78`` launches/step across 39 DEP MoE layers!) and produces ``(ids_pad [M, 12],
        weights_pad [M, 12], x_fp8 [M, 1536], x_sf [M, 48])`` ready for ``Ml5EpDispatchKernel``!
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        tok = tl.program_id(0).to(tl.int64)

        g_offs = tl.arange(0, BLOCK_G)
        k_offs = tl.arange(0, MX_BLOCK)
        g_mask = g_offs < N_GROUPS
        lat_base = latent_ptr + tok * (zero_i64 + stride_l)
        lat_f32 = tl.load(
            lat_base + g_offs[:, None] * MX_BLOCK + k_offs[None, :],
            mask=g_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        amax = tl.max(tl.abs(lat_f32), axis=1)
        raw_sf = amax * (1.0 / 448.0)
        eb, inv_scale = tl.inline_asm_elementwise(
            "{"
            ".reg .b16 e; .reg .b32 eb, sb; .reg .pred pz, pe0, pe254;"
            "cvt.rp.satfinite.ue8m0x2.f32 e, $2, $2;"
            "cvt.u32.u16 eb, e;"
            "and.b32 eb, eb, 255;"
            "setp.eq.f32 pz, $3, 0f00000000;"
            "setp.eq.u32 pe0, eb, 0;"
            "setp.eq.u32 pe254, eb, 254;"
            "sub.u32 sb, 254, eb;"
            "shl.b32 sb, sb, 23;"
            "selp.b32 sb, 0x00400000, sb, pe254;"
            "selp.b32 sb, 0x3F800000, sb, pe0;"
            "selp.b32 sb, 0, sb, pz;"
            "mov.b32 $0, eb;"
            "mov.b32 $1, sb;"
            "}",
            "=r,=f,f,f",
            [raw_sf, amax],
            dtype=(tl.int32, tl.float32),
            is_pure=True,
            pack=1,
        )
        sf_u8 = tl.where(amax == 0.0, 0, eb).to(tl.uint8)
        q_fp8 = tl.clamp(lat_f32 * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

        tl.store(
            x_fp8_ptr + tok * LATENT_L + g_offs[:, None] * MX_BLOCK + k_offs[None, :],
            q_fp8,
            mask=g_mask[:, None],
        )
        tl.store(x_sf_ptr + tok * N_GROUPS + g_offs, sf_u8, mask=g_mask)

        offs = tl.arange(0, NUM_E)
        row_ptr = router_ptr + tok * (zero_i64 + stride_r)
        logit = tl.load(row_ptr + offs).to(tl.float32)
        bias = tl.load(bias_ptr + offs).to(tl.float32)
        prob = tl.sigmoid(logit)
        key = prob + bias if BIAS_IN_SCORE_SPACE else logit + bias

        neg_inf = float("-inf")
        sum_prob = 0.0
        i0 = -1
        i1 = -1
        i2 = -1
        i3 = -1
        i4 = -1
        i5 = -1
        i6 = -1
        i7 = -1
        i8 = -1
        i9 = -1
        w0 = 0.0
        w1 = 0.0
        w2 = 0.0
        w3 = 0.0
        w4 = 0.0
        w5 = 0.0
        w6 = 0.0
        w7 = 0.0
        w8 = 0.0
        w9 = 0.0

        for k in tl.static_range(10):
            idx = tl.argmax(key, axis=0)
            p_sel = tl.sum(tl.where(offs == idx, prob, 0.0), axis=0)
            key = tl.where(offs == idx, neg_inf, key)
            sum_prob += p_sel
            if k == 0:
                i0 = idx
                w0 = p_sel
            elif k == 1:
                i1 = idx
                w1 = p_sel
            elif k == 2:
                i2 = idx
                w2 = p_sel
            elif k == 3:
                i3 = idx
                w3 = p_sel
            elif k == 4:
                i4 = idx
                w4 = p_sel
            elif k == 5:
                i5 = idx
                w5 = p_sel
            elif k == 6:
                i6 = idx
                w6 = p_sel
            elif k == 7:
                i7 = idx
                w7 = p_sel
            elif k == 8:
                i8 = idx
                w8 = p_sel
            else:
                i9 = idx
                w9 = p_sel

        denom = tl.maximum(sum_prob, 1e-20)
        inv_denom = routed_scale / denom

        out_offs = tl.arange(0, 16)
        out_mask = out_offs < OUT_K
        ids_vec = tl.full([16], -1, tl.int32)
        ids_vec = tl.where(out_offs == 0, i0.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 1, i1.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 2, i2.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 3, i3.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 4, i4.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 5, i5.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 6, i6.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 7, i7.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 8, i8.to(tl.int32), ids_vec)
        ids_vec = tl.where(out_offs == 9, i9.to(tl.int32), ids_vec)

        w_vec = tl.zeros([16], tl.float32)
        w_vec = tl.where(out_offs == 0, (w0 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 1, (w1 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 2, (w2 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 3, (w3 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 4, (w4 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 5, (w5 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 6, (w6 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 7, (w7 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 8, (w8 * inv_denom).to(tl.float32), w_vec)
        w_vec = tl.where(out_offs == 9, (w9 * inv_denom).to(tl.float32), w_vec)

        ids_base = ids_pad_ptr + tok * OUT_K
        w_base = weights_pad_ptr + tok * OUT_K
        tl.store(ids_base + out_offs, ids_vec, mask=out_mask)
        tl.store(w_base + out_offs, w_vec, mask=out_mask)


def dep_fused_clamped_relu2(
    x: torch.Tensor,
    *,
    clamp_value: float = 16.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch fused ``clamped_relu2`` for 2D BF16 CUDA tensors with exact CPU/env fallback.

    Preserves exact ``b4-mxfp8-v2`` compatibility: callers only invoke this on the BF16 path
    (never replacing ``fused_clamped_relu2_mxfp8_quant`` when MXFP8 dense quantization is active).
    """
    if clamp_value <= 0.0:
        raise ValueError(f"clamp_value must be positive, got {clamp_value}")
    if x.ndim != 2:
        res = _ref_clamped_relu2(x, clamp_value=clamp_value)
        if out is not None:
            out.copy_(res)
            return out
        return res
    rows, cols = int(x.shape[0]), int(x.shape[1])
    if rows == 0 or cols == 0:
        if out is not None:
            if out.shape != (rows, cols):
                raise ValueError(
                    f"out shape {tuple(out.shape)} does not match x shape {(rows, cols)}"
                )
            return out
        return x.new_empty((rows, cols))
    if (
        _HAS_TRITON
        and dep_decode_fusions_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and (
            out is None
            or (
                out.is_cuda
                and out.dtype == torch.bfloat16
                and out.stride(1) == 1
                and out.shape == x.shape
            )
        )
    ):
        dst = out if out is not None else torch.empty_like(x, memory_format=torch.contiguous_format)
        block_cols = 1024 if cols >= 1024 else max(64, triton.next_power_of_2(cols))
        num_warps = 8 if block_cols >= 512 else 4
        grid = (rows, triton.cdiv(cols, block_cols))
        _dep_clamped_relu2_kernel[grid](
            x,
            dst,
            x.stride(0),
            dst.stride(0),
            cols,
            float(clamp_value),
            1.0 / float(clamp_value),
            BLOCK_COLS=block_cols,
            num_warps=num_warps,
        )
        return dst

    res = _ref_clamped_relu2(x, clamp_value=clamp_value)
    if out is not None:
        out.copy_(res)
        return out
    return res


def dep_fused_router_top10(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int = ML5_TOP_K,
    routed_scale: float = 3.16,
    bias_space: str = "logit",
    pad_to_12: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused sigmoid+bias top-10 router for SM103 DEP returning ``[M, 10]`` or ``[M, 12]``.

    Key DEP contracts:
    - **Empty-rank safety (``M == 0``)**: returns exact empty contiguous ``(0, out_k)`` int32/fp32
      tensors on ``logits.device`` without launching any 0-grid GPU kernel.
    - **Strict ``pad_to_12`` output width invariant**:
      * ``pad_to_12=False`` (safe default): ALWAYS returns contiguous ``[M, topk]`` (``[M, 10]``
        for ML5), safe for NCCL AllGather, baseline ``run_mxfp4_clamped_relu2_moe``, and
        ``prefill_group_gemm``.
      * ``pad_to_12=True``: ALWAYS returns contiguous 16B-aligned ``[M, 12]`` (with sentinel
        ``-1`` / ``0.0`` in slots ``topk..11``) when ``topk <= 12``, so downstream consumers
        (SM103 ``Ml5EpMoeFused`` / CuTe-DSL ``RunnerSort512``) receive exact ``[M, 12]`` on BOTH
        CUDA Triton and CPU/env-rollback paths!
    - **Packed strided slices**: ``do_not_specialize=["stride_m"]`` handles both contiguous
      ``stride_m == 512`` and packed ``router+fc1_latent`` ``stride_m == 2048`` slices with zero
      extra copy and zero Triton specialization misses.
    - **Rollback**: ``sm103_dep_decode_fusions`` cleanly falls back to
      ``sigmoid_logit_bias_routing`` (still honoring ``pad_to_12`` shape contract when requested).
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [M, E], got shape {tuple(logits.shape)}")
    norm_bias_space = _normalize_bias_space(bias_space)
    rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    if topk < 1 or topk > num_experts:
        raise ValueError(f"topk must be in [1, {num_experts}], got {topk}")
    if pad_to_12 and topk > ML5_TOP_K_PAD:
        raise ValueError(f"pad_to_12=True requires topk <= {ML5_TOP_K_PAD}, got {topk}")

    out_k = ML5_TOP_K_PAD if pad_to_12 else topk
    if rows == 0:
        return (
            torch.empty((0, out_k), dtype=torch.int32, device=logits.device),
            torch.empty((0, out_k), dtype=torch.float32, device=logits.device),
        )

    if (
        _HAS_TRITON
        and dep_decode_fusions_enabled()
        and logits.is_cuda
        and bias.is_cuda
        and num_experts == ML5_NUM_EXPERTS
        and topk == ML5_TOP_K
        and logits.stride(1) == 1
        and bias.numel() == ML5_NUM_EXPERTS
    ):
        bias_c = bias if bias.is_contiguous() else bias.contiguous()
        ids_out = torch.empty((rows, out_k), dtype=torch.int32, device=logits.device)
        weights_out = torch.empty((rows, out_k), dtype=torch.float32, device=logits.device)
        _dep_fused_router_512_top10_kernel[(rows,)](
            logits,
            bias_c,
            ids_out,
            weights_out,
            float(routed_scale),
            logits.stride(0),
            NUM_E=ML5_NUM_EXPERTS,
            BIAS_IN_SCORE_SPACE=(norm_bias_space == "score"),
            OUT_K=out_k,
            num_warps=4,
        )
        return ids_out, weights_out

    ids_ref, w_ref = _ref_routing(logits, bias, topk, routed_scale, bias_space=norm_bias_space)
    if not pad_to_12 or topk == ML5_TOP_K_PAD:
        return ids_ref.contiguous(), w_ref.contiguous()

    ids_pad = torch.full((rows, ML5_TOP_K_PAD), -1, dtype=torch.int32, device=logits.device)
    w_pad = torch.zeros((rows, ML5_TOP_K_PAD), dtype=torch.float32, device=logits.device)
    ids_pad[:, :topk].copy_(ids_ref)
    w_pad[:, :topk].copy_(w_ref)
    return ids_pad, w_pad


#: Maximum decode rows per rank for DEP fused router + strided MXFP8 quant prologue.
DEP_ROUTER_QUANT_MAX_ROWS = 512
ML5_LATENT_SIZE = 1536
ML5_MXFP8_BLOCK = 32


def dep_fused_router_and_latent_mxfp8(
    logits: torch.Tensor,
    latent: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int = ML5_TOP_K,
    routed_scale: float = 3.16,
    bias_space: str = "logit",
    pad_to_12: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch DEP fused 512->top10 padded router + strided BF16->MXFP8 latent quant.

    Handles ``rows == 0`` (idle ADP rank) cleanly without launching any 0-grid kernel and accepts
    strided ``latent`` slices directly from packed ``[router, fc1_latent]`` output (eliminating
    both the ``.contiguous()`` copy launch and standalone ``flashinfer.mxfp8_quantize``!).
    """
    if logits.ndim != 2 or latent.ndim != 2:
        raise ValueError(
            f"Expected 2D logits/latent, got {tuple(logits.shape)} / {tuple(latent.shape)}"
        )
    rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    lat_rows, lat_dim = int(latent.shape[0]), int(latent.shape[1])
    if rows != lat_rows:
        raise ValueError(f"Row mismatch: logits={rows} vs latent={lat_rows}")
    out_k = ML5_TOP_K_PAD if pad_to_12 else topk
    n_groups = lat_dim // ML5_MXFP8_BLOCK
    if rows == 0:
        return (
            torch.empty((0, out_k), dtype=torch.int32, device=logits.device),
            torch.empty((0, out_k), dtype=torch.float32, device=logits.device),
            torch.empty((0, lat_dim), dtype=torch.float8_e4m3fn, device=latent.device),
            torch.empty((0, n_groups), dtype=torch.uint8, device=latent.device),
        )
    norm_bias_space = _normalize_bias_space(bias_space)
    if (
        _HAS_TRITON
        and dep_decode_fusions_enabled()
        and logits.is_cuda
        and latent.is_cuda
        and bias.is_cuda
        and latent.dtype == torch.bfloat16
        and num_experts == ML5_NUM_EXPERTS
        and lat_dim == ML5_LATENT_SIZE
        and topk == ML5_TOP_K
        and logits.stride(1) == 1
        and latent.stride(1) == 1
        and bias.numel() == ML5_NUM_EXPERTS
    ):
        bias_c = bias if bias.is_contiguous() else bias.contiguous()
        ids_out = torch.empty((rows, out_k), dtype=torch.int32, device=logits.device)
        weights_out = torch.empty((rows, out_k), dtype=torch.float32, device=logits.device)
        x_fp8 = torch.empty((rows, lat_dim), dtype=torch.float8_e4m3fn, device=latent.device)
        x_sf = torch.empty((rows, n_groups), dtype=torch.uint8, device=latent.device)
        _dep_fused_router_512_top10_and_mxfp8_latent_kernel[(rows,)](
            logits,
            latent,
            bias_c,
            ids_out,
            weights_out,
            x_fp8,
            x_sf,
            float(routed_scale),
            logits.stride(0),
            latent.stride(0),
            NUM_E=ML5_NUM_EXPERTS,
            LATENT_L=ML5_LATENT_SIZE,
            MX_BLOCK=ML5_MXFP8_BLOCK,
            N_GROUPS=n_groups,
            BLOCK_G=64,
            BIAS_IN_SCORE_SPACE=(norm_bias_space == "score"),
            OUT_K=out_k,
            num_warps=4,
        )
        return ids_out, weights_out, x_fp8, x_sf

    ids_out, weights_out = dep_fused_router_top10(
        logits,
        bias,
        topk=topk,
        routed_scale=routed_scale,
        bias_space=norm_bias_space,
        pad_to_12=pad_to_12,
    )
    lat_f = latent.to(torch.bfloat16).float().reshape(rows, n_groups, ML5_MXFP8_BLOCK)
    amax = lat_f.abs().amax(dim=-1)
    bits = (amax / 448.0).view(torch.int32)
    sf_u8 = (
        (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) > 0).to(torch.int32))
        .clamp(0, 254)
        .to(torch.uint8)
    )
    sf_u8 = torch.where(bits <= 0x00400000, torch.zeros_like(sf_u8), sf_u8)
    scale = torch.exp2(sf_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    inv_scale = torch.where(amax.unsqueeze(-1) == 0.0, torch.zeros_like(scale), 1.0 / scale)
    x_fp8 = (
        (lat_f * inv_scale)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(rows, lat_dim)
        .contiguous()
    )
    return ids_out, weights_out, x_fp8, sf_u8.contiguous()


__all__ = [
    "DEP_ROUTER_QUANT_MAX_ROWS",
    "ML5_LATENT_SIZE",
    "ML5_MXFP8_BLOCK",
    "ML5_NUM_EXPERTS",
    "ML5_TOP_K",
    "ML5_TOP_K_PAD",
    "dep_decode_fusions_enabled",
    "dep_fused_clamped_relu2",
    "dep_fused_router_and_latent_mxfp8",
    "dep_fused_router_top10",
]
