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
"""Fused 8-head FP8 DSA lightning indexer prologue kernels for Mistral 5 Flash SM103 (SM103).

Replaces ~51 eager PyTorch launches per full-indexer layer (~765 launches/step across 12 target
attention layers + 3 MTP draft steps) with 4 CUDA-graph-safe launches/layer:

1. ``fast_layernorm_bf16`` (1 Triton launch, ``H=5632`` -> ``BLOCK_H=8192, num_warps=16``):
   single-pass FP32 LayerNorm with weight + bias and exact BF16 output rounding.
2. Two cuBLAS BF16 GEMMs using load-time packed ``pack_indexer_wk_w(wk, weights_proj)``
   (``[136, 5632]``, reading ``hidden_states`` once instead of twice) and ``wq_b`` (``[1024, 5632]``).
3. ``ml5_indexer_fp8_prologue`` (1 Triton launch): fuses in one grid
   - **K-row CTAs**: FP32 LayerNorm(``D=128, eps=1e-6``) -> BF16 round -> UE8M0 FP8 E4M3
     quantization (``amax_floor=1e-10``) -> direct coalesced 132 B/tok paged ``k_cache_fp8``
     scatter via pre-hoisted ``(req_id, logical_page, offset_in_page)`` + ``block_table``
     (with full ``int64`` page-stride arithmetic for V2 coalesced pools exceeding 2 GiB).
   - **Q-row CTAs**: UE8M0 FP8 E4M3 quantization of ``q_raw [T, 8, 128]`` + FP32 weight folding
     ``w_scaled = (float(w_raw) * q_scale) * (D**-0.5 * H**-0.5)`` directly into native
     ``[T, 8, 128]`` FP8 + ``[T, 8]`` FP32 (or zero-padded ``[T, 32, 128]`` / ``[T, 32]`` when
     ``pad_to_32=True`` for fallback callers).

Triton 3.9+ compliance:
  Every ``@triton.jit`` function in this module references ZERO non-constexpr module globals; all
  constants (``HEAD_DIM``, ``NUM_HEADS``, ``AMAX_FLOOR``, ``FP8_MAX``, ``OUT_HEADS``, etc.) are
  passed explicitly as ``tl.constexpr`` arguments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


#: Mistral 5 Flash DSA lightning indexer head count and head dimension.
INDEXER_NUM_HEADS = 8
INDEXER_HEAD_DIM = 128
#: Bytes per token in the fused 132-B paged index-key cache (128 FP8 bytes + 4-byte FP32 scale).
INDEXER_CACHE_BYTES_PER_TOKEN = INDEXER_HEAD_DIM + 4
#: Default UE8M0 quantization amax floor matching vLLM / fp8_dsa_indexer.py.
DEFAULT_AMAX_FLOOR = 1e-10
#: Finite FP8 E4M3 dynamic range bound.
_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN = -448.0


@dataclass(frozen=True)
class IndexerSlotCoords:
    """Step-hoisted per-token logical coordinates for writing paged indexer K caches.

    Computed ONCE per step (shared across all 12 full-indexer target layers, since every attention
    layer sees the exact same ``seq_lens`` and ``kv_lens``; only each layer's ``block_table`` and
    backing pool view differ).

    Attributes:
        req_id: ``[T]`` ``int32`` request index for each token in the step.
        logical_page: ``[T]`` ``int32`` logical KV page ``position // tokens_per_block``.
        offset_in_page: ``[T]`` ``int32`` intra-page token offset ``position % tokens_per_block``.
        tokens_per_block: Page size used to compute ``logical_page`` and ``offset_in_page``.
    """

    req_id: torch.Tensor
    logical_page: torch.Tensor
    offset_in_page: torch.Tensor
    tokens_per_block: int


def pack_indexer_wk_w(
    wk: torch.Tensor,
    weights_proj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``wk [D, H]`` and ``weights_proj [n_heads, H]`` into one contiguous ``[D + n_heads, H]`` weight.

    Packing at weight-load time lets the indexer prologue read ``raw_hidden [T, H]`` once for both
    ``k_raw`` and ``w_raw`` via a single BF16 GEMM (``kw_raw = hidden @ wk_w_t``).

    Returns:
        ``(wk_w, wk_w_t)`` where ``wk_w`` is contiguous ``[D + n_heads, H]`` and ``wk_w_t`` is
        its zero-copy transposed view ``[H, D + n_heads]`` ready for ``cublas_mm``.
    """
    if wk.ndim != 2 or weights_proj.ndim != 2:
        raise ValueError(
            f"Expected 2D wk and weights_proj, got {tuple(wk.shape)} and {tuple(weights_proj.shape)}"
        )
    if wk.shape[1] != weights_proj.shape[1]:
        raise ValueError(
            f"Hidden size mismatch between wk ({wk.shape[1]}) and weights_proj ({weights_proj.shape[1]})"
        )
    if wk.dtype != weights_proj.dtype:
        weights_proj = weights_proj.to(dtype=wk.dtype)
    if wk.device != weights_proj.device:
        weights_proj = weights_proj.to(device=wk.device)
    wk_w = torch.cat((wk, weights_proj), dim=0).contiguous()
    return wk_w, wk_w.t()


def _select_ln_block_h(hidden_size: int) -> tuple[int, int]:
    """Select ``(BLOCK_H, num_warps)`` for 1-CTA-per-token single-pass LayerNorm."""
    assert triton is not None
    block_h = max(64, triton.next_power_of_2(hidden_size))
    if block_h <= 256:
        num_warps = 4
    elif block_h <= 2048:
        num_warps = 8
    else:
        num_warps = 16
    return block_h, num_warps


def _quantize_fp8_ue8m0_cpu_or_ref(
    x: torch.Tensor,
    *,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact UE8M0 FP8 E4M3 quantization matching ``fp8_dsa_indexer.quantize_fp8_ue8m0``."""
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(f"Expected finite non-negative amax_floor, got {amax_floor!r}")
    x_f32 = x.float()
    if x_f32.numel() == 0:
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device),
        )
    amax = x_f32.abs().amax(dim=-1).clamp(min=amax_floor)
    raw_scale = amax / _FP8_E4M3_MAX
    bits = raw_scale.contiguous().view(torch.int32)
    scale_bits = (bits + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.view(torch.float32)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    x_fp8 = (
        (x_f32 * quant_scale.unsqueeze(-1))
        .clamp(_FP8_E4M3_MIN, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return x_fp8, scale


def _validate_fused_k_cache(
    k_cache_fp8: torch.Tensor,
    *,
    head_dim: int,
    tokens_per_block: int,
) -> tuple[int, int, int]:
    """Validate fused 132 B/tok paged K cache and return ``(num_pages, page_stride_bytes, page_size)``."""
    if k_cache_fp8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 fused k_cache_fp8, got {k_cache_fp8.dtype}")
    if k_cache_fp8.ndim == 4:
        if k_cache_fp8.shape[2] != 1 or k_cache_fp8.shape[3] != head_dim + 4:
            raise ValueError(
                f"Expected 4D fused k_cache_fp8 [P, page, 1, {head_dim + 4}], "
                f"got {tuple(k_cache_fp8.shape)}"
            )
    elif k_cache_fp8.ndim == 3:
        if k_cache_fp8.shape[2] != head_dim + 4:
            raise ValueError(
                f"Expected 3D fused k_cache_fp8 [P, page, {head_dim + 4}], "
                f"got {tuple(k_cache_fp8.shape)}"
            )
    else:
        raise ValueError(
            f"Expected 3D or 4D fused k_cache_fp8, got shape {tuple(k_cache_fp8.shape)}"
        )
    page_size = int(k_cache_fp8.shape[1])
    if page_size != int(tokens_per_block):
        raise ValueError(
            f"tokens_per_block ({tokens_per_block}) != k_cache_fp8.shape[1] ({page_size})"
        )
    if k_cache_fp8.stride(-1) != 1:
        raise ValueError(
            f"k_cache_fp8 last dim must be contiguous, got strides {k_cache_fp8.stride()}"
        )
    if k_cache_fp8.stride(1) != head_dim + 4:
        raise ValueError(
            f"k_cache_fp8 page interior must be byte-contiguous (stride(1)=={head_dim + 4}), "
            f"got strides {k_cache_fp8.stride()}"
        )
    return int(k_cache_fp8.shape[0]), int(k_cache_fp8.stride(0)), page_size


if _HAS_TRITON:

    @triton.jit
    def _fast_layernorm_bf16_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        stride_xt,
        stride_ot,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """1-CTA-per-token single-pass FP32 LayerNorm (``H=5632 -> BLOCK_H=8192``)."""
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        x_f32 = tl.load(x_ptr + t * stride_xt + offs, mask=mask, other=0.0).to(tl.float32)
        inv_h = 1.0 / H
        mean = tl.sum(x_f32, axis=0) * inv_h
        centered = tl.where(mask, x_f32 - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) * inv_h
        inv_std = tl.rsqrt(var + eps)
        normed = centered * inv_std

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            normed = normed * w
        if HAS_BIAS:
            b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            normed = normed + b

        tl.store(out_ptr + t * stride_ot + offs, normed.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _compute_slot_coords_uniform_kernel(
        kv_lens_ptr,
        req_id_ptr,
        logical_page_ptr,
        offset_in_page_ptr,
        num_tokens,
        NEXT_N: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Fast 1-launch coordinate builder for uniform decode/verify (``seq_len == NEXT_N``)."""
        pid = tl.program_id(0)
        t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < num_tokens
        req = t // NEXT_N
        local_idx = t - req * NEXT_N
        kl = tl.load(kv_lens_ptr + req, mask=mask, other=0).to(tl.int32)
        pos = (kl - NEXT_N) + local_idx
        pos_valid = pos >= 0
        safe_pos = tl.where(pos_valid, pos, 0)
        l_page_raw = safe_pos // PAGE_SIZE
        l_page = tl.where(pos_valid, l_page_raw, -1)
        off = tl.where(pos_valid, safe_pos - l_page_raw * PAGE_SIZE, -1)
        tl.store(req_id_ptr + t, req.to(tl.int32), mask=mask)
        tl.store(logical_page_ptr + t, l_page.to(tl.int32), mask=mask)
        tl.store(offset_in_page_ptr + t, off.to(tl.int32), mask=mask)

    @triton.jit
    def _compute_slot_coords_ragged_kernel(
        seq_starts_ptr,
        seq_lens_ptr,
        kv_lens_ptr,
        req_id_ptr,
        logical_page_ptr,
        offset_in_page_ptr,
        num_seqs,
        num_tokens,
        PAGE_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """1-launch coordinate builder for arbitrary prefill/mixed batches via binary search."""
        pid = tl.program_id(0)
        t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < num_tokens

        # Vectorized binary search for the last request index with seq_starts[r] <= t.
        # Loop bound 20 handles up to 2^20 = 1,048,576 requests without host sync.
        lo = tl.zeros((BLOCK_T,), dtype=tl.int32)
        hi = tl.full((BLOCK_T,), num_seqs, dtype=tl.int32)
        for _ in tl.static_range(20):
            mid = (lo + hi) >> 1
            in_bounds = mid < num_seqs
            st = tl.load(seq_starts_ptr + mid, mask=mask & in_bounds, other=2147483647).to(tl.int32)
            go_right = st <= t
            lo = tl.where(go_right & in_bounds, mid + 1, lo)
            hi = tl.where(go_right | (~in_bounds), hi, mid)

        req = tl.maximum(lo - 1, 0)
        req_mask = mask & (req < num_seqs)
        r_start = tl.load(seq_starts_ptr + req, mask=req_mask, other=0).to(tl.int32)
        sl = tl.load(seq_lens_ptr + req, mask=req_mask, other=0).to(tl.int32)
        kl = tl.load(kv_lens_ptr + req, mask=req_mask, other=0).to(tl.int32)
        pos = (kl - sl) + (t - r_start)
        pos_valid = pos >= 0
        safe_pos = tl.where(pos_valid, pos, 0)
        l_page_raw = safe_pos // PAGE_SIZE
        l_page = tl.where(pos_valid, l_page_raw, -1)
        off = tl.where(pos_valid, safe_pos - l_page_raw * PAGE_SIZE, -1)
        tl.store(req_id_ptr + t, req.to(tl.int32), mask=mask)
        tl.store(logical_page_ptr + t, l_page.to(tl.int32), mask=mask)
        tl.store(offset_in_page_ptr + t, off.to(tl.int32), mask=mask)

    @triton.jit
    def _ml5_indexer_fp8_prologue_kernel(
        k_raw_ptr,
        k_norm_w_ptr,
        k_norm_b_ptr,
        q_raw_ptr,
        w_raw_ptr,
        k_cache_fp8_ptr,
        k_cache_u8_ptr,
        block_table_ptr,
        req_id_ptr,
        logical_page_ptr,
        offset_in_page_ptr,
        q_fp8_out_ptr,
        w_scaled_out_ptr,
        stride_krt,
        stride_qrt,
        stride_qrh,
        stride_wrt,
        stride_bt_r,
        stride_bt_p,
        stride_kcache_page,
        stride_qot,
        stride_qoh,
        stride_wot,
        num_tokens,
        num_pages,
        max_blocks,
        eps,
        weight_scale,
        HAS_K_NORM_W: tl.constexpr,
        HAS_K_NORM_B: tl.constexpr,
        HAS_BLOCK_TABLE: tl.constexpr,
        DO_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_HEADS: tl.constexpr,
        OUT_HEADS: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        AMAX_FLOOR: tl.constexpr,
        FP8_MAX: tl.constexpr,
        FP8_MIN: tl.constexpr,
        EXP_ROUND_ADD: tl.constexpr,
        EXP_MASK: tl.constexpr,
    ):
        """Fused K-LayerNorm+UE8M0+132B paged scatter + Q-UE8M0+w_scaled kernel.

        Grid: ``(num_tokens, 1 + (1 if DO_Q else 0))``:
          - ``pid_role == 0``: K-row CTA for token ``t``.
          - ``pid_role == 1``: Q-row CTA for token ``t`` (all 8 heads in one CTA, plus optional
            zero-padding to ``OUT_HEADS = 32``).
        """
        t = tl.program_id(0).to(tl.int64)
        role = tl.program_id(1)
        if t >= num_tokens:
            return

        if role == 0:
            # ------------------------------------------------------------------
            # K-row path: FP32 LayerNorm(128) -> BF16 round -> UE8M0 FP8 -> 132B paged scatter
            # ------------------------------------------------------------------
            d = tl.arange(0, HEAD_DIM)
            k_f32 = tl.load(k_raw_ptr + t * stride_krt + d).to(tl.float32)

            inv_d = 1.0 / HEAD_DIM
            mean = tl.sum(k_f32, axis=0) * inv_d
            centered = k_f32 - mean
            var = tl.sum(centered * centered, axis=0) * inv_d
            inv_std = tl.rsqrt(var + eps)
            k_norm = centered * inv_std
            if HAS_K_NORM_W:
                kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
                k_norm = k_norm * kw
            if HAS_K_NORM_B:
                kb = tl.load(k_norm_b_ptr + d).to(tl.float32)
                k_norm = k_norm + kb

            # Match F.layer_norm(..., dtype=bf16) -> quantize_fp8_ue8m0(k): round to BF16 first!
            k_bf16_f32 = k_norm.to(tl.bfloat16).to(tl.float32)

            amax = tl.maximum(tl.max(tl.abs(k_bf16_f32), axis=0), AMAX_FLOOR)
            raw_scale = amax / FP8_MAX
            scale_bits = (raw_scale.to(tl.int32, bitcast=True) + EXP_ROUND_ADD) & EXP_MASK
            k_scale = scale_bits.to(tl.float32, bitcast=True)
            q_scale_inv = tl.where(k_scale == 0.0, 0.0, 1.0 / k_scale)
            k_fp8 = tl.clamp(k_bf16_f32 * q_scale_inv, FP8_MIN, FP8_MAX).to(tl.float8e4nv)

            # Resolve physical page & offset using step-hoisted coordinates.
            req = tl.load(req_id_ptr + t).to(tl.int64)
            l_page = tl.load(logical_page_ptr + t).to(tl.int64)
            off = tl.load(offset_in_page_ptr + t).to(tl.int64)
            slot_in_bounds = (l_page >= 0) & (off >= 0) & (off < PAGE_SIZE)
            if HAS_BLOCK_TABLE:
                bt_in_bounds = slot_in_bounds & (req >= 0) & (l_page < max_blocks)
                safe_req = tl.where(bt_in_bounds, req, 0)
                safe_l_page = tl.where(bt_in_bounds, l_page, 0)
                phys_page = tl.load(
                    block_table_ptr + safe_req * stride_bt_r + safe_l_page * stride_bt_p,
                    mask=bt_in_bounds,
                    other=-1,
                ).to(tl.int64)
                store_ok = bt_in_bounds & (phys_page >= 0) & (phys_page < num_pages)
            else:
                phys_page = l_page
                store_ok = slot_in_bounds & (phys_page >= 0) & (phys_page < num_pages)

            if store_ok:
                # phys_page is already tl.int64; multiplying directly avoids tl.cast(py_int, int64).
                page_off_bytes = phys_page * stride_kcache_page
                # 128B coalesced FP8 key store directly via float8_e4m3fn view (zero bitcast!).
                tl.store(k_cache_fp8_ptr + page_off_bytes + off * HEAD_DIM + d, k_fp8)
                # 4B FP32 scale store at PAGE_SIZE * HEAD_DIM + offset * 4.
                scale_ptr = (k_cache_u8_ptr + page_off_bytes + PAGE_SIZE * HEAD_DIM + off * 4).to(
                    tl.pointer_type(tl.float32)
                )
                tl.store(scale_ptr, k_scale)
            return

        if DO_Q:
            # ------------------------------------------------------------------
            # Q-row path: [NUM_HEADS, HEAD_DIM] UE8M0 FP8 + w_scaled [NUM_HEADS]
            # ------------------------------------------------------------------
            h = tl.arange(0, NUM_HEADS)
            d = tl.arange(0, HEAD_DIM)
            q_ptrs = q_raw_ptr + t * stride_qrt + h[:, None] * stride_qrh + d[None, :]
            q_f32 = tl.load(q_ptrs).to(tl.float32)

            amax_q = tl.maximum(tl.max(tl.abs(q_f32), axis=1), AMAX_FLOOR)
            raw_scale_q = amax_q / FP8_MAX
            scale_bits_q = (raw_scale_q.to(tl.int32, bitcast=True) + EXP_ROUND_ADD) & EXP_MASK
            q_scale = scale_bits_q.to(tl.float32, bitcast=True)
            q_scale_inv = tl.where(q_scale == 0.0, 0.0, 1.0 / q_scale)
            q_fp8 = tl.clamp(q_f32 * q_scale_inv[:, None], FP8_MIN, FP8_MAX).to(tl.float8e4nv)

            q_out_ptrs = q_fp8_out_ptr + t * stride_qot + h[:, None] * stride_qoh + d[None, :]
            tl.store(q_out_ptrs, q_fp8)

            # w_scaled = (float(w_raw) * q_scale) * weight_scale (two FP32 multiplies matching ref).
            w_raw_f32 = tl.load(w_raw_ptr + t * stride_wrt + h).to(tl.float32)
            w_scaled = (w_raw_f32 * q_scale) * weight_scale
            tl.store(w_scaled_out_ptr + t * stride_wot + h, w_scaled)

            # Optional head zero-padding when OUT_HEADS > NUM_HEADS (e.g. pad_to_32=True fallback).
            if OUT_HEADS > NUM_HEADS:
                zero_fp8 = tl.zeros((NUM_HEADS, HEAD_DIM), dtype=tl.float8e4nv)
                zero_w = tl.zeros((NUM_HEADS,), dtype=tl.float32)
                for pad_grp in tl.static_range(1, OUT_HEADS // NUM_HEADS):
                    h_pad = pad_grp * NUM_HEADS + h
                    q_pad_ptrs = (
                        q_fp8_out_ptr + t * stride_qot + h_pad[:, None] * stride_qoh + d[None, :]
                    )
                    tl.store(q_pad_ptrs, zero_fp8)
                    tl.store(w_scaled_out_ptr + t * stride_wot + h_pad, zero_w)


def fast_layernorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch BF16 LayerNorm on CUDA (``H=5632 -> BLOCK_H=8192``) with exact CPU fallback.

    Matches ``F.layer_norm(x, (H,), weight, bias, eps=eps)`` to <= 1 ULP BF16 (0 ULP on most
    elements). Supports arbitrary 2D row-strided BF16 inputs on CUDA and arbitrary devices on CPU.
    """
    if x.ndim != 2:
        raise ValueError(f"fast_layernorm_bf16 expects 2D [T, H], got {tuple(x.shape)}")
    rows, hidden_size = int(x.shape[0]), int(x.shape[1])
    if rows == 0:
        if out is not None:
            if out.shape != x.shape or out.dtype != x.dtype:
                raise ValueError(f"out shape/dtype mismatch: {tuple(out.shape)} {out.dtype}")
            return out
        return x.new_empty(x.shape)

    if out is not None:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError(
                f"Expected out of shape {tuple(x.shape)}, dtype {x.dtype}, device {x.device}; "
                f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
            )

    can_triton = (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and hidden_size > 0
        and hidden_size <= 16384
        and (weight is None or (weight.is_cuda and weight.stride(-1) == 1))
        and (bias is None or (bias.is_cuda and bias.stride(-1) == 1))
        and (out is None or out.stride(1) == 1)
    )
    if can_triton:
        dst = out if out is not None else torch.empty_like(x)
        has_w = weight is not None
        has_b = bias is not None
        w_arg = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else dst
        b_arg = (bias if bias.is_contiguous() else bias.contiguous()) if has_b else dst
        block_h, num_warps = _select_ln_block_h(hidden_size)
        _fast_layernorm_bf16_kernel[(rows,)](
            x,
            w_arg,
            b_arg,
            dst,
            x.stride(0),
            dst.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            num_warps=num_warps,
        )
        return dst

    res = F.layer_norm(x, (hidden_size,), weight, bias, eps=float(eps))
    if out is not None:
        out.copy_(res)
        return out
    return res


def compute_indexer_slot_coords(
    seq_lens: torch.Tensor | list[int] | tuple[int, ...],
    kv_lens: torch.Tensor | list[int] | tuple[int, ...],
    *,
    tokens_per_block: int,
    num_tokens: int | None = None,
    uniform_next_n: int | None = None,
    device: torch.device | None = None,
) -> IndexerSlotCoords:
    """Compute step-hoisted ``(req_id, logical_page, offset_in_page)`` once per step.

    Zero host syncs on CUDA when ``seq_lens`` and ``kv_lens`` are already device tensors (100%
    CUDA-graph safe). When ``uniform_next_n`` is supplied (e.g. decode ``next_n=1`` or MTP verify
    ``next_n=4``), dispatches a single direct-arithmetic Triton kernel with zero ``cumsum`` or
    binary search.

    Args:
        seq_lens: Per-request token counts in the current step (``[B]`` tensor or Python sequence).
        kv_lens: Per-request total KV lengths after appending this step (``[B]`` tensor or sequence).
        tokens_per_block: Physical page size (typically 64 on Mistral 5 Flash).
        num_tokens: Total token rows ``T = sum(seq_lens)``; required for host-sync-free CUDA-graph
            execution when ``seq_lens`` is a CUDA tensor.
        uniform_next_n: Optional uniform token count per request (e.g. ``1`` or ``4``) for pure
            decode / MTP verify steps.
        device: Target tensor device (inferred from ``seq_lens`` / ``kv_lens`` if omitted).
    """
    page_size = int(tokens_per_block)
    if page_size <= 0:
        raise ValueError(f"tokens_per_block must be positive, got {tokens_per_block}")

    if isinstance(seq_lens, torch.Tensor):
        dev = device or seq_lens.device
        if seq_lens.device == dev and seq_lens.dtype == torch.int32 and seq_lens.is_contiguous():
            seq_t = seq_lens
        else:
            seq_t = seq_lens.to(device=dev, dtype=torch.int32).contiguous()
    else:
        dev = device or (
            kv_lens.device if isinstance(kv_lens, torch.Tensor) else torch.device("cpu")
        )
        seq_t = torch.tensor(list(seq_lens), dtype=torch.int32, device=dev)

    if isinstance(kv_lens, torch.Tensor):
        if kv_lens.device == dev and kv_lens.dtype == torch.int32 and kv_lens.is_contiguous():
            kv_t = kv_lens
        else:
            kv_t = kv_lens.to(device=dev, dtype=torch.int32).contiguous()
    else:
        kv_t = torch.tensor(list(kv_lens), dtype=torch.int32, device=dev)

    num_seqs = int(seq_t.numel())
    if int(kv_t.numel()) < num_seqs:
        raise ValueError(f"kv_lens length ({int(kv_t.numel())}) < seq_lens length ({num_seqs})")
    kv_t = kv_t[:num_seqs]

    if num_tokens is None:
        if isinstance(seq_lens, torch.Tensor):
            if uniform_next_n is not None:
                total_tokens = num_seqs * int(uniform_next_n)
            else:
                total_tokens = int(seq_t.to(torch.int64).sum().item())
        else:
            total_tokens = int(sum(int(x) for x in seq_lens))
    else:
        total_tokens = int(num_tokens)

    if total_tokens == 0 or num_seqs == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=dev)
        return IndexerSlotCoords(
            req_id=empty,
            logical_page=empty,
            offset_in_page=empty,
            tokens_per_block=page_size,
        )

    if (
        _HAS_TRITON
        and dev.type == "cuda"
        and uniform_next_n is not None
        and int(uniform_next_n) > 0
        and total_tokens == num_seqs * int(uniform_next_n)
    ):
        req_id = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        logical_page = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        offset_in_page = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        block_t = 256
        grid = (triton.cdiv(total_tokens, block_t),)
        _compute_slot_coords_uniform_kernel[grid](
            kv_t,
            req_id,
            logical_page,
            offset_in_page,
            total_tokens,
            NEXT_N=int(uniform_next_n),
            PAGE_SIZE=page_size,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return IndexerSlotCoords(
            req_id=req_id,
            logical_page=logical_page,
            offset_in_page=offset_in_page,
            tokens_per_block=page_size,
        )

    if _HAS_TRITON and dev.type == "cuda":
        seq_starts = (torch.cumsum(seq_t.to(torch.int32), dim=0) - seq_t).contiguous()
        req_id = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        logical_page = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        offset_in_page = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        block_t = 256
        grid = (triton.cdiv(total_tokens, block_t),)
        _compute_slot_coords_ragged_kernel[grid](
            seq_starts,
            seq_t,
            kv_t,
            req_id,
            logical_page,
            offset_in_page,
            num_seqs,
            total_tokens,
            PAGE_SIZE=page_size,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return IndexerSlotCoords(
            req_id=req_id,
            logical_page=logical_page,
            offset_in_page=offset_in_page,
            tokens_per_block=page_size,
        )

    # Exact CPU / non-Triton reference path.
    seq_i64 = seq_t.to(torch.int64)
    kv_i64 = kv_t.to(torch.int64)
    starts = torch.cumsum(seq_i64, dim=0) - seq_i64
    rows = torch.arange(total_tokens, dtype=torch.int64, device=dev)
    req_i64 = torch.repeat_interleave(
        torch.arange(num_seqs, dtype=torch.int64, device=dev),
        seq_i64,
        output_size=total_tokens,
    )
    positions = (kv_i64 - seq_i64)[req_i64] + (rows - starts[req_i64])
    pos_valid = positions >= 0
    safe_positions = torch.where(pos_valid, positions, torch.zeros_like(positions))
    l_page_raw = safe_positions // page_size
    logical_page = torch.where(pos_valid, l_page_raw, torch.full_like(l_page_raw, -1)).to(
        torch.int32
    )
    offset_in_page = torch.where(
        pos_valid,
        safe_positions - l_page_raw * page_size,
        torch.full_like(l_page_raw, -1),
    ).to(torch.int32)
    return IndexerSlotCoords(
        req_id=req_i64.to(torch.int32),
        logical_page=logical_page,
        offset_in_page=offset_in_page,
        tokens_per_block=page_size,
    )


def ml5_indexer_fp8_prologue_ref(
    k_raw: torch.Tensor,
    k_norm_weight: torch.Tensor | None,
    k_norm_bias: torch.Tensor | None,
    k_cache_fp8: torch.Tensor,
    slot_coords: IndexerSlotCoords,
    block_table: torch.Tensor | None = None,
    *,
    q_raw: torch.Tensor | None = None,
    w_raw: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
    pad_to_32: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Exact PyTorch reference for :func:`ml5_indexer_fp8_prologue`.

    Performs:
      1. ``k = F.layer_norm(k_raw, (D,), k_norm_weight, k_norm_bias, eps=norm_eps)``
      2. ``k_fp8, k_scale = quantize_fp8_ue8m0(k, amax_floor=amax_floor)``
      3. Direct in-place scatter into fused 132 B/tok paged ``k_cache_fp8`` (preserving strided
         V2 coalesced dim-0 strides).
      4. If ``q_raw`` and ``w_raw`` are provided: UE8M0 FP8 quantize ``q_raw [T, H, D]`` and
         compute ``w_scaled = (w_raw.float() * q_scale) * ((D**-0.5) * (H**-0.5))``; optionally
         zero-pad heads from ``H`` to ``32`` when ``pad_to_32=True``.
    """
    if k_raw.ndim != 2:
        raise ValueError(f"Expected 2D k_raw [T, D], got {tuple(k_raw.shape)}")
    num_tokens, head_dim = int(k_raw.shape[0]), int(k_raw.shape[1])
    num_pages, slot_stride, page_size = _validate_fused_k_cache(
        k_cache_fp8, head_dim=head_dim, tokens_per_block=slot_coords.tokens_per_block
    )

    do_q = q_raw is not None
    if do_q != (w_raw is not None):
        raise ValueError("q_raw and w_raw must either both be provided or both be None")

    if do_q:
        assert q_raw is not None and w_raw is not None
        if q_raw.ndim == 2:
            if q_raw.shape[1] % head_dim != 0:
                raise ValueError(
                    f"q_raw width {q_raw.shape[1]} not divisible by head_dim {head_dim}"
                )
            q_3d = q_raw.reshape(num_tokens, q_raw.shape[1] // head_dim, head_dim)
        elif q_raw.ndim == 3:
            q_3d = q_raw
        else:
            raise ValueError(f"Expected 2D or 3D q_raw, got {tuple(q_raw.shape)}")
        n_heads = int(q_3d.shape[1])
        out_heads = 32 if pad_to_32 else n_heads
        if pad_to_32 and n_heads > 32:
            raise ValueError(f"pad_to_32 requires n_heads <= 32, got {n_heads}")
    else:
        q_3d = None
        n_heads = 0
        out_heads = 0

    if num_tokens == 0:
        if not do_q:
            return None, None
        return (
            torch.empty((0, out_heads, head_dim), dtype=torch.float8_e4m3fn, device=k_raw.device),
            torch.empty((0, out_heads), dtype=torch.float32, device=k_raw.device),
        )

    # 1-2. K LayerNorm -> BF16 -> UE8M0 FP8.
    k_normed = F.layer_norm(k_raw, (head_dim,), k_norm_weight, k_norm_bias, eps=float(norm_eps))
    k_fp8, k_scale = _quantize_fp8_ue8m0_cpu_or_ref(k_normed, amax_floor=amax_floor)

    # 3. Scatter into fused 132 B/tok paged K cache (zero-copy strided dim-0 view).
    req = slot_coords.req_id.to(torch.long)
    l_page = slot_coords.logical_page.to(torch.long)
    off = slot_coords.offset_in_page.to(torch.long)
    slot_ok = (l_page >= 0) & (off >= 0) & (off < page_size)
    if block_table is not None:
        max_reqs = int(block_table.shape[0])
        max_blocks = int(block_table.shape[1])
        bt_ok = slot_ok & (req >= 0) & (req < max_reqs) & (l_page < max_blocks)
        phys_pages = torch.full_like(l_page, -1)
        if bool(bt_ok.any()):
            phys_pages[bt_ok] = block_table[req[bt_ok], l_page[bt_ok]].to(torch.long)
        valid = bt_ok & (phys_pages >= 0) & (phys_pages < num_pages)
    else:
        phys_pages = l_page
        valid = slot_ok & (phys_pages >= 0) & (phys_pages < num_pages)
    if bool(valid.any()):
        v_pages = phys_pages[valid]
        v_offs = off[valid]
        u8 = k_cache_fp8.view(torch.uint8)
        page_bytes = page_size * (head_dim + 4)
        page_flat = u8.as_strided((num_pages, page_bytes), (slot_stride, 1))
        k_region = page_flat[:, : page_size * head_dim].as_strided(
            (num_pages, page_size, head_dim), (slot_stride, head_dim, 1)
        )
        s_region = page_flat[:, page_size * head_dim :].as_strided(
            (num_pages, page_size, 4), (slot_stride, 4, 1)
        )
        k_region[v_pages, v_offs] = k_fp8.view(torch.uint8)[valid]
        s_region[v_pages, v_offs] = (
            k_scale[valid].contiguous().to(torch.float32).view(torch.uint8).reshape(-1, 4)
        )

    if not do_q:
        return None, None

    assert q_3d is not None and w_raw is not None
    q_fp8, q_scale = _quantize_fp8_ue8m0_cpu_or_ref(q_3d, amax_floor=amax_floor)
    weight_scale = (head_dim**-0.5) * (n_heads**-0.5)
    w_scaled = (w_raw.float() * q_scale) * weight_scale

    if pad_to_32 and out_heads > n_heads:
        pad_h = out_heads - n_heads
        q_fp8 = (
            F.pad(q_fp8.view(torch.uint8), (0, 0, 0, pad_h), value=0)
            .contiguous()
            .view(torch.float8_e4m3fn)
        )
        w_scaled = F.pad(w_scaled, (0, pad_h), value=0.0).contiguous()

    return q_fp8.contiguous(), w_scaled.contiguous()


def ml5_indexer_fp8_prologue(
    k_raw: torch.Tensor,
    k_norm_weight: torch.Tensor | None,
    k_norm_bias: torch.Tensor | None,
    k_cache_fp8: torch.Tensor,
    slot_coords: IndexerSlotCoords,
    block_table: torch.Tensor | None = None,
    *,
    q_raw: torch.Tensor | None = None,
    w_raw: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
    pad_to_32: bool = False,
    q_fp8_out: torch.Tensor | None = None,
    w_scaled_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """1-launch fused Triton SM103 FP8 DSA indexer prologue (with exact CPU/fallback reference).

    Fuses:
      (a) K-row FP32 LayerNorm(``D=128, eps=1e-6``) -> BF16 round -> UE8M0 FP8 E4M3 quant
          (``amax_floor=1e-10``) -> direct coalesced 132 B/tok paged ``k_cache_fp8`` scatter via
          step-hoisted ``slot_coords`` + ``block_table``.
      (b) Optional Q-row (``H=8, D=128``) UE8M0 FP8 quant + ``w_scaled = (float(w_raw) * q_scale) *
          (D**-0.5 * H**-0.5)`` directly into native ``[T, 8, 128]`` FP8 + ``[T, 8]`` FP32 (or
          ``[T, 32, 128]`` / ``[T, 32]`` when ``pad_to_32=True``).

    When ``q_raw is None`` and ``w_raw is None`` (e.g. ``skip_select=True`` short dense prefill),
    only K-row CTAs launch and ``(None, None)`` is returned.
    """
    if k_raw.ndim != 2:
        raise ValueError(f"Expected 2D k_raw [T, D], got {tuple(k_raw.shape)}")
    num_tokens, head_dim = int(k_raw.shape[0]), int(k_raw.shape[1])
    num_pages, page_stride, page_size = _validate_fused_k_cache(
        k_cache_fp8, head_dim=head_dim, tokens_per_block=slot_coords.tokens_per_block
    )

    do_q = q_raw is not None
    if do_q != (w_raw is not None):
        raise ValueError("q_raw and w_raw must either both be provided or both be None")

    q_3d: torch.Tensor | None = None
    n_heads = 0
    out_heads = 0
    if do_q:
        assert q_raw is not None and w_raw is not None
        if q_raw.ndim == 2:
            if q_raw.shape[1] % head_dim != 0:
                raise ValueError(
                    f"q_raw width {q_raw.shape[1]} not divisible by head_dim {head_dim}"
                )
            q_3d = q_raw.reshape(num_tokens, q_raw.shape[1] // head_dim, head_dim)
        elif q_raw.ndim == 3:
            q_3d = q_raw
        else:
            raise ValueError(f"Expected 2D or 3D q_raw, got {tuple(q_raw.shape)}")
        if q_3d.shape[0] != num_tokens or q_3d.shape[2] != head_dim:
            raise ValueError(
                f"q_raw shape {tuple(q_3d.shape)} incompatible with k_raw {tuple(k_raw.shape)}"
            )
        n_heads = int(q_3d.shape[1])
        if w_raw.shape != (num_tokens, n_heads):
            raise ValueError(
                f"Expected w_raw shape ({num_tokens}, {n_heads}), got {tuple(w_raw.shape)}"
            )
        if pad_to_32 and (n_heads > 32 or 32 % n_heads != 0):
            raise ValueError(f"pad_to_32 requires n_heads dividing 32, got {n_heads}")
        out_heads = 32 if pad_to_32 else n_heads

    if num_tokens == 0:
        if not do_q:
            return None, None
        q_dst = (
            q_fp8_out
            if q_fp8_out is not None
            else torch.empty(
                (0, out_heads, head_dim), dtype=torch.float8_e4m3fn, device=k_raw.device
            )
        )
        w_dst = (
            w_scaled_out
            if w_scaled_out is not None
            else torch.empty((0, out_heads), dtype=torch.float32, device=k_raw.device)
        )
        return q_dst, w_dst

    is_pow2_d = head_dim > 0 and (head_dim & (head_dim - 1)) == 0
    is_pow2_h = (not do_q) or (n_heads > 0 and (n_heads & (n_heads - 1)) == 0)
    can_triton = (
        _HAS_TRITON
        and k_raw.is_cuda
        and k_cache_fp8.is_cuda
        and slot_coords.req_id.is_cuda
        and k_raw.dtype == torch.bfloat16
        and k_raw.stride(1) == 1
        and is_pow2_d
        and is_pow2_h
        and head_dim <= 256
        and (not do_q or (q_3d is not None and q_3d.is_cuda and q_3d.stride(2) == 1))
        and (not do_q or (w_raw is not None and w_raw.is_cuda and w_raw.stride(1) == 1))
        and (k_norm_weight is None or (k_norm_weight.is_cuda and k_norm_weight.stride(-1) == 1))
        and (k_norm_bias is None or (k_norm_bias.is_cuda and k_norm_bias.stride(-1) == 1))
        and (block_table is None or block_table.is_cuda)
    )
    if can_triton:
        device = k_raw.device
        if do_q:
            assert q_3d is not None and w_raw is not None
            if q_fp8_out is not None:
                if (
                    q_fp8_out.shape != (num_tokens, out_heads, head_dim)
                    or q_fp8_out.dtype != torch.float8_e4m3fn
                    or q_fp8_out.stride(2) != 1
                ):
                    raise ValueError(
                        f"Expected q_fp8_out float8_e4m3fn ({num_tokens}, {out_heads}, {head_dim}) "
                        f"contiguous last dim; got {q_fp8_out.dtype} {tuple(q_fp8_out.shape)}"
                    )
                q_dst = q_fp8_out
            else:
                q_dst = torch.empty(
                    (num_tokens, out_heads, head_dim), dtype=torch.float8_e4m3fn, device=device
                )

            if w_scaled_out is not None:
                if (
                    w_scaled_out.shape != (num_tokens, out_heads)
                    or w_scaled_out.dtype != torch.float32
                    or w_scaled_out.stride(1) != 1
                ):
                    raise ValueError(
                        f"Expected w_scaled_out float32 ({num_tokens}, {out_heads}) contiguous "
                        f"last dim; got {w_scaled_out.dtype} {tuple(w_scaled_out.shape)}"
                    )
                w_dst = w_scaled_out
            else:
                w_dst = torch.empty((num_tokens, out_heads), dtype=torch.float32, device=device)

            q_src = q_3d
            w_src = w_raw
            weight_scale = float((head_dim**-0.5) * (n_heads**-0.5))
            q_num_heads_c = n_heads
            out_heads_c = out_heads
        else:
            q_src = k_raw
            w_src = k_raw
            q_dst = k_cache_fp8.view(torch.float8_e4m3fn)
            w_dst = k_raw
            weight_scale = 0.0
            q_num_heads_c = INDEXER_NUM_HEADS
            out_heads_c = INDEXER_NUM_HEADS

        has_kw = k_norm_weight is not None
        has_kb = k_norm_bias is not None
        has_bt = block_table is not None
        kw_arg = (
            (k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous())
            if has_kw
            else k_raw
        )
        kb_arg = (
            (k_norm_bias if k_norm_bias.is_contiguous() else k_norm_bias.contiguous())
            if has_kb
            else k_raw
        )
        bt_arg = block_table if has_bt else slot_coords.req_id
        stride_bt_r = block_table.stride(0) if has_bt else 0
        stride_bt_p = block_table.stride(1) if has_bt else 0
        max_blocks = int(block_table.shape[1]) if has_bt else num_pages

        grid = (num_tokens, 2 if do_q else 1)
        _ml5_indexer_fp8_prologue_kernel[grid](
            k_raw,
            kw_arg,
            kb_arg,
            q_src,
            w_src,
            k_cache_fp8.view(torch.float8_e4m3fn),
            k_cache_fp8,
            bt_arg,
            slot_coords.req_id,
            slot_coords.logical_page,
            slot_coords.offset_in_page,
            q_dst,
            w_dst,
            k_raw.stride(0),
            q_src.stride(0) if do_q else 0,
            q_src.stride(1) if do_q else 0,
            w_src.stride(0) if do_q else 0,
            stride_bt_r,
            stride_bt_p,
            page_stride,
            q_dst.stride(0) if do_q else 0,
            q_dst.stride(1) if do_q else 0,
            w_dst.stride(0) if do_q else 0,
            num_tokens,
            num_pages,
            max_blocks,
            float(norm_eps),
            weight_scale,
            HAS_K_NORM_W=has_kw,
            HAS_K_NORM_B=has_kb,
            HAS_BLOCK_TABLE=has_bt,
            DO_Q=do_q,
            HEAD_DIM=head_dim,
            NUM_HEADS=q_num_heads_c,
            OUT_HEADS=out_heads_c,
            PAGE_SIZE=page_size,
            AMAX_FLOOR=float(amax_floor),
            FP8_MAX=_FP8_E4M3_MAX,
            FP8_MIN=_FP8_E4M3_MIN,
            EXP_ROUND_ADD=0x007FFFFF,
            EXP_MASK=0x7F800000,
            num_warps=4,
        )
        return (q_dst, w_dst) if do_q else (None, None)

    q_res, w_res = ml5_indexer_fp8_prologue_ref(
        k_raw,
        k_norm_weight,
        k_norm_bias,
        k_cache_fp8,
        slot_coords,
        block_table=block_table,
        q_raw=q_raw,
        w_raw=w_raw,
        norm_eps=norm_eps,
        amax_floor=amax_floor,
        pad_to_32=pad_to_32,
    )
    if do_q:
        assert q_res is not None and w_res is not None
        if q_fp8_out is not None:
            q_fp8_out.copy_(q_res)
            q_res = q_fp8_out
        if w_scaled_out is not None:
            w_scaled_out.copy_(w_res)
            w_res = w_scaled_out
    return q_res, w_res
