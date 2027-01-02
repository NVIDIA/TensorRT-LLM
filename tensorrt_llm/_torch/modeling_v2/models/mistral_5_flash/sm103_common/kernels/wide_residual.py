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
"""Fused 3-stream FP32 wide-residual + RMSNorm Triton kernels for Mistral 5 Flash SM103.

Replaces ~2,247 eager PyTorch launches/step (129 wide reads, 92 wide writes, 165 7-kernel
RMSNorms, 1 stream init) with ~144 register-resident single-pass launches:

* ``fused_wide_init_and_read_rmsnorm``: block-0 entry (init ``streams [T, 3, H]`` FP32 from
  ``hidden`` BF16 + weighted read + RMSNorm + optional dual shortcut read+RMSNorm + optional
  raw BF16 ``x`` for ``ATTN_MOE`` DSA indexer).
* ``fused_wide_write_and_read_rmsnorm``: in-place ``streams[t, k] = streams[t, k] * retain_w[k]
  + update[t].float() * write_w[k]`` fused directly with the next sublayer's weighted read +
  RMSNorm (+ optional dual shortcut read+RMSNorm, + optional raw BF16 ``x``, + optional
  ``write_streams=False`` on the final block-55 readout boundary).
* ``fused_wide_read_rmsnorm`` / ``fused_wide_dual_read_rmsnorm``: standalone fused reads for
  unit tests and non-fused callers.
* ``fast_rmsnorm``: ``flashinfer.norm.rmsnorm`` on CUDA (1 launch) with exact FP32-norm ->
  BF16-cast fallback on CPU, plus ``fused_add_pick_rmsnorm`` for MTP step-0 post-attention
  row picking.

Numerical contract:
  Matches ``wide_residual_read_with_factors`` (round weighted stream sum to BF16 BEFORE
  RMSNorm) and ``rms_norm`` (FP32 variance/rsqrt, round normalized vector to BF16 before
  multiplying by BF16 weight) to <= 1 ULP BF16 (0 ULP on most elements).
"""

from __future__ import annotations

from typing import Any

import torch

from ..layer_views import rms_norm as _ref_rms_norm
from ..layer_views import wide_residual_read_with_factors as _ref_wide_read
from ..layer_views import wide_residual_write_with_factors as _ref_wide_write

try:
    from .wide_residual_v2_cutedsl import launch_sm103_wideres_v2 as _launch_sm103_wideres_v2
    from .wide_residual_v2_cutedsl import (
        sm103_ctx_wideres_v2_enabled as _sm103_ctx_wideres_v2_enabled,
    )
    from .wide_residual_v2_cutedsl import (
        sm103_dep_wideres_decode_v2_enabled as _sm103_dep_wideres_decode_v2_enabled,
    )
except (
    ImportError
):  # pragma: no cover - standalone CPU unit-test harnesses without full package tree

    def _sm103_ctx_wideres_v2_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def _sm103_dep_wideres_decode_v2_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def _launch_sm103_wideres_v2(**_kwargs: Any) -> bool:
        return False


def _sm103_wideres_bf16_v2_enabled() -> bool:
    """Return True if either CTX streaming or SM103 decode L2-cached CuTe-DSL v2 is enabled."""
    return _sm103_ctx_wideres_v2_enabled() or _sm103_dep_wideres_decode_v2_enabled()


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_FLASHINFER_RMSNORM: Any = None
_FLASHINFER_CHECKED: bool = False


def _get_flashinfer_rmsnorm() -> Any:
    global _FLASHINFER_RMSNORM, _FLASHINFER_CHECKED
    if not _FLASHINFER_CHECKED:
        _FLASHINFER_CHECKED = True
        try:
            from flashinfer.norm import rmsnorm as fi_rmsnorm

            _FLASHINFER_RMSNORM = fi_rmsnorm
        except Exception:
            _FLASHINFER_RMSNORM = None
    return _FLASHINFER_RMSNORM


def _select_block_h(hidden_size: int) -> tuple[int, int]:
    """Return ``(BLOCK_H, num_warps)`` for 1-CTA-per-token single-pass execution.

    For ML5 ``H = 5632``, ``BLOCK_H = 8192`` with ``num_warps = 16`` (512 threads) holds only
    16 floats/thread in registers, keeping the entire row register-resident in a single HBM pass.
    """
    assert triton is not None
    block_h = max(64, triton.next_power_of_2(hidden_size))
    if block_h <= 256:
        num_warps = 4
    elif block_h <= 2048:
        num_warps = 8
    else:
        num_warps = 16
    return block_h, num_warps


if _HAS_TRITON:

    @triton.jit
    def _wide_init_read_rmsnorm_kernel(
        hidden_ptr,
        streams_ptr,
        read_w_ptr,
        norm_w_ptr,
        out_norm_ptr,
        out_raw_ptr,
        short_read_w_ptr,
        short_norm_w_ptr,
        out_short_norm_ptr,
        stride_ht,
        stride_st,
        stride_ss,
        stride_ot,
        stride_rt,
        stride_sht,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        RETURN_RAW: tl.constexpr,
        HAS_SHORTCUT: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        h_bf16 = tl.load(hidden_ptr + t * stride_ht + offs, mask=mask, other=0.0)
        h_f32 = h_bf16.to(tl.float32)

        # Initialize all 3 FP32 wide-residual streams from hidden.
        s_base = streams_ptr + t * stride_st + offs
        tl.store(s_base, h_f32, mask=mask)
        tl.store(s_base + stride_ss, h_f32, mask=mask)
        tl.store(s_base + 2 * stride_ss, h_f32, mask=mask)

        # Exact sum of 3 weighted equal streams matching (streams * read_w).sum(dim=1).to(bf16).
        r0 = tl.load(read_w_ptr + 0).to(tl.float32)
        r1 = tl.load(read_w_ptr + 1).to(tl.float32)
        r2 = tl.load(read_w_ptr + 2).to(tl.float32)
        x_sum = h_f32 * r0 + h_f32 * r1 + h_f32 * r2
        x_bf16 = x_sum.to(tl.bfloat16)
        if RETURN_RAW:
            tl.store(out_raw_ptr + t * stride_rt + offs, x_bf16, mask=mask)

        x_f32 = tl.where(mask, x_bf16.to(tl.float32), 0.0)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(mean_sq + eps)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0)
        x_norm = ((x_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * nw.to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(out_norm_ptr + t * stride_ot + offs, x_norm, mask=mask)

        if HAS_SHORTCUT:
            sr0 = tl.load(short_read_w_ptr + 0).to(tl.float32)
            sr1 = tl.load(short_read_w_ptr + 1).to(tl.float32)
            sr2 = tl.load(short_read_w_ptr + 2).to(tl.float32)
            xs_bf16 = (h_f32 * sr0 + h_f32 * sr1 + h_f32 * sr2).to(tl.bfloat16)
            xs_f32 = tl.where(mask, xs_bf16.to(tl.float32), 0.0)
            s_mean_sq = tl.sum(xs_f32 * xs_f32, axis=0) * (1.0 / H)
            s_inv_rms = tl.rsqrt(s_mean_sq + eps)
            snw = tl.load(short_norm_w_ptr + offs, mask=mask, other=0.0)
            xs_norm = ((xs_f32 * s_inv_rms).to(tl.bfloat16).to(tl.float32) * snw.to(tl.float32)).to(
                tl.bfloat16
            )
            tl.store(out_short_norm_ptr + t * stride_sht + offs, xs_norm, mask=mask)

    @triton.jit
    def _wide_write_read_rmsnorm_kernel(
        streams_ptr,
        update_ptr,
        write_w_ptr,
        retain_w_ptr,
        next_read_w_ptr,
        next_norm_w_ptr,
        out_norm_ptr,
        out_raw_ptr,
        short_read_w_ptr,
        short_norm_w_ptr,
        out_short_norm_ptr,
        stride_st,
        stride_ss,
        stride_ut,
        stride_ot,
        stride_rt,
        stride_sht,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        WRITE_STREAMS: tl.constexpr,
        RETURN_RAW: tl.constexpr,
        HAS_SHORTCUT: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        u_f32 = tl.load(update_ptr + t * stride_ut + offs, mask=mask, other=0.0).to(tl.float32)

        w0 = tl.load(write_w_ptr + 0).to(tl.float32)
        w1 = tl.load(write_w_ptr + 1).to(tl.float32)
        w2 = tl.load(write_w_ptr + 2).to(tl.float32)
        ret0 = tl.load(retain_w_ptr + 0).to(tl.float32)
        ret1 = tl.load(retain_w_ptr + 1).to(tl.float32)
        ret2 = tl.load(retain_w_ptr + 2).to(tl.float32)
        nr0 = tl.load(next_read_w_ptr + 0).to(tl.float32)
        nr1 = tl.load(next_read_w_ptr + 1).to(tl.float32)
        nr2 = tl.load(next_read_w_ptr + 2).to(tl.float32)

        if HAS_SHORTCUT:
            sr0 = tl.load(short_read_w_ptr + 0).to(tl.float32)
            sr1 = tl.load(short_read_w_ptr + 1).to(tl.float32)
            sr2 = tl.load(short_read_w_ptr + 2).to(tl.float32)

        # Process one stream at a time so peak live registers hold only (u, x_next[, x_short], s_k).
        s_base = streams_ptr + t * stride_st + offs

        s0 = tl.load(s_base, mask=mask, other=0.0).to(tl.float32)
        s0 = s0 * ret0 + u_f32 * w0
        if WRITE_STREAMS:
            tl.store(s_base, s0, mask=mask)
        x_sum = s0 * nr0
        if HAS_SHORTCUT:
            xs_sum = s0 * sr0

        s1 = tl.load(s_base + stride_ss, mask=mask, other=0.0).to(tl.float32)
        s1 = s1 * ret1 + u_f32 * w1
        if WRITE_STREAMS:
            tl.store(s_base + stride_ss, s1, mask=mask)
        x_sum = x_sum + s1 * nr1
        if HAS_SHORTCUT:
            xs_sum = xs_sum + s1 * sr1

        s2 = tl.load(s_base + 2 * stride_ss, mask=mask, other=0.0).to(tl.float32)
        s2 = s2 * ret2 + u_f32 * w2
        if WRITE_STREAMS:
            tl.store(s_base + 2 * stride_ss, s2, mask=mask)
        x_sum = x_sum + s2 * nr2
        if HAS_SHORTCUT:
            xs_sum = xs_sum + s2 * sr2

        x_bf16 = x_sum.to(tl.bfloat16)
        if RETURN_RAW:
            tl.store(out_raw_ptr + t * stride_rt + offs, x_bf16, mask=mask)

        x_f32 = tl.where(mask, x_bf16.to(tl.float32), 0.0)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(mean_sq + eps)
        nw = tl.load(next_norm_w_ptr + offs, mask=mask, other=0.0)
        x_norm = ((x_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * nw.to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(out_norm_ptr + t * stride_ot + offs, x_norm, mask=mask)

        if HAS_SHORTCUT:
            xs_bf16 = xs_sum.to(tl.bfloat16)
            xs_f32 = tl.where(mask, xs_bf16.to(tl.float32), 0.0)
            s_mean_sq = tl.sum(xs_f32 * xs_f32, axis=0) * (1.0 / H)
            s_inv_rms = tl.rsqrt(s_mean_sq + eps)
            snw = tl.load(short_norm_w_ptr + offs, mask=mask, other=0.0)
            xs_norm = ((xs_f32 * s_inv_rms).to(tl.bfloat16).to(tl.float32) * snw.to(tl.float32)).to(
                tl.bfloat16
            )
            tl.store(out_short_norm_ptr + t * stride_sht + offs, xs_norm, mask=mask)

    @triton.jit
    def _wide_write_read_rmsnorm_2add_kernel(
        streams_ptr,
        update_a_ptr,
        update_b_ptr,
        write_w_ptr,
        retain_w_ptr,
        next_read_w_ptr,
        next_norm_w_ptr,
        out_norm_ptr,
        out_raw_ptr,
        short_read_w_ptr,
        short_norm_w_ptr,
        out_short_norm_ptr,
        stride_st,
        stride_ss,
        stride_at,
        stride_bt,
        stride_ot,
        stride_rt,
        stride_sht,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        WRITE_STREAMS: tl.constexpr,
        RETURN_RAW: tl.constexpr,
        HAS_SHORTCUT: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        # Round routed_out + shared_out through BF16 to match exact ``routed_out + shared_out``
        # before wide-residual FP32 write (exact bit parity with the non-fused serial path).
        ua = tl.load(update_a_ptr + t * stride_at + offs, mask=mask, other=0.0).to(tl.float32)
        ub = tl.load(update_b_ptr + t * stride_bt + offs, mask=mask, other=0.0).to(tl.float32)
        u_f32 = (ua + ub).to(tl.bfloat16).to(tl.float32)

        w0 = tl.load(write_w_ptr + 0).to(tl.float32)
        w1 = tl.load(write_w_ptr + 1).to(tl.float32)
        w2 = tl.load(write_w_ptr + 2).to(tl.float32)
        ret0 = tl.load(retain_w_ptr + 0).to(tl.float32)
        ret1 = tl.load(retain_w_ptr + 1).to(tl.float32)
        ret2 = tl.load(retain_w_ptr + 2).to(tl.float32)
        nr0 = tl.load(next_read_w_ptr + 0).to(tl.float32)
        nr1 = tl.load(next_read_w_ptr + 1).to(tl.float32)
        nr2 = tl.load(next_read_w_ptr + 2).to(tl.float32)

        if HAS_SHORTCUT:
            sr0 = tl.load(short_read_w_ptr + 0).to(tl.float32)
            sr1 = tl.load(short_read_w_ptr + 1).to(tl.float32)
            sr2 = tl.load(short_read_w_ptr + 2).to(tl.float32)

        s_base = streams_ptr + t * stride_st + offs

        s0 = tl.load(s_base, mask=mask, other=0.0).to(tl.float32)
        s0 = s0 * ret0 + u_f32 * w0
        if WRITE_STREAMS:
            tl.store(s_base, s0, mask=mask)
        x_sum = s0 * nr0
        if HAS_SHORTCUT:
            xs_sum = s0 * sr0

        s1 = tl.load(s_base + stride_ss, mask=mask, other=0.0).to(tl.float32)
        s1 = s1 * ret1 + u_f32 * w1
        if WRITE_STREAMS:
            tl.store(s_base + stride_ss, s1, mask=mask)
        x_sum = x_sum + s1 * nr1
        if HAS_SHORTCUT:
            xs_sum = xs_sum + s1 * sr1

        s2 = tl.load(s_base + 2 * stride_ss, mask=mask, other=0.0).to(tl.float32)
        s2 = s2 * ret2 + u_f32 * w2
        if WRITE_STREAMS:
            tl.store(s_base + 2 * stride_ss, s2, mask=mask)
        x_sum = x_sum + s2 * nr2
        if HAS_SHORTCUT:
            xs_sum = xs_sum + s2 * sr2

        x_bf16 = x_sum.to(tl.bfloat16)
        if RETURN_RAW:
            tl.store(out_raw_ptr + t * stride_rt + offs, x_bf16, mask=mask)

        x_f32 = tl.where(mask, x_bf16.to(tl.float32), 0.0)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(mean_sq + eps)
        nw = tl.load(next_norm_w_ptr + offs, mask=mask, other=0.0)
        x_norm = ((x_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * nw.to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(out_norm_ptr + t * stride_ot + offs, x_norm, mask=mask)

        if HAS_SHORTCUT:
            xs_bf16 = xs_sum.to(tl.bfloat16)
            xs_f32 = tl.where(mask, xs_bf16.to(tl.float32), 0.0)
            s_mean_sq = tl.sum(xs_f32 * xs_f32, axis=0) * (1.0 / H)
            s_inv_rms = tl.rsqrt(s_mean_sq + eps)
            snw = tl.load(short_norm_w_ptr + offs, mask=mask, other=0.0)
            xs_norm = ((xs_f32 * s_inv_rms).to(tl.bfloat16).to(tl.float32) * snw.to(tl.float32)).to(
                tl.bfloat16
            )
            tl.store(out_short_norm_ptr + t * stride_sht + offs, xs_norm, mask=mask)

    @triton.jit
    def _wide_read_rmsnorm_kernel(
        streams_ptr,
        read_w_ptr,
        norm_w_ptr,
        out_norm_ptr,
        out_raw_ptr,
        short_read_w_ptr,
        short_norm_w_ptr,
        out_short_norm_ptr,
        stride_st,
        stride_ss,
        stride_ot,
        stride_rt,
        stride_sht,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        RETURN_RAW: tl.constexpr,
        HAS_SHORTCUT: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        r0 = tl.load(read_w_ptr + 0).to(tl.float32)
        r1 = tl.load(read_w_ptr + 1).to(tl.float32)
        r2 = tl.load(read_w_ptr + 2).to(tl.float32)
        if HAS_SHORTCUT:
            sr0 = tl.load(short_read_w_ptr + 0).to(tl.float32)
            sr1 = tl.load(short_read_w_ptr + 1).to(tl.float32)
            sr2 = tl.load(short_read_w_ptr + 2).to(tl.float32)

        s_base = streams_ptr + t * stride_st + offs

        s0 = tl.load(s_base, mask=mask, other=0.0).to(tl.float32)
        x_sum = s0 * r0
        if HAS_SHORTCUT:
            xs_sum = s0 * sr0

        s1 = tl.load(s_base + stride_ss, mask=mask, other=0.0).to(tl.float32)
        x_sum = x_sum + s1 * r1
        if HAS_SHORTCUT:
            xs_sum = xs_sum + s1 * sr1

        s2 = tl.load(s_base + 2 * stride_ss, mask=mask, other=0.0).to(tl.float32)
        x_sum = x_sum + s2 * r2
        if HAS_SHORTCUT:
            xs_sum = xs_sum + s2 * sr2

        x_bf16 = x_sum.to(tl.bfloat16)
        if RETURN_RAW:
            tl.store(out_raw_ptr + t * stride_rt + offs, x_bf16, mask=mask)

        x_f32 = tl.where(mask, x_bf16.to(tl.float32), 0.0)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(mean_sq + eps)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0)
        x_norm = ((x_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * nw.to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(out_norm_ptr + t * stride_ot + offs, x_norm, mask=mask)

        if HAS_SHORTCUT:
            xs_bf16 = xs_sum.to(tl.bfloat16)
            xs_f32 = tl.where(mask, xs_bf16.to(tl.float32), 0.0)
            s_mean_sq = tl.sum(xs_f32 * xs_f32, axis=0) * (1.0 / H)
            s_inv_rms = tl.rsqrt(s_mean_sq + eps)
            snw = tl.load(short_norm_w_ptr + offs, mask=mask, other=0.0)
            xs_norm = ((xs_f32 * s_inv_rms).to(tl.bfloat16).to(tl.float32) * snw.to(tl.float32)).to(
                tl.bfloat16
            )
            tl.store(out_short_norm_ptr + t * stride_sht + offs, xs_norm, mask=mask)

    @triton.jit
    def _add_pick_rmsnorm_kernel(
        x_ptr,
        attn_out_ptr,
        pick_rows_ptr,
        norm_w_ptr,
        out_sum_ptr,
        out_norm_ptr,
        stride_xt,
        stride_at,
        stride_st,
        stride_nt,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_PICK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if USE_PICK:
            src = tl.load(pick_rows_ptr + row).to(tl.int64)
        else:
            src = row
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        x_val = tl.load(x_ptr + src * stride_xt + offs, mask=mask, other=0.0)
        a_val = tl.load(attn_out_ptr + src * stride_at + offs, mask=mask, other=0.0)
        # BF16 residual add matching ``x = x + attn_out`` before index_select + RMSNorm.
        sum_bf16 = (x_val.to(tl.float32) + a_val.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_sum_ptr + row * stride_st + offs, sum_bf16, mask=mask)

        sum_f32 = tl.where(mask, sum_bf16.to(tl.float32), 0.0)
        mean_sq = tl.sum(sum_f32 * sum_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(mean_sq + eps)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0)
        norm_bf16 = ((sum_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * nw.to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(out_norm_ptr + row * stride_nt + offs, norm_bf16, mask=mask)


def _factor3_view(t: torch.Tensor) -> torch.Tensor:
    """Zero-launch 1-D contiguous view of a precomputed 3-element FP32 wide-res factor."""
    if t.dtype == torch.float32 and t.numel() == 3 and t.is_contiguous():
        return t.view(3)
    return t.reshape(3).contiguous()


def _can_use_triton_wide(tensor: torch.Tensor, num_streams: int, hidden_size: int) -> bool:
    return (
        _HAS_TRITON
        and tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and tensor.stride(-1) == 1
        and num_streams == 3
        and hidden_size > 0
        and hidden_size <= 8192
    )


def fast_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-launch RMSNorm on CUDA (``flashinfer.norm.rmsnorm``) with exact CPU fallback."""
    if x.shape[0] == 0:
        return x.new_empty(x.shape)
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        fi_rmsnorm = _get_flashinfer_rmsnorm()
        if fi_rmsnorm is not None:
            x_in = x if x.is_contiguous() else x.contiguous()
            w_in = weight if weight.is_contiguous() else weight.contiguous()
            return fi_rmsnorm(x_in, w_in, eps=float(eps))
    return _ref_rms_norm(x, weight, eps)


def fused_wide_init_and_read_rmsnorm(
    hidden: torch.Tensor,
    num_streams: int,
    read_w: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    *,
    short_read_w: torch.Tensor | None = None,
    short_norm_w: torch.Tensor | None = None,
    return_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Initialize ``streams [T, S, H]`` FP32 from ``hidden`` and compute block-0 read+RMSNorm.

    Returns ``(streams, x_norm, x_raw_or_None, x_short_norm_or_None)``.
    """
    rows, hidden_size = hidden.shape
    has_shortcut = short_read_w is not None and short_norm_w is not None
    if rows == 0:
        empty_streams = hidden.new_empty((0, num_streams, hidden_size), dtype=torch.float32)
        empty_x = hidden.new_empty((0, hidden_size))
        return (
            empty_streams,
            empty_x,
            empty_x if return_raw else None,
            empty_x if has_shortcut else None,
        )

    if (
        _can_use_triton_wide(hidden, num_streams, hidden_size)
        and norm_w.dtype == torch.bfloat16
        and (not has_shortcut or short_norm_w.dtype == torch.bfloat16)
    ):
        streams = torch.empty((rows, 3, hidden_size), dtype=torch.float32, device=hidden.device)
        out_norm = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=hidden.device)
        out_raw = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=hidden.device)
            if return_raw
            else out_norm
        )
        out_short = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=hidden.device)
            if has_shortcut
            else out_norm
        )
        rw = _factor3_view(read_w)
        srw = _factor3_view(short_read_w) if has_shortcut else rw
        snw = (
            (short_norm_w if short_norm_w.is_contiguous() else short_norm_w.contiguous())
            if has_shortcut
            else (norm_w if norm_w.is_contiguous() else norm_w.contiguous())
        )
        nw = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        if _sm103_wideres_bf16_v2_enabled() and _launch_sm103_wideres_v2(
            streams=streams,
            update_a=hidden,
            update_b=None,
            write_w=rw,
            retain_w=rw,
            next_read_w=rw,
            next_norm_w=nw,
            out_norm=out_norm,
            out_fp8=out_norm,
            out_sf=out_norm,
            out_raw=out_raw,
            short_read_w=srw,
            short_norm_w=snw,
            out_short=out_short,
            eps=float(eps),
            init_mode=True,
            two_add=False,
            write_streams=True,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            store_bf16=True,
            emit_mxfp8=False,
        ):
            return (
                streams,
                out_norm,
                out_raw if return_raw else None,
                out_short if has_shortcut else None,
            )
        block_h, num_warps = _select_block_h(hidden_size)
        _wide_init_read_rmsnorm_kernel[(rows,)](
            hidden,
            streams,
            rw,
            nw,
            out_norm,
            out_raw,
            srw,
            snw,
            out_short,
            hidden.stride(0),
            streams.stride(0),
            streams.stride(1),
            out_norm.stride(0),
            out_raw.stride(0),
            out_short.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            RETURN_RAW=return_raw,
            HAS_SHORTCUT=has_shortcut,
            num_warps=num_warps,
        )
        return (
            streams,
            out_norm,
            out_raw if return_raw else None,
            out_short if has_shortcut else None,
        )

    streams = hidden.float().unsqueeze(1).expand(-1, num_streams, -1).contiguous()
    x_raw = _ref_wide_read(streams, read_w, out_dtype=hidden.dtype)
    x_norm = _ref_rms_norm(x_raw, norm_w, eps)
    x_short_norm = (
        _ref_rms_norm(
            _ref_wide_read(streams, short_read_w, out_dtype=hidden.dtype), short_norm_w, eps
        )
        if has_shortcut
        else None
    )
    return streams, x_norm, (x_raw if return_raw else None), x_short_norm


def fused_wide_write_and_read_rmsnorm(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
    next_read_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    eps: float,
    *,
    short_read_w: torch.Tensor | None = None,
    short_norm_w: torch.Tensor | None = None,
    return_raw: bool = False,
    write_streams: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Update ``streams`` (in-place on CUDA when ``write_streams=True``) and fuse next read+RMSNorm.

    Returns ``(streams, x_next_norm, x_next_raw_or_None, x_short_norm_or_None)``.
    """
    rows, num_streams, hidden_size = streams.shape
    has_shortcut = short_read_w is not None and short_norm_w is not None
    if rows == 0:
        empty_x = update.new_empty((0, hidden_size))
        return (
            streams,
            empty_x,
            empty_x if return_raw else None,
            empty_x if has_shortcut else None,
        )

    if (
        _can_use_triton_wide(update, num_streams, hidden_size)
        and streams.is_cuda
        and streams.dtype == torch.float32
        and streams.stride(2) == 1
        and next_norm_w.dtype == torch.bfloat16
        and (not has_shortcut or short_norm_w.dtype == torch.bfloat16)
    ):
        out_norm = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
        out_raw = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
            if return_raw
            else out_norm
        )
        out_short = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
            if has_shortcut
            else out_norm
        )
        ww = _factor3_view(write_w)
        retw = _factor3_view(retain_w)
        nrw = _factor3_view(next_read_w)
        nw = next_norm_w if next_norm_w.is_contiguous() else next_norm_w.contiguous()
        srw = _factor3_view(short_read_w) if has_shortcut else nrw
        snw = (
            (short_norm_w if short_norm_w.is_contiguous() else short_norm_w.contiguous())
            if has_shortcut
            else nw
        )
        if _sm103_wideres_bf16_v2_enabled() and _launch_sm103_wideres_v2(
            streams=streams,
            update_a=update,
            update_b=None,
            write_w=ww,
            retain_w=retw,
            next_read_w=nrw,
            next_norm_w=nw,
            out_norm=out_norm,
            out_fp8=out_norm,
            out_sf=out_norm,
            out_raw=out_raw,
            short_read_w=srw,
            short_norm_w=snw,
            out_short=out_short,
            eps=float(eps),
            init_mode=False,
            two_add=False,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            store_bf16=True,
            emit_mxfp8=False,
        ):
            return (
                streams,
                out_norm,
                out_raw if return_raw else None,
                out_short if has_shortcut else None,
            )
        block_h, num_warps = _select_block_h(hidden_size)
        _wide_write_read_rmsnorm_kernel[(rows,)](
            streams,
            update,
            ww,
            retw,
            nrw,
            nw,
            out_norm,
            out_raw,
            srw,
            snw,
            out_short,
            streams.stride(0),
            streams.stride(1),
            update.stride(0),
            out_norm.stride(0),
            out_raw.stride(0),
            out_short.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            WRITE_STREAMS=write_streams,
            RETURN_RAW=return_raw,
            HAS_SHORTCUT=has_shortcut,
            num_warps=num_warps,
        )
        return (
            streams,
            out_norm,
            out_raw if return_raw else None,
            out_short if has_shortcut else None,
        )

    updated = _ref_wide_write(streams, update, write_w, retain_w)
    if write_streams:
        streams = updated
    x_raw = _ref_wide_read(updated, next_read_w, out_dtype=update.dtype)
    x_norm = _ref_rms_norm(x_raw, next_norm_w, eps)
    x_short_norm = (
        _ref_rms_norm(
            _ref_wide_read(updated, short_read_w, out_dtype=update.dtype), short_norm_w, eps
        )
        if has_shortcut
        else None
    )
    return streams, x_norm, (x_raw if return_raw else None), x_short_norm


def fused_wide_write_and_read_rmsnorm_2add(
    streams: torch.Tensor,
    update_a: torch.Tensor,
    update_b: torch.Tensor,
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
    next_read_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    eps: float,
    *,
    short_read_w: torch.Tensor | None = None,
    short_norm_w: torch.Tensor | None = None,
    return_raw: bool = False,
    write_streams: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fuse ``update = update_a + update_b`` directly into wide-residual write + next read + RMSNorm.

    Eliminates standalone ``routed_out + shared_out`` launches at all 36 MoE join boundaries while
    matching ``fused_wide_write_and_read_rmsnorm(streams, update_a + update_b, ...)`` bit-for-bit.
    """
    rows, num_streams, hidden_size = streams.shape
    has_shortcut = short_read_w is not None and short_norm_w is not None
    if rows == 0:
        empty_x = update_a.new_empty((0, hidden_size))
        return (
            streams,
            empty_x,
            empty_x if return_raw else None,
            empty_x if has_shortcut else None,
        )

    if (
        _can_use_triton_wide(update_a, num_streams, hidden_size)
        and _can_use_triton_wide(update_b, num_streams, hidden_size)
        and streams.is_cuda
        and streams.dtype == torch.float32
        and streams.stride(2) == 1
        and next_norm_w.dtype == torch.bfloat16
        and (not has_shortcut or short_norm_w.dtype == torch.bfloat16)
    ):
        out_norm = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
        out_raw = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
            if return_raw
            else out_norm
        )
        out_short = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
            if has_shortcut
            else out_norm
        )
        ww = _factor3_view(write_w)
        retw = _factor3_view(retain_w)
        nrw = _factor3_view(next_read_w)
        nw = next_norm_w if next_norm_w.is_contiguous() else next_norm_w.contiguous()
        srw = _factor3_view(short_read_w) if has_shortcut else nrw
        snw = (
            (short_norm_w if short_norm_w.is_contiguous() else short_norm_w.contiguous())
            if has_shortcut
            else nw
        )
        if _sm103_wideres_bf16_v2_enabled() and _launch_sm103_wideres_v2(
            streams=streams,
            update_a=update_a,
            update_b=update_b,
            write_w=ww,
            retain_w=retw,
            next_read_w=nrw,
            next_norm_w=nw,
            out_norm=out_norm,
            out_fp8=out_norm,
            out_sf=out_norm,
            out_raw=out_raw,
            short_read_w=srw,
            short_norm_w=snw,
            out_short=out_short,
            eps=float(eps),
            init_mode=False,
            two_add=True,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            store_bf16=True,
            emit_mxfp8=False,
        ):
            return (
                streams,
                out_norm,
                out_raw if return_raw else None,
                out_short if has_shortcut else None,
            )
        block_h, num_warps = _select_block_h(hidden_size)
        _wide_write_read_rmsnorm_2add_kernel[(rows,)](
            streams,
            update_a,
            update_b,
            ww,
            retw,
            nrw,
            nw,
            out_norm,
            out_raw,
            srw,
            snw,
            out_short,
            streams.stride(0),
            streams.stride(1),
            update_a.stride(0),
            update_b.stride(0),
            out_norm.stride(0),
            out_raw.stride(0),
            out_short.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            WRITE_STREAMS=write_streams,
            RETURN_RAW=return_raw,
            HAS_SHORTCUT=has_shortcut,
            num_warps=num_warps,
        )
        return (
            streams,
            out_norm,
            out_raw if return_raw else None,
            out_short if has_shortcut else None,
        )

    return fused_wide_write_and_read_rmsnorm(
        streams,
        update_a + update_b,
        write_w,
        retain_w,
        next_read_w,
        next_norm_w,
        eps,
        short_read_w=short_read_w,
        short_norm_w=short_norm_w,
        return_raw=return_raw,
        write_streams=write_streams,
    )


def fused_wide_read_rmsnorm(
    streams: torch.Tensor,
    read_w: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    return_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Standalone fused 3-stream FP32 wide read + RMSNorm."""
    rows, num_streams, hidden_size = streams.shape
    if rows == 0:
        empty_x = streams.new_empty((0, hidden_size), dtype=out_dtype)
        return empty_x, (empty_x if return_raw else None)

    if (
        _HAS_TRITON
        and streams.is_cuda
        and streams.dtype == torch.float32
        and streams.stride(2) == 1
        and out_dtype == torch.bfloat16
        and norm_w.dtype == torch.bfloat16
        and num_streams == 3
        and hidden_size <= 8192
    ):
        out_norm = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
        out_raw = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
            if return_raw
            else out_norm
        )
        rw = _factor3_view(read_w)
        nw = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        if _sm103_dep_wideres_decode_v2_enabled() and _launch_sm103_wideres_v2(
            streams=streams,
            update_a=out_norm,
            update_b=None,
            write_w=rw,
            retain_w=rw,
            next_read_w=rw,
            next_norm_w=nw,
            out_norm=out_norm,
            out_fp8=out_norm,
            out_sf=out_norm,
            out_raw=out_raw,
            short_read_w=rw,
            short_norm_w=nw,
            out_short=out_norm,
            eps=float(eps),
            init_mode=False,
            two_add=False,
            write_streams=False,
            return_raw=return_raw,
            has_shortcut=False,
            store_bf16=True,
            emit_mxfp8=False,
            read_only=True,
        ):
            return out_norm, (out_raw if return_raw else None)
        block_h, num_warps = _select_block_h(hidden_size)
        _wide_read_rmsnorm_kernel[(rows,)](
            streams,
            rw,
            nw,
            out_norm,
            out_raw,
            rw,
            nw,
            out_norm,
            streams.stride(0),
            streams.stride(1),
            out_norm.stride(0),
            out_raw.stride(0),
            out_norm.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            RETURN_RAW=return_raw,
            HAS_SHORTCUT=False,
            num_warps=num_warps,
        )
        return out_norm, (out_raw if return_raw else None)

    x_raw = _ref_wide_read(streams, read_w, out_dtype=out_dtype)
    x_norm = _ref_rms_norm(x_raw, norm_w, eps)
    return x_norm, (x_raw if return_raw else None)


def fused_wide_dual_read_rmsnorm(
    streams: torch.Tensor,
    read_w: torch.Tensor,
    norm_w: torch.Tensor,
    short_read_w: torch.Tensor,
    short_norm_w: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    return_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Standalone fused dual read + RMSNorm reading ``streams`` once for mixer + shortcut MoE."""
    rows, num_streams, hidden_size = streams.shape
    if rows == 0:
        empty_x = streams.new_empty((0, hidden_size), dtype=out_dtype)
        return empty_x, (empty_x if return_raw else None), empty_x

    if (
        _HAS_TRITON
        and streams.is_cuda
        and streams.dtype == torch.float32
        and streams.stride(2) == 1
        and out_dtype == torch.bfloat16
        and norm_w.dtype == torch.bfloat16
        and short_norm_w.dtype == torch.bfloat16
        and num_streams == 3
        and hidden_size <= 8192
    ):
        out_norm = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
        out_raw = (
            torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
            if return_raw
            else out_norm
        )
        out_short = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=streams.device)
        rw = _factor3_view(read_w)
        srw = _factor3_view(short_read_w)
        nw = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        snw = short_norm_w if short_norm_w.is_contiguous() else short_norm_w.contiguous()
        if _sm103_dep_wideres_decode_v2_enabled() and _launch_sm103_wideres_v2(
            streams=streams,
            update_a=out_norm,
            update_b=None,
            write_w=rw,
            retain_w=rw,
            next_read_w=rw,
            next_norm_w=nw,
            out_norm=out_norm,
            out_fp8=out_norm,
            out_sf=out_norm,
            out_raw=out_raw,
            short_read_w=srw,
            short_norm_w=snw,
            out_short=out_short,
            eps=float(eps),
            init_mode=False,
            two_add=False,
            write_streams=False,
            return_raw=return_raw,
            has_shortcut=True,
            store_bf16=True,
            emit_mxfp8=False,
            read_only=True,
        ):
            return out_norm, (out_raw if return_raw else None), out_short
        block_h, num_warps = _select_block_h(hidden_size)
        _wide_read_rmsnorm_kernel[(rows,)](
            streams,
            rw,
            nw,
            out_norm,
            out_raw,
            srw,
            snw,
            out_short,
            streams.stride(0),
            streams.stride(1),
            out_norm.stride(0),
            out_raw.stride(0),
            out_short.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            RETURN_RAW=return_raw,
            HAS_SHORTCUT=True,
            num_warps=num_warps,
        )
        return out_norm, (out_raw if return_raw else None), out_short

    x_raw = _ref_wide_read(streams, read_w, out_dtype=out_dtype)
    x_norm = _ref_rms_norm(x_raw, norm_w, eps)
    x_short = _ref_rms_norm(
        _ref_wide_read(streams, short_read_w, out_dtype=out_dtype), short_norm_w, eps
    )
    return x_norm, (x_raw if return_raw else None), x_short


def fused_add_pick_rmsnorm(
    x: torch.Tensor,
    attn_out: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    *,
    pick_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``x_picked = (x + attn_out)[pick_rows]`` and ``rms_norm(x_picked, norm_w, eps)``."""
    out_rows = int(pick_rows.shape[0]) if pick_rows is not None else int(x.shape[0])
    hidden_size = int(x.shape[-1])
    if out_rows == 0:
        empty = x.new_empty((0, hidden_size))
        return empty, empty

    if (
        _HAS_TRITON
        and x.is_cuda
        and attn_out.is_cuda
        and x.dtype == torch.bfloat16
        and attn_out.dtype == torch.bfloat16
        and norm_w.dtype == torch.bfloat16
        and x.stride(1) == 1
        and attn_out.stride(1) == 1
        and hidden_size <= 8192
    ):
        out_sum = torch.empty((out_rows, hidden_size), dtype=torch.bfloat16, device=x.device)
        out_norm = torch.empty((out_rows, hidden_size), dtype=torch.bfloat16, device=x.device)
        use_pick = pick_rows is not None
        pick_arg = pick_rows.contiguous() if use_pick else out_sum
        nw = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        block_h, num_warps = _select_block_h(hidden_size)
        _add_pick_rmsnorm_kernel[(out_rows,)](
            x,
            attn_out,
            pick_arg,
            nw,
            out_sum,
            out_norm,
            x.stride(0),
            attn_out.stride(0),
            out_sum.stride(0),
            out_norm.stride(0),
            float(eps),
            H=hidden_size,
            BLOCK_H=block_h,
            USE_PICK=use_pick,
            num_warps=num_warps,
        )
        return out_sum, out_norm

    summed = x + attn_out
    if pick_rows is not None:
        summed = summed.index_select(0, pick_rows)
    return summed, fast_rmsnorm(summed, norm_w, eps)
