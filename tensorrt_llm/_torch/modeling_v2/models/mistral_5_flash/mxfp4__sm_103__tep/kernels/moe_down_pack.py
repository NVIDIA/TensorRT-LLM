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
"""Fused TEP activation-pack kernel for SM103 K-sharded ``fc2_latent`` + ``shared_down``.

Fuses:
  1. ``clamped_relu2(shared_up_raw, clamp_value)`` -> ``moe_down_in[:, :K_shared]``
  2. ``rms_norm(routed_latent, fc2_norm, eps)[:, latent_start:latent_end]``
     -> ``moe_down_in[:, K_shared : K_shared + K_latent_shard]``

into a single GPU launch with zero temporary intermediate buffers, feeding the single
concatenated down-projection GEMM ``moe_down_in @ [shared_down, fc2_latent_shard].T``.

Triton 3.9+ compliance: every ``@triton.jit`` kernel receives all constants via explicit
``tl.constexpr`` arguments (zero module-global references).
"""

from __future__ import annotations

import torch

from ...sm103_common.layer_views import clamped_relu2 as _ref_clamped_relu2
from ...sm103_common.layer_views import rms_norm as _ref_rms_norm

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _select_block_size(width: int) -> tuple[int, int]:
    """Return ``(BLOCK, num_warps)`` power-of-two sizing for single-CTA row processing."""
    assert triton is not None
    block = max(64, triton.next_power_of_2(width))
    if block <= 256:
        return block, 4
    if block <= 2048:
        return block, 8
    return block, 16


if _HAS_TRITON:

    @triton.jit
    def _fused_shared_act_and_routed_norm_shard_kernel(
        shared_up_raw_ptr,
        routed_latent_ptr,
        fc2_norm_w_ptr,
        out_ptr,
        stride_sut,
        stride_rlt,
        stride_ot,
        clamp_value,
        inv_clamp_value,
        eps,
        K_SHARED: tl.constexpr,
        L_FULL: tl.constexpr,
        L_START: tl.constexpr,
        L_SHARD: tl.constexpr,
        BLOCK_SHARED: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """One CTA per token: write clamped_relu2(shared_up_raw) + fc2_norm(routed_latent)[shard]."""
        t = tl.program_id(0).to(tl.int64)
        out_row = out_ptr + t * stride_ot

        # Part 1: clamped_relu2(shared_up_raw) matching Mistral 5 Flash BF16 rounding.
        s_offs = tl.arange(0, BLOCK_SHARED)
        s_mask = s_offs < K_SHARED
        raw = tl.load(shared_up_raw_ptr + t * stride_sut + s_offs, mask=s_mask, other=0.0).to(
            tl.float32
        )
        z = raw * inv_clamp_value
        # Exact tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z)) for z > 0 (overflow-free for any z > 0).
        # For z <= 0, clamped <= 0 so relu(clamped) == 0.
        pos = z > 0.0
        z_pos = tl.where(pos, z, 0.0)
        e_neg2z = tl.exp(-2.0 * z_pos)
        tanh_pos = (1.0 - e_neg2z) / (1.0 + e_neg2z)
        clamped_bf16 = tl.where(pos, clamp_value * tanh_pos, 0.0).to(tl.bfloat16)
        act_sq = (clamped_bf16 * clamped_bf16).to(tl.bfloat16)
        tl.store(out_row + s_offs, act_sq, mask=s_mask)

        # Part 2: full-width RMSNorm on routed_latent [L_FULL] (supports strided views from
        # fused 7168-wide AR without copying), then store only this TP rank's [L_START:L_START+L_SHARD].
        l_offs = tl.arange(0, BLOCK_L)
        l_mask = l_offs < L_FULL
        rl_bf16 = tl.load(routed_latent_ptr + t * stride_rlt + l_offs, mask=l_mask, other=0.0)
        rl_f32 = tl.where(l_mask, rl_bf16.to(tl.float32), 0.0)
        mean_sq = tl.sum(rl_f32 * rl_f32, axis=0) * (1.0 / L_FULL)
        inv_rms = tl.rsqrt(mean_sq + eps)

        shard_mask = (l_offs >= L_START) & (l_offs < (L_START + L_SHARD))
        nw = tl.load(fc2_norm_w_ptr + l_offs, mask=shard_mask, other=0.0)
        normed = ((rl_f32 * inv_rms).to(tl.bfloat16).to(tl.float32) * nw.to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(out_row + K_SHARED + (l_offs - L_START), normed, mask=shard_mask)

    @triton.jit
    def _clamped_relu2_into_prefix_kernel(
        shared_up_raw_ptr,
        out_ptr,
        stride_sut,
        stride_ot,
        clamp_value,
        inv_clamp_value,
        K_SHARED: tl.constexpr,
        BLOCK_SHARED: tl.constexpr,
    ):
        """One CTA per token: write clamped_relu2(shared_up_raw) into ``out[:, :K_SHARED]``."""
        t = tl.program_id(0).to(tl.int64)
        s_offs = tl.arange(0, BLOCK_SHARED)
        s_mask = s_offs < K_SHARED
        raw = tl.load(shared_up_raw_ptr + t * stride_sut + s_offs, mask=s_mask, other=0.0).to(
            tl.float32
        )
        z = raw * inv_clamp_value
        pos = z > 0.0
        z_pos = tl.where(pos, z, 0.0)
        e_neg2z = tl.exp(-2.0 * z_pos)
        tanh_pos = (1.0 - e_neg2z) / (1.0 + e_neg2z)
        clamped_bf16 = tl.where(pos, clamp_value * tanh_pos, 0.0).to(tl.bfloat16)
        act_sq = (clamped_bf16 * clamped_bf16).to(tl.bfloat16)
        tl.store(out_ptr + t * stride_ot + s_offs, act_sq, mask=s_mask)

    @triton.jit
    def _pack_two_bf16_kernel(
        left_ptr,
        right_ptr,
        out_ptr,
        stride_lt,
        stride_rt,
        stride_ot,
        W_LEFT: tl.constexpr,
        W_RIGHT: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        """Copy ``left [T, W_LEFT]`` and ``right [T, W_RIGHT]`` into ``out [T, W_LEFT + W_RIGHT]``."""
        t = tl.program_id(0).to(tl.int64)
        col_tile = tl.program_id(1).to(tl.int64) * BLOCK_COLS
        offs = col_tile + tl.arange(0, BLOCK_COLS)
        total_w = W_LEFT + W_RIGHT
        in_left = offs < W_LEFT
        in_right = (offs >= W_LEFT) & (offs < total_w)

        left_val = tl.load(left_ptr + t * stride_lt + offs, mask=in_left, other=0.0)
        right_val = tl.load(right_ptr + t * stride_rt + (offs - W_LEFT), mask=in_right, other=0.0)
        val = tl.where(in_left, left_val, right_val)
        tl.store(out_ptr + t * stride_ot + offs, val, mask=offs < total_w)


def pack_fused_ar_buffer(
    mix_partial: torch.Tensor,
    routed_latent_partial: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack ``mix_partial [T, H]`` and ``routed_latent_partial [T, L]`` into ``[T, H + L]``."""
    rows, w_left = mix_partial.shape
    w_right = routed_latent_partial.shape[1]
    if routed_latent_partial.shape[0] != rows:
        raise ValueError(
            f"Row count mismatch in fused AR pack: {rows} vs {routed_latent_partial.shape[0]}"
        )
    if rows == 0:
        if out is not None:
            return out
        return mix_partial.new_empty((0, w_left + w_right))

    if (
        _HAS_TRITON
        and mix_partial.is_cuda
        and routed_latent_partial.is_cuda
        and mix_partial.dtype == torch.bfloat16
        and routed_latent_partial.dtype == torch.bfloat16
        and mix_partial.stride(1) == 1
        and routed_latent_partial.stride(1) == 1
        and (out is None or (out.is_cuda and out.dtype == torch.bfloat16 and out.is_contiguous()))
    ):
        packed = (
            out
            if out is not None
            else torch.empty(
                (rows, w_left + w_right), dtype=torch.bfloat16, device=mix_partial.device
            )
        )
        block_cols = 1024
        grid = (rows, triton.cdiv(w_left + w_right, block_cols))
        _pack_two_bf16_kernel[grid](
            mix_partial,
            routed_latent_partial,
            packed,
            mix_partial.stride(0),
            routed_latent_partial.stride(0),
            packed.stride(0),
            W_LEFT=w_left,
            W_RIGHT=w_right,
            BLOCK_COLS=block_cols,
            num_warps=8,
        )
        return packed

    if out is not None:
        out[:, :w_left].copy_(mix_partial)
        out[:, w_left:].copy_(routed_latent_partial)
        return out
    return torch.cat((mix_partial, routed_latent_partial), dim=-1)


def fused_shared_act_and_routed_norm_shard(
    shared_up_raw: torch.Tensor,
    routed_latent: torch.Tensor,
    fc2_norm_w: torch.Tensor,
    *,
    eps: float,
    clamp_value: float,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Compute ``cat([clamped_relu2(shared_up_raw), rms_norm(routed_latent, fc2_norm_w)[:, shard]])``.

    Returns a contiguous ``[T, K_shared + L // tp_size]`` tensor matching the K-sharded
    ``[shared_down, fc2_latent_shard]`` concatenated down-projection weight.
    """
    rows, k_shared = shared_up_raw.shape
    l_full = routed_latent.shape[1]
    if routed_latent.shape[0] != rows:
        raise ValueError(
            f"Token count mismatch: shared_up_raw={rows} vs routed_latent={routed_latent.shape[0]}"
        )
    if tp_size <= 0 or l_full % tp_size != 0:
        raise ValueError(f"routed_latent dim ({l_full}) must be divisible by tp_size ({tp_size})")
    l_shard = l_full // tp_size
    l_start = tp_rank * l_shard
    if rows == 0:
        return shared_up_raw.new_empty((0, k_shared + l_shard))

    if (
        _HAS_TRITON
        and shared_up_raw.is_cuda
        and routed_latent.is_cuda
        and fc2_norm_w.is_cuda
        and shared_up_raw.dtype == torch.bfloat16
        and routed_latent.dtype == torch.bfloat16
        and fc2_norm_w.dtype == torch.bfloat16
        and shared_up_raw.stride(1) == 1
        and routed_latent.stride(1) == 1
        and k_shared <= 8192
        and l_full <= 4096
    ):
        out = torch.empty(
            (rows, k_shared + l_shard), dtype=torch.bfloat16, device=shared_up_raw.device
        )
        nw = fc2_norm_w if fc2_norm_w.is_contiguous() else fc2_norm_w.contiguous()
        block_shared, warps_s = _select_block_size(k_shared)
        block_l, warps_l = _select_block_size(l_full)
        num_warps = max(warps_s, warps_l)
        _fused_shared_act_and_routed_norm_shard_kernel[(rows,)](
            shared_up_raw,
            routed_latent,
            nw,
            out,
            shared_up_raw.stride(0),
            routed_latent.stride(0),
            out.stride(0),
            float(clamp_value),
            1.0 / float(clamp_value),
            float(eps),
            K_SHARED=k_shared,
            L_FULL=l_full,
            L_START=l_start,
            L_SHARD=l_shard,
            BLOCK_SHARED=block_shared,
            BLOCK_L=block_l,
            num_warps=num_warps,
        )
        return out

    shared_up = _ref_clamped_relu2(shared_up_raw, clamp_value=clamp_value)
    routed_normed = _ref_rms_norm(routed_latent, fc2_norm_w, eps)
    routed_shard = routed_normed[:, l_start : l_start + l_shard]
    return torch.cat((shared_up, routed_shard), dim=-1)


def clamped_relu2_into_prefix(
    shared_up_raw: torch.Tensor,
    out: torch.Tensor,
    *,
    clamp_value: float,
) -> torch.Tensor:
    """Write ``clamped_relu2(shared_up_raw)`` directly into ``out[:, :shared_up_raw.shape[1]]``.

    Used by SM103 7168-wide Lamport finish where ``ml5_lamport_wide_res_finish`` has already
    written ``routed_normed_shard`` into ``out[:, K_shared:]``.
    """
    rows, k_shared = shared_up_raw.shape
    if out.shape[0] != rows or out.shape[1] < k_shared:
        raise ValueError(f"out shape {tuple(out.shape)} cannot receive prefix ({rows}, {k_shared})")
    if rows == 0:
        return out

    if (
        _HAS_TRITON
        and shared_up_raw.is_cuda
        and out.is_cuda
        and shared_up_raw.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and shared_up_raw.stride(1) == 1
        and out.stride(1) == 1
        and k_shared <= 8192
    ):
        block_shared, num_warps = _select_block_size(k_shared)
        _clamped_relu2_into_prefix_kernel[(rows,)](
            shared_up_raw,
            out,
            shared_up_raw.stride(0),
            out.stride(0),
            float(clamp_value),
            1.0 / float(clamp_value),
            K_SHARED=k_shared,
            BLOCK_SHARED=block_shared,
            num_warps=num_warps,
        )
        return out

    out[:, :k_shared].copy_(_ref_clamped_relu2(shared_up_raw, clamp_value=clamp_value))
    return out


__all__ = [
    "clamped_relu2_into_prefix",
    "fused_shared_act_and_routed_norm_shard",
    "pack_fused_ar_buffer",
]
