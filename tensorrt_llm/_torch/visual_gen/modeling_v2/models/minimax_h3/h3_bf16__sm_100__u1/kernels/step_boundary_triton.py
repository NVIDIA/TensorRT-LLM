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

# Target-local kernel: fuses single-GPU u1 step-boundary FP32 Euler update, BF16 cast, and Block-0 AdaLN pack.

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""Fused Triton kernels for MiniMax-H3 step-boundary projections, checks, and T2VA layout.

Preserves exact FP32/TF32 projection math (matching ``torch.backends.cuda.matmul.allow_tf32``)
while eliminating intermediate FP32/BF16 buffers and multi-kernel reduction traversals at every
denoising step boundary:

1. ``h3_fused_proj_in_fp32_to_bf16``:
   Fuses FP32 ``proj_in`` / ``audio_proj_in`` GEMM + FP32 bias + BF16 register cast + direct write
   into a pre-allocated ``packed_hidden_states`` slice.
2. ``h3_fused_proj_out_bf16_to_fp32``:
   Reads BF16 ``packed_hidden_states`` directly, upcasts losslessly to FP32 in registers, computes
   FP32/TF32 ``proj_out`` / ``audio_proj_out`` GEMM + FP32 bias -> FP32 output, and optionally
   fuses the IEEE-754 ``isfinite`` + ``any_nonzero`` step-velocity check into the epilogue.
3. ``h3_check_velocity_triton``:
   Single-launch standalone IEEE-754 ``isfinite`` + ``any_nonzero`` check for video & audio.
4. ``h3_build_t2va_layout_gpu``, ``h3_fill_ts_and_adaln_t2va_gpu``:
   Single-launch GPU-native builders for T2VA FP64 ``position_ids``, ``token_tags``, modality
   indices, ``ts_idx``, and ``adaln_indices_i32``.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    IS_TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    IS_TRITON_AVAILABLE = False


# Bit masks for the fused int32 velocity check flags (2 bits per stream):
#   bit 0 (0x1): at least one non-finite (NaN or +/-Inf) element observed
#   bit 1 (0x2): at least one non-zero element observed
STEP_CHECK_NONFINITE_BIT = 1
STEP_CHECK_NONZERO_BIT = 2

# Certified static tile configurations for M > 512 video projections
# Tuple layout: (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)
_PROJ_IN_CONFIG = (128, 128, 32, 4, 2)  # v4_128x128_k32_w4_s2
_PROJ_OUT_CONFIG = (256, 128, 32, 8, 3)  # v23_256x128_k32_w8_s3


def _uses_tf32_matmul() -> bool:
    """Match PyTorch's active FP32 matmul precision policy (TF32 vs IEEE FP32)."""
    try:
        fp32_prec = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
        if isinstance(fp32_prec, str):
            if fp32_prec == "tf32":
                return True
            if fp32_prec == "ieee":
                return False
    except (AttributeError, RuntimeError):
        pass
    return bool(torch.backends.cuda.matmul.allow_tf32)


if IS_TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M"])
    def _h3_fused_proj_in_fp32_to_bf16_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_TF32: tl.constexpr,
        K_EVEN: tl.constexpr,
    ):
        """FP32/TF32 linear projection ``out = bf16(x @ w.T + b)`` with L2 M-group swizzle."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + (pid_in_group % group_size_m)
        pid_n = pid_in_group // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        x_row_ptrs = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
        w_row_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + offs_k
            k_offs_i64 = k_offs.to(tl.int64)[None, :]
            if K_EVEN:
                x_tile = tl.load(
                    x_row_ptrs + k_offs_i64 * stride_xk,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                w_tile = tl.load(
                    w_row_ptrs + k_offs_i64 * stride_wk,
                    mask=mask_n[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            else:
                mask_k = k_offs < K
                x_tile = tl.load(
                    x_row_ptrs + k_offs_i64 * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                w_tile = tl.load(
                    w_row_ptrs + k_offs_i64 * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            if USE_TF32:
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="tf32")
            else:
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")

        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        out_ptrs = (
            out_ptr
            + offs_m.to(tl.int64)[:, None] * stride_om
            + offs_n.to(tl.int64)[None, :] * stride_on
        )
        tl.store(
            out_ptrs,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit(do_not_specialize=["M", "cond_rows", "check_offset"])
    def _h3_fused_proj_out_bf16_to_fp32_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        check_ptr,
        M,
        N,
        K,
        cond_rows,
        check_offset,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_TF32: tl.constexpr,
        K_EVEN: tl.constexpr,
        DO_CHECK: tl.constexpr,
    ):
        """Fused BF16->FP32 upcast + FP32/TF32 linear projection + optional velocity check.

        Every BF16 value (7-bit mantissa) widens losslessly to FP32 and TF32 (10-bit mantissa),
        so reading BF16 directly from HBM produces identical GEMM operands to ``x.float() @ w.T``
        while cutting HBM traffic by 5x.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        x_row_ptrs = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
        w_row_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + offs_k
            k_offs_i64 = k_offs.to(tl.int64)[None, :]
            if K_EVEN:
                x_tile = tl.load(
                    x_row_ptrs + k_offs_i64 * stride_xk,
                    mask=mask_m[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                w_tile = tl.load(
                    w_row_ptrs + k_offs_i64 * stride_wk,
                    mask=mask_n[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            else:
                mask_k = k_offs < K
                x_tile = tl.load(
                    x_row_ptrs + k_offs_i64 * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                w_tile = tl.load(
                    w_row_ptrs + k_offs_i64 * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            if USE_TF32:
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="tf32")
            else:
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")

        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        out_mask = mask_m[:, None] & mask_n[None, :]
        out_ptrs = (
            out_ptr
            + offs_m.to(tl.int64)[:, None] * stride_om
            + offs_n.to(tl.int64)[None, :] * stride_on
        )
        tl.store(out_ptrs, acc, mask=out_mask)

        if DO_CHECK:
            check_mask = out_mask & (offs_m[:, None] >= cond_rows)
            bits_i32 = acc.to(tl.int32, bitcast=True)
            is_nonfinite = check_mask & ((bits_i32 & 0x7F800000) == 0x7F800000)
            is_nonzero = check_mask & ((bits_i32 & 0x7FFFFFFF) != 0)
            if BLOCK_M * BLOCK_N < 32768:
                # Pack both 1-bit counts into disjoint 15-bit fields for one cross-warp reduction.
                packed = is_nonfinite.to(tl.int32) | (is_nonzero.to(tl.int32) << 15)
                total = tl.sum(tl.sum(packed, axis=1), axis=0)
                any_nf = ((total & 0x7FFF) != 0).to(tl.int32)
                any_nz = (((total >> 15) & 0x7FFF) != 0).to(tl.int32)
            else:
                any_nf = tl.max(tl.max(is_nonfinite.to(tl.int32), axis=1), axis=0)
                any_nz = tl.max(tl.max(is_nonzero.to(tl.int32), axis=1), axis=0)
            flags = any_nf | (any_nz << 1)
            tl.atomic_or(check_ptr + check_offset, flags, mask=flags != 0)

    @triton.jit(do_not_specialize=["v_numel", "a_numel", "n_v_blocks", "check_offset"])
    def _h3_check_velocity_kernel(
        v_ptr,
        a_ptr,
        check_ptr,
        v_numel,
        a_numel,
        n_v_blocks,
        check_offset,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Single-launch IEEE-754 ``isfinite`` + ``any_nonzero`` check for both video & audio."""
        pid = tl.program_id(0)
        if pid < n_v_blocks:
            offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < v_numel
            vals = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out_flag_ptr = check_ptr + check_offset
        else:
            a_pid = pid - n_v_blocks
            offs = a_pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < a_numel
            vals = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out_flag_ptr = check_ptr + check_offset + 1

        bits_i32 = vals.to(tl.int32, bitcast=True)
        is_nonfinite = mask & ((bits_i32 & 0x7F800000) == 0x7F800000)
        is_nonzero = mask & ((bits_i32 & 0x7FFFFFFF) != 0)
        any_nf = tl.max(is_nonfinite.to(tl.int32), axis=0)
        any_nz = tl.max(is_nonzero.to(tl.int32), axis=0)
        flags = any_nf | (any_nz << 1)
        tl.atomic_or(out_flag_ptr, flags, mask=flags != 0)

    @triton.jit(
        do_not_specialize=["n_text", "n_audio_latents", "n_audio", "rows_per_frame", "seq_len"]
    )
    def _h3_build_t2va_layout_kernel(
        text_tags_ptr,
        frame_grid_ptr,
        temp_offsets_ptr,
        width_ends_ptr,
        pos_out_ptr,
        tags_out_ptr,
        txt_idx_out_ptr,
        aud_idx_out_ptr,
        vid_idx_out_ptr,
        n_text,
        n_audio_latents,
        n_audio,
        rows_per_frame,
        seq_len,
        BLOCK_S: tl.constexpr,
        ALL_TEXT_TAG_ONE: tl.constexpr,
    ):
        """Build exact FP64 T2VA ``position_ids``, ``token_tags``, and indices directly on GPU."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = offs < seq_len
        v_start = n_text + n_audio

        is_text = mask & (offs < n_text)
        is_audio = mask & (offs >= n_text) & (offs < v_start)
        is_video = mask & (offs >= v_start)

        if ALL_TEXT_TAG_ONE:
            t_tag = tl.full((BLOCK_S,), 1, dtype=tl.int64)
        else:
            t_tag = tl.load(text_tags_ptr + offs, mask=is_text, other=1).to(tl.int64)

        tag_audio = tl.full((BLOCK_S,), 2, dtype=tl.int64)
        tag_video = tl.full((BLOCK_S,), 0, dtype=tl.int64)
        tag = tl.where(is_text, t_tag, tl.where(is_audio, tag_audio, tag_video))
        tl.store(tags_out_ptr + offs, tag, mask=mask)

        offs_i64 = offs.to(tl.int64)
        a_pos = offs - n_text
        v_pos = offs - v_start
        tl.store(txt_idx_out_ptr + offs, offs_i64, mask=is_text)
        tl.store(aud_idx_out_ptr + a_pos, offs_i64, mask=is_audio)
        tl.store(vid_idx_out_ptr + v_pos, offs_i64, mask=is_video)

        # For T2VA, rotary_origin == float(n_text); exact int->fp64 avoids any H2D staging.
        rotary_origin = (tl.zeros((BLOCK_S,), dtype=tl.int64) + n_text).to(tl.float64)
        w_first = tl.load(width_ends_ptr).to(tl.float64)
        w_last = tl.load(width_ends_ptr + 1).to(tl.float64)
        zero_f64 = tl.full((BLOCK_S,), 0.0, dtype=tl.float64)

        a_latents_safe = tl.maximum(n_audio_latents, 1)
        a_safe = tl.where(is_audio, a_pos, 0)
        a_frame = a_safe % a_latents_safe
        a_t = rotary_origin + a_frame.to(tl.float64)
        a_w = tl.where(a_safe < n_audio_latents, w_first, w_last)

        rpf_safe = tl.maximum(rows_per_frame, 1)
        v_safe = tl.where(is_video, v_pos, 0)
        f_idx = v_safe // rpf_safe
        p_idx = (v_safe % rpf_safe).to(tl.int64)
        v_t_off = tl.load(temp_offsets_ptr + f_idx, mask=is_video, other=0.0).to(tl.float64)
        v_t = rotary_origin + v_t_off
        v_h = tl.load(frame_grid_ptr + p_idx * 2, mask=is_video, other=0.0).to(tl.float64)
        v_w = tl.load(frame_grid_ptr + p_idx * 2 + 1, mask=is_video, other=0.0).to(tl.float64)

        p0 = tl.where(is_text, offs.to(tl.float64), tl.where(is_audio, a_t, v_t))
        p1 = tl.where(is_video, v_h, zero_f64)
        p2 = tl.where(is_audio, a_w, tl.where(is_video, v_w, zero_f64))

        r64 = offs_i64 * 3
        tl.store(pos_out_ptr + r64, p0, mask=mask)
        tl.store(pos_out_ptr + r64 + 1, p1, mask=mask)
        tl.store(pos_out_ptr + r64 + 2, p2, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "n_text",
            "n_audio",
            "seq_len",
            "video_rank",
            "audio_rank",
            "modality_num",
        ]
    )
    def _h3_fill_ts_and_adaln_t2va_kernel(
        tags_ptr,
        ts_idx_out_ptr,
        adaln_out_ptr,
        n_text,
        n_audio,
        seq_len,
        video_rank,
        audio_rank,
        modality_num,
        BLOCK_S: tl.constexpr,
        TS_IS_I32: tl.constexpr,
    ):
        """Fused single-launch GPU fill of ``ts_idx`` (int32/int64) and ``adaln_i32`` (int32)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = offs < seq_len
        is_audio = (offs >= n_text) & (offs < n_text + n_audio)
        ts_i32 = tl.where(is_audio, audio_rank, video_rank).to(tl.int32)
        if TS_IS_I32:
            tl.store(ts_idx_out_ptr + offs, ts_i32, mask=mask)
        else:
            tl.store(ts_idx_out_ptr + offs, ts_i32.to(tl.int64), mask=mask)
        tag = tl.load(tags_ptr + offs, mask=mask, other=0).to(tl.int32)
        adaln = ts_i32 * modality_num + tag
        tl.store(adaln_out_ptr + offs, adaln, mask=mask)


def _select_proj_in_config(M: int, K: int, N: int) -> tuple[int, int, int, int, int]:
    """Deterministic static tile config keyed only on model constants (zero cold-shape tuning)."""
    if M <= 512:
        block_k = 32 if K >= 32 else 16
        block_n = 128 if N >= 128 else (64 if N >= 64 else 32)
        return 64, block_n, block_k, 4, 2
    block_m, block_n, block_k, num_warps, num_stages = _PROJ_IN_CONFIG
    if K < block_k:
        block_k = 32 if K >= 32 else 16
    if N < block_n:
        block_n = 128 if N >= 128 else (64 if N >= 64 else 32)
    if K <= block_k:
        num_stages = 2
    return block_m, block_n, block_k, num_warps, num_stages


def _select_proj_out_config(M: int, K: int, N: int) -> tuple[int, int, int, int, int]:
    """Deterministic static tile config covering all N output channels in one CTA when N <= 128."""
    if M <= 512:
        block_k = 64 if K >= 64 else (32 if K >= 32 else 16)
        block_n = 16 if N <= 16 else (32 if N <= 32 else (64 if N <= 64 else 128))
        return 16, block_n, block_k, 4, 4
    block_m, block_n, block_k, num_warps, num_stages = _PROJ_OUT_CONFIG
    if N <= 16:
        block_n = 16
    elif N <= 32:
        block_n = 32
    elif N <= 64:
        block_n = 64
    if K < block_k:
        block_k = 64 if K >= 64 else (32 if K >= 32 else 16)
    return block_m, block_n, block_k, num_warps, num_stages


def h3_fused_proj_in_fp32_to_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    """Compute FP32/TF32 ``F.linear(x.float(), weight, bias).to(bf16)`` directly into ``out``.

    Supports both 2D ``[M, K] -> [M, N]`` and 3D ``[B, M, K] -> [B, M, N]`` tensors, where ``out``
    may be a non-contiguous row-slice view of ``packed_hidden_states`` (contiguous along the last
    dimension and along rows within each batch).
    """
    if not IS_TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for h3_fused_proj_in_fp32_to_bf16.")
    if x.ndim == 3:
        batch = x.shape[0]
        if batch == 1:
            h3_fused_proj_in_fp32_to_bf16(x[0], weight, bias, out[0])
            return out
        for b in range(batch):
            h3_fused_proj_in_fp32_to_bf16(x[b], weight, bias, out[b])
        return out
    if x.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"Expected 2D or 3D tensors, got x={tuple(x.shape)}, out={tuple(out.shape)}"
        )

    M, K = x.shape
    N, K_w = weight.shape
    if K != K_w or out.shape != (M, N):
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, weight={tuple(weight.shape)}, out={tuple(out.shape)}"
        )
    if M == 0 or N == 0:
        return out

    x_in = x if x.stride(-1) == 1 else x.contiguous()
    w_in = weight if weight.stride(-1) == 1 else weight.contiguous()
    has_bias = bias is not None
    b_in = (bias.contiguous() if not bias.is_contiguous() else bias) if has_bias else w_in
    use_tf32 = _uses_tf32_matmul()

    block_m, block_n, block_k, num_warps, num_stages = _select_proj_in_config(M, K, N)
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    with torch.cuda.device(x_in.device):
        _h3_fused_proj_in_fp32_to_bf16_kernel[grid](
            x_in,
            w_in,
            b_in,
            out,
            M,
            N,
            K,
            x_in.stride(0),
            x_in.stride(1),
            w_in.stride(0),
            w_in.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_SIZE_M=8,
            HAS_BIAS=has_bias,
            USE_TF32=use_tf32,
            K_EVEN=(K % block_k == 0),
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def h3_fused_proj_out_bf16_to_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None = None,
    *,
    check_bits: torch.Tensor | None = None,
    check_offset: int = 0,
    cond_rows: int = 0,
) -> torch.Tensor:
    """Compute FP32/TF32 ``F.linear(x.float(), weight, bias)`` directly from BF16 ``x``.

    Optionally fuses the IEEE-754 ``isfinite`` + ``any_nonzero`` velocity check for rows
    ``>= cond_rows`` into ``check_bits.view(-1)[check_offset]`` (pre-zeroed by the caller).
    Passing a 16-byte-aligned base tensor with an integer ``check_offset`` avoids Triton
    pointer-alignment recompilation across odd/even step slots.
    """
    if not IS_TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for h3_fused_proj_out_bf16_to_fp32.")
    if x.ndim == 3:
        batch, M, K = x.shape
        N = weight.shape[0]
        if out is None:
            out = torch.empty((batch, M, N), dtype=torch.float32, device=x.device)
        if batch == 1:
            h3_fused_proj_out_bf16_to_fp32(
                x[0],
                weight,
                bias,
                out[0],
                check_bits=check_bits,
                check_offset=check_offset,
                cond_rows=cond_rows,
            )
            return out
        for b in range(batch):
            h3_fused_proj_out_bf16_to_fp32(
                x[b],
                weight,
                bias,
                out[b],
                check_bits=check_bits,
                check_offset=check_offset,
                cond_rows=cond_rows,
            )
        return out
    if x.ndim != 2:
        raise ValueError(f"Expected 2D or 3D input tensor, got {tuple(x.shape)}")

    M, K = x.shape
    N, K_w = weight.shape
    if K != K_w:
        raise ValueError(f"Shape mismatch: x={tuple(x.shape)}, weight={tuple(weight.shape)}")
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    elif out.shape != (M, N) or out.dtype != torch.float32:
        raise ValueError(
            f"Expected float32 out of shape {(M, N)}, got {tuple(out.shape)} {out.dtype}"
        )
    if M == 0 or N == 0:
        return out

    x_in = x if x.stride(-1) == 1 else x.contiguous()
    w_in = weight if weight.stride(-1) == 1 else weight.contiguous()
    has_bias = bias is not None
    b_in = (bias.contiguous() if not bias.is_contiguous() else bias) if has_bias else w_in
    do_check = check_bits is not None
    check_in = check_bits if do_check else w_in
    use_tf32 = _uses_tf32_matmul()

    block_m, block_n, block_k, num_warps, num_stages = _select_proj_out_config(M, K, N)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    with torch.cuda.device(x_in.device):
        _h3_fused_proj_out_bf16_to_fp32_kernel[grid](
            x_in,
            w_in,
            b_in,
            out,
            check_in,
            M,
            N,
            K,
            int(cond_rows),
            int(check_offset),
            x_in.stride(0),
            x_in.stride(1),
            w_in.stride(0),
            w_in.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            HAS_BIAS=has_bias,
            USE_TF32=use_tf32,
            K_EVEN=(K % block_k == 0),
            DO_CHECK=do_check,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def h3_check_velocity_triton(
    video_gen: torch.Tensor,
    audio_gen: torch.Tensor,
    check_bits_row: torch.Tensor,
    *,
    check_offset: int = 0,
) -> None:
    """Single-launch standalone IEEE-754 ``isfinite`` + ``any`` check for video & audio.

    Writes flags into ``check_bits_row.view(-1)[check_offset]`` (video) and
    ``check_bits_row.view(-1)[check_offset + 1]`` (audio). Passing a 16-byte-aligned
    base tensor with an integer ``check_offset`` avoids Triton alignment recompiles.
    """
    if not IS_TRITON_AVAILABLE or not video_gen.is_cuda:
        v_nf = 0 if bool(torch.isfinite(video_gen).all().item()) else STEP_CHECK_NONFINITE_BIT
        v_nz = STEP_CHECK_NONZERO_BIT if bool(video_gen.any().item()) else 0
        a_nf = 0 if bool(torch.isfinite(audio_gen).all().item()) else STEP_CHECK_NONFINITE_BIT
        a_nz = STEP_CHECK_NONZERO_BIT if bool(audio_gen.any().item()) else 0
        flat = check_bits_row.reshape(-1)
        flat[check_offset] = v_nf | v_nz
        flat[check_offset + 1] = a_nf | a_nz
        return

    v_c = video_gen.contiguous()
    a_c = audio_gen.contiguous()
    v_numel = v_c.numel()
    a_numel = a_c.numel()
    block_size = 4096
    n_v_blocks = triton.cdiv(v_numel, block_size) if v_numel > 0 else 0
    n_a_blocks = triton.cdiv(a_numel, block_size) if a_numel > 0 else 0
    total_blocks = n_v_blocks + n_a_blocks
    if total_blocks == 0:
        return
    with torch.cuda.device(v_c.device):
        _h3_check_velocity_kernel[(total_blocks,)](
            v_c,
            a_c,
            check_bits_row,
            v_numel,
            a_numel,
            n_v_blocks,
            int(check_offset),
            BLOCK_SIZE=block_size,
            num_warps=4,
        )


def h3_build_t2va_layout_gpu(
    *,
    n_text: int,
    text_tags_gpu: torch.Tensor | None,
    all_text_tag_one: bool,
    frame_grid_gpu: torch.Tensor,
    temp_offsets_gpu: torch.Tensor,
    width_ends_gpu: torch.Tensor,
    n_audio_latents: int,
    num_latent_frames: int,
    audio_channels: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build T2VA FP64 ``position_ids``, ``token_tags``, and modality indices directly on GPU."""
    if not IS_TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for h3_build_t2va_layout_gpu.")
    if audio_channels != 2:
        raise ValueError(
            f"h3_build_t2va_layout_gpu requires stereo audio_channels=2, got {audio_channels}."
        )
    device = frame_grid_gpu.device
    rows_per_frame = int(frame_grid_gpu.shape[0])
    n_audio = n_audio_latents * audio_channels
    n_video = num_latent_frames * rows_per_frame
    seq_len = n_text + n_audio + n_video

    position_ids = torch.empty((seq_len, 3), dtype=torch.float64, device=device)
    token_tags = torch.empty((seq_len,), dtype=torch.long, device=device)
    text_indices = torch.empty((n_text,), dtype=torch.long, device=device)
    audio_indices = torch.empty((n_audio,), dtype=torch.long, device=device)
    video_indices = torch.empty((n_video,), dtype=torch.long, device=device)

    if seq_len == 0:
        return position_ids, token_tags, video_indices, audio_indices, text_indices

    tags_src = (
        token_tags if all_text_tag_one or text_tags_gpu is None else text_tags_gpu.contiguous()
    )
    block_s = 256
    grid = (triton.cdiv(seq_len, block_s),)
    with torch.cuda.device(device):
        _h3_build_t2va_layout_kernel[grid](
            tags_src,
            frame_grid_gpu.contiguous(),
            temp_offsets_gpu.contiguous(),
            width_ends_gpu.contiguous(),
            position_ids,
            token_tags,
            text_indices,
            audio_indices,
            video_indices,
            n_text,
            n_audio_latents,
            n_audio,
            rows_per_frame,
            seq_len,
            BLOCK_S=block_s,
            ALL_TEXT_TAG_ONE=all_text_tag_one,
            num_warps=4,
        )
    return position_ids, token_tags, video_indices, audio_indices, text_indices


def h3_fill_ts_and_adaln_t2va_gpu(
    token_tags: torch.Tensor,
    *,
    n_text: int,
    n_audio: int,
    video_rank: int,
    audio_rank: int,
    modality_num: int = 3,
    ts_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``ts_idx`` (int32 by default, avoiding per-step casts) and ``adaln_i32`` on GPU."""
    if not IS_TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for h3_fill_ts_and_adaln_t2va_gpu.")
    if ts_dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected int32 or int64 ts_dtype, got {ts_dtype}.")
    device = token_tags.device
    seq_len = int(token_tags.shape[0])
    ts_idx = torch.empty((seq_len,), dtype=ts_dtype, device=device)
    adaln_i32 = torch.empty((seq_len,), dtype=torch.int32, device=device)
    if seq_len == 0:
        return ts_idx, adaln_i32

    block_s = 1024
    grid = (triton.cdiv(seq_len, block_s),)
    with torch.cuda.device(device):
        _h3_fill_ts_and_adaln_t2va_kernel[grid](
            token_tags.contiguous(),
            ts_idx,
            adaln_i32,
            n_text,
            n_audio,
            seq_len,
            int(video_rank),
            int(audio_rank),
            int(modality_num),
            BLOCK_S=block_s,
            TS_IS_I32=(ts_dtype == torch.int32),
            num_warps=4,
        )
    return ts_idx, adaln_i32
