# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP4 routed experts with ungated clamped ReLU-squared activation for Mistral 5 Flash.

This module packs per-expert MXFP4 E2M1 weights and UE8M0 group-32 scales into Blackwell
128x4 MMA block-scale layouts and runs the routed-expert computation across four backends:

- ``ref``: Exact PyTorch E2M1 + UE8M0 dequantization with FP32 accumulation on CPU or GPU.
- ``flashinfer_cutedsl``: Single-launch FlashInfer CuTe-DSL W4A8 MoE when the installed
  FlashInfer runtime supports non-gated clamped ReLU-squared.
- ``flashinfer_group_gemm``: Two-stage Blackwell W4A8 MXFP8 x MXFP4 grouped GEMM via
  ``flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise`` with exact ``clamped_relu2``
  between FC1 and FC2. Requires no C++ recompile.
- ``bf16_dequant``: Chunked active-expert BF16 dequantization fallback for any GPU.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

#: Number of E2M1 weights packed per uint8 byte.
VALUES_PER_BYTE = 2
#: Number of elements covered by one UE8M0 block scale.
MX_BLOCK_SIZE = 32
#: Row and column alignment for Blackwell 128x4 MMA block scales.
MMA_TILE_MN = 128
MMA_TILE_K_BLOCKS = 4
#: FP8 E4M3 finite maximum for dynamic MXFP8 activation quantization.
_FP8_E4M3_MAX = 448.0
#: Exact E2M1 value lookup table indexed by 4-bit nibble code (bit 3 = sign).
_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
#: Default expert chunk size for the chunked BF16 fallback path.
_BF16_FALLBACK_CHUNK = 32
#: Cached capability probe for FlashInfer backends.
_FLASHINFER_PROBE_CACHE: dict[str, Any] = {}


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def clamped_relu2(x: torch.Tensor, clamp_value: float = 16.0) -> torch.Tensor:
    """Compute ungated clamped ReLU-squared: ``relu((c * tanh(x.float() / c)).to(dtype))^2``."""
    if clamp_value is not None and math.isfinite(clamp_value):
        limit = float(clamp_value)
        if limit <= 0.0:
            raise ValueError(f"clamp_value must be positive, got {clamp_value}")
        x = (limit * torch.tanh(x.float() / limit)).to(x.dtype)
    return F.relu(x).square()


def linear_to_mma_scales(scale_u8: torch.Tensor, rows_pad: int, k_blocks_pad: int) -> torch.Tensor:
    """Convert linear UE8M0 scales ``[E, N, K/32]`` into a 6D Blackwell 128x4 MMA view.

    The underlying storage is a contiguous ``(E, rows_pad // 128, k_blocks_pad // 4, 32, 4, 4)``
    uint8 buffer. Permuting it to ``(32, 4, rows_pad // 128, 4, k_blocks_pad // 4, E)``
    matches FlashInfer CuTe-DSL's 6D MMA view, while reshaping the backing storage to
    ``(E, rows_pad, k_blocks_pad)`` yields the 128x4 swizzled layout expected by
    ``flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise`` and
    ``trtllm::block_scale_interleave``.
    """
    if scale_u8.ndim != 3 or scale_u8.dtype != torch.uint8:
        raise ValueError(
            f"Expected 3D uint8 linear scales [E, N, K/32], got {scale_u8.dtype} {tuple(scale_u8.shape)}"
        )
    if rows_pad % MMA_TILE_MN != 0 or k_blocks_pad % MMA_TILE_K_BLOCKS != 0:
        raise ValueError(
            f"Padded scale dimensions ({rows_pad}, {k_blocks_pad}) must be divisible by "
            f"({MMA_TILE_MN}, {MMA_TILE_K_BLOCKS})"
        )
    num_experts, rows, k_blocks = scale_u8.shape
    if rows > rows_pad or k_blocks > k_blocks_pad:
        raise ValueError(
            f"Scale shape {(rows, k_blocks)} exceeds padded target {(rows_pad, k_blocks_pad)}"
        )
    if rows != rows_pad or k_blocks != k_blocks_pad:
        padded = scale_u8.new_zeros((num_experts, rows_pad, k_blocks_pad))
        padded[:, :rows, :k_blocks].copy_(scale_u8)
        scale_u8 = padded
    else:
        scale_u8 = scale_u8.contiguous()
    # Physical layout: (E, N/128, K_blk/4, 32, 4, 4)
    physical = (
        scale_u8.reshape(
            num_experts,
            rows_pad // MMA_TILE_MN,
            4,
            32,
            k_blocks_pad // MMA_TILE_K_BLOCKS,
            4,
        )
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    # CuTe 6D MMA logical view: (32, 4, N/128, 4, K_blk/4, E)
    return physical.permute(3, 4, 1, 5, 2, 0)


def mma_to_linear_scales(scale_mma: torch.Tensor, rows: int, k_blocks: int) -> torch.Tensor:
    """Invert :func:`linear_to_mma_scales` back to contiguous linear ``[E, rows, k_blocks]``."""
    if scale_mma.ndim != 6 or scale_mma.dtype != torch.uint8:
        raise ValueError(
            f"Expected 6D uint8 MMA scales, got {scale_mma.dtype} {tuple(scale_mma.shape)}"
        )
    n_tiles = scale_mma.shape[2]
    k_tiles = scale_mma.shape[4]
    num_experts = scale_mma.shape[5]
    # scale_mma has logical axes (32, 4_r, n_tiles, 4_c, k_tiles, E).
    # Permute to (E, n_tiles, 4_r, 32, k_tiles, 4_c) -> reshape to (E, n_tiles*128, k_tiles*4).
    linear = (
        scale_mma.permute(5, 2, 1, 0, 4, 3)
        .contiguous()
        .reshape(num_experts, n_tiles * MMA_TILE_MN, k_tiles * MMA_TILE_K_BLOCKS)
    )
    return linear[:, :rows, :k_blocks].contiguous()


def mma_to_swizzled_3d(scale_mma: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy ``[E, N_pad, K_blocks_pad]`` 128x4 swizzled view of ``scale_mma``."""
    # Physical tensor is (E, n_tiles, k_tiles, 32, 4, 4), which is contiguous.
    physical = scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not physical.is_contiguous():
        physical = physical.contiguous()
    num_experts, n_tiles, k_tiles = physical.shape[:3]
    return physical.view(num_experts, n_tiles * MMA_TILE_MN, k_tiles * MMA_TILE_K_BLOCKS)


def dequantize_mxfp4(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed E2M1 weights ``[..., N, K/2]`` and UE8M0 scales ``[..., N, K/32]``."""
    if weight_u8.dtype != torch.uint8 or scale_u8.dtype != torch.uint8:
        raise TypeError("MXFP4 weights and scales must have dtype torch.uint8")
    if weight_u8.shape[:-1] != scale_u8.shape[:-1]:
        raise ValueError(
            f"Leading shapes do not match: weight {tuple(weight_u8.shape)} vs scale {tuple(scale_u8.shape)}"
        )
    packed_k = weight_u8.shape[-1]
    k = packed_k * VALUES_PER_BYTE
    if scale_u8.shape[-1] * MX_BLOCK_SIZE != k:
        raise ValueError(
            f"Scale count {scale_u8.shape[-1]} does not cover K={k} with block size {MX_BLOCK_SIZE}"
        )
    lo = (weight_u8 & 0x0F).to(torch.long)
    hi = ((weight_u8 >> 4) & 0x0F).to(torch.long)
    codes = torch.stack((lo, hi), dim=-1).reshape(*weight_u8.shape[:-1], k)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=weight_u8.device)
    values = lut[codes]
    exponents = scale_u8.to(torch.float32) - 127.0
    scales = torch.where(
        scale_u8 == 255,
        torch.full_like(exponents, float("nan")),
        torch.exp2(exponents),
    )
    out = values * scales.repeat_interleave(MX_BLOCK_SIZE, dim=-1)
    return out if dtype == torch.float32 else out.to(dtype)


def quantize_mxfp8_linear_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor ``[M, K]`` to MXFP8 E4M3 with linear UE8M0 block-32 scales."""
    if x.ndim != 2 or x.shape[1] % MX_BLOCK_SIZE != 0:
        raise ValueError(
            f"Expected 2D input with K divisible by {MX_BLOCK_SIZE}, got {tuple(x.shape)}"
        )
    rows, cols = x.shape
    num_blocks = cols // MX_BLOCK_SIZE
    blocks = x.float().reshape(rows, num_blocks, MX_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1)
    raw_scale = amax / _FP8_E4M3_MAX
    # Upward power-of-two UE8M0 exponent: ceil(log2(raw_scale)) + 127.
    positive = raw_scale > 0.0
    safe_raw = torch.where(positive, raw_scale, torch.ones_like(raw_scale))
    bits = safe_raw.view(torch.int32)
    rounded_bits = (bits + 0x007FFFFF) & 0x7F800000
    exp_biased = ((rounded_bits >> 23) & 0xFF).clamp(0, 254)
    # Zero blocks keep unit scale (127) and quantize to zero.
    scale_u8 = torch.where(positive, exp_biased, torch.full_like(exp_biased, 127)).to(torch.uint8)
    scale_f32 = torch.exp2(scale_u8.to(torch.float32) - 127.0)
    scaled = (blocks / scale_f32.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    x_fp8 = scaled.reshape(rows, cols).to(torch.float8_e4m3fn)
    return x_fp8, scale_u8


def _swizzle_grouped_activation_scales_ref(
    a_sf_lin: torch.Tensor,
    m_indptr: torch.Tensor,
) -> torch.Tensor:
    """Pack linear per-token scales ``[cum_m, k_blocks]`` into FlashInfer's grouped 128x4 SFA buffer.

    Matches ``compute_sm100_cutlass_group_gemm_args`` in FlashInfer:
    ``sf_m_offset[i] = ((m_indptr[i] + i * 127) // 128) * 128``.
    """
    num_groups = m_indptr.shape[0] - 1
    k_blocks = a_sf_lin.shape[1]
    if k_blocks % MMA_TILE_K_BLOCKS != 0:
        raise ValueError(f"k_blocks ({k_blocks}) must be divisible by {MMA_TILE_K_BLOCKS}")
    indptr = m_indptr.tolist()
    cum_m = indptr[-1]
    total_sf_rows = ((cum_m + num_groups * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
    if total_sf_rows == 0:
        return a_sf_lin.new_zeros((0, k_blocks))
    out = a_sf_lin.new_zeros((total_sf_rows, k_blocks))
    for group_idx in range(num_groups):
        m_start = indptr[group_idx]
        m_end = indptr[group_idx + 1]
        m_len = m_end - m_start
        if m_len <= 0:
            continue
        m_pad = _round_up(m_len, MMA_TILE_MN)
        sf_m_offset = ((m_start + group_idx * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
        group_lin = a_sf_lin[m_start:m_end]
        if m_pad != m_len:
            group_lin = F.pad(group_lin, (0, 0, 0, m_pad - m_len))
        swizzled = (
            group_lin.reshape(
                m_pad // MMA_TILE_MN,
                4,
                32,
                k_blocks // MMA_TILE_K_BLOCKS,
                4,
            )
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(m_pad, k_blocks)
        )
        out[sf_m_offset : sf_m_offset + m_pad].copy_(swizzled)
    return out


if _HAS_TRITON:

    @triton.jit
    def _swizzle_grouped_sf_kernel(
        src_ptr,
        dst_ptr,
        m_indptr_ptr,
        k_blocks: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        group_idx = tl.program_id(0)
        tile_m = tl.program_id(1)
        m_start = tl.load(m_indptr_ptr + group_idx)
        m_end = tl.load(m_indptr_ptr + group_idx + 1)
        m_len = m_end - m_start
        row_base = tile_m * 128
        if row_base >= m_len:
            return
        sf_m_offset = ((m_start + group_idx * 127) // 128) * 128
        rows = tl.arange(0, 128)
        cols = tl.arange(0, BLOCK_K)
        row_valid = (row_base + rows) < m_len
        col_valid = cols < k_blocks
        src_row = m_start + row_base + rows
        vals = tl.load(
            src_ptr + src_row[:, None].to(tl.int64) * k_blocks + cols[None, :],
            mask=row_valid[:, None] & col_valid[None, :],
            other=0,
        )
        # 128x4 swizzle inside the 128-row tile at (sf_m_offset + row_base).
        dst_base = (sf_m_offset + row_base).to(tl.int64) * k_blocks
        swizzled_off = (
            (cols[None, :] % 4)
            + (cols[None, :] // 4) * 512
            + (rows[:, None] % 32) * 16
            + ((rows[:, None] % 128) // 32) * 4
        )
        tl.store(
            dst_ptr + dst_base + swizzled_off,
            vals,
            mask=col_valid[None, :],
        )


def _swizzle_grouped_activation_scales(
    a_sf_lin: torch.Tensor,
    m_indptr: torch.Tensor,
    max_group_m: int,
) -> torch.Tensor:
    """Swizzle linear per-token scales into FlashInfer's grouped 128x4 SFA buffer."""
    if not a_sf_lin.is_cuda or not _HAS_TRITON:
        return _swizzle_grouped_activation_scales_ref(a_sf_lin, m_indptr)
    num_groups = m_indptr.shape[0] - 1
    k_blocks = a_sf_lin.shape[1]
    cum_m = a_sf_lin.shape[0]
    total_sf_rows = ((cum_m + num_groups * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
    if total_sf_rows == 0 or max_group_m == 0:
        return a_sf_lin.new_zeros((total_sf_rows, k_blocks))
    out = a_sf_lin.new_zeros((total_sf_rows, k_blocks))
    block_k = triton.next_power_of_2(k_blocks)
    num_m_tiles = (max_group_m + MMA_TILE_MN - 1) // MMA_TILE_MN
    _swizzle_grouped_sf_kernel[(num_groups, num_m_tiles)](
        a_sf_lin,
        out,
        m_indptr,
        k_blocks=k_blocks,
        BLOCK_K=block_k,
    )
    return out


@dataclass
class PackedMxfp4Experts:
    """Packed MXFP4 routed-expert weights and Blackwell 128x4 MMA scales for one rank.

    Attributes:
        w1_weight: Packed E2M1 FC1 weights ``[E_local, inter_pad, hidden_pad // 2]`` (uint8).
        w1_scale_mma: 6D CuTe MMA scale view ``(32, 4, inter_pad // 128, 4, hidden_pad // 128, E_local)`` (uint8).
        w2_weight: Packed E2M1 FC2 weights ``[E_local, hidden_pad, inter_pad // 2]`` (uint8).
        w2_scale_mma: 6D CuTe MMA scale view ``(32, 4, hidden_pad // 128, 4, inter_pad // 128, E_local)`` (uint8).
        num_local_experts: Number of experts stored on this rank.
        hidden_size: Unpadded latent hidden dimension (1536 for Mistral 5 Flash).
        intermediate_size_local: Unpadded per-TP-rank expert intermediate dimension.
        intermediate_size_full: Unsharded expert intermediate dimension (7168 for Mistral 5 Flash).
        hidden_size_padded: 128-aligned hidden dimension used for MMA storage.
        intermediate_size_padded: 128-aligned local intermediate dimension used for MMA storage.
        tp_rank: MoE tensor-parallel rank that owns this shard.
        tp_size: MoE tensor-parallel world size.
        alpha: Per-expert FP32 unit dequantization multipliers ``[E_local]``.
    """

    w1_weight: torch.Tensor
    w1_scale_mma: torch.Tensor
    w2_weight: torch.Tensor
    w2_scale_mma: torch.Tensor
    num_local_experts: int
    hidden_size: int
    intermediate_size_local: int
    intermediate_size_full: int
    hidden_size_padded: int
    intermediate_size_padded: int
    tp_rank: int
    tp_size: int
    alpha: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.w1_weight.device

    @property
    def w1_scale_swizzled(self) -> torch.Tensor:
        """Zero-copy 3D 128x4 swizzled view ``[E_local, inter_pad, hidden_pad // 32]``."""
        return mma_to_swizzled_3d(self.w1_scale_mma)

    @property
    def w2_scale_swizzled(self) -> torch.Tensor:
        """Zero-copy 3D 128x4 swizzled view ``[E_local, hidden_pad, inter_pad // 32]``."""
        return mma_to_swizzled_3d(self.w2_scale_mma)

    def w1_scale_linear(self) -> torch.Tensor:
        """Recover linear UE8M0 scales ``[E_local, inter_local, hidden // 32]``."""
        return mma_to_linear_scales(
            self.w1_scale_mma,
            self.intermediate_size_local,
            self.hidden_size // MX_BLOCK_SIZE,
        )

    def w2_scale_linear(self) -> torch.Tensor:
        """Recover linear UE8M0 scales ``[E_local, hidden, inter_local // 32]``."""
        return mma_to_linear_scales(
            self.w2_scale_mma,
            self.hidden_size,
            self.intermediate_size_local // MX_BLOCK_SIZE,
        )


def pack_mxfp4_expert_weights(
    w1_u8: torch.Tensor,
    w1_scale_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    device: torch.device | None = None,
) -> PackedMxfp4Experts:
    """Shard MXFP4 expert weights by MoE-TP and pack scales into Blackwell 128x4 MMA layout.

    Args:
        w1_u8: Packed FC1 E2M1 weights ``[E_local, inter_full, hidden // 2]`` (uint8).
        w1_scale_u8: Linear FC1 UE8M0 scales ``[E_local, inter_full, hidden // 32]`` (uint8).
        w2_u8: Packed FC2 E2M1 weights ``[E_local, hidden, inter_full // 2]`` (uint8).
        w2_scale_u8: Linear FC2 UE8M0 scales ``[E_local, hidden, inter_full // 32]`` (uint8).
        tp_rank: MoE tensor-parallel rank in ``[0, tp_size)``.
        tp_size: MoE tensor-parallel world size.
        device: Optional destination device. Defaults to ``w1_u8.device``.

    Returns:
        :class:`PackedMxfp4Experts` ready for both reference and Blackwell W4A8 execution.
    """
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise ValueError(
            f"Expected 0 <= tp_rank < tp_size, got tp_rank={tp_rank}, tp_size={tp_size}"
        )
    for name, tensor in (
        ("w1_u8", w1_u8),
        ("w1_scale_u8", w1_scale_u8),
        ("w2_u8", w2_u8),
        ("w2_scale_u8", w2_scale_u8),
    ):
        if tensor.ndim != 3:
            raise ValueError(f"{name} must be 3D, got shape {tuple(tensor.shape)}")
        if tensor.dtype != torch.uint8:
            raise TypeError(f"{name} must have dtype torch.uint8, got {tensor.dtype}")

    num_local_experts, inter_full, hidden_packed = w1_u8.shape
    hidden_size = hidden_packed * VALUES_PER_BYTE
    if num_local_experts <= 0:
        raise ValueError(f"Expected at least one local expert, got {num_local_experts}")
    if hidden_size % MX_BLOCK_SIZE != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by {MX_BLOCK_SIZE}")
    if inter_full % tp_size != 0:
        raise ValueError(
            f"intermediate_size ({inter_full}) must be divisible by tp_size ({tp_size})"
        )
    inter_local = inter_full // tp_size
    if inter_local % MX_BLOCK_SIZE != 0:
        raise ValueError(
            f"Per-rank intermediate_size ({inter_local}) must be divisible by {MX_BLOCK_SIZE}"
        )

    expected_w1_scale = (num_local_experts, inter_full, hidden_size // MX_BLOCK_SIZE)
    expected_w2 = (num_local_experts, hidden_size, inter_full // VALUES_PER_BYTE)
    expected_w2_scale = (num_local_experts, hidden_size, inter_full // MX_BLOCK_SIZE)
    if tuple(w1_scale_u8.shape) != expected_w1_scale:
        raise ValueError(
            f"w1_scale_u8 shape {tuple(w1_scale_u8.shape)} != expected {expected_w1_scale}"
        )
    if tuple(w2_u8.shape) != expected_w2:
        raise ValueError(f"w2_u8 shape {tuple(w2_u8.shape)} != expected {expected_w2}")
    if tuple(w2_scale_u8.shape) != expected_w2_scale:
        raise ValueError(
            f"w2_scale_u8 shape {tuple(w2_scale_u8.shape)} != expected {expected_w2_scale}"
        )

    target_device = w1_u8.device if device is None else torch.device(device)

    # Slice this rank's MoE-TP shard along the intermediate dimension.
    row_start = tp_rank * inter_local
    row_end = row_start + inter_local
    w2_col_start = tp_rank * (inter_local // VALUES_PER_BYTE)
    w2_col_end = w2_col_start + (inter_local // VALUES_PER_BYTE)
    w2_sf_start = tp_rank * (inter_local // MX_BLOCK_SIZE)
    w2_sf_end = w2_sf_start + (inter_local // MX_BLOCK_SIZE)

    w1_shard = w1_u8[:, row_start:row_end, :].to(target_device).contiguous()
    w1_sf_shard = w1_scale_u8[:, row_start:row_end, :].to(target_device).contiguous()
    w2_shard = w2_u8[:, :, w2_col_start:w2_col_end].to(target_device).contiguous()
    w2_sf_shard = w2_scale_u8[:, :, w2_sf_start:w2_sf_end].to(target_device).contiguous()

    hidden_pad = _round_up(hidden_size, MMA_TILE_MN)
    inter_pad = _round_up(inter_local, MMA_TILE_MN)
    if inter_pad != inter_local or hidden_pad != hidden_size:
        w1_packed = w1_shard.new_zeros(
            (num_local_experts, inter_pad, hidden_pad // VALUES_PER_BYTE)
        )
        w1_packed[:, :inter_local, : hidden_size // VALUES_PER_BYTE].copy_(w1_shard)
        w2_packed = w2_shard.new_zeros(
            (num_local_experts, hidden_pad, inter_pad // VALUES_PER_BYTE)
        )
        w2_packed[:, :hidden_size, : inter_local // VALUES_PER_BYTE].copy_(w2_shard)
    else:
        w1_packed = w1_shard
        w2_packed = w2_shard

    w1_scale_mma = linear_to_mma_scales(w1_sf_shard, inter_pad, hidden_pad // MX_BLOCK_SIZE)
    w2_scale_mma = linear_to_mma_scales(w2_sf_shard, hidden_pad, inter_pad // MX_BLOCK_SIZE)
    alpha = torch.ones(num_local_experts, dtype=torch.float32, device=target_device)

    return PackedMxfp4Experts(
        w1_weight=w1_packed,
        w1_scale_mma=w1_scale_mma,
        w2_weight=w2_packed,
        w2_scale_mma=w2_scale_mma,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size_local=inter_local,
        intermediate_size_full=inter_full,
        hidden_size_padded=hidden_pad,
        intermediate_size_padded=inter_pad,
        tp_rank=tp_rank,
        tp_size=tp_size,
        alpha=alpha,
    )


def _probe_flashinfer_cutedsl_clamped_relu2() -> tuple[Any | None, int | None, bool]:
    """Detect FlashInfer CuTe-DSL W4A8 MoE with native clamped ReLU-squared support."""
    key = "cutedsl_clamped_relu2"
    if key in _FLASHINFER_PROBE_CACHE:
        return _FLASHINFER_PROBE_CACHE[key]
    result: tuple[Any | None, int | None, bool] = (None, None, False)
    try:
        import flashinfer
        from flashinfer import fused_moe as fi_fused_moe
        from flashinfer.tllm_enums import ActivationType as FiActivationType
        from packaging.version import Version

        fn = getattr(fi_fused_moe, "cute_dsl_fused_moe", None)
        if fn is not None:
            sig = inspect.signature(fn)
            has_clamp = "clamped_relu2_limit" in sig.parameters
            act_enum = getattr(FiActivationType, "ClampedRelu2", None)
            if has_clamp and act_enum is not None:
                pdl_safe = Version(getattr(flashinfer, "__version__", "0.0.0")) >= Version("0.7.7")
                result = (fn, int(act_enum), pdl_safe)
    except (ImportError, AttributeError, ValueError):
        result = (None, None, False)
    _FLASHINFER_PROBE_CACHE[key] = result
    return result


def _probe_flashinfer_group_gemm() -> tuple[Any | None, Any | None]:
    """Detect FlashInfer SM100/SM103/SM120 W4A8 group GEMM and MXFP8 quantizer."""
    key = "group_gemm_mxfp4"
    if key in _FLASHINFER_PROBE_CACHE:
        return _FLASHINFER_PROBE_CACHE[key]
    result: tuple[Any | None, Any | None] = (None, None)
    try:
        import flashinfer
        from flashinfer.gemm import group_gemm_mxfp8_mxfp4_nt_groupwise

        mxfp8_q = getattr(flashinfer, "mxfp8_quantize", None)
        if mxfp8_q is not None and group_gemm_mxfp8_mxfp4_nt_groupwise is not None:
            result = (group_gemm_mxfp8_mxfp4_nt_groupwise, mxfp8_q)
    except (ImportError, AttributeError):
        result = (None, None)
    _FLASHINFER_PROBE_CACHE[key] = result
    return result


_BLACKWELL_CAP_CACHE: dict[int, bool] = {}


def _is_blackwell_device(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    dev_idx = int(torch.cuda.current_device()) if device.index is None else int(device.index)
    cached = _BLACKWELL_CAP_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    major, _ = torch.cuda.get_device_capability(dev_idx)
    result = major >= 10
    _BLACKWELL_CAP_CACHE[dev_idx] = result
    return result


def resolve_mxfp4_moe_backend(device: torch.device, packed: PackedMxfp4Experts) -> str:
    """Resolve the MXFP4 clamped-ReLU² MoE backend once at load/warmup for ``(device, packed)``."""
    return _resolve_backend("auto", device, packed)


def _resolve_backend(backend: str, device: torch.device, packed: PackedMxfp4Experts) -> str:
    valid = {"auto", "ref", "flashinfer_cutedsl", "flashinfer_group_gemm", "bf16_dequant"}
    if backend not in valid:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {sorted(valid)}")
    if backend != "auto":
        return backend
    if device.type != "cuda":
        return "ref"
    if _is_blackwell_device(device):
        cutedsl_fn, _, _ = _probe_flashinfer_cutedsl_clamped_relu2()
        if (
            cutedsl_fn is not None
            and packed.hidden_size == packed.hidden_size_padded
            and packed.intermediate_size_local == packed.intermediate_size_padded
        ):
            return "flashinfer_cutedsl"
        group_gemm_fn, mxfp8_q = _probe_flashinfer_group_gemm()
        if group_gemm_fn is not None and mxfp8_q is not None:
            return "flashinfer_group_gemm"
    raise RuntimeError(
        "MXFP4 clamped-ReLU2 MoE auto backend requires a Blackwell CUDA device with FlashInfer "
        "(cute_dsl_fused_moe clamped_relu2 or group_gemm_mxfp8_mxfp4_nt_groupwise). "
        "Pass backend='bf16_dequant' or backend='ref' explicitly for diagnostics or CPU tests."
    )


def _maybe_allreduce(
    out: torch.Tensor,
    *,
    ep_size: int,
    tp_size: int,
    mapping: Any,
) -> torch.Tensor:
    """Reduce rank-local MoE partial sums when a non-ADP multi-rank mapping is provided."""
    if mapping is None or (ep_size <= 1 and tp_size <= 1):
        return out
    if getattr(mapping, "enable_attention_dp", False):
        return out
    if getattr(mapping, "tp_size", 1) <= 1 and getattr(mapping, "world_size", 1) <= 1:
        return out
    try:
        from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import (
            allreduce,
            allreduce_group_args,
        )
        from tensorrt_llm.functional import AllReduceFusionOp

        ar_args = allreduce_group_args(mapping)
        return allreduce(
            out.contiguous(),
            None,
            None,
            None,
            None,
            op=int(AllReduceFusionOp.NONE),
            eps=0.0,
            trigger_completion_at_end=False,
            **ar_args,
        )
    except (ImportError, RuntimeError, ValueError):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            group = getattr(mapping, "tp_group_pg", None)
            torch.distributed.all_reduce(out, group=group)
        return out


def _run_ref(
    hidden_states_latent: torch.Tensor,
    packed: PackedMxfp4Experts,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    *,
    clamp_value: float,
    ep_rank: int,
) -> torch.Tensor:
    """Exact PyTorch E2M1 + UE8M0 reference matching the Mistral 5 Flash specification."""
    num_tokens, hidden_size = hidden_states_latent.shape
    if num_tokens == 0:
        return hidden_states_latent.clone()
    out_dtype = hidden_states_latent.dtype
    e_local = packed.num_local_experts
    ep_start = ep_rank * e_local
    ep_end = ep_start + e_local
    inter_local = packed.intermediate_size_local

    w1_sf_lin = packed.w1_scale_linear()
    w2_sf_lin = packed.w2_scale_linear()
    w1_raw = packed.w1_weight[:, :inter_local, : hidden_size // VALUES_PER_BYTE]
    w2_raw = packed.w2_weight[:, :hidden_size, : inter_local // VALUES_PER_BYTE]

    out_f32 = torch.zeros(
        (num_tokens, hidden_size), dtype=torch.float32, device=hidden_states_latent.device
    )
    x_f32 = hidden_states_latent.float()

    flat_ids = token_selected_experts.reshape(-1)
    active_mask = (flat_ids >= ep_start) & (flat_ids < ep_end)
    if not bool(active_mask.any()):
        return out_f32.to(out_dtype)

    active_global = torch.unique(flat_ids[active_mask]).tolist()
    for global_e in active_global:
        local_e = int(global_e) - ep_start
        tok_idx, slot_idx = (token_selected_experts == global_e).nonzero(as_tuple=True)
        w1_f32 = dequantize_mxfp4(w1_raw[local_e], w1_sf_lin[local_e], dtype=torch.float32)
        w2_f32 = dequantize_mxfp4(w2_raw[local_e], w2_sf_lin[local_e], dtype=torch.float32)
        fc1 = (x_f32[tok_idx] @ w1_f32.t()).to(out_dtype)
        act = clamped_relu2(fc1, clamp_value)
        fc2 = act.float() @ w2_f32.t()
        weights = token_final_scales[tok_idx, slot_idx].float().unsqueeze(-1)
        out_f32.index_add_(0, tok_idx, fc2 * weights)

    return out_f32.to(out_dtype)


def _run_bf16_dequant(
    hidden_states_latent: torch.Tensor,
    packed: PackedMxfp4Experts,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    *,
    clamp_value: float,
    ep_rank: int,
) -> torch.Tensor:
    """Chunked BF16-dequant GPU fallback that only dequantizes active local experts."""
    num_tokens, hidden_size = hidden_states_latent.shape
    if num_tokens == 0:
        return hidden_states_latent.clone()
    out_dtype = hidden_states_latent.dtype
    e_local = packed.num_local_experts
    ep_start = ep_rank * e_local
    ep_end = ep_start + e_local
    inter_local = packed.intermediate_size_local

    flat_ids = token_selected_experts.reshape(-1)
    active_mask = (flat_ids >= ep_start) & (flat_ids < ep_end)
    out_f32 = torch.zeros(
        (num_tokens, hidden_size), dtype=torch.float32, device=hidden_states_latent.device
    )
    if not bool(active_mask.any()):
        return out_f32.to(out_dtype)

    w1_sf_lin = packed.w1_scale_linear()
    w2_sf_lin = packed.w2_scale_linear()
    w1_raw = packed.w1_weight[:, :inter_local, : hidden_size // VALUES_PER_BYTE]
    w2_raw = packed.w2_weight[:, :hidden_size, : inter_local // VALUES_PER_BYTE]

    active_local = torch.unique(flat_ids[active_mask] - ep_start).to(torch.long)
    # Process active experts in bounded chunks to keep peak dequant memory small.
    for start in range(0, active_local.numel(), _BF16_FALLBACK_CHUNK):
        chunk_ids = active_local[start : start + _BF16_FALLBACK_CHUNK]
        w1_chunk = dequantize_mxfp4(w1_raw[chunk_ids], w1_sf_lin[chunk_ids], dtype=out_dtype)
        w2_chunk = dequantize_mxfp4(w2_raw[chunk_ids], w2_sf_lin[chunk_ids], dtype=out_dtype)
        for pos, local_e in enumerate(chunk_ids.tolist()):
            global_e = local_e + ep_start
            tok_idx, slot_idx = (token_selected_experts == global_e).nonzero(as_tuple=True)
            fc1 = hidden_states_latent[tok_idx] @ w1_chunk[pos].t()
            act = clamped_relu2(fc1, clamp_value)
            fc2 = (act @ w2_chunk[pos].t()).float()
            weights = token_final_scales[tok_idx, slot_idx].float().unsqueeze(-1)
            out_f32.index_add_(0, tok_idx, fc2 * weights)

    return out_f32.to(out_dtype)


def _run_flashinfer_cutedsl(
    hidden_states_latent: torch.Tensor,
    packed: PackedMxfp4Experts,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    *,
    clamp_value: float,
    ep_rank: int,
    ep_size: int,
) -> torch.Tensor:
    """Single-launch FlashInfer CuTe-DSL W4A8 fused MoE with native clamped ReLU-squared."""
    cutedsl_fn, act_int, pdl_safe = _probe_flashinfer_cutedsl_clamped_relu2()
    if cutedsl_fn is None or act_int is None:
        raise RuntimeError(
            "flashinfer_cutedsl backend requires FlashInfer with cute_dsl_fused_moe clamped_relu2 support"
        )
    import flashinfer

    num_tokens = hidden_states_latent.shape[0]
    if num_tokens == 0:
        return hidden_states_latent.clone()
    x_bf16 = hidden_states_latent.to(torch.bfloat16).contiguous()
    x_fp8, x_sf = flashinfer.mxfp8_quantize(
        x_bf16, is_sf_swizzled_layout=False, alignment=MX_BLOCK_SIZE
    )
    x_sf = x_sf.view(torch.uint8).reshape(num_tokens, -1).contiguous()
    limit_tensor = torch.tensor([float(clamp_value)], dtype=torch.float32, device=x_bf16.device)
    output = torch.empty_like(x_bf16)
    num_experts = packed.num_local_experts * ep_size
    top_k = token_selected_experts.shape[1]
    cutedsl_fn(
        x_fp8,
        x_sf,
        token_selected_experts.to(torch.int32).contiguous(),
        token_final_scales.float().contiguous(),
        packed.w1_weight,
        packed.w1_scale_mma,
        packed.alpha,
        None,
        packed.w2_weight,
        packed.w2_scale_mma,
        packed.alpha,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=packed.num_local_experts,
        local_expert_offset=ep_rank * packed.num_local_experts,
        output_dtype=torch.bfloat16,
        use_fused_finalize=num_tokens <= 1024,
        moe_output=output,
        activation_type=act_int,
        quant_mode="w4a8",
        clamped_relu2_limit=limit_tensor,
        swap_ab=True,
        enable_pdl=pdl_safe,
    )
    return output.to(hidden_states_latent.dtype)


def _run_flashinfer_group_gemm(
    hidden_states_latent: torch.Tensor,
    packed: PackedMxfp4Experts,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    *,
    clamp_value: float,
    ep_rank: int,
) -> torch.Tensor:
    """Two-stage Blackwell W4A8 MXFP8 x MXFP4 grouped GEMM via FlashInfer (zero C++ rebuild)."""
    group_gemm_fn, mxfp8_quantize_fn = _probe_flashinfer_group_gemm()
    if group_gemm_fn is None or mxfp8_quantize_fn is None:
        raise RuntimeError(
            "flashinfer_group_gemm backend requires flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise "
            "and flashinfer.mxfp8_quantize"
        )
    num_tokens, hidden_size = hidden_states_latent.shape
    if num_tokens == 0:
        return hidden_states_latent.clone()

    device = hidden_states_latent.device
    out_dtype = hidden_states_latent.dtype
    e_local = packed.num_local_experts
    ep_start = ep_rank * e_local
    top_k = token_selected_experts.shape[1]

    flat_ids = token_selected_experts.reshape(-1).to(torch.int64)
    local_ids = flat_ids - ep_start
    valid_mask = (local_ids >= 0) & (local_ids < e_local)
    total_slots = flat_ids.numel()
    capturing = hidden_states_latent.is_cuda and torch.cuda.is_current_stream_capturing()

    x_bf16 = hidden_states_latent.to(torch.bfloat16)
    hidden_pad = packed.hidden_size_padded
    inter_local = packed.intermediate_size_local
    inter_pad = packed.intermediate_size_padded

    # Run the sync-free static-shape path during CUDA graph capture and small batches.
    if capturing or total_slots <= 2048:
        clamped_local = torch.where(valid_mask, local_ids, e_local)
        sorted_local, order = clamped_local.sort(stable=True)
        tok_idx = order // top_k
        slot_weights = token_final_scales.reshape(-1)[order].float()
        sorted_valid = sorted_local < e_local

        counts_all = torch.zeros(e_local + 1, dtype=torch.int32, device=device)
        counts_all.scatter_add_(
            0, clamped_local, torch.ones(total_slots, dtype=torch.int32, device=device)
        )
        counts = counts_all[:e_local]
        padded_counts = ((counts + 3) // 4) * 4
        m_indptr = torch.zeros(e_local + 1, dtype=torch.int32, device=device)
        torch.cumsum(padded_counts, dim=0, out=m_indptr[1:])

        max_active_experts = min(total_slots, e_local)
        cum_m = max(4, ((total_slots + 3 * max_active_experts + 3) // 4) * 4)
        max_group_m = max(4, ((total_slots + 3) // 4) * 4)

        orig_starts_all = torch.cumsum(counts_all, dim=0) - counts_all
        in_expert_pos = torch.arange(
            total_slots, dtype=torch.int64, device=device
        ) - orig_starts_all[sorted_local].to(torch.int64)
        safe_expert = sorted_local.clamp(max=e_local - 1)
        dst_idx = torch.where(
            sorted_valid,
            m_indptr[safe_expert].to(torch.int64) + in_expert_pos,
            cum_m,
        )

        # Extra sentinel row at index `cum_m` absorbs remote-EP slots without branching.
        a_padded_full = torch.zeros((cum_m + 1, hidden_pad), dtype=torch.bfloat16, device=device)
        a_padded_full[dst_idx, :hidden_size] = x_bf16[tok_idx]
        a_padded = a_padded_full[:cum_m]
    else:
        if not bool(valid_mask.any()):
            return torch.zeros((num_tokens, hidden_size), dtype=out_dtype, device=device)

        valid_flat_idx = valid_mask.nonzero(as_tuple=True)[0]
        valid_local = local_ids[valid_flat_idx]
        sorted_local, order = valid_local.sort(stable=True)
        sorted_flat_idx = valid_flat_idx[order]
        tok_idx = sorted_flat_idx // top_k
        slot_weights = token_final_scales.reshape(-1)[sorted_flat_idx].float()
        sorted_valid = None

        # Each m_indptr entry must be a multiple of 4 for FlashInfer's group GEMM kernel.
        counts = torch.bincount(sorted_local, minlength=e_local)
        padded_counts = ((counts + 3) // 4) * 4
        m_indptr = torch.zeros(e_local + 1, dtype=torch.int32, device=device)
        torch.cumsum(padded_counts, dim=0, out=m_indptr[1:])
        cum_m = int(m_indptr[-1].item())
        max_group_m = int(padded_counts.max().item())

        orig_starts = torch.cumsum(counts, dim=0) - counts
        in_expert_pos = (
            torch.arange(sorted_local.numel(), device=device) - orig_starts[sorted_local]
        )
        dst_idx = m_indptr[sorted_local].to(torch.int64) + in_expert_pos

        a_padded = torch.zeros((cum_m, hidden_pad), dtype=torch.bfloat16, device=device)
        a_padded[dst_idx, :hidden_size] = x_bf16[tok_idx]

    # Stage 1: MXFP8 quantize activations -> W4A8 FC1 grouped GEMM.
    a_fp8, a_sf_lin = mxfp8_quantize_fn(
        a_padded, is_sf_swizzled_layout=False, alignment=MX_BLOCK_SIZE
    )
    a_sf_lin = a_sf_lin.view(torch.uint8).reshape(cum_m, hidden_pad // MX_BLOCK_SIZE).contiguous()
    a_sf_swizzled = _swizzle_grouped_activation_scales(a_sf_lin, m_indptr, max_group_m)
    fc1_out = group_gemm_fn(
        a_fp8,
        packed.w1_weight,
        a_sf_swizzled,
        packed.w1_scale_swizzled,
        m_indptr,
        out_dtype=torch.bfloat16,
    )
    if inter_pad != inter_local:
        fc1_out[:, inter_local:].zero_()

    # Exact ungated clamped ReLU-squared activation.
    act = clamped_relu2(fc1_out, clamp_value)

    # Stage 2: MXFP8 quantize intermediates -> W4A8 FC2 grouped GEMM.
    act_fp8, act_sf_lin = mxfp8_quantize_fn(
        act, is_sf_swizzled_layout=False, alignment=MX_BLOCK_SIZE
    )
    act_sf_lin = (
        act_sf_lin.view(torch.uint8).reshape(cum_m, inter_pad // MX_BLOCK_SIZE).contiguous()
    )
    act_sf_swizzled = _swizzle_grouped_activation_scales(act_sf_lin, m_indptr, max_group_m)
    fc2_out = group_gemm_fn(
        act_fp8,
        packed.w2_weight,
        act_sf_swizzled,
        packed.w2_scale_swizzled,
        m_indptr,
        out_dtype=torch.bfloat16,
    )

    # Gather unpadded rows, apply routing weights, and reduce per token in FP32.
    out_f32 = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=device)
    if sorted_valid is not None:
        safe_dst = torch.where(sorted_valid, dst_idx, 0)
        fc2_real = fc2_out[safe_dst, :hidden_size].float()
        contrib = torch.where(
            sorted_valid.unsqueeze(-1),
            fc2_real * slot_weights.unsqueeze(-1),
            0.0,
        )
        out_f32.index_add_(0, tok_idx, contrib)
    else:
        fc2_real = fc2_out[dst_idx, :hidden_size].float()
        out_f32.index_add_(0, tok_idx, fc2_real * slot_weights.unsqueeze(-1))
    return out_f32.to(out_dtype)


class Mxfp4ClampedRelu2Moe(OpWrapper):
    """Run Mistral 5 Flash MXFP4 routed experts with ungated clamped ReLU-squared activation."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="small TP1 decode batch at aligned MXFP4 block dimensions",
            spec=dict(
                num_experts=8, hidden=128, inter=256, num_tokens=4, top_k=2, tp_size=1, ep_size=1
            ),
        ),
        Cell(
            why="Mistral 5 Flash latent dimensions (1536 -> 7168) at MoE TP1",
            spec=dict(
                num_experts=16,
                hidden=1536,
                inter=7168,
                num_tokens=8,
                top_k=10,
                tp_size=1,
                ep_size=1,
            ),
        ),
        Cell(
            why="Mistral 5 Flash latent dimensions sharded across MoE TP4",
            spec=dict(
                num_experts=16,
                hidden=1536,
                inter=7168,
                num_tokens=8,
                top_k=10,
                tp_size=4,
                ep_size=1,
            ),
        ),
        Cell(
            why="expert-parallel shard where local rank processes a sparse token subset",
            spec=dict(
                num_experts=16, hidden=128, inter=256, num_tokens=6, top_k=4, tp_size=1, ep_size=4
            ),
        ),
    )

    note = """
    W4A8 MXFP4 routed-expert MoE with ungated clamped ReLU-squared activation
    (``relu(clamp * tanh(x / clamp))^2``). On Blackwell CUDA devices, ``backend='auto'``
    selects FlashInfer CuTe-DSL fused MoE or FlashInfer W4A8 grouped GEMM and raises
    ``RuntimeError`` if neither is available.
    """

    def __call__(
        self,
        hidden_states_latent: torch.Tensor,
        packed_experts: PackedMxfp4Experts,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        *,
        clamp_value: float = 16.0,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        mapping: Any = None,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Run Mistral 5 Flash MXFP4 routed experts with ungated clamped ReLU-squared activation."""
        if hidden_states_latent.ndim != 2:
            raise ValueError(
                f"hidden_states_latent must be 2D [T, hidden], got {tuple(hidden_states_latent.shape)}"
            )
        if hidden_states_latent.shape[1] != packed_experts.hidden_size:
            raise ValueError(
                f"hidden_states_latent hidden dim ({hidden_states_latent.shape[1]}) != "
                f"packed_experts.hidden_size ({packed_experts.hidden_size})"
            )
        if token_selected_experts.ndim != 2 or token_final_scales.ndim != 2:
            raise ValueError("token_selected_experts and token_final_scales must be 2D [T, top_k]")
        if token_selected_experts.shape != token_final_scales.shape:
            raise ValueError(
                f"Routing shapes do not match: ids {tuple(token_selected_experts.shape)} vs "
                f"scales {tuple(token_final_scales.shape)}"
            )
        if token_selected_experts.shape[0] != hidden_states_latent.shape[0]:
            raise ValueError(
                f"Token count mismatch: hidden_states has {hidden_states_latent.shape[0]}, "
                f"routing has {token_selected_experts.shape[0]}"
            )
        if ep_size < 1 or not 0 <= ep_rank < ep_size:
            raise ValueError(
                f"Expected 0 <= ep_rank < ep_size, got ep_rank={ep_rank}, ep_size={ep_size}"
            )
        if tp_rank != packed_experts.tp_rank or tp_size != packed_experts.tp_size:
            raise ValueError(
                f"TP metadata (rank={tp_rank}, size={tp_size}) does not match packed_experts "
                f"(rank={packed_experts.tp_rank}, size={packed_experts.tp_size})"
            )

        chosen = _resolve_backend(backend, hidden_states_latent.device, packed_experts)
        if chosen == "ref":
            out = _run_ref(
                hidden_states_latent,
                packed_experts,
                token_selected_experts,
                token_final_scales,
                clamp_value=clamp_value,
                ep_rank=ep_rank,
            )
        elif chosen == "flashinfer_cutedsl":
            out = _run_flashinfer_cutedsl(
                hidden_states_latent,
                packed_experts,
                token_selected_experts,
                token_final_scales,
                clamp_value=clamp_value,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )
        elif chosen == "flashinfer_group_gemm":
            out = _run_flashinfer_group_gemm(
                hidden_states_latent,
                packed_experts,
                token_selected_experts,
                token_final_scales,
                clamp_value=clamp_value,
                ep_rank=ep_rank,
            )
        else:
            out = _run_bf16_dequant(
                hidden_states_latent,
                packed_experts,
                token_selected_experts,
                token_final_scales,
                clamp_value=clamp_value,
                ep_rank=ep_rank,
            )

        return _maybe_allreduce(out, ep_size=ep_size, tp_size=tp_size, mapping=mapping)

    def reference(
        self,
        hidden_states_latent: torch.Tensor,
        packed_experts: PackedMxfp4Experts,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        *,
        clamp_value: float = 16.0,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        mapping: Any = None,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Exact PyTorch E2M1 + UE8M0 reference accumulated in FP32.

        ``backend`` is ignored; ``tp_rank`` and ``tp_size`` are validated against
        ``packed_experts``.
        """
        del backend
        if ep_size < 1 or not 0 <= ep_rank < ep_size:
            raise ValueError(
                f"Expected 0 <= ep_rank < ep_size, got ep_rank={ep_rank}, ep_size={ep_size}"
            )
        if tp_rank != packed_experts.tp_rank or tp_size != packed_experts.tp_size:
            raise ValueError(
                f"TP metadata (rank={tp_rank}, size={tp_size}) does not match packed_experts "
                f"(rank={packed_experts.tp_rank}, size={packed_experts.tp_size})"
            )
        out = _run_ref(
            hidden_states_latent,
            packed_experts,
            token_selected_experts,
            token_final_scales,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
        )
        return _maybe_allreduce(out, ep_size=ep_size, tp_size=tp_size, mapping=mapping)

    def is_valid(
        self,
        hidden_states_latent: torch.Tensor,
        packed_experts: PackedMxfp4Experts,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        *,
        clamp_value: float = 16.0,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        mapping: Any = None,
        backend: str = "auto",
    ) -> None:
        del mapping, backend
        assert clamp_value > 0.0, f"clamp_value must be positive; got {clamp_value}"
        assert hidden_states_latent.ndim == 2, "hidden_states_latent must be 2D [T, hidden]"
        assert hidden_states_latent.shape[1] == packed_experts.hidden_size, (
            f"hidden dim {hidden_states_latent.shape[1]} != packed {packed_experts.hidden_size}"
        )
        assert token_selected_experts.shape == token_final_scales.shape, (
            "token_selected_experts and token_final_scales must have identical shape"
        )
        assert token_selected_experts.shape[0] == hidden_states_latent.shape[0], (
            "routing row count must match hidden_states_latent"
        )
        assert ep_size >= 1 and 0 <= ep_rank < ep_size, (
            f"expected 0 <= ep_rank < ep_size; got ep_rank={ep_rank}, ep_size={ep_size}"
        )
        assert tp_rank == packed_experts.tp_rank and tp_size == packed_experts.tp_size, (
            "tp_rank and tp_size must match packed_experts"
        )
        capturing = hidden_states_latent.is_cuda and torch.cuda.is_current_stream_capturing()
        if token_selected_experts.numel() and not capturing:
            total_experts = packed_experts.num_local_experts * ep_size
            lo = int(token_selected_experts.min().item())
            hi = int(token_selected_experts.max().item())
            assert 0 <= lo and hi < total_experts, (
                f"expert IDs must lie in [0, {total_experts}); got [{lo}, {hi}]"
            )


mxfp4_clamped_relu2_moe = Mxfp4ClampedRelu2Moe()
run_mxfp4_clamped_relu2_moe = mxfp4_clamped_relu2_moe
