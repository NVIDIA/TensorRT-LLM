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
"""528-byte/token FP8 sparse-MQA KV cache kernels and references for Mistral 5 Flash.

Each cached token occupies a 528-byte row:
``[K e4m3 (256 B) | V e4m3 (256 B) | 4 fp32 power-of-two ceiling scales (16 B)]``.
One scale covers each 128-element half of K or V: ``[sk0, sk1, sv0, sv1]``.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS

FP8_ROW_BYTES = 528
HEAD_DIM = 256
GROUP_SIZE = 128
NUM_GROUPS_PER_PART = HEAD_DIM // GROUP_SIZE
NUM_SCALES_PER_ROW = 2 * NUM_GROUPS_PER_PART
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN = -448.0
LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453

# 1,048,576 BF16 [K|V] rows = 1.0 GiB bounded prefill workspace (covers 1M context).
DEFAULT_PREFILL_WORKSPACE_ROWS = 1 << 20
DEFAULT_GATHER_QUERY_THRESHOLD = HEAD_DIM

_MAX_NUM_HEADS = 128
_BLOCK_N = 64
_MERGE_BLOCK_DV = 128
_KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)
_MIN_TOPK_PER_SPLIT = 128
_MIN_TOPK_PER_EXTRA_SPLIT = 256
_INT32_MAX = (1 << 31) - 1


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU/GPU reference implementations (deterministic, no Triton)
# ---------------------------------------------------------------------------


def _pow2_ceil_scale_f32(raw: torch.Tensor) -> torch.Tensor:
    """Round non-negative FP32 values up to the next IEEE-754 power of two."""
    clamped = raw.to(torch.float32).clamp(min=0.0).contiguous()
    bits = clamped.view(torch.int32)
    pow2_bits = (bits + 0x007FFFFF) & 0x7F800000
    return pow2_bits.view(torch.float32)


def quantize_kv_528b_ref(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> torch.Tensor:
    """Pack ``key`` and ``value`` (``[..., 256]``) into 528-byte ``uint8`` rows."""
    if not math.isfinite(scale_floor) or scale_floor < 0.0:
        raise ValueError(f"Expected finite non-negative scale_floor, got {scale_floor!r}.")
    if key.shape != value.shape:
        raise ValueError(f"Expected matching K/V shapes, got {key.shape} and {value.shape}.")
    if key.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected head dim {HEAD_DIM}, got {key.shape[-1]}.")

    leading = key.shape[:-1]
    amax_floor = FP8_E4M3_MAX * float(scale_floor)

    def _quant_part(part: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grouped = part.to(torch.float32).reshape(*leading, NUM_GROUPS_PER_PART, GROUP_SIZE)
        amax = grouped.abs().amax(dim=-1).clamp(min=amax_floor)
        scale = _pow2_ceil_scale_f32(amax / FP8_E4M3_MAX)
        inv_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
        quant = (
            (grouped * inv_scale.unsqueeze(-1))
            .clamp(FP8_E4M3_MIN, FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        return quant.reshape(*leading, HEAD_DIM), scale

    k_fp8, k_scales = _quant_part(key)
    v_fp8, v_scales = _quant_part(value)
    scales = torch.cat([k_scales, v_scales], dim=-1).contiguous()

    out = torch.empty((*leading, FP8_ROW_BYTES), dtype=torch.uint8, device=key.device)
    out[..., :HEAD_DIM] = k_fp8.view(torch.uint8)
    out[..., HEAD_DIM : 2 * HEAD_DIM] = v_fp8.view(torch.uint8)
    out[..., 2 * HEAD_DIM :] = scales.view(torch.uint8)
    return out


def dequantize_kv_528b_ref(rows_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack 528-byte ``uint8`` rows into FP32 ``(key, value)`` tensors of shape ``[..., 256]``."""
    if rows_u8.dtype != torch.uint8 or rows_u8.shape[-1] != FP8_ROW_BYTES:
        raise ValueError(
            f"Expected uint8 rows of {FP8_ROW_BYTES} bytes, got {rows_u8.dtype} {rows_u8.shape}."
        )
    leading = rows_u8.shape[:-1]
    k_fp8 = rows_u8[..., :HEAD_DIM].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    v_fp8 = (
        rows_u8[..., HEAD_DIM : 2 * HEAD_DIM]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    scales = rows_u8[..., 2 * HEAD_DIM :].contiguous().view(torch.float32)
    k_out = (
        k_fp8.reshape(*leading, NUM_GROUPS_PER_PART, GROUP_SIZE) * scales[..., :2, None]
    ).reshape(*leading, HEAD_DIM)
    v_out = (
        v_fp8.reshape(*leading, NUM_GROUPS_PER_PART, GROUP_SIZE) * scales[..., 2:, None]
    ).reshape(*leading, HEAD_DIM)
    return k_out, v_out


def _resolve_fp8_kv_layout(kv: torch.Tensor) -> tuple[bool, int, int, int, int]:
    """Resolve flat vs paged 528-byte FP8 KV buffer geometry.

    Returns ``(is_paged, page_size, total_slots, block_stride, row_stride)``.
    """
    if kv.ndim != 3:
        raise ValueError(f"Expected 3D FP8 KV tensor, got shape {tuple(kv.shape)}.")
    if kv.dtype != torch.uint8 or kv.shape[2] != FP8_ROW_BYTES:
        raise ValueError(
            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, got {kv.dtype} {tuple(kv.shape)}."
        )
    if kv.stride(2) != 1:
        raise ValueError(f"Expected contiguous last dim on FP8 KV, got strides {kv.stride()}.")
    if kv.data_ptr() % 4 != 0 or kv.stride(0) % 4 != 0:
        raise ValueError(
            f"Expected 4-byte aligned FP8 KV pointer and stride(0), got ptr%4={kv.data_ptr() % 4} "
            f"and strides {kv.stride()}."
        )
    if kv.shape[1] == 1:
        return False, 1, int(kv.shape[0]), int(kv.stride(0)), int(kv.stride(0))
    if kv.stride(1) != FP8_ROW_BYTES:
        raise ValueError(
            f"Rows inside a paged FP8 KV block must have stride {FP8_ROW_BYTES}, "
            f"got strides {kv.stride()}."
        )
    total_slots = int(kv.shape[0]) * int(kv.shape[1])
    if kv.stride(0) == int(kv.shape[1]) * FP8_ROW_BYTES:
        return False, 1, total_slots, int(kv.stride(0)), FP8_ROW_BYTES
    return True, int(kv.shape[1]), total_slots, int(kv.stride(0)), FP8_ROW_BYTES


def _index_fp8_rows_ref(kv_u8: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
    """Gather raw 528-byte rows from flat or strided paged FP8 KV buffers."""
    is_paged, _, total_slots, _, _ = _resolve_fp8_kv_layout(kv_u8)
    if total_slots == 0:
        return torch.zeros(
            (*slot_indices.shape, FP8_ROW_BYTES), dtype=torch.uint8, device=kv_u8.device
        )
    idx64 = slot_indices.to(torch.int64)
    valid = (idx64 >= 0) & (idx64 < total_slots)
    safe = torch.where(valid, idx64, 0)
    if is_paged or kv_u8.shape[1] > 1:
        block_size = int(kv_u8.shape[1])
        gathered = kv_u8[safe // block_size, safe % block_size]
    else:
        gathered = kv_u8[safe, 0]
    return torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))


def gather_bf16_528b_ref(
    kv_u8: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize selected 528-byte FP8 rows into a BF16 ``[num_rows, 1, 512]`` tensor."""
    if rows.ndim != 1:
        raise ValueError(f"Expected 1D rows tensor, got shape {tuple(rows.shape)}.")
    _, _, total_slots, _, _ = _resolve_fp8_kv_layout(kv_u8)
    num_rows = int(rows.shape[0])
    if out is None:
        out = torch.empty((num_rows, 1, 2 * HEAD_DIM), dtype=torch.bfloat16, device=kv_u8.device)
    else:
        if out.shape != (num_rows, 1, 2 * HEAD_DIM) or out.dtype != torch.bfloat16:
            raise ValueError(
                f"Expected bfloat16 out of shape {(num_rows, 1, 2 * HEAD_DIM)}, "
                f"got {out.dtype} {tuple(out.shape)}."
            )
    if num_rows == 0:
        return out
    raw_rows = _index_fp8_rows_ref(kv_u8, rows)
    k_f32, v_f32 = dequantize_kv_528b_ref(raw_rows)
    valid = (rows.to(torch.int64) >= 0) & (rows.to(torch.int64) < total_slots)
    kv_bf16 = torch.cat([k_f32, v_f32], dim=-1).to(torch.bfloat16)
    kv_bf16 = torch.where(valid.unsqueeze(-1), kv_bf16, torch.zeros_like(kv_bf16))
    out[:, 0, :].copy_(kv_bf16)
    return out


def _sparse_mqa_core_ref(
    q: torch.Tensor,
    k_f32: torch.Tensor,
    v_f32: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    total_slots: int,
    *,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 sparse-MQA attention with ``-1`` and ``topk_length`` masking."""
    s_q, h_q, d = q.shape
    index_topk = int(indices.shape[2])
    out_f32 = torch.zeros((s_q, h_q, d), dtype=torch.float32, device=q.device)
    max_logits = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    lse = torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device)
    if s_q == 0 or index_topk == 0 or total_slots == 0:
        return out_f32.to(q.dtype), max_logits, lse

    q_f32 = q.to(torch.float32)
    idx_2d = indices[:, 0, :].to(torch.int64)
    pos = torch.arange(index_topk, dtype=torch.int64, device=q.device).unsqueeze(0)
    mask = (idx_2d >= 0) & (idx_2d < total_slots)
    if topk_length is not None:
        eff_len = topk_length.to(torch.int64).clamp(min=0, max=index_topk).unsqueeze(1)
        mask = mask & (pos < eff_len)

    safe_idx = torch.where(mask, idx_2d, 0)
    k_sel = k_f32[safe_idx]  # [s_q, K, D]
    v_sel = v_f32[safe_idx]  # [s_q, K, D]

    logits = torch.einsum("qhd,qkd->qhk", q_f32, k_sel) * float(sm_scale)
    mask_qhk = mask.unsqueeze(1).expand(-1, h_q, -1)
    logits = logits.masked_fill(~mask_qhk, -float("inf"))

    row_max = logits.amax(dim=-1)
    has_valid = mask.any(dim=-1).unsqueeze(1).expand(-1, h_q)
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))
    weights = torch.where(mask_qhk, torch.exp(logits - safe_max.unsqueeze(-1)), 0.0)
    denom = weights.sum(dim=-1)
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    probs = weights / safe_denom.unsqueeze(-1)

    out_f32 = torch.where(
        has_valid.unsqueeze(-1),
        torch.einsum("qhk,qkd->qhd", probs, v_sel),
        torch.zeros_like(out_f32),
    )
    max_logits = torch.where(has_valid, row_max, max_logits)
    lse = torch.where(has_valid, row_max + torch.log(safe_denom), lse)
    return out_f32.to(q.dtype), max_logits, lse


def sparse_mqa_bf16_ref(
    q: torch.Tensor,
    kv_bf16: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    *,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for BF16 ``[S_kv, 1, 512]`` sparse MQA attention."""
    if kv_bf16.ndim != 3 or kv_bf16.shape[1] != 1 or kv_bf16.shape[2] != 2 * HEAD_DIM:
        raise ValueError(
            f"Expected BF16 KV shape (S_kv, 1, {2 * HEAD_DIM}), got {tuple(kv_bf16.shape)}."
        )
    k_f32 = kv_bf16[:, 0, :HEAD_DIM].to(torch.float32)
    v_f32 = kv_bf16[:, 0, HEAD_DIM:].to(torch.float32)
    return _sparse_mqa_core_ref(
        q, k_f32, v_f32, indices, sm_scale, int(kv_bf16.shape[0]), topk_length=topk_length
    )


def sparse_mqa_fp8_ref(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    *,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for 528-byte FP8 sparse MQA attention (flat or paged)."""
    if q.ndim != 3 or q.shape[2] != HEAD_DIM:
        raise ValueError(f"Expected q shape (S_q, H_q, {HEAD_DIM}), got {tuple(q.shape)}.")
    if indices.ndim != 3 or indices.shape[0] != q.shape[0] or indices.shape[1] != 1:
        raise ValueError(
            f"Expected indices shape ({q.shape[0]}, 1, K), got {tuple(indices.shape)}."
        )
    _, _, total_slots, _, _ = _resolve_fp8_kv_layout(kv_u8)
    s_q, h_q, d = q.shape
    index_topk = int(indices.shape[2])
    if s_q == 0 or index_topk == 0:
        return (
            torch.zeros((s_q, h_q, d), dtype=q.dtype, device=q.device),
            torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device),
            torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device),
        )

    # Gather only referenced rows so large sparse pools stay fast on CPU.
    idx_2d = indices[:, 0, :].to(torch.int64)
    pos = torch.arange(index_topk, dtype=torch.int64, device=q.device).unsqueeze(0)
    mask = (idx_2d >= 0) & (idx_2d < total_slots)
    if topk_length is not None:
        eff_len = topk_length.to(torch.int64).clamp(min=0, max=index_topk).unsqueeze(1)
        mask = mask & (pos < eff_len)

    raw_rows = _index_fp8_rows_ref(kv_u8, torch.where(mask, idx_2d, 0))
    k_sel, v_sel = dequantize_kv_528b_ref(raw_rows)

    q_f32 = q.to(torch.float32)
    logits = torch.einsum("qhd,qkd->qhk", q_f32, k_sel) * float(sm_scale)
    mask_qhk = mask.unsqueeze(1).expand(-1, h_q, -1)
    logits = logits.masked_fill(~mask_qhk, -float("inf"))

    row_max = logits.amax(dim=-1)
    has_valid = mask.any(dim=-1).unsqueeze(1).expand(-1, h_q)
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))
    weights = torch.where(mask_qhk, torch.exp(logits - safe_max.unsqueeze(-1)), 0.0)
    denom = weights.sum(dim=-1)
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    probs = weights / safe_denom.unsqueeze(-1)

    out_f32 = torch.where(
        has_valid.unsqueeze(-1),
        torch.einsum("qhk,qkd->qhd", probs, v_sel),
        torch.zeros((s_q, h_q, d), dtype=torch.float32, device=q.device),
    )
    max_logits = torch.where(
        has_valid,
        row_max,
        torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device),
    )
    lse = torch.where(
        has_valid,
        row_max + torch.log(safe_denom),
        torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device),
    )
    return out_f32.to(q.dtype), max_logits, lse


# ---------------------------------------------------------------------------
# Triton GPU kernels (64-bit addressing for >2 GiB / 1M-context pools)
# ---------------------------------------------------------------------------


@triton.jit
def _write_fp8_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    block_size_i64 = tl.cast(block_size, tl.int64)
    block_stride_i64 = tl.cast(block_stride, tl.int64)
    key_stride_i64 = tl.cast(key_stride, tl.int64)
    value_stride_i64 = tl.cast(value_stride, tl.int64)
    amax_floor_f32 = tl.cast(amax_floor, tl.float32)

    row = (
        cache_ptr
        + (slot // block_size_i64) * block_stride_i64
        + (slot % block_size_i64) * ROW_BYTES
    )
    scales = (row + 2 * HEAD_SIZE).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        if part == 0:
            src = key_ptr + token * key_stride_i64
        else:
            src = value_ptr + token * value_stride_i64
        for group in tl.static_range(HEAD_SIZE // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor_f32)
            scale = amax / 448.0
            tl.static_assert(scale.dtype == tl.float32)
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            quant = tl.clamp(x * quant_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                row + part * HEAD_SIZE + group * GROUP + cols,
                quant.to(tl.uint8, bitcast=True),
            )
            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)


def write_fp8_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize ``key`` and ``value`` (``[tokens, 256]``) into 528-byte paged rows."""
    if not torch.compiler.is_compiling():
        if not math.isfinite(scale_floor) or scale_floor < 0.0:
            raise ValueError(f"Expected finite non-negative scale_floor, got {scale_floor!r}.")
    if cache.ndim != 3 or cache.dtype != torch.uint8 or cache.shape[-1] != FP8_ROW_BYTES:
        raise ValueError(
            f"Expected 3D uint8 cache of {FP8_ROW_BYTES} B/row, got {cache.dtype} {tuple(cache.shape)}."
        )
    if cache.stride(1) != FP8_ROW_BYTES or cache.stride(2) != 1:
        raise ValueError(f"Rows inside a block must be contiguous, got strides {cache.stride()}.")
    if cache.data_ptr() % 4 != 0 or cache.stride(0) % 4 != 0:
        raise ValueError(
            f"Expected 4-byte aligned cache pointer and block stride, got ptr%4={cache.data_ptr() % 4} "
            f"and strides {cache.stride()}."
        )
    if key.shape[-1] != HEAD_DIM or value.shape[-1] != HEAD_DIM:
        raise ValueError(
            f"Expected K and V head dim {HEAD_DIM}, got {tuple(key.shape)} and {tuple(value.shape)}."
        )
    key_2d = key.reshape(-1, HEAD_DIM)
    value_2d = value.reshape(-1, HEAD_DIM)
    if key_2d.stride(-1) != 1 or value_2d.stride(-1) != 1:
        raise ValueError("K and V rows must be contiguous along the head dimension.")
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return
    _write_fp8_rows_kernel[(num_tokens,)](
        key_2d,
        value_2d,
        key_2d.stride(0),
        value_2d.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        FP8_E4M3_MAX * float(scale_floor),
        HEAD_SIZE=HEAD_DIM,
        GROUP=GROUP_SIZE,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )


@triton.jit
def _online_softmax_update(
    qk: tl.tensor,
    mask_h: tl.tensor,
    mask_kv: tl.tensor,
    e_max: tl.tensor,
    e_sum: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Perform one base-2 online-softmax tile update without a finite logit sentinel."""
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


@triton.jit
def _compute_bf16_tile(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_CONST: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    cur_head_i64 = cur_head.to(tl.int64)
    stride_q_token_i64 = tl.cast(stride_q_token, tl.int64)
    stride_q_head_i64 = tl.cast(stride_q_head, tl.int64)
    stride_kv_token_i64 = tl.cast(stride_kv_token, tl.int64)
    stride_indices_token_i64 = tl.cast(stride_indices_token, tl.int64)
    seq_kv_i64 = tl.cast(seq_kv, tl.int64)

    offs_d = tl.arange(0, HEAD_DIM_CONST)
    q = tl.load(
        q_ptr
        + cur_q * stride_q_token_i64
        + cur_head_i64[:, None] * stride_q_head_i64
        + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_CONST], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token_i64
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        idx64 = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
        mask_kv = mask_n & (idx64 >= 0) & (idx64 < seq_kv_i64)
        safe_idx = tl.where(mask_kv, idx64, 0)
        row_offs = safe_idx * stride_kv_token_i64

        k = tl.load(
            kv_ptr + row_offs[None, :] + offs_d[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        )
        qk = tl.dot(q, k) * sm_scale_log2
        p, re_scale, e_max, e_sum = _online_softmax_update(qk, mask_h, mask_kv, e_max, e_sum)

        v = tl.load(
            kv_ptr + row_offs[:, None] + (HEAD_DIM_CONST + offs_d)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)

    return acc, e_max, e_sum


@triton.jit
def _compute_fp8_tile(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_block: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_CONST: tl.constexpr,
    IS_PAGED: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Run the direct 528-byte FP8 sparse-MQA tile loop with factored group scales."""
    cur_head_i64 = cur_head.to(tl.int64)
    stride_q_token_i64 = tl.cast(stride_q_token, tl.int64)
    stride_q_head_i64 = tl.cast(stride_q_head, tl.int64)
    stride_kv_block_i64 = tl.cast(stride_kv_block, tl.int64)
    stride_kv_token_i64 = tl.cast(stride_kv_token, tl.int64)
    stride_indices_token_i64 = tl.cast(stride_indices_token, tl.int64)
    seq_kv_i64 = tl.cast(seq_kv, tl.int64)

    offs_g = tl.arange(0, GROUP_SIZE_CONST)
    q_base = q_ptr + cur_q * stride_q_token_i64 + cur_head_i64[:, None] * stride_q_head_i64
    q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(q_base + (GROUP_SIZE_CONST + offs_g)[None, :], mask=mask_h[:, None], other=0.0)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token_i64
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        idx64 = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
        mask_kv = mask_n & (idx64 >= 0) & (idx64 < seq_kv_i64)
        safe_idx = tl.where(mask_kv, idx64, 0)
        if IS_PAGED:
            row_offs = (safe_idx // PAGE_SIZE) * stride_kv_block_i64 + (
                safe_idx % PAGE_SIZE
            ) * stride_kv_token_i64
        else:
            row_offs = safe_idx * stride_kv_token_i64

        scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE_CONST
        sk0 = tl.load(scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
        sk1 = tl.load((scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
        sv0 = tl.load((scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
        sv1 = tl.load((scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)

        k0 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        k1 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE_CONST + offs_g)[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * sm_scale_log2
        p, re_scale, e_max, e_sum = _online_softmax_update(qk, mask_h, mask_kv, e_max, e_sum)

        v0 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE_CONST + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        v1 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE_CONST + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

    return acc0, acc1, e_max, e_sum


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_final_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_CONST: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk)
    loop_end = tl.maximum(loop_end, 0)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM_CONST=HEAD_DIM_CONST,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    cur_head_i64 = cur_head.to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM_CONST)
    out_vals = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
        out_ptr.dtype.element_ty
    )
    tl.store(
        out_ptr
        + cur_q * tl.cast(stride_out_token, tl.int64)
        + cur_head_i64[:, None] * tl.cast(stride_out_head, tl.int64)
        + offs_d[None, :],
        out_vals,
        mask=mask_h[:, None],
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * tl.cast(stride_lse_token, tl.int64) + cur_head_i64 * tl.cast(
        stride_lse_head, tl.int64
    )
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_split_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    sm_scale_log2: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_CONST: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM_CONST=HEAD_DIM_CONST,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    cur_head_i64 = cur_head.to(tl.int64)
    split_id_i64 = split_id.to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM_CONST)
    tl.store(
        mid_out_ptr
        + cur_q * tl.cast(stride_mid_token, tl.int64)
        + cur_head_i64[:, None] * tl.cast(stride_mid_head, tl.int64)
        + split_id_i64 * tl.cast(stride_mid_split, tl.int64)
        + offs_d[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    mlse_off = (
        cur_q * tl.cast(stride_mlse_token, tl.int64)
        + cur_head_i64 * tl.cast(stride_mlse_head, tl.int64)
        + split_id_i64 * tl.cast(stride_mlse_split, tl.int64)
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_final_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_block: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_CONST: tl.constexpr,
    IS_PAGED: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk)
    loop_end = tl.maximum(loop_end, 0)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE_CONST=GROUP_SIZE_CONST,
        IS_PAGED=IS_PAGED,
        PAGE_SIZE=PAGE_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    cur_head_i64 = cur_head.to(tl.int64)
    offs_g = tl.arange(0, GROUP_SIZE_CONST)
    out_base = (
        out_ptr
        + cur_q * tl.cast(stride_out_token, tl.int64)
        + cur_head_i64[:, None] * tl.cast(stride_out_head, tl.int64)
    )
    tl.store(
        out_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(out_ptr.dtype.element_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (GROUP_SIZE_CONST + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(out_ptr.dtype.element_ty),
        mask=mask_h[:, None],
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * tl.cast(stride_lse_token, tl.int64) + cur_head_i64 * tl.cast(
        stride_lse_head, tl.int64
    )
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_split_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_block: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    sm_scale_log2: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_CONST: tl.constexpr,
    IS_PAGED: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q).to(tl.int32), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE_CONST=GROUP_SIZE_CONST,
        IS_PAGED=IS_PAGED,
        PAGE_SIZE=PAGE_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    cur_head_i64 = cur_head.to(tl.int64)
    split_id_i64 = split_id.to(tl.int64)
    offs_g = tl.arange(0, GROUP_SIZE_CONST)
    mid_base = (
        mid_out_ptr
        + cur_q * tl.cast(stride_mid_token, tl.int64)
        + cur_head_i64[:, None] * tl.cast(stride_mid_head, tl.int64)
        + split_id_i64 * tl.cast(stride_mid_split, tl.int64)
    )
    tl.store(
        mid_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    tl.store(
        mid_base + (GROUP_SIZE_CONST + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    mlse_off = (
        cur_q * tl.cast(stride_mlse_token, tl.int64)
        + cur_head_i64 * tl.cast(stride_mlse_head, tl.int64)
        + split_id_i64 * tl.cast(stride_mlse_split, tl.int64)
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)


@triton.jit(do_not_specialize=["h_q"])
def _sparse_mqa_merge_kernel(
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    h_q: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DV_TILE: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_dv_tile = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q
    cur_head_i64 = cur_head.to(tl.int64)
    offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    max_l = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)

    stride_mid_split_i64 = tl.cast(stride_mid_split, tl.int64)
    stride_mlse_split_i64 = tl.cast(stride_mlse_split, tl.int64)
    mid_base = (
        mid_out_ptr
        + cur_q * tl.cast(stride_mid_token, tl.int64)
        + cur_head_i64[:, None] * tl.cast(stride_mid_head, tl.int64)
    )
    mlse_base = cur_q * tl.cast(stride_mlse_token, tl.int64) + cur_head_i64 * tl.cast(
        stride_mlse_head, tl.int64
    )

    for s in tl.static_range(NUM_KV_SPLITS):
        tv = tl.load(
            mid_base + s * stride_mid_split_i64 + offs_dv[None, :],
            mask=mask_h[:, None],
            other=0.0,
        )
        tlogic = tl.load(
            mid_lse_ptr + mlse_base + s * stride_mlse_split_i64,
            mask=mask_h,
            other=-float("inf"),
        )
        tmax = tl.load(
            mid_max_ptr + mlse_base + s * stride_mlse_split_i64,
            mask=mask_h,
            other=-float("inf"),
        )
        max_l = tl.maximum(max_l, tmax)
        n_e_max = tl.maximum(tlogic, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        old_scale = tl.exp(e_max - safe_max)
        exp_logic = tl.exp(tlogic - safe_max)
        acc = acc * old_scale[:, None] + exp_logic[:, None] * tv
        e_sum = e_sum * old_scale + exp_logic
        e_max = n_e_max

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    tl.store(
        out_ptr
        + cur_q * tl.cast(stride_out_token, tl.int64)
        + cur_head_i64[:, None] * tl.cast(stride_out_head, tl.int64)
        + offs_dv[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(out_ptr.dtype.element_ty),
        mask=mask_h[:, None],
    )
    if cur_dv_tile == 0:
        lse = tl.where(has_valid, e_max + tl.log(e_sum_safe), float("inf"))
        lse_off = cur_q * tl.cast(stride_lse_token, tl.int64) + cur_head_i64 * tl.cast(
            stride_lse_head, tl.int64
        )
        tl.store(lse_ptr + lse_off, lse, mask=mask_h)
        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["s_kv", "num_rows"],
    do_not_specialize_on_alignment=["rows_ptr"],
)
def _gather_mqa_fp8_rows_kernel(
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    kv_block_stride: tl.tensor,
    kv_row_stride: tl.tensor,
    s_kv: tl.tensor,
    rows_ptr: tl.tensor,
    num_rows: tl.tensor,
    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
    GROUP_SIZE_CONST: tl.constexpr,
    IS_PAGED: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if row >= tl.cast(num_rows, tl.int64):
        return
    idx = tl.load(rows_ptr + row).to(tl.int64)
    s_kv_i64 = tl.cast(s_kv, tl.int64)
    valid = (idx >= 0) & (idx < s_kv_i64)
    safe_idx = tl.where(valid, idx, 0)
    if IS_PAGED:
        src_off = (safe_idx // PAGE_SIZE) * tl.cast(kv_block_stride, tl.int64) + (
            safe_idx % PAGE_SIZE
        ) * tl.cast(kv_row_stride, tl.int64)
    else:
        src_off = safe_idx * tl.cast(kv_row_stride, tl.int64)
    dst_base = out_ptr + row * tl.cast(out_row_stride, tl.int64)
    cols = tl.arange(0, GROUP_SIZE_CONST)
    scale_base = kv_u8_ptr + src_off + 4 * GROUP_SIZE_CONST
    for g in tl.static_range(4):
        scale = tl.load(
            (scale_base + g * 4).to(tl.pointer_type(tl.float32)),
            mask=valid,
            other=0.0,
        )
        vals = tl.load(
            kv_fp8_ptr + src_off + g * GROUP_SIZE_CONST + cols,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dst_base + g * GROUP_SIZE_CONST + cols,
            (vals * scale).to(tl.bfloat16),
        )


@functools.lru_cache(maxsize=32)
def _get_sm_count(device_index: int | None) -> int:
    idx = 0 if device_index is None else int(device_index)
    return int(torch.cuda.get_device_properties(idx).multi_processor_count)


@functools.lru_cache(maxsize=256)
def _choose_num_kv_splits(
    num_tokens: int, num_head_groups: int, index_topk: int, sm_count: int
) -> int:
    baseline = num_tokens * num_head_groups
    if baseline <= 0 or index_topk <= _MIN_TOPK_PER_SPLIT:
        return 1
    max_useful = min(
        triton.next_power_of_2(max(1, index_topk // _MIN_TOPK_PER_SPLIT)),
        max(_KV_SPLITS_CANDIDATES),
    )
    num_splits = 1
    while num_splits < max_useful and (
        baseline * num_splits < sm_count
        or (
            baseline * num_splits < 2 * sm_count
            and index_topk // num_splits > _MIN_TOPK_PER_EXTRA_SPLIT
        )
    ):
        num_splits *= 2
    return num_splits


def _block_h_for(num_heads: int) -> int:
    return min(64, max(16, triton.next_power_of_2(num_heads)))


def _run_sparse_mqa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn_sink is not None:
        raise ValueError(
            f"Triton sparse MQA does not support attn_sink, got {tuple(attn_sink.shape)}."
        )
    if q.ndim != 3 or kv.ndim != 3 or indices.ndim != 3:
        raise ValueError(
            f"Expected 3D q, kv, and indices, got {tuple(q.shape)}, "
            f"{tuple(kv.shape)}, and {tuple(indices.shape)}."
        )
    if q.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q, got {q.dtype}.")
    s_q, h_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head dim {HEAD_DIM}, got {d}.")
    if not 1 <= h_q <= _MAX_NUM_HEADS:
        raise ValueError(f"Expected 1..{_MAX_NUM_HEADS} query heads, got {h_q}.")
    if indices.shape[0] != s_q or indices.shape[1] != 1:
        raise ValueError(f"Expected indices shape ({s_q}, 1, K), got {tuple(indices.shape)}.")
    if q.stride(-1) != 1 or kv.stride(-1) != 1 or indices.stride(-1) != 1:
        raise ValueError(
            f"Expected contiguous last dim on q, kv, and indices, got strides "
            f"{q.stride()}, {kv.stride()}, and {indices.stride()}."
        )
    if topk_length is not None:
        if topk_length.ndim != 1 or topk_length.shape[0] != s_q or topk_length.stride(-1) != 1:
            raise ValueError(
                f"Expected contiguous 1D topk_length of length {s_q}, got shape "
                f"{tuple(topk_length.shape)} and strides {topk_length.stride()}."
            )

    if is_fp8:
        is_paged, page_size, total_slots, kv_block_stride, kv_row_stride = _resolve_fp8_kv_layout(
            kv
        )
    else:
        if kv.shape[1] != 1 or kv.dtype != torch.bfloat16 or kv.shape[2] != 2 * HEAD_DIM:
            raise ValueError(
                f"Expected bfloat16 KV of shape (S_kv, 1, {2 * HEAD_DIM}), "
                f"got {kv.dtype} {tuple(kv.shape)}."
            )
        is_paged, page_size, total_slots, kv_block_stride, kv_row_stride = (
            False,
            1,
            int(kv.shape[0]),
            int(kv.stride(0)),
            int(kv.stride(0)),
        )

    if out is None:
        out = torch.empty((s_q, h_q, HEAD_DIM), dtype=q.dtype, device=q.device)
    else:
        if out.shape != (s_q, h_q, HEAD_DIM) or out.dtype != q.dtype or out.stride(-1) != 1:
            raise ValueError(
                f"Expected contiguous-last-dim out of dtype {q.dtype} and shape "
                f"{(s_q, h_q, HEAD_DIM)}, got {out.dtype} {tuple(out.shape)} {out.stride()}."
            )
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out, max_logits, lse

    block_h = _block_h_for(h_q)
    num_head_groups = triton.cdiv(h_q, block_h)
    index_topk = int(indices.shape[2])
    if num_splits is None or num_splits <= 0:
        sm_count = _get_sm_count(q.device.index)
        num_splits = _choose_num_kv_splits(s_q, num_head_groups, index_topk, sm_count)
    else:
        num_splits = min(int(num_splits), max(_KV_SPLITS_CANDIDATES))

    has_topk_length = topk_length is not None
    topk_len_arg = topk_length if topk_length is not None else q
    sm_scale_log2 = float(sm_scale) * LOG2E
    num_warps = 4 if block_h <= 32 else 8

    if num_splits == 1:
        grid = (s_q, num_head_groups)
        if is_fp8:
            _sparse_mqa_fp8_final_kernel[grid](
                q,
                kv.view(torch.float8_e4m3fn),
                kv,
                indices,
                topk_len_arg,
                out,
                max_logits,
                lse,
                total_slots,
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv_block_stride,
                kv_row_stride,
                indices.stride(0),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_BLOCK_N,
                GROUP_SIZE_CONST=GROUP_SIZE,
                IS_PAGED=is_paged,
                PAGE_SIZE=page_size,
                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=2,
            )
        else:
            _sparse_mqa_bf16_final_kernel[grid](
                q,
                kv,
                indices,
                topk_len_arg,
                out,
                max_logits,
                lse,
                total_slots,
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv_row_stride,
                indices.stride(0),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_BLOCK_N,
                HEAD_DIM_CONST=HEAD_DIM,
                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=2,
            )
        return out, max_logits, lse

    mid_out = torch.empty((s_q, h_q, num_splits, HEAD_DIM), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    mid_max = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    split_grid = (s_q, num_head_groups, num_splits)
    if is_fp8:
        _sparse_mqa_fp8_split_kernel[split_grid](
            q,
            kv.view(torch.float8_e4m3fn),
            kv,
            indices,
            topk_len_arg,
            mid_out,
            mid_lse,
            mid_max,
            total_slots,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv_block_stride,
            kv_row_stride,
            indices.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=_BLOCK_N,
            GROUP_SIZE_CONST=GROUP_SIZE,
            IS_PAGED=is_paged,
            PAGE_SIZE=page_size,
            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )
    else:
        _sparse_mqa_bf16_split_kernel[split_grid](
            q,
            kv,
            indices,
            topk_len_arg,
            mid_out,
            mid_lse,
            mid_max,
            total_slots,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv_row_stride,
            indices.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=_BLOCK_N,
            HEAD_DIM_CONST=HEAD_DIM,
            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )

    num_dv_tiles = HEAD_DIM // _MERGE_BLOCK_DV
    _sparse_mqa_merge_kernel[(s_q, num_head_groups, num_dv_tiles)](
        mid_out,
        mid_lse,
        mid_max,
        out,
        max_logits,
        lse,
        h_q,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        NUM_KV_SPLITS=num_splits,
        BLOCK_H=block_h,
        BLOCK_DV_TILE=_MERGE_BLOCK_DV,
        num_warps=4,
    )
    return out, max_logits, lse


def triton_sparse_mqa_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Triton BF16 sparse MQA attention on ``[S_kv, 1, 512]`` rows."""
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=False,
    )


def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Triton 528-byte FP8 sparse MQA attention on flat or paged KV pools."""
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=True,
    )


def triton_sparse_mqa_fp8_gather_bf16(
    kv: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize selected 528-byte FP8 rows into BF16 ``[num_rows, 1, 512]``."""
    is_paged, page_size, total_slots, kv_block_stride, kv_row_stride = _resolve_fp8_kv_layout(kv)
    if rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64) or rows.stride(-1) != 1:
        raise ValueError(
            f"Expected contiguous 1D int32/int64 rows, got {rows.dtype} "
            f"{tuple(rows.shape)} {rows.stride()}."
        )
    num_rows = int(rows.shape[0])
    if out is None:
        out = torch.empty((num_rows, 1, 2 * HEAD_DIM), dtype=torch.bfloat16, device=kv.device)
    else:
        if (
            out.shape != (num_rows, 1, 2 * HEAD_DIM)
            or out.dtype != torch.bfloat16
            or out.stride(-1) != 1
        ):
            raise ValueError(
                f"Expected contiguous-last-dim bfloat16 out of shape {(num_rows, 1, 2 * HEAD_DIM)}, "
                f"got {out.dtype} {tuple(out.shape)} {out.stride()}."
            )
    if num_rows == 0:
        return out
    _gather_mqa_fp8_rows_kernel[(num_rows,)](
        kv.view(torch.float8_e4m3fn),
        kv,
        kv_block_stride,
        kv_row_stride,
        total_slots,
        rows,
        num_rows,
        out,
        out.stride(0),
        GROUP_SIZE_CONST=GROUP_SIZE,
        IS_PAGED=is_paged,
        PAGE_SIZE=page_size,
        num_warps=2,
    )
    return out


# ---------------------------------------------------------------------------
# High-level decoder entrypoints (graph-safe decode + bounded-workspace prefill)
# ---------------------------------------------------------------------------


def resolve_sparse_mqa_block_table(
    attn_metadata: Any,
    *,
    layer_idx: int,
    kv_cache_manager: Any | None = None,
    num_seqs: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Return ``(block_table [B, max_blocks], tokens_per_block)`` for ``layer_idx``."""
    tokens_per_block = int(
        getattr(attn_metadata, "tokens_per_block", None)
        or (getattr(kv_cache_manager, "tokens_per_block", None) if kv_cache_manager else None)
        or 32
    )
    block_table = getattr(attn_metadata, "block_table", None)
    if block_table is None:
        block_table = getattr(attn_metadata, "block_ids_per_seq", None)
    if block_table is not None:
        table = block_table if num_seqs is None else block_table[:num_seqs]
        return table, tokens_per_block

    raw_offsets = getattr(attn_metadata, "kv_cache_block_offsets", None)
    if raw_offsets is None:
        raise ValueError("attn_metadata provides neither block_table nor kv_cache_block_offsets.")
    if raw_offsets.ndim != 4:
        raise ValueError(
            f"Expected 4D kv_cache_block_offsets, got shape {tuple(raw_offsets.shape)}."
        )

    pool_mapping = getattr(attn_metadata, "host_kv_cache_pool_mapping", None)
    layer_offsets = getattr(kv_cache_manager, "layer_offsets", None) if kv_cache_manager else None
    local_layer = int(layer_offsets[layer_idx]) if layer_offsets is not None else int(layer_idx)
    pool_idx = int(pool_mapping[local_layer, 0].item()) if pool_mapping is not None else 0

    if kv_cache_manager is not None and hasattr(kv_cache_manager, "get_layer_page_index_scale"):
        slot_scale = int(kv_cache_manager.get_layer_page_index_scale(layer_idx))
    elif kv_cache_manager is not None and hasattr(kv_cache_manager, "index_scales"):
        slot_scale = int(kv_cache_manager.index_scales[pool_idx])
    else:
        slot_scale = 1

    seq_count = (
        int(num_seqs)
        if num_seqs is not None
        else int(getattr(attn_metadata, "num_seqs", raw_offsets.shape[1]))
    )
    # Integer division removes both the coalesced scale and layer offset in [0, scale).
    return raw_offsets[pool_idx, :seq_count, 0] // slot_scale, tokens_per_block


def build_sparse_mqa_slot_mapping(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    tokens_per_block: int,
    num_tokens: int,
    is_pure_decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute device-side ``(slot_mapping [T], request_ids [T])`` with zero host syncs."""
    device = block_table.device
    num_seqs = int(block_table.shape[0])
    if num_tokens == 0 or num_seqs == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=device)
        return empty, empty

    seq_i64 = seq_lens[:num_seqs].to(device=device, dtype=torch.int64)
    kv_i64 = kv_lens[:num_seqs].to(device=device, dtype=torch.int64)
    if is_pure_decode and num_tokens == num_seqs:
        requests = torch.arange(num_seqs, dtype=torch.int64, device=device)
        positions = kv_i64 - 1
    else:
        starts = torch.cumsum(seq_i64, dim=0) - seq_i64
        rows = torch.arange(num_tokens, dtype=torch.int64, device=device)
        requests = torch.repeat_interleave(
            torch.arange(num_seqs, dtype=torch.int64, device=device),
            seq_i64,
            output_size=num_tokens,
        )
        positions = (kv_i64 - seq_i64)[requests] + rows - starts[requests]

    valid = positions >= 0
    safe_pos = torch.where(valid, positions, 0)
    logical_pages = safe_pos // tokens_per_block
    within_pages = safe_pos % tokens_per_block
    max_pages = int(block_table.shape[1])
    in_table = valid & (logical_pages < max_pages)
    safe_pages = torch.where(in_table, logical_pages, 0)
    phys_pages = block_table[requests, safe_pages].to(torch.int64)
    slots = phys_pages * tokens_per_block + within_pages
    slot_mapping = torch.where(in_table, slots, -1)
    return slot_mapping, requests


def map_request_indices_to_slots(
    indices: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    *,
    tokens_per_block: int,
    num_pool_slots: int | None = None,
) -> torch.Tensor:
    """Convert request-local token positions ``[T, (1,) K]`` into pool slot IDs without host sync."""
    squeezed = indices.ndim == 2
    idx_2d = indices if squeezed else indices[:, 0, :]
    valid = idx_2d >= 0
    safe_pos = torch.where(valid, idx_2d, 0).to(torch.int64)
    logical_pages = safe_pos // tokens_per_block
    within_pages = safe_pos % tokens_per_block
    max_pages = int(block_table.shape[1])
    in_table = valid & (logical_pages < max_pages)
    safe_pages = torch.where(in_table, logical_pages, 0)
    phys_pages = block_table[requests.to(torch.int64).unsqueeze(1), safe_pages].to(torch.int64)
    slots = phys_pages * tokens_per_block + within_pages
    out_dtype = (
        torch.int64 if num_pool_slots is not None and num_pool_slots > _INT32_MAX else torch.int32
    )
    mapped = torch.where(in_table, slots, -1).to(out_dtype)
    return mapped if squeezed else mapped.unsqueeze(1)


def _append_sparse_mqa_fp8_kv_ref(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    if (
        kv_cache_u8.ndim != 3
        or kv_cache_u8.dtype != torch.uint8
        or kv_cache_u8.shape[2] != FP8_ROW_BYTES
    ):
        raise ValueError(
            f"Expected 3D uint8 cache of {FP8_ROW_BYTES} B/row, "
            f"got {kv_cache_u8.dtype} {tuple(kv_cache_u8.shape)}."
        )
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return
    packed = quantize_kv_528b_ref(
        key.reshape(-1, HEAD_DIM)[:num_tokens],
        value.reshape(-1, HEAD_DIM)[:num_tokens],
        scale_floor=scale_floor,
    )
    slots = slot_mapping.to(torch.int64)
    valid = slots >= 0
    if not bool(valid.any()):
        return
    valid_slots = slots[valid]
    block_size = int(kv_cache_u8.shape[1])
    kv_cache_u8[valid_slots // block_size, valid_slots % block_size] = packed[valid]


def _sparse_mqa_fp8_attention_ref(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
    idx_3d = indices.unsqueeze(1) if indices.ndim == 2 else indices
    res_out, max_logits, lse = sparse_mqa_fp8_ref(
        q,
        kv_cache_u8,
        idx_3d,
        scale,
        topk_length=topk_length,
    )
    if out is not None:
        out.copy_(res_out)
        res_out = out
    result = (res_out, max_logits, lse)
    return result if return_lse else result[0]


class AppendSparseMqaFp8Kv(OpWrapper):
    """Quantize and write ``key``/``value`` into 528-byte paged FP8 KV slots."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="paged FP8 KV append with valid and -1 masked slots",
            spec=dict(num_pages=4, block_size=32, num_tokens=16, masked=True),
        ),
        Cell(
            why="64-token paged FP8 KV append covering non-contiguous slot writes",
            spec=dict(num_pages=8, block_size=64, num_tokens=48, masked=False),
        ),
    )

    note = """
    Writes packed 528-byte rows (256-byte FP8 K, 256-byte FP8 V, and four FP32
    power-of-two ceiling scales) into the paged KV buffer. Slots with index ``-1``
    are skipped.
    """

    def __call__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        scale_floor: float = 0.0,
    ) -> None:
        if kv_cache_u8.is_cuda:
            write_fp8_rows(key, value, kv_cache_u8, slot_mapping, scale_floor=scale_floor)
            return
        _append_sparse_mqa_fp8_kv_ref(
            key, value, kv_cache_u8, slot_mapping, scale_floor=scale_floor
        )

    def reference(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        scale_floor: float = 0.0,
    ) -> None:
        _append_sparse_mqa_fp8_kv_ref(
            key, value, kv_cache_u8, slot_mapping, scale_floor=scale_floor
        )

    def is_valid(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        scale_floor: float = 0.0,
    ) -> None:
        assert scale_floor >= 0.0, f"scale_floor must be non-negative; got {scale_floor}"
        assert (
            kv_cache_u8.ndim == 3
            and kv_cache_u8.dtype == torch.uint8
            and kv_cache_u8.shape[2] == FP8_ROW_BYTES
        ), f"kv_cache_u8 must be 3D uint8 [..., {FP8_ROW_BYTES}]"
        assert slot_mapping.ndim == 1, "slot_mapping must be 1D"
        assert key.shape[-1] == HEAD_DIM and value.shape[-1] == HEAD_DIM, (
            f"key and value must have last dim {HEAD_DIM}"
        )


append_sparse_mqa_fp8_kv = AppendSparseMqaFp8Kv()


class SparseMqaFp8Attention(OpWrapper):
    """Run CUDA-graph-safe 528-byte FP8 sparse MQA attention on CUDA or CPU reference."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows with 8 query heads (TP8) and masked -1 slots",
            spec=dict(s_q=4, h_q=8, num_pages=4, block_size=32, topk=64, num_splits=1),
        ),
        Cell(
            why="decode rows with 16 query heads (TP4) and split-KV reduction",
            spec=dict(s_q=8, h_q=16, num_pages=8, block_size=64, topk=256, num_splits=4),
        ),
        Cell(
            why="decode rows with 32 query heads (TP2/ADP) and per-row topk_length cap",
            spec=dict(
                s_q=4,
                h_q=32,
                num_pages=8,
                block_size=64,
                topk=128,
                num_splits=1,
                use_topk_length=True,
            ),
        ),
    )

    note = """
    Token-sparse multi-query attention over packed 528-byte FP8 KV pools. Uses int64
    byte offsets to support pools larger than 2 GiB and skips ``-1`` indices without
    host synchronization.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        indices: torch.Tensor,
        *,
        sm_scale: float | None = None,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        num_splits: int | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
        idx_3d = indices.unsqueeze(1) if indices.ndim == 2 else indices
        if q.is_cuda:
            result = triton_sparse_mqa_fp8_fwd(
                q,
                kv_cache_u8,
                idx_3d,
                scale,
                topk_length=topk_length,
                out=out,
                num_splits=num_splits,
            )
            return result if return_lse else result[0]
        return _sparse_mqa_fp8_attention_ref(
            q,
            kv_cache_u8,
            indices,
            sm_scale=sm_scale,
            topk_length=topk_length,
            out=out,
            return_lse=return_lse,
        )

    def reference(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        indices: torch.Tensor,
        *,
        sm_scale: float | None = None,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        num_splits: int | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact FP32 sparse-MQA reference over dequantized 528-byte rows.

        ``num_splits`` is ignored because the reference computes a single full reduction.
        """
        del num_splits
        return _sparse_mqa_fp8_attention_ref(
            q,
            kv_cache_u8,
            indices,
            sm_scale=sm_scale,
            topk_length=topk_length,
            out=out,
            return_lse=return_lse,
        )

    def is_valid(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        indices: torch.Tensor,
        *,
        sm_scale: float | None = None,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        num_splits: int | None = None,
        return_lse: bool = False,
    ) -> None:
        del sm_scale, return_lse
        assert q.ndim == 3 and q.shape[2] == HEAD_DIM, f"q must have shape [S_q, H_q, {HEAD_DIM}]"
        assert 1 <= q.shape[1] <= _MAX_NUM_HEADS, f"H_q must be in [1, {_MAX_NUM_HEADS}]"
        assert (
            kv_cache_u8.ndim == 3
            and kv_cache_u8.dtype == torch.uint8
            and kv_cache_u8.shape[2] == FP8_ROW_BYTES
        ), f"kv_cache_u8 must be 3D uint8 [..., {FP8_ROW_BYTES}]"
        idx_3d = indices.unsqueeze(1) if indices.ndim == 2 else indices
        assert idx_3d.ndim == 3 and idx_3d.shape[0] == q.shape[0] and idx_3d.shape[1] == 1, (
            "indices must have shape [S_q, K] or [S_q, 1, K]"
        )
        if topk_length is not None:
            assert topk_length.shape == (q.shape[0],), "topk_length must have shape [S_q]"
        if out is not None:
            assert out.shape == q.shape and out.dtype == q.dtype, "out must match q shape and dtype"
        if num_splits is not None:
            assert num_splits >= 1, f"num_splits must be >= 1; got {num_splits}"


sparse_mqa_fp8_attention = SparseMqaFp8Attention()


class SparseMqaFp8PrefillRequest(OpWrapper):
    """Run single-request prefill using bounded BF16 gather with seamless FP8 fallback."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="long-query prefill selecting bounded BF16 gather path",
            spec=dict(
                query_len=32,
                seq_len=64,
                h_q=16,
                topk=64,
                max_workspace_rows=128,
                gather_query_threshold=8,
            ),
        ),
        Cell(
            why="short-query prefill exceeding workspace cap using direct FP8 path",
            spec=dict(
                query_len=4,
                seq_len=64,
                h_q=16,
                topk=64,
                max_workspace_rows=32,
                gather_query_threshold=256,
            ),
        ),
    )

    note = """
    Uses BF16 gather plus ``triton_sparse_mqa_fwd`` when ``query_len`` amortizes
    dequantization and ``seq_len`` fits inside the workspace cap. Routes larger
    sequences directly to ``triton_sparse_mqa_fp8_fwd`` to prevent workspace OOM.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        seq_slot_rows: torch.Tensor,
        req_indices: torch.Tensor,
        *,
        sm_scale: float | None = None,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        bf16_workspace: torch.Tensor | None = None,
        max_workspace_rows: int = DEFAULT_PREFILL_WORKSPACE_ROWS,
        gather_query_threshold: int = DEFAULT_GATHER_QUERY_THRESHOLD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
        idx_3d = req_indices.unsqueeze(1) if req_indices.ndim == 2 else req_indices
        query_len = int(q.shape[0])
        seq_len = int(seq_slot_rows.shape[0])
        ws_cap = (
            int(bf16_workspace.shape[0]) if bf16_workspace is not None else int(max_workspace_rows)
        )

        use_bf16_gather = (
            query_len > 0
            and seq_len > 0
            and query_len * int(gather_query_threshold) > seq_len
            and seq_len <= ws_cap
        )

        if use_bf16_gather:
            in_bounds = (idx_3d >= 0) & (idx_3d < seq_len)
            safe_idx = torch.where(in_bounds, idx_3d.to(torch.int64), 0)
            valid_slot = in_bounds & (seq_slot_rows[safe_idx] >= 0)
            gather_idx = torch.where(valid_slot, idx_3d, torch.full_like(idx_3d, -1))
            ws_view = (
                bf16_workspace[:seq_len]
                if bf16_workspace is not None
                else torch.empty((seq_len, 1, 2 * HEAD_DIM), dtype=torch.bfloat16, device=q.device)
            )
            if q.is_cuda:
                triton_sparse_mqa_fp8_gather_bf16(kv_cache_u8, seq_slot_rows, out=ws_view)
                return triton_sparse_mqa_fwd(
                    q,
                    ws_view,
                    gather_idx,
                    scale,
                    topk_length=topk_length,
                    out=out,
                )
            gather_bf16_528b_ref(kv_cache_u8, seq_slot_rows, out=ws_view)
            res_out, max_logits, lse = sparse_mqa_bf16_ref(
                q, ws_view, gather_idx, scale, topk_length=topk_length
            )
            if out is not None:
                out.copy_(res_out)
                res_out = out
            return res_out, max_logits, lse

        # Direct FP8 fallback for short queries or seq_len > workspace cap.
        idx64 = idx_3d.to(torch.int64)
        if seq_len == 0:
            mapped_slots = torch.full_like(idx64, -1)
        else:
            valid = (idx64 >= 0) & (idx64 < seq_len)
            safe = torch.where(valid, idx64, 0)
            mapped_slots = torch.where(
                valid,
                seq_slot_rows[safe].to(torch.int64),
                torch.full_like(safe, -1),
            )
        _, _, total_slots, _, _ = _resolve_fp8_kv_layout(kv_cache_u8)
        slot_dtype = torch.int64 if total_slots > _INT32_MAX else torch.int32
        pool_indices = mapped_slots.to(slot_dtype)
        return sparse_mqa_fp8_attention(
            q,
            kv_cache_u8,
            pool_indices,
            sm_scale=scale,
            topk_length=topk_length,
            out=out,
            return_lse=True,
        )

    def reference(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        seq_slot_rows: torch.Tensor,
        req_indices: torch.Tensor,
        *,
        sm_scale: float | None = None,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        bf16_workspace: torch.Tensor | None = None,
        max_workspace_rows: int = DEFAULT_PREFILL_WORKSPACE_ROWS,
        gather_query_threshold: int = DEFAULT_GATHER_QUERY_THRESHOLD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact FP32 sparse-MQA prefill reference over request-mapped FP8 KV slots.

        ``bf16_workspace``, ``max_workspace_rows``, and ``gather_query_threshold`` are
        ignored because the reference always gathers dequantized FP32 rows directly.
        """
        del bf16_workspace, max_workspace_rows, gather_query_threshold
        scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
        idx_3d = req_indices.unsqueeze(1) if req_indices.ndim == 2 else req_indices
        seq_len = int(seq_slot_rows.shape[0])
        idx64 = idx_3d.to(torch.int64)
        if seq_len == 0:
            mapped_slots = torch.full_like(idx64, -1)
        else:
            valid = (idx64 >= 0) & (idx64 < seq_len)
            safe = torch.where(valid, idx64, 0)
            mapped_slots = torch.where(
                valid,
                seq_slot_rows[safe].to(torch.int64),
                torch.full_like(safe, -1),
            )
        res_out, max_logits, lse = sparse_mqa_fp8_ref(
            q,
            kv_cache_u8,
            mapped_slots,
            scale,
            topk_length=topk_length,
        )
        if out is not None:
            out.copy_(res_out)
            res_out = out
        return res_out, max_logits, lse

    def is_valid(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        seq_slot_rows: torch.Tensor,
        req_indices: torch.Tensor,
        *,
        sm_scale: float | None = None,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        bf16_workspace: torch.Tensor | None = None,
        max_workspace_rows: int = DEFAULT_PREFILL_WORKSPACE_ROWS,
        gather_query_threshold: int = DEFAULT_GATHER_QUERY_THRESHOLD,
    ) -> None:
        del sm_scale
        assert q.ndim == 3 and q.shape[2] == HEAD_DIM, f"q must have shape [S_q, H_q, {HEAD_DIM}]"
        assert seq_slot_rows.ndim == 1, "seq_slot_rows must be 1D"
        assert (
            kv_cache_u8.ndim == 3
            and kv_cache_u8.dtype == torch.uint8
            and kv_cache_u8.shape[2] == FP8_ROW_BYTES
        ), f"kv_cache_u8 must be 3D uint8 [..., {FP8_ROW_BYTES}]"
        idx_3d = req_indices.unsqueeze(1) if req_indices.ndim == 2 else req_indices
        assert idx_3d.ndim == 3 and idx_3d.shape[0] == q.shape[0] and idx_3d.shape[1] == 1, (
            "req_indices must have shape [S_q, K] or [S_q, 1, K]"
        )
        assert max_workspace_rows >= 0, "max_workspace_rows must be non-negative"
        assert gather_query_threshold >= 0, "gather_query_threshold must be non-negative"
        if topk_length is not None:
            assert topk_length.shape == (q.shape[0],), "topk_length must have shape [S_q]"
        if out is not None:
            assert out.shape == q.shape and out.dtype == q.dtype, "out must match q shape and dtype"
        if bf16_workspace is not None:
            assert (
                bf16_workspace.ndim == 3
                and bf16_workspace.shape[1:] == (1, 2 * HEAD_DIM)
                and bf16_workspace.dtype == torch.bfloat16
            ), f"bf16_workspace must be bfloat16 [cap, 1, {2 * HEAD_DIM}]"


sparse_mqa_fp8_prefill_request = SparseMqaFp8PrefillRequest()


__all__ = [
    "AppendSparseMqaFp8Kv",
    "DEFAULT_GATHER_QUERY_THRESHOLD",
    "DEFAULT_PREFILL_WORKSPACE_ROWS",
    "FP8_E4M3_MAX",
    "FP8_E4M3_MIN",
    "FP8_ROW_BYTES",
    "GROUP_SIZE",
    "HEAD_DIM",
    "LOG2E",
    "LOGE2",
    "NUM_GROUPS_PER_PART",
    "NUM_SCALES_PER_ROW",
    "SparseMqaFp8Attention",
    "SparseMqaFp8PrefillRequest",
    "append_sparse_mqa_fp8_kv",
    "build_sparse_mqa_slot_mapping",
    "dequantize_kv_528b_ref",
    "gather_bf16_528b_ref",
    "map_request_indices_to_slots",
    "quantize_kv_528b_ref",
    "resolve_sparse_mqa_block_table",
    "sparse_mqa_bf16_ref",
    "sparse_mqa_fp8_attention",
    "sparse_mqa_fp8_prefill_request",
    "sparse_mqa_fp8_ref",
    "triton_sparse_mqa_fp8_fwd",
    "triton_sparse_mqa_fp8_gather_bf16",
    "triton_sparse_mqa_fwd",
    "write_fp8_rows",
]
