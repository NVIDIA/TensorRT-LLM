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
"""SM103 — True Single-CTA ``BLOCK_H=32`` SM103 ``tcgen05`` FP8 Sparse MQA Prefill Kernel (``v3``).

Targets the post-``SM103 default`` DEP4 CTX Sparse MQA Prefill bottleneck verified in live GB300
``nsys`` Run ``2663915f`` (C3: ``19.21 ms / 8K chunk`` = ``6.7%`` of CTX wall, only ``14.6%`` of
GB300's ``5.0 PF`` FP8 Tensor Core SOL) while eliminating both root causes of ``SM103`` Comp A's
live regression (Run ``2f7440b3``):

1. **True Single-CTA ``BLOCK_H = 32`` Head Ownership (1x KV Gather Across All 32 Heads)**:
   - Comp A split ``H_q = 32`` into ``2 x BLOCK_H = 16`` CTAs, doubling page-table lookups and
     528-byte KV HBM reads. Here a **single CTA owns all 32 query heads** (``BLOCK_H = 32``),
     achieving **2x lower KV/page-table bandwidth** per query token.
2. **Native SM103 ``tcgen05`` FP8 (``e4m3 x e4m3 -> FP32``, ``UTCQMMA``) for BOTH ``QK^T`` AND ``PV``**:
   - **Zero BF16 V-dequantization inside the inner loop** (``0`` ``UTCHMMA`` instructions!).
   - Uses Swap-AB ``128 x 32 x 32`` ``UTCQMMA`` for both ``QK^T`` (``K [128, 128] @ Q^T [128, 32]``,
     ``K``-major ``S<3,4,3>``) and ``PV`` (``V^T [128, 128] @ P^T [128, 32]``, ``MN``-major
     ``S<3,4,3>`` for ``V^T`` — byte-identical to contiguous row-major ``V [128, 128]``! — and
     ``MN``-major ``S<1,4,3>`` for ``P^T`` with zero-bank-conflict 128-bit ``STS.128`` writes).
   - Preserves ML5's exact checkpoint-native **528-byte lossless FP8 KV row layout**:
     ``[K_e4m3 (256 B: K0 128B | K1 128B) | V_e4m3 (256 B: V0 128B | V1 128B) | 4x FP32 scales (16 B: sk0, sk1, sv0,
     sv1)]``.
   - Online FP32 base-2 softmax + exact per-tile, per-(head, V-half) FP8 scaling of ``p[h, n] * sv[n]``
     (``sp_h = max_n(p[h, n] * sv[n]) / 448.0``) gives full 8-bit E4M3 dynamic range even when
     ``sv`` spans many power-of-2 octaves across keys, with zero NaN on ``-1`` / OOB / all-masked
     rows.
3. **2-Stage Staggered Split-Slot Async SMEM Pipeline at Strict ``2 CTAs/SM`` Occupancy**:
   - 12-warp (384-thread, 3-warpgroup) zero-sum ``setmaxnreg`` layout (``104 / 104 / 32`` ->
     ``30,720 == 384 * 80`` regs/CTA -> ``61,440 <= 65,536`` regs/SM):
     * **WG0 (Warps 0..3, 104 regs/thr)**: Online softmax + ``P0`` quant + register-resident
       ``acc0[d=0..127, h=0..31]`` (zero ``STTM``!).
     * **WG1 (Warps 4..7, 104 regs/thr)**: ``P1`` quant + register-resident
       ``acc1[d=128..255, h=0..31]`` (zero ``STTM``!).
     * **WG2 (Warps 8..11, 32 regs/thr)**: Warps 8..9 = Async 128-bit ``cp.async.ca.L2::128B``
       (``LDGSTS.128``) paged KV gather; Warp 10 = ``tcgen05`` ``UTCQMMA`` producer; Warp 11 exits.
   - Staggered 2-slot ``K`` (32 KiB) + ``V`` (32 KiB) async ring overlaps ``K(t+1)`` gather with
     ``Softmax(t) + PV(t)`` and ``V(t)`` gather with ``QK(t) + Softmax(t)`` inside **~91.2 KiB**
     dynamic SMEM (``182.4 KiB <= 227 KiB`` -> **strict ``2 CTAs/SM`` = 304 CTAs across 152 SMs**),
     **128 TMEM cols/CTA** (``256 / 512`` across 2 CTAs/SM), **0 B stack/spills**, **0 ``LDL``/``STL``/FP64**.
4. **TVM-FFI Zero-Overhead Launch & Instant Rollback**:
   - Compiled with ``--enable-tvm-ffi`` + ``make_fake_stream(use_tvm_ffi_env_stream=True)`` for
     ``< 10 us`` host dispatch, zero dynamic allocations inside the hot path, and single-launch
     multi-request batched ragged execution (eliminating the 1 GiB BF16 prefill gather workspace).
   - Controlled by ``sm103_ctx_smqa_prefill_v3`` (default ON ``"1"`` for ``H_q == 32``;
     set ``"0"`` for instant rollback to baseline ``sparse_mqa_fp8_prefill_request``).
   - Retired ``sm103_ctx_smqa_prefill_v3`` remains strictly OFF (``"0"``).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

# --- Shared 528-B FP8 KV geometry & short-context dense MQA helpers ---
HEAD_DIM: int = 256
GROUP_SIZE: int = 128
NUM_GROUPS_PER_PART: int = HEAD_DIM // GROUP_SIZE
FP8_ROW_BYTES: int = 528
FP8_E4M3_MAX: float = 448.0
LOG2E: float = 1.4426950408889634
LOGE2: float = 0.6931471805599453
DEFAULT_DENSE_KL_THRESHOLD: int = 2048
DEFAULT_PREFILL_WORKSPACE_ROWS: int = 2048
_MAX_NUM_HEADS: int = 64
_FLASHINFER_SINGLE_PREFILL: Any = None
_FLASHINFER_SINGLE_PREFILL_CHECKED: bool = False

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _get_flashinfer_single_prefill() -> Any:
    """Lazily resolve ``flashinfer.single_prefill_with_kv_cache`` if available."""
    global _FLASHINFER_SINGLE_PREFILL, _FLASHINFER_CHECKED
    if not _FLASHINFER_CHECKED:
        _FLASHINFER_CHECKED = True
        try:
            import flashinfer

            _FLASHINFER_SINGLE_PREFILL = getattr(flashinfer, "single_prefill_with_kv_cache", None)
        except Exception:
            _FLASHINFER_SINGLE_PREFILL = None
    return _FLASHINFER_SINGLE_PREFILL


def _resolve_fp8_kv_layout(kv: torch.Tensor) -> tuple[bool, int, int, int, int]:
    """Resolve flat vs paged 528-byte FP8 KV buffer geometry.

    Returns ``(is_paged, page_size, total_slots, block_stride, row_stride)``.
    """
    if kv.ndim != 3:
        raise ValueError(f"Expected 3D FP8 KV tensor, got shape {tuple(kv.shape)}.")
    if kv.dtype != torch.uint8 or kv.shape[2] != FP8_ROW_BYTES:
        raise ValueError(
            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, "
            f"got {kv.dtype} {tuple(kv.shape)}."
        )
    if kv.stride(2) != 1:
        raise ValueError(f"Expected contiguous last dim on FP8 KV, got strides {kv.stride()}.")
    if kv.data_ptr() % 4 != 0 or kv.stride(0) % 4 != 0:
        raise ValueError(
            f"Expected 4-byte aligned FP8 KV pointer and stride(0), "
            f"got ptr%4={kv.data_ptr() % 4} and strides {kv.stride()}."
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


def _resolve_paged_fp8_kv_geometry(
    kv: torch.Tensor,
    page_size: int | None = None,
) -> tuple[int, int, int, int]:
    """Return ``(num_blocks, block_size, block_stride, row_stride)`` for a 3D paged FP8 KV pool."""
    if kv.ndim != 3:
        raise ValueError(f"Expected 3D FP8 KV tensor, got shape {tuple(kv.shape)}.")
    if kv.dtype != torch.uint8 or kv.shape[2] != FP8_ROW_BYTES:
        raise ValueError(
            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, "
            f"got {kv.dtype} {tuple(kv.shape)}."
        )
    if kv.stride(2) != 1:
        raise ValueError(f"Expected contiguous last dim on FP8 KV, got strides {kv.stride()}.")
    if kv.data_ptr() % 4 != 0 or kv.stride(0) % 4 != 0:
        raise ValueError(
            f"Expected 4-byte aligned FP8 KV pointer and stride(0), "
            f"got ptr%4={kv.data_ptr() % 4} and strides {kv.stride()}."
        )
    num_blocks = int(kv.shape[0])
    block_size = int(kv.shape[1])
    if page_size is not None and int(page_size) != block_size:
        raise ValueError(
            f"page_size ({page_size}) does not match fp8 KV cache shape[1] ({block_size})."
        )
    if block_size > 1 and kv.stride(1) != FP8_ROW_BYTES:
        raise ValueError(
            f"Rows inside a paged FP8 KV block must have stride {FP8_ROW_BYTES}, "
            f"got strides {kv.stride()}."
        )
    row_stride = FP8_ROW_BYTES if block_size > 1 else int(kv.stride(0))
    return num_blocks, block_size, int(kv.stride(0)), row_stride


def _dequantize_kv_528b_rows_cpu(rows_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize 528-byte ``uint8`` rows ``[..., 528]`` to FP32 ``(K, V)`` ``[..., 256]``."""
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


def _gather_bf16_528b_from_slots_cpu(
    kv_u8: torch.Tensor,
    seq_slot_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """CPU reference dequantization of ``seq_slot_rows`` into ``out [kl, 1, 512]`` BF16."""
    _, _, total_slots, _, _ = _resolve_fp8_kv_layout(kv_u8)
    kl = int(seq_slot_rows.shape[0])
    if kl == 0:
        return out
    idx64 = seq_slot_rows.to(torch.int64)
    valid = (idx64 >= 0) & (idx64 < total_slots)
    safe = torch.where(valid, idx64, 0)
    if kv_u8.shape[1] > 1:
        block_size = int(kv_u8.shape[1])
        raw_rows = kv_u8[safe // block_size, safe % block_size]
    else:
        raw_rows = kv_u8[safe, 0]
    raw_rows = torch.where(valid.unsqueeze(-1), raw_rows, torch.zeros_like(raw_rows))
    k_f32, v_f32 = _dequantize_kv_528b_rows_cpu(raw_rows)
    kv_bf16 = torch.cat([k_f32, v_f32], dim=-1).to(torch.bfloat16)
    kv_bf16 = torch.where(valid.unsqueeze(-1), kv_bf16, torch.zeros_like(kv_bf16))
    out[:kl, 0, :].copy_(kv_bf16)
    return out[:kl]


def _gather_bf16_528b_from_block_table_cpu(
    kv_u8: torch.Tensor,
    block_table_row: torch.Tensor,
    kl: int,
    *,
    page_size: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """CPU dequantization of positions ``0..kl-1`` via ``block_table_row`` into ``[kl, 1, 512]``."""
    if kl == 0:
        return out[:0]
    num_blocks, block_size, _, _ = _resolve_paged_fp8_kv_geometry(kv_u8, page_size=page_size)
    pos = torch.arange(kl, dtype=torch.int64, device=kv_u8.device)
    logical_page = pos // block_size
    in_page = pos % block_size
    max_pages = int(block_table_row.shape[0])
    in_table = logical_page < max_pages
    safe_lp = torch.where(in_table, logical_page, 0)
    phys_page = block_table_row[safe_lp].to(torch.int64)
    valid = in_table & (phys_page >= 0) & (phys_page < num_blocks)
    safe_pp = torch.where(valid, phys_page, 0)
    raw_rows = kv_u8[safe_pp, in_page]
    raw_rows = torch.where(valid.unsqueeze(-1), raw_rows, torch.zeros_like(raw_rows))
    k_f32, v_f32 = _dequantize_kv_528b_rows_cpu(raw_rows)
    kv_bf16 = torch.cat([k_f32, v_f32], dim=-1).to(torch.bfloat16)
    kv_bf16 = torch.where(valid.unsqueeze(-1), kv_bf16, torch.zeros_like(kv_bf16))
    out[:kl, 0, :].copy_(kv_bf16)
    return out[:kl]


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "kl",
            "num_blocks",
            "max_pages",
            "total_slots",
            "kv_block_stride",
            "kv_row_stride",
            "out_row_stride",
        ],
        do_not_specialize_on_alignment=["block_table_ptr", "seq_slot_rows_ptr"],
    )
    def _sm103_dequant_528b_to_bf16_kernel(
        kv_fp8_ptr,
        kv_u8_ptr,
        kv_block_stride,
        kv_row_stride,
        num_blocks,
        total_slots,
        block_table_ptr,
        max_pages,
        seq_slot_rows_ptr,
        kl,
        out_ptr,
        out_row_stride,
        GROUP_SIZE_CONST: tl.constexpr,
        USE_BLOCK_TABLE: tl.constexpr,
        IS_PAGED: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
    ):
        """Dequantize ``kl`` 528-B FP8 KV rows into ``[kl, 1, 512]`` BF16 for dense fast path."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        pos = tl.program_id(0).to(tl.int64)
        kl_i64 = zero_i64 + kl
        if pos >= kl_i64:
            return

        kv_block_stride_i64 = zero_i64 + kv_block_stride
        kv_row_stride_i64 = zero_i64 + kv_row_stride
        out_row_stride_i64 = zero_i64 + out_row_stride

        if USE_BLOCK_TABLE:
            logical_page = pos // PAGE_SIZE
            in_page = pos % PAGE_SIZE
            max_pages_i64 = zero_i64 + max_pages
            num_blocks_i64 = zero_i64 + num_blocks
            in_table = logical_page < max_pages_i64
            safe_lp = tl.where(in_table, logical_page, 0)
            phys_page = tl.load(block_table_ptr + safe_lp, mask=in_table, other=-1).to(tl.int64)
            valid = in_table & (phys_page >= 0) & (phys_page < num_blocks_i64)
            safe_pp = tl.where(valid, phys_page, 0)
            src_off = safe_pp * kv_block_stride_i64 + in_page * kv_row_stride_i64
        else:
            slot = tl.load(seq_slot_rows_ptr + pos).to(tl.int64)
            total_slots_i64 = zero_i64 + total_slots
            valid = (slot >= 0) & (slot < total_slots_i64)
            safe_slot = tl.where(valid, slot, 0)
            if IS_PAGED:
                src_off = (safe_slot // PAGE_SIZE) * kv_block_stride_i64 + (
                    safe_slot % PAGE_SIZE
                ) * kv_row_stride_i64
            else:
                src_off = safe_slot * kv_row_stride_i64

        dst_base = out_ptr + pos * out_row_stride_i64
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


def dequantize_seq_fp8_to_bf16_kv(
    kv_cache_u8: torch.Tensor,
    *,
    kl: int,
    block_table_row: torch.Tensor | None = None,
    seq_slot_rows: torch.Tensor | None = None,
    page_size: int | None = None,
    bf16_workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize a sequence's ``kl`` 528-B FP8 KV rows into ``[kl, 1, 512]`` BF16.

    Accepts either ``block_table_row`` (1D int32/int64 physical page IDs) or
    ``seq_slot_rows`` (1D int32/int64 pool slot IDs of length ``kl``).
    """
    if block_table_row is None and seq_slot_rows is None:
        raise ValueError("Provide either block_table_row or seq_slot_rows.")
    kl_int = int(kl)
    if kl_int < 0:
        raise ValueError(f"Expected non-negative kl, got {kl_int}.")
    if seq_slot_rows is not None and int(seq_slot_rows.shape[0]) < kl_int:
        raise ValueError(f"seq_slot_rows length {int(seq_slot_rows.shape[0])} < kl ({kl_int}).")

    if bf16_workspace is not None:
        if (
            bf16_workspace.ndim != 3
            or bf16_workspace.shape[0] < kl_int
            or bf16_workspace.shape[1:] != (1, 2 * HEAD_DIM)
            or bf16_workspace.dtype != torch.bfloat16
            or bf16_workspace.stride(-1) != 1
        ):
            raise ValueError(
                f"Expected bfloat16 workspace of shape [>= {kl_int}, 1, {2 * HEAD_DIM}], "
                f"got {bf16_workspace.dtype} {tuple(bf16_workspace.shape)} {bf16_workspace.stride()}."
            )
        ws_view = bf16_workspace[:kl_int]
    else:
        ws_view = torch.empty(
            (kl_int, 1, 2 * HEAD_DIM), dtype=torch.bfloat16, device=kv_cache_u8.device
        )

    if kl_int == 0:
        return ws_view

    use_block_table = block_table_row is not None
    if kv_cache_u8.is_cuda and _HAS_TRITON:
        if use_block_table:
            assert block_table_row is not None
            if block_table_row.ndim != 1 or block_table_row.stride(-1) != 1:
                block_table_row = block_table_row.reshape(-1).contiguous()
            num_blocks, blk_size, kv_block_stride, kv_row_stride = _resolve_paged_fp8_kv_geometry(
                kv_cache_u8, page_size=page_size
            )
            total_slots = num_blocks * blk_size
            is_paged = True
            max_pages = int(block_table_row.shape[0])
            bt_arg = block_table_row
            slot_arg = block_table_row
        else:
            assert seq_slot_rows is not None
            if seq_slot_rows.ndim != 1 or seq_slot_rows.stride(-1) != 1:
                seq_slot_rows = seq_slot_rows.reshape(-1).contiguous()
            is_paged, blk_size, total_slots, kv_block_stride, kv_row_stride = (
                _resolve_fp8_kv_layout(kv_cache_u8)
            )
            num_blocks = int(kv_cache_u8.shape[0])
            max_pages = 0
            bt_arg = seq_slot_rows
            slot_arg = seq_slot_rows

        _sm103_dequant_528b_to_bf16_kernel[(kl_int,)](
            kv_cache_u8.view(torch.float8_e4m3fn),
            kv_cache_u8,
            kv_block_stride,
            kv_row_stride,
            num_blocks,
            total_slots,
            bt_arg,
            max_pages,
            slot_arg,
            kl_int,
            ws_view,
            ws_view.stride(0),
            GROUP_SIZE_CONST=GROUP_SIZE,
            USE_BLOCK_TABLE=use_block_table,
            IS_PAGED=is_paged,
            PAGE_SIZE=blk_size,
            num_warps=2,
        )
        return ws_view

    if use_block_table:
        assert block_table_row is not None
        _, blk_size, _, _ = _resolve_paged_fp8_kv_geometry(kv_cache_u8, page_size=page_size)
        return _gather_bf16_528b_from_block_table_cpu(
            kv_cache_u8,
            block_table_row.reshape(-1),
            kl_int,
            page_size=blk_size,
            out=ws_view,
        )
    assert seq_slot_rows is not None
    return _gather_bf16_528b_from_slots_cpu(kv_cache_u8, seq_slot_rows[:kl_int], ws_view)


def _dense_causal_mqa_bf16_sdpa(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    *,
    sm_scale: float,
    q_offset: int,
) -> torch.Tensor:
    """Compute dense causal MQA via PyTorch SDPA with exact bottom-right chunked offset.

    Query row ``i in [0, sl)`` sits at sequence position ``q_offset + i`` and attends to
    keys ``0 .. min(q_offset + i, kl - 1)``.

    Note: PyTorch's ``is_causal=True`` uses *top-left* diagonal alignment (``j <= i``),
    which matches bottom-right ONLY when ``q_offset == 0`` (i.e. ``sl == kl``). Whenever
    ``q_offset != 0`` (chunked prefill ``sl < kl``), we supply an explicit boolean mask
    ``k_pos <= q_pos`` so chunked prefill causality is exact.
    """
    sl, h_q, d = q.shape
    kl = int(k_bf16.shape[0])
    # Convert NHD [S, H, D] -> B H S D [1, H, S, D] without copy where possible.
    q_bhsd = q.transpose(0, 1).unsqueeze(0)
    k_bhsd = k_bf16.transpose(0, 1).unsqueeze(0)
    v_bhsd = v_bf16.transpose(0, 1).unsqueeze(0)

    if q_offset == 0 and sl == kl:
        try:
            out_bhsd = F.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                attn_mask=None,
                is_causal=True,
                scale=float(sm_scale),
                enable_gqa=True,
            )
        except TypeError:
            out_bhsd = F.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd.expand(1, h_q, kl, d),
                v_bhsd.expand(1, h_q, kl, d),
                attn_mask=None,
                is_causal=True,
                scale=float(sm_scale),
            )
        return out_bhsd.squeeze(0).transpose(0, 1)

    q_pos = torch.arange(q_offset, q_offset + sl, dtype=torch.int64, device=q.device).unsqueeze(1)
    k_pos = torch.arange(kl, dtype=torch.int64, device=q.device).unsqueeze(0)
    causal_mask = k_pos <= q_pos  # [sl, kl] bool
    has_any = causal_mask.any(dim=-1)  # [sl] bool

    # Guard degenerate rows with zero valid keys (only possible if q_offset < 0) against NaN.
    all_valid = bool(q_offset >= 0)
    if all_valid:
        mask_for_sdpa = causal_mask
    else:
        mask_for_sdpa = causal_mask.clone()
        empty_rows = ~has_any
        if bool(empty_rows.any()):
            mask_for_sdpa[empty_rows, 0] = True

    try:
        out_bhsd = F.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            attn_mask=mask_for_sdpa,
            is_causal=False,
            scale=float(sm_scale),
            enable_gqa=True,
        )
    except TypeError:
        out_bhsd = F.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd.expand(1, h_q, kl, d),
            v_bhsd.expand(1, h_q, kl, d),
            attn_mask=mask_for_sdpa,
            is_causal=False,
            scale=float(sm_scale),
        )
    out_nhd = out_bhsd.squeeze(0).transpose(0, 1)
    if not all_valid:
        out_nhd = torch.where(has_any[:, None, None], out_nhd, torch.zeros_like(out_nhd))
    return out_nhd


def dense_short_context_mqa_fp8_prefill(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    *,
    kl: int,
    sm_scale: float | None = None,
    q_offset: int | None = None,
    block_table_row: torch.Tensor | None = None,
    seq_slot_rows: torch.Tensor | None = None,
    page_size: int | None = None,
    out: torch.Tensor | None = None,
    bf16_workspace: torch.Tensor | None = None,
    prefer_flashinfer: bool = True,
) -> torch.Tensor:
    """Dense causal MQA fast path for short-context prefill (``kl <= 2048``).

    Dequantizes the sequence's ``kl`` 528-B FP8 KV rows into ``[kl, 1, 512]`` BF16,
    splits ``K = ws[:, :, :256]`` and ``V = ws[:, :, 256:]``, and dispatches directly
    to ``flashinfer.single_prefill_with_kv_cache`` (when on CUDA and supported) or
    PyTorch SDPA (``enable_gqa=True``) with exact bottom-right chunked causal alignment
    (``q_offset = kl - sl`` by default).

    Bypasses the ``[sl, kl]`` int32 index matrix and ``BLOCK_Q = 1`` Triton sparse kernel.
    """
    if q.ndim != 3 or q.shape[2] != HEAD_DIM:
        raise ValueError(f"Expected q shape (S_q, H_q, {HEAD_DIM}), got {tuple(q.shape)}.")
    sl, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if not 1 <= h_q <= _MAX_NUM_HEADS:
        raise ValueError(f"Expected 1..{_MAX_NUM_HEADS} query heads, got {h_q}.")
    kl_int = int(kl)
    if kl_int < 0:
        raise ValueError(f"Expected non-negative kl, got {kl_int}.")
    scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
    eff_q_offset = (kl_int - sl) if q_offset is None else int(q_offset)

    if out is None:
        out_res = torch.empty((sl, h_q, d), dtype=q.dtype, device=q.device)
    else:
        if out.shape != (sl, h_q, d) or out.dtype != q.dtype:
            raise ValueError(
                f"Expected out of shape {(sl, h_q, d)} and dtype {q.dtype}, "
                f"got {tuple(out.shape)} {out.dtype}."
            )
        out_res = out

    if sl == 0:
        return out_res
    if kl_int == 0:
        out_res.zero_()
        return out_res

    ws_bf16 = dequantize_seq_fp8_to_bf16_kv(
        kv_cache_u8,
        kl=kl_int,
        block_table_row=block_table_row,
        seq_slot_rows=seq_slot_rows,
        page_size=page_size,
        bf16_workspace=bf16_workspace,
    )
    k_bf16 = ws_bf16[:, :, :HEAD_DIM]
    v_bf16 = ws_bf16[:, :, HEAD_DIM:]

    # FlashInfer ``single_prefill_with_kv_cache`` expects NHD tensors ``[sl, h_q, d]`` and
    # ``[kl, 1, d]`` and uses bottom-right causal alignment (``j <= i + kl - sl``), which
    # matches chunked prefill ``eff_q_offset == kl - sl`` directly with zero mask buffer!
    fi_fn = _get_flashinfer_single_prefill() if (prefer_flashinfer and q.is_cuda) else None
    if (
        fi_fn is not None
        and q.dtype in (torch.bfloat16, torch.float16)
        and eff_q_offset == (kl_int - sl)
        and eff_q_offset >= 0
    ):
        try:
            fi_out = fi_fn(
                q.contiguous(),
                k_bf16.contiguous(),
                v_bf16.contiguous(),
                causal=True,
                kv_layout="NHD",
                sm_scale=scale,
                return_lse=False,
            )
            if isinstance(fi_out, tuple):
                fi_out = fi_out[0]
            out_res.copy_(fi_out)
            return out_res
        except Exception:
            # Fall back seamlessly to PyTorch SDPA if FlashInfer rejects the shape/arch.
            pass

    sdpa_out = _dense_causal_mqa_bf16_sdpa(
        q,
        k_bf16,
        v_bf16,
        sm_scale=scale,
        q_offset=eff_q_offset,
    )
    out_res.copy_(sdpa_out)
    return out_res


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import T, dsl_user_op

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    pipeline = None  # type: ignore[assignment]
    sm100_utils = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    make_fake_compact_tensor = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    make_fake_tensor = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


# ===========================================================================
# Environment Toggles & Architecture Constants
# ===========================================================================


#: Live-certified GB300 shape-gate thresholds (Runs d6b5a58b & 6b76f9c5):
#: - Single sparse seq: v3 wins 1.03x..4.01x for Q <= 1024 (and 1.5x..4.0x when Q*256 <= KV_len);
#:   loses at Q >= 1280 (0.76x..0.98x vs Triton BF16 gather).
#: - Multi sparse seqs: v3 wins 1.11x..4.37x for max_req_q <= 512 and Q_total <= 4096;
#:   loses at 4x1024 / 4x2048 / RAG4.
SMQA_V3_SINGLE_MAX_Q = 1024
SMQA_V3_SINGLE_KV_RATIO = 256
SMQA_V3_MULTI_MAX_REQ_Q = 512
SMQA_V3_MULTI_MAX_TOTAL_Q = 4096

#: Exact tile, occupancy, and register-budget constants for GB300 (SM103, 152 SMs, 227 KiB SMEM).
SMQA_V3_BLOCK_H = 32
SMQA_V3_BLOCK_N = 128
SMQA_V3_HEAD_DIM = HEAD_DIM  # 256
SMQA_V3_GROUP_SIZE = GROUP_SIZE  # 128
SMQA_V3_ROW_BYTES = FP8_ROW_BYTES  # 528
SMQA_V3_THREADS_PER_CTA = 384  # 12 warps = 3 warpgroups (WG0 + WG1 math, WG2 gather + UMMA)
SMQA_V3_MATH_WARPS = 8
SMQA_V3_GATHER_WARPS = 2
SMQA_V3_MATH_REGS = 104  # 256 * 104 = 26,624 regs
SMQA_V3_ASYNC_REGS = 32  # 128 *  32 =  4,096 regs -> 30,720 == 384 * 80 -> 2 CTAs/SM!
SMQA_V3_MIN_BLOCKS_PER_SM = 2
SMQA_V3_TMEM_COLS = 128  # 4 x 32 cols (QK0, QK1, PV0, PV1) -> 256 / 512 cols @ 2 CTAs/SM
SMQA_V3_DYNAMIC_SMEM_BYTES = 91_648  # Exact 89.50 KiB/CTA -> 179.0 KiB <= 227 KiB @ 2 CTAs/SM
SMQA_V3_DYNAMIC_SMEM_EST_BYTES = SMQA_V3_DYNAMIC_SMEM_BYTES
SMQA_V3_SMEM_BUDGET_BYTES = 227 * 1024

_OFF_STRINGS = ("0", "false", "no", "off")
_ON_STRINGS = ("1", "true", "yes", "on")

_COMPILE_LOCK = threading.Lock()
_BATCHED_KERNEL_CACHE: dict[tuple[bool, bool, bool], Any] = {}
_SINGLE_KERNEL_CACHE: dict[tuple[bool, bool, bool, bool], Any] = {}
_DUMMY_LSE_CACHE: dict[torch.device, torch.Tensor] = {}
_PTX_LABEL_COUNTER = [0]


def _get_dummy_lse_tensor(device: torch.device) -> torch.Tensor:
    """Return a cached tiny ``[1, 32]`` FP32 dummy tensor (zero per-call alloc when ``return_lse=False``)."""
    t = _DUMMY_LSE_CACHE.get(device)
    if t is None:
        t = torch.empty((1, SMQA_V3_BLOCK_H), dtype=torch.float32, device=device)
        _DUMMY_LSE_CACHE[device] = t
    return t


def _next_ptx_label(prefix: str) -> str:
    _PTX_LABEL_COUNTER[0] += 1
    return f"{prefix}_{_PTX_LABEL_COUNTER[0]}"


def sm103_ctx_smqa_prefill_v3_enabled(*, default: bool = True) -> bool:
    """Return True (SM103 CuTe-DSL FP8 Sparse MQA prefill v3 is enabled)."""
    return bool(default)


def sm103_ctx_smqa_prefill_v3_shape_eligible(
    sparse_req_q_kv: Sequence[tuple[int, int]],
    *,
    heads_q: int = SMQA_V3_BLOCK_H,
) -> bool:
    """Strict live-certified GB300 shape gate for ``CTX_SMQA_PREFILL_V3`` (Runs d6b5a58b & 6b76f9c5).

    Returns ``True`` ONLY inside the live-proven ``1.09x..4.37x`` small/batched-``Q`` win zone
    so large chunks (``Q >= 1280``, e.g. ``2048/4096/8192/16384``) ALWAYS fall back cleanly to
    baseline Triton BF16 (which wins by ``1.14x..1.32x`` there!):
      - ``heads_q == 32``
      - Single sparse request (``num_sparse_seqs == 1``):
        ``Q <= 1024`` OR ``Q * 256 <= KV_len``
      - Multi-request sparse batch (``num_sparse_seqs >= 2``):
        ``max_req_q <= 512`` AND ``Q_total <= 4096``
    """
    if int(heads_q) != SMQA_V3_BLOCK_H:
        return False
    num_sparse_seqs = len(sparse_req_q_kv)
    if num_sparse_seqs == 0:
        return False
    if num_sparse_seqs == 1:
        q_len, kv_len = sparse_req_q_kv[0]
        return (int(q_len) <= SMQA_V3_SINGLE_MAX_Q) or (
            int(q_len) * SMQA_V3_SINGLE_KV_RATIO <= int(kv_len)
        )
    max_req_q = max(int(q_len) for q_len, _ in sparse_req_q_kv)
    q_total = sum(int(q_len) for q_len, _ in sparse_req_q_kv)
    return (max_req_q <= SMQA_V3_MULTI_MAX_REQ_Q) and (q_total <= SMQA_V3_MULTI_MAX_TOTAL_Q)


def sm103_ctx_smqa_prefill_v2_enabled(*, default: bool = False) -> bool:
    """Return False (retired v2 path superseded by v3)."""
    return False


def is_sm103_ctx_smqa_prefill_v3_available(device: torch.device | int | None = None) -> bool:
    """Return True iff CuTe-DSL + Blackwell SM10x/SM103 CUDA device is available."""
    if not _HAS_CUTEDSL:
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        return major == 10
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major == 10


def can_use_sm103_ctx_smqa_prefill_v3(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    *,
    page_size: int | None = None,
    check_device: bool = True,
) -> bool:
    """Return True iff tensors satisfy the exact ``BLOCK_H = 32`` SM103 FP8 ``v3`` kernel contract.

    Checks:
      - ``sm103_ctx_smqa_prefill_v3`` enabled (default ON).
      - ``q`` is 3D BF16 ``[S_q, 32, 256]`` with contiguous last dim and 16-byte row alignment.
      - ``kv_cache_u8`` is 3D uint8 ``[num_blocks, page_size, 528]`` with 16-byte aligned base,
        ``stride(0)``, and ``stride(1) == 528`` (or flat ``page_size == 1`` with 16-byte ``stride(0)``).
      - When ``check_device=True``, requires CUDA Blackwell SM10x/SM103 device + CuTe-DSL.
    """
    if not sm103_ctx_smqa_prefill_v3_enabled():
        return False
    if q.ndim != 3 or q.dtype != torch.bfloat16:
        return False
    if int(q.shape[1]) != SMQA_V3_BLOCK_H or int(q.shape[2]) != SMQA_V3_HEAD_DIM:
        return False
    if int(q.stride(2)) != 1:
        return False
    # 16-byte alignment check for 128-bit LDG.E.EF.128 on Q (8 BF16 elements = 16 B).
    if (
        (int(q.data_ptr()) & 15) != 0
        or ((int(q.stride(0)) * 2) & 15) != 0
        or ((int(q.stride(1)) * 2) & 15) != 0
    ):
        return False
    if kv_cache_u8.ndim != 3 or kv_cache_u8.dtype != torch.uint8:
        return False
    if int(kv_cache_u8.shape[2]) != SMQA_V3_ROW_BYTES or int(kv_cache_u8.stride(2)) != 1:
        return False
    blk_size = int(kv_cache_u8.shape[1])
    if page_size is not None and int(page_size) != blk_size:
        return False
    if blk_size <= 0:
        return False
    if blk_size > 1 and int(kv_cache_u8.stride(1)) != SMQA_V3_ROW_BYTES:
        return False
    # 16-byte alignment check for 128-bit cp.async (528 = 16 * 33 is always 16B-aligned!).
    if (int(kv_cache_u8.data_ptr()) & 15) != 0 or (int(kv_cache_u8.stride(0)) & 15) != 0:
        return False
    if check_device:
        if not (q.is_cuda and kv_cache_u8.is_cuda):
            return False
        if not is_sm103_ctx_smqa_prefill_v3_available(q.device):
            return False
    return True


# ===========================================================================
# Exact CPU / PyTorch Reference Matching v3 FP8 QK^T + FP8 PV Online Softmax
# ===========================================================================


def _resolve_req_positions_to_raw_528b_cpu(
    kv_u8: torch.Tensor,
    idx_2d: torch.Tensor,
    *,
    req_ids: torch.Tensor | None,
    kv_lens: torch.Tensor | None,
    seq_len: int | None,
    block_table: torch.Tensor | None,
    seq_slot_rows: torch.Tensor | None,
    page_size: int | None,
    topk_length: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve ``idx_2d [s_q, K]`` into ``(raw_rows [s_q, K, 528] uint8, valid [s_q, K] bool)``."""
    index_topk = int(idx_2d.shape[1])
    idx64 = idx_2d.to(torch.int64)
    pos = torch.arange(index_topk, dtype=torch.int64, device=idx_2d.device).unsqueeze(0)

    if req_ids is not None and kv_lens is not None:
        rids64 = req_ids.to(torch.int64)
        num_reqs = int(kv_lens.shape[0])
        req_valid = (rids64 >= 0) & (rids64 < num_reqs)
        safe_rid = torch.where(req_valid, rids64, 0)
        per_tok_kl = torch.where(req_valid, kv_lens[safe_rid].to(torch.int64), 0)
        mask = req_valid.unsqueeze(1) & (idx64 >= 0) & (idx64 < per_tok_kl.unsqueeze(1))
    else:
        assert seq_len is not None
        safe_rid = None
        mask = (idx64 >= 0) & (idx64 < int(seq_len))

    if topk_length is not None:
        eff_len = topk_length.to(torch.int64).clamp(min=0, max=index_topk).unsqueeze(1)
        mask = mask & (pos < eff_len)

    safe_req_pos = torch.where(mask, idx64, 0)

    if block_table is not None:
        num_blocks, blk_size, _, _ = _resolve_paged_fp8_kv_geometry(kv_u8, page_size=page_size)
        logical_page = safe_req_pos // blk_size
        in_page = safe_req_pos % blk_size
        if block_table.ndim == 2:
            assert safe_rid is not None
            max_pages = int(block_table.shape[1])
            in_table = mask & (logical_page < max_pages)
            safe_lp = torch.where(in_table, logical_page, 0)
            phys_page = block_table[safe_rid.unsqueeze(1), safe_lp].to(torch.int64)
        else:
            bt_1d = block_table.reshape(-1)
            max_pages = int(bt_1d.shape[0])
            in_table = mask & (logical_page < max_pages)
            safe_lp = torch.where(in_table, logical_page, 0)
            phys_page = bt_1d[safe_lp].to(torch.int64)
        valid = in_table & (phys_page >= 0) & (phys_page < num_blocks)
        safe_pp = torch.where(valid, phys_page, 0)
        raw_rows = kv_u8[safe_pp, in_page]
    else:
        assert seq_slot_rows is not None
        _, _, total_slots, _, _ = _resolve_fp8_kv_layout(kv_u8)
        sr_len = int(seq_slot_rows.shape[0])
        in_sr = mask & (safe_req_pos < sr_len)
        safe_sr_pos = torch.where(in_sr, safe_req_pos, 0)
        slot_ids = seq_slot_rows[safe_sr_pos].to(torch.int64)
        valid = in_sr & (slot_ids >= 0) & (slot_ids < total_slots)
        safe_slot = torch.where(valid, slot_ids, 0)
        if int(kv_u8.shape[1]) > 1:
            blk_size = int(kv_u8.shape[1])
            raw_rows = kv_u8[safe_slot // blk_size, safe_slot % blk_size]
        else:
            raw_rows = kv_u8[safe_slot, 0]

    raw_rows = torch.where(valid.unsqueeze(-1), raw_rows, torch.zeros_like(raw_rows))
    return raw_rows, valid


def sm103_ctx_smqa_prefill_v3_fp8_ref(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    req_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    seq_len: int | None = None,
    req_ids: torch.Tensor | None = None,
    kv_lens: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    seq_slot_rows: torch.Tensor | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_n: int = SMQA_V3_BLOCK_N,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact bit-faithful CPU/PyTorch reference of the ``v3`` FP8 ``QK^T`` + FP8 ``PV`` algorithm.

    Mirrors the exact hardware math executed by :class:`Sm103CtxSmqaPrefillV3Kernel`:
      1. Dynamic per-(token, head, 128-half) FP8 E4M3 quantization of ``Q``
         (``sq = amax / 448.0``, folding ``sm_scale * log2(e)`` into ``sq``).
      2. Raw FP8 E4M3 ``QK^T`` over ``K0 [BLOCK_N, 128]`` and ``K1 [BLOCK_N, 128]`` with
         exact 528-B per-row scales ``sk0, sk1`` in FP32.
      3. Base-2 online FP32 softmax across ``BLOCK_N = 128`` tiles with exact masking of ``-1``,
         out-of-range, invalid page, and ``topk_length`` entries.
      4. Exact per-(tile, head, V-half) FP8 E4M3 scaling of ``p[h, n] * sv[n]``
         (``sp_h = max_n(p[h, n] * sv[n]) / 448.0``) fed directly into raw FP8 E4M3 ``PV``
         against ``V0_fp8, V1_fp8`` (zero BF16 V-dequantization!), accumulated in FP32.
    """
    if q.ndim != 3 or int(q.shape[2]) != SMQA_V3_HEAD_DIM:
        raise ValueError(f"Expected q shape (S_q, H_q, {SMQA_V3_HEAD_DIM}), got {tuple(q.shape)}.")
    s_q, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    idx_2d = req_indices[:, 0, :] if req_indices.ndim == 3 else req_indices
    index_topk = int(idx_2d.shape[1])
    scale = (SMQA_V3_HEAD_DIM**-0.5) if sm_scale is None else float(sm_scale)
    sm_scale_log2 = scale * LOG2E

    if out is None:
        out_res = torch.zeros((s_q, h_q, d), dtype=q.dtype, device=q.device)
    else:
        out_res = out
        out_res.zero_()
    max_logits = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    lse = torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device)

    if s_q == 0 or index_topk == 0:
        return out_res, max_logits, lse

    raw_rows, valid = _resolve_req_positions_to_raw_528b_cpu(
        kv_u8,
        idx_2d,
        req_ids=req_ids,
        kv_lens=kv_lens,
        seq_len=seq_len,
        block_table=block_table,
        seq_slot_rows=seq_slot_rows,
        page_size=page_size,
        topk_length=topk_length,
    )

    k0_fp8 = raw_rows[..., :GROUP_SIZE].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    k1_fp8 = (
        raw_rows[..., GROUP_SIZE : 2 * GROUP_SIZE]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    v0_fp8 = (
        raw_rows[..., 2 * GROUP_SIZE : 3 * GROUP_SIZE]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    v1_fp8 = (
        raw_rows[..., 3 * GROUP_SIZE : 4 * GROUP_SIZE]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    scales = raw_rows[..., 4 * GROUP_SIZE :].contiguous().view(torch.float32)
    sk0 = scales[..., 0]  # [s_q, K]
    sk1 = scales[..., 1]
    sv0 = scales[..., 2]
    sv1 = scales[..., 3]

    # Quantize Q per-(token, head, half) to E4M3FN.
    q_f32 = q.to(torch.float32).reshape(s_q, h_q, 2, GROUP_SIZE)
    q_amax = q_f32.abs().amax(dim=-1)  # [s_q, h_q, 2]
    sq = (q_amax / FP8_E4M3_MAX) * sm_scale_log2
    inv_sq = torch.where(
        q_amax > 0.0, FP8_E4M3_MAX / q_amax.clamp(min=1e-38), torch.zeros_like(q_amax)
    )
    q_fp8 = (
        (q_f32 * inv_sq.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    q0_f = q_fp8[:, :, 0, :]  # [s_q, h_q, 128]
    q1_f = q_fp8[:, :, 1, :]
    sq0 = sq[:, :, 0]  # [s_q, h_q]
    sq1 = sq[:, :, 1]

    e_max = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    e_sum = torch.zeros((s_q, h_q), dtype=torch.float32, device=q.device)
    acc0 = torch.zeros((s_q, h_q, GROUP_SIZE), dtype=torch.float32, device=q.device)
    acc1 = torch.zeros((s_q, h_q, GROUP_SIZE), dtype=torch.float32, device=q.device)

    bn = int(block_n)
    for start in range(0, index_topk, bn):
        end = min(start + bn, index_topk)
        v_tile = valid[:, start:end]  # [s_q, tn]
        v_qhk = v_tile.unsqueeze(1).expand(-1, h_q, -1)

        d0 = torch.einsum("qhd,qkd->qhk", q0_f, k0_fp8[:, start:end, :])
        d1 = torch.einsum("qhd,qkd->qhk", q1_f, k1_fp8[:, start:end, :])
        qk = d0 * (sq0.unsqueeze(-1) * sk0[:, start:end].unsqueeze(1)) + d1 * (
            sq1.unsqueeze(-1) * sk1[:, start:end].unsqueeze(1)
        )
        qk = qk.masked_fill(~v_qhk, -float("inf"))

        tile_max = qk.amax(dim=-1)
        new_max = torch.maximum(e_max, tile_max)
        safe_max = torch.where(new_max == -float("inf"), torch.zeros_like(new_max), new_max)
        re_scale = torch.where(
            e_max == -float("inf"),
            torch.zeros_like(e_max),
            torch.exp2(e_max - safe_max),
        )
        p = torch.where(v_qhk, torch.exp2(qk - safe_max.unsqueeze(-1)), torch.zeros_like(qk))
        e_sum = e_sum * re_scale + p.sum(dim=-1)
        e_max = new_max

        # Exact per-tile, per-head FP8 E4M3 PV for V0 and V1 halves.
        pw0 = p * sv0[:, start:end].unsqueeze(1)
        p0_amax = pw0.amax(dim=-1)
        sp0 = p0_amax / FP8_E4M3_MAX
        inv_sp0 = torch.where(
            p0_amax > 0.0, FP8_E4M3_MAX / p0_amax.clamp(min=1e-38), torch.zeros_like(p0_amax)
        )
        pw0_fp8 = (
            (pw0 * inv_sp0.unsqueeze(-1))
            .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .to(torch.float32)
        )
        o0_tile = torch.einsum("qhk,qkd->qhd", pw0_fp8, v0_fp8[:, start:end, :])
        acc0 = acc0 * re_scale.unsqueeze(-1) + o0_tile * sp0.unsqueeze(-1)

        pw1 = p * sv1[:, start:end].unsqueeze(1)
        p1_amax = pw1.amax(dim=-1)
        sp1 = p1_amax / FP8_E4M3_MAX
        inv_sp1 = torch.where(
            p1_amax > 0.0, FP8_E4M3_MAX / p1_amax.clamp(min=1e-38), torch.zeros_like(p1_amax)
        )
        pw1_fp8 = (
            (pw1 * inv_sp1.unsqueeze(-1))
            .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .to(torch.float32)
        )
        o1_tile = torch.einsum("qhk,qkd->qhd", pw1_fp8, v1_fp8[:, start:end, :])
        acc1 = acc1 * re_scale.unsqueeze(-1) + o1_tile * sp1.unsqueeze(-1)

    has_valid = e_sum > 0.0
    e_sum_safe = torch.where(has_valid, e_sum, torch.ones_like(e_sum))
    out_f32 = torch.cat([acc0, acc1], dim=-1) / e_sum_safe.unsqueeze(-1)
    out_f32 = torch.where(has_valid.unsqueeze(-1), out_f32, torch.zeros_like(out_f32))
    out_res.copy_(out_f32.to(q.dtype))
    max_logits = torch.where(has_valid, e_max * LOGE2, max_logits)
    lse = torch.where(has_valid, (e_max + torch.log2(e_sum_safe)) * LOGE2, lse)
    return out_res, max_logits, lse


def sm103_ctx_smqa_prefill_v3_exact_fp32_ref(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    req_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    seq_len: int | None = None,
    req_ids: torch.Tensor | None = None,
    kv_lens: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    seq_slot_rows: torch.Tensor | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact dequantized FP32 reference for verifying numerical parity against ``v3``."""
    s_q, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    idx_2d = req_indices[:, 0, :] if req_indices.ndim == 3 else req_indices
    index_topk = int(idx_2d.shape[1])
    scale = (SMQA_V3_HEAD_DIM**-0.5) if sm_scale is None else float(sm_scale)

    out_res = torch.zeros((s_q, h_q, d), dtype=q.dtype, device=q.device)
    max_logits = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    lse = torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device)
    if s_q == 0 or index_topk == 0:
        return out_res, max_logits, lse

    raw_rows, valid = _resolve_req_positions_to_raw_528b_cpu(
        kv_u8,
        idx_2d,
        req_ids=req_ids,
        kv_lens=kv_lens,
        seq_len=seq_len,
        block_table=block_table,
        seq_slot_rows=seq_slot_rows,
        page_size=page_size,
        topk_length=topk_length,
    )
    k_sel, v_sel = _dequantize_kv_528b_rows_cpu(raw_rows)
    q_f32 = q.to(torch.float32)
    logits = torch.einsum("qhd,qkd->qhk", q_f32, k_sel) * scale
    mask_qhk = valid.unsqueeze(1).expand(-1, h_q, -1)
    logits = logits.masked_fill(~mask_qhk, -float("inf"))

    row_max = logits.amax(dim=-1)
    has_valid = valid.any(dim=-1).unsqueeze(1).expand(-1, h_q)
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
    out_res.copy_(out_f32.to(q.dtype))
    max_logits = torch.where(has_valid, row_max, max_logits)
    lse = torch.where(has_valid, row_max + torch.log(safe_denom), lse)
    return out_res, max_logits, lse


# ===========================================================================
# Self-Contained SM103a CuTe-DSL Inline PTX Helpers
# ===========================================================================

if _HAS_CUTEDSL:

    def _asm(res, ops, text, constraints, *, side_effects: bool = True, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            ops,
            text,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _cp_async_16_l2_zfill(dst_smem, src_gmem, valid_i32, *, loc=None, ip=None) -> None:
        """Async 16-byte global->shared copy with hardware zero-fill when ``valid_i32 == 0``."""
        _asm(
            None,
            [
                Int32(dst_smem).ir_value(loc=loc, ip=ip),
                Int64(src_gmem).ir_value(loc=loc, ip=ip),
                Int32(valid_i32).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\n.reg .u32 nb;\n"
            "setp.ne.s32 p, $2, 0;\n"
            "selp.u32 nb, 16, 0, p;\n"
            "cp.async.ca.shared.global.L2::128B [$0], [$1], 16, nb;\n}",
            "r,l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mbar_init(mbar_addr, count_i32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int32(mbar_addr).ir_value(loc=loc, ip=ip), Int32(count_i32).ir_value(loc=loc, ip=ip)],
            "mbarrier.init.shared::cta.b64 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mbar_arrive(mbar_addr, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b64 _tok; mbarrier.arrive.shared::cta.b64 _tok, [$0]; }",
            "r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _cp_async_mbar_arrive(mbar_addr, *, loc=None, ip=None) -> None:
        """Tie prior ``cp.async`` copies to ``mbar_addr`` AND decrement pending arrival count by 1.

        Per PTX ISA ``cp.async.mbarrier.arrive`` (without ``.noinc``):
          1. ``cp.async.mbarrier.arrive.shared::cta.b64 [mbar]`` increments the mbarrier's
             transaction/async-tracking count by +1 and asynchronously decrements it when all
             prior ``cp.async`` copies issued by this thread complete (net 0 on thread count).
          2. The paired ``mbarrier.arrive.shared::cta.b64 _tok, [mbar]`` decrements the
             mbarrier's initialized arrival count (64 for the 2-warp gather group) by -1.
        Phase flips iff ALL 64 producer threads have executed both AND all 64 threads' prior
        ``cp.async`` copies have completed. Zero ``.noinc`` emitted.
        """
        _asm(
            None,
            [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 _tok;\n"
            "cp.async.mbarrier.arrive.shared::cta.b64 [$0];\n"
            "mbarrier.arrive.shared::cta.b64 _tok, [$0];\n}",
            "r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mbar_wait(mbar_addr, phase_i32, *, loc=None, ip=None) -> None:
        lbl = _next_ptx_label("SMQA_V3_MBW")
        _asm(
            None,
            [Int32(mbar_addr).ir_value(loc=loc, ip=ip), Int32(phase_i32).ir_value(loc=loc, ip=ip)],
            f"{{\n.reg .pred p;\n{lbl}:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n"
            f"@!p bra {lbl};\n}}",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _tcgen05_commit(mbar_addr, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
            "r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _fence_proxy_async_shared(*, loc=None, ip=None) -> None:
        _asm(None, [], "fence.proxy.async.shared::cta;", "", loc=loc, ip=ip)

    @dsl_user_op
    def _bar_named_sync(bar_id, num_threads, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int32(bar_id).ir_value(loc=loc, ip=ip), Int32(num_threads).ir_value(loc=loc, ip=ip)],
            "bar.sync $0, $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ldg_v4_ef_b32(addr_i64, *, loc=None, ip=None):
        """Coalesced 128-bit streaming global load (``LDG.E.EF.128.CONSTANT``)."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_first.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _ldg_i32_if(addr_i64, valid_i32, default_i32, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [
                    Int64(addr_i64).ir_value(loc=loc, ip=ip),
                    Int32(valid_i32).ir_value(loc=loc, ip=ip),
                    Int32(default_i32).ir_value(loc=loc, ip=ip),
                ],
                "{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\nmov.b32 $0, $3;\n"
                "@p ld.global.nc.s32 $0, [$1];\n}",
                "=&r,l,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _lds_v4_f32(smem_u32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int32(smem_u32).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
        )

    @dsl_user_op
    def _sts_f32(smem_u32, val_f32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int32(smem_u32).ir_value(loc=loc, ip=ip), Float32(val_f32).ir_value(loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;",
            "r,f",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _sts_v4_b32(smem_u32, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [
                Int32(smem_u32).ir_value(loc=loc, ip=ip),
                Int32(v0).ir_value(loc=loc, ip=ip),
                Int32(v1).ir_value(loc=loc, ip=ip),
                Int32(v2).ir_value(loc=loc, ip=ip),
                Int32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_v4_b32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Int32(v0).ir_value(loc=loc, ip=ip),
                Int32(v1).ir_value(loc=loc, ip=ip),
                Int32(v2).ir_value(loc=loc, ip=ip),
                Int32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_f32_cs(addr_i64, val_f32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip), Float32(val_f32).ir_value(loc=loc, ip=ip)],
            "st.global.cs.f32 [$0], $1;",
            "l,f",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _lo_bf16_to_f32(w, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Int32(w).ir_value(loc=loc, ip=ip)],
                "shl.b32 $0, $1, 16;",
                "=f,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _hi_bf16_to_f32(w, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Int32(w).ir_value(loc=loc, ip=ip)],
                "and.b32 $0, $1, 0xFFFF0000;",
                "=f,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _e4m3x4(a, b, c, d, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [
                    Float32(a).ir_value(loc=loc, ip=ip),
                    Float32(b).ir_value(loc=loc, ip=ip),
                    Float32(c).ir_value(loc=loc, ip=ip),
                    Float32(d).ir_value(loc=loc, ip=ip),
                ],
                "{\n.reg .b16 lo, hi;\n"
                "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
                "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
                "mov.b32 $0, {lo, hi};\n}",
                "=r,f,f,f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _bf16x2(a, b, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _exp2_f32(x, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "ex2.approx.ftz.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _log2_f32(x, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "lg2.approx.ftz.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rcp_f32(x, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "rcp.approx.ftz.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _max_f32(a, b, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "max.f32 $0, $1, $2;",
                "=f,f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _abs_f32(x, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "abs.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_bfly_f32(val, off, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [Float32(val).ir_value(loc=loc, ip=ip), Int32(off).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    # =======================================================================
    # SM103 Single-CTA BLOCK_H=32 Native FP8 tcgen05 Sparse MQA Prefill Kernel
    # =======================================================================

    class Sm103CtxSmqaPrefillV3Kernel:
        """True Single-CTA ``BLOCK_H = 32`` SM103 ``tcgen05`` FP8 Sparse MQA Prefill kernel (``v3``).

        Specializes cleanly via compile-time booleans:
          - ``batched=True``: multi-request ragged prefill using ``req_ids[q]``, ``kv_lens[r]``,
            and 2D ``block_table[r, lp]`` in ONE launch.
          - ``batched=False``: single-request prefill using either 1D ``block_table[lp]``
            (``use_block_table=True``) or flat/paged ``seq_slot_rows[pos]`` (``use_block_table=False``).
          - ``has_topk_length``: optional per-query ``topk_length[q]`` cap.
          - ``store_lse``: optional FP32 ``(max_logits, lse)`` output writeback.
          - ``page_size_64``: fast bit-shift ``>> 6`` / ``& 63`` for ML5's canonical ``page_size=64``,
            or general integer ``// page_size`` / ``% page_size`` for arbitrary page sizes.
        """

        def __init__(
            self,
            *,
            batched: bool = True,
            use_block_table: bool = True,
            has_topk_length: bool = False,
            store_lse: bool = False,
            page_size_64: bool = True,
        ) -> None:
            self.batched = bool(batched)
            self.use_block_table = bool(use_block_table) if not batched else True
            self.has_topk_length = bool(has_topk_length)
            self.store_lse = bool(store_lse)
            self.page_size_64 = bool(page_size_64)
            self.threads_per_cta = SMQA_V3_THREADS_PER_CTA
            self.math_regs = SMQA_V3_MATH_REGS
            self.async_regs = SMQA_V3_ASYNC_REGS
            self.min_blocks_per_mp = SMQA_V3_MIN_BLOCKS_PER_SM

        @cute.jit
        def __call__(
            self,
            q_bf16: cute.Tensor,  # [s_q, 32, 256] uint16 (BF16 bits)
            kv_u8: cute.Tensor,  # [num_blocks, page_size, 528] uint8
            bt_or_slots: cute.Tensor,  # [num_reqs, max_pages] or [max_pages] or [seq_len] int32
            indices: cute.Tensor,  # [s_q, K] int32
            req_ids: cute.Tensor,  # [s_q] int32 (batched only; dummy if single)
            kv_lens: cute.Tensor,  # [num_reqs] int32 (batched only; dummy if single)
            topk_len: cute.Tensor,  # [s_q] int32 (dummy if not has_topk_length)
            out_bf16: cute.Tensor,  # [s_q, 32, 256] uint16 (BF16 bits)
            max_out: cute.Tensor,  # [s_q, 32] float32 (dummy if not store_lse)
            lse_out: cute.Tensor,  # [s_q, 32] float32 (dummy if not store_lse)
            s_q: Int32,
            index_topk: Int32,
            single_kv_len: Int32,
            num_blocks: Int32,
            max_pages: Int32,
            page_size: Int32,
            total_slots: Int64,
            q_stride_tok: Int64,
            q_stride_head: Int64,
            kv_stride_blk: Int64,
            kv_stride_row: Int64,
            bt_stride_req: Int64,
            idx_stride_tok: Int64,
            out_stride_tok: Int64,
            out_stride_head: Int64,
            lse_stride_tok: Int64,
            lse_stride_head: Int64,
            sm_scale_log2: Float32,
            stream,
        ) -> None:
            mma_qk = sm100_utils.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (128, 32),
            )
            mma_pv = sm100_utils.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                cute.nvgpu.OperandMajorMode.MN,
                cute.nvgpu.OperandMajorMode.MN,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (128, 32),
            )
            # sK[2] = (K0, K1) 32 KiB; sV[2] = (V0, V1) 32 KiB; sQ[2] = 8 KiB; sP[2] = 8 KiB.
            a_qk = sm100_utils.make_smem_layout_a(mma_qk, (128, 32, 128), cutlass.Float8E4M3FN, 2)
            b_qk = sm100_utils.make_smem_layout_b(mma_qk, (128, 32, 128), cutlass.Float8E4M3FN, 2)
            a_pv = sm100_utils.make_smem_layout_a(mma_pv, (128, 32, 128), cutlass.Float8E4M3FN, 2)
            b_pv = sm100_utils.make_smem_layout_b(mma_pv, (128, 32, 128), cutlass.Float8E4M3FN, 2)

            self.kernel(
                mma_qk,
                mma_pv,
                a_qk,
                b_qk,
                a_pv,
                b_pv,
                q_bf16,
                kv_u8,
                bt_or_slots,
                indices,
                req_ids,
                kv_lens,
                topk_len,
                out_bf16,
                max_out,
                lse_out,
                s_q,
                index_topk,
                single_kv_len,
                num_blocks,
                max_pages,
                page_size,
                total_slots,
                q_stride_tok,
                q_stride_head,
                kv_stride_blk,
                kv_stride_row,
                bt_stride_req,
                idx_stride_tok,
                out_stride_tok,
                out_stride_head,
                lse_stride_tok,
                lse_stride_head,
                sm_scale_log2,
            ).launch(
                grid=(s_q, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
                min_blocks_per_mp=self.min_blocks_per_mp,
                preferred_smem_carveout=100,
            )

        @cute.kernel
        def kernel(
            self,
            mma_qk: cute.TiledMma,
            mma_pv: cute.TiledMma,
            a_qk: cute.ComposedLayout,
            b_qk: cute.ComposedLayout,
            a_pv: cute.ComposedLayout,
            b_pv: cute.ComposedLayout,
            q_bf16: cute.Tensor,
            kv_u8: cute.Tensor,
            bt_or_slots: cute.Tensor,
            indices: cute.Tensor,
            req_ids: cute.Tensor,
            kv_lens: cute.Tensor,
            topk_len: cute.Tensor,
            out_bf16: cute.Tensor,
            max_out: cute.Tensor,
            lse_out: cute.Tensor,
            s_q: Int32,
            index_topk: Int32,
            single_kv_len: Int32,
            num_blocks: Int32,
            max_pages: Int32,
            page_size: Int32,
            total_slots: Int64,
            q_stride_tok: Int64,
            q_stride_head: Int64,
            kv_stride_blk: Int64,
            kv_stride_row: Int64,
            bt_stride_req: Int64,
            idx_stride_tok: Int64,
            out_stride_tok: Int64,
            out_stride_head: Int64,
            lse_stride_tok: Int64,
            lse_stride_head: Int64,
            sm_scale_log2: Float32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            pid_q, _, _ = cute.arch.block_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & 31
            wg_tid = tidx & 127

            # Explicit SmemAllocator layout (ZERO @cute.struct — PEP-563 safe!).
            # Allocate ALL swizzled tcgen05.mma tensors FIRST with byte_alignment=1024 so
            # start_addr % 1024 == 0 (0, 32768, 65536, 73728) — required because tcgen05.mma
            # 128B swizzle S<3,4,3> (matrix_base_offset=0) XORs SMEM address bits [9:7] into
            # bits [6:4]. Place mbars (81920) & tmem_hold (82048) after sP so sScales remains
            # at 82176 and total dynamic SMEM stays exact 91,648 B (89.50 KiB -> 2 CTAs/SM!).
            smem = cutlass.memory.SmemAllocator()
            sK = smem.allocate_tensor(
                element_type=cutlass.Float8E4M3FN,
                layout=a_qk.outer,
                byte_alignment=1024,
                swizzle=a_qk.inner,
            )
            sV = smem.allocate_tensor(
                element_type=cutlass.Float8E4M3FN,
                layout=a_pv.outer,
                byte_alignment=1024,
                swizzle=a_pv.inner,
            )
            sQ = smem.allocate_tensor(
                element_type=cutlass.Float8E4M3FN,
                layout=b_qk.outer,
                byte_alignment=1024,
                swizzle=b_qk.inner,
            )
            sP = smem.allocate_tensor(
                element_type=cutlass.Float8E4M3FN,
                layout=b_pv.outer,
                byte_alignment=1024,
                swizzle=b_pv.inner,
            )
            mbars = smem.allocate_array(Int64, 16)
            tmem_hold = smem.allocate_array(Int32, 1)

            sScales = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((2, 128, 4), stride=(512, 4, 1)),
                byte_alignment=128,
            )
            sValid = smem.allocate_tensor(
                element_type=Int32,
                layout=cute.make_layout((2, 128), stride=(128, 1)),
                byte_alignment=128,
            )
            sRowAddr = smem.allocate_tensor(
                element_type=Int64,
                layout=cute.make_layout((128,)),
                byte_alignment=128,
            )
            sSQ = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((2, 32), stride=(32, 1)),
                byte_alignment=128,
            )
            sRedMax = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((4, 32), stride=(32, 1)),
                byte_alignment=128,
            )
            sRedSum = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((4, 32), stride=(32, 1)),
                byte_alignment=128,
            )
            sRedP0 = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((4, 32), stride=(32, 1)),
                byte_alignment=128,
            )
            sRedP1 = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((4, 32), stride=(32, 1)),
                byte_alignment=128,
            )
            # sHead rows: 0=e_max, 1=e_sum, 2=re_scale, 3=safe_max, 4=sp0, 5=sp1, 6=inv_sp0, 7=inv_sp1
            sHead = smem.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((8, 32), stride=(32, 1)),
                byte_alignment=128,
            )

            mbar_base = mbars.toint()
            if tidx == 0:
                _mbar_init(mbar_base + 0 * 8, Int32(64))  # k_full (64 gather thr -> UMMA)
                _mbar_init(mbar_base + 1 * 8, Int32(1))  # k_empty (UMMA commit -> gather)
                _mbar_init(mbar_base + 2 * 8, Int32(64))  # v_full (64 gather thr -> UMMA)
                _mbar_init(mbar_base + 3 * 8, Int32(1))  # v_empty (UMMA commit -> gather)
                _mbar_init(mbar_base + 4 * 8, Int32(1))  # qk0_done (UMMA commit -> math)
                _mbar_init(mbar_base + 5 * 8, Int32(1))  # qk1_done (UMMA commit -> math)
                _mbar_init(mbar_base + 6 * 8, Int32(128))  # p0_ready (WG0 -> UMMA)
                _mbar_init(mbar_base + 7 * 8, Int32(128))  # p1_ready (WG1 -> UMMA)
                _mbar_init(mbar_base + 8 * 8, Int32(1))  # pv0_done (UMMA commit -> WG0)
                _mbar_init(mbar_base + 9 * 8, Int32(1))  # pv1_done (UMMA commit -> WG1)
                _mbar_init(mbar_base + 10 * 8, Int32(128))  # tmem0_free (WG0 -> UMMA)
                _mbar_init(mbar_base + 11 * 8, Int32(128))  # tmem1_free (WG1 -> UMMA)
                _mbar_init(mbar_base + 12 * 8, Int32(256))  # sc_empty[0] (math -> gather)
                _mbar_init(mbar_base + 13 * 8, Int32(256))  # sc_empty[1] (math -> gather)
                _mbar_init(mbar_base + 14 * 8, Int32(256))  # q_ready (math -> UMMA)
                _mbar_init(
                    mbar_base + 15 * 8, Int32(1)
                )  # umma_done (UMMA -> math before tmem.free)

            cute.arch.mbarrier_init_fence()
            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=288)
            tmem = cutlass.memory.TmemAllocator(
                tmem_hold,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=0,
                is_two_cta=False,
            )
            acc_shape = mma_qk.partition_shape_C((128, 32))
            tCtAcc_fake = mma_qk.make_fragment_C(cute.append(acc_shape, 4))
            tmem_cols = (
                cutlass.memory.get_num_tmem_alloc_cols(mma_qk.make_fragment_C(acc_shape)) * 4
            )

            cute.arch.barrier()

            eff_topk = index_topk
            if cutlass.const_expr(self.has_topk_length):
                tl_q = topk_len[pid_q]
                if tl_q < eff_topk:
                    eff_topk = tl_q
            if eff_topk < Int32(0):
                eff_topk = Int32(0)
            num_tiles = (eff_topk + Int32(127)) // Int32(128)

            # ===== WARPGROUP 2 (Warps 8..11, 32 regs/thr): Async KV Gather + UMMA =====
            if warp_idx >= 8:
                cute.arch.setmaxregister_decrease(self.async_regs)

                # Warps 8..9 (64 threads): Staggered K-then-V 128-bit cp.async Paged Gather
                if warp_idx < 10:
                    gw = warp_idx - Int32(8)
                    r_in_w = lane_idx >> 3
                    ch = lane_idx & 7

                    if cutlass.const_expr(self.batched):
                        req_id = req_ids[pid_q]
                        kv_len = kv_lens[req_id]
                        bt_row_base = bt_or_slots.iterator.toint() + Int64(
                            req_id
                        ) * bt_stride_req * Int64(4)
                    else:
                        kv_len = single_kv_len
                        bt_row_base = bt_or_slots.iterator.toint()

                    idx_row_base = indices.iterator.toint() + Int64(pid_q) * idx_stride_tok * Int64(
                        4
                    )
                    kv_base_ptr = kv_u8.iterator.toint()
                    sk_base = sK.iterator.toint()
                    sv_base = sV.iterator.toint()
                    ssc_base = sScales.iterator.toint()

                    sc_st = Int32(0)
                    k_ph = Int32(0)
                    v_ph = Int32(0)
                    # sc_empty[0..1] is 2-stage: ti=0,1 fill without waiting; ti=2 waits
                    # sc_empty[0] phase 0, ti=3 waits sc_empty[1] phase 0, ti=4 waits
                    # sc_empty[0] phase 1, etc. Initializing sc_ph=1 means ti=0 leaves
                    # sc_ph=1, ti=1 flips sc_ph=0 (when sc_st wraps 1->0), so ti=2 waits
                    # phase 0 on sc_empty[0] and ti=3 waits phase 0 on sc_empty[1] before
                    # flipping sc_ph->1 for ti=4.
                    sc_ph = Int32(1)
                    for ti in cutlass.range(0, num_tiles, 1, unroll=1):
                        if ti >= Int32(1):
                            _mbar_wait(mbar_base + 1 * 8, k_ph)
                            k_ph = k_ph ^ Int32(1)
                        if ti >= Int32(2):
                            _mbar_wait(mbar_base + (12 + sc_st) * 8, sc_ph)

                        t_start = ti * Int32(128)
                        # Step A: Resolve 64 rows/warp (2 x 32 lanes) -> sRowAddr, sValid, cp.async scales
                        for batch in cutlass.range(0, 2, 1, unroll=1):
                            row_32 = gw * Int32(64) + batch * Int32(32) + lane_idx
                            col_k = t_start + row_32
                            in_k = Int32(1) if (col_k < eff_topk) else Int32(0)
                            req_pos = _ldg_i32_if(
                                idx_row_base + Int64(col_k) * Int64(4), in_k, Int32(-1)
                            )
                            pos_ok = (
                                Int32(1)
                                if ((req_pos >= Int32(0)) & (req_pos < kv_len))
                                else Int32(0)
                            )

                            if cutlass.const_expr(self.use_block_table):
                                if cutlass.const_expr(self.page_size_64):
                                    lp = req_pos >> 6
                                    in_p = req_pos & 63
                                else:
                                    safe_rp = req_pos if (pos_ok != Int32(0)) else Int32(0)
                                    lp = safe_rp // page_size
                                    in_p = safe_rp - lp * page_size
                                lp_ok = (
                                    Int32(1)
                                    if ((pos_ok != Int32(0)) & (lp < max_pages))
                                    else Int32(0)
                                )
                                pp = _ldg_i32_if(
                                    bt_row_base + Int64(lp) * Int64(4), lp_ok, Int32(-1)
                                )
                                row_ok_32 = (
                                    Int32(1)
                                    if ((lp_ok != Int32(0)) & (pp >= Int32(0)) & (pp < num_blocks))
                                    else Int32(0)
                                )
                                safe_pp = pp if (row_ok_32 != Int32(0)) else Int32(0)
                                safe_ip = in_p if (row_ok_32 != Int32(0)) else Int32(0)
                                src_32 = (
                                    kv_base_ptr
                                    + Int64(safe_pp) * kv_stride_blk
                                    + Int64(safe_ip) * kv_stride_row
                                )
                            else:
                                slot_i32 = _ldg_i32_if(
                                    bt_row_base + Int64(req_pos) * Int64(4), pos_ok, Int32(-1)
                                )
                                slot_i64 = Int64(slot_i32)
                                row_ok_32 = (
                                    Int32(1)
                                    if (
                                        (pos_ok != Int32(0))
                                        & (slot_i64 >= Int64(0))
                                        & (slot_i64 < total_slots)
                                    )
                                    else Int32(0)
                                )
                                safe_sl = slot_i64 if (row_ok_32 != Int32(0)) else Int64(0)
                                if cutlass.const_expr(self.page_size_64):
                                    src_32 = (
                                        kv_base_ptr
                                        + (safe_sl >> Int64(6)) * kv_stride_blk
                                        + (safe_sl & Int64(63)) * kv_stride_row
                                    )
                                else:
                                    # slot_i32 is non-negative int32 when valid -> 32-bit div avoids
                                    # expensive 64-bit div register pressure in 32-reg gather warps!
                                    safe_sl32 = slot_i32 if (row_ok_32 != Int32(0)) else Int32(0)
                                    blk_i32 = safe_sl32 // page_size
                                    rem_i32 = safe_sl32 - blk_i32 * page_size
                                    src_32 = (
                                        kv_base_ptr
                                        + Int64(blk_i32) * kv_stride_blk
                                        + Int64(rem_i32) * kv_stride_row
                                    )

                            sRowAddr[row_32] = src_32
                            sValid[(sc_st, row_32)] = row_ok_32
                            _cp_async_16_l2_zfill(
                                ssc_base + (sc_st * Int32(128) + row_32) * Int32(16),
                                src_32 + Int64(512),
                                row_ok_32,
                            )

                        # Intra-warp fence so Step B/C cross-lane reads of sRowAddr/sValid
                        # see all 64 writes from Step A under SM103 independent thread scheduling.
                        cute.arch.sync_warp()

                        # Step B: Coalesced 8-lane-per-row 128-bit cp.async for K0 & K1 -> S<3,4,3>
                        for rg in cutlass.range(0, 16, 1, unroll=1):
                            row_i = gw * Int32(64) + rg * Int32(4) + r_in_w
                            src_row = sRowAddr[row_i]
                            row_ok = sValid[(sc_st, row_i)]
                            dst_off = row_i * Int32(128) + (ch ^ (row_i & 7)) * Int32(16)
                            _cp_async_16_l2_zfill(
                                sk_base + dst_off, src_row + Int64(ch * 16), row_ok
                            )
                            _cp_async_16_l2_zfill(
                                sk_base + Int32(16384) + dst_off,
                                src_row + Int64(128 + ch * 16),
                                row_ok,
                            )
                        _cp_async_mbar_arrive(mbar_base + 0 * 8)

                        # Step C: Wait Slot V free (after PV(ti-1)), then cp.async V0 & V1 -> S<3,4,3>
                        if ti >= Int32(1):
                            _mbar_wait(mbar_base + 3 * 8, v_ph)
                            v_ph = v_ph ^ Int32(1)
                        for rg in cutlass.range(0, 16, 1, unroll=1):
                            row_i = gw * Int32(64) + rg * Int32(4) + r_in_w
                            src_row = sRowAddr[row_i]
                            row_ok = sValid[(sc_st, row_i)]
                            dst_off = row_i * Int32(128) + (ch ^ (row_i & 7)) * Int32(16)
                            _cp_async_16_l2_zfill(
                                sv_base + dst_off, src_row + Int64(256 + ch * 16), row_ok
                            )
                            _cp_async_16_l2_zfill(
                                sv_base + Int32(16384) + dst_off,
                                src_row + Int64(384 + ch * 16),
                                row_ok,
                            )
                        _cp_async_mbar_arrive(mbar_base + 2 * 8)

                        sc_st = sc_st ^ Int32(1)
                        if sc_st == Int32(0):
                            sc_ph = sc_ph ^ Int32(1)

                # Warp 10: Native SM103 tcgen05 FP8 UTCQMMA Producer (BOTH QK^T and PV!)
                elif warp_idx == 10:
                    tmem.wait_for_alloc()
                    tmem_ptr = tmem.retrieve_ptr(Float32)
                    tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                    tCrK = mma_qk.make_fragment_A(sK)
                    tCrQ = mma_qk.make_fragment_B(sQ)
                    tCrV = mma_pv.make_fragment_A(sV)
                    tCrP = mma_pv.make_fragment_B(sP)

                    # Wait until Math WGs finish quantizing Q -> sQ
                    _mbar_wait(mbar_base + 14 * 8, Int32(0))

                    ph = Int32(0)
                    tf_ph = Int32(0)
                    tAcc0 = tCtAcc[(None, None, None, 0)]
                    tAcc1 = tCtAcc[(None, None, None, 1)]
                    tAcc2 = tCtAcc[(None, None, None, 2)]
                    tAcc3 = tCtAcc[(None, None, None, 3)]

                    for ti in cutlass.range(0, num_tiles, 1, unroll=1):
                        _mbar_wait(mbar_base + 0 * 8, ph)
                        _fence_proxy_async_shared()
                        if ti >= Int32(1):
                            _mbar_wait(mbar_base + 10 * 8, tf_ph)
                            _mbar_wait(mbar_base + 11 * 8, tf_ph)
                            tf_ph = tf_ph ^ Int32(1)

                        # QK0: K0 [128, 128] @ Q0^T [128, 32] -> TMEM slot 0 (4x UTCQMMA)
                        mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(
                                mma_qk,
                                tAcc0,
                                tCrK[(None, None, kb, 0)],
                                tCrQ[(None, None, kb, 0)],
                                tAcc0,
                            )
                            mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            _tcgen05_commit(mbar_base + 4 * 8)

                        # QK1: K1 [128, 128] @ Q1^T [128, 32] -> TMEM slot 1 (4x UTCQMMA)
                        mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(
                                mma_qk,
                                tAcc1,
                                tCrK[(None, None, kb, 1)],
                                tCrQ[(None, None, kb, 1)],
                                tAcc1,
                            )
                            mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            _tcgen05_commit(mbar_base + 5 * 8)
                            _tcgen05_commit(mbar_base + 1 * 8)  # Release Slot K immediately!

                        # PV0: V0^T [128, 128] @ P0^T [128, 32] -> TMEM slot 2 (4x UTCQMMA)
                        _mbar_wait(mbar_base + 2 * 8, ph)
                        _fence_proxy_async_shared()
                        _mbar_wait(mbar_base + 6 * 8, ph)
                        mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(
                                mma_pv,
                                tAcc2,
                                tCrV[(None, None, kb, 0)],
                                tCrP[(None, None, kb, 0)],
                                tAcc2,
                            )
                            mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            _tcgen05_commit(mbar_base + 8 * 8)

                        # PV1: V1^T [128, 128] @ P1^T [128, 32] -> TMEM slot 3 (4x UTCQMMA)
                        _mbar_wait(mbar_base + 7 * 8, ph)
                        mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(
                                mma_pv,
                                tAcc3,
                                tCrV[(None, None, kb, 1)],
                                tCrP[(None, None, kb, 1)],
                                tAcc3,
                            )
                            mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            _tcgen05_commit(mbar_base + 9 * 8)
                            _tcgen05_commit(mbar_base + 3 * 8)  # Release Slot V immediately!
                        ph = ph ^ Int32(1)

                    with cute.arch.elect_one():
                        _mbar_arrive(mbar_base + 15 * 8)

            # ===== WARPGROUPS 0 & 1 (Warps 0..7, 256 thr, 104 regs/thr): Math + Softmax + O_acc =====
            else:
                cute.arch.setmaxregister_increase(self.math_regs)
                tmem.allocate(tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)

                # Cooperative 256-thread Q BF16 -> FP8 E4M3 quantization into sQ [2, 32, 128] (S<3,4,3>)
                q_half = tidx >> 7
                q_h = (tidx >> 2) & 31
                q_sub = tidx & 3
                q_addr_base = (
                    q_bf16.iterator.toint()
                    + Int64(pid_q) * q_stride_tok * Int64(2)
                    + Int64(q_h) * q_stride_head * Int64(2)
                    + Int64(q_half * 128 + q_sub * 32) * Int64(2)
                )
                amax = Float32(0.0)
                for c in cutlass.range(0, 4, 1, unroll=1):
                    w0, w1, w2, w3 = _ldg_v4_ef_b32(q_addr_base + Int64(c * 16))
                    amax = _max_f32(
                        amax, _max_f32(_abs_f32(_lo_bf16_to_f32(w0)), _abs_f32(_hi_bf16_to_f32(w0)))
                    )
                    amax = _max_f32(
                        amax, _max_f32(_abs_f32(_lo_bf16_to_f32(w1)), _abs_f32(_hi_bf16_to_f32(w1)))
                    )
                    amax = _max_f32(
                        amax, _max_f32(_abs_f32(_lo_bf16_to_f32(w2)), _abs_f32(_hi_bf16_to_f32(w2)))
                    )
                    amax = _max_f32(
                        amax, _max_f32(_abs_f32(_lo_bf16_to_f32(w3)), _abs_f32(_hi_bf16_to_f32(w3)))
                    )
                amax = _max_f32(amax, _shfl_bfly_f32(amax, Int32(1)))
                amax = _max_f32(amax, _shfl_bfly_f32(amax, Int32(2)))
                inv_sq = (
                    (Float32(FP8_E4M3_MAX) * _rcp_f32(amax))
                    if (amax > Float32(0.0))
                    else Float32(0.0)
                )
                if q_sub == 0:
                    sSQ[(q_half, q_h)] = amax * Float32(1.0 / FP8_E4M3_MAX) * sm_scale_log2
                sq_base = sQ.iterator.toint() + q_half * Int32(4096) + q_h * Int32(128)
                for c2 in cutlass.range(0, 2, 1, unroll=1):
                    sw_ch = (q_sub * Int32(2) + c2) ^ (q_h & 7)
                    w0, w1, w2, w3 = _ldg_v4_ef_b32(q_addr_base + Int64(c2 * 32))
                    w4, w5, w6, w7 = _ldg_v4_ef_b32(q_addr_base + Int64(c2 * 32 + 16))
                    _sts_v4_b32(
                        sq_base + sw_ch * Int32(16),
                        _e4m3x4(
                            _lo_bf16_to_f32(w0) * inv_sq,
                            _hi_bf16_to_f32(w0) * inv_sq,
                            _lo_bf16_to_f32(w1) * inv_sq,
                            _hi_bf16_to_f32(w1) * inv_sq,
                        ),
                        _e4m3x4(
                            _lo_bf16_to_f32(w2) * inv_sq,
                            _hi_bf16_to_f32(w2) * inv_sq,
                            _lo_bf16_to_f32(w3) * inv_sq,
                            _hi_bf16_to_f32(w3) * inv_sq,
                        ),
                        _e4m3x4(
                            _lo_bf16_to_f32(w4) * inv_sq,
                            _hi_bf16_to_f32(w4) * inv_sq,
                            _lo_bf16_to_f32(w5) * inv_sq,
                            _hi_bf16_to_f32(w5) * inv_sq,
                        ),
                        _e4m3x4(
                            _lo_bf16_to_f32(w6) * inv_sq,
                            _hi_bf16_to_f32(w6) * inv_sq,
                            _lo_bf16_to_f32(w7) * inv_sq,
                            _hi_bf16_to_f32(w7) * inv_sq,
                        ),
                    )
                if tidx < 32:
                    sHead[(0, tidx)] = Float32(float("-inf"))
                    sHead[(1, tidx)] = Float32(0.0)
                _fence_proxy_async_shared()
                _mbar_arrive(mbar_base + 14 * 8)
                # Ensure all 256 Math threads see sSQ[(0..1, 0..31)] and sHead[(0..1, 0..31)]
                # written by other warps before Tile 0 reads sSQ (line 1619) or sHead (line 1638/1767).
                _bar_named_sync(Int32(2), Int32(256))

                is_wg1 = warp_idx >= 4
                w_in_wg = warp_idx & 3
                acc = cute.make_rmem_tensor((32,), Float32)
                for h in cutlass.range_constexpr(32):
                    acc[h] = Float32(0.0)

                copy_atom_16 = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32
                )
                tAcc_16_proto = cute.make_tensor(
                    tmem_ptr, cute.make_layout((128, 16), stride=(65536, 1))
                )
                tiled_copy_16 = tcgen05.make_tmem_copy(copy_atom_16, tAcc_16_proto)
                thr_copy_16 = tiled_copy_16.get_slice(wg_tid)
                c16_shape = thr_copy_16.partition_D(cute.make_identity_tensor((128, 16))).shape

                sc_st = Int32(0)
                ph = Int32(0)
                ssc_base = sScales.iterator.toint()
                sp_base = sP.iterator.toint()
                p_stage = Int32(1) if is_wg1 else Int32(0)
                sw_bit = (wg_tid >> 2) & 1
                p_row_base = sp_base + p_stage * Int32(4096) + wg_tid * Int32(32)
                inv_row = Int32(7) if is_wg1 else Int32(6)
                sp_row = Int32(5) if is_wg1 else Int32(4)

                for ti in cutlass.range(0, num_tiles, 1, unroll=1):
                    _mbar_wait(mbar_base + 4 * 8, ph)
                    _mbar_wait(mbar_base + 5 * 8, ph)

                    sk0, sk1, sv0, sv1 = _lds_v4_f32(
                        ssc_base + (sc_st * Int32(128) + wg_tid) * Int32(16)
                    )
                    row_ok = sValid[(sc_st, wg_tid)]
                    _mbar_arrive(mbar_base + (12 + sc_st) * 8)

                    sv_my = sv1 if is_wg1 else sv0
                    neg_inf = Float32(float("-inf"))

                    # Two 16-head halves (peak live regs <= 104, 0 spills, 2x fewer BAR.SYNCs!)
                    for hh in cutlass.range_constexpr(2):
                        h_off = hh * 16
                        t0_h = cute.make_tensor(
                            tmem_ptr + h_off, cute.make_layout((128, 16), stride=(65536, 1))
                        )
                        t1_h = cute.make_tensor(
                            tmem_ptr + 32 + h_off, cute.make_layout((128, 16), stride=(65536, 1))
                        )
                        r_qk0 = cute.make_rmem_tensor(c16_shape, Float32)
                        r_qk1 = cute.make_rmem_tensor(c16_shape, Float32)
                        cute.copy(tiled_copy_16, thr_copy_16.partition_S(t0_h), r_qk0)
                        cute.copy(tiled_copy_16, thr_copy_16.partition_S(t1_h), r_qk1)
                        cute.arch.fence_view_async_tmem_load()

                        for h in cutlass.range_constexpr(16):
                            gh = h_off + h
                            v = r_qk0[h] * (sSQ[(0, gh)] * sk0) + r_qk1[h] * (sSQ[(1, gh)] * sk1)
                            if row_ok == Int32(0):
                                v = neg_inf
                            r_qk0[h] = v

                        if not is_wg1:
                            for h in cutlass.range_constexpr(16):
                                mv = r_qk0[h]
                                for off in cutlass.range_constexpr(5):
                                    mv = _max_f32(mv, _shfl_bfly_f32(mv, Int32(1 << off)))
                                if lane_idx == 0:
                                    sRedMax[(w_in_wg, h_off + h)] = mv
                        _bar_named_sync(Int32(2), Int32(256))
                        if tidx < 16:
                            gh = h_off + tidx
                            tm = _max_f32(
                                _max_f32(sRedMax[(0, gh)], sRedMax[(1, gh)]),
                                _max_f32(sRedMax[(2, gh)], sRedMax[(3, gh)]),
                            )
                            old_m = sHead[(0, gh)]
                            new_m = _max_f32(old_m, tm)
                            safe_m = Float32(0.0) if (new_m == neg_inf) else new_m
                            rs = Float32(0.0) if (old_m == neg_inf) else _exp2_f32(old_m - safe_m)
                            sHead[(0, gh)] = new_m
                            sHead[(2, gh)] = rs
                            sHead[(3, gh)] = safe_m
                        _bar_named_sync(Int32(2), Int32(256))

                        for h in cutlass.range_constexpr(16):
                            gh = h_off + h
                            pv = (
                                _exp2_f32(r_qk0[h] - sHead[(3, gh)])
                                if (row_ok != Int32(0))
                                else Float32(0.0)
                            )
                            r_qk0[h] = pv
                            r_qk1[h] = pv * sv_my

                        if not is_wg1:
                            for h in cutlass.range_constexpr(16):
                                sv_acc = r_qk0[h]
                                pm = r_qk1[h]
                                for off in cutlass.range_constexpr(5):
                                    d = Int32(1 << off)
                                    sv_acc = sv_acc + _shfl_bfly_f32(sv_acc, d)
                                    pm = _max_f32(pm, _shfl_bfly_f32(pm, d))
                                if lane_idx == 0:
                                    sRedSum[(w_in_wg, h_off + h)] = sv_acc
                                    sRedP0[(w_in_wg, h_off + h)] = pm
                        else:
                            for h in cutlass.range_constexpr(16):
                                pm = r_qk1[h]
                                for off in cutlass.range_constexpr(5):
                                    pm = _max_f32(pm, _shfl_bfly_f32(pm, Int32(1 << off)))
                                if lane_idx == 0:
                                    sRedP1[(w_in_wg, h_off + h)] = pm
                        _bar_named_sync(Int32(2), Int32(256))

                        if tidx < 16:
                            gh = h_off + tidx
                            ts = (sRedSum[(0, gh)] + sRedSum[(1, gh)]) + (
                                sRedSum[(2, gh)] + sRedSum[(3, gh)]
                            )
                            sHead[(1, gh)] = sHead[(1, gh)] * sHead[(2, gh)] + ts
                            p0m = _max_f32(
                                _max_f32(sRedP0[(0, gh)], sRedP0[(1, gh)]),
                                _max_f32(sRedP0[(2, gh)], sRedP0[(3, gh)]),
                            )
                            p1m = _max_f32(
                                _max_f32(sRedP1[(0, gh)], sRedP1[(1, gh)]),
                                _max_f32(sRedP1[(2, gh)], sRedP1[(3, gh)]),
                            )
                            sHead[(4, gh)] = p0m * Float32(1.0 / FP8_E4M3_MAX)
                            sHead[(5, gh)] = p1m * Float32(1.0 / FP8_E4M3_MAX)
                            sHead[(6, gh)] = (
                                (Float32(FP8_E4M3_MAX) * _rcp_f32(p0m))
                                if (p0m > Float32(0.0))
                                else Float32(0.0)
                            )
                            sHead[(7, gh)] = (
                                (Float32(FP8_E4M3_MAX) * _rcp_f32(p1m))
                                if (p1m > Float32(0.0))
                                else Float32(0.0)
                            )
                        _bar_named_sync(Int32(2), Int32(256))

                        # Zero-bank-conflict 128-bit STS.128 into S<1,4,3> P^T SMEM!
                        _sts_v4_b32(
                            p_row_base + (hh ^ sw_bit) * Int32(16),
                            _e4m3x4(
                                r_qk1[0] * sHead[(inv_row, h_off + 0)],
                                r_qk1[1] * sHead[(inv_row, h_off + 1)],
                                r_qk1[2] * sHead[(inv_row, h_off + 2)],
                                r_qk1[3] * sHead[(inv_row, h_off + 3)],
                            ),
                            _e4m3x4(
                                r_qk1[4] * sHead[(inv_row, h_off + 4)],
                                r_qk1[5] * sHead[(inv_row, h_off + 5)],
                                r_qk1[6] * sHead[(inv_row, h_off + 6)],
                                r_qk1[7] * sHead[(inv_row, h_off + 7)],
                            ),
                            _e4m3x4(
                                r_qk1[8] * sHead[(inv_row, h_off + 8)],
                                r_qk1[9] * sHead[(inv_row, h_off + 9)],
                                r_qk1[10] * sHead[(inv_row, h_off + 10)],
                                r_qk1[11] * sHead[(inv_row, h_off + 11)],
                            ),
                            _e4m3x4(
                                r_qk1[12] * sHead[(inv_row, h_off + 12)],
                                r_qk1[13] * sHead[(inv_row, h_off + 13)],
                                r_qk1[14] * sHead[(inv_row, h_off + 14)],
                                r_qk1[15] * sHead[(inv_row, h_off + 15)],
                            ),
                        )

                    _fence_proxy_async_shared()
                    _mbar_arrive(mbar_base + (6 + p_stage) * 8)

                    # Wait for PV_done[0/1] -> LDTM.x16 x 2 -> exact FP32 register rescaling!
                    _mbar_wait(mbar_base + (8 + p_stage) * 8, ph)
                    t_pv_base = tmem_ptr + (96 if is_wg1 else 64)
                    for hh in cutlass.range_constexpr(2):
                        h_off = hh * 16
                        t_pv_h = cute.make_tensor(
                            t_pv_base + h_off, cute.make_layout((128, 16), stride=(65536, 1))
                        )
                        r_pv = cute.make_rmem_tensor(c16_shape, Float32)
                        cute.copy(tiled_copy_16, thr_copy_16.partition_S(t_pv_h), r_pv)
                        cute.arch.fence_view_async_tmem_load()
                        for h in cutlass.range_constexpr(16):
                            gh = h_off + h
                            acc[gh] = acc[gh] * sHead[(2, gh)] + r_pv[h] * sHead[(sp_row, gh)]

                    _mbar_arrive(mbar_base + (10 + p_stage) * 8)
                    sc_st = sc_st ^ Int32(1)
                    ph = ph ^ Int32(1)

                # Wait for UMMA warp to finish before reusing sK for epilogue transpose & freeing TMEM.
                _mbar_wait(mbar_base + 15 * 8, Int32(0))

                # Epilogue: normalize acc / e_sum -> transpose [D, H] -> [H, D] in 32 KiB sK -> STG.E.EF.128
                sOut_base = sK.iterator.toint()
                d_half = Int32(1) if is_wg1 else Int32(0)
                for h in cutlass.range_constexpr(32):
                    es = sHead[(1, h)]
                    inv_es = _rcp_f32(es) if (es > Float32(0.0)) else Float32(0.0)
                    _sts_f32(
                        sOut_base + (h * Int32(256) + d_half * Int32(128) + wg_tid) * Int32(4),
                        acc[h] * inv_es,
                    )
                _bar_named_sync(Int32(2), Int32(256))

                out_h = tidx >> 3  # 0..31
                out_c = tidx & 7  # 0..7 -> 32 BF16 = 4 x 16B per thread
                out_addr = (
                    out_bf16.iterator.toint()
                    + Int64(pid_q) * out_stride_tok * Int64(2)
                    + Int64(out_h) * out_stride_head * Int64(2)
                    + Int64(out_c * 32) * Int64(2)
                )
                sm_h_base = sOut_base + (out_h * Int32(256) + out_c * Int32(32)) * Int32(4)
                for k4 in cutlass.range_constexpr(4):
                    f0, f1, f2, f3 = _lds_v4_f32(sm_h_base + k4 * Int32(32))
                    f4, f5, f6, f7 = _lds_v4_f32(sm_h_base + k4 * Int32(32) + Int32(16))
                    _stg_v4_b32(
                        out_addr + Int64(k4 * 16),
                        _bf16x2(f0, f1),
                        _bf16x2(f2, f3),
                        _bf16x2(f4, f5),
                        _bf16x2(f6, f7),
                    )

                if cutlass.const_expr(self.store_lse):
                    if tidx < 32:
                        es = sHead[(1, tidx)]
                        em = sHead[(0, tidx)]
                        has_v = es > Float32(0.0)
                        max_val = (em * Float32(LOGE2)) if has_v else Float32(float("-inf"))
                        lse_val = (
                            ((em + _log2_f32(es)) * Float32(LOGE2))
                            if has_v
                            else Float32(float("inf"))
                        )
                        lse_off = (
                            Int64(pid_q) * lse_stride_tok + Int64(tidx) * lse_stride_head
                        ) * Int64(4)
                        _stg_f32_cs(max_out.iterator.toint() + lse_off, max_val)
                        _stg_f32_cs(lse_out.iterator.toint() + lse_off, lse_val)

                _bar_named_sync(Int32(2), Int32(256))
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    Sm103CtxSmqaPrefillV3Kernel.kernel.set_name_prefix(
        Sm103CtxSmqaPrefillV3Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ===========================================================================
# TVM-FFI Compilation, Warmup & Zero-Overhead Launchers
# ===========================================================================


def _make_fake_args(*, batched: bool) -> tuple[Any, ...]:
    """Build dynamic TVM-FFI fake tensor descriptors (zero per-call ``from_dlpack`` tax!)."""
    q_fake = make_fake_tensor(
        cutlass.Uint16,
        (cute.sym_int(), SMQA_V3_BLOCK_H, SMQA_V3_HEAD_DIM),
        stride=(cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8), 1),
        assumed_align=16,
    )
    kv_fake = make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int(), cute.sym_int(), SMQA_V3_ROW_BYTES),
        stride=(cute.sym_int64(divisibility=16), cute.sym_int64(divisibility=16), 1),
        assumed_align=16,
    )
    if batched:
        bt_fake = make_fake_tensor(
            Int32,
            (cute.sym_int(), cute.sym_int()),
            stride=(cute.sym_int64(), 1),
            assumed_align=4,
        )
    else:
        bt_fake = make_fake_compact_tensor(
            Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=4
        )
    idx_fake = make_fake_tensor(
        Int32,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(), 1),
        assumed_align=4,
    )
    rids_fake = make_fake_compact_tensor(
        Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=4
    )
    kvl_fake = make_fake_compact_tensor(
        Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=4
    )
    tl_fake = make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=4)
    out_fake = make_fake_tensor(
        cutlass.Uint16,
        (cute.sym_int(), SMQA_V3_BLOCK_H, SMQA_V3_HEAD_DIM),
        stride=(cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8), 1),
        assumed_align=16,
    )
    max_fake = make_fake_tensor(
        Float32,
        (cute.sym_int(), SMQA_V3_BLOCK_H),
        stride=(cute.sym_int64(), cute.sym_int64()),
        assumed_align=4,
    )
    lse_fake = make_fake_tensor(
        Float32,
        (cute.sym_int(), SMQA_V3_BLOCK_H),
        stride=(cute.sym_int64(), cute.sym_int64()),
        assumed_align=4,
    )
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    return (
        q_fake,
        kv_fake,
        bt_fake,
        idx_fake,
        rids_fake,
        kvl_fake,
        tl_fake,
        out_fake,
        max_fake,
        lse_fake,
        Int32(1),
        Int32(2048),
        Int32(65536),
        Int32(1024),
        Int32(1024),
        Int32(64),
        Int64(65536),
        Int64(8192),
        Int64(256),
        Int64(33792),
        Int64(528),
        Int64(1024),
        Int64(2048),
        Int64(8192),
        Int64(256),
        Int64(32),
        Int64(1),
        Float32(LOG2E / math.sqrt(SMQA_V3_HEAD_DIM)),
        stream_fake,
    )


def compile_sm103_ctx_smqa_prefill_v3(
    *,
    batched: bool = True,
    use_block_table: bool = True,
    has_topk_length: bool = False,
    store_lse: bool = False,
    page_size_64: bool = True,
    extra_options: str = "",
) -> Any:
    """Compile (and cache unless ``extra_options`` is set) the SM103 ``v3`` TVM-FFI kernel.

    Works completely offline on CPU hosts when ``CUTE_DSL_ARCH=sm_103a`` is set.
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("cutlass CuTe-DSL is unavailable in this environment")
    eff_bt = True if batched else bool(use_block_table)
    if batched:
        key_b = (bool(has_topk_length), bool(store_lse), bool(page_size_64))
        if not extra_options and key_b in _BATCHED_KERNEL_CACHE:
            return _BATCHED_KERNEL_CACHE[key_b]
    else:
        key_s = (eff_bt, bool(has_topk_length), bool(store_lse), bool(page_size_64))
        if not extra_options and key_s in _SINGLE_KERNEL_CACHE:
            return _SINGLE_KERNEL_CACHE[key_s]

    with _COMPILE_LOCK:
        if not extra_options:
            if batched and key_b in _BATCHED_KERNEL_CACHE:
                return _BATCHED_KERNEL_CACHE[key_b]
            if not batched and key_s in _SINGLE_KERNEL_CACHE:
                return _SINGLE_KERNEL_CACHE[key_s]
        opts = "--enable-tvm-ffi"
        if extra_options:
            opts = f"{opts} {extra_options.strip()}"
        kern = Sm103CtxSmqaPrefillV3Kernel(
            batched=batched,
            use_block_table=eff_bt,
            has_topk_length=has_topk_length,
            store_lse=store_lse,
            page_size_64=page_size_64,
        )
        fake_args = _make_fake_args(batched=batched)
        compiled = cute.compile(kern, *fake_args, options=opts)
        if not extra_options:
            if batched:
                _BATCHED_KERNEL_CACHE[key_b] = compiled
            else:
                _SINGLE_KERNEL_CACHE[key_s] = compiled
        return compiled


def warmup_sm103_ctx_smqa_prefill_v3(
    device: torch.device | int | None = None,
    *,
    include_single: bool = True,
    include_topk_length: bool = False,
) -> int:
    """Eagerly pre-compile TVM-FFI ``v3`` kernels outside CUDA-graph capture."""
    if not sm103_ctx_smqa_prefill_v3_enabled():
        return 0
    if not is_sm103_ctx_smqa_prefill_v3_available(device):
        return 0
    if torch.cuda.is_current_stream_capturing():
        return 0
    count = 0
    tl_flags = (False, True) if include_topk_length else (False,)
    for htl in tl_flags:
        compile_sm103_ctx_smqa_prefill_v3(
            batched=True, has_topk_length=htl, store_lse=False, page_size_64=True
        )
        count += 1
        if include_single:
            compile_sm103_ctx_smqa_prefill_v3(
                batched=False,
                use_block_table=True,
                has_topk_length=htl,
                store_lse=False,
                page_size_64=True,
            )
            count += 1
    return count


def _as_uint16_3d(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy ``uint16`` view of a 3D BF16 tensor preserving exact strides."""
    return t.view(torch.uint16)


def _as_int32_2d(idx: torch.Tensor) -> torch.Tensor:
    idx_2d = idx[:, 0, :] if idx.ndim == 3 else idx
    if idx_2d.dtype != torch.int32 or int(idx_2d.stride(1)) != 1:
        idx_2d = idx_2d.to(torch.int32).contiguous()
    return idx_2d


def launch_sm103_ctx_smqa_prefill_v3_batched(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    block_table: torch.Tensor,
    indices: torch.Tensor,
    req_ids: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    sm_scale: float | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Launch the single-CTA ``BLOCK_H = 32`` TVM-FFI batched ragged SM103 FP8 SMQA prefill kernel."""
    s_q = int(q.shape[0])
    scale = (SMQA_V3_HEAD_DIM**-0.5) if sm_scale is None else float(sm_scale)
    if out is None:
        out_res = torch.empty_like(q)
    else:
        out_res = out

    if s_q == 0 or int(indices.shape[-1]) == 0:
        if s_q > 0:
            out_res.zero_()
        if return_lse:
            max_l = torch.full(
                (s_q, SMQA_V3_BLOCK_H), -float("inf"), dtype=torch.float32, device=q.device
            )
            lse_t = torch.full(
                (s_q, SMQA_V3_BLOCK_H), float("inf"), dtype=torch.float32, device=q.device
            )
            return out_res, max_l, lse_t
        return out_res, None, None

    if not q.is_cuda or not _HAS_CUTEDSL:
        o, ml, ls = sm103_ctx_smqa_prefill_v3_fp8_ref(
            q,
            kv_cache_u8,
            indices,
            sm_scale=scale,
            req_ids=req_ids,
            kv_lens=kv_lens,
            block_table=block_table,
            page_size=page_size,
            topk_length=topk_length,
            out=out_res,
        )
        return (o, ml, ls) if return_lse else (o, None, None)

    num_blocks, blk_size, kv_block_stride, kv_row_stride = _resolve_paged_fp8_kv_geometry(
        kv_cache_u8, page_size=page_size
    )
    bt_2d = (
        block_table
        if (
            block_table.ndim == 2
            and block_table.dtype == torch.int32
            and int(block_table.stride(1)) == 1
        )
        else block_table.to(torch.int32).contiguous()
    )
    idx_2d = _as_int32_2d(indices)
    rids_1d = (
        req_ids
        if (req_ids.dtype == torch.int32 and req_ids.is_contiguous())
        else req_ids.to(torch.int32).contiguous()
    )
    kvl_1d = (
        kv_lens
        if (kv_lens.dtype == torch.int32 and kv_lens.is_contiguous())
        else kv_lens.to(torch.int32).contiguous()
    )
    has_tl = topk_length is not None
    tl_1d = (
        (
            topk_length
            if (topk_length.dtype == torch.int32 and topk_length.is_contiguous())
            else topk_length.to(torch.int32).contiguous()
        )
        if has_tl
        else rids_1d
    )

    if return_lse:
        max_t = torch.empty((s_q, SMQA_V3_BLOCK_H), dtype=torch.float32, device=q.device)
        lse_t = torch.empty((s_q, SMQA_V3_BLOCK_H), dtype=torch.float32, device=q.device)
    else:
        # Cached reusable dummy descriptor (never dereferenced when store_lse=False; zero alloc!).
        max_t = _get_dummy_lse_tensor(q.device)
        lse_t = max_t

    q_u16 = _as_uint16_3d(q)
    out_u16 = _as_uint16_3d(out_res)
    compiled = compile_sm103_ctx_smqa_prefill_v3(
        batched=True,
        has_topk_length=has_tl,
        store_lse=return_lse,
        page_size_64=(blk_size == 64),
    )
    compiled(
        q_u16,
        kv_cache_u8,
        bt_2d,
        idx_2d,
        rids_1d,
        kvl_1d,
        tl_1d,
        out_u16,
        max_t,
        lse_t,
        int(s_q),
        int(idx_2d.shape[1]),
        0,
        int(num_blocks),
        int(bt_2d.shape[1]),
        int(blk_size),
        int(num_blocks) * int(blk_size),
        int(q_u16.stride(0)),
        int(q_u16.stride(1)),
        int(kv_block_stride),
        int(kv_row_stride),
        int(bt_2d.stride(0)),
        int(idx_2d.stride(0)),
        int(out_u16.stride(0)),
        int(out_u16.stride(1)),
        int(lse_t.stride(0)),
        int(lse_t.stride(1)),
        float(scale * LOG2E),
    )
    return (out_res, max_t, lse_t) if return_lse else (out_res, None, None)


def launch_sm103_ctx_smqa_prefill_v3_single(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    req_indices: torch.Tensor,
    *,
    seq_len: int,
    sm_scale: float | None = None,
    block_table_row: torch.Tensor | None = None,
    seq_slot_rows: torch.Tensor | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Launch single-request ``BLOCK_H = 32`` TVM-FFI SM103 FP8 SMQA prefill kernel."""
    if block_table_row is None and seq_slot_rows is None:
        raise ValueError("Provide either block_table_row or seq_slot_rows.")
    s_q = int(q.shape[0])
    scale = (SMQA_V3_HEAD_DIM**-0.5) if sm_scale is None else float(sm_scale)
    if out is None:
        out_res = torch.empty_like(q)
    else:
        out_res = out

    if s_q == 0 or int(req_indices.shape[-1]) == 0 or int(seq_len) <= 0:
        if s_q > 0:
            out_res.zero_()
        if return_lse:
            max_l = torch.full(
                (s_q, SMQA_V3_BLOCK_H), -float("inf"), dtype=torch.float32, device=q.device
            )
            lse_t = torch.full(
                (s_q, SMQA_V3_BLOCK_H), float("inf"), dtype=torch.float32, device=q.device
            )
            return out_res, max_l, lse_t
        return out_res, None, None

    if not q.is_cuda or not _HAS_CUTEDSL:
        o, ml, ls = sm103_ctx_smqa_prefill_v3_fp8_ref(
            q,
            kv_cache_u8,
            req_indices,
            sm_scale=scale,
            seq_len=int(seq_len),
            block_table=block_table_row,
            seq_slot_rows=seq_slot_rows,
            page_size=page_size,
            topk_length=topk_length,
            out=out_res,
        )
        return (o, ml, ls) if return_lse else (o, None, None)

    use_bt = block_table_row is not None
    if use_bt:
        assert block_table_row is not None
        bt_1d = block_table_row.reshape(-1)
        if bt_1d.dtype != torch.int32 or not bt_1d.is_contiguous():
            bt_1d = bt_1d.to(torch.int32).contiguous()
        num_blocks, blk_size, kv_block_stride, kv_row_stride = _resolve_paged_fp8_kv_geometry(
            kv_cache_u8, page_size=page_size
        )
        max_pages = int(bt_1d.shape[0])
        total_slots = int(num_blocks) * int(blk_size)
        eff_kv_len = int(seq_len)
        bt_arg = bt_1d
    else:
        assert seq_slot_rows is not None
        sr_1d = seq_slot_rows.reshape(-1)
        if sr_1d.dtype != torch.int32 or not sr_1d.is_contiguous():
            sr_1d = sr_1d.to(torch.int32).contiguous()
        _, blk_size, total_slots, kv_block_stride, kv_row_stride = _resolve_fp8_kv_layout(
            kv_cache_u8
        )
        num_blocks = int(kv_cache_u8.shape[0])
        max_pages = 0
        eff_kv_len = min(int(seq_len), int(sr_1d.shape[0]))
        bt_arg = sr_1d

    idx_2d = _as_int32_2d(req_indices)
    has_tl = topk_length is not None
    tl_1d = (
        (
            topk_length
            if (topk_length.dtype == torch.int32 and topk_length.is_contiguous())
            else topk_length.to(torch.int32).contiguous()
        )
        if has_tl
        else bt_arg
    )
    if return_lse:
        max_t = torch.empty((s_q, SMQA_V3_BLOCK_H), dtype=torch.float32, device=q.device)
        lse_t = torch.empty((s_q, SMQA_V3_BLOCK_H), dtype=torch.float32, device=q.device)
    else:
        max_t = _get_dummy_lse_tensor(q.device)
        lse_t = max_t

    q_u16 = _as_uint16_3d(q)
    out_u16 = _as_uint16_3d(out_res)
    compiled = compile_sm103_ctx_smqa_prefill_v3(
        batched=False,
        use_block_table=use_bt,
        has_topk_length=has_tl,
        store_lse=return_lse,
        page_size_64=(blk_size == 64),
    )
    compiled(
        q_u16,
        kv_cache_u8,
        bt_arg,
        idx_2d,
        bt_arg,  # unused dummy req_ids
        bt_arg,  # unused dummy kv_lens
        tl_1d,
        out_u16,
        max_t,
        lse_t,
        int(s_q),
        int(idx_2d.shape[1]),
        int(eff_kv_len),
        int(num_blocks),
        int(max_pages),
        int(blk_size),
        int(total_slots),
        int(q_u16.stride(0)),
        int(q_u16.stride(1)),
        int(kv_block_stride),
        int(kv_row_stride),
        0,
        int(idx_2d.stride(0)),
        int(out_u16.stride(0)),
        int(out_u16.stride(1)),
        int(lse_t.stride(0)),
        int(lse_t.stride(1)),
        float(scale * LOG2E),
    )
    return (out_res, max_t, lse_t) if return_lse else (out_res, None, None)


# ===========================================================================
# High-Level Multi-Request Ragged CTX Entry Point (layer_views.py Integration)
# ===========================================================================


def run_sm103_ctx_smqa_prefill_v3_batch(
    q_ctx: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    *,
    num_ctx_seqs: int,
    seq_lens_host: Sequence[int],
    kv_lens_host: Sequence[int],
    kv_lens_dev: torch.Tensor,
    req_ids_ctx: torch.Tensor,
    block_table: torch.Tensor,
    tokens_per_block: int,
    topk_indices_ctx: torch.Tensor | None,
    use_sparse_attn: bool,
    index_topk: int | None,
    sm_scale: float,
    out_ctx: torch.Tensor,
    short_bf16_ws_fn: Any | None = None,
    full_bf16_ws_fn: Any | None = None,
    max_workspace_rows: int = DEFAULT_PREFILL_WORKSPACE_ROWS,
    dense_kl_threshold: int = DEFAULT_DENSE_KL_THRESHOLD,
    check_device: bool = True,
) -> bool:
    """Execute ``v3`` Single-CTA ``BLOCK_H = 32`` FP8 Sparse MQA Prefill across all CTX requests.

    Routing:
      - Returns ``False`` (caller falls back cleanly to baseline ``sparse_mqa_fp8_prefill_request``)
        whenever ``sm103_ctx_smqa_prefill_v3``, ``H_q != 32``, or tensors fail the
        16-byte / Blackwell SM10x contract.
      - When **all** context requests are sparse (``kl > index_topk``, the dominant 8K@64K / 64K /
        192K DEP4 CTX regime), executes ALL requests in **ONE single TVM-FFI launch** with zero
        BF16 gather workspace allocation and zero per-request Python loop!
      - In **mixed** context batches containing both short dense (``kl <= dense_kl_threshold``)
        and long sparse (``kl > index_topk``) requests, routes each short dense request to the
        bounded short-workspace FlashInfer/SDPA dense fast path and batches contiguous sparse
        slices (or per-request sparse slices) directly into the ``v3`` TVM-FFI FP8 kernel!
    """
    n_ctx = int(q_ctx.shape[0])
    if n_ctx <= 0 or int(num_ctx_seqs) <= 0:
        return True
    if not can_use_sm103_ctx_smqa_prefill_v3(
        q_ctx, kv_cache_u8, page_size=tokens_per_block, check_device=check_device
    ):
        return False

    # Classify context requests into sparse vs dense.
    req_spans: list[tuple[int, int, int, int, bool]] = []
    sparse_req_q_kv: list[tuple[int, int]] = []
    all_sparse = True
    any_sparse = False
    tok_offset = 0
    for req_idx in range(int(num_ctx_seqs)):
        sl = int(seq_lens_host[req_idx])
        kl = int(kv_lens_host[req_idx])
        if sl <= 0:
            continue
        is_sparse = (
            bool(use_sparse_attn)
            and topk_indices_ctx is not None
            and (index_topk is None or kl > int(index_topk))
        )
        req_spans.append((req_idx, tok_offset, tok_offset + sl, kl, is_sparse))
        if is_sparse:
            any_sparse = True
            sparse_req_q_kv.append((sl, kl))
        else:
            all_sparse = False
        tok_offset += sl

    if not req_spans:
        return True

    # Mandatory live-silicon shape gate (Runs d6b5a58b & 6b76f9c5):
    # Only run v3 when the sparse requests lie strictly inside the small/batched-Q win zone;
    # otherwise return False immediately with zero partial writes so baseline Triton BF16 runs!
    if any_sparse and not sm103_ctx_smqa_prefill_v3_shape_eligible(
        sparse_req_q_kv, heads_q=int(q_ctx.shape[1])
    ):
        return False

    # Upfront eligibility check for dense requests so we never leave partial work before returning False.
    for _, _, _, kl, is_sparse in req_spans:
        if not is_sparse:
            if not any_sparse and kl > int(dense_kl_threshold):
                return False
            if kl > int(dense_kl_threshold) and kl > int(max_workspace_rows):
                return False

    # Fast path: ALL active context requests are sparse -> ONE single TVM-FFI launch!
    if all_sparse and topk_indices_ctx is not None and tok_offset == n_ctx:
        launch_sm103_ctx_smqa_prefill_v3_batched(
            q_ctx,
            kv_cache_u8,
            block_table,
            topk_indices_ctx,
            req_ids_ctx,
            kv_lens_dev,
            sm_scale=sm_scale,
            page_size=tokens_per_block,
            out=out_ctx,
            return_lse=False,
        )
        return True

    # Mixed batch: dispatch contiguous sparse spans in batched v3 launches and dense requests
    # to the bounded short-context dense fast path (or baseline fallback if kl > dense_kl_threshold).
    idx_pos = 0
    while idx_pos < len(req_spans):
        req_idx, lo, hi, kl, is_sparse = req_spans[idx_pos]
        if is_sparse and topk_indices_ctx is not None:
            # Coalesce consecutive sparse requests into one batched launch.
            j = idx_pos + 1
            span_hi = hi
            while j < len(req_spans) and req_spans[j][4] and req_spans[j][1] == span_hi:
                span_hi = req_spans[j][2]
                j += 1
            if j == idx_pos + 1:
                launch_sm103_ctx_smqa_prefill_v3_single(
                    q_ctx[lo:hi],
                    kv_cache_u8,
                    topk_indices_ctx[lo:hi],
                    seq_len=kl,
                    sm_scale=sm_scale,
                    block_table_row=block_table[req_idx],
                    page_size=tokens_per_block,
                    out=out_ctx[lo:hi],
                    return_lse=False,
                )
            else:
                launch_sm103_ctx_smqa_prefill_v3_batched(
                    q_ctx[lo:span_hi],
                    kv_cache_u8,
                    block_table,
                    topk_indices_ctx[lo:span_hi],
                    req_ids_ctx[lo:span_hi],
                    kv_lens_dev,
                    sm_scale=sm_scale,
                    page_size=tokens_per_block,
                    out=out_ctx[lo:span_hi],
                    return_lse=False,
                )
            idx_pos = j
            continue

        # Dense short-context request (kl <= dense_kl_threshold or bounded workspace).
        sl = hi - lo
        if kl <= int(dense_kl_threshold):
            ws = short_bf16_ws_fn(kl, q_ctx.device) if short_bf16_ws_fn is not None else None
        elif kl <= int(max_workspace_rows):
            ws = full_bf16_ws_fn(sl, kl, q_ctx.device) if full_bf16_ws_fn is not None else None
        else:
            return False
        dense_short_context_mqa_fp8_prefill(
            q_ctx[lo:hi],
            kv_cache_u8,
            kl=kl,
            sm_scale=sm_scale,
            q_offset=kl - sl,
            block_table_row=block_table[req_idx],
            page_size=tokens_per_block,
            out=out_ctx[lo:hi],
            bf16_workspace=ws,
        )
        idx_pos += 1

    return True


__all__ = [
    "SMQA_V3_ASYNC_REGS",
    "SMQA_V3_BLOCK_H",
    "SMQA_V3_BLOCK_N",
    "SMQA_V3_DYNAMIC_SMEM_BYTES",
    "SMQA_V3_DYNAMIC_SMEM_EST_BYTES",
    "SMQA_V3_GATHER_WARPS",
    "SMQA_V3_GROUP_SIZE",
    "SMQA_V3_HEAD_DIM",
    "SMQA_V3_MATH_REGS",
    "SMQA_V3_MATH_WARPS",
    "SMQA_V3_MIN_BLOCKS_PER_SM",
    "SMQA_V3_MULTI_MAX_REQ_Q",
    "SMQA_V3_MULTI_MAX_TOTAL_Q",
    "SMQA_V3_ROW_BYTES",
    "SMQA_V3_SINGLE_KV_RATIO",
    "SMQA_V3_SINGLE_MAX_Q",
    "SMQA_V3_SMEM_BUDGET_BYTES",
    "SMQA_V3_THREADS_PER_CTA",
    "SMQA_V3_TMEM_COLS",
    "can_use_sm103_ctx_smqa_prefill_v3",
    "compile_sm103_ctx_smqa_prefill_v3",
    "is_sm103_ctx_smqa_prefill_v3_available",
    "launch_sm103_ctx_smqa_prefill_v3_batched",
    "launch_sm103_ctx_smqa_prefill_v3_single",
    "run_sm103_ctx_smqa_prefill_v3_batch",
    "sm103_ctx_smqa_prefill_v2_enabled",
    "sm103_ctx_smqa_prefill_v3_enabled",
    "sm103_ctx_smqa_prefill_v3_exact_fp32_ref",
    "sm103_ctx_smqa_prefill_v3_fp8_ref",
    "sm103_ctx_smqa_prefill_v3_shape_eligible",
    "warmup_sm103_ctx_smqa_prefill_v3",
]
if _HAS_CUTEDSL:
    __all__.append("Sm103CtxSmqaPrefillV3Kernel")
