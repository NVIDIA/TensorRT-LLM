# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The torch glue of ``moe.grouped_experts`` around its two grouped GEMMs, in three launches.

Slot ``i`` is entry ``i`` of the row-major ``[tokens, topk]`` routing. ``local[i]`` is its expert
minus ``ep_rank * num_local`` inside ``[0, num_local)``, else the remote sentinel ``num_local``.
The kernels run in this order around the two GEMMs:

1. ``_bf16_experts_permute_kernel`` computes the padded GEMM rows, their routing weights and
   ``ends`` as ``moe.grouped_experts`` does. Program ``i`` copies slot ``i`` to its rank in
   ``local.sort(stable=True)``, so the GEMM operands and their row order are the family's.
2. ``_bf16_experts_act_kernel`` computes the weighted clamped relu2 as ``moe.grouped_experts``
   does. It reads the activation from ``relu2.relu2_table`` (``clamped_relu2`` of every BF16
   code), then runs ATen's SM90 instructions ``cvt.f32.bf16``, ``mul.f32`` and ``cvt.rn.bf16.f32``.
3. ``_bf16_experts_unpermute_kernel`` computes the mask, ``index_copy_`` and ``.float()`` before
   the slot sum as ``moe.grouped_experts`` does. The sum stays torch's ``sum(1)`` over a tensor
   of the family's shape, strides and dtype.

Every launch passes ``enable_fp_fusion=False``, although no kernel holds a sum that a product
could fuse into.
"""

import triton
import triton.language as tl


@triton.jit
def _slot_offset(slot, row_stride, col_stride, TOPK: tl.constexpr):
    """Element offset of ``slot`` (row-major over [tokens, TOPK]) in a strided [tokens, TOPK]."""
    token = slot // TOPK
    return token * row_stride + (slot - token * TOPK) * col_stride


@triton.jit
def _local_expert(ids, base, num_local):
    """``torch.where((local >= 0) & (local < num_local), local, num_local)``, ``local = ids - base``."""
    local = ids - base
    return tl.where((local >= 0) & (local < num_local), local, num_local)


@triton.jit
def _bf16_experts_permute_kernel(
    x_ptr,
    x_row_stride,
    x_col_stride,
    ids_ptr,
    ids_row_stride,
    ids_col_stride,
    scores_ptr,
    scores_row_stride,
    scores_col_stride,
    rows_ptr,
    ends_ptr,
    scale_ptr,
    dest_ptr,
    slots,
    base,
    num_local,
    TOPK: tl.constexpr,
    LATENT: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
):
    """Sort the slots by local expert, stably, into the padded [slots + 1, LATENT] GEMM rows."""
    pid = tl.program_id(0)
    lanes = tl.arange(0, CHUNK)
    if pid * EXPERT_BLOCK < num_local:
        experts = pid * EXPERT_BLOCK + tl.arange(0, EXPERT_BLOCK)
        below = tl.zeros((EXPERT_BLOCK, CHUNK), dtype=tl.int32)
        for start in range(0, slots, CHUNK):
            j = start + lanes
            jm = j < slots
            ids = tl.load(
                ids_ptr + _slot_offset(j, ids_row_stride, ids_col_stride, TOPK), mask=jm, other=0
            )
            lj = _local_expert(ids, base, num_local)
            below += ((lj[None, :] <= experts[:, None]) & jm[None, :]).to(tl.int32)
        tl.store(ends_ptr + experts, tl.sum(below, axis=1), mask=experts < num_local)
    if pid < slots:
        li = _local_expert(
            tl.load(ids_ptr + _slot_offset(pid, ids_row_stride, ids_col_stride, TOPK)),
            base,
            num_local,
        )
        before = tl.zeros((CHUNK,), dtype=tl.int32)
        for start in range(0, slots, CHUNK):
            j = start + lanes
            jm = j < slots
            ids = tl.load(
                ids_ptr + _slot_offset(j, ids_row_stride, ids_col_stride, TOPK), mask=jm, other=0
            )
            lj = _local_expert(ids, base, num_local)
            before += (jm & ((lj < li) | ((lj == li) & (j < pid)))).to(tl.int32)
        rank = tl.sum(before, axis=0)
        src = x_ptr + (pid // TOPK).to(tl.int64) * x_row_stride
        dst = rows_ptr + rank.to(tl.int64) * LATENT
        for c0 in tl.static_range(0, LATENT, ROW_BLOCK):
            c = c0 + tl.arange(0, ROW_BLOCK)
            cm = c < LATENT
            tl.store(dst + c, tl.load(src + c * x_col_stride, mask=cm), mask=cm)
        weight = tl.load(scores_ptr + _slot_offset(pid, scores_row_stride, scores_col_stride, TOPK))
        tl.store(scale_ptr + rank, weight)
        tl.store(dest_ptr + pid, tl.where(li < num_local, rank, -1))
    if pid == slots:
        dst = rows_ptr + pid.to(tl.int64) * LATENT
        zero = tl.zeros((ROW_BLOCK,), dtype=rows_ptr.dtype.element_ty)
        for c0 in tl.static_range(0, LATENT, ROW_BLOCK):
            c = c0 + tl.arange(0, ROW_BLOCK)
            tl.store(dst + c, zero, mask=c < LATENT)
        tl.store(scale_ptr + pid, 0.0)


@triton.jit
def _bf16_experts_act_kernel(
    hidden_ptr, table_ptr, scale_ptr, numel, INTER: tl.constexpr, BLOCK: tl.constexpr
):
    """``hidden = (relu2[bits(hidden)].float() * scale[row]).to(bfloat16)``, in place."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < numel
    code = tl.load(hidden_ptr + i, mask=m, other=0.0).to(tl.uint16, bitcast=True).to(tl.int32)
    act = tl.load(table_ptr + code, mask=m, other=0.0)
    weighted = act.to(tl.float32) * tl.load(scale_ptr + i // INTER, mask=m, other=0.0)
    tl.store(hidden_ptr + i, weighted.to(tl.bfloat16), mask=m)


@triton.jit
def _bf16_experts_unpermute_kernel(
    result_ptr,
    result_row_stride,
    dest_ptr,
    out_ptr,
    numel,
    LATENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``out[i] = result[dest[i]].float()`` for a local slot ``i``, +0 for a remote one (-1)."""
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < numel
    slot = o // LATENT
    row = tl.load(dest_ptr + slot, mask=m, other=-1)
    live = m & (row >= 0)
    value = tl.load(
        result_ptr + row.to(tl.int64) * result_row_stride + (o - slot * LATENT),
        mask=live,
        other=0.0,
    )
    tl.store(out_ptr + o, tl.where(live, value.to(tl.float32), 0.0), mask=m)
