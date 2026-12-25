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
"""Ergo draft positions, embeddings and paged attention indices."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _check(valid):
    # The assertion must also hold during graph replay without a host read.
    if not valid:
        tl.inline_asm_elementwise(
            "trap; mov.b32 $0, 0;",
            "=r,r",
            [valid.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _prepare_kernel(
    table,
    accepted,
    counts,
    slots,
    lengths,
    trained,
    positions,
    noise,
    mask_id,
    max_ctx,
    capacity,
    vocab,
    stride_token,
    TRAINED: tl.constexpr,
    HIDDEN: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if token == 0:
        n = tl.load(counts).to(tl.int64)
        slot = tl.load(slots).to(tl.int64)
        _check((slot >= 0) & (slot < capacity) & (n >= 0) & (n <= 9))
        idx = tl.maximum(n - 1, 0)
        bonus = tl.load(accepted + idx * stride_token).to(tl.int64)
        if tl.program_id(1) == 0:
            old = tl.load(lengths + slot)
            query = tl.minimum(old + n, max_ctx)
            j = tl.arange(0, 8)
            tl.store(positions, bonus)
            tl.store(positions + 1 + j, query + j)
            tl.store(positions + 9 + j, old + j)
            tl.store(positions + 17, old + 8)
        valid = (bonus >= 0) & (bonus < vocab)
        row = tl.load(table + bonus * HIDDEN + col, mask=valid, other=0.0).to(tl.bfloat16)
    else:
        if TRAINED:
            row = tl.load(trained + col)
        else:
            # The target's embedding maps an out-of-vocabulary mask to zeros.
            valid = (mask_id >= 0) & (mask_id < vocab)
            row = tl.load(table + mask_id.to(tl.int64) * HIDDEN + col, mask=valid, other=0.0).to(
                tl.bfloat16
            )
    tl.store(noise + token * HIDDEN + col, row)


def gen_prepare_a(
    embedding: torch.nn.Module,
    accepted: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    lengths: torch.Tensor,
    max_ctx: int,
    mask_id: int,
    trained: torch.Tensor | None,
    block: int,
    tokens_per_request: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build the anchor, eight query positions, nine target positions and BF16 noise block."""
    table = embedding.weight
    dev = table.device
    if (
        block != 8
        or tokens_per_request != 9
        or not table.is_cuda
        or table.ndim != 2
        or table.shape[1] != 8192
        or not table.is_contiguous()
        or table.dtype != torch.float32
        or getattr(embedding, "_dtype", None) != torch.bfloat16
        or accepted.shape != (1, 9)
        or accepted.dtype != torch.int32
        or counts.shape != (1,)
        or counts.dtype != torch.int32
        or slots.shape != (1,)
        or slots.dtype != torch.int64
        or lengths.ndim != 1
        or not lengths.is_contiguous()
        or lengths.dtype != torch.int64
        or any(t.device != dev for t in (accepted, counts, slots, lengths))
    ):
        return None
    if trained is not None and (
        trained.device != dev
        or trained.dtype != torch.bfloat16
        or trained.shape != (8192,)
        or not trained.is_contiguous()
    ):
        return None
    positions = torch.empty(18, dtype=torch.int64, device=dev)
    noise = torch.empty((1, 8, 8192), dtype=torch.bfloat16, device=dev)
    _prepare_kernel[(8, 8)](
        table,
        accepted,
        counts,
        slots,
        lengths,
        trained,
        positions,
        noise,
        mask_id,
        max_ctx,
        lengths.numel(),
        table.shape[0],
        accepted.stride(1),
        TRAINED=trained is not None,
        HIDDEN=8192,
        TILE=1024,
    )
    return positions[:1], positions[1:9].view(1, 8), positions[9:].view(1, 9), noise


@triton.jit
def _prepare_batch_kernel(
    table,
    accepted,
    counts,
    slots,
    lengths,
    trained,
    bonus_out,
    query_out,
    context_out,
    noise,
    mask_id,
    max_ctx,
    capacity,
    vocab,
    stride_request,
    stride_token,
    TRAINED: tl.constexpr,
    HIDDEN: tl.constexpr,
    TILE: tl.constexpr,
):
    """_prepare_kernel for every request of the batch: program (request * 8 + slot, column tile)."""
    token = tl.program_id(0)
    request = token // 8
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if token % 8 == 0:
        n = tl.load(counts + request).to(tl.int64)
        slot = tl.load(slots + request).to(tl.int64)
        _check((slot >= 0) & (slot < capacity) & (n >= 0) & (n <= 9))
        idx = tl.maximum(n - 1, 0)
        bonus = tl.load(accepted + request * stride_request + idx * stride_token).to(tl.int64)
        if tl.program_id(1) == 0:
            old = tl.load(lengths + slot)
            query = tl.minimum(old + n, max_ctx)
            j = tl.arange(0, 8)
            tl.store(bonus_out + request, bonus)
            tl.store(query_out + request * 8 + j, query + j)
            tl.store(context_out + request * 9 + j, old + j)
            tl.store(context_out + request * 9 + 8, old + 8)
        valid = (bonus >= 0) & (bonus < vocab)
        row = tl.load(table + bonus * HIDDEN + col, mask=valid, other=0.0).to(tl.bfloat16)
    else:
        if TRAINED:
            row = tl.load(trained + col)
        else:
            valid = (mask_id >= 0) & (mask_id < vocab)
            row = tl.load(table + mask_id.to(tl.int64) * HIDDEN + col, mask=valid, other=0.0).to(
                tl.bfloat16
            )
    tl.store(noise + token * HIDDEN + col, row)


def gen_prepare_batched(
    embedding: torch.nn.Module,
    accepted: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    lengths: torch.Tensor,
    max_ctx: int,
    mask_id: int,
    trained: torch.Tensor | None,
    block: int,
    tokens_per_request: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """gen_prepare_a for 1-16 requests: anchors, query positions [B, 8], target positions [B, 9]
    and the noise block [B, 8, H], from an FP32 table whose rows the embedding returns as BF16."""
    table = embedding.weight
    dev = table.device
    batch = accepted.shape[0] if accepted.ndim == 2 else 0
    if (
        block != 8
        or tokens_per_request != 9
        or not 1 <= batch <= 16
        or not table.is_cuda
        or table.ndim != 2
        or table.shape[1] != 8192
        or not table.is_contiguous()
        or table.dtype != torch.float32
        or accepted.shape != (batch, 9)
        or accepted.dtype != torch.int32
        or counts.shape != (batch,)
        or counts.dtype != torch.int32
        or not counts.is_contiguous()
        or slots.shape != (batch,)
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or lengths.ndim != 1
        or not lengths.is_contiguous()
        or lengths.dtype != torch.int64
        or any(t.device != dev for t in (accepted, counts, slots, lengths))
    ):
        return None
    if trained is not None and (
        trained.device != dev
        or trained.dtype != torch.bfloat16
        or trained.shape != (8192,)
        or not trained.is_contiguous()
    ):
        return None
    positions = torch.empty(18 * batch, dtype=torch.int64, device=dev)
    bonus, query, context = positions.split((batch, 8 * batch, 9 * batch))
    noise = torch.empty((batch, 8, 8192), dtype=torch.bfloat16, device=dev)
    _prepare_batch_kernel[(8 * batch, 8)](
        table,
        accepted,
        counts,
        slots,
        lengths,
        trained,
        bonus,
        query,
        context,
        noise,
        mask_id,
        max_ctx,
        lengths.numel(),
        table.shape[0],
        accepted.stride(0),
        accepted.stride(1),
        TRAINED=trained is not None,
        HIDDEN=8192,
        TILE=1024,
    )
    return bonus, query.view(batch, 8), context.view(batch, 9), noise


@triton.jit
def _advance_kernel(
    slots,
    rows,
    accepted,
    lengths,
    counts,
    bases,
    seq_lens,
    out,
    max_ctx,
    dummy,
    capacity,
    num_rows,
    batch,
    GUARD: tl.constexpr,
):
    request = tl.program_id(0)
    slot = tl.load(slots + request)
    row = tl.load(rows + request)
    _check((slot >= 0) & (slot < capacity) & (row >= 0) & (row < num_rows))
    n = tl.load(accepted + request).to(tl.int64)
    # Live slots are unique and bounded on assignment.
    # All padded requests can share the dummy slot. Only one program clears it.
    old = tl.load(lengths + slot, mask=slot != dummy, other=0)
    length = tl.where(slot == dummy, 0, tl.minimum(old + n, max_ctx))
    allocated = tl.maximum(tl.load(counts + row) * 32 - 8, 0)
    if GUARD:
        _check(length <= allocated)
    tl.store(lengths + slot, length, mask=slot != dummy)
    if request == 0:
        tl.store(lengths + dummy, 0)
    # A partial first page remains the append destination until the base is reached.
    bounded = tl.minimum(length, allocated)
    base = tl.load(bases + slot)
    tl.store(out + request, tl.maximum(bounded - base * 32, 0))
    tl.store(out + batch + request, tl.minimum(base, bounded // 32))
    tl.store(seq_lens + row, 9)


@triton.jit
def _rebase_kernel(rows, out, tables, read, width, batch, TILE: tl.constexpr):
    request = tl.program_id(1)
    row = tl.load(rows + request).to(tl.int64)
    shift = tl.load(out + batch + request)
    j = tl.program_id(0) * TILE + tl.arange(0, TILE)
    src = tl.minimum(j + shift, width - 1)
    page = tl.load(tables + row * width + src, mask=j < width, other=0)
    tl.store(read + row * width + j, page, mask=j < width)


def gen_prepare_b(
    slots: torch.Tensor,
    rows: torch.Tensor,
    accepted: torch.Tensor,
    lengths: torch.Tensor,
    max_ctx: int,
    dummy: int,
    counts: torch.Tensor,
    bases: torch.Tensor,
    tables: torch.Tensor,
    read: torch.Tensor,
    page_size: int,
    block_size: int,
    *,
    unified: bool,
    seq_lens: torch.Tensor | None,
    step_width: int,
) -> torch.Tensor | None:
    """Advance slots and write rebased views. Leave the absolute write table intact."""
    batch = slots.numel()
    if (
        (page_size, block_size, step_width) != (32, 8, 9)
        or not lengths.is_cuda
        or not batch
        or slots.shape != (batch,)
        or rows.shape != (batch,)
        or accepted.shape != (batch,)
        or accepted.dtype not in (torch.int32, torch.int64)
        or tables.ndim != 2
        or tables.shape != read.shape
        or not tables.shape[0]
        or not tables.shape[1]
        or tables.dtype != torch.int32
        or read.dtype != torch.int32
        or not 0 <= dummy < lengths.numel()
        or bases.shape != lengths.shape
        or seq_lens is None
        or seq_lens.ndim != 1
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or any(t.ndim != 1 or t.dtype != torch.int64 for t in (slots, rows, lengths, counts, bases))
        or any(
            t.device != lengths.device or not t.is_contiguous()
            for t in (slots, rows, accepted, lengths, counts, bases, tables, read, seq_lens)
        )
    ):
        return None
    out = lengths.new_empty(2 * batch)
    _advance_kernel[(batch,)](
        slots,
        rows,
        accepted,
        lengths,
        counts,
        bases,
        seq_lens,
        out,
        max_ctx,
        dummy,
        lengths.numel(),
        min(tables.shape[0], counts.numel(), seq_lens.numel()),
        batch,
        GUARD=unified,
        num_warps=1,
    )
    width = tables.shape[1]
    _rebase_kernel[(triton.cdiv(width, 2048), batch)](
        rows, out, tables, read, width, batch, TILE=2048
    )
    return out[:batch]


@triton.jit
def _prelude_kernel(lengths, indices, positions, out, width):
    n = tl.load(lengths).to(tl.int32)
    j = tl.arange(0, 8)
    tl.store(out, n)
    tl.store(out + 1, tl.load(indices).to(tl.int32))
    tl.store(out + 2, n + 8)
    tl.store(out + 3, 0)
    tl.store(out + 4, width)
    tl.store(out + 5, (n + 7) % 32 + 1)
    tl.store(out + 6 + j, n + j)
    tl.store(out + 14 + j, tl.load(positions + j).to(tl.int32))


def dflash_paged_prelude(
    num_ctx: torch.Tensor,
    batch_idx: torch.Tensor,
    query_positions: torch.Tensor,
    block_size: int,
    pages_per_slot: int,
    page_size: int,
) -> tuple[torch.Tensor, ...] | None:
    """Produce the seven int32 tensors consumed by the paged GQA block."""
    if (
        (block_size, page_size) != (8, 32)
        or not num_ctx.is_cuda
        or num_ctx.shape != (1,)
        or batch_idx.shape != (1,)
        or query_positions.shape != (1, 8)
        or not query_positions.is_contiguous()
        or any(
            t.device != num_ctx.device or t.dtype not in (torch.int32, torch.int64)
            for t in (num_ctx, batch_idx, query_positions)
        )
    ):
        return None
    out = num_ctx.new_empty(22, dtype=torch.int32)
    _prelude_kernel[(1,)](num_ctx, batch_idx, query_positions, out, pages_per_slot, num_warps=1)
    return out.split((1, 1, 1, 2, 1, 8, 8))


@triton.jit
def _prelude_batch_kernel(lengths, indices, positions, out, width, batch):
    """_prelude_kernel for request ``program_id(0)`` of the batch, in dflash_paged_indices' layout."""
    request = tl.program_id(0)
    n = tl.load(lengths + request).to(tl.int32)
    j = tl.arange(0, 8)
    tl.store(out + request, n)
    tl.store(out + batch + request, tl.load(indices + request).to(tl.int32))
    tl.store(out + 2 * batch + request, n + 8)
    tl.store(out + 3 * batch + request, request * width)
    if request == batch - 1:
        tl.store(out + 4 * batch, batch * width)
    tl.store(out + 4 * batch + 1 + request, (n + 7) % 32 + 1)
    tl.store(out + 5 * batch + 1 + request * 8 + j, n + j)
    tl.store(
        out + 13 * batch + 1 + request * 8 + j, tl.load(positions + request * 8 + j).to(tl.int32)
    )


def dflash_paged_prelude_batched(
    num_ctx: torch.Tensor,
    batch_idx: torch.Tensor,
    query_positions: torch.Tensor,
    block_size: int,
    pages_per_slot: int,
    page_size: int,
) -> tuple[torch.Tensor, ...] | None:
    """dflash_paged_prelude for 1-16 requests: the seven int32 tensors of dflash_paged_indices."""
    batch = query_positions.shape[0] if query_positions.ndim == 2 else 0
    if (
        (block_size, page_size) != (8, 32)
        or not 1 <= batch <= 16
        or not num_ctx.is_cuda
        or num_ctx.shape != (batch,)
        or batch_idx.shape != (batch,)
        or query_positions.shape != (batch, 8)
        or not query_positions.is_contiguous()
        or not num_ctx.is_contiguous()
        or not batch_idx.is_contiguous()
        or any(
            t.device != num_ctx.device or t.dtype not in (torch.int32, torch.int64)
            for t in (num_ctx, batch_idx, query_positions)
        )
    ):
        return None
    out = num_ctx.new_empty(21 * batch + 1, dtype=torch.int32)
    _prelude_batch_kernel[(batch,)](
        num_ctx, batch_idx, query_positions, out, pages_per_slot, batch, num_warps=1
    )
    return out.split((batch, batch, batch, batch + 1, batch, 8 * batch, 8 * batch))


@triton.jit
def _refresh_kernel(src, table, counts, width, stride, divisor, TILE: tl.constexpr):
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    offsets = tl.load(src + cols * stride, mask=cols < width, other=0).to(tl.int64)
    tl.store(table + cols, tl.maximum(offsets, 0) // divisor, mask=cols < width)
    if tl.program_id(0) == 0:
        tl.store(counts, width)


def refresh(
    offsets: torch.Tensor,
    pool: int,
    rows: int,
    divisor: int,
    tables: torch.Tensor,
    counts: torch.Tensor,
) -> bool:
    """Decode a V2 row with no negative placeholders and a known full extent."""
    if (
        rows != 1
        or not offsets.is_cuda
        or offsets.ndim != 4
        or not 0 <= pool < offsets.shape[0]
        or not offsets.shape[1]
        or not offsets.shape[2]
        or offsets.dtype not in (torch.int32, torch.int64)
        or divisor <= 0
        or tables.ndim != 2
        or not tables.shape[0]
        or tables.stride(1) != 1
        or not tables.shape[1]
        or tables.shape[1] != offsets.shape[-1]
        or tables.dtype != torch.int32
        or counts.dtype != torch.int64
        or counts.numel() == 0
        or tables.device != offsets.device
        or counts.device != offsets.device
    ):
        return False
    width = tables.shape[1]
    _refresh_kernel[(triton.cdiv(width, 2048),)](
        offsets[pool, 0, 0], tables, counts, width, offsets.stride(-1), divisor, TILE=2048
    )
    return True
