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
"""Copy the per-request rows used by one-model rejection sampling."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["capacity"])
def _copy_slots(
    src,
    dst,
    slots,
    capacity,
    COLS: tl.constexpr,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    if (slot < 0) | (slot >= capacity):
        tl.device_assert((slot >= 0) & (slot < capacity), "Invalid proposal slot")
        return
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if GATHER:
        source, dest = slot * SRC_STRIDE, row.to(tl.int64) * DST_STRIDE
    else:
        # Only the scratch slot can repeat. Give it a single writer even
        # when several padding requests replay the same graph.
        if slot == capacity - 1:
            previous = tl.arange(0, 1024)
            ids = tl.load(slots + previous, mask=previous < row, other=-1)
            if tl.max((ids == slot).to(tl.int32), 0) != 0:
                return
        source, dest = row.to(tl.int64) * SRC_STRIDE, slot * DST_STRIDE
    x = tl.load(src + source + col, mask=col < COLS, other=0.0)
    tl.store(dst + dest + col, x, mask=col < COLS)


@triton.jit(do_not_specialize=["dummy"])
def _copy_logits(
    src,
    dst,
    slots,
    dummy,
    REPEAT: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    padded = tl.load(slots + row // REPEAT) == dummy
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i = row.to(tl.int64) * COLS + col
    x = tl.load(src + i, mask=col < COLS, other=0.0)
    y = tl.where(padded, tl.full((BLOCK,), 0.0, src.dtype.element_ty), x)
    tl.store(dst + i, y, mask=col < COLS)


def _can_copy(rows: torch.Tensor, slots: torch.Tensor) -> bool:
    return (
        rows.is_cuda
        and rows.device == slots.device
        and rows.is_contiguous()
        and rows.numel() > 0
        and slots.ndim == 1
        and slots.is_contiguous()
        and slots.dtype in (torch.int32, torch.int64)
        and 0 < slots.numel() <= 65535
    )


def gather_proposals(
    store: torch.Tensor, slots: torch.Tensor, draft_len: int, vocab: int
) -> torch.Tensor:
    """Gather complete draft rows in batch order from the per-slot buffer."""
    if (
        store.shape[1:] != (draft_len, vocab)
        or store.dtype != torch.float32
        or not _can_copy(store, slots)
    ):
        return store[slots, :draft_len, :vocab]
    n = slots.numel()
    width = draft_len * vocab
    out = store.new_empty((n, draft_len, vocab))
    _copy_slots[(triton.cdiv(width, 1024), n)](
        store,
        out,
        slots,
        store.shape[0],
        width,
        width,
        width,
        True,
        1024,
    )
    return out


def scatter_proposals(
    store: torch.Tensor, slots: torch.Tensor, step: int, probs: torch.Tensor
) -> None:
    """Persist a draft step by stable request slot for the next verification."""
    vocab = probs.shape[-1]
    if (
        store.ndim != 3
        or store.shape[2] != vocab
        or slots.numel() > 1024
        or probs.shape != (slots.numel(), vocab)
        or store.dtype != torch.float32
        or probs.dtype != torch.float32
        or not _can_copy(store, slots)
        or not _can_copy(probs, slots)
    ):
        store[slots, step, :vocab] = probs
        return
    _copy_slots[(triton.cdiv(vocab, 1024), slots.numel())](
        probs,
        store[:, step],
        slots,
        store.shape[0],
        vocab,
        vocab,
        store.stride(0),
        False,
        1024,
    )


def mask_logits(
    logits: torch.Tensor, slots: torch.Tensor, dummy: int, repeat: int
) -> torch.Tensor | None:
    """Return a separate zero-padded copy for a uniform verification or draft batch."""
    if (
        logits.ndim != 2
        or logits.shape[0] != slots.numel() * repeat
        or logits.shape[0] > 65535
        or logits.dtype not in (torch.float32, torch.bfloat16)
        or not _can_copy(logits, slots)
    ):
        return None
    n, vocab = logits.shape
    out = torch.empty_like(logits)
    _copy_logits[(triton.cdiv(vocab, 1024), n)](
        logits,
        out,
        slots,
        dummy,
        repeat,
        vocab,
        1024,
    )
    return out
