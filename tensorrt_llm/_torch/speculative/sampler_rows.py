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
"""Row kernels for the full-vocabulary glue of the rejection sampler: the stock values with less memory traffic.

Each wrapper returns False or None outside its kernel's contract, and the caller then runs its stock torch line.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = [
    "chain_sampling_from_slot_rows",
    "copy_skipped_rows_",
    "fill_padding_rows_",
    "gather_slot_rows",
    "sample_into_slot_rows",
    "scatter_slot_rows_",
]

# 16 KiB of FP32 per program.
_BLOCK = 4096
_FILL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@triton.jit
def _fill_rows_kernel(
    rows, row_stride, pad, value, col0, n_cols, HAS_COL0: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    if tl.load(pad + row) != 0:
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        vals = tl.full([BLOCK], value, tl.float32)
        if HAS_COL0:
            vals = tl.where(cols == 0, col0, vals)
        tl.store(
            rows + row.to(tl.int64) * row_stride + cols,
            vals.to(rows.dtype.element_ty),
            mask=cols < n_cols,
        )


@triton.jit
def _scatter_rows_kernel(
    dst,
    dst_s0,
    dst_s1,
    src,
    src_s0,
    src_s1,
    slots,
    n_slots,
    K: tl.constexpr,
    n_cols: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    g = r // K
    k = r - g * K
    slot = tl.load(slots + g).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # Slot ids lie in [0, n_slots) by construction; one outside writes nothing.
    live = (cols < n_cols) & (slot >= 0) & (slot < n_slots)
    x = tl.load(src + g.to(tl.int64) * src_s0 + k * src_s1 + cols, mask=live)
    tl.store(dst + slot * dst_s0 + k * dst_s1 + cols, x, mask=live)


@triton.jit
def _gather_rows_kernel(
    src,
    src_s0,
    src_s1,
    slots,
    n_slots,
    out,
    tokens,
    lens,
    K: tl.constexpr,
    n_cols: tl.constexpr,
    FIXED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    g = r // K
    k = r - g * K
    slot = tl.load(slots + g).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = cols < n_cols
    # Slot ids lie in [0, n_slots) by construction; one outside reads nothing.
    readable = live & (slot >= 0) & (slot < n_slots)
    row = src + slot * src_s0 + k * src_s1
    offs = r.to(tl.int64) * n_cols + cols
    if FIXED:
        fixed = k >= tl.load(lens + g)
        token = tl.load(tokens + r)
        value = tl.load(row + cols, mask=readable & ~fixed, other=0.0)
        tl.store(out + offs, tl.where(fixed, (cols == token).to(tl.float32), value), mask=live)
    else:
        tl.store(out + offs, tl.load(row + cols, mask=readable, other=0.0), mask=live)


def _exact_scalar(value: float, dtype: torch.dtype) -> float:
    """``value`` rounded to ``dtype`` as the stock fill rounds it, so the kernel's cast from FP32 is exact."""
    return float(torch.tensor(value, dtype=dtype).item())


def fill_padding_rows_(
    rows: torch.Tensor, is_padding: torch.Tensor, value: float, col0_value: Optional[float] = None
) -> bool:
    """Set each row of 2-D ``rows`` that ``is_padding`` marks to ``value`` (column 0 to ``col0_value`` when given),
    in place, leaving the other rows untouched; False (nothing written) outside the contract."""
    if not (
        isinstance(rows, torch.Tensor)
        and isinstance(is_padding, torch.Tensor)
        and rows.is_cuda
        and rows.dim() == 2
        and rows.dtype in _FILL_DTYPES
        and rows.is_contiguous()
        and rows.data_ptr() % 16 == 0
        and is_padding.dtype == torch.bool
        and is_padding.dim() == 1
        and is_padding.numel() == rows.shape[0]
        and is_padding.is_contiguous()
        and is_padding.device == rows.device
    ):
        return False
    n_rows, n_cols = rows.shape
    if n_rows == 0 or n_cols == 0:
        return True
    col0 = 0.0 if col0_value is None else _exact_scalar(col0_value, rows.dtype)
    _fill_rows_kernel[(n_rows, triton.cdiv(n_cols, _BLOCK))](
        rows,
        rows.stride(0),
        is_padding.view(torch.uint8),
        _exact_scalar(value, rows.dtype),
        col0,
        n_cols,
        HAS_COL0=col0_value is not None,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return True


def _slot_ids_ok(slot_ids: torch.Tensor, rows: int, device: torch.device) -> bool:
    return (
        isinstance(slot_ids, torch.Tensor)
        and slot_ids.dim() == 1
        and slot_ids.numel() == rows
        and slot_ids.is_contiguous()
        and slot_ids.dtype in (torch.int32, torch.int64)
        and slot_ids.device == device
    )


def scatter_slot_rows_(dst: torch.Tensor, slot_ids: torch.Tensor, src: torch.Tensor) -> bool:
    """``dst[slot_ids, :K, :V] = src`` for ``src`` of ``[G, K, V]``: one program per (request, position) row and
    column block; False (nothing written) outside the contract."""
    if not (
        isinstance(dst, torch.Tensor)
        and isinstance(src, torch.Tensor)
        and dst.is_cuda
        and dst.dim() == 3
        and src.dim() == 3
        and dst.dtype == torch.float32
        and src.dtype == torch.float32
        and dst.is_contiguous()
        and src.is_contiguous()
        and src.shape[1] <= dst.shape[1]
        and src.shape[2] <= dst.shape[2]
        and src.device == dst.device
        and _slot_ids_ok(slot_ids, src.shape[0], dst.device)
    ):
        return False
    g, k, v = src.shape
    if g * k * v == 0:
        return True
    _scatter_rows_kernel[(g * k, triton.cdiv(v, _BLOCK))](
        dst,
        dst.stride(0),
        dst.stride(1),
        src,
        src.stride(0),
        src.stride(1),
        slot_ids,
        dst.shape[0],
        K=k,
        n_cols=v,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return True


def gather_slot_rows(
    src: torch.Tensor,
    slot_ids: torch.Tensor,
    num_draft: int,
    vocab: int,
    tokens: Optional[torch.Tensor] = None,
    prob_lens: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """``src[slot_ids, :num_draft, :vocab]`` as a contiguous FP32 tensor, with ``tokens`` and ``prob_lens`` also
    ``fixed_rows_onehot`` of the gathered rows, in one kernel; None outside the contract."""
    fixed = tokens is not None or prob_lens is not None
    g = slot_ids.shape[0] if isinstance(slot_ids, torch.Tensor) else -1
    if not (
        isinstance(src, torch.Tensor)
        and src.is_cuda
        and src.dim() == 3
        and src.dtype == torch.float32
        and src.is_contiguous()
        and 0 < num_draft <= src.shape[1]
        and 0 < vocab <= src.shape[2]
        and _slot_ids_ok(slot_ids, g, src.device)
        and g > 0
    ):
        return None
    if fixed and not (
        isinstance(tokens, torch.Tensor)
        and isinstance(prob_lens, torch.Tensor)
        and tokens.shape == (g, num_draft)
        and tokens.dtype == torch.int32
        and tokens.is_contiguous()
        and prob_lens.dtype == torch.int32
        and prob_lens.dim() == 1
        and prob_lens.stride(0) == 1
        and prob_lens.numel() >= g
        and tokens.device == prob_lens.device == src.device
    ):
        return None
    out = torch.empty((g, num_draft, vocab), dtype=torch.float32, device=src.device)
    _gather_rows_kernel[(g * num_draft, triton.cdiv(vocab, _BLOCK))](
        src,
        src.stride(0),
        src.stride(1),
        slot_ids,
        src.shape[0],
        out,
        tokens if fixed else slot_ids,
        prob_lens if fixed else slot_ids,
        K=num_draft,
        n_cols=vocab,
        FIXED=fixed,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return out


@triton.jit
def _copy_skipped_rows_kernel(
    dst, dst_s0, dst_s1, src, slots, skip, K: tl.constexpr, n_cols, BLOCK: tl.constexpr
):
    r = tl.program_id(0)
    g = r // K
    slot = tl.load(slots + g).to(tl.int64)
    if slot == skip:
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        live = cols < n_cols
        x = tl.load(src + r.to(tl.int64) * n_cols + cols, mask=live)
        tl.store(dst + slot * dst_s0 + (r - g * K) * dst_s1 + cols, x, mask=live)


def _slot_rows_ok(buf, slot_ids, requests: int, rows: int, vocab: int) -> bool:
    """Whether ``buf[slot_ids[g], :rows, :vocab]`` are 16-byte aligned FP32 rows the native ops take in place."""
    return (
        isinstance(buf, torch.Tensor)
        and buf.is_cuda
        and buf.dim() == 3
        and buf.dtype == torch.float32
        and buf.stride(2) == 1
        and buf.stride(1) % 4 == 0
        and buf.stride(0) % 4 == 0
        and buf.data_ptr() % 16 == 0
        and 0 < rows <= buf.shape[1]
        and 0 < vocab <= buf.shape[2]
        and _slot_ids_ok(slot_ids, requests, buf.device)
        and slot_ids.dtype == torch.int64
    )


def sample_into_slot_rows(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    seed: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    greedy_threshold: float,
    slot_probs: torch.Tensor,
    slot_ids: torch.Tensor,
    rows_per_request: int,
    skip_slot: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``fused_sample_from_logits_with_probs`` writing each request's rows into its slot row (``skip_slot`` rows
    stay in the returned dense probs); the tokens and those probs, or None outside the contract."""
    if not (
        not torch.compiler.is_compiling()
        and isinstance(logits, torch.Tensor)
        and logits.is_cuda
        and logits.dim() == 2
        and logits.is_contiguous()
        and logits.shape[1] % 4 == 0
        and rows_per_request > 0
        and logits.shape[0] > 0
        and logits.shape[0] % rows_per_request == 0
        and _slot_rows_ok(
            slot_probs,
            slot_ids,
            logits.shape[0] // rows_per_request,
            rows_per_request,
            logits.shape[1],
        )
        and logits.device == slot_probs.device
        and 0 <= skip_slot < slot_probs.shape[0]
    ):
        return None
    return torch.ops.trtllm.fused_sample_from_logits_into_slots(
        logits,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        seed,
        offset,
        greedy_threshold,
        slot_probs,
        slot_ids,
        rows_per_request,
        skip_slot,
    )


def copy_skipped_rows_(
    slot_probs: torch.Tensor,
    slot_ids: torch.Tensor,
    dense: torch.Tensor,
    rows_per_request: int,
    skip_slot: int,
) -> None:
    """``slot_probs[skip_slot, :rows_per_request] = dense`` rows of the requests ``sample_into_slot_rows`` skipped, as
    the stock scatter writes them; the other rows are untouched."""
    rows, vocab = dense.shape
    _copy_skipped_rows_kernel[(rows, triton.cdiv(vocab, _BLOCK))](
        slot_probs,
        slot_probs.stride(0),
        slot_probs.stride(1),
        dense,
        slot_ids,
        skip_slot,
        K=rows_per_request,
        n_cols=vocab,
        BLOCK=_BLOCK,
        num_warps=8,
    )


def chain_sampling_from_slot_rows(
    slot_probs: torch.Tensor,
    slot_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    prob_lens: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``chain_speculative_sampling`` reading the proposals in place from their slot rows, positions at or past
    ``prob_lens[g]`` as point masses at their draft tokens; None outside the contract."""
    if not (
        not torch.compiler.is_compiling()
        and isinstance(draft_tokens, torch.Tensor)
        and draft_tokens.is_cuda
        and draft_tokens.dim() == 2
        and draft_tokens.dtype == torch.int32
        and draft_tokens.is_contiguous()
        and draft_tokens.shape[0] > 0
        and isinstance(target_probs, torch.Tensor)
        and target_probs.is_cuda
        and target_probs.dim() == 3
        and target_probs.dtype == torch.float32
        and target_probs.is_contiguous()
        and target_probs.shape[:2] == (draft_tokens.shape[0], draft_tokens.shape[1] + 1)
        and all(
            isinstance(t, torch.Tensor)
            and t.is_cuda
            and t.dtype == torch.int64
            and t.is_contiguous()
            and t.numel() == draft_tokens.shape[0]
            for t in (seed, offset)
        )
        and _slot_rows_ok(
            slot_probs,
            slot_ids,
            draft_tokens.shape[0],
            draft_tokens.shape[1],
            target_probs.shape[2],
        )
        and draft_tokens.device == target_probs.device == slot_probs.device
        and (
            prob_lens is None
            or (
                prob_lens.dtype == torch.int32
                and prob_lens.dim() == 1
                and prob_lens.is_contiguous()
                and prob_lens.numel() >= draft_tokens.shape[0]
                and prob_lens.device == slot_probs.device
            )
        )
    ):
        return None
    return torch.ops.trtllm.chain_speculative_sampling_slots(
        slot_probs, slot_ids, draft_tokens, target_probs, seed, offset, prob_lens
    )
