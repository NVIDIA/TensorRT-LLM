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
"""Prepare one bidirectional query block against a batch of visible paged KV prefixes.

A query head h belongs to KV head h // group. Fold the group into the query row
axis so the native batch/head grid owns one basis and one packed K/V per KV head.
Only prepare follows the page table. Attention consumes the usual packed tiles.
"""

import torch
import triton
import triton.language as tl

from .api import TENSOR_ALIGNMENT, Operands, _check, _family, _read_in_place, _terms
from .constants import HEAD_DIM, PAGE_SIZES, Lens
from .inputs import Compensation, sample_rows
from .runtime import Layout, carve, workspace_bytes


@triton.jit(do_not_specialize=["count", "capacity"])
def _sample_gram(
    x,
    table,
    lengths,
    rows,
    gram,
    mean,
    count,
    capacity,
    pages,
    stride_b,
    stride_s,
    stride_h,
    heads: tl.constexpr,
    group: tl.constexpr,
    page_size: tl.constexpr,
    dim: tl.constexpr,
    tile: tl.constexpr,
    block_rows: tl.constexpr,
):
    """Mean outer product per KV group. Read sampled keys directly from their physical pages."""
    bh = tl.program_id(0).to(tl.int64)
    b, h = bh // heads, bh % heads
    block = tl.program_id(1)
    i = block // (dim // tile) * tile + tl.arange(0, tile)
    j = block % (dim // tile) * tile + tl.arange(0, tile)
    acc = tl.full((tile, tile), 0, tl.float32)
    total = tl.full((tile,), 0, tl.float32)
    if page_size:
        n = tl.minimum(tl.maximum(tl.load(lengths + b), 0), capacity)
    for start in range(0, count, block_rows):
        slot = start + tl.arange(0, block_rows)
        live = slot < count
        row = tl.load(rows + slot // group, live, 0).to(tl.int64)
        if page_size:
            # Same prefix mapping as the contiguous eigensolver. No host length read.
            token = row * n // capacity
            live = live & (n > 0)
            page = tl.load(table + b * (capacity // page_size) + token // page_size, live, 0)
            live = live & (page >= 0) & (page < pages)
            offset = page.to(tl.int64) * stride_b + (token % page_size) * stride_s
        else:
            # Include every query head in the group for each sampled query token.
            offset = b * stride_b + (row * group + slot % group) * stride_s
        addr = x + (offset + h * stride_h)[:, None]
        left = tl.load(addr + i[None, :], live[:, None], 0)
        right = tl.load(addr + j[None, :], live[:, None], 0)
        acc = tl.dot(tl.trans(left), right, acc)
        if mean is not None:
            total += tl.sum(left.to(tl.float32), 0)
    tl.store(gram + bh * dim * dim + i[:, None] * dim + j[None, :], acc / count)
    if mean is not None:
        if block % (dim // tile) == 0:
            tl.store(mean + bh * dim + i, total / count)


def _statistics(q, k, table, lengths, scratch, seq_len, group, rank, qk, q_rate, k_rate, min_rows):
    """Combine all Q heads of a group with equal weight, independently of the K sample budget."""
    b, _, h, d = q.shape
    capacity = table.shape[1] * k.shape[2]
    tile = 32
    grid = (b * h, (d // tile) ** 2)
    grams = scratch["grams"]
    for index, (x, size, rate, ratio) in enumerate(
        ((q, seq_len, q_rate, group), (k, capacity, k_rate, 1))
    ):
        rows = sample_rows(size, q.device, rank, rate=rate, min_rows=min_rows, qk=qk)
        _sample_gram[grid](
            x,
            table,
            lengths,
            rows,
            grams[index],
            scratch.get("k_mean") if index else None,
            rows.numel() * ratio,
            size,
            k.shape[0],
            x.stride(0),
            x.stride(2 if index else 1),
            x.stride(1 if index else 2),
            h,
            ratio,
            k.shape[2] if index else 0,
            d,
            tile,
            32,
        )


def _layout(batch, seq_len, heads, num_kv_heads, max_pages, page_size, minimum, rank, smoothing):
    if min(batch, seq_len, heads, num_kv_heads, max_pages) <= 0 or heads % num_kv_heads:
        raise ValueError("Expected positive dimensions and query heads divisible by KV heads")
    if batch * num_kv_heads > 65535:
        raise ValueError("batch * num_kv_heads exceeds the grid.y limit of 65535")
    if page_size not in PAGE_SIZES:
        raise ValueError(f"Expected page size in {PAGE_SIZES}, got {page_size}")
    if not isinstance(smoothing, bool):
        raise ValueError("qk_smoothing must be a bool")
    folded = seq_len * (heads // num_kv_heads)
    sq, sk = max(minimum, folded), max(minimum, max_pages * page_size)
    layout: Layout = {}
    if heads != num_kv_heads or sq != folded:
        layout["folded"] = torch.bfloat16, (batch, sq, num_kv_heads, HEAD_DIM)
    if sq != folded:
        layout["q_lens"] = torch.int32, (batch,)
    if sk != max_pages * page_size:
        layout["table"] = torch.int32, (batch, sk // page_size)
        layout["kv_lens"] = torch.int32, (batch,)
    if any(rank) or smoothing:
        layout["grams"] = torch.float32, (2, batch, num_kv_heads, HEAD_DIM, HEAD_DIM)
    if smoothing:
        layout["k_mean"] = torch.float32, (batch, num_kv_heads, HEAD_DIM)
    return sq, sk, layout


def paged_workspace_size(
    batch: int,
    seq_len: int,
    heads: int,
    num_kv_heads: int,
    max_pages: int,
    page_size: int,
    device: torch.device | str = "cuda",
    pv: str | None = None,
    rank: int | tuple[int, int] | None = None,
    *,
    bases: str = "shared",
    qk: str | None = None,
    qk_smoothing: bool = False,
) -> int:
    """Bytes of workspace for prepare_paged. max_pages is the width of the logical page table."""
    family, pv, qk = _family(pv, qk)
    rank, bases, _ = _terms(rank, bases, qk)
    sq, sk, layout = _layout(
        batch,
        seq_len,
        heads,
        num_kv_heads,
        max_pages,
        page_size,
        family.min_seq_len(pv),
        rank,
        qk_smoothing,
    )
    return workspace_bytes(layout) + family.workspace_size(
        batch, sq, sk, num_kv_heads, device, pv, rank, bases, qk, qk_smoothing, grouped=True
    )


def prepare_paged(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens_kv: torch.Tensor,
    workspace: torch.Tensor,
    pv: str | None = None,
    rank: int | tuple[int, int] | None = None,
    *,
    bases: str = "shared",
    qk: str | None = None,
    qk_smoothing: bool = False,
    q_rate: float | None = None,
    k_rate: float | None = None,
    min_rows: int | None = None,
) -> Operands:
    """Prepare BF16 q [B, SQ, Hq, 128] and a read-only combined HND pool [pages, 2, Hkv, P, 128].

    page_table is contiguous int32 [B, max_pages]. seq_lens_kv is int32 [B] and counts visible
    tokens including the current block. Only live pages need valid physical IDs. The whole query
    block can see this prefix. Put blocks with different prefixes in separate rows of the same call.
    """
    family, pv, qk = _family(pv, qk)
    rank, bases, weight = _terms(rank, bases, qk)
    shape, device = _check(None, None, token_views=True, q=q)
    batch, seq_len, heads, dim = shape
    if not q.is_cuda or not (
        _read_in_place(kv_pool, torch.bfloat16, device)
        and kv_pool.ndim == 5
        and kv_pool.shape[0] > 0
        and kv_pool.shape[1] == 2
        and kv_pool.shape[4] == dim
        and kv_pool.data_ptr() % TENSOR_ALIGNMENT == 0
    ):
        raise ValueError(
            "kv_pool must be aligned contiguous BF16 [pages, 2, Hkv, P, 128] on the CUDA device of q"
        )
    if not (
        _read_in_place(page_table, torch.int32, device)
        and page_table.ndim == 2
        and page_table.shape[0] == batch
    ):
        raise ValueError("page_table must be contiguous int32 [B, max_pages] on the device of q")
    if not (_read_in_place(seq_lens_kv, torch.int32, device) and seq_lens_kv.shape == (batch,)):
        raise ValueError("seq_lens_kv must be contiguous int32 [B] on the device of q")
    if not (_read_in_place(workspace, torch.uint8, device) and workspace.ndim == 1):
        raise ValueError("workspace must be contiguous uint8 [bytes] on the device of q")
    _, _, h, page_size, _ = kv_pool.shape
    _, sk, layout = _layout(
        batch,
        seq_len,
        heads,
        h,
        page_table.shape[1],
        page_size,
        family.min_seq_len(pv),
        rank,
        qk_smoothing,
    )
    scratch = carve(workspace, layout)
    group = heads // h
    folded = scratch.get("folded", q)
    if "folded" in scratch:
        folded[:, : seq_len * group].view(batch, seq_len, group, h, dim).copy_(
            q.view(batch, seq_len, h, group, dim).transpose(2, 3)
        )
    if "q_lens" in scratch:
        folded[:, seq_len * group :].zero_()
        scratch["q_lens"].fill_(seq_len * group)
    k, v = kv_pool.unbind(1)
    if "grams" in scratch:
        with torch.cuda.device(device):
            _statistics(
                folded,
                k,
                page_table,
                seq_lens_kv,
                scratch,
                seq_len,
                group,
                rank,
                qk,
                q_rate,
                k_rate,
                min_rows,
            )
    # SM120 FP8 PV requires at least one tile. Only pad the logical table and query rows.
    if "table" in scratch:
        scratch["table"].fill_(-1)[:, : page_table.shape[1]].copy_(page_table)
        torch.clamp(seq_lens_kv, 0, page_table.shape[1] * page_size, out=scratch["kv_lens"])
        page_table, seq_lens_kv = scratch["table"], scratch["kv_lens"]
    lens = Lens(kv=seq_lens_kv, q=scratch.get("q_lens"))
    comp = Compensation(
        rank,
        bases,
        weight,
        None,
        None,
        False,
        None,
        scratch.get("grams"),
        qk_smoothing,
        scratch.get("k_mean"),
    )
    buffers = family.prepare(
        folded,
        k,
        v,
        workspace[workspace_bytes(layout) :],
        pv,
        lens,
        comp,
        qk,
        grouped=True,
        page_table=page_table,
    )
    if "folded" in scratch:
        # The packed Q has consumed these rows. Attention can reuse the storage for its output.
        buffers["folded_out"] = folded
    basis = family.basis(buffers, pv, bases) if any(rank) else None
    if basis is not None and len(basis) == 1:
        basis = basis[0]
    return Operands(pv, rank, shape[:3], sk, buffers, lens, basis, qk)
