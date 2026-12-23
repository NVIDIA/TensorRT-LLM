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

from types import ModuleType
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from . import target
from .api import (
    TENSOR_ALIGNMENT,
    Operands,
    _basis_tensors,
    _check,
    _copy_grouped,
    _family,
    _grouped_view,
    _read_in_place,
    _terms,
)
from .constants import HEAD_DIM, PAGE_SIZES, QK_SMOOTHING_EDGE_ROWS, QK_SMOOTHING_SAMPLE_ROWS, Lens
from .inputs import Compensation, capture_graph, sample_rows
from .runtime import Basis, Layout, carve, workspace_bytes


@triton.jit(do_not_specialize=["sq", "sk"])
def _draw_smoothing_rows(
    q_perm,
    k_perm,
    lengths,
    rows,
    sq,
    sk,
    size: tl.constexpr,
    edge: tl.constexpr,
    tile: tl.constexpr,
):
    """One shared Q draw, then one K draw per live prefix. All heads share the indices."""
    b = tl.program_id(0)
    dest = rows + b * size
    if b == 0:
        perm, capacity, n = q_perm, sq, sq
    else:
        perm, capacity = k_perm, sk
        n = tl.minimum(tl.maximum(tl.load(lengths + b - 1), 0), sk)
    if n <= size:
        # Inactive lanes may form addresses before predicating the load.
        slots = tl.arange(0, size)
        tl.store(dest + slots, tl.minimum(slots, tl.maximum(n - 1, 0)))
    else:
        ends = tl.arange(0, edge)
        tl.store(dest + ends, ends)
        tl.store(dest + size - edge + ends, n - edge + ends)
        # Filtering a uniform permutation gives a uniform draw without replacement.
        # Stop at the first tile containing enough live rows, even for a large cache.
        start = 0
        count = 0
        while (count < size - 2 * edge) & (start < capacity - 2 * edge):
            i = start + tl.arange(0, tile)
            token = tl.load(perm + i, i < capacity - 2 * edge, capacity)
            live = token < n - 2 * edge
            slot = count + tl.cumsum(live.to(tl.int32), 0) - 1
            tl.store(dest + edge + slot, token + edge, live & (slot < size - 2 * edge))
            count += tl.sum(live.to(tl.int32), 0)
            start += tile


def _smoothing_rows(rows, lengths, sq, sk):
    """Reuse seeded permutations across layers and steps. Only the live lengths vary on replay."""
    size, edge = QK_SMOOTHING_SAMPLE_ROWS, QK_SMOOTHING_EDGE_ROWS

    def permutation(capacity):
        # The short-sequence branch never reads a permutation.
        if capacity <= size:
            return lengths
        return sample_rows(capacity - 2 * edge, lengths.device, rate=1, min_rows=1)

    _draw_smoothing_rows[(rows.shape[0],)](
        permutation(sq), permutation(sk), lengths, rows, sq, sk, size, edge, tile=4096, num_warps=8
    )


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
    # Keep exactly the same draw and BF16 MMA accumulation order, grouping
    # more sampled rows per iteration. Preserve the old reduction for K means.
    wide = target.kernel_family() == "tcgen05" and qk == "nvfp4" and "k_mean" not in scratch
    block_rows = 256 if wide else 32

    def launch(x, size, rate, gram, *, ratio=1, page_size=0, mean=None):
        rows = sample_rows(size, q.device, rank, rate=rate, min_rows=min_rows, qk=qk)
        _sample_gram[grid](
            x,
            table,
            lengths,
            rows,
            gram,
            mean,
            rows.numel() * ratio,
            size,
            k.shape[0],
            x.stride(0),
            x.stride(1),
            x.stride(2),
            h,
            ratio,
            page_size,
            d,
            tile,
            block_rows,
        )

    # Use [batch or page, token, head, D] strides for both operands without moving K.
    q_gram, k_gram = scratch["grams"].unbind()
    launch(q, seq_len, q_rate, q_gram, ratio=group)
    launch(
        k.transpose(1, 2),
        capacity,
        k_rate,
        k_gram,
        page_size=k.shape[2],
        mean=scratch.get("k_mean"),
    )


class _Plan(NamedTuple):
    family: ModuleType
    pv: str
    qk: str
    sk: int
    layout: Layout
    comp: Compensation


def _plan(
    shape, num_kv_heads, max_pages, page_size, device, pv, rank, bases, qk, smoothing
) -> _Plan:
    """Lay out temporary views followed by the family's aligned workspace."""
    family, pv, qk = _family(pv, qk)
    rank, bases, weight = _terms(rank, bases, qk)
    batch, seq_len, heads = shape
    minimum = family.min_seq_len(pv)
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
    if smoothing:
        layout["smoothing_rows"] = torch.int32, (batch + 1, QK_SMOOTHING_SAMPLE_ROWS)
    if any(rank):
        layout["grams"] = torch.float32, (2, batch, num_kv_heads, HEAD_DIM, HEAD_DIM)
        if smoothing:
            layout["k_mean"] = torch.float32, (batch, num_kv_heads, HEAD_DIM)
    size = family.workspace_size(
        batch, sq, sk, num_kv_heads, device, pv, rank, bases, qk, smoothing, grouped=True
    )
    layout["packed"] = torch.uint8, (size,)
    comp = Compensation(
        rank,
        bases,
        weight,
        rows_q=None,
        rows_k=None,
        map_rows=False,
        basis=None,
        qk_smoothing=smoothing,
    )
    return _Plan(family, pv, qk, sk, layout, comp)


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
    shape = batch, seq_len, heads
    plan = _plan(
        shape, num_kv_heads, max_pages, page_size, device, pv, rank, bases, qk, qk_smoothing
    )
    return workspace_bytes(plan.layout)


def _check_inputs(q, kv_pool, page_table, seq_lens_kv):
    shape, device = _check(None, None, token_views=True, q=q)
    batch, _, _, dim = shape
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
    return shape[:3], device


def prepare_paged(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens_kv: torch.Tensor,
    workspace: torch.Tensor | None = None,
    pv: str | None = None,
    rank: int | tuple[int, int] | None = None,
    *,
    bases: str = "shared",
    qk: str | None = None,
    qk_smoothing: bool = False,
    q_rate: float | None = None,
    k_rate: float | None = None,
    min_rows: int | None = None,
    basis: torch.Tensor | Basis | list[torch.Tensor] | None = None,
) -> Operands:
    """Prepare BF16 q [B, SQ, Hq, 128] and a read-only combined HND pool [pages, 2, Hkv, P, 128].

    page_table is contiguous int32 [B, max_pages]. seq_lens_kv is int32 [B] and counts visible
    tokens including the current block. Only live pages need valid physical IDs. The whole query
    block can see this prefix. Put blocks with different prefixes in separate rows of the same call.

    Omit workspace to allocate it from the table capacity, or supply a reusable uint8 buffer of
    paged_workspace_size bytes. Its views must remain valid until attention completes.

    Pass a previous Operands.basis to reuse the compensation directions per batch and KV head.
    This skips the Gram matrices and eigensolve. It still packs the current Q and visible KV.
    Clone the basis before recycling its workspace for another layer or request.
    """
    shape, device = _check_inputs(q, kv_pool, page_table, seq_lens_kv)
    _, seq_len, heads = shape
    _, _, h, page_size, _ = kv_pool.shape
    plan = _plan(
        shape, h, page_table.shape[1], page_size, device, pv, rank, bases, qk, qk_smoothing
    )
    comp = plan.comp
    if workspace is None:
        capture_graph(device)
        workspace = torch.empty(workspace_bytes(plan.layout), dtype=torch.uint8, device=device)
    elif not (_read_in_place(workspace, torch.uint8, device) and workspace.ndim == 1):
        raise ValueError("workspace must be contiguous uint8 [bytes] on the device of q")
    scratch = carve(workspace, plan.layout)
    if basis is not None:
        if not any(comp.rank):
            raise ValueError(f"rank {rank} has no compensation channels and takes no basis")
        if qk_smoothing:
            raise ValueError("qk_smoothing cannot be combined with a caller-supplied basis")
        basis = _basis_tensors(basis, comp.bases, (shape[0], seq_len, h), device)
        # The family checks the packed region and permits its own basis slot.
        for part in basis:
            first = part.data_ptr()
            if first < scratch["packed"].data_ptr() and first + part.nbytes > workspace.data_ptr():
                raise ValueError("basis overlaps the paged preparation workspace")
        comp = comp._replace(basis=basis)
    else:
        comp = comp._replace(
            grams=scratch.get("grams"),
            k_mean=scratch.get("k_mean"),
            smoothing_rows=scratch.get("smoothing_rows"),
        )
    group = heads // h
    folded = scratch.get("folded", q)
    if "folded" in scratch:
        rows = _grouped_view(folded, shape)
        _copy_grouped(rows, q.view_as(rows))
    if "q_lens" in scratch:
        folded[:, seq_len * group :].zero_()
        scratch["q_lens"].fill_(seq_len * group)
    k, v = kv_pool.unbind(1)
    if comp.smoothing_rows is not None:
        with torch.cuda.device(device):
            _smoothing_rows(
                comp.smoothing_rows, seq_lens_kv, seq_len * group, page_table.shape[1] * page_size
            )
    if comp.grams is not None:
        with torch.cuda.device(device):
            _statistics(
                folded,
                k,
                page_table,
                seq_lens_kv,
                scratch,
                seq_len,
                group,
                comp.rank,
                plan.qk,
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
    buffers = plan.family.prepare(
        folded,
        k,
        v,
        scratch["packed"],
        plan.pv,
        lens,
        comp,
        plan.qk,
        grouped=True,
        page_table=page_table,
    )
    if "folded" in scratch:
        # The packed Q has consumed these rows. Attention can reuse the storage for its output.
        buffers["folded_out"] = folded
    if any(comp.rank) and basis is None:
        basis = plan.family.basis(buffers, plan.pv, comp.bases)
    if basis is not None and len(basis) == 1:
        basis = basis[0]
    return Operands(plan.pv, comp.rank, shape, plan.sk, buffers, lens, basis, plan.qk)
