# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse GQA for context batches: several query rows per program, K/V read once per tile.

The first launch turns each row's selection (the columns the prefill bound
lets it read) into a bitmap over logical token positions. Three plan launches
form, per group of consecutive rows of one request, the union of its rows'
resident selected tokens as a packed list of physical cache slots, and each
row's bitmap re-indexed onto that list. The row-tile launch is persistent: one
program per SM takes (group, KV head) items longest first and walks each packed
list in 64-slot tiles, each tile's K/V loaded once for every row and head of the
group, each row masked to its own bits. A group whose rows span requests
(generation rows of a mixed batch) walks each row's own selected columns
instead, as the per-row kernel does.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa import (
    qsa_paged_sparse_gqa as _per_row_entry,
)

from .qsa_rowtile_attention_cute import BLOCK_M, BLOCK_N, ROW_ATOM
from .qsa_rowtile_attention_cute import eligible as _cute_eligible
from .qsa_rowtile_attention_cute import num_ctas as _rowtile_ctas
from .qsa_rowtile_attention_cute import rowtile_attention_cute as _rowtile_attention_cute

_INTEGER_DTYPES = (torch.int32, torch.int64)
# The per-row kernel's scan tile: the prefill bound is rounded up to it, so the
# bitmap reads exactly the columns that kernel reads.
_BOUND_TILE = 64
# Programs of the lone-row pass per KV head; each walks the lone list with this stride.
_LONE_PROGRAMS = 256  # capacity: fixed: a launch width; the lone list may be any length
# Bitmap words one program of the plan's union and slot passes covers (a grid dimension).
_CHUNK_WORDS = 32  # capacity: fixed: a launch tile; the grid covers every word
_PLAN_WARPS = 4
_LONE_WARPS = 2
_LONE_STAGES = 2


# --------------------------------------------------------------------------------------
# The bitmap pass (CuTe DSL, Tier 6). Row `r`: one bit per readable selected token (a
# column below the per-row kernel's prefill bound naming a token >= 0 whose page is inside
# the table) set in `bits[r]`, and the highest such token and the number of columns read
# in `row_info[r]`. A CTA owns one row: the row's selection is staged in shared memory with
# coalesced loads, each thread walks `_BITS_RUN` consecutive columns, ORs the bits of one
# 64-token word in a register and flushes the word into a shared-memory bitmap with one
# `red.shared.or.b64` when the run leaves it; then the CTA writes every word of the row and
# `row_info`. Any column order gives the same words (OR is idempotent and commutative); the
# order only decides how few flushes a run makes, and the selection arrives in token order.
# No memset of the bitmap is needed.
# --------------------------------------------------------------------------------------

_BITS_THREADS = 128
#: Consecutive selected columns a thread walks.
_BITS_RUN = 16


@dsl_user_op
def _red_or_shared(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int64(val).ir_value(loc=loc, ip=ip)],
        "{ red.shared.or.b64 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _RowBitsKernel:
    """The bitmap pass's `bits` and `row_info`, one CTA a row."""

    def __init__(self, topk, block_topk, compress_ratio, tokens_per_block, table_width, num_words):
        self.topk, self.block_topk, self.cr = topk, block_topk, compress_ratio
        self.tpb, self.width, self.num_words = tokens_per_block, table_width, num_words
        self.staged = topk + topk // _BITS_RUN + 1

    @cute.jit
    def __call__(
        self,
        sel_t: cute.Tensor,
        qp_ptr: cute.Pointer,
        bits_ptr: cute.Pointer,
        info_ptr: cute.Pointer,
        rows: cutlass.Int32,
        stream,
    ):
        qp = cute.make_tensor(qp_ptr, cute.make_layout((rows,), stride=(1,)))
        bits = cute.make_tensor(
            bits_ptr, cute.make_layout((rows, self.num_words), stride=(self.num_words, 1))
        )
        info = cute.make_tensor(info_ptr, cute.make_layout((rows, 2), stride=(2, 1)))
        # `sel_t` arrives as a tensor: the TVM-FFI entry takes its stream from a GPU tensor.
        self.kernel(sel_t, qp, bits, info).launch(
            grid=[rows, 1, 1],
            block=[_BITS_THREADS, 1, 1],
            smem=self.num_words * 8 + self.staged * 4 + 128,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mSel: cute.Tensor, mQp: cute.Tensor, mBits: cute.Tensor, mInfo: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        words = smem.allocate_tensor(
            cutlass.Int64, cute.make_layout((self.num_words,), stride=(1,)), byte_alignment=16
        )
        red = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16
        )
        # The row's selection, one padding slot every `_BITS_RUN` columns (conflict-free runs).
        sel_s = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((self.staged,), stride=(1,)), byte_alignment=16
        )
        words_base = cutlass.Int32(words.iterator.toint())
        for i in cutlass.range_constexpr((self.num_words + _BITS_THREADS - 1) // _BITS_THREADS):
            w = tidx + i * _BITS_THREADS
            if w < self.num_words:
                words[w] = cutlass.Int64(0)

        # The columns the per-row kernel reads: the prefill bound rounded up to its tile.
        visible = cutlass.Int32(mQp[row]) + 1
        selected_blocks = cutlass.min(visible // self.cr, cutlass.Int32(self.block_topk))
        valid = selected_blocks * self.cr + visible % self.cr
        bounded = cutlass.min(valid, cutlass.Int32(self.topk))
        columns_read = cutlass.min(
            (bounded + _BOUND_TILE - 1) // _BOUND_TILE * _BOUND_TILE, cutlass.Int32(self.topk)
        )
        columns_read = cutlass.max(columns_read, cutlass.Int32(0))
        for i in cutlass.range_constexpr((self.topk + _BITS_THREADS - 1) // _BITS_THREADS):
            c = tidx + i * _BITS_THREADS
            if c < columns_read:
                sel_s[c + c // _BITS_RUN] = cutlass.Int32(mSel[row, c])
        cute.arch.sync_threads()

        highest = cutlass.Int32(-1)
        runs = (self.topk + _BITS_THREADS * _BITS_RUN - 1) // (_BITS_THREADS * _BITS_RUN)
        for run in cutlass.range_constexpr(runs):
            c0 = (run * _BITS_THREADS + tidx) * _BITS_RUN
            if c0 < columns_read:
                cur_w = cutlass.Int32(-1)
                cur_m = cutlass.Int64(0)
                for k in cutlass.range_constexpr(_BITS_RUN):
                    c = c0 + k
                    t = cutlass.Int32(-1)
                    if c < columns_read:
                        t = sel_s[c + c // _BITS_RUN]
                    if t >= 0:
                        if t // self.tpb < self.width:
                            w = t >> 6
                            if w != cur_w:
                                if cur_w >= 0:
                                    _red_or_shared(words_base + cur_w * 8, cur_m)
                                cur_w = w
                                cur_m = cutlass.Int64(0)
                            cur_m = cur_m | (cutlass.Int64(1) << cutlass.Int64(t & 63))
                            highest = cutlass.max(highest, t)
                if cur_w >= 0:
                    _red_or_shared(words_base + cur_w * 8, cur_m)
        for off in cutlass.range_constexpr(5):
            highest = cutlass.max(highest, cute.arch.shuffle_sync_bfly(highest, offset=1 << off))
        if tidx % 32 == 0:
            red[tidx // 32] = highest
        cute.arch.sync_threads()
        if tidx == 0:
            mInfo[row, 0] = cutlass.max(cutlass.max(red[0], red[1]), cutlass.max(red[2], red[3]))
            mInfo[row, 1] = columns_read
        for i in cutlass.range_constexpr((self.num_words + _BITS_THREADS - 1) // _BITS_THREADS):
            w = tidx + i * _BITS_THREADS
            if w < self.num_words:
                mBits[row, w] = words[w]


_RowBitsKernel.kernel.set_name_prefix(
    _RowBitsKernel.kernel.__qualname__.replace(".", "_"),
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_ROW_BITS: dict = {}


def _row_bits(
    selected_tokens, query_positions, compress_ratio, tokens_per_block, table_width, num_words
):
    """`(bits [rows, num_words] int64, row_info [rows, 2] int32)` of the bitmap pass over a
    selection with unit column stride."""
    rows, final_topk = selected_tokens.shape
    block_topk = (final_topk - compress_ratio + 1) // compress_ratio
    device = selected_tokens.device
    row_info = torch.empty((rows, 2), dtype=torch.int32, device=device)
    query_positions = query_positions.contiguous()
    bits = torch.empty((rows, num_words), dtype=torch.int64, device=device)
    key = (
        final_topk, compress_ratio, tokens_per_block, table_width,
        query_positions.dtype, selected_tokens.dtype,
    )  # fmt: skip
    args = (selected_tokens, query_positions.data_ptr(), bits.data_ptr(), row_info.data_ptr())
    fn = _ROW_BITS.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        qty = cutlass.Int64 if query_positions.dtype == torch.int64 else cutlass.Int32
        fn = cute.compile(
            _RowBitsKernel(
                final_topk, block_topk, compress_ratio, tokens_per_block, table_width, num_words
            ),
            from_dlpack(selected_tokens, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            make_ptr(qty, args[1], gm, assumed_align=4),
            make_ptr(cutlass.Int64, args[2], gm, assumed_align=16),
            make_ptr(cutlass.Int32, args[3], gm, assumed_align=8),
            cutlass.Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _ROW_BITS[key] = fn
    fn(*args, rows)
    return bits, row_info


@triton.jit
def _or_combine(a, b):
    return a | b


@triton.jit
def _compress_bits(x, m):
    """Per word, the bits of `x` at the set positions of `m`, packed to the low
    end in order (a parallel bit extract; Hacker's Delight `compress`, 64-bit).
    `x` and `m` are uint64 and broadcast together."""
    x = x & m
    mk = ~m << 1
    for i in tl.static_range(6):
        mp = mk ^ (mk << 1)
        mp = mp ^ (mp << 2)
        mp = mp ^ (mp << 4)
        mp = mp ^ (mp << 8)
        mp = mp ^ (mp << 16)
        mp = mp ^ (mp << 32)
        mv = mp & m
        m = (m ^ mv) | (mv >> (1 << i))
        t = x & mv
        x = (x ^ t) | (t >> (1 << i))
        mk = mk & ~mp
    return x


@triton.jit
def _popc64(x):
    """Set bits of each uint64 of `x`, as int32."""
    return tl.inline_asm_elementwise(
        "popc.b64 $0, $1;", "=r,l", [x], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _bits_below(n):
    """uint64 with the low `n` bits set, `0 <= n <= 64`."""
    ones = (n * 0 - 1).to(tl.int64).to(tl.uint64, bitcast=True)
    return tl.where(n >= 64, ones, ~(ones << tl.minimum(n, 63).to(tl.uint64)))


@triton.jit
def _group_rows(group, request_indices, row_info, rows, NUM_REQUESTS,
                ROWS_PER_TILE: tl.constexpr, ROWS_POW2: tl.constexpr):  # fmt: skip
    """A group's members, which of them exist, whether they are of one request (and which),
    and the bitmap words its union spans (0 for a group of several requests)."""
    offsets = tl.arange(0, ROWS_POW2)
    members = group * ROWS_PER_TILE + offsets
    live = (offsets < ROWS_PER_TILE) & (members < rows)
    requests = tl.load(request_indices + members, mask=live, other=-1).to(tl.int64)
    lowest = tl.min(tl.where(live, requests, NUM_REQUESTS), axis=0)
    highest_request = tl.max(tl.where(live, requests, -1), axis=0)
    highest_token = tl.max(tl.load(row_info + members * 2, mask=live, other=-1), axis=0)
    one_request = (lowest == highest_request) & (lowest >= 0) & (lowest < NUM_REQUESTS)
    words_needed = tl.where(one_request, (highest_token + 64) // 64, 0)
    return offsets, members, live, one_request, lowest, words_needed


@triton.jit
def _rowtile_union_kernel(
    request_indices, row_info, bits, block_table, union_words, chunk_counts, rows,
    bits_stride_row, block_table_stride_request, block_table_stride_page,
    union_stride_group, counts_stride_group,
    NUM_REQUESTS, NUM_CACHE_PAGES,
    ROWS_PER_TILE: tl.constexpr, ROWS_POW2: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr, TOKENS_PER_BLOCK: tl.constexpr, CHUNK_WORDS: tl.constexpr,
    WORD_PAGES: tl.constexpr,
):  # fmt: skip
    """Per (group, chunk of `CHUNK_WORDS` bitmap words): the union of the group's rows' bits
    restricted to resident tokens (a mapped page inside the pool), into `union_words`, and
    its token count into `chunk_counts`. A chunk past the group's highest token, or a group
    of several requests, counts zero and writes no word."""
    group = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    _, members, live, _, lowest, words_needed = _group_rows(
        group, request_indices, row_info, rows, NUM_REQUESTS, ROWS_PER_TILE, ROWS_POW2
    )
    start = chunk * CHUNK_WORDS
    count = tl.full([], 0, tl.int32)
    if start < words_needed:
        words = start + tl.arange(0, CHUNK_WORDS)
        in_range = words < words_needed
        row_words = tl.load(
            bits + members[:, None] * bits_stride_row + words[None, :],
            mask=live[:, None] & in_range[None, :],
            other=0,
        ).to(tl.uint64, bitcast=True)  # fmt: skip
        selected = tl.reduce(row_words, 0, _or_combine)
        # The pages a word's 64 tokens span (at most WORD_PAGES), each as the word's bits it
        # covers; a page is looked up only where the union selects one of its tokens.
        first_token = words.to(tl.int32) * 64
        logical_pages = first_token[:, None] // TOKENS_PER_BLOCK + tl.arange(0, WORD_PAGES)[None, :]
        low = tl.maximum(logical_pages * TOKENS_PER_BLOCK - first_token[:, None], 0)
        high = tl.minimum((logical_pages + 1) * TOKENS_PER_BLOCK - first_token[:, None], 64)
        page_bits = tl.where(low < high, _bits_below(high) & ~_bits_below(low), 0)
        page_bits = page_bits & selected[:, None]
        page_base = block_table + lowest * block_table_stride_request
        pages = tl.load(
            page_base + tl.minimum(logical_pages, PAGE_TABLE_WIDTH - 1) * block_table_stride_page,
            mask=(page_bits != 0) & (logical_pages < PAGE_TABLE_WIDTH),
            other=-1,
        )  # fmt: skip
        kept = (pages >= 0) & (pages < NUM_CACHE_PAGES) & (logical_pages < PAGE_TABLE_WIDTH)
        resident = tl.reduce(tl.where(kept, page_bits, 0), 1, _or_combine)
        tl.store(union_words + group * union_stride_group + words,
                 resident.to(tl.int64, bitcast=True), mask=in_range)  # fmt: skip
        count = tl.sum(_popc64(resident), axis=0)
    tl.store(chunk_counts + group * counts_stride_group + chunk, count)


@triton.jit
def _rowtile_group_kernel(
    request_indices, row_info, chunk_counts, chunk_bases, group_plan, lone_rows, lone_count,
    rows, counts_stride_group, num_chunks, NUM_REQUESTS,
    ROWS_PER_TILE: tl.constexpr, ROWS_POW2: tl.constexpr,
    BLOCK_N: tl.constexpr, CHUNKS_POW2: tl.constexpr,
):  # fmt: skip
    """Per group: each chunk's first list position (`chunk_bases`), and `group_plan[group]` =
    (tiles of the list for the row-tile pass, or -1; list length). A group of several
    requests appends its rows to the lone list instead."""
    group = tl.program_id(0).to(tl.int64)
    offsets, members, live, one_request, _, _ = _group_rows(
        group, request_indices, row_info, rows, NUM_REQUESTS, ROWS_PER_TILE, ROWS_POW2
    )
    chunks = tl.arange(0, CHUNKS_POW2)
    counts = tl.load(chunk_counts + group * counts_stride_group + chunks,
                     mask=chunks < num_chunks, other=0)  # fmt: skip
    tl.store(chunk_bases + group * counts_stride_group + chunks,
             tl.cumsum(counts, axis=0) - counts, mask=chunks < num_chunks)  # fmt: skip
    listed = tl.sum(counts, axis=0)
    tl.store(group_plan + group * 2, tl.where(one_request, tl.cdiv(listed, BLOCK_N), -1))
    tl.store(group_plan + group * 2 + 1, listed)
    if not one_request:
        base = tl.atomic_add(lone_count, tl.sum(live.to(tl.int32), axis=0))
        tl.store(lone_rows + base + offsets, members.to(tl.int32), mask=live)


@triton.jit
def _rowtile_slots_kernel(
    request_indices, row_info, bits, block_table, union_words, chunk_counts, chunk_bases,
    group_plan, slots, packed_bits, rows,
    bits_stride_row, packed_stride_row, block_table_stride_request, block_table_stride_page,
    union_stride_group, counts_stride_group, slots_stride_group,
    NUM_REQUESTS,
    ROWS_PER_TILE: tl.constexpr, ROWS_POW2: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr, CHUNK_WORDS: tl.constexpr, WORD_PAGES: tl.constexpr,
):  # fmt: skip
    """Per (group, chunk) of a row-tile group: the chunk's listed tokens as physical cache
    slots (`page * tokens_per_block + offset`) at their list positions in `slots[group]`,
    and each row's bits re-indexed onto the list ORed into `packed_bits[row]` (bit `j` set
    when the row selects the list's `j`-th token): a per-word parallel bit extract."""
    group = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    count = tl.load(chunk_counts + group * counts_stride_group + chunk)
    if (tl.load(group_plan + group * 2) >= 0) & (count > 0):
        _, members, live, _, lowest, words_needed = _group_rows(
            group, request_indices, row_info, rows, NUM_REQUESTS, ROWS_PER_TILE, ROWS_POW2
        )
        words = chunk * CHUNK_WORDS + tl.arange(0, CHUNK_WORDS)
        in_range = words < words_needed
        resident = tl.load(union_words + group * union_stride_group + words, mask=in_range,
                           other=0).to(tl.uint64, bitcast=True)  # fmt: skip
        word_count = _popc64(resident)
        first = (tl.load(chunk_bases + group * counts_stride_group + chunk)
                 + tl.cumsum(word_count, axis=0) - word_count)  # fmt: skip
        # The pages the chunk's words span, looked up once a word (as in the union pass).
        first_token = words.to(tl.int32) * 64
        first_page = first_token // TOKENS_PER_BLOCK
        word_pages = first_page[:, None] + tl.arange(0, WORD_PAGES)[None, :]
        low = tl.maximum(word_pages * TOKENS_PER_BLOCK - first_token[:, None], 0)
        high = tl.minimum((word_pages + 1) * TOKENS_PER_BLOCK - first_token[:, None], 64)
        page_bits = tl.where(low < high, _bits_below(high) & ~_bits_below(low), 0)
        pages_of_word = tl.load(
            block_table + lowest * block_table_stride_request
            + word_pages * block_table_stride_page,
            mask=(page_bits & resident[:, None]) != 0,
            other=0,
        )  # fmt: skip
        lanes = tl.arange(0, 64)
        lanes64 = lanes.to(tl.uint64)
        kept = ((resident[:, None] >> lanes64[None, :]) & 1) != 0
        rank = first[:, None] + _popc64(resident[:, None] & _bits_below(lanes)[None, :])
        tokens = first_token[:, None] + lanes[None, :]
        which = tokens // TOKENS_PER_BLOCK - first_page[:, None]
        pages = tl.zeros([CHUNK_WORDS, 64], tl.int32)
        for k in tl.static_range(WORD_PAGES):
            page_k = tl.sum(tl.where(tl.arange(0, WORD_PAGES)[None, :] == k, pages_of_word, 0), 1)
            pages = tl.where(which == k, page_k[:, None], pages)
        tl.store(slots + group * slots_stride_group + rank,
                 pages * TOKENS_PER_BLOCK + tokens % TOKENS_PER_BLOCK, mask=kept)  # fmt: skip
        row_words = tl.load(
            bits + members[:, None] * bits_stride_row + words[None, :],
            mask=live[:, None] & in_range[None, :],
            other=0,
        ).to(tl.uint64, bitcast=True)  # fmt: skip
        packed = _compress_bits(row_words, resident[None, :])
        shift = (first % 64).to(tl.uint64)
        destination = packed_bits + members[:, None] * packed_stride_row + (first // 64)[None, :]
        writes = live[:, None] & in_range[None, :] & (packed != 0)
        tl.atomic_or(destination, (packed << shift[None, :]).to(tl.int64, bitcast=True),
                     mask=writes, sem="relaxed")  # fmt: skip
        # Bits past the destination word spill into the next one (never for shift 0).
        spill = (packed >> 1) >> (63 - shift[None, :])
        tl.atomic_or(destination + 1, spill.to(tl.int64, bitcast=True),
                     mask=writes & ((first % 64) + word_count > 64)[None, :], sem="relaxed")  # fmt: skip


@triton.jit
def _rowtile_lone_kernel(
    q, k_cache, v_cache, block_table, selected_tokens, request_indices, row_info,
    lone_rows, lone_count, output, softmax_scale, rows,
    q_stride_row: tl.constexpr, q_stride_head: tl.constexpr, q_stride_dim: tl.constexpr,
    k_stride_page: tl.constexpr, k_stride_head: tl.constexpr,
    k_stride_token: tl.constexpr, k_stride_dim: tl.constexpr,
    v_stride_page: tl.constexpr, v_stride_head: tl.constexpr,
    v_stride_token: tl.constexpr, v_stride_dim: tl.constexpr,
    block_table_stride_request: tl.constexpr, block_table_stride_page: tl.constexpr,
    selected_stride_row: tl.constexpr, selected_stride_token: tl.constexpr,
    output_stride_row: tl.constexpr, output_stride_head: tl.constexpr,
    output_stride_dim: tl.constexpr,
    NUM_CACHE_PAGES, NUM_REQUESTS, LONE_PROGRAMS,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr, TOKENS_PER_BLOCK: tl.constexpr, ROWS_PER_TILE: tl.constexpr,
    ROWS_POW2: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr, USE_PDL: tl.constexpr,
    LONE_STAGES: tl.constexpr,
):  # fmt: skip
    """Rows of groups the row-tile pass does not serve: each its own columns, gathered."""
    if USE_PDL:
        # Independent of the row-tile pass (disjoint rows): let it start now.
        tl.extra.cuda.gdc_launch_dependents()
    kv_head = tl.program_id(1)
    for slot in range(tl.program_id(0), tl.load(lone_count), LONE_PROGRAMS):
        _rowtile_lone_row(
            q, k_cache, v_cache, block_table, selected_tokens, request_indices, row_info, output,
            softmax_scale, tl.load(lone_rows + slot).to(tl.int64), kv_head,
            q_stride_row, q_stride_head, q_stride_dim,
            k_stride_page, k_stride_head, k_stride_token, k_stride_dim,
            v_stride_page, v_stride_head, v_stride_token, v_stride_dim,
            block_table_stride_request, block_table_stride_page,
            selected_stride_row, selected_stride_token,
            output_stride_row, output_stride_head, output_stride_dim,
            NUM_CACHE_PAGES, NUM_REQUESTS, PAGE_TABLE_WIDTH, GROUP_SIZE, TOKENS_PER_BLOCK,
            BLOCK_H, BLOCK_N, HEAD_DIM, LONE_STAGES,
        )  # fmt: skip


@triton.jit
def _rowtile_lone_row(
    q, k_cache, v_cache, block_table, selected_tokens, request_indices, row_info, output,
    softmax_scale, row, kv_head,
    q_stride_row, q_stride_head, q_stride_dim,
    k_stride_page, k_stride_head, k_stride_token, k_stride_dim,
    v_stride_page, v_stride_head, v_stride_token, v_stride_dim,
    block_table_stride_request, block_table_stride_page,
    selected_stride_row, selected_stride_token,
    output_stride_row, output_stride_head, output_stride_dim,
    NUM_CACHE_PAGES, NUM_REQUESTS, PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr, TOKENS_PER_BLOCK: tl.constexpr, BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr, LONE_STAGES: tl.constexpr,
):  # fmt: skip
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < NUM_REQUESTS)
    safe_request = tl.minimum(tl.maximum(request, 0), NUM_REQUESTS - 1)
    page_base = block_table + safe_request * block_table_stride_request
    columns_read = tl.load(row_info + row * 2 + 1)
    head_offsets = tl.arange(0, BLOCK_H)
    dim_offsets = tl.arange(0, HEAD_DIM)
    query_heads = kv_head * GROUP_SIZE + head_offsets
    head_live = head_offsets < GROUP_SIZE
    q_tile = tl.load(
        q + row * q_stride_row + query_heads[:, None] * q_stride_head
        + dim_offsets[None, :] * q_stride_dim,
        mask=head_live[:, None],
        other=0.0,
    )  # fmt: skip
    accumulator = tl.zeros([BLOCK_H, HEAD_DIM], tl.float32)
    running_max = tl.full([BLOCK_H], -1.0e30, tl.float32)
    running_sum = tl.zeros([BLOCK_H], tl.float32)
    token_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(0, tl.cdiv(columns_read, BLOCK_N), num_stages=LONE_STAGES):
        columns = tile * BLOCK_N + token_offsets
        tokens = tl.load(
            selected_tokens + row * selected_stride_row + columns * selected_stride_token,
            mask=columns < columns_read,
            other=-1,
        ).to(tl.int32)
        safe_tokens = tl.maximum(tokens, 0)
        logical_pages = safe_tokens // TOKENS_PER_BLOCK
        token_in_page = safe_tokens % TOKENS_PER_BLOCK
        usable = valid_request & (tokens >= 0) & (logical_pages < PAGE_TABLE_WIDTH)
        physical_pages = tl.load(
            page_base + tl.minimum(logical_pages, PAGE_TABLE_WIDTH - 1) * block_table_stride_page,
            mask=usable,
            other=-1,
        ).to(tl.int64)
        usable = usable & (physical_pages >= 0) & (physical_pages < NUM_CACHE_PAGES)
        safe_pages = tl.maximum(physical_pages, 0)
        keys = tl.load(
            k_cache + safe_pages[None, :] * k_stride_page + kv_head * k_stride_head
            + token_in_page[None, :] * k_stride_token + dim_offsets[:, None] * k_stride_dim,
            mask=usable[None, :],
            other=0.0,
        ).to(q_tile.dtype)  # fmt: skip
        values = tl.load(
            v_cache + safe_pages[:, None] * v_stride_page + kv_head * v_stride_head
            + token_in_page[:, None] * v_stride_token + dim_offsets[None, :] * v_stride_dim,
            mask=usable[:, None],
            other=0.0,
        ).to(q_tile.dtype)  # fmt: skip
        scores = tl.dot(q_tile, keys) * (softmax_scale * 1.4426950408889634)
        scores = tl.where(usable[None, :], scores, -float("inf"))
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        correction = tl.math.exp2(running_max - next_max)
        probabilities = tl.where(usable[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(
            probabilities.to(q_tile.dtype), values, accumulator * correction[:, None]
        )
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        running_max = next_max
    normalized = tl.where(
        running_sum[:, None] > 0, accumulator / tl.maximum(running_sum[:, None], 1.0e-20), 0.0
    )
    tl.store(
        output + row * output_stride_row + query_heads[:, None] * output_stride_head
        + dim_offsets[None, :] * output_stride_dim,
        normalized.to(output.dtype.element_ty),
        mask=head_live[:, None],
    )  # fmt: skip


def _check_inputs(q, k_cache, v_cache, block_table, selected_tokens, request_indices,
                  tokens_per_block, softmax_scale, query_positions, compress_ratio):  # fmt: skip
    if q.ndim != 3:
        raise ValueError("QSA queries must have shape [rows, query_heads, head_dim]")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA K/V caches must have matching HND paged shapes")
    if block_table.ndim != 2 or block_table.dtype != torch.int32:
        raise ValueError("QSA sparse GQA requires a two-dimensional int32 block table")
    if selected_tokens.ndim != 2 or selected_tokens.dtype != torch.int32:
        raise ValueError("QSA selected tokens must be a two-dimensional int32 tensor")
    rows, num_q_heads, head_dim = q.shape
    if selected_tokens.shape[0] != rows or selected_tokens.shape[1] <= 0:
        raise ValueError("QSA selected-token rows must match non-empty query rows")
    if request_indices.shape != (rows,) or request_indices.dtype not in _INTEGER_DTYPES:
        raise ValueError("QSA request indices must have one integer entry per row")
    if not request_indices.is_contiguous():
        raise ValueError("QSA request indices must be contiguous")
    if tokens_per_block <= 0 or k_cache.shape[2] != tokens_per_block:
        raise ValueError("QSA cache token dimension must match positive tokens_per_block")
    if k_cache.shape[3] != head_dim or k_cache.dtype != v_cache.dtype:
        raise ValueError("QSA query and K/V cache head geometry is incompatible")
    if q.dtype != torch.bfloat16:
        raise ValueError("QSA queries must use BF16")
    if k_cache.dtype != torch.bfloat16:
        raise ValueError("QSA K/V cache must use BF16")
    if selected_tokens.stride(1) != 1:
        raise ValueError("QSA selected tokens must have unit column stride")
    num_kv_heads = k_cache.shape[1]
    if num_kv_heads <= 0 or num_q_heads <= 0 or num_q_heads % num_kv_heads:
        raise ValueError("QSA query heads must be divisible by non-zero KV heads")
    if k_cache.shape[0] <= 0 or block_table.shape[0] <= 0 or block_table.shape[1] <= 0:
        raise ValueError("QSA sparse GQA requires non-empty cache and block-table geometry")
    if k_cache.shape[0] * tokens_per_block >= 2**31:
        raise ValueError("QSA row-tile cache slots must fit int32")
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("QSA sparse GQA softmax scale must be finite and positive")
    if query_positions is None or compress_ratio is None:
        raise ValueError("the row-tile kernel needs the prefill pair (positions, compress ratio)")
    if query_positions.shape != (rows,) or query_positions.dtype not in _INTEGER_DTYPES:
        raise ValueError("QSA query positions must be one integer entry per row")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    token_topk = selected_tokens.shape[1] - compress_ratio + 1
    if token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("QSA selected-token width is incompatible with its compression ratio")
    devices = {t.device for t in (q, k_cache, v_cache, block_table, selected_tokens,
                                  request_indices, query_positions)}  # fmt: skip
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        raise ValueError("QSA row-tile sparse GQA needs every tensor on one CUDA device")
    if num_q_heads // num_kv_heads > BLOCK_M:
        raise ValueError("a row's query heads per KV head must fit the 128-row tile")
    group_size = num_q_heads // num_kv_heads
    if BLOCK_M // group_size * group_size % ROW_ATOM:
        raise ValueError(
            f"a row tile of {BLOCK_M // group_size} rows x {group_size} query heads per KV head "
            f"must fill whole {ROW_ATOM}-row swizzle atoms of the output staging"
        )
    if not _cute_eligible(q, k_cache, v_cache):
        raise ValueError(
            "the row-tile pass needs SM103/SM107, head_dim 256, unit-stride heads (q's heads packed) "
            "and 16-byte-aligned rows"
        )


def qsa_rowtile_sparse_gqa(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    softmax_scale: float,
    query_positions: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """Bitmap pass, plan pass, lone-row pass, row-tile pass (`qsa_rowtile_attention_cute`);
    returns `[rows, Hq, D]` contiguous."""
    _check_inputs(q, k_cache, v_cache, block_table, selected_tokens, request_indices,
                  tokens_per_block, softmax_scale, query_positions, compress_ratio)  # fmt: skip
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    output = torch.empty((rows, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    if rows == 0:
        return output
    table_width = block_table.shape[1]
    num_words = triton.cdiv(table_width * tokens_per_block, 64)
    bits, row_info = _row_bits(
        selected_tokens, query_positions, compress_ratio, tokens_per_block, table_width, num_words
    )
    rows_per_tile = BLOCK_M // group_size
    rows_pow2 = triton.next_power_of_2(rows_per_tile)
    kv_strides = (
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
    )  # fmt: skip
    q_strides = (q.stride(0), q.stride(1), q.stride(2))
    common = (*q_strides, *kv_strides, block_table.stride(0), block_table.stride(1))
    geometry = dict(
        NUM_CACHE_PAGES=k_cache.shape[0], NUM_REQUESTS=block_table.shape[0],
        PAGE_TABLE_WIDTH=table_width, GROUP_SIZE=group_size,
        TOKENS_PER_BLOCK=tokens_per_block, ROWS_PER_TILE=rows_per_tile, ROWS_POW2=rows_pow2,
        HEAD_DIM=head_dim,
    )  # fmt: skip
    out_strides = (output.stride(0), output.stride(1), output.stride(2))
    num_groups = triton.cdiv(rows, rows_per_tile)
    # A group's list holds at most its rows' columns: the slot lists and the re-indexed
    # bitmaps are that wide (in whole 64-slot tiles), not the table's width.
    list_words = triton.cdiv(min(num_words * 64, rows_per_tile * selected_tokens.shape[1]), 64)
    num_chunks = triton.cdiv(num_words, _CHUNK_WORDS)
    slots = torch.empty((num_groups, list_words * 64), dtype=torch.int32, device=q.device)
    packed_bits = torch.zeros((rows, list_words), dtype=torch.int64, device=q.device)
    union_words = torch.empty((num_groups, num_words), dtype=torch.int64, device=q.device)
    # [0]: per chunk, its resident tokens; [1]: its first list position.
    chunk_info = torch.empty((2, num_groups, num_chunks), dtype=torch.int32, device=q.device)
    group_plan = torch.empty((num_groups, 2), dtype=torch.int32, device=q.device)
    lone_rows = torch.empty((rows,), dtype=torch.int32, device=q.device)
    # [0]: the lone list's length; [1]: the row-tile pass's work-ticket counter.
    counters = torch.zeros((2,), dtype=torch.int32, device=q.device)
    lone_count = counters[:1]
    rows_meta = dict(ROWS_PER_TILE=rows_per_tile, ROWS_POW2=rows_pow2)
    # The pages an aligned 64-token word spans.
    if 64 % tokens_per_block == 0:
        word_pages = 64 // tokens_per_block
    elif tokens_per_block % 64 == 0:
        word_pages = 1
    else:
        word_pages = triton.cdiv(64, tokens_per_block) + 1
    word_meta = dict(TOKENS_PER_BLOCK=tokens_per_block, CHUNK_WORDS=_CHUNK_WORDS,
                     WORD_PAGES=triton.next_power_of_2(word_pages))  # fmt: skip
    _rowtile_union_kernel[(num_groups, num_chunks)](
        request_indices, row_info, bits, block_table, union_words, chunk_info[0], rows,
        bits.stride(0), block_table.stride(0), block_table.stride(1),
        union_words.stride(0), chunk_info.stride(1),
        block_table.shape[0], k_cache.shape[0],
        PAGE_TABLE_WIDTH=table_width, num_warps=_PLAN_WARPS, **rows_meta, **word_meta,
    )  # fmt: skip
    _rowtile_group_kernel[(num_groups,)](
        request_indices, row_info, chunk_info[0], chunk_info[1], group_plan, lone_rows,
        lone_count, rows, chunk_info.stride(1), num_chunks, block_table.shape[0],
        BLOCK_N=BLOCK_N, CHUNKS_POW2=triton.next_power_of_2(num_chunks),
        num_warps=_PLAN_WARPS, **rows_meta,
    )  # fmt: skip
    _rowtile_slots_kernel[(num_groups, num_chunks)](
        request_indices, row_info, bits, block_table, union_words, chunk_info[0], chunk_info[1],
        group_plan, slots, packed_bits, rows,
        bits.stride(0), packed_bits.stride(0), block_table.stride(0), block_table.stride(1),
        union_words.stride(0), chunk_info.stride(1), slots.stride(0),
        block_table.shape[0],
        num_warps=_PLAN_WARPS, **rows_meta, **word_meta,
    )  # fmt: skip
    use_pdl = get_env_enable_pdl()
    _rowtile_lone_kernel[(min(rows, _LONE_PROGRAMS), num_kv_heads)](
        q, k_cache, v_cache, block_table, selected_tokens, request_indices, row_info,
        lone_rows, lone_count, output, softmax_scale, rows,
        *common, selected_tokens.stride(0), selected_tokens.stride(1), *out_strides,
        BLOCK_H=max(16, triton.next_power_of_2(group_size)), BLOCK_N=64,
        LONE_PROGRAMS=min(rows, _LONE_PROGRAMS), USE_PDL=use_pdl, LONE_STAGES=_LONE_STAGES,
        num_warps=_LONE_WARPS, **geometry,
    )  # fmt: skip
    _rowtile_attention_cute[(_rowtile_ctas(num_groups * num_kv_heads, q.device),)](
        q, k_cache, v_cache, slots, packed_bits, group_plan, output, counters[1:], softmax_scale,
        rows,
        group_size=group_size, rows_per_tile=rows_per_tile, tokens_per_block=tokens_per_block,
        use_pdl=use_pdl,
    )  # fmt: skip
    return output


_CHECKPOINT = dict(
    q_heads=24,
    kv_heads=2,
    head_dim=256,
    tokens_per_block=32,
    compress_ratio=4,
    token_topk=2048,
    cache_dtype=torch.bfloat16,
    q_dtype=torch.bfloat16,
    # K and V are the two role planes of one [pages, 2, kv, tpb, D] pool.
    cache_layout="pool_planes",
    # q is the first 24 heads of the packed [T, 24 + 2 + 2, 256] QKV buffer.
    q_layout="qkv_slice",
    request_dtype=torch.int32,
    # The engine's table at max_seq_len 10240: 320 pages per slot, -1 past each sequence.
    pages=320,
)


def _spec(segments, slots=32, **overrides) -> dict:
    """`segments` is `(first position, rows)` per request, in row order."""
    return {**_CHECKPOINT, "segments": tuple(segments), "slots": slots, **overrides}


def _decodes(count, rows_each=1, first=8200):
    return [(first + (37 * g) % 1000, rows_each) for g in range(count)]


class QsaSparseGqaRowtile(OpWrapper):
    """Sparse GQA over the selected tokens of an HND paged K/V pool, for a
    launch that carries the prefill pair (`query_positions`, `compress_ratio`).

    For row `r`, query head `h`, KV head `h // (Hq // Hkv)`, over the columns
    `j < bound(r)` of `selected_tokens[r]` that name a resident token::

        t     = selected_tokens[r, j]                      # logical position
        page  = block_table[request_indices[r], t // tokens_per_block]
        s_j   = (q[r, h] . k_cache[page, kv, t % tpb]) * softmax_scale
        out[r, h] = sum_j softmax(s)_j * v_cache[page, kv, t % tpb]

    `bound(r)` is the per-row kernel's prefill bound -- `min(visible // cr,
    block_topk) * cr + visible % cr` columns with `visible = query_positions[r]
    + 1`, rounded up to 64 -- so a row reads exactly the columns
    `qsa_paged_sparse_gqa` reads on a context launch. Negative indices, pages
    past the table, unmapped or out-of-pool pages and foreign requests
    contribute nothing; a row left with nothing returns zeros. Returns a
    fresh, contiguous `[rows, Hq, D]` tensor of `q.dtype`.

    Six launches. A bitmap pass: one bit per selected logical token per row.
    A plan per group of 10 consecutive rows of one request, in three passes
    over (group, 32 bitmap words) programs: the union of the rows' selected
    tokens whose page is mapped (a page lookup per word's page, not per
    token) and its count per chunk; a per-group scan of those counts (list
    length and tiles); the union listed in logical order as physical cache
    slots, and each row's bitmap re-indexed onto that list (a per-word
    parallel bit extract ORed into place). Every group of one request goes to
    the row-tile pass, however long its list: its list is never longer than
    its rows' own columns combined, and a listed tile costs no more than a
    per-row tile. A group whose rows span requests joins the lone
    list. A lone-row pass (256 programs
    per KV head striding the list) serves listed rows over their own columns,
    as the per-row kernel does. The row-tile pass is persistent (one program
    per SM drawing (group, KV head) items from a ticket counter, the plan's
    last groups first); per item it loads each listed tile's K/V once for the
    120 (row, head) pairs and masks each row to its own re-indexed bits, and
    one item's epilogue overlaps the next item's first MMAs. It is launched
    programmatically dependent on the lone pass, whose rows are disjoint, so
    the two overlap. That pass is `qsa_rowtile_attention_cute` (tcgen05 MMAs,
    S / P / O in tensor memory, a cp.async gather of the K/V rows, a TMA store
    of O), so the entry serves SM103/SM107, bf16 q and K/V and D = 256.

    Fusion boundary: as `qsa_paged_sparse_gqa` -- the block-table gather,
    scale, online softmax and P.V are inside; deciding what to attend to,
    appending K/V and q's projection, norm, RoPE and gate are not.
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="con 1 prefill: 8192 rows of one request from 0, across the budget",
            spec=_spec([(0, 8192)]),
        ),
        Cell(
            why="sparse union: 4096 rows from 4096 ranking one score vector",
            spec=_spec([(4096, 4096)], shared_scores=True),
        ),
        Cell(
            why="con 128 mixed: 3 chunks (16240 rows) + 52 decodes on the lone pass",
            spec=_spec([(0, 8192), (2192, 6000), (6144, 2048)] + _decodes(52), slots=128),
        ),
    )

    note = """
    Metadata consumed: none -- every input is an argument, the same arguments
    `qsa_paged_sparse_gqa` takes, with the prefill pair required. What the
    target passes: `qsa_block_table` (physical page ids), the expansion's
    `-1`-padded logical selections, the layer pool's K/V role planes, and the
    logical positions with the checkpoint's compress ratio.

    Preconditions (neither is checkable without reading the contents):
      - Within the bound, a row names each token at most once. The row-tile
        pass attends to the *set* of tokens a row names; the per-row kernel
        attends to every column, so a repeated index would weigh twice there
        and once here. QSA's top-k + expansion never repeats one (distinct
        blocks, and a tail outside every complete block): measured zero
        repeats on four layers of the target's own 8192-token prefill.
        Rows served by the lone-row pass keep per-column semantics.
      - As for the per-row kernel: each row is prefix-packed with exactly the
        bound's count of valid entries; entries past the 64-rounded bound
        are ignored.

    Work: a row-tile group walks its packed list, so its MMA work grows
    with the union of its rows' selections rather than with the group's
    highest position. On the target's own selections (8192-token prefill,
    layers 0/3/6/11) that union is 13-32% shorter than every 64-token tile up
    to the highest token, and the walk loads ~5x fewer K/V tiles than the
    per-row kernel. Measured on GB300 (eager, whole call) at 8192 context
    rows of real selections: 1544-1565 us on layers 0-6 and 1274 us on layer
    11, against 1711-1715 us for a walk of every tile up to the highest token
    and 2953 us for `qsa_paged_sparse_gqa`. Uniformly random selections
    leave almost no gap in the union, and the call costs what the full walk
    does (16292-row mixed step: 3859 vs 3836 us). Below a few hundred rows
    it is slower than the per-row kernel (generation-only launches 1.4-2x);
    the target's served context launches are thousands of rows. The tensor-core
    row-tile pass alone, on six dumped 16384-row context launches of the
    target (GB300, layers 0-5 of one step): 581-775 us.

    Compiled once per (group size, rows per tile, tokens per block, PDL):
    nothing in the row-tile pass's compile key depends on the row count or
    the plan.

    Scratch per call: the bitmap, `rows x ceil(table_width * tpb / 64)` int64
    words (21 MB at 16384 rows and 320 pages), and per group its union over
    as many words (2 MB); the re-indexed bitmaps, `rows x ceil(10 x
    selection width / 64)` int64 words (42 MB at 16384 rows), and the slot
    lists, `ceil(rows / 10) x` 64 times that many int32 slots (27 MB); the
    per-chunk counts, the plan and the lone list. Calls allocate,
    so capture in a CUDA graph is not certified; this entry serves the
    prefill path, which runs eager. Results are deterministic: the bitmap
    OR, the re-indexed bitmap OR and the lone list order do not change any
    row's arithmetic.

    Not certified: int64 request indices or positions; rows whose selection
    resolves no token (all padding, a foreign request, unmapped pages);
    `rows == 0`.
    """

    def __call__(
        self,
        *,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        query_positions: torch.Tensor,
        compress_ratio: int,
    ) -> torch.Tensor:
        return qsa_rowtile_sparse_gqa(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            selected_tokens=selected_tokens,
            request_indices=request_indices,
            tokens_per_block=tokens_per_block,
            softmax_scale=softmax_scale,
            query_positions=query_positions,
            compress_ratio=compress_ratio,
        )

    def reference(
        self,
        *,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        query_positions: torch.Tensor,
        compress_ratio: int,
    ) -> torch.Tensor:
        """The reference `qsa_paged_sparse_gqa` certifies against: fp32 sparse
        GQA over every resident selected token, rounded once. The prefill pair
        is ignored, as there: on a prefix-packed selection the bound reads
        exactly the valid entries."""
        return _per_row_entry.reference(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            selected_tokens=selected_tokens,
            request_indices=request_indices,
            tokens_per_block=tokens_per_block,
            softmax_scale=softmax_scale,
            query_positions=query_positions,
            compress_ratio=compress_ratio,
        )


qsa_sparse_gqa_rowtile = QsaSparseGqaRowtile()
