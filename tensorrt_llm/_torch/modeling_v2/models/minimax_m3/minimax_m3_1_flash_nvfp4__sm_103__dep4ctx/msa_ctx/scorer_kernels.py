# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): generates edited copies of the packaged Q8KV8 prefill scorer and subclasses its plan builder;
# the packaged kernels cannot be edited.
"""Kernels of the prefill context scorer: head-major and top-k scorer copies, the top-k plan builder and the merge.

* Head-major scorer: the score store writes [heads, pages, tokens] so the indexer's select reads it directly.
* Top-k scorer: each worker group keeps its row's 16 best pages in registers and stores them at task end; :func:`merge`
  then picks each row's 16 best plus the local page, in ascending page order, -1 after the last.

The result matches the select bit for bit. The select orders by the float's ordered key (ties to the smaller page) and
forces the local page in with 1e29. Here the key is a signed int32 `hi` (ordered key with the top bit flipped), so
(hi, page) compared as one int64 is the select's order. Requires init_blocks 0, local_blocks 1 and one index head per
KV head.

The top-k plan uses one chunk length per step, ceil(max pages / chunks), so a row has at most 2 x chunks lists; list
`c * 2 + group` is worker group `group` of the task starting at page `c * chunk`. :func:`choose_chunks` picks the chunk
count with the least modelled time.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import triton
import triton.language as tl

from .private_files import private_directory, write_private_file

__all__ = [
    "CHUNK_CHOICES",
    "GROUPS",
    "LIST_WORDS",
    "TOPK",
    "choose_chunks",
    "chunk_pages",
    "head_major_class",
    "merge",
    "topk_class",
    "topk_plan_build_class",
]

TOPK = 16
# A list is TOPK (page, hi) int32 pairs.
LIST_WORDS = 2 * TOPK
# Worker groups per task (the scorer's score_worker_groups).
GROUPS = 2
CHUNK_CHOICES = (1, 2, 4)
# `hi` of an empty slot, and the first `hi` at or past -inf (never picked).
EMPTY_HI = 0x7FFFFFFF
INVALID_HI = 0x7F800000
# Uncapped chunk passed to the plan builder; the launch caps it to the step's chunk.
_UNCAPPED_CHUNK = 1 << 20


def ordered_hi(x: float) -> int:
    """Return `hi` of a float32 as a signed int32; smaller is better."""
    bits = struct.unpack("<i", struct.pack("<f", x))[0]
    return bits & 0x7FFFFFFF if bits < 0 else -1 - bits


# Score with which the select forces the local page in.
LOCAL_HI = ordered_hi(1.0e29)

# Packaged score store and its head-major replacement; Q rows are token * num_heads + head.
_STORE_OLD = "                                mScores[q_global, logical_page] = block_max\n"
_STORE_HEAD_MAJOR = (
    "                                mScores[q_global % num_heads, logical_page, q_global // num_heads] = "
    "block_max\n"
)

# Anchored edits of the packaged scorer into the top-k scorer.
_TOPK_EDITS = (
    # The launch takes the chunk length.
    (
        "        mTaskCounts: cute.Tensor,\n"
        "        num_heads: cutlass.Int32,\n"
        "        stream: cuda.CUstream = None,\n"
        "    ):\n",
        "        mTaskCounts: cute.Tensor,\n"
        "        num_heads: cutlass.Int32,\n"
        "        topk_chunk: cutlass.Int32,\n"
        "        stream: cuda.CUstream = None,\n"
        "    ):\n",
    ),
    (
        "            mTaskCounts,\n"
        "            num_heads,\n"
        "        )\n"
        "        grid = (self.num_persistent_clusters * self.cta_group_size, 1, 1)\n",
        "            mTaskCounts,\n"
        "            num_heads,\n"
        "            topk_chunk,\n"
        "        )\n"
        "        grid = (self.num_persistent_clusters * self.cta_group_size, 1, 1)\n",
    ),
    (
        "        mTaskCounts: cute.Tensor,\n"
        "        num_heads: cutlass.Int32,\n"
        "    ) -> None:\n"
        "        tidx, _, _ = cute.arch.thread_idx()\n",
        "        mTaskCounts: cute.Tensor,\n"
        "        num_heads: cutlass.Int32,\n"
        "        topk_chunk: cutlass.Int32,\n"
        "    ) -> None:\n"
        "        tidx, _, _ = cute.arch.thread_idx()\n",
    ),
    # Per-thread registers for its row's 16 best pages of the current task.
    (
        "                if tile_worker_idx == cutlass.Int32(1):\n"
        "                    acc_consumer_state.advance()\n"
        "                tile_base = cutlass.Int32(0)\n",
        "                if tile_worker_idx == cutlass.Int32(1):\n"
        "                    acc_consumer_state.advance()\n"
        "                tile_base = cutlass.Int32(0)\n"
        "                topk_hi = cute.make_rmem_tensor((16,), cutlass.Int32)\n"
        "                topk_page = cute.make_rmem_tensor((16,), cutlass.Int32)\n",
    ),
    (
        "                        worker_tiles = (\n"
        "                            page_count\n"
        "                            + cutlass.Int32(1)\n"
        "                            - local_start\n"
        "                        ) // cutlass.Int32(self.score_worker_groups)\n",
        "                        worker_tiles = (\n"
        "                            page_count\n"
        "                            + cutlass.Int32(1)\n"
        "                            - local_start\n"
        "                        ) // cutlass.Int32(self.score_worker_groups)\n"
        "                        for topk_slot in cutlass.range_constexpr(16):\n"
        f"                            topk_hi[topk_slot] = cutlass.Int32({EMPTY_HI})\n"
        "                            topk_page[topk_slot] = cutlass.Int32(-1)\n",
    ),
    # Rank each page maximum instead of storing it.
    (
        _STORE_OLD,
        "                                self._topk_insert(topk_hi, topk_page, block_max, logical_page)\n",
    ),
    # Store the task's list once, at its end.
    (
        "                            acc_consumer_state.advance()\n"
        "                            acc_consumer_state.advance()\n"
        "                        tile_base += page_count\n",
        "                            acc_consumer_state.advance()\n"
        "                            acc_consumer_state.advance()\n"
        "                        if q_valid:\n"
        "                            topk_base = (\n"
        "                                page_begin // topk_chunk * cutlass.Int32(self.score_worker_groups)\n"
        "                                + tile_worker_idx\n"
        f"                            ) * cutlass.Int32({LIST_WORDS})\n"
        "                            for topk_slot in cutlass.range_constexpr(16):\n"
        "                                mScores[q_global, topk_base + 2 * topk_slot] = topk_page[topk_slot]\n"
        "                                mScores[q_global, topk_base + 2 * topk_slot + 1] = topk_hi[topk_slot]\n"
        "                        tile_base += page_count\n",
    ),
    # The insertion method.
    (
        "    @cute.kernel\n    def kernel(\n",
        "    @cute.jit\n"
        "    def _topk_insert(\n"
        "        self,\n"
        "        topk_hi: cute.Tensor,\n"
        "        topk_page: cute.Tensor,\n"
        "        block_max: cutlass.Float32,\n"
        "        page: cutlass.Int32,\n"
        "    ):\n"
        '        """Insert (page, block_max) into a list ordered by (hi, page), keeping its 16 best. hi is the\n'
        "        select's ordered key of the float bits with its top bit flipped (bits < 0: bits & 0x7FFFFFFF;\n"
        "        else -1 - bits), so a smaller hi is a higher score. Pages arrive in ascending order: a tie keeps\n"
        '        the listed (smaller) page. Keys at or past -inf are never listed."""\n'
        "        bits = block_max.bitcast(cutlass.Int32)\n"
        "        hi = cutlass.Int32(\n"
        "            cutlass.select_(\n"
        "                bits < cutlass.Int32(0),\n"
        "                bits & cutlass.Int32(0x7FFFFFFF),\n"
        "                cutlass.Int32(-1) - bits,\n"
        "            )\n"
        "        )\n"
        f"        if hi < cutlass.Int32({INVALID_HI}):\n"
        "            if hi < topk_hi[15]:\n"
        "                for slot in cutlass.range_constexpr(15, 0, -1):\n"
        "                    shift = topk_hi[slot - 1] > hi\n"
        "                    place = topk_hi[slot] > hi\n"
        "                    topk_hi[slot] = cutlass.Int32(\n"
        "                        cutlass.select_(\n"
        "                            shift, topk_hi[slot - 1], cutlass.select_(place, hi, topk_hi[slot])\n"
        "                        )\n"
        "                    )\n"
        "                    topk_page[slot] = cutlass.Int32(\n"
        "                        cutlass.select_(\n"
        "                            shift, topk_page[slot - 1], cutlass.select_(place, page, topk_page[slot])\n"
        "                        )\n"
        "                    )\n"
        "                place = topk_hi[0] > hi\n"
        "                topk_hi[0] = cutlass.Int32(cutlass.select_(place, hi, topk_hi[0]))\n"
        "                topk_page[0] = cutlass.Int32(cutlass.select_(place, page, topk_page[0]))\n"
        "\n"
        "    @cute.kernel\n    def kernel(\n",
    ),
)


def _edit(src: str, edits) -> str:
    """Apply every (old, new) edit to `src`, raising unless each anchor occurs exactly once."""
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(
                f"the packaged Q8KV8 prefill scorer moved ({old.strip()[:60]!r} found {src.count(old)} times)"
            )
        src = src.replace(old, new)
    return src


_PACKAGED_CLASS = "Q8KV8PrefillIndexerSm100"
_HEAD_MAJOR_CLASS = "Q8KV8PrefillHeadMajorScorer"
_TOPK_CLASS = "Q8KV8PrefillTopkScorer"


def _renamed(class_name: str):
    """Edits that rename the packaged scorer class to `class_name`."""
    return (
        (f"class {_PACKAGED_CLASS}:\n", f"class {class_name}:\n"),
        (f'__all__ = ["{_PACKAGED_CLASS}"]', f'__all__ = ["{class_name}"]'),
    )


def head_major_source(src: str) -> str:
    """Return the head-major scorer source."""
    return _edit(src, ((_STORE_OLD, _STORE_HEAD_MAJOR), *_renamed(_HEAD_MAJOR_CLASS)))


def topk_source(src: str) -> str:
    """Return the top-k scorer source."""
    return _edit(src, (*_TOPK_EDITS, *_renamed(_TOPK_CLASS)))


def _load_variant(tag: str, src: str, class_name: str):
    """Write `src` to a private file keyed by its hash and load its `class_name` class."""
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    path = private_directory("msa_ctx_scorer") / f"q8kv8_indexer_prefill_{tag}_{digest}.py"
    write_private_file(path, src)
    name = f"msa_ctx_q8kv8_indexer_prefill_{tag}_{digest}"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    cls = getattr(module, class_name)
    cls.kernel.set_name_prefix(cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False)
    return cls


def install_packaged_shim() -> None:
    """Install the family's CuTe DSL name shim; call it before importing the packaged scorer modules."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
        install_msa_cutlass_compatibility,
    )

    install_msa_cutlass_compatibility()


def _packaged_source() -> str:
    install_packaged_shim()
    from fmha_sm100_q8kv8.src.sm100 import q8kv8_indexer_prefill

    return Path(q8kv8_indexer_prefill.__file__).read_text(encoding="utf-8")


@functools.lru_cache(maxsize=1)
def head_major_class():
    """Return the head-major scorer class."""
    return _load_variant("hm", head_major_source(_packaged_source()), _HEAD_MAJOR_CLASS)


@functools.lru_cache(maxsize=1)
def topk_class():
    """Return the top-k scorer class."""
    return _load_variant("topk", topk_source(_packaged_source()), _TOPK_CLASS)


@functools.lru_cache(maxsize=1)
def topk_plan_build_class():
    """Return the packaged plan builder with one chunk length per step and whole-chunk cost buckets."""
    import cutlass
    import cutlass.cute as cute

    install_packaged_shim()
    from fmha_sm100_q8kv8.src.sm100.q8kv8_indexer_prefill_plan import Q8KV8PrefillIndexerPlanBuild

    class TopkPlanBuild(Q8KV8PrefillIndexerPlanBuild):
        split_page_chunk = _UNCAPPED_CHUNK
        large_page_chunk = _UNCAPPED_CHUNK

        @cute.jit
        def _cost_bucket(
            self,
            q_rows: cutlass.Int32,
            page_count: cutlass.Int32,
        ) -> cutlass.Int32:
            # Buckets 2x apart from 2^13 to 2^19 row-pages; the longest bucket is walked first.
            work = q_rows * page_count
            bucket = cutlass.Int32(0)
            if work > cutlass.Int32(1 << 13):
                bucket = cutlass.Int32(1)
            if work > cutlass.Int32(1 << 14):
                bucket = cutlass.Int32(2)
            if work > cutlass.Int32(1 << 15):
                bucket = cutlass.Int32(3)
            if work > cutlass.Int32(1 << 16):
                bucket = cutlass.Int32(4)
            if work > cutlass.Int32(1 << 17):
                bucket = cutlass.Int32(5)
            if work > cutlass.Int32(1 << 18):
                bucket = cutlass.Int32(6)
            if work > cutlass.Int32(1 << 19):
                bucket = cutlass.Int32(7)
            return bucket

    return TopkPlanBuild


def chunk_pages(max_pages: int, chunks: int) -> int:
    """Return ceil(max_pages / chunks), at least 1."""
    return max(1, -(-int(max_pages) // int(chunks)))


# Chunk cost model: a task costs (page tiles + _TASK_PAGES) * _PAGE_US, and the merge _MERGE_US_PER_ROW[chunks] per
# row. _BUCKET_LOG2 bounds the cost buckets in row-pages.
_BUCKET_LOG2 = (13, 19)
_TASK_PAGES = 128.0
_PAGE_US = 0.184
_MERGE_US_PER_ROW = {1: 0.29e-3, 2: 0.74e-3, 4: 1.94e-3}


def step_tasks(qo, kv, heads: int, chunk: int, page: int = 128, q_tile: int = 256):
    """Return (page_count, bucket) of every top-k plan task in Q tile order, as the plan builder makes them."""
    qo = np.asarray(qo, dtype=np.int64)
    kv = np.asarray(kv, dtype=np.int64)
    seq_rows = qo * heads
    tiles = -(-seq_rows // q_tile)
    req = np.repeat(np.arange(qo.shape[0]), tiles)
    first = np.repeat(np.cumsum(tiles) - tiles, tiles)
    begin = (np.arange(int(tiles.sum())) - first) * q_tile
    q_rows = np.minimum(q_tile, seq_rows[req] - begin)
    num_pages = (kv[req] - qo[req] + (begin + q_rows - 1) // heads) // page
    live = num_pages > 0
    q_rows, num_pages = q_rows[live], num_pages[live]
    pc = np.minimum(chunk, num_pages)
    n = -(-num_pages // pc)
    task_tile = np.repeat(np.arange(num_pages.shape[0]), n)
    k = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    pages = np.minimum(pc[task_tile], num_pages[task_tile] - k * pc[task_tile])
    work = q_rows[task_tile] * pages
    thresholds = np.left_shift(1, np.arange(_BUCKET_LOG2[0], _BUCKET_LOG2[1] + 1, dtype=np.int64))
    bucket = np.searchsorted(thresholds, work, side="left")
    return pages, bucket


def modelled_us(qo, kv, heads: int, chunks: int, clusters: int) -> float:
    """Return the modelled scorer and merge time: the busiest cluster of the bucket walk plus the merge."""
    max_pages = int(((np.asarray(kv, dtype=np.int64) + 127) // 128).max())
    pages, bucket = step_tasks(qo, kv, heads, chunk_pages(max_pages, chunks))
    load = np.zeros(clusters, dtype=np.float64)
    base = 0
    for b in range(7, -1, -1):
        sel = bucket == b
        cnt = int(sel.sum())
        if cnt:
            load += np.bincount(
                (np.arange(cnt) + base) % clusters,
                weights=pages[sel] + _TASK_PAGES,
                minlength=clusters,
            )
            base = (base + cnt) % clusters
    rows = int(np.asarray(qo, dtype=np.int64).sum()) * heads
    return float(load.max()) * _PAGE_US + rows * _MERGE_US_PER_ROW[chunks]


def choose_chunks(qo, kv, heads: int, clusters: int) -> int:
    """Return the CHUNK_CHOICES entry with the least modelled time, ties to fewer chunks."""
    return min((modelled_us(qo, kv, heads, c, clusters), c) for c in CHUNK_CHOICES)[1]


@triton.jit
def topk_merge_kernel(
    part_ptr,
    nvb_ptr,
    out_ptr,
    total_rows,
    heads,
    chunk,
    part_stride,
    out_stride_t,
    out_stride_h,
    local_hi,
    LISTS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Merge BLOCK rows (row = token * heads + head) into their 16 best pages, ascending, -1 after the last."""
    W: tl.constexpr = LISTS_PAD * 16
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < total_rows
    tok = rows // heads
    head = rows - tok * heads
    nvb = tl.load(nvb_ptr + tok, mask=live, other=0)
    scored = tl.maximum(nvb - 1, 0)
    lists = 2 * ((scored + chunk - 1) // chunk)
    col = tl.arange(0, W)
    lst = col // 16
    m = live[:, None] & (lst[None, :] < lists[:, None])
    addr = (
        part_ptr + rows[:, None].to(tl.int64) * part_stride + (lst * 32 + 2 * (col % 16))[None, :]
    )
    page = tl.load(addr, mask=m, other=-1)
    hi = tl.load(addr + 1, mask=m, other=0x7FFFFFFF)
    comp = (hi.to(tl.int64) << 32) | page.to(tl.uint32).to(tl.int64)
    comp = tl.sort(comp, dim=1)
    first = col[None, :] < 16
    local = (tl.full([BLOCK], local_hi, tl.int64) << 32) | scored.to(tl.int64)
    rank = tl.sum(((comp < local[:, None]) & first).to(tl.int32), axis=1)
    take_local = (nvb >= 1) & (rank < 16)
    last = col[None, :] == 15
    keep = first & ((comp >> 32) < 0x7F800000) & ~(take_local[:, None] & last)
    pages = tl.where(keep, comp.to(tl.int32), 0x7FFFFFFF)
    pages = tl.where(take_local[:, None] & last, scored[:, None], pages)
    pages = tl.sort(pages, dim=1)
    pages = tl.where(pages == 0x7FFFFFFF, -1, pages)
    dst = (
        out_ptr
        + tok[:, None].to(tl.int64) * out_stride_t
        + head[:, None].to(tl.int64) * out_stride_h
        + col[None, :]
    )
    tl.store(dst, pages, mask=live[:, None] & first)


def merge(partial, n_valid_blocks, out, *, heads: int, chunk: int) -> None:
    """Write out[t, h, :], the 16 best pages over row t * heads + h's lists in `partial` and its local page.

    `n_valid_blocks` is contiguous int32, one per token.
    """
    rows = int(partial.shape[0])
    lists_pad = int(partial.shape[1]) // LIST_WORDS
    block = max(1, 2048 // (lists_pad * 16))
    topk_merge_kernel[(-(-rows // block),)](
        partial,
        n_valid_blocks,
        out,
        rows,
        heads,
        chunk,
        partial.stride(0),
        out.stride(0),
        out.stride(1),
        LOCAL_HI,
        LISTS_PAD=lists_pad,
        BLOCK=block,
        num_warps=4,
    )
