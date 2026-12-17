# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 index-K cache (``indexer_kv_dtype="nvfp4"``): the writer, the prefill gather and the page remap.

A page is the Q8KV4 decode indexer's packed layout: 8192 bytes of E2M1 codes (token ``t`` at ``t * 64``, low nibble
= even element) then 1024 bytes of E4M3 16-element scales (``8192 + t * 8 + g``), no global scale; 72 bytes per
token instead of FP8's 128. The kernels are the family's native ops for sm_107 (C++ / CUDA, ``torch.ops.m31idxk``):

* ``write``: the unit-scale NVFP4 quantization of vLLM's fused index-K writer, from E4M3 or bf16 rows, into the
  token's slot; slots < 0 are skipped.
* ``gather_fp8``: each page's elements as ``E4M3_RN_satfinite(e2m1 * scale)`` into contiguous FP8 pages, so the
  FP8 index scorers (the fmha_sm100 proxy pass and the CuTe DSL scorer) run unchanged on the gathered copy, as
  vLLM's NVFP4 prefill indexer does.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.m31_switches import m31_disabled
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

PAGE = 128
DIM = 128
BYTES_PER_TOKEN = DIM // 2 + DIM // 16  # 72
PAGE_BYTES = PAGE * BYTES_PER_TOKEN  # 9216

_STATE = {"loaded": False, "counts": {}}
# Default ON; the kill restores the original pageable offset copy for item pricing.
_COMPACT_NOSYNC = not m31_disabled("NVFP4_COMPACT_NOSYNC")
# Default ON; the kill restores the reader's hpr layout (rows contiguous) for item pricing.
_NATIVE_LAYOUT = not m31_disabled("DEP_IDXK_NATIVE_LAYOUT")
# IDX-PDL: pages of each reader CTA's range the decode reader L2-prefetches before its PDL wait (0 = off). A target
# opts in once, before its first forward (set_decode_prewait_prefetch).
_DECODE_PREWAIT_PREFETCH = 0
# DEP_IDXQ_FOLD: the decode step's fold armed for the next score_decode_rows call (arm_decode_fold).
_DECODE_FOLD = None
# Decode top-k on a full edge: after a forked fold
# read, the decode top-k launches on a full edge instead of a programmatic one. The reader is persistent and fills
# every SM, so whichever grid is pending at its tail takes the freed slots first: a PDL top-k (pending from the
# reader's start) took them and the side-stream producer, whose join gates the attention main kernel, ran beside it
# stretched (5.0 vs 3.2 us); on a full edge the producer takes the tail and the top-k follows. Same kernels and
# inputs: exact. Chain MB (DEP decode layer, 178K contexts) per layer: -1.9..-2.9 us at 80 rows, -1.8..-2.0 at 64,
# -0.5 at 32, +1.0 at 16 (the small producer no longer binds), hence from DEP_TOPK_FULL_EDGE_MIN_ROWS query rows
# on. Not after a read that released its dependents early (early trigger below), whose producer is already resident
# when the reader ends.
DEP_TOPK_FULL_EDGE_MIN_ROWS = 32
# Request-aligned split (with the index-q fold): for steps of two or more requests the decode workspace carries a CTA
# page-range table (request_split_table) and the fold reader reads its CTA's range from it, so no CTA spans two
# requests. A CTA spanning a request boundary folds two requests' index-q and sets the reader's span: at two and three
# requests it cost 0.6-2.0 us per layer. Chain MB (DEP decode layer, 178K contexts, random request boundaries): -0.77
# us/layer at two requests, -0.43 at three, -0.57 at six, -0.51 at nine; a one-request step keeps the ceil split. Same
# pages and per-page code: exact. Late-CTA skew (with the request-aligned split): the fold reader (one wave of 3 CTAs
# per SM) is launched by PDL while the QKV GEMM still runs, and the last CTAs the block scheduler dispatches become
# resident only when the GEMM ends: they fold index-q and land their first page ~1-1.8 us after the others and, with an
# equal page share, set the reader's end. For a step of B requests the table weighs its last late_ctas CTAs weight / 64
# of an early CTA (request ownership and page shares by cumulative weight, request_split_table); IDX_LATE_SKEW_TABLE
# maps B -> (late_ctas, weight) (stamped on a DEP decode layer chain at 178K contexts: 29-46 / 84-90 / 119-131 late CTAs
# at 2 / 3 / 4 requests); other request counts keep equal shares. Same pages, same per-page code: exact. Chain MB (DEP
# decode layer, 178K contexts, real neighbours, two nodes) per layer at 2 / 3 / 4 requests: -0.96 / -0.82 / -0.38 us and
# -1.02 / -0.61 / -0.23 us.
IDX_LATE_SKEW_TABLE = {2: (38, 26), 3: (87, 35), 4: (125, 35)}
_LATE_SKEW_EARLY_WEIGHT = 64
# Third-wave shares: for a step of B requests without an IDX_LATE_SKEW_TABLE entry, the fold reader's third wave of CTAs
# (the last grid / 3, which the block scheduler makes resident last) takes weight / 64 of an early CTA's pages;
# IDX_PEER_WAVE_TABLE lists B -> weight. Chain MB (DEP decode layer, 178K contexts, served fold config, two GPUs) per
# layer vs equal shares: 5 requests -0.39 / -0.24 us, 6 requests -0.56 / -0.83, 7 requests -0.68 / -0.96, 8 requests
# -0.70 / -1.00. Same pages, same per-page code: exact.
IDX_PEER_WAVE_TABLE = {5: 52, 6: 59, 7: 56, 8: 52}
# Armed by the DEP target with the index-q fold (set_request_split): only the fold reader reads the table.
_REQUEST_SPLIT_ARMED = False
# Prestage (one-, three- and four-request steps): a fold read of the workspace an earlier fold read used runs the
# reader's page loads and dequantization of its first raw stages, and its score warps' segment-0 index-q operand loads,
# before the PDL wait while the QKV GEMM still runs (Q8KV4DecodeIndexerFoldSm100 prestage). Chain MB (DEP decode layer,
# 178K contexts): level 2 -0.64 us/layer at one request, flat at two to six on equal page shares (the kernel's end is
# set by the CTAs that become resident only at the GEMM's end). With IDX_LATE_SKEW those CTAs take fewer pages and the
# early CTAs' fill sets the end: level 2 on the skewed table, per layer vs the equal split (two GPUs), -1.01 / -1.03 us
# at three requests (skew alone -0.55 / -0.63) and -1.30 / -1.21 us at four (skew alone -0.46 / -0.34); at two requests
# no level beats the skew alone (level 2 -0.75 / -0.70 vs -0.95 / -0.96). Hence PRESTAGE_REQUESTS. What the reader reads
# before the wait (the schedule, the page table, the step's slots and the history pages) is final by then: the DEP
# decode layer forks the producer after every fold read and joins it before attention, so a later layer's reader starts
# only after the earlier read finished, and that read waited for everything the workspace build and the step inputs
# depend on. The first read of a freshly built workspace (the forward's first sparse layer) stays plain. Same bytes into
# the same stages, same index-q arithmetic: exact. The prestage level a gated read takes: 1 = page loads +
# dequantization before the wait, 2 = also the score warps' segment-0 index-q operands (positions, RoPE rows, norm
# weights), 3 = only the eight folding warps' segment-0 index-q operands (served page path).
PRESTAGE_LEVEL = 2
PRESTAGE_REQUESTS = frozenset((1, 3, 4))
# (device, data pointer, bytes) of the workspace the last fold read used; every workspace build clears it.
_PRESTAGE_LAST_WS = None
# Prestage under FlashInfer decode attention (once a target arms it): when the step's sparse attention runs FlashInfer's
# MSA decode program (the DEP target's DEP_MSA_FI, which arms the row window with arm_prestage_fi), a gated fold read of
# B requests takes the level PRESTAGE_FI_LEVELS[B] (level 0 = plain) when its B x 8 rows are in that window; other
# request counts keep the gate above. Under FI the attention after the select is shorter, so the reader's fill sits on
# the layer's critical path: chain MB (DEP decode layer, 178K contexts, real neighbours, FI form A, two GPUs) per layer
# vs the default gate: level 2 at two requests -0.10 / -0.22 us (plain there before; identical-arm null +0.06 / +0.10),
# level 3 instead of level 2 at four requests -0.27 / -0.41 us (null +0.05 / +0.06), level 2 stays best at three
# requests (other levels within the null). Under LC2 / OWN-T the default gate stays (level 2 lost to the plain read at
# two requests there). Same bytes, same index-q arithmetic: exact.
PRESTAGE_FI_LEVELS = {2: 2, 3: 2, 4: 3}
# (min_rows, max_rows) of the FI row window, set by arm_prestage_fi; None = not armed.
_PRESTAGE_FI_ROWS: Optional[Tuple[int, int]] = None
# L2 evict-first history pages (from IDX_EVICT_FIRST_MIN_REQUESTS requests): the fold reader's history-page TMA loads
# (packed words + block scales) carry the L2 EVICT_FIRST hint, as the FP8 sibling reader's K loads do. Each page is read
# once per step; at four requests (32 rows, 178K contexts) its lines otherwise displace what the layer's neighbours
# reuse. Chain MB (DEP decode layer, real neighbours, skewed table + prestage, cold replays, paired): -0.25 us/layer at
# four requests, flat at two and three. Same bytes into the same stages: exact.
IDX_EVICT_FIRST_MIN_REQUESTS = 4
# Most requests minimax_m3_sm107_request_split_table takes (kRequestSplitMaxBatch); more fall back to torch ops.
_REQUEST_SPLIT_OP_MAX_BATCH = 1024
# Whether the build's minimax_m3_sm107_request_split_table takes IDX_LATE_SKEW's weights (resolved on first use).
_REQUEST_SPLIT_OP_WEIGHTED: list = [None]
# Set by a forked fold read, taken by the decode top-k that follows it (take_topk_full_edge).
_TOPK_FULL_EDGE = False
# Early trigger: the fold reader of a decode step of IDX_EARLY_TRIGGER_MIN_ROWS..IDX_EARLY_TRIGGER_MAX_ROWS query rows
# releases its dependents right after its PDL wait. The decode select (PDL) and the producer forked after the reader
# (its launch follows the reader programmatically) then take the SM slots the reader's CTAs free as they end instead of
# launching at its tail: the producer, which attention joins, ends ~1 us earlier and the select starts as soon as the
# reader completes. Every dependent still waits for the reader grid before it reads what the reader writes, and the
# fold's scores do not depend on the producer's order. After an early-released read the decode select takes PDL at every
# row count (its full edge would undo the early launch). Same kernels and inputs: exact. Chain MB (DEP decode layer,
# 178K contexts, real neighbours) per layer at 8 / 16 / 24 / 32 / 40 / 48 / 64 rows: -1.31 / -1.10 / -0.75 / -1.37 /
# -1.33 / -0.76 / -0.88 us on one node, -0.41 / -1.19 / -1.64 / -1.29 / -0.81 at 16..48 on another.
IDX_EARLY_TRIGGER_MIN_ROWS = 8
IDX_EARLY_TRIGGER_MAX_ROWS = 64
# Decode top-k + OWN-T union (armed by the DEP target, arm_topk_union):
# after a forked fold read of at least DEP_TOPK_FULL_EDGE_MIN_ROWS rows the indexer does not launch the decode
# top-k; its operands wait (defer_decode_select) for the layer's OWN-T call, which runs the top-k and OWN-T's union as
# one launch straight after the reader (OWN-T's select op: the top-k's code, the same table, union and outputs).
_TOPK_UNION = False
# Set by a forked fold read, taken by the decode select that follows it (take_topk_union).
_FORKED_READ = False
# The deferred decode select (scores, n_valid_blocks, head-major table), until the layer's OWN-T call takes it.
_DEFERRED_SELECT: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None


def arm_prestage_fi(rows: Optional[Tuple[int, int]]) -> bool:
    """Arm IDX_PRESTAGE_FI for the decode steps whose query rows fall in ``rows`` = (min, max) (the attention's FI row
    window), or disarm it with None. Returns whether it is armed."""
    global _PRESTAGE_FI_ROWS
    _PRESTAGE_FI_ROWS = (int(rows[0]), int(rows[1])) if rows is not None else None
    return _PRESTAGE_FI_ROWS is not None


def prestage_level(batch: int, rows: int) -> int:
    """The IDX_PRESTAGE level a gated fold read of ``batch`` requests and ``rows`` query rows takes (0 = plain):
    IDX_PRESTAGE_FI's table inside an armed FI row window, else PRESTAGE_LEVEL for the counts in PRESTAGE_REQUESTS."""
    if _prestage_fi_takes(batch, rows):
        return PRESTAGE_FI_LEVELS[batch]
    return PRESTAGE_LEVEL if batch in PRESTAGE_REQUESTS else 0


def _prestage_fi_takes(batch: int, rows: int) -> bool:
    """Whether IDX_PRESTAGE_FI's table sets the level of a ``batch``-request, ``rows``-row read."""
    fi = _PRESTAGE_FI_ROWS
    return fi is not None and fi[0] <= rows <= fi[1] and batch in PRESTAGE_FI_LEVELS


def set_decode_prewait_prefetch(pages: int) -> None:
    """Have score_decode_rows' reader L2-prefetch the first ``pages`` (0..32) pages of every CTA's range before its
    PDL wait (exact: prefetch hints only). Process-wide; call it before the first forward."""
    global _DECODE_PREWAIT_PREFETCH
    pages = int(pages)
    if not 0 <= pages <= 32:
        raise ValueError(f"decode prewait prefetch pages must be in [0, 32], got {pages}")
    _DECODE_PREWAIT_PREFETCH = pages


def decode_prewait_prefetch() -> int:
    """Pages the decode reader prefetches before its PDL wait (set_decode_prewait_prefetch)."""
    return _DECODE_PREWAIT_PREFETCH


def _load() -> None:
    if _STATE["loaded"]:
        return
    ops = family_ops()
    if not (
        hasattr(ops, "m31idxk_nvfp4_idxk_write")
        and hasattr(ops, "m31idxk_nvfp4_idxk_write_from_sink")
        and hasattr(ops, "m31idxk_nvfp4_idxk_gather_fp8")
    ):
        raise RuntimeError(
            "MiniMax-M3 indexer_kv_dtype='nvfp4' needs the family's m31idxk_nvfp4_idxk_* kernels, which this build "
            "does not have; set sparse_attention_config.indexer_kv_dtype='fp8' to use FP8 index-K"
        )
    _STATE["loaded"] = True
    logger.info("[M3.1] NVFP4 index-K kernels loaded")


def _count(kind: str) -> None:
    counts = _STATE["counts"]
    counts[kind] = n = counts.get(kind, 0) + 1
    if n & (n - 1) == 0:
        logger.info(f"[M3.1] NVFP4 index-K {kind} taken n={n}")


def is_nvfp4_index_cache(cache: Optional[torch.Tensor]) -> bool:
    """Whether ``cache`` is an NVFP4 index-K view: [pages, 1, 128, 72] uint8 (or its NHD transpose)."""
    return (
        cache is not None
        and cache.dtype == torch.uint8
        and cache.dim() == 4
        and int(cache.shape[-1]) == BYTES_PER_TOKEN
    )


def page_view(cache: torch.Tensor) -> torch.Tensor:
    """The cache as [pages, 9216] bytes (each page contiguous, the page stride kept)."""
    return cache.as_strided((int(cache.shape[0]), PAGE_BYTES), (int(cache.stride(0)), 1))


def write(rows: torch.Tensor, out_cache_loc: torch.Tensor, cache: torch.Tensor) -> None:
    """Quantize index-K ``rows`` [T, 128] (E4M3 or bf16) into ``cache`` at ``out_cache_loc`` (slots < 0 skipped)."""
    _load()
    family_ops().m31idxk_nvfp4_idxk_write(rows, out_cache_loc, page_view(cache))
    if not torch.cuda.is_current_stream_capturing():
        _count("write")


def write_from_sink(
    sink: torch.Tensor, out_cache_loc: torch.Tensor, num_tokens: int, cache: torch.Tensor
) -> None:
    """Pack the first ``num_tokens`` slots of ``out_cache_loc`` into ``cache`` from the producer's FP8 ``sink``.

    ``sink`` [pages, 1, 128, 128] holds each token's E4M3 index-K at its slot (written by the fused producer); slots
    < 0 are skipped. Capture-safe (no host sync).
    """
    _load()
    family_ops().m31idxk_nvfp4_idxk_write_from_sink(
        sink, out_cache_loc, int(num_tokens), page_view(cache)
    )
    if not torch.cuda.is_current_stream_capturing():
        _count("write")


def gather_fp8(
    cache: torch.Tensor, page_ids: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Pages ``page_ids`` (int32, < 0 gives zeros) as contiguous FP8 [N, 1, 128, 128]."""
    _load()
    n = int(page_ids.shape[0])
    if out is None:
        out = torch.empty((n, 1, PAGE, DIM), dtype=torch.float8_e4m3fn, device=cache.device)
    family_ops().m31idxk_nvfp4_idxk_gather_fp8(page_view(cache), page_ids, out)
    if not torch.cuda.is_current_stream_capturing():
        _count("gather")
    return out


def compact_step_pages(
    block_table: torch.Tensor, kv_lens_cpu: torch.Tensor, rows: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The step's pages in the flattened page-table order and the tables that address the compact copy.

    Row ``r`` holds ``ceil(kv_lens_cpu[r] / 128)`` pages, ``block_table[r, :n_r]``; the flattened order is the one
    ``msa_kv_indices`` uses. Returns ``(page_ids [P] int32, kv_indices [P] int32 = 0..P-1, block_table [rows, cols]
    int32`` with row ``r`` = ``offset_r + 0..n_r-1``).
    """
    counts: List[int] = [-(-int(n) // PAGE) for n in kv_lens_cpu[:rows].tolist()]
    device = block_table.device
    parts = [block_table[r, :c] for r, c in enumerate(counts) if c > 0]
    page_ids = (
        torch.cat(parts).to(torch.int32)
        if parts
        else torch.empty((0,), dtype=torch.int32, device=device)
    )
    total = int(page_ids.shape[0])
    if _COMPACT_NOSYNC:
        # The row offsets go through pinned memory with a non-blocking copy: a pageable host-to-device copy synchronizes
        # the stream first, which in a breakable-graph replay made the host wait for all queued work at the first sparse
        # layer of every step with context rows (same values).
        starts: List[int] = [0] * rows
        for r in range(1, rows):
            starts[r] = starts[r - 1] + counts[r - 1]
        offsets = torch.tensor(starts, dtype=torch.int32)
        if device.type == "cuda":
            offsets = maybe_pin_memory(offsets).to(device, non_blocking=True)
        offsets = offsets.unsqueeze(1)
    else:
        offsets = torch.tensor(
            [sum(counts[:r]) for r in range(rows)], dtype=torch.int32, device=device
        ).unsqueeze(1)
    cols = max(1, max(counts) if counts else 1, int(block_table.shape[1]))
    table = offsets + torch.arange(cols, dtype=torch.int32, device=device).unsqueeze(0)
    table = torch.minimum(table, torch.full_like(table, max(total - 1, 0)))
    return page_ids, torch.arange(total, dtype=torch.int32, device=device), table


def late_skew(grid: int, batch: int) -> Tuple[int, int, int]:
    """IDX_LATE_SKEW's (late_first, early_weight, late_weight) for a ``batch``-request step on a ``grid``-CTA fold
    reader (IDX_PEER_WAVE_TABLE's third-wave weight where IDX_LATE_SKEW_TABLE has no entry); (grid, 1, 1) = equal
    shares."""
    late, weight = IDX_LATE_SKEW_TABLE.get(int(batch), (0, _LATE_SKEW_EARLY_WEIGHT))
    if not late and int(batch) in IDX_PEER_WAVE_TABLE:
        late, weight = grid // 3, IDX_PEER_WAVE_TABLE[int(batch)]
    if not 0 < late < grid or not 1 <= weight < _LATE_SKEW_EARLY_WEIGHT:
        return grid, 1, 1
    return grid - late, _LATE_SKEW_EARLY_WEIGHT, weight


def request_split_table(
    scheduler: torch.Tensor, grid: int, skew: Optional[Tuple[int, int, int]] = None
) -> torch.Tensor:
    """IDX_REQUEST_SPLIT: the fold reader's CTA page ranges for a step whose history-page prefix sums are
    ``scheduler`` (int32 [B + 1], scheduler[0] = 0) on ``grid`` CTAs, as int32 [grid + 1]: CTA w reads the pages
    [table[w], table[w + 1]). Request b owns the CTAs [floor(end_{b-1} * grid / T), floor(end_b * grid / T)) (T the
    total) and splits its pages evenly over them; a request too small for a CTA of its own rides on the next request's
    first CTA. So no CTA spans two requests unless one of them is that small. ``skew`` = (late_first, early_weight,
    late_weight) (IDX_LATE_SKEW, late_skew) weighs CTA w early_weight below late_first and late_weight from it on: CTA
    counts and page shares become cumulative weights cum(x); request b owns the CTAs [c(end_{b-1}), c(end_b)) with
    c(e) the CTA count whose cumulative weight is at most floor(e * cum(grid) / T), and CTA w of its request starts at
    start + floor((cum(w) - cum(c0)) * pages / (cum(c1) - cum(c0))); equal weights give the unweighted table. One
    launch of minimax_m3_sm107_request_split_table where the build has it, else the same integers from torch ops."""
    first, ew, lw = (grid, 1, 1) if skew is None else (int(skew[0]), int(skew[1]), int(skew[2]))
    op = (
        getattr(torch.ops.trtllm, "minimax_m3_sm107_request_split_table", None)
        if scheduler.is_cuda
        else None
    )
    if op is not None and int(scheduler.shape[0]) - 1 <= _REQUEST_SPLIT_OP_MAX_BATCH:
        table = torch.empty((grid + 1,), dtype=torch.int32, device=scheduler.device)
        if (first, ew, lw) == (grid, 1, 1):
            op(scheduler.contiguous(), grid, table)
            return table
        if _REQUEST_SPLIT_OP_WEIGHTED[0] is None:
            _REQUEST_SPLIT_OP_WEIGHTED[0] = "late_weight" in str(getattr(op, "default", op)._schema)
        if _REQUEST_SPLIT_OP_WEIGHTED[0]:
            op(scheduler.contiguous(), grid, table, first, ew, lw)
            return table
    ends = scheduler[1:].to(torch.int64)
    batch = int(ends.shape[0])
    total = ends[-1:]
    w = torch.arange(grid + 1, dtype=torch.int64, device=scheduler.device)

    def cum(x):
        return torch.where(x <= first, x * ew, first * ew + (x - first) * lw)

    y = torch.div(
        ends * (first * ew + (grid - first) * lw), total.clamp(min=1), rounding_mode="floor"
    )
    cta_end = torch.where(
        y <= first * ew,
        torch.div(y, ew, rounding_mode="floor"),
        first + torch.div(y - first * ew, lw, rounding_mode="floor"),
    )
    b = torch.searchsorted(cta_end, w, right=True)
    b_prev = (b - 1).clamp_(min=0)
    b_cur = b.clamp(max=batch - 1)
    has_prev = b > 0
    c0 = torch.where(has_prev, cta_end[b_prev], 0)
    start = torch.where(has_prev, ends[b_prev], 0)
    c1 = cta_end[b_cur]
    end = ends[b_cur]
    first_end = ends[torch.searchsorted(cta_end, c0, right=False).clamp_(max=batch - 1)]
    w0 = cum(c0)
    span = (cum(c1) - w0).clamp_(min=1)
    pages = (end - start).clamp_(min=0)
    table = start + torch.div((cum(w) - w0) * pages, span, rounding_mode="floor")
    table = torch.where(w == c0, torch.where(c0 == 0, 0, first_end), table)
    table[grid:] = total
    return table.to(torch.int32)


def set_request_split(on: bool) -> bool:
    """Arm IDX_REQUEST_SPLIT (process-wide, before the first forward; the DEP target arms it with the index-q fold);
    returns whether it is on."""
    global _REQUEST_SPLIT_ARMED
    _REQUEST_SPLIT_ARMED = bool(on)
    return _REQUEST_SPLIT_ARMED


def request_split_armed() -> bool:
    """Whether IDX_REQUEST_SPLIT is armed (set_request_split)."""
    return _REQUEST_SPLIT_ARMED


def request_split_grid(device: torch.device) -> Optional[int]:
    """The fold reader's grid for request_split_table (IDX_REQUEST_SPLIT), or None when the split is not armed."""
    if not _REQUEST_SPLIT_ARMED:
        return None
    from fmha_sm100_q8kv8 import q8_indexer_interface as qi
    from fmha_sm100_q8kv8.src.sm100 import q8kv4_indexer_decode as reader

    return qi._sm_count(device) * reader.REQUEST_SPLIT_CTAS_PER_SM


def decode_history_workspace(
    seq_lens: torch.Tensor, cols: int, grid: Optional[int] = None
) -> torch.Tensor:
    """The Q8KV4 reader's scheduler workspace: each request's history-page count (pages before its local one),
    prefix-summed (uint8 [(B + 1) * 4], int32 view). With ``grid`` and two or more requests the fold reader's CTA
    page-range table follows (request_split_table, grid + 1 int32 more; readers that do not use it read only the
    prefix sums). Depends on the step only."""
    global _PRESTAGE_LAST_WS
    # IDX_PRESTAGE: the next fold read is the first one of a fresh workspace.
    _PRESTAGE_LAST_WS = None
    batch = int(seq_lens.shape[0])
    table = grid + 1 if grid is not None and batch >= 2 else 0
    workspace = torch.empty(((batch + 1 + table) * 4,), dtype=torch.uint8, device=seq_lens.device)
    scheduler = workspace.view(torch.int32)
    builder = _HISTORY_BUILDER[0]
    if builder is not None and builder(
        seq_lens,
        cols,
        PAGE,
        scheduler,
        grid if table else 0,
        late_skew(grid, batch) if table else (0, 1, 1),
    ):
        return workspace
    history = torch.div(seq_lens - 1, PAGE, rounding_mode="floor").clamp_(min=0, max=cols)
    scheduler[:1].zero_()
    torch.cumsum(history, dim=0, out=scheduler[1 : batch + 1])
    if table:
        scheduler[batch + 1 :].copy_(
            request_split_table(scheduler[: batch + 1], grid, late_skew(grid, batch))
        )
    return workspace


#: A one-launch builder of decode_history_workspace's scheduler (set_history_builder), or None.
_HISTORY_BUILDER = [None]


def set_history_builder(builder) -> None:
    """Install ``builder(seq_lens, cols, page, scheduler, grid, skew) -> bool`` (process-wide, before the first
    forward): decode_history_workspace calls it first and keeps its torch ops when it returns False. The builder must
    write what the torch ops write (the prefix sums behind a zero and, with ``grid`` > 0, request_split_table's
    table after them). None removes it."""
    _HISTORY_BUILDER[0] = builder


_READERS = {}


class DecodeFold:
    """One sparse layer's DEP_IDXQ_FOLD on a pure-decode step (armed by the model around its indexer).

    score_decode_rows, when it finds a fold armed, scores the rows with score_decode_rows_fold on ``packed`` (the bf16
    projection) instead of the index-q it is handed and then forks ``side`` off the current stream. The model then
    launches ``producer()`` (q, K/V and the index-K pages; its index-q is not needed) on ``side`` after the top-k, so
    it runs beside the top-k, and joins ``side`` back before attention reads q and the caches (launch_producer)."""

    __slots__ = (
        "packed",
        "positions",
        "rotary_cos_sin",
        "index_q_norm_weight",
        "index_k_norm_weight",
        "eps",
        "out_cache_loc",
        "producer",
        "side",
        "forked",
        "result",
    )

    def __init__(
        self,
        packed,
        positions,
        rotary_cos_sin,
        index_q_norm_weight,
        index_k_norm_weight,
        eps,
        out_cache_loc,
        producer,
        side,
    ):
        self.packed = packed
        self.positions = positions
        self.rotary_cos_sin = rotary_cos_sin
        self.index_q_norm_weight = index_q_norm_weight
        self.index_k_norm_weight = index_k_norm_weight
        self.eps = eps
        self.out_cache_loc = out_cache_loc
        self.producer = producer
        self.side = side
        self.forked = False
        self.result = None

    def launch_producer(self):
        """Launch the producer on the side stream (after the forked read) and return its (q, index-q)."""
        if not self.forked:
            raise RuntimeError("DEP_IDXQ_FOLD: the decode reader did not take the armed fold")
        with torch.cuda.stream(self.side):
            self.result = self.producer()
        return self.result


def arm_decode_fold(fold: DecodeFold) -> None:
    """Hand ``fold`` to the next score_decode_rows call (one call; disarm_decode_fold clears it)."""
    global _DECODE_FOLD, _TOPK_FULL_EDGE
    if _DECODE_FOLD is not None:
        raise RuntimeError("DEP_IDXQ_FOLD: a fold is already armed")
    _DECODE_FOLD = fold
    _TOPK_FULL_EDGE = False


def early_trigger_rows(rows: int) -> bool:
    """Whether a fold read of ``rows`` query rows releases its dependents early (IDX_EARLY_TRIGGER)."""
    return IDX_EARLY_TRIGGER_MIN_ROWS <= int(rows) <= IDX_EARLY_TRIGGER_MAX_ROWS


def _mark_topk_full_edge(early: bool = False) -> None:
    global _TOPK_FULL_EDGE, _FORKED_READ
    _TOPK_FULL_EDGE = not early
    _FORKED_READ = True


def arm_topk_union(on: bool) -> None:
    """DEP_TOPK_UNION: defer the decode select after a forked fold read to the layer's OWN-T call (process-wide, before
    the first forward; the DEP target arms it when its decode hook runs OWN-T with the select op)."""
    global _TOPK_UNION
    _TOPK_UNION = bool(on)


def topk_union_armed() -> bool:
    """Whether DEP_TOPK_UNION is armed (arm_topk_union)."""
    return _TOPK_UNION


def take_topk_union(rows: int) -> bool:
    """Whether the decode select of ``rows`` query rows after this read is deferred to the layer's OWN-T call
    (DEP_TOPK_UNION armed, a forked fold read just ran and rows >= DEP_TOPK_FULL_EDGE_MIN_ROWS); clears the mark."""
    global _FORKED_READ
    forked, _FORKED_READ = _FORKED_READ, False
    return _TOPK_UNION and forked and int(rows) >= DEP_TOPK_FULL_EDGE_MIN_ROWS


def defer_decode_select(scores: torch.Tensor, n_valid: torch.Tensor, table: torch.Tensor) -> None:
    """Hold the decode select's operands (scores [heads, cols, rows], n_valid_blocks, the head-major table
    [heads, rows, 16] it writes) for the layer's OWN-T call (take_deferred_select)."""
    global _DEFERRED_SELECT
    if _DEFERRED_SELECT is not None:
        raise RuntimeError("DEP_TOPK_UNION: a deferred decode select is still pending")
    _DEFERRED_SELECT = (scores, n_valid, table)


def take_deferred_select(
    table: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """The deferred select whose table is ``table`` (the same contiguous head-major tensor), cleared; None when there
    is none. A pending select for another table is launched first (flush_deferred_select)."""
    global _DEFERRED_SELECT
    pending = _DEFERRED_SELECT
    if pending is None:
        return None
    held = pending[2]
    if (
        table.is_contiguous()
        and table.data_ptr() == held.data_ptr()
        and tuple(table.shape) == tuple(held.shape)
        and table.dtype == held.dtype
    ):
        _DEFERRED_SELECT = None
        return pending
    flush_deferred_select()
    return None


def launch_decode_select(scores: torch.Tensor, n_valid: torch.Tensor, table: torch.Tensor) -> None:
    """A deferred select's operands launched as the indexer would have (the DEP decode top-k on a full edge)."""
    from ...native import family_ops

    family_ops().minimax_m3_sm107_dep_vllm_topk(scores, n_valid, table.permute(1, 0, 2), False)


def flush_deferred_select() -> bool:
    """Launch a pending deferred select (launch_decode_select); returns whether one was pending."""
    global _DEFERRED_SELECT
    pending, _DEFERRED_SELECT = _DEFERRED_SELECT, None
    if pending is None:
        return False
    launch_decode_select(*pending)
    return True


def deferred_select_pending() -> bool:
    """Whether a deferred decode select waits for its OWN-T call."""
    return _DEFERRED_SELECT is not None


def take_topk_full_edge(rows: int) -> bool:
    """Whether the decode top-k of ``rows`` query rows after this read launches on a full edge (DEP_TOPK_FULL_EDGE: a
    forked fold read just ran and rows >= DEP_TOPK_FULL_EDGE_MIN_ROWS); clears the mark."""
    global _TOPK_FULL_EDGE
    full, _TOPK_FULL_EDGE = _TOPK_FULL_EDGE, False
    return full and int(rows) >= DEP_TOPK_FULL_EDGE_MIN_ROWS


def disarm_decode_fold() -> Optional[DecodeFold]:
    """Clear the armed fold; returns it when no score_decode_rows call took it."""
    global _DECODE_FOLD
    fold, _DECODE_FOLD = _DECODE_FOLD, None
    return fold


def score_decode_rows(
    idx_q: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_len: int,
    num_heads: int,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Index scores of decode rows straight from NVFP4 index-K pages, [heads, cols, rows * query_len] fp32 in the
    selector's layout: the Q8KV4 decode reader (fmha_sm100_q8kv8; exact FP16 dequant, FP32 accumulation),
    the reader every pure-decode step of the agg target uses. History pages are written; a row's local and later pages
    are left as allocated, which the selector never ranks (local blocks are forced).

    At query length 8 the reader writes its native layout [batch, 8 * heads, cols] (pages contiguous) and the result is
    a strided view of it (strides (cols, 1, heads * cols)): the same values as the hpr layout, which the selector reads
    with unit page stride. Other query lengths keep run_scores_hpr."""
    from .msa_utils import install_msa_cutlass_compatibility

    # The Q8KV4 reader (and quack, which its package imports) still names the legacy CuTe aliases: the MSA
    # compatibility shim goes in before the import, as every other MSA import path does.
    install_msa_cutlass_compatibility()
    from fmha_sm100_q8kv8 import q8_indexer_interface as qi

    batch, cols = int(block_table.shape[0]), int(block_table.shape[1])
    device = idx_q.device
    native = _NATIVE_LAYOUT and int(query_len) == qi._DECODE_QUERY_LENGTH
    fold = _DECODE_FOLD
    if fold is not None:
        if not (native and int(num_heads) == 4):
            raise RuntimeError(
                "DEP_IDXQ_FOLD armed for a decode read it cannot fold (eight queries, four heads)"
            )
        disarm_decode_fold()
        rows = batch * int(query_len)
        main = torch.cuda.current_stream(device)
        view = score_decode_rows_fold(
            fold.packed[:rows],
            fold.positions[:rows],
            fold.rotary_cos_sin,
            fold.index_q_norm_weight,
            fold.index_k_norm_weight,
            fold.eps,
            fold.out_cache_loc[:rows],
            cache,
            block_table,
            seq_lens,
            workspace,
        )
        # Fork after this reader: the reader keeps every SM to itself (it is persistent and SM-bound), and the producer
        # then runs beside the top-k (a small grid) instead of stretching the reader.
        fold.side.wait_stream(main)
        fold.forked = True
        _mark_topk_full_edge(early_trigger_rows(rows))
        return view
    if native:
        scores = torch.empty(
            (batch, int(query_len) * int(num_heads), cols), dtype=torch.float32, device=device
        )
        view = scores.as_strided(
            (int(num_heads), cols, batch * int(query_len)), (cols, 1, int(num_heads) * cols)
        )
    else:
        _, view, kernel_out = qi.q8kv4_hpr_buffer(batch, cols, num_heads, int(query_len), device)
    if workspace is None:
        workspace = decode_history_workspace(seq_lens, cols)
    key = (device, int(num_heads))
    w = _READERS.get(key)
    if w is None:
        w = _READERS[key] = qi.BatchDecodeIndexerQ8KV4Wrapper(num_heads=int(num_heads))
    w._block_table = block_table
    w._seq_lens = seq_lens
    w._workspace = workspace
    w._query_len = int(query_len)
    w._prewait_prefetch_pages = _DECODE_PREWAIT_PREFETCH
    pages = cache.reshape(int(cache.shape[0]), PAGE, int(cache.shape[-1]))
    if native:
        w._scores = scores
        w._run_scores(idx_q, pages)
    else:
        w._scores = torch.empty((batch, 0, 0), dtype=torch.float32, device=device)
        w.run_scores_hpr(idx_q, pages, kernel_out)
    if not torch.cuda.is_current_stream_capturing():
        _count("decode_rows_native" if native else "decode_rows")
    return view


def score_decode_rows_fold(
    packed: torch.Tensor,
    positions: torch.Tensor,
    rotary_cos_sin: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    eps: float,
    out_cache_loc: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    workspace: Optional[torch.Tensor] = None,
    debug_q: Optional[torch.Tensor] = None,
    debug_k: Optional[torch.Tensor] = None,
    prestage: Optional[int] = None,
    evict_first: Optional[bool] = None,
) -> torch.Tensor:
    """MiniMax-M3.1 DEP_IDXQ_FOLD: score_decode_rows (eight queries, four heads, native layout) on the bf16 QKV
    projection ``packed`` instead of the horizontal producer's index-q: the reader applies the producer's index-q norm,
    RoPE and E4M3 itself and fills the step's own new index-K rows (``out_cache_loc`` = the producer's slots) into the
    history pages it loads, so the scores are bitwise those of producer-then-reader while the producer, which still
    writes q, K/V and the index-K pages, runs on another stream. Same return as score_decode_rows.

    ``prestage`` None applies IDX_PRESTAGE's gate (a request count in PRESTAGE_REQUESTS and a workspace an earlier
    fold read used, no workspace build since; then PRESTAGE_LEVEL): the caller then guarantees that the earlier read
    finished before this reader starts, as the DEP decode layer's producer fork and join do. An explicit 0 / 1 / 2 / 3
    (or a bool) bypasses the gate. ``evict_first`` None applies IDX_EVICT_FIRST's gate (at least
    IDX_EVICT_FIRST_MIN_REQUESTS requests); a bool bypasses it."""
    global _PRESTAGE_LAST_WS
    from fmha_sm100_q8kv8 import q8_indexer_interface as qi

    query_len, num_heads = qi._DECODE_QUERY_LENGTH, 4
    batch, cols = int(block_table.shape[0]), int(block_table.shape[1])
    scores = torch.empty(
        (batch, query_len * num_heads, cols), dtype=torch.float32, device=packed.device
    )
    view = scores.as_strided((num_heads, cols, batch * query_len), (cols, 1, num_heads * cols))
    if workspace is None:
        workspace = decode_history_workspace(seq_lens, cols, request_split_grid(packed.device))
    early = early_trigger_rows(batch * query_len)
    ws_key = (workspace.device, workspace.data_ptr(), int(workspace.numel()))
    fi_level = False
    if prestage is None:
        prestage = prestage_level(batch, batch * query_len) if _PRESTAGE_LAST_WS == ws_key else 0
        fi_level = _PRESTAGE_LAST_WS == ws_key and _prestage_fi_takes(batch, batch * query_len)
    prestage = int(prestage)
    _PRESTAGE_LAST_WS = ws_key
    if evict_first is None:
        evict_first = batch >= IDX_EVICT_FIRST_MIN_REQUESTS
    evict_first = bool(evict_first)
    key = (packed.device, num_heads)
    w = _READERS.get(key)
    if w is None:
        w = _READERS[key] = qi.BatchDecodeIndexerQ8KV4Wrapper(num_heads=num_heads)
    w._block_table = block_table
    w._seq_lens = seq_lens
    w._workspace = workspace
    w._query_len = query_len
    w._prewait_prefetch_pages = _DECODE_PREWAIT_PREFETCH
    w._scores = scores
    w.run_scores_fold(
        packed,
        cache.reshape(int(cache.shape[0]), PAGE, int(cache.shape[-1])),
        positions,
        rotary_cos_sin,
        index_q_norm_weight,
        index_k_norm_weight,
        eps,
        out_cache_loc,
        debug_q,
        debug_k,
        early,
        prestage,
        evict_first,
    )
    if early:
        logger.info_once(
            f"IDX_EARLY_TRIGGER taken: the fold reader of {batch * query_len} rows releases the decode select and the "
            "producer right after its PDL wait",
            key=f"idx_early_trigger_taken_{batch * query_len}",
        )
    if fi_level:
        logger.info_once(
            f"IDX_PRESTAGE_FI taken: the fold reader of {batch} requests ({batch * query_len} rows, FI attention) "
            f"runs prestage level {prestage}",
            key=f"idx_prestage_fi_taken_{batch}",
        )
    if evict_first:
        logger.info_once(
            f"IDX_EVICT_FIRST taken: the fold reader of {batch} requests loads its history pages with the L2 "
            "EVICT_FIRST hint",
            key=f"idx_evict_first_taken_{batch}",
        )
    if qi.Q8KV4DecodeIndexerFoldSm100.peer_knobs:
        logger.info_once(
            "IDX_PEER_KNOBS taken: the fold reader converts block scales in pairs and releases each accumulator "
            "stage right after its TMEM loads",
            key="idx_peer_knobs_taken",
        )
    if not torch.cuda.is_current_stream_capturing():
        _count("decode_rows_fold")
        if prestage:
            _count("decode_rows_fold_prestage")
        if evict_first:
            _count("decode_rows_fold_evict_first")
    return view


__all__ = [
    "BYTES_PER_TOKEN",
    "PAGE_BYTES",
    "compact_step_pages",
    "decode_history_workspace",
    "request_split_armed",
    "request_split_grid",
    "request_split_table",
    "set_request_split",
    "DecodeFold",
    "arm_decode_fold",
    "arm_prestage_fi",
    "arm_topk_union",
    "decode_prewait_prefetch",
    "prestage_level",
    "early_trigger_rows",
    "defer_decode_select",
    "deferred_select_pending",
    "disarm_decode_fold",
    "flush_deferred_select",
    "gather_fp8",
    "is_nvfp4_index_cache",
    "launch_decode_select",
    "page_view",
    "score_decode_rows",
    "score_decode_rows_fold",
    "set_decode_prewait_prefetch",
    "take_deferred_select",
    "take_topk_union",
    "topk_union_armed",
    "write",
    "write_from_sink",
]
