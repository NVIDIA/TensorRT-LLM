# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Indexer top-k at scale: paged FP4 MQA logits + device-length radix top-k (+ candidate blocks).

Wraps DeepGEMM `fp8_fp4_paged_mqa_logits` and the engine's `torch.ops.trtllm.cute_dsl_indexer_topk_decode`
(the candidate-block kernels are the entries of `csa2_indexer_candidates`). Every length is device
data and every shape depends on `max_positions` only, so `csa2_indexer_topk_decode` is safe under
CUDA-graph capture after one eager warm-up step. `csa2_indexer_topk_prefill` is its eager,
row-tiled form for context chunks.
"""

from __future__ import annotations

import functools
from typing import Callable, Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.attention.backends.sparse.params import mqa_logits_tile_rows
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.math_utils import ceil_div

from .csa2_indexer import _TOKENS, _picks, csa2_candidate_blocks, csa2_indexer_topk
from .csa2_indexer_split_row import block_select_rows, csa2_block_select, split_row_heads
from .csa2_pack_rows import csa2_pack_rows, csa2_unpack_rows
from .csa2_rows_io import csa2_gather_rows_footer, csa2_row_addr

_INT_MAX = 2**31 - 1
_GVR_ROW_CTAS = (
    4  # the engine's `indexer._GVR_ROW_CTAS`: CTAs per row of the attention-TP decode GVR
)
# Folded-finalize deterministic attention-TP GVR (<= _GVR_FOLD_MAX_ROWS rows): 8 CTAs per row, the 4-CTA launch's picks
_GVR_FOLD_ROW_CTAS = 8
_GVR_FOLD_MAX_ROWS = 8


def _pdl() -> bool:
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    return get_env_enable_pdl()


@functools.lru_cache(maxsize=1)
def _sm107_split_rows() -> bool:
    """Whether this device's split-row logits run the SM107 forms (the scorer epilogue and five-row requests padded to
    six; the same bits). Fixed for the process."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version

    return IS_CUTLASS_DSL_AVAILABLE and get_sm_version() == 107


@functools.lru_cache(maxsize=None)
def _is_sm103(device_index: int) -> bool:
    """Whether the device is SM103; fixed for the process."""
    return torch.cuda.get_device_capability(device_index) == (10, 3)


@functools.lru_cache(maxsize=None)
def csa2_full_logits_capable(device_index: int) -> bool:
    """Whether a one-request decode batch (at most `full_logits_sm107.MAX_ROWS` rows, 32 index heads) on this device
    scores with the CSA2 full-logits kernel (SM107); fixed for the process, the batch's shape decides the rest."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and torch.cuda.get_device_capability(device_index) == (10, 7)


def _full_logits(
    q,
    w,
    context,
    visible,
    valid,
    index_pool,
    blocks,
    rows_per_request,
    width,
    evict_first=False,
    holes=None,
    early_loads=False,
):
    """The full-logits launch of a one-request decode batch, or None where it does not apply; `evict_first`, `holes`
    and `early_loads` pick its load forms (the same values)."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.full_logits_sm107 import (
        MAX_ROWS,
        full_logits_,
        full_logits_applies,
    )

    data, scale = pack_queries(q)
    n, heads = data.shape[:2]
    if heads != 32 or n > MAX_ROWS or rows_per_request != n or width <= 0:
        return None
    pages = index_pool.view(-1, 64, 1, 68)
    data = data.contiguous()
    scale = scale.contiguous().view(n, heads)
    weights = w.float().contiguous()
    if not full_logits_applies(data, scale, weights, pages):
        return None
    out = torch.empty((n, -(-width // 256) * 256), dtype=torch.float32, device=w.device)[:, :width]
    return full_logits_(
        data,
        scale,
        weights,
        pages,
        blocks[0].contiguous(),
        context.reshape(-1).contiguous(),
        out,
        holes=holes,
        visible=visible,
        valid=valid,
        evict_first=evict_first,
        hole_skip=holes is not None,
        early_loads=early_loads,
    )


# On SM107, five-row decode requests (one token, four drafts) of 32 index heads score on the split-row kernel padded
# to six rows (DeepGEMM's bits on the visible columns), from `_SPLIT_ROW_MIN_REQUESTS` requests.
_K4_ROWS = 5


def _k4_split_applies(n: int, rows_per_request: int, heads: int) -> bool:
    """Whether a decode batch of `n` rows (`rows_per_request` per request, `heads` index heads) takes the padded
    five-row split-row logits."""
    if rows_per_request != _K4_ROWS or heads != 32 or n % _K4_ROWS or not _sm107_split_rows():
        return False
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import _SPLIT_ROW_MIN_REQUESTS

    return n // _K4_ROWS >= _SPLIT_ROW_MIN_REQUESTS


def k4_padded_rows(n: int, rows_per_request: int, heads: int) -> bool:
    """Whether an index source's decode batch of `n` rows may hand its queries and head weights in the six-row layout
    (`k4_padded`): exactly the batches that take the padded split-row logits."""
    return _k4_split_applies(n, rows_per_request, heads)


def _padded_real_rows(k4_padded, n: int):
    """The real rows of the six-row buffers (`k4_padded = (data, scales, weights)` as their producers wrote them) as
    the plain inputs: `((data [n, h, 64] int8, scales [n, h, 4] uint8), weights [n, h] fp32)` (copies)."""
    d6, s6, w6 = k4_padded
    b = n // _K4_ROWS
    h = d6.shape[1]
    data = d6.view(b, _K4_ROWS + 1, h, 64)[:, :_K4_ROWS].reshape(n, h, 64)
    scales = s6.view(b, _K4_ROWS + 1, h, 4)[:, :_K4_ROWS].reshape(n, h, 4)
    return (data, scales), w6.view(b, _K4_ROWS + 1, h)[:, :_K4_ROWS].reshape(n, h)


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """`x` `[b, L, ...]` into a new `[b, rows, ...]` buffer: the real rows copied in one launch, the padding rows left
    unwritten (the kernel stores nothing of them)."""
    b, L = x.shape[0], x.shape[1]
    out = torch.empty((b, rows) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device)
    per = x[0].numel() * x.element_size()
    if per % 8 == 0 and (per // L * rows) % 8 == 0 and x.is_contiguous():
        out.view(b, -1).view(torch.uint8).view(torch.int64)[:, : per // 8].copy_(
            x.view(b, -1).view(torch.uint8).view(torch.int64)
        )
    else:
        out[:, :L].copy_(x)
    return out


def split_rows_possible(n: int, rows_per_request: int, heads: int) -> bool:
    """Whether a decode batch of `n` rows (`rows_per_request` per request) may score split-row logits at all: the
    caller's cue to build `csa2_split_row_schedule` ahead (a batch this admits may still take DeepGEMM)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
        _SPLIT_ROW_MIN_REQUESTS,
        is_sm_100f,
    )

    if heads != 32 or rows_per_request <= 1 or n % rows_per_request or not is_sm_100f():
        return False
    if n // rows_per_request < _SPLIT_ROW_MIN_REQUESTS:
        return False
    return rows_per_request in (4, 6) or _k4_split_applies(n, rows_per_request, heads)


def csa2_split_row_schedule(context: torch.Tensor, rows_per_request: int) -> tuple:
    """The split-row logits' per-request visible lengths and paged-MQA schedule, as `_logits` builds them:
    `(rows_per_request, context, request_context, sched)`, built once per step for the owner's index layers."""
    from tensorrt_llm import deep_gemm

    b = context.shape[0] // rows_per_request
    request_context = context.view(b, rows_per_request)[:, -1].contiguous()
    sched = deep_gemm.get_paged_mqa_logits_metadata(
        request_context.view(-1, 1),
        64,
        torch.cuda.get_device_properties(context.device).multi_processor_count,
    )
    return rows_per_request, context, request_context, sched


def _request_schedule(context, rows_per_request, split_sched):
    """`(request_context, sched)` of a split-row call: the caller's `split_sched` (`csa2_split_row_schedule` of the
    same `context` tensor), else built here."""
    b = context.shape[0] // rows_per_request
    if (
        split_sched is not None
        and split_sched[0] == rows_per_request
        and split_sched[1] is context
        and split_sched[2].shape[0] == b
    ):
        return split_sched[2], split_sched[3]
    return csa2_split_row_schedule(context, rows_per_request)[2:]


def pack_queries(q):
    """`q` bf16 `[n, h, 128]` -> `(data int8 [n, h, 64], scale int32 [n, h])`; a `(data, scales uint8 [n, h, 4])` pair
    (already quantized by `csa2_store_rows`) is passed through."""
    if isinstance(q, tuple):
        data, scales = q
        return data, scales.contiguous().view(torch.int32).squeeze(-1)
    n, heads, _ = q.shape
    packed = csa2_pack_rows(q.reshape(n * heads, -1), "index")
    return (
        packed[:, :64].contiguous().view(torch.int8).view(n, heads, 64),
        packed[:, 64:].contiguous().view(torch.int32).view(n, heads),
    )


def dequantize_queries(q) -> torch.Tensor:
    """Queries as bf16 `[n, h, 128]` on the fp4 grid the kernels score (a pair is decoded, bf16 passes through)."""
    if not isinstance(q, tuple):
        return q
    data, scales = q
    n, heads = data.shape[:2]
    rows = torch.cat(
        [data.contiguous().view(torch.uint8).view(n * heads, 64), scales.reshape(n * heads, 4)],
        dim=-1,
    )
    return csa2_unpack_rows(rows, "index", torch.bfloat16).view(n, heads, 128)


def _logits(
    q,
    w,
    clen_i32,
    index_pool,
    table,
    rid,
    ratio,
    width,
    blocks=None,
    sched=None,
    rows_per_request=1,
    split_rows=False,
    block_max=None,
    visible=None,
    split_sched=None,
    k4_split=False,
    k4_padded=None,
    logits_pdl=False,
    page_mask: bool = False,
):
    """Paged FP4 MQA logits `[n, width]` fp32. `blocks` is the row's native block table (`csa2_indexer_descriptors`);
    without it the table is derived from `table` / `rid` here. `rows_per_request = L > 1`: the rows are requests of `L`
    consecutive rows each (a decode step's token and drafts); as the engine's indexer, the rows of one request share its
    block-table row, so the kernel reads each request's keys once for its `L` queries instead of once per row.

    `split_rows` (with `L > 1` and `blocks`, where the caller's `split_row_heads` holds): the logits are the engine's
    split-row CuTe DSL kernel over the request's `L * h / 64` 64-head rows and the request's last (longest) visible
    length, one pass over its keys (DeepGEMM takes two for six rows); the same bits on every row's visible columns (a
    row's columns past its own length, which every consumer bounds by the row's length, are scored too). `sched` is
    then ignored: the schedule is the engine's, over the requests' lengths. With `block_max`
    (`[n, ceil(width / 256) * 8]` fp32) and `visible` (`[n]` int32) the kernel also writes the maximum of every 32
    columns below each row's visible length (-inf past it), the input of `csa2_block_select`.

    `split_sched` (`csa2_split_row_schedule` of the same lengths, built beside the step's descriptors) replaces the
    split-row call's own schedule. `k4_split` (`_k4_split_applies`): five-row requests on the split-row kernel, each
    padded to six rows (three 64-head rows; the padding query computed, never stored); `k4_padded` = `(data, scales,
    weights)` already in that six-row layout (their producers wrote them there), else the rows are copied into it.

    `logits_pdl`: the split-row calls launch as programmatic dependents (`cute_dsl_fp4_paged_mqa_logits(pdl=True)`):
    every warp waits after its CTA-local prologue, before its first global read; the same loads and arithmetic."""
    from tensorrt_llm import deep_gemm

    if k4_padded is not None and not (
        k4_split and rows_per_request == _K4_ROWS and blocks is not None and not split_rows
    ):  # only the padded split-row logits read the six-row buffers
        q, w = _padded_real_rows(k4_padded, w.shape[0])
        k4_padded = None
    data, scale = pack_queries(q)
    n, heads = data.shape[:2]
    L = rows_per_request
    if split_rows and L > 1 and blocks is not None:
        b, r = n // L, L * heads // 64
        # a request's last row sees its whole context
        request_context, sched = _request_schedule(clen_i32, L, split_sched)
        return torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
            data.view(torch.uint8).view(b, r, 64, -1),
            scale.contiguous().view(b, r, 64),
            index_pool.view(-1, 64, 1, 68),
            w.float().contiguous().view(b * r, 64),
            request_context,
            blocks.view(b, L, -1)[:, 0],
            sched,
            width,
            row_heads=heads,
            block_max32_out=block_max,
            row_visible=visible if block_max is not None else None,
            scorer=_sm107_split_rows(),
            pdl=logits_pdl,
        )
    if k4_split and L == _K4_ROWS and blocks is not None and heads == 32:
        b = n // L
        request_context, sched = _request_schedule(clen_i32, L, split_sched)
        if k4_padded is not None:
            d6 = k4_padded[0].view(b, L + 1, heads, 64)
            s6 = k4_padded[1].view(torch.int32).view(b, L + 1, heads)
            w6 = k4_padded[2].view(b, L + 1, heads)
        else:
            d6 = _pad_rows(data.contiguous().view(b, L, heads, 64), L + 1)
            s6 = _pad_rows(scale.contiguous().view(b, L, heads), L + 1)
            w6 = _pad_rows(w.float().contiguous().view(b, L, heads), L + 1)
        return torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
            d6.view(torch.uint8).view(b, 3, 2 * heads, -1),
            s6.view(b, 3, 2 * heads),
            index_pool.view(-1, 64, 1, 68),
            w6.view(b * 3, 2 * heads),
            request_context,
            blocks.view(b, L, -1)[:, 0],
            sched,
            width,
            row_heads=heads,
            block_max32_out=block_max,
            row_visible=visible if block_max is not None else None,
            pad_last_query=True,
            scorer=True,
            pdl=logits_pdl,
        )
    if blocks is None:
        sub = (128 // ratio) // 64  # native 64-row pages per GLOBAL page
        pages = table[rid.long()].long()
        native = torch.where(pages >= 0, pages, 0).unsqueeze(-1) * sub + torch.arange(
            sub, device=data.device
        )
        blocks = native.reshape(n, -1).to(torch.int32).contiguous()
    q_data, q_scale = data.view(n, 1, heads, 64), scale.view(n, 1, heads)
    weights = w
    hp = 64 if heads > 32 else 32
    if hp != heads:  # zero weights make the padded heads exact no-ops
        q_data = torch.nn.functional.pad(q_data, (0, 0, 0, hp - heads))
        q_scale = torch.nn.functional.pad(q_scale, (0, hp - heads))
        weights = torch.nn.functional.pad(weights, (0, hp - heads))
    if L > 1:
        b = n // L
        q_data, q_scale = q_data.view(b, L, *q_data.shape[2:]), q_scale.view(b, L, -1)
        blocks = blocks.view(b, L, -1)[:, 0].contiguous()
    if sched is None:  # else the caller's (`csa2_logits_schedule`), built off the critical path
        sched = deep_gemm.get_paged_mqa_logits_metadata(
            clen_i32.view(-1, L),
            64,
            torch.cuda.get_device_properties(data.device).multi_processor_count,
        )
    return deep_gemm.fp8_fp4_paged_mqa_logits(
        (q_data, q_scale),
        index_pool.view(-1, 64, 1, 68),
        weights.float().contiguous(),
        clen_i32.view(-1, L),
        blocks,
        sched,
        width,
        page_mask=page_mask,
    )


def _selfsampling_fits(logits: torch.Tensor, k: int) -> bool:
    """The self-sampling engine's hardware-format gate: fp32 rows,
    float4-aligned stride and base, K in 512/1024/2048."""
    return (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
        and logits.data_ptr() % 16 == 0
        and (logits.shape[0] > 1 or logits.shape[1] % 4 == 0)
        and k in (512, 1024, 2048)
    )


def stable_topk_(scores: torch.Tensor, out: torch.Tensor, row_starts, row_ends) -> torch.Tensor:
    """The radix kernels' selection with a fixed tie rule, for identical replicas: per row the `out.shape[1]` largest
    of `[row_starts, row_ends)`, ties to the smaller column, -1 past the row; writes `out` (relative to the start)."""
    rows, cols = scores.shape
    k = out.shape[1]
    take = min(k, cols)
    col = torch.arange(cols, device=scores.device, dtype=torch.int64).view(1, -1)
    low = (1 << 32) - 1 - col  # among equal scores the smaller column has the larger key
    lane = torch.arange(take, device=scores.device).view(1, -1)
    least = torch.iinfo(torch.int64).min
    out.fill_(-1)
    if take == 0:
        return out
    step = max(1, (1 << 23) // max(cols, 1))  # ~8M keys per chunk
    for a in range(0, rows, step):
        b = min(a + step, rows)
        lo = row_starts[a:b].long().view(-1, 1)
        hi = row_ends[a:b].long().view(-1, 1)
        inside = (col >= lo) & (col < hi)
        bits = (scores[a:b].float() + 0.0).view(torch.int32).long()  # (+ 0.0: -0 -> +0)
        ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)  # monotone in the float's order
        key = torch.where(inside, ordered * (1 << 32) + low, least)
        picks = (torch.topk(key, take, dim=1, sorted=True).indices - lo).to(torch.int32)
        n = (hi - lo).clamp(min=0, max=take)
        out[a:b, :take] = torch.where(lane < n, picks, torch.full_like(picks, -1))
    return out


_SELF_SAMPLING_PREFILL_MIN_COLUMNS = (
    8192  # the engine's: narrower prefill scores take its exact radix TopK
)
# (top_k, heuristic, deterministic) -> (the engine's context TopK, its narrow exact TopK or None)
_PREFILL_TOPK: dict = {}


def _engine_prefill_topk(
    logits: torch.Tensor,
    c_len: torch.Tensor,
    top_k: int,
    heuristic: bool = True,
    deterministic: bool = False,
) -> torch.Tensor:
    """The engine's context-row selection (`CSA2Indexer.select_prepared_scores(is_prefill=True)` with the TopK modules
    its indexer configures): scores narrower than 8192 columns on the exact CuTe-DSL radix prefill kernel, wider ones on
    the self-sampling GVR prefill engine (`use_self_sampling_gvr`: a 512/1024/2048-pick indexer on SM100/103/107) when
    `heuristic` (`enable_heuristic_topk`), else on the exact radix kernel too.
    Row `r` selects among its leading `c_len[r]` columns. Returns
    `[rows, top_k]` column picks (unordered, -1 padded). `deterministic`: the GVR engine's deterministic build (the
    keys tied at the k-th score admitted lowest column first), as identical attention replicas need
    (`limits.replica_deterministic_select`); where an exact radix kernel would run instead (narrow scores, or no
    GVR), the stable top-k (`stable_topk_`)."""
    from tensorrt_llm._torch.attention.backends.sparse.params import use_self_sampling_gvr
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation
    from tensorrt_llm._utils import get_sm_version

    sel = _PREFILL_TOPK.get((top_k, heuristic, deterministic))
    if sel is None:
        sm = get_sm_version()
        exact = (
            TopKImplementation.CUTE_DSL_RADIX
            if IS_CUTLASS_DSL_AVAILABLE and 100 <= sm < 110
            else TopKImplementation.CUDA_RADIX
        )
        gvr = use_self_sampling_gvr(
            enable_heuristic_topk=heuristic,
            use_self_sampling_topk=True,
            index_topk=top_k,
            compress_ratio=1,
            is_cute_dsl_available=IS_CUTLASS_DSL_AVAILABLE,
            sm_version=sm,
            is_prefill=True,
        )
        main = TopK(
            top_k,
            prefill_implementation=TopKImplementation.CUTE_DSL_GVR if gvr else exact,
            **({"gvr_deterministic": True} if gvr and deterministic else {}),
        )
        sel = _PREFILL_TOPK[(top_k, heuristic, deterministic)] = (
            main,
            TopK(top_k, prefill_implementation=exact) if gvr else None,
        )
    main, narrow = sel
    selector = (
        narrow
        if narrow is not None and logits.shape[1] < _SELF_SAMPLING_PREFILL_MIN_COLUMNS
        else main
    )
    scores = logits
    vector = (
        32 // scores.element_size()
    )  # the engine pads storage for the CuTe-DSL kernels' 32-byte copies
    if (
        scores.stride(1) != 1
        or scores.stride(0) % vector
        or scores.data_ptr() % 32
        or scores.shape[1] % vector
    ):
        scores = torch.nn.functional.pad(
            scores.contiguous(), (0, -scores.shape[1] % vector), value=-torch.inf
        )
    out = torch.full((scores.shape[0], top_k), -1, dtype=torch.int32, device=scores.device)
    zeros = torch.zeros(scores.shape[0], dtype=torch.int32, device=scores.device)
    ends = c_len.to(torch.int32).contiguous()
    if deterministic and (selector is narrow or not getattr(selector, "gvr_deterministic", False)):
        # the exact radix kernel would run: its picks among tied scores may differ between calls
        return stable_topk_(scores, out, zeros, ends)
    selector(scores, out, is_prefill=True, row_starts=zeros, row_ends=ends)
    return out


def _sorted_valid(idx: torch.Tensor, c_len: torch.Tensor) -> torch.Tensor:
    """Picks `idx` -> ascending, `-1` where unreachable (`idx` outside `[0, c_len)`)."""
    ok = (idx >= 0) & (idx < c_len.unsqueeze(-1))
    s = torch.where(ok, idx, torch.full_like(idx, _INT_MAX)).sort(dim=-1).values
    return torch.where(s == _INT_MAX, torch.full_like(s, -1), s)


def _segments(pos: torch.Tensor, rid: torch.Tensor):
    """`(first row, one past the last, request row, upper bound of position + 1)` per run of equal `rid`."""
    rids, poss = rid.tolist(), pos.tolist()
    segs, a = [], 0
    for b in range(1, len(rids) + 1):
        if b == len(rids) or rids[b] != rids[a]:
            segs.append((a, b, rids[a], max(poss[a:b]) + 1))
            a = b
    return segs


def _unmapped_masked_topk(
    q, w, pos, segs, index_pool, table, ratio, topk, block, blocks, want_cand
):
    """`csa2_indexer_topk` with the columns on unmapped pages (`table` entry -1) unreachable, as `mask_unmapped`
    scores them: no pick and no candidate block lands on them."""
    rpp = 128 // ratio
    spans = [-(-s[3] // ratio) for s in segs]
    out = torch.full((q.shape[0], min(topk, max(spans))), -1, dtype=torch.int32, device=q.device)
    mapped = table.clamp(min=0)
    cands = []
    for (t0, t1, row, _), j in zip(segs, spans):
        cols = torch.arange(j, device=q.device)
        keys = csa2_unpack_rows(
            csa2_gather_rows_footer(
                index_pool, csa2_row_addr(mapped, torch.full((j,), row, device=q.device), cols, rpp)
            ),
            "index",
            torch.float32,
        )
        unmapped = table[row, cols // rpp] < 0
        parts = []
        for a in range(t0, t1, _TOKENS):
            b = min(a + _TOKENS, t1)
            s = torch.einsum("nhd,td->nht", q[a:b].float(), keys).relu_() * w[a:b].unsqueeze(-1)
            c_len = ((pos[a:b].long() + 1) // ratio).unsqueeze(-1)
            s = s.sum(dim=1).masked_fill((cols >= c_len) | unmapped, float("-inf"))
            if want_cand:
                parts.append(csa2_candidate_blocks(s, c_len, blocks, block))
            k = min(topk, j)
            out[a:b, :k] = _picks(s, k, j)
        if want_cand:
            cands.append(torch.cat(parts, dim=0))
    return out, (cands if want_cand else None)


def _is_valid_queries(q, w, pos, rid, index_pool, table, ratio, topk, bf16_weights=False):
    assert ratio in (1, 2), (
        "the indexer layers have compression ratio 1 or 2 (128 // ratio rows per page)"
    )
    data = q[0] if isinstance(q, tuple) else q
    if isinstance(q, tuple):
        assert (
            data.dtype == torch.int8
            and q[1].dtype == torch.uint8
            and q[1].shape == (*data.shape[:2], 4)
        ), "a quantized q is (data int8 [n, h, 64], scales uint8 [n, h, 4])"
        assert data.shape[-1] == 64
    else:
        assert q.dtype == torch.bfloat16 and q.shape[-1] == 128, "q is bf16 [n, h, 128]"
    assert data.dim() == 3 and data.shape[1] in (32, 64), (
        "the logits kernel is certified at 32 or 64 index heads"
    )
    assert w.shape == data.shape[:2] and (
        w.dtype == torch.float32 or (bf16_weights and w.dtype == torch.bfloat16)
    ), "w is the fp32 (a candidate consumer: or bf16), already scaled head weights"
    assert pos.shape == rid.shape == (data.shape[0],)
    assert (
        index_pool.dtype == torch.uint8
        and index_pool.shape[1:] == (128 // ratio, 68)
        and index_pool.is_contiguous()
    ), "the index pool is [pages, 128 // ratio, 68] uint8"
    assert table.dim() == 2 and topk > 0


def _block_select(logits, block_max, valid, visible, topk, want_cand, publish_stream, publish_done):
    """The engine's `block_select_` branch of `_paged_decode`: the picks and, for the candidate source, its
    publication in the same launch (on this stream; `publish_stream` then waits for it before the consumers'
    schedule, and `publish_done` marks the candidates ready there)."""
    n = logits.shape[0]
    cands = pub = None
    if want_cand is not None:
        block, nblocks = want_cand
        cw = -(-(block * nblocks) // 32) * 32  # `publish_candidates`' width
        cands = (
            torch.empty(n, cw, dtype=torch.int32, device=logits.device),
            torch.empty(n, cw // block, dtype=torch.int32, device=logits.device),
            torch.empty(n, 1, dtype=torch.int32, device=logits.device),
        )
        pub = (cands[0], cands[1], cands[2].view(-1))
    picks = csa2_block_select(
        logits, block_max, valid, visible, topk, pub, want_cand[1] if pub else 0
    )
    if cands is not None and publish_stream is not None:
        ready = torch.cuda.Event()
        ready.record()
        publish_stream.wait_event(ready)
        with torch.cuda.stream(publish_stream):
            publish_done.record()
        for t in cands:
            t.record_stream(publish_stream)
    return picks[:, : min(topk, logits.shape[1])], cands


class Csa2IndexerTopkDecode(OpWrapper):
    """Per query row the `topk` best compressed positions (ascending, `-1` = unreachable) for any row count.

    Same picks as `csa2_indexer_topk`. `q` is `[n, h, 128]` bf16 (rotated, quantize-dequantized) or the
    pair `csa2_store_rows` quantized, `w` `[n, h]` fp32 (already scaled head weights; a consumer may hand them as
    bf16, the sparse logits kernel's own dtype, cast where they are produced), `pos` `[n]` int32,
    `rid` `[n]` the request's table row, `index_pool` `[pages, 128 // ratio, 68]` uint8 (the engine's native
    footer pages), `table` the page table. Score of key `j`: `sum_h relu(q_h . k_j) * w_h`, reachable when
    `j < (pos + 1) // ratio`. `max_positions` bounds the scored width (a host constant, so shapes stay static).

    `want_cand=(block, blocks)` (candidate-source layer): also returns `(positions [n, cw], block_ids
    [n, cw // 8], counts [n, 1])` int32, the `blocks` best blocks of `block` keys per query expanded to ascending
    positions, the newest reachable block pinned. `cand_in` (a consumer layer) is such a triple of its source:
    only those positions are scored and the top-k is taken among them. Returns `(picks, candidates or None)`.

    `split_rows` (a decode step with `desc` and `rows_per_request`): the engine's large decode batches. Where it runs
    split-row paged logits (`csa2_indexer_split_row.split_row_heads`: six 32-head rows per request from four requests,
    four rows where the batch block-selects), the logits are its CuTe DSL kernel (one pass over a request's keys)
    instead of DeepGEMM's, the same bits on every row's visible columns. Where the batch block-selects
    (`block_select_rows` uses the engine's dispatch policy), the picks,
    and a source's candidates in the same format, come from `csa2_block_select` over the kernel's block maxima, exact
    (lowest-column ties); else the selection below runs on the split logits. A consumer's decode rows (`cand_in`, not
    `prefill_select`) above 64 rows select with `csa2_sparse_logits_topk`, as the engine's. On SM107 the split rows
    also take an index source's five-row requests padded to six (`_k4_split_applies`): `split_sched` is their per-step
    schedule, `k4_padded` the queries and weights already in that layout, `logits_pdl` a programmatic-dependent launch.

    A one-request decode batch with `desc` scores with the CSA2 full-logits kernel where the device has it (SM107);
    `full_logits_required` refuses a call that kernel does not take, `full_logits_evict_first` / `_holes` /
    `_early_loads` pick its load forms, and `reindex_pdl_hoist` promises the select's inputs are final at launch. On
    SM103 the attention-TP chain's one request of six rows (32 heads, top-512) with `full_logits_required` takes that
    kernel too, and its selection runs `_GVR_FOLD_ROW_CTAS` CTAs per row (the same picks).
    `reindex_warp_counts` (the caller's load-time choice): a consumer's SM103 one-launch select of six rows counts its
    keys with warp votes (`consume_candidates`' `warp_counts`); the same picks. `short_owner_scan` (the caller's
    load-time choice): the deterministic folded selection of those SM103 six rows (ratio 1 or 2) takes the shorter
    owner scan of the self-sampling engine where it is compiled; the same picks. `after_logits` is called right after
    the full-logits kernel's launch (the caller's fork point on this stream), not otherwise.

    `deterministic` (identical attention replicas): the GVR engine's deterministic build wherever it takes the scores
    (with or without `heuristic`), else `stable_topk_`, so two replicas holding the same scores pick the same keys.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="ratio 1, three requests of four draft rows",
            spec=dict(ratio=1, nreq=3, rows=4, cand=False),
        ),
        Cell(
            why="ratio 2, three requests of four draft rows",
            spec=dict(ratio=2, nreq=3, rows=4, cand=False),
        ),
        Cell(
            why="ratio 1, 200 requests (a dep8 batch), long histories",
            spec=dict(ratio=1, nreq=200, rows=4, cand=False),
        ),
        Cell(
            why="ratio 2, 200 requests (a dep8 batch), long histories",
            spec=dict(ratio=2, nreq=200, rows=4, cand=False),
        ),
        Cell(
            why="candidate source then consumer: 24 requests of two rows, 40 blocks of 8 keys",
            spec=dict(ratio=1, nreq=24, rows=2, cand=True),
        ),
        Cell(
            why="TP16 attention replicas: deterministic selection, one request of six rows (the LL decode)",
            spec=dict(ratio=1, nreq=1, rows=6, cand=False, deterministic=True),
        ),
        Cell(
            why="TP16 attention replicas: deterministic selection, ratio 2, one request of six rows",
            spec=dict(ratio=2, nreq=1, rows=6, cand=False, deterministic=True),
        ),
        Cell(
            why="TP16 attention replicas: deterministic candidate source then consumer, 24 requests of two rows",
            spec=dict(ratio=1, nreq=24, rows=2, cand=True, deterministic=True),
        ),
        Cell(
            why=(
                "tep8 SM103 LL decode: one request of six rows, top-512, the TP chain's full-logits scorer "
                "(`full_logits_required`, eight CTAs per row) and the short owner scan (`short_owner_scan`)"
            ),
            spec=dict(ratio=1, nreq=1, rows=6, cand=False, ll=True),
        ),
        Cell(
            why="tep8 SM103 LL decode, ratio 2: the six-row full-logits scorer and the short owner scan",
            spec=dict(ratio=2, nreq=1, rows=6, cand=False, ll=True),
        ),
        Cell(
            why="SM107 K4B (dep16 decode): 51 requests of five rows padded to six, block selection, poisoned pages",
            spec=dict(ratio=1, nreq=51, rows=5, cand=False, k4=True),
        ),
        Cell(
            why="SM107 K4B, ratio 2: 53 requests of five rows, the last four-request group partial",
            spec=dict(ratio=2, nreq=53, rows=5, cand=False, k4=True),
        ),
        Cell(
            why="SM107 K4B candidate source: 53 requests of five rows publish 2048 blocks of 8 keys",
            spec=dict(ratio=1, nreq=53, rows=5, cand=True, k4=True),
        ),
        Cell(
            why="SM107 K4B candidate source, ratio 2: 51 requests of five rows",
            spec=dict(ratio=2, nreq=51, rows=5, cand=True, k4=True),
        ),
        Cell(
            why="SM107 K4B with programmatic-dependent split-row logits (`logits_pdl`, the dep16 decode under PDL)",
            spec=dict(ratio=1, nreq=51, rows=5, cand=False, k4=True, pdl=True),
        ),
        Cell(
            why="SM107 K4B with unmapped pages: three of 51 requests lose a page inside their visible range",
            spec=dict(ratio=1, nreq=51, rows=5, cand=False, k4=True, holes=3),
        ),
        Cell(
            why="SM107 K4B with unmapped pages, ratio 2: three of 53 requests lose a page",
            spec=dict(ratio=2, nreq=53, rows=5, cand=False, k4=True, holes=3),
        ),
        Cell(
            why="SM107 K4B candidate source with unmapped pages: no pick and no candidate block lands on them",
            spec=dict(ratio=1, nreq=53, rows=5, cand=True, k4=True, holes=3),
        ),
        Cell(
            why="SM107 K4B candidate source with unmapped pages, ratio 2: 51 requests",
            spec=dict(ratio=2, nreq=51, rows=5, cand=True, k4=True, holes=3),
        ),
    )
    note = """
    Picks agree with the dense reference up to ties at the k-th score; unreachable picks (-1) agree
    exactly. The SM107 cells are the K4B decode (split-row logits and block selection, top-512), four of them with
    unmapped pages that `mask_unmapped` keeps out of the picks and candidates; the others are driven on SM103. The
    consumer path scores in bf16 (the sparse logits kernel takes bf16 head weights), so its test states a score
    band instead of an overlap. The reference returns the candidate set as per-request
    position masks, not as the kernel's expanded triple.
    """

    @staticmethod
    def prepare_block_select(device: torch.device) -> None:
        """Fix the native BlockSelect route when this device loads the model."""
        from tensorrt_llm._torch.attention.backends.sparse.csa2.block_select import (
            sm103_block_select_available,
        )

        sm103_block_select_available(device, at_load=True)

    def __call__(
        self,
        q,
        w: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        max_positions: Optional[int] = None,
        cand_in: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        want_cand: Optional[Tuple[int, int]] = None,
        desc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        heuristic: bool = False,
        cand_sched: Optional[torch.Tensor] = None,
        publish_stream: Optional[torch.cuda.Stream] = None,
        publish_done: Optional[torch.cuda.Event] = None,
        logits_sched: Optional[torch.Tensor] = None,
        rows_per_request: int = 1,
        mask_unmapped: bool = False,
        cand_decode_topk: bool = False,
        split_rows: bool = False,
        prefill_select: bool = False,
        tp_chain: bool = False,
        masked_blocks: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        split_sched: Optional[tuple] = None,
        k4_padded: Optional[tuple] = None,
        full_logits_required: bool = False,
        reindex_pdl_hoist: bool = False,
        logits_pdl: bool = False,
        full_logits_evict_first: bool = False,
        full_logits_holes: Optional[torch.Tensor] = None,
        full_logits_early_loads: bool = False,
        reindex_warp_counts: bool = False,
        short_owner_scan: bool = False,
        after_logits: Optional[Callable[[], None]] = None,
    ) -> tuple:
        from tensorrt_llm import deep_gemm  # noqa: F401  (availability)

        n = w.shape[0]
        if (
            k4_padded is not None
            and (
                cand_in is not None
                or desc is None
                or masked_blocks is not None
                or deterministic
                or not _k4_split_applies(n, rows_per_request, k4_padded[0].shape[1])
            )
        ):  # only the padded split-row logits read the six-row buffers: the real rows for anything else
            q, w = _padded_real_rows(k4_padded, n)
            k4_padded = None
        rpp = 128 // ratio
        width = table.shape[1] * rpp
        if max_positions is not None:
            width = min(width, -(-max(1, max_positions) // 8) * 8)
        if (
            desc is not None
        ):  # the owner's per-row descriptors, built once per step (`csa2_indexer_descriptors`)
            blocks, context, clen_i32, valid = desc
        else:
            blocks, context, valid = None, None, None
            clen_i32 = ((pos.long() + 1) // ratio).clamp(min=0).to(torch.int32).contiguous()
            context = clen_i32.clamp(min=1)
        cands = None
        if cand_in is not None:
            from .csa2_indexer_candidates import consume_candidates

            return consume_candidates(
                q, w, rid, index_pool, table, ratio, topk, cand_in, clen_i32, blocks, cand_sched,
                decode=not prefill_select, deterministic=deterministic,
                pdl_hoist=reindex_pdl_hoist and not prefill_select, warp_counts=reindex_warp_counts,
            ), None  # fmt: skip
        rpr = (
            rows_per_request
            if rows_per_request > 1 and n % rows_per_request == 0 and blocks is not None
            else 1
        )
        # As the engine's decode indexer (`prepare_indexer`, `_paged_decode`): split-row logits where
        # `split_row_logits_heads` holds for the batch, and where it also block-selects (`_block_select_applies`) the
        # kernel writes its block maxima, from which `csa2_block_select` takes the picks (and a source's publication)
        publish_k = want_cand[1] if want_cand is not None else 0
        heads = (q[0] if isinstance(q, tuple) else q).shape[1]
        split = (
            split_rows
            and rpr > 1
            and split_row_heads(rpr, heads, n // rpr, width, topk, publish_k, w.device) == heads
        )
        # SM107's five-row requests: the padded split-row logits (not with the masked page table, whose flag the
        # split-row kernel does not decode; not for identical replicas, whose selection keeps its own rule)
        k4 = (
            split_rows
            and not split
            and not deterministic
            and masked_blocks is None
            and valid is not None
            and _k4_split_applies(n, rpr, heads)
        )
        block_max = None
        if (
            (split or k4)
            and not deterministic
            and block_select_rows(n, width, topk, publish_k, w.device)
        ):
            block_max = torch.empty(n, -(-width // 256) * 8, dtype=torch.float32, device=w.device)
        # SM103's one-request six-row selection of the attention-TP chain whose store released the full-logits kernel
        six_row_owner = (
            full_logits_required
            and tp_chain
            and n == rpr == 6
            and heads == 32
            and topk == 512
            and _is_sm103(w.device.index)
        )
        logits = None
        if (
            not (split or k4)
            and blocks is not None
            and valid is not None
            and (six_row_owner or csa2_full_logits_capable(w.device.index))
        ):
            # one request's decode rows: the CSA2 full-logits kernel (logits + page mask in one launch, DeepGEMM's bits)
            logits = _full_logits(
                q,
                w,
                context,
                clen_i32,
                valid,
                index_pool,
                blocks,
                rpr,
                width,
                full_logits_evict_first,
                full_logits_holes,
                early_loads=full_logits_required and full_logits_early_loads,
            )
            if logits is not None:
                masked_blocks, mask_unmapped = None, False
                if after_logits is not None:
                    after_logits()
        if full_logits_required and logits is None:
            # the caller's store released this launch from its own dependency wait on, which is safe only in front of
            # the full-logits kernel (before its wait it reads only earlier grids' rows; it releases after its wait)
            raise RuntimeError(
                "csa2_indexer_topk_decode(full_logits_required=True): the CSA2 full-logits kernel does not take this "
                f"call (rows {n}, rows per request {rpr}, width {width}, split {split or k4})"
            )
        if logits is None:
            logits = _logits(
                q,
                w,
                context,
                index_pool,
                table,
                rid,
                ratio,
                width,
                blocks if masked_blocks is None else masked_blocks,
                logits_sched,
                rpr,
                split,
                block_max,
                clen_i32,
                split_sched,
                k4,
                k4_padded,
                logits_pdl,
                page_mask=masked_blocks is not None,
            )
        if block_max is not None:
            return _block_select(
                logits, block_max, valid, clen_i32, topk, want_cand, publish_stream, publish_done
            )
        if mask_unmapped and masked_blocks is None:
            # as the engine's decode selection (`_select_paged_logits`): the columns of unallocated pages (scored on
            # page 0 by the paged kernel) are masked in place among each row's visible ones before any top-k reads them
            from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import mask_logits_

            mask_logits_(logits, valid, row_lengths=clen_i32)
        if want_cand is not None:
            from .csa2_indexer_candidates import publish_candidates

            if publish_stream is None:
                cands = publish_candidates(
                    logits,
                    table,
                    rid,
                    ratio,
                    clen_i32,
                    *want_cand,
                    valid,
                    cand_decode_topk,
                    deterministic,
                )
            else:
                # Only later consumer layers read the candidates (as the engine's source layer): publish them on
                # `publish_stream` next to this layer's selection; `publish_done` marks them ready for the caller.
                ready = torch.cuda.Event()
                ready.record()
                with torch.cuda.stream(publish_stream):
                    publish_stream.wait_event(ready)
                    cands = publish_candidates(
                        logits,
                        table,
                        rid,
                        ratio,
                        clen_i32,
                        *want_cand,
                        valid,
                        cand_decode_topk,
                        deterministic,
                    )
                    publish_done.record()
                for t in (logits, clen_i32, *((valid,) if valid is not None else ())):
                    t.record_stream(publish_stream)
                for t in cands:
                    t.record_stream(torch.cuda.current_stream())
        k = min(topk, width)
        if prefill_select:
            # context rows select as the engine's context indexer (`_run_packed_group` -> `select_prepared_scores` with
            # `is_prefill`): its kernels, its picks on tied scores
            picks = _engine_prefill_topk(logits, clen_i32, topk, heuristic, deterministic)
            if valid is None:
                return _sorted_valid(picks, clen_i32.long())[:, :k].contiguous(), cands
            from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
                finalize_selection_,
            )

            return finalize_selection_(picks, width, valid=valid, row_lengths=clen_i32)[
                :, :k
            ].contiguous(), cands
        # replicas take the deterministic GVR wherever it fits: the stable top-k's set and tie rule in one launch
        gvr = (heuristic or deterministic) and desc is not None and _selfsampling_fits(logits, k)
        # the self-sampling engine writes every entry of a row (a row of n_r <= k visible keys: identity, then -1), as
        # the engine's preallocated selection buffer relies on; the radix kernel's rows start from -1
        if gvr:
            out = torch.empty((n, k), dtype=torch.int32, device=w.device)
        else:
            out = torch.full((n, k), -1, dtype=torch.int32, device=w.device)
        if gvr:
            # the engine's hint-free self-sampling GVR top-k (`enable_heuristic_topk`): exact up to ties, one launch,
            # no cross-step state; per-row lengths are the visible lengths, the order of the picks is unspecified
            from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
                paged_finalize_sorts,
            )
            from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_varlen

            launch = {}
            fold = None
            if tp_chain:
                # Attention TP (the built-in `CSA2Indexer._select_paged_logits` TP selection chain, #22366): per row, a
                # programmatic dependent of the logits, at most four CTAs per row (the cluster family), whose rank-0 CTA
                # also runs the paged finalize below when this width sorts past the finalize's bitmap.
                launch = dict(pdl=_pdl(), r_cap=_GVR_ROW_CTAS)
                if valid is not None and paged_finalize_sorts(width) and k % 2 == 0 and k <= 1024:
                    fold = dict(valid=valid, visible=clen_i32, width=width, page=64, done=False)
                    if (
                        short_owner_scan
                        and six_row_owner
                        and deterministic
                        and launch["pdl"]
                        and ratio in (1, 2)
                    ):
                        launch["short_scan"] = True
                    launch["finalize"] = fold
                    if six_row_owner or (deterministic and n <= _GVR_FOLD_MAX_ROWS):
                        launch["r_cap"] = _GVR_FOLD_ROW_CTAS
            if rpr > 1 and ratio in (1, 4) and not tp_chain:
                # the self-sampling engine's compression ratios (ratio-2 layers: per row); as the engine's decode
                # top-k: the rows of one request in one group (`next_n`), each request's KV length in token space
                # (row j of a request sees `(kv - L + j + 1) // ratio` compressed positions)
                kv = (pos.view(-1, rpr)[:, -1].to(torch.int32) + 1).contiguous()
                selfsampling_topk_run_varlen(
                    logits,
                    kv,
                    out,
                    next_n=rpr,
                    compress_ratio=ratio,
                    max_seq_len=width * ratio,
                    wide_cta_rows=True,
                    deterministic=deterministic,
                )
            else:
                selfsampling_topk_run_varlen(
                    logits,
                    clen_i32,
                    out,
                    next_n=1,
                    compress_ratio=1,
                    max_seq_len=width,
                    wide_cta_rows=True,
                    deterministic=deterministic,
                    **launch,
                )
            if fold is not None and fold["done"]:
                return out, cands
        elif deterministic:
            # scores the GVR does not take (and the multi-CTA radix kernel's tie picks may differ between calls)
            stable_topk_(logits, out, torch.zeros_like(clen_i32), clen_i32)
        else:
            torch.ops.trtllm.cute_dsl_indexer_topk_decode(
                logits, clen_i32, out, k, 1, wide_fp32_rows=True, split_long_rows=True
            )
        if valid is None:
            return _sorted_valid(out, clen_i32.long()), cands
        from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import finalize_selection_

        # one launch: drops picks past the row's length or on an unmapped page, sorts ascending, pads with -1
        return finalize_selection_(
            out, width, valid=valid, row_lengths=clen_i32, shuffle=tp_chain
        ), cands

    def reference(
        self,
        q,
        w: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        max_positions: Optional[int] = None,
        cand_in: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        want_cand: Optional[Tuple[int, int]] = None,
        desc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        heuristic: bool = False,
        cand_sched: Optional[torch.Tensor] = None,
        publish_stream: Optional[torch.cuda.Stream] = None,
        publish_done: Optional[torch.cuda.Event] = None,
        logits_sched: Optional[torch.Tensor] = None,
        rows_per_request: int = 1,
        mask_unmapped: bool = False,
        cand_decode_topk: bool = False,
        split_rows: bool = False,
        prefill_select: bool = False,
        tp_chain: bool = False,
        masked_blocks: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        split_sched: Optional[tuple] = None,
        k4_padded: Optional[tuple] = None,
        full_logits_required: bool = False,
        reindex_pdl_hoist: bool = False,
        logits_pdl: bool = False,
        full_logits_evict_first: bool = False,
        full_logits_holes: Optional[torch.Tensor] = None,
        full_logits_early_loads: bool = False,
        reindex_warp_counts: bool = False,
        short_owner_scan: bool = False,
        after_logits: Optional[Callable[[], None]] = None,
    ):
        """The dense per-request oracle `csa2_indexer_topk` (segments rebuilt from `rid` on the host).

        With `cand_in`, the candidate consumer's reference. With `want_cand` the second result is the
        oracle's per-request candidate masks, not the kernel's `(positions, ids, counts)`. `max_positions`
        is ignored. Picks are `[n, min(topk, widest span)]`.
        """
        if cand_in is not None:
            from .csa2_indexer_candidates import consume_candidates

            return consume_candidates.reference(
                q,
                w,
                rid,
                index_pool,
                table,
                ratio,
                topk,
                cand_in,
                ((pos.long() + 1) // ratio).clamp(min=0),
            ), None
        block, blocks = want_cand if want_cand is not None else (0, 0)
        if mask_unmapped and bool((table < 0).any()):
            return _unmapped_masked_topk(
                dequantize_queries(q), w, pos, _segments(pos, rid), index_pool, table, ratio, topk,
                block, blocks, want_cand is not None,
            )  # fmt: skip
        return csa2_indexer_topk(
            dequantize_queries(q), w, pos, _segments(pos, rid), index_pool, table, ratio, topk,
            block, blocks, None, want_cand is not None,
        )  # fmt: skip

    def is_valid(
        self,
        q,
        w: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        max_positions: Optional[int] = None,
        cand_in: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        want_cand: Optional[Tuple[int, int]] = None,
        desc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        heuristic: bool = False,
        cand_sched: Optional[torch.Tensor] = None,
        publish_stream: Optional[torch.cuda.Stream] = None,
        publish_done: Optional[torch.cuda.Event] = None,
        logits_sched: Optional[torch.Tensor] = None,
        rows_per_request: int = 1,
        mask_unmapped: bool = False,
        cand_decode_topk: bool = False,
        split_rows: bool = False,
        prefill_select: bool = False,
        tp_chain: bool = False,
        masked_blocks: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        split_sched: Optional[tuple] = None,
        k4_padded: Optional[tuple] = None,
        full_logits_required: bool = False,
        reindex_pdl_hoist: bool = False,
        logits_pdl: bool = False,
        full_logits_evict_first: bool = False,
        full_logits_holes: Optional[torch.Tensor] = None,
        full_logits_early_loads: bool = False,
        reindex_warp_counts: bool = False,
        short_owner_scan: bool = False,
        after_logits: Optional[Callable[[], None]] = None,
    ) -> None:
        _is_valid_queries(
            q, w, pos, rid, index_pool, table, ratio, topk, bf16_weights=cand_in is not None
        )
        if desc is not None:
            blocks, context, vis, valid = desc
            n = w.shape[0]
            assert (
                blocks.dtype == torch.int32 and blocks.shape[0] == n and context.shape == (n, 1)
            ), "desc is the `csa2_indexer_descriptors` tuple of this step's rows"
            assert vis.dtype == torch.int32 and vis.shape == (n,) and valid.dtype == torch.bool
        assert not mask_unmapped or (desc is not None and cand_in is None), (
            "mask_unmapped masks the scored columns with the descriptors' page validity (not the consumer path)"
        )
        if masked_blocks is not None:
            assert mask_unmapped and not split_rows, (
                "masked_blocks replaces mask_unmapped's launch (DeepGEMM paged logits only)"
            )
            assert masked_blocks.dtype == torch.int32 and masked_blocks.shape == desc[0].shape, (
                "masked_blocks is the descriptors' DeepGEMM-masked table, laid out as their blocks"
            )
        if want_cand is not None:
            assert want_cand[0] == 8, (
                "candidate blocks are 8 keys (the sparse logits kernel's block)"
            )
        if cand_in is not None:
            assert (
                len(cand_in) == 3
                and cand_in[0].dtype == torch.int32
                and cand_in[0].shape[0] == w.shape[0]
            ), (
                "cand_in is the (positions, block_ids, counts) triple of a candidate-source layer, one row per query"
            )
        if full_logits_holes is not None:
            assert (
                desc is not None
                and full_logits_holes.dtype == torch.int32
                and full_logits_holes.shape == (w.shape[0],)
                and full_logits_holes.is_contiguous()
            ), "full_logits_holes is `csa2_indexer_holes` of desc's validity and visible lengths"


class Csa2IndexerTopkPrefill(OpWrapper):
    """`csa2_indexer_topk_decode` for context chunks: rows are scored in tiles of `tile` rows.

    `tile` bounds query rows per call. Full-prefix calls also fit padded logits in `logits_budget`
    FP32 elements when supplied. The concatenated tiles share a fixed width, `max_positions`, the largest
    reachable compressed position bound (`ceil(span / ratio)`, rounded up to 8), so tiles
    agree. Eager only (a tile loop and host sizes: no CUDA graph). `desc` (optional) is the rows' descriptors
    (`csa2_indexer_descriptors`, built once per owner and step): the page gathers are not redone per layer and the
    picks are finalized in one launch. `heuristic` is the engine's `enable_heuristic_topk`: wide rows select on the
    self-sampling GVR engine when set, on the exact radix kernel otherwise (exact either way, up to ties; with
    `deterministic`, as the decode form, ties are admitted lowest column first). A caller
    should hand only the table columns the step's spans reach (the engine's tables are `max_seq_len / 128` columns
    wide; every per-row gather is that wide).
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="ratio 1: a 330-row chunk after 700 tokens of history, tiles of 100 rows",
            spec=dict(ratio=1, hist=700, n=330, tile=100),
        ),
        Cell(
            why="ratio 2: a 330-row chunk after 1400 tokens of history, tiles of 100 rows",
            spec=dict(ratio=2, hist=1400, n=330, tile=100),
        ),
        Cell(
            why="dep2 context step: the step's descriptors, a table narrowed to the columns the span reaches, ratio 1",
            spec=dict(ratio=1, hist=900, n=600, tile=256, desc=True),
        ),
        Cell(
            why="dep2 context step: the step's descriptors, ratio 2",
            spec=dict(ratio=2, hist=1500, n=400, tile=256, desc=True),
        ),
        Cell(
            why="TP16 attention replicas: a deterministic context chunk, ratio 1, the step's descriptors",
            spec=dict(ratio=1, hist=900, n=600, tile=256, desc=True, deterministic=True),
        ),
    )
    note = "Same bands as `csa2_indexer_topk_decode`, candidate source and consumer included."

    def __call__(
        self,
        q,
        w: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        max_positions: int,
        cand_in: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        want_cand: Optional[Tuple[int, int]] = None,
        tile: int = 1024,
        desc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        heuristic: bool = True,
        deterministic: bool = False,
        logits_budget: int | None = None,
    ) -> tuple:
        n = w.shape[0]
        if cand_in is None and logits_budget is not None:
            columns = ceil_div(max_positions, 256) * 256
            tile = min(tile, mqa_logits_tile_rows(columns, logits_budget, 16))
        outs, cands = [], []
        for a in range(0, n, tile):
            b = min(a + tile, n)
            qa = (q[0][a:b], q[1][a:b]) if isinstance(q, tuple) else q[a:b]
            ci = None if cand_in is None else tuple(t[a:b] for t in cand_in)
            da = None if desc is None else tuple(t[a:b] for t in desc)
            o, c = csa2_indexer_topk_decode(
                qa,
                w[a:b],
                pos[a:b],
                rid[a:b],
                index_pool,
                table,
                ratio,
                topk,
                max_positions,
                ci,
                want_cand,
                da,
                heuristic,
                prefill_select=True,
                deterministic=deterministic,
            )
            outs.append(o)
            cands.append(c)
        cand = (
            None if want_cand is None else tuple(torch.cat([c[i] for c in cands]) for i in range(3))
        )
        return torch.cat(outs), cand

    def reference(
        self,
        q,
        w: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        max_positions: int,
        cand_in: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        want_cand: Optional[Tuple[int, int]] = None,
        tile: int = 1024,
        desc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        heuristic: bool = True,
        deterministic: bool = False,
        logits_budget: int | None = None,
    ) -> torch.Tensor:
        """`csa2_indexer_topk_decode.reference` over the whole chunk (tiling and `desc` do not change the result)."""
        return csa2_indexer_topk_decode.reference(
            q, w, pos, rid, index_pool, table, ratio, topk, max_positions, cand_in, want_cand
        )

    def is_valid(
        self,
        q,
        w: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        max_positions: int,
        cand_in: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        want_cand: Optional[Tuple[int, int]] = None,
        tile: int = 1024,
        desc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        heuristic: bool = True,
        deterministic: bool = False,
        logits_budget: int | None = None,
    ) -> None:
        # a candidate consumer takes bf16 head weights, as the decode form
        _is_valid_queries(
            q, w, pos, rid, index_pool, table, ratio, topk, bf16_weights=cand_in is not None
        )
        assert tile > 0 and max_positions % 8 == 0, (
            "max_positions is the span rounded up to a multiple of 8"
        )
        if (
            desc is not None
        ):  # `csa2_indexer_descriptors(table, rid, (pos + 1) // ratio, ratio)` of these rows
            assert len(desc) == 4 and desc[0].shape == (
                w.shape[0],
                table.shape[1] * (128 // ratio // 64),
            )


csa2_indexer_topk_decode = Csa2IndexerTopkDecode()
csa2_indexer_topk_prefill = Csa2IndexerTopkPrefill()
