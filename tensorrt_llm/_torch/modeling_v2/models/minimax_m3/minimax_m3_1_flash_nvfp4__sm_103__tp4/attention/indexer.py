# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): the MiniMax-M3.1 sm_103 DEP ModelCore's attention/indexer.py plus run_q8kv4's
# `release_dependents` argument (passed to the select); a ModelCore cannot import a sibling.
"""The generation rows' block selection over the NVFP4 index-K pages: the MSA-v1 Q8KV4 decode indexer.

Each sparse layer's index-K page holds the NVFP4 index keys of its 128 tokens, 72 bytes per token: E2M1 rows
[128, 64] (two elements per byte, low nibble first) then their E4M3 16-element scales [128, 8], global scale 1. The
decode producer writes them (`producer`) and the Q8KV4 decode indexer of MSA v1 (`msa_v1_q8kv4`, fetched from
MiniMax-AI/MSA) scores them straight from that layout.

A plan per (page table, lengths, query length, head count) is built in `prepare()`, outside capture, and cached in
the step metadata; its length-dependent schedule is refreshed by one `update()` per forward, issued by the first
sparse layer that runs it, so CUDA graphs replay it. The shared schedule gives each score CTA a share of equal cost,
a request boundary inside a share counting `COST_PARTITION_PAGES` pages (`cost_plan`).

Per layer, three kernels run, each launched as a programmatic dependent of the one before:

* the score (`indexer_score`: the indexer's score kernel built with the next span's first pages issued at the end of
  a span, the page table read a 32-page chunk ahead, and, on every layer but the one that refreshed the plan, the
  historical pages (written by earlier steps) loaded before its grid-dependency wait); each CTA releases the select
  once it has issued its last page load;
* the select (`select`): top-16 per row, sorted, written token-major into the table the decode attention is bound
  to;
* the attention (`q8kv4_decode`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from . import cost_plan as _cost_plan
from . import indexer_score as _indexer_score
from . import select as _select

PLAN_CACHE_KEY = "minimax_m31_tp4_q8kv4_indexer"

PAGE = 128
HEAD_DIM = 128
TOPK = 16
SF_VEC = 16
NVFP4_DATA_PAGE_BYTES = PAGE * HEAD_DIM // 2
NVFP4_SCALE_PAGE_BYTES = PAGE * HEAD_DIM // SF_VEC
# Bytes per token of an NVFP4 index-K page: 64 bytes of E2M1 plus 8 E4M3 scales.
NVFP4_INDEX_K_BYTES_PER_TOKEN = (NVFP4_DATA_PAGE_BYTES + NVFP4_SCALE_PAGE_BYTES) // PAGE
SUPPORTED_INDEX_HEADS = (1, 2, 4)
MAX_QUERY_LEN = 16
MAX_PAGES = 16384
SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
# A request boundary inside a score CTA's share counts this many pages when the shares are cut.
COST_PARTITION_PAGES = 8


@functools.lru_cache(maxsize=1)
def _msa_q8kv4_classes():
    """(the Q8KV4 decode indexer wrapper class, the cost-partitioned shared plan class)."""
    from msa_v1_q8kv4.indexer.decode import BatchDecodeIndexerPlan
    from msa_v1_q8kv4.indexer.decode.q8kv4 import BatchDecodeIndexerWithPagedKVCacheWrapper

    return BatchDecodeIndexerWithPagedKVCacheWrapper, _cost_plan.plan_class(
        BatchDecodeIndexerPlan, COST_PARTITION_PAGES
    )


def split_nvfp4_index_k(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split an NVFP4 index-K view into its E2M1 rows and E4M3 scales.

    Args:
        raw: [num_pages, 1, 128, 72] uint8 view of the index-K pool (any page stride, each page contiguous).

    Returns:
        (data [num_pages, 128, 64] uint8, scale [num_pages, 128, 8] float8_e4m3fn), both sharing the pool's page
        stride.
    """
    if raw.dim() != 4 or tuple(raw.shape[1:]) != (1, PAGE, NVFP4_INDEX_K_BYTES_PER_TOKEN):
        raise ValueError(f"unexpected NVFP4 index-K view shape {tuple(raw.shape)}")
    if (
        raw.dtype != torch.uint8
        or raw.stride(3) != 1
        or raw.stride(2) != NVFP4_INDEX_K_BYTES_PER_TOKEN
    ):
        raise ValueError("NVFP4 index-K view must be uint8 with contiguous pages")
    num_pages, page_stride, base = int(raw.shape[0]), raw.stride(0), raw.storage_offset()
    data = torch.as_strided(
        raw, (num_pages, PAGE, HEAD_DIM // 2), (page_stride, HEAD_DIM // 2, 1), base
    )
    scale = torch.as_strided(
        raw,
        (num_pages, PAGE, HEAD_DIM // SF_VEC),
        (page_stride, HEAD_DIM // SF_VEC, 1),
        base + NVFP4_DATA_PAGE_BYTES,
    ).view(torch.float8_e4m3fn)
    return data, scale


class _ScoreArena:
    """Process-wide FP32 score buffers shared by every Q8KV4 plan on a device.

    Each plan's score writes [heads, rows, max_pages] scores that its own select consumes right away, and all plans
    run on one stream, so they can share storage. A buffer is never freed or resized, since captured graphs keep its
    address; a plan that needs more than the largest one gets a new, larger buffer.
    """

    def __init__(self):
        self._buffers: Dict[torch.device, List[torch.Tensor]] = {}

    def view(self, shape: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
        numel = shape[0] * shape[1] * shape[2]
        buffers = self._buffers.setdefault(device, [])
        for buffer in buffers:
            if buffer.numel() >= numel:
                return buffer[:numel].view(shape)
        buffer = torch.empty(numel, dtype=torch.float32, device=device)
        buffers.append(buffer)
        return buffer.view(shape)


_SCORE_ARENA = _ScoreArena()


@dataclass
class Q8KV4Plan:
    """One planned Q8KV4 decode-indexer launch geometry and the token-major table its select writes."""

    wrapper: object
    shared_plan: object
    batch: int
    query_len: int
    num_heads: int
    # [batch * query_len, num_heads, 16] int32, sorted ascending, -1 padded; the decode attention reads it in place.
    out_token_major: torch.Tensor
    first_layer: Optional[int] = None


def q8kv4_supported(
    *,
    num_heads: int,
    num_kv_heads: int,
    query_len: int,
    max_pages: int,
    capability: Tuple[int, int],
) -> bool:
    """Whether the Q8KV4 decode indexer serves this geometry."""
    return (
        num_heads == num_kv_heads
        and num_heads in SUPPORTED_INDEX_HEADS
        and 1 <= query_len <= MAX_QUERY_LEN
        and 1 <= max_pages <= MAX_PAGES
        and tuple(capability) in SUPPORTED_CAPABILITIES
    )


def get_or_plan(
    plan_cache: dict,
    *,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_len: int,
    num_heads: int,
) -> Q8KV4Plan:
    """Return the cached plan for this geometry, building it (outside capture) if missing.

    Args:
        plan_cache: The step metadata's dict the plans live in.
        block_table: [batch, max_pages] int32 page table, contiguous; bound by address.
        seq_lens: [batch] int32 lengths including this step's tokens, contiguous; bound by address and re-read by
            every update().
        query_len: Query tokens per request.
        num_heads: Index heads on this rank, one per KV head.
    """
    key = (
        int(block_table.shape[0]),
        int(block_table.shape[1]),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        int(query_len),
        int(num_heads),
    )
    plan = plan_cache.get(key)
    if plan is not None:
        return plan
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"MiniMax-M3.1 NVFP4 index-K: no Q8KV4 indexer plan for batch {key[0]} x {query_len} queries before "
            "CUDA graph capture; prepare() builds it."
        )
    if not (block_table.is_contiguous() and seq_lens.is_contiguous()):
        raise ValueError("Q8KV4 indexer metadata must be contiguous")
    if block_table.dtype != torch.int32 or seq_lens.dtype != torch.int32:
        raise ValueError("Q8KV4 indexer metadata must be int32")
    wrapper_cls, plan_cls = _msa_q8kv4_classes()
    batch, max_pages = int(block_table.shape[0]), int(block_table.shape[1])
    shared_plan = plan_cls(
        seq_lens, max_pages=max_pages, num_index_heads=int(num_heads), query_length=int(query_len)
    )
    wrapper = wrapper_cls(
        use_cuda_graph=True, page_table_buffer=block_table, seq_lens_buffer=seq_lens
    )
    # The wrapper allocates a [heads, rows, max_pages] FP32 score buffer unless one of that shape is already set. Give
    # it a view of the shared arena, so the plans of the CUDA graph batch sizes do not each hold a worst-case copy.
    wrapper._proxy_scores = _SCORE_ARENA.view(
        (int(num_heads), batch * int(query_len), max_pages), block_table.device
    )
    # Builds the family's score kernel for this geometry (outside capture) and the plan state that `indexer_score`'s
    # kernel reads.
    wrapper.plan(
        block_table,
        seq_lens,
        num_index_heads=int(num_heads),
        query_length=int(query_len),
        shared_plan=shared_plan,
    )
    _indexer_score.extension(
        block_table.device, num_index_heads=int(num_heads), query_length=int(query_len)
    )
    plan = Q8KV4Plan(
        wrapper=wrapper,
        shared_plan=shared_plan,
        batch=batch,
        query_len=int(query_len),
        num_heads=int(num_heads),
        out_token_major=_select.new_table(
            batch * int(query_len), int(num_heads), block_table.device
        ),
    )
    plan_cache[key] = plan
    return plan


def _score(plan: Q8KV4Plan, q: torch.Tensor, data, scale, *, early: bool) -> torch.Tensor:
    """The Q8KV4 index scores of q [batch, Q, H, 128] into the wrapper's score buffer, on the score kernel.

    `early`: issue the historical-page loads before the grid-dependency wait (every layer but the one whose plan
    refresh is this kernel's predecessor).
    """
    proxy = plan.wrapper._proxy_score
    flags = (1 if early else 0) | 2
    ext = _indexer_score.extension(
        q.device, num_index_heads=proxy._num_index_heads, query_length=proxy._query_length
    )
    return ext._run(
        q,
        data,
        scale,
        proxy._page_table,
        proxy._seq_lens,
        proxy._workspace_buffer,
        proxy._sm_count,
        plan.wrapper._proxy_scores,
        flags,
    )


def run_q8kv4(
    plan: Q8KV4Plan,
    idx_q: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor,
    *,
    layer_idx: int,
    release_dependents: bool = False,
) -> torch.Tensor:
    """Select this layer's blocks for the planned generation rows.

    Args:
        plan: From get_or_plan for these rows.
        idx_q: [batch * query_len, num_heads, 128] float8_e4m3fn index queries, request-major.
        data / scale: The layer's NVFP4 index-K from split_nvfp4_index_k.
        layer_idx: The calling layer; the first one to run the plan refreshes its schedule once per forward.
        release_dependents: The select releases its dependent (the decode attention) right after its
            grid-dependency wait.

    Returns:
        [batch * query_len, num_heads, 16] int32, token-major and contiguous, ascending with -1 padding: the table the
        decode attention reads in place.
    """
    total_q = plan.batch * plan.query_len
    if tuple(idx_q.shape) != (total_q, plan.num_heads, HEAD_DIM):
        raise ValueError(
            f"index Q {tuple(idx_q.shape)} does not match the planned ({total_q}, {plan.num_heads}, {HEAD_DIM})"
        )
    if plan.first_layer is None:
        plan.first_layer = int(layer_idx)
    if int(layer_idx) == plan.first_layer:
        plan.shared_plan.update()
    # The layer that refreshed the plan has the refresh right before its score kernel, so only the other layers may
    # start historical-page loads before the dependency wait.
    early = int(layer_idx) != plan.first_layer
    q = idx_q if idx_q.is_contiguous() else idx_q.contiguous()
    wrapper = plan.wrapper
    _score(
        plan, q.view(plan.batch, plan.query_len, plan.num_heads, HEAD_DIM), data, scale, early=early
    )
    return _select.select_token_major(
        wrapper._proxy_scores,
        wrapper._num_valid_pages,
        plan.out_token_major,
        rows=total_q,
        heads=plan.num_heads,
        release_dependents=release_dependents,
    )


__all__ = [
    "COST_PARTITION_PAGES",
    "NVFP4_INDEX_K_BYTES_PER_TOKEN",
    "PLAN_CACHE_KEY",
    "Q8KV4Plan",
    "get_or_plan",
    "q8kv4_supported",
    "run_q8kv4",
    "split_nvfp4_index_k",
]
