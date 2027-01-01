# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generation rows' block selection over the NVFP4 index-K pages: the MSA-v1 Q8KV4 decode indexer.

Each sparse layer's index-K page holds the NVFP4 index keys of its 128 tokens, 72 bytes per token: E2M1 rows
[128, 64] (two elements per byte, low nibble first) then their E4M3 16-element scales [128, 8], global scale 1. The
decode producer writes them and the Q8KV4 decode indexer of MSA v1 (`msa_v1_q8kv4`, fetched from MiniMax-AI/MSA)
scores them straight from that layout.

A plan per (page table, lengths, query length, head count) is built outside capture (`Q8KV4Plans.plan`) and
cached; its length-dependent schedule is refreshed by one `update()` per forward, issued by the first sparse layer
that runs it, so CUDA graphs replay it. Per layer two kernels run before the attention, each launched as a
programmatic dependent of the one before:

* the score (`indexer_score`): on every layer but the one that refreshed the plan, the historical pages (written by
  earlier steps) are loaded before its grid-dependency wait;
* the select (`select`): top-16 per row, sorted, written token-major into the plan's table.

When the select's dependent waits on the grid dependency before it reads the table, the score releases the select once
each CTA has issued its last page load and the select releases its dependent right after its own wait.

The index Q of a pure decode step may instead come in the device's polling buffer (`IndexQPoll`): the QKV producer
writes it there, and the polling score kernel scores the historical pages as soon as it is in memory, before the
producer completes; its last CTA puts the buffer's NaN bytes back.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from . import indexer_score as _indexer_score
from . import select as _select

PAGE = 128
HEAD_DIM = 128
SF_VEC = 16
NVFP4_DATA_PAGE_BYTES = PAGE * HEAD_DIM // 2
NVFP4_SCALE_PAGE_BYTES = PAGE * HEAD_DIM // SF_VEC
# Bytes per token of an NVFP4 index-K page: 64 bytes of E2M1 plus 8 E4M3 scales.
NVFP4_INDEX_K_BYTES_PER_TOKEN = (NVFP4_DATA_PAGE_BYTES + NVFP4_SCALE_PAGE_BYTES) // PAGE
SUPPORTED_INDEX_HEADS = (1, 2, 4)
MAX_QUERY_LEN = 16
MAX_PAGES = 16384


@functools.lru_cache(maxsize=1)
def _msa_q8kv4_classes():
    """(the Q8KV4 decode indexer wrapper class, its shared plan class)."""
    from msa_v1_q8kv4.indexer.decode import BatchDecodeIndexerPlan
    from msa_v1_q8kv4.indexer.decode.q8kv4 import BatchDecodeIndexerWithPagedKVCacheWrapper

    return BatchDecodeIndexerWithPagedKVCacheWrapper, BatchDecodeIndexerPlan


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


class IndexQPoll:
    """The device's polling index-Q buffer.

    `index_q` [rows, 1, 128] float8_e4m3fn holds 0xFF in every byte between uses: a producer writes the step's index
    Q into it, the polling score kernel consumes it and its last CTA restores the 0xFF bytes. `pending` (host side,
    so also right while a CUDA graph is captured): a producer wrote it and no polling score kernel has consumed it
    yet; whoever ends the layer without that kernel calls `restore()`. `words` int32 [4]: [0] the kernel's arrival
    count (0 between launches), [1] polls that timed out into the grid-dependency wait (cumulative).
    """

    rows = 64

    def __init__(self, device: torch.device):
        self.index_q = torch.full(
            (self.rows, 1, HEAD_DIM), 0xFF, dtype=torch.uint8, device=device
        ).view(torch.float8_e4m3fn)
        self.words = torch.zeros(4, dtype=torch.int32, device=device)
        self.pending = False

    def owns(self, t: torch.Tensor) -> bool:
        """Whether `t` starts at this buffer (the producer wrote into it)."""
        return t.data_ptr() == self.index_q.data_ptr()

    def restore(self) -> None:
        """Rewrite the 0xFF bytes in stream order (the layer ran without the polling score kernel)."""
        self.index_q.view(torch.uint8).fill_(0xFF)
        self.pending = False


_INDEX_Q_POLLS: Dict[int, IndexQPoll] = {}


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def index_q_poll(device: torch.device) -> Optional[IndexQPoll]:
    """The device's polling index-Q buffer, once a plan that can poll has been built on it."""
    return _INDEX_Q_POLLS.get(_device_index(device))


@dataclass
class Q8KV4Plan:
    """One planned Q8KV4 decode-indexer launch geometry and the token-major table its select writes."""

    wrapper: object
    shared_plan: object
    batch: int
    query_len: int
    num_heads: int
    # [batch * query_len, num_heads, 16] int32, sorted ascending, -1 padded.
    out_token_major: torch.Tensor
    # The polling score kernel is built for this geometry (its rows fit the polling buffer).
    q_poll: bool
    first_layer: Optional[int] = None


class Q8KV4Plans:
    """The Q8KV4 decode-indexer plans of a decode target (built in the first, eager forward of each step shape and
    replayed by the graphs) and each layer's NVFP4 index-K view split into its E2M1 rows and E4M3 scales."""

    def __init__(self) -> None:
        self._plans: Dict[tuple, Q8KV4Plan] = {}
        self._index_k_views: Dict[int, tuple] = {}

    def index_k(self, i: int, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Layer `i`'s NVFP4 index-K pages `raw` [pages, 1, 128, 72] as (E2M1 rows, E4M3 scales), split once per
        pool view."""
        key = (raw.data_ptr(), tuple(raw.shape), raw.stride())
        cached = self._index_k_views.get(i)
        if cached is None or cached[0] != key:
            cached = (key, split_nvfp4_index_k(raw))
            self._index_k_views[i] = cached
        return cached[1]

    def plan(
        self,
        *,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_len: int,
        num_heads: int,
    ) -> Q8KV4Plan:
        """Return the cached plan for this geometry, building it (outside capture) if missing.

        Args:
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
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MiniMax-M3.1 NVFP4 index-K: no Q8KV4 indexer plan for batch {key[0]} x {query_len} queries before "
                "CUDA graph capture; the eager forward of the step shape builds it."
            )
        batch, max_pages = key[0], key[1]
        if not (
            int(num_heads) in SUPPORTED_INDEX_HEADS
            and 1 <= int(query_len) <= MAX_QUERY_LEN
            and 1 <= max_pages <= MAX_PAGES
        ):
            raise ValueError(
                f"the Q8KV4 decode indexer does not serve {num_heads} index head(s), {query_len} query tokens and "
                f"{max_pages} pages"
            )
        if not (block_table.is_contiguous() and seq_lens.is_contiguous()):
            raise ValueError("Q8KV4 indexer metadata must be contiguous")
        if block_table.dtype != torch.int32 or seq_lens.dtype != torch.int32:
            raise ValueError("Q8KV4 indexer metadata must be int32")
        wrapper_cls, plan_cls = _msa_q8kv4_classes()
        device = block_table.device
        shared_plan = plan_cls(
            seq_lens,
            max_pages=max_pages,
            num_index_heads=int(num_heads),
            query_length=int(query_len),
        )
        wrapper = wrapper_cls(
            use_cuda_graph=True, page_table_buffer=block_table, seq_lens_buffer=seq_lens
        )
        # The wrapper keeps a [heads, rows, max_pages] FP32 score buffer per plan unless one of that shape is already
        # in place; it gets a view of the shared arena instead, as one plan per CUDA graph batch size would otherwise
        # hold its own worst-case copy.
        wrapper._proxy_scores = _SCORE_ARENA.view(
            (int(num_heads), batch * int(query_len), max_pages), device
        )
        # Builds the stock score kernel for this geometry (outside capture); the plan's state is what the edited ones
        # read.
        wrapper.plan(
            block_table,
            seq_lens,
            num_index_heads=int(num_heads),
            query_length=int(query_len),
            shared_plan=shared_plan,
        )
        _indexer_score.extension(
            device, num_index_heads=int(num_heads), query_length=int(query_len), poll=False
        )
        q_poll = int(num_heads) * int(query_len) <= IndexQPoll.rows
        if q_poll:
            _indexer_score.extension(
                device, num_index_heads=int(num_heads), query_length=int(query_len), poll=True
            )
            _INDEX_Q_POLLS.setdefault(_device_index(device), IndexQPoll(device))
        plan = Q8KV4Plan(
            wrapper=wrapper,
            shared_plan=shared_plan,
            batch=batch,
            query_len=int(query_len),
            num_heads=int(num_heads),
            out_token_major=_select.new_table(batch * int(query_len), int(num_heads), device),
            q_poll=q_poll,
        )
        self._plans[key] = plan
        return plan


def _score(
    plan: Q8KV4Plan,
    q: torch.Tensor,
    data,
    scale,
    *,
    early: bool,
    release: bool,
    q_poll: Optional[IndexQPoll],
) -> torch.Tensor:
    """The Q8KV4 index scores of q [batch, Q, H, 128] into the wrapper's score buffer.

    `early`: issue the historical-page loads before the grid-dependency wait. `release`: each CTA releases the
    select once it has issued its last page load. `q_poll`: `q` is this polling buffer, written by the producer;
    the polling kernel scores the historical pages once it is in memory (with `early`) and restores the buffer.
    """
    proxy = plan.wrapper._proxy_score
    flags = (1 if early else 0) | (2 if release else 0)
    ext = _indexer_score.extension(
        q.device,
        num_index_heads=proxy._num_index_heads,
        query_length=proxy._query_length,
        poll=q_poll is not None,
    )
    args = (
        q,
        data,
        scale,
        proxy._page_table,
        proxy._seq_lens,
        proxy._workspace_buffer,
        proxy._sm_count,
        plan.wrapper._proxy_scores,
    )
    if q_poll is None:
        return ext._run(*args, flags)
    q_poll.pending = False
    return ext._run(*args, flags | 4, q_poll.words.data_ptr(), q_poll.index_q.numel() // 16)


def run_q8kv4(
    plan: Q8KV4Plan,
    idx_q: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor,
    *,
    layer_idx: int,
    release_dependents: bool,
    q_poll: Optional[IndexQPoll],
) -> torch.Tensor:
    """Select this layer's blocks for the planned generation rows.

    Args:
        plan: From `Q8KV4Plans.plan` for these rows.
        idx_q: [batch * query_len, num_heads, 128] float8_e4m3fn index queries, request-major.
        data / scale: The layer's NVFP4 index-K from split_nvfp4_index_k.
        layer_idx: The calling layer; the first one to run the plan refreshes its schedule once per forward.
        release_dependents: The score releases the select once each CTA has issued its last page load, and the select
            releases the next kernel right after its grid-dependency wait; only for a next kernel that waits on the
            grid dependency before it reads the table.
        q_poll: The device's polling buffer when the producer may have written `idx_q` into it. Used (and its
            `pending` cleared) only when the plan can poll, `idx_q` is that buffer and a producer wrote it;
            otherwise the caller restores it.

    Returns:
        [batch * query_len, num_heads, 16] int32, token-major and contiguous, ascending with -1 padding.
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
    if q_poll is not None and not (plan.q_poll and q_poll.pending and q_poll.owns(q)):
        q_poll = None
    wrapper = plan.wrapper
    _score(
        plan,
        q.view(plan.batch, plan.query_len, plan.num_heads, HEAD_DIM),
        data,
        scale,
        early=early,
        release=release_dependents,
        q_poll=q_poll,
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
    "IndexQPoll",
    "NVFP4_INDEX_K_BYTES_PER_TOKEN",
    "Q8KV4Plan",
    "Q8KV4Plans",
    "index_q_poll",
    "run_q8kv4",
    "split_nvfp4_index_k",
]
