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

"""Shared-prompt generation attention for ``n``-sample requests with speculative decoding.

The children of an ``n``-sample request (``beam_width == 1``) are independent requests that map
the same leading prompt pages when KV-cache block reuse lets them share the parent's blocks. The
regular decode kernel reads that prompt once per child; for a long prompt the shared prefix
dominates the step.

This library splits a generation step into two parts and merges them by log-sum-exp. Rows whose
block tables start with identical pages form a group; the group's common full pages are read once
for all of its queries (``Fa4Prefix``, no mask: every shared token precedes every query), and
every row attends its own remaining pages (``Fa4Tail``, causal). Both parts use FlashAttention-4
(SM90, SM100, SM103) or Triton (``TritonPrefix`` and ``TritonTail``, any bf16 tensor-core GPU).
The step writes K/V into the row's own pages at ``kv_len - q_len + j``, as the regular kernel does, so
the two paths are interchangeable step by step. Kernels: ``shared_prefix_fa4``,
``shared_prefix_triton``.

Scope: generation-only batches with a linear draft (``q_len = 1 + K`` tokens per row, ``q_len >=
MIN_Q_LEN``) of a dense GQA/MHA model on SM90, SM100 and SM103 (FlashAttention-4) or SM80 and newer
(Triton, validated on SM120), bf16 paged KV cache of KV cache manager V2, no sliding window,
sinks, custom masks, beam search or tree drafts. Every other batch is declined and
the regular kernel runs. The draft layers run on the same metadata with the draft KV manager
swapped in. With the Triton kernels, their single-token steps take the shared path when the draft
layer has the target's attention shape and the rows of a prompt share leading pages of the draft
cache; otherwise, and with FlashAttention-4, they are declined.

Planning (grouping, the prefix request tables) is host work in ``TrtllmAttentionMetadata.prepare``
(``plan_step``); the groups change only when the batch's requests or their shared pages do. Each
batch size owns fixed-address device tables, refreshed with a few asynchronous copies when the
groups change, so a CUDA graph captured with this library serves any batch of its size: rows
without a shared prefix, and sharing groups beyond the ``MAX_GROUPS_ENV`` capacity, are attended
through the tail call alone. A sharing group is kept only if the size gate (``COST_MODEL``) says
reading its prefix once pays; an eager batch without any such group is declined.

Under the overlap scheduler the host KV length can exceed the true (device) length by up to K, so
the host page tables only bound the work: the tail tables and the write positions come from the
device KV lengths. Rejected drafts need no handling, their stale K/V is overwritten by the next step.

RoPE: a module that applies RoPE itself hands no ``pos_embd_params`` to the backend and the library
sees rotated Q/K. A module that fuses RoPE into the attention op (Qwen2, Llama, ...) hands them
over, and the library then rotates Q and the step's K while writing them (``rope_write_kv_paged``),
reading the op's own cos/sin table at the device position ``kv_len - q_len + j``. Supported for
NeoX-style rotation, no scaling or linear scaling and a full or partial rotary dim that is a power
of two; every other rotary variant is declined and the regular kernel runs.

Opt in with ``TLLM_FMHA_LIBS=+sampling_shared_prefix``.
"""

from __future__ import annotations

import dataclasses
import math
import os
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.host_completion import host_completion_event
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantMode

from .flash_attn4_kernels import (
    fused_rope_supported,
    generation_splits,
    page_layout,
    rope_write_kv_paged,
    rotary_dim,
)
from .interface import FmhaPhase
from .phased import FmhaParams, PhasedFmha
from .registry import fmha_lib
from .shared_prefix_fa4 import (
    Fa4Prefix,
    Fa4Tail,
    PrefixGroups,
    fa4_prefix_splits,
    fa4_shared_prefix_attention,
    fa4_supported,
    prefix_request_tables,
)
from .shared_prefix_triton import TritonPrefix, TritonTail, triton_prefix_splits, triton_supported

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.layer_config import AttentionLayerConfig
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

LIB_NAME = "sampling_shared_prefix"
"""Registry name."""

SAMPLING_KEY = LIB_NAME + "_sampling"
"""Key of the per-metadata plan state in ``TrtllmAttentionMetadata.fmha_plan_caches``."""

MIN_Q_LEN = 4
"""Fewest query tokens per row (1 + draft tokens). The FA4 prefix tile takes the queries of a whole
group; rows with fewer tokens leave too little of it filled for sharing to pay."""
MAX_GROUPS_ENV = "TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS"
DEFAULT_MAX_GROUPS = 8
"""Sharing groups the prefix call of a batch size can hold (capped at half the rows). FA4 launches
blocks for every padded request, so the padded group count stays small; the rows of further groups
are attended through the tail call alone."""
MIN_GROUP_ENV = "TLLM_SAMPLING_SHARED_PREFIX_MIN_GROUP"
DEFAULT_MIN_GROUP = 2
"""Fewest rows of a sharing group."""
MIN_SHARED_ENV = "TLLM_SAMPLING_SHARED_PREFIX_MIN_SHARED_TOKENS"
"""Fixed smallest shared prefix (tokens) of a sharing group; replaces the cost model. 0 keeps
every group, a very large value none."""


def _kernel_backend(head_dim: int, dtype: torch.dtype, device) -> Optional[str]:
    """The kernel backend of this GPU and attention shape, or None when none can run.

    Use FlashAttention-4 on SM90, SM100 and SM103 when available. Otherwise use Triton paged
    attention on GPUs with bf16 tensor cores. Triton splits KV for the shared prefix only."""
    if fa4_supported(head_dim, dtype, device):
        return "fa4"
    if triton_supported(head_dim, dtype, device):
        return "triton"
    return None


COST_MODEL = dict(mha_min_saved_bytes=8.0e6, gqa_min_saved_bytes=0.0)
"""Size gate of a sharing group: the group shares its prefix when the KV bytes it saves per layer,
``(rows - 1) * shared tokens * kv_bytes_per_token`` (``group_saved_bytes``), reach the threshold of
its attention type (MHA: as many KV heads as query heads; GQA otherwise).

With MHA, sharing costs more than it saves on small groups with short prefixes, so a group must
save a minimum number of bytes. GQA reads fewer KV bytes per query head, so its gains and losses
are small either way and every group shares."""


def _is_v2_manager(kv_cache_manager) -> bool:
    return hasattr(kv_cache_manager, "index_mapper")


def _table_rows(metadata: "TrtllmAttentionMetadata", num_rows: int) -> torch.Tensor:
    """Row of the host block table of each generation row (context-free batch).

    The V2 manager keeps the table indexed by the request's slot in its index mapper.
    """
    manager: "KVCacheManagerV2" = metadata.kv_cache_manager
    request_ids = metadata.request_ids
    if request_ids is None or len(request_ids) < num_rows:
        raise RuntimeError(f"{LIB_NAME}: the batch's request ids are required with KV manager V2.")
    beam_stride = int(manager.max_beam_width)
    return torch.tensor(
        [manager.index_mapper.get_index(request_ids[i]) * beam_stride for i in range(num_rows)],
        dtype=torch.int64,
    )


def _kv_manager_supported(kv_cache_manager) -> bool:
    """Whether the manager exposes the per-layer pool view and the host
    block-offset table this library reads."""
    if kv_cache_manager is None:
        return False
    for attr in ("get_buffers", "host_kv_cache_block_offsets", "kv_factor", "tokens_per_block"):
        if not hasattr(kv_cache_manager, attr):
            return False
    if getattr(kv_cache_manager, "kv_factor", 0) != 2:
        return False
    # The layer-first pool layout (recurrent-state caches) encodes offsets
    # differently; those managers never run dense attention anyway.
    if getattr(kv_cache_manager, "is_linear_attention", False):
        return False
    # With per-layer page tables (SWA scratch reuse, mixed page sizes or storage layouts in one
    # lifecycle group) the block-offset table is indexed by local layer, not by the lifecycle
    # group this library reads, and the layers of a group do not share one table.
    if getattr(kv_cache_manager, "_use_per_layer_page_tables", False):
        return False
    return True


def has_active_plan(metadata: "TrtllmAttentionMetadata") -> bool:
    """Whether ``prepare`` planned the current batch for this library.

    The FMHA selection cache keys on batch shape alone, so this state is part
    of its key: without it, a selection made on a step that had no plan would
    be reused on steps that do.
    """
    state = metadata.fmha_plan_caches.get(SAMPLING_KEY)
    return state is not None and state.plan is not None


def has_draft_plan(metadata: "TrtllmAttentionMetadata") -> bool:
    """Whether ``prepare`` planned the draft layer's single-token steps of the current batch.

    Part of the FMHA selection cache key as well: a draft step on the same batch shape is served
    by this library when its groups are planned and by the regular kernel when they are not.
    """
    state = metadata.fmha_plan_caches.get(SAMPLING_KEY)
    return (
        state is not None
        and state.draft_buffers is not None
        and state.draft_manager_ref is not None
    )


@dataclass
class StepStats:
    """Cumulative counts of generation requests per decode step ("request-steps").

    A generation request decoded in a step adds 1 to ``request_steps``; one that decodes for 100
    steps adds 100. Updated on the host, once per step. CUDA graph padding rows and attention-DP
    dummy requests are not counted, and the executor calls ``reset_step_stats`` at the end of its
    warm-up.
    """

    request_steps: int = 0
    """Generation requests decoded, summed over steps."""
    shareable_request_steps: int = 0
    """Of those, requests that share at least one full prompt page with another request of the
    step (before the size gate and the group limit). Counted only on steps the library groups;
    steps it declines before grouping (a prefill in the batch, mixed or short query lengths) add to
    ``request_steps`` only."""
    shared_request_steps: int = 0
    """Of those, requests attended through a shared-prefix group: counted when the library runs the
    step (eagerly, or by replaying a CUDA graph captured with it), not when it plans it."""

    def as_dict(self) -> dict:
        return {
            "requestSteps": self.request_steps,
            "shareableRequestSteps": self.shareable_request_steps,
            "sharedRequestSteps": self.shared_request_steps,
        }


_step_stats: dict = {}
"""id(KV cache manager) -> (weak reference to the manager, its ``StepStats``); an entry is dropped
when its manager is freed."""


def _drop_stats(ref: weakref.ref, key: int) -> None:
    entry = _step_stats.get(key)
    if entry is not None and entry[0] is ref:
        del _step_stats[key]


def _stats_for(kv_cache_manager) -> Optional[StepStats]:
    """The counters of ``kv_cache_manager``, or None for a manager without weak-reference support
    (holding it strongly would keep its pools alive)."""
    key = id(kv_cache_manager)
    entry = _step_stats.get(key)
    if entry is None or entry[0]() is not kv_cache_manager:
        try:
            ref = weakref.ref(kv_cache_manager, lambda ref: _drop_stats(ref, key))
        except TypeError:
            return None
        entry = _step_stats[key] = (ref, StepStats())
    return entry[1]


def step_stats(kv_cache_manager=None) -> StepStats:
    """Cumulative counters (a copy) of the steps attended on ``kv_cache_manager``'s cache; without
    a manager, summed over every live manager of the process."""
    total = StepStats()
    for ref, stats in list(_step_stats.values()):
        manager = ref()
        if manager is None or (kv_cache_manager is not None and manager is not kv_cache_manager):
            continue
        total.request_steps += stats.request_steps
        total.shareable_request_steps += stats.shareable_request_steps
        total.shared_request_steps += stats.shared_request_steps
    return total


def reset_step_stats(kv_cache_manager=None) -> None:
    """Zero the counters of ``kv_cache_manager``; without a manager, of every manager."""
    if kv_cache_manager is None:
        _step_stats.clear()
    else:
        _step_stats.pop(id(kv_cache_manager), None)


_PADDING_REQUEST_ID_FLOOR = 1 << 63
"""CUDA graph padding rows carry request ids at the top of the uint64 range, after the real rows."""
_ADP_DUMMY_REQUEST_ID = 0
"""``ATTENTION_DP_DUMMY_REQUEST_ID``: the placeholder request of an idle attention-DP rank."""


def _generation_request_ids(metadata: "TrtllmAttentionMetadata", rows: int) -> Optional[list]:
    request_ids = metadata.request_ids
    if request_ids is None:
        return None
    start = int(metadata.num_contexts)
    return list(request_ids[start : start + rows])


def _num_real_rows(metadata: "TrtllmAttentionMetadata", rows: int) -> int:
    """Generation rows that are neither CUDA graph padding nor attention-DP dummies."""
    request_ids = _generation_request_ids(metadata, rows)
    if request_ids is None:
        return rows
    n = len(request_ids)
    while n and request_ids[n - 1] >= _PADDING_REQUEST_ID_FLOOR:  # padding is appended last
        n -= 1
    return n - request_ids[:n].count(_ADP_DUMMY_REQUEST_ID)


def _real_row_mask(metadata: "TrtllmAttentionMetadata", rows: int) -> Optional[np.ndarray]:
    """[rows] bool: the rows ``_num_real_rows`` counts; None when every row is real."""
    request_ids = _generation_request_ids(metadata, rows)
    if request_ids is None:
        return None
    ids = np.array(request_ids, dtype=np.uint64)
    mask = (ids < _PADDING_REQUEST_ID_FLOOR) & (ids != _ADP_DUMMY_REQUEST_ID)
    return None if mask.all() else mask


def _record_step(metadata: "TrtllmAttentionMetadata", state: Optional["_SamplingState"]) -> None:
    rows = int(metadata.num_generations)
    if rows <= 0 or metadata.kv_cache_manager is None:
        return
    stats = _stats_for(metadata.kv_cache_manager)
    if stats is None:
        return
    grouping = state.step_grouping if state is not None else None
    if grouping is None:
        stats.request_steps += _num_real_rows(metadata, rows)
        return
    if state.stats_grouping is not grouping:
        # Padding and dummy rows never join a group (``_build_grouping``'s ``groupable``).
        # The real-row count changes only with the step's requests; ``_advance`` makes a new
        # grouping whenever a row crosses a page boundary, so key it on the request ids.
        if state.real_rows_key is not state.table_rows_key or state.table_rows_key is None:
            state.real_rows_key = state.table_rows_key
            state.real_rows = _num_real_rows(metadata, rows)
        state.stats_grouping = grouping
        state.stats_counts = (
            state.real_rows,
            int(grouping.shareable_rows.sum()),
            int((~grouping.prefix_empty).sum()),
        )
    real, shareable, shared = state.stats_counts
    stats.request_steps += real
    stats.shareable_request_steps += shareable
    if state.plan is None or not shared:
        return
    if metadata.is_cuda_graph and state.captured:
        # The step replays a graph captured with this library; no Python runs for it.
        stats.shared_request_steps += shared
    else:
        state.pending_shared = (stats, shared)  # counted by ``_commit_shared`` if the step runs


def _commit_shared(state: "_SamplingState") -> None:
    """Count the step's shared rows once the library attends it (first layer of the step)."""
    if state.pending_shared is not None:
        stats, shared = state.pending_shared
        stats.shared_request_steps += shared
        state.pending_shared = None


def plan_step(metadata: "TrtllmAttentionMetadata") -> None:
    """Per-step host planning, called from ``TrtllmAttentionMetadata.prepare``.

    Groups the rows that share leading prompt pages and derives the prefix tables
    from the host block offsets the manager just filled. Runs before any forward
    of the step, so under CUDA graphs it precedes capture and replay.
    """
    state = metadata.fmha_plan_caches.get(SAMPLING_KEY)
    if state is not None:
        state.plan = None
        state.step_grouping = None
        state.pending_shared = None
        state.draft_manager_ref = None
    if sampling_metadata_eligible(metadata):
        _plan_sampling_step(metadata)
        state = metadata.fmha_plan_caches.get(SAMPLING_KEY)
    _record_step(metadata, state)
    if state is not None and state.captured and state.plan is None:
        # A graph captured with this library would replay stale tables.
        raise RuntimeError(
            f"{LIB_NAME}: CUDA graph metadata captured with the n-sample path no longer "
            "satisfies its preconditions."
        )


# --------------------------------------------------------------------------- #
# Grouping
# --------------------------------------------------------------------------- #
@dataclass
class _Grouping(PrefixGroups):
    """Row grouping of one batch composition and the prefix tables derived from it.

    Rows whose block tables start with the same full pages form a sharing group
    that reads those pages once (``prefix``); every other row joins a single
    placeholder group whose prefix call runs over one token and is masked out
    of the merge. The prefix tables are in ``perm`` order (the rows of a group
    are contiguous there).

    A grouping stays valid while the batch keeps the same rows, the block
    table still holds every page it read (each row's pages up to its last
    one), and each row keeps the same number of full pages before its first
    token of the step: block tables only grow, so nothing it holds can change
    otherwise. The page check catches a row whose pages changed without any
    length changing: a new request in a recycled slot, or pages released and
    allocated again (preemption, resume from a lower cache tier). When rows
    cross a page boundary the groups stay valid unless a group's shared run
    was cut by its members' full pages (``capped_keys``) and that limit moved.
    """

    version: int
    """Changes whenever the groups or the prefix tables change."""
    num_rows: int
    table_rows: np.ndarray
    """[rows] int64: host block-table row of each batch row."""
    private_from: np.ndarray
    """[rows] int64: index of the page holding the row's first token of this step.
    Pages before it may be shared."""
    q_len: int
    """Query tokens per row: 1 + draft tokens."""
    last_pages: np.ndarray
    """[rows] int64: index of the page holding the row's last token of this step."""
    num_sharing: int
    """Groups that share at least one page."""
    num_placeholder_rows: int
    shared_tokens: int
    """Prompt tokens read once per group instead of once per row, summed over rows."""
    perm: np.ndarray
    """[rows] int64: batch row of each grouped position."""
    is_identity: bool
    key_of_row: np.ndarray
    """[rows] int64: first-page key of each row."""
    capped_keys: np.ndarray
    """Keys of multi-row first pages whose members also agree on the page after
    their shared run, so the run may grow with their smallest full-page count."""
    shareable_rows: np.ndarray
    """[rows] bool, batch order: the row shares at least one full page before its first token of
    the step with another row (a candidate group, before the size gate and the group limit)."""
    key_caps: np.ndarray
    """[keys] int64: smallest full-page count of each key's rows."""
    shared_g: np.ndarray
    """[rows] int64, grouped order: shared pages of the row's group."""
    prefix_empty: np.ndarray
    """[rows] bool, grouped order: the row sits in the placeholder group."""


def _indptr(counts: np.ndarray) -> np.ndarray:
    indptr = np.zeros(counts.size + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return indptr


def _build_grouping(
    version: int,
    table_rows: np.ndarray,
    pages_all: np.ndarray,
    kv_lens: np.ndarray,
    tokens_per_block: int,
    *,
    max_sharing_groups: Optional[int],
    padded_groups: Optional[int],
    q_len: int,
    group_pays: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    groupable: Optional[np.ndarray] = None,
) -> _Grouping:
    """Group rows by common leading pages and build the prefix tables.

    Two rows share a prefix when their block tables start with the same pool
    page. A group's shared pages are the longest common run of full pages that
    lie entirely before every member's first token of the step; everything after
    that run stays private to the row.

    Args:
        pages_all: [rows, pages] int64 page tables covering every row's pages.
        kv_lens: [rows] int64, >= q_len; the KV length including this step's
            ``q_len`` tokens (the host value; under speculative decoding it may
            exceed the true length by up to the draft length).
        q_len: query tokens per row.
        max_sharing_groups: keep at most this many sharing groups (those that
            save the most page reads; ties go to the lower first page); the
            rows of the others join the placeholder group. None keeps all.
        padded_groups: with a value, the prefix call always gets exactly this
            many groups: the sharing groups, the placeholder group (possibly
            without rows) and empty padding groups. Without one, the
            placeholder group exists only when it has rows.
        group_pays: ``(rows, shared tokens)`` of the candidate groups -> which of
            them share; the rows of the others join the placeholder group.
        groupable: [rows] bool; rows marked False (CUDA graph padding, attention-DP
            dummies) never join a group. None: every row may.
    """
    i64 = np.int64
    pages_all = np.asarray(pages_all, dtype=i64)
    kv_lens = np.asarray(kv_lens, dtype=i64)
    table_rows = np.asarray(table_rows, dtype=i64)
    rows, width = pages_all.shape
    row_ids = np.arange(rows, dtype=i64)
    last_pages = (kv_lens + tokens_per_block - 1) // tokens_per_block - 1
    private_from = np.maximum(kv_lens - q_len, 0) // tokens_per_block

    first_pages = pages_all[:, 0].copy()
    group_keys = first_pages
    if groupable is not None and not groupable.all():
        # A key no page can take, distinct per row, keeps those rows out of every group.
        group_keys = first_pages.copy()
        excluded = np.flatnonzero(~groupable)
        group_keys[excluded] = -1 - np.arange(excluded.size, dtype=i64)
    _, leader, key_of_row, members = np.unique(
        group_keys, return_index=True, return_inverse=True, return_counts=True
    )
    key_of_row = key_of_row.reshape(-1)
    num_keys = leader.size
    cap = np.full(num_keys, width, dtype=i64)
    np.minimum.at(cap, key_of_row, private_from)
    multi = members > 1
    shared = np.zeros(num_keys, dtype=i64)
    capped_keys = np.zeros(0, dtype=i64)
    if multi.any():
        # Compare one page past the cap as well (the page of the step's first token,
        # which every row has): a run that also covers it may grow with the cap.
        span = int(cap[multi].max()) + 1
        cols = pages_all[:, :span]
        same = cols == cols[leader[key_of_row]]
        same &= np.arange(span, dtype=i64) <= cap[key_of_row][:, None]
        # Length of each row's leading run of pages equal to its group leader's.
        run = np.where(same.all(axis=1), span, np.argmin(same, axis=1))
        common = np.full(num_keys, span, dtype=i64)
        np.minimum.at(common, key_of_row, run)
        shared = np.where(multi, np.minimum(common, cap), 0)
        capped_keys = np.flatnonzero(multi & (common > cap))

    sharing = np.flatnonzero(shared > 0)
    shareable_rows = shared[key_of_row] > 0
    if group_pays is not None and sharing.size:
        sharing = sharing[group_pays(members[sharing], shared[sharing] * tokens_per_block)]
    if max_sharing_groups is not None and sharing.size > max_sharing_groups:
        saved = shared[sharing] * (members[sharing] - 1)
        sharing = sharing[np.argsort(-saved, kind="stable")[:max_sharing_groups]]
    # Sharing groups in order of their first row; the placeholder group last.
    sharing = sharing[np.argsort(leader[sharing], kind="stable")]
    num_sharing = int(sharing.size)
    rank = np.full(num_keys, num_sharing, dtype=i64)
    rank[sharing] = np.arange(num_sharing, dtype=i64)
    row_group = rank[key_of_row]
    in_sharing = row_group < num_sharing
    row_shared = np.where(in_sharing, shared[key_of_row], 0)
    perm = np.argsort(row_group, kind="stable")

    group_sizes = members[sharing]
    group_shared = shared[sharing]
    num_placeholder_rows = rows - int(group_sizes.sum())
    if num_sharing:
        lead_pages = pages_all[leader[sharing], : int(group_shared.max())]
        sharing_pages = lead_pages[np.arange(lead_pages.shape[1]) < group_shared[:, None]]
    else:
        sharing_pages = np.zeros(0, dtype=i64)
    # Any valid page serves the placeholder: its output is masked out.
    placeholder_page = (
        int(first_pages[perm[rows - num_placeholder_rows]])
        if num_placeholder_rows
        else int(first_pages[0])
    )
    if padded_groups is None:
        extra = 1 if num_placeholder_rows else 0
        sizes = np.concatenate([group_sizes, np.full(extra, num_placeholder_rows, dtype=i64)])
    else:
        extra = padded_groups - num_sharing
        if extra < 1:
            raise RuntimeError(
                f"{LIB_NAME}: {num_sharing} sharing groups leave no room for the placeholder "
                f"group in {padded_groups} padded groups."
            )
        sizes = np.concatenate(
            [group_sizes, [num_placeholder_rows], np.zeros(extra - 1, dtype=i64)]
        )
    return _Grouping(
        version=version,
        num_rows=rows,
        table_rows=table_rows,
        private_from=private_from,
        q_len=q_len,
        last_pages=last_pages,
        num_groups=num_sharing + extra,
        num_sharing=num_sharing,
        num_placeholder_rows=num_placeholder_rows,
        shared_tokens=int((group_shared * group_sizes).sum()) * tokens_per_block,
        perm=perm,
        is_identity=bool((perm == row_ids).all()),
        key_of_row=key_of_row,
        capped_keys=capped_keys,
        shareable_rows=shareable_rows,
        key_caps=cap,
        shared_g=row_shared[perm],
        qo_indptr=_indptr(sizes * q_len),
        prefix_indptr=_indptr(np.concatenate([group_shared, np.ones(extra, dtype=i64)])),
        prefix_indices=np.concatenate(
            [sharing_pages, np.full(extra, placeholder_page, dtype=i64)]
        ).astype(np.int32),
        prefix_last_page_len=np.concatenate(
            [np.full(num_sharing, tokens_per_block, dtype=np.int32), np.ones(extra, dtype=np.int32)]
        ),
        prefix_empty=~in_sharing[perm],
    )


def _advance(
    grouping: _Grouping, private_from: np.ndarray, last_pages: np.ndarray
) -> Optional[_Grouping]:
    """``grouping`` after its rows crossed a page boundary, or None when the groups
    themselves may have changed (a capped shared run may have grown)."""
    if grouping.capped_keys.size:
        caps = grouping.key_caps.copy()
        caps[grouping.capped_keys] = int(last_pages.max()) + 1
        np.minimum.at(caps, grouping.key_of_row, private_from)
        if not np.array_equal(caps[grouping.capped_keys], grouping.key_caps[grouping.capped_keys]):
            return None
    return dataclasses.replace(grouping, private_from=private_from, last_pages=last_pages)


@dataclass
class _StepBuffers:
    """Fixed-address step inputs of one batch size.

    The grouping's row order, shared page counts, placeholder mask and the prefix
    request tables live in device tensors that a captured graph reads; ``upload``
    stages them in page-locked buffers and copies them asynchronously whenever the
    groups change (``prepare`` issues it, so it precedes the replay on the stream).
    The tail tables are rebuilt on the device every step (``Fa4Tail.build_tables``).
    """

    rows: int
    num_groups: int
    prefix: Fa4Prefix
    tail: Fa4Tail
    perm: torch.Tensor
    """[rows] int64: batch row of each grouped position."""
    shared: torch.Tensor
    """[rows] int32, grouped order: shared pages of the row's group."""
    empty: torch.Tensor
    """[rows] bool, grouped order: the row's prefix state is a placeholder."""
    staging: tuple
    copied: torch.cuda.Event
    pending: bool = False
    uploaded_version: int = -1
    backend: str = "fa4"
    """Kernel backend of ``prefix`` and ``tail`` (``fa4`` or ``triton``)."""
    max_pages: int = 0
    """Width of the page tables the buffers were sized for."""

    @classmethod
    def create(
        cls,
        rows: int,
        q_len: int,
        shape: tuple,
        max_groups: int,
        max_pages: int,
        tokens_per_block: int,
        device: torch.device,
        backend: str = "fa4",
    ) -> "_StepBuffers":
        num_heads, num_kv_heads, head_dim = shape
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        num_groups = min(max_groups, rows // 2) + 1
        tokens = rows * q_len
        if backend == "triton":
            prefix_cls, tail_cls, tail_splits = TritonPrefix, TritonTail, 1  # tail: no split-KV
            splits = triton_prefix_splits(
                prefix_cls.num_requests_for(num_groups, tokens, q_len), num_heads, num_sms
            )
        else:
            prefix_cls, tail_cls = Fa4Prefix, Fa4Tail
            splits = fa4_prefix_splits(rows, q_len, num_heads, num_kv_heads, num_sms)
            tail_splits = generation_splits(rows, num_heads, num_kv_heads, q_len, num_sms)
        prefix = prefix_cls(
            tokens,
            num_heads,
            head_dim,
            q_len,
            prefix_cls.num_requests_for(num_groups, tokens, q_len) * splits,
            max_pages,
            torch.bfloat16,
            device,
            tokens_per_block,
            splits=splits,
        )
        tail = tail_cls(
            rows,
            q_len,
            num_heads,
            head_dim,
            max_pages,
            torch.bfloat16,
            device,
            splits=tail_splits,
        )
        perm = torch.zeros((rows,), dtype=torch.int64, device=device)
        shared = torch.zeros((rows,), dtype=torch.int32, device=device)
        empty = torch.zeros((rows,), dtype=torch.bool, device=device)
        pinned = prefer_pinned()
        staging = tuple(
            torch.zeros(t.shape, dtype=t.dtype, pin_memory=pinned)
            for t in (perm, shared, empty, *prefix.table_arrays())
        )
        return cls(
            rows=rows,
            num_groups=num_groups,
            prefix=prefix,
            tail=tail,
            perm=perm,
            shared=shared,
            empty=empty,
            staging=staging,
            copied=host_completion_event("fence"),
            backend=backend,
            max_pages=max_pages,
        )

    def upload(self, grouping: _Grouping) -> None:
        """Stage the grouping's tables and copy them to the device buffers."""
        if self.pending:
            # The previous copies out of the staging buffers must have run.
            self.copied.synchronize()
        prefix = self.prefix
        host = (
            grouping.perm,
            grouping.shared_g,
            grouping.prefix_empty,
            *prefix_request_tables(
                grouping,
                prefix.tokens_per_block,
                prefix.chunk_tokens,
                prefix.num_requests,
                prefix.block_tables.shape[1],
                splits=prefix.splits,
            ),
        )
        devices = (self.perm, self.shared, self.empty, *prefix.table_arrays())
        for staging, device, values in zip(self.staging, devices, host):
            staging.numpy()[...] = values
            device.copy_(staging, non_blocking=True)
        self.copied.record()
        self.pending = True
        self.uploaded_version = grouping.version


@dataclass
class _SamplingPlan:
    """Host-side description of one n-sample generation step, shared by all layers."""

    step: int
    grouping: _Grouping

    @property
    def num_rows(self) -> int:
        return self.grouping.num_rows

    @property
    def q_len(self) -> int:
        return self.grouping.q_len


@dataclass
class _SamplingState:
    pool_index: int
    page_scale: int
    page_div: int
    num_pages: int
    shape: tuple
    """(heads, kv_heads, head_dim) of the attention layers the plan serves: the KV heads and head
    size of the KV cache manager's first layer, the query heads from the model's query heads per KV
    head (``max_num_heads_per_kv``). Each layer checks its own shape against it (``_is_supported``),
    so the buffers and the size gate always describe the model of this executor."""
    kv_dtype: torch.dtype
    manager_ref: Optional[weakref.ref] = None
    """The KV-cache manager the plan describes. The draft layers of one-model
    speculative decoding run on this metadata with the draft manager swapped in;
    they must not use the target's plan."""
    pool_generation: int = -1
    """KV-cache manager ``pool_generation`` that ``num_pages`` was read against."""
    buffers: Optional[_StepBuffers] = None
    draft_buffers: Optional[_StepBuffers] = None
    """q_len = 1 variant of ``buffers`` for the draft layer's chained steps."""
    draft_logged: bool = False
    """The first draft-layer call that the library served was logged."""
    draft_plan_logged: bool = False
    """The first draft plan was logged."""
    draft_manager_ref: Optional[weakref.ref] = None
    """The separate draft KV-cache manager the draft buffers were planned from this step."""
    draft_cache_ref: Optional[weakref.ref] = None
    """The draft KV-cache manager that ``draft_layout`` and ``draft_pool_pages`` were read from."""
    draft_layout: Optional[tuple] = None
    """(pool index, page scale, page divisor) of the draft manager's first layer; None when its
    pool does not fit the plan's KV heads and head size."""
    draft_pool_pages: Optional[int] = None
    """Pages of the draft manager's pool."""
    draft_grouping: Optional[_Grouping] = None
    draft_pages: Optional[np.ndarray] = None
    """[rows, pages] draft host block-table entries ``draft_grouping`` was built from."""
    draft_table_rows: Optional[np.ndarray] = None
    plan: Optional[_SamplingPlan] = None
    grouping: Optional[_Grouping] = None
    grouping_pages: Optional[np.ndarray] = None
    """[rows, pages] host block-table entries ``grouping`` was built from."""
    table_rows_key: Optional[tuple] = None
    table_rows: Optional[np.ndarray] = None
    step_counter: int = 0
    grouping_counter: int = 0
    captured: bool = False
    tables_step: int = -1
    """Step whose tail tables ``Fa4Tail.build_tables`` last wrote."""
    tables_captured: bool = False
    logged: bool = False
    ran: bool = False
    step_grouping: Optional[_Grouping] = None
    """Grouping of the current step; None when the step was declined before grouping."""
    stats_grouping: Optional[_Grouping] = None
    """Grouping that ``stats_counts`` describes (``_record_step``)."""
    stats_counts: tuple = ()
    pending_shared: Optional[tuple] = None
    real_rows_key: Optional[tuple] = None
    """``table_rows_key`` (the step's request ids) that ``real_rows`` was counted for."""
    real_rows: int = 0
    """(counters, shared rows) of the planned step, counted when the library attends it."""


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def check_env() -> None:
    """Parse the library's integer settings, so that a malformed value fails when the model is
    built rather than inside a forward."""
    for name in (MAX_GROUPS_ENV, MIN_GROUP_ENV, MIN_SHARED_ENV):
        try:
            _int_env(name, 0)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {os.environ[name]!r}.") from None


def group_saved_bytes(rows: np.ndarray, tokens: np.ndarray, shape: tuple) -> np.ndarray:
    """KV bytes per layer that sharing groups of ``rows`` rows and ``tokens`` shared tokens do not
    read again: every row but one would read the shared prefix (K and V, bf16)."""
    _, num_kv_heads, head_dim = shape
    rows = np.asarray(rows, dtype=np.float64)
    tokens = np.asarray(tokens, dtype=np.float64)
    return (rows - 1) * tokens * (4 * num_kv_heads * head_dim)


def _min_saved_bytes(shape: tuple) -> float:
    num_heads, num_kv_heads, _ = shape
    key = "mha_min_saved_bytes" if num_heads == num_kv_heads else "gqa_min_saved_bytes"
    return COST_MODEL[key]


def _group_filter(q_len: int, shape: tuple) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Which candidate groups ``(rows, shared tokens)`` of a model with attention ``shape`` (heads,
    KV heads, head size) share: the env threshold if set, else the cost model (``COST_MODEL``);
    never a group below the minimum size."""
    min_group = _int_env(MIN_GROUP_ENV, DEFAULT_MIN_GROUP)
    fixed = os.environ.get(MIN_SHARED_ENV, "").strip()

    def pays(rows: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        wide = rows >= min_group
        if fixed:
            return wide & (tokens >= int(fixed))
        return wide & (group_saved_bytes(rows, tokens, shape) >= _min_saved_bytes(shape))

    return pays


def sampling_metadata_eligible(metadata: "TrtllmAttentionMetadata") -> bool:
    """Batch-level preconditions of the n-sample path (KV-cache manager V2 only).

    They depend only on the batch shape and the model configuration, so they
    hold on every replay of a CUDA graph that was captured with this path.
    """
    return (
        metadata.beam_width == 1
        and metadata.num_generations > 1
        and metadata.num_contexts == 0
        and not metadata.is_cross
        and not metadata.enable_helix
        # use_spec_decoding is not tested: the model forward leaves it set after
        # every step, so it says nothing about the next one. A tree draft is
        # declined, a linear draft is the q_len > 1 path.
        and not metadata.is_spec_dec_tree
        and not metadata.is_spec_dec_dynamic_tree
        and metadata.kv_cache_block_offsets is not None
        and metadata.kv_cache_params is not None
        and metadata.kv_cache_params.use_cache
        and _is_v2_manager(metadata.kv_cache_manager)
        and _kv_manager_supported(metadata.kv_cache_manager)
    )


def _sampling_q_len(metadata: "TrtllmAttentionMetadata", rows: int) -> int:
    """Query tokens per generation row of a context-free batch, or 0 when the
    rows do not all carry the same number (the batch is declined then).

    Speculative decoding gives every generation request ``1 + draft tokens``
    tokens; the executor keeps that count uniform across a batch. Eager batches
    are checked against the per-request lengths, CUDA graph batches are uniform
    by construction.
    """
    tokens = metadata.num_tokens
    if rows <= 0 or tokens % rows:
        return 0
    q_len = tokens // rows
    if q_len > 1 and not metadata.is_cuda_graph:
        seq_lens = metadata.seq_lens
        if seq_lens is None or not bool((seq_lens[:rows] == q_len).all()):
            return 0
    return q_len


def _sampling_table_rows(
    state: _SamplingState, metadata: "TrtllmAttentionMetadata", rows: int
) -> np.ndarray:
    """``_table_rows`` cached while the batch keeps the same requests.

    A change of requests also drops the grouping: slots are recycled, so new requests can sit in
    the old rows with block-table entries that still compare equal.
    """
    request_ids = metadata.request_ids
    cache_key = tuple(request_ids[:rows]) if request_ids is not None else None
    if cache_key is None or cache_key != state.table_rows_key:
        state.table_rows = _table_rows(metadata, rows).numpy()
        if cache_key != state.table_rows_key:
            state.grouping = None
        state.table_rows_key = cache_key
    assert state.table_rows is not None
    return state.table_rows


def _pages_unchanged(
    saved: Optional[np.ndarray], offsets: np.ndarray, table_rows: np.ndarray, last_pages: np.ndarray
) -> bool:
    """Whether the host block table still holds every page a grouping read.

    Args:
        saved: [rows, pages] block-table entries the grouping was built from.
        offsets: [table rows, max pages] the host block table of the pool.
        table_rows: [rows] block-table row of each batch row.
        last_pages: [rows] the grouping's last page index of each row; entries past it
            were not read and may change.
    """
    if saved is None or saved.shape[0] != table_rows.size:
        return False
    width = saved.shape[1]
    read = np.arange(width) <= last_pages[:, None]
    return bool(((offsets[table_rows, :width] == saved) | ~read).all())


def _plan_draft_buffers(
    state: "_SamplingState",
    metadata: "TrtllmAttentionMetadata",
    grouping: _Grouping,
    kv_lens: np.ndarray,
    q_len: int,
    backend: str,
    rows: int,
    tokens_per_block: int,
    device: torch.device,
    eager: bool,
) -> None:
    """Groups for the draft layer's single-token steps, from the DRAFT KV manager's own block table.

    One-model speculative decoding with a separate draft cache runs the draft layer on its own
    manager: other page ids, and no promise that the rows of a prompt share them. The groups are
    therefore built again from that manager's host block table (the rows whose leading draft pages
    are identical share), capped at the same page as the target step's groups (``q_len`` of the
    target step, which is at or before every position a chained draft step attends from), and the
    request tables are made for one query token per row. An eager step whose draft pages do not
    share is left to the regular kernel; a CUDA graph step is always planned, as its graph is
    captured with this path."""
    state.draft_manager_ref = None
    draft_manager = getattr(metadata, "draft_kv_cache_manager", None)
    if (
        draft_manager is None
        or draft_manager is metadata.kv_cache_manager
        or not _is_v2_manager(draft_manager)
        or not _kv_manager_supported(draft_manager)
        or int(draft_manager.tokens_per_block) != tokens_per_block
    ):
        return
    shim = SimpleNamespace(kv_cache_manager=draft_manager, request_ids=metadata.request_ids)
    if state.draft_cache_ref is None or state.draft_cache_ref() is not draft_manager:
        # A new draft manager: read its layout and pool once, and drop what was built from the
        # old one. A pool of another shape leaves ``draft_layout`` unset, so the layer is skipped.
        state.draft_cache_ref = weakref.ref(draft_manager)
        state.draft_layout = state.draft_pool_pages = None
        state.draft_grouping = state.draft_pages = state.draft_table_rows = None
        first_layer = min(draft_manager.layer_offsets)
        pool = draft_manager.get_buffers(first_layer, kv_layout="HND")
        if pool is not None and (int(pool.size(2)), int(pool.size(4))) == (
            state.shape[1],
            state.shape[2],
        ):
            state.draft_layout = page_layout(shim, first_layer)
            state.draft_pool_pages = int(pool.size(0))
    layout = state.draft_layout
    if layout is None:
        return
    table_rows = _table_rows(shim, rows).numpy()
    offsets = draft_manager.host_kv_cache_block_offsets.numpy()[layout[0], :, 0, :]
    last_pages = (kv_lens - 1) // tokens_per_block
    private_from = (kv_lens - q_len) // tokens_per_block
    old = state.draft_grouping
    # The grouping reads the pages before each row's first token of the step. The last block of
    # the draft cache is freed and grown again when drafts are rejected, so the check stops at
    # ``private_from``, not at the last page.
    same_rows = (
        old is not None
        and old.num_rows == rows
        and np.array_equal(state.draft_table_rows, table_rows)
        and _pages_unchanged(state.draft_pages, offsets, table_rows, old.private_from)
    )
    if (
        not same_rows
        or not np.array_equal(old.private_from, private_from)
        or not np.array_equal(old.last_pages, last_pages)
    ):
        width = int(last_pages.max()) + 1
        host_pages = offsets[table_rows, :width]
        advanced = _advance(old, private_from, last_pages) if same_rows else None
        if advanced is None:
            pages_all = np.clip(
                host_pages.astype(np.int64) * layout[1] // layout[2],
                0,
                state.draft_pool_pages - 1,
            )
            state.grouping_counter += 1
            built = _build_grouping(
                state.grouping_counter,
                table_rows,
                pages_all,
                kv_lens,
                tokens_per_block,
                max_sharing_groups=state.buffers.num_groups - 1,
                padded_groups=state.buffers.num_groups,
                q_len=q_len,
                group_pays=_group_filter(1, state.shape),
                groupable=_real_row_mask(metadata, rows),
            )
            advanced = dataclasses.replace(
                built, q_len=1, qo_indptr=(built.qo_indptr // q_len).astype(np.int32)
            )
        state.draft_grouping = advanced
        state.draft_pages = host_pages
        state.draft_table_rows = table_rows
    if eager and state.draft_grouping.num_sharing == 0:
        return
    draft = state.draft_buffers
    max_pages = int(draft_manager.host_kv_cache_block_offsets.size(-1))
    if (
        draft is None
        or draft.rows != rows
        or draft.backend != backend
        or draft.max_pages != max_pages
    ):
        draft = state.draft_buffers = _StepBuffers.create(
            rows,
            1,
            state.shape,
            state.buffers.num_groups - 1,
            max_pages,
            tokens_per_block,
            device,
            backend,
        )
    if state.draft_grouping.version != draft.uploaded_version:
        draft.upload(state.draft_grouping)
    state.draft_manager_ref = weakref.ref(draft_manager)
    if not state.draft_plan_logged:
        state.draft_plan_logged = True
        g = state.draft_grouping
        logger.info(
            f"{LIB_NAME}: draft layer planned from the draft KV manager: {g.num_sharing} sharing "
            f"groups, {g.num_placeholder_rows} rows without a shared prefix"
        )


def _plan_sampling_step(metadata: "TrtllmAttentionMetadata") -> None:
    """Plan an n-sample generation step: group the rows and derive the prefix tables.

    An eager batch whose sharing groups do not pay is declined (the regular kernel
    runs). A CUDA graph batch is always planned, because its graph is captured
    with this path: rows without a shared prefix take the placeholder group.
    """
    rows = metadata.num_generations
    q_len = _sampling_q_len(metadata, rows)
    if q_len < MIN_Q_LEN:
        return
    device = metadata.kv_cache_block_offsets.device
    state = metadata.fmha_plan_caches.get(SAMPLING_KEY)
    tokens_per_block = int(metadata.tokens_per_block)
    host_offsets = metadata.host_kv_cache_block_offsets
    assert host_offsets is not None
    kv_cache_manager = metadata.kv_cache_manager
    generation = getattr(kv_cache_manager, "pool_generation", 0)
    if state is None:
        first_layer = min(kv_cache_manager.layer_offsets)
        pool_index, page_scale, page_div = page_layout(metadata, first_layer)
        # HND pool view: [pages, 2, kv_heads, tokens_per_block, head_dim].
        pool = kv_cache_manager.get_buffers(first_layer, kv_layout="HND")
        num_kv_heads, head_dim = int(pool.size(2)), int(pool.size(4))
        state = _SamplingState(
            pool_index=pool_index,
            page_scale=page_scale,
            page_div=page_div,
            num_pages=int(pool.size(0)),
            shape=(num_kv_heads * int(metadata.max_num_heads_per_kv), num_kv_heads, head_dim),
            kv_dtype=pool.dtype,
            manager_ref=weakref.ref(kv_cache_manager),
            pool_generation=generation,
        )
        metadata.fmha_plan_caches[SAMPLING_KEY] = state
    elif state.pool_generation != generation:
        first_layer = min(kv_cache_manager.layer_offsets)
        pool = kv_cache_manager.get_buffers(first_layer, kv_layout="HND")
        state.num_pages = int(pool.size(0))
        state.pool_generation = generation
        state.grouping = None
    backend = _kernel_backend(state.shape[2], state.kv_dtype, device)
    if backend is None:
        return
    eager = not metadata.is_cuda_graph
    buffers = state.buffers
    if buffers is not None and (
        rows != buffers.rows or q_len != buffers.tail.q_len or backend != buffers.backend
    ):
        if not eager:
            raise RuntimeError(
                f"{LIB_NAME}: CUDA graph metadata planned for {buffers.rows} rows got {rows}."
            )
        buffers = None  # an eager batch changed shape: new fixed-address buffers below
    if buffers is None:
        buffers = state.buffers = _StepBuffers.create(
            rows,
            q_len,
            state.shape,
            _int_env(MAX_GROUPS_ENV, DEFAULT_MAX_GROUPS),
            int(host_offsets.size(-1)),
            tokens_per_block,
            device,
            backend,
        )
        state.grouping = None
    state.step_counter += 1

    kv_lens = np.maximum(metadata.kv_lens_runtime[:rows].numpy(), q_len).astype(np.int64)
    table_rows = _sampling_table_rows(state, metadata, rows)
    # Pages that may be shared end before the row's first token of this step; the
    # row's own pages run to the page of its last token.
    private_from = (kv_lens - q_len) // tokens_per_block
    last_pages = (kv_lens - 1) // tokens_per_block
    offsets = host_offsets.numpy()[state.pool_index, :, 0, :]
    grouping = state.grouping
    same_rows = (
        grouping is not None
        and grouping.num_rows == rows
        and grouping.q_len == q_len
        and np.array_equal(grouping.table_rows, table_rows)
        and _pages_unchanged(state.grouping_pages, offsets, table_rows, grouping.last_pages)
    )
    if (
        not same_rows
        or not np.array_equal(grouping.private_from, private_from)
        or not np.array_equal(grouping.last_pages, last_pages)
    ):
        width = int(last_pages.max()) + 1
        # Fancy indexing copies: the snapshot does not follow later table writes.
        host_pages = offsets[table_rows, :width]
        advanced = _advance(grouping, private_from, last_pages) if same_rows else None
        if advanced is None:
            pages_all = np.clip(
                host_pages.astype(np.int64) * state.page_scale // state.page_div,
                0,
                state.num_pages - 1,
            )
            state.grouping_counter += 1
            advanced = _build_grouping(
                state.grouping_counter,
                table_rows,
                pages_all,
                kv_lens,
                tokens_per_block,
                max_sharing_groups=buffers.num_groups - 1,
                padded_groups=buffers.num_groups,
                q_len=q_len,
                group_pays=_group_filter(q_len, state.shape),
                groupable=_real_row_mask(metadata, rows),
            )
        grouping = state.grouping = advanced
        state.grouping_pages = host_pages
    state.step_grouping = grouping
    if eager and grouping.num_sharing == 0:
        # No group passes the size gate: the library would only add its fixed cost.
        return

    state.plan = _SamplingPlan(step=state.step_counter, grouping=grouping)
    if grouping.version != buffers.uploaded_version:
        buffers.upload(grouping)
    if q_len > 1 and backend == "triton":
        _plan_draft_buffers(
            state,
            metadata,
            grouping,
            kv_lens,
            q_len,
            backend,
            rows,
            tokens_per_block,
            device,
            eager,
        )
    if not state.logged:
        state.logged = True
        logger.info(
            f"{LIB_NAME}: n-sample step with {rows} rows in {grouping.num_sharing} sharing "
            f"groups ({grouping.num_placeholder_rows} rows without a shared prefix), "
            f"{grouping.shared_tokens} prompt tokens read once per group, "
            f"{buffers.num_groups} prefix groups"
        )


@fmha_lib(LIB_NAME)
class SamplingSharedPrefixFmha(PhasedFmha):
    """Generation-phase library for n-sample requests; see the module docstring."""

    supports_workspace_reclamation = False
    step_stats_field = "sharedPrefixAttnStats"

    @classmethod
    def plan_step(cls, metadata: "TrtllmAttentionMetadata") -> None:
        # The module-level planner (also the tests' entry point).
        plan_step(metadata)

    @classmethod
    def selection_cache_key(cls, metadata: "TrtllmAttentionMetadata") -> tuple[bool, bool]:
        return has_active_plan(metadata), has_draft_plan(metadata)

    @classmethod
    def step_stats(cls, kv_cache_manager: object) -> dict[str, int]:
        return step_stats(kv_cache_manager).as_dict()

    @classmethod
    def reset_step_stats(cls, kv_cache_manager: object) -> None:
        reset_step_stats(kv_cache_manager)

    def __init__(self, attn: "AttentionLayerConfig"):
        super().__init__(attn)
        check_env()
        self._pool_views: dict[int, torch.Tensor] = {}
        # (pool index, scale, divisor) of this layer; fixed for the manager lifetime.
        self._layout: Optional[tuple[int, int, int]] = None
        # The KV-cache manager and pool generation the cached pool views and
        # layout belong to. After memory estimation the executor either replaces
        # the manager or expands its pools in place, and CUDA graph warmup runs
        # this library with the estimation pool first.
        self._manager_ref: Optional[weakref.ref] = None
        self._pool_generation: int = -1

    def _bind_manager(self, metadata: "TrtllmAttentionMetadata") -> None:
        manager = metadata.kv_cache_manager
        generation = getattr(manager, "pool_generation", 0)
        if (
            self._manager_ref is None
            or self._manager_ref() is not manager
            or self._pool_generation != generation
        ):
            self._pool_views.clear()
            self._layout = None
            self._manager_ref = weakref.ref(manager)
            self._pool_generation = generation

    @classmethod
    def _is_available(cls, attn: "AttentionLayerConfig") -> bool:
        if (
            getattr(attn, "is_mla_enable", False)
            or getattr(attn, "sparse_params", None) is not None
        ):
            return False
        if getattr(attn, "predicted_tokens_per_seq", 1) != 1:
            return False
        if getattr(attn, "attention_chunk_size", None):
            return False
        head_dim = getattr(attn, "head_dim", 0)
        num_heads = getattr(attn, "num_heads", 0)
        num_kv_heads = getattr(attn, "num_kv_heads", 0) or 0
        if head_dim not in (64, 128):
            return False
        if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
            return False
        if QuantMode(getattr(attn, "quant_mode", 0)).has_kv_cache_quant():
            return False
        position_type = PositionEmbeddingType(getattr(attn, "position_embedding_type", 0))
        if position_type.is_rope():
            if not fused_rope_supported(attn):
                return False
        elif position_type != PositionEmbeddingType.learned_absolute:
            # ALiBi, relative, GLM and deferred embeddings are applied inside the attention op,
            # which this library bypasses.
            return False
        return True

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        if phase == FmhaPhase.CONTEXT:
            return False
        if not sampling_metadata_eligible(metadata):
            return False
        if PositionEmbeddingType(getattr(self.attn, "position_embedding_type", 0)).is_rope():
            # The rotary table must cover every position the batch can reach.
            max_seq_len = metadata.max_seq_len
            if max_seq_len is None or max_seq_len > (
                self.attn.rotary_cos_sin.numel() // rotary_dim(self.attn)
            ):
                return False
        if forward_args.attention_input_type == AttentionInputType.context_only:
            return False
        if not (forward_args.is_fused_qkv and k is None and v is None):
            return False
        if not forward_args.update_kv_cache:
            return False
        if forward_args.attention_mask != PredefinedAttentionMask.CAUSAL:
            return False
        if forward_args.attention_mask_data is not None or forward_args.attention_sinks is not None:
            return False
        if forward_args.relative_attention_bias is not None:
            return False
        if forward_args.out_scale is not None or forward_args.output_sf is not None:
            return False
        if q.dtype != torch.bfloat16:
            return False
        window = forward_args.attention_window_size
        if (
            window is not None
            and metadata.max_seq_len is not None
            and window < metadata.max_seq_len
        ):
            return False
        sampling_state = metadata.fmha_plan_caches.get(SAMPLING_KEY)
        # prepare() declines batches the library does not serve.
        if sampling_state is None or sampling_state.plan is None:
            return False
        # The plan describes the target model's KV cache. The draft layers of
        # one-model speculative decoding run on this metadata with the draft
        # manager swapped in (and with different token counts); they take the
        # regular kernel.
        attn = self.attn
        draft_step = False
        if (
            sampling_state.draft_buffers is not None
            and sampling_state.draft_manager_ref is not None
            and sampling_state.plan.q_len > 1
            and q.shape[0] == sampling_state.plan.num_rows
            and sampling_state.draft_manager_ref() is metadata.kv_cache_manager
        ):
            # A chained draft step on the planned separate draft manager.
            if page_layout(metadata, attn.layer_idx) != sampling_state.draft_layout:
                return False
            draft_step = True
        if not draft_step:
            manager_ref = sampling_state.manager_ref
            if manager_ref is None or manager_ref() is not metadata.kv_cache_manager:
                return False
        layer_shape = (attn.num_heads, attn.num_kv_heads, attn.head_dim)
        if layer_shape != sampling_state.shape:
            # A layer of another shape than the one the step buffers were sized for (a model with
            # mixed attention shapes, or KV heads replicated across tensor-parallel ranks, where
            # the query heads per KV head of a rank differ from the model's).
            logger.warning_once(
                f"{LIB_NAME}: layer {attn.layer_idx} has (heads, kv_heads, head_dim) "
                f"{layer_shape}, the plan {sampling_state.shape}; the regular kernel serves it.",
                key=f"{LIB_NAME}_shape_{layer_shape}_{sampling_state.shape}",
            )
            return False
        plan = sampling_state.plan
        return draft_step or q.shape[0] == plan.num_rows * plan.q_len

    def _pool_view(self, metadata: "TrtllmAttentionMetadata") -> torch.Tensor:
        self._bind_manager(metadata)
        layer_idx = self.attn.layer_idx
        pool = self._pool_views.get(layer_idx)
        if pool is None:
            pool = metadata.kv_cache_manager.get_buffers(layer_idx, kv_layout="HND")
            if pool is None:
                raise RuntimeError(f"{type(self).__name__}: layer {layer_idx} has no KV pool.")
            self._pool_views[layer_idx] = pool
        return pool

    def run_generation(self, params: FmhaParams) -> None:
        qkv = params.qkv_input
        if qkv is None:
            raise RuntimeError(f"{type(self).__name__} requires packed QKV input.")
        attn = params.attn
        metadata = params.meta
        state: Optional[_SamplingState] = metadata.fmha_plan_caches.get(SAMPLING_KEY)
        if state is None or state.plan is None or state.buffers is None:
            raise RuntimeError(
                f"{type(self).__name__}: no n-sample step plan; "
                "TrtllmAttentionMetadata.prepare() must run before the forward."
            )
        plan = state.plan
        draft_step = (
            state.draft_buffers is not None
            and state.draft_manager_ref is not None
            and state.draft_manager_ref() is metadata.kv_cache_manager
            and plan.q_len > 1
            and params.num_tokens == plan.num_rows
        )
        pool_index = state.draft_layout[0] if draft_step else state.pool_index
        buffers = state.draft_buffers if draft_step else state.buffers
        num_heads = attn.num_heads
        num_kv_heads = attn.num_kv_heads
        head_dim = attn.head_dim
        rows = plan.num_rows
        q_len = 1 if draft_step else plan.q_len
        tokens = params.num_tokens
        if tokens != rows * q_len:
            raise RuntimeError(
                f"{type(self).__name__}: {tokens} generation tokens do not match the planned "
                f"{rows} rows of {q_len}."
            )
        self._bind_manager(metadata)
        if self._layout is None:
            self._layout = page_layout(metadata, attn.layer_idx)
        expected_layout = (
            state.draft_layout
            if draft_step
            else (state.pool_index, state.page_scale, state.page_div)
        )
        if self._layout != expected_layout:
            raise RuntimeError(
                f"{type(self).__name__} supports a single KV pool layout per model; layer "
                f"{attn.layer_idx} uses (pool, scale, divisor) {self._layout} but the plan was "
                f"built for {expected_layout}."
            )
        tail = buffers.tail
        pool = self._pool_view(metadata)
        kv_lens = metadata.kv_lens_cuda_runtime[:rows]
        capturing = torch.cuda.is_current_stream_capturing()
        # Once per step, and recorded by the capture itself: an eager warmup forward of
        # the same step does not put it in the graph.
        if draft_step:
            # Every chained draft step has its own KV lengths: rebuild the tail tables on every
            # call (device work, recorded by a capture).
            tail.build_tables(
                metadata.kv_cache_block_offsets[pool_index, :rows, 0],
                buffers.perm,
                buffers.shared,
                kv_lens,
                int(metadata.kv_cache_manager.kv_factor),
                int(metadata.tokens_per_block),
            )
            if not state.draft_logged:
                state.draft_logged = True
                logger.info(
                    f"{LIB_NAME}: first draft-layer shared-prefix call (layer {attn.layer_idx}, "
                    f"{rows} rows, q_len 1, {buffers.backend} kernels)"
                )
        if not draft_step and state.tables_step != plan.step:
            _commit_shared(state)
        if not draft_step and (
            state.tables_step != plan.step or (capturing and not state.tables_captured)
        ):
            tail.build_tables(
                metadata.kv_cache_block_offsets[state.pool_index, :rows, 0],
                buffers.perm,
                buffers.shared,
                kv_lens,
                int(metadata.kv_cache_manager.kv_factor),
                int(metadata.tokens_per_block),
            )
            state.tables_step = plan.step
            state.tables_captured = capturing
        if capturing:
            state.captured = True

        rope = PositionEmbeddingType(attn.position_embedding_type).is_rope()
        # RoPE on Q (in place) and K, and the step's K/V into the rows' private pages, in one
        # launch; only the pool is read for K/V from here on.
        rope_write_kv_paged(
            qkv,
            attn.rotary_cos_sin if rope else None,
            pool,
            tail.table,
            kv_lens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim(attn) if rope else head_dim,
            q_len=q_len,
            page_lens=tail.tail_lens,
        )
        output = params.output
        if output is None:
            raise RuntimeError(f"{type(self).__name__} requires an output tensor.")
        fa4_shared_prefix_attention(
            pool,
            qkv[:, : num_heads * head_dim].view(tokens, num_heads, head_dim),
            None,
            None,
            output.view(tokens, num_heads, head_dim),
            perm=buffers.perm,
            prefix_empty=buffers.empty,
            prefix=buffers.prefix,
            tail=tail,
            sm_scale=1.0 / (math.sqrt(head_dim) * attn.q_scaling),
        )
        if not state.ran:
            state.ran = True
            logger.info(
                f"{LIB_NAME}: first n-sample attention call (layer {attn.layer_idx}, "
                f"{buffers.backend} kernels)"
            )


__all__ = [
    "LIB_NAME",
    "SamplingSharedPrefixFmha",
    "StepStats",
    "group_saved_bytes",
    "has_active_plan",
    "plan_step",
    "reset_step_stats",
    "sampling_metadata_eligible",
    "step_stats",
]
