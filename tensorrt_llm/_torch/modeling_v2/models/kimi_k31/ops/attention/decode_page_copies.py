# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-owned physical page tables used by a Kimi decode graph."""

from dataclasses import replace

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopyPlan,
    CopySite,
    CopySiteEnum,
    Direction,
    InGraph,
)
from tensorrt_llm._utils import prefer_pinned

from ...kernels.attention.decode_copy_prologue import scatter_decode_window
from ..spec.unified_draft_cache_worker import DraftCacheCopy


class DecodePage(CopySiteEnum):
    DRAFT_STORE_SLOT = ("kimi_k31.draft_store_slot", Direction.H2D)
    BOUNDS = ("kimi_k31.native_page_counts", Direction.H2D)
    INDEX = ("kimi_k31.index_pages", Direction.H2D)
    LATENT = ("kimi_k31.latent_pages", Direction.H2D)
    EAGER_PREFIX = ("kimi_k31.eager_page_prefix", Direction.H2D)


class HelixRowCopy(CopySiteEnum):
    """The per-step uploads of a Helix step's sparse attention rows.

    Made by ``HelixDSAMetadataMixin._prepare_helix_sparse_rows``: the rows' KV lengths and prompt lengths, read
    inside the replayed graph, and their request indices, which the eager block-offset gather reads after a barrier.
    """

    KV_LENS = ("kimi_k31.helix_row_kv_lens", Direction.H2D)
    REQ_IDX = ("kimi_k31.helix_row_req_idx", Direction.H2D)
    PROMPT_LENS = ("kimi_k31.helix_row_prompt_lens", Direction.H2D)


# The 16 KiB replay window reserves 6,160 bytes for descriptors. Two 4 KiB
# prefixes leave room for the small decode inputs without filling the staging slot.
_MAX_MERGED_PREFIX_BYTES = 4 * 1024
_RNG_SITES = frozenset(
    {
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
    }
)

DECODE_COPIES = CopyPlan(
    merge=_RNG_SITES
    | {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        DecodePage.BOUNDS,
        DecodePage.DRAFT_STORE_SLOT,
        DecodePage.INDEX,
        DecodePage.LATENT,
    },
    changed_span=frozenset({DecodePage.INDEX, DecodePage.LATENT}),
    parallel_scatter=True,
    final_flush=InGraph(early_copy=True, prologue_op=scatter_decode_window),
)


def decode_copy_plan(max_batch_size: int | None, max_draft_len: int | None) -> CopyPlan:
    """Keep each int64 sampler upload within 8 KiB, including the expanded verify rows."""
    if (
        max_batch_size is None
        or max_draft_len is None
        or max_batch_size * (1 + max_draft_len) > 1024
    ):
        return replace(DECODE_COPIES, merge=DECODE_COPIES.merge - _RNG_SITES)
    return DECODE_COPIES


# Helix CP decode (helix8): every per-step upload of the step's preparation that the shared runtime and the family
# route through a copy site, so a steady decode step issues them as the pack's segments instead of one copy each.
# * The shared runtime's inputs: the graph's and the step's ids, draft tokens and positions, the attention lengths and
#   Helix parameters, the sampler's Philox seeds and offsets, the batch slots and the rows that verify real drafts
#   (read inside the replayed graph or by the sampling after it).
# * The engine's DSA metadata (#23881): the shared preparation lands staged copies before each eager reader
#   (``barrier`` where ``merges_now``), clamps staged page rows on the host and defers the indexer schedule of a
#   decode graph to the KV-length refresh inside the graph.
# * The family's Helix rows (``HelixRowCopy``) and the unified draft cache (``DraftCacheCopy``).
# The DecodePage tables stay plain copies: the native page materializer is not on this target's path.
_HELIX_SHARED_SITES = frozenset(
    {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_IDS,
        CopySite.INPUT_DRAFT_TOKENS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.ATTN_KV_LENS,
        CopySite.ATTN_PROMPT_LENS,
        CopySite.ATTN_HELIX_POSITION_OFFSETS,
        CopySite.ATTN_HELIX_IS_INACTIVE_RANK,
        CopySite.ATTN_HELIX_GLOBAL_KV_LENS,
        CopySite.SPEC_BATCH_SLOT_IDS,
        CopySite.SPEC_REAL_DRAFT_ROWS,
        CopySite.SPEC_DRAFT_PROB_LENS,
    }
)
_HELIX_DSA_SITES = frozenset(
    {
        CopySite.DSA_BLOCK_TABLE,
        CopySite.DSA_INDEXER_BLOCK_OFFSETS,
        CopySite.DSA_KV_LENS_EXPANDED,
        CopySite.DSA_BLOCK_TABLE_EXPANDED,
        CopySite.DSA_GEN_CACHED_TOKEN_INDPTR,
        CopySite.DSA_GEN_KV_INDPTR,
        CopySite.DSA_REQ_IDX_PER_TOKEN,
        CopySite.DSA_SLOT_MAPPING_FP8,
        CopySite.DSA_SLOT_MAPPING_SCALE,
    }
)
HELIX_DECODE_COPIES = CopyPlan(
    merge=_RNG_SITES
    | _HELIX_SHARED_SITES
    | _HELIX_DSA_SITES
    | frozenset(HelixRowCopy)
    | frozenset(DraftCacheCopy),
    changed_span=frozenset(
        {
            CopySite.DSA_BLOCK_TABLE,
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            CopySite.DSA_BLOCK_TABLE_EXPANDED,
            DraftCacheCopy.BLOCK_TABLES,
        }
    ),
    parallel_scatter=True,
    final_flush=InGraph(early_copy=True, prologue_op=scatter_decode_window),
)


def helix_decode_copy_plan(max_batch_size: int | None, max_draft_len: int | None) -> CopyPlan:
    """``HELIX_DECODE_COPIES``, without the sampler uploads where one int64 upload could exceed 8 KiB (as
    ``decode_copy_plan``)."""
    if (
        max_batch_size is None
        or max_draft_len is None
        or max_batch_size * (1 + max_draft_len) > 1024
    ):
        return replace(HELIX_DECODE_COPIES, merge=HELIX_DECODE_COPIES.merge - _RNG_SITES)
    return HELIX_DECODE_COPIES


def forget_page_uploads(metadata):
    owner = getattr(metadata, "cuda_graph_buffers", None)
    records = getattr(owner, "_k31_page_uploads", None)
    if records:
        for record in records.values():
            record.invalidate()
        records.clear()


def upload_page_prefix(metadata, site, tensor, host):
    dst = tensor[:1, : host.shape[1]]
    owner = getattr(metadata, "cuda_graph_buffers", None)
    copier = device_copy.current()
    if (
        owner is None
        or copier is None
        or site not in copier.plan.merge
        or not metadata.is_cuda_graph
        or metadata.num_contexts != 0
        or metadata.num_seqs != 1
        or not getattr(metadata, "_k31_perf", False)
        or not getattr(metadata, "_indexer_block_offsets_host_clamped", False)
    ):
        forget_page_uploads(metadata)
        dst.copy_(host, non_blocking=True)
        return
    records = getattr(owner, "_k31_page_uploads", None)
    if records is None:
        records = {}
        owner._k31_page_uploads = records
    # Oversized rows bypass the pack even on a first upload or a full relocation.
    # Keep one record per table so crossing the size boundary cannot reuse stale values.
    upload_site = DecodePage.EAGER_PREFIX if dst.nbytes > _MAX_MERGED_PREFIX_BYTES else site
    record = records.get(site)
    if (
        record is None
        or record.site is not upload_site
        or record.tensor.data_ptr() != tensor.data_ptr()
        or record.tensor.shape != tensor.shape
        or record.tensor.stride() != tensor.stride()
    ):
        record = device_copy.DeviceCopyBuffer(tensor, site=upload_site, pin_memory=prefer_pinned())
        records[site] = record
    record.update(host, view=dst, changed_span=True)


def native_page_view(meta):
    manager = getattr(meta, "kv_cache_manager", None)
    a = getattr(meta, "kv_cache_block_offsets", None)
    index = getattr(meta, "indexer_k_cache_block_offsets", None)
    pages = getattr(meta, "block_table", None)
    host = getattr(meta, "host_block_table", None)
    if (
        manager is None
        or not getattr(manager, "_k31_device_page_metadata", False)
        or not getattr(manager, "_k31_layer_latents", False)
        or getattr(manager, "_use_per_layer_page_tables", True)
        or not getattr(meta, "_k31_perf", False)
        or not meta.is_cuda_graph
        or meta.num_seqs != 1
        or meta.num_contexts
        or meta.num_tokens != 8
        or meta.beam_width != 1
        or meta.max_draft_tokens != 7
        or meta._tokens_per_block != 64
        or a is None
        or index is None
        or pages is None
        or host is None
        or not a.is_cuda
        or a.ndim != 4
        or a.dtype != torch.int32
        or a.stride(-1) != 1
        or pages.shape != host.shape
        or a.shape[-1] < index.shape[-1]
        or index.ndim != 2
        or pages.ndim != 2
        or manager.use_fp4
    ):
        return None
    pool = manager._attention_pool_id
    if not 0 <= pool < a.shape[0]:
        return None
    row = a[pool, 0, 0]
    buffer = getattr(manager, "_k31_decode_count_buffer", None)
    if buffer is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        scale = int(manager.index_scales[pool])
        if scale <= 0:
            return None
        val = torch.zeros((2,), device=row.device, dtype=torch.int32)
        buffer = (
            device_copy.DeviceCopyBuffer(val, site=DecodePage.BOUNDS, pin_memory=prefer_pinned()),
            scale,
        )
        manager._k31_decode_count_buffer = buffer
    return row, buffer[0], buffer[1]


def native_page_bounds(meta, n_index, n_latent):
    info = native_page_view(meta)
    if info is None:
        return False
    source, buffer, _ = info
    if not (
        0 <= n_index <= min(source.numel(), meta.indexer_k_cache_block_offsets.shape[1])
        and 0 <= n_latent <= min(source.numel(), meta.block_table.shape[1])
    ):
        raise RuntimeError("the native DSA page materializer received inconsistent widths")
    host = torch.tensor((n_index, n_latent), dtype=torch.int32, device="cpu")
    buffer.update(host)
    return True


def write_fused_page_metadata(meta, shard=None, index_lens=None):
    info = native_page_view(meta)
    if info is None:
        return False
    source, buffer, scale = info
    mgr = meta.kv_cache_manager
    from ...kernels.attention.native_decode_page_metadata import form_pages

    form_pages(
        source,
        buffer.tensor,
        meta.indexer_k_cache_block_offsets,
        meta.block_table,
        meta.seq_lens_cuda,
        meta.kv_lens_cuda,
        meta.req_idx_per_token,
        meta.slot_mapping_fp8,
        meta.slot_mapping_scale,
        meta.gen_kv_indptr,
        meta.gen_cached_token_indptr,
        encoded_scale=scale,
        index_scale=mgr.indexer_k_cache_page_scale,
        slots=mgr._num_attention_slots,
        page_size=64,
        dim=mgr.index_head_dim,
        quant=meta.indexer_quant_block_size,
        shard=shard,
        index_lens=index_lens,
    )
    return True
