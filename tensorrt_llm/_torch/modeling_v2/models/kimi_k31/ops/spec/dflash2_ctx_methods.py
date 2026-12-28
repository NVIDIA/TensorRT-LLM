# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared DFlash2 context-buffer and draft-page methods bound on all four SM 10.3 K31DFlashWorker classes."""

from __future__ import annotations

from collections import deque

import torch
import torch.nn as nn

from tensorrt_llm._torch.pyexecutor.device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.pyexecutor.resource_manager import BaseResourceManager
from tensorrt_llm._torch.speculative.dflash import (
    DFlashCopySite,
    DFlashSpecMetadata,
    dflash_position_ceiling,
)
from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned
from tensorrt_llm.logger import logger

from .decode_draft_block_table import decode_draft_block_table
from .dflash2_draft_pages import dflash2_draft_pages_manager, dflash2_store_draft_pages
from .dflash2_ring import dflash2_ring_chunk_start, dflash2_ring_rows


def dflash_context_dtype(draft_model: nn.Module) -> torch.dtype:
    """Use projection activations for the context cache, not packed weight storage."""
    projection = getattr(draft_model, "fc", None)
    if projection is None:
        return torch.bfloat16
    return getattr(projection, "dtype", projection.weight.dtype)


def _managed_ctx_pool(
    self,
    draft_kv_cache_manager: BaseResourceManager | None,
    L: int,
    nkv: int,
    hd: int,
    dtype: torch.dtype,
    kv_factor: int = 2,
) -> list[torch.Tensor] | None:
    """Per-layer views of the draft KV cache manager's pool, or None.

    The manager's buffer accessor supplies the same per-layer HND shape
    as the private arena. Unified storage uses ``get_draft_buffers`` and
    requires the pool to match the drafter and the manager's page size;
    legacy storage uses ``get_buffers`` and may fall back to the arena.

    A list, not one stacked tensor: only the two consumers that index it by
    layer need it, and the two managers disagree on what a stack would mean.
    V1 slices one page-major allocation, so the layers are strided views of
    a shared storage; V2 wraps each layer's pool base address in its own
    tensor. Everything downstream indexes ``[layer_idx]`` first anyway.

    Note the page count is not the drafter's to interpret: a V2 view spans
    the whole interleaved pool, not this layer's slice, so only shape[1:] is
    checked here. Legacy offsets are settled in _init_ctx_block_offsets;
    unified storage supplies draft block indices directly.
    """
    if draft_kv_cache_manager is None:
        # No separate draft KV cache. Attention DP alone does NOT disable
        # it: _util.py skips that bail for an external drafter, which is
        # what the DFlash2 drafter is, so it does get a manager under DP.
        return None
    unified = bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
    get_buffers = (
        draft_kv_cache_manager.get_draft_buffers if unified else draft_kv_cache_manager.get_buffers
    )
    layers = [get_buffers(i, kv_layout="HND") for i in range(L)]
    base = layers[0]
    page_size = draft_kv_cache_manager.tokens_per_block if unified else base.size(-2)
    # kv_factor 1 is the MLA drafter's SELFKONLY pool: one latent, no V.
    expected = (kv_factor, nkv, page_size, hd)
    for i, layer in enumerate(layers):
        if tuple(layer.shape[1:]) != expected or layer.dtype != dtype:
            if unified:
                raise ValueError("Unified DFlash2 draft pool does not match the drafter KV layout")
            # Fall back rather than fail: the private arena is what every
            # DFlash model shipped with, so an unrecognized pool costs the
            # old memory footprint, not the run.
            logger.warning(
                f"DFlash: draft KV pool layer {i} is {tuple(layer.shape)} / {layer.dtype}, "
                f"not {('pages',) + expected} / {dtype}; using the private ctx arena."
            )
            return None
    logger.info(
        f"DFlash: binding the drafter ctx cache to the draft KV cache manager pool: "
        f"{L} x {tuple(base.shape)} {base.dtype}, page_size={base.size(-2)}"
    )
    return layers


def _init_ctx_block_offsets(self, draft_kv_cache_manager, pool, L, nkv, hd, page_size) -> bool:
    """Validate the legacy pool layout and resolve its offset decode constant.

    ``kv_cache_block_offsets`` entries are ``pool_block_index *
    num_pool_layers * kv_factor`` plus the K/V field index. What that has to
    be divided by to index a ``get_buffers`` view depends on the manager --
    see the stride check below; attention_backend/utils.py hardcodes the V1
    divisor and is not a general contract.
    """
    mgr = draft_kv_cache_manager
    pool_mapping = mgr.kv_cache_pool_mapping
    layer_offset = mgr.layer_offsets[0]
    self._ctx_pool_idx = int(pool_mapping[layer_offset, 0])
    num_pool_layers = int((pool_mapping[:, 0] == self._ctx_pool_idx).sum())
    if num_pool_layers != L:
        logger.warning(
            f"DFlash: draft KV pool {self._ctx_pool_idx} spans {num_pool_layers} layers but "
            f"the drafter has {L}; using the private ctx arena."
        )
        return False
    # V1 slices a page-major pool, so stride(0) spans every layer; V2 wraps
    # the layer base in a dense view over interleaved pages, so stride(0) is
    # one layer slot. Guessing wrong is silent: acceptance quietly drops.
    layer_block_elems = mgr.kv_factor * nkv * page_size * hd
    stride0 = pool[0].stride(0)
    if stride0 == layer_block_elems:
        self._ctx_block_divisor = mgr.kv_factor
    elif stride0 == num_pool_layers * layer_block_elems:
        self._ctx_block_divisor = num_pool_layers * mgr.kv_factor
    else:
        logger.warning(
            f"DFlash: draft KV pool layer stride {stride0} matches neither V1's "
            f"page-major slice ({num_pool_layers * layer_block_elems}) nor V2's "
            f"interleaved view ({layer_block_elems}); using the private ctx arena "
            f"rather than guessing block indices."
        )
        return False
    logger.info(
        f"DFlash: ctx block offsets pool_idx={self._ctx_pool_idx}, "
        f"divisor={self._ctx_block_divisor}, view_pages={pool[0].size(0)}"
    )
    return True


def _forget_block_tables_record(self) -> None:
    """Forget the upload record of ``_ctx_block_tables``, which only the unified draft cache worker keeps."""
    record = getattr(self, "_ctx_block_tables_record", None)
    if record is not None:
        record.invalidate()


def _refresh_ctx_block_tables(
    self, attn_metadata, num_seqs: int, request_ids: list[int] | None = None
) -> bool:
    """Decode this iteration's draft block table into the persistent buffer.

    In place and fixed-shape so a captured graph keeps reading the same
    tensor. Returns False when there is no table to fill, i.e. every path
    that stayed on the private arena.
    """
    self._ctx_block_counts_host = None
    if self._ctx_block_tables is None or num_seqs <= 0:
        return False
    if self._has_unified_draft_cache():
        if self._device_draft_tables and self._refresh_unified_block_tables(
            attn_metadata, num_seqs, request_ids
        ):
            return True
        table = self._ctx_kv_manager.get_draft_block_table(request_ids[:num_seqs])
        # Pinned: a pageable upload would wait for the step in flight.
        table = maybe_pin_memory(table)
        _forget_block_tables_record(self)
        self._ctx_block_tables[:num_seqs].copy_(table, non_blocking=True)
        counts = [self._ctx_kv_manager.get_draft_num_blocks(rid) for rid in request_ids[:num_seqs]]
        self._ctx_block_counts_host = counts
        self._ctx_block_counts[:num_seqs].copy_(
            torch.tensor(
                counts,
                dtype=torch.long,
                device="cpu",
                pin_memory=prefer_pinned(),
            ),
            non_blocking=True,
        )
        return True
    src = getattr(attn_metadata, "draft_kv_cache_block_offsets", None)
    if src is None:
        # The table is bound but unfillable. Leaving it at zeros would send
        # every request's every layer to pool block 0 -- silently.
        raise RuntimeError(
            "DFlash: bound to the draft KV pool but "
            f"{type(attn_metadata).__name__} carries no "
            "draft_kv_cache_block_offsets this iteration."
        )
    # Field 0 of the K/V pair: both name the same block for a kv_factor=2
    # pool, and the drafter addresses blocks, not planes. The block count
    # is taken before the clamp erases the placeholders; it is informative
    # only on the python V2 backend, the cpp one already mapped
    # BAD_PAGE_INDEX to 0.
    decode_draft_block_table(
        src[self._ctx_pool_idx, :num_seqs, 0],
        self._ctx_block_divisor,
        self._ctx_block_tables,
        self._ctx_block_counts,
    )
    return True


def _refresh_unified_block_tables(
    self, attn_metadata, num_seqs: int, request_ids: list[int]
) -> bool:
    """Decode the draft pool's rows of the target's device block offsets.

    The target metadata already uploads every pool's offsets for this
    batch, so the draft rows need one device divide plus the per-request
    block counts, rather than a host table rebuilt from page lists.
    Returns False when the host path must build this iteration's table.
    """
    src = getattr(attn_metadata, "kv_cache_block_offsets", None)
    if src is None or src.size(0) <= self._ctx_pool_idx:
        return False
    width = min(src.size(-1), self._ctx_block_tables.size(1))
    encoded = src[self._ctx_pool_idx, :num_seqs, 0, :width]
    decoded = torch.div(encoded.clamp(min=0), self._ctx_block_divisor, rounding_mode="floor")
    _forget_block_tables_record(self)
    self._ctx_block_tables[:num_seqs, :width].copy_(decoded)
    cache_map = self._ctx_kv_manager.kv_cache_map
    counts = []
    for request_id in request_ids[:num_seqs]:
        cache = cache_map.get(request_id)
        counts.append(cache.num_blocks if cache is not None else 0)
    self._ctx_block_counts[:num_seqs].copy_(
        torch.tensor(counts, dtype=torch.long, pin_memory=prefer_pinned()), non_blocking=True
    )
    if self._draft_table_checks_left > 0 and not torch.cuda.is_current_stream_capturing():
        self._draft_table_checks_left -= 1
        if not self._check_device_block_tables(num_seqs, request_ids, counts):
            return False
    self._ctx_block_counts_host = counts
    return True


def _lazy_init_ctx_buffers(
    self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
):
    self._validate_draft_attention_backend(draft_model)
    unified = bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
    # Only TrtllmAttentionMetadata builds draft_kv_cache_block_offsets.
    # Without it the table stays all-zero and every request would read and
    # write pool block 0 -- silently, at acceptance 1.0. Unified storage
    # builds its table from the manager's draft block indices instead.
    if (
        not unified
        and draft_kv_cache_manager is not None
        and not hasattr(attn_metadata, "draft_kv_cache_block_offsets")
    ):
        logger.warning(
            f"DFlash: {type(attn_metadata).__name__} carries no draft KV block offsets; "
            "using the private ctx arena."
        )
        draft_kv_cache_manager = None
    # The arena is sized below from the served length of the KV cache manager. KV cache
    # estimation runs a probe manager, whose length its small quota can clamp, before the real
    # one: rebuild for the real one.
    cache_manager = getattr(attn_metadata, "kv_cache_manager", None)
    if self._ctx_buf_inited:
        if (
            self._ctx_kv_manager is draft_kv_cache_manager
            and getattr(self, "_ctx_sized_by", None) is cache_manager
        ):
            return
        # KV cache estimation swaps a probe manager for the real one.
        # Holding the old pool's tensors across that writes freed memory.
        logger.info("DFlash: KV cache manager replaced, rebinding the ctx cache.")
        self._ctx_buf_inited = False
    self._ctx_sized_by = cache_manager

    # Recorded even when the buffers stay private, so that the estimation
    # pass falling back to the arena still rebinds once the real pool lands.
    self._ctx_kv_manager = draft_kv_cache_manager
    self._ctx_ring_rows = None
    if hasattr(draft_model, "_ctx_ring_rows"):
        draft_model._ctx_ring_rows = None
    self._ctx_block_tables = None
    self._ctx_block_counts = None
    self._ctx_block_tables_read = None
    self._ctx_block_counts_host = None
    self._paged_latent_prepare = False
    self._ctx_block_counts_host = None
    # Slots span the executor's whole seq-slot pool (requests paused in place by GEN slot
    # preemption, more than one micro-batch); max_num_requests is the captured graph bucket.
    max_batch = int(spec_metadata.num_seq_slots or spec_metadata.max_num_requests)

    # ctx_len is 1:1 with the target's positions, so max_seq_len bounds it.
    # max_position_embeddings does not: K3's drafter advertises 1048576,
    # which sizes the arena at hundreds of GiB.
    config = getattr(draft_model, "config", None)
    max_pos = getattr(config, "max_position_embeddings", None) if config else None
    # Take the served length from the KV cache manager, which every backend
    # carries on the metadata base class. A `max_seq_len` attribute is only
    # declared by some metadata classes (TrtllmAttentionMetadata has one --
    # a wrapper returning this same manager value; the base class and
    # FlashInferAttentionMetadata do not), so reading the attribute alone
    # lets max_position_embeddings win the min() below and sizes the arena
    # for the advertised positions instead of the served length. The
    # attribute stays as the fallback for no-cache attention, where it is
    # set by hand and there is no manager to ask.
    if (
        getattr(cache_manager, "is_disagg", False)
        and not getattr(cache_manager, "kda_context_only", False)
        and dflash2_draft_pages_manager(cache_manager) is None
    ):
        # A disaggregated generation server without draft pages: no drafter context arrives
        # with the prompt, so every request's drafter context starts empty.
        logger.warning_once(
            "DFlash2 drafter has no prompt context on this disaggregated generation server "
            "(the KV cache manager holds no draft pages): acceptance is reduced.",
            key="k31_dflash2_no_drafter_context",
        )
    runtime_max = getattr(cache_manager, "max_seq_len", None)
    if runtime_max is None:
        runtime_max = getattr(attn_metadata, "max_seq_len", None)
    candidates = [c for c in (runtime_max, max_pos) if c is not None]
    self._max_ctx = min(candidates) if candidates else 8192
    # py_executor_creator inflates max_seq_len by at most this much for spec
    # dec (one term is overlap-only), so compare against what is served.
    from tensorrt_llm._torch.speculative.utils import get_num_extra_kv_tokens

    spec_slack = 2 * (self.spec_config.tokens_per_gen_step - 1) + get_num_extra_kv_tokens(
        self.spec_config
    )
    if runtime_max is not None and self._max_ctx < runtime_max - spec_slack:
        # Warn, not raise: the per-request skip in _store_prefill_context
        # keeps an oversized request from taking the executor down.
        logger.warning(
            f"DFlash drafter covers {self._max_ctx} positions but the engine serves "
            f"up to {runtime_max - spec_slack}. max_position_embeddings={max_pos} is "
            "the binding constraint, so requests past it will draft nothing."
        )

    dtype = dflash_context_dtype(draft_model)

    # Reserve slot index max_batch as a scratch slot for padding/unknown
    # dummies; real requests only draw slots 0..max_batch-1, so dummy
    # writes land here and can't corrupt a real request's context.
    self._dummy_slot = max_batch
    num_slots = max_batch + 1
    # CUDA-graph padding uses ids counting down from
    # CUDA_GRAPH_DUMMY_REQUEST_ID; a floor of one draft block separates them
    # from real ids. Imported lazily to avoid an import cycle.
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID

    self._graph_dummy_id_floor = CUDA_GRAPH_DUMMY_REQUEST_ID - self.max_draft_len

    self._ctx_len = torch.zeros(num_slots, dtype=torch.long, device="cuda")
    self._ctx_position_offset = torch.zeros_like(self._ctx_len)
    self._ctx_len_host = [0] * num_slots
    self._batch_to_slot_buffer = DeviceCopyBuffer(
        torch.zeros(max_batch, dtype=torch.long, device="cuda"),
        site=DFlashCopySite.BATCH_TO_SLOT,
        pin_memory=prefer_pinned(),
    )
    self._managed_snapshot_slots = (
        torch.empty(max_batch, dtype=torch.long, device="cuda") if unified else None
    )

    self._free_slots = deque(range(max_batch))
    self._req_to_slot = {}
    self._req_ctx_pos = {}
    self._managed_cache_bindings = {}
    self._managed_request_ids = ()

    # checkpoint's trained block width
    self._resolved_block_size = getattr(draft_model, "block_size", None) or (self.max_draft_len + 1)
    # what the draft forward actually computes
    self._compute_block_size = self._draft_block_width(draft_model)
    if hasattr(draft_model, "_max_block_rows"):
        draft_model._max_block_rows = max_batch * self._compute_block_size
    if self._compute_block_size > self._resolved_block_size:
        slack = self._compute_block_size - self.max_draft_len
        raise ValueError(
            f"DFlash checkpoint was trained with block_size={self._resolved_block_size}."
            f"Lower max_draft_len to at most {self._resolved_block_size - slack}."
            f"Current max_draft_len={self.max_draft_len}."
        )

    # +block_size slack lets each backend append the per-iteration noise
    # K/V after the accumulated request context.
    assert hasattr(draft_model, "_build_fused_kv_buffers"), (
        "DFlash draft model must define _build_fused_kv_buffers."
    )
    draft_model._build_fused_kv_buffers()
    L = draft_model._num_attn_layers
    nkv = draft_model._num_kv_heads
    hd = draft_model._head_dim
    kv_factor = getattr(draft_model, "_kv_factor", 2)
    capacity = self._max_ctx + self._compute_block_size
    # Published before any drafter table is built, so a drafter may read it
    # instead of its config cap. _max_ctx is attn_metadata.max_seq_len, which
    # py_executor_creator raises past model_config.max_seq_len and never
    # writes back. _compute_block_size: the block decode's j runs over it.
    draft_model._runtime_position_ceiling = dflash_position_ceiling(
        self._max_ctx, self._compute_block_size, self.max_draft_len
    )
    # The MLA drafter pages its context (to get its footprint under
    # free_gpu_memory_fraction) and reads the pages itself.
    self._ctx_paged = True
    pool = self._managed_ctx_pool(draft_kv_cache_manager, L, nkv, hd, dtype, kv_factor)
    # The manager's page size wins when bound to it: its pool is already
    # carved, so the drafter adopts the geometry rather than imposing one.
    page_size = self._ctx_page_size if pool is None else pool[0].size(-2)
    self._ctx_page_size = page_size
    # Settle the block table before committing to the pool: it is the
    # last thing that can rule the pool out, and falling back after
    # taking the pool branch would leave no buffer allocated at all.
    if (
        not unified
        and pool is not None
        and not self._init_ctx_block_offsets(draft_kv_cache_manager, pool, L, nkv, hd, page_size)
    ):
        pool = None
    if pool is None:
        # --- DFlash2 context ring (ops/spec/dflash2_ring) ---
        # A drafter that reads only a sliding window keeps W + verify + block rows per
        # slot instead of max_seq_len + block.
        ring_window = getattr(draft_model, "_ctx_ring_window", None)
        if ring_window:
            ring_rows = dflash2_ring_rows(
                int(ring_window),
                self.max_draft_len + 1,
                self._compute_block_size,
                page_size,
            )
            if ring_rows < capacity:
                self._ctx_ring_rows = ring_rows
                draft_model._ctx_ring_rows = ring_rows
                capacity = ring_rows
                logger.info(
                    f"DFlash: drafter ctx arena is a ring of {ring_rows} rows per slot "
                    f"(window {ring_window}, verify {self.max_draft_len + 1}, block "
                    f"{self._compute_block_size}, page {page_size}) for max_ctx {self._max_ctx}"
                )
        # --- end DFlash2 context ring ---
        # Per-slot reservation is an arena-only notion; the pool path
        # takes its pages from the manager one iteration at a time.
        self._ctx_pages_per_slot = (capacity + page_size - 1) // page_size
        total_pages = num_slots * self._ctx_pages_per_slot
        self._check_ctx_arena_fits(capacity, num_slots, L, nkv, hd, dtype, kv_factor)
        # HND layout consumed by both FlashInfer's paged append and the
        # TRTLLM-Gen launcher: [L, pages, K/V, Hkv, page, D].
        self._ctx_kv_buf = torch.zeros(
            (L, total_pages, kv_factor, nkv, page_size, hd),
            dtype=dtype,
            device="cuda",
        )
        self._ctx_page_table = torch.arange(total_pages, dtype=torch.int32, device="cuda").view(
            num_slots, self._ctx_pages_per_slot
        )
        self._ctx_kv_indptr = torch.arange(
            0,
            total_pages + 1,
            self._ctx_pages_per_slot,
            dtype=torch.int32,
            device="cuda",
        )
    else:
        # Nothing reserved: pages come from the manager's per-request
        # block table one iteration at a time, so the footprint follows
        # the sequences served rather than max_batch x max_seq_len.
        self._ctx_kv_buf = pool
        max_blocks = (
            draft_kv_cache_manager.draft_max_blocks_per_seq
            if unified
            else draft_kv_cache_manager.max_blocks_per_seq
        )
        self._alloc_ctx_block_tables(num_slots, max_blocks)
        if unified:
            self._init_unified_draft_tables(draft_kv_cache_manager)
        # Only a manager that publishes and matches its own blocks can
        # hand back a reused prefix's drafter K/V; the private arena and
        # an unpaired draft pool both start every request at 0.
        if not unified:
            self._ctx_reuse_addressable = bool(
                getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False)
            )
    self._ctx_kv_last_page_len = torch.full(
        (num_slots,), page_size, dtype=torch.int32, device="cuda"
    )
    self._ctx_buf_inited = True

    if (
        not unified
        and not self._ctx_reuse_addressable
        and getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False)
    ):
        # Every fallback above (shape mismatch, stride mismatch, pool layer
        # count) logs its own reason and then costs only memory -- except
        # this one, where the scheduler goes on matching prefixes the
        # drafter can no longer read. Silent, and it looks exactly like the
        # unpaired build in every metric but acceptance length.
        logger.warning(
            "DFlash: the draft KV cache manager joins block reuse but the drafter "
            "fell back to a private ctx arena, so a reused prefix's drafter K/V "
            "stays unreachable and acceptance length drops as if unpaired."
        )

    logger.info(
        f"DFlash: allocated ctx buffers: max_batch={max_batch}, "
        f"max_ctx={self._max_ctx}, dtype={dtype}, "
        f"dflash_attention_backend={self._dflash_attention_backend}, "
        f"reuse_addressable={self._ctx_reuse_addressable}"
    )


def _store_prefill_context(
    self,
    draft_model,
    spec_metadata: "DFlashSpecMetadata",
    attn_metadata,
    position_ids: torch.Tensor,
    total_target_tokens: int,
):
    """Capture prefill hidden states and store as initial accumulated context.

    During prefill (context requests), the target model processes all prompt
    tokens.  We project their captured hidden states through fc + hidden_norm
    and store them per-request so the draft model can use the full prompt
    as cross-attention context on subsequent gen steps.
    """
    if not hasattr(draft_model, "fc") or not hasattr(draft_model, "hidden_norm"):
        return

    num_ctx_tokens = attn_metadata.num_ctx_tokens
    if num_ctx_tokens == 0:
        return

    # The KV cache manager's draft pages (unified draft cache): each chunk's tail is stored there
    # too, so the request's window travels with its KV and stays with its reusable blocks.
    pages_manager = dflash2_draft_pages_manager(getattr(attn_metadata, "kv_cache_manager", None))
    if self._context_only_server(draft_model, attn_metadata):
        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        if captured_hs is not None:
            self._store_context_window(
                draft_model,
                spec_metadata,
                attn_metadata,
                captured_hs,
                pages_manager,
                position_ids,
            )
        return
    planner = (
        self._draft_page_planner(pages_manager, draft_model._window)
        if pages_manager is not None and not self._has_unified_draft_cache()
        else None
    )
    page_latents = []
    captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
    if captured_hs is None:
        return
    # Project context tokens through fc + hidden_norm
    ctx_proj = draft_model.project_target_hidden(captured_hs[:num_ctx_tokens])

    # Split by request and store/append accumulated context.
    # Context requests may arrive in chunks (chunked prefill), so we must
    # APPEND successive chunks for the same request rather than overwriting.
    # A chunk is only an append if it starts where the last one ended

    # Scalar (non-rope) token indices on the host. The device tensor holds
    # the same values, but reading it costs a D2H sync per request.
    host_pos = spec_metadata.host_position_ids
    # Without them (callers that build the metadata themselves), a context
    # chunk starts at the request's cached-token count, also on the host.
    kv_params = getattr(attn_metadata, "kv_cache_params", None)
    cached_tokens = getattr(kv_params, "num_cached_tokens_per_seq", None)
    ctx_len_updates = {}
    # Uploaded once after the loop, like ctx_len_updates (no per-request sync).
    position_offset_updates = {}
    offset = 0
    num_contexts = attn_metadata.num_contexts
    # A context write addresses pages through row i of the block table, so
    # it must fit that row's allocation as well as the arena's length.
    # The unified draft cache builds the counts on the host; only the
    # device-decoded table of a non-unified pool needs one tolist() for the
    # whole loop. The lengths come from _ctx_len_host, so the loop body
    # below stays sync-free.
    counts_host = self._ctx_block_counts_host
    if self._ctx_block_tables is None:
        ctx_alloc = None
    elif counts_host is not None and len(counts_host) >= num_contexts:
        ctx_alloc = [count * self._ctx_page_size for count in counts_host[:num_contexts]]
    else:
        ctx_alloc = (self._ctx_block_counts[:num_contexts] * self._ctx_page_size).tolist()
    for i in range(num_contexts):
        req_id = spec_metadata.request_ids[i]
        slen = int(attn_metadata._seq_lens[i])
        chunk_proj = ctx_proj[offset : offset + slen].detach()
        chunk_pos = position_ids[offset : offset + slen].long().detach()

        if slen == 0:
            first_pos = 0
        elif host_pos is not None:
            first_pos = int(host_pos[offset])
        elif cached_tokens is not None and i < len(cached_tokens):
            first_pos = int(cached_tokens[i])
        else:
            first_pos = chunk_pos[0].item()

        # A chunk continues what we already stored only if it starts exactly
        # where the previous one ended. Everything else -- a fresh request, a
        # request id reused after completion, a prefill restarted after
        # preemption -- has to start from a clean slot. Managed (unified)
        # preparation already binds fresh histories and records their
        # snapshot slots; keep those slots stable through the forward pass.
        reset = not self._has_unified_draft_cache() and self._req_ctx_pos.get(req_id) != first_pos
        if self._assign_slot(req_id, reset=reset, updates=ctx_len_updates) is None:
            logger.warning("DFlash: no free slots, skipping context store")
            self._req_ctx_pos.pop(req_id, None)
            self._plan_page_tail(
                planner, page_latents, draft_model, req_id, first_pos, chunk_proj, None
            )
            offset += slen
            continue

        slot = self._req_to_slot[req_id]
        if (
            planner is not None
            and first_pos > 0
            and ctx_len_updates.get(slot, self._ctx_len_host[slot]) == 0
            and self._seed_ring_at(draft_model, pages_manager, req_id, slot, first_pos)
        ):
            # A reused prefix brought its window in the draft pages: the ring holds it now,
            # and this chunk continues at its absolute position.
            ctx_len_updates[slot] = first_pos
        cur = ctx_len_updates.get(slot, self._ctx_len_host[slot])
        cap = self._max_ctx if ctx_alloc is None else min(self._max_ctx, ctx_alloc[i])
        if cur == 0 and first_pos > 0 and self._ctx_reuse_addressable:
            # Reuse let the target skip [0, first_pos), so only the tail
            # reaches the capture buffer. The prefix K/V are still in the
            # paired pool: precompute_context_kv is per-token in (hidden, p).
            cur = first_pos
        if cur + slen > cap:
            if self._has_unified_draft_cache():
                # The managed history cannot hold this chunk: drop it and
                # keep the absolute position so later chunks stay aligned.
                ctx_len_updates[slot] = 0
                self._req_ctx_pos.pop(req_id, None)
                position_offset_updates[slot] = first_pos + slen
                self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
                offset += slen
                continue
            # Request-level, like the no-free-slots path above: truncating
            # would silently draft from a stale prefix, but killing the
            # forward would take every other in-flight request with it.
            logger.warning(
                f"DFlash: ctx overflow on slot {slot} "
                f"({cur} + {slen} > {cap}); skipping its context "
                "store, so this request drafts nothing."
            )
            self._req_to_slot.pop(req_id, None)
            self._req_ctx_pos.pop(req_id, None)
            ctx_len_updates[slot] = 0
            self._free_slots.append(slot)
            self._plan_page_tail(
                planner, page_latents, draft_model, req_id, first_pos, chunk_proj, None
            )
            offset += slen
            continue
        end = cur + slen
        actual = end - cur
        ring_k = None
        # Anchor to the true position rather than accumulating, and advance
        # even when the slot is full so the next chunk still reads as a
        # continuation.
        self._req_ctx_pos[req_id] = first_pos + slen
        if actual > 0:
            cache_dtype = self._ctx_kv_buf[0].dtype
            chunk_proj_cast = chunk_proj[:actual].to(cache_dtype)
            ctx_len_updates[slot] = end
            # Precompute post-norm/post-RoPE K,V for this prefill chunk
            # so decode iters can read without re-projecting.
            #
            # RoPE positions must be slot-local (cur..end), NOT the
            # target-forward positions in chunk_pos: gen-time appends and
            # draft queries number positions from _ctx_len, so the stored
            # keys must share that numbering. Without KV-block reuse the
            # two coincide, but on a prefix-cache hit chunk_pos starts at
            # the reused-token count, which would offset every stored key
            # from the numbering the queries use (RoPE attention depends
            # only on position differences, so the uniform slot-local
            # renumbering is exact).
            local_pos = torch.arange(cur, end, dtype=torch.long, device="cuda")
            chunk_k, chunk_v = draft_model.precompute_context_kv(chunk_proj_cast, local_pos)
            if cur == first_pos:
                # Absolute positions: the draft pages take these latents as they are.
                ring_k = chunk_k
            # chunk_k/v: [actual, L, nkv, hd] → [L, actual, nkv, hd]
            # Manager block tables are keyed by batch position, the
            # private arena's by slot. See _ctx_paged_index_args.
            row = i if self._ctx_block_tables is not None else slot
            positions = local_pos
            store_k, store_v = chunk_k, chunk_v
            if self._ctx_ring_rows and self._ctx_block_tables is None:
                # DFlash2 context ring: a chunk longer than the ring wraps onto itself;
                # only its last _ctx_ring_rows positions can still be read.
                keep = dflash2_ring_chunk_start(actual, self._ctx_ring_rows)
                positions, store_k = positions[keep:], store_k[keep:]
                store_v = None if store_v is None else store_v[keep:]
            self._store_context_kv_paged(
                store_k,
                store_v,
                torch.full((positions.numel(),), row, dtype=torch.long, device="cuda"),
                positions,
            )
        if self._has_unified_draft_cache():
            position_offset_updates[slot] = self._req_ctx_pos[req_id] - end
            self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
        self._plan_page_tail(
            planner, page_latents, draft_model, req_id, first_pos, chunk_proj, ring_k
        )
        offset += slen
    self._write_ctx_len(ctx_len_updates)
    self._write_slot_values(self._ctx_position_offset, position_offset_updates)
    if planner is not None:
        writes = planner.writes(ctx_proj.device)
        if writes is not None:
            dflash2_store_draft_pages(
                self._draft_page_pools(draft_model, pages_manager),
                torch.cat(page_latents),
                writes.pages,
                writes.offsets,
            )
        self._draft_page_update = planner.history_update()
