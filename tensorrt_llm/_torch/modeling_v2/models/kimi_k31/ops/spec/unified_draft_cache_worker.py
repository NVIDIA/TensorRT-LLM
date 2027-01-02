# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash worker's side of the unified draft cache, ahead of the engine ``DFlashWorker`` in every K3.1 worker's
MRO (after the target's own worker mixins: ``DFlash2DraftPagesWorkerMixin`` on the MXFP4 targets,
``RubinDFlash2WorkerMixin`` on the NVFP4 ones).

With a unified draft cache the drafter's context lives in the KV cache manager's draft layers
(``ops/ssm/unified_draft_cache.py``) instead of the worker's private arena. The worker then:

* takes the target's KV cache manager as its draft manager (``get_draft_kv_cache_manager``) and binds the draft layers'
  pages as its context pool (``_managed_ctx_pool``);
* before each forward (eager, capture or replay), binds newly resident requests to slots and restores their draft
  histories without rewinding overlapping iterations, then decodes the requests' draft block tables
  (``prepare_managed_draft_cache``, ``_refresh_ctx_block_tables``);
* after each step, publishes context-chunk histories on the host and queues the device histories for publication
  once the forward is done (``snapshot_managed_draft_history``);
* keeps, per slot, the history position offset past the context length capped at ``_max_ctx``: the absolute position
  of a request's next draft entry is its slot's length plus that offset. The engine's slot assignment, length
  advance and rollback, context store (``_drop_overflowing_chunk``, ``_after_context_chunk``) and fused
  generation-step preparation (``_prepare_paged_latent_gen_inputs``) are wrapped to keep it;
* under Helix, stores and reads only this rank's pages (``_helix_shard``, from the drafter's ``_helix_mapping``).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.decode_draft_block_table import (
    alloc_decode_draft_block_extents,
    decode_draft_block_table,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
    HelixDraftShard,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_paged_latent import (
    helix_paged_latent_prepare,
    helix_store_context_latents,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.unified_draft_cache import (
    DraftHistoryUpdate,
    StandaloneDraftHistory,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, Direction
from tensorrt_llm._torch.pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative.dflash import (
    dflash_noise_block_embedding,
    dflash_rebased_ctx_rows,
)
from tensorrt_llm._torch.speculative.spec_tail_kernels import DraftBlockPlacement
from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned
from tensorrt_llm.logger import logger

#: Opt-in (default on) toggle for window-only DSpark context projection on context-only prefill steps.
ENV_CTX_WINDOW_TAP = "TRTLLM_K31_DSPARK_CTX_WINDOW_TAP"


def _ctx_window_tap_enabled() -> bool:
    return os.environ.get(ENV_CTX_WINDOW_TAP, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _has_standalone_draft_cache(manager) -> bool:
    return bool(getattr(manager, "has_standalone_draft_cache", False))


class DraftCacheCopy(CopySiteEnum):
    """The per-step uploads of ``prepare_managed_draft_cache``. Only the forward (the drafter, inside a replayed graph)
    and the snapshot after it read these buffers, so a model's copy plan may merge them."""

    CTX_LEN = ("kimi_k31.draft_ctx_len", Direction.H2D)
    CTX_BASE_PAGES = ("kimi_k31.draft_ctx_base_pages", Direction.H2D)
    CTX_POSITION_OFFSET = ("kimi_k31.draft_ctx_position_offset", Direction.H2D)
    SNAPSHOT_SLOTS = ("kimi_k31.draft_snapshot_slots", Direction.H2D)
    BLOCK_TABLES = ("kimi_k31.draft_block_tables", Direction.H2D)
    BLOCK_COUNTS = ("kimi_k31.draft_block_counts", Direction.H2D)


def _upload(site: DraftCacheCopy, dst: torch.Tensor, src: torch.Tensor) -> None:
    """``dst.copy_(src, non_blocking=True)``, staged into the open copy plan pack when the plan merges ``site``."""
    if device_copy.merges_now(site):
        device_copy.copy(site, dst, src)
    else:
        dst.copy_(src, non_blocking=True)


def _stage_slot_values(site: DraftCacheCopy, target: torch.Tensor, values: dict[int, int]) -> bool:
    """Stage ``target[slot] = value`` for each item into the open copy plan pack; False, with nothing done, when the
    plan does not merge ``site`` now."""
    if not device_copy.merges_now(site):
        return False
    for slot, value in values.items():
        device_copy.copy(site, target[slot : slot + 1], torch.tensor([value], dtype=target.dtype))
    return True


class UnifiedDraftCacheWorkerMixin:
    """The unified draft cache methods of the K3.1 DFlash worker (see the module docstring)."""

    # Bound by _lazy_init_ctx_buffers: the draft KV cache manager; this iteration's draft block counts on the host when
    # the unified draft cache built them there (_refresh_ctx_block_tables), else None.
    _ctx_kv_manager = None
    _ctx_block_counts_host: Optional[list[int]] = None
    # The upload record of ``_ctx_block_tables``. Only steps that merge the upload into the copy plan's pack use it. A
    # write that bypasses the record invalidates it; a new allocation of the table sets it to None.
    _ctx_block_tables_record: Optional[device_copy.DeviceCopyBuffer] = None
    _ctx_block_extents: Optional[torch.Tensor] = None

    _ctx_window_tap: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Per slot: the history position offset (allocated with the slots) and its pre-forward snapshot.
        self._ctx_position_offset: Optional[torch.Tensor] = None
        self._saved_ctx_position_offset: Optional[torch.Tensor] = None
        # The KV cache each request's slot was bound to, and the step's requests and their slots for the snapshot.
        self._managed_cache_bindings = {}
        self._managed_context_ids = ()
        self._managed_request_ids = ()
        self._managed_snapshot_slots: Optional[torch.Tensor] = None
        self._ctx_block_counts_host: Optional[list[int]] = None
        self._ctx_block_extents: Optional[torch.Tensor] = None
        # Per-forward context histories, cleared at prepare and consumed at snapshot.
        self._context_histories: dict[int, StandaloneDraftHistory] = {}
        # The position offsets a context store records, uploaded once after it.
        self._context_position_offsets: dict[int, int] = {}
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_DSPARK_CTX_WINDOW_TAP=0
        # to store full context chunks instead of only the trailing draft window.
        self._ctx_window_tap = _ctx_window_tap_enabled()

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)
        self._helix_mapping = getattr(draft_model, "_helix_mapping", None)

    def _helix_shard(self) -> Optional[HelixDraftShard]:
        """This rank's share of the context pages when the drafter is helix-sharded."""
        helix = getattr(self, "_helix_mapping", None)
        if helix is None:
            return None
        return HelixDraftShard(helix.cp_size, helix.cp_rank, self._ctx_page_size)

    def get_draft_kv_cache_manager(self, resource_manager):
        """The target's KV cache manager when it holds the drafter's context; the engine's choice otherwise."""
        if resource_manager is not None:
            manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
            if _has_standalone_draft_cache(manager):
                return manager
        return super().get_draft_kv_cache_manager(resource_manager)

    def _has_unified_draft_cache(self) -> bool:
        return _has_standalone_draft_cache(self._ctx_kv_manager)

    def _write_slot_values(self, target: torch.Tensor, values: dict[int, int]) -> None:
        """Scatter a slot-to-value mapping into a device tensor with one upload."""
        if not values:
            return
        slots, vals = zip(*values.items())
        pinned = prefer_pinned()
        target.index_copy_(
            0,
            torch.tensor(slots, dtype=torch.long, pin_memory=pinned).to(
                target.device, non_blocking=True
            ),
            torch.tensor(vals, dtype=target.dtype, pin_memory=pinned).to(
                target.device, non_blocking=True
            ),
        )

    def _write_ctx_len_merged(
        self, updates: dict[int, int], base_updates: Optional[dict[int, int]] = None
    ) -> bool:
        """``_write_ctx_len`` of a unified draft cache, staged into the open copy plan pack; False, with nothing done,
        when the plan does not merge both sites now. The same host mirrors and the same reset rule (a slot reset to
        length 0 also drops its base pages)."""
        if not (
            device_copy.merges_now(DraftCacheCopy.CTX_LEN)
            and device_copy.merges_now(DraftCacheCopy.CTX_BASE_PAGES)
        ):
            return False
        bases = dict(base_updates or {})
        bases.update({slot: 0 for slot, value in updates.items() if value == 0})
        for slot, value in updates.items():
            self._ctx_len_host[slot] = value
        for slot, value in bases.items():
            self._ctx_base_host[slot] = value
        _stage_slot_values(DraftCacheCopy.CTX_LEN, self._ctx_len, updates)
        _stage_slot_values(DraftCacheCopy.CTX_BASE_PAGES, self._ctx_base_pages, bases)
        return True

    def _alloc_ctx_block_tables(self, num_slots: int, max_blocks: int) -> None:
        """Allocate the per-iteration block table (and its counts) of a unified draft cache."""
        self._ctx_block_tables = torch.zeros(
            (num_slots, max_blocks), dtype=torch.int32, device="cuda"
        )
        self._ctx_block_tables_read = torch.zeros_like(self._ctx_block_tables)
        self._ctx_block_tables_record = None
        self._ctx_block_indptr = torch.arange(
            0, (num_slots + 1) * max_blocks, max_blocks, dtype=torch.int32, device="cuda"
        )
        self._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        logger.info(f"DFlash: ctx block tables {tuple(self._ctx_block_tables.shape)}")

    def _forget_ctx_block_tables_record(self) -> None:
        """Forget the upload record of ``_ctx_block_tables`` after a write that bypasses it."""
        if self._ctx_block_tables_record is not None:
            self._ctx_block_tables_record.invalidate()

    def _upload_ctx_block_tables(self, table: torch.Tensor, num_seqs: int) -> None:
        """Upload ``table`` into ``_ctx_block_tables[:num_seqs]``.

        On a step that merges the upload into the copy plan's pack, a record skips an unchanged table and stages only
        the changed spans of a changed table. Other steps copy the whole table and forget the record.
        """
        dst = self._ctx_block_tables[:num_seqs]
        if not device_copy.merges_now(DraftCacheCopy.BLOCK_TABLES):
            self._forget_ctx_block_tables_record()
            _upload(DraftCacheCopy.BLOCK_TABLES, dst, table)
            return
        record = self._ctx_block_tables_record
        if record is None or record.tensor.data_ptr() != self._ctx_block_tables.data_ptr():
            record = device_copy.DeviceCopyBuffer(
                self._ctx_block_tables, site=DraftCacheCopy.BLOCK_TABLES, pin_memory=prefer_pinned()
            )
            self._ctx_block_tables_record = record
        record.update(table, view=dst, changed_span=True)

    def _reads_shared_manager_offsets(self, draft_kv_cache_manager, attn_metadata) -> bool:
        """Never for a unified draft cache, which keeps its own draft block tables; the engine's answer otherwise."""
        if _has_standalone_draft_cache(draft_kv_cache_manager):
            return False
        return super()._reads_shared_manager_offsets(draft_kv_cache_manager, attn_metadata)

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        """The engine's context buffers. Bound to a unified draft cache, the slots' position offsets and snapshot
        slots are allocated with them, and no prefix is reuse-addressed: the manager restores each request's draft
        history itself."""
        unified = _has_standalone_draft_cache(draft_kv_cache_manager)
        if unified:
            self._validate_draft_attention_backend(draft_model)
        ctx_len = self._ctx_len
        super()._lazy_init_ctx_buffers(
            draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
        )
        if self._ctx_len is ctx_len:
            return
        self._ctx_position_offset = torch.zeros_like(self._ctx_len)
        self._managed_snapshot_slots = (
            torch.empty(spec_metadata.num_seq_slots, dtype=torch.long, device="cuda")
            if unified
            else None
        )
        self._managed_cache_bindings = {}
        self._managed_context_ids = ()
        self._managed_request_ids = ()
        self._ctx_block_counts_host = None
        if unified:
            self._ctx_reuse_addressable = False

    def _report_prefix_reuse(self, target_cache_manager, joint_fallback: bool) -> None:
        """Report which manager provides the drafter's reusable context."""
        if not _has_standalone_draft_cache(target_cache_manager):
            super()._report_prefix_reuse(target_cache_manager, joint_fallback)
            return
        if getattr(target_cache_manager, "enable_block_reuse", False):
            logger.info_once(
                f"{type(self).__name__} uses the target's KV cache manager to restore draft history.",
                key="dflash_prefix_reuse_report",
            )

    def _init_ctx_block_tables(
        self, draft_kv_cache_manager, pool, num_slots, L, nkv, hd, page_size
    ) -> bool:
        """A unified draft cache's block table, sized by the manager's draft blocks per sequence (each step's block
        indices come from the manager: ``_refresh_ctx_block_tables``); the engine's sizing otherwise."""
        if not _has_standalone_draft_cache(draft_kv_cache_manager):
            ok = super()._init_ctx_block_tables(
                draft_kv_cache_manager, pool, num_slots, L, nkv, hd, page_size
            )
            if ok and self._ctx_block_tables is not None:
                self._ctx_block_extents = alloc_decode_draft_block_extents(
                    self._ctx_block_tables.shape[1], self._ctx_block_tables.device
                )
            else:
                self._ctx_block_extents = None
            return ok
        self._alloc_ctx_block_tables(num_slots, draft_kv_cache_manager.draft_max_blocks_per_seq)
        self._ctx_block_extents = None
        return True

    def _assign_slot(
        self,
        req_id: int,
        reset: bool = False,
        updates: Optional[dict] = None,
        bases: Optional[dict] = None,
    ) -> Optional[int]:
        """The engine's slot assignment. With a unified draft cache a resident request keeps its slot (the managed
        preparation binds fresh histories and records their snapshot slots), a new slot starts unbound at position
        offset 0, and running out of slots fails."""
        if not self._has_unified_draft_cache():
            return super()._assign_slot(req_id, reset=reset, updates=updates, bases=bases)
        is_new = req_id not in self._req_to_slot
        if is_new and not self._free_slots:
            raise RuntimeError("Unified draft cache has no free request staging slot")
        slot = super()._assign_slot(req_id, updates=updates, bases=bases)
        if is_new:
            self._managed_cache_bindings.pop(req_id, None)
            self._ctx_position_offset[slot].zero_()
        return slot

    def _advance_ctx_len(self, slots: torch.Tensor, num_accepted: torch.Tensor) -> None:
        """The engine's advance. With a unified draft cache, what the ``_max_ctx`` cap drops moves the slots' position
        offsets, so positions keep advancing past the capped length."""
        if self._has_unified_draft_cache():
            self._ctx_position_offset[slots] += (
                self._ctx_len[slots] + num_accepted - self._max_ctx
            ).clamp_min(0)
        super()._advance_ctx_len(slots, num_accepted)

    def _restore_ctx_len_host(self) -> None:
        """The engine's rollback, and the unified draft cache's position offsets with it."""
        super()._restore_ctx_len_host()
        if self._has_unified_draft_cache() and self._saved_ctx_position_offset is not None:
            self._ctx_position_offset.copy_(self._saved_ctx_position_offset)

    def _store_prefill_context_windowed(
        self, draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
    ) -> bool:
        """Window-only DSpark context store: project & store only the trailing ``draft_window_size``
        tokens of each chunk (when chunk length exceeds the window), avoiding wasted ``fc`` +
        ``hidden_norm`` + ``precompute_context_kv`` work on tokens immediately behind the sliding
        window. Returns ``True`` if handled, ``False`` to fall back to the full-chunk engine path."""
        if (
            not self._ctx_window_tap
            or not self._has_unified_draft_cache()
            or not self._ctx_paged
            or self._ctx_block_tables is None
            or self._helix_shard() is not None
            or not callable(getattr(draft_model, "project_target_hidden", None))
            or not callable(getattr(draft_model, "precompute_context_kv", None))
        ):
            return False
        window = getattr(self._ctx_kv_manager, "draft_window_size", None)
        if window is None or window <= 0:
            return False
        # When mid-chunk reuse snapshots are enabled (periodic_snapshot_interval > 0 or
        # additional_snapshot_offsets_from_start), a future turn can resume inside the chunk and
        # expect draft KV for the window ending at that snapshot; only trim chunks when snapshots
        # happen at chunk/prompt ends (branch snapshots commit at chunk end, where the trailing
        # `window` of the chunk is still retained) or when reuse is off.
        kv_cfg = getattr(self._ctx_kv_manager, "kv_cache_config", None)
        if kv_cfg is not None and getattr(kv_cfg, "enable_block_reuse", False):
            mamba_cfg = getattr(kv_cfg, "mamba_state_config", None)
            if getattr(mamba_cfg, "periodic_snapshot_interval", 0) or getattr(
                mamba_cfg, "additional_snapshot_offsets_from_start", None
            ):
                return False
            # Also skip trimming for any request that has an interior KDA mid-chunk checkpoint
            # pending inside this chunk (KdaMidchunkCacheMixin), so draft KV covers that point too.
            kda_ckpts = getattr(self._ctx_kv_manager, "_kda_checkpoints", None)
            if kda_ckpts and any(
                rid in kda_ckpts
                for rid in spec_metadata.request_ids[
                    : int(getattr(attn_metadata, "num_contexts", 0))
                ]
            ):
                return False
        num_contexts = int(getattr(attn_metadata, "num_contexts", 0))
        num_ctx_tokens = int(getattr(attn_metadata, "num_ctx_tokens", 0))
        if num_contexts <= 0 or num_ctx_tokens <= 0:
            return False

        # Compute per-request kept tail length: retain only the trailing `window` tokens of each
        # chunk (rounded down to block boundary so partial trailing pages stay fully populated),
        # plus any tokens when chunk <= keep_budget. Fall back cleanly if nothing is trimmed.
        page_size = int(self._ctx_page_size)
        keep_budget = window + page_size
        seq_lens = [int(attn_metadata._seq_lens[i]) for i in range(num_contexts)]
        if sum(seq_lens) != num_ctx_tokens or all(s <= keep_budget for s in seq_lens):
            return False

        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        if captured_hs is None:
            return False
        ctx_hs = captured_hs[:num_ctx_tokens]

        host_pos = spec_metadata.host_position_ids
        ctx_alloc = (
            (self._ctx_block_counts[:num_contexts] * page_size).tolist()
            if self._ctx_block_tables is not None
            else None
        )
        ctx_len_updates: dict[int, int] = {}
        ctx_base_updates: dict[int, int] = {}
        kept_slices: list[tuple[int, int]] = []
        req_plans: list[tuple[int, int, int, int, int, int, int]] = []
        offset = 0
        compact_off = 0
        for i in range(num_contexts):
            req_id = spec_metadata.request_ids[i]
            slen = seq_lens[i]
            if slen == 0:
                first_pos = 0
            elif host_pos is not None:
                first_pos = int(host_pos[offset])
            else:
                first_pos = int(position_ids[offset].item())

            reset = self._req_ctx_pos.get(req_id) != first_pos
            if (
                self._assign_slot(
                    req_id, reset=reset, updates=ctx_len_updates, bases=ctx_base_updates
                )
                is None
            ):
                logger.warning("DFlash: no free slots, skipping context store")
                self._req_ctx_pos.pop(req_id, None)
                offset += slen
                continue

            slot = self._req_to_slot[req_id]
            cur = ctx_len_updates.get(slot, self._ctx_len_host[slot])
            cap = self._max_ctx if ctx_alloc is None else min(self._max_ctx, ctx_alloc[i])
            start = self._ctx_store_start(cur, first_pos)
            if start is None:
                logger.warning(
                    f"DFlash: {type(self).__name__} numbers drafter slots from 0 and cannot store "
                    f"the context chunk at position {first_pos} of request {req_id} on a "
                    "sliding-window draft KV pool; skipping its context store."
                )
                self._req_to_slot.pop(req_id, None)
                self._req_ctx_pos.pop(req_id, None)
                ctx_len_updates[slot] = 0
                self._free_slots.append(slot)
                offset += slen
                continue
            base = self._ctx_base_for_store(cur, start)
            if base is not None:
                ctx_base_updates[slot] = base
            cur = start
            if cur + slen > cap:
                if self._drop_overflowing_chunk(req_id, slot, first_pos + slen, ctx_len_updates):
                    offset += slen
                    continue
                logger.warning(
                    f"DFlash: ctx overflow on slot {slot} "
                    f"({cur} + {slen} > {cap}); skipping its context store."
                )
                self._req_to_slot.pop(req_id, None)
                self._req_ctx_pos.pop(req_id, None)
                ctx_len_updates[slot] = 0
                self._free_slots.append(slot)
                offset += slen
                continue
            end = cur + slen
            self._req_ctx_pos[req_id] = first_pos + slen
            # Only project & write the trailing [write_start, end) covering the retention window
            # (aligned down to a page boundary so no retained page has an unwritten prefix).
            write_start = max(cur, ((end - window) // page_size) * page_size) if slen > 0 else end
            kept = end - write_start
            if kept > 0:
                src_lo = offset + (write_start - cur)
                kept_slices.append((src_lo, src_lo + kept))
                ctx_len_updates[slot] = end
                req_plans.append((i, req_id, slot, write_start, end, compact_off, kept))
                compact_off += kept
            self._after_context_chunk(req_id, slot, end)
            offset += slen

        if kept_slices:
            if len(kept_slices) == 1:
                s0, s1 = kept_slices[0]
                compact_hs = ctx_hs[s0:s1]
            else:
                idx_np = np.concatenate(
                    [np.arange(lo, hi, dtype=np.int64) for lo, hi in kept_slices]
                )
                idx_dev = torch.from_numpy(idx_np).to(device=ctx_hs.device, non_blocking=True)
                compact_hs = ctx_hs.index_select(0, idx_dev)
            ctx_proj = draft_model.project_target_hidden(compact_hs)
            cache_dtype = self._ctx_kv_buf[0].dtype
            if cache_dtype == torch.float8_e4m3fn:
                cache_dtype = ctx_proj.dtype
            ctx_proj = ctx_proj.to(cache_dtype)

            # Single batched precompute_context_kv + paged write across all kept context tails.
            if len(req_plans) == 1:
                row_i, _, _, w_start, end, c_off, kept = req_plans[0]
                local_pos = torch.arange(w_start, end, dtype=torch.long, device=ctx_proj.device)
                rows_t = torch.full((kept,), row_i, dtype=torch.long, device=ctx_proj.device)
            else:
                pos_np = np.concatenate(
                    [np.arange(ws, e, dtype=np.int64) for _, _, _, ws, e, _, _ in req_plans]
                )
                row_np = np.concatenate(
                    [np.full(k, ri, dtype=np.int64) for ri, _, _, _, _, _, k in req_plans]
                )
                local_pos = maybe_pin_memory(torch.from_numpy(pos_np)).to(
                    ctx_proj.device, non_blocking=True
                )
                rows_t = maybe_pin_memory(torch.from_numpy(row_np)).to(
                    ctx_proj.device, non_blocking=True
                )
            chunk_k, chunk_v = draft_model.precompute_context_kv(ctx_proj, local_pos)
            self._store_context_kv_paged(chunk_k, chunk_v, rows_t, local_pos)

        self._write_ctx_len(ctx_len_updates, ctx_base_updates)
        return True

    def _store_prefill_context(
        self, draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
    ):
        """The engine's context store, then one upload of the position offsets it recorded
        (``_drop_overflowing_chunk``, ``_after_context_chunk``)."""
        self._context_position_offsets = {}
        counts = self._ctx_block_counts
        try:
            # The eager prefill store reads allocation bounds on the host. Reuse the counts
            # from table preparation so it can overlap the preceding forward.
            if self._ctx_block_counts_host is not None:
                self._ctx_block_counts = torch.as_tensor(self._ctx_block_counts_host, device="cpu")
            if not self._store_prefill_context_windowed(
                draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
            ):
                super()._store_prefill_context(
                    draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
                )
        finally:
            self._ctx_block_counts = counts
        self._write_slot_values(self._ctx_position_offset, self._context_position_offsets)

    def _ctx_alloc_tokens(self, attn_metadata, num_contexts: int) -> list[int]:
        """The engine's per-row allocation, in global positions under Helix: a table entry is one ledger block,
        whose ``cp_size`` rank-local pages cover ``cp_size`` times the positions of this rank's page."""
        alloc = super()._ctx_alloc_tokens(attn_metadata, num_contexts)
        shard = self._helix_shard() if self._has_unified_draft_cache() else None
        if shard is None:
            return alloc
        return [positions * shard.cp_size for positions in alloc]

    def _drop_overflowing_chunk(
        self, req_id: int, slot: int, chunk_end: int, ctx_len_updates: dict
    ) -> bool:
        """Drop an overflowing unified-cache chunk and record its empty history at ``chunk_end``.

        The request keeps its slot and absolute position so later chunks stay aligned.
        With other caches, defer to the engine.
        """
        if not self._has_unified_draft_cache():
            return super()._drop_overflowing_chunk(req_id, slot, chunk_end, ctx_len_updates)
        ctx_len_updates[slot] = 0
        self._req_ctx_pos.pop(req_id, None)
        self._context_position_offsets[slot] = chunk_end
        self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
        self._context_histories[req_id] = StandaloneDraftHistory(0, chunk_end)
        return True

    def _after_context_chunk(self, req_id: int, slot: int, end: int) -> None:
        """Record the stored chunk's history, slot position offset, and cache binding."""
        if not self._has_unified_draft_cache():
            super()._after_context_chunk(req_id, slot, end)
            return
        position = self._req_ctx_pos[req_id]
        self._context_position_offsets[slot] = position - end
        self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
        window = self._ctx_kv_manager.draft_window_size
        length = end if window is None else min(end, window)
        self._context_histories[req_id] = StandaloneDraftHistory(length, position)

    def _prepare_paged_latent_gen_inputs(
        self,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata,
        spec_metadata,
        draft_model,
        total_target_tokens: int,
        mask_token_id: int,
        trained_mask_embedding: Optional[torch.Tensor],
    ) -> dict:
        """The engine's fused generation-step preparation; under Helix, its copy over this rank's pages
        (``_prepare_helix_paged_latent_gen_inputs``). With a unified draft cache, what the ``_max_ctx`` cap drops from
        this step's lengths first moves the slots' position offsets (on the device, before the preparation advances
        the lengths; the dummy slot's stays)."""
        if self._has_unified_draft_cache():
            gens = slice(attn_metadata.num_contexts, attn_metadata.num_seqs)
            slots = self._batch_to_slot_buffer.tensor[gens]
            dropped = self._ctx_len[slots] + num_accepted_tokens[gens] - self._max_ctx
            dropped = torch.where(slots == self._dummy_slot, 0, dropped.clamp_min(0))
            self._ctx_position_offset.index_add_(0, slots, dropped)
        args = (accepted_tokens, num_accepted_tokens, attn_metadata, spec_metadata, draft_model)
        args += (total_target_tokens, mask_token_id, trained_mask_embedding)
        shard = self._helix_shard()
        if shard is None:
            return super()._prepare_paged_latent_gen_inputs(*args)
        return self._prepare_helix_paged_latent_gen_inputs(*args, shard)

    def _prepare_helix_paged_latent_gen_inputs(
        self,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata,
        spec_metadata,
        draft_model,
        total_target_tokens: int,
        mask_token_id: int,
        trained_mask_embedding: Optional[torch.Tensor],
        shard: HelixDraftShard,
    ) -> dict:
        """``DFlashWorker._prepare_paged_latent_gen_inputs`` (``speculative/dflash.py``) with the Helix kernels."""
        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        width = self._draft_tokens_per_req
        block_size = self._compute_block_size
        prep = helix_paged_latent_prepare(
            num_accepted_tokens,
            accepted_tokens,
            self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens],
            self._ctx_len,
            self._ctx_base_pages,
            self._ctx_block_counts,
            self._ctx_block_tables,
            attn_metadata._seq_lens_cuda,
            num_contexts,
            self._dummy_slot,
            self._max_ctx,
            self._ctx_page_size,
            block_size,
            width,
            shard.cp_size,
            shard.cp_rank,
        )
        attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = width

        noise_embedding = dflash_noise_block_embedding(
            draft_model.draft_model_full.model.embed_tokens,
            prep.bonus,
            mask_token_id,
            block_size,
            trained_mask_embedding,
        )
        gen_start = attn_metadata.num_ctx_tokens
        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        gen_hs = captured_hs[gen_start : gen_start + num_gens * width]
        projected = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
        latent, _ = draft_model.precompute_context_kv(
            projected.to(self._ctx_kv_buf[0].dtype), prep.ctx_positions
        )
        helix_store_context_latents(
            latent[:, :, 0],
            self._ctx_kv_buf,
            self._ctx_kv_ptrs,
            prep.store_pages,
            prep.store_offsets,
            prep.store_mask,
        )
        gen_rows = torch.arange(
            num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
        )
        self._ctx_block_tables_read[gen_rows] = dflash_rebased_ctx_rows(
            self._ctx_block_tables[gen_rows], prep.rebase_pages
        )
        return {
            "lilicorr_anchor": None,
            "noise_embedding": noise_embedding,
            "query_positions": prep.query_positions,
            "num_ctx_per_req": prep.num_ctx,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": gen_rows,
            "first_prev_tokens": prep.bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_block_tables_read,
            "block_placement": DraftBlockPlacement(
                prep.blk_pages, prep.blk_offsets, prep.blk_seq_lens, prep.blk_kv_bounds
            ),
        }

    def _restored_ctx_len(self, history: Optional[StandaloneDraftHistory]) -> int:
        """The context length a slot binding ``history`` resumes at.

        The draft block table is the manager's, addressed by absolute position. A history that holds every position
        the drafter's window reads (its last ``min(position, draft_window_size)``; all of them without a window)
        resumes at its position, capped at ``_max_ctx``, so the window reads the pages the request holds. A shorter
        history (a chunk its pages could not hold was dropped) resumes at its valid length. Either way the rest of the
        position is the slot's position offset.
        """
        if history is None:
            return 0
        window = self._ctx_kv_manager.draft_window_size
        held = history.position if window is None else min(history.position, window)
        if history.valid_length < held:
            return history.valid_length
        return min(history.position, self._max_ctx)

    def _prepare_managed_history(self, request_ids: list[int], num_contexts: int = 0) -> list[int]:
        """Restore newly resident histories without rewinding overlapping iterations."""
        updates = {self._dummy_slot: 0}
        offsets = {self._dummy_slot: 0}
        restore_rows = []
        real_request_ids = {
            request_id
            for request_id in request_ids
            if request_id != ATTENTION_DP_DUMMY_REQUEST_ID
            and request_id < self._graph_dummy_id_floor
            and request_id not in self._ctx_kv_manager._draft_dummy_request_ids
        }
        # DFlash metadata can recycle a slot before managed preparation. Release the
        # native cache handle even when its request has already left the slot map.
        for request_id in self._managed_cache_bindings.keys() - real_request_ids:
            del self._managed_cache_bindings[request_id]
        for request_id in list(self._req_to_slot):
            if request_id not in real_request_ids:
                slot = self._req_to_slot.pop(request_id)
                updates[slot] = 0
                offsets[slot] = 0
                self._req_ctx_pos.pop(request_id, None)
                self._free_slots.append(slot)
        for row, request_id in enumerate(request_ids):
            if request_id in real_request_ids:
                self._assign_slot(request_id)
            slot = self._req_to_slot.get(request_id)
            if slot is not None:
                cache = self._ctx_kv_manager.kv_cache_map[request_id]
                if self._managed_cache_bindings.get(request_id) is cache:
                    continue
                history = self._ctx_kv_manager.get_draft_history(request_id)
                updates[slot] = self._restored_ctx_len(history)
                if (
                    row < num_contexts
                    and history is not None
                    and self._ctx_kv_manager._optional_draft_group is not None
                ):
                    # Context stores index the absolute page table and apply RoPE at that
                    # position, even when the first readable token is inside this chunk.
                    updates[slot] = min(history.position, self._max_ctx)
                self._req_ctx_pos[request_id] = history.position if history is not None else 0
                offsets[slot] = self._req_ctx_pos[request_id] - updates[slot]
                self._managed_cache_bindings[request_id] = cache
                restore_rows.append(row)
        # Metadata may have seeded a generation slot for a separate pool. Restored histories
        # address the transferred pages at their absolute positions, starting at table column 0.
        if not self._write_ctx_len_merged(updates, dict.fromkeys(updates, 0)):
            self._write_ctx_len(updates, dict.fromkeys(updates, 0))
        if not _stage_slot_values(
            DraftCacheCopy.CTX_POSITION_OFFSET, self._ctx_position_offset, offsets
        ):
            self._write_slot_values(self._ctx_position_offset, offsets)
        self._rebuild_batch_to_slot(request_ids)
        self._managed_context_ids = tuple(
            rid for rid in request_ids[:num_contexts] if rid in real_request_ids
        )
        self._managed_request_ids = tuple(
            rid for rid in request_ids[num_contexts:] if rid in real_request_ids
        )
        if not self._managed_request_ids:
            return restore_rows
        # Each upload owns fresh host storage. PyTorch's pinned allocator defers
        # recycling it until the asynchronous copy completes.
        _upload(
            DraftCacheCopy.SNAPSHOT_SLOTS,
            self._managed_snapshot_slots[: len(self._managed_request_ids)],
            torch.tensor(
                [self._req_to_slot[request_id] for request_id in self._managed_request_ids],
                dtype=torch.long,
                device="cpu",
                pin_memory=prefer_pinned(),
            ),
        )
        return restore_rows

    def _gather_managed_context(self, request_ids: list[int], restore_rows: list[int]) -> None:
        """Refresh VANILLA's dense staging; manager pages remain authoritative."""
        # A drafter that reads the pages itself (MLA) has no dense staging.
        if self._dflash_attention_backend != "VANILLA" or self._ctx_k_buf is None:
            return
        for row in restore_rows:
            request_id = request_ids[row]
            slot = self._req_to_slot.get(request_id)
            if slot is None:
                continue
            length = self._ctx_len_host[slot]
            positions = torch.arange(length, device=self._ctx_k_buf.device)
            pages = self._ctx_block_tables[row, positions // self._ctx_page_size].long()
            offsets = positions % self._ctx_page_size
            for layer_idx, pool in enumerate(self._ctx_kv_buf):
                self._ctx_k_buf[slot, layer_idx, :length] = pool[pages, 0, :, offsets, :]
                self._ctx_v_buf[slot, layer_idx, :length] = pool[pages, 1, :, offsets, :]

    def prepare_managed_draft_cache(
        self, draft_model, spec_metadata, attn_metadata, resource_manager
    ) -> None:
        """Refresh managed inputs before eager execution, capture, or graph replay."""
        from .dflash2_sampling import dflash2_invalidate_arrived_rows

        dflash2_invalidate_arrived_rows(self, spec_metadata, attn_metadata)
        manager = self.get_draft_kv_cache_manager(resource_manager)
        if not _has_standalone_draft_cache(manager):
            return
        self._lazy_init_ctx_buffers(draft_model, spec_metadata, attn_metadata, manager)
        self._context_histories.clear()
        # GQA prefill writes one entry per prompt token and knows each chunk's end on the host.
        num_contexts = attn_metadata.num_contexts if self._ctx_kv_factor == 2 else 0
        restore_rows = self._prepare_managed_history(spec_metadata.request_ids, num_contexts)
        self._refresh_ctx_block_tables(
            attn_metadata, attn_metadata.num_seqs, spec_metadata.request_ids
        )
        self._gather_managed_context(spec_metadata.request_ids, restore_rows)

    def snapshot_managed_draft_history(self) -> None:
        """Publish context histories and queue this forward's device readback on the manager."""
        if not self._has_unified_draft_cache():
            return
        window = self._ctx_kv_manager.draft_window_size
        # Overlap can release an expired window and schedule the next chunk before sampling
        # publishes a device snapshot. Prefill's position and valid length are already known.
        for rid in self._managed_context_ids:
            slot = self._req_to_slot[rid]
            if slot in self._context_position_offsets:
                length = self._ctx_len_host[slot]
                position = length + self._context_position_offsets[slot]
                if self._ctx_kv_manager._optional_draft_group is not None:
                    previous = self._ctx_kv_manager.get_draft_history(rid)
                    if previous is not None:
                        length = min(length, previous.valid_length + position - previous.position)
                self._ctx_kv_manager.set_draft_history(
                    rid, min(length, window) if window is not None else length, position
                )
        if not self._managed_request_ids:
            return
        # The executor can release pages before the queued readback is published.
        # The next prepare must validate the remaining pages against the new context history.
        if self._context_histories:
            for request_id in self._managed_request_ids:
                history = self._context_histories.get(request_id)
                if history is not None:
                    self._ctx_kv_manager.set_draft_history(
                        request_id, history.valid_length, history.position
                    )
            self._context_histories.clear()
        # Preparation, forward, snapshot gathers and the next preparation run
        # on the execution stream, so its next upload cannot overtake this read.
        slots = self._managed_snapshot_slots[: len(self._managed_request_ids)]
        lengths = self._ctx_len[slots]
        positions = lengths + self._ctx_position_offset[slots]
        if window is not None:
            # A windowed draft pool keeps only the last `window` positions before
            # `position`; the decode reads no further back.
            lengths = lengths.clamp(max=window)
        self._ctx_kv_manager.queue_draft_history_update(
            DraftHistoryUpdate.capture(
                self._ctx_kv_manager,
                self._managed_request_ids,
                torch.stack((lengths, positions), dim=1),
            )
        )

    def _managed_ctx_pool(self, draft_kv_cache_manager, L, nkv, hd, dtype, kv_factor=2):
        """Per-layer views of the unified draft cache's pages, which the manager funds and addresses (its
        ``tokens_per_block`` is the page size, and it supplies the draft block indices); the engine's pool
        binding for any other draft KV cache manager.

        The pool may store the drafter's K/V in FP8; writes convert. A pool that does not match the drafter's
        layout fails: the drafter's context has no private arena to fall back to here.
        """
        if not _has_standalone_draft_cache(draft_kv_cache_manager):
            return super()._managed_ctx_pool(draft_kv_cache_manager, L, nkv, hd, dtype, kv_factor)
        self._ctx_layer_ids = tuple(range(L))
        layers = [draft_kv_cache_manager.get_draft_buffers(i, kv_layout="HND") for i in range(L)]
        # kv_factor 1 is the MLA drafter's SELFKONLY pool: one latent, no V.
        expected = (kv_factor, nkv, draft_kv_cache_manager.tokens_per_block, hd)
        for layer in layers:
            if tuple(layer.shape[1:]) != expected or layer.dtype not in (
                dtype,
                torch.float8_e4m3fn,
            ):
                raise ValueError("Unified draft cache pool does not match the drafter KV layout")
        base = layers[0]
        logger.info(
            f"DFlash: binding the drafter ctx cache to the draft KV cache manager pool: "
            f"{L} x {tuple(base.shape)} {base.dtype}, page_size={base.size(-2)}"
        )
        return layers

    def _refresh_ctx_block_tables(
        self, attn_metadata, num_seqs: int, request_ids: list[int] | None = None
    ) -> bool:
        """Upload this iteration's draft block table and block counts from the unified draft cache into the
        persistent buffers (the host counts kept in ``_ctx_block_counts_host``); decode the metadata's
        draft block offsets through ``decode_draft_block_table`` otherwise.

        In place and fixed-shape so a captured graph keeps reading the same tensor. Returns False when there is
        no table to fill.
        """
        if self._ctx_block_tables is None or num_seqs <= 0:
            return False
        if not self._has_unified_draft_cache():
            self._ctx_block_counts_host = None
            offsets_name = (
                "kv_cache_block_offsets"
                if self._ctx_unified_cache
                else "draft_kv_cache_block_offsets"
            )
            src = getattr(attn_metadata, offsets_name, None)
            if src is None:
                raise RuntimeError(
                    "DFlash: bound to the draft KV pool but "
                    f"{type(attn_metadata).__name__} carries no "
                    f"{offsets_name} this iteration."
                )
            self._forget_ctx_block_tables_record()
            decode_draft_block_table(
                src[self._ctx_pool_idx, :num_seqs, 0],
                self._ctx_block_divisor,
                self._ctx_block_tables,
                self._ctx_block_counts,
                block_offset=self._ctx_block_offset,
                extents=self._ctx_block_extents,
            )
            return True
        if request_ids is None:
            # The runner refreshed these buffers in prepare_managed_draft_cache before
            # entering the model. The same addresses are inputs to every graph replay.
            return True
        table = self._ctx_kv_manager.get_draft_block_table(request_ids[:num_seqs])
        # Pinned: a pageable upload would wait for the step in flight.
        table = maybe_pin_memory(table)
        self._upload_ctx_block_tables(table, num_seqs)
        counts = [self._ctx_kv_manager.get_draft_num_blocks(rid) for rid in request_ids[:num_seqs]]
        _upload(
            DraftCacheCopy.BLOCK_COUNTS,
            self._ctx_block_counts[:num_seqs],
            torch.tensor(counts, dtype=torch.long, device="cpu", pin_memory=prefer_pinned()),
        )
        self._ctx_block_counts_host = counts
        return True


__all__ = ["UnifiedDraftCacheWorkerMixin"]
