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

import os
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, List, Optional

import torch
from torch import nn

from tensorrt_llm._utils import async_tensor_h2d, maybe_pin_memory, prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention_backend import AttentionMetadata
from ..pyexecutor.input_commit import active_input_commit
from ..pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from ..pyexecutor.mamba_cache_manager import MambaHybridCacheManager
from ..pyexecutor.resource_manager import BaseResourceManager, ResourceManagerType
from ..pyexecutor.standalone_draft_cache import DraftHistoryUpdate
from .accept_stats import maybe_create_recorder
from .dflash_attention import (
    get_dflash_trtllm_gen_ops,
    to_draft_fp8,
    validate_dflash_trtllm_gen_runtime,
)
from .dflash_gqa_fused import dflash_gqa_ctx_kv_store, gqa_fused_enabled
from .interface import SpecMetadata, SpecWorkerBase
from .spec_tail_kernels import (
    decode_draft_block_table,
    dflash_gen_prepare,
    dflash_noise_embedding,
    fused_next_new_tokens,
    spec_tail_fusion_enabled,
    store_mla_context_latents,
    vocab_shard_embedding,
)
from .vocab_parallel import (
    VocabParallelHead,
    VocabShardedLogits,
    vocab_parallel_enabled,
    vocab_parallel_sampling_enabled,
)

if TYPE_CHECKING:
    from ...llmapi.llm_args import DFlashDecodingConfig
    from ..pyexecutor.resource_manager import ResourceManager

# Context positions a draft context window move copies per gather/scatter pass (bounds its
# staging buffers to a few tens of MB).
_DRAFT_WINDOW_MOVE_CHUNK = 32768


def _fused_prologue_on() -> bool:
    """``TLLM_DFLASH_FUSED_PROLOGUE=1``, read per call (a CUDA graph keeps what was
    read at capture): the fused generation-step preparation reuses its shape-only
    block-decode operands (the in-block causal mask and the batch rows) instead of
    building them every step. Same values."""
    return os.environ.get("TLLM_DFLASH_FUSED_PROLOGUE", "0") == "1"


def dflash_draft_slot_ids(
    num_gens: int,
    block_size: int,
    num_draft_tokens: int,
    shift_label: bool,
    device="cuda",
) -> torch.Tensor:
    """Flat indices into the [num_gens * block_size] drafter block outputs
    whose hidden states produce the K draft-token logits per request.

    Plain DFlash (K2.7 convention, shift_label off): the hidden state at
    mask slot j (j = 1..K) predicts draft token j; slot 0 (which holds the
    anchor/bonus token) is unused.

    DSpark shift_label convention (DeepSpec: labels for a block anchored at
    position p are input_ids[p+1 .. p+block_size], so the hidden state at
    block slot j predicts the token at position p+1+j): slots 0..K-1 are
    used, and slot 0 — the anchor token slot — predicts the first draft
    token.
    """
    request_bases = torch.arange(num_gens, dtype=torch.long, device=device) * block_size
    offsets = torch.arange(num_draft_tokens, dtype=torch.long, device=device)
    first_slot = 0 if shift_label else 1
    return (request_bases.unsqueeze(1) + first_slot + offsets.unsqueeze(0)).flatten()


def dflash_position_ceiling(max_ctx: int, block_size: int, max_draft_len: int) -> int:
    """Positions a drafter that indexes absolute positions must be able to encode.

    The forward reads two position sets past the accumulated context, both
    starting from a ctx_len clamped to ``max_ctx``:

      * block decode  ``ctx_len + num_accepted + j``, ``j in [0, block_size)``
      * context KV    ``ctx_len + [0, max_draft_len]``

    so the largest index is ``max_ctx + max(block_size, max_draft_len + 1) - 1``
    and a table needs one entry more than that. Derived from the runtime
    ``max_ctx`` rather than from model_config: py_executor_creator raises the
    engine's max_seq_len past the configured value and never writes it back, so
    any config-derived reconstruction drifts from what ctx_len is clamped to.
    """
    return int(max_ctx) + max(int(block_size), int(max_draft_len) + 1)


@dataclass
class DFlashSpecMetadata(SpecMetadata):
    """Metadata for DFlash speculative decoding.

    Captures hidden states from specific target model layers during the target
    forward pass, which are then projected through fc + hidden_norm and fed to
    the DFlash draft model as cross-attention context.
    """

    batch_indices_cuda: Optional[torch.Tensor] = None
    spec_resource_manager: Optional[BaseResourceManager] = None

    # Hidden state capture fields
    layers_to_capture: Optional[List[int]] = None
    hidden_size: int = 0
    max_num_tokens: int = 0
    dtype: torch.dtype = torch.bfloat16
    captured_hidden_states: Optional[torch.Tensor] = None

    def __post_init__(self):
        # Keep the full slot capacity across CUDA graph copies, whose
        # max_num_requests is narrowed to the captured graph bucket.
        self.num_seq_slots = self.num_seq_slots or self.max_num_requests
        # Same for the engine batch, which sizes the worker's context slots.
        self.max_generation_batch = self.max_generation_batch or self.max_num_requests

        self.batch_indices_cuda = torch.empty(
            [self.max_num_requests],
            dtype=torch.int,
            device="cuda",
        )

        self.is_spec_dec_tree = False
        self.is_spec_dec_dynamic_tree = False

        # Set up hidden state capture buffer
        if self.layers_to_capture is not None and len(self.layers_to_capture) > 0:
            self.layers_to_capture = sorted(list(self.layers_to_capture))
            self.num_capture_layers = len(self.layers_to_capture)
            # O(1) lookups for is_layer_capture() and maybe_capture_hidden_states()
            self._capture_layer_set = frozenset(self.layers_to_capture)
            self._layer_to_idx = {lid: i for i, lid in enumerate(self.layers_to_capture)}
            self.captured_hidden_states = torch.empty(
                (self.max_num_tokens, self.hidden_size * self.num_capture_layers),
                dtype=self.dtype,
                device="cuda",
            )
            logger.info(
                f"DFlash: capturing hidden states from layers {self.layers_to_capture}, "
                f"buffer shape {self.captured_hidden_states.shape}"
            )
        else:
            self.num_capture_layers = 0
            self._capture_layer_set = frozenset()
            self._layer_to_idx = {}

    def prepare(self):
        assert self.request_ids is not None

        num_seqs = len(self.request_ids)
        input_commit = active_input_commit()
        if input_commit is not None:
            input_commit.stage(self.batch_indices_cuda[:num_seqs], range(num_seqs))
        else:
            batch_indices = torch.arange(
                num_seqs, dtype=torch.int, device="cpu", pin_memory=prefer_pinned()
            )
            self.batch_indices_cuda[:num_seqs].copy_(batch_indices, non_blocking=True)

        # Update slot mapping for DFlash context buffers
        worker = getattr(self, "_dflash_worker", None)
        if worker is not None and worker._ctx_buf_inited and not worker._has_unified_draft_cache():
            current = set(self.request_ids)
            freed_slots = []
            for rid in list(worker._req_to_slot.keys()):
                if rid not in current:
                    freed_slots.append(worker._req_to_slot.pop(rid))
                    worker._free_slots.append(freed_slots[-1])
            if freed_slots:
                # Not `_ctx_len[slot] = 0`: indexed assignment of a Python
                # scalar copies it to the GPU with a stream sync, which waits
                # for the in-flight decode graph.
                worker._ctx_len.index_fill_(
                    0, async_tensor_h2d(freed_slots, torch.long, worker._ctx_len.device), 0
                )

            # Give every real generation request a slot even though it never
            # ran a context forward here. A disaggregated generation worker
            # receives prompt KV from the context server, so
            # _store_prefill_context -- the only other place that assigns --
            # never runs and _req_to_slot stays empty; without this the
            # fallback below collapses every concurrent request onto the single
            # dummy slot and they overwrite each other's drafter context at
            # batch size > 1. Mirrors the DSpark fix for GitHub #16767.
            # Dummies keep the dummy slot: their drafts are discarded.
            num_contexts = max(0, len(self.request_ids) - self.num_generations)
            for rid in self.request_ids[num_contexts:]:
                if (
                    rid != ATTENTION_DP_DUMMY_REQUEST_ID
                    and rid < worker._graph_dummy_id_floor
                    and rid not in worker._req_to_slot
                ):
                    worker._assign_slot(rid)

            # Route unknown request IDs (cuda graph padding or warmup dummies)
            # to dummy slot to avoid corrupting real request's context
            slots = [worker._req_to_slot.get(rid, worker._dummy_slot) for rid in self.request_ids]
            if input_commit is not None:
                input_commit.stage(worker._batch_to_slot[:num_seqs], slots)
            else:
                mapping = torch.tensor(
                    slots,
                    dtype=torch.long,
                    device="cpu",
                    pin_memory=prefer_pinned(),
                )
                worker._batch_to_slot[:num_seqs].copy_(mapping, non_blocking=True)

    def is_layer_capture(self, layer_id: int) -> bool:
        return layer_id in self._capture_layer_set

    def maybe_capture_hidden_states(
        self, layer_id: int, hidden_states: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> None:
        """Capture hidden states from a target model layer into the buffer.

        The ``residual`` convention is model-specific: Qwen3/Llama-style callers
        pass the pre-add pair and this folds them, while K3 hands in an
        already-mixed aggregated stream value and passes ``residual=None``
        (see the DSpark tap in ``modeling_kimi_linear.py``).
        """
        if self.captured_hidden_states is None:
            return
        i = self._layer_to_idx.get(layer_id)
        if i is not None:
            num_tokens = hidden_states.shape[0]
            to_save = hidden_states + residual if residual is not None else hidden_states
            self.captured_hidden_states[
                :num_tokens, i * self.hidden_size : (i + 1) * self.hidden_size
            ].copy_(to_save, non_blocking=True)

    def get_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Get captured hidden states (all layers concatenated)."""
        if self.captured_hidden_states is None:
            return None
        return self.captured_hidden_states[
            :num_tokens, : self.hidden_size * self.num_capture_layers
        ]


class DFlashWorker(SpecWorkerBase):
    """
    Worker for DFlash speculative decoding.

    DFlash uses the draft model with mask tokens to predict multiple
    draft tokens in parallel. The DFlash draft model uses cross-attention
    to target model hidden states captured from specific layers.

    The target features are projected through fc + hidden_norm and fed
    to the draft model as K/V context in cross-attention. The context
    accumulates across steps - each step adds newly accepted tokens'
    projected hidden states to a per-request buffer, giving the draft
    model the full history of target features.

    Reference: https://arxiv.org/pdf/2602.06036
    """

    def __init__(
        self,
        spec_config: "DFlashDecodingConfig",
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
    ):
        super().__init__(use_separate_draft_kv_cache)
        self.spec_config = spec_config
        self.mapping = mapping
        self._resolved_mask_token_id = None
        self._resolved_block_size = None

        # Pre-allocated per-slot context K/V buffers, built lazily on the
        # first forward. Fixed-size so slot-indexed reads/writes are CUDA
        # graph compatible.
        self._ctx_buf_inited = False
        self._ctx_len = None
        self._ctx_position_offset = None
        self._managed_cache_bindings = {}
        self._managed_request_ids = ()
        self._managed_snapshot_slots: Optional[torch.Tensor] = None
        # Host shadows of _ctx_len and of each request's prompt progress.
        self._ctx_len_host = None
        self._req_ctx_pos = {}
        # Decode the manager draft pool's device block offsets instead of
        # building the table on the host (see _refresh_unified_block_tables).
        self._device_draft_tables = False
        self._draft_table_checks_left = 0
        # Snapshot for rolling back in-place _ctx_len updates when a forward
        # fails (or after warmup). See _ensure_spec_dec_state_restored.
        self._saved_ctx_len = None
        self._saved_ctx_position_offset = None
        self._saved_ctx_len_host = None
        self._saved_req_ctx_pos = None
        self._ctx_len_restore_pending = False
        # Deferred kv_lens_cuda rewind state (see _prepare_kv_for_draft_forward,
        # _apply_kv_rewind_after_draft, _ensure_spec_dec_state_restored).
        self._kv_rewind_pending = False
        self._kv_rewind_amount = None
        self._kv_rewind_nc = None
        self._kv_rewind_bs = None
        self._batch_to_slot = None
        self._max_ctx = 0
        self._ctx_k_buf = None  # [max_batch+1, L, max_ctx+block, nkv, hd]
        self._ctx_v_buf = None
        # Set by _lazy_init_ctx_buffers; every context write switches on the
        # cache layout rather than on which kernel reads it.
        self._ctx_paged = False
        # [L, pages, K/V, nkv, page, hd] when privately allocated, or the draft
        # KV cache manager's per-layer pool views when bound to it.
        self._ctx_kv_buf = None
        # The manager _ctx_kv_buf is borrowed from, so a swap can be detected.
        self._ctx_kv_manager = None
        # Static per-slot page table for the private arena. When bound to the
        # manager it is replaced by _ctx_block_tables, refreshed per iteration.
        self._ctx_page_table = None
        self._ctx_block_tables = None  # [max_batch+1, max_blocks_per_seq] int32
        self._ctx_block_indptr = None
        self._ctx_block_counts = None  # per-request allocated block count
        self._ctx_pool_idx = 0
        self._ctx_block_divisor = 1  # encoded offset -> raw pool block index
        self._ctx_kv_indptr = None
        self._ctx_kv_last_page_len = None
        self._ctx_page_size = 32
        self._ctx_pages_per_slot = 0
        # True only when the drafter reads the draft KV cache manager's pool
        # AND that manager joins the target's reuse protocol, which is what
        # makes a reused prefix's drafter K/V still addressable. Set in
        # _lazy_init_ctx_buffers; read by _store_prefill_context.
        self._ctx_reuse_addressable = False
        self._dflash_attention_backend = spec_config.attention_backend
        # VocabParallelHead per LM head (keyed by id), built on first use.
        self._vocab_parallel_heads = {}

        # Slot management (Python, updated in prepare() and eager mode)
        self._req_to_slot = {}  # request_id -> slot index
        self._free_slots = deque()  # available slot indices
        self._dummy_slot = None  # for cudagraph padding or warmup dummy requests
        self._graph_dummy_id_floor = 1 << 62

        # Opt-in acceptance-statistics recorder (None unless
        # TLLM_DFLASH_ACCEPT_STATS_DIR is set; see accept_stats.py). Only
        # consulted behind `is not None` checks — zero overhead when off.
        self._accept_stats = maybe_create_recorder(
            spec_config.max_draft_len, getattr(mapping, "rank", 0) or 0
        )
        if self._accept_stats is not None:
            logger.info(
                f"DFlash: acceptance-statistics recording enabled -> {self._accept_stats.path}"
            )

        # type(self), not a literal: DSparkWorker does not override
        # __init__, so a hardcoded name reports the base class and the log
        # cannot evidence which worker a run actually used.
        logger.info(
            f"{type(self).__name__} initialized with "
            f"use_separate_draft_kv_cache={use_separate_draft_kv_cache}"
        )

    @property
    def max_draft_len(self) -> int:
        return self.spec_config.max_draft_len

    @property
    def _draft_tokens_per_req(self) -> int:
        """Target-forward tokens per gen request: K drafts + 1 bonus.

        Previously this was 2K (K+1 accepted + K-1 mask fillers), but the
        fillers contribute nothing beyond the K+1 prefix the acceptance
        check and context store consume, so carrying them through every
        target layer is wasted work that dominates step time at large batch.
        """
        return self.max_draft_len + 1

    def _validate_draft_attention_backend(self, draft_model) -> None:
        draft_model_dflash_attention_backend = getattr(
            draft_model, "dflash_attention_backend", None
        )
        if draft_model_dflash_attention_backend is None:
            raise ValueError("DFlash draft model is missing dflash_attention_backend.")
        if self._dflash_attention_backend == "AUTO":
            # The draft model resolved AUTO against its own family and this
            # build; adopt that, because _lazy_init_ctx_buffers keys paging and
            # the trtllm-gen shape checks off the concrete value.
            self._dflash_attention_backend = draft_model_dflash_attention_backend
            return
        if draft_model_dflash_attention_backend != self._dflash_attention_backend:
            raise ValueError(
                "DFlash worker and draft model attention backends must match; "
                f"worker={self._dflash_attention_backend}, "
                f"model={draft_model_dflash_attention_backend}."
            )

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)
        self._validate_draft_attention_backend(draft_model)

    def get_draft_kv_cache_manager(
        self, resource_manager: Optional["ResourceManager"]
    ) -> Optional[BaseResourceManager]:
        if resource_manager is not None:
            manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
            if bool(getattr(manager, "draft_layer_ids", ())):
                return manager
        return super().get_draft_kv_cache_manager(resource_manager)

    def _has_unified_draft_cache(self) -> bool:
        return bool(getattr(self._ctx_kv_manager, "draft_layer_ids", ()))

    def keeps_state_of_unscheduled_requests(self) -> bool:
        # The unified draft cache keeps each request's history in the draft KV
        # cache manager and restores it when the request is scheduled again;
        # the private context buffers free the slot of every request missing
        # from a batch (DFlashSpecMetadata.prepare).
        return self._has_unified_draft_cache()

    def _prepare_managed_history(self, request_ids: list[int]) -> list[int]:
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
        for request_id in list(self._req_to_slot):
            if request_id not in real_request_ids:
                slot = self._req_to_slot.pop(request_id)
                updates[slot] = 0
                offsets[slot] = 0
                self._req_ctx_pos.pop(request_id, None)
                self._managed_cache_bindings.pop(request_id, None)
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
                updates[slot] = history.valid_length if history is not None else 0
                self._req_ctx_pos[request_id] = history.position if history is not None else 0
                offsets[slot] = self._req_ctx_pos[request_id] - updates[slot]
                self._managed_cache_bindings[request_id] = cache
                restore_rows.append(row)
        self._write_ctx_len(updates)
        self._write_slot_values(self._ctx_position_offset, offsets)
        self._batch_to_slot[: len(request_ids)].copy_(
            torch.tensor(
                [self._req_to_slot.get(request_id, self._dummy_slot) for request_id in request_ids],
                dtype=torch.long,
                device="cpu",
                pin_memory=prefer_pinned(),
            ),
            non_blocking=True,
        )
        self._managed_request_ids = tuple(
            request_id for request_id in request_ids if request_id in real_request_ids
        )
        # Each upload owns fresh host storage. PyTorch's pinned allocator defers
        # recycling it until the asynchronous copy completes.
        self._managed_snapshot_slots[: len(self._managed_request_ids)].copy_(
            torch.tensor(
                [self._req_to_slot[request_id] for request_id in self._managed_request_ids],
                dtype=torch.long,
                device="cpu",
                pin_memory=prefer_pinned(),
            ),
            non_blocking=True,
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
        manager = self.get_draft_kv_cache_manager(resource_manager)
        if not getattr(manager, "draft_layer_ids", ()):
            return
        self._lazy_init_ctx_buffers(draft_model, spec_metadata, attn_metadata, manager)
        spec_metadata._dflash_worker = self
        restore_rows = self._prepare_managed_history(spec_metadata.request_ids)
        self._refresh_ctx_block_tables(
            attn_metadata, attn_metadata.num_seqs, spec_metadata.request_ids
        )
        self._move_draft_context_windows(draft_model, spec_metadata.request_ids, restore_rows)
        self._gather_managed_context(spec_metadata.request_ids, restore_rows)

    def _move_draft_context_windows(
        self, draft_model, request_ids: list[int], restore_rows: list[int]
    ) -> None:
        """Move the kept window of every newly bound request the manager left one for."""
        manager = self._ctx_kv_manager
        if not restore_rows or getattr(manager, "draft_context_window", None) is None:
            return
        for row in restore_rows:
            move = manager.take_draft_context_move(request_ids[row])
            if move is not None:
                self._move_draft_context_window(draft_model, row, move)

    def _move_draft_context_window(self, draft_model, row: int, move) -> None:
        """Copy one request's kept context latents to the start of its context, rebased.

        ``restore_draft_history`` bound the request to a context of ``move.dest_start +
        move.length`` tokens (``TLLM_DSPARK_DRAFT_CONTEXT_WINDOW``): its first ``dest_start``
        latents stay where the context worker stored them, and the latents of positions
        ``source_start..`` are copied to ``dest_start..``. Each stored latent carries its RoPE
        rotation for the position it was computed at, so the copy rotates the RoPE slice back by
        ``move.shift`` positions: the drafter's own positions count on from the bound length, and
        every distance it attends over is then the one between the new places. Both ranges lie in
        the prompt this request's pages were allocated for, so no other request's page is read or
        written. Chunks go in increasing order, so no chunk reads a position an earlier chunk
        wrote (``source_start >= dest_start``).
        """
        table = self._ctx_block_tables
        if table is None or self._ctx_kv_buf is None:
            raise RuntimeError("A draft context window needs the unified draft pool's page tables")
        pages_row = table[row]
        page_size = self._ctx_page_size
        device = pages_row.device
        latent_dim = draft_model.kv_lora_rank
        phase = draft_model._mla_freqs_cis(device)[move.shift]
        # A pure rotation: the table also carries YaRN's mscale ratio in its modulus.
        rotation = phase.conj() / phase.abs()
        for start in range(0, move.length, _DRAFT_WINDOW_MOVE_CHUNK):
            count = min(_DRAFT_WINDOW_MOVE_CHUNK, move.length - start)
            source = torch.arange(
                move.source_start + start,
                move.source_start + start + count,
                dtype=torch.long,
                device=device,
            )
            dest = source - move.shift
            source_pages = pages_row[source // page_size].long()
            dest_pages = pages_row[dest // page_size].long()
            source_offsets = source % page_size
            dest_offsets = dest % page_size
            for pool in self._ctx_kv_buf:
                fp8 = pool.dtype == torch.float8_e4m3fn
                # Byte views for FP8, as in _store_context_kv_paged.
                view = pool.view(torch.uint8) if fp8 else pool
                latents = view[source_pages, 0, 0, source_offsets]
                values = latents.view(torch.float8_e4m3fn).float() if fp8 else latents.float()
                rope = torch.view_as_complex(values[:, latent_dim:].reshape(count, -1, 2))
                values[:, latent_dim:] = torch.view_as_real(rope * rotation).reshape(count, -1)
                if fp8:
                    # Only the RoPE slice changed: the latent bytes are copied as they are.
                    moved = latents.clone()
                    moved[:, latent_dim:] = to_draft_fp8(values[:, latent_dim:]).view(torch.uint8)
                else:
                    moved = latents
                    moved[:, latent_dim:] = values[:, latent_dim:].to(pool.dtype)
                view[dest_pages, 0, 0, dest_offsets] = moved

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

    def snapshot_managed_draft_history(self) -> DraftHistoryUpdate | None:
        """Queue iteration-owned readback; the executor publishes after completion."""
        if not self._has_unified_draft_cache() or not self._managed_request_ids:
            return None
        # Preparation, forward, snapshot gathers and the next preparation run
        # on the execution stream, so its next upload cannot overtake this read.
        slots = self._managed_snapshot_slots[: len(self._managed_request_ids)]
        lengths = self._ctx_len[slots]
        positions = lengths + self._ctx_position_offset[slots]
        return DraftHistoryUpdate.capture(
            self._ctx_kv_manager,
            self._managed_request_ids,
            torch.stack((lengths, positions), dim=1),
        )

    def _vocab_parallel_head(self, lm_head) -> Optional[VocabParallelHead]:
        """The cached ``VocabParallelHead`` of ``lm_head``, or None when the
        vocab-parallel paths are off or the head is not a plain vocab shard."""
        if not vocab_parallel_enabled() or lm_head is None:
            return None
        key = id(lm_head)
        if key not in self._vocab_parallel_heads:
            vocab = int(getattr(lm_head, "num_embeddings", 0) or 0)
            supported = vocab > 0 and VocabParallelHead.supported(lm_head, vocab)
            self._vocab_parallel_heads[key] = (
                VocabParallelHead(lm_head, vocab) if supported else None
            )
        return self._vocab_parallel_heads[key]

    def target_vocab_parallel_head(self, lm_head) -> Optional[VocabParallelHead]:
        if self.guided_decoder is not None:
            return None
        return self._vocab_parallel_head(lm_head)

    @staticmethod
    def _vocab_parallel_target_selection_applies(spec_metadata) -> bool:
        """Whether this batch's target tokens can come from shard logits: greedy,
        or temperature-only sampling with the sampling switch on. Rejection
        sampling needs the full target distribution."""
        if spec_metadata.is_all_greedy_sample:
            return True
        if spec_metadata.use_rejection_sampling:
            return False
        from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

        return (
            vocab_parallel_sampling_enabled()
            and spec_metadata.advanced_sampling_mode == AdvancedSamplingMode.NO_TOPK_NO_TOPP
        )

    def _draft_vocab_parallel_head(self, draft_model, spec_metadata):
        """The head greedy draft tokens are selected vocab-parallel with, or None."""
        if (
            spec_metadata.wants_advanced_draft_sampling
            or self.guided_decoder is not None
            or self._d2t is not None
        ):
            return None
        return self._vocab_parallel_head(getattr(draft_model, "lm_head", None))

    def _vocab_parallel_markov_weights(self, draft_model):
        """``(markov_w1, markov_w2)`` of the intra-block Markov head the draft
        tokens chain through, or ``(None, None)`` for the plain per-position
        argmax. Plain DFlash has no Markov head."""
        del draft_model
        return None, None

    def _check_ctx_arena_fits(self, capacity, num_slots, L, nkv, hd, dtype, kv_factor=2):
        """Fail with the arithmetic before allocating the drafter context arena.

        The arena is dense in max_seq_len and lands *after* the KV cache manager
        has already carved its pool, so free_gpu_memory_fraction does not bound
        it. Sized off an unpinned max_seq_len it reaches hundreds of GiB, and the
        bare torch.zeros that follows reports only the failed allocation, naming
        neither the buffer nor the knob that controls it.
        """
        itemsize = torch.tensor([], dtype=dtype).element_size()
        if self._ctx_paged:
            page_size = self._ctx_page_size
            pages_per_slot = (capacity + page_size - 1) // page_size
            arena = L * num_slots * pages_per_slot * kv_factor * nkv * page_size * hd * itemsize
        else:
            arena = kv_factor * num_slots * L * capacity * nkv * hd * itemsize

        free, _total = torch.cuda.mem_get_info()
        gib = 1 << 30
        logger.info(
            f"DFlash: drafter ctx arena needs {arena / gib:.2f} GiB "
            f"(slots={num_slots}, layers={L}, capacity={capacity}, "
            f"kv_heads={nkv}, head_dim={hd}), {free / gib:.2f} GiB free"
        )
        if arena >= free:
            raise RuntimeError(
                f"DFlash drafter context arena needs {arena / gib:.2f} GiB but only "
                f"{free / gib:.2f} GiB is free. It is dense in sequence length: "
                f"slots={num_slots} x layers={L} x capacity={capacity} x "
                f"kv_heads={nkv} x head_dim={hd} x {itemsize}B x {kv_factor} halves. "
                f"capacity comes from max_seq_len (+{self._resolved_block_size} "
                f"block slack), so pass an explicit max_seq_len matching the "
                f"sequences you actually serve instead of letting it fall back to "
                f"the drafter's max_position_embeddings; lowering max_batch_size "
                f"scales it down linearly too."
            )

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
            # what DSpark is, so this drafter does get a manager under DP. The
            # reachable cases are the two-model paths, which never build one.
            return None
        unified = bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
        get_buffers = (
            draft_kv_cache_manager.get_draft_buffers
            if unified
            else draft_kv_cache_manager.get_buffers
        )
        layers = [get_buffers(i, kv_layout="HND") for i in range(L)]
        base = layers[0]
        page_size = draft_kv_cache_manager.tokens_per_block if unified else base.size(-2)
        # kv_factor 1 is the MLA drafter's SELFKONLY pool: one latent, no V.
        expected = (kv_factor, nkv, page_size, hd)
        # A unified pool may store the drafter's K/V in FP8; writes convert.
        allowed_dtypes = (dtype, torch.float8_e4m3fn) if unified else (dtype,)
        for i, layer in enumerate(layers):
            if tuple(layer.shape[1:]) != expected or layer.dtype not in allowed_dtypes:
                if unified:
                    raise ValueError(
                        "Unified DSpark draft pool does not match the drafter KV layout"
                    )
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
        # The two managers hand back different index spaces and only the
        # tensor's own stride distinguishes them. V1 slices one page-major
        # allocation, so index i steps a whole block (stride = num_pool_layers x
        # a layer's block) and the raw block index is what's wanted. V2 wraps
        # the layer's base address in a dense view over the *interleaved* page
        # space -- layer 0's view spans the entire pool -- so index i steps a
        # single layer slot and the same block is num_pool_layers apart.
        # Getting this backwards does not fail: the drafter's layers simply
        # overwrite each other and acceptance quietly drops.
        layer_block_elems = mgr.kv_factor * nkv * page_size * hd
        stride0 = pool[0].stride(0)
        if stride0 == layer_block_elems:
            self._ctx_block_divisor = mgr.kv_factor
        elif stride0 == num_pool_layers * layer_block_elems:
            self._ctx_block_divisor = num_pool_layers * mgr.kv_factor
        else:
            logger.warning(
                f"DFlash: draft KV pool layer stride {stride0} matches neither the per-layer "
                f"({num_pool_layers * layer_block_elems}) nor the interleaved "
                f"({layer_block_elems}) layout; using the private ctx arena rather than "
                f"guessing block indices."
            )
            return False
        logger.info(
            f"DFlash: ctx block offsets pool_idx={self._ctx_pool_idx}, "
            f"divisor={self._ctx_block_divisor}, view_pages={pool[0].size(0)}"
        )
        return True

    def _init_ctx_block_tables(self, num_slots: int, max_blocks: int) -> None:
        self._ctx_block_tables = torch.zeros(
            (num_slots, max_blocks), dtype=torch.int32, device="cuda"
        )
        self._ctx_block_indptr = torch.arange(
            0, (num_slots + 1) * max_blocks, max_blocks, dtype=torch.int32, device="cuda"
        )
        self._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        logger.info(f"DFlash: ctx block tables {tuple(self._ctx_block_tables.shape)}")

    def _refresh_ctx_block_tables(
        self, attn_metadata, num_seqs: int, request_ids: list[int] | None = None
    ) -> bool:
        """Decode this iteration's draft block table into the persistent buffer.

        In place and fixed-shape so a captured graph keeps reading the same
        tensor. Returns False when the metadata carries no draft offsets, which
        is every path that never built a separate draft KV cache.
        """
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
            self._ctx_block_tables[:num_seqs].copy_(table, non_blocking=True)
            self._ctx_block_counts[:num_seqs].copy_(
                torch.tensor(
                    [
                        self._ctx_kv_manager.get_draft_num_blocks(rid)
                        for rid in request_ids[:num_seqs]
                    ],
                    dtype=torch.long,
                    device="cpu",
                    pin_memory=prefer_pinned(),
                ),
                non_blocking=True,
            )
            return True
        src = getattr(attn_metadata, "draft_kv_cache_block_offsets", None)
        if src is None:
            return False
        # Field 0 of the K/V pair: both name the same block for a kv_factor=2
        # pool, and the drafter addresses blocks, not planes.
        if spec_tail_fusion_enabled():
            decode_draft_block_table(
                src[self._ctx_pool_idx, :num_seqs, 0],
                self._ctx_block_divisor,
                self._ctx_block_tables[:num_seqs],
                self._ctx_block_counts[:num_seqs],
            )
            return True
        encoded = src[self._ctx_pool_idx, :num_seqs, 0].to(torch.int64)
        # Placeholder entries past a request's allocation are negative. Count
        # them before clamping: unlike the private arena, whose slots each owned
        # a fixed page range, a write past a request's allocation would land in
        # whatever block 0 belongs to -- another request's.
        self._ctx_block_counts[:num_seqs].copy_((encoded >= 0).sum(dim=1))
        decoded = encoded.clamp_(min=0).div_(self._ctx_block_divisor, rounding_mode="floor")
        self._ctx_block_tables[:num_seqs].copy_(decoded.to(torch.int32))
        return True

    def _init_unified_draft_tables(self, manager) -> None:
        """Choose how the unified pool's block table is built each iteration."""
        self._device_draft_tables = False
        layer = manager.draft_layer_ids[0]
        pool = manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer]]
        if (
            getattr(manager, "_helix_cp_size", 1) != 1
            or getattr(manager, "enable_swa_scratch_reuse", False)
            or manager._index_scale_ints[pool] != manager.get_layer_page_index_scale(layer)
        ):
            logger.warning(
                "DFlash: the draft pool's block offsets cannot be decoded on the device; "
                "building draft block tables on the host."
            )
            return
        self._ctx_pool_idx = pool
        self._ctx_block_divisor = manager.get_layer_kv_factor(layer)
        self._device_draft_tables = True
        self._draft_table_checks_left = 8
        logger.info(
            f"DFlash: draft block tables decoded on the device from pool {pool} "
            f"(divisor {self._ctx_block_divisor})"
        )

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
        self._ctx_block_tables[:num_seqs, :width].copy_(decoded)
        cache_map = self._ctx_kv_manager.kv_cache_map
        counts = []
        for request_id in request_ids[:num_seqs]:
            cache = cache_map.get(request_id)
            counts.append(cache.num_blocks if cache is not None else 0)
        self._ctx_block_counts[:num_seqs].copy_(
            torch.tensor(counts, dtype=torch.long, pin_memory=prefer_pinned()),
            non_blocking=True,
        )
        if self._draft_table_checks_left > 0 and not torch.cuda.is_current_stream_capturing():
            self._draft_table_checks_left -= 1
            if not self._check_device_block_tables(num_seqs, request_ids, counts):
                return False
        return True

    def _check_device_block_tables(
        self, num_seqs: int, request_ids: list[int], counts: list[int]
    ) -> bool:
        """Compare device-decoded rows with the manager's page lists (startup only)."""
        manager = self._ctx_kv_manager
        rows = []
        for row, request_id in enumerate(request_ids[:num_seqs]):
            cache = manager.kv_cache_map.get(request_id)
            if counts[row] > 0 and cache is not None and cache.is_active:
                rows.append(row)
        if not rows:
            return True
        expected = manager.get_batch_cache_indices(
            [request_ids[row] for row in rows], manager.draft_layer_ids[0]
        )
        device_rows = self._ctx_block_tables[rows].cpu()
        for k, row in enumerate(rows):
            got = device_rows[k, : counts[row]].tolist()
            want = expected[k][: counts[row]]
            if any(w >= 0 and g != w for g, w in zip(got, want)):
                logger.error(
                    "DFlash: device-decoded draft block table disagrees with the manager "
                    f"for request {request_ids[row]}; building draft tables on the host."
                )
                self._device_draft_tables = False
                return False
        return True

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        self._validate_draft_attention_backend(draft_model)
        unified = bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
        if self._ctx_buf_inited:
            if self._ctx_kv_manager is draft_kv_cache_manager:
                return
            # KV cache estimation warms up against a probe manager, tears it
            # down, and rebuilds at the measured size. Holding the old pool's
            # tensors across that swap writes freed memory, silently -- and the
            # probe pool is far smaller than the real one, so the first pass is
            # also where a capacity fallback has to be reconsidered.
            logger.info("DFlash: draft KV cache manager replaced, rebinding the ctx cache.")
            self._ctx_buf_inited = False

        # Recorded even when the buffers stay private, so that the estimation
        # pass falling back to the arena still rebinds once the real pool lands.
        self._ctx_kv_manager = draft_kv_cache_manager
        self._ctx_block_tables = None
        # Allocated once and reused for every later batch shape, so size it by
        # the engine batch: create_cuda_graph_metadata narrows
        # max_num_requests to the captured graph bucket, but a step never
        # carries more than max_generation_batch requests (worker slots are
        # freed every step, unlike the seq-slot pool).
        max_batch = spec_metadata.max_generation_batch

        # The drafter's position space is 1:1 with the target's — prefill writes
        # one entry per prompt token, decode appends one per accepted token — so
        # ctx_len can never exceed the served max_seq_len, and there is nothing
        # to configure separately. Prefer runtime max_seq_len over
        # max_position_embeddings: YaRN-style drafters advertise 100k+ positions
        # (K3's is 1048576), which sizes the arena at hundreds of GiB.
        config = getattr(draft_model, "config", None)
        max_pos = getattr(config, "max_position_embeddings", None) if config else None
        runtime_max = getattr(attn_metadata, "max_seq_len", None)
        candidates = [c for c in (runtime_max, max_pos) if c is not None]
        self._max_ctx = min(candidates) if candidates else 8192

        dtype = draft_model.fc.weight.dtype if hasattr(draft_model, "fc") else torch.bfloat16

        # Reserve slot index max_batch as a scratch slot for padding/unknown
        # dummies; real requests only draw slots 0..max_batch-1, so dummy
        # writes land here and can't corrupt a real request's context.
        self._dummy_slot = max_batch
        num_slots = max_batch + 1
        # CUDA-graph padding uses ids counting down from
        # CUDA_GRAPH_DUMMY_REQUEST_ID; a floor of one draft block separates them
        # from real ids. Imported lazily to avoid an import cycle.
        from ..pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID

        self._graph_dummy_id_floor = CUDA_GRAPH_DUMMY_REQUEST_ID - self.max_draft_len

        self._ctx_len = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_position_offset = torch.zeros_like(self._ctx_len)
        self._ctx_len_host = [0] * num_slots
        self._batch_to_slot = torch.zeros(max_batch, dtype=torch.long, device="cuda")
        self._managed_snapshot_slots = torch.empty_like(self._batch_to_slot) if unified else None

        self._free_slots = deque(range(max_batch))
        self._req_to_slot = {}
        self._req_ctx_pos = {}
        self._managed_cache_bindings = {}
        self._managed_request_ids = ()

        self._resolved_block_size = self._resolve_block_size(draft_model)

        # +block_size slack lets each backend append the per-iteration noise
        # K/V after the accumulated request context.
        assert hasattr(draft_model, "_build_fused_kv_buffers"), (
            "DFlash draft model must define _build_fused_kv_buffers."
        )
        draft_model._build_fused_kv_buffers()
        L = draft_model._num_attn_layers
        nh = draft_model._num_heads
        nkv = draft_model._num_kv_heads
        hd = draft_model._head_dim
        kv_factor = getattr(draft_model, "_kv_factor", 2)
        capacity = self._max_ctx + self._resolved_block_size
        # The one number a drafter that builds an absolute-position table needs,
        # published from the only place that knows it: _max_ctx comes from
        # attn_metadata.max_seq_len, the engine's value, which
        # py_executor_creator raises past model_config.max_seq_len and never
        # writes back. Tables are built lazily on first forward and this runs
        # before any of them, so a drafter may read it in place of its
        # config-derived cap.
        draft_model._runtime_position_ceiling = dflash_position_ceiling(
            self._max_ctx, self._resolved_block_size, self.max_draft_len
        )
        # TRTLLM needs pages because its kernels are paged; a drafter can also
        # ask for them on its own (the MLA one does, to get its footprint under
        # free_gpu_memory_fraction) while still reading them eagerly.
        use_paged = self._dflash_attention_backend == "TRTLLM" or getattr(
            draft_model, "_paged_ctx_cache", False
        )
        self._ctx_paged = unified or use_paged
        if self._ctx_paged:
            pool = self._managed_ctx_pool(draft_kv_cache_manager, L, nkv, hd, dtype, kv_factor)
            if pool is not None and getattr(self, "_native_block_active", False):
                self._check_native_block_headroom(draft_kv_cache_manager, unified)
            # The manager's page size wins when bound to it: its pool is already
            # carved, so the drafter adopts the geometry rather than imposing one.
            page_size = self._ctx_page_size if pool is None else pool[0].size(-2)
            self._ctx_page_size = page_size
            if (
                pool is not None
                and getattr(draft_kv_cache_manager, "decode_only_draft_kv", False) is True
            ):
                # A decode-only pool keeps only its slack beyond the tokens generated on
                # this worker; the block latents past the advanced context must still land
                # in the request's pages (see compute_decode_only_draft_kv_slack).
                slack = draft_kv_cache_manager.decode_only_draft_kv_slack
                if self._resolved_block_size + 1 > slack:
                    raise ValueError(
                        f"Decode-only draft KV slack {slack} does not cover the drafter "
                        f"block size {self._resolved_block_size} + 1"
                    )
            if self._dflash_attention_backend == "TRTLLM" and getattr(
                draft_model, "_uses_worker_attention_backend", True
            ):
                # Shape limits of the trtllm-gen FMHA ops -- so they bind only
                # on a drafter those ops actually run. One that brings its own
                # block decode pages the same way but is not shaped like them.
                has_context_attention = any(
                    not draft_model._get_attention_mask_args(layer_idx)[0] for layer_idx in range(L)
                )
                validate_dflash_trtllm_gen_runtime(
                    dtype=dtype,
                    num_heads=nh,
                    num_kv_heads=nkv,
                    head_dim=hd,
                    tokens_per_block=page_size,
                    has_context_attention=has_context_attention,
                )
            # Settle the block table before committing to the pool: it is the
            # last thing that can rule the pool out, and falling back after
            # taking the pool branch would leave no buffer allocated at all.
            if (
                not unified
                and pool is not None
                and not self._init_ctx_block_offsets(
                    draft_kv_cache_manager, pool, L, nkv, hd, page_size
                )
            ):
                pool = None
            if pool is None:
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
                self._ctx_page_table = torch.arange(
                    total_pages, dtype=torch.int32, device="cuda"
                ).view(num_slots, self._ctx_pages_per_slot)
                self._ctx_kv_indptr = torch.arange(
                    0,
                    total_pages + 1,
                    self._ctx_pages_per_slot,
                    dtype=torch.int32,
                    device="cuda",
                )
            else:
                # Nothing is reserved here: pages come from the manager's
                # per-request block table, one iteration at a time, so the
                # drafter's footprint follows the sequences actually served
                # instead of max_batch x max_seq_len. That also means the
                # estimation pass's small probe pool is enough.
                self._ctx_kv_buf = pool
                max_blocks = (
                    draft_kv_cache_manager.draft_max_blocks_per_seq
                    if unified
                    else draft_kv_cache_manager.max_blocks_per_seq
                )
                self._init_ctx_block_tables(num_slots, max_blocks)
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
        if not use_paged:
            if not unified:
                self._check_ctx_arena_fits(capacity, num_slots, L, nkv, hd, dtype, kv_factor)
            kv_shape = (num_slots, L, capacity, nkv, hd)
            self._ctx_k_buf = torch.zeros(kv_shape, dtype=dtype, device="cuda")
            # An MLA drafter stores one latent per token; leaving _ctx_v_buf as
            # None is what tells the write paths below there is no V half.
            self._ctx_v_buf = (
                torch.zeros(kv_shape, dtype=dtype, device="cuda") if kv_factor == 2 else None
            )
        self._ctx_buf_inited = True

        if not self._ctx_reuse_addressable and getattr(
            draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False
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

    def _ctx_paged_index_args(self):
        """(kv_indices, kv_indptr) for the append op, and what ``rows`` means.

        Bound to the manager the page table is per-request and refreshed every
        iteration, so rows are batch positions; on the private arena it is the
        static per-slot table and rows are slots. Both are dense and uniformly
        strided, so kv_indptr is the same arange either way -- only the width
        differs.
        """
        if self._ctx_block_tables is not None:
            table = self._ctx_block_tables
            indptr = self._ctx_block_indptr
        else:
            table = self._ctx_page_table
            indptr = self._ctx_kv_indptr
        return table.flatten().contiguous(), indptr

    def _assign_slot(self, req_id: int, reset: bool = False):
        """Get (or refresh) this request's context slot; None when none is free.

        ``reset`` recycles an existing slot, which is how a reused request id is
        told apart from a continuation: a fresh request starts at position 0.
        """
        if reset and req_id in self._req_to_slot:
            old_slot = self._req_to_slot.pop(req_id)
            self._ctx_len.narrow(0, old_slot, 1).fill_(0)
            self._ctx_len_host[old_slot] = 0
            self._free_slots.append(old_slot)
        if req_id not in self._req_to_slot:
            if not self._free_slots:
                if self._has_unified_draft_cache():
                    raise RuntimeError("Unified DSpark has no free request staging slot")
                return None
            slot = self._free_slots.popleft()
            self._req_to_slot[req_id] = slot
            if self._has_unified_draft_cache():
                self._managed_cache_bindings.pop(req_id, None)
                self._ctx_position_offset.narrow(0, slot, 1).fill_(0)
            self._ctx_len.narrow(0, slot, 1).fill_(0)
            self._ctx_len_host[slot] = 0
        return self._req_to_slot[req_id]

    def _store_context_kv_paged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        fp8_cache = self._ctx_kv_buf[0].dtype == torch.float8_e4m3fn
        if v is None or self._dflash_attention_backend == "VANILLA" or fp8_cache:
            # VANILLA, single-latent (MLA) and FP8 caches use direct page writes.
            table = (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            )
            page_size = self._ctx_page_size
            pages = table[rows.long(), positions.long() // page_size].long()
            offsets = positions.long() % page_size
            for layer_idx in range(k.size(1)):
                pool = self._ctx_kv_buf[layer_idx]
                if fp8_cache:
                    # Byte views: FP8 index_put support varies across builds.
                    pool_bytes = pool.view(torch.uint8)
                    if v is None:
                        # The MLA latent saturates (to_draft_fp8), as its block
                        # decode quantizes the query it is read with.
                        k_new = to_draft_fp8(k[:, layer_idx])
                    else:
                        k_new = k[:, layer_idx].to(pool.dtype)
                    pool_bytes[pages, 0, :, offsets] = k_new.view(torch.uint8)
                    if v is not None:
                        pool_bytes[pages, 1, :, offsets] = (
                            v[:, layer_idx].to(pool.dtype).view(torch.uint8)
                        )
                    continue
                pool[pages, 0, :, offsets] = k[:, layer_idx].to(pool.dtype)
                if v is not None:
                    pool[pages, 1, :, offsets] = v[:, layer_idx].to(pool.dtype)
            return
        trtllm_gen_ops = get_dflash_trtllm_gen_ops()

        # Convert at most once and reuse for every layer. Calling ``.to()`` in
        # the op call would allocate converted tensors once per layer when the
        # inputs are not already int32.
        rows_i32 = rows.to(torch.int32)
        positions_i32 = positions.to(torch.int32)
        kv_indices, kv_indptr = self._ctx_paged_index_args()
        for layer_idx in range(k.size(1)):
            pool = self._ctx_kv_buf[layer_idx]
            trtllm_gen_ops.append_paged_kv_cache(
                append_key=k[:, layer_idx].to(pool.dtype).contiguous(),
                append_value=v[:, layer_idx].to(pool.dtype).contiguous(),
                batch_indices=rows_i32,
                positions=positions_i32,
                paged_kv_cache=pool,
                kv_indices=kv_indices,
                kv_indptr=kv_indptr,
                kv_last_page_len=self._ctx_kv_last_page_len,
                kv_layout="HND",
            )

    def _prepare_attn_metadata_for_dflash(self, attn_metadata, spec_metadata):
        """Save attn_metadata fields that DFlash modifies during forward."""
        is_capturing = torch.cuda.is_current_stream_capturing()

        if spec_metadata.is_cuda_graph and not is_capturing:
            attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda", "kv_lens_cuda")
        else:
            attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda")

    def _prepare_kv_for_draft_forward(
        self,
        attn_metadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ):
        """Adjust kv_lens_cuda so the draft model sees correct RoPE positions."""
        if hasattr(attn_metadata, "kv_lens_cuda"):
            self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size

            if batch_size > num_contexts:
                attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True

            attn_metadata.update_for_spec_dec()

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        """Apply the deferred kv_lens rewind after the draft forward."""
        self._kv_rewind_pending = False
        is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        if is_warmup:
            # kv_lens_cuda was saved by prepare_for_spec_dec in this mode and
            # is restored wholesale, so no rewind is needed.
            return

        if self._kv_rewind_amount is not None and hasattr(attn_metadata, "kv_lens_cuda"):
            nc = self._kv_rewind_nc
            bs = self._kv_rewind_bs
            attn_metadata.kv_lens_cuda[nc:bs] -= self._kv_rewind_amount
            attn_metadata.kv_lens_cuda[nc:bs].clamp_(min=0)

    def _write_ctx_len(self, updates: dict[int, int]) -> None:
        """Apply a slot-to-length mapping to _ctx_len in one async scatter."""
        if not updates:
            return
        for slot, value in updates.items():  # Update host side mirror
            self._ctx_len_host[slot] = value

        slots, values = zip(*updates.items())
        pinned = prefer_pinned()
        slots_pinned = torch.tensor(slots, dtype=torch.long, pin_memory=pinned)
        vals_pinned = torch.tensor(values, dtype=torch.long, pin_memory=pinned)
        self._ctx_len.index_copy_(
            0,
            slots_pinned.to("cuda", non_blocking=True),
            vals_pinned.to("cuda", non_blocking=True),
        )

    def _restore_ctx_len_host(self) -> None:
        """Roll the host shadows back to their pre-forward snapshot."""
        if self._saved_ctx_len_host is not None:
            self._ctx_len_host = list(self._saved_ctx_len_host)
        if self._saved_req_ctx_pos is not None:
            self._req_ctx_pos = dict(self._saved_req_ctx_pos)
        if self._has_unified_draft_cache() and self._saved_ctx_position_offset is not None:
            self._ctx_position_offset.copy_(self._saved_ctx_position_offset)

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

        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        if captured_hs is None:
            return

        # Project context tokens through fc + hidden_norm
        ctx_hs = captured_hs[:num_ctx_tokens]
        ctx_proj = draft_model.project_target_hidden(ctx_hs)

        # Split by request and store/append accumulated context.
        # Context requests may arrive in chunks (chunked prefill), so we
        # must APPEND successive chunks for the same request rather than
        # overwriting.  If a previously-finished request id is reused for a
        # brand-new request, the new chunk's first position will be 0, which
        # signals a fresh start → replace instead of append.
        offset = 0
        num_contexts = attn_metadata.num_contexts
        # Host copies of each chunk's start avoid a device sync per request.
        cached_tokens = None
        kv_cache_params = getattr(attn_metadata, "kv_cache_params", None)
        if self._has_unified_draft_cache() and kv_cache_params is not None:
            cached_tokens = getattr(kv_cache_params, "num_cached_tokens_per_seq", None)
        for i in range(num_contexts):
            req_id = spec_metadata.request_ids[i]
            slen = int(attn_metadata._seq_lens[i])
            chunk_proj = ctx_proj[offset : offset + slen].detach()
            chunk_pos = position_ids[offset : offset + slen].long().detach()

            if cached_tokens is not None and i < len(cached_tokens):
                first_pos = int(cached_tokens[i])
            else:
                first_pos = chunk_pos[0].item() if slen > 0 else 0

            # Assign slots for new requests or reset reused IDs in private caches.
            # Managed preparation already binds fresh histories and records their
            # snapshot slots; keep those slots stable through the forward pass.
            reset_slot = first_pos == 0 and not self._has_unified_draft_cache()
            if self._assign_slot(req_id, reset=reset_slot) is None:
                logger.warning("DFlash: no free slots, skipping context store")
                offset += slen
                continue

            slot = self._req_to_slot[req_id]
            if self._has_unified_draft_cache():
                # Restore and prefill keep the host shadow current here.
                cur = self._ctx_len_host[slot]
            else:
                cur = int(self._ctx_len[slot].item())
            if cur == 0 and first_pos > 0 and self._ctx_reuse_addressable:
                # Block reuse let the target skip [0, first_pos), so only the
                # tail reaches the capture buffer. Those drafter K/V entries
                # are not lost: precompute_context_kv is a per-token function
                # of (projected target hidden at p, RoPE position p), so an
                # identical token prefix produced identical entries on the turn
                # that did compute it, and the paired draft pool matched the
                # very blocks holding them into this request's block table.
                # Index from the absolute position so the tail lands after them
                # instead of overwriting the prefix from 0.
                covered = int(self._ctx_block_counts[i].item()) * self._ctx_page_size
                if first_pos + slen > covered:
                    # Placeholder entries past a request's allocation decode to
                    # block 0, so an under-covering table writes into whatever
                    # request owns it. Refuse rather than corrupt a neighbour.
                    raise RuntimeError(
                        f"DFlash: request {req_id} reuses {first_pos} target prefix tokens "
                        f"but its draft block table covers only {covered}; the draft pool "
                        f"did not match the same prefix as the target."
                    )
                cur = first_pos
            # RoPE positions are absolute. A request of the managed cache whose
            # earlier chunk overflowed restarts at length 0 while its positions
            # keep counting, so the bound applies to the chunk's last position
            # as well as to the drafter's own length: a position past the
            # table's end is a device-side assertion, not an exception.
            chunk_end = (
                max(cur, first_pos) + slen if self._has_unified_draft_cache() else cur + slen
            )
            if chunk_end > self._max_ctx:
                if self._has_unified_draft_cache():
                    self._ctx_len.narrow(0, slot, 1).fill_(0)
                    self._ctx_len_host[slot] = 0
                    self._req_ctx_pos.pop(req_id, None)
                    self._ctx_position_offset.narrow(0, slot, 1).fill_(first_pos + slen)
                    self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
                    offset += slen
                    continue
                # Truncating here keeps the OLDEST tokens and drops the newest —
                # the arena is append-only, not a sliding window — so the drafter
                # would go on drafting from a stale prefix with no error and only
                # a quiet acceptance-rate loss to show for it. ctx_len tracks the
                # target sequence 1:1, so overflow means max_seq_len disagrees
                # with the workload, which is a configuration bug.
                raise RuntimeError(
                    f"DFlash drafter context overflow on slot {slot}: "
                    f"{cur} + {slen} > max_ctx {self._max_ctx}. The drafter "
                    f"context tracks the target sequence 1:1, so raise "
                    f"max_seq_len to cover the sequences being served."
                )
            end = cur + slen
            actual = end - cur
            if actual > 0:
                cache_dtype = (
                    self._ctx_kv_buf[0].dtype if self._ctx_paged else self._ctx_k_buf.dtype
                )
                if cache_dtype == torch.float8_e4m3fn:
                    # The K/V projection runs in the drafter's weight dtype;
                    # the store converts its outputs to the cache dtype.
                    cache_dtype = chunk_proj.dtype
                chunk_proj_cast = chunk_proj[:actual].to(cache_dtype)
                self._ctx_len.narrow(0, slot, 1).fill_(end)
                self._ctx_len_host[slot] = end
                # Precompute post-norm/post-RoPE K,V for this prefill chunk
                # so decode iters can read without re-projecting.
                chunk_k, chunk_v = draft_model.precompute_context_kv(
                    chunk_proj_cast, chunk_pos[:actual]
                )
                # chunk_k/v: [actual, L, nkv, hd] → [L, actual, nkv, hd]
                if self._ctx_paged:
                    # Manager block tables are keyed by batch position, the
                    # private arena's by slot. See _ctx_paged_index_args.
                    row = i if self._ctx_block_tables is not None else slot
                    self._store_context_kv_paged(
                        chunk_k,
                        chunk_v,
                        torch.full((actual,), row, dtype=torch.long, device="cuda"),
                        torch.arange(cur, end, dtype=torch.long, device="cuda"),
                    )
                if self._ctx_k_buf is not None:
                    self._ctx_k_buf[slot, :, cur:end] = chunk_k.permute(1, 0, 2, 3)
                    if chunk_v is not None:
                        self._ctx_v_buf[slot, :, cur:end] = chunk_v.permute(1, 0, 2, 3)
            self._req_ctx_pos[req_id] = first_pos + slen
            if self._has_unified_draft_cache():
                self._ctx_position_offset.narrow(0, slot, 1).fill_(self._req_ctx_pos[req_id] - end)
                self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
            offset += slen

    def _check_no_real_generation(self, spec_metadata, num_contexts: int, batch_size: int):
        """Reject a generation request on a context-KV-only drafter.

        Only dummies reach a context server's generation rows: warmup and
        attention-DP padding requests (tracked by the KV cache manager) and
        CUDA-graph padding. A real one means the server is not context-only.
        """
        dummy_ids = self._ctx_kv_manager._draft_dummy_request_ids
        real = [
            request_id
            for request_id in spec_metadata.request_ids[num_contexts:batch_size]
            if request_id != ATTENTION_DP_DUMMY_REQUEST_ID
            and request_id < self._graph_dummy_id_floor
            and request_id not in dummy_ids
        ]
        if real:
            raise RuntimeError(
                f"Generation requests {real[:4]} reached a DSpark drafter built with "
                "speculative_config.context_kv_only, which never drafts; set it only "
                "on disaggregated context servers."
            )

    def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
        # Restore first (in warmup mode kv_lens_cuda was saved and comes back
        # wholesale), then apply any pending rewind for the other modes so a
        # failed draft forward does not leave kv_lens_cuda incremented.
        super()._ensure_spec_dec_state_restored(attn_metadata, spec_metadata)
        if (
            getattr(self, "_kv_rewind_pending", False)
            and attn_metadata is not None
            and spec_metadata is not None
        ):
            self._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)
        if (
            getattr(self, "_ctx_len_restore_pending", False)
            and self._ctx_len is not None
            and self._saved_ctx_len is not None
        ):
            # A failed forward must not keep this iteration's in-place
            # _ctx_len updates: roll back to the pre-forward snapshot.
            self._ctx_len.copy_(self._saved_ctx_len)
            self._restore_ctx_len_host()
            self._ctx_len_restore_pending = False

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts

        raw_logits = logits
        if isinstance(logits, VocabShardedLogits):
            raw_logits = logits.local
            if not self._vocab_parallel_target_selection_applies(spec_metadata):
                logits = logits.gather()
        K = spec_metadata.runtime_draft_len

        if K == 0:
            if isinstance(logits, VocabShardedLogits):
                logits = logits.gather()
            return self.skip_drafting(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
            )

        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)
        if bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ())):
            if not self._ctx_buf_inited or self._ctx_kv_manager is not draft_kv_cache_manager:
                raise RuntimeError("Unified DSpark draft inputs must be prepared before forward")
        else:
            self._lazy_init_ctx_buffers(
                draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
            )
            spec_metadata._dflash_worker = self
            # Before any store: prefill and decode both address pages through it.
            refreshed = self._refresh_ctx_block_tables(
                attn_metadata, batch_size, spec_metadata.request_ids
            )
            if self._ctx_block_tables is not None and not refreshed:
                # False is normal only while no paged pool is bound (the private
                # arena addresses slots directly). Once one IS bound, the counts
                # drive the advertised context length, so a missed refresh leaves
                # them at zero and every drafter attends an empty context -- no
                # error, just acceptance quietly collapsing.
                raise RuntimeError(
                    "DFlash: draft block tables are bound to a paged pool but this "
                    "iteration's attn_metadata carried no draft_kv_cache_block_offsets."
                )

        # Save context lengths so both warmup and a failed forward can roll
        # back the in-place _ctx_len updates made during drafting.
        is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        if not torch.cuda.is_current_stream_capturing():
            # Never allocate the snapshot while capturing a CUDA graph: the
            # clone would live in the graph memory pool, and its replay-time
            # writes could alias blocks reused by later captures. Rollback is
            # only meaningful for eager/warmup forwards anyway; a failure
            # during capture aborts the graph itself, and captured ops do not
            # mutate _ctx_len until replay.
            self._saved_ctx_len = self._ctx_len.clone()
            if self._has_unified_draft_cache():
                self._saved_ctx_position_offset = self._ctx_position_offset.clone()
            self._saved_ctx_len_host = list(self._ctx_len_host)
            self._saved_req_ctx_pos = dict(self._req_ctx_pos)
            self._ctx_len_restore_pending = True

        self._execute_guided_decoder_if_present(logits)

        accepted_tokens, num_accepted_tokens = self.sample_and_accept_draft_tokens(
            logits, attn_metadata, spec_metadata
        )

        # Opt-in acceptance recording (env-gated; eager-mode measurement
        # runs only). Skipped for CUDA-graph batches (capture/replay/warmup
        # use synthetic requests and forbid the host sync).
        if (
            self._accept_stats is not None
            and num_gens > 0
            and not spec_metadata.is_cuda_graph
            and not torch.cuda.is_current_stream_capturing()
            and spec_metadata.request_ids is not None
        ):
            self._accept_stats.on_accept(
                spec_metadata.request_ids[num_contexts:batch_size],
                num_accepted_tokens[num_contexts:batch_size].tolist(),
            )

        # Update GDN/Mamba recurrent states to the accepted token's state.
        if num_gens > 0 and isinstance(attn_metadata.kv_cache_manager, MambaHybridCacheManager):
            attn_metadata.kv_cache_manager.update_mamba_states(
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                state_indices=attn_metadata.mamba_metadata.state_indices,
            )

        self._prepare_attn_metadata_for_dflash(attn_metadata, spec_metadata)
        self._prepare_kv_for_draft_forward(
            attn_metadata, num_accepted_tokens, num_contexts, batch_size
        )

        # Collapse mrope [3, 1, N] to 1D by taking the first (temporal) dimension.
        # The draft model uses standard 1D RoPE, so only scalar positions are needed.
        if position_ids.ndim == 3:
            position_ids = position_ids[0, 0]
        else:
            position_ids = position_ids.squeeze(0)

        # Get total tokens processed by target model (for hidden state extraction)
        total_target_tokens = input_ids.shape[0]

        # Capture prefill (context) hidden states for future gen steps.
        # This gives the draft model the full prompt context, not just gen tokens.
        if num_contexts > 0:
            self._store_prefill_context(
                draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
            )
            # Rebuild batch_to_slot after prefill assigns new slots
            if self._ctx_buf_inited and spec_metadata.request_ids:
                num_seqs = len(spec_metadata.request_ids)
                mapping = [
                    self._req_to_slot.get(rid, self._dummy_slot)
                    for rid in spec_metadata.request_ids
                ]
                self._batch_to_slot[:num_seqs].copy_(
                    async_tensor_h2d(mapping, torch.long, self._batch_to_slot.device)
                )

        # A context-KV-only drafter (disaggregated context server) stores the
        # prompt's drafter context above and never drafts.
        drafts = not getattr(draft_model, "context_kv_only", False)
        if not drafts and num_gens > 0:
            self._check_no_real_generation(spec_metadata, num_contexts, batch_size)
        inputs = (
            self.prepare_1st_drafter_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
                total_target_tokens=total_target_tokens,
            )
            if drafts
            else None
        )

        vocab_size = None
        if num_gens > 0 and drafts:
            with self.draft_kv_cache_context(
                attn_metadata, None if self._has_unified_draft_cache() else draft_kv_cache_manager
            ):
                fixup_kwargs = (
                    {"block_fixup": inputs["mla_block_fixup"]}
                    if "mla_block_fixup" in inputs
                    else {}
                )
                if "gqa_fixup" in inputs:
                    fixup_kwargs["gqa_fixup"] = inputs["gqa_fixup"]
                hidden_states_out = draft_model.dflash_forward(
                    noise_embedding=inputs["noise_embedding"],
                    query_positions=inputs["query_positions"],
                    num_ctx_per_req=inputs["num_ctx_per_req"],
                    ctx_k_cache=inputs["ctx_k_cache"],
                    ctx_v_cache=inputs["ctx_v_cache"],
                    ctx_cache_batch_idx=inputs["ctx_cache_batch_idx"],
                    ctx_kv_cache=inputs["ctx_kv_cache"],
                    ctx_page_table=inputs["ctx_page_table"],
                    **fixup_kwargs,
                )

                # Gather K logits per gen request from the block outputs.
                # hidden_states_out is flat: [num_gens * block_size, hidden_dim].
                # Which block slots carry them is a drafter-family convention,
                # resolved through _draft_slot_ids.
                block_size = self._resolved_block_size
                gen_gather_ids = self._block_gather_ids(
                    draft_model, num_gens, block_size, K, hidden_states_out.shape[0]
                )

                draft_head = self._draft_vocab_parallel_head(draft_model, spec_metadata)
                if draft_head is not None:
                    # Greedy draft tokens straight from this rank's vocab shard
                    # of the block logits, bit-identical to refining the
                    # gathered logits and taking the per-position argmax.
                    markov_w1, markov_w2 = self._vocab_parallel_markov_weights(draft_model)
                    local_block = draft_head.local_logits(hidden_states_out[gen_gather_ids])
                    gen_draft_tokens = draft_head.markov_tokens(
                        local_block.view(num_gens, K, -1),
                        inputs["first_prev_tokens"],
                        markov_w1,
                        markov_w2,
                    )
                    vocab_size = draft_head.vocab_size
                else:
                    gen_logits = draft_model.logits_processor(
                        hidden_states_out[gen_gather_ids], draft_model.lm_head, attn_metadata, True
                    )

                    vocab_size = gen_logits.shape[-1]
                    gen_logits = gen_logits.reshape(num_gens, K, vocab_size)

                    gen_draft_tokens = self._draft_tokens_from_block_logits(
                        draft_model, gen_logits, inputs, spec_metadata, batch_size, num_contexts
                    )

                # Opt-in confidence-calibration recording (env-gated). The
                # confidence values come from an optional provider on the
                # recorder (None here -> no calibration rows collected; the
                # DSpark confidence-scheduled verification MR supplies the
                # real provider, see accept_stats.py). Guarded off for
                # CUDA-graph batches and d2t vocab-mapped drafters.
                if (
                    self._accept_stats is not None
                    and self._accept_stats.confidence_provider is not None
                    and not spec_metadata.is_cuda_graph
                    and not torch.cuda.is_current_stream_capturing()
                    and spec_metadata.request_ids is not None
                    and self._d2t is None
                ):
                    self._accept_stats.record_draft_confidence(
                        spec_metadata.request_ids[num_contexts:batch_size],
                        draft_model,
                        hidden_states_out[gen_gather_ids].reshape(num_gens, K, -1),
                        inputs["first_prev_tokens"],
                        gen_draft_tokens,
                    )

        else:
            # Warmup and attention-DP padding rows of a context-KV-only drafter
            # get the same zero placeholder as context requests.
            gen_draft_tokens = torch.zeros((num_gens, K), dtype=torch.int32, device="cuda")

        # Context requests are not drafted by the block worker (zero placeholder
        # token); fill their draft-prob slot rows with a one-hot placeholder so
        # they are a legal distribution when they become gen requests next iter.
        self.write_context_onehot_draft_probs(spec_metadata, num_contexts, num_gens, K, vocab_size)

        if num_contexts > 0 and num_gens > 0:
            ctx_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
            next_draft_tokens = torch.cat([ctx_draft_tokens, gen_draft_tokens], dim=0)
        elif num_contexts > 0:
            next_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
        else:
            next_draft_tokens = gen_draft_tokens

        self._restore_attn_metadata_from_spec_dec(attn_metadata)
        self._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

        next_new_tokens = self._prepare_next_new_tokens(
            accepted_tokens,
            next_draft_tokens,
            spec_metadata.batch_indices_cuda,
            batch_size,
            num_accepted_tokens,
        )

        # Restore context lengths after warmup; real runs keep the updates.
        if is_warmup:
            self._ctx_len.copy_(self._saved_ctx_len)
            self._restore_ctx_len_host()
        self._ctx_len_restore_pending = False

        return {
            "logits": raw_logits,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }

    def _block_gather_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int, num_rows: int
    ) -> torch.Tensor:
        """The block-output rows gathered for the K draft logits per request.

        Shape-only, so with ``TLLM_SPEC_TAIL_FUSION=1`` it is built once per
        shape and reused instead of being recomputed every step.
        """
        key = (num_gens, block_size, num_draft_tokens, num_rows)
        if spec_tail_fusion_enabled():
            cache = self.__dict__.setdefault("_block_gather_id_cache", {})
            if key in cache:
                return cache[key]
        ids = self._draft_slot_ids(draft_model, num_gens, block_size, num_draft_tokens)
        # Shields only the last request: at block_size == K with shift_label
        # off, slots run 1..K, so every request reads the next one's slot 0
        # and the last overruns. Degrades, never raises.
        ids = ids.clamp(max=num_rows - 1)
        if spec_tail_fusion_enabled() and not torch.cuda.is_current_stream_capturing():
            self._block_gather_id_cache[key] = ids
        return ids

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        # batch_indices_cuda is the identity here (DFlashSpecMetadata.prepare).
        if (
            spec_tail_fusion_enabled()
            and next_draft_tokens.shape[0] == batch_size
            and next_draft_tokens.is_contiguous()
            and accepted_tokens.stride(-1) == 1
        ):
            return fused_next_new_tokens(
                accepted_tokens[:batch_size], next_draft_tokens, num_accepted_tokens[:batch_size]
            )
        return super()._prepare_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )

    def _draft_slot_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int
    ) -> torch.Tensor:
        """Block-output slots whose hidden states produce the K draft logits.

        Plain DFlash uses the K2.7 convention: mask slots 1..K. Drafter
        families with another convention override this — see
        :meth:`DSparkWorker._draft_slot_ids` for the shift_label
        variant, which reads slots 0..K-1 instead.
        """
        return dflash_draft_slot_ids(num_gens, block_size, num_draft_tokens, False, device="cuda")

    def _draft_tokens_from_block_logits(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        inputs: dict,
        spec_metadata,
        batch_size: int,
        num_contexts: int,
    ) -> torch.Tensor:
        """Draft tokens ``[num_gens, K]`` from the full-vocab block logits: refine them
        (:meth:`_refine_block_logits`), then sample (greedy or the rejection proposal).
        :class:`DSparkWorker` overrides this to chain its Markov head through the sampled
        tokens."""
        gen_logits = self._refine_block_logits(draft_model, gen_logits, inputs, spec_metadata)
        return self.sample_draft_tokens(
            gen_logits,
            spec_metadata,
            batch_size,
            num_contexts=num_contexts,
        )

    def _refine_block_logits(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        inputs: dict,
        spec_metadata,
    ) -> torch.Tensor:
        """Refine the block logits between the draft forward and sampling.

        Plain DFlash proposes the backbone's logits unchanged. Drafter
        families carrying extra heads override this — see
        :meth:`DSparkWorker._refine_block_logits` for the Markov
        intra-block bias.
        """
        return gen_logits

    def _ctx_latent_dtype(self, draft_model) -> torch.dtype:
        """Dtype the context latents are computed in: the pool's, or the
        drafter's weight dtype for an FP8 pool, whose stores quantize them."""
        dtype = self._ctx_kv_buf[0].dtype
        return draft_model.fc.weight.dtype if dtype == torch.float8_e4m3fn else dtype

    def _check_native_block_headroom(self, manager, unified: bool) -> None:
        """TLLM_DSPARK_NATIVE_BLOCK=1: the block writes ``_resolved_block_size`` latents past
        the advanced context, so the per-request draft reserve must cover it; otherwise the
        page-tail clamp silently shortens the drafter's context. Checked once, at init."""
        block = int(self._resolved_block_size)
        if unified:
            have = getattr(manager, "_standalone_draft_reserve", None)
            what = "unified draft-cache reserve"
        else:
            have = getattr(manager, "_generation_kv_capacity_headroom", None)
            what = "draft KV capacity headroom"
        if not getattr(self, "_native_headroom_logged", False):
            self._native_headroom_logged = True
            if have is None:
                logger.info(
                    f"TLLM_DSPARK_NATIVE_BLOCK=1: {what} check SKIPPED (manager "
                    f"{type(manager).__name__} does not expose it); block width {block}"
                )
            else:
                logger.info(
                    f"TLLM_DSPARK_NATIVE_BLOCK=1: {what} {int(have)} tokens/request vs block "
                    f"width {block} ({'ok' if int(have) >= block else 'TOO SMALL'})"
                )
        if have is not None and int(have) < block:
            raise ValueError(
                f"TLLM_DSPARK_NATIVE_BLOCK=1: the {what} is {int(have)} tokens per request, "
                f"less than the drafter block width {block}; the block would overrun the "
                "draft pages and shorten the drafter context. Use a larger max_draft_len "
                "or unset TLLM_DSPARK_NATIVE_BLOCK."
            )

    def _resolve_block_size(self, draft_model) -> int:
        """Slots of the drafter block: the checkpoint's ``block_size``, else K + 1
        (anchor slot + K mask slots). :class:`DSparkWorker` overrides this for the
        native-block gate."""
        return getattr(draft_model, "block_size", None) or (self.max_draft_len + 1)

    def _fused_gen_prepare_applies(self, draft_model, spec_metadata) -> bool:
        """Whether ``_prepare_gen_drafter_inputs_fused`` covers this step: a
        generation-only batch drafting from a single-latent (MLA) context that
        lives in the draft KV manager's paged pool."""
        return (
            spec_tail_fusion_enabled()
            and self._ctx_paged
            and self._ctx_block_tables is not None
            and (getattr(draft_model, "_kv_factor", 2) == 1 or self._gqa_fused_applies(draft_model))
            and hasattr(draft_model, "fc")
            and hasattr(draft_model, "hidden_norm")
            # The fused latent store writes in the projection's dtype or FP8.
            and self._ctx_kv_buf[0].dtype in (draft_model.fc.weight.dtype, torch.float8_e4m3fn)
            and spec_metadata.get_hidden_states(0) is not None
            and spec_metadata.runtime_draft_len + 1 == self._draft_tokens_per_req
            and self._resolved_block_size is not None
        )

    def _gqa_fused_applies(self, draft_model) -> bool:
        """``TLLM_DFLASH_GQA_FUSED=1`` on a GQA drafter whose context lives in an FP8 paged pool
        (separate draft cache) and whose K norm / RoPE the fused store reproduces."""
        return (
            gqa_fused_enabled()
            and getattr(draft_model, "_kv_factor", 2) == 2
            and self._ctx_kv_buf is not None
            and self._ctx_kv_buf[0].dtype == torch.float8_e4m3fn
            and hasattr(draft_model, "gqa_fused_context_supported")
            and draft_model.gqa_fused_context_supported()
        )

    def _ctx_kv_pool_ptrs(self) -> torch.Tensor:
        """Device array of the per-layer context-pool base addresses (cached)."""
        ptrs = tuple(buf.data_ptr() for buf in self._ctx_kv_buf)
        if getattr(self, "_ctx_kv_ptrs_key", None) != ptrs:
            self._ctx_kv_ptrs = torch.tensor(ptrs, dtype=torch.int64, device="cuda")
            self._ctx_kv_ptrs_key = ptrs
        return self._ctx_kv_ptrs

    def _block_decode_shape_operands(
        self, block_size: int, num_contexts: int, num_gens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(in-block causal mask, batch rows) of the block decode, cached per shape.

        Both depend on the shape alone and nothing writes them, so a captured
        graph may read the cached tensors. They are cached outside capture only:
        a tensor first made inside a capture is built by the graph instead.
        """
        cache = self.__dict__.setdefault("_block_decode_shape_cache", {})
        key = (block_size, num_contexts, num_gens)
        cached = cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(block_size, device="cuda")
        valid = (idx.view(1, block_size) > idx.view(block_size, 1)).view(
            1, block_size, 1, block_size
        )
        batch_rows = torch.arange(
            num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
        )
        if not torch.cuda.is_current_stream_capturing():
            cache[key] = (valid, batch_rows)
        return valid, batch_rows

    def _prepare_gen_drafter_inputs_fused(
        self,
        accepted_tokens,
        num_accepted_tokens,
        attn_metadata,
        spec_metadata,
        draft_model,
        embed_tokens,
        total_target_tokens: int,
        mask_token_id: int,
    ) -> dict:
        """``prepare_1st_drafter_inputs`` for the paged single-latent context.

        Produces the same drafter inputs and the same side effects (context
        latents stored, ``_ctx_len`` advanced, ``seq_lens`` set) with the
        per-request bookkeeping in one kernel, the noise embedding in one copy
        kernel and the latent store in one scatter kernel. Also returns the
        block-decode fixup operands, which ``dflash_forward`` would otherwise
        rebuild from a gathered copy of the block table.
        """
        from ..models.modeling_dspark import _MLABlockFixup

        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        width = self._draft_tokens_per_req
        block_size = self._resolved_block_size
        slots = self._batch_to_slot[num_contexts : num_contexts + num_gens]
        prep = dflash_gen_prepare(
            num_accepted_tokens,
            accepted_tokens,
            slots,
            self._ctx_len,
            self._ctx_block_counts,
            self._ctx_block_tables,
            attn_metadata._seq_lens_cuda,
            num_contexts,
            num_gens,
            self._dummy_slot,
            self._max_ctx,
            int(mask_token_id),
            self._ctx_page_size,
            block_size,
            width,
            pos_offset=self._ctx_position_offset if self._has_unified_draft_cache() else None,
        )
        attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = width

        # A TP-sharded vocab masks its rows and all-reduces (embed_tokens.forward
        # semantics; one lookup kernel when the embedding is vocab-sharded).
        combined_embed = vocab_shard_embedding(embed_tokens, prep["embed_ids"])
        if combined_embed is None:
            combined_embed = embed_tokens(prep["embed_ids"])
        noise_embedding = dflash_noise_embedding(combined_embed, block_size)

        gen_start = attn_metadata.num_ctx_tokens
        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        gen_hs = captured_hs[gen_start : gen_start + num_gens * width]
        projected = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
        projected = projected.to(self._ctx_latent_dtype(draft_model))
        if getattr(draft_model, "_kv_factor", 2) == 2:
            return self._finish_gen_prepare_gqa(
                draft_model, prep, projected, noise_embedding, num_contexts, num_gens, block_size
            )
        # Layer-major latents skip the per-layer staging copies when the
        # drafter offers them; the values are the same either way.
        layer_major = getattr(draft_model, "precompute_context_kv_layer_major", None)
        latent = None if layer_major is None else layer_major(projected, prep["ctx_positions"])
        if latent is not None:
            latent = latent.transpose(0, 1)
        else:
            latent = draft_model.precompute_context_kv(projected, prep["ctx_positions"])[0][:, :, 0]
        store_mla_context_latents(
            latent,
            self._ctx_kv_buf,
            self._ctx_kv_pool_ptrs(),
            prep["store_pages"],
            prep["store_offsets"],
            prep["store_mask"],
        )

        if _fused_prologue_on():
            valid, batch_rows = self._block_decode_shape_operands(
                block_size, num_contexts, num_gens
            )
        else:
            idx = torch.arange(block_size, device="cuda")
            valid = (idx.view(1, block_size) > idx.view(block_size, 1)).view(
                1, block_size, 1, block_size
            )
            batch_rows = torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
            )
        block_fixup = _MLABlockFixup(
            pages=prep["blk_pages"],
            offsets=prep["blk_offsets"],
            valid=valid,
            page_tables_i32=self._ctx_block_tables[num_contexts : num_contexts + num_gens],
            seq_lens_i32=prep["blk_seq_lens"],
            kv_bounds_i32=prep["blk_kv_bounds"],
        )
        return {
            "noise_embedding": noise_embedding,
            "query_positions": prep["query_positions"],
            "num_ctx_per_req": prep["num_ctx"],
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": batch_rows,
            "first_prev_tokens": prep["bonus"],
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_block_tables,
            "mla_block_fixup": block_fixup,
        }

    def _finish_gen_prepare_gqa(
        self, draft_model, prep, projected, noise_embedding, num_contexts, num_gens, block_size
    ) -> dict:
        """GQA tail of ``_prepare_gen_drafter_inputs_fused``: one K/V GEMM and one fused
        norm / RoPE / mask / FP8 / page-scatter kernel for every layer's context K/V."""
        kv_flat = draft_model.fused_context_kv_gemm(projected)
        dflash_gqa_ctx_kv_store(
            kv_flat,
            draft_model._k_norm_stacked,
            draft_model._k_norm_eps,
            draft_model._get_cos_sin_cache(),
            prep["ctx_positions"],
            prep["store_mask"],
            prep["store_pages"],
            prep["store_offsets"],
            self._ctx_kv_pool_ptrs(),
            self._ctx_kv_buf[0],
            draft_model._num_kv_heads,
            draft_model._head_dim,
        )
        rows = slice(num_contexts, num_contexts + num_gens)
        batch_rows = self._block_decode_shape_operands(block_size, num_contexts, num_gens)[1]
        return {
            "noise_embedding": noise_embedding,
            "query_positions": prep["query_positions"],
            "num_ctx_per_req": prep["num_ctx"],
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": batch_rows,
            "first_prev_tokens": prep["bonus"],
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_block_tables,
            "gqa_fixup": SimpleNamespace(
                pages=prep["blk_pages"].reshape(-1),
                offsets=prep["blk_offsets"].reshape(-1),
                seq_lens=prep["blk_seq_lens"],
                block_tables=self._ctx_block_tables[rows],
            ),
        }

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
        total_target_tokens: int = 0,
    ):
        """Prepare inputs for DFlash's draft forward.

        For gen requests, builds:
        - noise_embedding: token embeddings for [accepted + mask] tokens
        - query_positions: position IDs for the query tokens
        - num_ctx_per_req: per-request context length in the pool
        - ctx_k_cache / ctx_v_cache / ctx_cache_batch_idx: slot-indexed
          views of the persistent per-layer K/V pool.
        """
        num_contexts = attn_metadata.num_contexts
        batch_size = attn_metadata.num_seqs
        num_gens = batch_size - num_contexts

        # Resolve mask_token_id and block_size once, cache for subsequent calls
        if self._resolved_mask_token_id is None:
            if (
                hasattr(self.spec_config, "mask_token_id")
                and self.spec_config.mask_token_id is not None
            ):
                self._resolved_mask_token_id = self.spec_config.mask_token_id
            elif hasattr(draft_model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.mask_token_id
            elif hasattr(draft_model.model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.model.mask_token_id
            else:
                raise ValueError(
                    "DFlash requires mask_token_id to be set. Please set it in DFlashDecodingConfig "
                    "or ensure the draft model config has 'dflash_config.mask_token_id' or 'mask_token_id'."
                )
        mask_token_id = self._resolved_mask_token_id

        # Get the embed_tokens layer from the draft model
        embed_tokens = draft_model.draft_model_full.model.embed_tokens
        hidden_dim = (
            spec_metadata.hidden_size if spec_metadata.hidden_size > 0 else hidden_states.shape[-1]
        )

        if num_gens > 0 and self._fused_gen_prepare_applies(draft_model, spec_metadata):
            return self._prepare_gen_drafter_inputs_fused(
                accepted_tokens,
                num_accepted_tokens,
                attn_metadata,
                spec_metadata,
                draft_model,
                embed_tokens,
                total_target_tokens,
                mask_token_id,
            )

        if num_gens > 0:
            gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
            gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]

            total_tokens_per_req = self._draft_tokens_per_req  # K+1
            K = spec_metadata.runtime_draft_len

            # Get captured multi-layer hidden states from spec_metadata
            captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
            has_target_features = (
                captured_hs is not None
                and hasattr(draft_model, "fc")
                and hasattr(draft_model, "hidden_norm")
            )

            # Use cached block_size (resolved once on first call)
            block_size = self._resolved_block_size
            query_tokens_per_req = block_size

            # Get slots for gen requests from pre-computed mapping
            slots = self._batch_to_slot[num_contexts : num_contexts + num_gens]
            gen_rows_out = torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
            )

            K_plus_1 = K + 1

            bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
            bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()

            ctx_len_gen = self._ctx_len[slots]
            j_block = torch.arange(query_tokens_per_req, dtype=torch.long, device="cuda")
            offsets_kp1 = torch.arange(K_plus_1, dtype=torch.long, device="cuda")

            query_position = (ctx_len_gen + gen_num_accepted.long()).clamp(max=self._max_ctx)
            query_position_ids = query_position.unsqueeze(1) + j_block.unsqueeze(0)
            ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)

            # Go through embed_tokens.forward (NOT .weight[...]) so TP-sharded
            # vocabs mask out ranks that don't own the token id and all-reduce.
            mask_tok = torch.full((1,), int(mask_token_id), dtype=torch.long, device="cuda")
            combined_embed = embed_tokens(torch.cat([bonus, mask_tok], dim=0))
            embed_bonus = combined_embed[:num_gens]
            embed_mask = combined_embed[num_gens]
            noise_embed_2d = embed_mask.expand(num_gens, query_tokens_per_req, -1).clone()
            noise_embed_2d[:, 0, :] = embed_bonus

            # Accumulate new accepted features into context buffers
            if has_target_features:
                gen_start = attn_metadata.num_ctx_tokens
                # Target now processes exactly K+1 tokens per gen req, so the
                # captured slice is already the full set we need to project.
                gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
                gen_hs_to_project = gen_hs.reshape(-1, gen_hs.shape[-1])
                projected_to_store = draft_model.project_target_hidden(gen_hs_to_project)
                gen_num_accepted_long = gen_num_accepted.long()
                col_idx = self._ctx_len[slots].unsqueeze(1) + offsets_kp1.unsqueeze(0)
                write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
                if self._ctx_block_tables is not None:
                    # Bound by what the manager actually allocated for this
                    # request. The masked entries below are still written (as
                    # zeros, for a fixed-size graph-safe store), and on a shared
                    # pool an overshoot would land in another request's block.
                    gen_capacity = (
                        self._ctx_block_counts[num_contexts : num_contexts + num_gens]
                        * self._ctx_page_size
                    )
                    col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(min=0)
                if self._ctx_block_tables is None or self._ctx_k_buf is not None:
                    col_idx = col_idx.clamp(max=self._max_ctx - 1)

                # Fixed-size writes for CUDA graph compatibility:
                # Write ALL entries but zero out invalid ones. Invalid
                # writes land at clamped column indices beyond valid
                # _ctx_len range, so they're harmless.
                slot_flat = slots.unsqueeze(1).expand(-1, K + 1).reshape(-1)
                col_flat = col_idx.reshape(-1)
                proj_flat = projected_to_store  # already [num_gens*(K+1), proj_dim]
                pos_flat = ctx_position_ids.long().reshape(-1)
                mask_1d = write_mask.reshape(-1)

                # Fast path: store the pre-projected/pre-RoPE'd K/V.
                # dflash_forward reads these directly via cache_batch_idx.
                cache_dtype = (
                    self._ctx_kv_buf[0].dtype if self._ctx_paged else self._ctx_k_buf.dtype
                )
                if cache_dtype == torch.float8_e4m3fn:
                    # Project in the drafter's weight dtype; the store converts.
                    cache_dtype = proj_flat.dtype
                k_new, v_new = draft_model.precompute_context_kv(
                    proj_flat.to(cache_dtype), pos_flat
                )
                mask_bc = mask_1d.view(-1, 1, 1, 1).to(k_new.dtype)
                k_new.mul_(mask_bc)
                if v_new is not None:
                    v_new.mul_(mask_bc)
                slot_long = slot_flat.long()
                col_long = col_flat.long()
                if self._ctx_paged:
                    if self._ctx_block_tables is not None:
                        # Batch positions of the gen requests, matching the
                        # per-request block table's row order.
                        gen_rows = torch.arange(
                            num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
                        )
                        rows_long = gen_rows.unsqueeze(1).expand(-1, K + 1).reshape(-1)
                    else:
                        rows_long = slot_long
                    self._store_context_kv_paged(k_new, v_new, rows_long, col_long)
                if self._ctx_k_buf is not None:
                    self._ctx_k_buf[slot_long, :, col_long] = k_new
                    if v_new is not None:
                        self._ctx_v_buf[slot_long, :, col_long] = v_new

                self._ctx_len[slots] += gen_num_accepted_long
                if self._has_unified_draft_cache():
                    self._ctx_position_offset[slots] += (
                        self._ctx_len[slots] - self._max_ctx
                    ).clamp_min(0)
                self._ctx_len.clamp_(max=self._max_ctx)
                # Padding and ADP dummy rows share a slot that is never freed; keep its
                # context empty. zero_() is graph-capturable, a scalar store is not.
                self._ctx_len[self._dummy_slot].zero_()

            num_ctx_per_req_t = self._ctx_len[slots]
            if self._ctx_block_tables is not None:
                # ctx_len tracks the target sequence, but the write above clamps
                # columns to what the manager allocated for this request, so a
                # context that outruns its allocation has its tail written on
                # top of the last valid slot. Reading past the allocation would
                # then attend either that clobbered value or -- for pages the
                # block table left clamped to 0 -- another request's data.
                # Truncating the advertised length keeps the two consistent:
                # the drafter attends a short context instead of a wrong one.
                #
                # Leave the block room too. The MLA path writes its own latents
                # at ctx_len..ctx_len+block_size (_build_mla_block_fixup), so
                # stopping at `allocated` puts the first block position on the
                # first UNallocated page -- whose block-table entry _refresh
                # clamped from its negative placeholder to 0, i.e. another
                # request's block. That is a silent cross-request write, not an
                # out-of-range fault.
                allocated = (self._ctx_block_counts * self._ctx_page_size - block_size).clamp_(
                    min=0
                )
                num_ctx_per_req_t = torch.minimum(num_ctx_per_req_t, allocated[gen_rows_out])
            noise_embedding = noise_embed_2d
            query_positions = query_position_ids.long()

            # Update seq_lens for gen requests to K+1 (the number of tokens
            # the target forward actually processed).
            attn_metadata._seq_lens_cuda[num_contexts : num_contexts + num_gens] = (
                total_tokens_per_req
            )
            attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = total_tokens_per_req
        else:
            noise_embedding = hidden_states.new_empty(0, 0, hidden_dim)
            query_positions = torch.empty(0, 0, dtype=torch.long, device="cuda")
            num_ctx_per_req_t = torch.empty(0, dtype=torch.long, device="cuda")
            slots = torch.empty(0, dtype=torch.long, device="cuda")
            gen_rows_out = slots
            bonus = torch.empty(0, dtype=torch.long, device="cuda")

        return {
            "noise_embedding": noise_embedding,
            "query_positions": query_positions,
            "num_ctx_per_req": num_ctx_per_req_t,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            # Slots index the private arena; the manager's block table is keyed
            # by batch position, so the drafter reads its own rows there.
            "ctx_cache_batch_idx": (
                gen_rows_out
                if self._ctx_block_tables is not None and self._ctx_k_buf is None
                else slots
            ),
            # Anchor token per gen request (block slot 0): last accepted
            # token. The dspark Markov chain conditions its first step on it.
            "first_prev_tokens": bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            ),
        }
