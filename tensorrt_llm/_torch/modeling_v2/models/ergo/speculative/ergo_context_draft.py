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
"""Propose the first Ergo block from the final prompt state and the sampled anchor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.speculative.dflash import (
    dflash_allocated_ctx_limit,
    dflash_rebased_ctx_view,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata

    from .worker import ErgoDSparkWorker

_BLOCK = 8


def _has_block_space(worker: ErgoDSparkWorker, request_id: int) -> bool:
    """Check the prompt and scratch block against the manager's host allocation."""
    slot = worker._req_to_slot.get(request_id)
    if slot is None or slot == worker._dummy_slot:
        return False
    length = worker._ctx_len_host[slot]
    manager = worker._ctx_kv_manager
    if length <= 0 or length > worker._max_ctx or manager is None:
        return False
    if worker._ctx_unified_cache:
        # The shared manager reserves this width beyond every context chunk.
        return manager._shared_draft_block_width >= _BLOCK

    # A separate V2 manager can reserve one token less. Only use slack in the
    # last guaranteed page, independent of extra pages held by individual ranks.
    caches = getattr(manager, "kv_cache_map", None)
    reserve = getattr(manager, "_kv_alloc_extra_tokens", None)
    if caches is None or reserve is None:
        return False
    cache = caches.get(request_id)
    guaranteed = length + reserve
    if cache is None or cache.capacity < guaranteed:
        return False
    page = worker._ctx_page_size
    return (length + _BLOCK - 1) // page <= (guaranteed - 1) // page


def draft_first_block(
    worker: ErgoDSparkWorker,
    draft_model: torch.nn.Module,
    attn_metadata: AttentionMetadata | None,
    spec_metadata: DFlashSpecMetadata | None,
    accepted_tokens: torch.Tensor,
) -> torch.Tensor | None:
    """Return int32 [1, 8] drafts, or None to keep placeholders.

    The caller has stored the last prompt chunk. The first column of int32
    accepted_tokens [1, K+1] contains the sampled token at the prompt boundary.
    """
    if (
        spec_metadata is None
        or attn_metadata is None
        or attn_metadata.num_contexts != 1
        or attn_metadata.num_seqs != 1
        or not attn_metadata.num_ctx_tokens
        or spec_metadata.is_cuda_graph
        or spec_metadata.is_ragged_verify
        or torch.cuda.is_current_stream_capturing()
        or not worker.supports_context_draft
        or worker.guided_decoder is not None
        or not worker._ctx_buf_inited
        or not worker._ctx_paged
        or worker._ctx_block_tables is None
        or worker._batch_to_slot_buffer is None
        or worker._resolved_mask_token_id is None
        or worker._d2t is not None
        or not callable(getattr(draft_model, "project_target_hidden", None))
        or not spec_metadata.use_rejection_sampling
        or spec_metadata.runtime_draft_len != _BLOCK
        or worker._compute_block_size != _BLOCK
        or not worker._draft_slots_are_identity(draft_model, _BLOCK, _BLOCK)
        or accepted_tokens.ndim != 2
        or accepted_tokens.shape[0] != 1
        or not accepted_tokens.shape[1]
        or accepted_tokens.dtype != torch.int32
    ):
        return None

    pending = spec_metadata.context_draft
    probs = spec_metadata.draft_probs
    ids = spec_metadata.batch_slot_ids
    device = accepted_tokens.device
    if (
        pending is None
        or not pending.stored
        or spec_metadata.request_ids != [pending.request_id]
        or probs is None
        or probs.ndim != 3
        or probs.shape[1:] != (_BLOCK, spec_metadata.vocab_size)
        or probs.dtype != torch.float32
        or probs.device != device
        or not 0 <= pending.slot < spec_metadata.dummy_slot_row < probs.shape[0]
        or ids is None
        or ids.ndim != 1
        or ids.numel() == 0
        or ids.dtype != torch.int64
        or ids.device != device
        or not _has_block_space(worker, pending.request_id)
    ):
        return None
    if spec_metadata.wants_advanced_draft_sampling and any(
        value is None or not value.numel() or value.device != device
        for value in (
            spec_metadata.request_seeds,
            spec_metadata.request_offsets,
            spec_metadata.request_temperatures,
            spec_metadata.request_top_ks,
            spec_metadata.request_top_ps,
            spec_metadata.request_min_ps,
        )
    ):
        return None

    # The block table uses the batch row. The context length and base use the worker slot.
    slots = worker._batch_to_slot_buffer.tensor[:1]
    length = worker._ctx_len[slots]
    page = worker._ctx_page_size
    limit = dflash_allocated_ctx_limit(worker._ctx_block_counts[:1], page, _BLOCK)
    worker._check_block_within_allocation(length, limit, _BLOCK)
    table, read_length = dflash_rebased_ctx_view(
        worker._ctx_block_tables[:1], worker._ctx_base_pages[slots], length, page
    )
    worker._ctx_block_tables_read[:1].copy_(table)
    positions = length[:, None] + torch.arange(_BLOCK, device=device)
    anchor = accepted_tokens[:, 0].long()
    mask = worker._resolved_mask_token_id
    trained = (
        getattr(draft_model, "mask_token_embedding", None)
        if mask == draft_model.mask_token_id
        else None
    )
    noise = worker._draft_block_embedding(draft_model, anchor, mask, _BLOCK, trained)
    hidden = worker._draft_block_forward(
        draft_model,
        attn_metadata,
        noise_embedding=noise,
        query_positions=positions,
        num_ctx_per_req=read_length,
        ctx_k_cache=worker._ctx_k_buf,
        ctx_v_cache=worker._ctx_v_buf,
        ctx_cache_batch_idx=torch.zeros(1, device=device, dtype=torch.long),
        ctx_kv_cache=worker._ctx_kv_buf,
        ctx_page_table=worker._ctx_block_tables_read,
        block_placement=None,
    )

    if hidden.ndim != 2 or hidden.shape[0] != _BLOCK:
        return None

    # Shifted labels consume all eight hidden rows in order. Sample request row
    # zero so the sampler uses that request's draft RNG window and proposal slot.
    inputs = {"first_prev_tokens": anchor, "lilicorr_anchor": None}
    parallel = worker._vocab_parallel
    if (
        parallel is not None
        and parallel.draft_tokens is not None
        and not spec_metadata.wants_advanced_draft_sampling
    ):
        local = parallel.head.local_logits(hidden)
        tokens = parallel.draft_tokens(draft_model, local.view(1, _BLOCK, -1), inputs)
    else:
        head = getattr(draft_model, "draft_lm_head", draft_model.lm_head)
        logits = draft_model.logits_processor(hidden, head, attn_metadata, True)
        logits = draft_model.apply_draft_logit_transform(logits)
        tokens, vocab = worker._sample_block_draft_tokens(
            draft_model, logits.reshape(1, _BLOCK, -1), hidden, inputs, spec_metadata, 0, 1
        )
        if spec_metadata.wants_advanced_draft_sampling and vocab != probs.shape[-1]:
            return None
    if tokens.shape != (1, _BLOCK):
        return None
    # This worker serves one request at a time. Only sampled blocks need stored probabilities.
    return tokens.to(torch.int32)


def draft_context_blocks(
    worker: ErgoDSparkWorker,
    draft_model: torch.nn.Module,
    attn_metadata: AttentionMetadata,
    spec_metadata: DFlashSpecMetadata,
    accepted_tokens: torch.Tensor,
) -> torch.Tensor | None:
    """Return int32 [contexts, 8] first blocks of a context-only step, or None for placeholders.

    A context-only request whose chunk ends its prompt gets the block a generation step would
    draft next: the sampled token, then mask tokens, greedily through the Markov chain. Other
    rows keep zero placeholders. The attention-DP drafter runs no collective.
    """
    handoff = spec_metadata.context_only_last_chunk_ids
    ids = spec_metadata.request_ids
    mask = worker._resolved_mask_token_id
    if (
        not handoff
        or ids is None
        or mask is None
        or spec_metadata.runtime_draft_len != _BLOCK
        or worker.guided_decoder is not None
        or worker._vocab_parallel is not None
        or worker._d2t is not None
        or not worker._ctx_paged
        or worker._ctx_block_tables is None
        or worker._ctx_block_counts is None
        or worker._batch_to_slot_buffer is None
        or worker._compute_block_size != _BLOCK
        or not worker._draft_slots_are_identity(draft_model, _BLOCK, _BLOCK)
    ):
        return None
    contexts = attn_metadata.num_contexts
    rows = [i for i in range(contexts) if ids[i] in handoff and _has_block_space(worker, ids[i])]
    if not rows:
        return None

    device = accepted_tokens.device
    index = torch.tensor(rows, dtype=torch.long, pin_memory=prefer_pinned()).to(
        device, non_blocking=True
    )
    # The block table uses the batch row. The context length and base use the worker slot.
    slots = worker._batch_to_slot_buffer.tensor[index].long()
    length = worker._ctx_len[slots]
    page = worker._ctx_page_size
    limit = dflash_allocated_ctx_limit(worker._ctx_block_counts[index], page, _BLOCK)
    worker._check_block_within_allocation(length, limit, _BLOCK)
    table, read_length = dflash_rebased_ctx_view(
        worker._ctx_block_tables[index], worker._ctx_base_pages[slots], length, page
    )
    worker._ctx_block_tables_read[index] = table
    anchor = accepted_tokens[index, 0].long()
    trained = worker._trained_mask_embedding(draft_model, mask)
    noise = worker._draft_block_embedding(draft_model, anchor, mask, _BLOCK, trained)
    hidden = worker._draft_block_forward(
        draft_model,
        attn_metadata,
        noise_embedding=noise,
        query_positions=length[:, None] + torch.arange(_BLOCK, device=device),
        num_ctx_per_req=read_length,
        ctx_k_cache=worker._ctx_k_buf,
        ctx_v_cache=worker._ctx_v_buf,
        ctx_cache_batch_idx=index,
        ctx_kv_cache=worker._ctx_kv_buf,
        ctx_page_table=worker._ctx_block_tables_read,
        block_placement=None,
    )
    logits = draft_model.logits_processor(hidden, draft_model.draft_lm_head, attn_metadata, True)
    logits = draft_model.apply_draft_logit_transform(logits)
    # The Markov chain conditions each position on the argmax of the position before it.
    logits = worker._refine_block_logits(
        draft_model,
        logits.reshape(len(rows), _BLOCK, -1),
        {"first_prev_tokens": anchor},
        spec_metadata,
    )
    blocks = torch.zeros((contexts, _BLOCK), dtype=torch.int32, device=device)
    blocks.index_copy_(0, index, logits.argmax(dim=-1).to(torch.int32))
    logger.info_once(
        "Ergo context worker: drafting the first block of context-only requests",
        key="ergo_context_blocks",
    )
    return blocks
