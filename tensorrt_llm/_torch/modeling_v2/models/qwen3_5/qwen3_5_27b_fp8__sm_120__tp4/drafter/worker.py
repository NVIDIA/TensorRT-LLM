# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model DFlash worker of the Qwen3.6-27B-FP8 / sm_120 / tp4 target: the engine's ``DFlashWorker``, checked
against this drafter.

Nothing of the speculation is re-implemented: slot management, context storage, acceptance and the draft loop are the
engine's. The subclass refuses configurations the drafter cannot serve, at construction and when the drafter is
bound, instead of failing inside a step, and can draft greedily over a reduced vocabulary
(`install_reduced_draft_head`).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.logger import logger

from ..head.reduced_draft_head import ReducedVocabDraftHead
from .model import Qwen3DFlashDrafter

_BACKEND = "VANILLA"
#: The reduced draft head serves up to this many block rows per step (max_batch_size 8 x 7 drafts is 56).
_REDUCED_MAX_ROWS = 64


class Qwen3DFlashWorker(DFlashWorker):
    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        backend = getattr(spec_config, "attention_backend", _BACKEND)
        if backend != _BACKEND:
            raise ValueError(
                f"the Qwen3.6-27B DFlash drafter runs the contiguous-cache attention (VANILLA); "
                f"speculative_config.attention_backend={backend!r}"
            )
        super().__init__(spec_config, mapping, use_separate_draft_kv_cache)
        self._reduced_head: Optional[ReducedVocabDraftHead] = None
        self._reduced_max_rows = 0
        self._stock_draft_tokens = (
            None  # the base class's greedy vocabulary-parallel draft callback
        )

    def set_draft_model(self, draft_model) -> None:
        if not isinstance(draft_model, Qwen3DFlashDrafter):
            raise TypeError(
                f"{type(self).__name__} drafts with Qwen3DFlashDrafter, got {type(draft_model).__name__}"
            )
        if draft_model.dims.tp_size != self.mapping.tp_size:
            raise ValueError(
                f"the drafter is split for tp {draft_model.dims.tp_size}, the mapping is tp {self.mapping.tp_size}"
            )
        if self.max_draft_len + 1 > draft_model.block_size:
            raise ValueError(
                f"the checkpoint was trained with block_size={draft_model.block_size}: max_draft_len must be at "
                f"most {draft_model.block_size - 1}, got {self.max_draft_len}"
            )
        super().set_draft_model(draft_model)

    # -- reduced draft vocabulary ---------------------------------------------------------------------------------

    def install_reduced_draft_head(
        self, head: Optional[ReducedVocabDraftHead], max_rows: int = _REDUCED_MAX_ROWS
    ) -> None:
        """Draft greedy tokens over the reduced vocabulary (no-op when ``head`` is None).

        A draft token is only a proposal; the target verifies every token against its full vocabulary. The head
        replaces the block's LM-head projection when the step is greedy and has at most ``max_rows`` block rows.
        A greedy step with more rows keeps the stock vocabulary-parallel argmax (one shard projection and a pair
        exchange, no dense full-vocabulary logits); advanced draft sampling takes the stock path over the
        gathered logits.
        """
        if head is None:
            return
        self._reduced_head = head
        self._reduced_max_rows = max_rows
        if self._vocab_parallel is not None and self._vocab_parallel.draft_tokens is not None:
            self._stock_draft_tokens = self._vocab_parallel.draft_tokens
        if head.rank == 0:
            logger.info(
                f"reduced draft head installed on {type(self).__name__}: {head.m} ids on rank 0, "
                f"up to {max_rows} rows (greedy draft blocks)"
            )
        if self._vocab_parallel is not None:
            # The vocabulary-parallel draft path projects the whole shard first; the reduced head replaces it.
            self._vocab_parallel.draft_tokens = None

    def _vocab_parallel_draft_tokens(self, draft_model):
        """With the reduced head the stock callback is kept apart (`_stock_draft_tokens`) and the base class's
        greedy branch, which would project the whole shard for every step, stays off."""
        stock = super()._vocab_parallel_draft_tokens(draft_model)
        if self._reduced_head is None:
            return stock
        self._stock_draft_tokens = stock
        return None

    def _reduced_head_serves(self, rows: int, spec_metadata) -> bool:
        return (
            self._reduced_head is not None
            and 0 < rows <= self._reduced_max_rows
            and not spec_metadata.wants_advanced_draft_sampling
        )

    def _try_fused_draft_head_and_refine(
        self, draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
    ):
        """With the reduced head: a ``[num_gens, k, 0]`` placeholder instead of block logits, which
        `_sample_block_draft_tokens` recognizes and answers from ``hidden``: through the head within its row
        limit, through the stock vocabulary-parallel argmax above it."""
        if self._reduced_head_serves(hidden.shape[0], spec_metadata) or (
            self._reduced_head is not None
            and self._stock_draft_tokens is not None
            and not spec_metadata.wants_advanced_draft_sampling
        ):
            return hidden.new_empty(num_gens, k, 0)
        return super()._try_fused_draft_head_and_refine(
            draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
        )

    def _sample_block_draft_tokens(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        gen_hidden_states: torch.Tensor,
        inputs: dict,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        logits_refined: bool = False,
    ):
        if logits_refined and gen_logits.shape[-1] == 0:
            num_gens, k = gen_logits.shape[:2]
            hidden = gen_hidden_states.reshape(num_gens * k, -1)
            if 0 < hidden.shape[0] <= self._reduced_max_rows:
                tokens = self._reduced_head.tokens(hidden).view(num_gens, k)
                return tokens, draft_model.config.vocab_size
            head = self._vocab_parallel.head
            tokens = self._stock_draft_tokens(
                draft_model, head.local_logits(hidden).view(num_gens, k, -1), inputs
            )
            return tokens, head.vocab_size
        return super()._sample_block_draft_tokens(
            draft_model,
            gen_logits,
            gen_hidden_states,
            inputs,
            spec_metadata,
            num_contexts,
            batch_size,
            logits_refined=logits_refined,
        )
