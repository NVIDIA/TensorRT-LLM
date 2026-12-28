# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark head policies of a Kimi K3.1 worker, ahead of the target's DFlash worker in a DSpark worker's MRO.

A standalone DSpark drafter drafts as a DFlash drafter does: a paged context of the captured target features, the
mask-token block forward, the target's LM head. A target's DFlash worker therefore serves it unchanged (its context
ring, the draft pages, the unified draft cache, the Helix sharding), and :class:`K31DSparkWorkerMixin` overrides only
what the drafter's heads decide:

* the block's slot convention (``shift_label``: slots ``0 .. K - 1`` give the ``K`` draft tokens, so the block is
  ``K`` wide);
* the vanilla Markov head's intra-block bias on the block logits, chained through the greedy token of each
  position: greedy drafts take it from this rank's vocab shard, sampled drafts from the full-vocabulary logits
  before the block sampler draws every position.

The engine's ``DSparkWorker`` applies the same policies to the engine ``DFlashWorker``; the confidence head and its
verification scheduling are not part of this worker (the K3.1 targets verify a fixed block on every step).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.speculative.dflash import VocabParallelDraftTokens, dflash_draft_slot_ids
from tensorrt_llm._torch.speculative.vocab_parallel import tp_pair_exchange
from tensorrt_llm.functional import AllReduceStrategy


class K31DSparkWorkerMixin:
    """The DSpark head policies over a K3.1 DFlash worker (see the module docstring)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The TP group's pair exchange of a Markov chain over vocab-sharded draft logits, built by
        # bind_draft_lm_head where the drafter's head yields them.
        self._markov_tp_exchange = None

    def set_draft_model(self, draft_model) -> None:
        """The DFlash worker's binding; the Markov head indexes its table by the drafter's token ids, so it needs
        the target's vocabulary."""
        super().set_draft_model(draft_model)
        if self._d2t is not None and getattr(draft_model, "_markov_rank", 0) > 0:
            raise NotImplementedError(
                "The DSpark Markov head requires a shared draft/target vocab (d2t vocab mapping is not supported)."
            )

    def bind_draft_lm_head(self, draft_model) -> None:
        """Also build the Markov chain's TP exchange where the drafter's LM head is column-parallel without a
        gather: its chain then takes each step's argmax over the TP group."""
        super().bind_draft_lm_head(draft_model)
        head = draft_model.lm_head
        mapping = self.mapping
        if (
            self._markov_tp_exchange is None
            and getattr(draft_model, "has_markov_head", False)
            and getattr(getattr(head, "tp_mode", None), "name", None) == "COLUMN"
            and not getattr(head, "gather_output", True)
            and mapping is not None
            and mapping.tp_size > 1
            and not mapping.enable_attention_dp
        ):
            self._markov_tp_exchange = tp_pair_exchange(mapping, AllReduceStrategy.NCCL)

    @staticmethod
    def block_width_for(spec_config, *, shift_label: bool = True) -> int:
        """Block slots the worker computes: ``shift_label`` reads slots ``0 .. K - 1``; without it slots
        ``1 .. K``, one more."""
        return spec_config.max_draft_len + (0 if shift_label else 1)

    def _draft_block_width(self, draft_model) -> int:
        return self.block_width_for(self.spec_config, shift_label=draft_model.shift_label)

    def _draft_slot_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int
    ) -> torch.Tensor:
        """Block-output slots of the ``K`` draft logits under the drafter's ``shift_label`` convention."""
        return dflash_draft_slot_ids(
            num_gens, block_size, num_draft_tokens, draft_model.shift_label, device="cuda"
        )

    def _vocab_parallel_draft_tokens(self, draft_model) -> Optional[VocabParallelDraftTokens]:
        """A drafter with a Markov head chains the greedy block through it."""
        draft_tokens = super()._vocab_parallel_draft_tokens(draft_model)
        if draft_tokens is None or not getattr(draft_model, "has_markov_head", False):
            return draft_tokens
        return self._markov_block_tokens

    def _markov_block_tokens(
        self, draft_model, local_block: torch.Tensor, inputs: dict
    ) -> torch.Tensor:
        return self._vocab_parallel.head.markov_tokens(
            local_block, inputs["first_prev_tokens"], draft_model.markov_w1, draft_model.markov_w2
        )

    def _refine_block_logits(
        self, draft_model, gen_logits: torch.Tensor, inputs: dict, spec_metadata
    ) -> torch.Tensor:
        """The block logits with the greedy-chained Markov bias; unchanged for a drafter without the head.

        ``gen_logits`` is ``[num_gens, K, vocab]``, or this rank's plain TP column shard of it, in which case each
        step of the chain takes its argmax over the TP group.
        """
        del spec_metadata
        if not getattr(draft_model, "has_markov_head", False):
            return gen_logits
        if gen_logits.dtype != torch.float32:
            gen_logits = gen_logits.float()
        first_prev_tokens = inputs["first_prev_tokens"]
        full_vocab = draft_model.markov_w2.shape[0]
        shard = gen_logits.shape[-1]
        if shard == full_vocab:
            return draft_model.apply_markov_chain_logits(gen_logits, first_prev_tokens)
        exchange = self._markov_tp_exchange
        if exchange is None or shard * exchange.tp_size != full_vocab:
            raise NotImplementedError(
                f"DSpark Markov head: draft logits of width {shard} are neither the drafter's vocab "
                f"({full_vocab}) nor a plain TP column shard of it."
            )
        return draft_model.apply_markov_chain_logits(
            gen_logits, first_prev_tokens, tp_exchange=exchange
        )


__all__ = ["K31DSparkWorkerMixin"]
