# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's DSpark worker: the in-tree `DSparkWorker` whose sampled draft block is drawn vocab-parallel on
the drafter head's shards or reads the head position by position, and whose entry joins the deferred q of the
vocab-parallel block.

`DSparkWorker._try_fused_draft_head_and_refine` is the worker's hook for a model's own draft head. For a step whose
sampled draft is drawn ancestrally through the Markov head (`_samples_block_ancestrally`, with the ancestral block
override engaged), the head runs under `lmhead_tp.keep_shards(K)` when `markov_vp.ready` (inside a captured
decode graph the vocab-parallel head skips its pull and `markov.draw_block` draws the block on the group's staging
buffers), else under `lmhead_tp.pull_by_position(K)`: inside a captured decode graph the vocab-parallel head pulls
each block position's logits on a side stream, and the block sampler (`markov.draw_block`, the only reader of these
logits) waits for position k's pull before position k's draw. The logits are the processor's output, as the stock
lines compute them (the drafter declares no logit transform). Every other step returns None and the stock lines run.

`SpecWorkerBase._forward_impl` is the worker's step: here it first joins the deferred q the forward launched at its
start (`markov_vp.join_deferred_q`), before verification reads draft_probs and before the drafter head rewrites the
head staging the q reads.
"""

from __future__ import annotations

from tensorrt_llm._torch.speculative.dspark import DSparkWorker

from . import lmhead_tp, markov_vp


class DepDSparkWorker(DSparkWorker):
    """`DSparkWorker` with the vocab-parallel or position-by-position drafter head of the sampled block and the
    deferred q's join (module docstring)."""

    def _forward_impl(self, *args, **kwargs):
        markov_vp.join_deferred_q()
        try:
            return super()._forward_impl(*args, **kwargs)
        except BaseException:
            # A step that raised between the drafter head and its draw leaves the head's hand-off behind.
            lmhead_tp.discard_handoffs()
            raise

    def _try_fused_draft_head_and_refine(
        self, draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
    ):
        if not (
            self._ancestral_override_enabled
            and self._samples_block_ancestrally(draft_model, spec_metadata)
        ):
            return super()._try_fused_draft_head_and_refine(
                draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
            )
        arm = (
            lmhead_tp.keep_shards
            if markov_vp.ready(draft_model, inputs, spec_metadata, num_gens, k)
            else lmhead_tp.pull_by_position
        )
        with arm(k):
            logits = draft_model.logits_processor(hidden, draft_model.lm_head, attn_metadata, True)
        return logits.reshape(num_gens, k, -1)


def declines(worker, draft_model) -> str:
    """Why `worker` / `draft_model` do not take `DepDSparkWorker`, or ''. Decided at construction, from what the
    drafter declares: its Markov head's weights load later (`check_loaded`)."""
    if type(worker) is not DSparkWorker:
        return f"the spec worker is {type(worker).__name__}, not the in-tree DSparkWorker"
    if draft_model is None or not getattr(draft_model, "declares_markov_head", False):
        return "the drafter declares no Markov head"
    if getattr(draft_model, "logit_multiplier", 1.0) != 1.0 or (
        getattr(draft_model, "logit_softcap", None) is not None
    ):
        return "the drafter declares a logit transform"
    return ""


def install(model) -> bool:
    """Make the model's spec worker a `DepDSparkWorker`; returns whether it is one. Raises when the worker or the
    drafter is not the one this ModelCore is written for."""
    worker = getattr(model, "spec_worker", None)
    draft = getattr(model, "draft_model", None)
    why = declines(worker, draft)
    if why:
        raise RuntimeError(f"the MiniMax-M3.1 sm_103 DEP ModelCore needs its DSpark worker: {why}")
    # MV2-EXCEPTION(modelcore): the built-in model builds the worker, so the ModelCore swaps its class once, at load, to
    # override two documented hooks: DSparkWorker._try_fused_draft_head_and_refine (a model's own draft head) and
    # SpecWorkerBase._forward_impl (the step).
    worker.__class__ = DepDSparkWorker
    return True


def check_loaded(draft_model) -> bool:
    """Once the weights are real: True when the drafter loaded the Markov head it declared; raises otherwise."""
    if not getattr(draft_model, "has_markov_head", False):
        raise RuntimeError(
            "the MiniMax-M3.1 sm_103 DEP ModelCore's drafter declared a Markov head but loaded none"
        )
    return True
