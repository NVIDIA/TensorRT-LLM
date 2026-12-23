# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LM heads and the speculative decoding of this ModelCore: the target and drafter heads (`logits`,
`lmhead_tp`, `fused_lmhead`), the DSpark worker and its ancestral block (`worker`, `markov`, vocab-parallel in
`markov_vp`), the step tail (`tail`) and block verification (`block_verify`), the drafter's step glue (`glue`)
with its windowed block decode and later-key merge (`decode_merge`, `later_key_merge`), MXFP8 projections
(`drafter_mxfp8`) and their producers' MXFP8 hand-offs (`drafter_fused_mxfp8`), the spec sampler's top-p renorm
and padding-row fills (`sampler`) and the speculative step fold (`step_fold`). The drafter's KV pool is FP8 E4M3
(`DFlashForCausalLM.draft_kv_dtype`), declared before the KV cache is created.

`prepare` (process-wide, before the base model builds its layers), `install` (after it) and `finalize` (once the
weights are loaded, before the executor sizes its KV pool) are called by the ModelCore; `step_fold` is its
`RuntimeHooks.spec_step_fold`. The ancestral block override takes effect only with
`RuntimeHooks.dspark_ancestral_override` set. `forward_start` runs at the top of the ModelCore's forward.
"""

from __future__ import annotations

from typing import Dict

import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import dspark as _spec_dspark
from tensorrt_llm._torch.speculative import interface as _spec_interface

from ... import m31_dspark_norms
from . import (
    block_verify,
    drafter_fused_mxfp8,
    drafter_mxfp8,
    glue,
    lmhead_tp,
    logits,
    markov,
    markov_vp,
    sampler,
    tail,
    worker,
)
from .step_fold import DepStepFold

__all__ = ["finalize", "forward_start", "install", "prepare", "process_state", "step_fold"]


def step_fold() -> DepStepFold:
    """The `RuntimeHooks.spec_step_fold` of this ModelCore."""
    return DepStepFold()


def prepare(plan) -> None:
    """The sampler's top-p renorm and padding-row fills, the ancestral block sampler and the LM head's group sizes for
    this process."""
    sampler.prepare()
    markov.prepare()
    lmhead_tp.configure(plan.world_size)
    _spec_dspark.set_ancestral_block_override(markov.draw_block)


def process_state():
    """The process-wide values `prepare` and `install` set: the sampler's, the ancestral block's and block
    verification's ops, the LM head's wide group, the vocab-parallel Markov block's position count, and the overrides
    `prepare` installs in the shared sampler, speculative interface and DSpark worker (the rest of `install` changes
    the model's own modules)."""
    return (
        *((sampler._State, name) for name in ("topp_op", "topp_ws_bytes", "softmax_op", "fill_op")),
        *((markov._Ops, name) for name in ("pick", "draw", "proposal")),
        *((block_verify._Ops, name) for name in ("residual", "emit", "assemble")),
        (lmhead_tp, "_WIDE"),
        (markov_vp, "_NUM_POS"),
        (_sampler_flashinfer, "_TOP_P_RENORM_OVERRIDE"),
        (_sampler_flashinfer, "_SOFTMAX_OVERRIDE"),
        (_sampler_flashinfer, "_COMPUTE_PROBS_OVERRIDE"),
        (_spec_interface, "_PADDING_FILL_OVERRIDE"),
        (_spec_interface, "_CHEAP_PADDING_ROWS"),
        (_spec_dspark, "_ANCESTRAL_BLOCK_OVERRIDE"),
    )


def install(model, plan) -> Dict[str, int]:
    """The target's and the drafter's logits processors, the DSpark worker with its step tail, block verification,
    batched slot writes and vocab-parallel Markov block, and the drafter's FP8 E4M3 KV pool and plain backbone norms
    (their weights folded at load, `ModelCore.load_draft_weights`)."""
    counts = {
        "logits processors": logits.install(model),
        "DSpark worker": int(worker.install(model)),
        "step tail": int(tail.install(model.spec_worker)),
        "block verification": int(block_verify.install(model.spec_worker)),
        "batched slot writes": int(model.spec_worker.enable_batch_slot_writes(True)),
        "vocab-parallel Markov block": markov_vp.install(model),
    }
    model.draft_model.draft_kv_dtype = torch.float8_e4m3fn
    counts["FP8 draft KV pool"] = 1
    counts["plain drafter backbone norms"] = m31_dspark_norms.build_backbone_norms_plain(
        model.draft_model
    )
    return counts


def forward_start(model, attn_metadata, spec_metadata) -> None:
    """At the top of the ModelCore's forward, before the target layers: the vocab-parallel Markov block's setup (first
    CUDA-graph warmup forward of a decode step) and its deferred q (`markov_vp.forward_start`)."""
    markov_vp.forward_start(model, attn_metadata, spec_metadata)


def finalize(model, plan) -> Dict[str, int]:
    """The check that the drafter loaded the Markov head the DSpark worker was installed for, the drafter's MXFP8
    projections with their producers' hand-offs and step glue, and the renorm workspace on the model's device. Once
    per model."""
    if getattr(model, "_dep_spec_finalized", None) is not None:
        return model._dep_spec_finalized
    draft = model.draft_model
    device = next(model.parameters()).device
    counts = {
        "drafter Markov head": int(worker.check_loaded(draft)),
        "drafter MXFP8 projections": drafter_mxfp8.install(draft),
        "drafter MXFP8 hand-offs": drafter_fused_mxfp8.install(model.spec_worker, draft),
        "drafter glue": sum(glue.install(model.spec_worker, draft, plan.world_size).values()),
        "sampler workspace bytes": sampler.reserve(device),
    }
    model._dep_spec_finalized = counts
    return counts
