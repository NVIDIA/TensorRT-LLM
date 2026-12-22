# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step-loop hooks of the MiniMax-M3.1-Flash sm_103 DEP ModelCore (`RuntimeHooks`).

* Tactic merge: every attention-DP rank tunes its GEMMs alone, and rank-local profiling noise otherwise leaves the
  ranks on different tactics for one shape; the slowest rank then sets every MoE collective. The merge keeps the
  fastest tuned tactic per shape on every rank.
* Step loop: the overlap loop runs on the execution stream, the sampler copies its store to the host on its D2H side
  stream, and the iteration log takes one timing event per boundary (stream and timing placement only).
* Step inputs: a decode step's small host-to-device copies go out as one pack, scattered in parallel inside the
  replayed decode graph from a window uploaded on a side stream while the previous graph runs; uploads the device
  already holds are skipped and a changed packed table stages only its changed span; the speculative sampler's
  Philox seeds and offsets and its small per-step uploads ride the pack; the MSA KV lengths are derived once per
  speculative step. The same values reach the device through fewer copies.
* Step fold (`spec.step_fold`): the sampler's slot stores and the engine's previous-batch input gathers between two
  decode-graph replays, one launch each; the standalone drafter's block-table copy is skipped when its rows are
  unchanged.
* MSA: the engine builds the step metadata and the KV cache with this ModelCore's MSA backend and KV cache manager
  classes and runs the family's MSA warmup steps (`attention.runtime_hooks_fields`); block-table copies with
  unchanged inputs are skipped, pool views built once, and the KV-length correction at the head of each speculative
  step runs in one launch (`attention.msa_kv_update`).
* Speculation: the DSpark worker draws its drafts through the ancestral block sampler `spec.markov` installs, and
  the context one-hot draft-probability rows are written without a host sync.
* Admission: under attention-DP KV-balanced admission (`attention_dp_config.enable_kv_balanced_admission`), each
  new request goes to the rank where it raises the lockstep step cost least (`admission.DepStepCostPlanner`).
* Sampler and drafter pool: the sampler tail skips its no-op bookkeeping launches; the standalone drafter pool is
  sized at its per-rank cost, resized history first, and keeps a reserve guard page.
* Request path: the next iteration's request fetch runs right after the forward launch; rank 0 sends each prompt only
  to the rank that owns it; admission checks a prompt's token range in one pass; the speculative metadata re-uploads
  its slot-id table only when the batch's slot ids change.
* Disaggregated generation: in-flight KV sends count as live work and are reaped before the transfer timeout check;
  each admitted request's completion headroom is reserved; a generation-only request's first response waits for
  stream_interval like the later ones.
"""

from __future__ import annotations

from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks

from . import attention as _attention
from . import spec as _spec
from .admission import DepStepCostPlanner


def dep_runtime_hooks() -> RuntimeHooks:
    """The ModelCore's `RuntimeHooks` (module docstring)."""
    return RuntimeHooks(
        merge_tuned_tactics_across_ranks=True,
        loop_on_execution_stream=True,
        iteration_timing_one_event=True,
        sampler_d2h_side_stream=True,
        # MV2-EXCEPTION(modelcore): the step-input pack is the legacy path that a CopyPlan (pyexecutor/device_copy.py)
        # replaces; this ModelCore stays on it until its step inputs are declared as a CopyPlan.
        pack_step_inputs=True,
        pack_parallel_scatter=True,
        pack_in_graph=True,
        pack_early_copy=True,
        skip_unchanged_h2d=True,
        h2d_changed_span=True,
        kv_lens_update_once=True,
        pack_spec_rng_uploads=True,
        spec_small_h2d=True,
        spec_step_fold=_spec.step_fold(),
        skip_unchanged_draft_block_offsets=True,
        msa=MsaRuntimePolicy(
            skip_unchanged_block_offsets=True,
            reuse_pool_views=True,
            kv_update=_attention.msa_kv_update,
        ),
        spec_tail_bookkeep=True,
        # MV2-EXCEPTION(modelcore): the engine turns the DSpark worker's ancestral block override on (the drafts are
        # drawn by `spec.markov`) and writes the context one-hot draft-probability rows without a host sync; both are
        # engine paths a model can only declare.
        dspark_ancestral_override=True,
        # The vocab-parallel Markov draws need every attention-DP rank to take the same greedy or sampled graph.
        adp_group_sampling_agreement=True,
        context_onehot_index_fill=True,
        draft_pool_fixes=True,
        draft_kv_reserve_guard=True,
        kv_balanced_admission_planner=DepStepCostPlanner(),
        adp_fetch_after_launch=True,
        prompts_to_owners=True,
        lean_request_admission=True,
        spec_slot_ids_changed_only=True,
        kv_send_reap=True,
        disagg_gen_completion_reservation=True,
        gen_first_emit_at_stream_interval=True,
        **_attention.runtime_hooks_fields(),
    )
