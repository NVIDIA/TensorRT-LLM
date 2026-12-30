# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine step-loop hooks every DeepSeek-V4.1 target declares (``runtime_hooks``).

They are the built-in model's: ``DeepseekV4ForCausalLM.runtime_hooks`` (``_DEEPSEEK_V4_RUNTIME_HOOKS`` /
``_DEEPSEEK_V4_SPEC_RUNTIME_HOOKS`` in ``models/modeling_deepseekv4.py``), which ``DeepseekV41ForCausalLM``
inherits unchanged. Without them the engine runs its all-off default, so a target would pay the host and
launch work the built-in model skips:

* ``stage_decode_inputs``: a decode step's attention metadata goes up through a private copy stream, and a graph
  replay's ids, positions and speculative inputs in one launch each;
* ``prioritize_decode_graphs``: decode CUDA graphs (at most 256 tokens per step) are captured on a high-priority
  stream;
* ``disagg_gen_prefetch_requests``: GPU-only TEP8 generation workers with MoE EP2 and batch size four
  use four overlap slots for KV transfers by default.
* ``prompts_to_owners``: under multi-rank attention DP, rank 0 sends each admitted prompt only to its owner rank;

and with one-model speculative decoding (DSpark) also

* ``loop_on_execution_stream``: the overlap loop's own stream work and the forward are ordered on one stream;
* ``skip_adp_count_gather``: the attention-DP graph-shape exchange agrees on one captured generation-only graph,
  so the step skips the all-gather of the input counts;
* ``skip_verify_row_gather``: a generation-only step verifies its hidden states in place (every row, in order).
"""

from __future__ import annotations

import dataclasses
from typing import Any

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.executor_events import CPU_SET_SPLIT
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite
from tensorrt_llm._torch.pyexecutor.runtime_hooks import OverlapPrefetch, RuntimeHooks
from tensorrt_llm._utils import env_switch, get_sm_version, is_sm_100f
from tensorrt_llm.logger import logger

STEP_HOOKS = RuntimeHooks(
    stage_decode_inputs=True,
    prioritize_decode_graphs=True,
    disagg_gen_prefetch_requests=4,
    disagg_gen_overlap_prefetch=OverlapPrefetch(attention_tp=8, moe_ep=2, batch_size=4),
    prompts_to_owners=True,
)
SPEC_STEP_HOOKS = dataclasses.replace(
    STEP_HOOKS,
    loop_on_execution_stream=True,
    skip_adp_count_gather=True,
    skip_verify_row_gather=True,
)


def step_hooks(spec_config) -> RuntimeHooks:
    """The built-in model's hooks for a model whose speculative config is ``spec_config`` (None: no speculation)."""
    # Multi-step replay trades scheduling flexibility for fewer host launches.
    # Keep it off by default. Enable it for dedicated single-request decode.
    if (
        spec_config is not None
        and getattr(spec_config, "spec_dec_mode", None) is not None
        and spec_config.spec_dec_mode.is_dspark()
    ):
        requested = env_switch("TRTLLM_DSPARK_MULTISTEP_GRAPH") is True
        if requested and (not spec_config.draft_is_embedded_in_target or get_sm_version() != 103):
            logger.warning_once(
                "Multi-step decode requires embedded DSpark on SM103",
                key="multistep_embedded_sm103",
            )
            requested = False
        return dataclasses.replace(SPEC_STEP_HOOKS, multistep_decode_graph=requested)
    return SPEC_STEP_HOOKS if spec_config is not None else STEP_HOOKS


#: Scheduling passes between two failure agreements of a latency-bound decode loop (``decode_host_hooks``).
_FAILURE_VOTE_EVERY = 4096


def _spec_offsets_op():
    """The one-launch speculative step corrections (``ops/spec/spec_offsets``) on SM107 where the build carries the op,
    else None (the decoder runner's two ATen adds); decided when the hooks are built (load time)."""
    import torch

    if not torch.cuda.is_available() or get_sm_version() != 107:
        return None
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec.spec_offsets import (
        v41_spec_offsets,
    )

    return v41_spec_offsets if v41_spec_offsets.available() else None


# MV2-EXCEPTION(modelcore): the RuntimeHooks fields below are engine behaviour (decode input preparation and its
# host-to-device copies, the failure agreement, the executor loop's CPU placement) that a model can only declare; each
# field carries its reason at its definition in pyexecutor/runtime_hooks.py. Every step computes the same values.
def steady_decode_hooks(spec_config) -> dict[str, Any]:
    """The steady decode-step hooks of one-model speculative decoding (DSpark), fixed at load, none without it:
    ``steady_decode_prepare`` (SM100 family), ``steady_stage_rng`` and ``spec_offsets_op`` (SM107)."""
    if spec_config is None:
        return {}
    hooks = dict(steady_decode_prepare=is_sm_100f(), steady_stage_rng=True)
    op = _spec_offsets_op()
    if op is not None:
        hooks["spec_offsets_op"] = op
    return hooks


#: The latency-bound decode step's copy plan (its target's ``copy_plan``): the graph's static inputs, the positions,
#: the attention lengths and the sampler's Philox uploads land with one upload and one parallel scatter before the
#: replay; the uploads an eager launch reads before the replay stay plain copies.
DECODE_COPY_PLAN = CopyPlan(
    merge=frozenset(
        {
            CopySite.GRAPH_INPUT_IDS,
            CopySite.GRAPH_POSITION_IDS,
            CopySite.INPUT_POSITION_IDS,
            CopySite.ATTN_KV_LENS,
            CopySite.ATTN_PROMPT_LENS,
            CopySite.SPEC_RNG_REQUEST_SEEDS,
            CopySite.SPEC_RNG_REQUEST_OFFSETS,
            CopySite.SPEC_RNG_SEEDS,
            CopySite.SPEC_RNG_OFFSETS,
        }
    ),
    parallel_scatter=True,
)


def decode_host_hooks(spec_config) -> dict[str, Any]:
    """The decode-step host hooks a latency-bound target adds to ``step_hooks``, fixed at load (``RuntimeHooks``
    documents each field); with DSpark the ``steady_decode_hooks`` and the speculative fields join. Its per-step copies
    go through ``DECODE_COPY_PLAN``."""
    hooks: dict[str, Any] = dict(
        scheduler_failure_vote_every=_FAILURE_VOTE_EVERY,
        executor_events=CPU_SET_SPLIT,
        pipelined_request_probe=True,
        executor_thread_pin_cores=1,
        postproc_frozen_heap_gc=True,
    )
    hooks.update(steady_decode_hooks(spec_config))
    if spec_config is not None:
        hooks.update(skip_greedy_rng_upload=True, dspark_context_draft=True)
    return hooks
