# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine step-loop hooks every DeepSeek-V4.1 target declares (``runtime_hooks``).

They are the built-in model's: ``DeepseekV41ForCausalLM.runtime_hooks`` (``DeepseekV4ForCausalLM``'s hooks plus
``steady_decode_prepare`` on Blackwell datacenter GPUs and ``merge_tuned_tactics_across_ranks``). Without them the
engine runs its all-off default, so a target would pay the host and launch work the built-in model skips:

* ``stage_decode_inputs``: a decode step's attention metadata goes up through a private copy stream, and a graph
  replay's ids, positions and speculative inputs in one launch each;
* ``prioritize_decode_graphs``: decode CUDA graphs (at most 256 tokens per step) are captured on a high-priority
  stream;
* ``prompts_to_owners``: under multi-rank attention DP, rank 0 sends each admitted prompt only to its owner rank;
* ``merge_tuned_tactics_across_ranks``: after warmup autotuning, tensor-parallel ranks agree on one tactic per shape
  so every rank captures the same kernels;
* ``steady_decode_prepare`` (Blackwell datacenter GPUs): stages one-model speculative decode batches with padding,
  admissions and same-bucket request changes in one loads-first launch;

and with one-model speculative decoding (DSpark) also

* ``loop_on_execution_stream``: the overlap loop's own stream work and the forward are ordered on one stream;
* ``skip_adp_count_gather``: the attention-DP graph-shape exchange agrees on one captured generation-only graph,
  so the step skips the all-gather of the input counts;
* ``skip_verify_row_gather``: a generation-only step verifies its hidden states in place (every row, in order).
"""

from __future__ import annotations

import dataclasses

from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import env_switch, get_sm_version, is_blackwell_datacenter
from tensorrt_llm.logger import logger

STEP_HOOKS = RuntimeHooks(
    stage_decode_inputs=True,
    prioritize_decode_graphs=True,
    prompts_to_owners=True,
    merge_tuned_tactics_across_ranks=True,
)
SPEC_STEP_HOOKS = dataclasses.replace(
    STEP_HOOKS,
    loop_on_execution_stream=True,
    skip_adp_count_gather=True,
    skip_verify_row_gather=True,
)


def step_hooks(spec_config) -> RuntimeHooks:
    """The built-in model's hooks for a model whose speculative config is ``spec_config`` (None: no speculation)."""
    base = SPEC_STEP_HOOKS if spec_config is not None else STEP_HOOKS
    steady = is_blackwell_datacenter()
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
        return dataclasses.replace(
            base,
            steady_decode_prepare=steady,
            multistep_decode_graph=requested,
        )
    return dataclasses.replace(base, steady_decode_prepare=steady)
