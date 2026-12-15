---
name: trtllm-moe-develop
description: >-
  Design, refactor, implement, review or debug TensorRT-LLM PyTorch MoE.
  Use for tensorrt_llm/_torch/moe (fused_moe, core, kernels and communication),
  ConfigurableMoE, MoEImplBase, MoEScheduler, Modeling V2 MoE ops and ModelCores,
  MoE selection (moe_config.backend, moe_config.tactic, speculative_config.moe_tactic,
  MoESelection, can_implement), model code that builds MoE layers, MoE routing,
  quantization, EPLB, MoE tests or MOE_DEVELOPER_GUIDE.md.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# TensorRT-LLM MoE design checks

Read the target checkout's [MoE Developer Guide](../../../tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md)
for ownership and lifecycle. For Modeling V2 use its [README](../../../tensorrt_llm/_torch/modeling_v2/README.md)
and apply [CODE_RULES.md](../../../tensorrt_llm/_torch/modeling_v2/CODE_RULES.md) at
merge cleanup or review. Verify current behavior in callers, implementations
and tests. Flag material differences from the guide and distinguish existing
exceptions from the rules for new code.

## Show what decides the design

Start with what a real caller must observe, independent of the proposed
change. Trace one input through the actual branch. Which layer first has
enough information to decide? Which operation first depends on that decision?
Include side effects and other consumers, not just the return value.

Compare the proposal with the smallest correct alternative on the **same
input**. Explain the tradeoff and what change in requirements or inputs
would reverse the choice. If the current code already meets the need, say
so. A straightforward lookup needs no design comparison.

When an optimization fails in a new mode, explicitly consider declining it
at its source only in that mode. Can the owner decide before the first
dependent operation? Which other optimizations must agree? Preserve required
behavior, including performance guarantees. If no path can honor the request,
explain where to reject it.

Check the same case **without** the optimization. If it still fails, identify
the affected callers and who can guarantee correctness for all of them.
Do not move two decisions together just because one input exposed both.

## Check the proposed boundaries

- Who creates, updates, reuses and releases each piece of state, including
  on failure? Which other caller depends on the same guarantee?
- If you remove a proposed helper, parameter, cache or base class, what
  capability disappears? Is another layer already deciding the same thing?
  Where does the closest sibling differ? Do names divide siblings along one
  axis that still works for the next format or kernel?

## Follow only the paths the change affects

- **Selection:** Show one accepted and one rejected public configuration,
  including what happens when the default is supplied explicitly. Trace
  the choice through loading, draft overrides, layer eligibility and fallback.
- **Shared code:** For each backend, state what computation moves, who owns
  the state and whether the host or the kernel exchanges tokens. Decide
  separately whether to reuse, change or add a V2 `OpWrapper`. Name the op
  the model calls in forward, or explain why it needs none. A registered
  layout or custom op does not establish a forward caller.
- **Operands:** Where does the kernel consume each weight and scale? What
  would catch the right shape with the wrong bytes? For an imported kernel,
  compare a real upstream invocation, not just the names of its arguments.
- **Loading and EPLB:** What changes after partial refit, read-only mapping
  or a placement change? Can references go stale? Distinguish expert IDs,
  load order, replica slots and the live tensors a launch actually reads.
- **Scheduling and communication:** What changes after dispatch, uneven
  splits or an empty rank? Who knows the row range? Can the next launch
  reuse storage before the last reader finishes? Check collective order,
  graph capture and checkpoint/resume where applicable.

## Show what would distinguish the designs

Name the smallest wrong implementation a test would catch and a neighboring
case that must still work. Check that the intended path runs and that the
reference cannot repeat the same mistake.

When reducing tests, compare the production entry point with the proposed
substitute. What mistake could pass one but fail the other? Look for a
non-default branch or extra tensor only the caller handles. Identify the
retained test that catches each distinct failure, or explain why the tests
are equivalent.

For edits, follow the guide's [extension and test rules](../../../tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md#extension--testing)
for generated artifacts and CI registration. Use the applicable GPU allocation
and test-runner workflows for execution.

Return the decision, decisive `file:line` evidence and remaining uncertainty,
not this checklist. Missing evidence calls for a discriminating check; it
does not by itself establish a bug. Distinguish proposed from executed tests.
