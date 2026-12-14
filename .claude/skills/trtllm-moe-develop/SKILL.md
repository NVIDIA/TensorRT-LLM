---
name: trtllm-moe-develop
description: >-
  Checklist for designing, implementing, reviewing, or debugging TensorRT-LLM
  PyTorch MoE code. Use for any change, review, or design plan that touches
  tensorrt_llm/_torch/moe/fused_moe (ConfigurableMoE, MoEScheduler, MoEImplBase
  leaves and families, can_implement and moe_resolution, quantization methods,
  EPLB, communication), tensorrt_llm/_torch/modeling_v2 MoE ops or ModelCore
  MoE paths, MoE selection (moe_config.backend, moe_config.tactic,
  speculative_config.moe_tactic, MoESelection), model code that builds MoE
  layers, MOE_DEVELOPER_GUIDE.md, or MoE tests.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

# TensorRT-LLM MoE Checklist

`tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` and the code hold the
answers; this skill holds only the questions, because reading the guide does
not by itself bring all of them up. Read the guide first (and
`tensorrt_llm/_torch/modeling_v2/CODE_RULES.md` when touching `modeling_v2`).
For a design or a review, answer each question that applies with `file:line`
evidence from the code; a question the code cannot answer is a finding. Where
the guide and the code disagree on facts, the code wins: fix the guide in the
same change or report it. Weigh owner boundaries and testability above local
style.

## Layering: Modeling V1 vs Modeling V2

1. Does `moe/fused_moe/` never reverse-import `modeling_v2.*`, and does new
   Modeling V2 code avoid importing `moe.fused_moe.*` (`ConfigurableMoE`,
   `create_moe`, `MoEScheduler`, `MoEImplBase` subclasses, or private
   `quantization.py` helpers), calling stateless `OpWrapper`s on every forward
   step instead? (`CODE_RULES.md`, Modeling V1 vs Modeling V2 Execution
   Boundaries)
2. Does a Modeling V2 MoE `OpWrapper` keep per-step granularity (one kernel, or
   one fixed routed-experts sequence whose intermediates nothing outside reads;
   routing/`moe_sort`, shared input quantization, and post-FC2 reductions kept
   outside), validate silent-wrong physical operand layouts and contiguity in
   `is_valid` (e.g. `2 * gemm1_weights.shape[-1] % 256 == 0` for
   `fp4_block_scale_moe_runner`), and implement `reference()` with
   `true_fp32_matmul()` over unpacked operands? (Modeling V1 vs Modeling V2
   Execution Boundaries)

## Implementations and selection (Modeling V1 `fused_moe/`)

3. Is each new V1 leaf in its family, ranked in `IMPL_PRIORITY`, built by
   `create_moe_backend`, and declared + registered on one concrete class that is
   listed in `test_moe_impl_identity.py` (`_SINGLE_FORMAT_IMPLS`,
   `_CUTLASS_DECLARATIONS`, `_CUTEDSL_DECLARATIONS`, `_TRTLLM_GEN_IDS`)?
   (Backend Selection, Canonical Examples)
4. Is `can_implement(p, d)` pure (reading `d.env`, never probing the host),
   declining routing, EPLB, and LoRA limits with a `MoERejectReason` and
   activation limits through `activation_support`? (`can_implement` must be
   pure, Anti-Patterns)
5. Is a family alias matched with `issubclass` / `isinstance` (never `==`, `is`,
   or `in (...)`), and is `resolve_moe_impl` still the sole V1 selection entry
   point? (Canonical Examples, Anti-Patterns)

## Model code and routing

6. In Modeling V1, does new model code ask `resolve_moe_cls` rather than
   branching on `moe_backend`, pass per-layer formats as
   `override_quant_config`, and re-point special layers with
   `ModelConfig.copy_with` + warning? (Backend Selection, Anti-Patterns)
7. Do draft layers select for their own weights, and for a `modeling_v2`
   `ModelCore` does `moe_impls_honored` list the explicit tactics it honors
   while `route()` checks `AUTO`, explicit `moe_config.backend`, and parallel
   topology separately? (Backend Selection)

## Weights, quantization, refit, and EPLB

8. Does V1 read its registered `nn.Parameter`s directly (no duplicate parameter
   caches on `MoEImplBase` modules, apart from CuteDSL's `NvFp4WeightView`),
   preserve in-place `copy_()` updates and `replace_parameter_and_save_metadata`
   for `allow_partial_loading` refits (CUDA graph `data_ptr()` unchanged), and
   perform zero writes in `cache_derived_state()` for `LoadFormat.GMS` read-only
   mappings? Meanwhile, does a V2 `ModelCore` prepare operands and final scales
   once in `post_load_weights()` and close over them across `eager_on_graph` /
   custom-op breaks? (Modeling V1 vs Modeling V2 Execution Boundaries)
9. Is every new per-expert tensor registered for online EPLB migration from a
   host copy indexed by `get_load_expert_ids()` (not local slot), and covered
   under per-layer dynamic EPLB's live planes? Is `eplb_support_status`
   explicit, and does a leaf that cannot run EPLB decline `d.eplb_enabled` even
   if an inherited `_supports_load_balancer()` returns `True`? (Scheduler / EPLB
   Constraints)
10. For an imported kernel, are weight layout and scale semantics derived from
    kernel consumption points (not comments or parameter names) and checked
    against an upstream invocation dump?

## V1 forward execution and communication

11. Does `ConfigurableMoE.forward_impl` stay free of backend, routing,
    communication, and EPLB branches, with per-forward policy in `MoEScheduler`
    and `run_moe` as the only compute call the scheduler makes? (Architecture,
    Anti-Patterns)
12. Does host-side communication stay out of a backend unless its kernel owns
    the exchange (`FUSED_COMM`), and does a strategy that can block
    checkpointing override `checkpoint_blocked_reason()`? (Communication
    timeouts and checkpointing, Scheduler / EPLB Constraints)

## Generated files, docs, and tests

13. Are generated artifacts current: `scripts/generate_moe_impl_catalog.py`,
    `scripts/generate_trtllm_serve_schemas.py` for new id tokens, and
    `scripts/generate_llm_args_golden_manifest.py` for `MoeConfig` changes
    (`AGENTS.md`)? Are affected `MOE_DEVELOPER_GUIDE.md` sections updated?
14. Do packing changes include a same-shape mispacked negative control, do
    kernel/op tests break `w1`/`w3` and scale symmetry under
    `true_fp32_matmul()`, do Modeling V2 MoE tests follow `ST-MOE-01..05` in
    `MOE_DEVELOPER_GUIDE.md`, and is every new/moved test registered in CI? When
    a test needs a GPU, use the GPU allocation and test-runner skills and record
    any skipped test with its reason.
