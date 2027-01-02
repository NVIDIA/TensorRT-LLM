<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# VisualGen Modeling V2

VisualGen Modeling V2 inherits the idea of [LLM Modeling V2](../../modeling_v2/README.md) by decoupling modeling code per model family for engineering efficiency, while the public VisualGen API and CLI work across implementations.

Keep changes for one deployment local to its pipeline so developers can merge work on different deployments independently. Three concepts organize the tree:

- A **target** is a pipeline (such as `XyzPipeline.forward()`) for a checkpoint or deployment scenario like NVFP4 or parallelism.
- A **family** owns the router and shared components, ops, or kernels reused by its sibling targets.
- The **catalog** holds model-agnostic operations with explicit inputs, a reference implementation, and unit tests so different families can reuse them unchanged.

## Architecture

These layout and boundary rules apply when cleaning up code for merge; during performance exploration, prototyping copies and temporary switches are fine as long as the merged PR conforms and re-validates latency and quality.

### Code layout

| Location | What belongs here |
| --- | --- |
| `visual_gen/modeling_v2/models/<family>/<target>/` | The pipeline and the parts of loading or execution specific to that target. |
| `visual_gen/modeling_v2/models/<family>/` | The checkpoint router and components, ops or kernels that sibling targets import from the family. |
| `visual_gen/modeling_v2/catalog/` | **Model-agnostic operations only.** Another family can pass its own tensors to the same op unchanged. Each entry defines its inputs and results, provides a reference and tests its implementations. A dense attention entry that a family selects by backend declares in `key_padding()` which padded keys it excludes under a given configuration; the family reads its padding support from there. |

#### When to split or merge a target

**Split when a checkpoint or deployment needs a substantially different implementation.** Look for deployment checks spread across components or a new mechanism within a single stage. For example, a checkpoint that needs different modules and a new shard allocation order can own its loader and still reuse the family’s forward pass. If two targets later converge on the same implementation, merge them and keep tests for the deployments they support.

**Name the target for what makes it distinct.** All fields in `<checkpoint>_<quantization>__<sm>__<parallel>/` are optional. For example, `fasth3/` identifies a checkpoint, and `minimax_h3_nvfp4__sm_107__u4/` could identify an NVFP4 implementation for SM107 with four-way Ulysses. If two deployments differ only in which kernel a projection calls, keep one target and select the kernel in that projection. Reuse family helpers and unchanged stages. Keep orchestration for any modified stage inside the target. When a target name includes an SM version, read device properties at load to select kernels.

### Implementation layers

| Layer | Responsibility |
| --- | --- |
| **Pipeline** | The inference entry point for a checkpoint or deployment. It runs the stages needed to serve a request. |
| **Component** | A major building block of the pipeline, such as the text encoder, denoiser or video decoder. |
| **Op** | A fine-grained unit of work with explicit inputs and observable results. |
| **Kernel** | Code that runs on hardware to perform computation, move data or communicate between devices. [Native build guide](../../../../cpp/tensorrt_llm/visual_gen/README.md) |

**The boundary between a component and an op is flexible. In general, a component implements part of the model’s behavior, and an op defines a smaller unit of work.** Extract an op when you can describe its behavior from its inputs and have a reason to test it independently or replace its implementation.

#### What is decided, where and when

| When | Where | What is decided | By what |
| --- | --- | --- | --- |
| Before loading weights | Family router | Which target pipeline serves the deployment | Checkpoint and `pipeline_config` (rank-invariant) |
| At load (`__init__`, weight prep, warmup) | Pipeline & Component | Static setup: kernel eligibility, module swaps, weight prep, hardware calibration, and runtime resources | GPU arch, dtype, quantization, parallel layout, weight shapes |
| Per step (`forward`) | Component | What the step computes and its op sequence (at most one `op.can_use(...)` fast path for boundary-changing fusions) | Dynamic inputs and layout metadata |
| Per op call | `OpWrapper` (`ops/` or `catalog/`) | Which kernel backend runs for one op boundary | Dynamic tensor shape and runtime availability |

Run hardware calibration during load or warmup. Keep calibration results unchanged while the pipeline serves requests. Use the same dispatch rules across identical layers unless the model or configuration specifies a schedule.

#### Placing fused kernels and controlling branches

- **Catalog vs. family kernels.** Keep reusable ops in `catalog/` and family-specific Python kernels in `models/<family>/kernels/` behind a stateless `OpWrapper` in `models/<family>/ops/`. Place native CUDA/C++ sources in `catalog/<category>/csrc/`, `models/<family>/csrc/`, or `models/<family>/<target>/csrc/`. Build them through the [VisualGen native build](../../../../cpp/tensorrt_llm/visual_gen/README.md). Keep raw sources out of `setup.py` `package_data`. Merge sibling ops or kernels that differ by at most one constant. Put a merged Python kernel in `models/<family>/kernels/` and a merged native source in `models/<family>/csrc/`. If copies stay separate, state the reason in a comment at the top of each copy.
- **Op contract and branch control.** Call custom GPU kernels invoked in `forward` through a stateless `OpWrapper` without process-global failure latches or broad `except Exception` fallbacks, passing caller-owned transport or workspace state at the op boundary. Keep same-boundary backend dispatch inside `ops/` and centralize guards for boundary-changing fusions in `op.can_use(...)`.
- **Catalog adapters.** When a component wraps multiple catalog entries behind one config, validate the config through the public Pydantic schema first, give each catalog entry one adapter class (with recipes and thresholds as modes of that class), resolve it once at load, read model-facing capabilities from the adapter rather than backend names, and reject unsupported inputs at the component boundary instead of ignoring `**kwargs`.
- **Switches and dead exploration code.** Remove temporary switches, the paths they guard, their obsolete tests, and superseded kernel variants before merge. Rename winning files, configs, and symbols from experiment labels to semantic names. Any switch that stays needs model-owner approval. Document its purpose, default, and when to change it at its definition. Read it at routing or load so per-step hot paths stay free of environment lookups.
- **Resource ownership.** Each model pipeline owns its runtime resources (pools, transports, workspaces) outside global state and config objects, passes them explicitly to components, and releases them in `cleanup()`. Bound caches that grow with the number of input shapes. Keep resources alive while plans or asynchronous operations still use them. Module-level caches hold stateless compiled kernels only.

Keep parallel rules with their caller. Create a component when several operations must coordinate computation and communication. Ranks in each process group must issue collectives in the same order. Validate shared inputs identically on every rank when failure depends on those inputs alone. When rank-local work can still fail, coordinate success across the group before the next data collective. [H3 attention and Ulysses](models/minimax_h3/README.md#attention-and-parallelism)

### Routing

**The family router selects one pipeline before model construction.** Use the checkpoint and the deployment settings that distinguish its targets. Each rank runs the router on its own, so read only inputs every rank shares, such as the checkpoint and `pipeline_config`; ranks that select different pipelines hang at their first collective. Return the selected target class directly so CI can identify its tests. When routing changes, update the family README's examples and limitations. The pipeline constructs its components, and each component or op selects its implementation for the hardware and inputs.

- **V2-only family.** Register the pipeline with `register_pipeline` in the family package and import that package from `register_pipelines()` in `modeling_v2/__init__.py`. Users need no version switch.
- **Full migration with a short V1 rollout.** A temporary family switch can select V2 while V1 remains the default. Implement the switch in the family router passed to `register_pipeline(..., router=...)`. Within V2, use the functional target for the same checkpoint when a deployment specialization does not match.
- **Partial migration with ongoing V1 support.** A family can route deployments covered by a V2 target to V2 and keep the existing V1 pipeline for the others. Pass the router to the `register_pipeline(...)` call of the V1 pipeline, the one V1 line the route changes. Make the choice at load time and test both routes.

### Allowed dependencies

- **Prefer a self-contained V2 implementation from op to kernel.** Check the LLM and VisualGen V2 catalogs first. Use VisualGen runtime services and public third-party APIs directly.
- **Keep V1 model and backend implementations unchanged during migration.** Keep model decisions in the V2 family or target and put each adapter with its V2 caller.
- **Treat imports from a V1 backend as an exception.** Reuse a mature, model-agnostic kernel or runner through its existing interface when reimplementing it would duplicate substantial work. Attention and GEMM are common examples. Write or port a V2 kernel if existing implementations fall short on results, layout, hardware support or measured performance.
- **List every V1 backend dependency in the PR for review.** Give the V2 caller, V1 file and symbol, and reason for reuse. Include indirect calls and fallbacks. If there are no exceptions, say so.
- **Sharing new optimizations across V1 and V2 during coexistence.** V1 code does not import `modeling_v2/catalog/` because CBTS narrows catalog changes to V2 families and skips V1 tests. Put policy-free transport or kernel primitives in shared runtime (`visual_gen/parallel/`, shared kernels, or native ops), and wrap them separately in V1 adapters and V2 `catalog/` `OpWrapper`s so each side owns its scheduling policy and V1 can retire independently.
- **No cross-family or sibling-target imports.** Sibling families under `models/` do not import each other. Sibling targets inside a family do not import each other. Only `pipeline_registry.py` and public package re-exports in the family `__init__.py` reach into targets. Move model-agnostic shared ops to `catalog/` and sibling-shared code to the owning family. Keep a documented copy in each family when two families share a model-specific op. Import `catalog/` and VisualGen runtime services through public APIs. Keep all targets importable together without `torch.ops` collisions. Justify any exception in the PR description for the model owner to decide. Record approved exceptions in the allowlist of the enforcing test (`test_dependencies.py` or `_ALLOWED_PRIVATE_IMPORTS`).

## Feature development during migration

- **New model families use V2.** Discuss exceptions with the model owner case by case.
- **For an existing model, develop in the implementation its family uses.** A V1-only family can keep developing in V1, and its owner decides when to migrate. Check the [V2 families](models/) and the family’s migration plan.

When V1 is retiring soon, **add new features only in V2**. When V1 and V2 will both remain in active use, **support important family-wide features on every supported V1 and V2 target**. A deployment-specific optimization can stay in its own target.

## Test a change

- **Test behavior.** Check optimized ops and fallbacks against the same reference, including output layouts and in-place writes. If dispatch can silently fall back, confirm that the optimized implementation ran. On hardware, compare each `OpWrapper` against `.reference(...)` for every entry in `CELLS`, and test fused multi-GPU custom ops on real ranks. A regression test must fail on the original bug. Test every target that consumes changed shared code.
- **Organize tests.** Mirror source ownership in unit and quality tests, keeping each shared op's test once at the family level. Keep catalog op tests at `catalog/<category>/test_<entry>.py` for single-GPU ops and `catalog/<category>/multi_gpu/test_<entry>.py` for distributed ops. For family and target ops, place single-GPU custom-op tests under `ops/` and distributed tests under `multi_gpu/`. Register each tier in its matching CI test list (use post-merge lists for superseded model series). Test router matches and fallbacks through public loading. Use real `DiffusionPipelineConfig` or `DiffusionModelConfig` instances in CPU tests. Run `scripts/run_pyrefly.sh` on changed Python files. Fix reported issues before multi-GPU E2E runs.
- **Run multi-GPU CI on parallel changes.** PRs limited to `visual_gen/modeling_v2/` do not automatically schedule multi-GPU stages (`getMultiGpuFileChanged` in `jenkins/L0_MergeRequest.groovy`); pass `/bot run --add-multi-gpu-test` when changing distributed code or multi-GPU tests.
- **Keep matching tests in V1 and V2 during migration.** Give each V2 target its own coverage of supported behavior so its tests can run after V1 retires.
- **Verify opt-in features during migration.** For each migrating target, list the opt-in features V1 supports for that checkpoint and deployment. Map each feature to a test that enables it, confirms the requested path ran and checks the behavior users rely on. Include combinations that take a distinct implementation path. Record the result or the remaining gap in the PR. An existing test or end-to-end run can cover several features.
- **Compare generation separately.** Run V1 and V2 in separate processes on the same GPUs. Match the checkpoint, inputs, seed, precision, attention backend, parallel layout, compile settings and actual denoising schedule. Compare decoded media and warmed latency. For bit-exact compiled comparisons, prewarm the caches with both versions and restore the same snapshot at the same path before each run.
- **Before retiring V1**, close gaps for features the family will continue to support, account for features added during coexistence, and compare peak memory on representative deployments.

See the [VisualGen engineering criteria](../ENGINEERING_CRITERIA.md) for feature and CI requirements. The [H3 migration](models/minimax_h3/README.md) shows how these rules apply to two checkpoints.
