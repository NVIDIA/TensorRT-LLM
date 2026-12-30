<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modeling V2 code rules

These rules describe merged Modeling V2 code. Use them when preparing or
reviewing a Modeling V2 pull request. The [README](README.md) explains how
Modeling V2 works and how to add a family or a ModelCore.

Modeling V2 implements models for specific deployments. Its goals are
performance, flexibility and isolation between models. Performance comes first.
The rules are the design patterns that serve these goals, written so that a pull
request can be checked against them. They cover six code layers (routing,
ModelCore, Target, op, kernel and multimodal composite), two kinds of tests
(unit tests and accuracy tests), and the user-facing support matrix. Each layer
section names where its code is. The README's [Code layout](README.md#code-layout)
shows the directories.

## When the rules apply

- While you write code and explore performance, nothing here restricts you. You
  can copy code and add switches.
- Code must meet the rules by the end of merge clean-up.
- The rules describe merged code, not how to produce it. The pull request
  author and the model owner decide how to write and clean up the code and
  which tests to run afterwards.
- The rules cover newly merged code. In a file that predates the rules on the
  target branch, only the code the pull request adds or changes must meet them.
- A pull request can also clean up code that predates the rules. Its
  description names the parts it brings into compliance, such as the Targets of
  one ModelCore or the op tests of one family. Those parts must meet the rules
  at merge. The rules do not cover the rest of the existing code.

## Terms

| Term | Meaning |
|---|---|
| Deployment | One launch of `trtllm-serve`: one checkpoint, one GPU architecture, one parallel layout and one set of options fixed at load. Two sets of options fixed at load are two deployments: speculative decoding on and off, for example. In a test, one model load is one deployment. |
| GPU architecture | Code and directory names use `sm_103` for CUDA compute capability 10.3 and `sm_107` for 10.7. `sm_10x` means the code serves several 10.x architectures and declares which ones. |
| Parallel layout | How the model is split over GPUs. In `tp`, attention and MoE both use tensor parallelism. In `tep`, attention uses tensor parallelism and MoE uses expert parallelism. In `dep`, attention uses data parallelism and MoE uses expert parallelism. The number gives the GPU count, as in `tp4`, `tep8`, `dep16`. |
| Family | The directory `models/<family>/`. A family usually matches one model architecture, identified by `architectures[0]` in the checkpoint's `config.json`. |
| ModelCore | The directory `models/<family>/<model_core>/`, which holds one complete model implementation. By convention, not by requirement, the directory name is `<checkpoint>__<GPU architecture>__<parallel layout>`. A ModelCore can serve several deployments: `sm_10x` in the name means several GPU architectures, and `default` means every parallel layout that routing sends to the ModelCore. |
| Step | One call by the engine to the model's `forward`. A step that processes the prompt is prefill. A step that generates tokens is decode. |
| Token count | The number of tokens a step computes, over all its requests: prompt tokens of context requests, generated tokens and draft tokens. It is not the length of a sequence. |
| Target | A class in a ModelCore that runs the forward pass of one kind of step. Some older identifiers, such as `NoTarget`, `_WAIVED_ACCURACY_TARGETS` and "target" in test names, mean the ModelCore. |
| Op | A subclass of `OpWrapper` that wraps a kernel call. The README calls it an operation. |
| Kernel | GPU code other than a plain PyTorch operation: CuTe DSL or Triton code, usually in `kernels/`; C++/CUDA code in `csrc/`; shared TensorRT-LLM kernels anywhere in TensorRT-LLM, such as those called through `torch.ops.trtllm.*`; and kernels from libraries such as FlashInfer. |
| `modeling_v2` | An LLM API option. `off`: disable Modeling V2. `auto` (the default): use Modeling V2 when a ModelCore fits. Otherwise, use Modeling V1 if available or report the refusal. `require`: use Modeling V2, and fail when no ModelCore fits. |
| Speculative decoding | Each step predicts several tokens, the model verifies them, and the correct ones are accepted. MTP, Eagle3 and DFlash2 are some of its modes. |
| Acceptance length | With speculative decoding on, the average number of tokens accepted per step. |
| Modality | A kind of media input: image, video or audio. |
| Encoder tower | The encoder of one or more modalities, for example a vision tower that handles images and video. Also called an encoder. |
| Routed composite | A multimodal model that routing can return: a decoder together with its encoder towers. One composite can have a vision tower for images and video and a separate audio tower. |
| Multimodal item | The unit that a tower encodes independently, such as one image, one video or one audio clip. An item can hold several frames. |
| Model owner | The person responsible for the family or the ModelCore. Families record their owners in `.github/CODEOWNERS`. |
| pre-merge, post-merge, QA | The three CI stages: before merging, after merging, and before a release. |

## Rules, suggestions and exceptions

Each layer has the following parts where they apply:

- **Code**: where the layer's code is.
- **Purpose**: why the layer exists and what it has to guarantee.
- **Rules**: what merged code must do. Something is a rule only if breaking it
  costs performance, flexibility, isolation between models or correctness. See
  below for how a rule break is handled.
- **Suggestions**: recommendations, not requirements. Most choices about code
  organization, file location and naming belong here. The author, the agent and
  the model owner decide those choices. Code that does not follow a suggestion
  needs no comment or explanation.
- **Allowed exceptions**: listed cases in which code may break a rule. The list
  holds the cases seen so far. A break that is not listed is handled as the next
  list says.
- **Not an exception**: cases that look like allowed exceptions but break a
  rule.

Where the rules say nothing, the author, the agent and the model owner decide.

A rule break falls into one of three cases:

- A listed allowed exception needs no further justification. If the listed
  exception calls for a comment, the comment is part of the exception.
- If an automated check would fail, the test file for that check lists the
  exception and its reason in a table. The test fails when an entry is no
  longer needed. Three such tables exist in
  `tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py`:
  `_WAIVED_ACCURACY_TARGETS` for ModelCores without accuracy tests,
  `_NO_CI_STAGE` for unit tests that no CI stage can run, and
  `_CONFINED_DYNAMIC_IMPORTS` for dynamic imports that CI test selection cannot
  read but that stay inside one ModelCore. A fourth table,
  `_LEGACY_MULTIMODAL_MIXIN_TARGETS` in
  `tests/unittest/_torch/multimodal/conformance/test_runtime_features.py`, holds
  pre-existing routed `MultimodalModelMixin` targets not yet migrated to
  `MultimodalModelForCausalLM`.
- For any other rule break, the pull request description names the break and
  gives the reason. The model owner decides.

Suggestion: if a later reader might mistake a deliberate choice for an error
and undo it, add a comment explaining the choice. The fixed prefix makes these
comments easy to find:

```python
# MV2-EXCEPTION(<layer>): <why the code is written this way>
```

`<layer>` is one of `routing`, `modelcore`, `multimodal`, `target`, `op`,
`kernel`, `unit-test` and `accuracy-test`. Do not mark every exception. A mark explains
the reason for a choice; it does not make an unlisted rule break allowed.

Two things are never allowed:

- A regression in accuracy or acceptance length, that is, a failing accuracy
  test: a result below the registered reference, or an acceptance length below
  the registered threshold.
- Importing code from a sibling ModelCore or another family, or loading that
  code by file path. CI selects tests by directory and import. If the imported
  code changed, CI would miss the tests of the code that uses it.
  `test_only_routing_reaches_into_targets` and
  `test_families_do_not_reach_each_other` fail on such imports. These tests
  read import statements, `import_module` and `__import__` calls and `#include`
  lines. Review must catch such loads by file path because the tests do not.

## What is decided, where and when

Each choice on the way from a deployment to a kernel has one place and one time:

| When | Where | What is decided | By what |
|---|---|---|---|
| Before any weight is loaded | Routing | Which ModelCore serves the deployment, or that none does | The deployment |
| At load, including the engine's warmup | ModelCore | The set of kernels the ModelCore uses, switch settings, tuned tactics, buffer sizes and boundaries for per-step choices | Configuration, hardware and environment variables |
| On each step, before the Target's `forward` | ModelCore | Which Target runs the step | The kind of step and its token count, against a boundary fixed at load |
| On each step, in `forward` and the functions it calls | Target | What the step computes, and which of several op sequences computes a part of the model | Model structure and the step's input; for an op sequence, the token count against a boundary fixed at load |
| On each op call | Op | Which of several kernels runs | The input shape, against a boundary fixed at load |

After load, a step only applies the choices fixed at load.

## Routing

**Code.** `_router_index.py` and `models/<family>/routing.py`.

**Purpose.** Routing decides which ModelCore serves a deployment before any
weights load. If routing declines the deployment, `auto` falls back to Modeling V1
only if the architecture has a built-in implementation. For V2-only architectures,
`auto` reports the refusal. `require` always reports a refusal as an error.
The user learns why the deployment is unsupported before loading weights or
serving requests.

**Rules**

- Before any weights load, routing declines a deployment the ModelCore cannot
  serve. The refusal names the unmet requirement. Routing checks what the
  ModelCore's kernels require, such as the GPU architecture, parallel layout,
  engine options fixed at load and checkpoint values the kernels assume. Routing
  also checks every condition the ModelCore's constructor or `post_load_weights`
  would otherwise assert. Whether the checkpoint is consistent in itself is not
  checked at routing. See Routing in the README.
- Routing also declines a deployment the ModelCore could serve only through a
  slow path.

**Suggestions**

- Keep `routing.py` thin: it holds the checks that the whole family shares. The
  checks that concern one ModelCore live in that ModelCore's own code.

**Allowed exceptions**

- If a condition cannot be known until the weights are read, the check can run
  at load. The shape of a tensor in the checkpoint is one example. A failed
  check raises an exception with the reason, not a bare `assert`. Keep these
  checks few: by then, the deployment cannot fall back to Modeling V1.

**Not an exception**

- Falling back to a slow path with only a log line. The user then does not know
  that the slow path is in use, which defeats the purpose of routing.

## ModelCore

**Code.** `models/<family>/<model_core>/`, usually `modeling.py` and `weights.py`.

**Purpose.** Each ModelCore implements a complete model. A change to one
ModelCore does not affect another. Load fixes the choices that each step
applies, so the code a step runs is known in advance. A performance test takes
the same path as serving.

**Rules**

- Load fixes the set of kernels the ModelCore uses, each switch setting and the
  boundaries for choosing among kernels or op sequences. None of them changes
  afterwards. For example, a boundary can be the number of tokens up to which
  one kernel is used. Which kernel a call runs is then picked at that call, by
  its input against such a boundary. A boundary is either a constant or a value
  the ModelCore fixes at load and passes as an argument. The engine's warmup is
  part of load, for both the engine and the ModelCore: a tactic autotuned during
  warmup and a buffer sized on the first warmup step are load-time choices.
- Per-step code does not read environment variables or check whether a kernel
  exists. It has no mode flag that is rewritten on every step. Per-step code is
  the per-step functions of the ModelCore and its Targets, including the
  functions they call.
- The model owner decides whether an environment-variable switch stays. A switch
  that stays has a comment at its definition explaining why the switch exists,
  whether it defaults to on or off, and when to change it from that default. If
  switches are registered in one table, the entry can give those details
  instead. Removing a switch also removes the old path it guards and the tests
  for that path.
- A ModelCore does not import code from a sibling ModelCore or from another
  family. Code that several ModelCores need lives in the family directory.
- A ModelCore computes the model with its own ops and kernels. No part of the
  ModelCore imports, subclasses or calls Modeling V1 model code: model classes,
  layers, attention backends and fused MoE modules such as `ConfigurableMoE`.
  This includes weight loading and the paths for shapes a fast path does not
  cover. A change to Modeling V1 then does not change what the ModelCore
  computes. The ModelCore can use the rest of TensorRT-LLM: the interfaces and
  base classes the engine uses to run the model, types, sampling and logits
  processing, and code shared by Modeling V1 and V2 that holds no model of its
  own. Examples of that shared code are kernel launchers, weight-packing helpers
  and the multimodal base. The README's [Modeling V1
  code](README.md#modeling-v1-code) section names the directories and classes on
  both sides.

**Suggestions**

- The model owner decides whether to move code identical across ModelCores into
  the family. The trade-off is between sharing code and optimizing each
  ModelCore independently. Identical kernel and op files follow the rules of the
  Kernel layer instead. ModelCores can usually share code unrelated to
  performance, such as checkpoint reading, configuration parsing and validation.

**Allowed exceptions**

- If a value cannot be known before first use, the ModelCore can fix and store
  the value at first use, even after warmup. Once stored, the value stays
  unchanged. For example, the size of a buffer may depend on the first token
  count seen.

**Not an exception**

- A flag that is rewritten on every step.
- An environment-variable switch that stays, with neither the comment nor a
  table entry that says the three things.

## Target

**Code.** The Target classes of a ModelCore, such as `PrefillTarget` and `DecodeTarget`.

**Purpose.** A Target shows the whole computation for one kind of step in
execution order. Reading `forward` and the functions it calls shows which
kernels the step runs and where to fuse or replace them. Optimizing one kind of
step does not affect another.

**Rules**

- A ModelCore has one Target per kind of step. Prefill and decode are the usual
  kinds. A ModelCore can divide these further, for example with a second decode
  Target for larger token counts.
- In every forward entry of a Target, the op calls read from top to bottom in
  execution order. This applies to `forward` and, for example, an `mtp_forward`
  used with MTP. An entry can call functions that group the ops for one part of
  the model, such as attention or MoE. Each such function also calls its ops in
  execution order.
- An `if` in `forward` or in a function it calls decides what the step computes,
  by model structure (such as the layer index or the presence of MTP) or by the
  step's input (such as the attention metadata or the token count). An `if` can
  also choose which op sequence computes a part of the model. It then compares
  only the token count with a boundary fixed at load, and each sequence spells
  out its ops in execution order. An `if` does not choose between kernels for
  the same computation. That choice belongs in the op or is fixed at load.
- A CUDA graph replays `forward` without running its Python. An `if` in
  `forward` is therefore evaluated once, at capture, and holds for every step
  replayed from that capture. Values of the step that are known only on the
  host, such as its token count, are read before `forward`.
- A branch on how the engine runs the step is fixed for each capture. Examples
  include branches on CUDA graph capture or compilation. Such a branch can
  change how the step launches its kernels or keep one-time work out of the
  capture. A choice of a different kernel still belongs in the op or at load.
- There are no branches that can never run.

**Suggestions**

- The model owner decides whether Targets with identical parts share code or
  keep separate copies. The trade-off is between reuse and optimizing each kind
  of step independently.

**Allowed exceptions**

- Two Targets whose `forward` would differ at only a few places can be one
  class: build one instance for each, each with a constant fixed at load, and
  branch in `forward` on that constant.

  ```python
  # MV2-EXCEPTION(target): the two Targets differ in this one op; the branch uses a
  # constant fixed at load, and the kernel order still reads top to bottom
  ```

- Assertions and checks that run only when a diagnostic switch is on.

**Not an exception**

- A choice between kernels for the same computation, written in `forward` or
  in a function it calls.

## Op

**Code.** Subclasses of `OpWrapper` in a family's or ModelCore's `ops/`,
in `catalog/`, or in `eplb/`.

**Purpose.** Ops and kernels serve performance: they are the code that `forward`
runs, and the code that gets replaced, fused and tuned. An op states the
contract of each kernel call: what the kernel computes, which inputs it must not
get and which input configurations it was verified on. The contract shows what
has to change when a kernel is replaced or fused. A reference in plain PyTorch
lets a test check each kernel numerically on its own. This check is made at the
op layer because an accuracy test of the whole model does not detect small
numerical errors.

**Rules**

- A kernel that `forward` runs is called only through an op, a subclass of
  `OpWrapper`. An op has no state and takes weights and configuration as
  arguments. Plain PyTorch operations, such as a residual add, a reshape or
  `F.linear`, are not kernels in this sense. `forward` calls them directly.
- A helper that runs once, at load, needs no op, even if written in Triton or
  CuTe DSL. Without an op the helper has no reference comparison. That
  comparison does not justify an op for code that runs once.
- When a ModelCore calls an engine component, the kernels that component runs
  belong to the engine and need no op. Examples include the logits head,
  sampling and the engine's speculative-decoding workers.
- Every op has a `reference`, `CELLS` and a test. `reference` is a working
  implementation in plain PyTorch. `CELLS` lists the input configurations used
  to verify the op and gives a reason for each entry. The test runs the op on
  its `CELLS` and compares the result with `reference`.
- An op that takes quantized weights handles one weight quantization format,
  such as FP8 or NVFP4.
- If the input shape determines which kernel runs, the op makes the choice.
- The op rejects inputs in `is_valid` if the kernel accepts those inputs but
  computes a wrong result for them.

**Suggestions**

- Prefer one kernel call per op. A fused kernel does the work of several
  kernels in one launch, so it counts as one kernel and one op. With a separate
  op per kernel, each kernel has its own reference and test, and `forward`
  shows every kernel the step runs. Kernels that always run together as one
  unit of the model, such as the kernels of one MoE layer, can share an op. The
  model owner decides whether to group them.
- Keep an op file thin: it holds the `OpWrapper` subclass, and the kernel the op
  calls is written elsewhere: CuTe DSL and Triton kernels in `kernels/`,
  C++/CUDA kernels in `csrc/`.

**Allowed exceptions**

- If `reference` needs data unavailable to the op, the test can hold the
  reference. In that case the op says where to find it:

  ```python
  def reference(self, *args, **kwargs):
      raise NotImplementedError("the test builds the fp32 reference from the dequantized weight")
  ```

**Not an exception**

- An op with no reference in either the op or its test. Such an op cannot be
  checked numerically.
- An op that handles several quantization formats through a parameter.

## Kernel

**Code.** The GPU code that ops call. CuTe DSL and Triton code usually lives in
`kernels/` of a family or a ModelCore. C++/CUDA code lives in `csrc/` of a
family or a ModelCore.

**Purpose.** Most of the model's performance comes from its kernels. A kernel
can be written for one deployment or copied and changed for that deployment. An
unexplained copy can miss a fix because nobody knows the copy needs the same
change. With one copy of identical code, one change reaches every ModelCore
that uses the code and the test need only be written once.

**Rules**

- Two kernel or op files in one family are merged into one when their code is
  identical or differs in one parameter only, that is, in one constant such as a
  size. For such a constant, add a parameter, or pick by shape in the op. When
  two files are compared, only the code counts, not the comments.
- C++/CUDA code that belongs to a model lives in the `csrc/` of its family or
  ModelCore, not in `cpp/tensorrt_llm/kernels/` or `cpp/tensorrt_llm/thop/`.

**Suggestions**

- The author or the agent decides where to put a kernel or an op based on which
  ModelCores use it. Code used by one ModelCore goes in its directory. Code
  used by several ModelCores in a family goes in the family directory, where
  those ModelCores import it.
- Put an op in `catalog/` if several families call it directly and it calls a shared
  TensorRT-LLM kernel. Take care with additions: every family shares
  `catalog/`, so a change there affects every model.
- Keep ops used only by EPLB in `eplb/`. For example, `EplbLayer.call`
  interacts with the balancer and passes its handle to the stateless `EplbRoute` op.
- The author or the agent decides whether to change an existing kernel or op in
  place or make a dedicated copy. If several families need the same
  model-specific kernel, each keeps its own copy because families cannot import
  each other's code.
- If a copy has been changed since it was made, a sentence or two at the top of
  the file should explain why it is separate.

**Allowed exceptions**

Two kernel or op files that are identical or differ in one parameter, and that
are kept separate, are the exceptions of this layer. Each copy says at the top
of the file which file it matches or how it differs, and why the two are not
merged. A copy that was changed in more than one parameter is not an exception
and needs no `MV2-EXCEPTION` comment. The cases seen so far:

- Variants that differ in a size constant only, where a parameter would cost
  performance, for example because the constant has to be expanded at compile
  time.

  ```python
  # MV2-EXCEPTION(kernel): differs from <path of the other copy> only in TILE_M; as a
  # parameter it adds a branch and measured <number> slower
  ```

- Identical copies that cannot move to the family as they are, for example
  because the file keeps state of its own ModelCore in module-level variables,
  or imports a file from its own directory that differs between the ModelCores.
  Op files are treated the same way.

  ```python
  # MV2-EXCEPTION(kernel): same code as <path of the other copy>; not moved to the family
  # because it imports .m3_report, which differs between the ModelCores
  ```

- Two copies that are identical now and will be tuned separately for different
  GPU architectures.

  ```python
  # MV2-EXCEPTION(kernel): same code as <path of the sm_103 copy>; sm_107 is tuned separately,
  # so the two are kept apart
  ```

**Not an exception**

- Two files that are identical or differ in one parameter, with no comment that
  says why they are not merged. When the original gets a bug fix, the copy does
  not.

## Multimodal composite

**Code.** Routed multimodal composites (`*ForConditionalGenerationV2`), their
encoder towers under `models/<family>/`, and their input processors.

**Purpose.** Keep every routed multimodal target wired into the shared mixin
runtime, router feature validation, and CPU conformance suite. Prevent silent
encoder slow paths and unrecorded P0 feature gaps.

**Rules**

- A routed multimodal target inherits `MultimodalModelForCausalLM` instead of
  inheriting `MultimodalModelMixin` directly. Direct inheritance skips
  `MultimodalModelForCausalLM.__init_subclass__` registration checks and
  `test_v2_runtime_features` conformance. Any base that defines `__setattr__`
  (such as `nn.Module` or a decoder class) before `MultimodalModelMixin` also
  shadows `MultimodalModelMixin.__setattr__` and breaks
  `_encoder_dp_configured`.
- Every routed multimodal composite appears in `_v2_composites()` and passes
  `tests/unittest/_torch/multimodal/conformance/test_runtime_features.py`.
- The input processor declares exact per-item output lengths
  (`output_embedding_lengths` and `input_partitions`), placeholder positions,
  and stable media hashes. Without them, media KV reuse, encoder caching, and
  item scheduling stay off even when the composite passes all class rules.
- `text_embedding_layer` exposes `.weight` so encoder data parallelism and
  embedding dtype queries work without crashing.
- Encoder towers follow the Target, Op, and Kernel rules. Pack images and video
  frames into ragged fused attention rather than per-item Python loops with
  manual eager softmax.
- Enabling an encoder tower does not disable the decoder's fast paths on
  text-only steps, for example prefill CUDA graphs. When a target cannot keep
  those fast paths, record the exception and reason in the pull request
  description. Record them also in the model's row of the table in
  `README.md#multimodal-targets`.
- List every tensor moved with `.to(device)` inside `encode_multimodal_inputs`
  in `multimodal_data_device_paths` so side-stream prefetch avoids pageable H2D
  syncs.
- Record every disabled P0 multimodal feature from the P0 table in
  `README.md#multimodal-targets` on the composite, its towers, or its
  processor. Include both flagged features (`supports_encoder_cache`,
  `supports_mm_encoder_item_scheduling`, `supports_mm_encoder_data_parallel`,
  `supports_multimodal_breakable_cuda_graph`) and unflagged features (such as
  uint8 media, media KV-cache reuse, or M-RoPE prefill-to-decode handoff).
  Record each reason in the pull request description and in the composite's
  row of the per-model table in `README.md#multimodal-targets`.

**Allowed exceptions**

- Pre-existing targets listed in `_LEGACY_MULTIMODAL_MIXIN_TARGETS` in
  `tests/unittest/_torch/multimodal/conformance/test_runtime_features.py` until
  migrated to `MultimodalModelForCausalLM`. Do not add new targets to that
  table.

**Not an exception**

- Setting `supports_encoder_cache = False` when media hashing,
  `input_partitions`, and exact `output_embedding_lengths` are already wired,
  without naming the reason in the pull request description.
- Keeping a per-frame Python loop with manual eager attention in a merged V2
  encoder tower without an explicit reason in the pull request description.

## Unit tests

**Code.** `tests/unittest/_torch/modeling_v2/`.

**Purpose.** Unit tests verify that every op computes the right result on its
`CELLS` and detect changes in results when a kernel or the hardware is
replaced. Op tests occupy a GPU, so they focus on that numerical check.

**Rules**

- Each test file belongs in the directory that mirrors the code it tests and
  appears in a `test-db` list. Inside a ModelCore's test directory, the layout
  is unrestricted. `test_unit_test_directories_mirror_source` checks the
  directories for family code. `test_every_test_is_in_a_test_list` checks the
  lists.
- Every op has one reference test. The test compares the op's result with
  `reference` on the op's `CELLS`. Do not write a separate test function per
  dtype or per shape.
- Do not test implementation details that do not change the result, such as the
  number of kernel launches, whether an internal cache was hit, or which tiling
  was used.
- A test does not assert on source text. Rewriting the same behavior another
  way breaks such a test. Incorrect behavior can still pass.
- Test an input check only when leaving it out would let the op compute a wrong
  result silently or make the kernel fault.
- A ModelCore has at most one CUDA graph test for each independently captured
  part, such as the decoder step or an encoder tower. The test captures that
  part, replays the graph on new inputs and compares the result with execution
  without the graph. Do not write one test per op.
- CPU tests that are not op tests, such as routing tests, need nothing beyond the
  directory and the test list.
- When a family shares an op, the test for that op exists once, at family
  level. When the op moves to the family, its test moves too. Test files are
  not copied.

**Suggestions**

- The model owner decides whether a unit test runs pre-merge or post-merge,
  weighing what the test can catch, its GPU time and how often the code
  changes.

**Allowed exceptions**

- A test of behavior that does not belong to one op, such as communication
  between ranks.
- A test that work is skipped or done only once, when that is the feature under
  test, such as an encoder that is not called on a text-only step.
- A test that needs hardware no CI stage provides, such as the reference test of
  an op that runs on several ranks. The test is still written, calls the op, and
  is registered in `_NO_CI_STAGE` with the hardware it waits for.
- A regression test for a boundary case that once computed wrong. The comment
  names the pull request or the bug.

  ```python
  # MV2-EXCEPTION(unit-test): regression test; this shape computed wrong in #<PR number>
  ```

- A test that an op is bit-identical to another implementation, when
  bit-identity is the op's contract, as for ops that reorder, gather or pack and
  do no floating-point arithmetic.
- A test of one ModelCore's configuration, such as its shapes or its layout, can
  stay in that ModelCore's test directory even when the family shares the op.

**Not an exception**

- The same test file placed in the test directories of several ModelCores.

## Accuracy tests

**Code.** `tests/integration/defs/accuracy/modeling_v2/`.

**Purpose.** Accuracy tests prove that the accuracy and the acceptance length of
a whole deployment have not regressed. They are the most expensive tests: every
deployment that starts occupies GPUs and loads the model once. So the features
to verify are covered with as few deployments as possible, and each case is put
in the stage that fits its cost and its value.

**Rules**

- Every ModelCore has at least one accuracy case.
  `test_every_routed_target_has_accuracy_tests` checks that every ModelCore that
  routing can return has an accuracy test directory.
- An accuracy test loads the model with `modeling_v2="require"`. Under
  `require`, the test cannot silently run Modeling V1. The README has the same
  requirement.
- A test loads the model once per deployment. In that load, the test verifies
  as many features as possible. It runs GSM8K, acceptance length, long context
  and other checks in sequence.
- At least one deployment covers each feature to verify. A feature is a way to
  use the model, such as speculative decoding or long context. Each modality
  the model accepts is a separate feature: image, video and audio input count
  separately. Not every combination of features needs a test. Parallel layouts
  and GPU architectures are not features. Each ModelCore's case covers its own
  parallel layout and GPU architecture. If a ModelCore serves several layouts
  or architectures, the model owner decides which get a case.
- A newly routed multimodal target commits an accuracy reference for each
  modality it serves before merge, for example `references/mmmu.yaml` for
  image. Backfilling existing targets without a reference is out of scope for
  unrelated pull requests.
- Each case appears in only one CI stage.

**Suggestions**

- Use few deployments to cover the features. Include a feature in an existing
  deployment if that deployment can verify the feature. The model owner decides
  whether a feature gets its own deployment.
- The model owner decides whether a case runs pre-merge, post-merge or in QA,
  weighing what the case can catch, its GPU time and how often the code
  changes.
- The model owner sets the acceptance-length threshold. In existing practice,
  `tests/integration/defs/accuracy/references/acceptance_length.yaml` holds the
  threshold and the test reads it with `assert_acceptance_length`.

**Allowed exceptions**

- The same case runs in a second stage because the hardware differs. The CI
  list has a comment on the entry for that second stage.

  ```yaml
  # MV2-EXCEPTION(accuracy-test): post-merge already runs this case; this QA entry runs it on sm_107
  ```

- If no CI stage can start a ModelCore's deployments,
  `_WAIVED_ACCURACY_TARGETS` lists the ModelCore and the reason.

## Support matrix

**Docs.** `docs/source/models/supported-models.md` and
`tensorrt_llm/usage/architecture_allowlist.py`.

**Purpose.** Keep the user-facing model list, hardware/modality notes,
Model-Feature Support Matrix and Multimodal Feature Support Matrix aligned with
what is actually routed and validated on `main`, and keep public model
architecture identifiers in sync with telemetry.

**Rules**

- When a pull request adds a new routed Modeling V2 family or architecture,
  promotes a model from a side branch onto `main` (or removes
  `@disable_v2_by_default`), or adds/validates user-visible support on `main`
  (such as a GPU family, modality, speculative decoding method, disaggregated
  serving, chunked prefill, KV cache reuse, logits post-processor or guided
  decoding), update `docs/source/models/supported-models.md` in the same pull
  request (or in a linked companion docs pull request reviewed before merge):
  - **Supported Models**: add or update the architecture, model name,
    HuggingFace example and footnotes.
  - **Models Supported outside main branch**: remove the side-branch entry once
    the model's support and deployment guide are merged onto `main`.
  - **Model-Feature Support Matrix (Key Models)** and **Multimodal Feature
    Support Matrix (PyTorch Backend)**: add or update the architecture's row. Mark
    `Yes` only for features verified by tests on `main`, `No` for unsupported,
    `N/A` where inapplicable, and `Untested` where unverified. Multimodal matrix
    entries require test evidence with a non-language modality.
  - **Visual Generation Models**: update when applicable for VisualGen Modeling V2
    changes.
- When adding or renaming a public model architecture identifier, update
  `PUBLIC_MODEL_ARCHITECTURES` in `tensorrt_llm/usage/architecture_allowlist.py`
  with its exact identifier per `AGENTS.md`.
- Before merge, both the pull request author (developer) and the reviewer must
  confirm in the pull request description / review that the support matrix was
  checked and updated, or state why no update is needed.

**Allowed exceptions**

- An intermediate pull request whose family is not yet routed (`routing.py` not
  registered in `models/__init__.py`) or whose ModelCore stays behind
  `@disable_v2_by_default` and is not yet user-facing on `main` does not add
  user-facing support entries yet; state this in the pull request description.
- An internal refactor, bug fix or deployment-specific optimization that adds no
  new architecture, GPU family, modality or matrix feature needs no support
  matrix change; state this in the pull request description.

**Not an exception**

- Merging a newly routed Modeling V2 architecture, a promoted side-branch model
  or a newly validated modality / matrix feature onto `main` without updating
  `docs/source/models/supported-models.md`, or leaving a merged model listed
  under **Models Supported outside main branch**.
