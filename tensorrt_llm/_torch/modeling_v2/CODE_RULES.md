<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modeling V2 code rules

These rules say what Modeling V2 code looks like when it merges into its target
branch. They are for the people and agents who prepare or review a Modeling V2
pull request. The [README](README.md) explains how Modeling V2 works and how to
add a family or a ModelCore. This file only says what merged code has to
satisfy.

Modeling V2 holds model implementations written for specific deployments. Its
goals are performance, flexibility and isolation between models. Performance
comes first. The rules are the design patterns that serve it, written so that a
pull request can be checked against them. They follow the layers of the code:
five code layers (routing, ModelCore, Target, op and kernel) and two kinds of
tests (unit tests and accuracy tests). Each layer below names where its code is,
and the README's [Code layout](README.md#code-layout) shows the directories.

## When the rules apply

- While you write code and explore performance, nothing here restricts you. You
  can copy code and add switches.
- The rules have to hold when a pull request is cleaned up for merging.
- The rules describe merged code, not how to produce it. How to write the code,
  how to clean it up and which tests to run afterwards are decided by the author
  of the pull request and the model owner.
- The rules apply to newly merged code. Code that was on the target branch
  before these rules existed may not follow them. When a pull request changes
  such a file, the rules cover the code it adds or changes, not the rest of the
  file.
- A pull request can also clean up code that predates the rules. Its description
  says which parts it brings in line, for example the Targets of one ModelCore or
  the op tests of one family. Those parts satisfy the rules when it merges. The
  rest of the existing code stays outside the rules.

## Terms

| Term | Meaning |
|---|---|
| Deployment | One launch of `trtllm-serve`: one checkpoint, one GPU architecture, one parallel layout and one set of options fixed at load. Two sets of options fixed at load are two deployments: speculative decoding on and off, for example. In a test, one model load is one deployment. |
| GPU architecture | Written `sm_103` or `sm_107` in directory names and code, for CUDA compute capability 10.3 and 10.7. `sm_10x` means the code serves several 10.x architectures; it declares which ones. |
| Parallel layout | How the model is split over GPUs. `tp`: attention and MoE are both split by tensor parallelism. `tep`: attention by tensor parallelism, MoE by expert. `dep`: attention by data parallelism, MoE by expert. The number is the GPU count, as in `tp4`, `tep8`, `dep16`. |
| Family | The directory `models/<family>/`. It usually matches one model architecture, which is `architectures[0]` in the checkpoint's `config.json`. |
| ModelCore | The directory `models/<family>/<model_core>/`: one complete model implementation. Its name is usually `<checkpoint>__<GPU architecture>__<parallel layout>`, by convention, not as a requirement. A ModelCore can serve several deployments: `sm_10x` in its name means several GPU architectures, and `default` means every parallel layout that routing hands it. |
| Step | One call of the model's forward by the engine. A step that processes the prompt is prefill. A step that generates tokens is decode. |
| Token count | The number of tokens a step computes, over all its requests: prompt tokens of context requests, generated tokens and draft tokens. It is not the length of a sequence. |
| Target | A class in a ModelCore that runs the forward pass of one kind of step. Some older identifiers, such as `NoTarget`, `_WAIVED_ACCURACY_TARGETS` and "target" in test names, mean the ModelCore. |
| Op | A subclass of `OpWrapper` that wraps a kernel call. The README calls it an operation. |
| Kernel | GPU code that is not a plain PyTorch operation: CuTe DSL or Triton code, usually in `kernels/`; C++/CUDA code in `csrc/`; shared TensorRT-LLM kernels, such as those reached through `torch.ops.trtllm.*`, wherever they are in TensorRT-LLM; and kernels of a library such as FlashInfer. |
| `modeling_v2` | An LLM API option. `off`: use Modeling V1. `auto` (the default): use Modeling V2 when a ModelCore fits, otherwise Modeling V1. `require`: use Modeling V2, and fail when no ModelCore fits. |
| Speculative decoding | Each step predicts several tokens, the model verifies them, and the correct ones are accepted. MTP, Eagle3 and DFlash2 are some of its modes. |
| Acceptance length | With speculative decoding on, the average number of tokens accepted per step. |
| Modality | A kind of media input: image, video or audio. |
| Encoder tower | The encoder of one or more modalities, for example a vision tower that handles images and video. Also called an encoder. |
| Routed composite | A multimodal model that routing can return: a decoder together with its encoder towers. One composite can have a vision tower for images and video and a separate audio tower. |
| Multimodal item | The unit that a tower encodes independently, such as one image, one video or one audio clip. An item can hold several frames. |
| Model owner | The person responsible for the family or the ModelCore. Families record their owners in `.github/CODEOWNERS`. |
| pre-merge, post-merge, QA | The three CI stages: before merging, after merging, and before a release. |

## Rules, suggestions and exceptions

Every layer below is written with the same parts, where they apply:

- **Code**: where the layer's code is.
- **Purpose**: why the layer exists and what it has to guarantee.
- **Rules**: the way merged code is written. Something is a rule only when
  breaking it costs performance, flexibility, isolation between models or
  correctness. Code follows a rule, or says why it does not: see below.
- **Suggestions**: recommended, not required. How code is organized, which file
  it is in and what it is called mostly belong here, and are decided by the
  author, the agent and the model owner. Code that does not follow a suggestion
  needs no comment and no explanation.
- **Allowed exceptions**: cases where code may break a rule. They are the ones
  seen so far, not a closed list.
- **Not an exception**: cases that can be taken for an allowed exception and are
  not one. They break the rule.

Where the rules say nothing, the author, the agent and the model owner decide.

Code that breaks a rule is handled in one of three ways:

- It is a case listed under "Allowed exceptions". Then it is allowed as it is.
  Where the listed case asks for a comment, that comment is part of the
  exception.
- An automated check would fail on it. Then it is an entry with its reason in a
  table in the test file that makes the check. The test fails when an entry is
  no longer needed. Three such tables exist, all in
  `tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py`:
  `_WAIVED_ACCURACY_TARGETS` for ModelCores without accuracy tests,
  `_NO_CI_STAGE` for unit tests that no CI stage can run, and
  `_CONFINED_DYNAMIC_IMPORTS` for dynamic imports that CI test selection cannot
  read but that stay inside one ModelCore.
- Anything else is named in the pull request description, with the reason. The
  model owner decides.

Suggestion: mark a deliberate choice in the code where a later reader could take
it for a mistake and undo it. The comment says why, and it starts with a fixed
prefix, so that one search finds these places:

```python
# MV2-EXCEPTION(<layer>): <why the code is written this way>
```

`<layer>` is one of `routing`, `modelcore`, `target`, `op`, `kernel`,
`unit-test` and `accuracy-test`. Mark the places that matter, not every
exception. A mark without a reason says nothing.

Two things are never allowed:

- A regression in accuracy or acceptance length, that is, a failing accuracy
  test: a result below the registered reference, or an acceptance length below
  the registered threshold.
- Importing code from a sibling ModelCore or from another family, or loading it
  by file path. CI selects tests by directory and by import, so the tests of the
  code that uses it would not run when it changes.
  `test_only_routing_reaches_into_targets` and
  `test_families_do_not_reach_each_other` fail on such an import. They read
  import statements, `import_module` and `__import__` calls and `#include`
  lines, so a load by file path is not caught by them and has to be caught in
  review.

## What is decided, where and when

Each choice between a deployment and a kernel has one place and one time:

| When | Where | What is decided | By what |
|---|---|---|---|
| Before any weight is loaded | Routing | Which ModelCore serves the deployment, or that none does | The deployment |
| At load, including the engine's warmup | ModelCore | Which kernels are used, what each switch is set to, tuned tactics, buffer sizes, and the boundaries the steps apply | Configuration, hardware and environment variables |
| On each step, before the Target's `forward` | ModelCore | Which Target runs the step | The kind of step and its token count, against a boundary fixed at load |
| On each step, in `forward` and the functions it calls | Target | What the step computes, and which of several op sequences computes a part of the model | Model structure and the step's input; for an op sequence, the token count against a boundary fixed at load |
| On each op call | Op | Which of several kernels runs | The input shape, against a boundary fixed at load |

After load, a step only applies what load fixed.

## Routing

**Code.** `_router_index.py` and `models/<family>/routing.py`.

**Purpose.** Before any weight is loaded, routing settles which ModelCore serves
the deployment. For a deployment that no ModelCore serves, the outcome is
explicit: Modeling V1 under `auto`, an error with the reason under `require`. The
user does not meet the problem halfway through loading or while serving.

**Rules**

- Routing declines, before any weight is loaded, a deployment that the
  ModelCore cannot serve, and the refusal names the requirement. That covers
  what the ModelCore's kernels are written for, such as the GPU architecture,
  the parallel layout, the engine options fixed at load and the checkpoint
  values the kernels assume, and every condition that its constructor or
  `post_load_weights` would otherwise assert. Whether the checkpoint is
  consistent in itself is not checked at routing. The README's Routing section
  asks for the same.
- A deployment that a ModelCore could serve only through a slow path is declined
  too.

**Suggestions**

- Keep `routing.py` thin: it holds the checks the whole family shares, and the
  checks that concern one ModelCore live in that ModelCore's own code.

**Allowed exceptions**

- Some conditions are known only after the weights are read, such as the shape
  of a tensor in the checkpoint. They can be checked at load and raise an error
  with the reason. At that point there is no way back to Modeling V1, so keep
  such checks few. Raise an exception that carries the reason, not a bare
  `assert`.

**Not an exception**

- Falling back to a slow path with only a log line. The user does not know that
  the slow path is in use, which defeats the purpose of this layer.

## ModelCore

**Code.** `models/<family>/<model_core>/`, usually `modeling.py` and `weights.py`.

**Purpose.** A ModelCore is one complete model implementation and the unit of
isolation: a change to one ModelCore does not affect another. Every choice is
made at load, and each step only computes. The code a step runs is therefore
known in advance, and a performance test takes the same path as serving.

**Rules**

- What load decides does not change afterwards: which kernels the ModelCore
  uses, what each switch is set to, and the boundaries by which a step picks
  among kernels or op sequences, such as the number of tokens up to which one
  kernel is used. Which kernel a call runs is then picked at that call, by its
  input against such a boundary. A boundary is a constant, or the ModelCore
  fixes it at load and passes it on as an argument. A choice made during the
  engine's warmup, by the engine or by the ModelCore, such as an autotuned
  tactic or a buffer sized at the warmup's first step, counts as made at load.
- The code that runs on every step, which is the per-step functions of the
  ModelCore and the Targets with the functions they call, does not read
  environment variables, does not test whether a kernel exists, and has no mode
  flag that is rewritten on every step.
- An environment-variable switch that stays in merged code has an explicit
  comment where it is defined that says three things: why it exists, whether it
  is on or off by default, and when to turn it on (for a switch that is on by
  default, when to turn it off). When switches are registered in one table, the
  three things can be in the table entry instead. Whether a switch stays is the
  model owner's decision. A switch that does not stay is deleted together with
  the old path it guards and that path's tests.
- A ModelCore does not import code from a sibling ModelCore or from another
  family. Code that several ModelCores need lives in the family directory.
- A ModelCore computes the model with its own ops and kernels. It does not
  import, subclass or call Modeling V1 model code: model classes, layers,
  attention backends and fused MoE modules such as `ConfigurableMoE`. The rest
  of TensorRT-LLM can be used: the interfaces and base classes through which
  the engine runs the model, types, sampling and logits processing, and code
  that Modeling V1 and V2 both use and that holds no model of its own, such as
  kernel launchers, weight-packing helpers and the multimodal base. The README's
  [Modeling V1 code](README.md#modeling-v1-code) section names the directories
  and classes on both sides. This holds in every part of the ModelCore,
  including weight loading and the paths for shapes a fast path does not cover.
  A change to Modeling V1 then does not change what the ModelCore computes.

**Suggestions**

- Whether code that is identical in several ModelCores moves to the family's
  shared part is the model owner's decision. It weighs code reuse against
  optimizing each ModelCore on its own. Code that has nothing to do with
  performance, such as reading the checkpoint, parsing the configuration and
  validation, can usually be shared.

**Allowed exceptions**

- A value that is known only at a first use that can come after the warmup,
  such as a buffer sized by the first token count seen, can be fixed and stored at
  first use and stay unchanged after that.

**Not an exception**

- A flag that is rewritten on every step.
- An environment-variable switch without the comment.

## Target

**Code.** The Target classes of a ModelCore, such as `PrefillTarget` and `DecodeTarget`.

**Purpose.** The whole computation of one kind of step is in one place, written
in execution order. A person or an agent who reads `forward` and the functions
it calls knows which kernels the step runs, and can find what to fuse or replace.
Optimizing one kind of step does not affect another.

**Rules**

- One Target per kind of step. Prefill and decode are the usual two. A ModelCore
  can divide further, for example a second decode Target for larger token counts.
- `forward` calls the step's ops from top to bottom in execution order. It can
  call them through functions that group the ops of one part of the model, such
  as attention or MoE. Such a function calls its ops in execution order too.
  This holds for every forward entry of a Target, such as `forward` and an
  `mtp_forward` used with MTP.
- An `if` in `forward`, or in a function it calls, decides what the step
  computes: by model structure, such as the layer index or whether MTP is
  present, or by the step's input, such as the attention metadata or the token
  count. It can also decide which of several op sequences computes a part of the
  model: by the token count, at a boundary fixed at load, with each sequence
  written out in execution order. It does not decide which kernel performs one
  computation: that is picked in the op or was fixed at load.
- A CUDA graph replays `forward` without running its Python, so an `if` in
  `forward` is evaluated once, at capture, and holds for every step replayed
  from that capture. Values of the step that are known only on the host, such as
  its token count, are read before `forward`.
- A branch on how the engine runs the step, such as whether it is being captured
  into a CUDA graph or compiled, is fixed for each capture. It can change how
  the step's kernels are launched or keep one-time work out of the capture.
  Picking a different kernel this way is a kernel choice like any other: it is
  made in the op or at load.
- There are no branches that can never run.

**Suggestions**

- When several Targets have identical parts, whether they share that code or
  each keep their own is the model owner's decision. It weighs code reuse
  against optimizing each kind of step on its own.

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

**Code.** Subclasses of `OpWrapper`. They usually live in `ops/` of a family or
a ModelCore, and in `catalog/`.

**Purpose.** Ops and kernels serve performance: they are the code that `forward`
runs step after step, and the code that gets replaced, fused and tuned. The op
layer does two things for these kernels. First, every kernel call has an
explicit contract: what it computes, which inputs it must not get, and which
input configurations it was verified on. When a kernel is replaced or fused,
what has to change is then clear. Second, every kernel has a reference written
in plain PyTorch, so each kernel can be checked numerically on its own. An
accuracy test of the whole model does not detect small numerical errors, so the
numerical check is made at this layer.

**Rules**

- A kernel that `forward` runs is called only through an op, a subclass of
  `OpWrapper`. An op has no state. Weights and configuration are passed as
  arguments. Plain PyTorch operations, such as a residual add, a reshape or
  `F.linear`, are not kernels in this sense: `forward` calls them directly.
- A helper that runs once, at load, does not have to be an op, even when it is
  written in Triton or CuTe DSL. It then has no comparison with a reference;
  for code that runs once, that is not worth an op.
- Kernels that the engine's own components run when a ModelCore calls them, such
  as the logits head, sampling and the engine's speculative-decoding workers, are
  not the ModelCore's kernels and need no op.
- Every op has three things: `reference`, a reference implementation in plain
  PyTorch that runs; `CELLS`, the input configurations it is verified on, each
  with the reason it is there; and a test that runs the op on its `CELLS` and
  compares the result with `reference`.
- An op that takes quantized weights handles one weight quantization format,
  such as FP8 or NVFP4.
- When one of several kernels is picked by the input shape, the choice is
  written in the op.
- When a kernel accepts some inputs and computes a wrong result for them, the op
  rejects those inputs in `is_valid`.

**Suggestions**

- Keep an op to one kernel call. A fused kernel, which computes in one launch
  what several kernels would, is one kernel, so it is one op. When each kernel
  has its own op, each has its own reference and test, and `forward` shows
  every kernel the step runs. Kernels that always run together as one unit of
  the model, such as those of one MoE layer, can share one op. That is the model
  owner's decision.
- Keep an op file thin: it holds the `OpWrapper` subclass, and the kernel it
  calls is written elsewhere: CuTe DSL and Triton kernels in `kernels/`,
  C++/CUDA kernels in `csrc/`.

**Allowed exceptions**

- When `reference` needs data the op cannot get, the reference can live in the
  test, and the op says where it is:

  ```python
  def reference(self, *args, **kwargs):
      raise NotImplementedError("the test builds the fp32 reference from the dequantized weight")
  ```

**Not an exception**

- An op that has a reference neither in the op nor in its test. It cannot be
  checked numerically.
- An op that handles several quantization formats through a parameter.

## Kernel

**Code.** The GPU code that ops call. CuTe DSL and Triton code usually lives in
`kernels/` of a family or a ModelCore. C++/CUDA code lives in `csrc/` of a
family or a ModelCore.

**Purpose.** Performance comes mostly from kernels, so a kernel can be written
for one deployment, or copied for one deployment and then changed. What has to
be avoided is an unexplained copy: the original changes, and nobody knows that a
second copy needs the same change. When identical code exists once, one change
reaches every ModelCore that uses it, and its test is written once.

**Rules**

- Two kernel or op files in one family whose code is identical, or differs in
  one parameter only, are merged into one. Differing in one parameter means the
  code is the same except for one constant, such as a size. In that case add a
  parameter, or pick by shape in the op. When two files are compared, only the
  code counts, not the comments.
- C++/CUDA code that belongs to a model lives in the `csrc/` of its family or
  ModelCore, not in `cpp/tensorrt_llm/kernels/` or `cpp/tensorrt_llm/thop/`.

**Suggestions**

- Where a kernel or an op lives is decided by the author or the agent, by whom
  it serves: in the ModelCore directory when only that ModelCore uses it, and in
  the family directory, imported by the ModelCores, when several of them use it.
- An op that several families use, and that calls a shared TensorRT-LLM kernel,
  goes in `catalog/`. Add to `catalog/` with care: every family shares it, so a
  change there affects every model.
- When an existing kernel or op needs a change, the author or the agent decides
  whether to change it in place or to make a dedicated copy. When several
  families need the same kernel written for a model, each family keeps its own
  copy, because families cannot import each other.
- A copy that was changed after copying should say at the top of the file, in a
  sentence or two, why it is separate.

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

- Identical copies that cannot simply move to the family, for example because
  the file keeps state of its own ModelCore in module-level variables, or
  imports a file from its own directory that differs between the ModelCores. Op
  files are treated the same way.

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

## Unit tests

**Code.** `tests/unittest/_torch/modeling_v2/`.

**Purpose.** Unit tests prove that every op computes the right result on its
`CELLS`, and they notice when the result changes after a kernel or the hardware
is replaced. Op tests occupy a GPU, so they test this one thing.

**Rules**

- A test file lives in the directory that mirrors its code, and it is listed in
  a `test-db` list. Inside the test directory of a ModelCore, the tests can be
  organized freely. `test_unit_test_directories_mirror_source` checks the
  directories of family code, and `test_every_test_is_in_a_test_list` checks
  the lists.
- Every op has one reference test, which compares the op's result with
  `reference` on the op's `CELLS`. Do not write one test function per dtype or
  per shape.
- Do not test implementation details that do not change the result, such as the
  number of kernel launches, whether an internal cache was hit, or which tiling
  was used.
- A test does not assert on source text. Such a test fails when the code is
  written another way, and it can pass when the behavior is wrong.
- Test an input check only when leaving it out would let the op compute a wrong
  result silently or make the kernel fault.
- A ModelCore has at most one CUDA graph test for each part that is captured on
  its own, such as the decoder step or an encoder tower: capture it as a CUDA
  graph, replay it on new inputs, and compare with the result without the
  graph. Do not write one per op.
- CPU tests that are not op tests, such as routing tests, need nothing beyond the
  directory and the test list.
- The test of an op that a family shares exists once, at family level. When an
  op moves to the family, its test moves with it. Test files are not copied.

**Suggestions**

- Whether a unit test runs pre-merge or post-merge is the model owner's
  decision. It weighs what the test can catch, how much GPU time it takes and
  how often the code changes.

**Allowed exceptions**

- A test of behavior that does not belong to one op, such as communication
  between ranks.
- A test that work is skipped or done only once, when that is the feature under
  test, such as an encoder that is not called on a text-only step.
- A test that needs hardware no CI stage provides, such as the reference test of
  an op that runs on several ranks. The test is still written and calls the op.
  Register it in `_NO_CI_STAGE` with the hardware it waits for.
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
- An accuracy test loads the model with `modeling_v2="require"`, so that it
  cannot test Modeling V1 without an error. The README asks for the same.
- A test loads the model once per deployment and verifies as many features as
  possible in that one load: GSM8K, acceptance length, long context and other
  checks run one after another.
- Every feature to verify is covered by at least one deployment. A feature is
  one way the model is used, such as speculative decoding or long context. Each
  modality a model accepts is a feature: image, video and audio input are three
  features. Combinations of features do not all have to be tested. Parallel
  layouts and GPU architectures are not features: the case of each ModelCore
  covers its own. For a ModelCore that serves several, which of them get a case
  is the model owner's decision.
- A case is listed in one stage only.

**Suggestions**

- Cover the features with few deployments: a feature that an existing deployment
  can verify joins it. Whether a feature gets a deployment of its own is the
  model owner's decision.
- Whether a case runs pre-merge, post-merge or in QA is the model owner's
  decision. It weighs what the case can catch, how much GPU time it takes and how
  often the code changes.
- The acceptance-length threshold is set by the model owner. The existing
  practice registers it in
  `tests/integration/defs/accuracy/references/acceptance_length.yaml`, and the
  test reads it with `assert_acceptance_length`.

**Allowed exceptions**

- The same case runs in a second stage because the hardware differs. The comment
  goes on that line of the CI list.

  ```yaml
  # MV2-EXCEPTION(accuracy-test): post-merge already runs this case; this QA entry runs it on sm_107
  ```

- A ModelCore whose deployments no CI stage can start is registered in
  `_WAIVED_ACCURACY_TARGETS` with the reason.
