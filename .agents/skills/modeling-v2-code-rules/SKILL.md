---
name: modeling-v2-code-rules
description: Use when a TensorRT-LLM Modeling V2 pull request is being cleaned up for merge or reviewed. Covers checking code under tensorrt_llm/_torch/modeling_v2/ (routing, ModelCore, Target, ops, kernels, multimodal composites), its unit and accuracy tests, and the user-facing support matrix (docs/source/models/supported-models.md and tensorrt_llm/usage/architecture_allowlist.py) against tensorrt_llm/_torch/modeling_v2/CODE_RULES.md, deciding whether something is a rule, a suggestion or an exception, and writing the pull request description. Do not use while Modeling V2 code is still being written or its performance explored. The rules do not apply before the clean-up.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

# Modeling V2 code rules

The rules are in `tensorrt_llm/_torch/modeling_v2/CODE_RULES.md`. This skill
does not repeat them. It says when they apply and what has to be true at the
end. Read `CODE_RULES.md` in full first. Where this skill and `CODE_RULES.md`
disagree, `CODE_RULES.md` wins.

How to find the code and the tests that a rule concerns, and how to judge
whether they need a change, is up to you. Follow the code as it is: families
and ModelCores are organized differently, and the rules leave that open.

## When to use it

- A Modeling V2 pull request is being cleaned up for merging, or reviewed.
- Not earlier. While code is being written and its performance explored, nothing
  in the rules restricts it: copying code and adding switches is fine. If the
  work is still at that stage, say so and do not apply the rules.

## Goal

At merge, every rule in `CODE_RULES.md` holds for the code the pull request
adds or changes. Where one does not, the place is an exception that
`CODE_RULES.md` lists, is an entry in the table of the check that would fail, or
is named in the pull request description with the reason, for the model owner
to decide.

The clean-up changes neither what the model computes nor which deployments run
on Modeling V2. When its speed was measured, the description gives the speed as
information. Declining at routing a deployment that used to fail later, at load
or in its first step, is intended.

## What has to be true at the end

1. Each layer the pull request touches was checked against the rules of that
   layer. Every place that breaks a rule is fixed, or is an exception the rules
   list, or is registered in the table of the check that would fail, or is named
   in the pull request description.
2. Suggestions were left to the author and the model owner. Point them out when
   useful. Do not change code only to follow a suggestion, and do not report code
   that ignores a suggestion as a defect.
3. Both the author and the reviewer confirmed that the
   [Support matrix](../../../tensorrt_llm/_torch/modeling_v2/CODE_RULES.md#support-matrix)
   rules were checked: `docs/source/models/supported-models.md` (and
   `tensorrt_llm/usage/architecture_allowlist.py` for new public architectures)
   was updated in step with any newly routed architecture, promoted side-branch
   model, or newly supported hardware, modality or matrix feature, or the pull
   request description states why no update applies.
4. The pull request description says what the "Pull request description" section
   below lists.
5. The tests that the author and the model owner chose pass after the clean-up,
   with no regression in accuracy or acceptance length. The rules do not say
   which tests to run. If nobody has said, ask.

## Bounds

- Stay inside the pull request. Code that was on the target branch before the
  rules existed is not covered by them. Do not rewrite it in passing. When the
  pull request sets out to clean up such code, the parts its description names
  are in scope, and only those.
- A clean-up that changes what a step runs, such as which kernel is picked, a
  Target's `forward` or how weights are packed, has to be validated again in the
  way the model owner decides. Say so before making such a change.
- Only the "Rules" bind. Function names, file names and layouts that appear in
  examples are not requirements. Do not add a function, a file or a table
  because an example has one.
- Fix a rule break when the code can follow the rule. Name it in the pull
  request description only when it has a reason to stay.
- An `MV2-EXCEPTION` comment is a note for readers, not a permission. Write one
  where a listed exception asks for a comment, such as a kernel copy that is
  kept separate, and where a later reader could take a deliberate choice for a
  mistake. Do not mark every exception. A comment does not make an unlisted rule
  break allowed. Code that does not follow a suggestion is not an exception, and
  neither is a kernel copy that was changed in more than one parameter.
- Judge code by what it does, not by a name, a length or a text pattern. Read
  the code and its tests before deciding that something breaks a rule, and
  before deleting or rewriting it.

## Exceptions

The exceptions that `CODE_RULES.md` lists are allowed as they are. A place that
breaks a rule in another way goes into the pull request description, with the
reason, and the model owner decides. Where an automated check would fail, the
exception goes into the table of that check, with its reason. `CODE_RULES.md`
names the tables; the entries a pull request adds are in its diff.

Marking is a suggestion. Where a later reader could take a deliberate choice for
a mistake and undo it, a comment says why:

```python
# MV2-EXCEPTION(<layer>): <why the code is written this way>
```

## Pull request description

The description of a Modeling V2 pull request says the following. Leave out an
item that does not apply.

- Which deployment the code serves, how much faster it is, and compared with
  what: Modeling V1, or the ModelCore before the change.
- What was verified, and the results.
- For a new ModelCore: how it differs from the closest existing ModelCore. When
  only names, sizes or the layout differ, why it is not a load-time parameter of
  that ModelCore.
- Which kernels or ops were copied, from where, and why each copy is separate.
- Every place where the code breaks a rule in a way the rules do not list, and
  why.
- For a pull request that cleans up code that predates the rules: which parts
  it brings in line, and which it leaves as they are.
- Which accuracy case covers each feature, and which features are left
  uncovered on purpose, with the reason.
- For a multimodal composite: which P0 multimodal features from
  `tensorrt_llm/_torch/modeling_v2/README.md#multimodal-targets` (flagged or
  unflagged) or decoder text-only fast paths, such as prefill CUDA graphs, are
  left off. Record each reason in the pull request description and in the
  composite's row in
  `tensorrt_llm/_torch/modeling_v2/README.md#multimodal-targets`.
- How many test functions were added, how many GPU-minutes each CI stage gains
  (GPU count times timeout), and why each accuracy case is in its stage.
- Support matrix status (for author and reviewer confirmation): which entries in
  `docs/source/models/supported-models.md` (and
  `tensorrt_llm/usage/architecture_allowlist.py`, if applicable) were updated, or
  why no support-matrix update is needed.

## Examples

`references/examples.md` shows, layer by layer, code that meets a rule and
patterns that do not. Read the section of a layer only when a rule of that layer
is unclear. The examples illustrate the rules; they are not templates.
