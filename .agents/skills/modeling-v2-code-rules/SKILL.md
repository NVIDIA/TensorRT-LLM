---
name: modeling-v2-code-rules
description: Use when a TensorRT-LLM Modeling V2 pull request is being cleaned up for merge or reviewed. Covers checking code under tensorrt_llm/_torch/modeling_v2/ (routing, ModelCore, Target, ops, kernels) and its unit and accuracy tests against tensorrt_llm/_torch/modeling_v2/CODE_RULES.md, deciding whether something is a rule, a suggestion or an exception, writing MV2-EXCEPTION comments, and writing the pull request description. Do not use while Modeling V2 code is still being written or its performance explored. The rules do not apply before the clean-up.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

# Modeling V2 code rules

The rules are in `tensorrt_llm/_torch/modeling_v2/CODE_RULES.md`. This skill
does not repeat them. It says when they apply and what has to be true at the
end. Read `CODE_RULES.md` in full first. Where this skill and that file
disagree, the file wins.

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
adds or changes, or the place that breaks a rule carries an `MV2-EXCEPTION`
comment that says which purpose it serves and why the rule does not fit there.
The clean-up changes neither what the model computes nor which deployments run
on Modeling V2. Its speed is information for the description, given when it was
measured. Declining at routing a deployment that
used to fail later, at load or in its first step, is intended.

## What has to be true at the end

1. Each layer the pull request touches was checked against the rules of that
   layer. Every place that breaks a rule is fixed, or is an exception with its
   comment, or is registered in the table of the check that would fail.
2. Suggestions were left to the author and the model owner. Point them out when
   useful. Do not change code only to follow a suggestion, and do not report code
   that ignores a suggestion as a defect.
3. The pull request description says what the "Pull request description" section
   below lists.
4. The tests that the author and the model owner chose pass after the clean-up,
   with no regression in accuracy or acceptance length. The rules do not say
   which tests to run. If nobody has said, ask.

## Bounds

- Stay inside the pull request. Code that was on the target branch before the
  rules existed is not covered by them. Do not rewrite it in passing. When the pull request
  sets out to clean up such code, the parts its description names are in scope,
  and only those.
- A clean-up that changes what a step runs, such as which kernel is picked, a
  Target's `forward` or how weights are packed, has to be validated again in the
  way the model owner decides. Say so before making such a change.
- Only the "Rules" bind. Function names, file names and layouts that appear in
  examples are not requirements. Do not add a function, a file or a table
  because an example has one.
- Write `MV2-EXCEPTION` only where a rule is broken. Code that does not follow a
  suggestion is not an exception, and neither is a kernel copy that was changed
  in more than one parameter.
- Judge code by what it does, not by a name, a length or a text pattern. Read
  the code and its tests before deciding that something breaks a rule, and
  before deleting or rewriting it.

## Exceptions

An exception needs both parts: it serves the purpose of its layer, and a comment
at that place says so.

```python
# MV2-EXCEPTION(<layer>): <which purpose it serves; why the rule does not fit here>
```

Where an automated check would fail, the exception goes into the table of that
check instead, with its reason. `CODE_RULES.md` names the tables. A search for
`MV2-EXCEPTION` finds the exceptions in code; the entries a pull request adds to
the tables are in its diff.

## Pull request description

The description of a Modeling V2 pull request says the following. Leave out an
item that does not apply.

- Which deployment the code serves, how much faster it is, and compared with
  what: Modeling V1, or the ModelCore before the change. For a clean-up, the
  speed is information for readers, given when it was measured.
- What was verified, and the results.
- For a new ModelCore: how it differs from the closest existing ModelCore. When
  only names, sizes or the layout differ, why it is not a load-time parameter of
  that ModelCore.
- Which kernels or ops were copied, from where, and why each copy is separate.
- Every `MV2-EXCEPTION` in the pull request.
- For a pull request that cleans up code that predates the rules: which parts
  it brings in line, and which it leaves as they are.
- Which accuracy case covers each feature, and which features are left
  uncovered on purpose, with the reason.
- How many test functions were added, how many GPU-minutes each CI stage gains
  (GPU count times timeout), and why each accuracy case is in its stage.

## Examples

`references/examples.md` shows, layer by layer, code that meets a rule and
patterns that do not. Read the section of a layer only when a rule of that layer
is unclear. The examples illustrate the rules; they are not templates.
