---
name: modeling-v2-code-rules
description: Use when a TensorRT-LLM Modeling V2 pull request is being cleaned up for merge or reviewed. Covers checking code under tensorrt_llm/_torch/modeling_v2/ (routing, ModelCore, Target, ops, kernels) and its unit and accuracy tests against tensorrt_llm/_torch/modeling_v2/CODE_RULES.md, deciding whether something is a rule, a suggestion or an exception, writing MV2-EXCEPTION comments, and writing the pull request description. Do not use while Modeling V2 code is still being written or its performance explored. The rules do not apply before the clean-up.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

# Modeling V2 code rules

The rules are in `tensorrt_llm/_torch/modeling_v2/CODE_RULES.md`. This skill
does not repeat them. It says when they apply, what has to be true at the end,
and how to find the places to look at. Read `CODE_RULES.md` in full first; it is
short. Where this skill and that file disagree, the file wins.

## When to use it

- A Modeling V2 pull request is being cleaned up for merging, or reviewed.
- Not earlier. While code is being written and its performance explored, nothing
  in the rules restricts it: copying code and adding switches is fine. If the
  work is still at that stage, say so and do not apply the rules.

## Goal

At merge, every rule in `CODE_RULES.md` holds for the code the pull request
adds or changes, or the place that breaks a rule carries an `MV2-EXCEPTION`
comment that says which purpose it serves and why the rule does not fit there.
The clean-up changes neither what the model computes nor how fast it runs.

## What has to be true at the end

1. Each layer the pull request touches was checked against the rules of that
   layer. Every place that breaks a rule is fixed, or is an exception with its
   comment, or is registered in the table of the check that would fail.
2. Suggestions were left to the author and the model owner. Point them out when
   useful. Do not change code only to follow a suggestion, and do not report code
   that ignores a suggestion as a defect.
3. The pull request description says what the last section of this skill lists.
4. The tests that the author and the model owner chose pass after the clean-up,
   with no regression in accuracy or acceptance length. The rules do not say
   which tests to run. If nobody has said, ask.

## Bounds

- Stay inside the pull request. Code that was on `main` before the rules existed
  is not covered by them. Do not rewrite it in passing.
- A clean-up that changes what a step runs, such as which kernel is picked, a
  Target's `forward` or how weights are packed, has to be validated again in the
  way the model owner decides. Say so before making such a change.
- Only the "Rules" bind. Function names, file names and layouts that appear in
  examples are not requirements. Do not add a function, a file or a table
  because an example has one.
- Write `MV2-EXCEPTION` only where a rule is broken. Code that does not follow a
  suggestion is not an exception, and neither is a kernel copy that was changed
  in more than one parameter.
- Do not delete a test because of its name. Read what it compares first.

## Finding the places to look at

`scripts/mv2_rules_check.py` reads the source tree and prints candidates. It
imports and runs nothing from the tree, and it needs no GPU.

```bash
python3 .agents/skills/modeling-v2-code-rules/scripts/mv2_rules_check.py --repo . --family <family>
```

Without `--family` it reads every family and the catalog. `--check <name>` runs
one check and can be repeated. `--json` prints one list.

| Check | Rule it serves | A finding means | What it cannot tell |
|---|---|---|---|
| `ops` | Op: reference, `CELLS` and a test | An op class has no `CELLS` or no `reference`, its `reference` only raises, or no test names the op's file together with `CELLS` | Whether the test builds the reference itself, which is allowed |
| `copies` | Kernel: identical code exists once in a family | Two kernel or op files of a family have the same code, comments aside | Files that differ in one parameter; whether a copy has a reason to stay |
| `test-copies` | Unit tests: test files are not copied | Two test files of a family are byte-identical | Copies that differ in a name |
| `sampled-cells` | Unit tests: the test runs all `CELLS` | A test file slices `CELLS` or passes it to a sampling helper | Whether the remaining entries run elsewhere |
| `targets` | Target: one Target per kind of step | A ModelCore has no class named `*Target`, or a Target's `forward` does little besides calling another `forward` | Whether a `forward` that passes this check is written in execution order |
| `step-env` | ModelCore: per-step code reads no environment variable | `os.environ` or `os.getenv` inside a Target or inside a function named `forward` or `mtp_forward` | Reads that happen in a function the step calls |
| `accuracy` | Accuracy tests: a case is listed in one stage | A case that several lists name. It also prints test functions that no list selects: no rule forbids them, but they never run in CI | Whether those lists are the same stage or different hardware |

Every finding is a candidate. Read the code before changing it:

- A short Target is not necessarily a shell, and a long one is not necessarily
  wrong. Read what `forward` calls.
- A test's name does not say what it tests. A test called "bitwise" can be the
  op's only numerical test, and "replay" or "cache" in a name can refer to model
  state rather than to CUDA graphs or implementation details.
- Reading an environment variable is not the same as defining a switch.
  TensorRT-LLM's own variables read at routing or in a constructor are fine.
- A function that builds or precompiles kernels at load does not call a kernel
  outside an op.
- Identical files can have a reason to stay where they are. `CODE_RULES.md`
  lists the ones seen so far under Kernel.

The script does not cover these rules. They need reading:

- Routing: whether every requirement of the constructor and `post_load_weights`
  is checked at routing, and whether a slow path is taken silently.
- ModelCore: mode flags rewritten on every step, kernel-existence tests in
  per-step code, and the three-part comment on each switch that stays.
- Target: whether `forward` and the modules call ops in execution order, whether
  an `if` picks a kernel, and branches that cannot run.
- Op: one kernel call and one quantization format per op, `is_valid`, and
  orchestration wrapped as an op.
- Unit tests: tests of implementation details, input checks that need no test,
  and the CUDA graph test of the ModelCore.
- Accuracy tests: `modeling_v2="require"`, one load per deployment, and whether
  every feature is covered.

## Exceptions

An exception needs both parts: it serves the purpose of its layer, and a comment
at that place says so.

```python
# MV2-EXCEPTION(<layer>): <which purpose it serves; why the rule does not fit here>
```

Where an automated check would fail, the exception goes into the table of that
check instead, with its reason. `CODE_RULES.md` names the two tables. Find every
exception of a pull request with one search for `MV2-EXCEPTION`.

## Pull request description

The description of a Modeling V2 pull request says:

- Which deployment the code serves, how much faster it is, and compared with
  what: Modeling V1, or the ModelCore before the change.
- What was verified, and the results.
- For a new ModelCore: how it differs from the closest existing ModelCore. When
  only names, sizes or the layout differ, why it is not a load-time parameter of
  that ModelCore.
- Which kernels or ops were copied, from where, and why each copy is separate.
- Every `MV2-EXCEPTION` in the pull request.
- Which accuracy case covers each feature, and which features are left
  uncovered on purpose, with the reason.
- How many test functions were added, how many GPU-minutes each CI stage gains
  (GPU count times timeout), and why each accuracy case is in its stage.

## Examples

`references/examples.md` shows, layer by layer, code that meets a rule and
patterns that do not. Read the section of a layer only when a rule of that layer
is unclear. The examples illustrate the rules; they are not templates.
