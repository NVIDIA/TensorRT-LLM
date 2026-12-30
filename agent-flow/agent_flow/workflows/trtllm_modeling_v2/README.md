<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# trtllm-modeling-v2

This workflow onboards a Hugging Face checkpoint to TensorRT-LLM Modeling V2. Your coding agent
writes the ModelCore. The workflow writes the task file, generates the accuracy test and verifies
the committed ModelCore on GPUs.

## Quick start

Start your coding agent, for example Claude Code or Codex, in a TensorRT-LLM checkout. Give it a
prompt like this one:

```text
Onboard <checkpoint> to Modeling V2 with trtllm-modeling-v2.
GPUs: <type and count>. Parallel layouts: <for example tp1, tep8>. Workload: <isl, osl, concurrency>.
Features: <features, or "text core only">. Accuracy: <benchmark and reference score>.
Report the accepted commit, the scores and anything not done.
```

The agent reads this README and the guides and skills that it needs. It confirms the facts of the
task from the checkpoint and the checkout. It asks you only about what it cannot confirm. Then it
does the steps below and reports the result.

The onboarding is done when `accept` exits with 0 and `journal.md` shows `delivered`.

## Requirements

- The agent-flow CLI. `pip install -e /path/to/agent-flow` installs the `trtllm-modeling-v2`
  command.
- A TensorRT-LLM checkout with a matching native build.
- The checkpoint, the benchmark dataset (offline), and a reference score for these weights in
  `tests/integration/defs/accuracy/references/`.

## Terms

- **ModelCore**: the new model directory,
  `tensorrt_llm/_torch/modeling_v2/models/<family>/<model_core>/`.
- **Feature**: `core` (the base model), or a feature that the task adds, such as `mtp` or
  `multimodal`.
- **Layout**: a parallel layout, such as `tp1`, `tep8` or `dep16`. The task lists them under
  `members`.
- **Check**: one test of a feature at a layout, written `<feature>:<test>@<layout>`. The task
  compiles to a contract of required checks.

## Steps

The coding agent does these steps. It writes the code itself, or it starts the flow's planner and
worker agents for parallel work or disaggregated serving. The checks are the same.

### 1. Write the task

```bash
trtllm-modeling-v2 intake derive --checkpoint "$CHECKPOINT" --repo "$REPO" \
    --goal "arch=sm_100 tp1 text_only -spec" --out "$RUN/intake"
TASK="$RUN/intake/task.derived.yaml"
```

On a cluster with a `site.yaml`, use `--site` instead of `--repo`. The result is a draft. Answer
the open questions in `derive.report.md`. Then set the interpreter, `TMPDIR`, the workload and the
reference row. Put all layouts of the ModelCore in one task.

### 2. Implement the ModelCore

Name the directory `models/<family>/<checkpoint_segment>__<arch>__<parallel>`. Do not import
Modeling V1 model code. Load the model with `modeling_v2="require"` in tests.

When a family already routes the architecture, start from its closest ModelCore:

1. Choose the sibling with the same attention kind, MoE routing, quantization and layout.
2. Diff the new checkpoint against it: dimensions, weight keys, quantization and sharding.
3. Copy its structure and fast kernel paths into the new directory. Derive every value from the
   new checkpoint.
4. Reuse family and catalog operations. Do not import the sibling or change its files.
5. Add a branch to the `route` of the family that returns the new ModelCore. Add mirrored unit
   tests.

For a new family, add `models/<family>/routing.py` with `@routes("<Architecture>")`.
Set `has_builtin=False` on `@routes` if the architecture has no built-in implementation.
Import the routing module in `models/__init__.py` so the decorator registers the route:

```python
from .gpt_oss import routing as gpt_oss_routing  # noqa: F401
```

Replace `gpt_oss` with the new family name in both places.

### 3. Generate the e2e test

```bash
trtllm-modeling-v2 intake e2e --task "$TASK"
```

If the task runs a dataset check, this writes `test_e2e.py` and `e2e_cases.yaml` into
`tests/integration/defs/accuracy/modeling_v2/<family>/<model_core>/`. Do not edit them by hand.
Run the command again after each change to the task.

If the task runs no dataset checks, the command writes neither file. For a task that
requires a CI test, specify existing pytest nodes in `verification.<feature>.e2e.pytest`
instead. Check that a test list selects at least one node per feature.

### 4. Test on GPUs before you commit

`accept` measures only committed code, and a full benchmark can take an hour or more. Use `gate`
to find problems early. It runs one check of the task on the checkout as it is, with the same
environment and launch settings as `accept`:

```bash
trtllm-modeling-v2 gate e2e --task "$TASK" --unit core --member tp1 \
    --tree "$REPO" --datasets generate --workdir "$RUN/gate"
```

This command loads the model at `tp1`, sends the boot prompts and requires a non-empty answer to
each. It also confirms that each rank loaded the new ModelCore. It usually takes a few minutes.
It prints the verdict and exits with 0 on a pass.

- Add the benchmark with `--datasets generate,gsm8k`, or remove `--datasets` to run the whole
  case.
- Select another feature with `--unit` and another layout with `--member`.

Repeat until the checks that you need pass. A `gate` result is for debugging only. Delivery needs
`accept`.

### 5. Commit and accept

Register generated cases by case ID (`.../test_e2e.py::TestModelingV2<Cls>::test_e2e[<case-id>]`)
in `tests/integration/test_lists/test-db/`. For accuracy cases that run on the QA schedule
instead, use an explicit test selector in `tests/integration/test_lists/qa/`.
Commit the code, tests and any generated files with `git commit -s`. Then run `accept` on the clean checkout:

```bash
trtllm-modeling-v2 accept --task "$TASK" --workspace "$RUN/accept-1"
```

`accept` measures each required check once, on a snapshot of HEAD. It confirms that each rank
loaded the new ModelCore. Then it runs the delivery checks: routing, test registration, commit
sign-off and the delivered tests at HEAD. It starts no agent. If a check fails, fix the code,
commit and run `accept` again in a new workspace.

## Where GPU jobs run

`environment.kind` in the task sets where GPU jobs run. `local` runs them on the host where you
run the command. `session_spool` runs them on cluster nodes through compute sessions.

A compute session is a process on a GPU node that runs the spool scheduler of the flow. Start
sessions in the way that your cluster starts work. Write the entry script of each session with:

```bash
trtllm-modeling-v2 session render --task "$TASK" --name <session>
```

Keep the sessions running while the run needs them.

### Anything wider than one node

A layout wider than `environment.gpus_per_node`, such as `dep16` on 4-GPU nodes, runs as one
engine across nodes:

1. Define a `gates` session with `nodes: N`.
2. Set `environment.step_args` to the `srun` container options of your site.
3. Run `session render`. It also writes `session_lead.sh` and `session_env.sh`.
4. Start the entry script on each node.
5. Run `session_lead.sh` once on the batch host, outside the container.

The flow starts these jobs as Slurm steps (`srun --overlap --mpi=pmix`). Paths must be the same
inside and outside the container. `TMPDIR` must allow running files, because Triton loads its
compiled kernels from `$TMPDIR/triton-cache`.

## Guides and skills

| Read | When |
|---|---|
| [Intake](spec/INTAKE.md) and [task.example.yaml](task.example.yaml) | You write the task file. |
| [Modeling V2 README](../../../../tensorrt_llm/_torch/modeling_v2/README.md) | Always: families, ModelCores, routing and test locations |
| [Native build guide](../../../../cpp/tensorrt_llm/modeling_v2/README.md) | You change C++ or CUDA code. |
| [`trtllm-modeling-v2-entry`](agents/skills/trtllm-modeling-v2-entry/SKILL.md) | You add, change or certify an `OpWrapper`. |
| [`trtllm-modeling-v2-features`](agents/skills/trtllm-modeling-v2-features/SKILL.md) | You implement or debug a runtime feature. |

## Code map

| Location | Contents |
|---|---|
| [`cli.py`](cli.py) | The `trtllm-modeling-v2` command and its subcommands |
| [`spec/`](spec/) | Task schema, task derivation and the intake guide |
| [`run/`](run/) | `accept`, the planner loop, preflight, the contract, snapshots and the journal |
| [`checks/`](checks/) | Gates, scoring, delivery checks and the programs that run on GPUs |
| [`infra/`](infra/) | Job execution, compute sessions, multi-node steps, monitoring and Git |
| [`agents/`](agents/) | Agent roles, prompts and the packaged skills |

The tests are in `agent-flow/tests/workflows/trtllm_modeling_v2/`. They need no GPU.
