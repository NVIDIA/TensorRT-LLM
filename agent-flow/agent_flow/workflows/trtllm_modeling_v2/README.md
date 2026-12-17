<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# trtllm-modeling-v2

Onboard a Hugging Face checkpoint to TensorRT-LLM Modeling V2. For a new checkpoint in a
known family, your coding agent can implement the model directly; `accept` independently
tests the committed result, on one local GPU or across the nodes of running compute sessions.
Use the [graph workflow](#run-the-graph-workflow) when you want the flow to coordinate workers,
or need disaggregated serving. You choose the command. Performance tuning comes after delivery.

## From checkpoint to a verified model

Give the agent the checkpoint, a TensorRT-LLM checkout with a matching native build, the GPU
architecture, the requested workload and features, and an independent accuracy reference.
For example:

```text
Onboard <checkpoint> in <checkout> with trtllm-modeling-v2 on <GPUs, nodes, parallelism>.
Deliver the text core for <input/output lengths and concurrency>; no speculation or disaggregation.
Use <benchmark, reference row and evaluation recipe>. Get the core loading and scoring first.
Report the measured commit, score and threshold, delivered tests, elapsed time and anything unverified.
```

1. **Write the contract.** Follow [intake](spec/INTAKE.md), not the repository's
   [`modeling-v2-onboard-task`](../../../../.agents/skills/modeling-v2-onboard-task/SKILL.md)
   skill, which writes a different schema for `modeling-bringup`. Set `CHECKPOINT` and `REPO`
   to absolute paths, `RUN` to a new directory outside the checkout and `ARCH` to the GPU's
   compute capability (for example `sm_100`). With the [agent-flow CLI installed](../../../README.md#installation):

   ```bash
   trtllm-modeling-v2 intake derive --checkpoint "$CHECKPOINT" --repo "$REPO" \
       --goal "arch=$ARCH tp1 text_only -spec" --out "$RUN/intake"
   TASK="$RUN/intake/task.derived.yaml"
   ```

   This writes a draft, not a runnable environment. Read `derive.report.md` beside the YAML and
   resolve its open questions. Set the GPU host's `environment.python` and scratch paths as in
   [task.example.yaml](task.example.yaml). Make the dataset available offline. Set the requested
   workload and select the reference row for these weights (`accuracy.reference_yaml` and
   `accuracy.model_key`, with discriminators if needed). Score it with the same prompt format
   and few-shot examples as that reference (`accuracy.evaluator_kwargs`); a reference measured
   with another output budget or score filter needs a test of the tree
   ([intake, section 5](spec/INTAKE.md#5-tests-accuracy-and-boot)). A *unit* is core or a
   feature, a *member* is a deployment such as `tp1`, and a *variant* changes settings for a unit.
   List every member you will deliver in this one task, for example `tp1` and `tep8`. The
   generated e2e test (step 2) holds the cases of one task, so a second task for the same
   target replaces them. A member wider than a node needs compute sessions, and then every member
   runs through them (step 3).
2. **Implement and commit.** Start with `architectures` in `config.json`, the weight index and
   a matching [family router and ModelCore](../../../../tensorrt_llm/_torch/modeling_v2/README.md#adding-a-family-or-a-modelcore).
   For example, [GPT-OSS routing](../../../../tensorrt_llm/_torch/modeling_v2/models/gpt_oss/routing.py)
   selects a ModelCore; its [forward](../../../../tensorrt_llm/_torch/modeling_v2/models/gpt_oss/gpt_oss_120b__sm_10x__default/modeling.py)
   and [weight loader](../../../../tensorrt_llm/_torch/modeling_v2/models/gpt_oss/gpt_oss_120b__sm_10x__default/weights.py)
   show what to adapt. For this flow, the new directory under `models/<family>/` is
   `<checkpoint_segment>__<arch>__<parallel>`; do not copy the sibling's directory name.
   Verify dimensions, weight keys, sharding and routing against the new checkpoint. Reuse family
   code or adapt a sibling's fast path; do not import a sibling ModelCore or V1 model code. Add [mirrored tests](../../../../tensorrt_llm/_torch/modeling_v2/README.md#testing-and-validation)
   for the new code and test the model with `modeling_v2="require"` so fallback cannot pass.
   Write the target's e2e test from the task, as a graph run does before its first turn:

   ```bash
   trtllm-modeling-v2 intake e2e --task "$TASK"
   ```

   It writes `test_e2e.py` and `e2e_cases.yaml` under
   `tests/integration/defs/accuracy/modeling_v2/<family>/<target>/`, needs no GPU and commits
   nothing. Do not edit them by hand; write them again after changing the task.

   While you develop, run one check yourself on the GPU host. This runs the boot prompts of
   core's `e2e` test at `tp1` on the uncommitted checkout, usually in a few minutes:

   ```bash
   trtllm-modeling-v2 gate e2e --task "$TASK" --unit core --member tp1 \
       --tree "$REPO" --datasets generate --workdir "$RUN/gate"
   ```

   It uses the task's environment and launch settings and confirms which ModelCore each rank
   loaded. `--unit` and `--member` pick another check; `--datasets gsm8k` adds the benchmark.
   Without `--tree` it measures a snapshot of the committed HEAD. Its result is for debugging,
   not delivery.

   To register the
   target in CI, list its cases in `tests/integration/test_lists/test-db/` by case ID
   (`accuracy/modeling_v2/<family>/<target>/test_e2e.py::TestModelingV2<Cls>::test_e2e[<case-id>]`):
   choose a list with the hardware the case needs. A whole-file entry is allowed only for
   at most two cases. Commit the implementation, its tests and these files; keep the checkout clean.
   No inner planner is needed.
3. **Accept that commit.** On the GPU host run:

   ```bash
   trtllm-modeling-v2 accept --task "$TASK" --workspace "$RUN/accept-1"
   ```

   `accept` writes evidence, not model code. It runs the task's required checks on one local
   GPU, or through the task's compute sessions (`environment.kind: session_spool`), where a
   member wider than a node, such as `tep8` on two 4-GPU nodes, runs as one engine across the
   nodes of a running session. It uses the sessions that run and starts none, and it does not
   verify disaggregated serving. It needs a resolvable commit audit base
   (`commit_policy.base_ref` if needed) and an evidence directory outside the checkout. It
   refuses, before using a GPU, a HEAD whose
   generated e2e test is missing or differs from what the task gives. Leave HEAD, the native
   build, inputs and weights fixed. It checks what the rank actually imported, runs the required
   checks and delivered tests,
   and confirms the final tree. **Exit 0 and `delivered` in `journal.md` mean success.** The
   individual results are in `contract_status.jsonl`. A boot, a debug `gate --tree` run or a
   worker's report is not delivery. On `session_spool`, every job `accept` submits is recorded
   in the evidence directory before it is queued. If the process is lost (a dropped login, a
   rebooted host), run the same command again: it keeps the verdicts already recorded and waits
   for a recorded spool job that is still queued or running instead of submitting another. A job
   its session lost, a void measurement, or a record it cannot find in its spool is reported as
   unconfirmed and is never submitted again; decide yourself whether to start over in a new
   directory. A changed HEAD, commit audit base, build, check input or task also needs a
   new directory. Keep the original task and the workspace copy intact. For local model and
   dataset directories, acceptance compares file paths, sizes and timestamps, not every
   byte of the weights. Use immutable inputs throughout the run.
   A local process has no spool receipt. If interrupted, check that the previous process
   has stopped before starting a fresh local acceptance. Use the same flow version for
   the controller and watchers; formal jobs request `retry_on_loss=0`.

To validate the onboarding workflow itself, start from a checkout without this ModelCore. Time one
run from the initial request to the first passing core accuracy check and to `delivered`. Record
queue time, allocated GPU-hours and any human intervention separately. `accept` times only its own
checks, not the preceding implementation. An older workflow run is not the accuracy reference.

## Skills to use while coding

An external coding agent can read these files directly. Graph runs copy the two packaged skills
into the workspace for Claude Code and Codex. Neither skill is a prerequisite for assembling a
core from unchanged operations.

| When | What to read |
|---|---|
| Adding, modifying or certifying an `OpWrapper`, including an existing entry at a new shape, dtype or GPU architecture | [`trtllm-modeling-v2-entry`](agents/skills/trtllm-modeling-v2-entry/SKILL.md), the [`OpWrapper` contract](../../../../tensorrt_llm/_torch/modeling_v2/catalog/_op.py) and a same-category test. For native edits also use the [native build guide](../../../../cpp/tensorrt_llm/modeling_v2/README.md). |
| Implementing or debugging a runtime feature, or a result that changes only when it is enabled | [`trtllm-modeling-v2-features`](agents/skills/trtllm-modeling-v2-features/SKILL.md). Open just the [feature's section](agents/skills/trtllm-modeling-v2-features/references/features.md) for the engine code, tests and what they prove. Examples include KV reuse/dtype, chunked prefill, CUDA graphs, speculation, multimodal, EPLB and disaggregation. |
| Unsure which component owns a path | Start with the [Modeling V2 code layout](../../../../tensorrt_llm/_torch/modeling_v2/README.md#code-layout). The [codebase exploration skill](../../../../.claude/skills/trtllm-codebase-exploration/SKILL.md) can help trace a caller; a repository-wide survey is not required. |

## Run the graph workflow

Use the same [intake](spec/INTAKE.md) and a workspace separate from `accept`. For a cluster,
`intake derive --site <site.yaml>` takes the site's environment instead of `--repo`. Configure
`agents.defaults` for the graph roles (backend, model and reasoning effort); use `agents.roles`
only for overrides. Role settings are not inherited from the launching agent.

```bash
trtllm-modeling-v2 --task "$TASK" --workspace "$RUN/graph" --dry-run
trtllm-modeling-v2 --task "$TASK" --workspace "$RUN/graph"
```

Unlike `intake derive`, `--dry-run` performs preflight: it resolves the contract, checks compute
and probes the configured agent CLIs before the planner starts. On a local host it claims the
devices and checks communication; for a session the allocation is the claim. Configure the
native CLIs' login and permissions on the orchestrator host beforehand. Roles use the run's
skills, not the user's personal skills; each task turn starts a native session. The workflow
does not copy credentials or change sandbox or approval policy.

**Compute.** `environment.kind: local` runs every job on the orchestrator's own host and devices.
`session_spool` runs GPU jobs through compute sessions: processes on GPU nodes, each running the
run's spool scheduler on a directory, started however your cluster starts work (a batch scheduler,
a container runtime, a shell). The run needs:

- each session to run its entry script, `trtllm-modeling-v2 session render --task task.yaml
  --name <session>` (render it again after changing `environment.env`);
- a session to stay up while the run needs it: jobs queued on a session that is gone wait
  `environment.session_wait`, then come back without a verdict;
- a session with a `time_limit` to be followed before its end: only jobs that fit can start.
  A queued successor is not a live watcher. If a node quota prevents the successor from
  starting, the allocation owner must check the queue and drain the old allocation safely;
  the workflow cannot infer liveness from a submission acknowledgment.
- one orchestrator per workspace (a new one resumes from it), on a host that sees the run
  directory, checkout and checkpoints at the same paths as every session;
- for anything wider than one node (`environment.gpus_per_node`), a gates session of that many
  nodes (`nodes: N`, a watcher on each) **and its lead**. A member wider than a node (`dep16` on
  4-GPU nodes) and a disaggregated deployment across nodes are jobs of whole nodes. A watcher
  runs inside the container on one node and nothing it starts reaches another, so the lead runs
  such a job once: the same scheduler with no devices, on the allocation's batch host, outside
  the container. `session render` writes its entry beside the session's (`session_lead.sh`):
  run it once there, beside the step that runs the entry on each node. The run's paths are the
  same inside and outside the container: the lead enters a job's tree by its path.
  Each world of such a job is a **step** of the allocation: `srun --overlap` (it shares its
  nodes with the watchers' step) `--mpi=pmix`, with the counts and the hosts, which are the
  flow's. `environment.step_args` states the site's words, whatever a step needs to see what
  the watchers' step sees: `--container-image=...`, `--container-name=...`, and where the site
  needs them the mounts (a step without them dies at once: `cd: <the job's tree>: No such file
  or directory`) and an account. A step's shell is a fresh one, so `session render` also
  writes `session_env.sh`, the entry's exports and setup lines, which every step reads first:
  render again after changing either. A step's `PYTHONPATH` is its job's, so a directory the
  ranks import from goes into `environment.env`. Spool commands and steps append the node name
  to the selected `TRITON_CACHE_DIR` (default `$TMPDIR/triton-cache` when `TMPDIR` is set).
  The cache must allow running files, since Triton loads the
  kernels it compiles from there; a `noexec` mount such as `/dev/shm` on many hosts does not.
  This is Slurm with a named container; the flow starts a world across nodes no other way.

**Disaggregation.** `verification.disagg` states a deployment (`deployment: {config, context, generation}`), which the flow serves and scores
through its proxy, or an existing in-tree `pytest` test. See `task.example.yaml` for both forms.

`trtllm-modeling-v2 monitor status` shows each session, and raises `SESSION_ENDING` while one is in
hand-over with no newer session on its spool. A gate or test job the run has
waited on for 15 minutes writes a `waiting` event: the job, its spool, queued or running and since
when, why the session holds it when its `status.json` says, and for a queued job what runs on its
spool meanwhile; then at most one every 15 minutes while the wait lasts.

**While it runs**, you or the launching agent keep the sessions alive and leave the work to the run. Never cancel
a job the run submitted (a gate, a worker's test) or run a replacement check beside it: a cancelled
check proves nothing, runs again, and the planner never learns why. To change the direction, send
`trtllm-modeling-v2 feedback --workspace <ws> "<what to change and why>"`: a few sentences naming
any evidence by its path, not status reports (past 1200 characters the planner reads the head and
the path of the whole). A message rides with the planner's next turn; `--now` wakes it, for what
must change before that.

**Existing families.** Leave sibling files untouched during the run. Sharing a change across
ModelCores can be decided during PR clean-up. Record a fix outside `modeling_v2/` in the task
receipt so it can be split out. Delivery holds a family or catalog entry the target uses to its
contract (`CELLS`, `ARCHS`, a test named by it) only when the branch changes the entry or its
test. An entry the branch leaves alone is listed as advisory; name its gaps in the pull request.

### How the graph runs

1. **Specify and prepare:** derive or validate `task.yaml`, check the environment and agent access,
   and compile a contract of required checks. A unit is core or a
   feature; a member is a parallel configuration. One check of any kind covers a feature. The
   checks are the run's tests at each member (`<feature>:<test>@<member>`): the flow derives an
   `e2e` test per feature (the boot prompts, the benchmark and, on a speculator, its acceptance,
   on one engine) and the serve and disaggregated-serving tests the spec asks for; the spec's
   `verification` changes them by name, turns them off, or adds its own (`datasets` from the
   catalog, or `pytest` nodes of the tree), each at a stage. `e2e` is each feature's foundation
   test: the feature's whole configuration, the full benchmark judged against its reference, not
   cut down. It promises no particular path; a path that runs only at some length, shape or
   switch (sparse attention past its TopK budget, chunked prefill) is a test of the spec's own,
   with its own `config` (LLM-API options laid over the feature's), `evaluator_kwargs` and
   `extra_checks` (names of functions `f(result)` that judge what its datasets did, in the
   target's `extra_checks.py` or the shared `_extra_checks.py`, defined by `_e2e.py`'s "Extra
   checks"; a new kind of evidence is a new function, not a flow change).
   Before the first turn the flow
   writes the target's e2e test into the tree and commits it
   (`tests/integration/defs/accuracy/modeling_v2/<family>/<target>/test_e2e.py` and
   `e2e_cases.yaml`, run by `_e2e.py` beside them); the run's checks and CI run that same test,
   and benchmarks are judged by `accuracy_core` against their references rows.
2. **Plan and execute:** the planner chooses the work and its dependencies, including whether a
   separate operator survey or kernel task is needed. Python validates and schedules the graph.
   Workers use separate worktrees. Kernel tasks certify or add operators; assemblers build the
   target. Commits are audited and integrated. What a change to shared code does to other
   models is the pull request's CI to show, not the run's. A kernel task on a catalog entry
   lands a target-local variant unless its scope explicitly includes the shared module.
3. **Prove and deliver:** checks measure fixed-commit snapshots against framework-owned references.
   Four rules decide when a check runs:
   - *A landing pass is kept.* Every required check passes once. An unclaimed landing check
     with an earlier pass can stand after other code changes. A missing check runs on what
     the work left.
   - *Whoever lands code names its checks.* A task's `satisfies` is the planner's guess; its
     worker answers with the checks of `contract.yaml` its change can affect, and they run on
     what it landed, passed before or not. A run that gives no result leaves them owed.
   - *The final code is scored once.* Before delivery a benchmark has passed on the final
     tree; if none has, the cheapest one runs.
   - *One measurement runs once.* A test of datasets that another test of the same feature,
     member and settings measures (and more) takes that test's pass on the same tree. A
     speculator's `e2e` scores its base's model at the same member, so a landing that names both
     runs the speculator's alone; the base's, whose decode path without drafts that does not
     reach, runs once the work is done unless what it reads is unchanged since it passed.

   Each check runs at one of two stages: `landing`, when a landing names it, or `delivery`,
   once the work is done and every required landing check has passed (a landing that names it
   then only owes it). Each required delivery check must pass on the final code or have
   matching fingerprints for its measured inputs. The report names each check's measured
   commit. The flow also checks the class of the primary model loaded on each rank for
   dataset, whole-model pytest, and HTTP serve checks. The class must come from the
   target package named by the run. Delivery requires the contract, tests and files to agree.
4. **Resume:** checkpoints, decision identities and task receipts recover completed work without
   adopting another attempt's answer. Compute sessions own resource allocation and safe cancellation;
   you or the launching agent handle cluster allocations and session renewal.

## Reading progress

`trtllm-modeling-v2 metrics --workspace <ws>` and the closing journal summary report
cells (`unit@member`) from the published `contract.yaml` and the latest gate verdicts.
`cells.holding` lists cells whose latest recorded checks passed, not a fresh check of HEAD.
`cells.states` lists every cell with required checks: `holding` if all passed, `failed`
if any latest applicable verdict failed or was void, otherwise `missing`. This is a
workspace report, not a probe of HEAD: a failure is reported where measured, and a
standing pass need not have measured the final tree. Delivery still requires final-tree
confirmation. See `milestones` for the recorded bring-up and correctness commits.

`uncovered_features` lists requested units and variants with **no required check**, not
checks waiting to pass. It is `null` without the task or compiled contract; without a
contract `cells.states` is `null` and `cells.holding` is empty. No `coverage.yaml` is needed.
`cells.best` is `null` on new runs: gate rows do not record which commit held the most
cells at each progress update. Old `cells.json` best records (including `ref`) remain
readable; neither the file nor an existing `-best` branch is updated on resume.

## Code map

| Location | Responsibility |
|---|---|
| [`cli.py`](cli.py), [`spec/`](spec/) | CLI dispatch; task schema, derivation and configuration variants |
| [`run/native_accept.py`](run/native_accept.py), [`infra/compute/ledger.py`](infra/compute/ledger.py) | One-shot acceptance of a committed implementation; the record of its jobs that a restart reattaches to |
| [`agents/`](agents/) | Graph roles, turns, prompts and the packaged entry and features skills |
| [`operators/`](operators/) | Optional survey output (`vocabulary.yaml`); locates accuracy references and launchers in the checkout |
| [`run/workflow.py`](run/workflow.py), [`run/orchestrator.py`](run/orchestrator.py), [`run/graph.py`](run/graph.py), [`run/inbox.py`](run/inbox.py) | Lifecycle, scheduling, graph rules and operator feedback |
| `run/startup/` | Bootstrap, preflight, agent access probes |
| `run/execution/` | Task dispatch, kernel-specific preparation and decision/receipt handoffs |
| `run/validation/` | Contract, check runner, test jobs, completion and coverage |
| `run/workspace/`, `run/records/` | Worktrees/snapshots; recovery state, journal and metrics |
| `checks/`, `checks/harness/` | Verdict rules and evidence; the generated e2e test (`e2e.py`); programs executed in the measured environment |
| `infra/compute/`, `infra/monitor/` | Execution, sessions, scheduler and provenance; status and heartbeat |
| `infra/git.py`, `infra/files.py` | Shared Git/worktree operations and atomic file I/O |
