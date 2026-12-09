<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# trtllm-modeling-v2

Build a TensorRT-LLM ModelingV2 target from a HuggingFace checkpoint: reuse or certify catalog
operators, assemble the model and prove the requested features. Performance tuning is not part of
the flow: it runs on the delivered target, with the tools of your choice.
Agents write code; Python owns scheduling, integration and correctness verdicts.

## Terms

| Term | Meaning |
|---|---|
| Target | Model implementation for a checkpoint family and supported deployment configurations |
| Unit | Core implementation or one feature added to it |
| Member | One parallel configuration, such as `tp4`, `tep4` or `dep4` |
| Coverage | Each requested unit or variant, with the required checks behind it |
| Entry | A kernel wrapper with executable input, architecture and correctness contracts |
| Receipt | A task's recorded decision, commits and checks |
| Session | A process on a compute node that watches a spool and runs its queued commands |

## Use through your agent

Open Claude Code or Codex in the TensorRT-LLM checkout. Choose the model, reasoning effort and
execution permissions appropriate for your environment, then describe the task. Provide checkpoint,
checkout and workspace paths, compute configuration, feature/parallelism scope and accuracy reference.
The agent prepares the spec and launches the workflow; missing inputs must be resolved, not guessed.

**The agent writes the spec by following [spec/INTAKE.md](spec/INTAKE.md)**: `trtllm-modeling-v2 intake
derive` writes a starting spec (no `site.yaml` needed). The spec should be the smallest contract
that covers the request: one check of any kind covers a feature, and `--dry-run` journals the
contract's checks per unit and variant before anything is spent. Preflight reads the checkpoint and the spec and loads no model. On a `local`
host it also claims the devices and runs one NCCL collective across the ranks; on a session the
allocation is the claim and nothing probes its host. A host fault appears at the first load,
where the first thing to settle is whether it is the host's or the target's.

**Example prompt** — replace placeholders and omit requirements you do not need.

```text
Use the trtllm_modeling_v2 agent flow to onboard <model> from <checkpoint path>.

Requirements:
- Platform: <GPU type and count>; parallelism: <TP / TEP / attention-DP modes and sizes>.
- Workload: <input/output tokens>; weight precision: <dtype>; KV cache: <formats to support>.
- Features: <e.g. core, chunked prefill, block reuse, disagg, multimodality>.
- Exclude: <e.g. speculative decoding>.

Validation:
- Fully validate <features/configurations>; limit <others> to <aggregated text-only / smoke>.
- Accuracy reference: <benchmark and reference/config>. Report unsupported or unverified cases.

```

Roles run on the backend, model and reasoning effort the spec states in `agents.defaults` (the
launching agent writes its own: [spec/INTAKE.md](spec/INTAKE.md), section 7), with per-role
overrides under `agents.roles`; the keys are in [task.example.yaml](task.example.yaml). Nothing
is inherited from the launching session or the environment, and a role whose model the spec does
not state stops the run before any worker starts. Roles load the run's own skills only:
preflight's agent probe reads the skills a session would load and turns off the user's, and Codex
roles run without the user's plugins and apps. Both backends use their native CLI's login,
configuration and state directories from the launching environment. Set up those CLIs before
launching the flow; preflight checks whether they can perform the required work. The workflow
never copies credentials, parses native state configuration or chooses storage locations. It also
leaves sandbox/approval policy to the native CLI, never silently upgrades the runtime on PATH,
and surfaces startup errors to the workflow's recovery logic. Configure permissions before
launching; an unattended capability probe must complete without interactive approval.
Each task turn starts its own native session. Remove `--no-primers` from existing launch commands;
there is no separate briefing session. Python callers can call `workflow.run(task)` directly.

**Compute.** `environment.kind: local` runs every job on the orchestrator's own host and devices.
`session_spool` runs GPU jobs through compute sessions: processes on GPU nodes, each running the
run's spool scheduler on a directory, started however your cluster starts work (a batch scheduler,
a container runtime, a shell). The run needs:

- each session to run its entry script, `trtllm-modeling-v2 session render --task task.yaml
  --name <session>` (render it again after changing `environment.env`);
- a session to stay up while the run needs it: jobs queued on a session that is gone wait
  `environment.session_wait`, then come back without a verdict;
- a session with a `time_limit` to be followed before its end: from `handover_lead` before then it
  starts only jobs that fit, and the next session started on the same spool takes the rest;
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
  ranks import from goes into `environment.env`. Every step keeps its Triton cache under its node's
  `TMPDIR` when the run declares one, so that is a directory of each node. This is Slurm with
  a named container; the flow starts a world across nodes no other way.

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

**Existing families.** When `target.family` already has a sibling target, adapt
its structure and fast kernel paths while leaving sibling files untouched
(cross-target hoisting stays for PR clean-up). Record any fix outside
`modeling_v2/` in the task receipt for splitting.

## Design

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
   models is the pull request's CI to show, not the run's. A kernel task on a shared
   catalog entry lands a local variant in the target's own `ops/`, and the target is delivered
   with it: the run never changes a shared entry, so other models are not disturbed mid-run.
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

## Accept a target integrated by an external agent

On one local GPU, verify a clean, committed TP1 target without launching a planner or any
worker. Use `trtllm-modeling-v2 accept --task <task.yaml> --workspace <new-evidence-dir>`.
The evidence directory must be outside the checkout. Keep the checkout, native build, weights
and input files fixed while it runs. The command runs the contract on commit snapshots and
runs the delivered tests. A zero exit and the final `delivered` verdict indicate acceptance;
`gate --tree` output, a single passed check, or a partial ledger do not. This is a cold,
single-writer operation, not a resume command. On interruption, retain the directory and
reconcile outstanding work before starting another attempt. Use the existing graph workflow
for multi-rank, multi-node and disaggregated deployments.

## Reading progress

`trtllm-modeling-v2 metrics --workspace <ws>` and the closing journal summary report
cells (`unit@member`) from the published `contract.yaml` and the latest gate verdicts.
`cells.holding` is now the sorted list **currently** holding, not every cell that once held.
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
| `cli.py`, `spec/` | Entry point; task schema, derivation and configuration variants |
| `agents/` | Role/model routing, turns, decision protocols, prompts and entry skill |
| `operators/` | Operator coverage (`vocabulary.yaml`) and checkout anchors |
| `run/workflow.py`, `orchestrator.py`, `graph.py`, `inbox.py` | Lifecycle; scheduling; graph rules; operator input |
| `run/startup/` | Bootstrap, preflight, agent access probes |
| `run/execution/` | Task dispatch, kernel-specific preparation and decision/receipt handoffs |
| `run/validation/` | Contract, check runner, test jobs, completion and coverage |
| `run/workspace/`, `run/records/` | Worktrees/snapshots; recovery state, journal and metrics |
| `checks/`, `checks/harness/` | Verdict rules and evidence; the generated e2e test (`e2e.py`); programs executed in the measured environment |
| `infra/compute/`, `infra/monitor/` | Execution, sessions, scheduler and provenance; status and heartbeat |
| `infra/git.py`, `infra/files.py` | Shared Git/worktree operations and atomic file I/O |
