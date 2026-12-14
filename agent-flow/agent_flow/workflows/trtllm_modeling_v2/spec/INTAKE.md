<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Intake: from a request to `task.yaml`

Use this guide to turn a checkpoint and a request into a `trtllm-modeling-v2` task, whether your
agent implements a ModelCore directly or launches graph workers. Intake reads the
checkout and writes files; it starts no GPU job. Name the deployments and features to deliver,
not every possible combination. See the [workflow README](../README.md) for both execution paths.

## 1. Read before writing

- The checkpoint: `config.json` (including any `text_config`, `vision_config`, sparse or
  quantization blocks), the safetensors index, the tokenizer and chat template.
- The reference implementation the user names, enough to write the architecture brief below, and
  whether it can load this checkpoint's weights as stored (its quantization in particular).
- `tensorrt_llm/_torch/modeling_v2/README.md` and this workflow's README.
- For native code, `cpp/tensorrt_llm/modeling_v2/README.md`: family libraries, build declarations,
  namespaces, registration, fake implementations, loading errors and rebuild/install identity.

These checkout-local guides define Modeling V2. The flow is an optional development workflow,
not an additional architecture contract. Naming and Python layout are conventions: use the
derived scaffold as a starting point, keep model-specific code at the narrowest scope, allow
family-shared code, and never import a sibling target. Separate prefill/decode classes, weight
tables and `step_args` helpers are choices, not acceptance requirements. Lifecycle methods may
be inherited or delegated. Follow the checkout's actual source checks and CI selectors: a guide
may describe a convention before the corresponding implementation change is merged. Every new
family needs routing registration, unit/accuracy tests reachable from CI lists and appropriate
CODEOWNERS entries; owners review shared changes separately from isolated model changes.
- How other engines (vLLM, SGLang) serve this model, where they do: the kernels, the parallel
  layouts and the deployment they use inform the members, features and notes below.

## 2. Start from a derived spec

```bash
trtllm-modeling-v2 intake derive --checkpoint <ckpt> --repo <trtllm checkout> \
    --goal "<members> <features> kv=bf16/fp8/nvfp4 isl=<n> osl=<n> concurrency=<a>/<b>/<c>" \
    --out <dir>
```

This writes `task.derived.yaml`, its per-unit `llm_api/` options and `derive.report.md` (defaults,
where they came from and open questions). With `--repo` the draft assumes `environment.kind: local`;
pass `--site <site.yaml>` instead for a prepared environment. A successful `intake derive` means
it wrote the draft, not that the draft is ready to run. Fill in missing values using
[task.example.yaml](../task.example.yaml) before handing the task to either execution path.

- A goal that names features gets those: a drafter or vision tower the checkpoint carries and the
  request does not ask for is left out (`derive.report.md` says so). Name it to build it.
- `kv=` lists the KV dtypes in one word: the first is every gate's, each other one a variant
  (`gates: [accuracy]`) judged against the unit's own score.
- The report flags a missing model ID (`accuracy.model_key`) or GPU architecture (`arch`).
  Resolve these in the spec before launch; writing the draft does not validate the environment.

## 3. Map the request

| the request says | the spec | why |
|---|---|---|
| members, e.g. "TP4, TEP4, ADP4" | `members: [tp4, tep4, dep4]` (ADP = attention DP + EP = `dep`) | |
| a member wider than one node, e.g. "DEP16" on nodes of 4 GPUs | `members: [dep16]`, `environment.gpus_per_node: 4`, a gates session of `nodes: 4` started with its lead, and `environment.step_args` (README, "anything wider than one node"); a width that fills whole nodes | the member is **one engine across nodes**: each of its checks is a job of whole nodes that the session's lead runs once |
| "X needs full validation" | X takes every unit and **one variant per feature axis** at X: the variant's `members: [X]`, `gates: [accuracy]` | a cross product of axes (KV dtype x chunking x reuse ...) multiplies the contract; add a combination only when the request names it |
| "Y only aggregate / text-only" | Y in `members.default` for core alone | |
| "<feature> smoke" | the feature in `features`, `profile: {<feature>: smoke}`, its members narrowed | |
| a KV cache dtype list | base `kv_cache_config.dtype: auto`; one variant per other dtype (`llm_api_options.kv_cache_config.dtype`, `gates: [accuracy]`) | |
| chunked prefill, block reuse | off in core (`runtime.chunked_prefill: false`, `kv_cache_reuse: false`); one `chunked` variant (`gates: [accuracy]`) with a `max_num_tokens` below the benchmark's prompts (e.g. 512 for 8-shot GSM8K) so they are really split, one `reuse` variant with `runtime: {kv_cache_reuse: true}` (the runtime switch decides: `kv_cache_config.enable_block_reuse` alone is overwritten by it), each only when asked (`chunked_prefill`, `prefix_reuse` in `--goal`) | the core configuration is CUDA graphs and the overlap scheduler at TP/TEP/ADP, the KV and SSM caches in the checkpoint's own dtype; every other feature is one variant on core, never combined unless the request names the combination |
| disagg, the deployment known ("context 2 x DEP4, generation 3 x TEP4") | `verification.disagg.<test>.deployment: {config, context, generation}` (the three files the tree's own disaggregated examples use: `config` for `trtllm-serve disaggregated -c`, `context` and `generation` for each side's `--config`); the servers' environment in `verification.disagg.<test>.env` (`UCX_TLS` ...) | **the flow serves it**: one `trtllm-serve` per instance behind `trtllm-serve disaggregated`, the test's benchmark (the tree's own `trtllm-eval` command of it, with `evaluator_kwargs`) scored through the proxy and held to `accuracy_core`'s hypothesis-test threshold against its references row. A server gets its side's file as it is (the gate adds `modeling_v2: require`), nothing of the unit's options. The flow reads only the instances and a server's ranks (`tensor_parallel_size` x `pipeline_parallel_size`), one device a rank. It is one job on one node when its ranks fit; else a job across a gates session's nodes, as a wide member's is |
| disagg, proven by a test of its own | `verification.disagg.<test>.pytest`: the node id of the target's disaggregated-serving accuracy test, written beside the tree's own (the tests that serve through `trtllm-serve disaggregated`, configured, set up and launched as they are), with the environment it reads in `verification.disagg.<test>.env` (`LLM_MODELS_ROOT` ...). Derive sizes it from the checkpoint: **one node** when a context and a generation engine both fit (`verification.disagg.<test>.devices`, two engines of two on a 4-GPU node), else `verification.disagg.<test>.nodes` with one engine per node, as the tree's multi-node disaggregated tests place them | boot and accuracy run one aggregated engine and never cross the hop; a multi-node test runs one pytest process per node of one gates allocation (`MV2FLOW_JOB_NODE_RANK/HOSTS/NODES`), so the gates session must hold that many nodes |
| any other feature (MTP, speculative, offload ...) | name it in `--goal`; `derive.report.md` and `task.example.yaml` say what its unit owes | the same one-variant-per-axis rule applies |
| workload isl / osl / concurrency | `max_seq_len = isl + osl`; `max_batch_size` >= the concurrency; both are **global totals**: under attention DP each rank serves its share (`max_batch_size / ranks`, rounded up); `max_num_tokens` = isl (or 8192) | |

**The smallest contract that covers the request.** Whole-model checks spend minutes loading a
large checkpoint. Landing results can be reused across repairs. A delivery result can be reused
on a changed tree when its measured inputs still match. Prove each requested feature **once**, at the member
the request validates fully. One check of any kind covers a feature; the delivery report lists
the checks behind each, from the requested features and `contract.yaml`:

- A storage or scheduling variant (a KV dtype, `chunked`, `reuse`) takes `gates: [accuracy]`:
  its `e2e` test judges the variant's score against its unit's. No check reads the dtype, the
  chunking or the reuse the engine resolved. A variant whose gates include `boot` boots at the
  members of its unit where its benchmark does not run.
- Members the request scopes to text-only or aggregate take core alone, not the variants.
- A feature unit runs at one member (`members: {<feature>: [X]}`), and every variant stays on
  `unit: core`. Each feature then has a check that exercises it (disagg its test, multimodal
  its boot), and each axis a variant; a variant on a feature unit (a KV dtype under MTP) is a
  combination, added only when the request names it. A variant of disagg owes nothing.
- Leave the profile at `standard` unless the request asks.

`--dry-run` also collects declared pytest selectors that omit an explicit parameter ID. It prints the
selected IDs under the test's environment (including `PYTEST_ADDOPTS`) before any test body runs.
An autouse fixture may add parameters. Use an explicit node ID or a test-specific
`PYTEST_ADDOPTS` filter for the intended cases. A fixture may still skip at runtime, which fails the gate.
For a pytest-based `e2e`, delivery checks the reference row when the spec supplies both
`accuracy.reference_yaml` and `accuracy.model_key`. Otherwise the pytest owns its reference.

`--dry-run` journals the contract's checks per unit and variant, and who declared each (the
flow, the flow changed by the spec, or the spec); past ~30 deserves a second look.

**Disagg: the deployment or a test.** State `verification.disagg.<test>.deployment` whenever the
request says how it is served: no agent then writes serving or test code, and the check is the same
for every model. It needs an anchor row for the disagg unit and its benchmark's data where the gates
run (`accuracy.dataset_path` or the offline caches); the benchmark runs under `evaluator_kwargs`,
which reach `trtllm-eval` as flags, and is held to `accuracy_core`'s threshold against its
references row. The deployment proxy scores text completions. For MMMU, select a multimodal
benchmark test with `pytest:`.

`verification.disagg.<test>.pytest` is the other way: the flow deploys nothing of its own and runs
the named in-tree pytest node. The test file, class and function must already exist in the tree
before launch (preflight checks `spec.verification.defined`). Give it what it reads in
`verification.disagg.<test>.env`. A test that skips (too few devices, a missing model root)
fails the check: set `verification.disagg.<test>.devices` (or `nodes` across nodes) to match the
engines it starts.

## 4. Runtime

`cuda_graph: true`, `overlap_scheduler: true`, `chunked_prefill: false`, `kv_cache_reuse: false`
(the core configuration; chunking and reuse are variants), `--kv_cache_fraction` around 0.7. Every e2e test runs a full benchmark with CUDA graphs: eager
is 10-50x slower and scores a path the target does not serve.
Run a unit or variant's accuracy eager only on purpose (a short subset, a capture still being
built), and say so in `notes`; a benchmark you start by hand runs captured too.

## 5. Tests, accuracy and boot

- **The run's tests.** The flow derives, per unit and variant, an `e2e` test: one engine per
  member that answers the boot prompts (`generate`), scores the benchmark and, on a
  speculator, measures its acceptance, run by the target's generated e2e test
  (`tests/integration/defs/accuracy/modeling_v2/<family>/<target>/test_e2e.py`, from the spec,
  written and committed by the flow before the first turn, or by `intake e2e` for a target
  built without a run; CI runs the same file). Configuration
  variants with `gates: [boot, accuracy]` get `boot` at members their benchmark skips (ordinary
  features run `e2e` on every member unless narrowed in `verification.<feature>.e2e.members`, which
  does not synthesize `boot` on omitted members); the spec's serve gets `serve` (and
  `serve_one_rank` at delivery), and `disagg` its test. `verification.<feature>.<name>` changes them, flat: an entry named
  like one of them replaces what it gives (`datasets`, `members`, `stage`, `timeout`, `env`,
  `serve`, `config`, `evaluator_kwargs`, `extra_checks`) and keeps the rest, `enabled: false`
  turns it off, and `pytest` swaps in a test of the tree. Any other name is a test of the
  spec's own and says its `purpose` and `datasets` or `pytest`.
- **What `e2e` is for.** It is each feature's foundation test: the whole configuration, the
  full benchmark against its reference, not cut down. It promises no particular path. A path
  that runs only at some length, shape or switch is a test of its own: sparse attention, for
  one, skips its indexer while every request is within its TopK budget, which GSM8K's are.
  Such a test sets what it needs of the engine in `config` (LLM-API options laid over the
  feature's at the member: `max_seq_len`, `enable_chunked_prefill`, `sparse_attention_config`;
  not the parallelism or the speculator, which the member and the feature decide; a
  configuration the run delivers is a variant), its protocol in `evaluator_kwargs` (laid over
  `accuracy.evaluator_kwargs`: `num_fewshot`, `chat_template_kwargs`), and in `extra_checks`
  what shows the path ran: the names of functions of the tree, run after its datasets on the
  same engine. Their contract is `tests/integration/defs/accuracy/modeling_v2/_e2e.py`'s
  "Extra checks": `f(result)`, the case's result and nothing else, from which a check derives
  its bar (the engine's options, the checkpoint's config); it sends nothing, fails by
  `AssertionError` and returns what it saw. A name is looked up in the target's own
  `extra_checks.py`, beside its generated test, then in the shared `_extra_checks.py` beside
  the runner (`sparse_topk_exceeded`: a request outgrew the sparse TopK budget); a name both
  define is refused, and a function starting with `_` is a helper. A check a single target
  needs goes in its own file, committed before the run. A changed protocol may need a
  references row of its own.
- **One measurement runs once.** A test of datasets that another test of the same feature,
  member and settings measures (and more) takes that test's pass on the same tree.
- **Stage placement and landing timings.** Keep `landing` lean: every landing check sits in the
  agent loop when a task claims it, so keep individual `landing` tests in the 5-15 minute tier. Put
  heavy benchmarks (`gpqa_diamond`, `longbench_v1`, `longbench_v2`), reasoning/thinking runs, and
  multi-member (`members: all`) custom checks on `stage: delivery`, and combine datasets that share
  the same feature, member and engine `config` into one test so the model is loaded once.
  `--dry-run` summarizes the `landing` vs `delivery` check counts, estimates reference run time from
  the table below, and warns when heavy benchmarks or thinking-mode runs sit at `stage: landing`.

  Reference run times below **exclude model load** (weight load + JIT cache + CUDA graph
  capture takes ~4-6 min on TEP4/DEP4 and ~8-9 min on TP4 for the ~1T-class MoE anchor; ~1-2
  min for a ~30B dense model on 1x B200). Measured anchors are from a ~1T-class (~50B active)
  NVFP4 MoE on 4x GB300 with CUDA graphs and batch 16; `est.` entries scale from their
  `accuracy_core.py` workload shape:

  | workload / dataset | shape (`accuracy_core.py`) | ~1T-class MoE ref run (excl. load) | suggested `stage` |
  |---|---|---|---|
  | module `pytest` (`devices: 1`) | no full-model load | seconds - 1 min | `landing` |
  | `generate` / `acceptance` | 2-3 / 32 prompts | < 1 min / ~1-3 min (est.) | `landing` |
  | `json_mode_eval` / `cnn_dailymail` | 100 x 512 / 512 x 100 | ~1-4 min (est.) | `landing` |
  | `gsm8k` (non-thinking) | 1319 x 256 out | **~4-6 min** (DEP ~4m, TEP/TP ~6m) | `landing` |
  | `mmlu` / `mmmu` | 4096 x 2 out / 900 x 512 + vision | ~5-15 min (est.) | `landing` at 1 member; `delivery` for `all` |
  | `gpqa_diamond` | 198 x 32768 out (~1.1M gen tok) | **~20-32 min** (DEP ~20m, TEP/TP ~32m) | `delivery` |
  | `longbench_v1` / `longbench_v2` | multi-task / 215 x 120k in, 32k out | ~45-60+ min (est.) | `delivery` |

  For a ~30B BF16 dense model on 1x B200, `e2e` (`generate` + `gsm8k`) runs in ~1-2 min
  excluding load (~3-5 min total). Scale the table up when:
  - `chat_template_kwargs.enable_thinking: true`: short-output benchmarks expand into long CoT
    (~5-20x slower) — keep thinking-mode evaluations on `stage: delivery`;
  - `max_batch_size` is constrained well below 16 (e.g. very long context): run time grows
    roughly inversely with batch size;
  - `members: all` multiplies both run time and model-load overhead by the member count.
- **Complete test-configuration key reference (`accuracy` and `verification`).** Test settings are
  split into run-wide defaults under `accuracy` and per-feature, per-test entries under
  `verification.<feature>.<test>`.

  `accuracy` keys (run-wide defaults; several also accept `{default: ..., <unit>: ...}`):

  | key | meaning |
  |---|---|
  | `model_key` | HF model id (`org/model`) keying the references YAML row (flat or per unit) |
  | `reference_yaml` | optional path to the references YAML (default `tests/integration/defs/accuracy/references/<dataset>.yaml`) |
  | `discriminators` | row tags matched by `accuracy_core` (`dtype`, `quant_algo`, `kv_cache_quant_algo`, `spec_dec_algo`, `extra_acc_spec`) |
  | `dataset_path` | optional local dataset directory passed to offline evaluation |
  | `llm_api_options` | engine options YAML file path (flat or `{default: ..., <unit>: ...}`; inline dict overlays live under `variants.<v>.llm_api_options` or `verification.<f>.<t>.config`) |
  | `max_seq_len` | engine `max_seq_len` limit for e2e tests |
  | `max_batch_size` | global `max_batch_size` limit for e2e tests (split per attention-DP rank) |
  | `evaluator_kwargs` | default `accuracy_core` / `trtllm-eval` protocol (`apply_chat_template`, `chat_template_kwargs`, ...) |
  | `boot` | default `generate` prompt workload (`prompts`, `prompts_file`, `max_tokens`) |
  | `acceptance` | speculator `acceptance` workload and floor (`min_absolute`, `measured_reference`, `floor_source`, ...) |
  | `anchor` | `recorded` (references row) or `relative` (variant judged against its unit's score) |

  `verification.<feature>.<test>` keys (per-test overrides or custom tests):

  | key | meaning |
  |---|---|
  | `purpose` | what this test proves and what passing means (required on custom tests) |
  | `datasets` | ordered catalog list run on one engine (`generate`, `acceptance`, and `accuracy_core` benchmarks) |
  | `pytest` | repo-relative pytest node id(s) to run from their pytest root |
  | `deployment` | disaggregated serving files `{config, context, generation}` served by the flow |
  | `serve` | `true` to send `generate` prompts through `trtllm-serve` instead of in-process `LLM` |
  | `prompt` | replaces the boot text prompts for a `serve` test. Image requests are retained. The default uses the boot workload and its `max_tokens`. Pre-rendered image prompts use the standard image question with the original images because the chat endpoint applies its own template. |
  | `max_tokens` | overrides the boot token limit for all HTTP requests in this test |
  | `members` | member name, list of members, or `all` (runs once per member) |
  | `devices` | per-node GPU count for a single-process module / disagg `pytest` test |
  | `nodes` | node count for per-node gang `pytest` mode (one pytest process per node) |
  | `stage` | `landing` (default: runs when claimed or at end of work) or `delivery` (passes on the final code, with reuse when measured inputs match) |
  | `timeout` | per-member / per-node timeout in seconds (defaults: `14400` for flow `e2e`/`boot`, `1800` for `serve`, `7200` for `deployment`, `3600` for custom tests) |
  | `env` | extra environment variables for this test |
  | `enabled` | `false` to drop a flow-derived test; `true` to enable `serve` / `serve_one_rank` |
  | `config` | per-test LLM-API options laid over the feature's options (`max_seq_len`, `enable_chunked_prefill`, ...) |
  | `evaluator_kwargs` | per-test protocol laid over `accuracy.evaluator_kwargs` |
  | `extra_checks` | post-dataset assertion function names (`f(result)`) in target `extra_checks.py` or shared `_extra_checks.py` |
- **The catalog.** `generate` (the boot prompts), `acceptance` (a speculator's acceptance length),
  and the `accuracy_core` benchmarks by their references file: `gsm8k`, `gsm8k_inferencex`, `mmlu`,
  `gpqa_diamond`, `mmmu`, `cnn_dailymail`, `json_mode_eval`, `longbench_v1`, `longbench_v2`.
  One test's datasets run in order on one load of the engine; another stage is another test.
  Another evaluation is a test of the tree, named with `pytest`, written to the tree's own
  harness (`accuracy_core.py`, its references).
- **Protocol.** Score the benchmark under the recipe that produced its references row for this
  checkpoint and weight format. Before running, fix the dataset and sample count, the few-shot
  count and formatting (plain completion or the checkpoint's chat template, including how example
  turns are represented), decoding settings, input and output limits, stop conditions and the
  score filter. Check the model card, the tokenizer and the tree's accuracy test of the model
  or its family; `intake derive` never copies evaluator kwargs from other targets' tests, so
  state what the evaluator takes in `accuracy.evaluator_kwargs` (accuracy_core's
  `extra_evaluator_kwargs`, as the tree's own
  test passes them: `{apply_chat_template: true, fewshot_as_multiturn: true,
  chat_template_kwargs: {enable_thinking: false}}` for a thinking model scored without
  thinking). The generated e2e test otherwise runs `accuracy_core.py`'s task as it is (for
  GSM8K, 1319 questions, 4096 input and 256 output tokens, seed 0, the mean of its filters).
  `gsm8k_inferencex` uses the separate InferenceX protocol and reference rows.
  A recipe that matches neither, like the
  [GPT-OSS 120B GSM8K test](../../../../../tests/integration/defs/accuracy/modeling_v2/gpt_oss/gpt_oss_120b__sm_10x__default/test_accuracy.py)
  (chat template, multi-turn examples, an 8192-token output budget and `flexible-extract`), is
  a test of the tree, named with `pytest`, rather than a case of the generated test. Those
  settings are not defaults for other models. A run with another prompt or filter is another
  measurement; do not lower the floor to make the numbers agree.
- **What fails a check.** Nothing generated, a benchmark under `accuracy_core`'s hypothesis
  test against its references row, or an acceptance at or below 1.0 or under its floor: the
  golden rule is the benchmark score close to its reference. Kernel entries are judged by
  their output distribution against their reference (`trtllm-modeling-v2-entry`).
- **Tests of the tree.** `pytest` names repository-relative node ids (or a list). A whole-model
  test says `members` (a member, a list, or `all`): it runs once per member and reads that
  member's configuration from `MV2FLOW_LLM_OPTIONS` (a YAML of LLM-API options) and
  `MV2FLOW_MODEL`, with `MV2FLOW_FEATURE` and `MV2FLOW_MEMBER`; `{member}` in the node id stands
  for the member. A module test says `devices` (default 1) and runs once. `stage` is `landing`
  (the default: when a landing names it) or `delivery` (once the work is done); `timeout` is per
  member and node, default 3600 seconds; `env` adds variables. The test must be in the tree
  before launch (preflight reads its file, class and function); it passes when every test it
  selects passed, and a skip fails it.
- **Drafting floors.** A unit's `accuracy.acceptance` entry holds its own drafter; a later
  unit that runs the same drafter (`features: [mtp, multimodal]`) is held to the entry of the
  speculator it builds on unless it has its own, then to `default`.
- **Anchors.** Each unit's anchor is a row of its benchmark's references file
  (`tests/integration/defs/accuracy/references/<dataset>.yaml`, `reference_yaml`) under
  `accuracy.model_key`, which the spec states (`org/model`; the checkpoint path's last two
  components are no model's name), and `accuracy_core` picks the row the engine's
  configuration names (dtype, quantization, KV-cache quantization, speculation); the spec's
  `discriminators` say the same for preflight. Its score is
  the user's, else the reference implementation's (HuggingFace `transformers`, where it
  runs the checkpoint natively), else an earlier run's. Without any, record a **low
  placeholder** (e.g. 10 on GSM8K, in percent): it lets a working target integrate and catches an
  engine that answers nothing. The first benchmark that passes on the placeholder at a member
  keeps its score as the unit's anchor there (`anchors.json`), and every later benchmark of the
  unit at that member is held to it, as a variant is to its unit's score. Commit the row to the
  run's branch: each check measures a snapshot of a commit and reads its anchor table there, and
  preflight refuses an uncommitted one. A placeholder or the candidate's own score is useful for
  bring-up; neither independently establishes checkpoint accuracy. For that claim use a matched,
  independently measured reference, or report it as unverified.
- **Staging.** For `accept`, supply `accuracy.dataset_path` (mounted at runtime into an overlay
  models root for GSM8K and InferenceX; relative paths resolve beside the task) or have data under
  `$LLM_MODELS_ROOT/datasets/`: `accept` downloads nothing. A graph run stages a benchmark's
  dataset from preflight on, beside the first turns: the spec's
  `accuracy.dataset_path`, else the copy under `$LLM_MODELS_ROOT/datasets/` (where the tree's
  `accuracy_core.py` reads it), else a download into the workspace. A check waits for one being
  staged, and reads it through a models root that holds it; one that could not be staged runs
  as before without it; `datasets/status.json` says which.
- **Variant anchors.** A configuration variant that names no row of its own (`discriminators`,
  `reference_yaml`, `model_key`) is judged against its unit's own score at the same
  member, on the same target (`anchor: relative`): a KV dtype against `auto`, the chunked variant
  against the unchunked engine (its first benchmark; `accuracy_core`'s test allows for the
  error of both scores). A variant that
  names a row of its own is judged against that row (its `discriminators` are layered over the
  unit's).
- **Boot prompts.** Two or three short prompts (`accuracy.boot`). The `generate` dataset and
  serve require an answer, not a word in it: an answer cut at `max_tokens` passes, and whether
  it is right is the benchmark's to judge.

## 6. Environment

- `environment.python` exists before launch: the editable install the gates measure, or an
  interpreter the image already has. Every gate's command runs under it.
- A `session_spool` environment's spools exist once their sessions run: start the sessions
  before launch.
- Gate jobs go to `environment.spool` and every `gates` or `any` session; a `work` session gets
  only what a worker submits to it.
- `environment.gpus_per_node` (or a session's) is what tells a member or a deployment wider
  than one node from one that fits: without it everything is launched on one node. What spans
  nodes needs a gates session of that many nodes (`nodes: N`) started with its lead,
  `environment.step_args`, and a `TMPDIR` that allows running files: README, "anything
  wider than one node". Preflight refuses a spec whose gates sessions hold too few nodes.

## 7. Agents for the graph workflow

Skip this section for `accept`: it verifies an integrated checkout without starting roles.
For a graph run the roles use your harness, model and reasoning effort. Write all three into the spec:

```yaml
agents:
  defaults: {backend: <claude-code | codex>, model: <your model id>, reasoning_effort: <your effort>}
```

- The spec is the only source: nothing is inherited from your session or the environment, and a
  role with no stated model stops the run before any worker starts.
- Take them from your own session: the exact model id you run as and your effort. When you cannot
  tell one, ask the user; never write another.
- `intake derive --site` copies the site's `agents` block into the spec: replace it with yours
  unless the user asked for it.
- The roles sign in on the orchestrator's host, so your model must be served there (one behind a
  proxy only your workstation reaches is not). When it is not, stop and ask the user what to use;
  never change the harness or the model yourself.
- `agents.roles.<role>` only for a role the user asks to run differently.
- The agent probe (preflight, so `--dry-run` too) runs every pinned agent on the orchestrator's
  host and prints each one's backend, model and effort: check them against yours before launch.

## 8. Notes: the run's brief

`notes` reach every role verbatim, in every turn. Keep them a brief (under ~6000 characters) of
what the roles need while they work:

- **Reference** — where it is, what it supports, how it loads this checkpoint's weights.
- **Architecture** — layer pattern, attention kinds with head dims, sparse/indexer configuration,
  MoE (experts, top-k, clamps, router), norm and residual dtypes, towers.
- **Prior art in this tree worth surveying** — the leads you know (attention backends, custom
  ops, same-family targets and `ops/`, catalog entries), one line each named by its
  `<dir>/<file>.py`: what it offers, or why it does not fit. Roles search the checkout and
  same-family prior art on demand.
- **Engine constraints** — those you know, and the design they imply.
- **Scope decisions** — what is gated where, what is checked outside the flow, and why.
- **References outside the tree** — where you know them: another engine's implementation of
  this model (a checkout path, a package, a URL) and the kernels it uses.
- **Reuse** — existing implementations, tests, kernels and other engines are prior art to read
  before writing. Keep copied code's license and origin, derive values from this checkpoint,
  and validate the implementation against its reference.

Nothing about the intake itself: what intake may or may not do, launch blockers, evidence,
provenance and questions for the user belong in your own summary beside the spec. Notes are read
as standing orders, so "no build is allowed" written for the intake stops the run's own builds.

## 9. Run the checks

For a directly implemented model, write the target's e2e test with
`trtllm-modeling-v2 intake e2e --task task.yaml` (no GPU; it writes, and does not commit),
commit it with the implementation and tests, then use
[`accept` with a fresh workspace](../README.md#from-checkpoint-to-a-verified-model).
It runs the checks itself; no planner, agent capability probe or graph dry run is needed.

For a graph run, `trtllm-modeling-v2 --task task.yaml --workspace W --dry-run` resolves the
spec, probes the host and agent CLIs, and journals the contract. The probe can run short agent
turns; the planner and implementation workers do not start. Omit `--dry-run` to launch. Once
running, steer it with `feedback` rather than cancelling jobs it submitted.
