# AGENTS.md

TensorRT-LLM: open-source library for optimized LLM inference on NVIDIA GPUs.
Python and C++ codebase with a PyTorch execution path.

> If a `CLAUDE.local.md` file exists alongside this file, read and respect it — it contains developer-specific overrides that supplement this shared guidance.

## Rules (Read First)

**CRITICAL (YOU MUST):**
- Read and follow `CODING_GUIDELINES.md` for ALL code changes (C++ and Python)
- Follow the [NVIDIA copyright guidelines](CODING_GUIDELINES.md#nvidia-copyright) for new and modified files, including files created by moving, copying, or extracting existing code.
- `git commit -s` (DCO sign-off required). Never attribute AI tools in sign-off line. Always rely on `git` to do the sign off instead of directly adding sign off in commit message.
- Do not add co-authors to the git commit message unless explicitly instructed to do so by the user.
- `pre-commit` hooks run on commit — if files are modified by hooks, re-stage and commit again
- LLM args or nested-config changes must run `python3 scripts/generate_llm_args_golden_manifest.py` and commit
  `tensorrt_llm/usage/llm_args_golden_manifest.json`; new fields require telemetry/privacy CODEOWNER approval
- Changes to serving YAML fields, aliases, defaults, types, or constraints (including nested,
  disaggregated, and VisualGen configs) must regenerate and inspect the editor JSON Schemas with
  `python3 scripts/generate_trtllm_serve_schemas.py`, using a
  TensorRT-LLM build matching the checkout. Update the generator's YAML-specific adaptations when
  configuration annotations alone do not capture the change, and add regression coverage for the
  affected accepted/rejected values. Run
  `pytest -m cpu_only tests/unittest/llmapi/test_trtllm_serve_config_schemas.py`.
  Commit the generated `tensorrt_llm/schemas/*.json` snapshots; never hand-edit them.
  The snapshots also include the package version in their `$id` and `title`;
  `python3 scripts/bump_version.py <version>` updates that metadata with
  `python3 scripts/generate_trtllm_serve_schemas.py --sync-version`, which does not import
  TensorRT-LLM or require a matching build.
  `python3 scripts/generate_trtllm_serve_schemas.py --check` and the CPU schema tests
  reject missing or stale snapshots. Wheels and HTML docs publish these same files.
- Change the package version only with `python3 scripts/bump_version.py <version>`, which updates
  every file that records it. When a file starts recording the package version (for example a
  `tensorrt_llm==<version>` pin), add it to `VERSION_PATTERNS` in that script in the same change.
  The `version-records-check` pre-commit hook (`bump_version.py --check`) rejects records that do
  not match `tensorrt_llm/version.py`.
- When adding or renaming a public model architecture identifier, update
  `tensorrt_llm/usage/architecture_allowlist.py` with its exact identifier. It must be publicly
  documented by the upstream model provider or in `docs/source/models/supported-models.md`; never add
  private, customer-specific, or arbitrary user-supplied names
- For class-based CuTe DSL kernels, use the kernel class name as the profiler-visible name.
  When adding or updating one, pass `KernelClass.__name__` to `KernelClass.kernel.set_name_prefix`
  with `remove_cutlass_symbol=True` and `keep_mangled_name=False`. Reviewers should check that the
  prefix comes directly from the class name.
- PR title format: `[JIRA/NVBUG/None][type] description` (e.g., `[TRTLLM-5516][perf] optimize cuda graph padding`)
- Put a change's rationale and history (why it was made, what it replaces, ticket/PR references) in the PR
  description, not in code comments. Code comments should explain the code as it stands for a future reader,
  not narrate how it got there.
- Write technical content in agreement with ASD-STE100, Simplified Technical English (STE). This rule
  applies to the documentation, specifications, code comments, docstrings, commit messages, and PR
  descriptions that you write or change. Use one word for one meaning. Use the active voice. Give one
  instruction in each sentence. Write a maximum of 20 words in each sentence of a procedure. Write a
  maximum of 25 words in each sentence of a description. This rule does not apply to code,
  identifiers, commands, quoted text, generated text, PR titles, or text that you do not change.
- Set `LLM_MODELS_ROOT` env var when running tests that need model weights
- **Minimize the runtime and hardware of every new test**: smallest model, inputs, and parameter
  matrix; fewest and cheapest GPUs (none if possible); pre-merge CI only if it must block merges.
  Report its measured runtime and GPUs in the PR. Details in
  [test guidance](tests/AGENTS.md#minimize-runtime-and-hardware-use).

## Common Commands

| Task | Command |
|------|---------|
| Unit tests | `pytest tests/unittest/` |
| C++ component tests | `cmake --build cpp/build_RelWithDebInfo --target common-tests` (also `runtime-tests`, `executor-tests`, `batch-manager-tests`, `kernel-tests`, `thop-tests`) |
| C++ test scheduling | `ctest --test-dir cpp/build_RelWithDebInfo -L common --output-on-failure` (build the selected tests first) |
| Specific test | `pytest tests/unittest/llmapi/test_llm_args.py` |
| Pattern match | `pytest tests/unittest -k "test_llm_args"` |
| Integration tests | `LLM_MODELS_ROOT=/path/to/models pytest tests/integration/defs/...` |
| Serve model | `trtllm-serve <hf_model> --port 8000` |
| Serve with config | `trtllm-serve <hf_model> --config config.yaml` |
| Benchmark | `trtllm-bench --model <hf_model> throughput --dataset <path>` |
| Find CI stage for test | `python scripts/test_to_stage_mapping.py --tests "test_name"` |

### Installation & Build

Building TensorRT-LLM requires Docker and may involve compiling C++ components.
See the [Installation Guide](docs/source/installation/installation-guide.md) for pre-built release containers and pip install,
[build from source](docs/source/installation/build-from-source.md) for development builds,
and [Container Images](docs/source/installation/containers.md) for information about the container images.

### Reference Configs

`examples/configs/database/` contains pareto-optimized serving configurations
across multiple models, GPUs, ISL/OSL combinations, and concurrency levels.
Use these as starting points for deployment and benchmarking rather than hand-tuning parameters.
See [deployment guides](docs/source/deployment-guide/) for model-specific walkthroughs.

## Architecture

See [architecture diagram](.github/tava_architecture_diagram.md) for the full Mermaid diagram.

### Backends

| Backend | Status | Entry Point | Key Path |
|---------|--------|-------------|----------|
| **PyTorch** | Default | `TorchLlmArgs` | `_torch/pyexecutor/` → `PyExecutor` → PyTorch Engine |

### Shared C++ Core (via Nanobind)

Both backends share these C++ components:
- **Scheduling pipeline**: Scheduler → BatchManager (in-flight batching) → KV Cache Manager
- **Decoding pipeline**: Decoder (token generation orchestration) → Sampling

### Request Flow
```text
HuggingFace Model → LLM API → PyTorch Executor
    → Scheduler → Model Forward → Decoder → Sampling → Generated Tokens
```

### Serving
- `trtllm-serve`: OpenAI-compatible REST + gRPC server, supports all backends
- **Disaggregated serving**: separates prefill (context) and decode (generation) across GPUs
  - KV cache exchange via NIXL (default), UCX, or MPI

### Multimodal request data

Read the [multimodal developer guide](docs/source/developer-guide/multimodal.md) before changing multimodal paths.
Reuse `MultimodalParams`; request Params own cache references.
Encoder and LLM forward Params are execution views.

## Key Files

| File | Role |
|------|------|
| `tensorrt_llm/llmapi/llm.py` | Main API entry point |
| `tensorrt_llm/llmapi/llm_args.py` | Complete configuration schema (Pydantic) |
| `tensorrt_llm/llmapi/llm_utils.py` | Model loading, model-specific default overrides |
| `tensorrt_llm/models/modeling_utils.py` | Base classes for all models (`PretrainedConfig`, `PretrainedModel`) |
| `tensorrt_llm/llmapi/engine_client/executor.py` | Execution abstraction (`GenerationExecutor`) |
| `tensorrt_llm/models/automodel.py` | Auto-discovery and model registry |
| `tensorrt_llm/_torch/models/` | PyTorch backend model implementations (distinct from the top-level `models/` package) |
| `tensorrt_llm/_torch/attention/ATTENTION_DEVELOPER_GUIDE.md` | Attention, MLA, backend families, sparse backends, metadata contracts, and KV-cache behavior - **read before modifying anything under `tensorrt_llm/_torch/attention/`** |
| `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` | MoE architecture, backends, communication, development patterns — **read before modifying MoE code** |
| `tensorrt_llm/_torch/pyexecutor/kv_cache/PAGE_TABLE_SPEC_GUIDE.md` | The page table spec each KV cache manager states for disaggregated transfer and KV cache sharing — **read before changing a KV cache manager's roles, layer naming or page table spec** |
| `tensorrt_llm/_torch/pyexecutor/kv_cache/REGIONS_DEVELOPER_GUIDE.md` | KV cache regions: persistent state declared with a life cycle of its own and laid out as native regions — **read before adding model- or backend-specific state to the KV cache managers** |
| `tensorrt_llm/_torch/pyexecutor/kv_cache/mamba_cache_manager/RECURRENT_STATE_DEVELOPER_GUIDE.md` | Recurrent state (Mamba2, GDN, KDA): the state a model declares, how shared runtime code finds the declaration, and what a family provides to its cache manager — **read before adding a recurrent family or a check on a recurrent model or cache manager** |
| `tensorrt_llm/_torch/modeling_v2/CODE_RULES.md` | What Modeling V2 code has to satisfy when it merges: rules, suggestions and allowed exceptions per layer, plus support-matrix update requirements — **read when a Modeling V2 pull request is cleaned up for merging or reviewed, not while the code is being explored**; the `modeling-v2-code-rules` skill says when they apply and what has to be true at the end |
| `CODING_GUIDELINES.md` | C++ and Python coding standards (referenced throughout, must read before contributing) |

## Design Patterns

| Pattern | Key Points |
|---------|------------|
| **Config hierarchy** | `BaseLlmArgs` → `TorchLlmArgs`, model-specific defaults override generics, Pydantic validation |
| **Model architecture** | Each model: `Config` (inherits `PretrainedConfig`) + `ForCausalLM` (inherits `PretrainedModel`) |
| **Model defaults** | Architecture-specific overrides in `llm_utils.py` (attention kernels, quant, spec decoding, cache) |
| **Attention backends** | `TorchLlmArgs.attn_backend` selects kernel: `TRTLLM` (default), `FlashInfer`, `FlashAttention` |
| **Distributed execution** | Tensor/pipeline parallelism via `Mapping` class, multiple backends (MPI, Ray, RPC) |
| **Auto-discovery** | Models self-register via `automodel.py`, resolved by HF config `architectures` field |
| **Per-step device copies** | New per-step H2D/D2D copies in runtime code go through `_torch/pyexecutor/device_copy.py` with a named `CopySite`. A model opts in to merging copies by declaring a `CopyPlan` (`copy_plan`). Keep existing users of the legacy step-input pack (`step_inputs.py`, `h2d_cache.py`, `RuntimeHooks.pack_*` / `skip_unchanged_h2d`) working and add no new ones. See [the copy plan guide](docs/source/developer-guide/device-copy-plan.md) |

## VisualGen

VisualGen is a vertical alongside LLM for Diffusion-Transformer (DiT)-based image/video generation
(text-to-image, text-to-video, image-to-video). It is **not** an LLM backend — it has
its own engine, args, params, and outputs — but shares ops and kernels with the
PyTorch backend where it makes sense (attention, quantization, parallelism).

Key entry points:
- Public Python API: `from tensorrt_llm import VisualGen, VisualGenArgs, VisualGenParams`.
- Serving CLI: `trtllm-serve <HF id> --visual_gen_args <YAML path>`.

Key files:
- `tensorrt_llm/_torch/visual_gen/ENGINEERING_CRITERIA.md`: **Engineering criteria for any change under `tensorrt_llm/visual_gen/` or `tensorrt_llm/_torch/visual_gen/`** — API discipline, feature/test/lossy-vs-lossless requirements, examples & docs rules. Read before modifying anything in those trees.
- `tensorrt_llm/visual_gen/`: VisualGen public Python API. **User-facing surface — before modifying anything here, pause and confirm with the user that a public API change is actually intended; do not infer it from the surrounding task.**
- `tensorrt_llm/_torch/visual_gen/`: VisualGen internal implementation. All non-user-facing code belongs here.
- For a new VisualGen family or feature, choose the implementation using the [VisualGen Modeling V2 guide](tensorrt_llm/_torch/visual_gen/modeling_v2/README.md).

## Anti-Patterns / Gotchas

- **Pre-commit modifies files in-place** — if hooks fail, files are already modified. Re-stage (`git add`) and commit again.
- **Protected APIs exist** — changes to LLM API signatures will fail `tests/unittest/api_stability` tests. Get code owner review.
- **Test hardware and model weights** — set `LLM_MODELS_ROOT` for tests that use model weights. Unit tests can also require GPUs; only `cpu_only`-marked unit tests run in the CPU-only stages.
- **Copyright notices** — preserve applicable source notices and license headers when moving, copying, or extracting code. Follow the [NVIDIA copyright guidelines](CODING_GUIDELINES.md#nvidia-copyright) when updating the ending year.
- **Avoid broad exception handling** — catch specific exceptions, not bare `except:` (see `CODING_GUIDELINES.md`).
- **One concern per PR** — avoid scope creep. If a PR touches unrelated areas, split it.
- **Replacing a shared runtime mechanism** — Add the new mechanism alongside the old one.
  Keep the new mechanism opt-in and disabled by default.
  Preserve the behavior and performance of the old mechanism.
  Migrate models in follow-up PRs. Remove the old mechanism last.
  Keep the old API unchanged in the PR that introduces its replacement, with one exception.
  That PR may remove an internal API if it migrates all in-tree users and preserves public API compatibility.
- **User-facing configuration classes** - when editing or defining any user-facing configuration classes (particularly `BaseLlmArgs` or any class used in its fields), you **MUST** follow the Pydantic guidelines in `CODING_GUIDELINES.md`.

## Development Workflow

1. Set up build environment (see [installation docs](docs/source/installation/))
2. Make changes following `CODING_GUIDELINES.md`
3. Test locally with `pytest`

## Branching policy and PRs

- The main repository (`upstream`) is located at https://github.com/NVIDIA/TensorRT-LLM/
- Branches should always be pushed to the user-specified fork (usually `origin`)
- If pushing fails to due pre-push pre-commits hooks getting updated, just re-push immediately
- PRs should be opened on the main repository
   - Target `main` unless fixing a release branch bug
   - See `CONTRIBUTING.md` for full PR policies

### Branch and worktree hygiene

As of Oct 29, 2026, a clean `git clone` TensorRT-LLM checkout contains 20k+ files.
It can increase to 10+ GB and 80k+ files with generated .cu files, built C++ artifacts in `cpp/build*`,
libraries staged in `tensorrt_llm/libs/`, wheel and related packages in `build/` and a venv holding
the dependencies.
Cluster Lustre file system has limited disk and file count space. Every extra worktree therefore
costs a lot of resources plus rebuild time.

Reduce creation of new branches and worktrees if you can. Record what you create in the cleanup list
below, so that user can clean it up later. This includes items both on the local computer and on the
remote cluster.

- If user's conversation shows the work belongs to an existing branch, keep commits to that branch.
- When reporting your work to user, also list the items you created (see the list below) to keep user
  informed on resource usage.

#### Cleanup list
All agent sessions that use one clone share one cleanup list. Thus user gets at most one cleanup
question a day, and that question covers the items of all sessions. The list is in the folder
`$(git rev-parse --git-common-dir)/agent-cleanup/`, which is the same for all worktrees of the clone:

- `items.jsonl`: one JSON line for each change to an item.
- `last-question`: the local date (`YYYY-MM-DD`) of the last cleanup question.

Add an item to the list when you create it. Then the list stays correct after your context is
compacted. Add these items:

- Local and remote branches.
- New worktrees including build outputs: `cpp/build*`, `build/` and venvs inside them.
- Container images: `.sqsh` files and Docker images.
- Job folders, Slurm logs, run outputs and other temporary files.
- Jobs that are still running.

Do not add text files that you write, such as reports, notes, Markdown or HTML pages, scripts and
configs, and do not list them in your reports. They are small. Logs are not in this group, so add them.

Example line:

```json
{"time": "2026-11-10T14:03", "session": "fp8 gemm tuning", "host": "local", "kind": "worktree", "path": "/path/to/worktree", "status": "in-use", "keep": ""}
```

- `host`: `local` or the cluster name.
- `status`: `in-use` while your task uses the item, `done` when it does not, `deleted` after the delete.
- `keep`: the reason to keep the item, for example "branch of open PR #123". Empty if there is no reason.

To change an item, append a new line with the same `host` and `path`. The last line for an item is its
current state.

#### Cleanup question
When you report your task's results, first set each of your items to `done` if your task no longer uses
it. Then read `last-question`. If it shows today's date, do not ask about cleanup. If not, write today's
date into it and ask user a direct yes/no question about cleanup. Do not drop this question to make room
for a question about the next step. A note such as "you can delete it later" does not count.

In the question, list these items of all sessions, with the session of each item:

- Items with status `done`. If an item has a `keep` reason, list it only when the reason no longer
  applies, for example after the PR merges.
- Items with status `in-use` that are 7+ days old. Their session possibly stopped.
- Worktrees that are 30+ days old in `git worktree list`.
- If you have visited container image folders during your work, container images that are 30+ days old.

Before you list an item, make sure it still exists if you can do this quickly. Set missing items to
`deleted`.

If user says yes, delete the items you can reach, set them to `deleted` and tell user which items you
could not delete. If user wants to keep an item, write the reason in `keep`.
If user has not previously granted you the permission to delete, do not delete any item on the list
until user says yes.

If user asks for the cleanup question, ask it at any time, even if `last-question` shows today's date.

#### Automatic Dev Loop
If user tasks you with an automatic develop/optimization/debugging loop where each iteration involves trying
some code changes:

- Prefer rebuilding in place in a single base worktree across all iterations: files in venv are reused
  and CMake recompiles only the changed files.
  - If the entire loop only involves Python change, build once with an editable install; later Python edits
    take effect without rebuilding.
- If you must create a new worktree at each iteration to store code changes and build artifacts (e.g. a
  breadth-first dynamic tree search on code design or requiring runtime comparisons against builds from prior
  iterations):
  - If the entire loop only involves Python change, build TRTLLM only once on a base worktree. At each
    iteration, check out a new worktree from the commit the base worktree was built at, hard-link the base
    worktree's build outputs (the files Git ignores under `tensorrt_llm/`) into it instead of rebuilding,
    and use `PYTHONPATH` pointing at the new worktree during run time.
  - Once you know the built artifacts of one worktree (its build directories and the container images built
    only for it) will never be used again by any worktree or job, clean up that worktree if user has granted
    you the permission to delete. If not, set its items to `done` in the cleanup list. To clean up, delete the built
    artifacts. If the code needs to be kept, commit it and keep note of the branch name, then run
    `git worktree remove`. Otherwise, delete the branch and worktree too.

### GitHub CLI authentication (`GH_CONFIG_DIR`)

The `gh` CLI uses `~/.config/gh` by default for authentication. Different GitHub hosts or forks may require a different config directory.
**Before running any `gh` command** (e.g., `gh pr create`, `gh api`, `gh pr comment`):

1. Check if the user has specified a custom `GH_CONFIG_DIR` (e.g., in `CLAUDE.local.md` or environment). If so, use it.
2. If not explicitly set, default to `~/.config/gh`; do not ask for confirmation.
3. Prefix all `gh` commands with the resolved config dir: `GH_CONFIG_DIR=<path> gh ...`
4. If the command fails due to missing authentication or the wrong GitHub host/account, report the failure and ask for the correct `GH_CONFIG_DIR`.

## CI / Testing

Before adding or changing tests, CI registrations or waivers, read the shared
[test guidance](tests/AGENTS.md) and the applicable scoped guides it links to.

See [CI overview](docs/source/developer-guide/ci-overview.md) for full details.

| Layer | Location | Notes |
|-------|----------|-------|
| Unit tests | `tests/unittest/` | Run in pre-merge CI; some tests require GPU |
| API stability | `tests/unittest/api_stability/` | Protects committed API signatures |
| Integration tests | `tests/integration/defs/` | Requires GPU + `LLM_MODELS_ROOT` |
| Test lists | `tests/integration/test_lists/test-db/` | Per-GPU YAML files (`l0_a10.yml`, `l0_h100.yml`, etc.) |
| Test waives | `tests/integration/test_lists/waives.txt` | Skip known-failing tests with NVBug links |
| Performance | See [benchmarking guide](docs/source/developer-guide/perf-benchmarking.md) | `trtllm-bench` and `trtllm-serve` benchmarks |

Pass product or test Python file paths to `scripts/run_pyrefly.sh` for a file-list static
check; pre-commit supplies these paths with `pass_filenames: true`. If none are
eligible, the script skips ordinary type checking. Checker and configuration
inputs still run registered mock checks. With no inputs the wrapper skips both
checks.
`--full-project` requests a scan of all
configured Python files under `tensorrt_llm/` and `tests/`. For supplied files,
diagnostics are filtered to added and modified lines when Git provides them and
retained at file level otherwise.
File-list checks print every remaining diagnostic; full-project checks save the
report and print its absolute path.
The pre-commit hook, direct runs, and Jenkins also check all registered mock
interfaces, including unchanged tests. Mock diagnostics bypass diff-line and
path/module filters. Their evidence is
stored under `mock_interfaces` in `pyrefly_final_report.json`, with diagnostics
also included in `result.errors`. See `tests/test_common/interface_checks.md`.
Jenkins runs a full-project check with path/module and symbol exclusions.
Whole-project checks always return success; file-list checks can opt into
`--strict`. Jenkins and pre-commit checks are advisory. The `[tool.pyrefly]`
section in `pyproject.toml` defines product roots, diagnostics, and native exclusions.
`[tool.pyrefly-tests]` in the same file defines test roots and helper search paths.
The wrapper generates a temporary test configuration
that inherits shared rules and exclusions, runs each scope separately, and
combines the diagnostics into one report. Temporary configurations are removed
after the check. Mixed file
lists are selected from each configuration's `project-includes`; full-project mode
runs both passes.
`[tool.pyrefly-exclusions]` defines additional symbol exclusions for the wrapper.
Pyrefly is pinned in `requirements-dev.txt`. Missing imports are reported except for
generated bindings and configured third-party libraries. In test file-list
mode, missing imports of declared dependencies that are not installed are also
filtered; full-project scans retain them. Release-Check installs pytest so that
`pytest.skip()` remains recognizable as a terminating call.
Tests use the same diagnostics as product code, including `missing-argument`,
`unexpected-keyword`, and `bad-argument-count`. The wrapper reads literal
`__extra_import_path__` lists or tuples under `tests/` without running test code and adds
existing directories to the shared search path for all test files. Ancestors of
the declaring file are skipped because fallback searches them per file. Product
checks use only the project root, with fallback disabled. The broader helper search paths
and fallback resolution apply only to the test pass. `--no-path-module-filter`
disables exclusions in both passes while preserving their separate search paths
and shared diagnostics.

Before changing C++ test sources, build targets, packaging or the integration
fixtures under `tests/integration/defs/cpp/`, read the scoped
[C++ test guidance](cpp/tests/AGENTS.md).

### Vendor source tools and promotion

Use the tools under `scripts/vendor/` to manage locked vendor sources, prepare
lock-only promotions, and optionally monitor source-update PRs. Read
[Vendored Sources](3rdparty/vendor-sources.md) for commands, contributor metadata,
and operator guidance before changing vendor state or publishing promotions.

### Triggering CI

CI is triggered by posting comments on the PR. Basic commands:
- `/bot run` — trigger the standard CI pipeline
- `/bot run --disable-fail-fast` — run all stages even if earlier ones fail (only add when explicitly needed)

For a full list of up-to-date bot commands, post `/bot help` as a PR comment and check the bot's reply.

### Trouble Shooting

- Use `TLLM_LOG_LEVEL_BY_MODULE` to enable per-module log filtering (e.g., `"debug:_torch,runtime;info:serve"`); see [Module-Level Logging](docs/source/developer-guide/overview.md#module-level-logging) for details.

## Key Documentation

| Topic | Path |
|-------|------|
| Coding guidelines | `CODING_GUIDELINES.md` |
| Architecture overview | `docs/source/developer-guide/overview.md` |
| PyTorch backend | `docs/source/torch/arch_overview.md` |
| Adding a new model | `docs/source/torch/adding_new_model.md` |
| ModelExpress (MX) checkpoint loading | `docs/source/features/model-express.md` |
| Disaggregated serving | `docs/source/features/disagg-serving.md` |
| Speculative decoding | `docs/source/features/speculative-decoding.md` |
| Quantization | `docs/source/features/quantization.md` |
| Parallelism strategies | `docs/source/features/parallel-strategy.md` |
| KV cache | `docs/source/features/kvcache.md` |
| API change guidelines | `docs/source/developer-guide/api-change.md` |
| Feature compatibility matrix | `docs/source/features/feature-combination-matrix.md` |
| Supported models | `docs/source/models/supported-models.md` |
| Deployment guides | `docs/source/deployment-guide/` |
| Examples & customization | `docs/source/examples/` |
| Performance analysis | `docs/source/developer-guide/perf-analysis.md` |
