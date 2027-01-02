---
name: fmha-perf-table-updater
description: >-
  Incrementally update or generate TensorRT-LLM FMHA kernel selection Schema v2
  performance tables (`tensorrt_llm/_torch/attention/backends/fmha/perf_tables/sm<N>/<backend>.json`)
  when an FMHA backend, native C++ kernel, or external FMHA dependency changes, or when
  onboarding a new FMHA backend / GPU SM architecture.
---

# FMHA Perf-Table Updater Skill

Use this skill to synchronize `tensorrt_llm/_torch/attention/backends/fmha/perf_tables/sm<N>/<backend>.json`
after FMHA backend or dependency updates (or when onboarding a new `@fmha_lib` backend / SM).

## Rules

1. **Per-backend isolation**: Update ONLY backends in `change_manifest.json -> affected_backends`
   using `--only-backends`. Never touch unaffected perf tables.
2. **Real GPU measurements only**: Never fabricate `latency_us` values.
3. **Hysteresis gating**: Keep `--min-rel-delta 0.03 --min-sigma 2.0` for incremental updates
   (use `0.0` only when generating brand-new tables for a new backend or new SM).

## Automatic Local Watch Mode (No Repo Secrets Required)

Run on a workstation with local GPU/Slurm access using a dedicated git worktree:
```bash
python3 scripts/fmha_selection/trigger_perf_table_update.py \
  --repo-root /path/to/dedicated-fmha-sync-worktree \
  --watch --remote origin --branch main --interval 300 \
  --sync-checkout --runner devin-cli
```
Each poll fetches `origin/main`, skips non-functional edits, and invokes local `devin`
(`--permission-mode autonomous --prompt-file ... -p`) only when FMHA backends change.

## Workflow

### 1. Detect Changes & Build Benchmark Plan
```bash
python3 scripts/fmha_selection/detect_fmha_changes.py \
  --base <BASE_SHA> --head <HEAD_SHA> \
  --format json \
  --output .fmha_sync_artifacts/change_manifest.json \
  --benchmark-plan-output .fmha_sync_artifacts/benchmark_plan.json
```
- Exit `0`: no perf-table update needed — stop.
- `needs_benchmark: false` (e.g., `compile_cost_change` / `support_change` / `removed_backend`): skip Step 2.

### 2. Run Targeted GPU Microbenchmarks
Run on a local GPU node (or submit via the repository's `exec-local-slurm` / `exec-remote-slurm` skill):
```bash
python3 scripts/fmha_selection/benchmark_fmha_candidates.py \
  --plan .fmha_sync_artifacts/benchmark_plan.json \
  --output .fmha_sync_artifacts/benchmark_results.json
```

### 3. Incrementally Merge into Schema v2 Perf Tables
```bash
python3 scripts/fmha_selection/perf_tables.py update \
  --results .fmha_sync_artifacts/benchmark_results.json \
  --only-backends <comma_separated_affected_backends> \
  --min-rel-delta 0.03 --min-sigma 2.0 \
  --summary-output .fmha_sync_artifacts/update_summary.md
```
Pass `--remove-backends <deleted>` if a backend was removed. Inspect `update_summary.md`
for physically plausible winner flips and re-measure any >5x isolated spike warnings.

### 4. Validate & Run CPU-Only Tests
```bash
python3 scripts/fmha_selection/perf_tables.py validate --check-catalog
CUDA_VISIBLE_DEVICES="" pytest -m cpu_only \
  tests/unittest/_torch/attention/test_fmha_selection.py \
  tests/unittest/_torch/attention/test_fmha_selection_tooling.py
```

### 5. Commit & Open PR
Stage ONLY the modified `perf_tables/sm<N>/<backend>.json` files (never commit
`.fmha_sync_artifacts/`), commit with `git commit -s`, and include `update_summary.md`
in the PR description.
