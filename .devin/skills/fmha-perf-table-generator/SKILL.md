---
name: fmha-perf-table-generator
description: >-
  Generate initial Schema v2 FMHA kernel selection performance tables
  (`tensorrt_llm/_torch/attention/backends/fmha/perf_tables/sm<N>/<backend>.json`) from
  scratch when onboarding a brand-new `@fmha_lib` backend or bringing up a new GPU SM
  architecture (e.g. SM100, SM103, SM107, SM120).
---

# FMHA Perf-Table Generator Skill

Use this skill when onboarding a **new FMHA backend** (`@fmha_lib("<name>")`) or
bringing up a **new GPU SM architecture** directory (`perf_tables/sm<N>/`).

## Workflow

### Step 1: Extract Static FMHA Backend Catalog

Inspect all registered `@fmha_lib` classes, their `compile_cost`, phases served, and
capability attributes:

```bash
python3 scripts/fmha_selection/extract_fmha_catalog.py --format markdown
```

Verify the new backend:
- Is registered in `tensorrt_llm/_torch/attention/backends/fmha/registry.py` (`DEFAULT_FMHA_LIBS` if eligible by default).
- Declares an accurate `compile_cost` (`PREBUILT`, `FAST_JIT`, or `SLOW_JIT`).
- Implements `can_support()` / `_is_supported()` separating hard capability gates from `_is_perf_favorable()`.

### Step 2: Build Initial Sweep Plan

Generate a targeted benchmark plan covering the backend's supported signatures (reusing
peer signatures from `perf_tables/sm<N>/` when available, or canonical MLA/GQA grids):

```bash
python3 scripts/fmha_selection/detect_fmha_changes.py \
  --base origin/main --head HEAD \
  --sm-versions <TARGET_SMS> \
  --benchmark-plan-output .fmha_sync_artifacts/benchmark_plan.json
```

For a new SM architecture directory (`sm<N>`), ensure all active candidate backends for
that SM are included in `candidate_libs` so `GlobalFmhaSelector` has a complete
comparative latency surface across `(batch_size, kv_len)`.

### Step 3: Run GPU Microbenchmarks

Execute `benchmark_fmha_candidates.py` (local GPU) or `slurm_benchmark.py` (Slurm
cluster) with `--plan .fmha_sync_artifacts/benchmark_plan.json` and save to
`.fmha_sync_artifacts/benchmark_results.json`.

### Step 4: Materialize Schema v2 Perf Tables

```bash
python3 scripts/fmha_selection/update_perf_tables.py \
  --results .fmha_sync_artifacts/benchmark_results.json \
  --only-backends <new_backend_names> \
  --min-rel-delta 0.0 \
  --min-sigma 0.0
```

### Step 5: Validate & Test

```bash
python3 scripts/fmha_selection/validate_perf_tables.py --check-catalog
CUDA_VISIBLE_DEVICES="" pytest -m cpu_only \
  tests/unittest/_torch/attention/test_fmha_selection.py \
  tests/unittest/_torch/attention/test_fmha_selection_tooling.py
```

Commit with `git commit -s` and include the benchmark environment (GPU SKU, SM version,
container image, sample counts, and winner-flip diff) in the PR description.
