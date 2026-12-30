---
name: fmha-perf-table-updater
description: >-
  Incrementally update TensorRT-LLM's FMHA kernel selection Schema v2 performance tables
  (`tensorrt_llm/_torch/attention/backends/fmha/perf_tables/sm<N>/<backend>.json`) when
  an FMHA backend, native C++ kernel, or external FMHA dependency (FlashInfer, CUTLASS DSL,
  FlashMLA, Triton) changes. Re-benchmarks ONLY affected backends on target GPUs, applies
  hysteresis-gated updates, validates schema & winner flips, and opens a DCO-signed PR.
---

# FMHA Perf-Table Updater Skill

Use this skill whenever an FMHA backend implementation or FMHA dependency changes and
the packaged Schema v2 performance tables under
`tensorrt_llm/_torch/attention/backends/fmha/perf_tables/sm<N>/<backend>.json` need
incremental synchronization.

## Core Principles

1. **Strict per-backend isolation**: Modify ONLY the `perf_tables/sm<N>/<backend>.json`
   files for backends listed in `change_manifest.json -> affected_backends`. Never touch
   unaffected backends' perf tables.
2. **Evidence-based updates**: Never fabricate or hand-estimate `latency_us` values.
   Every new or updated coordinate must come from real GPU timing via
   `benchmark_fmha_candidates.py` (local GPU or Slurm).
3. **Hysteresis against noise**: Always apply `--min-rel-delta 0.03 --min-sigma 2.0`
   in `update_perf_tables.py` so sub-3% measurement jitter does not churn git diffs.
4. **Preserve static-capability & compile-cost invariants**: If a backend's `compile_cost`
   or `_is_supported` / `can_support` constraints changed, verify unit tests in
   `tests/unittest/_torch/attention/test_fmha_selection.py` remain aligned.

## Step-by-Step Workflow

### Step 1: Run (or Inspect) Change Triage & Benchmark Plan

If not already provided in `.fmha_sync_artifacts/`, run:

```bash
python3 scripts/fmha_selection/detect_fmha_changes.py \
  --base <BASE_SHA> --head <HEAD_SHA> \
  --format json \
  --output .fmha_sync_artifacts/change_manifest.json \
  --benchmark-plan-output .fmha_sync_artifacts/benchmark_plan.json
```

Inspect `change_manifest.json`:
- Exit code `0` (`needs_update: false`): stop immediately — no perf-table sync needed.
- `action == "remove_perf_table"`: remove stale `perf_tables/sm<N>/<backend>.json` for deleted backends.
- `needs_benchmark == false` (e.g., `compile_cost_change` or `support_change` only): skip Step 2, verify selection tests, refresh fingerprints, and validate.
- `needs_benchmark == true`: proceed to Step 2.

### Step 2: Execute Targeted GPU Microbenchmarks

Benchmark **only** the affected backends specified in `benchmark_plan.json`:

- **Local GPU node**:
  ```bash
  python3 scripts/fmha_selection/benchmark_fmha_candidates.py \
    --plan .fmha_sync_artifacts/benchmark_plan.json \
    --output .fmha_sync_artifacts/benchmark_results.json
  ```
- **Slurm GPU cluster** (multi-SM partition routing supported):
  ```bash
  python3 scripts/fmha_selection/slurm_benchmark.py \
    --plan .fmha_sync_artifacts/benchmark_plan.json \
    --output .fmha_sync_artifacts/benchmark_results.json \
    --container-image <TRTLLM_CONTAINER_IMAGE> \
    --sm-partition 100=<SM100_PARTITION> \
    --sm-partition 103=<SM103_PARTITION> \
    --sm-partition 107=<SM107_PARTITION>
  ```

Verify that `benchmark_results.json` contains `schema_version: 2`, valid `sm_version`,
and non-empty `records` with `"supported": true` entries for the changed backend(s).

### Step 3: Incrementally Merge Measurements into Perf Tables

Merge ONLY the affected backends with hysteresis gating:

```bash
python3 scripts/fmha_selection/update_perf_tables.py \
  --results .fmha_sync_artifacts/benchmark_results.json \
  --only-backends <comma_separated_affected_table_backends> \
  --min-rel-delta 0.03 \
  --min-sigma 2.0 \
  --report-output .fmha_sync_artifacts/update_report.json \
  --summary-output .fmha_sync_artifacts/update_summary.md
```

(Add `--remove-backends <deleted_backends>` if any FMHA backend was removed.)

Review `.fmha_sync_artifacts/update_summary.md`:
- Check every winner flip (`old_winner -> new_winner`) for physical plausibility.
- Reject or re-run any coordinate showing a suspicious isolated spike (>5x its neighbors).

### Step 4: Refresh Source Fingerprints (If Present)

If `scripts/fmha_selection/backend_fingerprints.json` is tracked in the repo, update it:

```bash
python3 scripts/fmha_selection/extract_fmha_catalog.py \
  --fingerprints-only \
  --output scripts/fmha_selection/backend_fingerprints.json
```

### Step 5: Validate Schema v2 Perf Tables & Run CPU Tests

```bash
python3 scripts/fmha_selection/validate_perf_tables.py --check-catalog
CUDA_VISIBLE_DEVICES="" pytest -m cpu_only \
  tests/unittest/_torch/attention/test_fmha_selection.py \
  tests/unittest/_torch/attention/test_fmha_selection_tooling.py
```

### Step 6: Commit & Open Pull Request

- Stage ONLY the modified `perf_tables/sm<N>/<backend>.json` files (and updated
  `backend_fingerprints.json` if tracked). Do NOT commit `.fmha_sync_artifacts/`.
- Commit with DCO sign-off: `git commit -s -m "[None][perf] Sync FMHA selection perf tables for <backends>"`.
- Include the full Markdown summary from `.fmha_sync_artifacts/update_summary.md`
  (modified tables, sample counts, and winner-flip table) in the PR description.
