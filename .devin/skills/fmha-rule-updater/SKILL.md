---
name: fmha-rule-updater
description: Incrementally update existing FMHA kernel selection rule files (fmha_rules.json) when FMHA backend or C++ kernel code changes, modifying only affected rules and preserving unaffected rules verbatim.
---

# FMHA Kernel Selection Incremental Rule Updater

Use this skill when FMHA source code under `tensorrt_llm/_torch/attention/backends/fmha/` or native attention C++ files under `cpp/tensorrt_llm/thop/` / `cpp/tensorrt_llm/kernels/` has changed and one or more `fmha_rules.json` files need an **incremental** update.

## Core Principle: Minimal Incremental Diff

Never regenerate an entire `fmha_rules.json` from scratch when only a subset of FMHA libraries changed.
- **Touch ONLY** rules in `affected_rule_ids` (or add a new rule when a newly added capability/threshold warrants one, or remove a rule if a library was removed).
- **Preserve EVERY rule in `preserved_rule_ids` verbatim** (same `id`, `priority`, `when`, `prefer`, `exclude`, `rationale`, `derived_from`, `evidence`, and relative order).

## Step-by-Step Workflow

### Step 1: Read or Generate the Incremental Impact Manifest

If invoked by `trigger_rule_update.py`, read the provided `manifest.json` (`FMHA_UPDATE_MANIFEST`).
Otherwise, generate the manifest directly:

```bash
python3 scripts/fmha_selection/detect_fmha_changes.py \
  --base origin/main --head HEAD \
  --format json --output /tmp/fmha_manifest.json
```

(Omit `--base`/`--head` to run pure fingerprint-drift detection against `tracked_sources`.)

If exit code is `0` (`needs_update: false`), stop — no rules need updating.

### Step 2: Inspect Only Changed Sources and Triage Kernel Performance Changes

For each stale entry in `manifest["impacts"]`:
1. Inspect `changed_sources` (specifically `changed_symbols`, `added_symbols`, `removed_symbols`, and `git_diff`), `shared_infra_changes`, and `perf_triage`.
2. Read the modified lines of the changed FMHA library file(s) to classify the semantic change:
   - **Support / capability change**: SM version support widened/narrowed, `is_available`/`is_supported` constraints changed, or a library was added/removed from `FMHA_LIBS` -> update directly from source.
   - **Non-functional change**: comments, docstrings, logging, or pure refactoring -> keep all rules unchanged and ONLY refresh `tracked_sources`.
   - **Kernel performance optimization (`perf_triage.needs_benchmark == true`)**: kernel body (`run_*`, `@triton.jit`, `@cute.kernel`, C++ `kernels/**` / `thop/*fmha*`) or performance gate (`_is_perf_favorable`) changed -> confirm which libraries/phases/SMs are actually affected, then run Step 2B on Slurm to measure new crossover thresholds instead of guessing.

### Step 2B: Run Targeted Slurm GPU Benchmark & Fit Thresholds (When Kernel Perf Changed)

When `perf_triage.needs_benchmark` is true and `threshold_proposals.json` (`FMHA_THRESHOLD_PROPOSALS`) has not already been supplied by `trigger_rule_update.py`:

1. Emit the benchmark plan (refine `sweeps` if your diff review narrows affected phases/heads/dtypes):
   ```bash
   python3 scripts/fmha_selection/detect_fmha_changes.py \
     --base origin/main --head HEAD \
     --benchmark-plan-output /tmp/fmha_bench/plan.json
   ```
2. Submit the targeted GPU sweep to the Slurm cluster (automatically sets `TRTLLM_FMHA_BYPASS_PERF_GATE=1` so `CuteDslMlaFmha` / `PrimsTSFmha` can be measured below legacy hardcoded `_is_perf_favorable` floors while keeping all correctness checks active):
   ```bash
   python3 scripts/fmha_selection/slurm_benchmark.py \
     --plan /tmp/fmha_bench/plan.json \
     --output /tmp/fmha_bench/results.json \
     --work-dir /tmp/fmha_bench/slurm \
     --account <account> --sm-partition 100=<b200_part> --sm-partition 103=<b300_part> \
     --container-image <trtllm_sqsh_or_image>
   ```
3. Fit low-complexity thresholds with hysteresis (`>=3%` speedup and `>=2σ` statistical significance):
   ```bash
   python3 scripts/fmha_selection/fit_thresholds.py \
     --results /tmp/fmha_bench/results.json \
     --output /tmp/fmha_bench/proposals.json --format markdown
   ```
4. Apply ONLY proposals with `action` in `("update_threshold", "dominates_all_batches")`; keep existing thresholds whenever `action == "keep_existing"`. Record `proposal["evidence_summary"]` (GPU model, SM, commit SHA, speedup) in `rule.evidence`.

### Step 3: Apply Targeted Incremental Edits

For each stale `fmha_rules.json`:
1. Review each rule ID listed in `affected_rule_ids`:
   - Update `when`, `prefer`, `exclude`, `priority`, `rationale`, `evidence`, or `derived_from` ONLY where the FMHA code change alters selection semantics.
   - If a changed FMHA library gained a new win region relevant to this `model_target`'s `fmha_libs`, add a focused new rule with a clear `id` and `derived_from`.
   - If a referenced library was removed, remove it from `fmha_libs`, `prefer`, and `exclude` (or drop rules that become empty).
2. Leave every rule in `preserved_rule_ids` untouched.
3. Refresh `tracked_sources` to the current snapshot from `manifest["impacts"][i]["next_tracked_sources"]` (or via `extract_fmha_catalog.py --libs "<policy.fmha_libs>" --tracked-sources-only`).

Programmatic helper available in `FmhaSelectionPolicy.with_updated_rules(updated_rules, remove_ids=..., tracked_sources=...)` preserves untouched rules in exact declaration order.

### Step 4: Validate and Verify Zero Remaining Drift

Run validation, simulation, and drift verification on every modified rule file:

```bash
python3 scripts/fmha_selection/validate_rules.py <rule_file> --simulate
python3 scripts/fmha_selection/detect_fmha_changes.py --rules <rule_file> --format markdown
```

Both commands MUST exit `0`.

### Step 5: Summarize the Incremental Diff

Report:
- Which FMHA files/symbols changed.
- Which rule IDs were updated, added, or removed (and why).
- Which rule IDs were preserved untouched.
- Any rule files where only `tracked_sources` needed refreshing (no semantic rule change).
