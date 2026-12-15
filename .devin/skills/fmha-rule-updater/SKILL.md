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

### Step 2: Inspect Only Changed Sources and Affected Rules

For each stale entry in `manifest["impacts"]`:
1. Inspect `changed_sources` (specifically `changed_symbols`, `added_symbols`, `removed_symbols`, and `git_diff`) and `shared_infra_changes`.
2. Read the modified lines of the changed FMHA library file(s) to understand the semantic change:
   - Did a performance crossover threshold change (e.g. `_PERF_MIN_BATCH_FP8` batch floor or supported `num_heads` / `seq_len_q`)?
   - Did SM version support widen or narrow (e.g. SM107 / SM120 added or gated off)?
   - Did a new capability flag (`supports_*`) or phase support change?
   - Was a library added to or removed from `DEFAULT_FMHA_LIBS` / `FMHA_LIBS`?
   - Was the change purely internal refactoring / logging / bugfix with NO change to selection conditions? (If purely internal, keep all rules unchanged and ONLY refresh `tracked_sources`!)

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
