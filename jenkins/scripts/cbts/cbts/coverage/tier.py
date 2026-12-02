# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CBTS Tier 2: coverage-based test-db narrowing on the Tier-1 fallback residual."""

from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cbts.blocks import (
    ALWAYS_RUN_STAGE_PREFIX,
    TARGET_SHARD_SECONDS,
    Stage,
    YAMLIndex,
    _avg_duration,
    _entry_applies_to_waive,
    _entry_in_filter_subtree,
    _estimate_entries_seconds,
    block_matches_stage,
    find_context_files,
    write_context_file,
)
from cbts.coverage.selection.native_change_analysis import classify_native_path, is_native_path
from cbts.coverage.selection.native_reference_index import declines_unread
from cbts.coverage.selection.native_selection import (
    DEFAULT_NATIVE_MODE,
    NATIVE_OFF,
    NativeFileImpact,
    default_no_data_policy,
)
from cbts.coverage.selection.selector import (  # noqa: F401
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    CoverageSelector,
)
from cbts.coverage.selection.touch_db import TouchDB, db_key, stage_family
from cbts.rules.base import PRInputs, RuleResult


def open_db(path: str) -> TouchDB:
    """Open a touch DB read-only."""
    return TouchDB.open(path)


@dataclass
class CoverageTierResult:
    affected_stages: set[str]
    removed: dict[tuple[str, int], set[str]] = field(default_factory=dict)
    dropped: set[str] = field(default_factory=set)
    reason: str = ""
    must_run_reasons: dict[str, int] = field(default_factory=dict)
    detail: dict[str, object] = field(default_factory=dict)


# Mirrors L0_Test.groovy multiGpuJobs: pre-merge stages with N_GPUs token.
_MULTI_GPU_RE = re.compile(r"\d+_GPUs")


def _is_multi_gpu(stage_name: str) -> bool:
    return bool(_MULTI_GPU_RE.search(stage_name)) and "Post-Merge" not in stage_name


def _rule_kept_entries(block, prefix_to_waives: dict[str, set[str]]) -> set[str]:
    """Entries a rule's block_filters would keep."""
    kept: set[str] = set()
    for t in block.tests:
        matched: set[str] = set()
        for prefix, waives in prefix_to_waives.items():
            if _entry_in_filter_subtree(t, prefix):
                matched |= waives
        if matched and any(_entry_applies_to_waive(t, w) for w in matched):
            kept.add(t)
    return kept


_R_SAFE = "safe"
_R_IMPACTED = "impacted"
_R_UNTRUSTED = "untrusted"
_R_NO_DATA = "no_data"
_R_RULE_KEPT = "rule_kept"
_R_COARSE = "coarse"


def _entry_reason(
    entry: str,
    served_families: list[str],
    keep_rule: set[str],
    cov,
    known: dict[str, set[str]],
    untrusted: set[str],
) -> str:
    """Return SAFE or the must-run cause for a candidate YAML entry, keyed by stage family."""
    if entry in keep_rule:
        return _R_RULE_KEPT
    dbk = db_key(entry)
    if dbk is None:
        return _R_COARSE
    for family in served_families:
        if dbk not in known.get(family, frozenset()):
            return _R_NO_DATA
        if dbk in cov.impacted.get(family, frozenset()):
            return _R_IMPACTED
        if f"{family}/{dbk}" in untrusted:
            return _R_UNTRUSTED
    return _R_SAFE


def _build_narrowing(
    cov,
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    rule_block_filters: dict[tuple[str, int], dict[str, set[str]]],
    known: dict[str, set[str]],
    untrusted: set[str],
) -> tuple[dict[tuple[str, int], set[str]], set[str], Counter]:
    """Classify every candidate entry; return (removed per block, emptied stages, must-run tally)."""
    # Dropping always-run families here keeps every block they serve out of pruning.
    instrumented = {f for f in cov.skippable if not f.startswith(ALWAYS_RUN_STAGE_PREFIX)}
    rule_kept = {
        key: _rule_kept_entries(b, rule_block_filters[key])
        for b in yaml_index.blocks
        if (key := (b.yaml_stem, b.block_index)) in rule_block_filters
    }

    removed: dict[tuple[str, int], set[str]] = {}
    must_run: Counter = Counter()
    for block in yaml_index.blocks:
        served = [
            s.name
            for s in stages.values()
            if s.yaml_stem == block.yaml_stem and block_matches_stage(block, s)
        ]
        served_families = sorted({stage_family(name) for name in served})
        # shared-block rule: prune only when every served stage is instrumented
        if not served or any(f not in instrumented for f in served_families):
            continue
        key = (block.yaml_stem, block.block_index)
        keep_rule = rule_kept.get(key, set())
        rm: set[str] = set()
        for entry in block.tests:
            reason = _entry_reason(entry, served_families, keep_rule, cov, known, untrusted)
            if reason == _R_SAFE:
                rm.add(entry)
            else:
                must_run[reason] += 1
        if rm:
            removed[key] = rm

    dropped: set[str] = set()
    for name, stage in stages.items():
        if stage_family(name) not in instrumented:
            continue
        total = kept = 0
        for block in yaml_index.blocks:
            if block.yaml_stem != stage.yaml_stem or not block_matches_stage(block, stage):
                continue
            rm = removed.get((block.yaml_stem, block.block_index), set())
            for entry in block.tests:
                total += 1
                if entry not in rm:
                    kept += 1
        if total > 0 and kept == 0:
            dropped.add(name)
    return removed, dropped, must_run


def coverage_preflight(
    pr: PRInputs,
    pairs: list[tuple[object, RuleResult]],
    handled: set[str],
    *,
    native_mode: str = DEFAULT_NATIVE_MODE,
) -> tuple[list[str], str]:
    """Return the Tier-2 residual and any reason it cannot be audited."""
    residual = sorted(set(pr.changed_files) - handled)
    if any(result.scope is None for _, result in pairs):
        return residual, "coverage tier skipped: a rule forced fallback (scope=null)"
    if not residual:
        return (
            residual,
            "coverage tier skipped: no residual (all files handled by rules)",
        )
    for path in residual:
        if native_mode != NATIVE_OFF and is_native_path(path):
            pclass = classify_native_path(path)
            if declines_unread(pclass.kind, path):
                return (
                    residual,
                    f"coverage tier declined: native_unsupported_file: {path} ({pclass.reason})",
                )
            continue
        if not path.endswith(".py"):
            return residual, f"coverage tier declined: non-Python residual file: {path}"
    return residual, ""


def apply_coverage_tier(
    pr: PRInputs,
    pairs: list[tuple[object, RuleResult]],
    handled: set[str],
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    repo_root: Path,
    db: TouchDB,
    no_data_policy: str | None = None,
    *,
    native_mode: str = DEFAULT_NATIVE_MODE,
    collection_commit: str | None = None,
    native_index=None,
    python_bridge=None,
    native_out: dict[str, NativeFileImpact] | None = None,
) -> tuple[CoverageTierResult | None, str]:
    """Return (narrowing, note); narrowing is None when the tier keeps the Tier-1 result."""
    residual, note = coverage_preflight(pr, pairs, handled, native_mode=native_mode)
    if note:
        return None, note

    effective_policy = no_data_policy or default_no_data_policy(native_mode)
    selector = CoverageSelector(
        db,
        repo_root,
        no_data_policy=effective_policy,
        native_mode=native_mode,
        collection_commit=collection_commit,
        native_index=native_index,
        python_bridge=python_bridge,
    )
    cov = selector.decide(
        residual,
        pr.raw_diffs or pr.diffs,
        selection_diffs=pr.diffs,
        changed_files=set(pr.changed_files) - pr.docstring_only_files - pr.formatting_only_files,
    )
    if native_out is not None:
        native_out.update(cov.native_files)
    if not cov.ok:
        return None, f"coverage tier declined: {cov.reason}"

    rule_block_filters: dict[tuple[str, int], dict[str, set[str]]] = {}
    for _, r in pairs:
        for key, prefix_to_waives in r.block_filters.items():
            dst = rule_block_filters.setdefault(key, {})
            for prefix, waives in prefix_to_waives.items():
                dst.setdefault(prefix, set()).update(waives)

    nd = ""
    if cov.no_data_funcs:
        shown = ", ".join(cov.no_data_funcs[:3])
        more = f" (+{len(cov.no_data_funcs) - 3})" if len(cov.no_data_funcs) > 3 else ""
        caller_bounded = set(cov.caller_bounded_funcs)
        skipped_no_row = {
            f
            for f in cov.no_data_funcs
            if f.endswith((" (unchanged since the DB commit)", "instrumented test)"))
        }
        fallback_count = len(set(cov.no_data_funcs) - caller_bounded - skipped_no_row)
        bound = {
            "file": "bounded to each file's whole test set",
            "functions": "bounded to each file's non-import functions",
            "importers": "bounded via importers",
            "ignore": "NOT bounded",
        }[effective_policy]
        bounds: list[str] = []
        if caller_bounded:
            bounds.append(f"{len(caller_bounded)} bounded via local callers")
        if fallback_count:
            bounds.append(f"{fallback_count} {bound}")
        nd = f"; new/uncovered function(s), {', '.join(bounds)}: {shown}{more}"

    known = selector._known_by_family() if native_mode != NATIVE_OFF else db.known_by_family()
    untrusted = selector.untrusted_families()
    removed, dropped, must_run_reasons = _build_narrowing(
        cov, stages, yaml_index, rule_block_filters, known, untrusted
    )
    # Multi-GPU stages are outside coverage selection; Groovy controls stage scheduling.
    dropped = {s for s in dropped if not _is_multi_gpu(s)}

    n_impacted = sum(len(v) for v in cov.impacted.values())
    n_removed = sum(len(v) for v in removed.values())
    narrowed = bool(removed or dropped)
    n_native = len(cov.native_files)
    n_py = len(residual) - n_native
    file_desc = (
        f"{n_py} core file(s) + {n_native} native"
        if (native_mode != NATIVE_OFF and n_native)
        else f"{len(residual)} core file(s)"
    )
    if narrowed:
        reason = (
            f"coverage: {file_desc}, {n_impacted} impacted test(s), "
            f"{cov.n_untrusted} untrusted forced-run; "
            f"removed {n_removed} case(s), dropped {len(dropped)} single-GPU stage(s){nd}"
        )
    else:
        reason = (
            f"coverage: {file_desc}, {n_impacted} impacted test(s), "
            f"{cov.n_untrusted} untrusted; nothing removable (all impacted / untrusted / not-in-DB){nd}"
        )
    result = CoverageTierResult(
        # single-GPU only; multi-GPU re-added in Groovy under MULTI_GPU_FILE_CHANGED gate
        affected_stages=({s for s in stages if not _is_multi_gpu(s)} - dropped)
        | {stage for _, rule in pairs for stage in rule.affected_stages},
        removed=removed,
        dropped=dropped,
        reason=reason,
        must_run_reasons=dict(must_run_reasons),
        detail={
            "source": "coverage",
            "files": len(residual),
            "impacted": n_impacted,
            "untrusted": cov.n_untrusted,
            "removed_cases": n_removed,
            "dropped_stages": len(dropped),
            "outcome": "narrowed" if narrowed else "nothing_removable",
            "no_data_policy": effective_policy,
            "no_diff_files": len(cov.no_diff_files),
            **(
                {"native_mode": native_mode, "native_files": n_native}
                if native_mode != NATIVE_OFF
                else {}
            ),
            **({"no_data_funcs": list(cov.no_data_funcs)} if cov.no_data_funcs else {}),
            **(
                {"caller_bounded_funcs": list(cov.caller_bounded_funcs)}
                if cov.caller_bounded_funcs
                else {}
            ),
        },
    )
    return result, result.reason


def write_coverage_test_db(
    src_dir: Path, out_dir: Path, removed: dict[tuple[str, int], set[str]]
) -> None:
    """Write narrowed YAMLs with removed entries dropped."""
    # Clear first: a leftover YAML from an earlier run would ship in the artifact.
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    context_files = find_context_files(src_dir)
    for stem in sorted({stem for stem, _ in removed}):
        src = context_files.get(stem)
        if src is None:
            continue
        data = yaml.safe_load(src.read_text()) or {}
        blocks = data.get(stem)
        if not isinstance(blocks, list):
            continue
        for i, block_data in enumerate(blocks):
            if not isinstance(block_data, dict):
                continue
            rm = removed.get((stem, i))
            if not rm:
                continue
            block_data["tests"] = [t for t in (block_data.get("tests") or []) if t not in rm]
        write_context_file(out_dir, data, stem, blocks)


def compute_coverage_stage_counts(
    affected_stages: set[str],
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    removed: dict[tuple[str, int], set[str]],
    durations: dict[str, float],
    target_seconds: int = TARGET_SHARD_SECONDS,
) -> tuple[dict[str, int], dict[str, int]]:
    """Return per-stage (kept-entry count, resized split count) for narrowed stages only."""
    avg = _avg_duration(durations)
    test_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for name in affected_stages:
        stage = stages.get(name)
        if stage is None:
            continue
        entries: list[str] = []
        had_removal = False
        for block in yaml_index.blocks:
            if block.yaml_stem != stage.yaml_stem or not block_matches_stage(block, stage):
                continue
            rm = removed.get((block.yaml_stem, block.block_index), set())
            if rm:
                had_removal = True
            entries.extend(t for t in block.tests if t not in rm)
        if not had_removal:
            continue
        test_counts[name] = len(entries)
        seconds = _estimate_entries_seconds(entries, durations, avg)
        split_counts[name] = max(1, min(math.ceil(seconds / target_seconds), stage.total_splits))
    return test_counts, split_counts
