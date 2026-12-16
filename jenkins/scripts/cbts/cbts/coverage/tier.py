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
import shutil
from collections import Counter
from dataclasses import dataclass, field, replace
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
    normalize_test_id,
    write_context_file,
)
from cbts.coverage.selection.native_file_selector import DEFAULT_NATIVE_MODE
from cbts.coverage.selection.selector import (
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    CoverageSelector,
)

__all__ = [
    "CoverageSelector",
    "CoverageTierResult",
    "DEFAULT_NATIVE_MODE",
    "DEFAULT_NO_DATA_POLICY",
    "NO_DATA_POLICIES",
    "apply_coverage_tier",
    "compute_coverage_stage_counts",
    "coverage_preflight",
    "open_db",
    "write_coverage_test_db",
]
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
_ARM_STAGE_TOKENS: tuple[str, ...] = ("GH200", "GB200", "GB300", "SBSA", "-arm-", "aarch64")


def _stage_host_arch(stage: Stage) -> str:
    if stage.cpu_arch == "sbsa" or any(tok in stage.name for tok in _ARM_STAGE_TOKENS):
        return "aarch64"
    return "x86_64"


def _entry_reason(
    entry: str,
    served_families: list[str],
    keep_rule: set[str],
    cov,
    known: dict[str, set[str]],
    untrusted: set[str],
    *,
    has_native_residual: bool = False,
) -> str:
    """Return SAFE or the must-run cause for a candidate YAML entry, keyed by stage family."""
    if entry in keep_rule:
        return _R_RULE_KEPT
    if has_native_residual:
        norm_e = normalize_test_id(entry)
        if norm_e == "cpp" or norm_e.startswith(
            ("cpp/test_unit_tests.py", "cpp/test_multi_gpu.py")
        ):
            # Pure-C++ GoogleTest child executables call CPU C++ symbols directly without
            # crossing Python bindings; keep C++ wrapper entries unpruned on C++ product edits.
            return _R_UNTRUSTED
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
    *,
    has_native_residual: bool = False,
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
        # Shared blocks must preserve multi-node cases, even if the DB has rows.
        if (
            not served
            or any("_Nodes" in name for name in served)
            or any(f not in instrumented for f in served_families)
        ):
            continue
        key = (block.yaml_stem, block.block_index)
        keep_rule = rule_kept.get(key, set())
        rm: set[str] = set()
        for entry in block.tests:
            reason = _entry_reason(
                entry,
                served_families,
                keep_rule,
                cov,
                known,
                untrusted,
                has_native_residual=has_native_residual,
            )
            if reason == _R_SAFE:
                rm.add(entry)
            else:
                must_run[reason] += 1
        if rm:
            removed[key] = rm

    dropped: set[str] = set()
    for name, stage in stages.items():
        if "_Nodes" in name or stage_family(name) not in instrumented:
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
        return residual, "coverage tier skipped: no residual (all files handled by rules)"
    if native_mode == "off":
        for path in residual:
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
    no_data_policy: str = DEFAULT_NO_DATA_POLICY,
    *,
    native_mode: str = DEFAULT_NATIVE_MODE,
    drift_changed_files: set[str] | None = None,
) -> tuple[CoverageTierResult | None, str]:
    """Return (narrowing, note); narrowing is None when the tier keeps the Tier-1 result."""
    residual, note = coverage_preflight(pr, pairs, handled, native_mode=native_mode)
    if note:
        return None, note

    selector = CoverageSelector(
        db,
        repo_root,
        no_data_policy=no_data_policy,
        native_mode=native_mode,
        drift_changed_files=drift_changed_files,
    )
    cov = selector.decide(residual, pr.raw_diffs or pr.diffs, selection_diffs=pr.diffs)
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
        fallback_count = len(set(cov.no_data_funcs) - caller_bounded)
        bound = {
            "file": "bounded to each file's whole test set",
            "importers": "bounded via importers",
            "ignore": "NOT bounded",
        }[no_data_policy]
        bounds: list[str] = []
        if caller_bounded:
            bounds.append(f"{len(caller_bounded)} bounded via local callers")
        if fallback_count:
            bounds.append(f"{fallback_count} {bound}")
        nd = f"; new/uncovered function(s), {', '.join(bounds)}: {shown}{more}"

    known = db.known_by_family()
    untrusted = selector.untrusted_families()
    has_native_residual = any(not p.endswith(".py") for p in residual)
    cov_for_narrowing = cov
    if has_native_residual:
        # 1) GPU independence + cautious probe-health guard: only prune GPU stage families
        #    that actually recorded `<native>` runtime rows in `TouchDB`.
        eligible_fams = set(db.native_covered_stage_families())
        # 2) CPU host-arch guard: if only one host CPU build graph was fused (e.g. `x86_64`
        #    without `aarch64`), keep the uncovered CPU architecture's stages in full.
        covered_host_archs = db.native_host_archs()
        if covered_host_archs:
            uncovered_fams = {
                stage_family(s.name)
                for s in stages.values()
                if _stage_host_arch(s) not in covered_host_archs
            }
            eligible_fams -= uncovered_fams
        cov_for_narrowing = replace(
            cov,
            skippable={f: sset for f, sset in cov.skippable.items() if f in eligible_fams},
        )
    removed, dropped, must_run_reasons = _build_narrowing(
        cov_for_narrowing,
        stages,
        yaml_index,
        rule_block_filters,
        known,
        untrusted,
        has_native_residual=has_native_residual,
    )
    n_impacted = sum(len(v) for v in cov.impacted.values())
    n_removed = sum(len(v) for v in removed.values())
    narrowed = bool(removed or dropped)
    if narrowed:
        reason = (
            f"coverage: {len(residual)} core file(s), {n_impacted} impacted test(s), "
            f"{cov.n_untrusted} untrusted forced-run; "
            f"removed {n_removed} case(s), dropped {len(dropped)} single-node stage(s){nd}"
        )
    else:
        reason = (
            f"coverage: {len(residual)} core file(s), {n_impacted} impacted test(s), "
            f"{cov.n_untrusted} untrusted; nothing removable (all impacted / untrusted / not-in-DB){nd}"
        )
    result = CoverageTierResult(
        affected_stages=(set(stages) - dropped)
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
            "no_data_policy": no_data_policy,
            "no_diff_files": len(cov.no_diff_files),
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
