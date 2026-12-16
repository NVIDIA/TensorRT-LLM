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
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cbts.blocks import (
    TARGET_SHARD_SECONDS,
    Stage,
    YAMLIndex,
    _avg_duration,
    _estimate_entries_seconds,
    block_matches_stage,
    durations_for_family,
    family_of_stage,
    filtered_entries,
    find_context_files,
    is_never_pruned,
    served_stage_names,
    write_context_file,
)
from cbts.coverage.selection.dedup import deduplicate_gpu_entries, model_identities
from cbts.coverage.selection.selector import (  # noqa: F401
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    CoverageSelector,
)
from cbts.coverage.selection.touch_db import TouchDB, db_key, stage_family
from cbts.repository_reference import RepositoryReferenceIndex
from cbts.rules._helpers import reconstruct_diff_pre_image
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
_R_DEPENDENCY = "dependency_bound"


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
    # Check all families before returning an earlier family's direct-hit reason.
    if any(dbk in cov.dependency_impacted.get(family, set()) for family in served_families):
        return _R_DEPENDENCY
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
    pairs: list[tuple[object, RuleResult]],
    known: dict[str, set[str]],
    untrusted: set[str],
) -> tuple[dict[tuple[str, int], set[str]], dict[tuple[str, int], set[str]], Counter]:
    """Return safe removals, Tier-2-only candidates and counts for protected entries.

    Use the writer's filter semantics, including the whole-block fallback on no
    match. Whole-stage rule selections also protect every entry in that stage.
    The caller counts impacted entries and empty stages after the final decision.
    """
    whole_stages = {
        name for _, rule in pairs if not rule.block_filters for name in rule.affected_stages
    }
    removed: dict[tuple[str, int], set[str]] = {}
    tier2_entries: dict[tuple[str, int], set[str]] = {}
    must_run = Counter()
    for block in yaml_index.blocks:
        served = served_stage_names(block, stages)
        served_families = sorted({stage_family(name) for name in served})
        if (
            block.yaml_stem == "l0_sanity_check"
            or not served
            or any("_Nodes" in name for name in served)
            or any(f not in instrumented for f in served_families)
        ):
            continue
        key = (block.yaml_stem, block.block_index)
        keep_rule = set(block.tests) if whole_stages.intersection(served) else set()
        for _, rule in pairs:
            if key in rule.block_filters:
                keep_rule.update(filtered_entries(block.tests, rule.block_filters[key]))
        rm: set[str] = set()
        for entry in block.tests:
            reason = _entry_reason(entry, served_families, keep_rule, cov, known, untrusted)
            if reason == _R_SAFE:
                rm.add(entry)
            elif reason == _R_IMPACTED:
                tier2_entries.setdefault(key, set()).add(entry)
            else:
                must_run[reason] += 1
        if rm:
            removed[key] = rm

    return removed, tier2_entries, must_run


def _empty_stages(
    stages: dict[str, Stage], yaml_index: YAMLIndex, removed: dict[tuple[str, int], set[str]]
) -> set[str]:
    """Find stages where the final selection removes every entry."""
    dropped: set[str] = set()
    for name, stage in stages.items():
        if is_never_pruned(name):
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
    return dropped


def coverage_preflight(
    pr: PRInputs,
    pairs: list[tuple[object, RuleResult]],
    handled: set[str],
) -> tuple[list[str], str]:
    """Return the Tier-2 residual and any reason it cannot be audited."""
    residual = sorted(set(pr.changed_files) - handled)
    if any(result.scope is None for _, result in pairs):
        return residual, "coverage tier skipped: a rule forced fallback (scope=null)"
    if not residual:
        return residual, "coverage tier skipped: no residual (all files handled by rules)"
    metadata = {path for _, rule in pairs for path in rule.vendor_metadata}
    for path in residual:
        if not path.endswith(".py") and path not in metadata:
            return residual, f"coverage tier declined: non-Python residual file: {path}"
    return residual, ""


def _removed_modules(repo: Path, paths: list[str], patches: dict[str, str]) -> set[str]:
    """Identify complete deletions and paired forge rename patches in the package."""
    modules = {p for p in paths if p.startswith("tensorrt_llm/") and p.endswith(".py")}
    removed = set()
    for path in modules:
        patch = patches.get(path)
        if not patch or (repo / path).exists() or (repo / path).is_symlink():
            continue
        if re.search(
            r"^@@ -1(?:,\d+)? \+0,0 @@", patch, re.MULTILINE
        ) and reconstruct_diff_pre_image("", patch):
            removed.add(path)
            continue
        # Jenkins can supply the same patch for both sides of a rename.
        destinations = [p for p in modules if patches.get(p) == patch and (repo / p).is_file()]
        if len(destinations) != 1:
            continue
        destination = destinations[0]
        try:
            source = (repo / destination).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if reconstruct_diff_pre_image(source, patch) is not None:
            removed.update((path, destination))
    return removed


def _previous_paths(repo: Path, commit: str | None, missing: set[str]) -> dict[str, str]:
    """Look for paths renamed since collection when the checkout has both Git trees."""
    if not missing or not commit or not re.fullmatch(r"[0-9a-fA-F]{7,64}", commit):
        return {}
    try:
        output = subprocess.run(
            [
                "git",
                "diff",
                "--no-ext-diff",
                "--find-renames",
                "--diff-filter=R",
                "--name-status",
                "-z",
                commit,
                "HEAD",
                "--",
                "*.py",
            ],
            cwd=repo,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    fields = output.decode("utf-8", errors="surrogateescape").split("\0")
    return {new: old for old, new in zip(fields[1::3], fields[2::3]) if new in missing}


def apply_coverage_tier(
    pr: PRInputs,
    pairs: list[tuple[object, RuleResult]],
    handled: set[str],
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    repo_root: Path,
    db: TouchDB,
    no_data_policy: str = DEFAULT_NO_DATA_POLICY,
    coverage_commit: str | None = None,
) -> tuple[CoverageTierResult | None, str]:
    """Return (narrowing, note); narrowing is None when the tier keeps the Tier-1 result."""
    residual, note = coverage_preflight(pr, pairs, handled)
    if note:
        return None, note

    selector = CoverageSelector(
        db,
        repo_root,
        no_data_policy=no_data_policy,
        allow_shared_state_sanity=True,
        import_sanity_files={
            path
            for _, rule in pairs
            for path in rule.import_sanity_files | rule.import_coverage_files
        },
    )
    vendors = {pair for _, rule in pairs for pair in rule.vendor_scopes}
    whole_files: set[str] = set()
    vendor_tests: set[str] = set()
    python_files = residual
    if vendors:
        recorded = db.file_paths()
        scopes = {scope for pair in vendors for scope in pair}
        for old, new in vendors:
            matches = {p for p in recorded if old.matches(p) or new.matches(p)}
            if not any(db.file_has_touch_rows(p) for p in matches):
                return None, f"coverage tier declined: no vendor coverage: {old.destination}"
            whole_files.update(matches)
        # A test can import a constant before collection assigns a test context.
        managed = {
            p for p in pr.changed_files if p.endswith(".py") and any(s.matches(p) for s in scopes)
        }
        vendor_tests = RepositoryReferenceIndex(repo_root).test_importers(managed)
        python_files = [p for p in residual if p.endswith(".py") and p not in managed]
    patches = pr.raw_diffs or pr.diffs
    removed_modules = _removed_modules(repo_root, python_files, patches)
    python_files = [p for p in python_files if p not in removed_modules]
    if not coverage_commit and isinstance(db, TouchDB):
        coverage_commit = db.collection_commit()
    missing = {p for p in python_files if coverage_commit and not db.file_has_touch_rows(p)}
    renamed = _previous_paths(repo_root, coverage_commit, missing)
    moved = removed_modules | set(renamed) | set(renamed.values())
    importers = RepositoryReferenceIndex(repo_root).test_importers(moved) if moved else set()
    cov = selector.decide(
        python_files,
        pr.raw_diffs or pr.diffs,
        selection_diffs=pr.diffs,
        whole_files=whole_files | moved,
        test_importers=vendor_tests | importers,
    )
    if not cov.ok:
        return None, f"coverage tier declined: {cov.reason}"

    nd = ""
    if cov.no_data_funcs:
        shown = ", ".join(cov.no_data_funcs[:3])
        more = f" (+{len(cov.no_data_funcs) - 3})" if len(cov.no_data_funcs) > 3 else ""
        caller_bounded = set(cov.caller_bounded_funcs)
        fallback_count = len(set(cov.no_data_funcs) - caller_bounded)
        bound = {
            "file": "bounded to all file touches",
            "importers": "bounded via importers",
            "ignore": "NOT bounded",
        }[no_data_policy]
        bounds: list[str] = []
        if caller_bounded:
            bounds.append(f"{len(caller_bounded)} bounded via local callers")
        if fallback_count:
            bounds.append(f"{fallback_count} {bound}")
        nd = f"; new/uncovered function(s), {', '.join(bounds)}: {shown}{more}"

    sanity_files = cov.import_sanity_files | {
        path for _, rule in pairs for path in rule.import_sanity_files
    }
    known = db.known_by_family()
    untrusted = selector.untrusted_families()
    removed, tier2_entries, must_run_reasons = _build_narrowing(
        cov, stages, yaml_index, pairs, known, untrusted
    )
    n_impacted = sum(len(v) for v in cov.impacted.values())
    n_removed = sum(len(v) for v in removed.values())
    narrowed = bool(removed or dropped)
    if narrowed:
        reason = (
            f"coverage: {len(residual)} core file(s), {n_impacted} impacted test(s), "
            f"{cov.n_untrusted} untrusted forced-run; "
            f"removed {n_removed} case(s) ({n_deduplicated} GPU duplicates), "
            f"dropped {len(dropped)} single-node stage(s){nd}"
        )
    else:
        reason = (
            f"coverage: {len(residual)} core file(s), {n_impacted} impacted test(s), "
            f"{cov.n_untrusted} untrusted; nothing removable (all impacted / untrusted / not-in-DB){nd}"
        )
    has_import_rule = any(
        rule.import_sanity_files or rule.import_coverage_files for _, rule in pairs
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
            **(
                {"import_sanity_files": sorted(sanity_files)}
                if has_import_rule or sanity_files
                else {}
            ),
            **({"shared_state_sanity": cov.shared_state_sanity} if cov.shared_state_sanity else {}),
            "files": len(residual),
            **({"removed_or_renamed_modules": sorted(removed_modules)} if removed_modules else {}),
            **({"coverage_previous_paths": renamed} if renamed else {}),
            **({"module_test_importers": sorted(importers)} if importers else {}),
            **({"vendor_coverage_files": sorted(whole_files)} if vendors else {}),
            **({"vendor_test_importers": sorted(vendor_tests)} if vendor_tests else {}),
            "impacted": n_impacted,
            "changed_functions": len(cov.changed_function_tests),
            "declaration_functions": len(cov.declaration_function_tests),
            "consumer_functions": len(cov.consumer_function_tests),
            "dependency_protected_tests": sum(
                len(tests) for tests in cov.dependency_impacted.values()
            ),
            "untrusted": cov.n_untrusted,
            "removed_cases": n_removed,
            **({"dedup": dedup_summary} if dedup_summary else {}),
            "dropped_stages": len(dropped),
            "outcome": "narrowed" if narrowed else "nothing_removable",
            "no_data_policy": no_data_policy,
            "no_diff_files": len(cov.no_diff_files),
            **({"zero_touch_files": sorted(cov.zero_touch_files)} if cov.zero_touch_files else {}),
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
    stage_durations: dict[str, dict[str, float]] | None = None,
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
        family_durations = durations_for_family(durations, stage_durations, family_of_stage(name))
        seconds = _estimate_entries_seconds(entries, family_durations, avg)
        split_counts[name] = max(1, min(math.ceil(seconds / target_seconds), stage.total_splits))
    return test_counts, split_counts
