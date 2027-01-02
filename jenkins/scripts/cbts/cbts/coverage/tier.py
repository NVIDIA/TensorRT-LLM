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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

from cbts.blocks import (
    TARGET_SHARD_SECONDS,
    Stage,
    YAMLIndex,
    _avg_duration,
    _entry_in_filter_subtree,
    _estimate_entries_seconds,
    block_matches_stage,
    durations_for_family,
    family_of_stage,
    filtered_entries,
    find_context_files,
    infer_stage_host_arch,
    is_never_pruned,
    normalize_test_id,
    served_stage_names,
    write_context_file,
)
from cbts.coverage.collection.pystart import REPOSITORY_ROOT
from cbts.coverage.collection.toolchain_probe import (
    DRIVER_WRAPPER_SYM_RE,
    NATIVE_HEADER_EXTS,
    ToolchainFacts,
    get_cached_repo_facts,
    merge_toolchain_facts,
    read_confined_repo_text,
)
from cbts.coverage.selection.dedup import deduplicate_gpu_entries, model_identities
from cbts.coverage.selection.native_file_selector import (
    CMD_NATIVE_MODE,
    check_native_file_auditable,
)
from cbts.coverage.selection.selector import (
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    CoverageSelector,
)
from cbts.coverage.selection.touch_db import TouchDB, canon, db_key, stage_family
from cbts.repository_reference import RepositoryReferenceIndex
from cbts.rules.base import PRInputs, RuleResult

__all__ = [
    "CMD_NATIVE_MODE",
    "CoverageSelector",
    "CoverageTierResult",
    "DEFAULT_NO_DATA_POLICY",
    "NO_DATA_POLICIES",
    "_build_narrowing",
    "apply_coverage_tier",
    "compute_coverage_stage_counts",
    "coverage_preflight",
    "merge_rule_block_filters",
    "open_db",
    "write_coverage_test_db",
]

_R_SAFE = "safe"
_R_IMPACTED = "impacted"
_R_UNTRUSTED = "untrusted"
_R_NO_DATA = "no_data"
_R_RULE_KEPT = "rule_kept"
_R_COARSE = "coarse"
_R_DEPENDENCY = "dependency_bound"


def open_db(path: str) -> TouchDB:
    return TouchDB.open(path)


def merge_rule_block_filters(
    pairs: Iterable[tuple[object, RuleResult]],
) -> dict[tuple[str, int], dict[str, set[str]]]:
    out: dict[tuple[str, int], dict[str, set[str]]] = {}
    for _, r in pairs:
        for key, prefix_to_waives in r.block_filters.items():
            dst = out.setdefault(key, {})
            for prefix, waives in prefix_to_waives.items():
                dst.setdefault(prefix, set()).update(waives)
    return out


@dataclass
class CoverageTierResult:
    affected_stages: set[str]
    removed: dict[tuple[str, int], set[str]] = field(default_factory=dict)
    dropped: set[str] = field(default_factory=set)
    reason: str = ""
    must_run_reasons: dict[str, int] = field(default_factory=dict)
    detail: dict[str, object] = field(default_factory=dict)
    coverage_dedup: dict[str, object] = field(default_factory=dict)
    entry_reasons: dict[tuple[str, int, str], str] = field(default_factory=dict)


def _resolve_toolchain_facts(db: object, repo_root: Path | None) -> ToolchainFacts | None:
    """Resolve dynamic `ToolchainFacts` from `TouchDB` metadata and repository probe.

    Returns `None` when no source yields source-reading tests (no probe-able checkout),
    so callers fail closed instead of narrowing without those couplings.
    """
    tf_fn = getattr(db, "toolchain_facts", None)
    db_facts: ToolchainFacts | None = tf_fn() if callable(tf_fn) else None
    if (
        db_facts is not None
        and db_facts.driver_wrapper_prefixes
        and db_facts.source_scan_prefix_map
    ):
        return db_facts
    probe_root = next(
        (
            str(c)
            for c in (repo_root, Path(REPOSITORY_ROOT), Path.cwd())
            if c is not None
            and (c / "cpp" / "tensorrt_llm").is_dir()
            and (c / "tests" / "unittest" / "_torch").is_dir()
        ),
        str(repo_root)
        if repo_root is not None and (repo_root / "tests" / "unittest").is_dir()
        else None,
    )
    repo_facts = get_cached_repo_facts(probe_root) if probe_root else None
    facts = merge_toolchain_facts(db_facts, repo_facts)
    return facts if facts is not None and facts.source_scan_prefix_map else None


_HEADER_LAUNCH_EXTS = NATIVE_HEADER_EXTS


def _is_driver_wrapper_launch_path(path: str, facts: ToolchainFacts) -> bool:
    """True if `path` touches `CUDADriverWrapper` handle-resolved kernel launch infrastructure.

    An empty prefix set (the probed tree has no `CUDADriverWrapper`) counts every path.
    Headers may transitively inline `CUDADriverWrapper` callers across translation units.
    """
    cf = canon(path)
    if cf.endswith(_HEADER_LAUNCH_EXTS):
        return True
    return not facts.driver_wrapper_prefixes or any(
        cf.startswith(p) if p.endswith("/") else cf == p for p in facts.driver_wrapper_prefixes
    )


def _forced_source_scan_targets(residual: Iterable[str], facts: ToolchainFacts) -> set[str]:
    """Return forced `unittest/...` paths from dynamic `ToolchainFacts`."""
    targets: set[str] = set()
    for raw_p in residual:
        cf = canon(raw_p)
        for pfx, ut_paths in facts.source_scan_prefix_map.items():
            if ToolchainFacts.matches_source_scan_key(pfx, cf):
                targets.update(ut_paths)
    return targets


def _unittest_entry_touches_target(entry: str, test_path: str) -> bool:
    """Return whether a unittest entry may execute ``test_path`` (including ``-k`` subsets)."""
    import shlex

    try:
        tokens = shlex.split(entry)
    except ValueError:
        return False
    if not tokens:
        return False
    entry_path = tokens[0].partition("::")[0]
    ignored: set[str] = set()
    for index, token in enumerate(tokens):
        if token.startswith("--ignore="):
            ignored.add(token.partition("=")[2])
        elif token == "--ignore" and index + 1 < len(tokens):
            ignored.add(tokens[index + 1])
    if any(test_path == path or test_path.startswith(f"{path}/") for path in ignored):
        return False
    if entry_path.endswith(".py"):
        return entry_path == test_path
    return test_path.startswith(f"{entry_path.rstrip('/')}/")


def _entry_reason(
    entry: str,
    served_families: list[str],
    keep_rule: set[str],
    cov,
    known: dict[str, set[str]],
    untrusted: set[str],
    *,
    has_native_residual: bool = False,
    forced_unittest_targets: set[str] | frozenset[str] = frozenset(),
) -> str:
    if entry in keep_rule:
        return _R_RULE_KEPT
    norm_e = normalize_test_id(entry)
    if has_native_residual and _entry_in_filter_subtree(entry, "cpp"):
        return _R_UNTRUSTED
    if forced_unittest_targets and any(
        _unittest_entry_touches_target(norm_e, tgt) for tgt in forced_unittest_targets
    ):
        return _R_UNTRUSTED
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


def _build_narrowing_with_reasons(
    cov,
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    pairs: Sequence[tuple[object, RuleResult]],
    known: dict[str, set[str]],
    untrusted: set[str],
    *,
    has_native_residual: bool,
    residual_files: Iterable[str],
    facts: ToolchainFacts,
) -> tuple[
    dict[tuple[str, int], set[str]],
    dict[tuple[str, int], set[str]],
    Counter,
    dict[tuple[str, int, str], str],
]:
    """Return safe removals, Tier-2-only candidates, counts, and per-entry reasons.

    Use the writer's filter semantics, including the whole-block fallback on no
    match. Whole-stage rule selections also protect every entry in that stage.
    The caller counts impacted entries and empty stages after the final decision.
    """
    forced_targets = _forced_source_scan_targets(residual_files, facts)
    whole_stages = {
        name for _, rule in pairs if not rule.block_filters for name in rule.affected_stages
    }
    removed: dict[tuple[str, int], set[str]] = {}
    tier2_entries: dict[tuple[str, int], set[str]] = {}
    must_run: Counter = Counter()
    entry_reasons: dict[tuple[str, int, str], str] = {}
    for block in yaml_index.blocks:
        served = served_stage_names(block, stages)
        served_families = sorted({stage_family(name) for name in served})
        key = (block.yaml_stem, block.block_index)
        skip_note = (
            "not omitted (no serving stage)"
            if not served
            else "not omitted (sanity check block)"
            if block.yaml_stem == "l0_sanity_check"
            else "not omitted (protected stage)"
            if any(map(is_never_pruned, served))
            else "not omitted (uninstrumented or protected stage family)"
            if any(f not in cov.skippable for f in served_families)
            else ""
        )
        if skip_note:
            for entry in block.tests:
                entry_reasons[(block.yaml_stem, block.block_index, entry)] = skip_note
            continue
        keep_rule = set(block.tests) if whole_stages.intersection(served) else set()
        for _, rule in pairs:
            if key in rule.block_filters:
                keep_rule.update(filtered_entries(block.tests, rule.block_filters[key]))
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
                forced_unittest_targets=forced_targets,
            )
            if reason == _R_SAFE:
                rm.add(entry)
                entry_reasons[(block.yaml_stem, block.block_index, entry)] = _R_SAFE
            else:
                if reason == _R_IMPACTED:
                    tier2_entries.setdefault(key, set()).add(entry)
                else:
                    must_run[reason] += 1
                entry_reasons[(block.yaml_stem, block.block_index, entry)] = (
                    f"not omitted ({reason})"
                )
        if rm:
            removed[key] = rm

    return removed, tier2_entries, must_run, entry_reasons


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
            total += len(block.tests)
            kept += sum(1 for entry in block.tests if entry not in rm)
        if total > 0 and kept == 0:
            dropped.add(name)
    return dropped


def _build_narrowing(
    cov,
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    pairs: Sequence[tuple[object, RuleResult]],
    known: dict[str, set[str]],
    untrusted: set[str],
) -> tuple[dict[tuple[str, int], set[str]], dict[tuple[str, int], set[str]], Counter]:
    removed, tier2_entries, must_run, _ = _build_narrowing_with_reasons(
        cov,
        stages,
        yaml_index,
        pairs,
        known,
        untrusted,
        has_native_residual=False,
        residual_files=(),
        facts=ToolchainFacts(),
    )
    return removed, tier2_entries, must_run


def coverage_preflight(
    pr: PRInputs,
    pairs: Sequence[tuple[object, RuleResult]],
    handled: set[str],
    *,
    native_mode: str = CMD_NATIVE_MODE,
    repo_root: Path | None = None,
    read_source: Callable[[str], str | None] | None = None,
) -> tuple[list[str], str]:
    residual = sorted(set(pr.changed_files) - handled)
    if any(result.scope is None for _, result in pairs):
        return residual, "coverage tier skipped: a rule forced fallback (scope=null)"
    if not residual:
        return residual, "coverage tier skipped: no residual (all files handled by rules)"
    metadata = {path for _, rule in pairs for path in rule.vendor_metadata}
    if native_mode == "off":
        for path in residual:
            if not path.endswith(".py") and path not in metadata:
                return residual, f"coverage tier declined: non-Python residual file: {path}"
        return residual, ""

    patch_map = pr.raw_diffs or pr.diffs
    source_reader = read_source
    nat_reader = read_source
    if source_reader is None and repo_root is not None:
        root = Path(repo_root)
        nat_reader = source_reader = lambda p: read_confined_repo_text(root, p)  # noqa: E731
    elif nat_reader is None:
        def_root = Path(REPOSITORY_ROOT)
        if all(
            read_confined_repo_text(def_root, p) is not None
            for p in residual
            if not p.endswith(".py") and p not in metadata
        ):
            nat_reader = lambda p: read_confined_repo_text(def_root, p)  # noqa: E731
        else:
            nat_reader = None

    for path in residual:
        if path in metadata:
            continue
        raw_patch = patch_map.get(path) or ""
        if path.endswith(".py"):
            if not raw_patch.strip() or (source_reader is not None and source_reader(path) is None):
                return residual, f"coverage tier declined: no usable diff: {path}"
        elif (audit_err := check_native_file_auditable(path, raw_patch, nat_reader)) is not None:
            return residual, f"coverage tier declined: {audit_err}"
    return residual, ""


def apply_coverage_tier(
    pr: PRInputs,
    pairs: Sequence[tuple[object, RuleResult]],
    handled: set[str],
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    repo_root: Path,
    db: TouchDB,
    no_data_policy: str = DEFAULT_NO_DATA_POLICY,
    collection_paths: dict | None = None,
    require_collection_paths: bool = False,
    *,
    native_mode: str = CMD_NATIVE_MODE,
    drift_changed_files: Iterable[str] | None = None,
    read_source: Callable[[str], str | None] | None = None,
    prechecked_residual: Iterable[str] | None = None,
) -> tuple[CoverageTierResult | None, str]:
    if prechecked_residual is None:
        residual, note = coverage_preflight(
            pr,
            pairs,
            handled,
            native_mode=native_mode,
            repo_root=repo_root,
            read_source=read_source,
        )
        if note:
            return None, note
    else:
        residual = list(prechecked_residual)

    if native_mode != "off" and db.has_native_file_v1():
        dl_inits = db.native_dlopen_initializer_files()
        for rp in residual:
            if rp.endswith(".py") and canon(rp) in dl_inits:
                return None, f"coverage tier declined: native_generator_input_changed: {rp}"

    selector = CoverageSelector(
        db,
        repo_root,
        no_data_policy=no_data_policy,
        native_mode=native_mode,
        drift_changed_files=drift_changed_files,
        read_source=read_source,
        allow_shared_state_sanity=True,
        allow_import_sanity=True,
    )
    metadata = {path for _, rule in pairs for path in rule.vendor_metadata}
    vendors = {pair for _, rule in pairs for pair in rule.vendor_scopes}
    whole_files: set[str] = set()
    vendor_tests: set[str] = set()
    python_files = [p for p in residual if p.endswith(".py")]
    native_files = [p for p in residual if not p.endswith(".py") and p not in metadata]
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
        missing_managed = sorted(p for p in managed if not (repo_root / p).is_file())
        if missing_managed:
            return None, f"coverage tier declined: no usable diff: {missing_managed[0]}"
        vendor_tests = RepositoryReferenceIndex(repo_root).test_importers(managed)
        python_files = [p for p in residual if p.endswith(".py") and p not in managed]

    renamed: dict[str, str] = {}
    missing = {p for p in python_files if not db.file_has_touch_rows(p)}
    if missing and (require_collection_paths or collection_paths is not None):
        if not collection_paths or not isinstance(collection_paths.get("renames"), dict):
            return None, "coverage tier declined: missing collection path metadata"
        patterns = collection_paths.get("include")
        if not isinstance(patterns, list) or not patterns:
            return None, "coverage tier declined: incomplete collection path metadata"
        for path in sorted(missing):
            old = collection_paths["renames"].get(path, path)
            if not any(fnmatchcase(old, pattern) for pattern in patterns):
                return None, f"coverage tier declined: outside coverage collection: {old}"
            if old != path:
                renamed[path] = old
    moved = set(renamed) | set(renamed.values())
    # Imports during test collection can precede the first attributed test context.
    importers = RepositoryReferenceIndex(repo_root).test_importers(missing | moved)
    cov = selector.decide(
        python_files + native_files,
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
        bounds = (
            [f"{len(caller_bounded)} bounded via local callers"] if caller_bounded else []
        ) + ([f"{fallback_count} {bound}"] if fallback_count else [])
        nd = f"; new/uncovered function(s), {', '.join(bounds)}: {shown}{more}"

    known = (
        py_kbf()
        if native_mode == "off" and callable(py_kbf := getattr(db, "python_known_by_family", None))
        else db.known_by_family()
    )
    try:
        untrusted = selector.untrusted_families(
            include_zero_python=bool(python_files or whole_files)
        )
    except TypeError:
        untrusted = selector.untrusted_families()
    if native_mode == "off":
        facts = ToolchainFacts()
    elif (facts := _resolve_toolchain_facts(db, repo_root)) is None:
        return None, "coverage tier declined: repository source-scan facts unavailable"
    has_native_residual = bool(native_files)
    cov_for_narrowing = cov
    if has_native_residual:
        eligible_fams = set(db.native_covered_stage_families(groovy_stages=stages))
        covered_host_archs = db.native_host_archs()
        eligible_fams -= {
            stage_family(s.name)
            for s in stages.values()
            if infer_stage_host_arch(s.name, stages) not in covered_host_archs
        }
        if not db.has_driver_wrapper_hook():
            eff_reader = read_source or (lambda p: read_confined_repo_text(repo_root, p))
            patch_map = pr.raw_diffs or pr.diffs
            if any(_is_driver_wrapper_launch_path(p, facts) for p in residual) or any(
                not p.endswith(".py")
                and p not in metadata
                and (
                    (rtxt := eff_reader(p)) is None
                    or bool(DRIVER_WRAPPER_SYM_RE.search(rtxt))
                    or bool(DRIVER_WRAPPER_SYM_RE.search(patch_map.get(p) or ""))
                )
                for p in residual
            ):
                eligible_fams.clear()
        cov_for_narrowing = replace(
            cov,
            skippable={f: sset for f, sset in cov.skippable.items() if f in eligible_fams},
        )

    removed, tier2_entries, must_run_reasons, entry_reasons = _build_narrowing_with_reasons(
        cov_for_narrowing,
        stages,
        yaml_index,
        pairs,
        known,
        untrusted,
        has_native_residual=has_native_residual,
        residual_files=residual,
        facts=facts,
    )
    dedup = {}
    dedup_summary = {}
    n_deduplicated = 0
    # Future native tiers must contribute their own evidence before participating.
    if all(path.endswith(".py") for path in residual):
        # Mixed hits must match the same declaration evidence, even when their
        # runtime hit comes from another file. Declaration-only hits stay protected.
        projection = (
            cov.changed_function_tests
            | cov.consumer_function_tests
            | cov.declaration_function_tests
        )
        duplicates, dedup = deduplicate_gpu_entries(
            projection,
            stages,
            yaml_index,
            tier2_entries,
            untrusted,
            models=model_identities(db) if projection and tier2_entries else {},
        )
        for key, entries in duplicates.items():
            removed.setdefault(key, set()).update(entries)
            for entry in entries:
                entry_reasons[(key[0], key[1], entry)] = "gpu_duplicate"
        n_deduplicated = dedup["removed_cases"]
        dedup["applied"] = True
        # Only scalar fields may travel in the Jenkins testFilter parameter.
        dedup_summary = {
            "keep_ratio": dedup["keep_ratio"],
            "applied": True,
            "removed_cases": n_deduplicated,
            "unknown_model_entries": dedup["unknown_model_entries"],
            "group_count": len(dedup["groups"]),
        }
    dropped = _empty_stages(stages, yaml_index, removed)
    if tier2_entries:
        must_run_reasons[_R_IMPACTED] = sum(map(len, tier2_entries.values())) - n_deduplicated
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
    result = CoverageTierResult(
        affected_stages=(set(stages) - dropped)
        | {stage for _, rule in pairs for stage in rule.affected_stages},
        removed=removed,
        dropped=dropped,
        reason=reason,
        must_run_reasons=dict(must_run_reasons),
        coverage_dedup=dedup,
        detail={
            "source": "coverage",
            **(
                {"import_sanity_files": sorted(cov.import_sanity_files)}
                if cov.import_sanity_files
                else {}
            ),
            **(
                {"expanded_import_files": cov.expanded_import_files}
                if cov.expanded_import_files
                else {}
            ),
            **({"shared_state_sanity": cov.shared_state_sanity} if cov.shared_state_sanity else {}),
            "files": len(residual),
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
        entry_reasons=entry_reasons,
    )
    return result, result.reason


def write_coverage_test_db(
    src_dir: Path, out_dir: Path, removed: dict[tuple[str, int], set[str]]
) -> None:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    context_files = find_context_files(src_dir)
    for stem in sorted({stem for stem, _ in removed}):
        if (src := context_files.get(stem)) is None:
            continue
        data = yaml.safe_load(src.read_text()) or {}
        if not isinstance(blocks := data.get(stem), list):
            continue
        for i, block_data in enumerate(blocks):
            if isinstance(block_data, dict) and (rm := removed.get((stem, i))):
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
    avg = _avg_duration(durations)
    test_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for name in affected_stages:
        if (stage := stages.get(name)) is None:
            continue
        entries: list[str] = []
        had_removal = False
        for block in yaml_index.blocks:
            if block.yaml_stem != stage.yaml_stem or not block_matches_stage(block, stage):
                continue
            rm = removed.get((block.yaml_stem, block.block_index), set())
            had_removal = had_removal or bool(rm)
            entries.extend(t for t in block.tests if t not in rm)
        if not had_removal:
            continue
        test_counts[name] = len(entries)
        family_durations = durations_for_family(durations, stage_durations, family_of_stage(name))
        seconds = _estimate_entries_seconds(entries, family_durations, avg)
        split_counts[name] = max(1, min(math.ceil(seconds / target_seconds), stage.total_splits))
    return test_counts, split_counts
