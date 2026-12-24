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
from collections.abc import Callable, Iterable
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
    infer_stage_host_arch,
    normalize_test_id,
    write_context_file,
)
from cbts.coverage.collection.pystart import REPOSITORY_ROOT
from cbts.coverage.collection.toolchain_probe import (
    ToolchainFacts,
    get_cached_repo_facts,
    merge_toolchain_facts,
)
from cbts.coverage.selection.native_file_selector import (
    DEFAULT_NATIVE_MODE,
    check_native_file_auditable,
)
from cbts.coverage.selection.selector import (
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    CoverageSelector,
)
from cbts.coverage.selection.touch_db import TouchDB, canon, db_key, stage_family
from cbts.rules.base import PRInputs, RuleResult

__all__ = [
    "CoverageSelector",
    "CoverageTierResult",
    "DEFAULT_NATIVE_MODE",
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
    entry_reasons: dict[tuple[str, int, str], str] = field(default_factory=dict)


def _rule_kept_entries(block, prefix_to_waives: dict[str, set[str]]) -> set[str]:
    kept: set[str] = set()
    for t in block.tests:
        matched = {
            w
            for prefix, waives in prefix_to_waives.items()
            if _entry_in_filter_subtree(t, prefix)
            for w in waives
        }
        if matched and any(_entry_applies_to_waive(t, w) for w in matched):
            kept.add(t)
    return kept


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


_HEADER_LAUNCH_EXTS = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".inc", ".tpp", ".ipp")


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
    rule_block_filters: dict[tuple[str, int], dict[str, set[str]]],
    known: dict[str, set[str]],
    untrusted: set[str],
    *,
    has_native_residual: bool,
    residual_files: Iterable[str],
    facts: ToolchainFacts,
) -> tuple[dict[tuple[str, int], set[str]], set[str], Counter, dict[tuple[str, int, str], str]]:
    instrumented = {f for f in cov.skippable if not f.startswith(ALWAYS_RUN_STAGE_PREFIX)}
    rule_kept = {
        key: _rule_kept_entries(b, rule_block_filters[key])
        for b in yaml_index.blocks
        if (key := (b.yaml_stem, b.block_index)) in rule_block_filters
    }
    forced_targets = _forced_source_scan_targets(residual_files, facts)

    removed: dict[tuple[str, int], set[str]] = {}
    must_run: Counter = Counter()
    entry_reasons: dict[tuple[str, int, str], str] = {}
    for block in yaml_index.blocks:
        served = [
            s.name
            for s in stages.values()
            if s.yaml_stem == block.yaml_stem and block_matches_stage(block, s)
        ]
        served_families = sorted({stage_family(name) for name in served})
        key = (block.yaml_stem, block.block_index)
        skip_note = (
            "not omitted (no serving stage)"
            if not served
            else "not omitted (multi-node stage)"
            if any("_Nodes" in name for name in served)
            else "not omitted (always-run CPU stage)"
            if any(f.startswith(ALWAYS_RUN_STAGE_PREFIX) for f in served_families)
            else "not omitted (uninstrumented or protected stage family)"
            if any(f not in instrumented for f in served_families)
            else ""
        )
        if skip_note:
            for entry in block.tests:
                entry_reasons[(block.yaml_stem, block.block_index, entry)] = skip_note
            continue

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
                forced_unittest_targets=forced_targets,
            )
            if reason == _R_SAFE:
                rm.add(entry)
                entry_reasons[(block.yaml_stem, block.block_index, entry)] = _R_SAFE
            else:
                must_run[reason] += 1
                entry_reasons[(block.yaml_stem, block.block_index, entry)] = (
                    f"not omitted ({reason})"
                )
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
            total += len(block.tests)
            kept += sum(1 for entry in block.tests if entry not in rm)
        if total > 0 and kept == 0:
            dropped.add(name)
    return removed, dropped, must_run, entry_reasons


def _build_narrowing(
    cov,
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    rule_block_filters: dict[tuple[str, int], dict[str, set[str]]],
    known: dict[str, set[str]],
    untrusted: set[str],
) -> tuple[dict[tuple[str, int], set[str]], set[str], Counter]:
    removed, dropped, must_run, _ = _build_narrowing_with_reasons(
        cov,
        stages,
        yaml_index,
        rule_block_filters,
        known,
        untrusted,
        has_native_residual=False,
        residual_files=(),
        facts=ToolchainFacts(),
    )
    return removed, dropped, must_run


def _read_repo_file(repo_root: Path, rel_path: str) -> str | None:
    try:
        with (repo_root / rel_path).open("r", encoding="utf-8", newline="") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return None


def coverage_preflight(
    pr: PRInputs,
    pairs: list[tuple[object, RuleResult]],
    handled: set[str],
    *,
    native_mode: str = DEFAULT_NATIVE_MODE,
    repo_root: Path | None = None,
    read_source: Callable[[str], str | None] | None = None,
) -> tuple[list[str], str]:
    residual = sorted(set(pr.changed_files) - handled)
    if any(result.scope is None for _, result in pairs):
        return residual, "coverage tier skipped: a rule forced fallback (scope=null)"
    if not residual:
        return (
            residual,
            "coverage tier skipped: no residual (all files handled by rules)",
        )
    if native_mode == "off":
        for path in residual:
            if not path.endswith(".py"):
                return (
                    residual,
                    f"coverage tier declined: non-Python residual file: {path}",
                )
        return residual, ""

    patch_map = pr.raw_diffs or pr.diffs
    source_reader = read_source
    nat_reader = read_source
    if source_reader is None and repo_root is not None:
        root = Path(repo_root)
        nat_reader = source_reader = lambda p: _read_repo_file(root, p)  # noqa: E731
    elif nat_reader is None:
        def_root = Path(REPOSITORY_ROOT)
        nat_reader = lambda p: _read_repo_file(def_root, p) if (def_root / p).is_file() else None  # noqa: E731
        if all((def_root / p).is_file() for p in residual if not p.endswith(".py")):
            pass
        else:
            nat_reader = None

    for path in residual:
        raw_patch = patch_map.get(path) or ""
        if path.endswith(".py"):
            if not raw_patch.strip() or (source_reader is not None and source_reader(path) is None):
                return residual, f"coverage tier declined: no usable diff: {path}"
        elif (audit_err := check_native_file_auditable(path, raw_patch, nat_reader)) is not None:
            return residual, f"coverage tier declined: {audit_err}"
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
            if rp.endswith(".py") and rp.replace("\\", "/").lstrip("./") in dl_inits:
                return None, f"coverage tier declined: native_generator_input_changed: {rp}"

    selector = CoverageSelector(
        db,
        repo_root,
        no_data_policy=no_data_policy,
        native_mode=native_mode,
        drift_changed_files=drift_changed_files,
        read_source=read_source,
    )
    cov = selector.decide(residual, pr.raw_diffs or pr.diffs, selection_diffs=pr.diffs)
    if not cov.ok:
        return None, f"coverage tier declined: {cov.reason}"

    rule_block_filters = merge_rule_block_filters(pairs)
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
        bounds = (
            [f"{len(caller_bounded)} bounded via local callers"] if caller_bounded else []
        ) + ([f"{fallback_count} {bound}"] if fallback_count else [])
        nd = f"; new/uncovered function(s), {', '.join(bounds)}: {shown}{more}"

    known = db.known_by_family()
    untrusted = selector.untrusted_families()
    if (facts := _resolve_toolchain_facts(db, repo_root)) is None:
        return None, "coverage tier declined: repository source-scan facts unavailable"
    has_native_residual = any(not p.endswith(".py") for p in residual)
    if native_mode != "off":
        dl_fn = getattr(db, "native_dlopen_initializer_files", None)
        if callable(dl_fn) and (dl_init_set := dl_fn()):
            for rpath in residual:
                if canon(rpath) in dl_init_set:
                    return None, f"coverage tier declined: native_dlopen_initializer: {rpath}"
    cov_for_narrowing = cov
    if has_native_residual:
        eligible_fams = set(db.native_covered_stage_families(groovy_stages=stages))
        covered_host_archs = db.native_host_archs()
        eligible_fams -= {
            stage_family(s.name)
            for s in stages.values()
            if infer_stage_host_arch(s.name, stages) not in covered_host_archs
        }
        if (
            any(_is_driver_wrapper_launch_path(p, facts) for p in residual)
            and not db.has_driver_wrapper_hook()
        ):
            eligible_fams.clear()
        cov_for_narrowing = replace(
            cov,
            skippable={f: sset for f, sset in cov.skippable.items() if f in eligible_fams},
        )

    removed, dropped, must_run_reasons, entry_reasons = _build_narrowing_with_reasons(
        cov_for_narrowing,
        stages,
        yaml_index,
        rule_block_filters,
        known,
        untrusted,
        has_native_residual=has_native_residual,
        residual_files=residual,
        facts=facts,
    )
    n_impacted = sum(len(v) for v in cov.impacted.values())
    n_removed = sum(len(v) for v in removed.values())
    narrowed = bool(removed or dropped)
    tail = (
        f"{cov.n_untrusted} untrusted forced-run; "
        f"removed {n_removed} case(s), dropped {len(dropped)} single-node stage(s){nd}"
        if narrowed
        else f"{cov.n_untrusted} untrusted; nothing removable (all impacted / untrusted / not-in-DB){nd}"
    )
    reason = f"coverage: {len(residual)} core file(s), {n_impacted} impacted test(s), {tail}"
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
        if had_removal:
            test_counts[name] = len(entries)
            seconds = _estimate_entries_seconds(entries, durations, avg)
            split_counts[name] = max(
                1, min(math.ceil(seconds / target_seconds), stage.total_splits)
            )
    return test_counts, split_counts
