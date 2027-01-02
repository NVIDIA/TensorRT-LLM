#!/usr/bin/env python3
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
"""CBTS entry point.

Modes:
  python3 -m cbts.command main --list-needed-diffs
      Print the union of rules' `needs_diff_for` patterns, one per line.
  python3 -m cbts.command main INPUT_JSON
      INPUT_JSON: {changed_files: [...], diffs: {path: diff},
      dynamic_split_counts: {family: shards}}. dynamic_split_counts is optional;
      pass the counts Jenkins applies to L0_Test.groovy so the selected shard
      names match the real stages (omitted: the JSON's static splits).
      Stages are parsed from jenkins/scripts/test_stage_configs.json; YAMLs from
      tests/integration/test_lists/test-db/. Decision JSON goes to stdout
      with keys: scope, affected_stages, reasons, test_db_dir_override,
      affected_stage_test_counts, affected_stage_split_counts.

Run from the TRT-LLM repo root or pass --repo-root.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import click

from cbts.blocks import (
    Stage,
    YAMLIndex,
    compute_stage_split_counts,
    compute_stage_test_counts,
    load_durations,
    load_stage_durations,
    parse_stages,
    parse_stages_from_groovy,
    write_filtered_test_db,
)
from cbts.coverage.collection.compact_db import database_sha1
from cbts.coverage.selection.native_file_selector import (
    CMD_NATIVE_MODE,
    NATIVE_MODES,
    NATIVE_NEEDS_DIFF_FOR,
)
from cbts.coverage.tier import (
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    apply_coverage_tier,
    compute_coverage_stage_counts,
    coverage_preflight,
    open_db,
    write_coverage_test_db,
)
from cbts.python_docstring_analysis import split_docstring_diff
from cbts.rules._helpers import iter_diff_changes, strip_noop_diff_lines
from cbts.rules.agent_flow import AgentFlowRule
from cbts.rules.base import PRInputs, Rule, RuleResult, format_reason
from cbts.rules.docs import DocsRule
from cbts.rules.modeling_v2 import ModelingV2Rule
from cbts.rules.openengine import OpenEngineRule
from cbts.rules.out_of_scope import OutOfScopeRule, is_out_of_scope
from cbts.rules.python_formatting import PythonFormattingRule, is_formatting_only_change
from cbts.rules.spec_dec import SpecDecRule
from cbts.rules.test_list import TestListRule
from cbts.rules.tests_def import TestsDefRule
from cbts.rules.vendor import VendorRule
from cbts.rules.visual_gen import VisualGenRule
from cbts.rules.waives import WaivesRule

__all__ = [
    "COVERAGE_NEEDS_DIFF_FOR",
    "RULE_CLASSES",
    "SelectionResult",
    "Selector",
    "_load_pr_inputs",
    "build_rules",
    "evaluate_tier1_and_preflight",
    "main",
    "needed_diff_patterns",
    "resolve_checkout_paths",
]

# Files the coverage tier maps to qualnames; without their diffs it stays file-level.
COVERAGE_NEEDS_DIFF_FOR: tuple[str, ...] = ("**/*.py",)

# --- Rule registry -----------------------------------------------------------

# Classes are used for `--list-needed-diffs` (no need to construct).
RULE_CLASSES: list[type[Rule]] = [
    PythonFormattingRule,
    VendorRule,
    WaivesRule,
    TestsDefRule,
    TestListRule,
    VisualGenRule,
    SpecDecRule,
    ModelingV2Rule,
    AgentFlowRule,
    OpenEngineRule,
    DocsRule,
    OutOfScopeRule,
]


def build_rules(
    yaml_index: YAMLIndex,
    stages: dict[str, Stage],
    repo_root: Path,
) -> list[Rule]:
    return [
        PythonFormattingRule(),
        VendorRule(repo_root),
        WaivesRule(yaml_index, stages),
        TestsDefRule(yaml_index, stages, repo_root=repo_root),
        TestListRule(yaml_index, stages, repo_root=repo_root),
        VisualGenRule(yaml_index, stages, repo_root=repo_root),
        SpecDecRule(yaml_index, stages),
        ModelingV2Rule(yaml_index, stages, repo_root=repo_root),
        AgentFlowRule(yaml_index, stages),
        OpenEngineRule(yaml_index, stages),
        DocsRule(yaml_index, stages),
        OutOfScopeRule(yaml_index, stages, repo_root=repo_root),
    ]


# --- Selector ---------------------------------------------------------------


@dataclass
class SelectionResult:
    """Aggregated CBTS decision serialized to JSON for Groovy."""

    scope: Optional[str]
    # Per-rule scopes of every fired rule incl noop (the combined `scope`
    # rolls these up; noop gives way to actionable scopes there).
    scopes: list[str] = field(default_factory=list)
    affected_stages: set[str] = field(default_factory=set)
    reasons: list[dict] = field(default_factory=list)
    block_filters: dict[tuple[str, int], dict[str, set[str]]] = field(default_factory=dict)
    test_db_dir_override: Optional[str] = None
    # Per-stage kept-entry count (decision telemetry / diagnostics).
    affected_stage_test_counts: dict[str, int] = field(default_factory=dict)
    # Per-stage duration-sized pytest-split count (Groovy cbtsResizeSplits slices to it).
    affected_stage_split_counts: dict[str, int] = field(default_factory=dict)
    # Tier 1 combines rule flags. Coverage decisions keep all eligible package sanity jobs.
    sanity_required: bool = True
    # Legacy perf-relevance signal kept in decision JSON for diagnostics.
    perfsanity_required: bool = True
    # Full-size multi-GPU opt-in; coverage selects these via affected_stages.
    enable_multi_gpu: bool = False
    coverage_dropped_stages: list[str] = field(default_factory=list)
    # Post-merge build the consulted touch DB came from; makes a decision replayable.
    coverage_db_build: Optional[int] = None
    # Revision the DB was collected at and main's distance from it.
    coverage_db_commit: Optional[str] = None
    coverage_db_lag: Optional[int] = None
    # The PR's base and the DB's distance from it, retained for telemetry.
    coverage_db_base_commit: Optional[str] = None
    coverage_db_drift: Optional[int] = None
    coverage_db_drift_status: str = ""
    # Whether drift was measurable: ok / unknown; empty when no DB was consulted.
    coverage_freshness: str = ""
    # Files left after Tier 1; the patch compatibility check is scoped to these paths.
    coverage_residual_files: list[str] = field(default_factory=list)
    # clean / conflict / unknown / not_attempted.
    coverage_compatibility: str = "not_attempted"
    # Stable classification for coverage-tier fallback telemetry.
    coverage_decline_reason: str = ""
    coverage_decline_category: str = ""
    # Residual files the forge API returned no patch for; they fall back to file level.
    coverage_no_diff_files: int = 0
    coverage_dedup: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> str:
        data = {
            "scope": self.scope,
            "scopes": list(self.scopes),
            "affected_stages": sorted(self.affected_stages),
            "reasons": list(self.reasons),
            "test_db_dir_override": self.test_db_dir_override,
            "affected_stage_test_counts": dict(self.affected_stage_test_counts),
            "affected_stage_split_counts": dict(self.affected_stage_split_counts),
            "sanity_required": self.sanity_required,
            "perfsanity_required": self.perfsanity_required,
            "enable_multi_gpu": self.enable_multi_gpu,
            "coverage_dropped_stages": sorted(self.coverage_dropped_stages),
            "coverage_db_build": self.coverage_db_build,
            "coverage_db_commit": self.coverage_db_commit,
            "coverage_db_lag": self.coverage_db_lag,
            "coverage_db_base_commit": self.coverage_db_base_commit,
            "coverage_db_drift": self.coverage_db_drift,
            "coverage_db_drift_status": self.coverage_db_drift_status,
            "coverage_freshness": self.coverage_freshness,
            "coverage_residual_files": list(self.coverage_residual_files),
            "coverage_compatibility": self.coverage_compatibility,
            "coverage_decline_reason": self.coverage_decline_reason,
            "coverage_decline_category": self.coverage_decline_category,
            "coverage_no_diff_files": self.coverage_no_diff_files,
            "coverage_dedup": self.coverage_dedup,
        }
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _load_coverage_db_meta(path: Optional[str]) -> tuple[dict, Optional[str]]:
    """artifact.py's selection JSON and a load error; `({}, None)` when no path is given.

    An unreadable or non-object sidecar yields `({}, error)` so the coverage tier declines
    instead of treating a broken sidecar as an absent one.
    """
    if not path:
        return {}, None
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(f"coverage DB meta unreadable ({path}): {e}", file=sys.stderr)
        return {}, f"coverage DB metadata unreadable ({path})"
    if not isinstance(data, dict):
        return {}, f"coverage DB metadata must be a JSON object ({path})"
    return data, None


_DECLINE_CATEGORY_MAP = (
    ("a rule forced fallback", "rule_forced_fallback"),
    ("no residual", "no_residual"),
    ("non-core-Python residual file", "non_core_python"),
    ("non-Python residual file", "non_python"),
    ("function-local class", "local_class"),
    ("collection path metadata", "collection_paths"),
    ("unbounded test reference", "test_reference"),
    ("outside coverage collection", "outside_collection"),
    ("shared test infrastructure change", "shared_test_infrastructure"),
    ("zero-touch residual file", "zero_touch"),
    ("native_zero_recorded_tests", "zero_touch"),
    ("no usable diff", "no_usable_diff"),
    ("native_no_diff", "no_usable_diff"),
    ("import-executed change", "import_executed"),
    ("unparsable source", "unparsable_source"),
    ("native_unparsable", "unparsable_source"),
    ("closure change", "closure_change"),
    ("native_db_unavailable", "native_db_unavailable"),
    ("native_untracked_or_build_file", "native_untracked"),
    ("native_dlopen_initializer", "native_dlopen_init"),
    ("native_include_topology_changed", "native_include_changed"),
    ("native_preprocessor_changed", "native_include_changed"),
    ("native_binding_or_ctor_changed", "native_binding_or_ctor"),
    ("native_db_drift_conflict", "native_drift_conflict"),
    ("coverage DB metadata", "metadata_mismatch"),
    ("coverage tier errored", "tier_error"),
)


def _coverage_decline_category(reason: str) -> str:
    """Map a human-readable Tier-2 decline reason to a stable telemetry category."""
    return next((c for k, c in _DECLINE_CATEGORY_MAP if k in reason), "other") if reason else ""


def _rule_reason(rule, r) -> dict:
    """One rule's structured reason entry: `{source, blocks, stages}`."""
    return {
        "source": rule.name,
        "blocks": len(r.block_filters),
        **({"reason": r.reason} if r.scope is None else {}),
        "stages": len(r.affected_stages),
    }


# Scopes that compose: a PR mixing waive + test-def + test-list edits
# combines to a single "testsonly" scope rather than falling back.
_TESTSONLY_FAMILY: frozenset[str] = frozenset(
    {
        "testsonly",
        "waiveonly",
        "testdefonly",
        "testlistonly",
        "visualgenonly",
        "specdeconly",
        "modelingv2only",
        "agentflowonly",
        "openengineonly",
        "docsonly",
    }
)


def _combine_scopes(scopes: list[str]) -> Optional[str]:
    """Combine rule scopes.

    Rules with scope="noop" (out-of-scope claims) give way to any
    actionable rule that also fired. When only noop fired, returns
    "noop". Otherwise: identical scopes pass through; testsonly-family
    mixes combine to "testsonly"; anything else returns None.
    """
    if not scopes:
        return None
    real = [s for s in scopes if s != "noop"]
    if not real:
        return "noop"
    s = set(real)
    if len(s) == 1:
        return next(iter(s))
    if s <= _TESTSONLY_FAMILY:
        return "testsonly"
    return None


class Selector:
    def __init__(self, stages: dict[str, Stage]) -> None:
        self.stages = stages

    def run(self, pr: PRInputs, rules: list[Rule]) -> SelectionResult:
        code_pr = replace(
            pr,
            changed_files=[
                path
                for path in pr.changed_files
                if path not in pr.docstring_only_files | pr.formatting_only_files
            ],
        )
        pairs: list[tuple[Rule, RuleResult]] = []
        handled: set[str] = set()
        for rule in rules:
            result = rule.apply(pr if rule.handles_docstrings else code_pr)
            if result is not None:
                pairs.append((rule, result))
                handled.update(result.handled_files)
        # Keep vendor metadata in the compatibility check even if another rule claims it.
        for _, r in pairs:
            handled.difference_update(r.vendor_metadata)
        # Expose for the coverage tier (Tier 2), which unions over the residual.
        self.pairs = pairs
        self.handled = handled
        rule_reasons = [_rule_reason(rule, r) for rule, r in pairs]

        unhandled = sorted(set(pr.changed_files) - handled)
        if unhandled:
            return SelectionResult(
                scope=None,
                reasons=rule_reasons
                + [{"source": "fallback", "reason": "unhandled_files", "files": unhandled}],
            )

        if not pairs:
            return SelectionResult(
                scope=None,
                reasons=[{"source": "fallback", "reason": "no_rule_contributed"}],
            )

        scope = _combine_scopes([r.scope for _, r in pairs])
        if scope is None:
            # scope=None is a rule's force-fallback signal; attribute it, not a scope conflict.
            forced = sorted({rule.name for rule, r in pairs if r.scope is None})
            if forced:
                fb = {"source": "fallback", "reason": "forced_by_rules", "rules": forced}
            else:
                actionable = sorted({r.scope for _, r in pairs if r.scope and r.scope != "noop"})
                fb = {"source": "fallback", "reason": "scopes_uncombinable", "scopes": actionable}
            return SelectionResult(scope=None, reasons=rule_reasons + [fb])

        affected_stages: set[str] = set()
        for _, r in pairs:
            affected_stages |= r.affected_stages

        if not affected_stages and scope != "noop":
            return SelectionResult(
                scope=None,
                reasons=rule_reasons + [{"source": "fallback", "reason": "no_stages_resolved"}],
            )

        # Aggregate per-block prefix->{waive_ids} across rules.
        block_filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        for _, r in pairs:
            for key, prefix_to_waives in r.block_filters.items():
                dst = block_filters.setdefault(key, {})
                for prefix, waives in prefix_to_waives.items():
                    dst.setdefault(prefix, set()).update(waives)

        sanity_required = any(r.sanity_relevant for _, r in pairs)
        perfsanity_required = any(r.perfsanity_relevant for _, r in pairs)

        return SelectionResult(
            scope=scope,
            scopes=sorted({r.scope for _, r in pairs if r.scope}),
            affected_stages=affected_stages,
            reasons=rule_reasons,
            block_filters=block_filters,
            sanity_required=sanity_required,
            perfsanity_required=perfsanity_required,
        )


# --- Input loading ----------------------------------------------------------


def _load_pr_inputs(input_json_path: Path, repo_root: Path) -> PRInputs:
    return _load_pr_inputs_from_dict(json.loads(input_json_path.read_text()), repo_root)


def _load_pr_inputs_from_dict(data: dict, repo_root: Path) -> PRInputs:
    # Pre-strip blank- and comment-only `+/-` lines once so every rule
    # sees a "meaningful changes only" diff. Avoids spurious anchor
    # walk-up and stage-select misfires from cosmetic edits.
    # A null diff (PR API omits the patch for binary, rename, or
    # too-large diffs) normalizes to an empty diff.
    raw_diffs = {path: d or "" for path, d in data.get("diffs", {}).items()}
    raw_diff_counts = Counter(raw_diffs.values())
    diffs = {path: strip_noop_diff_lines(diff) for path, diff in raw_diffs.items()}
    docstring_files: set[str] = set()
    docstring_only_files: set[str] = set()
    formatting_only_files: set[str] = set()
    for path, raw_diff in raw_diffs.items():
        if not path.endswith(".py") or not raw_diff or is_out_of_scope(path):
            continue
        try:
            source = (repo_root / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        # Forge APIs repeat a renamed file's patch for its old and new paths.
        # Content equivalence alone cannot prove that such a move has no impact.
        if raw_diff_counts[raw_diff] != 1:
            continue
        if is_formatting_only_change(source, raw_diff):
            formatting_only_files.add(path)
            continue
        executable, changed = split_docstring_diff(source, raw_diff)
        if changed:
            docstring_files.add(path)
            diffs[path] = strip_noop_diff_lines(executable)
            if not any(iter_diff_changes(diffs[path])):
                docstring_only_files.add(path)
    return PRInputs(
        changed_files=list(data.get("changed_files", [])),
        diffs=diffs,
        raw_diffs=raw_diffs,
        docstring_files=docstring_files,
        docstring_only_files=docstring_only_files,
        formatting_only_files=formatting_only_files,
    )


def _load_dynamic_split_counts(input_json_path: Path) -> dict[str, int]:
    """Per-family shard counts Jenkins applies, from INPUT_JSON (empty if absent)."""
    counts = json.loads(input_json_path.read_text()).get("dynamic_split_counts")
    return {str(k): int(v) for k, v in counts.items()} if counts else {}


def resolve_checkout_paths(
    repo_root: str | Path,
    test_db: Optional[str] = None,
    stage_config_file: Optional[str] = None,
    groovy_file: Optional[str] = None,
) -> tuple[Path, Path, Path]:
    repo = Path(repo_root).resolve()
    cfg = stage_config_file or groovy_file
    default_cfg = repo / "jenkins/scripts/test_stage_configs.json"
    if not default_cfg.is_file() and (repo / "jenkins/L0_Test.groovy").is_file():
        default_cfg = repo / "jenkins/L0_Test.groovy"
    return (
        repo,
        Path(test_db) if test_db else repo / "tests/integration/test_lists/test-db",
        Path(cfg) if cfg else default_cfg,
    )


def _attach_fallback_decline(reasons: list[dict], decline_note: str) -> None:
    if decline_note:
        for item in reasons:
            if isinstance(item, dict) and item.get("source") == "fallback":
                item["coverage_declined"] = decline_note
                break


def evaluate_tier1_and_preflight(
    raw_data: dict,
    repo_root: Path,
    yaml_index: YAMLIndex,
    stages: dict[str, Stage],
    *,
    native_mode: str = CMD_NATIVE_MODE,
) -> tuple[PRInputs, Selector, SelectionResult]:
    pr = _load_pr_inputs_from_dict(raw_data, repo_root)
    selector = Selector(stages)
    result = selector.run(pr, build_rules(yaml_index, stages, repo_root))
    if result.scope is None:
        result.coverage_residual_files, result.coverage_decline_reason = coverage_preflight(
            pr, selector.pairs, selector.handled, native_mode=native_mode, repo_root=repo_root
        )
        result.coverage_decline_category = _coverage_decline_category(
            result.coverage_decline_reason
        )
        if result.coverage_decline_reason:
            _attach_fallback_decline(result.reasons, result.coverage_decline_reason)
    return pr, selector, result


_HEX_REV_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _git_diff_name_only_no_renames(git_dir: Path, rev_a: str, rev_b: str) -> Optional[set[str]]:
    if not (_HEX_REV_RE.match(rev_a) and _HEX_REV_RE.match(rev_b)):
        return None
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(git_dir),
            "diff",
            "--no-renames",
            "--name-only",
            "-z",
            "--end-of-options",
            rev_a.lower(),
            rev_b.lower(),
        ],
        capture_output=True,
        check=False,
    )
    return (
        {raw.decode("utf-8", "surrogateescape") for raw in proc.stdout.split(b"\0") if raw}
        if proc.returncode == 0
        else None
    )


def _is_nonempty_str_list(val: object) -> bool:
    return isinstance(val, list) and all(isinstance(p, str) and bool(p) for p in val)


def _resolve_drift_files(
    repo_root: Path, meta: dict, db_commit: Optional[str]
) -> Optional[set[str]]:
    """Return changed files between `db_commit` and `base_commit`, or `None` if unverifiable."""
    raw_mc, raw_bc = meta.get("commit"), meta.get("base_commit")
    meta_commit = str(raw_mc).strip().lower() if raw_mc else None
    base_commit = str(raw_bc).strip().lower() if raw_bc else None
    db_commit = str(db_commit).strip().lower() if db_commit else None
    if (
        (meta_commit and not _HEX_REV_RE.match(meta_commit))
        or (base_commit and not _HEX_REV_RE.match(base_commit))
        or (db_commit and not _HEX_REV_RE.match(db_commit))
    ):
        return None
    if meta_commit and db_commit and meta_commit != db_commit:
        return None
    if "drift_changed_files" in meta:
        explicit = meta.get("drift_changed_files")
        if explicit is None:
            if meta.get("allow_git_drift_fallback") is False:
                return None
        elif not _is_nonempty_str_list(explicit):
            return None
        else:
            if not (db_commit or meta_commit) or not base_commit:
                return None
            if (
                meta.get("replay")
                and not meta.get("check_db_drift")
                and (not db_commit or str(db_commit) != str(base_commit))
            ):
                return None
            local_no_ren = _git_diff_name_only_no_renames(
                repo_root, str(db_commit or meta_commit), str(base_commit)
            )
            if local_no_ren is None:
                return set(explicit) if meta.get("drift_no_renames") is True else None
            return set(explicit) | local_no_ren

    if (
        meta.get("allow_git_drift_fallback") is False
        or not (eff_commit := db_commit or meta_commit)
        or not base_commit
    ):
        return None
    if str(eff_commit) == str(base_commit):
        if db_commit and str(db_commit) == str(base_commit):
            return set()
        return _git_diff_name_only_no_renames(repo_root, str(eff_commit), str(base_commit))

    return _git_diff_name_only_no_renames(repo_root, str(eff_commit), str(base_commit))


def _validate_coverage_db_meta(
    meta: dict,
    meta_load_error: Optional[str],
    *,
    has_meta_arg: bool,
    coverage_db_path: str,
    db: object,
    residual_files: list[str],
    has_native_res: bool,
    input_base_commit: Optional[str] = None,
    input_head_commit: Optional[str] = None,
) -> Optional[str]:
    if not has_meta_arg:
        return None
    if meta_load_error:
        return meta_load_error
    if (apply_status := meta.get("patch_apply_status")) is not None and apply_status != "clean":
        raw_decl = str(meta.get("coverage_decline_reason") or "").strip()
        return (
            raw_decl.removeprefix("coverage tier declined: ")
            if raw_decl
            else f"coverage DB metadata patch_apply_status is {apply_status!r}"
        )
    if has_native_res and not meta.get("replay") and meta.get("coverage_db_sha1") is None:
        return "coverage DB metadata missing prepared coverage_db_sha1 digest"
    if (expected_sha1 := meta.get("coverage_db_sha1")) is not None:
        try:
            actual_sha1 = database_sha1(coverage_db_path)
        except OSError:
            return "coverage DB metadata SHA1 cannot be verified against unreadable database"
        if actual_sha1 != str(expected_sha1):
            return "coverage DB metadata SHA1 does not match opened database"
    if (expected_path := meta.get("coverage_db_path")) is not None and Path(
        coverage_db_path
    ).resolve() != Path(str(expected_path)).resolve():
        return "coverage DB metadata path does not match opened database"

    embedded_commit = db.collection_commit() if db is not None else None
    meta_commit = meta.get("commit")
    prepared_sha1_bound = bool(
        not meta.get("replay")
        and meta.get("coverage_db_sha1")
        and meta_commit
        and meta.get("patch_apply_status") == "clean"
        and (
            meta.get("drift_no_renames") is True
            or (
                input_base_commit
                and str(meta_commit).lower() == str(input_base_commit).lower()
                and meta.get("drift") == 0
            )
        )
    )
    if not embedded_commit and has_native_res and not prepared_sha1_bound:
        return "native_db_drift_conflict: unstamped coverage database cannot verify base commit"
    if embedded_commit and meta_commit and str(meta_commit).lower() != str(embedded_commit).lower():
        return (
            f"coverage DB metadata commit {str(meta_commit)[:10]} "
            f"does not match database commit {str(embedded_commit)[:10]}"
        )
    if meta.get("replay"):
        if embedded_commit and not meta_commit:
            return "coverage DB metadata missing replay commit"
    if (
        input_base_commit
        and meta.get("base_commit")
        and str(input_base_commit).lower() != str(meta["base_commit"]).lower()
    ):
        return "coverage DB metadata base_commit does not match input base_commit"
    if (
        input_head_commit
        and meta.get("pr_head")
        and str(input_head_commit).lower() != str(meta["pr_head"]).lower()
    ):
        return "coverage DB metadata pr_head does not match input head_commit"
    if "checked_residual_files" in meta:
        checked = meta.get("checked_residual_files")
        if not _is_nonempty_str_list(checked):
            return "coverage DB metadata checked_residual_files is malformed"
        if not set(residual_files).issubset(set(checked)):
            return "coverage DB metadata does not cover all residual paths"
    if (
        "drift_changed_files" in meta
        and meta.get("drift_changed_files") is not None
        and not _is_nonempty_str_list(meta.get("drift_changed_files"))
    ):
        return "native_db_drift_conflict: malformed drift_changed_files metadata"
    return None


def verify_db_meta_and_drift(
    repo_root: Path,
    coverage_db_path: str,
    db: object,
    meta: dict,
    meta_load_error: Optional[str],
    *,
    has_meta_arg: bool,
    residual_files: list[str],
    has_native_res: bool,
    input_base_commit: Optional[str] = None,
    input_head_commit: Optional[str] = None,
    require_clean_patch_status: bool = False,
    fallback_commit: Optional[str] = None,
) -> tuple[Optional[set[str]], Optional[str], bool]:
    """Shared DB sidecar validation and `db_commit..base_commit` drift resolution."""
    meta_err = _validate_coverage_db_meta(
        meta,
        meta_load_error,
        has_meta_arg=has_meta_arg,
        coverage_db_path=coverage_db_path,
        db=db,
        residual_files=residual_files,
        has_native_res=has_native_res,
        input_base_commit=input_base_commit,
        input_head_commit=input_head_commit,
    )
    if meta_err is not None:
        return None, meta_err, True
    if require_clean_patch_status and meta.get("patch_apply_status") != "clean":
        return None, "patch_apply_status='clean' is required before claiming omissions", True
    if not has_native_res:
        return None, None, False
    embedded_rev = db.collection_commit() if db is not None else None
    drift_files = _resolve_drift_files(
        repo_root, meta, embedded_rev or fallback_commit or meta.get("commit")
    )
    if drift_files is None:
        return (
            None,
            "native_db_drift_conflict: cannot verify db_commit..base_commit drift files",
            False,
        )
    return drift_files, None, False


# --- CLI --------------------------------------------------------------------


@click.command("main", context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_json", required=False)
@click.option(
    "--list-needed-diffs",
    "list_needed_diffs",
    is_flag=True,
    help="Print the union of all rules' needs_diff_for patterns and exit.",
)
@click.option(
    "--repo-root",
    default=".",
    help="Path to the TRT-LLM repo root (default: current working directory).",
)
@click.option(
    "--test-db",
    default=None,
    help="Override path to the test-db YAML directory "
    "(default: <repo-root>/tests/integration/test_lists/test-db).",
)
@click.option(
    "--stage-config-file",
    default=None,
    help="Override path to the L0 test stage config JSON "
    "(default: <repo-root>/jenkins/scripts/test_stage_configs.json).",
)
@click.option(
    "--groovy-file",
    default=None,
    hidden=True,
    help="Legacy alias for --stage-config-file.",
)
@click.option(
    "--coverage-db",
    default=None,
    help="Path to cbts_touchmap.sqlite. When set, the coverage tier (Tier 2) "
    "runs on fallbacks and may drop fully-safe single-GPU stages.",
)
@click.option(
    "--coverage-db-meta",
    default=None,
    help="Path to artifact's --print-selection JSON, describing which DB "
    "--coverage-db is. Its topology and compatibility metadata are recorded.",
)
@click.option(
    "--no-data-policy",
    type=click.Choice(NO_DATA_POLICIES),
    default=DEFAULT_NO_DATA_POLICY,
    help="How to treat a changed function with no rows in the coverage DB: "
    "'file' keeps all tests that touched the file. 'importers' uses only the "
    "file's <module> touch set, 'ignore' treats it as impacting nothing "
    f"(default: {DEFAULT_NO_DATA_POLICY}).",
)
@click.option(
    "--native-mode",
    type=click.Choice(NATIVE_MODES),
    default=CMD_NATIVE_MODE,
    help="'enabled' lets the coverage tier audit C/C++/CUDA residual files against the "
    f"DB's native file-v3 rows; 'off' declines them (default: {CMD_NATIVE_MODE}).",
)
def main(
    input_json,
    list_needed_diffs,
    repo_root,
    test_db,
    stage_config_file,
    groovy_file,
    coverage_db,
    coverage_db_meta,
    no_data_policy,
    native_mode,
):
    """CBTS — Change-Based Testing Selection for TRT-LLM CI."""
    args = _Args(
        input_json=input_json,
        list_needed_diffs=list_needed_diffs,
        repo_root=repo_root,
        test_db=test_db,
        stage_config_file=stage_config_file or groovy_file,
        coverage_db=coverage_db,
        coverage_db_meta=coverage_db_meta,
        no_data_policy=no_data_policy,
        native_mode=native_mode,
    )
    sys.exit(_run(args))


@dataclass
class _Args:
    input_json: Optional[str]
    list_needed_diffs: bool
    repo_root: str
    test_db: Optional[str]
    stage_config_file: Optional[str]
    coverage_db: Optional[str]
    coverage_db_meta: Optional[str]
    no_data_policy: str
    native_mode: str = CMD_NATIVE_MODE


def needed_diff_patterns(native_mode: str = CMD_NATIVE_MODE) -> list[str]:
    patterns: set[str] = set(COVERAGE_NEEDS_DIFF_FOR)
    if native_mode != "off":
        patterns |= set(NATIVE_NEEDS_DIFF_FOR)
    for cls in RULE_CLASSES:
        patterns.update(cls.needs_diff_for)
    return sorted(patterns)


def _run(args: _Args) -> int:
    if args.list_needed_diffs:
        for p in needed_diff_patterns(args.native_mode):
            print(p)
        return 0

    if not args.input_json:
        print(
            "error: INPUT_JSON is required (or pass --list-needed-diffs)",
            file=sys.stderr,
        )
        return 2

    input_path = Path(args.input_json)
    if not input_path.is_file():
        print(f"error: INPUT_JSON not found: {input_path}", file=sys.stderr)
        return 2

    repo_root, test_db_dir, config_path = resolve_checkout_paths(
        args.repo_root, args.test_db, args.stage_config_file
    )

    if not test_db_dir.is_dir():
        print(f"error: test-db directory not found: {test_db_dir}", file=sys.stderr)
        return 2
    if not config_path.is_file():
        print(f"error: stage config file not found: {config_path}", file=sys.stderr)
        return 2

    yaml_index = YAMLIndex.load(test_db_dir)
    # Return candidates from every stage; Groovy applies the command-selected scope.
    raw_input_data = json.loads(input_path.read_text())
    stages = (parse_stages if config_path.suffix == ".json" else parse_stages_from_groovy)(
        config_path,
        include_post_merge=True,
        split_counts=_load_dynamic_split_counts(input_path),
    )
    pr, selector, result = evaluate_tier1_and_preflight(
        raw_input_data, repo_root, yaml_index, stages, native_mode=args.native_mode
    )
    # A preflight decline is final: no sidecar metadata, DB access or drift lookup.
    preflight_declined = result.scope is None and bool(result.coverage_decline_reason)

    meta, meta_load_error = (
        ({}, None) if preflight_declined else _load_coverage_db_meta(args.coverage_db_meta)
    )
    result.coverage_db_build = meta.get("build")
    result.coverage_db_commit = meta.get("commit")
    result.coverage_db_lag = meta.get("lag")
    result.coverage_db_drift = meta.get("drift")
    result.coverage_db_base_commit = meta.get("base_commit")
    result.coverage_db_drift_status = meta.get("drift_status") or ""
    result.coverage_compatibility = meta.get("patch_apply_status") or "not_attempted"
    result.coverage_decline_reason = (
        meta.get("coverage_decline_reason") or result.coverage_decline_reason
    )
    result.coverage_decline_category = (
        meta.get("coverage_decline_category") or result.coverage_decline_category
    )
    if result.scope is None and not args.coverage_db:
        _attach_fallback_decline(result.reasons, result.coverage_decline_reason)

    if args.coverage_db and result.scope is None and not preflight_declined:
        tier, db = None, None
        result.coverage_freshness = "ok" if result.coverage_db_drift is not None else "unknown"
        try:
            db = open_db(args.coverage_db)
            embedded_rev = (
                col_fn() if callable(col_fn := getattr(db, "collection_commit", None)) else None
            )
            if embedded_rev and not result.coverage_db_commit:
                result.coverage_db_commit = embedded_rev
            residual_files = list(result.coverage_residual_files)
            vendor_meta = {p for _, r in selector.pairs for p in r.vendor_metadata}
            drift_files, gate_err, is_meta_err = verify_db_meta_and_drift(
                repo_root,
                args.coverage_db,
                db,
                meta,
                meta_load_error,
                has_meta_arg=bool(args.coverage_db_meta),
                residual_files=residual_files,
                has_native_res=args.native_mode != "off"
                and any(not p.endswith(".py") and p not in vendor_meta for p in residual_files),
                input_base_commit=raw_input_data.get("base_commit"),
                input_head_commit=raw_input_data.get("head_commit"),
                fallback_commit=result.coverage_db_commit,
            )
            if gate_err is not None:
                if is_meta_err and (
                    result.coverage_compatibility == "clean" or not meta.get("patch_apply_status")
                ):
                    result.coverage_compatibility = "unknown"
                note = f"coverage tier declined: {gate_err}"
            else:
                tier, note = apply_coverage_tier(
                    pr,
                    selector.pairs,
                    selector.handled,
                    stages,
                    yaml_index,
                    repo_root,
                    db,
                    no_data_policy=args.no_data_policy,
                    collection_paths=meta.get("collection_paths"),
                    require_collection_paths=bool(args.coverage_db_meta)
                    and not bool(meta.get("replay")),
                    native_mode=args.native_mode,
                    drift_changed_files=drift_files,
                    prechecked_residual=result.coverage_residual_files,
                )
        except Exception as e:  # noqa: BLE001 — CBTS must never break CI
            note = f"coverage tier errored: {e}"
            tier = None
        finally:
            if callable(close_fn := getattr(db, "close", None)):
                close_fn()
        if tier is not None:
            result.sanity_required = True
            result.scope = "coverage"
            result.scopes = sorted(
                {r.scope for _, r in selector.pairs if r.scope and r.scope != "noop"} | {"coverage"}
            )
            result.affected_stages = tier.affected_stages
            result.coverage_dropped_stages = sorted(tier.dropped)
            result.coverage_no_diff_files = int(tier.detail.get("no_diff_files") or 0)
            if tier.removed:
                write_coverage_test_db(
                    src_dir=test_db_dir,
                    out_dir=repo_root / "cbts_test_db",
                    removed=tier.removed,
                )
                result.test_db_dir_override = "cbts_test_db"
                durations = load_durations(repo_root / "tests/integration/defs/.test_durations")
                (
                    result.affected_stage_test_counts,
                    result.affected_stage_split_counts,
                ) = compute_coverage_stage_counts(
                    affected_stages=set(result.affected_stages),
                    stages=stages,
                    yaml_index=yaml_index,
                    removed=tier.removed,
                    durations=durations,
                    stage_durations=load_stage_durations(
                        repo_root / "tests/integration/defs/.test_durations_by_stage"
                    ),
                )
            result.coverage_dedup = tier.coverage_dedup
            cov_reason = dict(tier.detail)
            cov_reason["narrowed_stages"] = len(result.affected_stage_split_counts)
            result.reasons = [x for x in result.reasons if x.get("source") != "fallback"] + [
                cov_reason
            ]
        elif note:
            result.coverage_decline_reason = note
            result.coverage_decline_category = _coverage_decline_category(note)
            _attach_fallback_decline(result.reasons, note)

    # Layer 3: write narrowed test-db when any block was filtered.
    if result.scope is not None and result.block_filters:
        out_dir_name = "cbts_test_db"
        write_filtered_test_db(
            src_dir=test_db_dir,
            output_dir=repo_root / out_dir_name,
            block_filters=result.block_filters,
        )
        result.test_db_dir_override = out_dir_name
        # Stages without an override use the original test list and split count.
        filtered_stems = {stem for stem, _ in result.block_filters}
        filtered_stages = {
            name
            for name in result.affected_stages
            if name in stages and stages[name].yaml_stem in filtered_stems
        }
        result.affected_stage_test_counts = compute_stage_test_counts(
            yaml_index=yaml_index,
            stages=stages,
            affected_stages=filtered_stages,
            block_filters=result.block_filters,
        )
        # Size each narrowed stage's split count to ~1h/shard from .test_durations, with each
        # stage family's own .test_durations_by_stage records taking precedence.
        durations = load_durations(repo_root / "tests/integration/defs/.test_durations")
        result.affected_stage_split_counts = compute_stage_split_counts(
            yaml_index=yaml_index,
            stages=stages,
            affected_stages=filtered_stages,
            block_filters=result.block_filters,
            durations=durations,
            stage_durations=load_stage_durations(
                repo_root / "tests/integration/defs/.test_durations_by_stage"
            ),
        )

    _log_decision_to_stderr(stages, result)
    sys.stdout.write(result.to_json())
    return 0


def _log_decision_to_stderr(
    stages: dict[str, Stage],
    result: SelectionResult,
) -> None:
    """Print the CBTS decision to stderr for Jenkins console diagnostics."""
    out = sys.stderr
    print("=" * 64, file=out)
    print("CBTS decision (diagnostic; stderr only):", file=out)
    print(f"  scope: {result.scope}", file=out)
    print(f"  test_db_dir_override: {result.test_db_dir_override}", file=out)
    if result.coverage_dedup:
        print("  coverage_dedup:", json.dumps(result.coverage_dedup), file=out)
    if result.reasons:
        print("  reasons:", file=out)
        for r in result.reasons:
            print(f"    - {format_reason(r)}", file=out)
    print(f"  block_filters ({len(result.block_filters)} blocks):", file=out)
    for (yaml_stem, idx), prefix_to_waives in sorted(result.block_filters.items()):
        print(f"    - {yaml_stem}#{idx}:", file=out)
        for prefix, waives in sorted(prefix_to_waives.items()):
            print(f"        {prefix} <- {sorted(waives)}", file=out)
    if result.affected_stage_test_counts:
        print(
            f"  affected_stage_test_counts ({len(result.affected_stage_test_counts)}):",
            file=out,
        )
        for name, count in sorted(result.affected_stage_test_counts.items()):
            split = result.affected_stage_split_counts.get(name)
            split_note = f" -> {split} shard(s)" if split is not None else ""
            print(f"    - {name}: {count}{split_note}", file=out)
    print(f"  affected_stages ({len(result.affected_stages)}):", file=out)
    for name in sorted(result.affected_stages):
        stage = stages.get(name)
        annotation = f" [yaml_stem={stage.yaml_stem}]" if stage else ""
        print(f"    - {name}{annotation}", file=out)
    print("=" * 64, file=out)


if __name__ == "__main__":
    main()
