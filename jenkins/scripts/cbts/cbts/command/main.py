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
"""CBTS entry point (`python3 -m cbts.command main`)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Optional

import click

from cbts.blocks import (
    Stage,
    YAMLIndex,
    compute_stage_split_counts,
    compute_stage_test_counts,
    load_durations,
    parse_stages_from_groovy,
    write_filtered_test_db,
)
from cbts.coverage.selection.native_file_selector import (
    DEFAULT_NATIVE_MODE,
    NATIVE_MODES,
    NATIVE_NEEDS_DIFF_FOR,
)
from cbts.coverage.tier import (
    DEFAULT_NO_DATA_POLICY,
    NO_DATA_POLICIES,
    apply_coverage_tier,
    compute_coverage_stage_counts,
    coverage_preflight,
    merge_rule_block_filters,
    open_db,
    write_coverage_test_db,
)
from cbts.python_docstring_analysis import split_docstring_diff
from cbts.rules._helpers import iter_diff_changes, strip_noop_diff_lines
from cbts.rules.agent_flow import AgentFlowRule
from cbts.rules.base import PRInputs, Rule, RuleResult, format_reason
from cbts.rules.cpp_tests import CppTestsRule
from cbts.rules.docs import DocsRule
from cbts.rules.modeling_v2 import ModelingV2Rule
from cbts.rules.openengine import OpenEngineRule
from cbts.rules.out_of_scope import OutOfScopeRule, is_out_of_scope
from cbts.rules.python_formatting import PythonFormattingRule, is_formatting_only_change
from cbts.rules.spec_dec import SpecDecRule
from cbts.rules.test_list import TestListRule
from cbts.rules.tests_def import TestsDefRule
from cbts.rules.visual_gen import VisualGenRule
from cbts.rules.waives import WaivesRule

COVERAGE_NEEDS_DIFF_FOR: tuple[str, ...] = ("**/*.py",)
RULE_CLASSES: list[type[Rule]] = [
    PythonFormattingRule,
    WaivesRule,
    TestsDefRule,
    CppTestsRule,
    TestListRule,
    VisualGenRule,
    SpecDecRule,
    ModelingV2Rule,
    AgentFlowRule,
    OpenEngineRule,
    DocsRule,
    OutOfScopeRule,
]
_TESTSONLY_FAMILY: frozenset[str] = frozenset(
    "testsonly waiveonly testdefonly cpptestsonly testlistonly visualgenonly "
    "specdeconly modelingv2only agentflowonly openengineonly docsonly".split()
)
_DECLINE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("a rule forced fallback", "rule_forced_fallback"),
    ("no residual", "no_residual"),
    ("non-core-Python residual file", "non_core_python"),
    ("non-Python residual file", "non_python"),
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


_REPO_ROOT_RULES = (
    TestsDefRule,
    CppTestsRule,
    TestListRule,
    VisualGenRule,
    ModelingV2Rule,
    OutOfScopeRule,
)


def build_rules(yaml_index: YAMLIndex, stages: dict[str, Stage], repo_root: Path) -> list[Rule]:
    return [
        cls()
        if cls is PythonFormattingRule
        else (
            cls(yaml_index, stages, repo_root=repo_root)
            if cls in _REPO_ROOT_RULES
            else cls(yaml_index, stages)
        )
        for cls in RULE_CLASSES
    ]


@dataclass
class SelectionResult:
    """Aggregated CBTS decision serialized to JSON for Groovy."""

    scope: Optional[str]
    scopes: list[str] = field(default_factory=list)
    affected_stages: set[str] = field(default_factory=set)
    reasons: list[dict] = field(default_factory=list)
    block_filters: dict[tuple[str, int], dict[str, set[str]]] = field(default_factory=dict)
    test_db_dir_override: Optional[str] = None
    affected_stage_test_counts: dict[str, int] = field(default_factory=dict)
    affected_stage_split_counts: dict[str, int] = field(default_factory=dict)
    sanity_required: bool = True
    perfsanity_required: bool = True
    enable_multi_gpu: bool = False
    coverage_dropped_stages: list[str] = field(default_factory=list)
    coverage_db_build: Optional[int] = None
    coverage_db_commit: Optional[str] = None
    coverage_db_lag: Optional[int] = None
    coverage_db_base_commit: Optional[str] = None
    coverage_db_drift: Optional[int] = None
    coverage_db_drift_status: str = ""
    coverage_freshness: str = ""
    coverage_residual_files: list[str] = field(default_factory=list)
    coverage_compatibility: str = "not_attempted"
    coverage_decline_reason: str = ""
    coverage_decline_category: str = ""
    coverage_no_diff_files: int = 0

    def to_json(self) -> str:
        data = {
            f.name: sorted(val)
            if isinstance(val := getattr(self, f.name), set)
            else (
                list(val)
                if isinstance(val, list)
                else (dict(val) if isinstance(val, dict) else val)
            )
            for f in fields(self)
            if f.name != "block_filters"
        }
        data["coverage_dropped_stages"] = sorted(self.coverage_dropped_stages)
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _load_coverage_db_meta_checked(path: Optional[str]) -> tuple[dict, Optional[str]]:
    if not path:
        return {}, None
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(f"coverage DB meta unreadable ({path}): {e}", file=sys.stderr)
        return {}, f"coverage DB metadata unreadable ({path})"
    return (
        (data, None)
        if isinstance(data, dict)
        else ({}, f"coverage DB metadata must be a JSON object ({path})")
    )


def _load_coverage_db_meta(path: Optional[str]) -> dict:
    meta, _ = _load_coverage_db_meta_checked(path)
    return meta


def _coverage_decline_category(reason: str) -> str:
    return (
        next((cat for text, cat in _DECLINE_CATEGORIES if text in reason), "other")
        if reason
        else ""
    )


def _combine_scopes(scopes: list[str]) -> Optional[str]:
    if not scopes:
        return None
    if not (real := [s for s in scopes if s != "noop"]):
        return "noop"
    s = set(real)
    return next(iter(s)) if len(s) == 1 else ("testsonly" if s <= _TESTSONLY_FAMILY else None)


class Selector:
    def __init__(self, stages: dict[str, Stage]) -> None:
        self.stages = stages
        self.pairs: list[tuple[Rule, RuleResult]] = []
        self.handled: set[str] = set()

    def run(self, pr: PRInputs, rules: list[Rule]) -> SelectionResult:
        skip_files = pr.docstring_only_files | pr.formatting_only_files
        code_pr = replace(pr, changed_files=[p for p in pr.changed_files if p not in skip_files])
        pairs = [
            (rule, res)
            for rule in rules
            if (res := rule.apply(pr if rule.handles_docstrings else code_pr)) is not None
        ]
        handled = {f for _, r in pairs for f in r.handled_files}
        self.pairs, self.handled = pairs, handled
        rule_reasons = [
            {"source": rule.name, "blocks": len(r.block_filters), "stages": len(r.affected_stages)}
            for rule, r in pairs
        ]

        if unhandled := sorted(set(pr.changed_files) - handled):
            return SelectionResult(
                scope=None,
                reasons=[
                    *rule_reasons,
                    {"source": "fallback", "reason": "unhandled_files", "files": unhandled},
                ],
            )
        if not pairs:
            return SelectionResult(
                scope=None, reasons=[{"source": "fallback", "reason": "no_rule_contributed"}]
            )

        scope = _combine_scopes([r.scope for _, r in pairs])
        if scope is None:
            forced = sorted({rule.name for rule, r in pairs if r.scope is None})
            fb = (
                {"source": "fallback", "reason": "forced_by_rules", "rules": forced}
                if forced
                else {
                    "source": "fallback",
                    "reason": "scopes_uncombinable",
                    "scopes": sorted({r.scope for _, r in pairs if r.scope and r.scope != "noop"}),
                }
            )
            return SelectionResult(scope=None, reasons=[*rule_reasons, fb])

        affected_stages = {s for _, r in pairs for s in r.affected_stages}
        if not affected_stages and scope != "noop":
            return SelectionResult(
                scope=None,
                reasons=[*rule_reasons, {"source": "fallback", "reason": "no_stages_resolved"}],
            )

        return SelectionResult(
            scope=scope,
            scopes=sorted({r.scope for _, r in pairs if r.scope}),
            affected_stages=affected_stages,
            reasons=rule_reasons,
            block_filters=merge_rule_block_filters(pairs),
            sanity_required=any(r.sanity_relevant for _, r in pairs),
            perfsanity_required=any(r.perfsanity_relevant for _, r in pairs),
        )


def _load_pr_inputs_from_dict(data: dict, repo_root: Path) -> PRInputs:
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
        if raw_diff_counts[raw_diff] == 1 and is_formatting_only_change(source, raw_diff):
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


def _load_pr_inputs(input_json_path: Path, repo_root: Path) -> PRInputs:
    return _load_pr_inputs_from_dict(json.loads(input_json_path.read_text()), repo_root)


def resolve_checkout_paths(
    repo_root: str | Path, test_db: Optional[str] = None, groovy_file: Optional[str] = None
) -> tuple[Path, Path, Path]:
    repo = Path(repo_root).resolve()
    return (
        repo,
        Path(test_db) if test_db else repo / "tests/integration/test_lists/test-db",
        Path(groovy_file) if groovy_file else repo / "jenkins/L0_Test.groovy",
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
    native_mode: str = DEFAULT_NATIVE_MODE,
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


def _git_diff_name_only_no_renames(git_dir: Path, rev_a: str, rev_b: str) -> Optional[set[str]]:
    proc = subprocess.run(
        ["git", "-C", str(git_dir), "diff", "--no-renames", "--name-only", "-z", rev_a, rev_b],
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
    meta_commit, base_commit = meta.get("commit"), meta.get("base_commit")
    if meta_commit and db_commit and str(meta_commit) != str(db_commit):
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
            return set(explicit)

    if (
        meta.get("allow_git_drift_fallback") is False
        or not (eff_commit := db_commit or meta_commit)
        or not base_commit
    ):
        return None
    if str(eff_commit) == str(base_commit):
        if (db_commit and str(db_commit) == str(base_commit)) or meta.get("coverage_db_sha1"):
            return set()
        return _git_diff_name_only_no_renames(repo_root, str(eff_commit), str(base_commit))

    if (
        local_diff := _git_diff_name_only_no_renames(repo_root, str(eff_commit), str(base_commit))
    ) is not None:
        return local_diff
    rem = subprocess.run(
        ["git", "-C", str(repo_root), "config", "--get", "remote.origin.url"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rem.returncode != 0 or not (origin_url := rem.stdout.strip()):
        return None
    with tempfile.TemporaryDirectory(prefix="cbts_drift_") as tmp_d:
        if subprocess.run(["git", "init", tmp_d], capture_output=True, check=False).returncode != 0:
            return None
        try:
            fproc = subprocess.run(
                [
                    "git",
                    "-C",
                    tmp_d,
                    "fetch",
                    "--no-tags",
                    "--depth=1",
                    origin_url,
                    str(eff_commit),
                    str(base_commit),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            return None
        return (
            _git_diff_name_only_no_renames(Path(tmp_d), str(eff_commit), str(base_commit))
            if fproc.returncode == 0
            else None
        )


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
    if (expected_sha1 := meta.get("coverage_db_sha1")) is not None:
        try:
            actual_sha1 = hashlib.sha1(Path(coverage_db_path).read_bytes()).hexdigest()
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
    if embedded_commit and meta_commit and str(meta_commit) != str(embedded_commit):
        return (
            f"coverage DB metadata commit {str(meta_commit)[:10]} "
            f"does not match database commit {str(embedded_commit)[:10]}"
        )
    if meta.get("replay"):
        if not embedded_commit and has_native_res:
            return "native_db_drift_conflict: unstamped coverage database cannot verify replay base"
        if embedded_commit and not meta_commit:
            return "coverage DB metadata missing replay commit"
    if (
        input_base_commit
        and meta.get("base_commit")
        and str(input_base_commit) != str(meta["base_commit"])
    ):
        return "coverage DB metadata base_commit does not match input base_commit"
    if input_head_commit and meta.get("pr_head") and str(input_head_commit) != str(meta["pr_head"]):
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


@dataclass
class _Args:
    input_json: Optional[str]
    list_needed_diffs: bool
    repo_root: str
    test_db: Optional[str]
    groovy_file: Optional[str]
    coverage_db: Optional[str]
    coverage_db_meta: Optional[str]
    no_data_policy: str
    native_mode: str = DEFAULT_NATIVE_MODE


@click.command("main", context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_json", required=False)
@click.option(
    "--list-needed-diffs",
    "list_needed_diffs",
    is_flag=True,
    help="Print the union of all rules' needs_diff_for patterns and exit.",
)
@click.option("--repo-root", default=".", help="Path to the TRT-LLM repo root.")
@click.option("--test-db", default=None, help="Override path to the test-db YAML directory.")
@click.option("--groovy-file", default=None, help="Override path to the Jenkins test Groovy file.")
@click.option(
    "--coverage-db", default=None, help="Path to cbts_touchmap.sqlite for Tier-2 narrowing."
)
@click.option("--coverage-db-meta", default=None, help="Path to artifact's --print-selection JSON.")
@click.option(
    "--no-data-policy", type=click.Choice(NO_DATA_POLICIES), default=DEFAULT_NO_DATA_POLICY
)
@click.option("--native-mode", type=click.Choice(NATIVE_MODES), default=DEFAULT_NATIVE_MODE)
def main(**kwargs):
    """CBTS — Change-Based Testing Selection for TRT-LLM CI."""
    sys.exit(_run(_Args(**kwargs)))


def _run(args: _Args) -> int:
    if args.list_needed_diffs:
        patterns = set(COVERAGE_NEEDS_DIFF_FOR) | (
            set(NATIVE_NEEDS_DIFF_FOR) if args.native_mode != "off" else set()
        )
        for cls in RULE_CLASSES:
            patterns.update(cls.needs_diff_for)
        for p in sorted(patterns):
            print(p)
        return 0

    if not args.input_json:
        print("error: INPUT_JSON is required (or pass --list-needed-diffs)", file=sys.stderr)
        return 2
    input_path = Path(args.input_json)
    if not input_path.is_file():
        print(f"error: INPUT_JSON not found: {input_path}", file=sys.stderr)
        return 2

    repo_root, test_db_dir, groovy_path = resolve_checkout_paths(
        args.repo_root, args.test_db, args.groovy_file
    )
    if not test_db_dir.is_dir():
        print(f"error: test-db directory not found: {test_db_dir}", file=sys.stderr)
        return 2
    if not groovy_path.is_file():
        print(f"error: Jenkins groovy file not found: {groovy_path}", file=sys.stderr)
        return 2

    yaml_index = YAMLIndex.load(test_db_dir)
    stages = parse_stages_from_groovy(groovy_path, include_post_merge=True)
    raw_input_data = json.loads(input_path.read_text())
    pr, selector, result = evaluate_tier1_and_preflight(
        raw_input_data, repo_root, yaml_index, stages, native_mode=args.native_mode
    )

    if not (result.scope is None and result.coverage_decline_reason):
        meta, meta_load_error = _load_coverage_db_meta_checked(args.coverage_db_meta)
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
        if result.scope is None and not args.coverage_db and result.coverage_decline_reason:
            _attach_fallback_decline(result.reasons, result.coverage_decline_reason)

        if args.coverage_db and result.scope is None:
            tier, note, db = None, "", None
            result.coverage_freshness = "ok" if result.coverage_db_drift is not None else "unknown"
            try:
                db = open_db(args.coverage_db)
                if (
                    embedded_rev := db.collection_commit() if db is not None else None
                ) and not result.coverage_db_commit:
                    result.coverage_db_commit = embedded_rev
                residual_list = list(result.coverage_residual_files or ())
                has_native_res = args.native_mode != "off" and any(
                    not p.endswith(".py") for p in residual_list
                )
                drift_files, gate_err, is_meta_err = verify_db_meta_and_drift(
                    repo_root,
                    args.coverage_db,
                    db,
                    meta,
                    meta_load_error,
                    has_meta_arg=bool(args.coverage_db_meta),
                    residual_files=residual_list,
                    has_native_res=has_native_res,
                    input_base_commit=raw_input_data.get("base_commit"),
                    input_head_commit=raw_input_data.get("head_commit"),
                    fallback_commit=result.coverage_db_commit,
                )
                if gate_err is not None:
                    if is_meta_err and (
                        result.coverage_compatibility == "clean"
                        or not meta.get("patch_apply_status")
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
                        native_mode=args.native_mode,
                        drift_changed_files=drift_files,
                    )
            except Exception as e:  # noqa: BLE001 — CBTS must never break CI
                note, tier = f"coverage tier errored: {e}", None
            finally:
                if callable(close_fn := getattr(db, "close", None)):
                    close_fn()

            if tier is not None:
                result.scope = "coverage"
                result.scopes = sorted(
                    {r.scope for _, r in selector.pairs if r.scope and r.scope != "noop"}
                    | {"coverage"}
                )
                result.affected_stages = tier.affected_stages
                result.coverage_dropped_stages = sorted(tier.dropped)
                result.coverage_no_diff_files = int(tier.detail.get("no_diff_files") or 0)
                if tier.removed:
                    write_coverage_test_db(test_db_dir, repo_root / "cbts_test_db", tier.removed)
                    result.test_db_dir_override = "cbts_test_db"
                    durations = load_durations(repo_root / "tests/integration/defs/.test_durations")
                    result.affected_stage_test_counts, result.affected_stage_split_counts = (
                        compute_coverage_stage_counts(
                            set(result.affected_stages), stages, yaml_index, tier.removed, durations
                        )
                    )
                cov_reason = {
                    **tier.detail,
                    "narrowed_stages": len(result.affected_stage_split_counts),
                }
                result.reasons = [x for x in result.reasons if x.get("source") != "fallback"] + [
                    cov_reason
                ]
            elif note:
                result.coverage_decline_reason = note
                result.coverage_decline_category = _coverage_decline_category(note)
                _attach_fallback_decline(result.reasons, note)

    if result.scope is not None and result.block_filters:
        write_filtered_test_db(test_db_dir, repo_root / "cbts_test_db", result.block_filters)
        result.test_db_dir_override = "cbts_test_db"
        affected_set = set(result.affected_stages)
        result.affected_stage_test_counts = compute_stage_test_counts(
            yaml_index, stages, affected_set, result.block_filters
        )
        durations = load_durations(repo_root / "tests/integration/defs/.test_durations")
        result.affected_stage_split_counts = compute_stage_split_counts(
            yaml_index, stages, affected_set, result.block_filters, durations
        )

    _log_decision_to_stderr(stages, result)
    sys.stdout.write(result.to_json())
    return 0


def _log_decision_to_stderr(stages: dict[str, Stage], result: SelectionResult) -> None:
    out = sys.stderr
    print(
        "=" * 64
        + "\nCBTS decision (diagnostic; stderr only):"
        + f"\n  scope: {result.scope}\n  test_db_dir_override: {result.test_db_dir_override}",
        file=out,
    )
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
        print(f"  affected_stage_test_counts ({len(result.affected_stage_test_counts)}):", file=out)
        for name, count in sorted(result.affected_stage_test_counts.items()):
            split = result.affected_stage_split_counts.get(name)
            print(
                f"    - {name}: {count}{f' -> {split} shard(s)' if split is not None else ''}",
                file=out,
            )
    print(f"  affected_stages ({len(result.affected_stages)}):", file=out)
    for name in sorted(result.affected_stages):
        st = stages.get(name)
        print(f"    - {name}{f' [yaml_stem={st.yaml_stem}]' if st else ''}", file=out)
    print("=" * 64, file=out)


if __name__ == "__main__":
    main()
