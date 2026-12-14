#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Report newly unscheduled entries and redundancy in L0 test-db changes.

Run directly with Python and PyYAML, or with
`pre-commit run --hook-stage manual validate-l0-test-db --from-ref BASE --to-ref HEAD`.
The checker compares the selected snapshots of the Jenkins stages and test-db.
It reports new redundancy and rechecks edited registrations for existing redundancy.
An omitted end revision uses the working tree, including untracked L0 lists.
Runtime-dependent liveness and possible overlap are reported as warnings.
GitHub runs the hook in advisory mode and displays its output in the job summary.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from fnmatch import fnmatch
from functools import cached_property, lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CBTS_ROOT = _REPO_ROOT / "jenkins" / "scripts" / "cbts"
if str(_CBTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CBTS_ROOT))

import yaml  # noqa: E402
from cbts.blocks import (  # noqa: E402
    Block,
    Stage,
    TestSelector,
    YAMLIndex,
    block_matches_stage,
    normalize_test_id,
    parse_stage_text,
    parse_unittest_selector,
    rendered_stage,
    strip_groovy_comments,
)

_GROOVY = "jenkins/L0_Test.groovy"
_TEST_DB = "tests/integration/test_lists/test-db"
_MAX_LISTED_ENTRIES = 5
_NAMED_LIST_ARCHES = {"l0_sanity_check": ("x86", "sbsa")}
_NAMED_LIST_CALL = re.compile(r"""\brunLLMTestlistOn\w+\(\s*[^,]+,\s*[^,]+,\s*["'](l0_\w+)["']""")
_LIST_LITERAL = re.compile(r"""["'](l0_\w+)["']""")
_PRE = "pre_merge"
_POST = "post_merge"
_RUNTIME_HARDWARE_FIELDS = {"cpu", "gpu", "system_gpu_count"}
_UNSUPPORTED_DIRECTIVE = re.compile(r"\s(?:SKIP|XFAIL|UNSTABLE)(?:\s|$)")
Mako = tuple[tuple[str, str], ...]
BlockLocation = tuple[str, str, int]


def _stages_from_text(source: str) -> list[Stage]:
    stages = list(parse_stage_text(source, include_post_merge=True).values())
    # Package sanity stages pass the list directly. Their GPU and distro come
    # from sysinfo on the node running the installed wheel.
    for context in sorted(set(_NAMED_LIST_CALL.findall(strip_groovy_comments(source)))):
        for arch in _NAMED_LIST_ARCHES.get(context, ()):
            name = f"PackageSanityCheck-{arch}"
            stages.append(
                Stage(
                    name,
                    context,
                    arch,
                    1,
                    1,
                    {
                        "stage": _PRE,
                        "auto_trigger": "others",
                        "orchestrator": "mpi",
                        "system_gpu_count": "1",
                    },
                )
            )
    return [rendered_stage(stage) for stage in stages]


def _location(block: Block) -> BlockLocation:
    return block.filename, block.yaml_stem, block.block_index


def _condition_key(block: Block) -> str:
    return json.dumps(block.condition, sort_keys=True, default=str)


def _can_compare_registration(raw: str) -> bool:
    selector = raw.partition("#")[0].strip()
    return not (
        selector.startswith("full:") or "${" in selector or _UNSUPPORTED_DIRECTIVE.search(selector)
    )


@dataclass(frozen=True)
class _Listing:
    block: BlockLocation
    index: int
    raw: str

    @property
    def key(self) -> str:
        return normalize_test_id(self.raw)


class _OccurrenceLoader(yaml.SafeLoader):
    def compose_node(self, parent: yaml.Node | None, index: int | yaml.Node | None) -> yaml.Node:
        event = self.peek_event()
        node = super().compose_node(parent, index)
        if isinstance(event, yaml.AliasEvent) and isinstance(node, yaml.ScalarNode):
            return yaml.ScalarNode(node.tag, node.value, event.start_mark, event.end_mark)
        return node


@dataclass
class _Snapshot:
    groovy: str
    files: dict[str, str]

    @cached_property
    def blocks(self) -> list[Block]:
        index = YAMLIndex()
        for name, content in sorted(self.files.items()):
            index.load_text(name, content)
        return index.blocks

    @cached_property
    def stages_by_context(self) -> dict[str, list[Stage]]:
        stages = defaultdict(list)
        for stage in _stages_from_text(self.groovy):
            stages[stage.yaml_stem].append(stage)
        return stages

    @cached_property
    def matches(self) -> dict[BlockLocation, list[Stage]]:
        return {
            _location(block): [
                stage
                for stage in self.stages_by_context[block.yaml_stem]
                if block_matches_stage(block, stage)
            ]
            for block in self.blocks
        }

    @cached_property
    def unmodeled_contexts(self) -> set[str]:
        return (
            set(_LIST_LITERAL.findall(strip_groovy_comments(self.groovy)))
            - self.stages_by_context.keys()
        )

    def liveness_uncertainty(self, block: Block) -> set[str] | None:
        """Return missing information, or None for a definite stage mismatch."""
        if not self.groovy.strip() or block.yaml_stem in self.unmodeled_contexts:
            return {"Jenkins stage configuration"}
        possible = []
        for stage in self.stages_by_context[block.yaml_stem]:
            if not stage.name.startswith("CPU-"):
                # The platform runner gets these fields from the test node.
                stage = replace(
                    stage,
                    mako={
                        key: value
                        for key, value in stage.mako.items()
                        if key not in _RUNTIME_HARDWARE_FIELDS
                    },
                )
            if block_matches_stage(block, stage):
                possible.append(_unknown_fields(block, stage))
        if not possible:
            return None
        return set.union(*possible) if all(possible) else set()

    @cached_property
    def nodes(self) -> dict[BlockLocation, yaml.MappingNode]:
        found = {}
        for filename, text in self.files.items():
            root = yaml.compose(text, Loader=_OccurrenceLoader)
            if not isinstance(root, yaml.MappingNode):
                continue
            for context, blocks in root.value:
                if context.value == "version" or not isinstance(blocks, yaml.SequenceNode):
                    continue
                for i, block in enumerate(blocks.value):
                    if isinstance(block, yaml.MappingNode):
                        found[(filename, context.value, i)] = block
        return found

    def entry_node(self, entry: _Listing) -> yaml.Node:
        node = self.nodes[entry.block]
        for key, tests in node.value:
            if key.value == "tests" and isinstance(tests, yaml.SequenceNode):
                return tests.value[entry.index]
        return node

    def line(self, entry: _Listing) -> int:
        return self.entry_node(entry).start_mark.line + 1

    def describe(self, entry: _Listing) -> str:
        return f"'{entry.raw}' (line {self.line(entry)} of {entry.block[0]})"


def _listings(block: Block) -> Iterator[_Listing]:
    for i, raw in enumerate(block.tests):
        if isinstance(raw, str) and normalize_test_id(raw):
            yield _Listing(_location(block), i, raw)


def _unknown_fields(block: Block, stage: Stage) -> set[str]:
    return {
        field
        for kind in ("terms", "ranges", "wildcards")
        for field in (block.condition.get(kind) or {})
        if field not in stage.mako
    }


def _liveness_issues(head: _Snapshot, base: _Snapshot) -> list[str]:
    prior_entries: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    prior_unconfirmed: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for block in base.blocks:
        identity = (block.yaml_stem, _condition_key(block))
        uncertain = base.liveness_uncertainty(block)
        if uncertain is None:
            prior_entries[identity].update(entry.key for entry in _listings(block))
        elif uncertain:
            prior_unconfirmed[identity].update(entry.key for entry in _listings(block))

    issues = []
    for block in head.blocks:
        identity = (block.yaml_stem, _condition_key(block))
        uncertain = head.liveness_uncertainty(block)
        if uncertain is not None and not uncertain:
            continue
        baseline = prior_entries if uncertain is None else prior_unconfirmed
        known = baseline[identity]
        entries = []
        for entry in _listings(block):
            if known[entry.key]:
                known[entry.key] -= 1
            else:
                entries.append(entry)
        if not entries:
            continue
        if uncertain:
            fields = ", ".join(sorted(uncertain))
            print(
                f"WARNING: {block.filename}:{head.line(entries[0])}: L0 selection for "
                f"'{block.yaml_stem}' block {block.block_index} depends on runtime values "
                f"({fields}).",
                file=sys.stderr,
            )
            continue
        if len(entries) == 1:
            entry = entries[0]
            details = f"'{entry.raw}' is in a block that no live L0 stage selects"
        else:
            shown = ", ".join(f"'{entry.raw}'" for entry in entries[:_MAX_LISTED_ENTRIES])
            if len(entries) > _MAX_LISTED_ENTRIES:
                shown += f" and {len(entries) - _MAX_LISTED_ENTRIES} more"
            details = (
                f"no live L0 stage selects {len(entries)} newly unscheduled entries "
                f"in this block: {shown}"
            )
        issues.append(
            f"{block.filename}:{head.line(entries[0])}: {details} "
            f"('{block.yaml_stem}' block {block.block_index}). "
            "Check the condition or the stage in jenkins/L0_Test.groovy."
        )
    return issues


def _covers(a: TestSelector, b: TestSelector) -> bool:
    """Return whether pytest's static target and option rules allow containment."""
    if a.opaque is not None or b.opaque is not None:
        return False
    if b.segments[: len(a.segments)] != a.segments or (a.extras, a.ignore_globs) != (
        b.extras,
        b.ignore_globs,
    ):
        return False
    if any(not option.startswith(("--import-mode=", "--import-mode ")) for option in a.extras):
        return False
    if a.params is not None and (a.params != b.params or a.segments != b.segments):
        return False
    if (a.k is not None or a.m is not None) and (
        (a.k, a.m) != (b.k, b.m) or a.segments != b.segments
    ):
        return False
    if a.path_length < b.path_length:
        name = b.segments[b.path_length - 1]
        if name.endswith(".py") and not any(
            fnmatch(name, pattern) for pattern in ("test_*.py", "*_test.py")
        ):
            return False
        for glob in a.ignore_globs:
            if glob.startswith(("/", "../")) or glob == "..":
                return False
            if any(
                fnmatch("/".join(b.segments[:i]), glob)
                for i in range(a.path_length + 1, b.path_length + 1)
            ):
                return False
    for ignored in a.ignores:
        a_path, b_path = a.segments[: a.path_length], b.segments[: b.path_length]
        if a_path[: len(ignored)] == ignored:
            # pytest collects an explicitly named target under an ignored path.
            continue
        if len(ignored) > len(b_path) and ignored in b.ignores:
            continue
        shared = min(len(ignored), len(b_path))
        if ignored[:shared] == b_path[:shared]:
            return False
    return True


def _requires_post_merge(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "post_merge"
    if isinstance(node, ast.BoolOp):
        children = map(_requires_post_merge, node.values)
        return all(children) if isinstance(node.op, ast.Or) else any(children)
    return False


@lru_cache(maxsize=16384)
def _post_merge_only(key: str) -> bool:
    expression = parse_unittest_selector(key).m
    if expression is None:
        return False
    try:
        return _requires_post_merge(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError:
        return False


def _covers_phases(covering: set[str], covered: set[str], key: str) -> bool:
    if not covered:
        return False
    return covered <= covering or (
        covered == {_POST} and _PRE in covering and not _post_merge_only(key)
    )


def _mako_slot(stage: Stage) -> Mako:
    values = {key: value for key, value in stage.mako.items() if key != "stage"}
    for variant in ("ModelExpress", "OnDemand", "PackageSanityCheck"):
        if f"-{variant}-" in stage.name or stage.name.startswith(f"{variant}-"):
            values[variant] = "true"
    return tuple(sorted(values.items()))


@dataclass
class _Run:
    entry: _Listing
    stages: dict[str, str]

    @cached_property
    def phases(self) -> set[str]:
        return set(self.stages.values())


@dataclass(frozen=True)
class _Redundancy:
    entries: tuple[_Listing, ...]
    covering: _Listing | None = None


FindingKey = tuple[str, str, Mako, bool]


def _redundancies(
    snapshot: _Snapshot, edited: Callable[[_Listing], bool] | None = None
) -> dict[FindingKey, list[_Redundancy]]:
    findings: dict[FindingKey, list[_Redundancy]] = defaultdict(list)
    runs: dict[Mako, dict[str, list[_Run]]] = defaultdict(lambda: defaultdict(list))
    for block in snapshot.blocks:
        stages = snapshot.matches[_location(block)]
        if not stages:
            continue
        entries: dict[str, list[_Listing]] = defaultdict(list)
        for entry in _listings(block):
            if _can_compare_registration(entry.raw):
                entries[entry.key].append(entry)
        stages_by_mako: dict[Mako, dict[str, str]] = defaultdict(dict)
        for stage in stages:
            mako = _mako_slot(stage)
            # Distinct runtime constraints may describe disjoint placements.
            unknown = _unknown_fields(block, stage)
            if not stage.name.startswith("CPU-"):
                unknown |= _RUNTIME_HARDWARE_FIELDS
            runtime = tuple(
                sorted(
                    (f"{kind}.{name}", json.dumps(value, sort_keys=True))
                    for kind in ("terms", "ranges", "wildcards")
                    for name, value in (block.condition.get(kind) or {}).items()
                    if name in unknown
                )
            )
            stages_by_mako[mako + runtime][stage.name] = stage.mako["stage"]
        for key, copies in entries.items():
            representative = next(
                (entry for entry in copies if edited and edited(entry)), copies[0]
            )
            for mako, stage_phases in stages_by_mako.items():
                selected = {
                    name: phase
                    for name, phase in stage_phases.items()
                    if phase != _PRE or not _post_merge_only(key)
                }
                if selected:
                    runs[mako][key].append(_Run(representative, selected))
            if len(copies) > 1:
                findings["same block", key, (), False].extend(
                    _Redundancy((copies[0], copy)) for copy in copies[1:]
                )

    for mako, entries in runs.items():
        selectors = {key: parse_unittest_selector(key) for key in entries}
        by_target: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for key, selector in selectors.items():
            if selector.opaque is None:
                by_target[selector.segments].append(key)
        for key, occurrences in entries.items():
            # The pre-merge listing takes priority when phase coverage is mutual.
            ordered = sorted(
                occurrences, key=lambda run: (_PRE not in run.phases, -len(run.phases))
            )
            for i, run in enumerate(ordered):
                earlier = min(
                    (
                        candidate
                        for candidate in ordered[:i]
                        if _covers_phases(candidate.phases, run.phases, key)
                    ),
                    key=lambda candidate: (
                        not run.stages.keys() <= candidate.stages.keys(),
                        not (edited and edited(candidate.entry)),
                    ),
                    default=None,
                )
                if earlier is not None:
                    possible = not run.stages.keys() <= earlier.stages.keys()
                    findings["cross block", key, mako, possible].append(
                        _Redundancy((earlier.entry, run.entry))
                    )

            selector = selectors[key]
            if selector.opaque is not None:
                continue
            covering_keys = sorted(
                other
                for i in range(len(selector.segments), 0, -1)
                for other in by_target.get(selector.segments[:i], ())
                if other != key and _covers(selectors[other], selector)
            )
            covers = [(other, _covers(selector, selectors[other])) for other in covering_keys]
            for run in occurrences:
                covering = min(
                    (
                        candidate.entry
                        for other, equivalent in covers
                        for candidate in entries[other]
                        if _covers_phases(candidate.phases, run.phases, key)
                        and (
                            not equivalent
                            or other < key
                            or not _covers_phases(run.phases, candidate.phases, other)
                        )
                    ),
                    key=lambda entry: not (edited and edited(entry)),
                    default=None,
                )
                if covering is not None:
                    findings["covered", key, mako, True].append(_Redundancy((run.entry,), covering))
    return findings


def _mako_text(mako: Mako) -> str:
    return ", ".join(f"{name}={value}" for name, value in mako)


def _changed_lines(base: dict[str, str], head: dict[str, str]) -> dict[str, set[int]]:
    changed = {}
    for name, content in head.items():
        before = base.get(name, "")
        if content != before:
            diff = SequenceMatcher(None, before.splitlines(), content.splitlines(), autojunk=False)
            changed[name] = {
                line
                for tag, _, _, start, stop in diff.get_opcodes()
                if tag != "equal"
                for line in range(start + 1, stop + 1)
            }
    return changed


def _duplicate_issues(
    head: _Snapshot,
    base: _Snapshot,
    added: dict[str, set[int]] | None = None,
) -> list[str]:
    baseline = _redundancies(base) if added is None else {}
    changed = _changed_lines(base.files, head.files) if added is None else added

    @lru_cache(maxsize=None)
    def edited(entry: _Listing) -> bool:
        lines = changed.get(entry.block[0])
        if not lines:
            return False
        node = head.entry_node(entry)
        start = node.start_mark.line + 1
        stop = max(start, node.end_mark.line + (node.end_mark.column > 0))
        return not lines.isdisjoint(range(start, stop + 1))

    issues = []
    overlaps: dict[tuple[_Listing, Mako], list[_Listing]] = defaultdict(list)
    for identity, findings in sorted(_redundancies(head, edited).items()):
        kind, key, mako, possible = identity
        previous_count = len(baseline.get(identity, ()))
        reported = [
            finding
            for i, finding in enumerate(findings)
            if (added is None and i >= previous_count)
            or any(edited(entry) for entry in finding.entries)
            or (finding.covering is not None and edited(finding.covering))
        ]
        if not reported:
            continue
        if kind == "covered":
            for finding in reported:
                assert finding.covering is not None
                overlaps[finding.covering, mako].append(finding.entries[0])
            continue

        copies = list(dict.fromkeys(entry for finding in reported for entry in finding.entries))
        if kind == "same block":
            location = f"in {copies[0].block[0]}"
        else:
            location = f"on blocks that run for the same mako ({_mako_text(mako)})"
        label = "Possible duplicate test-db registration" if possible else "Duplicate test-db entry"
        report = [f"{label} found for '{key}' {location} ({len(copies)} occurrences):"]
        for i, entry in enumerate(copies, 1):
            report.append(
                f"  Occurrence {i} at line {head.line(entry)} of {entry.block[0]}: '{entry.raw}'"
            )
        if possible:
            report.append("Check which tests each stage selects before changing a registration.")
            print("WARNING: " + "\n".join(report), file=sys.stderr)
        else:
            issues.append("\n".join(report))

    for (covering, mako), entries in overlaps.items():
        report = [
            f"WARNING: Possible test-db overlap: {head.describe(covering)} may cover "
            f"{len(entries)} other registration(s) for the same mako ({_mako_text(mako)}):",
            *(f"  {head.describe(entry)}" for entry in entries[:_MAX_LISTED_ENTRIES]),
        ]
        if len(entries) > _MAX_LISTED_ENTRIES:
            report.append(f"  and {len(entries) - _MAX_LISTED_ENTRIES} more")
        report.append(
            "Check the rendered stage and pytest collection before changing a registration."
        )
        print("\n".join(report), file=sys.stderr)
    return issues


def find_duplicate_issues(
    head_groovy: str,
    head_yamls: dict[str, str],
    added: dict[str, set[int]],
) -> list[str]:
    """Find repeats and containment involving the specified head lines."""
    return _duplicate_issues(_Snapshot(head_groovy, head_yamls), _Snapshot("", {}), added)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, check=False, capture_output=True, text=True)


@dataclass(frozen=True)
class Scope:
    base: str
    to_ref: str


class _NoMergeBaseError(RuntimeError):
    """The checkout does not prove which changes belong to the requested range."""


def _resolve_commit(repo: Path, rev: str, what: str) -> str:
    result = _git(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{rev}^{{commit}}")
    if result.returncode:
        raise RuntimeError(f"{what} {rev} does not resolve to a commit in this checkout")
    return result.stdout.strip()


def resolve_scope(repo: Path, base: str | None, to_ref: str | None = None) -> Scope:
    """Use the revisions' merge base and read HEAD's worktree if the end is omitted."""
    base_sha = _resolve_commit(repo, base or "HEAD", "base")
    end = _resolve_commit(repo, to_ref, "--to-ref") if to_ref else ""
    ancestor = _git(repo, "merge-base", base_sha, end or "HEAD")
    if ancestor.returncode == 0:
        return Scope(ancestor.stdout.strip(), end)
    if ancestor.returncode != 1:
        raise RuntimeError(ancestor.stderr.strip() or "git merge-base failed")
    raise _NoMergeBaseError(
        f"No merge base for {base_sha[:12]} and {end[:12] or 'HEAD'}. "
        "Skipping the L0 test-db comparison."
    )


def _git_show(repo: Path, rev: str, path: str) -> str:
    result = _git(repo, "show", f"{rev}:{path}")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Could not read {path} at {rev}")
    return result.stdout


def _files_at(repo: Path, rev: str) -> set[str]:
    if not rev:
        return {
            path.relative_to(repo).as_posix()
            for pattern in ("l0_*.yml", "l0_*.yaml")
            for path in (repo / _TEST_DB).glob(pattern)
            if path.is_file()
        } | ({_GROOVY} if (repo / _GROOVY).is_file() else set())
    listing = _git(repo, "ls-tree", "-r", "-z", "--name-only", rev, "--", _TEST_DB, _GROOVY)
    if listing.returncode:
        raise RuntimeError(listing.stderr.strip() or "git ls-tree failed")
    return {
        path
        for path in listing.stdout.split("\0")
        if path == _GROOVY
        or (
            Path(path).parent.as_posix() == _TEST_DB
            and Path(path).match("l0_*")
            and Path(path).suffix in {".yml", ".yaml"}
        )
    }


def _read_at(repo: Path, rev: str, paths: set[str]) -> dict[str, str]:
    return {
        path: _git_show(repo, rev, path) if rev else (repo / path).read_text()
        for path in sorted(paths)
    }


def _snapshot(files: dict[str, str]) -> _Snapshot:
    return _Snapshot(
        files.get(_GROOVY, ""),
        {Path(path).name: text for path, text in files.items() if path.endswith(".yml")},
    )


def collect_list_issues(repo: Path, scope: Scope) -> list[str]:
    """Compare liveness at the base and end of a check."""
    base, head = _snapshots_at(repo, scope)
    return _liveness_issues(head, base)


def _snapshots_at(repo: Path, scope: Scope) -> tuple[_Snapshot, _Snapshot]:
    base_files = _read_at(repo, scope.base, _files_at(repo, scope.base))
    head_files = _read_at(repo, scope.to_ref, _files_at(repo, scope.to_ref))
    return _snapshot(base_files), _snapshot(head_files)


_CHECKS: dict[str, tuple[str, Callable[[_Snapshot, _Snapshot], list[str]]]] = {
    "liveness": ("L0 test-db liveness check", _liveness_issues),
    "duplicates": ("L0 test-db duplicate entry check", _duplicate_issues),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check L0 test-db changes for liveness and duplication issues"
    )
    parser.add_argument(
        "--from-ref",
        help="Find the merge base with this revision. Defaults to PRE_COMMIT_FROM_REF or HEAD.",
    )
    parser.add_argument(
        "--to-ref",
        help="End revision. Defaults to PRE_COMMIT_TO_REF or the working tree.",
    )
    for mode in _CHECKS:
        parser.add_argument(f"--{mode}", action="store_true", help=f"Run only the {mode} check.")
    args = parser.parse_args(argv)
    repo = _REPO_ROOT
    modes = [mode for mode in _CHECKS if getattr(args, mode)] or list(_CHECKS)
    to_ref = args.to_ref or os.environ.get("PRE_COMMIT_TO_REF")
    try:
        if (
            not to_ref
            and _git(repo, "rev-parse", "--quiet", "--verify", "MERGE_HEAD").returncode == 0
        ):
            print("Skipping the in-progress local merge. GitHub checks the PR merge commit.")
            return 0
        scope = resolve_scope(repo, args.from_ref or os.environ.get("PRE_COMMIT_FROM_REF"), to_ref)
        end = scope.to_ref[:12] if scope.to_ref else "the working tree"
        print(f"Scope: L0 test-db changes from {scope.base[:12]} to {end}.", flush=True)
        base_files = _read_at(repo, scope.base, _files_at(repo, scope.base))
        head_files = _read_at(repo, scope.to_ref, _files_at(repo, scope.to_ref))
    except _NoMergeBaseError as exc:
        print(f"WARNING: {exc}", file=sys.stderr)
        return 0
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: L0 test-db check could not run: {exc}", file=sys.stderr)
        return 1

    extension_issues = [
        f"{path}: L0 test-db files must use .yml. Rename this file so CBTS can discover it."
        for path, content in head_files.items()
        if path.endswith(".yaml") and base_files.get(path) != content
    ]
    for issue in extension_issues:
        print(issue, file=sys.stderr)
    base, head = _snapshot(base_files), _snapshot(head_files)
    if base == head:
        return int(bool(extension_issues))
    results = [_run_check(head, base, mode) for mode in modes]
    return max(int(bool(extension_issues)), *results)


def _run_check(head: _Snapshot, base: _Snapshot, mode: str) -> int:
    name, collect = _CHECKS[mode]
    print(f"Starting {name}...", flush=True)
    try:
        issues = collect(head, base)
    except (OSError, RuntimeError, yaml.YAMLError) as exc:
        print(f"ERROR: {name} could not run: {exc}", file=sys.stderr)
        return 1
    if not issues:
        print(f"OK: {name} found no confirmed issues in this diff.")
        return 0
    print(f"Found {len(issues)} issue(s) in {name}:\n", file=sys.stderr)
    for issue in issues:
        print(f"{issue}\n", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
