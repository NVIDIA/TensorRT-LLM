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
"""Resolve `/bot run --test-case` ids to the Jenkins stages that run them.

    python3 -m cbts.command test-case --tests-file FILE [--gpu-type A10,H100_PCIe]

For each requested test this finds every test-db entry that covers it (`cbts.test_case`),
then the stages whose test-db context holds that entry's block and whose name-derived mako
satisfies the block's condition (`cbts.blocks.block_matches_stage`). One stage per stage
family runs the test (shard 1; the narrowed list fits in a single shard). When several
variants of a platform match one block, only the plainest runs: pre-merge before
Post-Merge, the default stage before DeepSeek/GptOss and Ray variants. Perf and OnDemand
stages are never resolved.

The command writes a narrowed test-db (`--output-dir`) in which each selected block holds
only the requested tests, rewritten from their covering entries, and prints a JSON decision:
scope, affected_stages, affected_stage_split_counts, test_db_dir_override, test_cases,
errors. It exits 1 when there are errors (an unmatched test, too many stages).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence

import click
import yaml

from cbts.blocks import (
    Block,
    Stage,
    YAMLIndex,
    block_matches_stage,
    find_context_files,
    parse_stages_from_groovy,
    write_context_file,
)
from cbts.test_case import (
    best_covering_entry,
    parse_test_cases,
    rewrite_entry,
    stage_selects_unittest,
    suggest_entries,
    unittest_cpu_only,
)

TEST_CASE_SCOPE = "test_case"
DEFAULT_OUTPUT_DIR = "test_case_test_db"
DEFAULT_MAX_STAGES = 20

# Stage-name shard suffix: `-<k>` or `-<k>_of_<n>`.
_SHARD_SUFFIX_RE = re.compile(r"-\d+(?:_of_\d+)?$")

# renderTestDB passes `cpu=<arch>` to trt-test-db for CPU- stages (from the job's target arch).
_CPU_BY_ARCH = {"x86": "x86_64", "sbsa": "aarch64"}


def stage_family(stage_name: str) -> str:
    """Strip the shard suffix: `A10-PyTorch-2` -> `A10-PyTorch`."""
    return _SHARD_SUFFIX_RE.sub("", stage_name)


def is_supported_stage(stage_name: str) -> bool:
    """Whether a resolved test may run on this stage.

    Perf stages generate their tests from the list and skip collection. OnDemand stages run
    only when named (`--stage-list` with `--test-case`), never from a resolution.
    """
    return "Perf" not in stage_name and "-OnDemand-" not in stage_name


def _variant_rank(stage_name: str) -> tuple[bool, bool, bool]:
    """Lower is plainer. Compared only among stages that match the same block."""
    return (
        "Post-Merge" in stage_name,
        "-DeepSeek-" in stage_name or "-GptOss-" in stage_name,
        "-Ray-" in stage_name,
    )


def _with_runtime_keys(stage: Stage) -> Stage:
    """Add the mako keys renderTestDB sets from the job rather than from the stage name."""
    if stage.name.startswith("CPU-") and stage.cpu_arch in _CPU_BY_ARCH:
        return replace(stage, mako={**stage.mako, "cpu": _CPU_BY_ARCH[stage.cpu_arch]})
    return stage


@dataclass
class EntryMatch:
    """A test-db entry that covers a requested test, and the stages chosen to run it."""

    test_id: str
    entry: str
    block: Block
    stages: list[str]

    @property
    def line(self) -> str:
        return rewrite_entry(self.entry, self.test_id)


@dataclass
class CaseSelection:
    """Stages and narrowed entries selected for the requested tests."""

    test_ids: list[str]
    matches: list[EntryMatch] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def affected_stages(self) -> list[str]:
        return sorted({stage for match in self.matches for stage in match.stages})

    def to_dict(self, test_db_dir_override: Optional[str]) -> dict:
        stages = self.affected_stages
        return {
            "scope": TEST_CASE_SCOPE,
            "affected_stages": stages,
            "affected_stage_split_counts": {stage: 1 for stage in stages},
            "test_db_dir_override": test_db_dir_override,
            "test_cases": [
                {
                    "test": test_id,
                    "stages": sorted(
                        {s for m in self.matches if m.test_id == test_id for s in m.stages}
                    ),
                    "entries": [
                        {
                            "context": m.block.yaml_stem,
                            "block": m.block.block_index,
                            "entry": m.entry,
                            "line": m.line,
                            "stages": m.stages,
                        }
                        for m in self.matches
                        if m.test_id == test_id
                    ],
                }
                for test_id in self.test_ids
            ],
            "errors": self.errors,
        }


def select_test_cases(
    test_ids: Sequence[str],
    yaml_index: YAMLIndex,
    stages: dict[str, Stage],
    gpu_types: Optional[Sequence[str]] = None,
    max_stages: int = DEFAULT_MAX_STAGES,
    repo_root: Optional[Path] = None,
) -> CaseSelection:
    """Choose the stages that run each test in `test_ids`; see the module docstring.

    With `repo_root`, a `unittest/` test goes only to stages whose unit-test marker expression
    keeps it (`cbts.test_case.unittest_cpu_only`).
    """
    selection = CaseSelection(test_ids=list(test_ids))
    runnable: dict[str, list[Stage]] = {}
    for stage in stages.values():
        if not is_supported_stage(stage.name):
            continue
        if gpu_types and stage.name.split("-", 1)[0] not in gpu_types:
            continue
        runnable.setdefault(stage.yaml_stem, []).append(_with_runtime_keys(stage))

    for test_id in test_ids:
        cpu_only = unittest_cpu_only(repo_root, test_id) if repo_root is not None else None
        covering_contexts: set[str] = set()
        for block in yaml_index.blocks:
            entry = best_covering_entry(block.tests, test_id)
            if entry is None:
                continue
            covering_contexts.add(block.yaml_stem)
            matching = [
                s
                for s in runnable.get(block.yaml_stem, [])
                if block_matches_stage(block, s) and stage_selects_unittest(s.name, cpu_only)
            ]
            if not matching:
                continue
            plainest = min(_variant_rank(s.name) for s in matching)
            first_shard: dict[str, Stage] = {}
            for stage in matching:
                if _variant_rank(stage.name) != plainest:
                    continue
                family = stage_family(stage.name)
                if family not in first_shard or stage.split_id < first_shard[family].split_id:
                    first_shard[family] = stage
            selection.matches.append(
                EntryMatch(
                    test_id=test_id,
                    entry=entry,
                    block=block,
                    stages=sorted(s.name for s in first_shard.values()),
                )
            )

        if any(m.test_id == test_id for m in selection.matches):
            continue
        if covering_contexts:
            restriction = f" with --gpu-type {','.join(gpu_types)}" if gpu_types else ""
            marker = (
                f"; as {'a' if cpu_only else 'not a'} cpu_only unit test it runs only on "
                f"{'CPU-' if cpu_only else 'non-CPU'} stages"
                if cpu_only is not None
                else ""
            )
            selection.errors.append(
                f"{test_id}: listed in test-db context(s) {sorted(covering_contexts)}, but no "
                f"supported stage{restriction} runs it (perf and OnDemand stages are not resolved{marker})"
            )
        else:
            all_entries = [e for b in yaml_index.blocks for e in b.tests]
            hints = "; ".join(suggest_entries(all_entries, test_id)) or "none"
            selection.errors.append(
                f"{test_id}: no test-db entry covers it (closest entries: {hints})"
            )

    if len(selection.affected_stages) > max_stages:
        selection.errors.append(
            f"the requested test cases need {len(selection.affected_stages)} stages, more than "
            f"the limit of {max_stages}; narrow them with --gpu-type or request fewer tests"
        )
    return selection


def write_test_case_test_db(src_dir: Path, output_dir: Path, matches: Sequence[EntryMatch]) -> None:
    """Write `<context>.yml` files holding only the selected blocks, narrowed to their tests.

    A block keeps its condition, so a stage's runtime render still applies trt-test-db's
    exact match; its `tests:` become the rewritten lines of the tests chosen for it.
    """
    lines_by_block: dict[str, dict[int, list[str]]] = {}
    for match in matches:
        if not match.stages:
            continue
        lines = lines_by_block.setdefault(match.block.yaml_stem, {}).setdefault(
            match.block.block_index, []
        )
        if match.line not in lines:
            lines.append(match.line)

    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    context_files = find_context_files(src_dir)
    for context in sorted(lines_by_block):
        data = yaml.safe_load(context_files[context].read_text()) or {}
        source_blocks = data[context]
        blocks = []
        for index in sorted(lines_by_block[context]):
            block = dict(source_blocks[index])
            block["tests"] = lines_by_block[context][index]
            blocks.append(block)
        write_context_file(output_dir, data, context, blocks)


def _log(selection: CaseSelection, out=sys.stderr) -> None:
    print("test-case selection:", file=out)
    for test_id in selection.test_ids:
        matches = [m for m in selection.matches if m.test_id == test_id]
        stages = sorted({s for m in matches for s in m.stages})
        print(f"  {test_id} -> {', '.join(stages) or '(no stage)'}", file=out)
        for m in matches:
            print(f"      [{m.block.yaml_stem}#{m.block.block_index}] {m.entry}", file=out)
    for error in selection.errors:
        print(f"  ERROR: {error}", file=out)


@click.command("test-case")
@click.option(
    "--tests-file",
    required=True,
    help="Requested test cases, separated by newlines or ';'.",
)
@click.option(
    "--gpu-type",
    default=None,
    help="Comma-separated GPU types (the first '-' token of a stage name) to restrict to.",
)
@click.option("--repo-root", default=".", help="TRT-LLM repo root (default: cwd).")
@click.option(
    "--test-db",
    default=None,
    help="Test-db directory (default: <repo-root>/tests/integration/test_lists/test-db).",
)
@click.option(
    "--groovy-file",
    default=None,
    help="Jenkins test Groovy file (default: <repo-root>/jenkins/L0_Test.groovy).",
)
@click.option(
    "--output-dir",
    default=DEFAULT_OUTPUT_DIR,
    show_default=True,
    help="Narrowed test-db directory, relative to --repo-root.",
)
@click.option("--output-json", default=None, help="Also write the JSON decision to this file.")
@click.option("--max-stages", default=DEFAULT_MAX_STAGES, show_default=True, type=int)
def main(
    tests_file, gpu_type, repo_root, test_db, groovy_file, output_dir, output_json, max_stages
):
    """Resolve `/bot run --test-case` ids to stages and write their narrowed test-db."""
    root = Path(repo_root)
    test_db_dir = Path(test_db) if test_db else root / "tests/integration/test_lists/test-db"
    groovy_path = Path(groovy_file) if groovy_file else root / "jenkins/L0_Test.groovy"
    gpu_types = [g.strip() for g in gpu_type.split(",") if g.strip()] if gpu_type else None

    try:
        test_ids = parse_test_cases(Path(tests_file).read_text())
    except ValueError as e:
        test_ids = []
        selection = CaseSelection(test_ids=[], errors=[str(e)])
    else:
        if test_ids:
            selection = select_test_cases(
                test_ids,
                YAMLIndex.load(test_db_dir),
                parse_stages_from_groovy(groovy_path, include_post_merge=True),
                gpu_types=gpu_types,
                max_stages=max_stages,
                repo_root=root,
            )
        else:
            selection = CaseSelection(test_ids=[], errors=["no test cases given"])

    override = None
    if not selection.errors:
        write_test_case_test_db(test_db_dir, root / output_dir, selection.matches)
        override = output_dir
    _log(selection)
    decision = json.dumps(selection.to_dict(override), indent=2)
    print(decision)
    if output_json:
        Path(output_json).write_text(decision)
    sys.exit(1 if selection.errors else 0)
