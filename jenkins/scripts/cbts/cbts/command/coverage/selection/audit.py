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
r"""Audit a CBTS touch DB (`cbts_touchmap.sqlite`) — format, scale, and coverage completeness.

Reports the format (stage prefix, schema_version, collection commit), scale,
per-stage known counts, the per-test footprint distribution, and the tests
whose capture looks incomplete (the same heuristic the selector uses).

Example::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command coverage selection audit \\
        --db cbts_touchmap.sqlite --list-untrusted
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import click

from cbts.blocks import YAMLIndex, block_matches_stage, parse_stages, stage_key_for_split
from cbts.coverage.selection.touch_db import (
    _LAUNCH_MARKERS,
    _MIN_FUNCS,
    _UNTRUSTED_STAGE_MARKERS,
    _WORKER_SENTINEL,
    TouchDB,
    db_key,
    split_stage,
)

# jenkins/scripts/cbts/cbts/command/coverage/selection/audit.py -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[7]
_DEFAULT_TEST_DB = _REPO_ROOT / "tests/integration/test_lists/test-db"
_DEFAULT_STAGE_CONFIG = _REPO_ROOT / "jenkins/scripts/test_stage_configs.json"


_MAX_RECORDED_SPLITS = 256


def recorded_split_counts(config_path: Path, recorded_stages: Iterable[str]) -> dict[str, int]:
    """Return each family's shard count as recorded in the audited run.

    Duration-based sizing can give a family more or fewer shards than the static `splits` value
    in the stage config. The recorded stage names show the count the run used. A family with no
    recorded shard keeps its static count.
    """
    recorded = set(recorded_stages)
    counts: dict[str, int] = {}
    for spec in json.loads(config_path.read_text())["configs"]:
        name = spec["name"]
        highest = 0
        for k in range(1, _MAX_RECORDED_SPLITS + 1):
            # The name of shard 1 differs between one shard and many only for `_of_N` names.
            candidates = {stage_key_for_split(name, k, 1), stage_key_for_split(name, k, 2)}
            if candidates & recorded:
                highest = k
        if highest:
            counts[name] = highest
    return counts


def _fmt_pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.0f}%" if d else "n/a"


@click.command("audit", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--db", required=True, help="path to cbts_touchmap.sqlite")
@click.option("--list-untrusted", is_flag=True, help="print every untrusted test")
@click.option(
    "--min-funcs", type=int, default=_MIN_FUNCS, help=f"near-empty floor (default {_MIN_FUNCS})"
)
@click.option(
    "--test-db",
    default=str(_DEFAULT_TEST_DB),
    help="test-db dir to diff against the DB (HEAD coverage gap); '' to skip",
)
@click.option(
    "--stage-config",
    default=str(_DEFAULT_STAGE_CONFIG),
    help="Stage config JSON to read stage defs from",
)
@click.option("--list-not-in-db", is_flag=True, help="print every gap case (default: first 15)")
def main(db, list_untrusted, min_funcs, test_db, stage_config, list_not_in_db):
    """Audit a CBTS touch DB (`cbts_touchmap.sqlite`) — format, scale, and coverage completeness."""
    args = _Args(db, list_untrusted, min_funcs, test_db, stage_config, list_not_in_db)
    _run(args)


class _Args:
    def __init__(self, db, list_untrusted, min_funcs, test_db, stage_config, list_not_in_db):
        self.db = db
        self.list_untrusted = list_untrusted
        self.min_funcs = min_funcs
        self.test_db = test_db
        self.stage_config = stage_config
        self.list_not_in_db = list_not_in_db


def _run(args: _Args) -> int:
    db = TouchDB.open(args.db)
    known = db.known_tests()
    stages = db.known_by_stage()
    footprint = db.per_test_footprint()
    python_hit_tests = {t for t, n in footprint.items() if n > 0}

    print(f"=== CBTS coverage DB audit: {args.db} ===\n")

    # -- Format --
    print("## Format")
    if stages:
        print(f"  test field: stage-prefixed  ({len(stages)} instrumented stage(s) derivable)")
    elif known:
        print(
            "  test field: BARE nodeid  !! WARNING: no stage prefix -> per-stage narrowing impossible"
        )
    sv = db.schema_version()
    commit = db.collection_commit()
    print(f"  schema_version: {sv}")
    print(f"  collection commit: {commit or 'not stored (artifact metadata owns freshness)'}")

    # -- Scale --
    print("\n## Scale")
    native_files_meta = db.meta("native_files")
    native_suffix = f" native_files={native_files_meta}" if native_files_meta is not None else ""
    print(
        f"  known tests: {len(known)} ({len(python_hit_tests)} with Python hits)  |  "
        f"meta: tests={db.meta('tests')} files={db.meta('files')} "
        f"functions={db.meta('functions')}{native_suffix}"
    )
    fr, qr = db.meta("file_rate_pct"), db.meta("func_rate_pct")
    if fr or qr:
        print(f"  coverage rate: files {fr}%  functions {qr}%")

    # -- Per-stage --
    print("\n## Instrumented stages")
    for stage in sorted(stages):
        py_in_stage = sum(1 for nodeid in stages[stage] if f"{stage}/{nodeid}" in python_hit_tests)
        print(f"  {stage}: {len(stages[stage])} touched ({py_in_stage} with Python hits)")

    # -- Completeness --
    untrusted = db.untrusted_tests(
        _WORKER_SENTINEL,
        _LAUNCH_MARKERS,
        args.min_funcs,
        _UNTRUSTED_STAGE_MARKERS,
    )

    incomplete = db.incomplete_capture_tests()

    def reason(test: str) -> str:
        if test in incomplete:
            return "test_case_meta: not passed or a spawned process saved nothing"
        if any(m in split_stage(test)[0] for m in _UNTRUSTED_STAGE_MARKERS):
            return "untrusted stage (GPU worker uninstrumented)"
        if footprint[test] < args.min_funcs:
            return f"near-empty (<{args.min_funcs} Python funcs)"
        return "worker-lost (drove inference, no py_executor)"

    print("\n## Coverage completeness")
    if footprint:
        print(
            f"  per-test footprint (Python functions entered): min={min(footprint.values())} "
            f"max={max(footprint.values())}  (few funcs => likely lost subprocess capture)"
        )
    else:
        print("  per-test footprint: none (no test != '' rows — no usable per-test coverage)")
    trusted_fp = [footprint[t] for t in known if t not in untrusted]
    untrusted_fp = [footprint[t] for t in untrusted]
    if trusted_fp and untrusted_fp:
        print(
            f"  footprint gap: untrusted max={max(untrusted_fp)}  |  trusted min={min(trusted_fp)}"
        )
    print(
        f"  UNTRUSTED (incomplete capture): {len(untrusted)}/{len(known)} ({_fmt_pct(len(untrusted), len(known))})"
    )
    by_reason: dict[str, int] = {}
    by_stage: dict[str, int] = {}
    for t in untrusted:
        by_reason[reason(t)] = by_reason.get(reason(t), 0) + 1
        by_stage[split_stage(t)[0]] = by_stage.get(split_stage(t)[0], 0) + 1
    for r, n in sorted(by_reason.items(), key=lambda kv: -kv[1]):
        print(f"    - {r}: {n}")
    print(f"  by stage: {dict(sorted(by_stage.items()))}")
    print(
        f"\n  TRUSTED skippable universe: {len(known) - len(untrusted)}/{len(known)} "
        f"(only these may ever be skipped)"
    )

    if args.list_untrusted:
        print("\n## Untrusted tests")
        for t in sorted(untrusted):
            print(f"  [{footprint[t]:>5} Python funcs] {t}\n      -> {reason(t)}")

    # -- HEAD coverage gap: cases on an instrumented stage with no DB row --
    if args.test_db and Path(args.test_db).is_dir() and Path(args.stage_config).is_file():
        yaml_index = YAMLIndex.load(Path(args.test_db))
        all_stages = parse_stages(
            Path(args.stage_config),
            include_post_merge=True,
            split_counts=recorded_split_counts(Path(args.stage_config), stages),
        )
        bare_known = {split_stage(t)[1] for t in known}
        per_stage: dict[str, set[str]] = {}
        for name in sorted(set(all_stages) & set(stages)):
            stage = all_stages[name]
            missing = {
                entry
                for block in yaml_index.blocks
                if block.yaml_stem == stage.yaml_stem and block_matches_stage(block, stage)
                for entry in block.tests
                if (k := db_key(entry)) is not None and k not in bare_known
            }
            if missing:
                per_stage[name] = missing
        gap = sorted(set().union(*per_stage.values())) if per_stage else []
        print("\n## HEAD coverage gap on instrumented stages")
        print(
            f"  {len(gap)} unique case(s) render on an instrumented single-GPU stage but have "
            f"NO DB row -> always must-run (new/renamed or never captured)"
        )
        for name in sorted(per_stage, key=lambda n: -len(per_stage[n])):
            print(f"    {name}: {len(per_stage[name])} not-in-DB")
        preview = gap if args.list_not_in_db else gap[:15]
        if preview:
            print("  cases:")
        for t in preview:
            print(f"    - {t}")
        if not args.list_not_in_db and len(gap) > 15:
            print(f"    ... (+{len(gap) - 15}; use --list-not-in-db)")

    return 0


if __name__ == "__main__":
    main()
