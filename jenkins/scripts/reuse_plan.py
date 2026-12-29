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
"""Freeze test reuse before scheduling and apply the same exclusions on every shard."""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
# The CBTS package and the runner live in separate script trees. Do not change
# how other tests in the same pytest session resolve their imports.
sys.path[:0] = [str(_SCRIPTS / "cbts"), str(_SCRIPTS)]
try:
    from cbts import blocks
    from ci_test_runner.durations import (
        SHARED_DURATIONS_FILE,
        STAGE_DURATIONS_FILE,
        normalize_test_spec,
        stage_family,
    )
    from open_search_db import TEST_PROJECT_NAME, OpenSearchDB
finally:
    del sys.path[:2]

_FETCH_ABSENT = 2
_SM = {
    "A10": 86,
    "A100X": 80,
    "DGX_A100": 80,
    "L40S": 89,
    "DGX_H100": 90,
    "DGX_H200": 90,
    "GH200": 90,
    "DGX_B200": 100,
    "GB200": 100,
    "DGX_B300": 103,
    "GB300": 103,
    "GR100": 107,
    "VR200": 107,
    "RTXPro6000D": 120,
    "RTX5080": 120,
    "RTX5090": 120,
    "GB10": 121,
}


def _waives(text: str) -> dict[str, set[str]]:
    result = defaultdict(set)
    for line in text.splitlines():
        match = re.fullmatch(
            r"(?:full:([^/\s]+)/)?(.+?) SKIP(?:\s+.*)?", line.partition("#")[0].strip()
        )
        if match and not match[2].startswith("full:"):
            result[match[1] or ""].add(normalize_test_spec(match[2]))
    return result


def _waived(waives: dict[str, set[str]], family: str) -> set[str]:
    gpu = family.partition("-")[0]
    scopes = ["", gpu]
    if gpu in _SM:
        scopes.append(f"sm{_SM[gpu]}")
    return set().union(*(waives.get(scope, set()) for scope in scopes))


def _unwaived(entries: set[str], removed: set[str]) -> set[str]:
    """Restore outer entries that can run a previously waived unittest."""
    affected = entries & removed
    inner = {test for test in removed if test.startswith("unittest/")}
    if inner:
        for entry in entries:
            # A wrapper can select a directory, a file with options, or several node IDs.
            if entry.startswith("unittest/") and any(
                blocks._entry_matches_filter(target, test)
                for target in entry.split()
                if target.startswith("unittest/")
                for test in inner
            ):
                affected.add(entry)
    return affected


def _read_waives(build: tuple[str, str]) -> str | None:
    job, number = build
    path = f"llm-artifacts/{job}/{number}/waive_list/waives.txt"
    with tempfile.TemporaryDirectory() as directory:
        dest = Path(directory) / "waives.txt"
        status = subprocess.run(
            ["bash", str(_SCRIPTS / "fetch_build_artifact.sh"), path, str(dest)], check=False
        ).returncode
        if status == _FETCH_ABSENT:
            return None
        if status:
            raise RuntimeError(f"Cannot read {path} (exit {status})")
        return dest.read_text()


def _query(filters: list[dict], **options: object) -> dict:
    query = {
        "filter": filters,
        "must_not": [
            {"term": {"s_test_name": "Stage Failed"}},
            {"term": {"s_turtle_name": "Stage Failed"}},
        ],
    }
    response = OpenSearchDB.queryFromOpenSearchDB(
        {"size": 0, "query": {"bool": query}, **options}, TEST_PROJECT_NAME
    )
    if response is None:
        raise RuntimeError("OpenSearch test history unavailable")
    data = response.json()
    if data.get("timed_out") or data["_shards"]["failed"]:
        raise RuntimeError("Incomplete OpenSearch test history")
    return data


def _history(
    filters: list[dict], names: list[str]
) -> tuple[dict[str, set[str]], set[tuple[str, str]]]:
    filters = [
        *filters,
        {"terms": {"s_turtle_name": names}},
        {"terms": {"s_status": ["PASSED", "SKIPPED"]}},
    ]
    composite = {
        "size": 5000,
        "sources": [
            {"stage": {"terms": {"field": "s_stage_name"}}},
            {"test": {"terms": {"field": "s_turtle_name"}}},
        ],
    }
    # Read job/build pairs once per batch, not once for each test bucket.
    aggs = {
        "tests": {"composite": composite},
        "jobs": {
            "terms": {"field": "s_job_name", "size": 100},
            "aggs": {"builds": {"terms": {"field": "s_build_id", "size": 100}}},
        },
    }
    done = defaultdict(set)
    builds = set()
    while True:
        page = _query(filters, aggs=aggs)["aggregations"]
        if "jobs" in aggs:
            jobs = page["jobs"]
            if jobs["sum_other_doc_count"] or any(
                job["builds"]["sum_other_doc_count"] for job in jobs["buckets"]
            ):
                raise RuntimeError("Incomplete build list for historical waives")
            for job in jobs["buckets"]:
                builds.update((job["key"], b["key"]) for b in job["builds"]["buckets"])
            del aggs["jobs"]
        tests = page["tests"]
        for bucket in tests["buckets"]:
            key = bucket["key"]
            done[stage_family(key["stage"])].add(key["test"])
        cursor = tests.get("after_key")
        if not cursor or not tests["buckets"]:
            return done, builds
        if "after" in composite and (cursor["stage"], cursor["test"]) <= (
            composite["after"]["stage"],
            composite["after"]["test"],
        ):
            raise RuntimeError("OpenSearch pagination did not advance")
        composite["after"] = cursor


def _families(root: Path, config: dict) -> dict[str, tuple[list[str], int]]:
    stages = blocks.parse_stages(
        root / "jenkins/scripts/test_stage_configs.json",
        include_post_merge=True,
        split_counts=config["dynamic_split_counts"],
    )
    source = blocks.YAMLIndex.load(root / "tests/integration/test_lists/test-db")
    cbts = config.get("cbts_result") or {}
    narrowed = {}
    overrides = {}
    if cbts.get("cbts_test_db_artifact_path"):
        overrides = cbts["affected_stage_split_counts"]
        directory = root / cbts["test_db_dir_override"]
        if not directory.is_dir():
            raise ValueError("Missing CBTS test database")
        for block in blocks.YAMLIndex.load(directory).blocks:
            narrowed.setdefault(block.yaml_stem, []).append(block)

    families = {}
    for name, stage in stages.items():
        if stage.split_id != 1 or "_of_" in name:
            continue
        # A context can serve multiple families. Match each family's own mako.
        entries = [
            normalize_test_spec(entry)
            for block in narrowed.get(stage.yaml_stem, source.blocks)
            if block.yaml_stem == stage.yaml_stem and blocks.block_matches_stage(block, stage)
            for entry in block.tests
        ]
        if entries:
            k = min(stage.total_splits, max(1, overrides.get(name, stage.total_splits)))
            families[stage_family(name)] = (entries, k)
    return families


def compute_plan(root: Path, config: dict, waives: Path) -> dict:
    """Compute one build's plan. Do not load YAML or durations for a first run."""
    commit = config["commit"]
    if not commit:
        raise ValueError("Missing commit")
    filters = [
        {"term": {"s_trigger_mr_commit": commit}},
        {"range": {"ts_created": {"gte": 0, "lte": int(time.time() * 1000)}}},
    ]
    if not _query(filters, track_total_hits=1)["hits"]["total"]["value"]:
        return {}

    families = _families(root, config)
    names = sorted(set().union(*(entries for entries, _ in families.values())))
    done = defaultdict(set)
    builds = set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = [names[i : i + 1000] for i in range(0, len(names), 1000)]
        for results, sources in pool.map(lambda batch: _history(filters, batch), batches):
            builds.update(sources)
            for family, tests in results.items():
                done[family].update(tests)
        previous = list(pool.map(_read_waives, sorted(builds)))

    old = _waives("\n".join(text for text in previous if text))
    current = _waives(waives.read_text())
    defs = root / "tests/integration/defs"
    shared = blocks.load_durations(defs / SHARED_DURATIONS_FILE)
    by_stage = blocks.load_stage_durations(defs / STAGE_DURATIONS_FILE)
    avg = sum(shared.values()) / len(shared) if shared else None
    plans = {}
    for family, (tests, k) in families.items():
        entries = set(tests)
        current_waives = _waived(current, family)
        waived = entries & current_waives
        unwaived = _unwaived(entries, _waived(old, family) - current_waives)
        completed = (entries & done[family]) - unwaived - waived
        remaining = entries - completed - waived
        durations = blocks.durations_for_family(shared, by_stage, family)
        seconds, _ = blocks.estimate_entries_duration(sorted(remaining), durations, avg)
        splits = max(1, math.ceil(seconds / blocks.TARGET_SHARD_SECONDS)) if shared else k
        plans[family] = {
            "tests": tests,
            "done": sorted(completed),
            "waived": sorted(waived),
            "unwaived": sorted(unwaived),
            "k": k,
            # split_by_model can separate tests of one model, but cannot split a single test.
            "splits": min(k, splits, len(remaining)),
        }
    return {
        "commit": commit,
        "builds": sorted(builds),
        "complete": None not in previous,
        "families": plans,
    }


def write_plan(plan: dict, output: Path) -> dict:
    """Keep large test lists in the build artifact, not in Jenkins parameters."""
    if not plan:
        return {}
    output.write_text(json.dumps(plan, separators=(",", ":")))
    families = plan["families"]
    return {
        "families": {name: item["splits"] for name, item in families.items()},
        "unwaived": [name for name, item in families.items() if item["unwaived"]],
        "counts": {
            name: [len(item[key]) for key in ("tests", "done", "waived")]
            for name, item in families.items()
            if item["splits"] < item["k"]
        },
    }


def filter_list(plan: Path, stage: str, path: Path, shadow: bool) -> None:
    """Check the same residual input in both modes. Only residual changes the list."""
    item = json.loads(plan.read_text())["families"][stage_family(stage)]
    excluded = set(item["done"]) | set(item["waived"])
    expected = [test for test in item["tests"] if test not in excluded]
    lines = path.read_text().splitlines()
    kept = [line for line in lines if line.strip() and normalize_test_spec(line) not in excluded]
    actual = [normalize_test_spec(line) for line in kept]
    # Model grouping depends on list order as well as membership.
    if actual != expected:
        extra = set(actual) - set(expected)
        missing = set(expected) - set(actual)
        print(
            f"[REUSE-PLAN-DRIFT] stage={stage} unexpected={len(extra)} missing={len(missing)} "
            f"order_or_count_changed={not extra and not missing} examples={sorted(extra | missing)[:3]}"
        )
        if not shadow and item["splits"] > 1:
            raise ValueError(f"Inconsistent residual shard input for {stage}")
    if shadow:
        return
    if len(kept) < item["splits"] or not kept:
        raise ValueError(f"Too few tests for the planned shards of {stage}")
    print(f"[REUSE-PLAN] stage={stage} remaining={len(kept)}/{len(lines)}")
    # Do not truncate the full list if a single-shard attempt has to fall back.
    temp = Path(f"{path}.tmp")
    temp.write_text("\n".join(kept))
    temp.replace(path)


def main() -> None:
    """Run in the preparation workspace or in a test stage after renderTestDB."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--input", type=Path, required=True)
    node = commands.add_parser("filter")
    node.add_argument("--plan", type=Path, required=True)
    node.add_argument("--stage", required=True)
    node.add_argument("--list", type=Path, required=True)
    node.add_argument("--shadow", action="store_true")
    args = parser.parse_args()
    if args.command == "filter":
        filter_list(args.plan, args.stage, args.list, args.shadow)
        return
    start = time.monotonic()
    result = compute_plan(
        _SCRIPTS.parents[1], json.loads(args.input.read_text()), Path("waives.txt")
    )
    summary = write_plan(result, Path("plan.json"))
    Path("reuse_summary.json").write_text(json.dumps(summary))
    print(
        f"[REUSE-PLAN] families={len(summary.get('families', {}))} "
        f"complete={result.get('complete', True)} elapsed={time.monotonic() - start:.2f}s"
    )


if __name__ == "__main__":
    main()
