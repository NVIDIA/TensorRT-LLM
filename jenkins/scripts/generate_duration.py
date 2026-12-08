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

import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ci_test_runner.durations import stage_family  # noqa: E402

OPENSEARCH_INDEX = "df-swdl-trtllm-infra-ci-prod-test_info-*"
# Test specs per query of the per-stage-family durations; each query pages through its
# (stage, test) buckets.
_SPECS_PER_QUERY = 1000

# Test-list YAML entries may carry trailing turtle directives that are NOT part
# of the test identity and never appear in an OpenSearch s_turtle_name:
#   - "TIMEOUT (90)"  (also the rare no-space form "TIMEOUT(60)")
#   - "ISOLATION"
# They can be chained, e.g. "... TIMEOUT (90) ISOLATION".  pytest-native flags
# such as -k / -m DO change what runs and MUST be preserved.  No node-id
# parameter list contains a space, so anchoring to the end is safe.
_TURTLE_DIRECTIVE_RE = re.compile(r"(?:\s+(?:TIMEOUT\s*\(\d+\)|ISOLATION))+\s*$")

# Default location of the turtle test-db lists, relative to the repo root.
# This file lives at <repo>/jenkins/scripts/, so go up three levels.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_TEST_LIST_DIR = os.path.join(_REPO_ROOT, "tests", "integration", "test_lists", "test-db")


def normalize_test_spec(name):
    """Strip trailing turtle directives (TIMEOUT/ISOLATION), keep -k/-m flags."""
    if not name:
        return name
    return _TURTLE_DIRECTIVE_RE.sub("", name).strip()


def to_pytest_split_key(name):
    """Return the pytest node id that pytest-split looks durations up by.

    Bare `unittest/...` specs are run through `test_unittests.py::test_unittests_v2[...]`,
    so that is the node id the collected item carries. Other names already are node ids.
    """
    if name.startswith("unittest/"):
        return f"test_unittests.py::test_unittests_v2[{name}]"
    return name


def with_pytest_split_keys(durations):
    """Add the pytest node id next to every bare spec, keeping the spec itself.

    pytest-split matches node ids, while test-list consumers (CBTS, the CI budget
    estimator) match the specs as written in the test lists, so both forms are listed.
    """
    expanded = {}
    for name, duration in durations.items():
        expanded[name] = duration
        expanded[to_pytest_split_key(name)] = duration
    return expanded


def load_test_list_specs(test_list_dir):
    """Collect the set of normalized test specs declared in the test-db YAMLs."""
    import yaml

    specs = set()
    yml_files = sorted(glob.glob(os.path.join(test_list_dir, "*.yml")))
    for path in yml_files:
        with open(path) as f:
            try:
                data = yaml.safe_load(f) or {}
            except yaml.YAMLError as e:
                print(f"  Warning: failed to parse {path}: {e}")
                continue
        for value in data.values():
            if not isinstance(value, list):
                continue
            for block in value:
                if not isinstance(block, dict):
                    continue
                for test in block.get("tests", []) or []:
                    if isinstance(test, str):
                        specs.add(normalize_test_spec(test))
    return specs, yml_files


def _search(query):
    """Run one OpenSearch query on the test-record index, retrying transient failures."""
    import requests
    from open_search_db import DEFAULT_RETRY_COUNT, OPEN_SEARCH_DB_BASE_URL, QUERY_TIMEOUT_SECONDS

    search_url = f"{OPEN_SEARCH_DB_BASE_URL}/opensearch/{OPENSEARCH_INDEX}/_search"
    headers = {"Content-Type": "application/json", "Accept-Charset": "UTF-8"}
    query_str = json.dumps(query)
    res = None
    for attempt in range(DEFAULT_RETRY_COUNT):
        try:
            res = requests.get(
                search_url, data=query_str, headers=headers, timeout=QUERY_TIMEOUT_SECONDS
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if attempt + 1 == DEFAULT_RETRY_COUNT:
                raise
            continue
        if res.status_code in (200, 201, 202):
            return res.json()
        print(
            f"  Warning: OpenSearch returned {res.status_code}, attempt {attempt + 1}/{DEFAULT_RETRY_COUNT}"
        )
    raise RuntimeError(
        f"OpenSearch query failed after {DEFAULT_RETRY_COUNT} attempts: "
        f"{res.status_code} {res.text[:200]}"
    )


def query_opensearch_durations(days):
    since_ms = int((time.time() - days * 86400) * 1000)
    test_durations = {}
    after_key = None
    page = 0

    while True:
        composite_agg = {
            "size": 1000,
            "sources": [{"test_name": {"terms": {"field": "s_turtle_name"}}}],
        }
        if after_key is not None:
            composite_agg["after"] = after_key

        query = {
            "size": 0,
            "query": {
                "bool": {
                    "must": [
                        {"term": {"s_status": "PASSED"}},
                        {"range": {"ts_created": {"gte": since_ms}}},
                    ],
                    "must_not": [{"term": {"s_turtle_name": "Stage Failed"}}],
                }
            },
            "aggs": {
                "by_test": {
                    "composite": composite_agg,
                    "aggs": {"avg_duration_ms": {"avg": {"field": "l_e2e_time_ms"}}},
                }
            },
        }

        data = _search(query)
        buckets = data["aggregations"]["by_test"]["buckets"]
        page += 1
        print(f"  Page {page}: got {len(buckets)} buckets")

        for bucket in buckets:
            test_name = bucket["key"]["test_name"]
            avg_ms = bucket["avg_duration_ms"]["value"]
            if avg_ms is not None:
                test_durations[test_name] = avg_ms / 1000.0

        after_key = data["aggregations"]["by_test"].get("after_key")
        if not after_key or len(buckets) == 0:
            break

    return test_durations


def recent_means(records, recent_runs):
    """Per stage family, each test's mean duration over its latest ``recent_runs`` runs.

    Args:
        records: ``(family, spec) -> [(ts_created_ms, seconds), ...]`` in any order.
        recent_runs: How many of a test's newest runs in its family the mean covers.

    Returns:
        ``{family: {spec: seconds}}``, sorted by family and spec.
    """
    families = defaultdict(dict)
    for (family, spec), runs in records.items():
        latest = sorted(runs, reverse=True)[:recent_runs]
        families[family][spec] = round(sum(seconds for _, seconds in latest) / len(latest), 3)
    return {family: dict(sorted(tests.items())) for family, tests in sorted(families.items())}


def query_opensearch_stage_durations(days, specs, recent_runs):
    """Per stage family, the mean of each test's latest passing runs in the last ``days``.

    A stage family is a stage name without its shard number (``stage_family``), so the shards of
    a stage, which can run a test in any of them, share one record. A test's runs in its family
    measure it on that family's GPUs and after the tests its shards ran before it, which the
    average over all stages in ``.test_durations`` does not; the latest ``recent_runs`` follow a
    change in a test's duration within a few runs.
    """
    since_ms = int((time.time() - days * 86400) * 1000)
    records = defaultdict(list)
    spec_list = sorted(specs)
    for start in range(0, len(spec_list), _SPECS_PER_QUERY):
        chunk = spec_list[start : start + _SPECS_PER_QUERY]
        after_key = None
        while True:
            composite_agg = {
                "size": 500,
                "sources": [
                    {"stage": {"terms": {"field": "s_stage_name"}}},
                    {"test": {"terms": {"field": "s_turtle_name"}}},
                ],
            }
            if after_key is not None:
                composite_agg["after"] = after_key
            query = {
                "size": 0,
                "query": {
                    "bool": {
                        "must": [
                            {"term": {"s_status": "PASSED"}},
                            {"range": {"ts_created": {"gte": since_ms}}},
                            {"terms": {"s_turtle_name": chunk}},
                        ]
                    }
                },
                "aggs": {
                    "by_stage_test": {
                        "composite": composite_agg,
                        "aggs": {
                            "recent": {
                                "top_hits": {
                                    "size": recent_runs,
                                    "sort": [{"ts_created": {"order": "desc"}}],
                                    "_source": ["ts_created", "l_e2e_time_ms"],
                                }
                            }
                        },
                    }
                },
            }
            agg = _search(query)["aggregations"]["by_stage_test"]
            for bucket in agg["buckets"]:
                key = (stage_family(bucket["key"]["stage"]), bucket["key"]["test"])
                for hit in bucket["recent"]["hits"]["hits"]:
                    source = hit["_source"]
                    if source.get("l_e2e_time_ms") is not None:
                        records[key].append(
                            (source["ts_created"], source["l_e2e_time_ms"] / 1000.0)
                        )
            after_key = agg.get("after_key")
            if not after_key or not agg["buckets"]:
                break
        print(
            f"  Stage durations: specs {start + len(chunk)}/{len(spec_list)}, records {len(records)}"
        )
    return recent_means(records, recent_runs)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Generate test duration file.")
    parser.add_argument(
        "--duration-file",
        type=str,
        default="new_test_duration.json",
        help="Path to the output duration file (default: new_test_duration.json)",
    )
    parser.add_argument(
        "--cluster",
        type=str,
        default=None,
        help="Cluster name (e.g. 'aws_dfw').  When set, writes "
        "tests/integration/defs/.test_durations_<cluster> relative to the "
        "repo root instead of --duration-file.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of days to look back in OpenSearch (default: 7).",
    )
    parser.add_argument(
        "--test-list-dir",
        type=str,
        default=DEFAULT_TEST_LIST_DIR,
        help="Directory of turtle test-db YAML lists used to filter OpenSearch "
        "results. Only turtle names present in these lists are written "
        f"(default: {DEFAULT_TEST_LIST_DIR}).",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        default=False,
        help="Skip filtering OpenSearch results against the test-db lists.",
    )
    parser.add_argument(
        "--stage-durations-file",
        type=str,
        default=None,
        help="Also write tests/integration/defs/.test_durations_by_stage content to this path: "
        "per stage family (the stage name without its shard number), the mean duration of each "
        "test-list spec over its latest --recent-runs passing runs in that family.",
    )
    parser.add_argument(
        "--recent-runs",
        type=int,
        default=10,
        help="Runs per test and stage family that --stage-durations-file averages (default: 10).",
    )
    args = parser.parse_args()
    if args.stage_durations_file and args.no_filter:
        parser.error("--stage-durations-file queries the test-db specs, so it needs the filter")

    # Resolve output path
    if args.cluster:
        NEW_TEST_DURATION = os.path.join(
            _REPO_ROOT, "tests", "integration", "defs", f".test_durations_{args.cluster}"
        )
    else:
        NEW_TEST_DURATION = args.duration_file

    print(f"Querying OpenSearch for last {args.days} day(s)...")
    test_durations = query_opensearch_durations(args.days)
    raw_count = len(test_durations)

    # Filter against the turtle test-db lists: an aggregated turtle name may be
    # a stale entry or a subtest that is no longer scheduled.  Keep only names
    # that still appear in the checked-in lists.
    dropped = 0
    if args.no_filter:
        print("Filtering disabled (--no-filter); writing all turtle names.")
        specs = None
    else:
        specs, yml_files = load_test_list_specs(args.test_list_dir)
        print(
            f"Loaded {len(specs)} test specs from {len(yml_files)} list(s) in {args.test_list_dir}"
        )
        if not specs:
            print("  Warning: no test specs loaded; writing all turtle names unfiltered.")
        else:
            filtered = {
                name: dur
                for name, dur in test_durations.items()
                if normalize_test_spec(name) in specs
            }
            dropped = raw_count - len(filtered)
            test_durations = filtered

    test_durations = with_pytest_split_keys(test_durations)

    with open(NEW_TEST_DURATION, "w") as file:
        json.dump(test_durations, file, indent=3)
        file.write("\n")

    print("\nSummary:")
    print(f"  OpenSearch index       : {OPENSEARCH_INDEX}")
    print(f"  Days looked back       : {args.days}")
    print(f"  Turtle names from query: {raw_count}")
    print(f"  Dropped (not in lists) : {dropped}")
    print(f"  Unique tests in output : {len(test_durations)}")
    print(f"  Output written to      : {NEW_TEST_DURATION}")

    if args.stage_durations_file:
        if not specs:
            raise SystemExit("No test-db specs loaded; cannot query per-stage-family durations.")
        print(f"\nQuerying per-stage-family durations (latest {args.recent_runs} runs)...")
        stage_durations = query_opensearch_stage_durations(args.days, specs, args.recent_runs)
        with open(args.stage_durations_file, "w") as file:
            json.dump(stage_durations, file, indent=1)
            file.write("\n")
        entries = sum(len(tests) for tests in stage_durations.values())
        print(f"  Stage families         : {len(stage_durations)}")
        print(f"  Family test entries    : {entries}")
        print(f"  Output written to      : {args.stage_durations_file}")


if __name__ == "__main__":
    main()
