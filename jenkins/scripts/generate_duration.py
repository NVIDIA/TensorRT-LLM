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
import time

OPENSEARCH_INDEX = "df-swdl-trtllm-infra-ci-prod-test_info-*"
STAGE_INFO_INDEX = "df-swdl-trtllm-infra-ci-prod-stage_info-*"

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

# Per-cluster duration files live at <TEST_DURATIONS_DIR>/.<clusterKey>, relative
# to the repo root. Keep in sync with TEST_DURATIONS_DIR in
# jenkins/UpdateTestDurations.groovy.
TEST_DURATIONS_DIR = "tests/integration/defs/test_durations"

# Each page is a composite aggregation over a multi-day window, which takes much
# longer to answer than the point lookups open_search_db.QUERY_TIMEOUT_SECONDS
# is sized for. Retries back off exponentially from RETRY_BACKOFF_SECONDS.
AGG_QUERY_TIMEOUT_SECONDS = 120
RETRY_BACKOFF_SECONDS = 5

# Builds whose stage runs one test_info query selects when a cluster's tests are joined
# to its stage runs; keeps the bool query well under OpenSearch's clause limit.
CLUSTER_JOIN_BUILDS_PER_QUERY = 100

# A per-cluster file with fewer tests than this (after filtering) gives sharding
# about as little timing data as no file at all, so it is not written.
MIN_CLUSTER_TESTS = 10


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


def _search(index, query, what):
    """POST one search to OpenSearch, retrying timeouts and non-2xx answers."""
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import requests
    from open_search_db import DEFAULT_RETRY_COUNT, OPEN_SEARCH_DB_BASE_URL

    search_url = f"{OPEN_SEARCH_DB_BASE_URL}/opensearch/{index}/_search"
    headers = {"Content-Type": "application/json", "Accept-Charset": "UTF-8"}
    query_str = json.dumps(query)
    res = None
    for attempt in range(DEFAULT_RETRY_COUNT):
        try:
            res = requests.get(
                search_url, data=query_str, headers=headers, timeout=AGG_QUERY_TIMEOUT_SECONDS
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if attempt + 1 == DEFAULT_RETRY_COUNT:
                raise
            delay = RETRY_BACKOFF_SECONDS * 2**attempt
            print(
                f"  Warning: {type(e).__name__} on {what}, "
                f"attempt {attempt + 1}/{DEFAULT_RETRY_COUNT}; retrying in {delay}s"
            )
            time.sleep(delay)
            continue
        if res.status_code in (200, 201, 202):
            return res.json()
        print(
            f"  Warning: OpenSearch returned {res.status_code} on {what}, "
            f"attempt {attempt + 1}/{DEFAULT_RETRY_COUNT}"
        )
    raise RuntimeError(
        f"OpenSearch query failed after {DEFAULT_RETRY_COUNT} attempts on {what}: "
        f"{res.status_code} {res.text[:200]}"
    )


def _composite_pages(index, query, agg_name, what):
    """Yield the buckets of a composite aggregation page by page."""
    composite = query["aggs"][agg_name]["composite"]
    page = 0
    while True:
        page += 1
        data = _search(index, query, f"{what} page {page}")
        agg = data["aggregations"][agg_name]
        buckets = agg["buckets"]
        print(f"  {what}: page {page}, {len(buckets)} buckets")
        yield from buckets
        after_key = agg.get("after_key")
        if not after_key or not buckets:
            return
        composite["after"] = after_key


def query_cluster_stage_runs(since_ms, cluster):
    """Return {(s_job_name, s_build_id): [s_stage_name, ...]} for stage runs on a cluster.

    The Slurm cluster is only recorded on the stage_info document of the stage
    (TopParallelBranch); test_info documents do not carry it. s_slurm_cluster holds
    the full node-group host (e.g. "oci-hsg-cs-001"), which always starts with the
    short SlurmConfig clusterName (e.g. "oci-hsg"), so a prefix match scopes the
    query to one cluster.
    """
    query = {
        "size": 0,
        "query": {
            "bool": {
                "filter": [
                    {"term": {"s_stage_type": "TopParallelBranch"}},
                    {"range": {"ts_created": {"gte": since_ms}}},
                    {"prefix": {"s_slurm_cluster": cluster}},
                ]
            }
        },
        "aggs": {
            "runs": {
                "composite": {
                    "size": 1000,
                    "sources": [
                        {"job": {"terms": {"field": "s_job_name"}}},
                        {"build": {"terms": {"field": "s_build_id"}}},
                        {"stage": {"terms": {"field": "s_stage_name"}}},
                    ],
                }
            }
        },
    }
    runs = {}
    for bucket in _composite_pages(STAGE_INFO_INDEX, query, "runs", f"stage runs on {cluster}"):
        key = bucket["key"]
        runs.setdefault((key["job"], key["build"]), []).append(key["stage"])
    return runs


def _query_test_durations(filters, what, totals, test_names=None):
    """Add per-test [sum_ms, count] of PASSED tests matching `filters` into `totals`.

    `test_names`, when given, restricts the aggregation to those exact s_turtle_name
    values. Almost all names in the index are not in the test-db lists, so filtering
    here keeps the result to a few pages instead of tens of thousands of buckets.
    """
    if test_names:
        filters = filters + [{"terms": {"s_turtle_name": sorted(test_names)}}]
    query = {
        "size": 0,
        "query": {
            "bool": {
                "filter": [{"term": {"s_status": "PASSED"}}] + filters,
                "must_not": [{"term": {"s_turtle_name": "Stage Failed"}}],
            }
        },
        "aggs": {
            "by_test": {
                "composite": {
                    "size": 1000,
                    "sources": [{"test_name": {"terms": {"field": "s_turtle_name"}}}],
                },
                "aggs": {
                    "sum_ms": {"sum": {"field": "l_e2e_time_ms"}},
                    "n": {"value_count": {"field": "l_e2e_time_ms"}},
                },
            }
        },
    }
    for bucket in _composite_pages(OPENSEARCH_INDEX, query, "by_test", what):
        entry = totals.setdefault(bucket["key"]["test_name"], [0.0, 0])
        entry[0] += bucket["sum_ms"]["value"] or 0.0
        entry[1] += bucket["n"]["value"] or 0


def query_opensearch_durations(days, cluster=None, test_names=None):
    """Return {s_turtle_name: average seconds} of PASSED tests from the last `days` days.

    With `cluster`, only tests of stage runs that ran on that Slurm cluster count.
    With `test_names`, only tests with exactly those names are returned.
    """
    since_ms = int((time.time() - days * 86400) * 1000)
    totals = {}

    if cluster:
        runs = query_cluster_stage_runs(since_ms, cluster)
        print(f"  {sum(map(len, runs.values()))} stage runs in {len(runs)} builds on {cluster}")
        builds = list(runs.items())
        for i in range(0, len(builds), CLUSTER_JOIN_BUILDS_PER_QUERY):
            chunk = builds[i : i + CLUSTER_JOIN_BUILDS_PER_QUERY]
            one_run = [
                {
                    "bool": {
                        "filter": [
                            {"term": {"s_job_name": job}},
                            {"term": {"s_build_id": build}},
                            {"terms": {"s_stage_name": stages}},
                        ]
                    }
                }
                for (job, build), stages in chunk
            ]
            _query_test_durations(
                [{"bool": {"should": one_run, "minimum_should_match": 1}}],
                f"tests of builds {i + 1}-{i + len(chunk)} of {len(builds)}",
                totals,
                test_names,
            )
    else:
        _query_test_durations(
            [{"range": {"ts_created": {"gte": since_ms}}}], "tests", totals, test_names
        )

    return {name: total / count / 1000.0 for name, (total, count) in totals.items() if count}


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Generate test duration file.")
    parser.add_argument(
        "--duration-file",
        type=str,
        default=None,
        help="Path to the output duration file. Defaults to "
        f"{TEST_DURATIONS_DIR}/.<cluster> (relative to the "
        "repo root) when --cluster is set, otherwise new_test_duration.json.",
    )
    parser.add_argument(
        "--cluster",
        type=str,
        default=None,
        help="SlurmConfig clusterName (e.g. 'oci-hsg') to scope the OpenSearch "
        "query to, via a prefix match on s_cluster.",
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
    args = parser.parse_args()

    # TODO: The run without --cluster writes the legacy shared duration file. File a
    # follow-up PR to stop generating it once the per-cluster files are in use and
    # verified stable.
    # Resolve output path. clusterKey mirrors the sanitization L0_Test.groovy
    # applies to SlurmPartition.clusterName when it names the per-cluster file
    # (non-alphanumeric chars -> "_").
    if args.duration_file:
        NEW_TEST_DURATION = args.duration_file
    elif args.cluster:
        cluster_key = re.sub(r"[^a-zA-Z0-9]", "_", args.cluster)
        NEW_TEST_DURATION = os.path.join(_REPO_ROOT, TEST_DURATIONS_DIR, f".{cluster_key}")
    else:
        NEW_TEST_DURATION = "new_test_duration.json"

    # Only turtle names that appear in the checked-in test-db lists are kept: an
    # aggregated name may be a stale entry or a subtest that is no longer scheduled.
    # The lists go into the query itself, so OpenSearch returns just those names.
    specs = None
    if args.no_filter:
        print("Filtering disabled (--no-filter); writing all turtle names.")
    else:
        specs, yml_files = load_test_list_specs(args.test_list_dir)
        print(
            f"Loaded {len(specs)} test specs from {len(yml_files)} list(s) in {args.test_list_dir}"
        )
        if not specs:
            print("  Warning: no test specs loaded; writing all turtle names unfiltered.")
            specs = None

    print(
        f"Querying OpenSearch for last {args.days} day(s)..."
        + (f" (cluster: {args.cluster})" if args.cluster else "")
    )
    test_durations = query_opensearch_durations(args.days, cluster=args.cluster, test_names=specs)

    # Callers treat an existing file as a live cluster, so a cluster with (almost)
    # nothing to schedule from gets no file instead of a near-empty one.
    if args.cluster and len(test_durations) < MIN_CLUSTER_TESTS:
        print(
            f"Only {len(test_durations)} listed test(s) ran on cluster '{args.cluster}' "
            f"in the last {args.days} day(s); need at least {MIN_CLUSTER_TESTS}. "
            f"Skipping file generation."
        )
        return

    test_durations = with_pytest_split_keys(test_durations)

    with open(NEW_TEST_DURATION, "w") as file:
        json.dump(test_durations, file, indent=3)
        file.write("\n")

    print("\nSummary:")
    print(f"  OpenSearch index       : {OPENSEARCH_INDEX}")
    print(f"  Days looked back       : {args.days}")
    print(f"  Unique tests in output : {len(test_durations)}")
    print(f"  Output written to      : {NEW_TEST_DURATION}")


if __name__ == "__main__":
    main()
