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


def query_opensearch_durations(days, cluster=None):
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import requests
    from open_search_db import DEFAULT_RETRY_COUNT, OPEN_SEARCH_DB_BASE_URL

    since_ms = int((time.time() - days * 86400) * 1000)
    search_url = f"{OPEN_SEARCH_DB_BASE_URL}/opensearch/{OPENSEARCH_INDEX}/_search"
    headers = {"Content-Type": "application/json", "Accept-Charset": "UTF-8"}

    test_durations = {}
    after_key = None
    page = 0

    # s_cluster records the full node-group host (e.g. "oci-hsg-cs-001"), which
    # always starts with the short SlurmConfig clusterName (e.g. "oci-hsg").
    # A prefix match on that clusterName scopes the query to a single cluster.
    must_clauses = [
        {"term": {"s_status": "PASSED"}},
        {"range": {"ts_created": {"gte": since_ms}}},
    ]
    if cluster:
        must_clauses.append({"prefix": {"s_cluster": cluster}})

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
                    "must": must_clauses,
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
                    f"  Warning: {type(e).__name__} on page {page + 1}, "
                    f"attempt {attempt + 1}/{DEFAULT_RETRY_COUNT}; retrying in {delay}s"
                )
                time.sleep(delay)
                continue
            if res.status_code in (200, 201, 202):
                break
            print(
                f"  Warning: OpenSearch returned {res.status_code}, attempt {attempt + 1}/{DEFAULT_RETRY_COUNT}"
            )
        else:
            raise RuntimeError(
                f"OpenSearch query failed after {DEFAULT_RETRY_COUNT} attempts: "
                f"{res.status_code} {res.text[:200]}"
            )

        data = res.json()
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

    print(
        f"Querying OpenSearch for last {args.days} day(s)..."
        + (f" (cluster: {args.cluster})" if args.cluster else "")
    )
    test_durations = query_opensearch_durations(args.days, cluster=args.cluster)
    raw_count = len(test_durations)

    if args.cluster and raw_count == 0:
        print(
            f"No OpenSearch records for cluster '{args.cluster}'; "
            f"cluster is not in use, skipping file generation."
        )
        return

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

    # Check what will actually reach disk: the filter above can empty (or nearly
    # empty) a cluster whose raw OpenSearch records are all stale or unscheduled.
    # Callers treat an existing file as a live cluster, so skip writing instead.
    if args.cluster and len(test_durations) < MIN_CLUSTER_TESTS:
        print(
            f"Only {len(test_durations)} test(s) remain for cluster '{args.cluster}' "
            f"after filtering ({raw_count} from query, {dropped} dropped); "
            f"need at least {MIN_CLUSTER_TESTS}. Skipping file generation."
        )
        return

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


if __name__ == "__main__":
    main()
