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
import math
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ci_test_runner.durations import normalize_test_spec, stage_family  # noqa: E402

OPENSEARCH_INDEX = "df-swdl-trtllm-infra-ci-prod-test_info-*"
STAGE_INFO_INDEX = "df-swdl-trtllm-infra-ci-prod-stage_info-*"

# Default location of the turtle test-db lists, relative to the repo root.
# This file lives at <repo>/jenkins/scripts/, so go up three levels.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_TEST_LIST_DIR = os.path.join(_REPO_ROOT, "tests", "integration", "test_lists", "test-db")

# Per-cluster duration files live at <TEST_DURATIONS_DIR>/.<clusterKey>, relative
# to the repo root. Keep in sync with TEST_DURATIONS_DIR in
# jenkins/UpdateTestDurations.groovy.
TEST_DURATIONS_DIR = "tests/integration/defs/test_durations"

CLUSTER_QUERY_PREFIXES = {
    "computelabSC01": "computelab-sc-01",
    "oci-ord": "cs-oci-ord",
}

# Each page is a composite aggregation over a multi-day window, which takes much
# longer to answer than the point lookups open_search_db.QUERY_TIMEOUT_SECONDS
# is sized for. Retries back off exponentially from RETRY_BACKOFF_SECONDS.
AGG_QUERY_TIMEOUT_SECONDS = 120
RETRY_BACKOFF_SECONDS = 5

# Builds whose stage runs one test_info query selects when a cluster's tests are joined
# to its stage runs; keeps the bool query well under OpenSearch's clause limit.
CLUSTER_JOIN_BUILDS_PER_QUERY = 100
# Padding below the cluster-mode test_info time bound, in milliseconds (one day).
CLUSTER_TS_PADDING_MS = 86_400_000

# A per-cluster file with fewer tests than this (after filtering) gives sharding
# about as little timing data as no file at all, so it is not written.
MIN_CLUSTER_TESTS = 10

# Test specs per query of the per-stage-family durations; each query pages through its
# (stage, test) buckets.
_SPECS_PER_QUERY = 1000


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
    """Collect normalized specs from test-db YAMLs and QA text or YAML lists."""
    import yaml

    specs = set()
    yml_files = sorted(glob.glob(os.path.join(test_list_dir, "*.yml")))
    yml_files += sorted(glob.glob(os.path.join(test_list_dir, "*.txt")))
    for path in yml_files:
        with open(path) as f:
            if path.endswith(".txt"):
                for line in f:
                    spec = normalize_test_spec(line.split("#", 1)[0].strip())
                    if spec:
                        specs.add(spec)
                continue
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
                if isinstance(block.get("case"), str):
                    specs.add(normalize_test_spec(block["case"]))
                for test in block.get("tests", []) or []:
                    if isinstance(test, str):
                        specs.add(normalize_test_spec(test))
    return specs, yml_files


def load_registered_durations(test_lists_dir, registered_specs):
    """Load listed test durations, preferring general records over legacy records."""
    if not registered_specs:
        return {}
    defs_dir = os.path.join(test_lists_dir, "..", "defs")
    previous = {}
    for path in (
        os.path.join(defs_dir, ".test_durations"),
        os.path.join(defs_dir, "test_durations", ".general"),
    ):
        try:
            with open(path) as file:
                data = json.load(file)
        except FileNotFoundError:
            continue
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read existing duration data: {path}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Expected a duration mapping: {path}")
        for name, duration in data.items():
            if name not in registered_specs:
                continue
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError(f"Invalid duration for {name!r} in {path}")
            previous[name] = duration
    return previous


def validate_duration_count(fresh_durations, test_lists_dir):
    """Check measured entry counts against the generation checkout's existing shared file."""
    defs_dir = os.path.join(test_lists_dir, "..", "defs")
    for path in (
        os.path.join(defs_dir, ".test_durations"),
        os.path.join(defs_dir, "test_durations", ".general"),
    ):
        try:
            with open(path) as file:
                previous = json.load(file)
        except FileNotFoundError:
            continue
        if not isinstance(previous, dict) or not previous:
            raise ValueError(f"Missing or empty duration mapping: {path}")
        old_count = len(previous)
        new_count = len(with_pytest_split_keys(fresh_durations))
        difference = abs(new_count - old_count) * 100.0 / old_count
        print(
            f"Measured duration counts: old={old_count}, new={new_count}, difference={difference:.2f}%"
        )
        if difference >= 50.0:
            raise RuntimeError(
                "Measured duration count changed by at least 50%; output was not updated"
            )
        return
    print("No existing shared duration file; skipping measured-count comparison.")


def _partial_result_reason(data, agg_name=None):
    """Why a 200 answer is unusable (malformed, timed out, failed shards), else None."""
    if not isinstance(data, dict):
        return "body is not a JSON object"
    reasons = []
    if agg_name and agg_name not in (data.get("aggregations") or {}):
        reasons.append(f"no '{agg_name}' aggregation")
    if data.get("timed_out"):
        reasons.append("timed_out")
    shards = data.get("_shards") or {}
    if shards.get("failed"):
        reasons.append(f"{shards['failed']}/{shards.get('total', '?')} shards failed")
    return ", ".join(reasons) or None


def _search(index, query, what, agg_name=None):
    """POST one search to OpenSearch and return only a complete answer.

    Timeouts, connection errors, non-2xx answers, and 200 answers that report
    `timed_out` or failed shards (partial buckets), unparsable bodies, and bodies
    missing the expected `agg_name` aggregation are retried with backoff.
    """
    import requests
    from open_search_db import DEFAULT_RETRY_COUNT, OPEN_SEARCH_DB_BASE_URL

    search_url = f"{OPEN_SEARCH_DB_BASE_URL}/opensearch/{index}/_search"
    headers = {"Content-Type": "application/json", "Accept-Charset": "UTF-8"}
    query_str = json.dumps(query)
    failure = None
    for attempt in range(DEFAULT_RETRY_COUNT):
        try:
            res = requests.get(
                search_url, data=query_str, headers=headers, timeout=AGG_QUERY_TIMEOUT_SECONDS
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            failure = type(e).__name__
        else:
            if res.status_code in (200, 201, 202):
                try:
                    data = res.json()
                except ValueError:
                    failure = f"invalid JSON body ({res.text[:200]!r})"
                else:
                    unusable = _partial_result_reason(data, agg_name)
                    if unusable is None:
                        return data
                    failure = f"unusable result ({unusable})"
            else:
                failure = f"HTTP {res.status_code} {res.text[:200]}"
        if attempt + 1 == DEFAULT_RETRY_COUNT:
            break
        delay = RETRY_BACKOFF_SECONDS * 2**attempt
        print(
            f"  Warning: {failure} on {what}, "
            f"attempt {attempt + 1}/{DEFAULT_RETRY_COUNT}; retrying in {delay}s"
        )
        time.sleep(delay)
    raise RuntimeError(
        f"OpenSearch query failed after {DEFAULT_RETRY_COUNT} attempts on {what}: {failure}"
    )


def _composite_pages(index, query, agg_name, what):
    """Yield the buckets of a composite aggregation page by page."""
    composite = query["aggs"][agg_name]["composite"]
    page = 0
    while True:
        page += 1
        data = _search(index, query, f"{what} page {page}", agg_name)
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
    prefix = CLUSTER_QUERY_PREFIXES.get(cluster, cluster)
    query = {
        "size": 0,
        "query": {
            "bool": {
                "filter": [
                    {"term": {"s_stage_type": "TopParallelBranch"}},
                    {"range": {"ts_created": {"gte": since_ms}}},
                    {"prefix": {"s_slurm_cluster": prefix}},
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
                [
                    {"range": {"ts_created": {"gte": since_ms - CLUSTER_TS_PADDING_MS}}},
                    {"bool": {"should": one_run, "minimum_should_match": 1}},
                ],
                f"tests of builds {i + 1}-{i + len(chunk)} of {len(builds)}",
                totals,
                test_names,
            )
    else:
        _query_test_durations(
            [{"range": {"ts_created": {"gte": since_ms}}}], "tests", totals, test_names
        )

    return {name: total / count / 1000.0 for name, (total, count) in totals.items() if count}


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
            agg = _search(
                OPENSEARCH_INDEX,
                query,
                f"stage durations, specs {start + 1}-{start + len(chunk)}",
                "by_stage_test",
            )["aggregations"]["by_stage_test"]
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
        help="Directory of test-db YAML lists used to filter new measurements. "
        "Lists in the sibling qa/functional directory select retained historical values "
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

    # Queries use test-db specs. Shared output also retains registered QA records.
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
    previous_durations = {}
    if specs is not None and not args.cluster:
        test_lists_dir = os.path.dirname(os.path.abspath(args.test_list_dir))
        qa_specs, _ = load_test_list_specs(os.path.join(test_lists_dir, "qa", "functional"))
        previous_durations = load_registered_durations(test_lists_dir, qa_specs)
    fresh_durations = query_opensearch_durations(args.days, cluster=args.cluster, test_names=specs)
    # Validate measurements before retained QA history can inflate the output count.
    if specs is not None and not args.cluster:
        validate_duration_count(fresh_durations, test_lists_dir)
    test_durations = {**previous_durations, **fresh_durations}

    # Callers treat an existing file as a live cluster, so a cluster with (almost)
    # nothing to schedule from gets no file instead of a near-empty one.
    if args.cluster and len(test_durations) < MIN_CLUSTER_TESTS:
        print(
            f"Only {len(test_durations)} listed test(s) ran on cluster '{args.cluster}' "
            f"in the last {args.days} day(s); need at least {MIN_CLUSTER_TESTS}. "
            f"Skipping file generation."
        )
        return

    test_durations = dict(sorted(with_pytest_split_keys(test_durations).items()))

    with open(NEW_TEST_DURATION, "w") as file:
        json.dump(test_durations, file, indent=3)
        file.write("\n")

    print("\nSummary:")
    print(f"  OpenSearch index       : {OPENSEARCH_INDEX}")
    print(f"  Days looked back       : {args.days}")
    print(f"  Fresh duration entries : {len(with_pytest_split_keys(fresh_durations))}")
    print(f"  Unique tests in output : {len(test_durations)}")
    print(f"  Output written to      : {NEW_TEST_DURATION}")

    if args.stage_durations_file:
        if not specs:
            raise SystemExit("No test-db specs loaded; cannot query per-stage-family durations.")
        print(f"\nQuerying per-stage-family durations (latest {args.recent_runs} runs)...")
        try:
            stage_durations = query_opensearch_stage_durations(args.days, specs, args.recent_runs)
        except (OSError, RuntimeError, KeyError) as e:
            # The shared file above is still written; stages keep the previous stage file.
            print(f"  Warning: per-stage-family durations not written: {e}")
            return
        with open(args.stage_durations_file, "w") as file:
            json.dump(stage_durations, file, indent=1)
            file.write("\n")
        entries = sum(len(tests) for tests in stage_durations.values())
        print(f"  Stage families         : {len(stage_durations)}")
        print(f"  Family test entries    : {entries}")
        print(f"  Output written to      : {args.stage_durations_file}")


if __name__ == "__main__":
    main()
