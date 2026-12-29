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
"""CPU tests for build-level reuse and the shard inputs that the runners consume."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts", "~/jenkins/scripts"]
import reuse_plan as reuse

pytestmark = pytest.mark.cpu_only


def test_first_run_needs_no_test_db_or_waives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = Mock(return_value={"hits": {"total": {"value": 0}}})
    monkeypatch.setattr(reuse, "_query", query)
    assert not reuse.compute_plan(tmp_path, {"commit": "abc"}, tmp_path / "absent")
    query.assert_called_once()
    assert {"term": {"s_trigger_mr_commit": "abc"}} in query.call_args.args[0]


def test_scoped_waives_are_exact() -> None:
    waives = reuse._waives(
        """
        plain SKIP (reason) # comment
        full:DGX_H100/hopper SKIP
        full:sm90/sm SKIP (reason)
        full:H100/other SKIP
        full:*/unknown SKIP
        full:/invalid SKIP
        # commented SKIP
        x XFAIL (SKIP)
        y TIMEOUT (60)
        """
    )
    assert reuse._waived(waives, "DGX_H100-PyTorch") == {"plain", "hopper", "sm"}
    assert reuse._waived(waives, "DGX_H200-CPP") == {"plain", "sm"}
    assert reuse._waived(waives, "CPU-Generic-arm") == {"plain"}


def test_cbts_shards_share_one_plan_but_not_sibling_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path
    scripts = root / "jenkins/scripts"
    source = root / "tests/integration/test_lists/test-db"
    defs = root / "tests/integration/defs"
    cbts = root / "cbts_test_db"
    for path in (scripts, source, defs, cbts):
        path.mkdir(parents=True)
    family = "DGX_H100-PyTorch"
    sibling = "DGX_B200-PyTorch"
    spec = {"testDB": "l0_shared", "arch": "x86", "splits": 5}
    specs = [{**spec, "name": name} for name in (family, sibling, "Slot-{split}_of_5")]
    (scripts / "test_stage_configs.json").write_text(json.dumps({"configs": specs}))
    (source / "l0_shared.yml").write_text("l0_shared:\n  - tests: [unedited]\n")
    selector = 'unittest/a -k "case"'
    entries = ["a TIMEOUT (10)", "b", "c", "d", selector + " ISOLATION"]
    (cbts / "l0_shared.yml").write_text(json.dumps({"l0_shared": [{"tests": entries}]}))
    (defs / ".test_durations").write_text(json.dumps({"c": 20, selector: 30}))
    # Even a very long test must not produce more shards than remaining entries.
    (defs / ".test_durations_by_stage").write_text(json.dumps({family: {"c": 10800}}))
    current = root / "waives.txt"
    current.write_text("full:sm90/d SKIP (reason)")
    config = {
        "commit": "abc",
        "dynamic_split_counts": {family: 4, sibling: 1},
        "cbts_result": {
            "test_db_dir_override": "cbts_test_db",
            "cbts_test_db_artifact_path": "archive",
            "affected_stage_split_counts": {f"{family}-1": 3},
        },
    }

    def search(body: dict, project: str) -> Mock:
        assert project == reuse.TEST_PROJECT_NAME
        assert body["size"] == 0
        result = {"_shards": {"failed": 0}, "hits": {"total": {"value": 10}}}
        if "aggs" in body:
            filters = body["query"]["bool"]["filter"]
            assert {"terms": {"s_status": ["PASSED", "SKIPPED"]}} in filters
            names = sorted(["a", "b", "c", "d", selector])
            assert {"terms": {"s_turtle_name": names}} in filters
            cursor = {"stage": f"{sibling}-1", "test": names[-1]}
            after = body["aggs"]["tests"]["composite"].get("after")
            if after is None:
                builds = {"sum_other_doc_count": 0, "buckets": [{"key": "1"}, {"key": "2"}]}
                result["aggregations"] = {
                    "jobs": {
                        "sum_other_doc_count": 0,
                        "buckets": [{"key": "L0", "builds": builds}],
                    },
                    "tests": {
                        "buckets": [{"key": {**cursor, "test": name}} for name in names],
                        "after_key": cursor,
                    },
                }
            else:
                assert after == cursor
                tests = [
                    {"key": {"stage": f"{family}-1", "test": "c"}},
                    {"key": {"stage": f"{family}-4", "test": "b"}},
                    {"key": {"stage": f"{family}-7-cbts", "test": "a"}},
                    {"key": {"stage": f"{family}-2", "test": selector}},
                ]
                result["aggregations"] = {"tests": {"buckets": tests}}
        return Mock(json=lambda: result)

    monkeypatch.setattr(reuse.OpenSearchDB, "queryFromOpenSearchDB", search)
    history = {
        ("L0", "1"): "full:DGX_H100/c SKIP\nfull:sm90/unittest/a/test_x.py::test_case SKIP",
        ("L0", "2"): None,
    }
    monkeypatch.setattr(reuse, "_read_waives", history.__getitem__)
    plan = reuse.compute_plan(root, config, current)
    assert not plan["complete"]
    item = plan["families"][family]
    assert item["k"] == 3 and item["done"] == ["a", "b"] and item["waived"] == ["d"]
    artifact = root / "plan.json"
    summary = reuse.write_plan(plan, artifact)
    assert summary["families"] == {family: 2, sibling: 0}
    assert summary["counts"][family] == [5, 2, 1]
    assert summary["unwaived"] == [family]
    for stage in (f"{family}-1-cbts", f"{family}-2-cbts"):
        path = root / f"{stage}.txt"
        path.write_text("\n".join(entries))
        reuse.filter_list(artifact, stage, path, False)
        assert path.read_text().splitlines() == ["c", selector + " ISOLATION"]


@pytest.mark.parametrize("rendered", ["a\nb", "a\nb\nc\nextra", "a\nc\nb"])
def test_shadow_reports_the_same_drift_that_stops_multiple_shards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rendered: str
) -> None:
    artifact = tmp_path / "plan.json"
    path = tmp_path / "list.txt"
    path.write_text(rendered)
    item = {"tests": ["a", "b", "c"], "done": ["a"], "waived": [], "k": 2, "splits": 2}
    artifact.write_text(json.dumps({"families": {"GPU": item}}))
    reuse.filter_list(artifact, "GPU-1", path, True)
    assert "[REUSE-PLAN-DRIFT]" in capsys.readouterr().out
    assert path.read_text() == rendered
    with pytest.raises(ValueError, match="Inconsistent"):
        reuse.filter_list(artifact, "GPU-1", path, False)
    assert path.read_text() == rendered


def test_single_shard_filters_but_keeps_the_original_if_empty(tmp_path: Path) -> None:
    artifact = tmp_path / "plan.json"
    path = tmp_path / "list.txt"
    item = {"tests": ["a", "b"], "done": ["a"], "waived": [], "k": 1, "splits": 1}
    artifact.write_text(json.dumps({"families": {"GPU": item}}))
    path.write_text("a\nb TIMEOUT (10)")
    reuse.filter_list(artifact, "GPU-1", path, False)
    assert path.read_text() == "b TIMEOUT (10)"
    path.write_text("a")
    with pytest.raises(ValueError, match="Too few tests"):
        reuse.filter_list(artifact, "GPU-1", path, False)
    assert path.read_text() == "a"


def test_incomplete_search_is_not_a_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    response = Mock(json=lambda: {"_shards": {"failed": 1}})
    monkeypatch.setattr(reuse.OpenSearchDB, "queryFromOpenSearchDB", Mock(return_value=response))
    with pytest.raises(RuntimeError, match="Incomplete"):
        reuse._query([])


def test_unwaive_respects_wrapper_path_boundaries_and_multiple_targets() -> None:
    wrapper = "unittest/y.py::test_y unittest/x.py::test_x[0]"
    entries = {wrapper, "unittest/x", "unittest/xy.py", "unittest/x.py::test_other"}
    assert reuse._unwaived(entries, {"unittest/x.py::test_x[0]"}) == {wrapper}
