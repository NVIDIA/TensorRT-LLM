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
from test_common.split_by_model import split_by_model

__extra_import_path__ = ["~/jenkins/scripts/cbts", "~/jenkins/scripts"]
import reuse_plan as reuse
from ci_test_runner.durations import pytest_split_key

pytestmark = pytest.mark.cpu_only


def test_scoped_waives_are_exact() -> None:
    waives = reuse._waives(
        "plain SKIP (reason)\nfull:DGX_H100/hopper SKIP\nfull:sm90/sm SKIP\n"
        "full:H100/other SKIP\nfull:*/unknown SKIP\n# commented SKIP\nx XFAIL (SKIP)"
    )
    assert reuse._waived(waives, "DGX_H100-PyTorch") == {"plain", "hopper", "sm"}
    assert reuse._waived(waives, "DGX_H200-CPP") == {"plain", "sm"}
    assert reuse._waived(waives, "CPU-Generic-arm") == {"plain"}


def _mock_history(monkeypatch: pytest.MonkeyPatch, passed: dict[str, list[str]]) -> None:
    """Serve one family per page and check the actual search request for each page."""
    builds = {"sum_other_doc_count": 0, "buckets": [{"key": "1"}]}
    jobs = {"sum_other_doc_count": 0, "buckets": [{"key": "L0", "builds": builds}]}
    pages = iter(sorted(passed.items()))

    def search(body: dict, project: str) -> Mock:
        filters = body["query"]["bool"]["filter"]
        assert {"term": {"s_trigger_mr_commit": "abc"}} in filters
        data: dict = {"_shards": {"failed": 0}, "hits": {"total": {"value": 1}}}
        if "aggs" in body:
            assert {"terms": {"s_status": ["PASSED", "SKIPPED"]}} in filters
            family, names = next(pages)
            keys = [{"stage": f"{family}-1-cbts", "test": name} for name in sorted(names)]
            tests: dict = {"buckets": [{"key": key} for key in keys]}
            if "after" not in body["aggs"]["tests"]["composite"]:
                tests["after_key"] = keys[-1]
            data["aggregations"] = {"jobs": jobs, "tests": tests}
        return Mock(json=lambda: data)

    monkeypatch.setattr(reuse.OpenSearchDB, "queryFromOpenSearchDB", search)


@pytest.mark.parametrize(("seconds", "splits"), [(10, 1), (3600, 2), (14400, 3)])
def test_resized_shards_cover_each_remaining_test_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int, splits: int
) -> None:
    family = "DGX_H100-PyTorch"
    sibling = "DGX_B200-PyTorch"
    wrapper = 'unittest/a -k "case"'
    entries = ["done", "waived", "slow", "new", wrapper]
    families = {family: (entries, 4), sibling: (entries, 4)}
    monkeypatch.setattr(reuse, "_families", lambda *_: families)
    _mock_history(monkeypatch, {family: ["done", "slow", wrapper], sibling: entries})
    previous = "full:DGX_H100/slow SKIP\nfull:sm90/unittest/a/test_x.py::test_case SKIP"
    monkeypatch.setattr(reuse, "_read_waives", lambda _: previous)
    current = tmp_path / "waives.txt"
    current.write_text("full:sm90/waived SKIP")
    defs = tmp_path / "tests/integration/defs"
    defs.mkdir(parents=True)
    durations = {"done": 14400, "slow": 10, "new": 20, wrapper: 30}
    (defs / ".test_durations").write_text(json.dumps(durations))
    (defs / ".test_durations_by_stage").write_text(json.dumps({family: {"slow": seconds}}))
    plan = reuse.compute_plan(tmp_path, {"commit": "abc"}, current)
    artifact = tmp_path / "plan.json"
    summary = reuse.write_plan(plan, artifact)
    assert summary["families"] == {family: splits, sibling: 0}
    assert summary["unwaived"] == [family]

    # Each node reads the frozen plan and independently computes the entire split.
    weights = {"slow": seconds, "new": 20, pytest_split_key(wrapper): 30}
    selected = []
    for index in range(splits):
        stage = f"{family}-{index + 1}-cbts"
        path = tmp_path / f"{stage}.txt"
        path.write_text(f"done TIMEOUT (10)\nwaived\nslow\nnew\n{wrapper} ISOLATION")
        reuse.filter_list(artifact, stage, path, False)
        lines = path.read_text().splitlines()
        assert f"{wrapper} ISOLATION" in lines
        items = [
            Mock(spec=pytest.Item, nodeid=pytest_split_key(reuse.normalize_test_spec(line)))
            for line in lines
        ]
        shard = split_by_model(splits, items, weights, model_key=lambda _: "m")[index]
        assert shard.selected
        selected.extend(item.nodeid for item in shard.selected)
    assert sorted(selected) == sorted(weights)


@pytest.mark.parametrize(
    ("splits", "rendered"), [(2, "a\nb\nc"), (2, "a\nb\nc\nd\nextra"), (2, "a\nc\nb\nd"), (1, "a")]
)
def test_drift_leaves_the_original_list_for_retry_or_single_shard_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], splits: int, rendered: str
) -> None:
    artifact = tmp_path / "plan.json"
    path = tmp_path / "list.txt"
    path.write_text(rendered)
    item = {"tests": ["a", "b", "c", "d"], "done": ["a"], "waived": [], "splits": splits}
    artifact.write_text(json.dumps({"families": {"GPU": item}}))
    reuse.filter_list(artifact, "GPU-1", path, True)
    assert "[REUSE-PLAN-DRIFT]" in capsys.readouterr().out
    assert path.read_text() == rendered
    with pytest.raises(ValueError):
        reuse.filter_list(artifact, "GPU-1", path, False)
    assert path.read_text() == rendered


def test_incomplete_search_is_not_a_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    response = Mock(json=lambda: {"_shards": {"failed": 1}})
    monkeypatch.setattr(reuse.OpenSearchDB, "queryFromOpenSearchDB", Mock(return_value=response))
    with pytest.raises(RuntimeError, match="Incomplete"):
        reuse._query([])


def test_unwaive_respects_wrapper_path_boundaries_and_multiple_targets() -> None:
    wrapper = "unittest/y.py::test_y unittest/x.py::test_x[0]"
    entries = {wrapper, "unittest/x", "unittest/xy.py", "unittest/x.py::test_other"}
    assert reuse._unwaived(entries, {"unittest/x.py::test_x[0]"}) == {wrapper}
