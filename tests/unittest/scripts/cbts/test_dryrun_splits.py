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
"""dryrun sizes shards the way Jenkins does for snapshots with the JSON stage registry."""

import json
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command import dryrun

pytestmark = pytest.mark.cpu_only


def _fake_worktree(monkeypatch, files: dict[str, str]):
    """Make `git worktree add` create a directory holding `files` instead of a checkout."""

    def fake_git(repo, *args, check=True):
        if args[:2] == ("worktree", "add"):
            wt = Path(args[3])
            for rel, text in files.items():
                (wt / rel).parent.mkdir(parents=True, exist_ok=True)
                (wt / rel).write_text(text)

        class _Done:
            stdout = ""

        return _Done()

    monkeypatch.setattr(dryrun, "_git", fake_git)


def _capture_cbts(monkeypatch):
    seen = {}

    def fake_run(payload, test_db, stage_config, repo, coverage_db=None):
        seen["payload"] = payload
        return {"scope": "testdefonly", "affected_stages": []}

    monkeypatch.setattr(dryrun, "_run_cbts", fake_run)
    return seen


def test_registry_snapshot_gets_dynamic_counts(monkeypatch, tmp_path):
    _fake_worktree(monkeypatch, {dryrun.STAGE_CONFIG_REL: json.dumps({"configs": []})})
    monkeypatch.setattr(
        dryrun, "_emit_dynamic_splits", lambda wt, stage_config: {"DGX_B200-8_GPUs-PyTorch": 2}
    )
    seen = _capture_cbts(monkeypatch)

    result = dryrun._cbts_for_snapshot(tmp_path, "abc123", ["a.py"], {"a.py": ""}, tmp_path)

    assert seen["payload"]["dynamic_split_counts"] == {"DGX_B200-8_GPUs-PyTorch": 2}
    assert result["_dynamic_split_counts"] == 1


def test_static_splits_flag_skips_sizing(monkeypatch, tmp_path):
    _fake_worktree(monkeypatch, {dryrun.STAGE_CONFIG_REL: json.dumps({"configs": []})})

    def boom(wt, stage_config):
        raise AssertionError("sizing must not run with dynamic_splits=False")

    monkeypatch.setattr(dryrun, "_emit_dynamic_splits", boom)
    seen = _capture_cbts(monkeypatch)

    result = dryrun._cbts_for_snapshot(
        tmp_path, "abc123", ["a.py"], {"a.py": ""}, tmp_path, dynamic_splits=False
    )

    assert "dynamic_split_counts" not in seen["payload"]
    assert "_dynamic_split_counts" not in result


def test_failed_sizing_keeps_static_counts(monkeypatch, tmp_path):
    _fake_worktree(monkeypatch, {dryrun.STAGE_CONFIG_REL: json.dumps({"configs": []})})
    monkeypatch.setattr(dryrun, "_emit_dynamic_splits", lambda wt, stage_config: None)
    seen = _capture_cbts(monkeypatch)

    result = dryrun._cbts_for_snapshot(tmp_path, "abc123", ["a.py"], {"a.py": ""}, tmp_path)

    assert "dynamic_split_counts" not in seen["payload"]
    assert "_dynamic_split_counts" not in result


def test_previous_registry_path_is_not_legacy(monkeypatch, tmp_path):
    previous = "jenkins/scripts/test_stage_configs.json"
    _fake_worktree(monkeypatch, {previous: json.dumps({"configs": []})})
    sized_from = {}

    def fake_sizing(wt, stage_config):
        sized_from["path"] = stage_config
        return {"DGX_B200-8_GPUs-PyTorch": 2}

    monkeypatch.setattr(dryrun, "_emit_dynamic_splits", fake_sizing)
    seen = _capture_cbts(monkeypatch)

    result = dryrun._cbts_for_snapshot(tmp_path, "abc123", ["a.py"], {"a.py": ""}, tmp_path)

    assert sized_from["path"].as_posix().endswith(previous)
    assert seen["payload"]["dynamic_split_counts"] == {"DGX_B200-8_GPUs-PyTorch": 2}
    assert "_legacy_stage_config" not in result


def test_groovy_only_snapshot_stays_static(monkeypatch, tmp_path):
    groovy = '"A10-PyTorch-1": ["a10", "l0_a10", 1, 1],\n'
    _fake_worktree(monkeypatch, {dryrun.LEGACY_GROOVY_REL: groovy})

    def boom(wt, stage_config):
        raise AssertionError("pre-registry snapshots keep their static counts")

    monkeypatch.setattr(dryrun, "_emit_dynamic_splits", boom)
    seen = _capture_cbts(monkeypatch)

    result = dryrun._cbts_for_snapshot(tmp_path, "abc123", ["a.py"], {"a.py": ""}, tmp_path)

    assert "dynamic_split_counts" not in seen["payload"]
    assert result["_legacy_stage_config"] is True


def test_emit_failure_returns_none(tmp_path):
    # An empty directory has no stage config, so the sizing script exits non-zero.
    assert dryrun._emit_dynamic_splits(tmp_path, tmp_path / dryrun.STAGE_CONFIG_REL) is None


def test_summary_states_which_layout_was_used():
    base = {"scope": "testdefonly", "affected_stages": []}
    dynamic = dryrun._fmt_summary(
        "pr", "sha", "subj", ["a.py"], {**base, "_dynamic_split_counts": 3}, False
    )
    static = dryrun._fmt_summary("pr", "sha", "subj", ["a.py"], base, False)
    assert "split counts: dynamic (3 families sized" in dynamic
    assert "split counts: static" in static
