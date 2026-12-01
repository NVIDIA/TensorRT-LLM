#!/usr/bin/env python3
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

import json
import sys

import pytest

__extra_import_path__ = ["~"]
from jenkins.scripts import find_plc_build

pytestmark = pytest.mark.cpu_only

COMMIT = "a" * 40
JENKINS_BASE = "https://jenkins.example/job/LLM/job/helpers/job/PLCScanningSetup"


def _make_build(
    number: int,
    *,
    result: str | None = "SUCCESS",
    building: bool = False,
    ref: str = COMMIT,
    scan_mode: str = "pre_merge",
    run_source_code_scanning: bool = True,
) -> dict:
    return {
        "number": number,
        "url": f"{JENKINS_BASE}/{number}/",
        "result": result,
        "building": building,
        "actions": [
            {
                "parameters": [
                    {"name": "ref", "value": ref},
                    {"name": "scanMode", "value": scan_mode},
                    {"name": "runSourceCodeScanning", "value": run_source_code_scanning},
                ]
            }
        ],
    }


def test_release_mode_only_reuses_completed_release_success(monkeypatch):
    builds = [
        _make_build(106, result="SUCCESS", building=True, scan_mode="release"),
        _make_build(103, result="SUCCESS", scan_mode="release", run_source_code_scanning=False),
        _make_build(102, result="SUCCESS", scan_mode="pre_merge"),
        _make_build(101, result="UNSTABLE", scan_mode="pre_merge"),
    ]
    monkeypatch.setattr(find_plc_build, "fetch_json", lambda _url: {"allBuilds": builds})

    assert find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="release") is None

    release_success = _make_build(100, result="SUCCESS", scan_mode="release")
    builds.append(release_success)
    assert (
        find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="release") == release_success
    )


@pytest.mark.parametrize("newer_result", ["ABORTED", "FAILURE", "UNSTABLE"])
def test_release_mode_does_not_fall_back_past_newer_unsuccessful_release(monkeypatch, newer_result):
    older_release_success = _make_build(100, result="SUCCESS", scan_mode="release")
    builds = [
        _make_build(105, result=newer_result, scan_mode="release"),
        older_release_success,
    ]
    monkeypatch.setattr(find_plc_build, "fetch_json", lambda _url: {"allBuilds": builds})

    assert find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="release") is None

    # Newer unsuccessful builds from other commits, scan modes, or container-only scans do not
    # shadow it.
    builds[0] = _make_build(105, result=newer_result, scan_mode="pre_merge")
    builds.insert(
        0,
        _make_build(106, result=newer_result, scan_mode="release", run_source_code_scanning=False),
    )
    builds.insert(
        0,
        _make_build(107, result=newer_result, ref="b" * 40, scan_mode="release"),
    )
    assert (
        find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="release")
        == older_release_success
    )


def test_pre_merge_mode_reuses_pre_merge_unstable_and_ignores_release(monkeypatch):
    pre_merge_unstable = _make_build(101, result="UNSTABLE", scan_mode="pre_merge")
    builds = [
        _make_build(104, result="FAILURE", scan_mode="pre_merge"),
        _make_build(102, result="SUCCESS", scan_mode="release"),
        pre_merge_unstable,
    ]
    monkeypatch.setattr(find_plc_build, "fetch_json", lambda _url: {"allBuilds": builds})

    assert (
        find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="pre_merge")
        == pre_merge_unstable
    )

    pre_merge_success = _make_build(105, result="SUCCESS", scan_mode="pre_merge")
    builds.insert(0, pre_merge_success)
    assert (
        find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="pre_merge")
        == pre_merge_success
    )


def test_find_plc_build_rejects_unsupported_scan_mode(monkeypatch):
    called = False

    def _unexpected_fetch(_url):
        nonlocal called
        called = True
        return {"allBuilds": []}

    monkeypatch.setattr(find_plc_build, "fetch_json", _unexpected_fetch)

    with pytest.raises(ValueError, match="Unsupported scan_mode"):
        find_plc_build.find_plc_build(JENKINS_BASE, COMMIT, scan_mode="monitor")

    assert not called


def test_main_scan_mode_cli_behavior(monkeypatch, capsys):
    builds = [
        _make_build(101, result="UNSTABLE", scan_mode="pre_merge"),
    ]
    monkeypatch.setattr(find_plc_build, "fetch_json", lambda _url: {"allBuilds": builds})

    # Release lookup does not reuse pre_merge UNSTABLE.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "find_plc_build.py",
            "--commit",
            COMMIT,
            "--jenkins-base",
            JENKINS_BASE,
            "--scan-mode",
            "release",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        find_plc_build.main()
    assert exc_info.value.code == 1
    assert "scanMode=release" in capsys.readouterr().err

    # Default CLI invocation (no --scan-mode) preserves pre_merge lookup.
    monkeypatch.setattr(
        sys,
        "argv",
        ["find_plc_build.py", "--commit", COMMIT, "--jenkins-base", JENKINS_BASE],
    )
    find_plc_build.main()
    assert json.loads(capsys.readouterr().out) == {
        "build_id": 101,
        "result": "UNSTABLE",
        "url": f"{JENKINS_BASE}/101/",
    }

    # Release lookup succeeds once a release SUCCESS build exists.
    builds.insert(0, _make_build(108, result="SUCCESS", scan_mode="release"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "find_plc_build.py",
            "--commit",
            COMMIT,
            "--jenkins-base",
            JENKINS_BASE,
            "--scan-mode",
            "release",
        ],
    )
    find_plc_build.main()
    assert json.loads(capsys.readouterr().out) == {
        "build_id": 108,
        "result": "SUCCESS",
        "url": f"{JENKINS_BASE}/108/",
    }
