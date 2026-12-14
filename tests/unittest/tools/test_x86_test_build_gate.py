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
"""Text that L0_MergeRequest.groovy and Build.groovy must agree on to start x86_64 tests early.

The pre-merge pipeline starts the x86_64 tests when Build-x86_64 adds a marker to its
description, and Build.groovy adds it after uploading the tarballs the tests consume. The two
files agree only through text, so these tests pin that text.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD = (REPO_ROOT / "jenkins" / "Build.groovy").read_text()
L0_PARENT = (REPO_ROOT / "jenkins" / "L0_MergeRequest.groovy").read_text()


def _function_body(source: str, name: str) -> str:
    start = source.index(f"def {name}(")
    return source[start : source.index("\n}\n", start) + 2]


def _x86_track(source: str) -> str:
    start = source.index('"x86_64-Linux": {')
    return source[start : source.index('"SBSA-Linux": {', start)]


def test_build_announces_the_marker_the_parent_waits_for() -> None:
    marker = re.search(r'def X86_TEST_BUILD_READY_MARKER = "([^"]+)"', L0_PARENT).group(1)
    announce = _function_body(BUILD, "announceTestBuild")
    template = re.search(r'def marker = "([^"]+)"', announce).group(1)
    assert '(params.targetArch == AARCH64_TRIPLE) ? "SBSA" : "x86_64"' in announce
    assert template.replace("${arch}", "x86_64") == marker


def test_build_receives_the_flag_and_announces_after_the_upload() -> None:
    key = 'def ANNOUNCE_TEST_BUILD = "announce_test_build"'
    assert key in BUILD and key in L0_PARENT
    # updateMapWithJson() only updates keys the map already has.
    start = BUILD.index("def globalVars = [")
    assert "(ANNOUNCE_TEST_BUILD): false," in BUILD[start : BUILD.index("\n]\n", start)]

    build_or_cache = _function_body(BUILD, "buildOrCache")
    upload = build_or_cache.index("uploadPackagedBuilds(artifacts)")
    announce = build_or_cache.index("announceTestBuild(pipeline)")
    assert upload < announce
    assert "if (key == TEST_BUILD_KEY) {" in build_or_cache[upload:announce]
    # An announcement in a catch or finally block would also follow a failed upload.
    assert not re.search(r"\b(try|catch|finally)\b", build_or_cache[upload:announce])
    assert "(TEST_BUILD_KEY): [LLM_DOCKER_IMAGE] + prepareLLMBuild(" in BUILD


def test_tests_start_on_the_marker_or_when_the_build_ends() -> None:
    track = _x86_track(L0_PARENT)
    assert "globalVars + [(ANNOUNCE_TEST_BUILD): true]" in track
    # Without the marker, the tests start when the build job ends, as the sequential path does.
    assert "announced = x86TestBuildAnnounced()\n" in track
    assert "return announced || buildState.done\n" in track
    assert 'if (announced || buildState.status == "SUCCESS") {' in track
    # The marker and a successful build start the single-GPU tests, not the infra-incomplete stage.
    launch = track[track.index('if (announced || buildState.status == "SUCCESS") {') :]
    assert launch.index("runTests(false)") < launch.index(
        '} else if (buildState.status == "UNSTABLE") {'
    )
    # The tests decide on what the wait saw: reading the description again could miss a
    # marker that a rewrite dropped, and skip the tests while the build still runs.
    tests_branch = track[track.index('"x86_64 tests": {') :]
    assert tests_branch.count("x86TestBuildAnnounced()") == 1
    sequential = track[track.index("if (!testsOnTestBuild) {") :]
    assert sequential.index("runBuild()") < sequential.index(
        'runTests(buildState.status == "UNSTABLE")'
    )

    # The signature names reuseBuild and runContainerScanning too, so each guard is
    # matched as a whole statement, together with the return that follows it.
    gate = _function_body(L0_PARENT, "startsX86TestsOnTestBuild")
    for guard in (
        'if (env.JOB_NAME ==~ /.*PostMerge.*/ || runMode == "nightly_release"'
        " || testFilter[(IS_POST_MERGE)]) {",
        "if (GEN_POST_MERGE_BUILDS_ONLY || runContainerScanning || testFilter[INFRA_DRY_RUN]) {",
        "if (reuseBuild || X86_TEST_CHOICE == STAGE_CHOICE_SKIP) {",
    ):
        assert f"{guard}\n        return false\n" in gate, guard
