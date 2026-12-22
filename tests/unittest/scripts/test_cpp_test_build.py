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

"""Coverage and report ownership for incremental C++ test builds."""

import importlib.util
import os
import re
import subprocess
import sys
import types
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only
_ROOT = Path(__file__).resolve().parents[3]


def _load(name):
    path = _ROOT / "tests/integration/defs/cpp" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _item(name, arch="90", **params):
    return SimpleNamespace(
        fixturenames=["build_google_tests"],
        originalname=name,
        callspec=SimpleNamespace(params={"build_google_tests": arch, **params}),
    )


def test_build_targets_match_collected_tests_for_one_architecture():
    items = [
        _item("test_unit_tests", test_group="batch_manager"),
        _item("test_unit_tests", test_group="executor_bounce"),
        _item("test_unit_tests", "80", test_group="runtime"),
        _item("test_unit_tests", "80", test_group="kvcm_v1"),
        _item("test_kvcm_v1_fabric", "103"),
        _item("test_cache_transceiver", "103", nprocs=8),
        _item("test_cache_transceiver", nprocs=2),
        _item("test_cache_transceiver", nprocs=8),
        _item("test_prefill_reducescatter", "103", case_name="DisabledByDefault"),
        SimpleNamespace(fixturenames=[]),
    ]
    assert _load("build_targets").selected_build_targets(items, "80") == [
        "cpp-tests-batch_manager",
        "cpp-tests-runtime",
    ]
    assert _load("build_targets").selected_build_targets(items, "90") == [
        "cacheTransceiverTest",
        "cpp-tests-batch_manager",
        "cpp-tests-executor-bounce",
    ]
    assert _load("build_targets").selected_build_targets(items, "103") == [
        "cacheTransceiverTest",
        "kvCacheManagerFabricMemoryTest",
        "reduceScatterPrefillTest",
    ]


def test_batch_manager_ctest_filters_partition_v1_and_fabric_cases() -> None:
    targets = _load("build_targets")
    pre = targets.ctest_filter("batch_manager")
    post = targets.ctest_filter("kvcm_v1")
    assert targets.ctest_filter("executor") == []
    assert pre[:2] == ["-E", post[post.index("-R") + 1]]
    v1 = pre[1]
    fabric = post[post.index("-E") + 1]
    assert re.search(v1, "KVCacheManagerTest.BlockManagerTest")
    assert re.search(v1, "SideVariants/BufferIndexHolderLifecycleTest.DoubleReleaseIsSafe/send")
    assert re.search(v1, "CapacitySchedulerTest.SimpleShouldFit")
    assert not re.search(v1, "CapacitySchedulerTest.RequestsSortedByPriorities")
    v2_case = "KvCacheManagerV2ConfigTest.ExistingBufferConfigurationDefaultsToDense"
    assert not re.search(v1, v2_case)
    fallback = "KVCacheManagerFabricMemoryTest.AllocatePoolsFallbackWhenFabricUnsupported"
    assert re.search(v1, fallback) and not re.search(fabric, fallback)
    assert len(targets.KVCM_V1_FABRIC_CASES) == 2
    for name in targets.KVCM_V1_FABRIC_CASES:
        assert re.search(v1, name) and re.search(fabric, name)


@pytest.fixture
def cpp_common(monkeypatch):
    # These helper tests do not need a native build environment.
    build_wheel = types.ModuleType("build_wheel")
    build_wheel.get_build_dir = lambda *args: None
    monkeypatch.setitem(sys.modules, "build_wheel", build_wheel)
    return _load("cpp_common")


def test_bundle_preparation_uses_the_current_library_and_source_paths(
    cpp_common, monkeypatch, tmp_path
):
    bundle = tmp_path / "cpp/build"
    bundle.mkdir(parents=True)
    template = bundle / "CTestTestfile.cmake.in"
    template.write_text("__TRTLLM_CPP_BUNDLE_ROOT__\n__TRTLLM_CPP_SOURCE_ROOT__\n")
    monkeypatch.setattr(cpp_common, "find_test_bundle", lambda _: bundle)
    monkeypatch.setattr(cpp_common, "find_root_dir", lambda: tmp_path)

    for name in ("first", "second"):
        library_dir = tmp_path / name / "libs"
        library_dir.mkdir(parents=True)
        distribution = SimpleNamespace(locate_file=lambda _, path=library_dir: path)
        monkeypatch.setattr(
            cpp_common.importlib.metadata, "distribution", lambda _, package=distribution: package
        )
        assert cpp_common.prepare_test_bundle("Release")
        assert (bundle / "lib").resolve() == library_dir
        assert (bundle / "CTestTestfile.cmake").read_text() == f"{bundle}\n{tmp_path}\n"


def test_failed_ctest_without_new_report_cannot_retry_stale_results(
    cpp_common, monkeypatch, tmp_path
):
    current = tmp_path / "results-current.xml"
    current.write_text("stale current report")
    unrelated = tmp_path / "results-other.xml"
    unrelated.write_text("another group")
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        assert not current.exists()
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(cpp_common, "run_ctest", fail)
    with pytest.raises(subprocess.CalledProcessError):
        cpp_common.parallel_run_ctest(["ctest", "--output-junit", str(current)], cwd=tmp_path)
    assert len(calls) == 1
    assert unrelated.read_text() == "another group"


def test_retry_preserves_successes_and_replaces_failed_case(cpp_common, monkeypatch, tmp_path):
    current = tmp_path / "results-current.xml"
    unrelated = tmp_path / "results-other.xml"
    unrelated.write_text("another group")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            current.write_text(
                '<testsuite tests="2" failures="1" time="2">'
                '<testcase name="already_passed" time="1"/>'
                '<testcase name="retried" time="0.5"><failure message="parallel failure"/>'
                "</testcase></testsuite>"
            )
            raise subprocess.CalledProcessError(1, command)
        assert command[-1] == "--rerun-failed"
        assert "CTEST_PARALLEL_LEVEL" not in kwargs["env"]
        current.write_text(
            '<testsuite tests="1" failures="0" time="1">'
            '<testcase name="retried" time="0.25"/></testsuite>'
        )

    monkeypatch.setattr(cpp_common, "run_ctest", run)
    cpp_common.parallel_run_ctest(["ctest", "--output-junit", str(current)], cwd=tmp_path)
    assert len(calls) == 2
    report = ElementTree.parse(current).getroot()
    assert sorted(case.attrib["name"] for case in report) == ["already_passed", "retried"]
    assert report.find(".//failure") is None
    assert report.find("testcase[@name='retried']").attrib["time"] == "0.25"
    assert report.attrib["tests"] == "2"
    assert report.attrib["failures"] == "0"
    assert report.attrib["time"] == "3"
    assert report.attrib["parallel"] == "2"
    assert unrelated.read_text() == "another group"


def _run_padding_unit_test(
    tmp_path: Path, *, packaged: bool
) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
    shims = tmp_path / "shims"
    (shims / "tensorrt_llm/libs").mkdir(parents=True)
    dist_info = shims / "tensorrt_llm-0.0.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tensorrt-llm\nVersion: 0.0.0\n"
    )
    (shims / "build_wheel.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def get_build_dir(*args, **kwargs):\n"
        "    return Path(os.environ['TEST_BUILD_DIR'])\n"
        "def main(*args, **kwargs):\n"
        "    Path(os.environ['BUILD_MARKER']).write_text('built')\n"
        "    raise RuntimeError('unexpected test-node source build')\n"
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    run_marker = tmp_path / "ran.txt"
    build_marker = tmp_path / "built.txt"
    if packaged:
        (bundle / "CTestTestfile.cmake.in").write_text(
            "__TRTLLM_CPP_BUNDLE_ROOT__\n__TRTLLM_CPP_SOURCE_ROOT__\n"
        )
        binary = bundle / "tests/unit_tests/kernels/moe/modelingV2MoeRoutingPaddingTest"
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/bin/sh\necho "$@" > "$RUN_MARKER"\nexit 0\n')
        binary.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("TRTLLM_BUILD_ROOT", "PYTEST_ADDOPTS")}
    env["PYTHONPATH"] = f"{shims}:{_ROOT / 'tests/integration'}"
    env["TLLM_BUILD_TYPE"] = "Release"
    env["TEST_BUILD_DIR"] = str(bundle)
    env["RUN_MARKER"] = str(run_marker)
    env["BUILD_MARKER"] = str(build_marker)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            f"--confcutdir={_ROOT / 'tests/integration/defs/cpp'}",
            str(_ROOT / "tests/integration/defs/cpp/test_unit_tests.py"),
            "-k",
            "test_modeling_v2_moe_routing_padding_unit_tests",
        ],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return result, bundle, run_marker, build_marker


def test_modeling_v2_moe_routing_padding_runs_packaged_binary(tmp_path: Path) -> None:
    result, bundle, run_marker, build_marker = _run_padding_unit_test(tmp_path, packaged=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (bundle / "CTestTestfile.cmake").is_file()
    assert run_marker.is_file()
    assert run_marker.read_text().strip() == (
        f"--gtest_output=xml:{bundle}/results-unit-tests-modeling_v2_moe_routing_padding.xml"
    )
    assert not build_marker.exists()


def test_modeling_v2_moe_routing_padding_fails_without_building_on_bundle_miss(
    tmp_path: Path,
) -> None:
    result, _, run_marker, build_marker = _run_padding_unit_test(tmp_path, packaged=False)
    assert result.returncode != 0
    assert not build_marker.exists(), result.stdout + result.stderr
    assert not run_marker.exists()
    assert "modelingV2MoeRoutingPaddingTest not found" in result.stdout + result.stderr
