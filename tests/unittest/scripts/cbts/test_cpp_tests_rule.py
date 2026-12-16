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
"""Unit and repository-contract tests for `CppTestsRule` and `cpp/micro_benchmarks/`."""

from __future__ import annotations

from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import YAMLIndex, _kept_entries_for_stage, parse_stages_from_groovy
from cbts.command import main as cbts_main
from cbts.rules.base import PRInputs
from cbts.rules.out_of_scope import is_out_of_scope

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def repo_cbts():
    idx = YAMLIndex.load(_REPO_ROOT / "tests/integration/test_lists/test-db")
    stages_pre = parse_stages_from_groovy(
        _REPO_ROOT / "jenkins/L0_Test.groovy", include_post_merge=False
    )
    stages_all = parse_stages_from_groovy(
        _REPO_ROOT / "jenkins/L0_Test.groovy", include_post_merge=True
    )
    block_by_key = {(b.yaml_stem, b.block_index): b for b in idx.blocks}
    return idx, stages_pre, stages_all, block_by_key


def _run_selector(repo_cbts, changed_files: list[str], *, post_merge: bool = False):
    idx, stages_pre, stages_all, block_by_key = repo_cbts
    stages = stages_all if post_merge else stages_pre
    sel = cbts_main.Selector(stages)
    pr = PRInputs(
        changed_files=changed_files, diffs={f: "@@ -1 +1 @@\n-a\n+b\n" for f in changed_files}
    )
    res = sel.run(pr, cbts_main.build_rules(idx, stages, _REPO_ROOT))
    kept_by_stage = {
        st: _kept_entries_for_stage(block_by_key, stages[st], res.block_filters)
        for st in sorted(res.affected_stages)
        if st in stages
    }
    return res, kept_by_stage


def test_cpp_micro_benchmarks_is_out_of_scope(repo_cbts) -> None:
    assert is_out_of_scope("cpp/micro_benchmarks/gemmBenchmark.cpp")
    res, _ = _run_selector(repo_cbts, ["cpp/micro_benchmarks/gemmBenchmark.cpp"])
    assert res.scope == "noop"
    assert res.affected_stages == set()
    assert not res.sanity_required
    assert not res.perfsanity_required


def test_cpp_tests_direct_and_bounce_groups(repo_cbts) -> None:
    res, kept = _run_selector(repo_cbts, ["cpp/tests/unit_tests/common/stringUtilsTest.cpp"])
    assert res.scope == "cpptestsonly"
    assert res.affected_stages == {"DGX_H100-CPP-1"}
    assert kept["DGX_H100-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[common-90]"]
    assert not res.sanity_required
    assert not res.perfsanity_required

    res_b, kept_b = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/executor/bounce/bounceArenaTest.cpp"]
    )
    assert res_b.scope == "cpptestsonly"
    assert res_b.affected_stages == {"DGX_H100-CPP-1"}
    assert kept_b["DGX_H100-CPP-1"] == [
        "cpp/test_unit_tests.py::test_unit_tests[executor_bounce-90]"
    ]

    res_exec_pre, _ = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/executor/transferAgentTest.cpp"]
    )
    assert res_exec_pre.scope == "noop"
    assert res_exec_pre.affected_stages == set()

    res_exec_post, kept_post = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/executor/transferAgentTest.cpp"], post_merge=True
    )
    assert res_exec_post.scope == "cpptestsonly"
    assert "A30-CPP-Post-Merge-1" in res_exec_post.affected_stages
    assert kept_post["A30-CPP-Post-Merge-1"] == [
        "cpp/test_unit_tests.py::test_unit_tests[executor-80]"
    ]


def test_cpp_tests_cross_target_and_standalone_kernels(repo_cbts) -> None:
    res_poison, kept_poison = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/batch_manager/kvCacheManagerV2PoisonCheck.cpp"]
    )
    assert res_poison.scope == "cpptestsonly"
    assert res_poison.affected_stages == {"A30-CPP-1", "DGX_H100-4_GPUs-CPP-1"}
    assert kept_poison["A30-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[batch_manager-80]"]
    assert kept_poison["DGX_H100-4_GPUs-CPP-1"] == [
        "cpp/test_multi_gpu.py::test_kv_cache_manager_v2_numa[90]"
    ]

    res_fh, kept_fh = _run_selector(repo_cbts, ["cpp/tests/unit_tests/kernels/fmhaHead104Test.cpp"])
    assert res_fh.scope == "cpptestsonly"
    assert res_fh.affected_stages == {"DGX_H100-CPP-1", "DGX_B200-CPP-1", "RTX5090-CPP-1"}
    assert kept_fh["DGX_B200-CPP-1"] == [
        "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[100]"
    ]
    assert kept_fh["RTX5090-CPP-1"] == ["cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"]


def test_cpp_tests_headers_and_cmake_degrade_to_all_wrappers(repo_cbts) -> None:
    """Headers and CMake scripts under unit_tests/<group>/ select all C++ wrappers."""
    expected_cpp_stages = {
        "A30-CPP-1",
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
        "DGX_H100-4_GPUs-CPP-1",
    }
    for shared_path in (
        "cpp/tests/unit_tests/common/helper.h",
        "cpp/tests/unit_tests/kernels/kernelTestUtils.cuh",
        "cpp/tests/unit_tests/batch_manager/CMakeLists.txt",
        "cpp/tests/CMakeLists.txt",
    ):
        res_hdr, _ = _run_selector(repo_cbts, [shared_path])
        assert res_hdr.scope == "cpptestsonly", shared_path
        assert expected_cpp_stages <= res_hdr.affected_stages, shared_path


def test_cpp_tests_multi_gpu_and_scope_composition(repo_cbts) -> None:
    res_mg, kept_mg = _run_selector(repo_cbts, ["cpp/tests/unit_tests/multi_gpu/mpiUtilsTest.cpp"])
    assert res_mg.scope == "cpptestsonly"
    assert res_mg.affected_stages == {"DGX_H100-4_GPUs-CPP-1"}
    assert kept_mg["DGX_H100-4_GPUs-CPP-1"] == ["cpp/test_multi_gpu.py::test_mpi_utils[90]"]

    res_un, _ = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/multi_gpu/kernels/allReduce/allReduceKernelTest.cu"]
    )
    assert res_un.scope == "noop"

    res_doc, _ = _run_selector(repo_cbts, ["cpp/tests/README.md"])
    assert res_doc.scope == "docsonly"

    res_mix, _ = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/thop/eagerMoeWorkspaceTest.cpp", "cpp/tests/README.md"],
    )
    assert res_mix.scope == "testsonly"
    assert {"DGX_H100-CPP-1", "CPU-Build_Docs"} <= res_mix.affected_stages
