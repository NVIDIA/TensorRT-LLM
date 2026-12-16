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

import shutil
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import YAMLIndex, _kept_entries_for_stage, parse_stages_from_groovy
from cbts.command import main as cbts_main
from cbts.coverage.tier import coverage_preflight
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


def _run_selector_with_sel(
    repo_cbts,
    changed_files: list[str],
    *,
    post_merge: bool = False,
    repo_root: Path = _REPO_ROOT,
    idx_override: YAMLIndex | None = None,
):
    idx, stages_pre, stages_all, block_by_key = repo_cbts
    use_idx = idx_override if idx_override is not None else idx
    use_blocks = (
        {(b.yaml_stem, b.block_index): b for b in use_idx.blocks}
        if idx_override is not None
        else block_by_key
    )
    stages = stages_all if post_merge else stages_pre
    sel = cbts_main.Selector(stages)
    pr = PRInputs(
        changed_files=changed_files, diffs={f: "@@ -1 +1 @@\n-a\n+b\n" for f in changed_files}
    )
    res = sel.run(pr, cbts_main.build_rules(use_idx, stages, repo_root))
    kept_by_stage = {
        st: _kept_entries_for_stage(use_blocks, stages[st], res.block_filters)
        for st in sorted(res.affected_stages)
        if st in stages
    }
    return sel, pr, res, kept_by_stage


def _run_selector(repo_cbts, changed_files: list[str], *, post_merge: bool = False):
    _sel, _pr, res, kept_by_stage = _run_selector_with_sel(
        repo_cbts, changed_files, post_merge=post_merge
    )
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

    # `add_dependencies(packageLocationTest packageLocationProbeLib)` dlopen probe (`#71`)
    res_probe, kept_probe = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/common/packageLocationProbeLib.cpp"]
    )
    assert res_probe.scope == "cpptestsonly"
    assert res_probe.affected_stages == {"DGX_H100-CPP-1"}
    assert kept_probe["DGX_H100-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[common-90]"]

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

    # HALO-Q lives in sibling `unit_tests/kernels/moe/CMakeLists.txt` (not discovered by `kernels`
    # CTest directory scan), so it selects only the dedicated B200 wrapper (`#71`).
    res_halo, kept_halo = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/kernels/moe/moeRebalanceHaloQTest.cu"]
    )
    assert res_halo.scope == "cpptestsonly"
    assert res_halo.affected_stages == {"DGX_B200-CPP-1"}
    assert kept_halo["DGX_B200-CPP-1"] == [
        "cpp/test_unit_tests.py::test_haloq_planner_unit_tests[100]"
    ]


def test_cpp_tests_headers_and_cmake_degrade_to_all_wrappers(repo_cbts) -> None:
    """Headers, CMake scripts, and unowned TUs under `cpp/tests/` select all C++ wrappers."""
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
        "cpp/tests/unit_tests/multi_gpu/kernels/allReduce/moeAllReduceFusionTest.cu",
    ):
        res_hdr, _ = _run_selector(repo_cbts, [shared_path])
        assert res_hdr.scope == "cpptestsonly", shared_path
        assert expected_cpp_stages <= res_hdr.affected_stages, shared_path


def test_cpp_tests_shared_resources_force_baseline_fallback(repo_cbts) -> None:
    """LoRA weight generator and unmapped test resources force `scope=None` (`#36`)."""
    lora_gen = "cpp/tests/resources/scripts/generate_test_lora_weights.py"
    lora_cfg = "cpp/tests/resources/data/test_model_lora_config.json"
    cpp_src = "cpp/tests/unit_tests/common/stringUtilsTest.cpp"

    for changed in (
        [lora_gen],
        [lora_gen, cpp_src],
        [lora_cfg],
    ):
        sel, pr, res, _ = _run_selector_with_sel(repo_cbts, changed)
        assert res.scope is None, changed
        assert res.affected_stages == set(), changed
        assert res.reasons[-1] == {
            "source": "fallback",
            "reason": "forced_by_rules",
            "rules": ["cpp_tests"],
        }
        _residual, preflight_note = coverage_preflight(pr, sel.pairs, sel.handled)
        assert "a rule forced fallback" in preflight_note


def test_cpp_tests_dynamic_cmake_and_wrapper_mappings(repo_cbts, tmp_path: Path) -> None:
    """Verify dynamic CMake target/source & wrapper resolution from `repo_root` (`#71`)."""
    fake_repo = tmp_path / "repo"
    shutil.copytree(_REPO_ROOT / "cpp/tests", fake_repo / "cpp/tests")
    shutil.copytree(
        _REPO_ROOT / "tests/integration/defs/cpp",
        fake_repo / "tests/integration/defs/cpp",
    )
    test_db_copy = fake_repo / "tests/integration/test_lists/test-db"
    shutil.copytree(_REPO_ROOT / "tests/integration/test_lists/test-db", test_db_copy)

    # 1) Add a hypothetical second source to `fmhaHead104Test` in `kernels/CMakeLists.txt`
    kernels_cm = fake_repo / "cpp/tests/unit_tests/kernels/CMakeLists.txt"
    kernels_cm.write_text(
        kernels_cm.read_text(encoding="utf-8").replace(
            "SOURCES\n  fmhaHead104Test.cpp",
            "SOURCES\n  fmhaHead104Test.cpp\n  fmhaHead104SecondSource.cpp",
        ),
        encoding="utf-8",
    )
    idx_mod = YAMLIndex.load(test_db_copy)
    _sel, _pr, res_fmha2, kept_fmha2 = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/kernels/fmhaHead104SecondSource.cpp"],
        repo_root=fake_repo,
        idx_override=idx_mod,
    )
    assert res_fmha2.scope == "cpptestsonly"
    assert res_fmha2.affected_stages == {"DGX_H100-CPP-1", "DGX_B200-CPP-1", "RTX5090-CPP-1"}
    assert kept_fmha2["DGX_H100-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[kernels-90]"]
    assert kept_fmha2["DGX_B200-CPP-1"] == [
        "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[100]"
    ]
    assert kept_fmha2["RTX5090-CPP-1"] == [
        "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"
    ]

    _sel_pm, _pr_pm, res_fmha2_pm, _ = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/kernels/fmhaHead104SecondSource.cpp"],
        post_merge=True,
        repo_root=fake_repo,
        idx_override=idx_mod,
    )
    assert res_fmha2_pm.affected_stages == {
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
        "A30-CPP-Post-Merge-1",
        "A30-CPP-Post-Merge-2",
    }

    # 2) Rename `test_nccl_utils` -> `test_nccl_comm_renamed` in pytest, build_targets, and YAML
    for fpath in (
        fake_repo / "tests/integration/defs/cpp/test_multi_gpu.py",
        fake_repo / "tests/integration/defs/cpp/build_targets.py",
        test_db_copy / "l0_dgx_h100.yml",
    ):
        fpath.write_text(
            fpath.read_text(encoding="utf-8").replace("test_nccl_utils", "test_nccl_comm_renamed"),
            encoding="utf-8",
        )
    idx_renamed = YAMLIndex.load(test_db_copy)
    _sel_n, _pr_n, res_nccl, kept_nccl = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/ncclUtilsTest.cpp"],
        repo_root=fake_repo,
        idx_override=idx_renamed,
    )
    assert res_nccl.scope == "cpptestsonly"
    assert res_nccl.affected_stages == {"DGX_H100-4_GPUs-CPP-1"}
    assert kept_nccl["DGX_H100-4_GPUs-CPP-1"] == [
        "cpp/test_multi_gpu.py::test_nccl_comm_renamed[2proc-90]"
    ]

    # 3) If YAML alone drops/renames the wrapper without matching Python mapping, degrade to all `cpp`
    dgx_yml = test_db_copy / "l0_dgx_h100.yml"
    dgx_yml.write_text(
        dgx_yml.read_text(encoding="utf-8").replace(
            "test_nccl_comm_renamed", "test_unmapped_nccl_entry"
        ),
        encoding="utf-8",
    )
    idx_mismatch = YAMLIndex.load(test_db_copy)
    _sel_m, _pr_m, res_mismatch, _ = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/ncclUtilsTest.cpp"],
        repo_root=fake_repo,
        idx_override=idx_mismatch,
    )
    assert res_mismatch.scope == "cpptestsonly"
    assert {
        "A30-CPP-1",
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
        "DGX_H100-4_GPUs-CPP-1",
    } <= res_mismatch.affected_stages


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
