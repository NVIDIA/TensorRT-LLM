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
"""Unit tests for pre-merge mechanical native file selector (`file-v1`)."""

from __future__ import annotations

import difflib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage
from cbts.command.coverage.collection.pystart_report import flatten_native_portals_into_sqlite
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB
from cbts.coverage.tier import apply_coverage_tier
from cbts.rules.base import PRInputs

pytestmark = pytest.mark.cpu_only


def _unified_diff(path: str, pre: str, post: str) -> str:
    return "".join(
        difflib.unified_diff(
            pre.splitlines(keepends=True),
            post.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _build_file_v1_db(tmp_path: Path) -> Path:
    leaf = tmp_path / ".cbtscov.L0_GPU.leaf.sqlite"
    write_leaf_database(
        str(leaf),
        stage="L0_GPU",
        process_uid="L0_GPU/p1",
        touches={
            "unittest/test_kda.py": {
                ("tensorrt_llm/py_entry.py", "run_kda"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"),
            },
            "unittest/test_lora.py": {
                ("tensorrt_llm/py_entry.py", "run_lora"),
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"),
            },
            "unittest/test_qwen_mv2.py": {
                ("tensorrt_llm/py_entry.py", "run_qwen"),
                (NATIVE_PORTAL_SENTINEL, "torch_op:mv2_qwen::qwen_attn"),
            },
        },
        outcomes={
            "unittest/test_kda.py": "passed",
            "unittest/test_lora.py": "passed",
            "unittest/test_qwen_mv2.py": "passed",
        },
        taints=set(),
    )
    merged = tmp_path / "cbts_touchmap.sqlite"
    con = merge_databases([str(leaf)], str(merged))
    graph = NativeBuildGraph(
        known_files={
            "cpp/tensorrt_llm/kernels/kdaDecode.cu",
            "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
            "cpp/tensorrt_llm/runtime/loraCache.cpp",
            "cpp/tensorrt_llm/common/dlopenBoot.cpp",
            "cpp/tensorrt_llm/kernels/zeroTouch.cu",
            "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu",
        },
        object_files={
            "kda.o": {
                "cpp/tensorrt_llm/kernels/kdaDecode.cu",
                "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
            },
            "lora.o": {"cpp/tensorrt_llm/runtime/loraCache.cpp"},
            "boot.o": {"cpp/tensorrt_llm/common/dlopenBoot.cpp"},
            "zero.o": {"cpp/tensorrt_llm/kernels/zeroTouch.cu"},
            "mv2_qwen.o": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu"},
        },
        portal_to_objects={
            "cuda_kernel:kda_decode": {"kda.o"},
            "op_name:trtllm::lora_op": {"lora.o"},
            "op_name:mv2_qwen::qwen_attn": {"mv2_qwen.o"},
        },
        file_target_cones={
            "cpp/tensorrt_llm/kernels/kdaDecode.cu": (("kda_src",), ("kda_src", "th_common")),
            "cpp/include/tensorrt_llm/kernels/kdaCommon.h": (
                ("kda_src",),
                ("kda_src", "th_common"),
            ),
            "cpp/tensorrt_llm/runtime/loraCache.cpp": (("lora_src",), ("lora_src",)),
            "cpp/tensorrt_llm/common/dlopenBoot.cpp": (("common_src",), ("common_src",)),
            "cpp/tensorrt_llm/kernels/zeroTouch.cu": (("zero_src",), ("zero_src",)),
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/common/dlopenBoot.cpp"},
        mv2_family_files={
            "qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu"}
        },
    )
    flatten_native_portals_into_sqlite(con, graph)
    con.close()
    return merged


def test_native_file_selector_narrowing_and_five_fail_closed_gates(tmp_path: Path) -> None:
    db_path = _build_file_v1_db(tmp_path)
    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    boot_rel = "cpp/tensorrt_llm/common/dlopenBoot.cpp"
    zero_rel = "cpp/tensorrt_llm/kernels/zeroTouch.cu"
    mv2_new_rel = "tensorrt_llm/_torch/_experimental/modeling_v2/models/qwen/csrc/new_kernel.cu"

    for rel in (kda_rel, hdr_rel, boot_rel, zero_rel, mv2_new_rel):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)

    # 1. Default `native_mode="off"` declines non-Python files cleanly
    pre_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
    post_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 2;\n}\n'
    (repo / kda_rel).write_text(post_kda, encoding="utf-8")
    kda_diff = _unified_diff(kda_rel, pre_kda, post_kda)

    with TouchDB.open(db_path) as db:
        sel_off = CoverageSelector(db, repo, min_funcs=1, native_mode="off")
        res_off = sel_off.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_off.ok
        assert "non-Python residual file" in res_off.reason

        # 2. `native_mode="enabled"` narrows `kdaDecode.cu` -> impacts ONLY `test_kda.py`
        sel_on = CoverageSelector(db, repo, min_funcs=1, native_mode="enabled")
        res_kda = sel_on.decide([kda_rel], {kda_rel: kda_diff})
        assert res_kda.ok, res_kda.reason
        assert res_kda.impacted == {"L0_GPU": {"unittest/test_kda.py"}}
        assert res_kda.skippable == {
            "L0_GPU": {"unittest/test_lora.py", "unittest/test_qwen_mv2.py"}
        }

        # 3. Header `constexpr` multi-init (`C62`), `#define` macro (`C63/C64`), and `using` alias (`C65`)
        #    all narrow cleanly through `ninja -t deps` header file-v1 mapping!
        pre_hdr = (
            "constexpr int kAlpha = 1, kBeta = 2;\n"
            "#define CALL_K(v) kda_step(v)\n"
            "using ValAlias = int;\n"
        )
        post_hdr = (
            "constexpr int kAlpha = 1, kBeta = 99;\n"
            "#define CALL_K(v) kda_step((v) + 1)\n"
            "using ValAlias = int;\n"
        )
        (repo / hdr_rel).write_text(post_hdr, encoding="utf-8")
        res_hdr = sel_on.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, pre_hdr, post_hdr)})
        assert res_hdr.ok, res_hdr.reason
        assert res_hdr.impacted == {"L0_GPU": {"unittest/test_kda.py"}}

        # 4. Gate 1: untracked/new/CMake file -> fail-closed decline
        res_cmake = sel_on.decide(["cpp/CMakeLists.txt"], {"cpp/CMakeLists.txt": kda_diff})
        assert not res_cmake.ok and "native_untracked_or_build_file" in res_cmake.reason

        # 5. Gate 1b: Post-Merge `.init_array` `dlopen` constructor file (`C58` body-only edit!) -> decline
        pre_b = "int boot() {\n    return 1;\n}\n"
        post_b = "int boot() {\n    return 2;\n}\n"
        (repo / boot_rel).write_text(post_b, encoding="utf-8")
        res_boot = sel_on.decide([boot_rel], {boot_rel: _unified_diff(boot_rel, pre_b, post_b)})
        assert not res_boot.ok and "native_dlopen_initializer" in res_boot.reason

        # 6. Gate 2: external/unknown `#include <cmath>` declines, whereas known `dlopen`-clean
        #    repository `#include` degrades to `TU ∪ Header` box, and TU-local `#undef` + default
        #    parameter `= 0` inside function headers narrow cleanly!
        post_inc_ext = '#include "kdaCommon.h"\n#include <cmath>\nint kda_step(int x) {\n    return x + 1;\n}\n'
        (repo / kda_rel).write_text(post_inc_ext, encoding="utf-8")
        res_inc = sel_on.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, post_inc_ext)})
        assert not res_inc.ok and "native_include_topology_changed" in res_inc.reason

        lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
        (repo / lora_rel).parent.mkdir(parents=True, exist_ok=True)
        pre_lora = "int lora_op(int x, int mode = 0) {\n    return x + mode;\n}\n"
        post_lora = (
            '#include "tensorrt_llm/kernels/kdaCommon.h"\n'
            "#define TMP_M 1\n"
            "int lora_op(int x, int mode = 0) {\n"
            "    bool const ok = (x == 1);\n"
            "    return ok ? (x + mode) : 0;\n"
            "}\n"
            "#undef TMP_M\n"
        )
        (repo / lora_rel).write_text(post_lora, encoding="utf-8")
        res_deg = sel_on.decide(
            [lora_rel], {lora_rel: _unified_diff(lora_rel, pre_lora, post_lora)}
        )
        assert res_deg.ok, res_deg.reason
        assert res_deg.impacted == {"L0_GPU": {"unittest/test_lora.py", "unittest/test_kda.py"}}

        # 7. Gate 2b: unbalanced `u8R"delim({)delim"` / `#if/#else` braces (`C07`, `C12`) -> decline
        post_unbal = (
            '#include "kdaCommon.h"\n#if 1\nint kda_step(int x) {\n'
            "#else\nint kda_step(int x) {{\n#endif\n    return x;\n}\n"
        )
        (repo / kda_rel).write_text(post_unbal, encoding="utf-8")
        res_unbal = sel_on.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, post_unbal)})
        assert not res_unbal.ok and "native_unparsable" in res_unbal.reason

        # 8. Gate 3: `TORCH_LIBRARY` / `NB_MODULE` edit (`C19/C20`) and top-level dynamic vars
        for unsafe_post in (
            (
                '#include "kdaCommon.h"\nNB_MODULE(_b, m) {\n    reg_b(m);\n}\n'
                "int kda_step(int x) {\n    return x + 1;\n}\n"
            ),
            (
                '#include "kdaCommon.h"\nstatic int g_dyn =\n    kda_step(1);\n'
                "int kda_step(int x) {\n    return x + 1;\n}\n"
            ),
            (
                '#include "kdaCommon.h"\nstruct Boot { Boot(); };\nstatic Boot g_boot;\n'
                "int kda_step(int x) {\n    return x + 1;\n}\n"
            ),
        ):
            (repo / kda_rel).write_text(unsafe_post, encoding="utf-8")
            res_u = sel_on.decide(
                [kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, unsafe_post)}
            )
            assert not res_u.ok and "native_binding_or_ctor_changed" in res_u.reason

        # 9. Gate 4: `db_commit..merge_base` target-cone drift:
        #    Sibling `loraCache.cpp` drift is allowed; same-cone `kdaCommon.h` drift declines!
        (repo / kda_rel).write_text(post_kda, encoding="utf-8")
        sel_sib_drift = CoverageSelector(
            db,
            repo,
            min_funcs=1,
            native_mode="enabled",
            drift_changed_files={"cpp/tensorrt_llm/runtime/loraCache.cpp"},
        )
        assert sel_sib_drift.decide([kda_rel], {kda_rel: kda_diff}).ok

        sel_cone_drift = CoverageSelector(
            db,
            repo,
            min_funcs=1,
            native_mode="enabled",
            drift_changed_files={hdr_rel},
        )
        res_drift = sel_cone_drift.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_drift.ok and "native_db_drift_conflict" in res_drift.reason

        # 10. Gate 5: 0-row native file -> fail-closed decline
        (repo / zero_rel).write_text(post_kda, encoding="utf-8")
        res_zero = sel_on.decide([zero_rel], {zero_rel: _unified_diff(zero_rel, pre_kda, post_kda)})
        assert not res_zero.ok and "native_zero_recorded_tests" in res_zero.reason

        # 11. Physical Box 3: isolated `modeling_v2` `csrc/` (including `_experimental/modeling_v2/`
        #     and brand-new `.cu` files!) degrades to `tests_touching_mv2_family("qwen")`!
        res_mv2 = sel_on.decide([mv2_new_rel], {mv2_new_rel: ""})
        assert res_mv2.ok, res_mv2.reason
        assert res_mv2.impacted == {"L0_GPU": {"unittest/test_qwen_mv2.py"}}


def test_list_needed_diffs_includes_native_only_when_enabled() -> None:
    cbts_root = Path(__file__).resolve().parents[4] / "jenkins" / "scripts" / "cbts"
    env = {"PYTHONPATH": str(cbts_root)}
    off_out = subprocess.run(
        [sys.executable, "-m", "cbts.command", "main", "--list-needed-diffs"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.splitlines()
    assert "**/*.cu" not in off_out

    on_out = subprocess.run(
        [
            sys.executable,
            "-m",
            "cbts.command",
            "main",
            "--list-needed-diffs",
            "--native-mode",
            "enabled",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.splitlines()
    assert "**/*.cu" in on_out
    assert "**/*.cpp" in on_out
    assert "**/*.h" in on_out


def test_cpu_missing_arch_guard_and_gpu_independence_with_cautious_fusion(tmp_path: Path) -> None:
    """Verify CPU arch-missing protection + GPU per-SM independence + shared-block & probe guards."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()

    k_sm90 = "test_unittests.py::test_unittests_v2[unittest/t_sm90.py]"
    k_sm100 = "test_unittests.py::test_unittests_v2[unittest/t_sm100.py]"

    # H100 (SM90, x86): runs `t_sm90` (launches `sm90_k`) and `t_sm100` (fallback, does NOT launch `sm100_k`)
    write_leaf_database(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={
            k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
            k_sm100: {*filler},
        },
        outcomes={k_sm90: "passed", k_sm100: "passed"},
    )
    # B200 (SM100, x86): `t_sm100` DOES launch `sm100_k`, `t_sm90` does not
    write_leaf_database(
        str(cov_dir / ".cbtscov.b200.sqlite"),
        stage="DGX_B200-PyTorch-1",
        process_uid="b200/p1",
        touches={
            k_sm90: {*filler},
            k_sm100: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm100_k"), *filler},
        },
        outcomes={k_sm90: "passed", k_sm100: "passed"},
    )
    # A10 (SM86, x86): Python PY_START ran, but native probe failed (`0` `<native>` rows!)
    write_leaf_database(
        str(cov_dir / ".cbtscov.a10_no_native.sqlite"),
        stage="A10-PyTorch-1",
        process_uid="a10/p1",
        touches={k_sm100: {*filler}},
        outcomes={k_sm100: "passed"},
    )
    # GH200 (SM90, sbsa/aarch64): ran `t_sm90`
    write_leaf_database(
        str(cov_dir / ".cbtscov.gh200.sqlite"),
        stage="GH200-PyTorch-1",
        process_uid="gh200/p1",
        touches={
            k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
            k_sm100: {*filler},
        },
        outcomes={k_sm90: "passed", k_sm100: "passed"},
    )

    # Case A: TouchDB built ONLY with `x86_64` build graph (`aarch64` missing!)
    merged_x86_only = tmp_path / "x86_only.sqlite"
    con = merge_databases([str(p) for p in sorted(cov_dir.glob("*.sqlite"))], str(merged_x86_only))
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/sm90.cu", "cpp/tensorrt_llm/kernels/sm100.cu"},
        object_files={
            "sm90.o": {"cpp/tensorrt_llm/kernels/sm90.cu"},
            "sm100.o": {"cpp/tensorrt_llm/kernels/sm100.cu"},
        },
        portal_to_objects={
            "cuda_kernel:sm90_k": {"sm90.o"},
            "cuda_kernel:sm100_k": {"sm100.o"},
        },
    )
    flatten_native_portals_into_sqlite(con, g_x86)
    con.close()

    repo = tmp_path / "repo"
    sm100_rel = "cpp/tensorrt_llm/kernels/sm100.cu"
    (repo / sm100_rel).parent.mkdir(parents=True, exist_ok=True)
    pre_cu = "void run_sm100() {\n    int a = 1;\n}\n"
    post_cu = "void run_sm100() {\n    int a = 2;\n}\n"
    (repo / sm100_rel).write_text(post_cu, encoding="utf-8")
    diff_cu = _unified_diff(sm100_rel, pre_cu, post_cu)

    stages = {
        "DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "h100_yml", "x86", 1, 1),
        "DGX_B200-PyTorch-1": Stage("DGX_B200-PyTorch-1", "b200_yml", "x86", 1, 1),
        "A10-PyTorch-1": Stage("A10-PyTorch-1", "a10_yml", "x86", 1, 1),
        "GH200-PyTorch-1": Stage("GH200-PyTorch-1", "gh200_yml", "sbsa", 1, 1),
        # Also include a shared YAML block served by BOTH H100 and B200 (`shared_yml`)
        "DGX_H100-PyTorch-2": Stage("DGX_H100-PyTorch-2", "shared_yml", "x86", 1, 1),
        "DGX_B200-PyTorch-2": Stage("DGX_B200-PyTorch-2", "shared_yml", "x86", 1, 1),
    }
    yaml_index = SimpleNamespace(
        blocks=[
            Block("h100_yml", 0, {}, ["unittest/t_sm90.py", "unittest/t_sm100.py"]),
            Block("b200_yml", 0, {}, ["unittest/t_sm90.py", "unittest/t_sm100.py"]),
            Block("a10_yml", 0, {}, ["unittest/t_sm100.py"]),
            Block("gh200_yml", 0, {}, ["unittest/t_sm90.py", "unittest/t_sm100.py"]),
            Block("shared_yml", 0, {}, ["unittest/t_sm90.py", "unittest/t_sm100.py"]),
        ]
    )
    pr = PRInputs(
        changed_files=[sm100_rel], diffs={sm100_rel: diff_cu}, raw_diffs={sm100_rel: diff_cu}
    )

    with TouchDB.open(merged_x86_only) as db:
        res_tier, _note = apply_coverage_tier(
            pr, [], set(), stages, yaml_index, repo, db, native_mode="enabled"
        )
        assert res_tier is not None
        # 1) GPU independence: on dedicated blocks, H100 skips BOTH (`sm100.cu` untouched on H100!),
        #    while B200 keeps `t_sm100.py` and skips ONLY `t_sm90.py`!
        assert res_tier.removed.get(("h100_yml", 0)) == {
            "unittest/t_sm90.py",
            "unittest/t_sm100.py",
        }
        assert res_tier.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}
        # 2) Cautious shared-block union: `shared_yml` (served by H100 + B200) keeps `t_sm100.py`
        #    because B200 needs it, removing ONLY `t_sm90.py`!
        assert res_tier.removed.get(("shared_yml", 0)) == {"unittest/t_sm90.py"}
        # 3) Cautious GPU probe-health guard: A10 had 0 `<native>` rows -> NOT pruned!
        assert ("a10_yml", 0) not in res_tier.removed
        # 4) CPU missing-arch guard: GH200 (`sbsa`) is NOT pruned when only `x86_64` graph was fused!
        assert ("gh200_yml", 0) not in res_tier.removed

    # Case B: When BOTH `x86_64` and `aarch64` build graphs are fused, GH200 (`sbsa`) narrows too!
    merged_both = tmp_path / "both_archs.sqlite"
    con2 = merge_databases([str(p) for p in sorted(cov_dir.glob("*.sqlite"))], str(merged_both))
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/tensorrt_llm/kernels/sm90.cu", "cpp/tensorrt_llm/kernels/sm100.cu"},
        object_files={
            "sm90.o": {"cpp/tensorrt_llm/kernels/sm90.cu"},
            "sm100.o": {"cpp/tensorrt_llm/kernels/sm100.cu"},
        },
        portal_to_objects={
            "cuda_kernel:sm90_k": {"sm90.o"},
            "cuda_kernel:sm100_k": {"sm100.o"},
        },
    )
    flatten_native_portals_into_sqlite(con2, NativeBuildGraph.merge([g_x86, g_arm]))
    con2.close()

    with TouchDB.open(merged_both) as db2:
        res_both, _ = apply_coverage_tier(
            pr, [], set(), stages, yaml_index, repo, db2, native_mode="enabled"
        )
        assert res_both is not None
        assert res_both.removed.get(("gh200_yml", 0)) == {
            "unittest/t_sm90.py",
            "unittest/t_sm100.py",
        }
        assert "GH200-PyTorch-1" in res_both.dropped


def test_whitebox_adversarial_defenses_and_cpp_wrapper_retention(tmp_path: Path) -> None:
    """Verify closures for all 5 white-box security audit findings and `backtraceGraph` drift."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    k_kda = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
    k_lora = "test_unittests.py::test_unittests_v2[unittest/test_lora.py]"
    k_cpp_wrap = "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"

    write_leaf_database(
        str(cov_dir / ".cbtscov.gpu.sqlite"),
        stage="RTX5090-PyTorch-1",
        process_uid="rtx/p1",
        touches={
            k_kda: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            k_lora: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"), *filler},
            # Pure-C++ GoogleTest wrapper with >30 Python wrapper functions and 0 Python-side `<native>` rows!
            k_cpp_wrap: {*filler},
        },
        outcomes={k_kda: "passed", k_lora: "passed", k_cpp_wrap: "passed"},
    )
    merged = tmp_path / "wb_touchmap.sqlite"
    con = merge_databases([str(cov_dir / ".cbtscov.gpu.sqlite")], str(merged))
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/kernels/kdaDecode.cu",
            "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
            "cpp/include/dir_clean/dup_cfg.h",
            "cpp/tensorrt_llm/private_dir/dup_cfg.h",
            "cpp/tensorrt_llm/runtime/loraCache.cpp",
        },
        object_files={
            "kda.o": {
                "cpp/tensorrt_llm/kernels/kdaDecode.cu",
                "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
            },
            "lora.o": {
                "cpp/tensorrt_llm/runtime/loraCache.cpp",
                "cpp/include/dir_clean/dup_cfg.h",
            },
            "dirty.o": {"cpp/tensorrt_llm/private_dir/dup_cfg.h"},
        },
        portal_to_objects={
            "cuda_kernel:kda_decode": {"kda.o"},
            "op_name:trtllm::lora_op": {"lora.o"},
        },
        file_target_cones={
            "cpp/tensorrt_llm/kernels/kdaDecode.cu": (("kda_src",), ("kda_src", "th_common")),
            "cpp/tensorrt_llm/kernels/CMakeLists.txt": (("kda_src",), ("kda_src", "th_common")),
            "cpp/tensorrt_llm/flash_mla/CMakeLists.txt": (("flash_mla",), ("flash_mla",)),
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/private_dir/dup_cfg.h"},
        weak_hook_symbols={"custom_weak_hook"},
    )
    flatten_native_portals_into_sqlite(con, graph)
    con.close()

    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    (repo / kda_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / hdr_rel).parent.mkdir(parents=True, exist_ok=True)
    pre_kda = "int kda_step(int x) {\n    return x + 1;\n}\n"

    with TouchDB.open(merged) as db:
        sel = CoverageSelector(db, repo, native_mode="enabled")

        # 1) Vulnerability 1: C++17 `struct { static inline int s = ...; };` & bare macro calls MUST decline,
        #    while `struct { static constexpr int kTile = 64; int member = 0; };` narrows cleanly!
        safe_struct = (
            "struct TileCfg {\n    static constexpr int kTile = 64;\n    int pad = 0;\n    TileCfg(int p);\n};\n"
            "int kda_step(int x) {\n    return x + TileCfg::kTile;\n}\n"
        )
        (repo / kda_rel).write_text(safe_struct, encoding="utf-8")
        assert sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, safe_struct)}).ok

        for attack_src in (
            (
                "struct Evil {\n    static inline int s_boot = kda_step(1);\n};\n"
                "int kda_step(int x) {\n    return x + 1;\n}\n"
            ),
            (
                "struct AutoBoot { AutoBoot(); };\n"
                "struct Evil {\n    inline static AutoBoot s_b;\n};\n"
                "int kda_step(int x) {\n    return x + 1;\n}\n"
            ),
            "CUSTOM_OP_REGISTER(kda_step);\nint kda_step(int x) {\n    return x + 1;\n}\n",
            "namespace sub {\nCUSTOM_NO_SEMI_INIT(kda_step)\n}\nint kda_step(int x) {\n    return x + 1;\n}\n",
        ):
            (repo / kda_rel).write_text(attack_src, encoding="utf-8")
            r_att = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, attack_src)})
            assert not r_att.ok and "native_binding_or_ctor_changed" in r_att.reason

        # 2) Vulnerability 4A: Header adding `#define ENABLE_EXP 1` or flipping `#define FLAG 0` -> `1` MUST decline
        pre_h = "#define FLAG 0\ninline int h_fn(int x) {\n    return x;\n}\n"
        post_h_flip = "#define FLAG 1\ninline int h_fn(int x) {\n    return x;\n}\n"
        (repo / hdr_rel).write_text(post_h_flip, encoding="utf-8")
        r_hflip = sel.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, pre_h, post_h_flip)})
        assert not r_hflip.ok and "native_preprocessor_changed" in r_hflip.reason

        # 3) Vulnerability 4B: Homonymous `#include "dup_cfg.h"` where `cpp/include/dir_clean/dup_cfg.h` is clean
        #    but `cpp/tensorrt_llm/private_dir/dup_cfg.h` is `dlopen`-dirty MUST decline (no prefix shadowing)!
        post_shadow = '#include "dup_cfg.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
        (repo / kda_rel).write_text(post_shadow, encoding="utf-8")
        r_shad = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, post_shadow)})
        assert not r_shad.ok and "native_include_topology_changed" in r_shad.reason

        # 4) Vulnerability 4C: Overriding a non-COMDAT `STB_WEAK` hook symbol (`custom_weak_hook`) MUST decline!
        post_weak = (
            "int custom_weak_hook(int v) {\n    return v + 99;\n}\n"
            "int kda_step(int x) {\n    return x + 1;\n}\n"
        )
        (repo / kda_rel).write_text(post_weak, encoding="utf-8")
        r_weak = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, post_weak)})
        assert not r_weak.ok and "weak_symbol_override:custom_weak_hook" in r_weak.reason

        # 5) `backtraceGraph` unrelated CMake drift (`flash_mla/CMakeLists.txt`) narrows cleanly,
        #    while parent `cpp/CMakeLists.txt` drift declines!
        post_clean = "int kda_step(int x) {\n    return x + 5;\n}\n"
        (repo / kda_rel).write_text(post_clean, encoding="utf-8")
        clean_diff = _unified_diff(kda_rel, pre_kda, post_clean)
        sel_unrel_cm = CoverageSelector(
            db,
            repo,
            native_mode="enabled",
            drift_changed_files={"cpp/tensorrt_llm/flash_mla/CMakeLists.txt"},
        )
        assert sel_unrel_cm.decide([kda_rel], {kda_rel: clean_diff}).ok
        sel_root_cm = CoverageSelector(
            db,
            repo,
            native_mode="enabled",
            drift_changed_files={"cpp/CMakeLists.txt"},
        )
        assert not sel_root_cm.decide([kda_rel], {kda_rel: clean_diff}).ok

        # 6) Vulnerability 2 Pre-Merge guard: `cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]`
        #    inside an instrumented PyTorch stage is NEVER skipped when C++ product code changes!
        stages = {"RTX5090-PyTorch-1": Stage("RTX5090-PyTorch-1", "rtx_yml", "x86", 1, 1)}
        yaml_index = SimpleNamespace(
            blocks=[
                Block(
                    "rtx_yml", 0, {}, ["unittest/test_kda.py", "unittest/test_lora.py", k_cpp_wrap]
                )
            ]
        )
        pr = PRInputs(
            changed_files=[kda_rel], diffs={kda_rel: clean_diff}, raw_diffs={kda_rel: clean_diff}
        )
        res_tier, _ = apply_coverage_tier(
            pr, [], set(), stages, yaml_index, repo, db, native_mode="enabled"
        )
        assert res_tier is not None
        # `unittest/test_lora.py` is safely skipped, while `unittest/test_kda.py` AND `k_cpp_wrap` stay!
        assert res_tier.removed.get(("rtx_yml", 0)) == {"unittest/test_lora.py"}


def test_closed_world_cpp_grammar_and_shard_health_and_shallow_drift(tmp_path: Path) -> None:
    """Verify closed-world C++20/CUDA grammar, per-shard GPU probe guard, and fail-closed drift."""
    from cbts.command import main as cbts_main

    # 1) Fail-closed `_resolve_drift_files` when non-zero drift cannot be verified locally
    shallow = tmp_path / "shallow"
    shallow.mkdir()
    assert (
        cbts_main._resolve_drift_files(
            shallow,
            {"commit": "1111111", "base_commit": "2222222", "drift": 9},
            "1111111",
        )
        is None
    )
    assert cbts_main._resolve_drift_files(shallow, {}, "1111111") is None
    assert cbts_main._resolve_drift_files(shallow, {"drift": 0}, "1111111") == set()

    # 2) Per-shard GPU probe health: if shard `-2` of `A10-PyTorch` has 0 `<native>` rows, the whole
    #    `A10-PyTorch` stage family is excluded from native pruning!
    s1 = tmp_path / "s1.sqlite"
    s2 = tmp_path / "s2.sqlite"
    merged = tmp_path / "merged.sqlite"
    filler = {(f"tensorrt_llm/f{i}.py", f"fn{i}") for i in range(35)}
    write_leaf_database(
        str(s1),
        stage="A10-PyTorch-1",
        process_uid="s1/p",
        touches={"t1.py::test_1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"), *filler}},
        outcomes={"t1.py::test_1": "passed"},
    )
    write_leaf_database(
        str(s2),
        stage="A10-PyTorch-2",
        process_uid="s2/p",
        touches={"t2.py::test_2": {*filler}},
        outcomes={"t2.py::test_2": "passed"},
    )
    con = merge_databases([str(s1), str(s2)], str(merged))
    cu_rel = "cpp/tensorrt_llm/kernels/k1.cu"
    g = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={cu_rel},
        object_files={"k1.o": {cu_rel}},
        portal_to_objects={"cuda_kernel:k1": {"k1.o"}},
    )
    flatten_native_portals_into_sqlite(con, g)
    con.close()

    repo = tmp_path / "repo"
    (repo / cu_rel).parent.mkdir(parents=True, exist_ok=True)
    pre_cu = (
        "TRTLLM_NAMESPACE_BEGIN\nnamespace kernels {\n"
        "int run_k(int x) {\n    return x;\n}\n}\nTRTLLM_NAMESPACE_END\n"
    )
    with TouchDB.open(merged) as db:
        assert "A10-PyTorch" not in db.native_covered_stage_families()
        sel = CoverageSelector(db, repo, native_mode="enabled")

        # Positive closed-world C++/CUDA constructs (launch_bounds, alignas, explicit function template inst, PTX asm)
        pos_cu = (
            "TRTLLM_NAMESPACE_BEGIN\nnamespace kernels {\n"
            "struct Shared { alignas(16) float buf[4]; };\n"
            "template <typename T, int N = 4>\n"
            "__global__ void __launch_bounds__(N * sizeof(T), 1) kern(T* p) {\n"
            '    asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(*p) : "l"(p));\n'
            "}\n"
            "template __global__ void kern<int, 4>(int*);\n"
            "int run_k(int x) {\n    return x + 1;\n}\n}\nTRTLLM_NAMESPACE_END\n"
        )
        (repo / cu_rel).write_text(pos_cu, encoding="utf-8")
        assert sel.decide([cu_rel], {cu_rel: _unified_diff(cu_rel, pre_cu, pos_cu)}).ok

        # Negative closed-world constructs MUST all decline fail-closed!
        for bad_snippet in (
            "static int g_brace{run_k(1)};\n",
            "static int g_iife = []() { if constexpr (true) return run_k(1); }();\n",
            "constinit int g_cinit = 0;\n",
            "struct Boot { Boot(int); }; static Boot g_mvp(kSeed);\n",
            '_Pragma("weak run_k")\n',
            "[[__gnu__::__constructor__]] void sneaky_boot() {}\n",
            'void f() { __asm__(".pushsection .init_array; .popsection"); }\n',
            'PASTE2(TORCH_LIBRARY_, FRAGMENT)(trtllm, m) { m.def("x", &run_k); }\n',
        ):
            bad_cu = pre_cu + bad_snippet
            (repo / cu_rel).write_text(bad_cu, encoding="utf-8")
            dec = sel.decide([cu_rel], {cu_rel: _unified_diff(cu_rel, pre_cu, bad_cu)})
            assert not dec.ok, f"Expected decline for: {bad_snippet!r}"


def test_groovy_pipeline_native_wiring() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[4]
    mr_groovy = (repo_root / "jenkins" / "L0_MergeRequest.groovy").read_text(encoding="utf-8")
    assert re.search(r'@Field\s*\n\s*def\s+CBTS_NATIVE_MODE\s*=\s*"off"', mr_groovy)
    assert "--list-needed-diffs${nativeArgs}" in mr_groovy
    assert "python3 -m cbts.command main cbts_input.json${nativeArgs}" in mr_groovy
    assert "def fetchNativeBuildGraphs(List<String> archs, String destDir)" in mr_groovy
    assert 'fetchNativeBuildGraphs([earlyGraphArch], "cov")' in mr_groovy
    assert 'fetchNativeBuildGraphs(["x86_64", "aarch64"], "cov")' in mr_groovy
    assert not any(
        "fetch_build_artifact.sh" in ln for ln in mr_groovy.splitlines() if "|| true" in ln
    )

    build_groovy = (repo_root / "jenkins" / "Build.groovy").read_text(encoding="utf-8")
    assert "native_build_graph_${cbtsGraphArch}.json.gz" in build_groovy
    assert "TensorRT-LLM-GH200.tar.gz" in build_groovy
    assert 'UPLOAD_PATH.contains("L0_PostMerge")' in build_groovy
    assert (
        'artifacts["cbts-coverage/native_build_graph_${cbtsGraphArch}.json.gz"] = cbtsGraphOut'
        in build_groovy
    )
    assert "uploadArtifacts(\n                cbtsGraphOut" not in build_groovy

    test_groovy = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")
    assert "libcbts_cuda_hook.so" in test_groovy
    assert "CBTS_TORCH_DISPATCH_SO=" in test_groovy
    assert "build_torch_dispatch_hook" in test_groovy
    assert "if (fileExists(cbtsCudaHookSo))" in test_groovy

    slurm_run = (repo_root / "jenkins" / "scripts" / "slurm_run.sh").read_text(encoding="utf-8")
    assert "build_cuda_preload_hook" in slurm_run
    assert "build_torch_dispatch_hook" in slurm_run
    assert "[ -f /tmp/cbts_native/libcbts_cuda_hook.so ]" in slurm_run

    make_cov = (
        repo_root
        / "jenkins"
        / "scripts"
        / "cbts"
        / "cbts"
        / "coverage"
        / "collection"
        / "make_coveragerc.sh"
    ).read_text(encoding="utf-8")
    assert "build_torch_dispatch_hook" in make_cov
