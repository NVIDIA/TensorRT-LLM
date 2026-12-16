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
"""Unit tests for pre-merge mechanical native file selector (`file-v1`), Tier-2 guards, and CLI."""

from __future__ import annotations

import difflib
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage
from cbts.command import dryrun as cbts_dryrun
from cbts.command import main as cbts_main
from cbts.command.coverage.collection.pystart_report import flatten_native_portals_into_sqlite
from cbts.command.coverage.selection import artifact as cbts_artifact
from cbts.command.coverage.selection import explain as cbts_explain
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB
from cbts.coverage.tier import apply_coverage_tier
from cbts.rules.base import PRInputs

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _enable_sqlite_uri_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow `ATTACH DATABASE 'file:///...'` on SQLite builds compiled without `SQLITE_USE_URI`."""
    orig_connect = sqlite3.connect

    def _connect(database, *args, **kwargs):
        if "uri" not in kwargs:
            kwargs["uri"] = True
        return orig_connect(str(database), *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _connect)


def _unified_diff(path: str, pre: str, post: str) -> str:
    return "".join(
        difflib.unified_diff(
            pre.splitlines(keepends=True),
            post.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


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
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/kernels/kdaDecode.cu",
            "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
            "cpp/include/common/math.h",
            "cpp/tensorrt_llm/runtime/loraCache.cpp",
            "cpp/tensorrt_llm/common/dlopenBoot.cpp",
            "cpp/tensorrt_llm/kernels/zeroTouch.cu",
            "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu",
        },
        object_files={
            "kda.o": {
                "cpp/tensorrt_llm/kernels/kdaDecode.cu",
                "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
                "cpp/include/common/math.h",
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
            "cpp/include/common/math.h": (("kda_src",), ("kda_src", "th_common")),
            "cpp/tensorrt_llm/runtime/loraCache.cpp": (("lora_src",), ("lora_src",)),
            "cpp/tensorrt_llm/common/dlopenBoot.cpp": (("common_src",), ("common_src",)),
            "cpp/tensorrt_llm/kernels/zeroTouch.cu": (("zero_src",), ("zero_src",)),
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/common/dlopenBoot.cpp"},
        mv2_family_files={
            "qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu"}
        },
    )
    flatten_native_portals_into_sqlite(
        con,
        graph,
        groovy_stages={"L0_GPU": Stage("L0_GPU", "l0_gpu", "x86", 1, 1)},
    )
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
    mv2_cm_rel = "tensorrt_llm/_torch/_experimental/modeling_v2/models/qwen/csrc/CMakeLists.txt"

    for rel in (kda_rel, hdr_rel, boot_rel, zero_rel, mv2_new_rel, mv2_cm_rel):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)

    pre_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
    post_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 2;\n}\n'
    (repo / kda_rel).write_text(post_kda, encoding="utf-8")
    kda_diff = _unified_diff(kda_rel, pre_kda, post_kda)

    with TouchDB.open(db_path) as db:
        # 1. Default `native_mode="off"` declines non-Python files cleanly
        sel_off = CoverageSelector(db, repo, min_funcs=1, native_mode="off")
        res_off = sel_off.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_off.ok
        assert "non-Python residual file" in res_off.reason

        # 1b. Unverified `drift_changed_files=None` declines native narrowing (`#05`),
        #     while Python-only selection remains unaffected (`#28`).
        sel_unknown_drift = CoverageSelector(db, repo, min_funcs=1, native_mode="enabled")
        res_unk = sel_unknown_drift.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_unk.ok and "native_db_drift_conflict" in res_unk.reason

        py_rel = "tensorrt_llm/py_entry.py"
        (repo / py_rel).parent.mkdir(parents=True, exist_ok=True)
        pre_py = "def run_kda():\n    return 1\n\ndef run_lora():\n    return 1\n"
        post_py = "def run_kda():\n    return 2\n\ndef run_lora():\n    return 1\n"
        (repo / py_rel).write_text(post_py, encoding="utf-8")
        res_py_ok = sel_unknown_drift.decide(
            [py_rel], {py_rel: _unified_diff(py_rel, pre_py, post_py)}
        )
        assert res_py_ok.ok

        # 2. Same-revision fixture passes explicit `drift_changed_files=set()` (`#05`)
        sel_on = CoverageSelector(
            db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )
        res_kda = sel_on.decide([kda_rel], {kda_rel: kda_diff})
        assert res_kda.ok, res_kda.reason
        assert res_kda.impacted == {"L0_GPU": {"unittest/test_kda.py"}}
        assert res_kda.skippable == {
            "L0_GPU": {"unittest/test_lora.py", "unittest/test_qwen_mv2.py"}
        }

        # 3. Header `constexpr` multi-init, call-only macro, and `using` alias narrow cleanly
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

        # 5. Gate 1b: Post-Merge `.init_array` `dlopen` constructor file -> decline
        pre_b = "int boot() {\n    return 1;\n}\n"
        post_b = "int boot() {\n    return 2;\n}\n"
        (repo / boot_rel).write_text(post_b, encoding="utf-8")
        res_boot = sel_on.decide([boot_rel], {boot_rel: _unified_diff(boot_rel, pre_b, post_b)})
        assert not res_boot.ok and "native_dlopen_initializer" in res_boot.reason

        # 6. Gate 2 (`#04`, `#68`): `<cmath>`, `<math.h>` (even with clean `common/math.h` in
        #    `known_files`), known-header addition, comment-prefixed swap, repeat, move across
        #    `#define`, conditional move, and backslash-newline split includes ALL decline;
        #    unchanged includes in the `#undef`/default-argument control select ONLY `test_lora.py`!
        for bad_inc_pre, bad_inc_post in (
            (
                pre_kda,
                '#include "kdaCommon.h"\n#include <cmath>\nint kda_step(int x) {\n    return x + 1;\n}\n',
            ),
            (
                pre_kda,
                '#include "kdaCommon.h"\n#include <math.h>\nint kda_step(int x) {\n    return x + 1;\n}\n',
            ),
            (
                "int kda_step(int x) {\n    return x + 1;\n}\n",
                '#include "tensorrt_llm/kernels/kdaCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n',
            ),
            (
                '/* c1 */ #include "untracked_a.h"\n/* c2 */ #include "untracked_b.h"\n'
                "int kda_step(int x) {\n    return x;\n}\n",
                '/* c1 */ #include "untracked_b.h"\n/* c2 */ #include "untracked_a.h"\n'
                "int kda_step(int x) {\n    return x;\n}\n",
            ),
            (
                pre_kda,
                '#include "kdaCommon.h"\n#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n',
            ),
            (
                '#define CFG_X 1\n#include "kdaCommon.h"\nint kda_step(int x) {\n    return x;\n}\n',
                '#include "kdaCommon.h"\n#define CFG_X 1\nint kda_step(int x) {\n    return x;\n}\n',
            ),
            (
                '#define TRTLLM_ROUTING_CUSTOM_BLOCK_GROUP 0\n#include "kdaCommon.h"\n'
                "int kda_step(int x) {\n    return x;\n}\n",
                '#define TRTLLM_ROUTING_CUSTOM_BLOCK_GROUP 1\n#include "kdaCommon.h"\n'
                "int kda_step(int x) {\n    return x;\n}\n",
            ),
            (
                '#define HEADER "kdaCommon.h"\n#include HEADER\nint kda_step(int x) {\n    return x;\n}\n',
                "#define HEADER <external.h>\n#include HEADER\nint kda_step(int x) {\n    return x;\n}\n",
            ),
            (
                '#if 1\n#endif\n#include "kdaCommon.h"\nint kda_step(int x) {\n    return x;\n}\n',
                '#if 1\n#include "kdaCommon.h"\n#endif\nint kda_step(int x) {\n    return x;\n}\n',
            ),
            (
                "int kda_step(int x) {\n    return x;\n}\n",
                '#in\\\nclude "kda\\\nCommon.h"\nint kda_step(int x) {\n    return x;\n}\n',
            ),
        ):
            (repo / kda_rel).write_text(bad_inc_post, encoding="utf-8")
            res_inc = sel_on.decide(
                [kda_rel], {kda_rel: _unified_diff(kda_rel, bad_inc_pre, bad_inc_post)}
            )
            assert not res_inc.ok and "native_include_topology_changed" in res_inc.reason

        # Body-only edit after a backslash-split `#include` still narrows cleanly (`#04`)
        pre_sp = '#in\\\nclude "kda\\\nCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
        post_sp = '#in\\\nclude "kda\\\nCommon.h"\nint kda_step(int x) {\n    return x + 2;\n}\n'
        (repo / kda_rel).write_text(post_sp, encoding="utf-8")
        assert sel_on.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_sp, post_sp)}).ok

        # `#undef` / default-argument control with includes left unchanged (`#68`)
        lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
        (repo / lora_rel).parent.mkdir(parents=True, exist_ok=True)
        pre_lora = "int lora_op(int x, int mode = 0) {\n    return x + mode;\n}\n"
        post_lora = (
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
        assert res_deg.impacted == {"L0_GPU": {"unittest/test_lora.py"}}

        # 7. Gate 2b: unbalanced / `#if-#else` asymmetric or conditional-split braces -> decline (`#41`)
        for unbal_pre, unbal_post in (
            (
                pre_kda,
                (
                    '#include "kdaCommon.h"\n#if 1\nint kda_step(int x) {\n'
                    "#else\nint kda_step(int x) {{\n#endif\n    return x;\n}\n"
                ),
            ),
            (
                '#include "kdaCommon.h"\n#if COND\nvoid f() {\n#endif\n    int a = 1;\n#if COND\n}\n#endif\n',
                '#include "kdaCommon.h"\n#if COND\nvoid f() {\n#endif\n    int a = puts("x");\n#if COND\n}\n#endif\n',
            ),
        ):
            (repo / kda_rel).write_text(unbal_post, encoding="utf-8")
            res_unbal = sel_on.decide(
                [kda_rel], {kda_rel: _unified_diff(kda_rel, unbal_pre, unbal_post)}
            )
            assert not res_unbal.ok and "native_unparsable" in res_unbal.reason

        # 8. Gate 3: `TORCH_LIBRARY` / `NB_MODULE` edit and top-level dynamic vars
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

        # 9. Gate 4 (`#05`, `#66`): upfront strict drift check — sibling objects, unindexed build
        #    inputs, YAML configs, and disjoint native/CMake changes ALL decline; harmless-only
        #    pure documentation drift passes!
        (repo / kda_rel).write_text(post_kda, encoding="utf-8")
        for bad_drift in (
            {"cpp/tensorrt_llm/runtime/loraCache.cpp"},
            {hdr_rel},
            {"examples/visual_gen/configs/flux3-fp4-1gpu.yaml"},
            {"jenkins/Build.groovy"},
            {"cpp/tensorrt_llm/kernels/zeroTouch.cu"},
        ):
            sel_bad_drift = CoverageSelector(
                db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=bad_drift
            )
            res_bd = sel_bad_drift.decide([kda_rel], {kda_rel: kda_diff})
            assert not res_bd.ok and "native_db_drift_conflict" in res_bd.reason, bad_drift

        sel_doc_drift = CoverageSelector(
            db,
            repo,
            min_funcs=1,
            native_mode="enabled",
            drift_changed_files={"docs/source/overview.md", "README.md", "LICENSE"},
        )
        assert sel_doc_drift.decide([kda_rel], {kda_rel: kda_diff}).ok

        # 10. Gate 5: 0-row native file -> fail-closed decline
        (repo / zero_rel).write_text(post_kda, encoding="utf-8")
        res_zero = sel_on.decide([zero_rel], {zero_rel: _unified_diff(zero_rel, pre_kda, post_kda)})
        assert not res_zero.ok and "native_zero_recorded_tests" in res_zero.reason

        # 11. Physical Box 3 (`#69`): isolated `modeling_v2` `csrc/` brand-new `.cu` with readable
        #     post-image and valid hunk narrows to `tests_touching_mv2_family("qwen")`, whereas
        #     `csrc/CMakeLists.txt` or deleted/hunkless `csrc/` files decline!
        post_mv2 = "__global__ void qwen_new_kernel() {}\n"
        (repo / mv2_new_rel).write_text(post_mv2, encoding="utf-8")
        res_mv2 = sel_on.decide(
            [mv2_new_rel], {mv2_new_rel: _unified_diff(mv2_new_rel, "", post_mv2)}
        )
        assert res_mv2.ok, res_mv2.reason
        assert res_mv2.impacted == {"L0_GPU": {"unittest/test_qwen_mv2.py"}}

        (repo / mv2_cm_rel).write_text("project(bad)\n", encoding="utf-8")
        res_mv2_cm = sel_on.decide(
            [mv2_cm_rel], {mv2_cm_rel: _unified_diff(mv2_cm_rel, "", "project(bad)\n")}
        )
        assert not res_mv2_cm.ok and "native_untracked_or_build_file" in res_mv2_cm.reason

        res_mv2_hunkless = sel_on.decide([mv2_new_rel], {mv2_new_rel: ""})
        assert not res_mv2_hunkless.ok and "native_no_diff" in res_mv2_hunkless.reason


def test_conditional_directives_removed_initializers_and_member_defaults(tmp_path: Path) -> None:
    """Verify `#37`, `#41`, and `#67` across conditionals, mixed deletions, and member defaults."""
    db_path = _build_file_v1_db(tmp_path)
    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    (repo / kda_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / hdr_rel).parent.mkdir(parents=True, exist_ok=True)

    with TouchDB.open(db_path) as db:
        sel = CoverageSelector(
            db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )

        # --- #37: Conditional directive edit or move across unchanged code declines ---
        pre_if_flip = (
            "#if 0\nstatic int g_reg = register_feature();\n#endif\n"
            "int kda_step(int x) {\n    return x;\n}\n"
        )
        post_if_flip = (
            "#if 1\nstatic int g_reg = register_feature();\n#endif\n"
            "int kda_step(int x) {\n    return x;\n}\n"
        )
        (repo / kda_rel).write_text(post_if_flip, encoding="utf-8")
        r_flip = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_if_flip, post_if_flip)})
        assert not r_flip.ok and "native_preprocessor_changed" in r_flip.reason

        # Moving `#endif` across unchanged code keeps ordered directive tokens `["if 0", "endif"]`
        # identical, so the selector must inspect diff lines (`#37`)!
        pre_if_move = "#if 0\n#endif\nint kda_step(int x) {\n    return x;\n}\n"
        post_if_move = "#if 0\nint kda_step(int x) {\n    return x;\n}\n#endif\n"
        (repo / kda_rel).write_text(post_if_move, encoding="utf-8")
        r_move = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_if_move, post_if_move)})
        assert not r_move.ok and "native_preprocessor_changed" in r_move.reason

        # Function-body edit above an untouched `#if 0 ... #endif` block still narrows
        pre_above_if = "int kda_step(int x) {\n    return x + 1;\n}\n#if 0\nint unused();\n#endif\n"
        post_above_if = (
            "int kda_step(int x) {\n    return x + 2;\n}\n#if 0\nint unused();\n#endif\n"
        )
        (repo / kda_rel).write_text(post_above_if, encoding="utf-8")
        assert sel.decide(
            [kda_rel], {kda_rel: _unified_diff(kda_rel, pre_above_if, post_above_if)}
        ).ok

        # --- #41: Removing `puts` initializer alone or beside a function-body edit declines ---
        pre_with_puts = (
            'static int g_obs = puts("loaded");\nint kda_step(int x) {\n    return x + 1;\n}\n'
        )
        post_rm_alone = "int kda_step(int x) {\n    return x + 1;\n}\n"
        post_rm_mixed = "int kda_step(int x) {\n    return x + 9;\n}\n"
        for cand_post in (post_rm_alone, post_rm_mixed):
            (repo / kda_rel).write_text(cand_post, encoding="utf-8")
            r_rm = sel.decide(
                [kda_rel], {kda_rel: _unified_diff(kda_rel, pre_with_puts, cand_post)}
            )
            assert not r_rm.ok and "native_binding_or_ctor_changed" in r_rm.reason

        # Invalid hunk coordinates (`old_start` mismatch) decline with `native_no_diff` (`#41`)
        (repo / kda_rel).write_text(post_rm_mixed, encoding="utf-8")
        bad_coord_diff = (
            "@@ -50,2 +1,2 @@\n int kda_step(int x) {\n-    return x + 1;\n+    return x + 9;\n"
        )
        r_coord = sel.decide([kda_rel], {kda_rel: bad_coord_diff})
        assert not r_coord.ok and "native_no_diff" in r_coord.reason

        # `extern "C"` linkage wrapper and `// \` continuation visibility trick decline (`#41`)
        pre_plain_fn = "int kda_step(int x) {\n    return x + 1;\n}\n"
        post_ext_c = 'extern "C" {\nint kda_step(int x) {\n    return x + 1;\n}\n}\n'
        (repo / kda_rel).write_text(post_ext_c, encoding="utf-8")
        r_ext = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_plain_fn, post_ext_c)})
        assert not r_ext.ok and "native_binding_or_ctor_changed" in r_ext.reason

        pre_cont = (
            '// \\\nstatic int g_sneak = puts("hi");\nint kda_step(int x) {\n    return x;\n}\n'
        )
        post_cont = (
            '//\nstatic int g_sneak = puts("hi");\nint kda_step(int x) {\n    return x;\n}\n'
        )
        (repo / kda_rel).write_text(post_cont, encoding="utf-8")
        r_cont = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_cont, post_cont)})
        assert not r_cont.ok and "native_binding_or_ctor_changed" in r_cont.reason

        # Body-only edit right above an unchanged `TORCH_LIBRARY` block and 1-line body narrow (`#41`)
        pre_adj_reg = (
            "int kda_step(int x) {\n    return x + 1;\n}\n"
            'TORCH_LIBRARY(trtllm_kda, m) {\n    m.def("step", &kda_step);\n}\n'
        )
        post_adj_reg = (
            "int kda_step(int x) {\n    return x + 2;\n}\n"
            'TORCH_LIBRARY(trtllm_kda, m) {\n    m.def("step", &kda_step);\n}\n'
        )
        (repo / kda_rel).write_text(post_adj_reg, encoding="utf-8")
        assert sel.decide(
            [kda_rel], {kda_rel: _unified_diff(kda_rel, pre_adj_reg, post_adj_reg)}
        ).ok

        pre_1ln = "int kda_step(int x) { return x + 1; }\n"
        post_1ln = "int kda_step(int x) { return x + 2; }\n"
        (repo / kda_rel).write_text(post_1ln, encoding="utf-8")
        assert sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_1ln, post_1ln)}).ok

        # --- #67: Non-static member defaults, character-literal toggles, inline types & X-macros ---
        hdr_a = "struct HeaderCfg {\n    char mode = 'a';\n    int apply(int v) const { return v + 1; }\n};\n"
        hdr_b = "struct HeaderCfg {\n    char mode = 'b';\n    int apply(int v) const { return v + 1; }\n};\n"
        # Toggle 'a' -> 'b' AND 'b' -> 'a' both decline with `native_binding_or_ctor_changed`
        (repo / hdr_rel).write_text(hdr_b, encoding="utf-8")
        r_ab = sel.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, hdr_a, hdr_b)})
        assert not r_ab.ok and "native_binding_or_ctor_changed" in r_ab.reason

        (repo / hdr_rel).write_text(hdr_a, encoding="utf-8")
        r_ba = sel.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, hdr_b, hdr_a)})
        assert not r_ba.ok and "native_binding_or_ctor_changed" in r_ba.reason

        # Adjacent-edit control keeping `mode = 'a'` unchanged narrows cleanly (`#67`)
        hdr_adj = "struct HeaderCfg {\n    char mode = 'a';\n    int apply(int v) const { return v + 2; }\n};\n"
        (repo / hdr_rel).write_text(hdr_adj, encoding="utf-8")
        assert sel.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, hdr_a, hdr_adj)}).ok

        # Removal alongside body edit, `0` -> `read_config()`, aggregate field insertion,
        # inline-type declarator default, unclassified nested class, and X-macro default change decline
        for pre_m, post_m, expected_tag in (
            (
                hdr_a,
                "struct HeaderCfg {\n    char mode;\n    int apply(int v) const { return v + 9; }\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Cfg {\n    int value = 0;\n};\n",
                "struct Cfg {\n    int value = read_config();\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Agg {\n    int value = load();\n};\n",
                "struct Agg {\n    int head;\n    int value = load();\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Outer {\n    struct Inner { int x; } field;\n};\n",
                "struct Outer {\n    struct Inner { int x; } field = {1};\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Outer {\n    int x;\n};\n",
                "struct Outer {\n    struct EXPORT_ATTR Local { int y = load(); };\n    int x;\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "#define KERNEL_FIELDS(X) X(int, headSize, 128)\nstruct K { int a; };\n",
                "#define KERNEL_FIELDS(X) X(int, headSize, get_head_size())\nstruct K { int a; };\n",
                "native_preprocessor_changed",
            ),
        ):
            (repo / hdr_rel).write_text(post_m, encoding="utf-8")
            r_mem = sel.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, pre_m, post_m)})
            assert not r_mem.ok and expected_tag in r_mem.reason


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
    """Verify `#14` host-arch guard (including empty archs) and `#24` per-split & dlsym guards."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()

    k_sm90 = "test_unittests.py::test_unittests_v2[unittest/t_sm90.py]"
    k_sm100 = "test_unittests.py::test_unittests_v2[unittest/t_sm100.py]"

    # Populate BOTH `-1` and `-2` splits for H100 and B200 so complete families can narrow (`#24`)
    for split_id in (1, 2):
        write_leaf_database(
            str(cov_dir / f".cbtscov.h100_{split_id}.sqlite"),
            stage=f"DGX_H100-PyTorch-{split_id}",
            process_uid=f"h100_{split_id}/p1",
            touches={
                k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
                k_sm100: {*filler},
            },
            outcomes={k_sm90: "passed", k_sm100: "passed"},
        )
        write_leaf_database(
            str(cov_dir / f".cbtscov.b200_{split_id}.sqlite"),
            stage=f"DGX_B200-PyTorch-{split_id}",
            process_uid=f"b200_{split_id}/p1",
            touches={
                k_sm90: {*filler},
                k_sm100: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm100_k"), *filler},
            },
            outcomes={k_sm90: "passed", k_sm100: "passed"},
        )
    write_leaf_database(
        str(cov_dir / ".cbtscov.a10_no_native.sqlite"),
        stage="A10-PyTorch-1",
        process_uid="a10/p1",
        touches={k_sm100: {*filler}},
        outcomes={k_sm100: "passed"},
    )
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

    all_leaves = [str(p) for p in sorted(cov_dir.glob("*.sqlite"))]
    drv_rel = "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp"

    # Case 0 (`#14`): Empty `host_archs=set()` qualifies NO stage family at all!
    merged_no_arch = tmp_path / "no_arch.sqlite"
    con0 = merge_databases(all_leaves, str(merged_no_arch))
    g_no_arch = NativeBuildGraph(
        host_archs=set(),
        known_files={"cpp/tensorrt_llm/kernels/sm90.cu", "cpp/tensorrt_llm/kernels/sm100.cu"},
        object_files={
            "sm90.o": {"cpp/tensorrt_llm/kernels/sm90.cu"},
            "sm100.o": {"cpp/tensorrt_llm/kernels/sm100.cu"},
        },
        portal_to_objects={"cuda_kernel:sm90_k": {"sm90.o"}, "cuda_kernel:sm100_k": {"sm100.o"}},
    )
    flatten_native_portals_into_sqlite(con0, g_no_arch)
    con0.close()

    # Case A: TouchDB built ONLY with `x86_64` build graph (`aarch64` missing!)
    merged_x86_only = tmp_path / "x86_only.sqlite"
    con = merge_databases(all_leaves, str(merged_x86_only))
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/kernels/sm90.cu",
            "cpp/tensorrt_llm/kernels/sm100.cu",
            drv_rel,
        },
        object_files={
            "sm90.o": {"cpp/tensorrt_llm/kernels/sm90.cu", drv_rel},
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
    (repo / drv_rel).parent.mkdir(parents=True, exist_ok=True)
    pre_cu = "void run_sm100() {\n    int a = 1;\n}\n"
    post_cu = "void run_sm100() {\n    int a = 2;\n}\n"
    (repo / sm100_rel).write_text(post_cu, encoding="utf-8")
    (repo / drv_rel).write_text(post_cu, encoding="utf-8")
    diff_cu = _unified_diff(sm100_rel, pre_cu, post_cu)
    diff_drv = _unified_diff(drv_rel, pre_cu, post_cu)

    stages = {
        "DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "h100_yml", "x86", 1, 2),
        "DGX_B200-PyTorch-1": Stage("DGX_B200-PyTorch-1", "b200_yml", "x86", 1, 2),
        "A10-PyTorch-1": Stage("A10-PyTorch-1", "a10_yml", "x86", 1, 1),
        "GH200-PyTorch-1": Stage("GH200-PyTorch-1", "gh200_yml", "sbsa", 1, 1),
        "DGX_H100-PyTorch-2": Stage("DGX_H100-PyTorch-2", "shared_yml", "x86", 2, 2),
        "DGX_B200-PyTorch-2": Stage("DGX_B200-PyTorch-2", "shared_yml", "x86", 2, 2),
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

    with TouchDB.open(merged_no_arch) as db0:
        res_empty_arch, _ = apply_coverage_tier(
            pr,
            [],
            set(),
            stages,
            yaml_index,
            repo,
            db0,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_empty_arch is not None
        assert res_empty_arch.removed == {}

    with TouchDB.open(merged_x86_only) as db:
        res_tier, _note = apply_coverage_tier(
            pr,
            [],
            set(),
            stages,
            yaml_index,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_tier is not None
        assert res_tier.removed.get(("h100_yml", 0)) == {
            "unittest/t_sm90.py",
            "unittest/t_sm100.py",
        }
        assert res_tier.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}
        assert res_tier.removed.get(("shared_yml", 0)) == {"unittest/t_sm90.py"}
        assert ("a10_yml", 0) not in res_tier.removed
        assert ("gh200_yml", 0) not in res_tier.removed

        # `#24`: If a 3rd scheduled split `DGX_H100-PyTorch-3` is unaccounted for, the whole
        # `DGX_H100-PyTorch` family stays in scope (both dedicated `h100_yml` and `shared_yml`)!
        stages_missing_h100_split = {
            **stages,
            "DGX_H100-PyTorch-3": Stage("DGX_H100-PyTorch-3", "h100_yml", "x86", 3, 3),
        }
        res_unaccounted, _ = apply_coverage_tier(
            pr,
            [],
            set(),
            stages_missing_h100_split,
            yaml_index,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_unaccounted is not None
        assert ("h100_yml", 0) not in res_unaccounted.removed
        assert ("shared_yml", 0) not in res_unaccounted.removed
        assert res_unaccounted.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}

        # `#24`: Editing a `CUDADriverWrapper` launch path without `native_cuda_dlsym_hook=1`
        # keeps all native stage families unpruned!
        pr_drv = PRInputs(
            changed_files=[drv_rel], diffs={drv_rel: diff_drv}, raw_diffs={drv_rel: diff_drv}
        )
        res_drv_unhooked, _ = apply_coverage_tier(
            pr_drv,
            [],
            set(),
            stages,
            yaml_index,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_drv_unhooked is not None
        assert res_drv_unhooked.removed == {}

    # Case B: Both `x86_64` and `aarch64` build graphs fused -> GH200 narrows too!
    merged_both = tmp_path / "both_archs.sqlite"
    con2 = merge_databases(all_leaves, str(merged_both))
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={
            "cpp/tensorrt_llm/kernels/sm90.cu",
            "cpp/tensorrt_llm/kernels/sm100.cu",
            drv_rel,
        },
        object_files={
            "sm90.o": {"cpp/tensorrt_llm/kernels/sm90.cu", drv_rel},
            "sm100.o": {"cpp/tensorrt_llm/kernels/sm100.cu"},
        },
        portal_to_objects={
            "cuda_kernel:sm90_k": {"sm90.o"},
            "cuda_kernel:sm100_k": {"sm100.o"},
        },
    )
    flatten_native_portals_into_sqlite(con2, NativeBuildGraph.merge([g_x86, g_arm]))
    con2.execute("INSERT OR REPLACE INTO meta VALUES ('native_cuda_dlsym_hook', '1')")
    con2.commit()
    con2.close()

    with TouchDB.open(merged_both) as db2:
        res_both, _ = apply_coverage_tier(
            pr,
            [],
            set(),
            stages,
            yaml_index,
            repo,
            db2,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_both is not None
        assert res_both.removed.get(("gh200_yml", 0)) == {
            "unittest/t_sm90.py",
            "unittest/t_sm100.py",
        }
        assert "GH200-PyTorch-1" in res_both.dropped

        # With `native_cuda_dlsym_hook=1`, `CUDADriverWrapper` path can narrow (`B200` untouched)
        res_drv_hooked, _ = apply_coverage_tier(
            pr_drv,
            [],
            set(),
            stages,
            yaml_index,
            repo,
            db2,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_drv_hooked is not None
        assert res_drv_hooked.removed.get(("b200_yml", 0)) == {
            "unittest/t_sm90.py",
            "unittest/t_sm100.py",
        }


def test_collection_empty_id_portals_and_source_reading_test_retention(tmp_path: Path) -> None:
    """Verify `#61` empty-ID collection touches, `#39` unresolved portals, and `#65` LoRA/Lamport."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()

    t_caller = "test_unittests.py::test_unittests_v2[unittest/test_caller.py]"
    t_reuser = "test_unittests.py::test_unittests_v2[unittest/test_reuser.py]"
    t_lora = (
        "test_unittests.py::test_unittests_v2["
        "unittest/_torch/peft/test_fp8_lora_grouped_gemm_regressions.py]"
    )
    t_lora_other = "test_unittests.py::test_unittests_v2[unittest/_torch/peft]"
    t_glm = (
        "test_unittests.py::test_unittests_v2["
        "unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4 "
        "--ignore=unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/"
        "comm/test_modeling_v2_mhc_ar_boundary.py]"
    )

    # Stage `DGX_H100-PyTorch-1`: has collection-time `""` touch on `kdaDecode.cu` (`#61`)
    write_leaf_database(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={
            "": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode")},
            t_caller: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            t_reuser: {*filler},
            t_lora_other: {*filler},
        },
        outcomes={t_caller: "passed", t_reuser: "passed", t_lora_other: "passed"},
    )
    # Stage `DGX_B200-PyTorch-1`: NO collection-time `""` touch; has unresolved in-repo portal on `t_reuser` (`#39`)
    write_leaf_database(
        str(cov_dir / ".cbtscov.b200.sqlite"),
        stage="DGX_B200-PyTorch-1",
        process_uid="b200/p1",
        touches={
            t_caller: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            t_reuser: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::mystery_unresolved_op"), *filler},
            t_lora: {*filler},
            t_glm: {*filler},
        },
        outcomes={t_caller: "passed", t_reuser: "passed", t_lora: "passed", t_glm: "passed"},
    )

    delay_rel = "cpp/tensorrt_llm/kernels/delayStream.cu"
    lamport_rel = "cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu"
    ar_py_rel = "tensorrt_llm/_torch/distributed/allreduce_helper.py"
    merged = tmp_path / "portal_touchmap.sqlite"
    con = merge_databases([str(p) for p in sorted(cov_dir.glob("*.sqlite"))], str(merged))
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={delay_rel, lamport_rel},
        object_files={"kda.o": {delay_rel, lamport_rel}},
        portal_to_objects={"cuda_kernel:kda_decode": {"kda.o"}},
    )
    flatten_native_portals_into_sqlite(con, graph)
    # Also add Python touch rows for `ar_py_rel` on `t_caller` only (`#65` mixed Python/native)
    f_id = con.execute("INSERT INTO file(path) VALUES (?)", (ar_py_rel,)).lastrowid
    s_id = con.execute(
        "INSERT INTO symbol(file_id, qualname) VALUES (?, 'alloc_ws')", (f_id,)
    ).lastrowid
    for (cs_id,) in con.execute("SELECT id FROM case_stage WHERE test=?", (t_caller,)):
        con.execute(
            "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)", (cs_id, s_id)
        )
    con.commit()
    con.close()

    repo = tmp_path / "repo"
    for rpath in (delay_rel, lamport_rel, ar_py_rel):
        (repo / rpath).parent.mkdir(parents=True, exist_ok=True)
    pre_c = "int kern_fn(int x) {\n    return x + 1;\n}\n"
    post_c = "int kern_fn(int x) {\n    return x + 2;\n}\n"
    (repo / delay_rel).write_text(post_c, encoding="utf-8")
    (repo / lamport_rel).write_text(post_c, encoding="utf-8")
    pre_py = "def alloc_ws():\n    return 1\n"
    post_py = "def alloc_ws():\n    return 2\n"
    (repo / ar_py_rel).write_text(post_py, encoding="utf-8")

    raw_lora_b200 = "unittest/_torch/peft/test_fp8_lora_grouped_gemm_regressions.py"
    raw_lora_h100 = "unittest/_torch/peft"
    raw_glm_b200 = (
        "unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4 "
        "--ignore=unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/"
        "comm/test_modeling_v2_mhc_ar_boundary.py"
    )

    with TouchDB.open(merged) as db:
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        dec = sel.decide([delay_rel], {delay_rel: _unified_diff(delay_rel, pre_c, post_c)})
        assert dec.ok
        # `#61`: `DGX_H100-PyTorch` had empty-ID collection touch on `delayStream.cu` -> omitted from `skippable`!
        assert "DGX_H100-PyTorch" not in dec.skippable
        # `#39`: `t_reuser` on `DGX_B200-PyTorch` had unresolved `trtllm::` portal -> merged into `impacted`!
        assert t_reuser in dec.impacted["DGX_B200-PyTorch"]

        # `#65`: B200-only stage retains `raw_lora_b200` on `delayStream.cu` edit (while `raw_glm_b200` is safe to skip)
        b200_stages = {"DGX_B200-PyTorch-1": Stage("DGX_B200-PyTorch-1", "b200_yml", "x86", 1, 1)}
        b200_idx = SimpleNamespace(
            blocks=[
                Block(
                    "b200_yml",
                    0,
                    {},
                    [
                        "unittest/test_caller.py",
                        "unittest/test_reuser.py",
                        raw_lora_b200,
                        raw_glm_b200,
                    ],
                )
            ]
        )
        diff_delay = _unified_diff(delay_rel, pre_c, post_c)
        pr_delay = PRInputs([delay_rel], {delay_rel: diff_delay}, {delay_rel: diff_delay})
        tier_delay, _ = apply_coverage_tier(
            pr_delay,
            [],
            set(),
            b200_stages,
            b200_idx,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert tier_delay is not None
        assert tier_delay.removed.get(("b200_yml", 0)) == {raw_glm_b200}

        # `#65`: Lamport native source OR `allreduce_helper.py` retains `raw_glm_b200`
        diff_lamp = _unified_diff(lamport_rel, pre_c, post_c)
        pr_lamp = PRInputs([lamport_rel], {lamport_rel: diff_lamp}, {lamport_rel: diff_lamp})
        tier_lamp, _ = apply_coverage_tier(
            pr_lamp,
            [],
            set(),
            b200_stages,
            b200_idx,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert tier_lamp is not None
        assert raw_glm_b200 not in tier_lamp.removed.get(("b200_yml", 0), set())

        diff_ar_py = _unified_diff(ar_py_rel, pre_py, post_py)
        pr_ar_mix = PRInputs(
            [ar_py_rel, delay_rel],
            {ar_py_rel: diff_ar_py, delay_rel: diff_delay},
            {ar_py_rel: diff_ar_py, delay_rel: diff_delay},
        )
        tier_ar_mix, _ = apply_coverage_tier(
            pr_ar_mix,
            [],
            set(),
            b200_stages,
            b200_idx,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert tier_ar_mix is not None
        assert raw_glm_b200 not in tier_ar_mix.removed.get(("b200_yml", 0), set())

    # `#65`: H100-only eligible run retains `unittest/_torch/peft` directory entry (`l0_h100.yml:36`)!
    h100_clean_leaf = tmp_path / ".cbtscov.h100_clean.sqlite"
    write_leaf_database(
        str(h100_clean_leaf),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100c/p1",
        touches={
            t_caller: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            t_lora_other: {*filler},
        },
        outcomes={t_caller: "passed", t_lora_other: "passed"},
    )
    h100_merged = tmp_path / "h100_clean.sqlite"
    con_h = merge_databases([str(h100_clean_leaf)], str(h100_merged))
    flatten_native_portals_into_sqlite(con_h, graph)
    con_h.close()
    with TouchDB.open(h100_merged) as db_h:
        h100_stages = {"DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "l0_h100", "x86", 1, 1)}
        h100_idx = SimpleNamespace(
            blocks=[Block("l0_h100", 0, {}, ["unittest/test_caller.py", raw_lora_h100])]
        )
        tier_h100, _ = apply_coverage_tier(
            pr_delay,
            [],
            set(),
            h100_stages,
            h100_idx,
            repo,
            db_h,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert tier_h100 is not None
        assert raw_lora_h100 not in tier_h100.removed.get(("l0_h100", 0), set())


def test_whitebox_adversarial_defenses_and_cpp_wrapper_retention(tmp_path: Path) -> None:
    """Verify closures for white-box security findings, disjoint CMake drift, and C++ wrappers."""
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
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())

        # 1) Struct without non-static member defaults narrows cleanly (`#67`), while `static inline`
        #    initializers and bare macro calls decline!
        safe_struct = (
            "struct TileCfg {\n    static constexpr int kTile = 64;\n    int pad;\n    TileCfg(int p);\n};\n"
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

        # 2) Header flipping `#define FLAG 0` -> `1` declines
        pre_h = "#define FLAG 0\ninline int h_fn(int x) {\n    return x;\n}\n"
        post_h_flip = "#define FLAG 1\ninline int h_fn(int x) {\n    return x;\n}\n"
        (repo / hdr_rel).write_text(post_h_flip, encoding="utf-8")
        r_hflip = sel.decide([hdr_rel], {hdr_rel: _unified_diff(hdr_rel, pre_h, post_h_flip)})
        assert not r_hflip.ok and "native_preprocessor_changed" in r_hflip.reason

        # 3) Adding `#include "dup_cfg.h"` declines (`#04`, `#68`)
        post_shadow = '#include "dup_cfg.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
        (repo / kda_rel).write_text(post_shadow, encoding="utf-8")
        r_shad = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, post_shadow)})
        assert not r_shad.ok and "native_include_topology_changed" in r_shad.reason

        # 4) Overriding a non-COMDAT `STB_WEAK` hook symbol (`custom_weak_hook`) declines
        post_weak = (
            "int custom_weak_hook(int v) {\n    return v + 99;\n}\n"
            "int kda_step(int x) {\n    return x + 1;\n}\n"
        )
        (repo / kda_rel).write_text(post_weak, encoding="utf-8")
        r_weak = sel.decide([kda_rel], {kda_rel: _unified_diff(kda_rel, pre_kda, post_weak)})
        assert not r_weak.ok and "weak_symbol_override:custom_weak_hook" in r_weak.reason

        # 5) `#05` & `#66`: BOTH disjoint `flash_mla/CMakeLists.txt` AND parent `cpp/CMakeLists.txt`
        #    drift decline fail-closed!
        post_clean = "int kda_step(int x) {\n    return x + 5;\n}\n"
        (repo / kda_rel).write_text(post_clean, encoding="utf-8")
        clean_diff = _unified_diff(kda_rel, pre_kda, post_clean)
        for cm_drift in ("cpp/tensorrt_llm/flash_mla/CMakeLists.txt", "cpp/CMakeLists.txt"):
            sel_cm = CoverageSelector(
                db, repo, native_mode="enabled", drift_changed_files={cm_drift}
            )
            assert not sel_cm.decide([kda_rel], {kda_rel: clean_diff}).ok

        # 6) C++ GoogleTest wrapper inside an instrumented PyTorch stage is NEVER skipped!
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
            pr,
            [],
            set(),
            stages,
            yaml_index,
            repo,
            db,
            native_mode="enabled",
            drift_changed_files=set(),
        )
        assert res_tier is not None
        assert res_tier.removed.get(("rtx_yml", 0)) == {"unittest/test_lora.py"}


def test_closed_world_cpp_grammar_and_shard_health_and_shallow_drift(tmp_path: Path) -> None:
    """Verify closed-world C++20/CUDA grammar, per-shard GPU probe guard, and fail-closed drift."""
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
    # Unverified `{"drift": 0}` without matching `base_commit` or `[None]` malformed list declines (`#05`)
    assert cbts_main._resolve_drift_files(shallow, {"drift": 0}, "1111111") is None
    assert (
        cbts_main._resolve_drift_files(
            shallow,
            {"commit": "1111111", "base_commit": "1111111", "drift_changed_files": [None]},
            "1111111",
        )
        is None
    )
    assert (
        cbts_main._resolve_drift_files(
            shallow,
            {"commit": "1111111", "base_commit": "1111111", "drift": 0},
            "1111111",
        )
        == set()
    )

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
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())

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


def test_preflight_finality_artifact_rename_drift_dryrun_and_explain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `#69` preflight finality, `#28` rename drift & sidecar binding, `#18` dryrun, `#29` explain."""
    repo = tmp_path / "git_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "cbts@example.com")
    _git(repo, "config", "user.name", "CBTS Test")

    test_db_dir = repo / "tests/integration/test_lists/test-db"
    test_db_dir.mkdir(parents=True)
    (test_db_dir / "l0_h100.yml").write_text(
        "l0_h100:\n- tests:\n  - unittest/test_kda.py\n  - unittest/test_lora.py\n",
        encoding="utf-8",
    )
    groovy_path = repo / "jenkins/L0_Test.groovy"
    groovy_path.parent.mkdir(parents=True)
    groovy_path.write_text(
        'x86TestConfigs = [\n  "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],\n]\n',
        encoding="utf-8",
    )

    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    py_rel = "tensorrt_llm/functional.py"
    ren_src = "cpp/tensorrt_llm/kernels/old_moved.cu"
    (repo / kda_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / py_rel).parent.mkdir(parents=True, exist_ok=True)
    pre_kda = "int kda_step(int x) {\n    return x + 1;\n}\n"
    (repo / kda_rel).write_text(pre_kda, encoding="utf-8")
    (repo / ren_src).write_text("int moved_fn() { return 1; }\n", encoding="utf-8")
    (repo / py_rel).write_text("def func_a():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "db-producing-commit (#100)")
    db_sha = _git(repo, "rev-parse", "HEAD")

    # Build a `TouchDB` stamped with `commit = db_sha`
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    leaf_db = tmp_path / "leaf.sqlite"
    write_leaf_database(
        str(leaf_db),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={
            "test_unittests.py::test_unittests_v2[unittest/test_kda.py]": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"),
                (py_rel, "func_a"),
                *filler,
            },
            "test_unittests.py::test_unittests_v2[unittest/test_lora.py]": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"),
                *filler,
            },
        },
        outcomes={
            "test_unittests.py::test_unittests_v2[unittest/test_kda.py]": "passed",
            "test_unittests.py::test_unittests_v2[unittest/test_lora.py]": "passed",
        },
    )
    stamped_db = tmp_path / "stamped.sqlite"
    con = merge_databases([str(leaf_db)], str(stamped_db))
    flatten_native_portals_into_sqlite(
        con,
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel, ren_src, "cpp/tensorrt_llm/runtime/loraCache.cpp"},
            object_files={
                "kda.o": {kda_rel, ren_src},
                "lora.o": {"cpp/tensorrt_llm/runtime/loraCache.cpp"},
            },
            portal_to_objects={
                "cuda_kernel:kda_decode": {"kda.o"},
                "op_name:trtllm::lora_op": {"lora.o"},
            },
        ),
    )
    con.execute("INSERT OR REPLACE INTO meta VALUES ('commit', ?)", (db_sha,))
    con.commit()
    con.close()

    # Also build an unstamped DB (`commit` absent) for `#18` & `#28`
    unstamped_db = tmp_path / "unstamped.sqlite"
    con_u = merge_databases([str(leaf_db)], str(unstamped_db))
    flatten_native_portals_into_sqlite(
        con_u,
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel},
            object_files={"kda.o": {kda_rel}},
            portal_to_objects={"cuda_kernel:kda_decode": {"kda.o"}},
        ),
    )
    con_u.close()

    # --- #69: Preflight rejects `requirements.txt` (alone & mixed), patchless Python, deleted/hunkless
    #          native, and new non-family `.cu` WITHOUT opening DB even with conflicting metadata! ---
    conflicting_meta = tmp_path / "conflict_meta.json"
    conflicting_meta.write_text(
        json.dumps(
            {
                "build": 999,
                "patch_apply_status": "conflict",
                "coverage_decline_reason": "coverage tier declined: META_CONFLICT_SENTINEL",
                "coverage_decline_category": "compatibility_conflict",
            }
        ),
        encoding="utf-8",
    )
    db_opened = False

    def _forbid_open(_p: str):
        nonlocal db_opened
        db_opened = True
        raise AssertionError("open_db must not be called when coverage_preflight declines")

    monkeypatch.setattr(cbts_main, "open_db", _forbid_open)
    runner = CliRunner()

    post_py = "def func_a():\n    return 2\n"
    (repo / py_rel).write_text(post_py, encoding="utf-8")
    py_diff = _unified_diff(py_rel, "def func_a():\n    return 1\n", post_py)
    (repo / "requirements.txt").write_text("numpy==2.0\n", encoding="utf-8")
    req_diff = _unified_diff("requirements.txt", "", "numpy==2.0\n")
    new_cu = "cpp/tensorrt_llm/kernels/brandNew.cu"
    (repo / new_cu).write_text("int brand_new() { return 1; }\n", encoding="utf-8")
    new_cu_diff = _unified_diff(new_cu, "", "int brand_new() { return 1; }\n")

    for bad_payload in (
        {"changed_files": ["requirements.txt"], "diffs": {"requirements.txt": req_diff}},
        {
            "changed_files": ["requirements.txt", py_rel],
            "diffs": {"requirements.txt": req_diff, py_rel: py_diff},
        },
        {
            "changed_files": [py_rel, kda_rel],
            "diffs": {py_rel: "", kda_rel: "@@ -1 +1 @@\n-a\n+b\n"},
        },
        {
            "changed_files": ["cpp/tensorrt_llm/kernels/deleted.cu"],
            "diffs": {"cpp/tensorrt_llm/kernels/deleted.cu": "@@ -1 +0,0 @@\n-x\n"},
        },
        {"changed_files": [kda_rel], "diffs": {kda_rel: ""}},
        {"changed_files": [new_cu], "diffs": {new_cu: new_cu_diff}},
    ):
        in_json = tmp_path / "bad_in.json"
        in_json.write_text(json.dumps(bad_payload), encoding="utf-8")
        res_cli = runner.invoke(
            cbts_main.main,
            [
                str(in_json),
                "--repo-root",
                str(repo),
                "--coverage-db",
                str(stamped_db),
                "--coverage-db-meta",
                str(conflicting_meta),
                "--native-mode",
                "enabled",
            ],
        )
        assert res_cli.exit_code == 0, res_cli.output
        dec_json = json.loads(res_cli.stdout)
        assert not db_opened
        assert dec_json["scope"] is None
        assert "META_CONFLICT_SENTINEL" not in dec_json["coverage_decline_reason"]
        assert dec_json["coverage_db_build"] is None
        fb_entry = [r for r in dec_json["reasons"] if r.get("source") == "fallback"][0]
        assert fb_entry.get("coverage_declined") == dec_json["coverage_decline_reason"]

    # Eligible metadata-only control retains metadata (`#69`)
    elig_in = tmp_path / "elig_in.json"
    elig_in.write_text(
        json.dumps({"changed_files": [py_rel], "diffs": {py_rel: py_diff}}), encoding="utf-8"
    )
    res_meta_only = runner.invoke(
        cbts_main.main,
        [
            str(elig_in),
            "--repo-root",
            str(repo),
            "--coverage-db-meta",
            str(conflicting_meta),
            "--native-mode",
            "enabled",
        ],
    )
    assert res_meta_only.exit_code == 0
    dec_meta = json.loads(res_meta_only.stdout)
    assert dec_meta["coverage_db_build"] == 999
    assert "META_CONFLICT_SENTINEL" in dec_meta["coverage_decline_reason"]

    # Clean up untracked files and restore `py_rel` before Git commit history tests
    (repo / "requirements.txt").unlink()
    (repo / new_cu).unlink()
    (repo / py_rel).write_text("def func_a():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(cbts_main, "open_db", TouchDB.open)

    # --- #28: Real Git rename into `docs/` between `db_sha` and `base_sha` preserves BOTH endpoints
    #          in `artifact.py` (`--prepare` and `--print-selection`) and rejects mismatched DB meta! ---
    _git(repo, "checkout", "-b", "main-advance", db_sha)
    (repo / "docs").mkdir(exist_ok=True)
    _git(repo, "mv", ren_src, "docs/moved_note.md")
    _git(repo, "commit", "-m", "move native file into docs")
    rename_base_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "pr-on-rename", rename_base_sha)
    post_kda = "int kda_step(int x) {\n    return x + 2;\n}\n"
    (repo / kda_rel).write_text(post_kda, encoding="utf-8")
    _git(repo, "commit", "-am", "edit kda (#101)")
    pr_head_sha = _git(repo, "rev-parse", "HEAD")

    status = cbts_artifact._patch_apply_status(
        rename_base_sha,
        pr_head_sha,
        db_sha,
        repo_root=repo,
        upstream_url=str(repo),
        relevant_paths=[kda_rel],
    )
    assert status == "clean"
    real_patch_apply = cbts_artifact._patch_apply_status
    sel_dict = {"build": 77, "commit": db_sha, "base_commit": rename_base_sha, "drift": 1}
    with mock.patch.object(
        cbts_artifact,
        "_patch_apply_status",
        side_effect=lambda b, h, d, relevant_paths=None: real_patch_apply(
            b, h, d, repo_root=repo, upstream_url=str(repo), relevant_paths=relevant_paths
        ),
    ):
        assert cbts_artifact._selection_accepts_pr_diff(
            sel_dict, rename_base_sha, pr_head_sha, [kda_rel]
        )
    assert set(sel_dict["drift_changed_files"]) == {ren_src, "docs/moved_note.md"}

    # Sidecar for `stamped_db` MUST be rejected if opened with `unstamped_db` even for Python (`#28`)!
    tar_path = tmp_path / cbts_artifact.FULL_TARBALL_NAME
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stamped_db, arcname=cbts_artifact.DB_NAME)
    prep_out = tmp_path / "prep_out"
    with (
        mock.patch.object(cbts_artifact, "merge_base", return_value=db_sha),
        mock.patch.object(
            cbts_artifact,
            "select_build",
            return_value={
                "url": "u",
                "urls": ["u"],
                "build": 77,
                "commit": db_sha,
                "base_commit": db_sha,
                "drift": 0,
                "drift_status": "identical",
                "lag": 0,
            },
        ),
        mock.patch.object(cbts_artifact, "_patch_apply_status", return_value="clean"),
        mock.patch.object(cbts_artifact, "_download_coverage_archive", return_value=tar_path),
    ):
        ready = cbts_artifact.prepare(str(prep_out), pr_head_sha, [py_rel], build=77)
    assert ready is not None and ready["path"] is not None

    (repo / py_rel).write_text(post_py, encoding="utf-8")
    py_in = tmp_path / "py_in.json"
    py_in.write_text(
        json.dumps({"changed_files": [py_rel], "diffs": {py_rel: py_diff}}), encoding="utf-8"
    )
    res_wrong_db = runner.invoke(
        cbts_main.main,
        [
            str(py_in),
            "--repo-root",
            str(repo),
            "--coverage-db",
            str(unstamped_db),
            "--coverage-db-meta",
            ready["meta"],
        ],
    )
    assert res_wrong_db.exit_code == 0
    dec_wrong_db = json.loads(res_wrong_db.stdout)
    assert dec_wrong_db["scope"] is None
    assert dec_wrong_db["coverage_decline_category"] == "metadata_mismatch"
    (repo / py_rel).write_text("def func_a():\n    return 1\n", encoding="utf-8")

    # --- #18: `dryrun.py` exact-base match, merge commit first-parent, mode-only patch, and unstamped DB ---
    _git(repo, "checkout", "-b", "exact-pr", db_sha)
    (repo / kda_rel).write_text(post_kda, encoding="utf-8")
    _git(repo, "commit", "-am", "exact native edit (#102)")
    exact_tip = _git(repo, "rev-parse", "HEAD")

    # Exact-base replay with stamped DB narrows to `coverage` and reports `db_sha`!
    dry_out = tmp_path / "dry_exact"
    _lbl, _url, _files, _subj, dry_res, _to = cbts_dryrun._replay_one(
        repo,
        exact_tip,
        dry_out,
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
    )
    assert dry_res["scope"] == "coverage", dry_res
    assert dry_res["coverage_db_commit"] == db_sha
    assert dry_res["coverage_db_base_commit"] == db_sha

    # Unstamped DB (`db_commit=None`) declines native replay!
    dry_unstamped = tmp_path / "dry_unstamped"
    _l2, _u2, _f2, _s2, dry_res_u, _ = cbts_dryrun._replay_one(
        repo,
        exact_tip,
        dry_unstamped,
        coverage_db=str(unstamped_db),
        native_mode="enabled",
        db_commit=None,
    )
    assert dry_res_u["scope"] is None
    assert dry_res_u["coverage_decline_category"] == "native_drift_conflict"

    # Documentation-only drift commit: declines exact-base replay when `check_db_drift=False`,
    # and narrows only when `--check-db-drift` (`check_db_drift=True`) is explicitly enabled!
    _git(repo, "checkout", "-b", "doc-base", db_sha)
    (repo / "README.md").write_text("# docs\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "doc commit")
    (repo / kda_rel).write_text(post_kda, encoding="utf-8")
    _git(repo, "commit", "-am", "native edit on doc base (#103)")
    doc_tip = _git(repo, "rev-parse", "HEAD")

    _, _, _, _, res_no_drift_flag, _ = cbts_dryrun._replay_one(
        repo,
        doc_tip,
        tmp_path / "dry_doc_off",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=False,
    )
    assert res_no_drift_flag["scope"] is None
    _, _, _, _, res_with_drift_flag, _ = cbts_dryrun._replay_one(
        repo,
        doc_tip,
        tmp_path / "dry_doc_on",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=True,
    )
    assert res_with_drift_flag["scope"] == "coverage"

    # Merge commit uses first parent (`sha^1..sha`), rename gives both paths identical patch,
    # mode-only edit normalizes to `""`, and root commit reports missing parent in `--window`!
    _git(repo, "checkout", "-b", "merge-target", db_sha)
    _git(repo, "merge", "--no-ff", "exact-pr", "-m", "Merge PR (#104)")
    merge_sha = _git(repo, "rev-parse", "HEAD")
    assert cbts_dryrun._resolve_commit_pair(repo, merge_sha) == (db_sha, merge_sha)
    assert cbts_dryrun._list_changed_files(repo, merge_sha) == [kda_rel]

    os.chmod(repo / py_rel, 0o755)
    _git(repo, "add", py_rel)
    _git(repo, "commit", "-m", "chmod only (#105)")
    chmod_sha = _git(repo, "rev-parse", "HEAD")
    c_files, c_diffs = cbts_dryrun._collect_pair_files_and_diffs(repo, merge_sha, chmod_sha)
    assert c_files == [py_rel]
    assert c_diffs[py_rel] == ""

    # Missing parent at root commit `db_sha` in `--window` reports error and continues!
    win_out = tmp_path / "dry_win"
    rc_win = cbts_dryrun._run(
        ref=exact_tip,
        window=5,
        filter_mode="all",
        limit=None,
        shas_arg=[],
        range_expr=None,
        coverage_db=str(stamped_db),
        out=str(win_out),
        repo_root=str(repo),
        keep_stale=False,
        native_mode="enabled",
    )
    assert rc_win == 0
    index_md = (win_out / "INDEX.md").read_text(encoding="utf-8")
    assert "pr-102" in index_md and "`coverage`" in index_md
    assert "pr-100" in index_md and "`ERROR`" in index_md

    # --- #29: `explain.py` read-only `tier.removed` rendering, simulation label, and no false skip ---
    _git(repo, "checkout", exact_tip)
    exp_res = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--sha",
            exact_tip,
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
            "--stage",
            "DGX_H100-PyTorch-1",
            "--show-kept",
        ],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "SIMULATION" in exp_res.output
    assert "('l0_h100', 0, 'unittest/test_kda.py') -> not omitted (impacted)" in exp_res.output
    assert (
        "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_res.output
    )
    assert not (repo / "cbts_test_db").exists()

    # With `--native-mode off`, `explain.py` refuses native changes (never claims `REMOVED`)!
    exp_off = runner.invoke(
        cbts_explain.main,
        ["--db", str(stamped_db), "--sha", exact_tip, "--repo-root", str(repo)],
    )
    assert exp_off.exit_code == 0
    assert "REFUSES" in exp_off.output
    assert "No removal claim" in exp_off.output

    # Shared block served by an uninstrumented second family is evaluated across ALL serving
    # families BEFORE `--stage` filtering (`#29`)!
    shared_groovy = tmp_path / "shared_L0_Test.groovy"
    shared_groovy.write_text(
        "x86TestConfigs = [\n"
        '  "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],\n'
        '  "DGX_B200-PyTorch-1": ["auto:dgx-b200-flex", "l0_h100", 1, 1],\n'
        "]\n",
        encoding="utf-8",
    )
    exp_shared = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--sha",
            exact_tip,
            "--repo-root",
            str(repo),
            "--groovy-file",
            str(shared_groovy),
            "--native-mode",
            "enabled",
            "--stage",
            "DGX_H100-PyTorch-1",
            "--show-kept",
        ],
    )
    assert exp_shared.exit_code == 0, exp_shared.output
    assert "candidate_omitted=0" in exp_shared.output
    assert "('l0_h100', 0, 'unittest/test_lora.py') -> not omitted" in exp_shared.output


def test_groovy_pipeline_native_wiring() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[4]
    mr_groovy = (repo_root / "jenkins" / "L0_MergeRequest.groovy").read_text(encoding="utf-8")
    assert re.search(r'@Field\s*\n\s*def\s+CBTS_NATIVE_MODE\s*=\s*"off"', mr_groovy)
    assert "--list-needed-diffs${nativeArgs}" in mr_groovy
    assert "python3 -m cbts.command main cbts_input.json${nativeArgs}" in mr_groovy
    assert (
        "def fetchNativeBuildGraphs(String helper, List<String> archs, String destDir" in mr_groovy
    )
    assert 'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", 120)' in mr_groovy
    assert 'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120)' in mr_groovy
    assert "def extractCbtsCoverageInputs(String covDir" in mr_groovy
    assert "cbts_pystart_spool_only" in mr_groovy
    assert not any(
        "fetch_build_artifact.sh" in ln for ln in mr_groovy.splitlines() if "|| true" in ln
    )

    # Verify the actual collection eligibility gate rejects pre-merge, `/bot run --post-merge`,
    # build-only dispatches (`GEN_POST_MERGE_BUILDS_ONLY`), and any `|| true` override (#03, #40).
    m_fn = re.search(
        r"def\s+isCbtsCoverageCollectionEligible\s*\(\s*testFilter\s*\)\s*\{(.*?)\n\}",
        mr_groovy,
        re.DOTALL,
    )
    assert m_fn is not None, (
        "Missing isCbtsCoverageCollectionEligible gate in L0_MergeRequest.groovy"
    )
    fn_body = m_fn.group(1)
    assert "|| true" not in fn_body
    assert "GEN_POST_MERGE_BUILDS_ONLY" in fn_body
    assert "genPostMergeBuildsOnly" in fn_body
    assert "env.JOB_NAME ==~ /.*PostMerge.*/" in fn_body
    assert "testFilter[(CBTS_COVERAGE)] = isCbtsCoverageCollectionEligible(testFilter)" in mr_groovy
    assert (
        'globalVars["cbts_coverage_collection"] = testFilter[(CBTS_COVERAGE)] ? "true" : "false"'
        in mr_groovy
    )

    build_groovy = (repo_root / "jenkins" / "Build.groovy").read_text(encoding="utf-8")
    assert "@Field\nboolean CBTS_COLLECTION_ENABLED = false" in build_groovy
    assert "if (cbtsGraphArch && CBTS_COLLECTION_ENABLED)" in build_groovy
    assert 'UPLOAD_PATH.contains("L0_PostMerge")' not in build_groovy
    assert "|| true" not in re.findall(r"if\s*\(cbtsGraphArch[^\n]*", build_groovy)[0]
    assert 'def cbtsGraphOut = "cbts_native_build_graph_${cbtsGraphArch}.json.gz"' in build_groovy
    assert "def uploadCbtsSidecarArtifacts(" in build_groovy
    assert "TensorRT-LLM-GH200.tar.gz" in build_groovy
    assert "TensorRT-LLM/attribution/cbts_native/libcbts_cuda_hook.so" in build_groovy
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
