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
"""Unit tests for pre-merge mechanical native file selector (`file-v3`), Tier-2 guards, and CLI."""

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
from cbts.coverage.collection.toolchain_probe import ToolchainFacts
from cbts.coverage.selection.native_file_selector import select_native_files
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB
from cbts.coverage.tier import _forced_source_scan_targets, apply_coverage_tier
from cbts.rules.base import PRInputs

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _enable_sqlite_uri_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CBTS_EXPECTED_COMMIT", raising=False)
    monkeypatch.delenv("gitlabCommit", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    orig_connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda db, *a, **kw: orig_connect(str(db), *a, **{**{"uri": True}, **kw}),
    )


def _unified_diff(path: str, pre: str, post: str) -> str:
    from_f = "/dev/null" if pre == "" else f"a/{path}"
    to_f = "/dev/null" if post == "" else f"b/{path}"
    return "".join(difflib.unified_diff(pre.splitlines(True), post.splitlines(True), from_f, to_f))


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _decide(sel: CoverageSelector, repo: Path, rel: str, pre: str, post: str):
    _write(repo, rel, post)
    return sel.decide([rel], {rel: _unified_diff(rel, pre, post)})


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(repo), check=True, capture_output=True, text=True, timeout=60
    ).stdout.strip()


def _merge_native_db(
    out_path: Path, leaves: list[str], graph: NativeBuildGraph, groovy_stages=None, extra_sql=None
) -> Path:
    con = merge_databases(leaves, str(out_path))
    if con.execute("SELECT 1 FROM process_diagnostic LIMIT 1").fetchone() is None:
        for (pid,) in con.execute(
            "SELECT id FROM process WHERE uid NOT LIKE '%/cbts_native_spool%'"
        ):
            con.executemany(
                "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, ?, ?)",
                [
                    (pid, "cbts_native_final", "1"),
                    (pid, "cbts_cuda_probe", "1"),
                    (pid, "cbts_torch_probe", "1"),
                    (pid, "cbts_cuda_dlsym", "0"),
                ],
            )
    flatten_native_portals_into_sqlite(con, graph, groovy_stages=groovy_stages)
    if extra_sql is not None:
        extra_sql(con)
        con.commit()
    con.close()
    return out_path


def _run_native_tier(pr: PRInputs, stages: dict, yaml_index, repo: Path, db: TouchDB):
    return apply_coverage_tier(
        pr,
        [],
        set(),
        stages,
        yaml_index,
        repo,
        db,
        native_mode="enabled",
        drift_changed_files=set(),
    )[0]


def _build_file_v1_db(tmp_path: Path) -> Path:
    leaf = tmp_path / ".cbtscov.L0_GPU.leaf.sqlite"
    touches = {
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
    }
    write_leaf_database(
        str(leaf),
        stage="L0_GPU",
        process_uid="L0_GPU/p1",
        touches=touches,
        outcomes={k: "passed" for k in touches},
        taints=set(),
    )
    kda_f, hdr_f, math_f = (
        "cpp/tensorrt_llm/kernels/kdaDecode.cu",
        "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
        "cpp/include/common/math.h",
    )
    lora_f, boot_f, zero_f = (
        "cpp/tensorrt_llm/runtime/loraCache.cpp",
        "cpp/tensorrt_llm/common/dlopenBoot.cpp",
        "cpp/tensorrt_llm/kernels/zeroTouch.cu",
    )
    mv2_f = "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu"
    kda_cone = (("kda_src",), ("kda_src", "th_common"))
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={kda_f, hdr_f, math_f, lora_f, boot_f, zero_f, mv2_f},
        object_files={
            "kda.o": {kda_f, hdr_f, math_f},
            "lora.o": {lora_f},
            "boot.o": {boot_f},
            "zero.o": {zero_f},
            "mv2_qwen.o": {mv2_f},
        },
        portal_to_objects={
            "cuda_kernel:kda_decode": {"kda.o"},
            "op_name:trtllm::lora_op": {"lora.o"},
            "op_name:mv2_qwen::qwen_attn": {"mv2_qwen.o"},
        },
        file_target_cones={
            kda_f: kda_cone,
            hdr_f: kda_cone,
            math_f: kda_cone,
            lora_f: (("lora_src",), ("lora_src",)),
            boot_f: (("common_src",), ("common_src",)),
            zero_f: (("zero_src",), ("zero_src",)),
        },
        dlopen_initializer_files={boot_f},
        mv2_family_files={"qwen": {mv2_f}},
    )
    return _merge_native_db(
        tmp_path / "cbts_touchmap.sqlite",
        [str(leaf)],
        graph,
        groovy_stages={"L0_GPU": Stage("L0_GPU", "l0_gpu", "x86", 1, 1)},
    )


def test_native_file_selector_narrowing_and_five_fail_closed_gates(tmp_path: Path) -> None:
    db_path = _build_file_v1_db(tmp_path)
    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    boot_rel = "cpp/tensorrt_llm/common/dlopenBoot.cpp"
    zero_rel = "cpp/tensorrt_llm/kernels/zeroTouch.cu"
    mv2_new_rel = "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/new_kernel.cu"
    mv2_cm_rel = "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/CMakeLists.txt"

    pre_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
    post_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 2;\n}\n'
    _write(repo, kda_rel, post_kda)
    kda_diff = _unified_diff(kda_rel, pre_kda, post_kda)

    with TouchDB.open(db_path) as db:
        res_off = CoverageSelector(db, repo, min_funcs=1, native_mode="off").decide(
            [kda_rel], {kda_rel: kda_diff}
        )
        assert not res_off.ok and "non-Python residual file" in res_off.reason

        sel_unknown_drift = CoverageSelector(db, repo, min_funcs=1, native_mode="enabled")
        res_unk = sel_unknown_drift.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_unk.ok and "native_db_drift_conflict" in res_unk.reason

        py_rel = "tensorrt_llm/py_entry.py"
        pre_py = "def run_kda():\n    return 1\n\ndef run_lora():\n    return 1\n"
        post_py = "def run_kda():\n    return 2\n\ndef run_lora():\n    return 1\n"
        assert _decide(sel_unknown_drift, repo, py_rel, pre_py, post_py).ok

        sel_on = CoverageSelector(
            db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )
        res_kda = sel_on.decide([kda_rel], {kda_rel: kda_diff})
        assert res_kda.ok, res_kda.reason
        assert res_kda.impacted == {"L0_GPU": {"unittest/test_kda.py"}}
        assert res_kda.skippable == {
            "L0_GPU": {"unittest/test_lora.py", "unittest/test_qwen_mv2.py"}
        }

        pre_hdr = (
            "constexpr int kAlpha = 1;\n"
            "inline int kda_inline(int v) {\n    return v + 1;\n}\n"
            "using ValAlias = int;\n"
        )
        post_hdr = (
            "constexpr int kAlpha = 1;\n"
            "inline int kda_inline(int v) {\n    return v + 2;\n}\n"
            "using ValAlias = int;\n"
        )
        res_hdr = _decide(sel_on, repo, hdr_rel, pre_hdr, post_hdr)
        assert res_hdr.ok and res_hdr.impacted == {"L0_GPU": {"unittest/test_kda.py"}}
        res_hdr_ce = _decide(
            sel_on,
            repo,
            hdr_rel,
            pre_hdr,
            "constexpr int kAlpha = 99;\ninline int kda_inline(int v) {\n    return v + 1;\n}\nusing ValAlias = int;\n",
        )
        assert not res_hdr_ce.ok and "native_binding_or_ctor_changed" in res_hdr_ce.reason
        res_hdr_def = _decide(
            sel_on,
            repo,
            hdr_rel,
            "constexpr int kAlpha = 1;\n#define CALL_K(v) kda_step(v)\n",
            "constexpr int kAlpha = 1;\n#define CALL_K(v) kda_step((v) + 1)\n",
        )
        assert not res_hdr_def.ok and "native_preprocessor_changed" in res_hdr_def.reason
        for pre_m, post_m in (
            (
                "constexpr int kAlpha = 1;\n#define KV(int) rcfg()\n",
                "constexpr int kAlpha = 1;\n#define KV (int) rcfg()\n",
            ),
            (
                'constexpr int kAlpha = 1;\n#pragma push_macro("A")\n#pragma pop_macro("A")\n',
                'constexpr int kAlpha = 1;\n#pragma push_macro("A")\n#pragma pop_macro("B")\n',
            ),
            (
                'constexpr int kAlpha = 1;\n#define S L "a"\n',
                'constexpr int kAlpha = 1;\n#define S L"a"\n',
            ),
        ):
            r_hm = _decide(sel_on, repo, hdr_rel, pre_m, post_m)
            assert not r_hm.ok and "native_preprocessor_changed" in r_hm.reason
        r_realign = _decide(
            sel_on,
            repo,
            kda_rel,
            "#define LOG(x)    \\\n    do_log(x)\nint kda_step(int x) {\n    return x;\n}\n",
            "#define LOG(x) \\\n  do_log(x)\nint kda_step(int x) {\n    return x + 1;\n}\n",
        )
        assert r_realign.ok
        r_vis_move = _decide(
            sel_on,
            repo,
            kda_rel,
            "#pragma GCC visibility push(hidden)\nint kda_step(int x) { return x; }\n#pragma GCC visibility pop\n",
            "#pragma GCC visibility push(hidden)\n#pragma GCC visibility pop\nint kda_step(int x) { return x; }\n",
        )
        assert not r_vis_move.ok and "native_preprocessor_changed" in r_vis_move.reason

        res_cmake = sel_on.decide(["cpp/CMakeLists.txt"], {"cpp/CMakeLists.txt": kda_diff})
        assert not res_cmake.ok and "native_untracked_or_build_file" in res_cmake.reason

        res_boot = _decide(
            sel_on,
            repo,
            boot_rel,
            "int boot() {\n    return 1;\n}\n",
            "int boot() {\n    return 2;\n}\n",
        )
        assert not res_boot.ok and "native_dlopen_initializer" in res_boot.reason

        fn_tail = "int kda_step(int x) {\n    return x;\n}\n"
        fn_tail1 = "int kda_step(int x) {\n    return x + 1;\n}\n"
        for bad_inc_pre, bad_inc_post in (
            (pre_kda, f'#include "kdaCommon.h"\n#include <cmath>\n{fn_tail1}'),
            (pre_kda, f'#include "kdaCommon.h"\n#include <math.h>\n{fn_tail1}'),
            (fn_tail1, f'#include "tensorrt_llm/kernels/kdaCommon.h"\n{fn_tail1}'),
            (
                f'/* c1 */ #include "untracked_a.h"\n/* c2 */ #include "untracked_b.h"\n{fn_tail}',
                f'/* c1 */ #include "untracked_b.h"\n/* c2 */ #include "untracked_a.h"\n{fn_tail}',
            ),
            (pre_kda, f'#include "kdaCommon.h"\n#include "kdaCommon.h"\n{fn_tail1}'),
            (
                f'#define CFG_X 1\n#include "kdaCommon.h"\n{fn_tail}',
                f'#include "kdaCommon.h"\n#define CFG_X 1\n{fn_tail}',
            ),
            (
                f'#define TRTLLM_ROUTING_CUSTOM_BLOCK_GROUP 0\n#include "kdaCommon.h"\n{fn_tail}',
                f'#define TRTLLM_ROUTING_CUSTOM_BLOCK_GROUP 1\n#include "kdaCommon.h"\n{fn_tail}',
            ),
            (
                f'#define HEADER "kdaCommon.h"\n#include HEADER\n{fn_tail}',
                f"#define HEADER <external.h>\n#include HEADER\n{fn_tail}",
            ),
            (
                f'#if 1\n#endif\n#include "kdaCommon.h"\n{fn_tail}',
                f'#if 1\n#include "kdaCommon.h"\n#endif\n{fn_tail}',
            ),
            (fn_tail, "#in\\\n" + f'clude "kda\\\nCommon.h"\n{fn_tail}'),
            (
                f'#include "kdaCommon.h"\n{fn_tail}',
                f'/* added comment */\n#include "kdaCommon.h"\n{fn_tail}',
            ),
            (
                f'/* c1\n */\n#include "kdaCommon.h"\n{fn_tail}',
                f'/* c1\n *\n */\n#include "kdaCommon.h"\n{fn_tail}',
            ),
            (
                f'// \\\nint hidden;\n#include "kdaCommon.h"\n{fn_tail}',
                f'//\nint hidden;\n#include "kdaCommon.h"\n{fn_tail}',
            ),
        ):
            res_inc = _decide(sel_on, repo, kda_rel, bad_inc_pre, bad_inc_post)
            assert not res_inc.ok and "native_include_topology_changed" in res_inc.reason

        pre_lic = f"/*\n * Copyright (c) 2022-2024, NVIDIA.\n */\n// Note 2024\n{pre_kda}"
        post_lic = f"/*\n * Copyright (c) 2022-2026, NVIDIA.\n */\n// Note 2026\n{post_kda}"
        res_lic = _decide(sel_on, repo, kda_rel, pre_lic, post_lic)
        assert not res_lic.ok and "native_include_topology_changed" in res_lic.reason

        sp_inc = "#in\\\n" + 'clude "kda\\\nCommon.h"\n'
        assert _decide(
            sel_on,
            repo,
            kda_rel,
            sp_inc + fn_tail1,
            sp_inc + "int kda_step(int x) {\n    return x + 2;\n}\n",
        ).ok

        lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
        pre_lora = "#define TMP_M 1\nint lora_op(int x, int mode = 0) {\n    return x + mode;\n}\n#undef TMP_M\n"
        post_lora = (
            "#define TMP_M 1\nint lora_op(int x, int mode = 0) {\n"
            "    bool const ok = (x == 1);\n    return ok ? (x + mode) : 0;\n}\n#undef TMP_M\n"
        )
        res_deg = _decide(sel_on, repo, lora_rel, pre_lora, post_lora)
        assert res_deg.ok and res_deg.impacted == {"L0_GPU": {"unittest/test_lora.py"}}
        # Adding, modifying, or reordering any `#define` / `#undef` in a TU declines uniformly
        res_tu_def = _decide(
            sel_on,
            repo,
            lora_rel,
            "int lora_op(int x, int mode = 0) {\n    return x + mode;\n}\n",
            post_lora,
        )
        assert not res_tu_def.ok and "native_preprocessor_changed" in res_tu_def.reason

        for unbal_pre, unbal_post in (
            (
                pre_kda,
                '#include "kdaCommon.h"\n#if 1\nint kda_step(int x) {\n'
                "#else\nint kda_step(int x) {{\n#endif\n    return x;\n}\n",
            ),
            (
                '#include "kdaCommon.h"\n#if COND\nvoid f() {\n#endif\n    int a = 1;\n#if COND\n}\n#endif\n',
                '#include "kdaCommon.h"\n#if COND\nvoid f() {\n#endif\n    int a = puts("x");\n#if COND\n}\n#endif\n',
            ),
        ):
            res_unbal = _decide(sel_on, repo, kda_rel, unbal_pre, unbal_post)
            assert not res_unbal.ok and "native_unparsable" in res_unbal.reason

        for unsafe_post in (
            f'#include "kdaCommon.h"\nNB_MODULE(_b, m) {{\n    reg_b(m);\n}}\n{fn_tail1}',
            f'#include "kdaCommon.h"\nstatic int g_dyn =\n    kda_step(1);\n{fn_tail1}',
            f'#include "kdaCommon.h"\nstruct Boot {{ Boot(); }};\nstatic Boot g_boot;\n{fn_tail1}',
        ):
            res_u = _decide(sel_on, repo, kda_rel, pre_kda, unsafe_post)
            assert not res_u.ok and "native_binding_or_ctor_changed" in res_u.reason

        _write(repo, kda_rel, post_kda)
        for bad_drift in (
            {"cpp/tensorrt_llm/runtime/loraCache.cpp"},
            {hdr_rel},
            {"examples/visual_gen/configs/flux3-fp4-1gpu.yaml"},
            {"jenkins/Build.groovy"},
            {"cpp/tensorrt_llm/kernels/zeroTouch.cu"},
        ):
            sel_bd = CoverageSelector(
                db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=bad_drift
            )
            res_bd = sel_bd.decide([kda_rel], {kda_rel: kda_diff})
            assert not res_bd.ok and "native_db_drift_conflict" in res_bd.reason, bad_drift

        sel_doc = CoverageSelector(
            db,
            repo,
            min_funcs=1,
            native_mode="enabled",
            drift_changed_files={"docs/source/overview.md", "README.md", "LICENSE"},
        )
        assert sel_doc.decide([kda_rel], {kda_rel: kda_diff}).ok

        res_zero = _decide(sel_on, repo, zero_rel, pre_kda, post_kda)
        assert not res_zero.ok and "native_zero_recorded_tests" in res_zero.reason

        post_mv2 = "__global__ void qwen_new_kernel() {}\n"
        res_mv2 = _decide(sel_on, repo, mv2_new_rel, "", post_mv2)
        assert res_mv2.ok and res_mv2.impacted == {"L0_GPU": {"unittest/test_qwen_mv2.py"}}
        # Unproved creation without `--- /dev/null` MUST fall back.
        res_mv2_unproved = sel_on.decide(
            [mv2_new_rel],
            {
                mv2_new_rel: f"--- a/{mv2_new_rel}\n+++ b/{mv2_new_rel}\n@@ -0,0 +1,1 @@\n+{post_mv2}"
            },
        )
        assert not res_mv2_unproved.ok and "native_no_diff" in res_mv2_unproved.reason
        # Collapsing a 2-line `#define`, `KV(int)` vs `KV (int)`, `__LINE__` shift, or `\r`/`\x0c` declines!
        for bad_pp_pre, bad_pp_post in (
            (
                "#define M \\\n    1\nint kda_step(int x) {\n    return __LINE__ + x;\n}\n",
                "#define M 1\nint kda_step(int x) {\n    return __LINE__ + x;\n}\n",
            ),
            (
                "#define KV(x) (x)\nint kda_step(int x) {\n    return x;\n}\n",
                "#define KV (x)\nint kda_step(int x) {\n    return x;\n}\n",
            ),
            (
                "int kda_step(int x) {\n    return __LINE__;\n}\n",
                "int kda_step(int x) {\n    int y = x;\n    return __LINE__ + y;\n}\n",
            ),
        ):
            r_pp = _decide(sel_on, repo, kda_rel, bad_pp_pre, bad_pp_post)
            assert not r_pp.ok and "native_preprocessor_changed" in r_pp.reason
        for bad_ch in ("\r", "\x0c"):
            _write(
                repo, kda_rel, f"/* x{bad_ch}y */\nint kda_step(int x) {{\n    return x + 2;\n}}\n"
            )
            r_ch = sel_on.decide(
                [kda_rel],
                {
                    kda_rel: "@@ -2,2 +2,2 @@\n int kda_step(int x) {\n-    return x + 1;\n+    return x + 2;\n"
                },
            )
            assert not r_ch.ok

        res_mv2_cm = _decide(sel_on, repo, mv2_cm_rel, "", "project(bad)\n")
        assert not res_mv2_cm.ok and "native_untracked_or_build_file" in res_mv2_cm.reason

        res_mv2_hunkless = sel_on.decide([mv2_new_rel], {mv2_new_rel: ""})
        assert not res_mv2_hunkless.ok and "native_no_diff" in res_mv2_hunkless.reason


def test_conditional_directives_removed_initializers_and_member_defaults(tmp_path: Path) -> None:
    """Verify conditional directives, mixed static-init deletions, and member defaults."""
    db_path = _build_file_v1_db(tmp_path)
    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    fn_x = "int kda_step(int x) {\n    return x;\n}\n"
    pre_plain = "int kda_step(int x) {\n    return x + 1;\n}\n"

    with TouchDB.open(db_path) as db:
        sel = CoverageSelector(
            db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )

        r_flip = _decide(
            sel,
            repo,
            kda_rel,
            f"#if 0\nstatic int g_reg = register_feature();\n#endif\n{fn_x}",
            f"#if 1\nstatic int g_reg = register_feature();\n#endif\n{fn_x}",
        )
        assert not r_flip.ok and "native_preprocessor_changed" in r_flip.reason

        r_move = _decide(sel, repo, kda_rel, f"#if 0\n#endif\n{fn_x}", f"#if 0\n{fn_x}#endif\n")
        assert not r_move.ok and "native_preprocessor_changed" in r_move.reason

        assert _decide(
            sel,
            repo,
            kda_rel,
            f"{pre_plain}#if 0\nint unused();\n#endif\n",
            "int kda_step(int x) {\n    return x + 2;\n}\n#if 0\nint unused();\n#endif\n",
        ).ok

        r_uly = _decide(
            sel,
            repo,
            kda_rel,
            'TORCH_LIBRARY_IMPL(trtllm, CUDA, m) {\n#if ENABLE_MULTI_DEVICE\n    m.impl("op", &kda_step);\n#endif\n}\n',
            'TORCH_LIBRARY_IMPL(trtllm, CUDA, m) {\n#if 0\n    m.impl("op", &kda_step);\n#endif\n}\n',
        )
        assert not r_uly.ok and "native_preprocessor_changed" in r_uly.reason

        r_elif = _decide(
            sel,
            repo,
            kda_rel,
            f'#if 0\n#include <ext_a.h>\n#elif 1\n#include "kdaCommon.h"\n#endif\n{fn_x}',
            f'#if 0\n#include <ext_a.h>\n#elif 0\n#include "kdaCommon.h"\n#endif\n{fn_x}',
        )
        assert not r_elif.ok and (
            "native_include_topology_changed" in r_elif.reason
            or "native_preprocessor_changed" in r_elif.reason
        )

        r_hif = _decide(
            sel,
            repo,
            hdr_rel,
            "inline int h_fn(int x) {\n#if 0\n    return 0;\n#endif\n    return x;\n}\n",
            "inline int h_fn(int x) {\n#if 1\n    return 0;\n#endif\n    return x;\n}\n",
        )
        assert not r_hif.ok and "native_preprocessor_changed" in r_hif.reason

        pre_intra = (
            "#if ENABLE_MULTI_DEVICE\nint get_comm(int r) {\n    int id = r + 1;\n"
            "#if defined(_WIN32)\n    id += 2;\n#else\n    id += 3;\n#endif\n    return id;\n}\n#endif\n"
        )
        post_intra = (
            "#if ENABLE_MULTI_DEVICE\nint get_comm(int r) {\n#if defined(_WIN32)\n"
            "    r += 2;\n#else\n    r += 3;\n#endif\n    int id = r + 1;\n    return id;\n}\n#endif\n"
        )
        r_intra = _decide(sel, repo, kda_rel, pre_intra, post_intra)
        assert not r_intra.ok and "native_preprocessor_changed" in r_intra.reason

        pre_with_puts = f'static int g_obs = puts("loaded");\n{pre_plain}'
        post_rm_mixed = "int kda_step(int x) {\n    return x + 9;\n}\n"
        for cand_post in (pre_plain, post_rm_mixed):
            r_rm = _decide(sel, repo, kda_rel, pre_with_puts, cand_post)
            assert not r_rm.ok and "native_binding_or_ctor_changed" in r_rm.reason

        _write(repo, kda_rel, post_rm_mixed)
        r_coord = sel.decide(
            [kda_rel],
            {
                kda_rel: "@@ -50,2 +1,2 @@\n int kda_step(int x) {\n-    return x + 1;\n+    return x + 9;\n"
            },
        )
        assert not r_coord.ok and "native_no_diff" in r_coord.reason

        r_ext = _decide(sel, repo, kda_rel, pre_plain, f'extern "C" {{\n{pre_plain}}}\n')
        assert not r_ext.ok and "native_binding_or_ctor_changed" in r_ext.reason

        r_cont = _decide(
            sel,
            repo,
            kda_rel,
            f'// \\\nstatic int g_sneak = puts("hi");\n{fn_x}',
            f'//\nstatic int g_sneak = puts("hi");\n{fn_x}',
        )
        assert not r_cont.ok and "native_binding_or_ctor_changed" in r_cont.reason

        for pre_41, post_41 in (
            (pre_plain, 'extern "C" int ext_api(int x);\n' + pre_plain),
            ('extern "C" int ext_api(int x);\n' + pre_plain, pre_plain),
            (pre_plain, 'extern "C" ' + pre_plain),
            (
                '/* static int g_hid = puts("x"); */\n' + pre_plain,
                'static int g_hid = puts("x");\n' + pre_plain,
            ),
            (
                "struct Box {\n    int v;\n};\n" + pre_plain,
                "struct Box {\n    int v;\n    Box() { v = 1; }\n};\n" + pre_plain,
            ),
            (
                "struct Box {\n    int v;\n    Box();\n};\n" + pre_plain,
                "struct Box {\n    int v;\n};\n" + pre_plain,
            ),
        ):
            r_41 = _decide(sel, repo, kda_rel, pre_41, post_41)
            assert not r_41.ok and "native_binding_or_ctor_changed" in r_41.reason

        assert _decide(
            sel,
            repo,
            kda_rel,
            'extern "C" int kda_step(int x) { return x + 1; }\n',
            'extern "C" int kda_step(int x) { return x + 2; }\n',
        ).ok
        reg_tail = 'TORCH_LIBRARY(trtllm_kda, m) {\n    m.def("step", &kda_step);\n}\n'
        assert _decide(
            sel,
            repo,
            kda_rel,
            pre_plain + reg_tail,
            "int kda_step(int x) {\n    return x + 2;\n}\n" + reg_tail,
        ).ok
        assert _decide(
            sel,
            repo,
            kda_rel,
            "int kda_step(int x) { return x + 1; }\n",
            "int kda_step(int x) { return x + 2; }\n",
        ).ok

        hdr_a = "struct HeaderCfg {\n    char mode = 'a';\n    int apply(int v) const { return v + 1; }\n};\n"
        hdr_b = "struct HeaderCfg {\n    char mode = 'b';\n    int apply(int v) const { return v + 1; }\n};\n"
        r_ab = _decide(sel, repo, hdr_rel, hdr_a, hdr_b)
        assert not r_ab.ok and "native_binding_or_ctor_changed" in r_ab.reason
        r_ba = _decide(sel, repo, hdr_rel, hdr_b, hdr_a)
        assert not r_ba.ok and "native_binding_or_ctor_changed" in r_ba.reason
        assert _decide(
            sel,
            repo,
            hdr_rel,
            hdr_a,
            "struct HeaderCfg {\n    char mode = 'a';\n    int apply(int v) const { return v + 2; }\n};\n",
        ).ok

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
            (
                "struct K {\n    DECLARE_MACRO_DEFAULTS()\n    int a;\n};\n",
                "struct K {\n    DECLARE_MACRO_DEFAULTS()\n    int a[2];\n};\n",
                "native_binding_or_ctor_changed",
            ),
        ):
            r_mem = _decide(sel, repo, hdr_rel, pre_m, post_m)
            assert not r_mem.ok and expected_tag in r_mem.reason

        pre_smem = f"struct FwdSmemPlan {{\n    alignas(16) float ws_stats[4][8];\n    int tmem_base;\n}};\n{pre_plain}"
        post_smem = (
            "struct FwdSmemPlan {\n    alignas(16) float ws_stats[2][4][8];\n    int tmem_base;\n};\n"
            "int kda_step(int x) {\n    return x + 2;\n}\n"
        )
        assert _decide(sel, repo, kda_rel, pre_smem, post_smem).ok


def test_list_needed_diffs_includes_native_only_when_enabled() -> None:
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[4] / "jenkins/scripts/cbts")}
    cmd = [sys.executable, "-m", "cbts.command", "main", "--list-needed-diffs"]
    off_out = subprocess.run(
        cmd, capture_output=True, text=True, check=True, env=env, timeout=60
    ).stdout.splitlines()
    assert "**/*.cu" not in off_out
    on_out = subprocess.run(
        [*cmd, "--native-mode", "enabled"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=60,
    ).stdout.splitlines()
    assert "**/*.cu" in on_out and "**/*.cpp" in on_out and "**/*.h" in on_out


def test_cpu_missing_arch_guard_and_gpu_independence_with_cautious_fusion(tmp_path: Path) -> None:
    """Verify host-arch guard (including empty archs) and per-split & dlsym guards."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    k_sm90 = "test_unittests.py::test_unittests_v2[unittest/t_sm90.py]"
    k_sm100 = "test_unittests.py::test_unittests_v2[unittest/t_sm100.py]"
    both_ok = {k_sm90: "passed", k_sm100: "passed"}

    for split_id in (1, 2):
        write_leaf_database(
            str(cov_dir / f".cbtscov.h100_{split_id}.sqlite"),
            stage=f"DGX_H100-PyTorch-{split_id}",
            process_uid=f"h100_{split_id}/p1",
            touches={
                k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
                k_sm100: {*filler},
            },
            outcomes=both_ok,
        )
        write_leaf_database(
            str(cov_dir / f".cbtscov.b200_{split_id}.sqlite"),
            stage=f"DGX_B200-PyTorch-{split_id}",
            process_uid=f"b200_{split_id}/p1",
            touches={
                k_sm90: {*filler},
                k_sm100: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm100_k"), *filler},
            },
            outcomes=both_ok,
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
        outcomes=both_ok,
    )

    all_leaves = [str(p) for p in sorted(cov_dir.glob("*.sqlite"))]
    sm90_rel, sm100_rel = "cpp/tensorrt_llm/kernels/sm90.cu", "cpp/tensorrt_llm/kernels/sm100.cu"
    drv_rel = "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp"
    portals = {"cuda_kernel:sm90_k": {"sm90.o"}, "cuda_kernel:sm100_k": {"sm100.o"}}

    merged_no_arch = _merge_native_db(
        tmp_path / "no_arch.sqlite",
        all_leaves,
        NativeBuildGraph(
            host_archs=set(),
            known_files={sm90_rel, sm100_rel},
            object_files={"sm90.o": {sm90_rel}, "sm100.o": {sm100_rel}},
            portal_to_objects=portals,
        ),
    )
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={sm90_rel, sm100_rel, drv_rel},
        object_files={"sm90.o": {sm90_rel, drv_rel}, "sm100.o": {sm100_rel}},
        portal_to_objects=portals,
    )
    merged_x86_only = _merge_native_db(tmp_path / "x86_only.sqlite", all_leaves, g_x86)

    repo = tmp_path / "repo"
    pre_cu, post_cu = (
        "void run_sm100() {\n    int a = 1;\n}\n",
        "void run_sm100() {\n    int a = 2;\n}\n",
    )
    _write(repo, sm100_rel, post_cu)
    _write(repo, drv_rel, post_cu)
    diff_cu, diff_drv = (
        _unified_diff(sm100_rel, pre_cu, post_cu),
        _unified_diff(drv_rel, pre_cu, post_cu),
    )

    stages = {
        "DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "h100_yml", "x86", 1, 2),
        "DGX_B200-PyTorch-1": Stage("DGX_B200-PyTorch-1", "b200_yml", "x86", 1, 2),
        "A10-PyTorch-1": Stage("A10-PyTorch-1", "a10_yml", "x86", 1, 1),
        "GH200-PyTorch-1": Stage("GH200-PyTorch-1", "gh200_yml", "sbsa", 1, 1),
        "DGX_H100-PyTorch-2": Stage("DGX_H100-PyTorch-2", "shared_yml", "x86", 2, 2),
        "DGX_B200-PyTorch-2": Stage("DGX_B200-PyTorch-2", "shared_yml", "x86", 2, 2),
    }
    both_t = ["unittest/t_sm90.py", "unittest/t_sm100.py"]
    yaml_index = SimpleNamespace(
        blocks=[
            Block("h100_yml", 0, {}, both_t),
            Block("b200_yml", 0, {}, both_t),
            Block("a10_yml", 0, {}, ["unittest/t_sm100.py"]),
            Block("gh200_yml", 0, {}, both_t),
            Block("shared_yml", 0, {}, both_t),
        ]
    )
    pr = PRInputs(
        changed_files=[sm100_rel], diffs={sm100_rel: diff_cu}, raw_diffs={sm100_rel: diff_cu}
    )
    pr_drv = PRInputs(
        changed_files=[drv_rel], diffs={drv_rel: diff_drv}, raw_diffs={drv_rel: diff_drv}
    )

    with TouchDB.open(merged_no_arch) as db0:
        res_empty_arch = _run_native_tier(pr, stages, yaml_index, repo, db0)
        assert res_empty_arch is not None and res_empty_arch.removed == {}

    with TouchDB.open(merged_x86_only) as db:
        res_tier = _run_native_tier(pr, stages, yaml_index, repo, db)
        assert res_tier is not None
        assert res_tier.removed.get(("h100_yml", 0)) == set(both_t)
        assert res_tier.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}
        assert res_tier.removed.get(("shared_yml", 0)) == {"unittest/t_sm90.py"}
        assert ("a10_yml", 0) not in res_tier.removed and ("gh200_yml", 0) not in res_tier.removed

        stages_missing = {
            **stages,
            "DGX_H100-PyTorch-3": Stage("DGX_H100-PyTorch-3", "h100_yml", "x86", 3, 3),
        }
        res_unaccounted = _run_native_tier(pr, stages_missing, yaml_index, repo, db)
        assert res_unaccounted is not None
        assert ("h100_yml", 0) not in res_unaccounted.removed and (
            "shared_yml",
            0,
        ) not in res_unaccounted.removed
        assert res_unaccounted.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}

        res_drv_unhooked = _run_native_tier(pr_drv, stages, yaml_index, repo, db)
        assert res_drv_unhooked is not None and res_drv_unhooked.removed == {}

    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={sm90_rel, sm100_rel, drv_rel},
        object_files={"sm90.o": {sm90_rel, drv_rel}, "sm100.o": {sm100_rel}},
        portal_to_objects=portals,
    )
    merged_both = _merge_native_db(
        tmp_path / "both_archs.sqlite",
        all_leaves,
        NativeBuildGraph.merge([g_x86, g_arm]),
        extra_sql=lambda c: c.execute(
            "INSERT OR REPLACE INTO meta VALUES ('native_cuda_dlsym_hook', '1')"
        ),
    )
    with TouchDB.open(merged_both) as db2:
        res_both = _run_native_tier(pr, stages, yaml_index, repo, db2)
        assert res_both is not None
        assert res_both.removed.get(("gh200_yml", 0)) == set(both_t)
        assert "GH200-PyTorch-1" in res_both.dropped

        res_drv_hooked = _run_native_tier(pr_drv, stages, yaml_index, repo, db2)
        assert res_drv_hooked is not None and res_drv_hooked.removed.get(("b200_yml", 0)) == set(
            both_t
        )


def test_collection_empty_id_portals_and_source_reading_test_retention(tmp_path: Path) -> None:
    """Verify empty-ID collection touches unresolved portals, and dynamic AST discovery."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()

    t_caller = "test_unittests.py::test_unittests_v2[unittest/test_caller.py]"
    t_reuser = "test_unittests.py::test_unittests_v2[unittest/test_reuser.py]"
    raw_lora_b200 = "unittest/_torch/peft/test_fp8_lora_grouped_gemm_regressions.py"
    raw_lora_h100 = "unittest/_torch/peft"
    glm_dir = "unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4"
    raw_glm_b200 = f"{glm_dir} --ignore={glm_dir}/comm/test_modeling_v2_mhc_ar_boundary.py"
    t_lora = f"test_unittests.py::test_unittests_v2[{raw_lora_b200}]"
    t_lora_other = f"test_unittests.py::test_unittests_v2[{raw_lora_h100}]"
    t_glm = f"test_unittests.py::test_unittests_v2[{raw_glm_b200}]"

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
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={delay_rel, lamport_rel},
        object_files={"kda.o": {delay_rel, lamport_rel}},
        portal_to_objects={"cuda_kernel:kda_decode": {"kda.o"}},
    )

    def _seed_py_row(con: sqlite3.Connection) -> None:
        f_id = con.execute("INSERT INTO file(path) VALUES (?)", (ar_py_rel,)).lastrowid
        s_id = con.execute(
            "INSERT INTO symbol(file_id, qualname) VALUES (?, 'alloc_ws')", (f_id,)
        ).lastrowid
        for (cs_id,) in con.execute("SELECT id FROM case_stage WHERE test=?", (t_caller,)):
            con.execute(
                "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)", (cs_id, s_id)
            )

    merged = _merge_native_db(
        tmp_path / "portal_touchmap.sqlite",
        [str(p) for p in sorted(cov_dir.glob("*.sqlite"))],
        graph,
        extra_sql=_seed_py_row,
    )

    repo = tmp_path / "repo"
    pre_c, post_c = (
        "int kern_fn(int x) {\n    return x + 1;\n}\n",
        "int kern_fn(int x) {\n    return x + 2;\n}\n",
    )
    pre_py, post_py = "def alloc_ws():\n    return 1\n", "def alloc_ws():\n    return 2\n"
    _write(repo, delay_rel, post_c)
    _write(repo, lamport_rel, post_c)
    _write(repo, ar_py_rel, post_py)
    _write(repo, "cpp/tensorrt_llm/kernels/xqa/mha.cu", "void f() { CUDADriverWrapper d; }\n")
    # Synthetic source-reading Python tests in `repo/tests/...` for end-to-end dynamic AST discovery
    _write(
        repo,
        f"tests/{raw_lora_b200}",
        "from pathlib import Path\n_K = Path(__file__).resolve().parents[4] / 'cpp/tensorrt_llm/kernels'\n"
        "def test_lora_src():\n    return [p.read_text() for p in _K.iterdir() if p.suffix in {'.cu', '.h'}]\n",
    )
    _write(
        repo,
        f"tests/{glm_dir}/comm/test_modeling_v2_glm53_fp8_lamport_layout.py",
        "from pathlib import Path\n_R = Path(__file__).resolve().parents[8]\n"
        "def test_lamport():\n"
        f"    (_R / {lamport_rel!r}).read_text()\n"
        f"    (_R / {ar_py_rel!r}).read_text()\n",
    )
    _write(
        repo,
        f"tests/{glm_dir}/comm/test_modeling_v2_mhc_ar_boundary.py",
        "def test_mhc():\n    assert True\n",
    )

    diff_delay = _unified_diff(delay_rel, pre_c, post_c)
    pr_delay = PRInputs([delay_rel], {delay_rel: diff_delay}, {delay_rel: diff_delay})
    with TouchDB.open(merged) as db:
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        dec = sel.decide([delay_rel], {delay_rel: diff_delay})
        assert dec.ok
        assert "DGX_H100-PyTorch" not in dec.skippable
        assert t_reuser in dec.impacted["DGX_B200-PyTorch"]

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
        tier_delay = _run_native_tier(pr_delay, b200_stages, b200_idx, repo, db)
        assert tier_delay is not None and tier_delay.removed.get(("b200_yml", 0)) == {raw_glm_b200}

        diff_lamp = _unified_diff(lamport_rel, pre_c, post_c)
        tier_lamp = _run_native_tier(
            PRInputs([lamport_rel], {lamport_rel: diff_lamp}, {lamport_rel: diff_lamp}),
            b200_stages,
            b200_idx,
            repo,
            db,
        )
        assert tier_lamp is not None and raw_glm_b200 not in tier_lamp.removed.get(
            ("b200_yml", 0), set()
        )

        diff_ar_py = _unified_diff(ar_py_rel, pre_py, post_py)
        pr_ar_mix = PRInputs(
            [ar_py_rel, delay_rel],
            {ar_py_rel: diff_ar_py, delay_rel: diff_delay},
            {ar_py_rel: diff_ar_py, delay_rel: diff_delay},
        )
        tier_ar_mix = _run_native_tier(pr_ar_mix, b200_stages, b200_idx, repo, db)
        assert tier_ar_mix is not None and raw_glm_b200 not in tier_ar_mix.removed.get(
            ("b200_yml", 0), set()
        )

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
    h100_merged = _merge_native_db(tmp_path / "h100_clean.sqlite", [str(h100_clean_leaf)], graph)
    with TouchDB.open(h100_merged) as db_h:
        h100_stages = {"DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "l0_h100", "x86", 1, 1)}
        h100_idx = SimpleNamespace(
            blocks=[Block("l0_h100", 0, {}, ["unittest/test_caller.py", raw_lora_h100])]
        )
        tier_h100 = _run_native_tier(pr_delay, h100_stages, h100_idx, repo, db_h)
        assert tier_h100 is not None and raw_lora_h100 not in tier_h100.removed.get(
            ("l0_h100", 0), set()
        )

    s1_facts = ToolchainFacts(
        source_scan_prefix_map={
            "cpp/tensorrt_llm/kernels/*.cu": (raw_lora_b200,),
            "cpp/tensorrt_llm/kernels/*.h": (raw_lora_b200,),
        }
    )
    assert (
        _forced_source_scan_targets(["cpp/tensorrt_llm/kernels/kdaDecode/kdaDecode.cu"], s1_facts)
        == set()
    )
    assert _forced_source_scan_targets([delay_rel], s1_facts) == {raw_lora_b200}


def test_whitebox_adversarial_defenses_and_cpp_wrapper_retention(tmp_path: Path) -> None:
    """Verify closures for white-box security findings, disjoint CMake drift, and C++ wrappers."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    leaf = tmp_path / ".cbtscov.gpu.sqlite"
    k_kda = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
    k_lora = "test_unittests.py::test_unittests_v2[unittest/test_lora.py]"
    k_cpp_wrap = "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"
    write_leaf_database(
        str(leaf),
        stage="RTX5090-PyTorch-1",
        process_uid="rtx/p1",
        touches={
            k_kda: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            k_lora: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"), *filler},
            k_cpp_wrap: {*filler},
        },
        outcomes={k_kda: "passed", k_lora: "passed", k_cpp_wrap: "passed"},
    )
    kda_rel, hdr_rel = (
        "cpp/tensorrt_llm/kernels/kdaDecode.cu",
        "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
    )
    lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
    clean_dup, dirty_dup = (
        "cpp/include/dir_clean/dup_cfg.h",
        "cpp/tensorrt_llm/private_dir/dup_cfg.h",
    )
    kda_cone = (("kda_src",), ("kda_src", "th_common"))
    merged = _merge_native_db(
        tmp_path / "wb_touchmap.sqlite",
        [str(leaf)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel, hdr_rel, clean_dup, dirty_dup, lora_rel},
            object_files={
                "kda.o": {kda_rel, hdr_rel},
                "lora.o": {lora_rel, clean_dup},
                "dirty.o": {dirty_dup},
            },
            portal_to_objects={
                "cuda_kernel:kda_decode": {"kda.o"},
                "op_name:trtllm::lora_op": {"lora.o"},
            },
            file_target_cones={
                kda_rel: kda_cone,
                "cpp/tensorrt_llm/kernels/CMakeLists.txt": kda_cone,
                "cpp/tensorrt_llm/flash_mla/CMakeLists.txt": (("flash_mla",), ("flash_mla",)),
            },
            dlopen_initializer_files={dirty_dup},
            weak_hook_symbols={"custom_weak_hook"},
        ),
    )

    repo = tmp_path / "repo"
    pre_kda = "int kda_step(int x) {\n    return x + 1;\n}\n"
    with TouchDB.open(merged) as db:
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        safe_struct = (
            "struct TileCfg {\n    static constexpr int kTile = 64;\n    int pad;\n    TileCfg(int p);\n};\n"
            "int kda_step(int x) {\n    return x + TileCfg::kTile;\n}\n"
        )
        assert _decide(sel, repo, kda_rel, pre_kda, safe_struct).ok

        for attack_src in (
            f"struct Evil {{\n    static inline int s_boot = kda_step(1);\n}};\n{pre_kda}",
            f"struct AutoBoot {{ AutoBoot(); }};\nstruct Evil {{\n    inline static AutoBoot s_b;\n}};\n{pre_kda}",
            f"CUSTOM_OP_REGISTER(kda_step);\n{pre_kda}",
            f"namespace sub {{\nCUSTOM_NO_SEMI_INIT(kda_step)\n}}\n{pre_kda}",
        ):
            r_att = _decide(sel, repo, kda_rel, pre_kda, attack_src)
            assert not r_att.ok and "native_binding_or_ctor_changed" in r_att.reason

        r_hflip = _decide(
            sel,
            repo,
            hdr_rel,
            "#define FLAG 0\ninline int h_fn(int x) {\n    return x;\n}\n",
            "#define FLAG 1\ninline int h_fn(int x) {\n    return x;\n}\n",
        )
        assert not r_hflip.ok and "native_preprocessor_changed" in r_hflip.reason

        r_shad = _decide(sel, repo, kda_rel, pre_kda, f'#include "dup_cfg.h"\n{pre_kda}')
        assert not r_shad.ok and "native_include_topology_changed" in r_shad.reason

        r_weak = _decide(
            sel,
            repo,
            kda_rel,
            pre_kda,
            f"int custom_weak_hook(int v) {{\n    return v + 99;\n}}\n{pre_kda}",
        )
        assert not r_weak.ok and "weak_symbol_override:custom_weak_hook" in r_weak.reason

        post_clean = "int kda_step(int x) {\n    return x + 5;\n}\n"
        _write(repo, kda_rel, post_clean)
        clean_diff = _unified_diff(kda_rel, pre_kda, post_clean)
        for cm_drift in ("cpp/tensorrt_llm/flash_mla/CMakeLists.txt", "cpp/CMakeLists.txt"):
            assert (
                not CoverageSelector(
                    db, repo, native_mode="enabled", drift_changed_files={cm_drift}
                )
                .decide([kda_rel], {kda_rel: clean_diff})
                .ok
            )

        stages = {"RTX5090-PyTorch-1": Stage("RTX5090-PyTorch-1", "rtx_yml", "x86", 1, 1)}
        yaml_index = SimpleNamespace(
            blocks=[
                Block(
                    "rtx_yml", 0, {}, ["unittest/test_kda.py", "unittest/test_lora.py", k_cpp_wrap]
                )
            ]
        )
        res_tier = _run_native_tier(
            PRInputs([kda_rel], {kda_rel: clean_diff}, {kda_rel: clean_diff}),
            stages,
            yaml_index,
            repo,
            db,
        )
        assert res_tier is not None and res_tier.removed.get(("rtx_yml", 0)) == {
            "unittest/test_lora.py"
        }


def test_closed_world_cpp_grammar_and_shard_health_and_shallow_drift(tmp_path: Path) -> None:
    """Verify closed-world C++20/CUDA grammar, per-shard GPU probe guard, and fail-closed drift."""
    shallow = tmp_path / "shallow"
    shallow.mkdir()
    assert (
        cbts_main._resolve_drift_files(
            shallow, {"commit": "1111111", "base_commit": "2222222", "drift": 9}, "1111111"
        )
        is None
    )
    assert cbts_main._resolve_drift_files(shallow, {}, "1111111") is None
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
            shallow, {"commit": "1111111", "base_commit": "1111111", "drift": 0}, "1111111"
        )
        == set()
    )

    s1, s2 = tmp_path / "s1.sqlite", tmp_path / "s2.sqlite"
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
    cu_rel = "cpp/tensorrt_llm/kernels/k1.cu"
    merged = _merge_native_db(
        tmp_path / "merged.sqlite",
        [str(s1), str(s2)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={cu_rel},
            object_files={"k1.o": {cu_rel}},
            portal_to_objects={"cuda_kernel:k1": {"k1.o"}},
        ),
    )

    repo = tmp_path / "repo"
    pre_cu = (
        "TRTLLM_NAMESPACE_BEGIN\nnamespace kernels {\n"
        "int run_k(int x) {\n    return x;\n}\n}\nTRTLLM_NAMESPACE_END\n"
    )
    with TouchDB.open(merged) as db:
        assert "A10-PyTorch" not in db.native_covered_stage_families()
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        pos_cu = (
            "TRTLLM_NAMESPACE_BEGIN\nnamespace kernels {\nstruct Shared { alignas(16) float buf[4]; };\n"
            "template <typename T, int N = 4>\n__global__ void __launch_bounds__(N * sizeof(T), 1) kern(T* p) {\n"
            '    asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(*p) : "l"(p));\n}\n'
            "template __global__ void kern<int, 4>(int*);\n"
            "int run_k(int x) {\n    return x + 1;\n}\n}\nTRTLLM_NAMESPACE_END\n"
        )
        assert _decide(sel, repo, cu_rel, pre_cu, pos_cu).ok

        # Brand-agnostic `*_NAMESPACE_BEGIN` / `*_NAMESPACE_END` macros also narrow cleanly
        pre_gen = "ACME_CUDA_NAMESPACE_BEGIN\nint run_k(int x) {\n    return x;\n}\nACME_CUDA_NAMESPACE_END\n"
        post_gen = "ACME_CUDA_NAMESPACE_BEGIN\nint run_k(int x) {\n    return x + 1;\n}\nACME_CUDA_NAMESPACE_END\n"
        assert _decide(sel, repo, cu_rel, pre_gen, post_gen).ok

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
            assert not _decide(sel, repo, cu_rel, pre_cu, pre_cu + bad_snippet).ok, bad_snippet


def test_preflight_finality_artifact_rename_drift_dryrun_and_explain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify preflight finality rename drift & sidecar binding dryrun explain."""
    repo = tmp_path / "git_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "cbts@example.com")
    _git(repo, "config", "user.name", "CBTS Test")

    _write(
        repo,
        "tests/integration/test_lists/test-db/l0_h100.yml",
        "l0_h100:\n- tests:\n  - unittest/test_kda.py\n  - unittest/test_lora.py\n",
    )
    _write(
        repo,
        "jenkins/L0_Test.groovy",
        'x86TestConfigs = [\n  "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],\n]\n',
    )

    kda_rel, py_rel, ren_src = (
        "cpp/tensorrt_llm/kernels/kdaDecode.cu",
        "tensorrt_llm/functional.py",
        "cpp/tensorrt_llm/kernels/old_moved.cu",
    )
    pre_kda, post_kda = (
        "int kda_step(int x) {\n    return x + 1;\n}\n",
        "int kda_step(int x) {\n    return x + 2;\n}\n",
    )
    _write(repo, kda_rel, pre_kda)
    _write(repo, ren_src, "int moved_fn() { return 1; }\n")
    _write(repo, py_rel, "def func_a():\n    return 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "db-producing-commit (#100)")
    db_sha = _git(repo, "rev-parse", "HEAD")

    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    leaf_db = tmp_path / "leaf.sqlite"
    t_kda = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
    t_lora = "test_unittests.py::test_unittests_v2[unittest/test_lora.py]"
    write_leaf_database(
        str(leaf_db),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={
            t_kda: {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"),
                (py_rel, "func_a"),
                *filler,
            },
            t_lora: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"), *filler},
        },
        outcomes={t_kda: "passed", t_lora: "passed"},
    )
    stamped_db = _merge_native_db(
        tmp_path / "stamped.sqlite",
        [str(leaf_db)],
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
        extra_sql=lambda c: c.execute(
            "INSERT OR REPLACE INTO meta VALUES ('commit', ?)", (db_sha,)
        ),
    )
    unstamped_db = _merge_native_db(
        tmp_path / "unstamped.sqlite",
        [str(leaf_db)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel},
            object_files={"kda.o": {kda_rel}},
            portal_to_objects={"cuda_kernel:kda_decode": {"kda.o"}},
        ),
    )

    conflicting_meta = _write(
        tmp_path,
        "conflict_meta.json",
        json.dumps(
            {
                "build": 999,
                "patch_apply_status": "conflict",
                "coverage_decline_reason": "coverage tier declined: META_CONFLICT_SENTINEL",
                "coverage_decline_category": "compatibility_conflict",
            }
        ),
    )
    db_opened = False

    def _forbid_open(_p: str):
        nonlocal db_opened
        db_opened = True
        raise AssertionError("open_db must not be called when coverage_preflight declines")

    monkeypatch.setattr(cbts_main, "open_db", _forbid_open)
    runner = CliRunner()

    post_py = "def func_a():\n    return 2\n"
    _write(repo, py_rel, post_py)
    py_diff = _unified_diff(py_rel, "def func_a():\n    return 1\n", post_py)
    _write(repo, "requirements.txt", "numpy==2.0\n")
    req_diff = _unified_diff("requirements.txt", "", "numpy==2.0\n")
    new_cu = "cpp/tensorrt_llm/kernels/brandNew.cu"
    _write(repo, new_cu, "int brand_new() { return 1; }\n")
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
        in_json = _write(tmp_path, "bad_in.json", json.dumps(bad_payload))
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
        assert res_cli.exit_code == 0 and not db_opened
        dec_json = json.loads(res_cli.stdout)
        assert dec_json["scope"] is None and dec_json["coverage_db_build"] is None
        assert "META_CONFLICT_SENTINEL" not in dec_json["coverage_decline_reason"]
        fb_entry = [r for r in dec_json["reasons"] if r.get("source") == "fallback"][0]
        assert fb_entry.get("coverage_declined") == dec_json["coverage_decline_reason"]

    elig_in = _write(
        tmp_path,
        "elig_in.json",
        json.dumps({"changed_files": [py_rel], "diffs": {py_rel: py_diff}}),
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
    assert (
        dec_meta["coverage_db_build"] == 999
        and "META_CONFLICT_SENTINEL" in dec_meta["coverage_decline_reason"]
    )

    (repo / "requirements.txt").unlink()
    (repo / new_cu).unlink()
    _write(repo, py_rel, "def func_a():\n    return 1\n")
    monkeypatch.setattr(cbts_main, "open_db", TouchDB.open)

    _git(repo, "checkout", "-b", "main-advance", db_sha)
    (repo / "docs").mkdir(exist_ok=True)
    _git(repo, "mv", ren_src, "docs/moved_note.md")
    _git(repo, "commit", "-m", "move native file into docs")
    rename_base_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "pr-on-rename", rename_base_sha)
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "edit kda (#101)")
    pr_head_sha = _git(repo, "rev-parse", "HEAD")

    assert (
        cbts_artifact._patch_apply_status(
            rename_base_sha,
            pr_head_sha,
            db_sha,
            repo_root=repo,
            upstream_url=str(repo),
            relevant_paths=[kda_rel],
        )
        == "clean"
    )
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

    tar_path = tmp_path / cbts_artifact.FULL_TARBALL_NAME
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stamped_db, arcname=cbts_artifact.DB_NAME)
    sel_stub = {
        "url": "u",
        "urls": ["u"],
        "build": 77,
        "commit": db_sha,
        "base_commit": db_sha,
        "drift": 0,
        "drift_status": "identical",
        "lag": 0,
    }
    with (
        mock.patch.object(cbts_artifact, "merge_base", return_value=db_sha),
        mock.patch.object(cbts_artifact, "select_build", return_value=sel_stub),
        mock.patch.object(cbts_artifact, "_patch_apply_status", return_value="clean"),
        mock.patch.object(cbts_artifact, "_download_coverage_archive", return_value=tar_path),
    ):
        ready = cbts_artifact.prepare(str(tmp_path / "prep_out"), pr_head_sha, [py_rel], build=77)
    assert ready is not None and ready["path"] is not None

    _write(repo, py_rel, post_py)
    py_in = _write(
        tmp_path, "py_in.json", json.dumps({"changed_files": [py_rel], "diffs": {py_rel: py_diff}})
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
    assert (
        dec_wrong_db["scope"] is None
        and dec_wrong_db["coverage_decline_category"] == "metadata_mismatch"
    )
    _write(repo, py_rel, "def func_a():\n    return 1\n")

    _git(repo, "checkout", "-b", "exact-pr", db_sha)
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "exact native edit (#102)")
    exact_tip = _git(repo, "rev-parse", "HEAD")

    *_, dry_res, _ = cbts_dryrun._replay_one(
        repo,
        exact_tip,
        tmp_path / "dry_exact",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
    )
    assert (
        dry_res["scope"] == "coverage"
        and dry_res["coverage_db_commit"] == db_sha
        and dry_res["coverage_db_base_commit"] == db_sha
    )

    *_, dry_res_u, _ = cbts_dryrun._replay_one(
        repo,
        exact_tip,
        tmp_path / "dry_unstamped",
        coverage_db=str(unstamped_db),
        native_mode="enabled",
        db_commit=None,
    )
    assert (
        dry_res_u["scope"] is None
        and dry_res_u["coverage_decline_category"] == "native_drift_conflict"
    )

    _git(repo, "checkout", "-b", "doc-base", db_sha)
    _write(repo, "README.md", "# docs\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "doc commit")
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "native edit on doc base (#103)")
    doc_tip = _git(repo, "rev-parse", "HEAD")

    *_, res_no_drift, _ = cbts_dryrun._replay_one(
        repo,
        doc_tip,
        tmp_path / "dry_doc_off",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=False,
    )
    assert res_no_drift["scope"] is None
    *_, res_with_drift, _ = cbts_dryrun._replay_one(
        repo,
        doc_tip,
        tmp_path / "dry_doc_on",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=True,
    )
    assert res_with_drift["scope"] == "coverage"

    # Mixed Tier-1 handled files (`LICENSE` + `.github/ISSUE_TEMPLATE/bug.md`) + covered Python edit
    # under default `native_mode="off"` MUST still evaluate the Python residual against `stamped_db`,
    # whereas a handled-only `LICENSE` commit must NOT open/hash `coverage_db` or report compatibility!
    _git(repo, "checkout", "-b", "py-plus-tier1", db_sha)
    _write(repo, "LICENSE", "Apache-2.0\n")
    _write(repo, ".github/ISSUE_TEMPLATE/bug.md", "template\n")
    _write(repo, py_rel, "def func_a():\n    return 2\n")
    _git(repo, "add", "LICENSE", ".github/ISSUE_TEMPLATE/bug.md", py_rel)
    _git(repo, "commit", "-m", "mixed tier1 + python edit (#106)")
    mixed_py_tip = _git(repo, "rev-parse", "HEAD")
    *_, res_mixed_py_off, _ = cbts_dryrun._replay_one(
        repo,
        mixed_py_tip,
        tmp_path / "dry_mixed_py_off",
        coverage_db=str(stamped_db),
        native_mode="off",
        db_commit=db_sha,
    )
    assert res_mixed_py_off["scope"] == "coverage", res_mixed_py_off

    _git(repo, "checkout", "-b", "tier1-only-lic", db_sha)
    _write(repo, "LICENSE", "Apache-2.0 only\n")
    _git(repo, "add", "LICENSE")
    _git(repo, "commit", "-m", "license only (#107)")
    lic_only_tip = _git(repo, "rev-parse", "HEAD")
    *_, res_lic_only, _ = cbts_dryrun._replay_one(
        repo,
        lic_only_tip,
        tmp_path / "dry_lic_only",
        coverage_db=str(tmp_path / "nonexistent_never_opened.sqlite"),
        native_mode="off",
    )
    assert res_lic_only["scope"] == "noop"
    assert res_lic_only.get("coverage_compatibility") == "not_attempted"

    # Removing a `\r\n` line in Git history preserves raw `\r` in `dryrun` and `explain --sha`.
    _git(repo, "checkout", "-b", "cr-base", db_sha)
    (repo / kda_rel).write_bytes(b"/* cr\r\n */\nint kda_step(int x) {\n    return x + 1;\n}\n")
    _git(repo, "add", kda_rel)
    _git(repo, "commit", "-m", "base with cr")
    cr_base = _git(repo, "rev-parse", "HEAD")
    (repo / kda_rel).write_bytes(b"/* cr\n */\nint kda_step(int x) {\n    return x + 2;\n}\n")
    _git(repo, "add", kda_rel)
    _git(repo, "commit", "-m", "remove cr")
    cr_tip = _git(repo, "rev-parse", "HEAD")
    _c_files, c_diffs = cbts_dryrun._collect_pair_files_and_diffs(repo, cr_base, cr_tip)
    assert "\r" in c_diffs[kda_rel]
    *_, res_cr_dry, _ = cbts_dryrun._replay_one(
        repo,
        cr_tip,
        tmp_path / "dry_cr",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=cr_base,
    )
    assert res_cr_dry["scope"] is None

    _git(repo, "checkout", "-b", "merge-target", db_sha)
    _git(repo, "merge", "--no-ff", "exact-pr", "-m", "Merge PR (#104)")
    merge_sha = _git(repo, "rev-parse", "HEAD")
    assert cbts_dryrun._resolve_commit_pair(repo, merge_sha) == (db_sha, merge_sha)
    assert cbts_dryrun._list_changed_files(repo, merge_sha) == [kda_rel]

    os.chmod(repo / py_rel, 0o755)
    _git(repo, "add", py_rel)
    _git(repo, "commit", "-m", "chmod only (#105)")
    chmod_sha = _git(repo, "rev-parse", "HEAD")
    assert cbts_dryrun._collect_pair_files_and_diffs(repo, merge_sha, chmod_sha) == (
        [py_rel],
        {py_rel: ""},
    )

    win_out = tmp_path / "dry_win"
    assert (
        cbts_dryrun._run(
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
        == 0
    )
    index_md = (win_out / "INDEX.md").read_text(encoding="utf-8")
    assert (
        "pr-102" in index_md
        and "`coverage`" in index_md
        and "pr-100" in index_md
        and "`ERROR`" in index_md
    )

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
    assert (
        exp_res.exit_code == 0
        and "SIMULATION (candidate list/policy simulation" in exp_res.output
        and "; not execution)" in exp_res.output
    )
    assert "('l0_h100', 0, 'unittest/test_kda.py') -> not omitted (impacted)" in exp_res.output
    assert (
        "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_res.output
    )
    assert not (repo / "cbts_test_db").exists()

    # `--input-json` + `--coverage-db-meta` MUST ALSO carry `SIMULATION (...; not execution)` and render omissions!
    from cbts.coverage.collection.compact_db import database_sha1 as _db_sha1

    base_parent = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", f"{exact_tip}^"], text=True
    ).strip()
    diff_tip = subprocess.check_output(
        ["git", "-C", str(repo), "diff", base_parent, exact_tip, "--", kda_rel],
        text=True,
    )
    in_json_p = _write(
        tmp_path,
        "recorded_input.json",
        json.dumps(
            {
                "changed_files": [kda_rel],
                "diffs": {kda_rel: diff_tip},
                "base_commit": base_parent,
                "head_commit": exact_tip,
            }
        ),
    )
    meta_json_p = _write(
        tmp_path,
        "recorded_meta.json",
        json.dumps(
            {
                "build": 77,
                "commit": base_parent,
                "base_commit": base_parent,
                "pr_base": base_parent,
                "pr_head": exact_tip,
                "patch_apply_status": "clean",
                "coverage_db_sha1": _db_sha1(stamped_db),
            }
        ),
    )
    exp_rec = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--input-json",
            str(in_json_p),
            "--coverage-db-meta",
            str(meta_json_p),
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
            "--stage",
            "DGX_H100-PyTorch-1",
        ],
    )
    assert (
        exp_rec.exit_code == 0
        and "SIMULATION (candidate list/policy simulation, recorded input" in exp_rec.output
        and "; not execution)" in exp_rec.output
        and "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission" in exp_rec.output
    )

    exp_off = runner.invoke(
        cbts_explain.main, ["--db", str(stamped_db), "--sha", exact_tip, "--repo-root", str(repo)]
    )
    assert (
        exp_off.exit_code == 0
        and "REFUSES" in exp_off.output
        and exp_off.output.strip().endswith("No removal claim.")
    )

    shared_groovy = _write(
        tmp_path,
        "shared_L0_Test.groovy",
        'x86TestConfigs = [\n  "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],\n'
        '  "DGX_B200-PyTorch-1": ["auto:dgx-b200-flex", "l0_h100", 1, 1],\n]\n',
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
    assert exp_shared.exit_code == 0 and "candidate_omitted=0" in exp_shared.output
    assert "('l0_h100', 0, 'unittest/test_lora.py') -> not omitted" in exp_shared.output


def test_selector_torchbind_def_property_and_pep489_dlopen_veto(tmp_path: Path) -> None:
    """Verify `def_property` veto and PEP 489 `dlopen_initializer_files` vs deferred narrowing."""
    leaf_p = tmp_path / ".cbtscov.s4.sqlite"
    write_leaf_database(
        str(leaf_p),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t_comm": {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:mv2_deepseek.CommPipe.send")},
            "t_call_deferred": {(NATIVE_PORTAL_SENTINEL, "portal:_pep489.so:deferred_op")},
        },
        outcomes={"t_comm": "passed", "t_call_deferred": "passed"},
    )
    comm_f = "cpp/tensorrt_llm/thop/comm_pipe.cpp"
    arch_f = "cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"
    def_f = "cpp/tensorrt_llm/nanobind/deferred_op.cpp"
    merged_p = _merge_native_db(
        tmp_path / "merged_s4.sqlite",
        [str(leaf_p)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={comm_f, arch_f, def_f},
            object_files={"comm.o": {comm_f}, "arch.o": {arch_f}, "def.o": {def_f}},
            portal_to_objects={
                "op_name:mv2_deepseek.CommPipe.send": {"comm.o"},
                "so_sym:_pep489.so:deferred_op": {"def.o"},
            },
            dlopen_initializer_files={arch_f},
        ),
    )

    with TouchDB.open(merged_p) as db:
        post_tb = (
            "TORCH_LIBRARY(trtllm, m) {\n"
            '  m.class_<Pipe>("Pipe").def_property("size", [](const auto&) { return 2; });\n}\n'
        )
        diff_tb = (
            f"--- a/{comm_f}\n+++ b/{comm_f}\n@@ -2,1 +2,1 @@\n"
            '-  m.class_<Pipe>("Pipe").def_property("size", [](const auto&) { return 1; });\n'
            '+  m.class_<Pipe>("Pipe").def_property("size", [](const auto&) { return 2; });\n'
        )
        assert (
            select_native_files(
                [comm_f], {comm_f: diff_tb}, db=db, read_source=lambda _p: post_tb, drift_files=()
            )[1]
            is not None
        )

        _, veto_arch = select_native_files(
            [arch_f],
            {arch_f: "@@ -1,1 +1,1 @@\n-int f() { return 90; }\n+int f() { return 100; }\n"},
            db=db,
            read_source=lambda _p: "int f() { return 100; }\n",
            drift_files=(),
        )
        assert veto_arch is not None and "native_dlopen_initializer" in veto_arch

        imp_def, veto_def = select_native_files(
            [def_f],
            {
                def_f: "@@ -1,1 +1,1 @@\n-int d(int x) { return x * 2; }\n+int d(int x) { return x * 3; }\n"
            },
            db=db,
            read_source=lambda _p: "int d(int x) { return x * 3; }\n",
            drift_files=(),
        )
        assert veto_def is None and imp_def == {"A100X-PyTorch-1/t_call_deferred"}


def test_linear_brace_table_cross_if_move_ctor_body_tu_inline_and_mv2_dlopen() -> None:
    """Verify O(N) brace-table scan, cross-#if move, header ctor body, TU inline, and mv2 dlopen veto."""
    import time

    from cbts.coverage.selection.native_file_selector import (
        _scan_cpp_structure,
        select_native_files_with_meta,
    )

    rows = "\n".join(f'    {{{i}, {i + 1}, "k_{i}"}},' for i in range(4000))
    big_tbl = f"struct Row {{ int a; int b; const char* n; }};\nstatic const Row kTbl[] = {{\n{rows}\n}};\n"
    t0 = time.perf_counter()
    assert not _scan_cpp_structure(big_tbl, big_tbl).unsafe_block_lines
    assert time.perf_counter() - t0 < 5.0

    class _StubDB:
        def has_native_file_v1(self) -> bool:
            return True

        def known_native_files(self) -> frozenset[str]:
            return frozenset(
                {
                    "cpp/include/foo.h",
                    "cpp/src/op.cpp",
                    "tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu",
                }
            )

        def native_dlopen_initializer_files(self) -> frozenset[str]:
            return frozenset({"tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu"})

        def native_weak_hook_symbols(self) -> frozenset[str]:
            return frozenset()

        def tests_touching_file(self, _p: str) -> set[str]:
            return {"S/t.py"}

        native_tests_touching_file = tests_touching_file

        def tests_touching_mv2_family(self, _f: str) -> set[str]:
            return {"S/mv2.py"}

        def mv2_family_files(self, _f: str) -> set[str]:
            return {"tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu"}

    def _chk(path: str, pre: str, post: str) -> str | None:
        diff = "".join(
            difflib.unified_diff(
                pre.splitlines(True), post.splitlines(True), f"a/{path}", f"b/{path}"
            )
        )
        return select_native_files_with_meta(
            [path], {path: diff}, db=_StubDB(), read_source={path: post}.get, drift_files=()
        )[2]

    assert (
        _chk(
            "cpp/include/foo.h",
            "#if 0\nint d(){return 0;}\n#endif\ninline int l(){return 1;}\n",
            "#if 0\nint d(){return 0;}\ninline int l(){return 1;}\n#endif\n",
        )
        or ""
    ).startswith("native_preprocessor_changed")
    assert "ctor_or_dtor_changed" in (
        _chk(
            "cpp/include/foo.h",
            "struct Cfg { int m; Cfg() {\n    m = 0;\n} };\n",
            "struct Cfg { int m; Cfg() {\n    m = 9;\n} };\n",
        )
        or ""
    )
    assert "tu_host_inline_function" in (
        _chk(
            "cpp/src/op.cpp",
            "inline int h() {\n    return 1;\n}\n",
            "inline int h() {\n    return 2;\n}\n",
        )
        or ""
    )
    assert (
        _chk(
            "cpp/src/op.cpp",
            "namespace { struct Local { int f() {\n    return 1;\n} }; }\n",
            "namespace { struct Local { int f() {\n    return 2;\n} }; }\n",
        )
        is None
    )
    assert (
        _chk(
            "tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu",
            "void k() {\n    int a = 1;\n}\n",
            "void k() {\n    int a = 2;\n}\n",
        )
        or ""
    ).startswith("native_dlopen_initializer")


def test_tier_fails_closed_without_probed_repository_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No source-reading facts -> no facts object; empty driver-wrapper set counts every path."""
    import cbts.coverage.tier as tier_mod

    monkeypatch.setattr(tier_mod, "get_cached_repo_facts", lambda _root: ToolchainFacts())
    assert tier_mod._resolve_toolchain_facts(None, tmp_path) is None
    probed = ToolchainFacts(source_scan_prefix_map={"cpp/a.cu": ("unittest/test_a.py",)})
    monkeypatch.setattr(tier_mod, "get_cached_repo_facts", lambda _root: probed)
    assert tier_mod._resolve_toolchain_facts(None, tmp_path) == probed

    kernel = "cpp/tensorrt_llm/kernels/delayStream.cu"
    assert tier_mod._is_driver_wrapper_launch_path(kernel, ToolchainFacts())
    assert not tier_mod._is_driver_wrapper_launch_path(
        kernel, ToolchainFacts(driver_wrapper_prefixes=("cpp/kernels/xqa/",))
    )
    assert tier_mod._is_driver_wrapper_launch_path(
        "cpp/kernels/xqa/mha.cu", ToolchainFacts(driver_wrapper_prefixes=("cpp/kernels/xqa/",))
    )
    assert tier_mod._is_driver_wrapper_launch_path(
        "cpp/include/tensorrt_llm/runtime/stagingBuffer.h",
        ToolchainFacts(driver_wrapper_prefixes=("cpp/kernels/xqa/",)),
    )


def test_selector_digraphs_raw_string_splice_macro_chains_and_default_arg_literals() -> None:
    """Verify adversarial closures."""
    from cbts.coverage.selection.native_file_selector import select_native_files_with_meta

    class _Stub:
        def __init__(self, wh: tuple[str, ...] = ()) -> None:
            self._wh = frozenset(wh)

        def has_native_file_v1(self) -> bool:
            return True

        def known_native_files(self) -> frozenset[str]:
            return frozenset({"cpp/a.cpp", "cpp/include/a.h", "cpp/k.cu"})

        def native_dlopen_initializer_files(self) -> frozenset[str]:
            return frozenset()

        def native_weak_hook_symbols(self) -> frozenset[str]:
            return self._wh

        def tests_touching_file(self, _p: str) -> set[str]:
            return {"S/t1.py"}

        native_tests_touching_file = tests_touching_file

        def tests_touching_mv2_family(self, _f: str) -> set[str]:
            return set()

        def mv2_family_files(self, _f: str) -> set[str]:
            return set()

    def _chk(
        path: str,
        pre: str,
        post: str,
        *,
        extra: dict[str, str] | None = None,
        wh: tuple[str, ...] = (),
    ) -> str | None:
        diff = "".join(
            difflib.unified_diff(
                pre.splitlines(True), post.splitlines(True), f"a/{path}", f"b/{path}"
            )
        )
        fs = {path: post, **(extra or {})}
        return select_native_files_with_meta(
            [path], {path: diff}, db=_Stub(wh), read_source=fs.get, drift_files=()
        )[2]

    assert _chk(
        "cpp/a.cpp",
        "int f() {\n    return 1;\n}\n",
        'int f() {\n%:include "x.inc"\n    return 1;\n}\n',
    )
    assert _chk(
        "cpp/a.cpp",
        'const char* s = R"xy()x\\\ny)xy";\nint f() {\n    return 1;\n}\n',
        'const char* s = R"xy()x\\\ny"; /*\n)xy";\n#include "evil.h"\n/* */\nint f() {\n    return 2;\n}\n',
    )
    assert _chk(
        "cpp/a.cpp",
        "int f(int x) {\n#if 0\n    (void)AutoReg<1>::token;\n#endif\n    return x;\n}\n",
        "int f(int x) {\n#if 1\n    (void)AutoReg<1>::token;\n#endif\n    return x;\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "int f(int x) {\n#if COND\n    x += 1;\n#endif\n    reg_fn();\n    return x;\n}\n",
        "int f(int x) {\n#if COND\n    x += 1;\n    reg_fn();\n#endif\n    return x;\n}\n",
    )
    assert _chk(
        "cpp/include/a.h",
        "template <typename T> MyGlobal<ns::Wrap<T>>::MyGlobal() {\n    int a = 1;\n}\n",
        "template <typename T> MyGlobal<ns::Wrap<T>>::MyGlobal() {\n    int a = 2;\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "/*\nstatic int load_h() { return 9; }\n*/\nint f(int x) { return x; }\n",
        "static int load_h() { return 9; }\nint f(int x) { return x; }\n",
    )
    assert _chk(
        "cpp/a.cpp",
        'static const char* schema() {\n    return "a::b_v1() -> ()";\n}\n'
        "TORCH_LIBRARY(a, m) {\n    m.def(schema(), &op);\n}\n",
        'static const char* schema() {\n    return "a::b_v2() -> ()";\n}\n'
        "TORCH_LIBRARY(a, m) {\n    m.def(schema(), &op);\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        '#include "a.h"\nint HOOK_FN(int x) {\n    return 1;\n}\n',
        '#include "a.h"\nint HOOK_FN(int x) {\n    return 7;\n}\n',
        extra={"cpp/include/a.h": "#define HOOK_FN optional_weak_hook\n"},
        wh=("optional_weak_hook",),
    )
    assert _chk(
        "cpp/include/a.h",
        "#define DEF_V(z) czero(0)\n#define MK(z) DEF_V(z)\nstruct C { int v = MK(0); };\n",
        "#define DEF_V(z) rcfg()\n#define MK(z) DEF_V(z)\nstruct C { int v = MK(0); };\n",
    )
    assert _chk(
        "cpp/include/a.h",
        "inline int f(char c = 'a') {\n    return c;\n}\n",
        "inline int f(char c = 'b') {\n    return c;\n}\n",
    )
    assert _chk("cpp/include/a.h", "constexpr int kV = 0;\n", "constexpr int kV = rcfg();\n")
    assert _chk(
        "cpp/include/a.h",
        "constexpr int kD = 0;\nstruct S { int v = kD; };\n",
        "constexpr int kD = 1;\nstruct S { int v = kD; };\n",
    )
    assert _chk(
        "cpp/include/a.h",
        "constexpr int ct() {\n    return 64;\n}\n",
        "constexpr int ct() {\n    return 128;\n}\n",
    )
    assert (
        cbts_main._resolve_drift_files(
            Path("/nonexistent"),
            {"commit": "1" * 40, "base_commit": "2" * 40, "drift_changed_files": ["docs/m.md"]},
            "1" * 40,
        )
        is None
    )
    # Schema string `"op(int x)"` inside `TORCH_LIBRARY` and unconditional hoist across `#if...#endif` must pass
    assert not _chk(
        "cpp/a.cpp",
        'int op(int x) {\n    return x;\n}\nTORCH_LIBRARY(a, m) {\n    m.def("op(int x) -> int", &op);\n}\n',
        'int op(int x) {\n    return x + 1;\n}\nTORCH_LIBRARY(a, m) {\n    m.def("op(int x) -> int", &op);\n}\n',
    )
    assert not _chk(
        "cpp/a.cpp",
        "int f(int x) {\n#if C\n    int a = 1;\n#endif\n    int y = x + 1;\n    return y;\n}\n",
        "int f(int x) {\n    int y = x + 1;\n#if C\n    int a = 1;\n#endif\n    return y;\n}\n",
    )
    # Default None / Mapping / bytearray drift_files fail closed; slot-invariance & scope/directive guards hold
    for bad_drift in (None, {"docs/a.md": "cpp/foo.cpp"}, bytearray(b"")):
        _, dr_bad = select_native_files(
            ["cpp/a.cpp"],
            {"cpp/a.cpp": "@@ -1 +1 @@\n-int f(){return 0;}\n+int f(){return 1;}\n"},
            db=_Stub(),
            read_source=lambda _p: "int f(){return 1;}\n",
            drift_files=bad_drift,  # type: ignore[arg-type]
        )
        assert dr_bad and "native_db_drift_conflict" in dr_bad
    assert _chk(
        "cpp/include/a.h",
        "#if 0\n#endif\n#define F 1\ninline int f() { return 1; }\n",
        "#if 0\n#define F 1\n#endif\ninline int f() { return 1; }\n",
    )
    assert _chk(
        "cpp/include/a.h",
        '#define S R"(a b)"\ninline int f() { return 1; }\n',
        '#define S R"(a  b)"\ninline int f() { return 1; }\n',
    )
    assert _chk(
        "cpp/a.cpp",
        "namespace a {\nint foo(int x) {\n    return x;\n}\n}\n",
        "namespace b {\nint foo(int x) {\n    return x;\n}\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "enum M { A = 1 };\nint f() { return 1; }\n",
        "enum M { A = 9 };\nint f() { return 1; }\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "template <typename T>\nint op_t(T x) {\n    return x + 1;\n}\n",
        "template <typename T>\nint op_t(T x) {\n    return x + 2;\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "template <typename T>\nstd::size_t free_fn(T x) {\n    return x + 1;\n}\n",
        "template <typename T>\nstd::size_t free_fn(T x) {\n    return x + 2;\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "struct S {\n    int run(int x) {\n        return x + 1;\n    }\n};\n",
        "struct S {\n    int run(int x) {\n        return x + 2;\n    }\n};\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "namespace a {\nstruct S {\n    template <typename T>\n"
        "    int run(T x) {\n        return x + 1;\n    }\n};\n}\n",
        "namespace a {\nstruct S {\n    template <typename T>\n"
        "    int run(T x) {\n        return x + 2;\n    }\n};\n}\n",
    )
    assert not _chk(
        "cpp/a.cpp",
        "template <typename T>\nstatic int op_s(T x) {\n    return x + 1;\n}\n",
        "template <typename T>\nstatic int op_s(T x) {\n    return x + 2;\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "struct Bad { ExtT *p, q; };\nint f() { return 1; }\n",
        "struct Bad { int pad; ExtT *p, q; };\nint f() { return 1; }\n",
    )
    assert not _chk(
        "cpp/a.cpp",
        "struct Sm { float2 w[4]; };\nint f() { return 1; }\n",
        "struct Sm { float2 w[2][4]; };\nint f() { return 1; }\n",
    )
    # Base-class header change (`struct State : Boot`) and constexpr edit affecting unchanged global initializer decline
    assert _chk(
        "cpp/a.cpp",
        "struct Boot { Boot(); };\nstruct State { int v; };\nint op() {\n    State s{0};\n    return s.v;\n}\n",
        "struct Boot { Boot(); };\nstruct State : Boot { int v; };\nint op() {\n    State s{0};\n    return s.v;\n}\n",
    )
    assert _chk(
        "cpp/a.cpp",
        "extern int reg();\nconstexpr bool kEn = false;\nint g_st = kEn ? reg() : 0;\nint op() { return 1; }\n",
        "extern int reg();\nconstexpr bool kEn = true;\nint g_st = kEn ? reg() : 0;\nint op() { return 1; }\n",
    )
    # Forced source-reading test retention keeps `-k` subset entries (`unittest/test_scan.py -k test_layout`)
    from cbts.coverage.tier import _unittest_entry_touches_target

    assert _unittest_entry_touches_target(
        "unittest/test_scan.py -k test_layout", "unittest/test_scan.py"
    )
    assert _unittest_entry_touches_target(
        "unittest/sub -k test_layout", "unittest/sub/test_scan.py"
    )
    assert not _unittest_entry_touches_target(
        "unittest/sub --ignore=unittest/sub/test_scan.py -k test_layout",
        "unittest/sub/test_scan.py",
    )


def test_prepare_input_cli_off_equivalence_and_ordered_macro_epochs(tmp_path: Path) -> None:
    """Verify `cbts.command prepare-input` (`--native-mode off` equivalence) and ordered macro epochs."""
    from cbts.command import cli
    from cbts.command.prepare_input import (
        EXIT_DEFER_HEAD_MISMATCH,
        EXIT_NEED_API_FALLBACK,
        EXIT_OK,
        needed_diff_patterns,
        prepare_cbts_input,
    )
    from click.testing import CliRunner

    # Nested macro chain, swapped `#define`/`#undef` order, and declaration crossing `#define` decline
    m_db_dir = tmp_path / "m_db"
    m_db_dir.mkdir()
    db_path = _build_file_v1_db(m_db_dir)
    repo_m = tmp_path / "m_repo"
    lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
    with TouchDB.open(db_path) as db_m:
        sel = CoverageSelector(
            db_m, repo_m, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )
        for pre_c, post_c in (
            (
                "#define A() 0\n#define B() A()\nint g = B();\nint lora_op(int x) { return x; }\n",
                "#define A() __attribute__((constructor)) void boot(){}\n"
                "#define B() A()\nint g = B();\nint lora_op(int x) { return x; }\n",
            ),
            (
                "#define M 1\n#undef M\nint lora_op(int x) { return x; }\n",
                "#undef M\n#define M 1\nint lora_op(int x) { return x; }\n",
            ),
            (
                "#define M 1\nint lora_op(int x) { return x; }\n",
                "int lora_op(int x) { return x; }\n#define M 1\n",
            ),
            (
                "constexpr int kV = 1;\n#define M 2\nint lora_op(int x) { return x; }\n",
                "#define M 2\nconstexpr int kV = 1;\nint lora_op(int x) { return x; }\n",
            ),
            (
                '#pragma push_macro("M")\nstruct S { int x; };\n'
                '#pragma pop_macro("M")\nint lora_op(int x) { return x; }\n',
                '#pragma push_macro("M")\n#pragma pop_macro("M")\n'
                "struct S { int x; };\nint lora_op(int x) { return x; }\n",
            ),
        ):
            r_m = _decide(sel, repo_m, lora_rel, pre_c, post_c)
            assert not r_m.ok and "native_preprocessor_changed" in r_m.reason, (pre_c, r_m)

    # 2. `prepare-input` local git, HEAD mismatch defer, mode-only empty diff, shallow fallback, & `off` mode!
    assert "cpp/**" not in needed_diff_patterns("off")
    assert any("*.cu" in p or "cpp" in p for p in needed_diff_patterns("enabled"))

    git_repo = tmp_path / "git_pr"
    git_repo.mkdir()
    _git(git_repo, "init")
    _git(git_repo, "config", "user.email", "test@example.com")
    _git(git_repo, "config", "user.name", "Test")
    _write(git_repo, "tensorrt_llm/mod.py", "def f():\n    return 1\n")
    _write(git_repo, "cpp/k.cu", "int k() { return 1; }\n")
    _write(git_repo, "scripts/run.sh", "#!/bin/sh\necho ok\n")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-m", "base")
    base_sha = _git(git_repo, "rev-parse", "HEAD")

    _write(git_repo, "tensorrt_llm/mod.py", "def f():\n    return 2\n")
    _write(git_repo, "cpp/k.cu", "int k() { return 2; }\n")
    (git_repo / "scripts/run.sh").chmod(0o755)
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-m", "head")
    head_sha = _git(git_repo, "rev-parse", "HEAD")

    # HEAD mismatch -> defer (exit 2)
    out_defer = tmp_path / "defer.json"
    assert (
        prepare_cbts_input(
            git_repo,
            out_path=out_defer,
            native_mode="enabled",
            pinned_head="f" * 40,
            pinned_base=base_sha,
        )
        == EXIT_DEFER_HEAD_MISMATCH
    )
    assert not out_defer.exists()

    # `--native-mode off` omits C++/CUDA diffs while keeping Python diffs + normalizing mode-only diffs to ""
    out_off = tmp_path / "in_off.json"
    r_cli_off = CliRunner().invoke(
        cli,
        [
            "prepare-input",
            "--repo-root",
            str(git_repo),
            "--out",
            str(out_off),
            "--native-mode",
            "off",
            "--pinned-head",
            head_sha,
            "--pinned-base",
            base_sha,
        ],
    )
    assert r_cli_off.exit_code == EXIT_OK, r_cli_off.output
    data_off = json.loads(out_off.read_text(encoding="utf-8"))
    assert set(data_off["changed_files"]) == {"tensorrt_llm/mod.py", "cpp/k.cu", "scripts/run.sh"}
    assert (
        "tensorrt_llm/mod.py" in data_off["diffs"]
        and "@@" in data_off["diffs"]["tensorrt_llm/mod.py"]
    )
    assert "cpp/k.cu" not in data_off["diffs"]
    assert data_off["base_commit"] == base_sha and data_off["head_commit"] == head_sha

    # `--native-mode enabled` includes `cpp/k.cu` diff
    out_en = tmp_path / "in_en.json"
    assert (
        prepare_cbts_input(
            git_repo,
            out_path=out_en,
            native_mode="enabled",
            pinned_head=head_sha,
            pinned_base=base_sha,
        )
        == EXIT_OK
    )
    data_en = json.loads(out_en.read_text(encoding="utf-8"))
    assert "@@" in data_en["diffs"]["cpp/k.cu"]

    # Shallow clone fallback (`pinned_base` object missing locally) -> exit 3 plan, then finalize with API diffs
    plan_f = tmp_path / "plan.json"
    out_fb = tmp_path / "fb.json"
    missing_base = "1" * 40
    assert (
        prepare_cbts_input(
            git_repo,
            out_path=out_fb,
            native_mode="enabled",
            pinned_head=head_sha,
            pinned_base=missing_base,
            fallback_changed_files=["tensorrt_llm/mod.py", "README.md"],
            fallback_plan_out=plan_f,
        )
        == EXIT_NEED_API_FALLBACK
    )
    plan = json.loads(plan_f.read_text(encoding="utf-8"))
    assert plan["files_needing_diff"] == ["tensorrt_llm/mod.py"]
    assert (
        prepare_cbts_input(
            git_repo,
            out_path=out_fb,
            native_mode="enabled",
            pinned_head=head_sha,
            pinned_base=missing_base,
            fallback_changed_files=["tensorrt_llm/mod.py", "README.md"],
            fallback_diffs={"tensorrt_llm/mod.py": "@@ -1 +1 @@\n-a\n+b\n"},
        )
        == EXIT_OK
    )
    fb_loaded = json.loads(out_fb.read_text(encoding="utf-8"))
    assert fb_loaded["head_commit"] == head_sha and fb_loaded["base_commit"] == missing_base

    # Exact local-vs-API fallback equivalence on the SAME commit pair under `--native-mode off`
    out_fb_eq = tmp_path / "fb_eq_off.json"
    assert (
        prepare_cbts_input(
            git_repo,
            out_path=out_fb_eq,
            native_mode="off",
            pinned_head=head_sha,
            pinned_base=base_sha,
            fallback_changed_files=data_off["changed_files"],
            fallback_diffs=data_off["diffs"],
        )
        == EXIT_OK
    )
    assert json.loads(out_fb_eq.read_text(encoding="utf-8")) == data_off
