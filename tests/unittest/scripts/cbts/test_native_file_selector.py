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
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage
from cbts.command.coverage.collection.pystart_report import flatten_native_portals_into_sqlite
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
from cbts.coverage.collection.toolchain_probe import ToolchainFacts
from cbts.coverage.selection.native_file_selector import select_native_files
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB
from cbts.coverage.tier import apply_coverage_tier
from cbts.rules.base import PRInputs

from scripts.cbts._native_helpers import isolate_cbts_ci_env

pytestmark = pytest.mark.cpu_only
cbts_ci_env_fixture = pytest.fixture(autouse=True)(isolate_cbts_ci_env)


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
        ["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgSign=false", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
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
        dlopen_initializer_files={boot_f},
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
        assert not res_mv2.ok and "native_untracked_or_build_file" in res_mv2.reason
        res_mv2_unproved = sel_on.decide(
            [kda_rel],
            {kda_rel: f"--- a/{kda_rel}\n+++ b/{kda_rel}\n@@ -0,0 +1,1 @@\n+{post_mv2}"},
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

        res_mv2_hunkless = sel_on.decide([kda_rel], {kda_rel: ""})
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

        # `cuGetProcAddress_v2` / `cuLaunchCooperativeKernel` in a non-prefix TU must also clear `removed`!
        gpa2_post = "void run_sm100() {\n    int a = 2; // cuGetProcAddress_v2\n}\n"
        _write(repo, sm100_rel, gpa2_post)
        pr_gpa2 = PRInputs(
            changed_files=[sm100_rel],
            diffs={sm100_rel: _unified_diff(sm100_rel, pre_cu, gpa2_post)},
        )
        res_gpa2 = _run_native_tier(pr_gpa2, stages, yaml_index, repo, db)
        _write(repo, sm100_rel, post_cu)
        assert res_gpa2 is not None and res_gpa2.removed == {}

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


def test_confined_repo_reader_real_repo_compat_and_escape_fifo_devzero_guards(
    tmp_path: Path,
) -> None:
    """Verify confined repo reader supports real repo layouts while blocking escapes, FIFOs, and /dev/zero."""
    from cbts.coverage import tier as tier_mod
    from cbts.coverage.collection.toolchain_probe import read_confined_repo_text

    assert not hasattr(tier_mod, "_read_repo_file")
    real_repo = Path(__file__).resolve().parents[4]
    ws_link = tmp_path / "ws_symlink_mount"
    ws_link.symlink_to(real_repo)
    big_hdr = "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfoSm107.h"
    if (real_repo / big_hdr).is_file():
        txt = read_confined_repo_text(ws_link, big_hdr)
        assert txt is not None and len(txt) > 1_000_000

    repo = tmp_path / "sandbox_repo"
    (repo / "cpp" / "sub").mkdir(parents=True)
    (repo / "cpp" / "real.h").write_text("int ok = 1;\r\n", encoding="utf-8")
    (repo / "cpp" / "in_repo_link.h").symlink_to(repo / "cpp" / "real.h")

    outside = tmp_path / "outside_secret.txt"
    outside.write_text("SECRET_OUTSIDE_REPO\n", encoding="utf-8")
    (repo / "cpp" / "escape_link.cpp").symlink_to(outside)

    # Legitimate relative `../` inside repo and in-repo regular-file symlinks succeed preserving CRLF
    assert read_confined_repo_text(repo, "cpp/sub/../real.h") == "int ok = 1;\r\n"
    assert read_confined_repo_text(repo, "cpp/in_repo_link.h") == "int ok = 1;\r\n"

    # Escaping `../`, symlinks outside `repo`, `/dev/zero`, and FIFOs MUST return `None` without hanging!
    assert read_confined_repo_text(repo, "../../outside_secret.txt") is None
    assert read_confined_repo_text(repo, "cpp/escape_link.cpp") is None
    if Path("/dev/zero").exists():
        (repo / "cpp" / "zero_bomb.cpp").symlink_to("/dev/zero")
        assert read_confined_repo_text(repo, "cpp/zero_bomb.cpp") is None
    if hasattr(os, "mkfifo"):
        os.mkfifo(repo / "cpp" / "hang_pipe.cpp")
        assert read_confined_repo_text(repo, "cpp/hang_pipe.cpp") is None

    assert read_confined_repo_text(repo, "cpp/real.h", max_bytes=4) is None

    seen_inc: list[str] = []
    pre_inc = (
        '#include "local_ok.h"\n'
        '#include "/etc/passwd"\n#include "../../../../etc/passwd"\nint f() {\n    return 1;\n}\n'
    )
    post_inc = (
        '#include "local_ok.h"\n'
        '#include "/etc/passwd"\n#include "../../../../etc/passwd"\nint f() {\n    return 2;\n}\n'
    )
    s_inc = tmp_path / "s_inc.sqlite"
    write_leaf_database(
        str(s_inc),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/w.X11223344.pid1",
        touches={
            "t.py::test_1": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"),
                *{("tensorrt_llm/f%d.py" % i, "fn") for i in range(35)},
            }
        },
        outcomes={"t.py::test_1": "passed"},
        diagnostics={
            "A100X-PyTorch-1/w.X11223344.pid1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    m_inc = _merge_native_db(
        tmp_path / "m_inc.sqlite",
        [str(s_inc)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={"cpp/f.cpp"},
            object_files={"f.o": {"cpp/f.cpp"}},
            portal_to_objects={"cuda_kernel:k1": {"f.o"}},
            weak_hook_symbols={"weak_hook_x"},
        ),
    )
    with TouchDB.open(m_inc) as db_inc:
        imp_inc, dec_inc = select_native_files(
            ["cpp/f.cpp"],
            {"cpp/f.cpp": _unified_diff("cpp/f.cpp", pre_inc, post_inc)},
            db=db_inc,
            read_source=lambda p: post_inc if p == "cpp/f.cpp" else (seen_inc.append(p) or None),
            drift_files=set(),
        )
    assert dec_inc is None and imp_inc == {"A100X-PyTorch-1/t.py::test_1"}
    assert seen_inc == [], seen_inc


def test_apply_coverage_tier_off_mode_skips_toolchain_facts(tmp_path: Path) -> None:
    """`native_mode='off'` must skip `_resolve_toolchain_facts` and preserve pure-Python parity."""
    py_leaf = tmp_path / "py_only.sqlite"
    py_touches = {
        "test_unittests.py::test_unittests_v2[unittest/_torch/test_keep.py]": {
            ("tensorrt_llm/mod_a.py", f"fn_{i}") for i in range(35)
        },
        "test_unittests.py::test_unittests_v2[unittest/_torch/test_skip.py]": {
            ("tensorrt_llm/mod_b.py", f"fn_{i}") for i in range(35)
        },
    }
    write_leaf_database(
        str(py_leaf),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches=py_touches,
        outcomes={k: "passed" for k in py_touches},
    )
    py_db_p = tmp_path / "py_merged.sqlite"
    con_py = merge_databases([py_leaf], py_db_p)
    con_py.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('native_toolchain_facts_json', ?)",
        (
            json.dumps(
                ToolchainFacts(
                    source_scan_prefix_map={
                        "tensorrt_llm/mod_a.py": ("unittest/_torch/test_skip.py",)
                    }
                ).to_dict()
            ),
        ),
    )
    con_py.commit()
    con_py.close()

    sparse_repo = tmp_path / "sparse_no_cpp"
    (sparse_repo / "tensorrt_llm").mkdir(parents=True)
    mod_a = "def fn_0():\n    return 2\n" + "".join(
        f"def fn_{i}():\n    return {i}\n" for i in range(1, 35)
    )
    (sparse_repo / "tensorrt_llm/mod_a.py").write_text(mod_a, encoding="utf-8")
    pre_a = "def fn_0():\n    return 1\n" + "".join(
        f"def fn_{i}():\n    return {i}\n" for i in range(1, 35)
    )
    pr = PRInputs(
        changed_files=["tensorrt_llm/mod_a.py"],
        diffs={"tensorrt_llm/mod_a.py": _unified_diff("tensorrt_llm/mod_a.py", pre_a, mod_a)},
    )
    stages = {"DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "l0_h100", "pytorch", 1, 1)}
    y_idx = SimpleNamespace(
        blocks=[
            Block(
                yaml_stem="l0_h100",
                block_index=0,
                condition={"terms": {"backend": "pytorch"}},
                tests=[
                    "unittest/_torch/test_keep.py",
                    "unittest/_torch/test_skip.py",
                ],
            )
        ]
    )
    with TouchDB.open(py_db_p) as db:
        nar, dec = apply_coverage_tier(
            pr, [], set(), stages, y_idx, sparse_repo, db, native_mode="off"
        )
    assert nar is not None and nar.removed == {("l0_h100", 0): {"unittest/_torch/test_skip.py"}}

    # Conditional wrapping with reordered/added functions in a TU must decline (`native_preprocessor_changed`),
    # while adding a comment or `static` helper in a TU with an unchanged `enum` / local `struct` passes!
    tu_db_dir = tmp_path / "tu_db"
    tu_db_dir.mkdir()
    tu_db_p = _build_file_v1_db(tu_db_dir)
    tu_repo = tmp_path / "tu_repo"
    lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
    with TouchDB.open(tu_db_p) as db_tu:
        sel_tu = CoverageSelector(
            db_tu, tu_repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )
        r_wrap = _decide(
            sel_tu,
            tu_repo,
            lora_rel,
            "#if 0\nint a(int x) {\n    return x;\n}\n#endif\nint lora_op(int x) {\n    return x;\n}\n",
            "#if 0\nint lora_op(int x) {\n    return x;\n}\nint a(int x) {\n    return x;\n}\n#endif\n",
        )
        assert not r_wrap.ok and "native_preprocessor_changed" in r_wrap.reason, r_wrap

        r_enum_ok = _decide(
            sel_tu,
            tu_repo,
            lora_rel,
            "enum class Mode { A = 0 };\nstatic int fwd(int x);\nstruct Cfg {\n    int stages = 2;\n};\n"
            "int lora_op(int x) {\n    return x;\n}\n",
            "// top note\nenum class Mode { A = 0 };\nstatic int fwd(int x);\nstruct Cfg {\n    int stages = 2;\n};\n"
            "static int hlp(int v) {\n    return v + 1;\n}\n"
            "int lora_op(int x) {\n    return hlp(x);\n}\n",
        )
        assert r_enum_ok.ok, r_enum_ok

        # Changing `struct AutoReg` NSDMI in a TU with an unchanged `static AutoReg g_reg;` must decline!
        r_nsdmi_reg = _decide(
            sel_tu,
            tu_repo,
            lora_rel,
            "struct AutoReg {\n    int x = 1;\n};\nstatic AutoReg g_reg;\n"
            "int lora_op(int x) {\n    return x;\n}\n",
            "struct AutoReg {\n    int x = 2;\n};\nstatic AutoReg g_reg;\n"
            "int lora_op(int x) {\n    return x;\n}\n",
        )
        assert not r_nsdmi_reg.ok and "native_binding_or_ctor_changed" in r_nsdmi_reg.reason

        # (1) declaration moved across `#define`, (2) `namespace a` -> `namespace b`,
        # and (3) `__COUNTER__` edit inside function body must all decline!
        for pre_tu, post_tu in (
            (
                "constexpr int kVal = X;\n#define X 2\nint lora_op(int x) {\n    return x;\n}\n",
                "#define X 2\nconstexpr int kVal = X;\nint lora_op(int x) {\n    return x;\n}\n",
            ),
            (
                "namespace a { struct D { int v = 1; }; }\nint lora_op(int x) {\n    return x;\n}\n",
                "namespace b { struct D { int v = 1; }; }\nint lora_op(int x) {\n    return x;\n}\n",
            ),
            (
                "int boot_id() {\n    return 0;\n}\nconstexpr int kC = __COUNTER__;\n"
                "int lora_op(int x) {\n    return x;\n}\n",
                "int boot_id() {\n    return __COUNTER__;\n}\nconstexpr int kC = __COUNTER__;\n"
                "int lora_op(int x) {\n    return x;\n}\n",
            ),
        ):
            r_tu = _decide(sel_tu, tu_repo, lora_rel, pre_tu, post_tu)
            assert not r_tu.ok, (pre_tu, r_tu)


def test_prepare_input_off_equivalence_and_explain_checkout_binding(tmp_path: Path) -> None:
    """Verify `prepare-input --native-mode off` parity and `explain --input-json` checkout SHA guard."""
    from cbts.command.coverage.selection.explain import main as explain_main
    from cbts.command.prepare_input import main as prepare_input_main

    repo_root = Path(__file__).resolve().parents[4]
    db_p = _build_file_v1_db(tmp_path)

    z_repo = tmp_path / "z_repo"
    z_repo.mkdir()
    _git(z_repo, "init", "-q")
    _git(z_repo, "config", "user.email", "t@t.com")
    _git(z_repo, "config", "user.name", "t")
    _write(z_repo, "cpp/k.cpp", "int k() { return 1; }\n")
    _git(z_repo, "add", ".")
    _git(z_repo, "commit", "-qm", "c1")
    sha1 = _git(z_repo, "rev-parse", "HEAD").strip()
    _write(z_repo, "cpp/k.cpp", "int k() { return 2; }\n")
    _git(z_repo, "add", ".")
    _git(z_repo, "commit", "-qm", "c2")
    sha2 = _git(z_repo, "rev-parse", "HEAD").strip()

    out_off = tmp_path / "in_off.json"
    rc_off = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(z_repo),
            "--pinned-base",
            sha1,
            "--pinned-head",
            sha2,
            "--native-mode",
            "off",
            "--out",
            str(out_off),
        ],
    )
    assert rc_off.exit_code == 0, rc_off.output
    data_off = json.loads(out_off.read_text(encoding="utf-8"))
    assert data_off["diffs"] == {}

    _write(z_repo, "tensorrt_llm/m.py", "a = 2\n")
    headless_in = tmp_path / "headless_in.json"
    headless_in.write_text(
        json.dumps(
            {
                "changed_files": ["tensorrt_llm/m.py"],
                "diffs": {
                    "tensorrt_llm/m.py": _unified_diff("tensorrt_llm/m.py", "a = 1\n", "a = 2\n")
                },
            }
        ),
        encoding="utf-8",
    )
    meta_in = tmp_path / "meta_in.json"
    meta_in.write_text("{}", encoding="utf-8")
    rc_exp = CliRunner().invoke(
        explain_main,
        [
            "--db",
            str(db_p),
            "--repo-root",
            str(z_repo),
            "--input-json",
            str(headless_in),
            "--coverage-db-meta",
            str(meta_in),
            "--test-db",
            str(repo_root / "tests" / "integration" / "test_lists" / "test-db"),
            "--stage-config-file",
            str(repo_root / "jenkins" / "scripts" / "test_stage_configs.json"),
            "--groovy-file",
            str(repo_root / "jenkins" / "L0_Test.groovy"),
            "--native-mode",
            "enabled",
        ],
    )
    assert rc_exp.exit_code == 0, rc_exp.output
    assert "unverified checkout" in rc_exp.output
    assert "pass --sha to bind checkout" in rc_exp.output

    # 1) Missing `--changed-files-json` with `--fallback-diffs-json` + `--fallback-plan-out` exits 3
    fb_diffs_p = tmp_path / "fb_diffs.json"
    fb_diffs_p.write_text('{"a.py": "@@ -1 +1 @@\\n-1\\n+2\\n"}', encoding="utf-8")
    fb_plan_p = tmp_path / "fb_plan.json"
    rc_fb = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(z_repo),
            "--pinned-head",
            sha2,
            "--pinned-base",
            "e" * 40,
            "--fallback-diffs-json",
            str(fb_diffs_p),
            "--fallback-plan-out",
            str(fb_plan_p),
            "--out",
            str(tmp_path / "unwritten.json"),
        ],
    )
    assert rc_fb.exit_code == 3
    assert json.loads(fb_plan_p.read_text(encoding="utf-8")).get("need_changed_files") is True

    # 2) `tool@@v2.py` chmod-only edit produces `""` diff (not metadata lines), and `_collect_pair_files_and_diffs`
    #    isolates `file[1].py` from `file1.py` via `--literal-pathspecs`!
    from cbts.command.dryrun import _collect_pair_files_and_diffs

    _git(z_repo, "checkout", "-q", sha2)
    t_at = _write(z_repo, "tensorrt_llm/tool@@v2.py", "v = 1\n")
    _write(z_repo, "tensorrt_llm/file[1].py", "x = 1\n")
    _write(z_repo, "tensorrt_llm/file1.py", "y = 1\n")
    _git(z_repo, "add", ".")
    _git(z_repo, "commit", "-qm", "c3")
    sha3 = _git(z_repo, "rev-parse", "HEAD").strip()
    t_at.chmod(0o755)
    _write(z_repo, "tensorrt_llm/file[1].py", "x = 2\n")
    _write(z_repo, "tensorrt_llm/file1.py", "y = 2\n")
    _git(z_repo, "add", ".")
    _git(z_repo, "commit", "-qm", "c4")
    sha4 = _git(z_repo, "rev-parse", "HEAD").strip()

    out_chmod = tmp_path / "in_chmod.json"
    rc_ch = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(z_repo),
            "--pinned-base",
            sha3,
            "--pinned-head",
            sha4,
            "--out",
            str(out_chmod),
        ],
    )
    assert rc_ch.exit_code == 0, rc_ch.output
    d_ch = json.loads(out_chmod.read_text(encoding="utf-8"))["diffs"]
    assert d_ch.get("tensorrt_llm/tool@@v2.py", "") == ""
    _, dry_diffs = _collect_pair_files_and_diffs(z_repo, sha3, sha4)
    assert "file1.py" not in dry_diffs["tensorrt_llm/file[1].py"]

    # Fallback mode without a patch entry in `--fallback-diffs-json` must fail closed (exit != 0)!
    no_git = tmp_path / "no_git_dir"
    no_git.mkdir()
    cf_fb = tmp_path / "cf_fb.json"
    df_fb = tmp_path / "df_fb.json"
    out_fb_miss = tmp_path / "out_fb_miss.json"
    cf_fb.write_text(json.dumps(["cpp/k.cpp"]), encoding="utf-8")
    df_fb.write_text(json.dumps({}), encoding="utf-8")
    rc_fb_miss = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(no_git),
            "--native-mode",
            "enabled",
            "--changed-files-json",
            str(cf_fb),
            "--fallback-diffs-json",
            str(df_fb),
            "--out",
            str(out_fb_miss),
        ],
    )
    assert rc_fb_miss.exit_code != 0 and not out_fb_miss.exists()

    # Non-list `--changed-files-json` (`{}`) must fail closed with nonzero exit code, while `[]` succeeds!
    cf_bad_obj = tmp_path / "cf_bad_obj.json"
    out_bad_obj = tmp_path / "out_bad_obj.json"
    cf_bad_obj.write_text("{}", encoding="utf-8")
    rc_bad_obj = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(no_git),
            "--native-mode",
            "enabled",
            "--changed-files-json",
            str(cf_bad_obj),
            "--out",
            str(out_bad_obj),
        ],
    )
    assert rc_bad_obj.exit_code != 0 and not out_bad_obj.exists()
    cf_bad_obj.write_text("null", encoding="utf-8")
    rc_null_obj = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(no_git),
            "--native-mode",
            "enabled",
            "--changed-files-json",
            str(cf_bad_obj),
            "--out",
            str(out_bad_obj),
        ],
    )
    assert rc_null_obj.exit_code != 0 and not out_bad_obj.exists()

    cf_emp_list = tmp_path / "cf_emp_list.json"
    out_emp_list = tmp_path / "out_emp_list.json"
    cf_emp_list.write_text("[]", encoding="utf-8")
    rc_emp_list = CliRunner().invoke(
        prepare_input_main,
        [
            "--repo-root",
            str(no_git),
            "--native-mode",
            "enabled",
            "--changed-files-json",
            str(cf_emp_list),
            "--out",
            str(out_emp_list),
        ],
    )
    assert (
        rc_emp_list.exit_code == 0
        and json.loads(out_emp_list.read_text("utf-8"))["changed_files"] == []
    )
