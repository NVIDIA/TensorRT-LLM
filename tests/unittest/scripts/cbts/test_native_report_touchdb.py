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
"""Targeted regression tests for pystart-report, TouchDB caching/readiness, audit, and blocks."""

from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

__extra_import_path__ = ["~/jenkins/scripts/cbts"]

from cbts.blocks import infer_stage_host_arch, parse_stages_from_groovy
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.command.coverage.selection.audit import main as audit_main
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
from cbts.coverage.collection.toolchain_probe import ToolchainFacts
from cbts.coverage.selection.touch_db import (
    TouchDB,
    _is_potentially_in_repo_portal,
    is_harmless_native_drift_path,
)

from scripts.cbts._native_helpers import isolate_cbts_ci_env
from scripts.cbts._native_helpers import run_isolated_python as _run_isolated_python

pytestmark = pytest.mark.cpu_only
cbts_ci_env_fixture = pytest.fixture(autouse=True)(isolate_cbts_ci_env)

_SHA_A, _SHA_B = "a" * 40, "b" * 40


def _py_filler(count: int = 35, prefix: str = "mod") -> set[tuple[str, str]]:
    return {(f"tensorrt_llm/{prefix}_{i}.py", f"fn_{i}") for i in range(count)}


def _save_graph(
    path: Path,
    arch: str,
    known: set[str],
    objects: dict[str, set[str]],
    portals: dict[str, set[str]],
    **kw: Any,
) -> Path:
    NativeBuildGraph(
        host_archs={arch},
        known_files=known,
        object_files=objects,
        portal_to_objects=portals,
        **kw,
    ).save_json_gz(path)
    return path


def _write_leaf(
    path: Path,
    stage: str,
    touches: dict[str, set[tuple[str, str]]],
    outcomes: Mapping[str, str] | None = None,
    *,
    uid: str | None = None,
    diagnostics: Mapping[str, Mapping[str, str]] | None = None,
    repository_root: str | Path | None = None,
) -> Path:
    eff_uid = uid or f"{stage}/p1"
    eff_diag = (
        dict(diagnostics)
        if diagnostics is not None
        else {
            eff_uid: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        }
    )
    write_leaf_database(
        path,
        stage=stage,
        process_uid=eff_uid,
        touches=touches,
        outcomes=dict(outcomes) if outcomes is not None else {k: "passed" for k in touches if k},
        diagnostics=eff_diag,
        repository_root=str(repository_root) if repository_root else None,
    )
    return path


def _run_report(
    glob_pat: str | Path,
    out_sqlite: str | Path | None = None,
    *,
    graphs: Sequence[str | Path] = (),
    out_dir: str | Path | None = None,
    full_html: bool = False,
    out_json: str | Path | None = None,
    source_root: str | Path | None = None,
    expect_ok: bool = True,
) -> Result:
    args = ["--glob", str(glob_pat)]
    if out_sqlite is not None:
        args += ["--out-sqlite", str(out_sqlite)]
    if out_dir is not None:
        args += ["--out-dir", str(out_dir)]
    if full_html:
        args.append("--full-html")
    if out_json is not None:
        args += ["--out-json", str(out_json)]
    if source_root is not None:
        args += ["--source-root", str(source_root)]
    for g in graphs:
        args += ["--native-build-graph", str(g)]
    res = CliRunner().invoke(pystart_report_main, args)
    assert (res.exit_code == 0) == expect_ok, res.output
    return res


def test_unreadable_or_unsupported_native_graph_preserves_python_and_healthy_host(
    tmp_path: Path,
) -> None:
    """Verify unreadable/unsupported graph never aborts Python report or healthy host."""
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "py_mod.py").write_text(
        "def py_fn():\n    return 1\n", encoding="utf-8"
    )

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    hit = {("tensorrt_llm/py_mod.py", "py_fn"), (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_simd")}
    _write_leaf(
        cov_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::test_x86": hit},
        uid="h100/p1",
        repository_root=repo,
    )
    _write_leaf(
        cov_dir / ".cbtscov.gb10.sqlite",
        "GB10-PyTorch-1",
        {"t.py::test_arm": hit},
        uid="gb10/p1",
        repository_root=repo,
    )
    gx_path = _save_graph(
        tmp_path / "native_build_graph_x86_64.json.gz",
        "x86_64",
        {"cpp/x86_simd.cu"},
        {"x86.o": {"cpp/x86_simd.cu"}},
        {"cuda_kernel:k_simd": {"x86.o"}},
    )

    bad_corrupt = tmp_path / "corrupt_arm.json.gz"
    bad_corrupt.write_bytes(b"not-a-valid-gzip-stream")
    valid_prefix = gzip.compress(
        b'{"schema":"cbts-native-build-graph-v2","host_archs":["aarch64"],"files":['
    )
    bad_truncated = tmp_path / "truncated_stream_arm.json.gz"
    bad_truncated.write_bytes(valid_prefix[:-4])
    bad_schema = tmp_path / "unsupported_schema.json.gz"
    bad_schema.write_bytes(
        gzip.compress(b'{"schema":"unsupported-future-v99","host_archs":["aarch64"]}')
    )

    for idx, bad_arm in enumerate((bad_corrupt, bad_truncated, bad_schema)):
        out_db, out_html = tmp_path / f"dual_{idx}.sqlite", tmp_path / f"html_{idx}"
        res = _run_report(
            cov_dir / ".cbtscov.*.sqlite",
            out_db,
            graphs=(gx_path, bad_arm),
            out_dir=out_html,
            source_root=repo,
        )
        assert "warning: ignoring unusable native build graph" in res.output
        assert "2 tests · 1 product files touched" in (out_html / "index.html").read_text("utf-8")
        with TouchDB.open(out_db) as db:
            assert db.has_native_file_v1()
            assert db.native_host_archs() == frozenset({"x86_64"})
            assert db.native_covered_stage_families() == frozenset({"DGX_H100-PyTorch"})
            assert db.tests_touching_file("cpp/x86_simd.cu") == {
                "DGX_H100-PyTorch-1/t.py::test_x86"
            }
            assert db.meta("unresolved_portals") == "0"
            assert db.native_unresolved_portal_cases()[0] == frozenset(
                {"GB10-PyTorch-1/t.py::test_arm"}
            )

    out_only_bad = tmp_path / "only_bad.sqlite"
    _run_report(cov_dir / ".cbtscov.*.sqlite", out_only_bad, graphs=(bad_schema,), source_root=repo)
    with TouchDB.open(out_only_bad) as db:
        assert not db.has_native_file_v1()
        assert db.native_host_archs() == frozenset()
        assert db.native_covered_stage_families() == frozenset()
        assert db.meta("files") == "1" and db.meta("functions") == "1"


def test_touchdb_roundtrip_strict_drift_guard_and_cache_mutation_safety(tmp_path: Path) -> None:
    """Verify drift round-trip, dynamic external module discovery, and cache mutation safety."""
    for ok_path in (
        "docs/architecture.md",
        "docs/sub/guide.rst",
        "./docs/faq.txt",
        "README.md",
        "LICENSE",
        "LICENSE-2.0.txt",
        "SECURITY.md",
    ):
        assert is_harmless_native_drift_path(ok_path), ok_path

    for conflict_path in (
        "",
        "/abs/docs/a.md",
        "../docs/a.md",
        "docs/../cpp/a.cu",
        "docs/CMakeLists.txt",
        "docs/requirements.txt",
        "LICENSE.py",
        "scripts/build_wheel.py",
        "jenkins/Build.groovy",
        "tensorrt_llm/_torch/modules/mlp.py",
        "examples/visual_gen/configs/flux3-fp4-1gpu.yaml",
        "cpp/tensorrt_llm/flash_mla/CMakeLists.txt",
        "cpp/tensorrt_llm/kernels/sibling.cu",
        "requirements.txt",
    ):
        assert not is_harmless_native_drift_path(conflict_path), conflict_path

    # Dynamic stdlib, installed site-packages, and ToolchainFacts external namespace/SO checks
    custom_facts = ToolchainFacts()
    object.__setattr__(custom_facts, "external_torch_namespaces", ("custom_ext_ns", "aten"))
    object.__setattr__(custom_facts, "external_so_prefixes", ("libcustom_ext.so", "libc.so"))
    for ext_portal in (
        "portal:unittest.mock:MagicMock",
        "portal:collections.abc:Mapping",
        "portal:_sqlite3.cpython-312-x86_64-linux-gnu.so:connect",
        "portal:pytest:main",
        "portal:yaml:safe_load",
        "torch_op:custom_ext_ns::op",
        "portal:libcustom_ext.so.1:fn",
    ):
        assert not _is_potentially_in_repo_portal(ext_portal, custom_facts), ext_portal
    for repo_portal in (
        "portal:tensorrt_llm._utils:fn",
        "portal:libalias_symlink.so:c_fn",
        "torch_op:trtllm::op",
    ):
        assert _is_potentially_in_repo_portal(repo_portal, custom_facts), repo_portal

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    _write_leaf(
        cov_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::test_full": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"), *_py_filler(35)},
            "t.py::test_sparse": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"),
                *_py_filler(5, "sp"),
            },
        },
        uid="h100/p1",
    )
    g_path = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/k1.cu", "cpp/disjoint.cu"},
        {"k1.o": {"cpp/k1.cu"}, "d.o": {"cpp/disjoint.cu"}},
        {"cuda_kernel:k1": {"k1.o"}},
    )
    out_db = tmp_path / "touchmap.sqlite"
    _run_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=(g_path,))

    for bad_drift in (
        "",
        "scripts/build_wheel.py",
        "cpp/tensorrt_llm/flash_mla/CMakeLists.txt",
        "cpp/disjoint.cu",
        "examples/visual_gen/configs/flux3-fp4-1gpu.yaml",
    ):
        assert not is_harmless_native_drift_path(bad_drift)
    assert is_harmless_native_drift_path("docs/guide.md")
    assert is_harmless_native_drift_path("README.md")

    with TouchDB.open(out_db) as db:
        db.known_tests().clear()
        assert len(db.known_tests()) == 2
        db.known_by_family()["DGX_H100-PyTorch"].clear()
        assert len(db.known_by_family()["DGX_H100-PyTorch"]) == 2
        db.tests_touching_file("cpp/k1.cu").clear()
        assert len(db.tests_touching_file("cpp/k1.cu")) == 2

        assert db.untrusted_tests("w.py", (), 0) == set()
        assert db.untrusted_tests("w.py", (), 10) == {"DGX_H100-PyTorch-1/t.py::test_sparse"}
        assert db.untrusted_tests("w.py", (), 30) == {"DGX_H100-PyTorch-1/t.py::test_sparse"}
        assert db.untrusted_tests("w.py", (), 40) == {
            "DGX_H100-PyTorch-1/t.py::test_full",
            "DGX_H100-PyTorch-1/t.py::test_sparse",
        }


def test_recursive_glob_isolation_overwrite_guards_and_spool_only_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sibling run isolation, mixed/empty glob guards, and spool-only reducer."""
    monkeypatch.chdir(tmp_path)
    run_a, run_b = tmp_path / "run-A" / "shard1", tmp_path / "run-B"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)

    _write_leaf(
        run_a / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t_a.py::test_a": {("tensorrt_llm/a.py", "fa")}},
        uid="h100/p1",
    )
    (run_a / ".tmp-.cbtscov.h100.sqlite").write_bytes(b"partial")
    (run_a / "partial.tmp.1.sqlite").write_bytes(b"partial")
    (run_b / ".cbtsnative.b.99.abcd.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_b.py::test_from_run_b\ncuda_kernel:k_b\n",
        encoding="utf-8",
    )
    g_path = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/kb.cu"},
        {"kb.o": {"cpp/kb.cu"}},
        {"cuda_kernel:k_b": {"kb.o"}},
    )

    out_a = tmp_path / "out_a.sqlite"
    _run_report("run-A/**/.cbtscov.*.sqlite", out_a, graphs=(g_path,))
    with TouchDB.open(out_a) as db:
        assert db.known_tests() == {"DGX_H100-PyTorch-1/t_a.py::test_a"}
        assert db.tests_touching_file("cpp/kb.cu") == set()

    coloc = tmp_path / "coloc"
    coloc.mkdir()
    exact_db = coloc / "agg_existing.sqlite"
    exact_db.write_bytes(out_a.read_bytes())
    (coloc / ".cbtsnative.s.1.1234.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_sp.py::test_sp\ncuda_kernel:k_b\n",
        encoding="utf-8",
    )
    out_exact = tmp_path / "out_exact.sqlite"
    _run_report(exact_db, out_exact)
    with TouchDB.open(out_exact) as db:
        assert db.known_tests() == {"DGX_H100-PyTorch-1/t_a.py::test_a"}

    sentinel = out_exact.read_bytes()
    empty_leaf_dir = tmp_path / "only_aggregate"
    empty_leaf_dir.mkdir()
    (empty_leaf_dir / "agg.sqlite").write_bytes(sentinel)
    for bad_glob in (
        "coloc/.cbts*",
        "coloc/agg_*.sqlite",
        "run-A/partial.tmp.1.sqlite",
        "only_aggregate/**",
    ):
        _run_report(bad_glob, out_exact, expect_ok=False)
        assert out_exact.read_bytes() == sentinel

    spool_dir = tmp_path / "spool_only_run"
    spool_dir.mkdir()
    (spool_dir / ".cbtsnative.h100.10.aaaa.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_s.py::test_s1\ncuda_kernel:k_b\n", encoding="utf-8"
    )
    (spool_dir / ".cbtsnative.h100.11.bbbb.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_s.py::test_s2\n__CBTS_FINAL__\n", encoding="utf-8"
    )
    out_spool, html_spool = tmp_path / "out_spool.sqlite", tmp_path / "html_spool"
    _run_report("spool_only_run/**", out_spool, graphs=(g_path,), out_dir=html_spool)
    assert "2 data files merged" in (html_spool / "index.html").read_text(encoding="utf-8")
    with TouchDB.open(out_spool) as db:
        assert db.tests_touching_file("cpp/kb.cu") == {"DGX_H100-PyTorch-1/t_s.py::test_s1"}
        assert not db.has_native_file_v1()
        assert db.native_covered_stage_families() == frozenset()


def test_gb10_groovy_host_arch_terminal_cbts_lookup_and_per_host_fallback(tmp_path: Path) -> None:
    """Verify GB10 markers, Groovy `+=`, terminal-only `-cbts` strip, and per-host fallback."""
    assert infer_stage_host_arch("GB10-PyTorch-1") == "aarch64"
    assert infer_stage_host_arch("GB10-PyTorch-Post-Merge-1") == "aarch64"
    assert infer_stage_host_arch("DGX_H100-PyTorch-1") == "x86_64"
    assert infer_stage_host_arch("MysteryCustomStage-1") == ""

    groovy = tmp_path / "L0_Test.groovy"
    groovy.write_text(
        'x86TestConfigs = [\n    "GH200-SimOnX86-1": ["x86", "l0_sim", 1, 1],\n]\n'
        'SBSATestConfigs = [\n    "GB10-PyTorch-1": ["gb10x", "l0_gb10", 1, 1],\n]\n'
        'SBSATestConfigs += [\n    "GB10-PyTorch-Post-Merge-1": ["gb10x-single", "l0_gb10", 1, 1],\n]\n'
        'mysteryConfigs = [\n    "Mystery-Custom-1": ["custom", "l0_custom", 1, 1],\n]\n',
        encoding="utf-8",
    )
    stages = parse_stages_from_groovy(groovy, include_post_merge=True)
    assert stages["GH200-SimOnX86-1"].cpu_arch == "x86"
    assert stages["GH200-SimOnX86-1"].mako["cpu"] == "x86_64"
    assert infer_stage_host_arch("GH200-SimOnX86-1", stages) == "x86_64"
    assert infer_stage_host_arch("GH200-SimOnX86-1-cbts", stages) == "x86_64"
    assert infer_stage_host_arch("GH200-SimOnX86-1-retry-1", stages) == "aarch64"
    assert stages["GB10-PyTorch-1"].cpu_arch == "sbsa"
    assert stages["GB10-PyTorch-Post-Merge-1"].cpu_arch == "sbsa"
    assert stages["Mystery-Custom-1"].cpu_arch == ""
    assert "cpu" not in stages["Mystery-Custom-1"].mako

    cov = tmp_path / "cov"
    cov.mkdir()
    portal_hit = {(NATIVE_PORTAL_SENTINEL, "portal:bindings.so:Cls.method")}
    for fn, st in (
        ("h100", "DGX_H100-PyTorch-1"),
        ("gb10_pre", "GB10-PyTorch-1"),
        ("gb10_post", "GB10-PyTorch-Post-Merge-1"),
    ):
        _write_leaf(cov / f".cbtscov.{fn}.sqlite", st, {"t.py::test_op": portal_hit})

    gx_path = _save_graph(
        tmp_path / "gx.json.gz",
        "x86_64",
        {"cpp/x86_exact.cpp", "cpp/x86_other.cpp"},
        {"x86_exact.o": {"cpp/x86_exact.cpp"}, "x86_other.o": {"cpp/x86_other.cpp"}},
        {
            "so:bindings.so": {"x86_exact.o", "x86_other.o"},
            "so_sym:bindings.so:Cls.method": {"x86_exact.o"},
        },
    )
    ga_path = _save_graph(
        tmp_path / "ga.json.gz",
        "aarch64",
        {"cpp/arm_fallback.cpp"},
        {"arm_fb.o": {"cpp/arm_fallback.cpp"}},
        {"so:bindings.so": {"arm_fb.o"}},
    )
    out_dual = tmp_path / "dual.sqlite"
    _run_report(cov / ".cbtscov.*.sqlite", out_dual, graphs=(gx_path, ga_path))
    with TouchDB.open(out_dual) as db:
        assert db.tests_touching_file("cpp/x86_exact.cpp") == {"DGX_H100-PyTorch-1/t.py::test_op"}
        assert db.tests_touching_file("cpp/x86_other.cpp") == set()
        assert db.tests_touching_file("cpp/arm_fallback.cpp") == {
            "GB10-PyTorch-1/t.py::test_op",
            "GB10-PyTorch-Post-Merge-1/t.py::test_op",
        }


def test_python_summary_isolation_zero_python_completeness_and_unresolved_portals(
    tmp_path: Path,
) -> None:
    """Verify Python report/rate isolation, 0-Python-func audit/trust, in-repo misses."""
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "only_py.py").write_text(
        "def py_fn():\n    return 1\n", encoding="utf-8"
    )

    cov = tmp_path / "cov"
    cov.mkdir()
    _write_leaf(
        cov / ".cbtscov.1.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::test_mixed": {
                ("tensorrt_llm/only_py.py", "py_fn"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k2"),
            },
            "t.py::test_native_unresolved": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::mystery_op"),
                (NATIVE_PORTAL_SENTINEL, "portal:libalias_symlink.so:c_fn"),
            },
            "t.py::test_ext_noise": {
                ("tensorrt_llm/only_py.py", "py_fn"),
                (NATIVE_PORTAL_SENTINEL, "torch_op:aten::add"),
                (NATIVE_PORTAL_SENTINEL, "portal:libc.so.6:puts"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:_ZN2at6native18elementwise_kernelE"),
            },
            "": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::collect_unresolved")},
        },
        outcomes={
            "t.py::test_mixed": "passed",
            "t.py::test_native_unresolved": "passed",
            "t.py::test_ext_noise": "passed",
            "t.py::test_outcome_only": "passed",
        },
        uid="h100/p1",
        repository_root=repo,
    )
    gp = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/k1.cu", "cpp/k2.cu"},
        {"k1.o": {"cpp/k1.cu"}, "k2.o": {"cpp/k2.cu"}},
        {"cuda_kernel:k1": {"k1.o"}, "cuda_kernel:k2": {"k2.o"}},
    )

    out_flat, html_flat, json_flat = (
        tmp_path / "flat.sqlite",
        tmp_path / "html_flat",
        tmp_path / "flat.json",
    )
    _run_report(
        cov / ".cbtscov.*.sqlite",
        out_flat,
        graphs=(gp,),
        out_dir=html_flat,
        full_html=True,
        out_json=json_flat,
        source_root=repo,
    )
    index_html = (html_flat / "index.html").read_text(encoding="utf-8")
    assert "1 product files touched" in index_html and "2 native files touched" in index_html
    jmap = json.loads(json_flat.read_text(encoding="utf-8"))
    assert "DGX_H100-PyTorch-1/t.py::test_outcome_only" not in jmap
    assert "DGX_H100-PyTorch-1/t.py::test_native_unresolved" in jmap

    with TouchDB.open(out_flat) as db:
        assert (
            db.meta("files"),
            db.meta("functions"),
            db.meta("native_files"),
            db.meta("tests"),
        ) == (
            "1",
            "1",
            "2",
            "3",
        )
        assert db.meta("file_rate_pct") == "100.00" and db.meta("func_rate_pct") == "100.00"
        assert db.per_test_footprint() == {
            "DGX_H100-PyTorch-1/t.py::test_mixed": 1,
            "DGX_H100-PyTorch-1/t.py::test_native_unresolved": 0,
            "DGX_H100-PyTorch-1/t.py::test_ext_noise": 1,
        }
        untrusted = db.untrusted_tests("w.py", (), 2)
        assert {
            "DGX_H100-PyTorch-1/t.py::test_native_unresolved",
            "DGX_H100-PyTorch-1/t.py::test_mixed",
        } <= untrusted
        assert db.native_unresolved_portal_cases() == (
            frozenset({"DGX_H100-PyTorch-1/t.py::test_native_unresolved"}),
            frozenset({"DGX_H100-PyTorch-1"}),
        )

    audit_res = CliRunner().invoke(
        audit_main, ["--db", str(out_flat), "--list-untrusted", "--test-db", ""]
    )
    assert audit_res.exit_code == 0, audit_res.output
    assert "known tests: 3 (2 with Python hits)" in audit_res.output
    assert (
        "[    0 Python funcs] DGX_H100-PyTorch-1/t.py::test_native_unresolved" in audit_res.output
    )


def test_installed_wheel_project_url_source_commit_and_conflict_gating(tmp_path: Path) -> None:
    """Verify installed wheel `Project-URL: Source Commit` parsing in leaf & reducer."""
    import os
    import subprocess
    import sys

    cbts_root = Path(__file__).resolve().parents[4] / "jenkins" / "scripts" / "cbts"
    sha_a = "abcdef01" * 5
    sha_b = "12345678" * 5
    repo_checkout = tmp_path / "checkout"
    repo_checkout.mkdir()

    def _make_site_wheel(name: str, project_urls: list[str]) -> Path:
        sp = tmp_path / name / "lib" / "python3.12" / "site-packages"
        pkg = sp / "tensorrt_llm"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
        dist = sp / "tensorrt_llm-1.4.0a0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: tensorrt_llm\nVersion: 1.4.0a0\n"
            + "".join(f"Project-URL: {u}\n" for u in project_urls),
            encoding="utf-8",
        )
        return sp

    def _emit_leaf_in_subproc(
        sp: Path,
        leaf_path: Path,
        *,
        expected_commit: str,
        external_wheel: str,
        import_tllm: bool = True,
        expected_match: bool = True,
        touch_files: tuple[str, ...] = ("tensorrt_llm/__init__.py",),
    ) -> dict[str, str]:
        leaf_path.parent.mkdir(parents=True, exist_ok=True)
        t_pairs = {(fp, "f") for fp in touch_files}
        code = (
            ("import tensorrt_llm\n" if import_tllm else "")
            + "from cbts.coverage.collection.compact_db import write_leaf_database\n"
            + "from cbts.coverage.collection.native_runtime import _wheel_matches\n"
            + (
                f"wm = _wheel_matches({expected_commit!r})\nassert wm is {expected_match!r}, wm\n"
                if expected_commit
                else ""
            )
            + f"write_leaf_database({str(leaf_path)!r}, process_uid='A100X-PyTorch-1.X11223344.pid7', "
            + f"stage='A100X-PyTorch-1', touches={{'t.py::test_x': {t_pairs!r}}}, "
            + f"outcomes={{'t.py::test_x': 'passed'}}, taints=set(), repository_root={str(repo_checkout)!r})\n"
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CBTS_EXPECTED_COMMIT", "gitlabCommit", "GIT_COMMIT")
        }
        env["PYTHONPATH"] = f"{sp}:{cbts_root}"
        env["CBTS_EXTERNAL_WHEEL"] = external_wheel
        if expected_commit:
            env["CBTS_EXPECTED_COMMIT"] = expected_commit
        subprocess.run(
            [sys.executable, "-c", code], cwd=str(tmp_path), env=env, check=True, timeout=30
        )
        with sqlite3.connect(leaf_path) as con:
            return dict(con.execute("SELECT key, value FROM meta"))

    url_a = f"Source Commit, https://github.com/NVIDIA/TensorRT-LLM/commit/{sha_a}"
    sp_match = _make_site_wheel("wheel_match", ["Homepage, https://nvidia.com", url_a])

    # 1. Matching installed wheel (`Project-URL: Source Commit`) succeeds for both in-build and external reuse.
    for ext_flag, sub_n in (("false", "inbuild"), ("true", "reused")):
        cov_ok = tmp_path / f"cov_{sub_n}"
        leaf_ok = cov_ok / ".cbtscov.w1.sqlite"
        meta_ok = _emit_leaf_in_subproc(
            sp_match, leaf_ok, expected_commit=sha_a.upper(), external_wheel=ext_flag
        )
        assert meta_ok.get("commit") == sha_a
        assert "commit_conflict" not in meta_ok
        out_ok = tmp_path / f"out_{sub_n}.sqlite"
        rc_ok = CliRunner().invoke(
            pystart_report_main,
            [
                "--glob",
                str(cov_ok / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_ok),
                "--expected-commit",
                sha_a,
            ],
        )
        assert rc_ok.exit_code == 0, rc_ok.output

    # 2. Mismatched imported wheel (`sha_a` wheel running in a `sha_b` job) fails closed for both
    # `"false"` and `"true"`, while synthetic unimported leaf callers stay isolated from host wheels.
    for ext_f in ("false", "true"):
        cov_bad = tmp_path / f"cov_mismatch_{ext_f}"
        leaf_bad = cov_bad / ".cbtscov.w1.sqlite"
        meta_bad = _emit_leaf_in_subproc(
            sp_match,
            leaf_bad,
            expected_commit=sha_b,
            external_wheel=ext_f,
            import_tllm=True,
            expected_match=False,
        )
        assert meta_bad.get("commit_conflict") == "1"
        assert "commit" not in meta_bad
        out_bad = tmp_path / f"out_mismatch_{ext_f}.sqlite"
        rc_bad = CliRunner().invoke(
            pystart_report_main,
            [
                "--glob",
                str(cov_bad / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_bad),
                "--expected-commit",
                sha_b.upper(),
            ],
        )
        assert rc_bad.exit_code != 0 and not out_bad.exists()
    meta_synth = _emit_leaf_in_subproc(
        sp_match,
        tmp_path / "cov_synth_isolated" / ".cbtscov.w1.sqlite",
        expected_commit=sha_b,
        external_wheel="false",
        import_tllm=False,
        expected_match=False,
    )
    assert meta_synth.get("commit") == sha_b and "commit_conflict" not in meta_synth

    # 3. Stripped `.dist-info` or missing `Source Commit` leaves stage unstamped + stage-tainted
    # (without aborting verified sibling stages), whereas duplicate or non-official-host `Source Commit`
    # marks `commit_conflict = '1'`!
    sp_no_dist = tmp_path / "wheel_stripped" / "lib" / "python3.12" / "site-packages"
    (sp_no_dist / "tensorrt_llm").mkdir(parents=True)
    (sp_no_dist / "tensorrt_llm" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    strip_leaf = tmp_path / "cov_strip" / ".cbtscov.w1.sqlite"
    meta_strip = _emit_leaf_in_subproc(
        sp_no_dist,
        strip_leaf,
        expected_commit=sha_a,
        external_wheel="false",
        expected_match=False,
    )
    assert "commit" not in meta_strip and "commit_conflict" not in meta_strip
    with sqlite3.connect(strip_leaf) as con_st:
        assert con_st.execute(
            "SELECT reason FROM taint WHERE reason='missing_wheel_source_commit'"
        ).fetchone() == ("missing_wheel_source_commit",)
    sp_miss = _make_site_wheel("wheel_missing_url", ["Homepage, https://example.com"])
    miss_leaf = tmp_path / "cov_miss" / ".cbtscov.w1.sqlite"
    meta_miss = _emit_leaf_in_subproc(
        sp_miss,
        miss_leaf,
        expected_commit=sha_a,
        external_wheel="false",
        expected_match=False,
    )
    assert "commit" not in meta_miss and "commit_conflict" not in meta_miss
    for idx_u, (urls_u, exp_c_u) in enumerate(
        (
            ([url_a, url_a], ""),
            ([f"Source Commit, https://evil.example.com/other/commit/{sha_a}"], sha_a),
        )
    ):
        sp_u = _make_site_wheel(f"wheel_bad_url_{idx_u}", urls_u)
        meta_u = _emit_leaf_in_subproc(
            sp_u,
            tmp_path / f"cov_u_{idx_u}" / ".cbtscov.w1.sqlite",
            expected_commit=exp_c_u,
            external_wheel="false",
            expected_match=False,
        )
        assert meta_u.get("commit_conflict") == "1"

    # 4. Raw `site-packages/tensorrt_llm/...` touch paths without `sys.modules["tensorrt_llm"]`
    # still verify the installed wheel's `Source Commit` against `expected_commit`.
    raw_sp_init = str(sp_match / "tensorrt_llm" / "__init__.py")
    meta_raw_bad = _emit_leaf_in_subproc(
        sp_match,
        tmp_path / "cov_raw_sp_bad" / ".cbtscov.w1.sqlite",
        expected_commit=sha_b,
        external_wheel="false",
        import_tllm=False,
        expected_match=False,
        touch_files=(raw_sp_init,),
    )
    assert meta_raw_bad.get("commit_conflict") == "1" and "commit" not in meta_raw_bad
    meta_raw_ok = _emit_leaf_in_subproc(
        sp_match,
        tmp_path / "cov_raw_sp_ok" / ".cbtscov.w1.sqlite",
        expected_commit=sha_a,
        external_wheel="false",
        import_tllm=False,
        expected_match=True,
        touch_files=(raw_sp_init,),
    )
    assert meta_raw_ok.get("commit") == sha_a and "commit_conflict" not in meta_raw_ok

    # 5. Unpinned (`env_commit == ""`) run mixing installed wheel `A` with checkout `HEAD != A`
    # marks `commit_conflict = '1'`, while matching `[wheel == checkout HEAD]` stamps cleanly.
    subprocess.run(["git", "init", "-q"], cwd=str(repo_checkout), check=True, timeout=30)
    ex_py = repo_checkout / "examples" / "run_demo.py"
    ex_py.parent.mkdir(parents=True, exist_ok=True)
    ex_py.write_text("def demo():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_checkout), check=True, timeout=30)
    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e",
            "commit",
            "-qm",
            "init checkout",
        ],
        cwd=str(repo_checkout),
        check=True,
        timeout=30,
    )
    sha_repo = (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_checkout), text=True, timeout=30
        )
        .strip()
        .lower()
    )
    assert sha_repo != sha_a
    meta_mix_unpinned = _emit_leaf_in_subproc(
        sp_match,
        tmp_path / "cov_mix_unpinned" / ".cbtscov.w1.sqlite",
        expected_commit="",
        external_wheel="false",
        import_tllm=True,
        touch_files=(raw_sp_init, str(ex_py)),
    )
    assert meta_mix_unpinned.get("commit_conflict") == "1" and "commit" not in meta_mix_unpinned

    sp_repo_match = _make_site_wheel(
        "wheel_repo_match",
        [f"Source Commit, https://github.com/NVIDIA/TensorRT-LLM/commit/{sha_repo}"],
    )
    meta_same_unpinned = _emit_leaf_in_subproc(
        sp_repo_match,
        tmp_path / "cov_same_unpinned" / ".cbtscov.w1.sqlite",
        expected_commit="",
        external_wheel="false",
        import_tllm=True,
        touch_files=(str(sp_repo_match / "tensorrt_llm" / "__init__.py"), str(ex_py)),
    )
    assert (
        meta_same_unpinned.get("commit") == sha_repo and "commit_conflict" not in meta_same_unpinned
    )


def test_junit_passed_outcome_and_cbts_suffix_persistent_taint(tmp_path: Path) -> None:
    """Verify `_verify_junit_stage_completeness` requires `outcome='passed'` and taints `-cbts` stages."""
    cov_d = tmp_path / "cov_j"
    cov_d.mkdir()
    puid = "A100X-PyTorch-1-cbts/node1.X11223344.pid42"
    write_leaf_database(
        str(cov_d / ".cbtscov.A100X-PyTorch-1-cbts.a.pid42.sqlite"),
        stage="A100X-PyTorch-1-cbts",
        process_uid=puid,
        touches={
            "t.py::test_other": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)},
            "t.py::test_retry": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)},
        },
        outcomes={"t.py::test_other": "passed", "t.py::test_retry": "failed"},
        taints=set(),
        diagnostics={
            puid: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    jxml = tmp_path / "results.xml"
    jxml.write_text(
        '<testsuite><testcase classname="A100X-PyTorch-1.t" name="test_retry"/></testsuite>\n',
        encoding="utf-8",
    )
    gp = tmp_path / "g.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/ka.cu"},
        object_files={"ka.o": {"cpp/ka.cu"}},
        portal_to_objects={"cuda_kernel:k_a": {"ka.o"}},
        build_commit=_SHA_A,
    ).save_json_gz(gp)
    with sqlite3.connect(cov_d / ".cbtscov.A100X-PyTorch-1-cbts.a.pid42.sqlite") as con_c:
        con_c.execute("INSERT OR REPLACE INTO meta VALUES ('commit', ?)", (_SHA_A,))
    out1 = tmp_path / "agg1.sqlite"
    res1 = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_d / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out1),
            "--expected-junit",
            str(jxml),
            "--expected-commit",
            _SHA_A,
            "--native-build-graph",
            str(gp),
        ],
    )
    assert res1.exit_code == 0, res1.output
    with TouchDB.open(out1) as db1:
        assert db1.has_native_file_v1()
        assert db1.native_covered_stages() == frozenset()

    # Re-merging `agg1.sqlite` without `--expected-junit` must keep `has_native_file_v1()` valid
    # AND keep `A100X-PyTorch-1` excluded via persistent taint!
    out2 = tmp_path / "agg2.sqlite"
    res2 = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(out1),
            "--expected-commit",
            _SHA_A,
            "--out-sqlite",
            str(out2),
        ],
    )
    assert res2.exit_code == 0, res2.output
    with TouchDB.open(out2) as db2:
        assert db2.has_native_file_v1()
        assert db2.native_covered_stages() == frozenset()

    # Pessimistic `process_diagnostic` merge (`cbts_native_final='0'` / `cbts_aux_tracker='0'` wins)
    # and distinct recursive `.spool` `puid`s prevent fail-open stage certification.
    # Real `PyStartTracker` leaf stamps `cbts_aux_tracker='0'` so merging with `cbts_aux_tracker='1'`
    # (or `cbts_native_final='0'`) triggers `ON CONFLICT` and preserves `'0'` fail-closed (isolated child!).
    real_trk_d = tmp_path / "real_trk_d"
    real_trk_d.mkdir()
    (tmp_path / "pkg_r" / "tensorrt_llm").mkdir(parents=True)
    if hasattr(sys, "monitoring"):
        trk_out = _run_isolated_python(
            """
            from cbts.coverage.collection.pystart import PyStartTracker
            tr_r = PyStartTracker([PAYLOAD["pkg"]], PAYLOAD["dir"], stage="A100X-PyTorch-1")
            assert tr_r.start()
            try:
                tr_r.switch_test_context("t.py::test_x")
                tr_r.note_process_diagnostic(tr_r.process_uid, {"cbts_aux_tracker": "1"})
                lf_p = tr_r.save(final=True) or ""
                puid = tr_r.process_uid
            finally:
                tr_r.stop()
            emit({"lf": lf_p, "puid": puid})
            """,
            payload={"pkg": str(tmp_path / "pkg_r"), "dir": str(real_trk_d)},
        )
        lf_real = Path(trk_out["lf"])
        r_puid = str(trk_out["puid"])
    else:
        lf_real = real_trk_d / ".cbtscov.fallback.sqlite"
        r_puid = "A100X-PyTorch-1/fallback.pid1"
        write_leaf_database(
            str(lf_real),
            stage="A100X-PyTorch-1",
            process_uid=r_puid,
            touches={"t.py::test_x": _py_filler(35)},
            outcomes={"t.py::test_x": "passed"},
            diagnostics={
                r_puid: {
                    "cbts_aux_tracker": "0",
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                }
            },
        )
    assert lf_real.is_file()
    lf_spoof, lf_m = tmp_path / "diag_spoof.sqlite", tmp_path / "diag_m.sqlite"
    write_leaf_database(
        str(lf_spoof),
        stage="A100X-PyTorch-1",
        process_uid=r_puid,
        touches={"t.py::test_x": _py_filler(35)},
        outcomes={"t.py::test_x": "passed"},
        diagnostics={r_puid: {"cbts_native_final": "0", "cbts_aux_tracker": "1"}},
    )
    con_dm = merge_databases([lf_real, lf_spoof], lf_m)
    merged_d = dict(
        con_dm.execute("SELECT key, value FROM process_diagnostic_rows WHERE process=?", (r_puid,))
    )
    con_dm.close()
    assert merged_d["cbts_native_final"] == "0" and merged_d["cbts_aux_tracker"] == "0"

    sp_root = tmp_path / "sp_collide"
    (sp_root / "sub1").mkdir(parents=True)
    (sp_root / "sub2").mkdir(parents=True)
    write_leaf_database(
        str(sp_root / "sub1" / ".cbtscov.A100X-PyTorch-1.a.pid42.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1.X11223344.pid42",
        touches={"t.py::test_x": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
        outcomes={"t.py::test_x": "passed"},
        diagnostics={
            "A100X-PyTorch-1.X11223344.pid42": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    (sp_root / "sub1" / ".cbtsnative.s.1.aa.spool").write_text(
        "STAGE\tA100X-PyTorch-1\nTEST\tt.py::test_x\n__CBTS_DLSYM_1__\ncuda_kernel:k_a\n__CBTS_FINAL__\n",
        encoding="utf-8",
    )
    (sp_root / "sub2" / ".cbtsnative.s.1.aa.spool").write_text(
        "STAGE\tA100X-PyTorch-1\nTEST\tt.py::test_x\n__CBTS_DLSYM_1__\ncuda_kernel:k_a\n",
        encoding="utf-8",
    )
    out_spc = tmp_path / "out_spc.sqlite"
    res_spc = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(sp_root / "**"),
            "--out-sqlite",
            str(out_spc),
            "--native-build-graph",
            str(gp),
        ],
    )
    assert res_spc.exit_code == 0, res_spc.output
    with TouchDB.open(out_spc) as db_spc:
        assert db_spc.native_covered_stages() == frozenset()

    # Without `--expected-commit`, `pystart-report` still rejects `GIT_COMMIT` vs leaf commit conflicts
    # and rejects stamped `build_commit != commit_sha` build graphs.
    import os

    unpin_d = tmp_path / "cov_unpin_c"
    unpin_d.mkdir()
    os.environ["CBTS_EXPECTED_COMMIT"] = _SHA_A
    try:
        write_leaf_database(
            str(unpin_d / ".cbtscov.A100X-PyTorch-1.a.pid77.sqlite"),
            stage="A100X-PyTorch-1",
            process_uid="A100X-PyTorch-1.X11223344.pid77",
            touches={
                "t.py::test_x": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}
            },
            outcomes={"t.py::test_x": "passed"},
            diagnostics={
                "A100X-PyTorch-1.X11223344.pid77": {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                }
            },
        )
    finally:
        os.environ.pop("CBTS_EXPECTED_COMMIT", None)

    out_env_mm = tmp_path / "out_env_mm.sqlite"
    r_env_mm = CliRunner(env={"GIT_COMMIT": _SHA_B}).invoke(
        pystart_report_main,
        ["--glob", str(unpin_d / ".cbtscov.*.sqlite"), "--out-sqlite", str(out_env_mm)],
    )
    assert r_env_mm.exit_code != 0 and not out_env_mm.exists()

    g_wrong_c = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/ka.cu"},
        object_files={"ka.o": {"cpp/ka.cu"}},
        portal_to_objects={"cuda_kernel:k_a": {"ka.o"}},
        build_commit="c" * 40,
    )
    g_wrong_p = tmp_path / "g_wrong_c.json.gz"
    g_wrong_c.save_json_gz(g_wrong_p)
    out_g_mm = tmp_path / "out_g_mm.sqlite"
    r_g_mm = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(unpin_d / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_g_mm),
            "--native-build-graph",
            str(g_wrong_p),
        ],
    )
    assert r_g_mm.exit_code != 0 and not out_g_mm.exists()


def test_abi_tagged_in_repo_portal_truncated_junit_empty_spool_and_wheel_origins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ABI-tagged `_postproc.cpython-*.so` retention, corrupt JUnit isolation, and wheel stamps."""
    import os

    from cbts.coverage.collection.compact_db import inspect_installed_wheel_commit
    from cbts.coverage.selection.touch_db import _is_potentially_in_repo_portal

    # 1) Unresolved ABI-tagged `_postproc.cpython-312-x86_64-linux-gnu.so` MUST be treated as in-repo!
    assert _is_potentially_in_repo_portal(
        "portal:_postproc.cpython-312-x86_64-linux-gnu.so:accepts"
    )
    assert _is_potentially_in_repo_portal("so_sym:_postproc.cpython-312-x86_64-linux-gnu.so:init")
    assert _is_potentially_in_repo_portal("cuda_kernel:my_flashinfer_wrapper")
    assert not _is_potentially_in_repo_portal(
        "portal:_sqlite3.cpython-312-x86_64-linux-gnu.so:connect"
    )

    # 2) `inspect_installed_wheel_commit` filters by `name='tensorrt-llm'` without reading unrelated METADATA
    sp_dir = tmp_path / "site_pkgs"
    (sp_dir / "tensorrt_llm").mkdir(parents=True)
    (sp_dir / "tensorrt_llm/__init__.py").write_text("", encoding="utf-8")
    tllm_di = sp_dir / "tensorrt_llm-1.0.dist-info"
    tllm_di.mkdir()
    sha_b = "b" * 40
    (tllm_di / "METADATA").write_text(
        "Name: tensorrt-llm\nVersion: 1.0\n"
        f"Project-URL: Source Commit, https://github.com/NVIDIA/TensorRT-LLM/commit/{sha_b}\n",
        encoding="utf-8",
    )
    bad_di = sp_dir / "aaa_unrelated-0.1.dist-info"
    bad_di.mkdir()
    (bad_di / "METADATA").write_bytes(b"\xff\xfe\x00corrupt")
    os.chmod(bad_di / "METADATA", 0o000)
    try:
        assert inspect_installed_wheel_commit(str(sp_dir / "tensorrt_llm/__init__.py")) == (
            "valid",
            sha_b,
        )
    finally:
        os.chmod(bad_di / "METADATA", 0o644)

    # 3) Truncated `superseded-results.xml` taints only its stage while healthy sibling stage publishes,
    #    and a 0-byte sole spool is rejected!
    j_ws = tmp_path / "junit_ws"
    (j_ws / "junit").mkdir(parents=True)
    _write_leaf(
        j_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.pid1.sqlite",
        stage="DGX_H100-PyTorch-1",
        uid="h1/p1",
        touches={"t.py::test_ok": _py_filler(35)},
        outcomes={"t.py::test_ok": "passed"},
    )
    (j_ws / "junit/DGX_H100-PyTorch-2.0.superseded-results.xml").write_text(
        "<testsuite><testcase classname='DGX_H100-PyTorch-2.t", encoding="utf-8"
    )
    out_j = tmp_path / "out_j.sqlite"
    out_j_dir = tmp_path / "out_j_html"
    rj = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(j_ws / ".cbtscov.*.sqlite"),
            "--expected-junit",
            str(j_ws / "junit/*.xml"),
            "--out-sqlite",
            str(out_j),
            "--out-dir",
            str(out_j_dir),
        ],
    )
    assert rj.exit_code == 0, rj.output
    assert out_j.is_file() and (out_j_dir / "multi_node_ranks.json").is_file()

    empty_sp_ws = tmp_path / "empty_sp_ws"
    empty_sp_ws.mkdir()
    (empty_sp_ws / ".cbtsnative.s1.spool").write_bytes(b"")
    out_emp = tmp_path / "out_emp.sqlite"
    remp = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(empty_sp_ws / ".cbtsnative.*.spool"),
            "--expected-commit",
            sha_b,
            "--out-sqlite",
            str(out_emp),
        ],
    )
    assert remp.exit_code != 0 and not out_emp.exists()

    # Prefix-less `**/.cbtscov.*.sqlite` glob must still scan sibling roster-only directories!
    rost_ws = tmp_path / "rost_ws"
    (rost_ws / "stage_ok").mkdir(parents=True)
    (rost_ws / "stage_pend").mkdir(parents=True)
    (rost_ws / "stage_ok" / ".cbtscov.DGX_H100-PyTorch-1.h1.pid1.sqlite").write_bytes(
        (j_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.pid1.sqlite").read_bytes()
    )
    (rost_ws / "stage_pend" / ".cbtsroster.999.pending").write_text(
        "STAGE\tDGX_H100-PyTorch-2\nINIT_TEST\t\nREASON\tunflushed\nPROCESS_UID\tp9\n",
        encoding="utf-8",
    )
    out_rost = tmp_path / "out_rost.sqlite"
    orig_cwd = os.getcwd()
    try:
        os.chdir(rost_ws)
        rr_rost = CliRunner().invoke(
            pystart_report_main,
            [
                "--glob",
                "**/.cbtscov.*.sqlite",
                "--expected-commit",
                sha_b,
                "--out-sqlite",
                str(out_rost),
            ],
        )
    finally:
        os.chdir(orig_cwd)
    assert rr_rost.exit_code == 0, rr_rost.output
    with sqlite3.connect(out_rost) as con_r:
        t_stages = {r[0] for r in con_r.execute("SELECT stage FROM taint_rows")}
    assert "DGX_H100-PyTorch-2" in t_stages

    # 4) (a) Valid-gzip archive cut right after a zero-padded member (no tar EOF blocks) is rejected;
    #    (b) corrupt dedicated `CPP` JUnit (`DGX_H100-CPP-1`) does NOT return `*` to veto healthy GPU stages;
    #    (c) multi-node JUnit `<testcase>` missing `name` is isolated without raising `KeyError`!
    import gzip as _gz_mod
    import io as _io_mod
    import tarfile as _tf_mod

    from cbts.command.coverage.collection.pystart_report import _infer_stages_from_junit_path
    from cbts.coverage.collection.extract_inputs import extract_coverage_inputs

    cut_src = tmp_path / "cut_arc_src"
    cut_out = tmp_path / "cut_arc_out"
    cut_src.mkdir()
    raw_buf = _io_mod.BytesIO()
    with _tf_mod.open(fileobj=raw_buf, mode="w") as tf_w:
        leaf_bytes = (j_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.pid1.sqlite").read_bytes() + (
            b"\x00" * 2048
        )
        ti1 = _tf_mod.TarInfo("cbts/.cbtscov.1.sqlite")
        ti1.size = len(leaf_bytes)
        tf_w.addfile(ti1, _io_mod.BytesIO(leaf_bytes))
        ti2 = _tf_mod.TarInfo("cbts/.cbtscov.2.sqlite")
        ti2.size = len(leaf_bytes)
        tf_w.addfile(ti2, _io_mod.BytesIO(leaf_bytes))
    raw_tar_all = raw_buf.getvalue()
    with _tf_mod.open(fileobj=_io_mod.BytesIO(raw_tar_all), mode="r|") as tf_r0:
        _ = next(iter(tf_r0))
        cut_hdr_off = tf_r0.offset
    (cut_src / "results-A100X-PyTorch-1.tar.gz").write_bytes(
        _gz_mod.compress(raw_tar_all[:cut_hdr_off])
    )
    ext_res = extract_coverage_inputs(cut_src, cut_out)
    assert ext_res["sqlite_count"] == 0
    assert "A100X-PyTorch-1" in ext_res["incomplete_attempt_stages"]

    assert _infer_stages_from_junit_path(
        str(j_ws / "junit/DGX_H100-CPP-1.0.results.xml"), {"DGX_H100-PyTorch-1"}
    ) == {"DGX_H100-CPP-1"}

    mn_ws = tmp_path / "mn_nameless_ws"
    (mn_ws / "junit").mkdir(parents=True)
    (mn_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.pid1.sqlite").write_bytes(
        (j_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.pid1.sqlite").read_bytes()
    )
    (mn_ws / "junit/GB200-16_GPUs-4_Nodes-PyTorch-Node4-GPU16-1.0.results.xml").write_text(
        "<testsuite><testcase classname='GB200-16_GPUs-4_Nodes-PyTorch-Node4-GPU16-1.m.TestX'/></testsuite>",
        encoding="utf-8",
    )
    out_mn = tmp_path / "out_mn.sqlite"
    rmn = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(mn_ws / ".cbtscov.*.sqlite"),
            "--expected-junit",
            str(mn_ws / "junit/*.xml"),
            "--out-sqlite",
            str(out_mn),
        ],
    )
    assert rmn.exit_code == 0, rmn.output
    assert out_mn.is_file()

    # 5) Unstamped-wheel stage hits (`missing_wheel_source_commit`) must be ignored by
    #    `tests_touching_func()` so file fallback keeps verified-stage tests even in `--native-mode off`!
    from cbts.coverage.selection.selector import CoverageSelector

    unst_ws = tmp_path / "unst_fb_ws"
    unst_ws.mkdir()
    _write_leaf(
        unst_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.p1.sqlite",
        stage="DGX_H100-PyTorch-1",
        uid="h1/p1",
        touches={"t_ver.py::test_g": {("tensorrt_llm/pkg_u.py", "g"), *_py_filler(35)}},
        outcomes={"t_ver.py::test_g": "passed"},
    )
    with sqlite3.connect(unst_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.p1.sqlite") as con_v:
        con_v.execute("INSERT OR REPLACE INTO meta VALUES ('commit', ?)", (sha_b,))
    write_leaf_database(
        str(unst_ws / ".cbtscov.A100X-PyTorch-1.h2.p2.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="h2/p2",
        touches={"t_unst.py::test_f": {("tensorrt_llm/pkg_u.py", "f"), *_py_filler(35)}},
        outcomes={"t_unst.py::test_f": "passed"},
        taints={(None, "", "incomplete", "missing_wheel_source_commit")},
    )
    out_unst_fb = tmp_path / "out_unst_fb.sqlite"
    ru_fb = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(unst_ws / ".cbtscov.*.sqlite"),
            "--expected-commit",
            sha_b,
            "--out-sqlite",
            str(out_unst_fb),
        ],
    )
    assert ru_fb.exit_code == 0, ru_fb.output
    with TouchDB.open(out_unst_fb) as db_u:
        assert db_u.tests_touching_func("tensorrt_llm/pkg_u.py", "f") == set()
        assert "A100X-PyTorch-1/t_unst.py::test_f" in db_u.incomplete_capture_tests()
        src_post = "def f():\n    return 2\n\ndef g():\n    return 10\n"
        diff_f = "@@ -1,2 +1,2 @@\n def f():\n-    return 1\n+    return 2\n"
        unst_repo = tmp_path / "unst_repo"
        (unst_repo / "tensorrt_llm").mkdir(parents=True)
        (unst_repo / "tensorrt_llm/pkg_u.py").write_text(src_post, encoding="utf-8")
        dec_u = CoverageSelector(
            db_u,
            unst_repo,
            read_source=lambda p: src_post if p == "tensorrt_llm/pkg_u.py" else None,
        ).decide(["tensorrt_llm/pkg_u.py"], {"tensorrt_llm/pkg_u.py": diff_f})
        assert "t_ver.py::test_g" in dec_u.impacted.get("DGX_H100-PyTorch", set())

    env_unst_ws = tmp_path / "env_unst_ws"
    env_unst_ws.mkdir()
    write_leaf_database(
        str(env_unst_ws / ".cbtscov.A100X-PyTorch-1.h2.pe.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="h2/pe",
        touches={"t_unst.py::test_env": {("tensorrt_llm/pkg_u.py", "f"), *_py_filler(35)}},
        outcomes={"t_unst.py::test_env": "passed"},
        taints=set(),
    )
    out_env_unst = tmp_path / "out_env_unst.sqlite"
    re_u = CliRunner(env={"GIT_COMMIT": sha_b}).invoke(
        pystart_report_main,
        ["--glob", str(env_unst_ws / ".cbtscov.*.sqlite"), "--out-sqlite", str(out_env_unst)],
    )
    assert re_u.exit_code == 0, re_u.output
    with TouchDB.open(out_env_unst) as db_eu:
        assert db_eu.tests_touching_func("tensorrt_llm/pkg_u.py", "f") == set()
        assert "A100X-PyTorch-1/t_unst.py::test_env" in db_eu.incomplete_capture_tests()

    # 6) Worker saving stage-wide `native_torch_context_race` and then dying during test B
    #    must keep Python incompleteness scoped to B while marking the family blind for native;
    #    and a truncated 1-line `.cbtsnative.*.spool` alongside a healthy leaf must block certification!
    dead_ws = tmp_path / "dead_nat_ws"
    dead_ws.mkdir()
    dead_gz = tmp_path / "dead_g.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/ka.cu"},
        object_files={"ka.o": {"cpp/ka.cu"}},
        portal_to_objects={"cuda_kernel:k_a": {"ka.o"}},
    ).save_json_gz(dead_gz)
    write_leaf_database(
        str(dead_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.peer.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="DGX_H100-PyTorch-1/peer",
        touches={
            "t_dead.py::test_a": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"),
                ("tensorrt_llm/pkg_u.py", "g"),
                *_py_filler(35),
            }
        },
        outcomes={"t_dead.py::test_a": "passed", "t_dead.py::test_b": "passed"},
        taints=set(),
        diagnostics={
            "DGX_H100-PyTorch-1/peer": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_loaded": "0",
            }
        },
    )
    out_peer_only = tmp_path / "out_peer_only.sqlite"
    rp_only = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(dead_ws / ".cbtscov.*.sqlite"),
            "--native-build-graph",
            str(dead_gz),
            "--out-sqlite",
            str(out_peer_only),
        ],
    )
    assert rp_only.exit_code == 0, rp_only.output
    with TouchDB.open(out_peer_only) as db_po:
        assert db_po.has_native_file_v1()
        assert db_po.native_covered_stage_families() == frozenset({"DGX_H100-PyTorch"})

    (dead_ws / ".cbtsnative.stage.12345.0123456789abcdef.spool").write_text(
        "STAGE\t\n", encoding="utf-8"
    )
    out_trunc_sp = tmp_path / "out_trunc_sp.sqlite"
    rt_sp = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(dead_ws / ".cbtscov.*.sqlite"),
            "--native-build-graph",
            str(dead_gz),
            "--out-sqlite",
            str(out_trunc_sp),
        ],
    )
    assert rt_sp.exit_code == 0, rt_sp.output
    with TouchDB.open(out_trunc_sp) as db_ts:
        assert db_ts.native_covered_stage_families() == frozenset()
    (dead_ws / ".cbtsnative.stage.12345.0123456789abcdef.spool").unlink()

    write_leaf_database(
        str(dead_ws / ".cbtscov.DGX_H100-PyTorch-1.h1.p99.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="DGX_H100-PyTorch-1/sub99",
        touches={
            "t_dead.py::test_a": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"),
                ("tensorrt_llm/pkg_u.py", "g"),
                *_py_filler(35),
            },
            "t_dead.py::test_b": {("tensorrt_llm/pkg_u.py", "f"), *_py_filler(35)},
        },
        outcomes={"t_dead.py::test_a": "passed", "t_dead.py::test_b": "passed"},
        taints={
            (None, "", "incomplete", "native_torch_context_race"),
            (
                "DGX_H100-PyTorch-1/sub99",
                "t_dead.py::test_b",
                "incomplete",
                "subscriber_confirmed_dead",
            ),
        },
        diagnostics={
            "DGX_H100-PyTorch-1/sub99": {
                "cbts_flushed_test": "t_dead.py::test_b",
                "cbts_cuda_probe": "1",
                "cbts_torch_failed": "1",
            }
        },
    )
    (dead_ws / ".cbtsroster.99.pending").write_text(
        json.dumps(
            {
                "stage": "DGX_H100-PyTorch-1",
                "init_test": "t_dead.py::test_a",
                "process_uid": "DGX_H100-PyTorch-1/sub99",
            }
        ),
        encoding="utf-8",
    )
    out_dead_nat = tmp_path / "out_dead_nat.sqlite"
    rd_nat = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(dead_ws / ".cbtscov.*.sqlite"),
            "--native-build-graph",
            str(dead_gz),
            "--out-sqlite",
            str(out_dead_nat),
        ],
    )
    assert rd_nat.exit_code == 0, rd_nat.output
    with TouchDB.open(out_dead_nat) as db_dn:
        assert db_dn.has_native_file_v1()
        inc_dn = db_dn.incomplete_capture_tests()
        assert "DGX_H100-PyTorch-1/t_dead.py::test_b" in inc_dn
        assert "DGX_H100-PyTorch-1/t_dead.py::test_a" not in inc_dn
        assert "DGX_H100-PyTorch" not in db_dn.native_covered_stage_families()
