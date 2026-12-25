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
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

__extra_import_path__ = ["~/jenkins/scripts/cbts"]

import cbts.coverage.collection.compact_db as compact_db_mod
from cbts.blocks import Stage, infer_stage_host_arch, parse_stages_from_groovy
from cbts.command.coverage.collection.pystart_report import flatten_native_portals_into_sqlite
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

pytestmark = pytest.mark.cpu_only

_SHA_A, _SHA_B = "a" * 40, "b" * 40


@pytest.fixture(autouse=True)
def _isolate_ci_commit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CBTS_EXPECTED_COMMIT", raising=False)
    monkeypatch.delenv("CBTS_EXTERNAL_WHEEL", raising=False)
    monkeypatch.delenv("gitlabCommit", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)


def _sqlite_supports_attach_uri_by_default() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "s.sqlite", Path(td) / "d.sqlite"
        cs = sqlite3.connect(src)
        cs.execute("CREATE TABLE t(x INT)")
        cs.commit()
        cs.close()
        cd = sqlite3.connect(dst)
        try:
            cd.execute("ATTACH DATABASE ? AS s", (compact_db_mod.read_only_uri(src),))
            cd.execute("DETACH DATABASE s")
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            cd.close()


_NEEDS_URI_COMPAT = not _sqlite_supports_attach_uri_by_default()


@pytest.fixture(autouse=True)
def _compat_sqlite_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    if _NEEDS_URI_COMPAT:
        real_connect = sqlite3.connect
        monkeypatch.setattr(
            compact_db_mod.sqlite3,
            "connect",
            lambda db, *a, **kw: real_connect(db, *a, **({"uri": True} | kw)),
        )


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
        file_target_cones={
            "cpp/k1.cu": (("tgt_k1",), ("tgt_k1",)),
            "cpp/disjoint.cu": (("tgt_disjoint",), ("tgt_disjoint",)),
        },
    )
    out_db = tmp_path / "touchmap.sqlite"
    _run_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=(g_path,))

    with TouchDB.open(out_db) as db:
        for bad_drift in (
            None,
            "",
            {},
            [None],
            ["scripts/build_wheel.py"],
            ["cpp/tensorrt_llm/flash_mla/CMakeLists.txt"],
            ["cpp/disjoint.cu"],
            ["examples/visual_gen/configs/flux3-fp4-1gpu.yaml"],
        ):
            assert db.has_target_cone_drift_conflict("cpp/k1.cu", bad_drift)  # type: ignore[arg-type]
        assert not db.has_target_cone_drift_conflict("cpp/k1.cu", [])
        assert not db.has_target_cone_drift_conflict("cpp/k1.cu", ["docs/guide.md", "README.md"])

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


def test_overflow_sibling_protection_periodic_readiness_and_aggregate_remerge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify overflow sibling protection, lone periodic snapshot readiness, and aggregate re-merge."""
    cov, periodic_only = tmp_path / "cov", tmp_path / "periodic"
    cov.mkdir()
    periodic_only.mkdir()
    full_diag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
    }

    h100_uid = "DGX_H100-PyTorch-1/host.XAbCdEf12.pid101"
    _write_leaf(
        cov / ".cbtscov.s1.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::case_a": _py_filler(35), "t.py::case_b": _py_filler(35)},
        uid=h100_uid,
        diagnostics={h100_uid: full_diag},
    )
    (cov / ".cbtsnative.s1.100.1111.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tDGX_H100-PyTorch-1/t.py::case_a\n"
        "__CBTS_DLSYM_1__\n__CBTS_OVERFLOW__\ncuda_kernel:k_a\n__CBTS_FINAL__\n",
        encoding="utf-8",
    )
    _write_leaf(
        periodic_only / ".cbtscov.per.sqlite",
        "A100X-PyTorch-1",
        {"t.py::case_p": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
        uid="A100X-PyTorch-1/node1.X12345678.pid999",
        diagnostics={},
    )
    rtx_uid = "RTXPro6000D-PyTorch-1/host.XZyXwVu98.pid102"
    _write_leaf(
        cov / ".cbtscov.s2.sqlite",
        "RTXPro6000D-PyTorch-1",
        {"t.py::case_ok": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
        uid=rtx_uid,
        diagnostics={rtx_uid: full_diag},
    )
    gp = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/ka.cu"},
        {"ka.o": {"cpp/ka.cu"}},
        {"cuda_kernel:k_a": {"ka.o"}},
    )

    out_ov = tmp_path / "ov.sqlite"
    _run_report(cov / ".cbtscov.*.sqlite", out_ov, graphs=(gp,))
    with TouchDB.open(out_ov) as db:
        assert db.tests_touching_file("cpp/ka.cu") == {
            "DGX_H100-PyTorch-1/t.py::case_a",
            "RTXPro6000D-PyTorch-1/t.py::case_ok",
        }
        untrusted = db.untrusted_tests("w.py", (), 30)
        assert {
            "DGX_H100-PyTorch-1/t.py::case_a",
            "DGX_H100-PyTorch-1/t.py::case_b",
        } <= untrusted
        assert "RTXPro6000D-PyTorch-1/t.py::case_ok" not in untrusted
        assert db.native_covered_stages() == frozenset({"RTXPro6000D-PyTorch-1"})
        two_splits = {
            "RTXPro6000D-PyTorch-1": Stage("RTXPro6000D-PyTorch-1", "l0_rtx", "x86", 1, 2),
            "RTXPro6000D-PyTorch-2": Stage("RTXPro6000D-PyTorch-2", "l0_rtx", "x86", 2, 2),
        }
        assert db.native_covered_stage_families(groovy_stages=two_splits) == frozenset()

    out_per_cli = tmp_path / "per_cli.sqlite"
    _run_report(periodic_only / ".cbtscov.*.sqlite", out_per_cli, graphs=(gp,))
    with TouchDB.open(out_per_cli) as db:
        assert db.native_covered_stages() == frozenset()

    out_per_raw = tmp_path / "per_raw.sqlite"
    con_raw = merge_databases([periodic_only / ".cbtscov.per.sqlite"], out_per_raw)
    assert flatten_native_portals_into_sqlite(con_raw, gp) == 1
    con_raw.execute("DELETE FROM meta WHERE key = 'native_verified_stages_json'")
    con_raw.commit()
    con_raw.close()
    with TouchDB.open(out_per_raw) as db:
        assert db.native_covered_stages() == frozenset()

    # Two-host aggregate re-merge (0 or 1 graph re-supplied) + commit mismatch fallback
    x86_dir, arm_dir, both_dir, aggs = (
        tmp_path / "x86_l",
        tmp_path / "arm_l",
        tmp_path / "both_l",
        tmp_path / "aggs",
    )
    for d in (x86_dir, arm_dir, both_dir / "x", both_dir / "a", aggs):
        d.mkdir(parents=True)
    simd_touches = {
        "t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler(35)}
    }
    _write_leaf(x86_dir / ".cbtscov.h100.sqlite", "DGX_H100-PyTorch-1", simd_touches, uid="h100/p1")
    _write_leaf(arm_dir / ".cbtscov.gb10.sqlite", "GB10-PyTorch-1", simd_touches, uid="gb10/p1")
    (both_dir / "x" / ".cbtscov.h100.sqlite").write_bytes(
        (x86_dir / ".cbtscov.h100.sqlite").read_bytes()
    )
    (both_dir / "a" / ".cbtscov.gb10.sqlite").write_bytes(
        (arm_dir / ".cbtscov.gb10.sqlite").read_bytes()
    )

    gx_p = _save_graph(
        tmp_path / "gx.json.gz",
        "x86_64",
        {"cpp/simd.cpp", "cpp/x86.h"},
        {"simd.o": {"cpp/simd.cpp", "cpp/x86.h"}},
        {"op_name:trtllm::simd": {"simd.o"}},
    )
    ga_p = _save_graph(
        tmp_path / "ga.json.gz",
        "aarch64",
        {"cpp/simd.cpp", "cpp/arm.h"},
        {"simd.o": {"cpp/simd.cpp", "cpp/arm.h"}},
        {"op_name:trtllm::simd": {"simd.o"}},
    )

    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    direct_db, agg_x, agg_a = (
        tmp_path / "direct.sqlite",
        aggs / "agg_x86.sqlite",
        aggs / "agg_arm.sqlite",
    )
    _run_report(both_dir / "**" / ".cbtscov.*.sqlite", direct_db, graphs=(gx_p, ga_p))
    _run_report(x86_dir / ".cbtscov.*.sqlite", agg_x, graphs=(gx_p,))
    _run_report(arm_dir / ".cbtscov.*.sqlite", agg_a, graphs=(ga_p,))

    remerged_0, remerged_1 = tmp_path / "remerged_0.sqlite", tmp_path / "remerged_1.sqlite"
    _run_report(aggs / "agg_*.sqlite", remerged_0)
    _run_report(aggs / "agg_*.sqlite", remerged_1, graphs=(gx_p,))
    with TouchDB.open(direct_db) as d_ref:
        for cand in (remerged_0, remerged_1):
            with TouchDB.open(cand) as db:
                assert db.has_native_file_v1() and db.collection_commit() == _SHA_A
                assert db.native_host_archs() == d_ref.native_host_archs()
                assert db.known_native_files() == d_ref.known_native_files()
                assert db.native_covered_stage_families() == d_ref.native_covered_stage_families()
                for fp in ("cpp/simd.cpp", "cpp/x86.h", "cpp/arm.h"):
                    assert db.tests_touching_file(fp) == d_ref.tests_touching_file(fp)
        assert d_ref.has_target_cone_drift_conflict("cpp/k.cpp", ["scripts/build_wheel.py"])
        assert d_ref.has_target_cone_drift_conflict("cpp/k.cpp", ["jenkins/Build.groovy"])
        assert not d_ref.has_target_cone_drift_conflict("cpp/k.cpp", ["docs/README.md"])

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "a.sqlite").write_bytes(agg_x.read_bytes())
    monkeypatch.setenv("GIT_COMMIT", _SHA_B)
    _run_report(arm_dir / ".cbtscov.*.sqlite", mismatch_dir / "b.sqlite", graphs=(ga_p,))
    out_mismatch = tmp_path / "out_mismatch.sqlite"
    _run_report(mismatch_dir / "*.sqlite", out_mismatch, expect_ok=False)
    assert not out_mismatch.exists()

    # Repeated two-host reduction with one graph re-supplied preserves touch rows & unresolved count
    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    remerged_2 = tmp_path / "remerged_2.sqlite"
    _run_report(remerged_1, remerged_2, graphs=(gx_p,))
    with TouchDB.open(remerged_2) as db2, TouchDB.open(direct_db) as d_ref:
        assert db2.has_native_file_v1()
        assert db2.meta("unresolved_portals") == d_ref.meta("unresolved_portals")

    # `cbts_torch_probe == "0"` disqualifies PyTorch stage; pending roster ticket disqualifies stage;
    # legacy `file-v1`/`file-v2` schema rejected; spool-only refuses to overwrite usable selector DB.
    d16 = tmp_path / "d16"
    d16.mkdir()
    puid = "DGX_H100-PyTorch-1.X12345678.pid99"
    write_leaf_database(
        str(d16 / ".cbtscov.DGX_H100-PyTorch-1.x.pid99.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid=puid,
        touches={"t1": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler()}},
        outcomes={"t1": "passed"},
        taints=set(),
        diagnostics={
            puid: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "0",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    out16 = tmp_path / "out16.sqlite"
    _run_report(d16 / "**", out16, graphs=(gx_p,))
    with TouchDB.open(out16) as db16:
        assert db16.native_covered_stages() == frozenset()

    d27 = tmp_path / "d27"
    d27.mkdir()
    write_leaf_database(
        str(d27 / ".cbtscov.DGX_H100-PyTorch-1.x.pid99.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid=puid,
        touches={"t1": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler()}},
        outcomes={"t1": "passed"},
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
    roster_p = d27 / ".cbtsroster.DGX_H100-PyTorch-1.99.abc123.pending"
    roster_p.write_text("DGX_H100-PyTorch-1\n", encoding="utf-8")
    out27 = tmp_path / "out27.sqlite"
    _run_report(d27 / "**", out27, graphs=(gx_p,))
    with TouchDB.open(out27) as db27:
        assert db27.native_covered_stages() == frozenset()
    roster_p.unlink()
    _run_report(d27 / "**", out27, graphs=(gx_p,))
    with TouchDB.open(out27) as db27_ok:
        assert db27_ok.has_native_file_v1()
        assert db27_ok.native_covered_stages() == frozenset({"DGX_H100-PyTorch-1"})

    with sqlite3.connect(out27) as con_old:
        con_old.execute("UPDATE meta SET value='file-v2' WHERE key='native_schema'")
        con_old.commit()
    with TouchDB.open(out27) as db_old:
        assert not db_old.has_native_file_v1()
    with sqlite3.connect(out27) as con_fix:
        con_fix.execute("UPDATE meta SET value='file-v3' WHERE key='native_schema'")
        con_fix.commit()

    dsp = tmp_path / "dsp_only"
    dsp.mkdir()
    (dsp / ".cbtsnative.S.1.0011223344556677.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt1\nsym:simd_op\n", encoding="utf-8"
    )
    r_sp = CliRunner().invoke(
        pystart_report_main, ["--glob", str(dsp / "**"), "--out-sqlite", str(out27)]
    )
    assert r_sp.exit_code != 0 and "Refusing to overwrite selector database" in r_sp.output

    # Test-scoped `subscriber_confirmed_dead` (e.g. `trtllm-serve` SIGKILL on teardown) keeps stage
    # verified while marking only that test incomplete, and `@triton.jit` `.py` kernels are pruned.
    t_repo = tmp_path / "triton_repo"
    (t_repo / "tensorrt_llm").mkdir(parents=True)
    (t_repo / "tensorrt_llm" / "tk.py").write_text(
        "@triton.jit\ndef _my_triton_kern(x):\n    pass\n", encoding="utf-8"
    )
    d_dead = tmp_path / "cov_dead"
    d_dead.mkdir()
    main_uid = "A100X-PyTorch-1.X12345678.pid100"
    srv_uid = "A100X-PyTorch-1.X87654321.pid200"
    write_leaf_database(
        str(d_dead / ".cbtscov.A100X-PyTorch-1.x.pid100.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid=main_uid,
        touches={
            "t.py::test_clean": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler()},
            "t.py::test_srv": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:_my_triton_kern"),
                *_py_filler(),
            },
        },
        outcomes={"t.py::test_clean": "passed", "t.py::test_srv": "passed"},
        taints={(srv_uid, "t.py::test_srv", "incomplete", "subscriber_confirmed_dead")},
        diagnostics={
            main_uid: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            },
            srv_uid: {"cmdline": "trtllm-serve", "cbts_born_test": "t.py::test_srv"},
        },
    )
    out_dead = tmp_path / "out_dead.sqlite"
    _run_report(d_dead / "**", out_dead, graphs=(gx_p,), source_root=t_repo)
    with TouchDB.open(out_dead) as db_dead:
        assert db_dead.native_covered_stages() == frozenset({"A100X-PyTorch-1"})
        assert db_dead.native_unresolved_portal_cases() == (frozenset(), frozenset())
        assert "A100X-PyTorch-1/t.py::test_srv" in db_dead.incomplete_capture_tests()
        assert "A100X-PyTorch-1/t.py::test_clean" not in db_dead.incomplete_capture_tests()

    # Aggregate fusion preserves `.cbtsroster.*.pending` stage exclusions (`fuse_mode=True`)
    d_fuse = tmp_path / "cov_fuse_roster"
    d_fuse.mkdir()
    agg_arm = d_fuse / ".cbtscov.agg_arm.sqlite"
    ga = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/simd.cu"},
        object_files={"s.o": ["cpp/simd.cu"]},
        portal_to_objects={"torch_op:trtllm::simd": ["s.o"]},
    )
    ga_p = tmp_path / "ga.json.gz"
    ga.save_json_gz(ga_p)
    d_arm_in = tmp_path / "cov_arm_in"
    d_arm_in.mkdir()
    write_leaf_database(
        str(d_arm_in / ".cbtscov.GH200-PyTorch-1.a.pid1.sqlite"),
        stage="GH200-PyTorch-1",
        process_uid="GH200-PyTorch-1.A1.pid1",
        touches={
            "t.py::test_arm": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler()}
        },
        outcomes={"t.py::test_arm": "passed"},
        diagnostics={
            "GH200-PyTorch-1.A1.pid1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    assert (
        CliRunner(env={"GIT_COMMIT": "a" * 40})
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(d_arm_in / "**"),
                "--out-sqlite",
                str(agg_arm),
                "--native-build-graph",
                str(ga_p),
            ],
        )
        .exit_code
        == 0
    )
    write_leaf_database(
        str(d_fuse / ".cbtscov.A100X-PyTorch-1.x.pid2.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1.X2.pid2",
        touches={
            "t.py::test_x": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler()}
        },
        outcomes={"t.py::test_x": "passed"},
        diagnostics={
            "A100X-PyTorch-1.X2.pid2": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    (d_fuse / ".cbtsroster.A100X-PyTorch-1.9999.001122334455.pending").write_text(
        "A100X-PyTorch-1\n", encoding="utf-8"
    )
    out_fuse = tmp_path / "out_fuse_roster.sqlite"
    assert (
        CliRunner(env={"GIT_COMMIT": "a" * 40})
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(d_fuse / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_fuse),
                "--native-build-graph",
                str(gx_p),
            ],
        )
        .exit_code
        == 0
    )
    with TouchDB.open(out_fuse) as db_fuse:
        assert db_fuse.native_covered_stages() == frozenset({"GH200-PyTorch-1"})

    # World-writable probe directory is rejected by `_shared_output`
    from cbts.coverage.collection.native_runtime import _shared_output

    bad_pdir = tmp_path / "world_writable_probes"
    bad_pdir.mkdir()
    bad_pdir.chmod(0o777)
    with pytest.raises(PermissionError, match="Untrusted CBTS probe directory"):
        with _shared_output(bad_pdir / "probe.so"):
            pass


def test_stage3_roster_junit_dead_worker_arch_prefix_bytecode_and_slimming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify roster reconciliation, JUnit case checks, dead-worker scoping, arch specs, and bytecode stack."""
    import tarfile

    from cbts.coverage.collection.extract_inputs import extract_coverage_inputs
    from cbts.coverage.collection.native_runtime import _prepare_worker_probes, is_native_cbts_stage

    # Non-canonical wheel stages excluded from native eligibility
    assert is_native_cbts_stage("A100X-PyTorch-1")
    assert not is_native_cbts_stage("DGX_H100-4_GPUs-PyTorch-PackageSanityCheck-1")
    assert not is_native_cbts_stage("DGX_H100-PyTorch-Sanity-Test-1")
    assert not is_native_cbts_stage("A100X-single-device-1")
    assert not is_native_cbts_stage("A100X-llvm-1")

    # `_prepare_worker_probes` prefers `checkout/attribution/cbts_native` over `checkout.parent`
    fake_parent = tmp_path / "parent_ws"
    fake_checkout = fake_parent / "llm"
    (fake_parent / "attribution" / "cbts_native").mkdir(parents=True)
    (fake_checkout / "attribution" / "cbts_native").mkdir(parents=True)
    monkeypatch.delenv("CBTS_PREBUILT_NATIVE_DIR", raising=False)
    monkeypatch.setenv("CBTS_NATIVE_DIR", str(tmp_path / "out_probes"))
    captured_cands: list[Path] = []
    monkeypatch.setattr(
        "cbts.coverage.collection.native_runtime._prepare_probes",
        lambda _r, cands, **_kw: captured_cands.extend(cands) or set(),
    )
    _prepare_worker_probes(str(fake_checkout))
    assert len(captured_cands) >= 2 and captured_cands[:2] == [
        fake_checkout / "attribution" / "cbts_native",
        fake_parent / "attribution" / "cbts_native",
    ]

    # Run `PyStartTracker` & `issue_roster_ticket` lifecycle checks in an isolated child interpreter
    # (`_run_isolated_python`) so Post-Merge `CPU-Generic` stages holding `sys.monitoring` tool 4 or
    # `CBTS_NATIVE_COLLECTION_FLAG=0` in the parent pytest process never clash!
    import importlib.util as _ilu_mod
    import sys as _sys_mod

    _h_spec = _ilu_mod.spec_from_file_location(
        "_cbts_native_helpers_direct", Path(__file__).resolve().with_name("_native_helpers.py")
    )
    assert _h_spec is not None and _h_spec.loader is not None
    _h_mod = _ilu_mod.module_from_spec(_h_spec)
    _h_spec.loader.exec_module(_h_mod)
    _run_isolated_python = _h_mod._run_isolated_python

    held_tool4 = False
    if hasattr(_sys_mod, "monitoring"):
        try:
            _sys_mod.monitoring.use_tool_id(4, "simulated-parent-cbts")
            held_tool4 = True
        except ValueError:
            pass
    monkeypatch.setenv("CBTS_NATIVE_COLLECTION_FLAG", "0")
    try:
        child_res = _run_isolated_python(
            """
            import os, sys, types
            from pathlib import Path
            from cbts.coverage.collection.native_runtime import clear_roster_ticket, issue_roster_ticket
            from cbts.coverage.collection.pystart import PyStartTracker

            sp_def = Path(PAYLOAD["sp_def"])
            os.environ["CBTS_NATIVE_SPOOL_DIR"] = str(sp_def)
            os.environ.pop("CBTS_NATIVE_ROSTER_DIR", None)
            tok = issue_roster_ticket("CPU-Generic-1")
            assert tok and Path(tok).is_file() and Path(tok).parent == sp_def
            clear_roster_ticket(tok)
            os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)

            r_dir = Path(PAYLOAD["r_dir"])
            t_life = PyStartTracker([PAYLOAD["root"]], str(r_dir), stage="A100X-PyTorch-1")
            t_life.switch_test_context("t.py::test_life")
            assert t_life.start()
            pend = list(r_dir.glob(".cbtsroster.*.pending"))
            assert len(pend) == 1 and "INIT_TEST\\tt.py::test_life\\n" in pend[0].read_text()
            t_life.switch_test_context("t.py::test_second")
            assert "INIT_TEST\\t\\n" in pend[0].read_text()
            t_life.stop()
            assert len(list(r_dir.glob(".cbtsroster.*.pending"))) == 1
            t_life.save(final=True)
            assert list(r_dir.glob(".cbtsroster.*.pending")) == []

            # With `CBTS_NATIVE_COLLECTION_FLAG=0`, `sys.monitoring.get_events` is `PY_START` ONLY
            # and `tensorrt_llm.bindings` stays unwrapped across `switch_test_context`!
            fake_pkg = types.ModuleType("tensorrt_llm")
            fake_bind = types.ModuleType("tensorrt_llm.bindings")
            fake_bind.some_fn = len
            sys.modules["tensorrt_llm"] = fake_pkg
            sys.modules["tensorrt_llm.bindings"] = fake_bind
            os.environ["CBTS_NATIVE_COLLECTION_FLAG"] = "0"
            r_off = Path(PAYLOAD["r_off"])
            t_off = PyStartTracker([PAYLOAD["root"]], str(r_off), stage="A100X-PyTorch-1")
            assert t_off.start()
            ev_mask = sys.monitoring.get_events(t_off.tool_id) if hasattr(sys, "monitoring") else 0
            py_start_only = sys.monitoring.events.PY_START if hasattr(sys, "monitoring") else 0
            t_off.switch_test_context("t.py::test_off")
            unwrapped = fake_bind.some_fn is len
            t_off.save(final=True)
            t_off.stop()

            # Mutable global `backend.callback()` inside a simulated third-party `site-packages`
            # helper: called FIRST with a Python fallback and SECOND with a registered C callable
            # in the same test MUST still record the native portal on the second call!
            from cbts.coverage.collection.native_runtime import _register_portal_callable

            sp_pkg = Path(PAYLOAD["root"]) / "site-packages" / "ext_helper_pkg"
            sp_pkg.mkdir(parents=True, exist_ok=True)
            (sp_pkg / "runner.py").write_text(
                "class _Holder:\\n    callback = staticmethod(lambda x: x + 1)\\n"
                "backend = _Holder()\\n"
                "def invoke_backend(x):\\n    return backend.callback(x)\\n",
                encoding="utf-8",
            )
            sys.path.insert(0, str(sp_pkg.parent))
            import ext_helper_pkg.runner as ext_runner

            # Register a non-FunctionType C callable (`abs` builtin) as a simulated nanobind portal
            _register_portal_callable(abs, "portal:libbindings.so:nb_abs_op")
            os.environ["CBTS_NATIVE_COLLECTION_FLAG"] = "1"
            r_mut = Path(PAYLOAD["r_mut"])
            t_mut = PyStartTracker([PAYLOAD["src_only"]], str(r_mut), stage="A100X-PyTorch-1")
            assert t_mut.start()
            t_mut.switch_test_context("t.py::test_mut_attr")
            assert ext_runner.invoke_backend(3) == 4  # 1st call: Python fallback!
            ext_runner.backend.callback = abs         # Swap to registered C/nanobind callable!
            assert ext_runner.invoke_backend(-7) == 7 # 2nd call at SAME bytecode offset!
            t_mut.switch_test_context("")
            got_mut_portals = portals_of(t_mut, "t.py::test_mut_attr")
            t_mut.save(final=True)
            t_mut.stop()
            emit({
                "ok": True,
                "ev_eq_pystart": ev_mask == py_start_only,
                "unwrapped": unwrapped,
                "mut_portals": got_mut_portals,
            })
            """,
            payload={
                "root": str(tmp_path),
                "src_only": str(tmp_path / "repo_src"),
                "sp_def": str(tmp_path / "spool_default_roster"),
                "r_dir": str(tmp_path / "roster_lifecycle"),
                "r_off": str(tmp_path / "roster_off"),
                "r_mut": str(tmp_path / "roster_mut"),
            },
        )
        assert child_res == {
            "ok": True,
            "ev_eq_pystart": True,
            "unwrapped": True,
            "mut_portals": ["portal:libbindings.so:nb_abs_op"],
        }
    finally:
        monkeypatch.delenv("CBTS_NATIVE_COLLECTION_FLAG", raising=False)
        if held_tool4:
            _sys_mod.monitoring.free_tool_id(4)

    # `extract_coverage_inputs` catches an attempt archive with executed JUnit but 0 `.cbtscov`
    arc_dir = tmp_path / "arcs"
    arc_dir.mkdir()
    cov_ok = tmp_path / "cov_ok_tmp"
    cov_ok.mkdir()
    _write_leaf(
        cov_ok / ".cbtscov.s1.sqlite",
        "A100X-PyTorch-1",
        {"pkg/test_m.py::test_a": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
    )
    j_att1 = tmp_path / "results_att1.xml"
    j_att1.write_text(
        '<testsuite><testcase classname="A100X-PyTorch-1.pkg.test_m" name="test_a"/></testsuite>',
        encoding="utf-8",
    )
    j_att2 = tmp_path / "results_att2.xml"
    j_att2.write_text(
        '<testsuite><testcase classname="A100X-PyTorch-1.pkg.test_m" name="test_b"/></testsuite>',
        encoding="utf-8",
    )
    with tarfile.open(arc_dir / "results-A100X-PyTorch-1.tar.gz", "w:gz") as tf1:
        tf1.add(cov_ok / ".cbtscov.s1.sqlite", arcname="cbts/.cbtscov.s1.sqlite")
        tf1.add(j_att1, arcname="results.xml")
    with tarfile.open(arc_dir / "results-A100X-PyTorch-1-post2.tar.gz", "w:gz") as tf2:
        tf2.add(j_att2, arcname="results.xml")  # Missing coverage on attempt 2!
    ext_out = tmp_path / "ext_cov"
    counts = extract_coverage_inputs(arc_dir, ext_out)
    assert counts["sqlite_count"] == 1
    assert counts["incomplete_attempt_stages"] == ["A100X-PyTorch-1"]

    gx = _save_graph(
        tmp_path / "gx_s3.json.gz",
        "x86_64",
        {"cpp/ka.cu"},
        {"ka.o": {"cpp/ka.cu"}},
        {"cuda_kernel:k_a": {"ka.o"}},
    )
    # `aarch64=<x86_graph>` arch mismatch is rejected cleanly while `x86_64=<x86_graph>` succeeds
    bad_arch_db = tmp_path / "bad_arch.sqlite"
    r_arch_mm = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_ok / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(bad_arch_db),
            "--native-build-graph",
            f"aarch64={gx}",
        ],
    )
    assert r_arch_mm.exit_code == 0 and "rejecting native build graph" in r_arch_mm.output
    with TouchDB.open(bad_arch_db) as db_mm:
        assert not db_mm.has_native_file_v1()

    # Stage tainted by attempt_missing_coverage stays unverified EVEN after re-merging with another aggregate!
    agg_bad = tmp_path / "agg_bad.sqlite"
    assert (
        CliRunner(env={"GIT_COMMIT": "b" * 40})
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(ext_out / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(agg_bad),
                "--native-build-graph",
                f"x86_64={gx}",
            ],
        )
        .exit_code
        == 0
    )
    with TouchDB.open(agg_bad) as db_ab:
        assert db_ab.native_covered_stages() == frozenset()

    cov_gh = tmp_path / "cov_gh"
    cov_gh.mkdir()
    _write_leaf(
        cov_gh / ".cbtscov.gh.sqlite",
        "GH200-PyTorch-1",
        {"pkg/test_m.py::test_g": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
    )
    ga = _save_graph(
        tmp_path / "ga_s3.json.gz",
        "aarch64",
        {"cpp/ka.cu"},
        {"ka.o": {"cpp/ka.cu"}},
        {"cuda_kernel:k_a": {"ka.o"}},
    )
    agg_gh = tmp_path / "agg_gh.sqlite"
    assert (
        CliRunner(env={"GIT_COMMIT": "b" * 40})
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(cov_gh / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(agg_gh),
                "--native-build-graph",
                f"aarch64={ga}",
            ],
        )
        .exit_code
        == 0
    )
    re_dir = tmp_path / "remerge_aggs"
    re_dir.mkdir()
    (re_dir / ".cbtscov.1.sqlite").write_bytes(agg_bad.read_bytes())
    (re_dir / ".cbtscov.2.sqlite").write_bytes(agg_gh.read_bytes())
    re_out = tmp_path / "remerged.sqlite"
    assert (
        CliRunner(env={"GIT_COMMIT": "b" * 40})
        .invoke(
            pystart_report_main,
            ["--glob", str(re_dir / ".cbtscov.*.sqlite"), "--out-sqlite", str(re_out)],
        )
        .exit_code
        == 0
    )
    with TouchDB.open(re_out) as db_re:
        assert db_re.native_covered_stages() == frozenset({"GH200-PyTorch-1"})
        assert db_re.native_tests_touching_file("cpp/ka.cu") == {
            "GH200-PyTorch-1/pkg/test_m.py::test_g"
        }

    # `--expected-junit` catches missing passed test case `test_b` in `test_result`
    j_comb = tmp_path / "j_comb.xml"
    j_comb.write_text(
        '<testsuite><testcase classname="A100X-PyTorch-1.pkg.test_m" name="test_a"/>'
        '<testcase classname="A100X-PyTorch-1.pkg.test_m" name="test_b"/></testsuite>',
        encoding="utf-8",
    )
    out_jmiss = tmp_path / "out_jmiss.sqlite"
    assert (
        CliRunner()
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(cov_ok / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_jmiss),
                "--expected-junit",
                str(j_comb),
                "--native-build-graph",
                f"x86_64={gx}",
            ],
        )
        .exit_code
        == 0
    )
    with TouchDB.open(out_jmiss) as db_jm:
        assert db_jm.native_covered_stages() == frozenset()
        assert "A100X-PyTorch-1/pkg/test_m.py::test_b" in db_jm.native_unresolved_portal_cases()[0]

    # Multi-test worker dying on `test_b` WITHOUT `cbts_flushed_test` disqualifies stage;
    # WITH `cbts_flushed_test == "pkg/test_m.py::test_b"` keeps stage verified and taints only `test_b`,
    # EVEN WHEN the dead worker's `.cbtsroster.<stage>.<pid>.<hex>.pending` (with empty `INIT_TEST`) remains on disk!
    for has_flush, exp_cov in ((False, frozenset()), (True, frozenset({"A100X-PyTorch-1"}))):
        d_w = tmp_path / f"dead_w_{int(has_flush)}"
        d_w.mkdir()
        c_uid, w_uid = "A100X-PyTorch-1/coord.pid1", "A100X-PyTorch-1/worker.pid222"
        w_diag = (
            {
                "cmdline": "mpi_worker",
                "cbts_flushed_test": "pkg/test_m.py::test_b",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
            if has_flush
            else {"cmdline": "mpi_worker"}
        )
        write_leaf_database(
            d_w / ".cbtscov.coord.sqlite",
            stage="A100X-PyTorch-1",
            process_uid=c_uid,
            touches={
                "pkg/test_m.py::test_a": {
                    (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"),
                    *_py_filler(35),
                },
                "pkg/test_m.py::test_b": {
                    (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"),
                    *_py_filler(35),
                },
            },
            outcomes={"pkg/test_m.py::test_a": "passed", "pkg/test_m.py::test_b": "passed"},
            taints={(w_uid, "pkg/test_m.py::test_b", "incomplete", "subscriber_confirmed_dead")},
            diagnostics={
                c_uid: {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                },
                w_uid: w_diag,
            },
        )
        (d_w / ".cbtsroster.A100X-PyTorch-1.222.aabbccddeeff.pending").write_text(
            f"STAGE\tA100X-PyTorch-1\nPID\t222\nPROCESS_UID\t{w_uid}\nINIT_TEST\t\n",
            encoding="utf-8",
        )
        # Exercise full `results-*.tar.gz` -> `extract_coverage_inputs` -> `pystart-report` pipeline
        arc_w = tmp_path / f"arc_w_{int(has_flush)}"
        arc_w.mkdir()
        with tarfile.open(arc_w / "results-A100X-PyTorch-1.tar.gz", "w:gz") as tf_w:
            tf_w.add(d_w / ".cbtscov.coord.sqlite", arcname="cbts/.cbtscov.coord.sqlite")
            tf_w.add(
                d_w / ".cbtsroster.A100X-PyTorch-1.222.aabbccddeeff.pending",
                arcname="cbts/.cbtsroster.A100X-PyTorch-1.222.aabbccddeeff.pending",
            )
        ext_w = tmp_path / f"ext_w_{int(has_flush)}"
        extract_coverage_inputs(arc_w, ext_w)
        out_dw = tmp_path / f"out_dw_{int(has_flush)}.sqlite"
        _run_report(ext_w / ".cbtscov.*.sqlite", out_dw, graphs=(gx,))
        with TouchDB.open(out_dw) as db_dw:
            assert db_dw.native_covered_stages() == exp_cov

    # Cross-pod PID-reuse collision: Pod 1's `pid222` is a verified dead subscriber on `test_b`,
    # while Pod 2's `pid222` (same OS PID `222`, different `PROCESS_UID`!) died with missing coverage;
    # exact `PROCESS_UID` matching MUST prevent Pod 1's snapshot from masking Pod 2's missing coverage!
    d_pid_reuse = tmp_path / "pid_reuse_pods"
    d_pid_reuse.mkdir()
    pod1_coord = "A100X-PyTorch-1/pod1.X111111.pid1"
    pod1_work = "A100X-PyTorch-1/pod1.X111111.pid222"
    pod2_work = "A100X-PyTorch-1/pod2.X999999.pid222"
    write_leaf_database(
        d_pid_reuse / ".cbtscov.pod1.sqlite",
        stage="A100X-PyTorch-1",
        process_uid=pod1_coord,
        touches={
            "pkg/test_m.py::test_a": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)},
            "pkg/test_m.py::test_b": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)},
        },
        outcomes={"pkg/test_m.py::test_a": "passed", "pkg/test_m.py::test_b": "passed"},
        taints={(pod1_work, "pkg/test_m.py::test_b", "incomplete", "subscriber_confirmed_dead")},
        diagnostics={
            pod1_coord: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            },
            pod1_work: {
                "cmdline": "mpi_worker",
                "cbts_flushed_test": "pkg/test_m.py::test_b",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            },
        },
    )
    (d_pid_reuse / ".cbtsroster.A100X-PyTorch-1.222.feedface1234.pending").write_text(
        f"STAGE\tA100X-PyTorch-1\nPID\t222\nPROCESS_UID\t{pod2_work}\nINIT_TEST\t\n",
        encoding="utf-8",
    )
    out_reuse = tmp_path / "out_pid_reuse.sqlite"
    _run_report(d_pid_reuse / ".cbtscov.*.sqlite", out_reuse, graphs=(gx,))
    with TouchDB.open(out_reuse) as db_ru:
        assert db_ru.native_covered_stages() == frozenset()

    # Superseded JUnit (`superseded-results.xml`) from a retry-suppressed attempt without coverage
    # is caught by BOTH `extract_coverage_inputs` AND `pystart-report --expected-junit`!
    sup_ws = tmp_path / "sup_ws"
    (sup_ws / "A100X-PyTorch-1").mkdir(parents=True)
    (sup_ws / "A100X-PyTorch-1" / "superseded-results.xml").write_text(
        '<testsuite><testcase classname="A100X-PyTorch-1.pkg.test_m" name="test_from_att1"/></testsuite>',
        encoding="utf-8",
    )
    (sup_ws / "A100X-PyTorch-1" / "results-attempt-2.xml").write_text(
        '<testsuite><testcase classname="A100X-PyTorch-1.pkg.test_m" name="test_a"/></testsuite>',
        encoding="utf-8",
    )
    out_sup_j = tmp_path / "out_sup_junit.sqlite"
    assert (
        CliRunner()
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(cov_ok / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_sup_j),
                "--expected-junit",
                str(sup_ws / "*/results*.xml"),
                "--native-build-graph",
                f"x86_64={gx}",
            ],
        )
        .exit_code
        == 0
    )
    with TouchDB.open(out_sup_j) as db_sj:
        assert db_sj.native_covered_stages() == frozenset()
        assert (
            "A100X-PyTorch-1/pkg/test_m.py::test_from_att1"
            in db_sj.native_unresolved_portal_cases()[0]
        )

    # Single-test child `.cbtsroster` (`INIT_TEST` non-empty) taints ONLY that test while keeping stage verified;
    # truncated `.spool` missing `__CBTS_FINAL__` disqualifies the stage!
    d_single_r = tmp_path / "single_r"
    d_single_r.mkdir()
    _write_leaf(
        d_single_r / ".cbtscov.s1.sqlite",
        "A100X-PyTorch-1",
        {
            "pkg/test_m.py::test_a": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)},
            "pkg/test_m.py::test_b": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)},
        },
    )
    (d_single_r / ".cbtsroster.A100X-PyTorch-1.9876.112233445566.pending").write_text(
        "STAGE\tA100X-PyTorch-1\nINIT_TEST\tA100X-PyTorch-1/pkg/test_m.py::test_b\n",
        encoding="utf-8",
    )
    out_sr = tmp_path / "out_sr.sqlite"
    _run_report(d_single_r / ".cbtscov.*.sqlite", out_sr, graphs=(gx,))
    with TouchDB.open(out_sr) as db_sr:
        assert db_sr.native_covered_stages() == frozenset({"A100X-PyTorch-1"})
        assert "A100X-PyTorch-1/pkg/test_m.py::test_b" in db_sr.native_unresolved_portal_cases()[0]
        assert (
            "A100X-PyTorch-1/pkg/test_m.py::test_a" not in db_sr.native_unresolved_portal_cases()[0]
        )

    d_trunc = tmp_path / "trunc_sp"
    d_trunc.mkdir()
    _write_leaf(
        d_trunc / ".cbtscov.s1.sqlite",
        "A100X-PyTorch-1",
        {"pkg/test_m.py::test_a": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
    )
    (d_trunc / ".cbtsnative.A100X-PyTorch-1.55.abcd1234abcd1234.spool").write_text(
        "STAGE\tA100X-PyTorch-1\nTEST\tpkg/test_m.py::test_a\ncuda_kernel:k_a\n",
        encoding="utf-8",
    )
    out_tr = tmp_path / "out_tr.sqlite"
    _run_report(d_trunc / ".cbtscov.*.sqlite", out_tr, graphs=(gx,))
    with TouchDB.open(out_tr) as db_tr:
        assert db_tr.native_covered_stages() == frozenset()

    # Dedicated `native_touch` table isolation (`touch` stays 100% pure Python so 1 Py + 35 native
    # still has `SELECT COUNT(*) FROM touch == 1 < 30`!), Meta-only retention without peer skip,
    # preserved `custom_op(...)` unresolved guard, pessimistic diagnostic merge, and `--expected-commit`!
    repo_m = tmp_path / "repo_meta"
    (repo_m / "tensorrt_llm").mkdir(parents=True)
    (repo_m / "tensorrt_llm" / "ops.py").write_text(
        'import torch\n@torch.library.custom_op("trtllm::group_rms_norm_base", mutates_args=())\n'
        "def group_rms_norm_base(x):\n    return x\n",
        encoding="utf-8",
    )
    cov_m = tmp_path / "cov_meta"
    (cov_m / "stale_child").mkdir(parents=True)
    # Stale descendant `.cbtsroster` in child subdir MUST be ignored by non-`**` glob!
    (cov_m / "stale_child" / ".cbtsroster.A100X-PyTorch-1.99.deadbeef0000.pending").write_text(
        "STAGE\tA100X-PyTorch-1\n", encoding="utf-8"
    )
    full_d = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
    }
    sha_ok = "a" * 40
    monkeypatch.setenv("CBTS_EXPECTED_COMMIT", sha_ok)
    nat_35 = {(NATIVE_PORTAL_SENTINEL, f"cuda_kernel:k_{i}") for i in range(35)}
    _write_leaf(
        cov_m / ".cbtscov.tiny.sqlite",
        "A100X-PyTorch-1",
        {
            "t.py::test_1py_35nat": {("tensorrt_llm/ops.py", "group_rms_norm_base"), *nat_35},
            "t.py::test_meta_only": {
                (NATIVE_PORTAL_SENTINEL, "torch_op_meta:trtllm::helix_op"),
                *_py_filler(35),
            },
            "t.py::test_peer_gpu": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_0"), *_py_filler(35)},
            "t.py::test_custom_unres": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::group_rms_norm_base"),
                *_py_filler(35),
            },
        },
        uid="A100X-PyTorch-1/w.X11223344.pid1",
        diagnostics={"A100X-PyTorch-1/w.X11223344.pid1": full_d},
    )
    g_m = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/k0.cu", "cpp/helix_meta_only.cu"},
        object_files={f"k{i}.o": {"cpp/k0.cu"} for i in range(35)}
        | {"hx.o": {"cpp/helix_meta_only.cu"}},
        portal_to_objects={f"cuda_kernel:k_{i}": {f"k{i}.o"} for i in range(35)}
        | {"torch_op:trtllm::helix_op": {"hx.o"}},
        build_commit=sha_ok,
    )
    gm_path = tmp_path / "gm.json.gz"
    g_m.save_json_gz(gm_path)
    out_m = tmp_path / "out_m.sqlite"
    assert (
        CliRunner()
        .invoke(
            pystart_report_main,
            [
                "--glob",
                str(cov_m / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_m),
                "--native-build-graph",
                str(gm_path),
                "--source-root",
                str(repo_m),
                "--expected-commit",
                sha_ok,
            ],
        )
        .exit_code
        == 0
    )
    # Wrong `--expected-commit` must fail and refuse to overwrite `out_m`!
    bad_c = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_m / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_m),
            "--native-build-graph",
            str(gm_path),
            "--expected-commit",
            "b" * 40,
        ],
    )
    assert bad_c.exit_code != 0
    # Leaf stamped `sha_ok` must also fail under `--expected-commit` `b * 40` without a graph.
    bad_leaf_pin = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_m / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_m),
            "--expected-commit",
            "b" * 40,
        ],
    )
    assert bad_leaf_pin.exit_code != 0
    with sqlite3.connect(out_m) as raw_c:
        # Old `main` readers see ONLY 1 Python touch row on `test_1py_35nat` (never 36 >= 30)!
        cs_tiny = raw_c.execute(
            "SELECT id FROM case_stage WHERE test = 't.py::test_1py_35nat'"
        ).fetchone()[0]
        assert (
            raw_c.execute(
                "SELECT COUNT(*) FROM touch WHERE case_stage_id = ?", (cs_tiny,)
            ).fetchone()[0]
            == 1
        )
    with TouchDB.open(out_m) as db_m:
        assert db_m.native_covered_stages() == frozenset({"A100X-PyTorch-1"})
        # Meta-only file returns `set()` for `native_tests_touching_file` (forcing safe baseline fallback!)
        assert db_m.native_tests_touching_file("cpp/helix_meta_only.cu") == set()
        assert db_m.native_tests_touching_file("cpp/k0.cu") >= {
            "A100X-PyTorch-1/t.py::test_peer_gpu"
        }
        # `torch_op:trtllm::group_rms_norm_base` stays as unresolved native guard despite `.py` `custom_op`!
        assert "A100X-PyTorch-1/t.py::test_custom_unres" in db_m.native_unresolved_portal_cases()[0]

    # Single loose raw leaf input (no directory glob) must NOT certify `native_verified_stages`
    # AND must refuse overwriting an existing usable selector database.
    out_loose = tmp_path / "out_loose.sqlite"
    _run_report(cov_m / ".cbtscov.tiny.sqlite", out_loose, graphs=(gm_path,))
    with TouchDB.open(out_loose) as db_l:
        assert db_l.native_covered_stages() == frozenset()
    refuse_ow = CliRunner().invoke(
        pystart_report_main,
        ["--glob", str(cov_m / ".cbtscov.tiny.sqlite"), "--out-sqlite", str(out_m)],
    )
    assert refuse_ow.exit_code != 0

    # Graphless merge STILL isolates `<native_portal>` out of `touch`, exports `<native_portal>::`
    # in `--out-json`, and counts disjoint Python + native tests accurately.
    disj_dir = tmp_path / "disj_cov"
    disj_dir.mkdir()
    _write_leaf(
        disj_dir / ".cbtscov.d1.sqlite",
        "A100X-PyTorch-1",
        {
            "t.py::py_only": {("tensorrt_llm/ops.py", "py_fn")},
            "t.py::nat_only": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_0")},
        },
        uid="A100X-PyTorch-1/w.X87654321.pid2",
        diagnostics={"A100X-PyTorch-1/w.X87654321.pid2": full_d},
    )
    out_disj = tmp_path / "out_disj.sqlite"
    out_disj_json = tmp_path / "out_disj.json"
    _run_report(disj_dir / ".cbtscov.*.sqlite", out_disj, out_json=out_disj_json)
    with sqlite3.connect(out_disj) as raw_dj:
        assert (
            raw_dj.execute(
                "SELECT COUNT(*) FROM file WHERE path IN ('<native_portal>', '<native>')"
            ).fetchone()[0]
            == 0
        )
        assert raw_dj.execute("SELECT value FROM meta WHERE key='tests'").fetchone()[0] == "2"
    dj_map = json.loads(out_disj_json.read_text(encoding="utf-8"))
    assert dj_map["A100X-PyTorch-1/t.py::nat_only"] == ["<native_portal>::cuda_kernel:k_0"]

    # Stale optional `aarch64=path` sidecar under `--expected-commit` is skipped with a warning
    # while preserving healthy `x86_64=path` native certification.
    g_stale_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/arm.cu"},
        object_files={"a.o": {"cpp/arm.cu"}},
        portal_to_objects={"cuda_kernel:k_arm": {"a.o"}},
        build_commit="c" * 40,
    )
    ga_stale_p = tmp_path / "ga_stale.json.gz"
    g_stale_arm.save_json_gz(ga_stale_p)
    out_sidecar = tmp_path / "out_sidecar.sqlite"
    rc_side = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_m / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_sidecar),
            "--native-build-graph",
            f"x86_64={gm_path}",
            "--native-build-graph",
            f"aarch64={ga_stale_p}",
            "--expected-commit",
            sha_ok,
        ],
    )
    assert rc_side.exit_code == 0, rc_side.output
    with TouchDB.open(out_sidecar) as db_sc:
        assert db_sc.native_covered_stages() == frozenset({"A100X-PyTorch-1"})
        assert db_sc.native_host_archs() == frozenset({"x86_64"})

    # Real `--exec-timeout` SIGTERM forwarding to child process group, plus `_classify_tensor_tree`
    # inspecting dict keys with a real `torch.Tensor` class without reading `.is_meta` on `int` subclasses.
    import os as _os_mod
    import signal as _sig_mod
    import subprocess as _sp_mod
    import sys as _sys_mod
    import time as _time_mod
    import types as _types_mod

    from cbts.coverage.collection.native_runtime import _classify_tensor_tree

    pid_marker = tmp_path / "child_pg.pid"
    trap_done = tmp_path / "trap_done.flag"
    wrapper_proc = _sp_mod.Popen(
        [
            _sys_mod.executable,
            "-m",
            "cbts.coverage.collection.extract_inputs",
            "--exec-timeout",
            "30",
            "--",
            "bash",
            "-c",
            f'echo $$ > "{pid_marker}"; trap \'touch "{trap_done}"; exit 0\' TERM; sleep 30 & wait',
        ],
        env={
            **_os_mod.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[4] / "jenkins/scripts/cbts"),
        },
    )
    t_wait = _time_mod.monotonic() + 5.0
    while not pid_marker.is_file() and _time_mod.monotonic() < t_wait:
        _time_mod.sleep(0.02)
    assert pid_marker.is_file()
    wrapper_proc.send_signal(_sig_mod.SIGTERM)
    rc_wrap = wrapper_proc.wait(timeout=5.0)
    assert rc_wrap == 128 + _sig_mod.SIGTERM
    assert trap_done.is_file()

    class _ExplodingInt(int):
        @property
        def is_meta(self) -> bool:
            raise AssertionError("must not read is_meta on int subclass")

        @property
        def device(self) -> str:
            raise AssertionError("must not read device on int subclass")

    assert _classify_tensor_tree(_ExplodingInt(7)) == (False, False, False)
    if (real_torch := _sys_mod.modules.get("torch")) is not None and hasattr(real_torch, "empty"):
        mt = real_torch.empty((1,), device="meta")
        assert _classify_tensor_tree({mt: 1}) == (False, True, False)
    else:
        fake_torch = _types_mod.ModuleType("torch")

        class _FakeTorchTensor:
            def __init__(self, meta: bool) -> None:
                self._m = meta

            @property
            def is_meta(self) -> bool:
                return self._m

        fake_torch.Tensor = _FakeTorchTensor  # type: ignore[attr-defined]
        with pytest.MonkeyPatch.context() as mp_t:
            mp_t.setitem(_sys_mod.modules, "torch", fake_torch)
            assert _classify_tensor_tree({_FakeTorchTensor(True): 1}) == (False, True, False)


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
    ) -> dict[str, str]:
        leaf_path.parent.mkdir(parents=True, exist_ok=True)
        code = (
            ("import tensorrt_llm\n" if import_tllm else "")
            + "from cbts.coverage.collection.compact_db import write_leaf_database\n"
            + "from cbts.coverage.collection.native_runtime import _wheel_matches\n"
            + f"wm = _wheel_matches({expected_commit!r})\n"
            + f"assert wm is {expected_match!r}, wm\n"
            + f"write_leaf_database({str(leaf_path)!r}, process_uid='A100X-PyTorch-1.X11223344.pid7', "
            + "stage='A100X-PyTorch-1', touches={'t.py::test_x': {('tensorrt_llm/__init__.py', 'f')}}, "
            + f"outcomes={{'t.py::test_x': 'passed'}}, taints=set(), repository_root={str(repo_checkout)!r})\n"
        )
        env = {
            **os.environ,
            "PYTHONPATH": f"{sp}:{cbts_root}",
            "CBTS_EXPECTED_COMMIT": expected_commit,
            "CBTS_EXTERNAL_WHEEL": external_wheel,
        }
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

    # 3. Missing, duplicate, non-official-host `Source Commit`, or stripped `.dist-info` fail closed.
    sp_no_dist = tmp_path / "wheel_stripped" / "lib" / "python3.12" / "site-packages"
    (sp_no_dist / "tensorrt_llm").mkdir(parents=True)
    (sp_no_dist / "tensorrt_llm" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    meta_strip = _emit_leaf_in_subproc(
        sp_no_dist,
        tmp_path / "cov_strip" / ".cbtscov.w1.sqlite",
        expected_commit=sha_a,
        external_wheel="false",
        expected_match=False,
    )
    assert meta_strip.get("commit_conflict") == "1"

    # 3. Missing, duplicate, or non-official-host `Source Commit` entries fail closed
    # (including when `env_commit` is empty on conflicting/malformed entries).
    for idx_u, (urls_u, exp_c_u) in enumerate(
        (
            (["Homepage, https://example.com"], sha_a),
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
