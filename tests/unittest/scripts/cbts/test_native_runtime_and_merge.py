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
"""End-to-end tests for 4-way runtime probes, CUDA Graph replay, and TouchDB file-v3 merge."""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
import importlib.util as _importlib_util

import cbts.coverage.collection.compact_db as compact_db_mod
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.channel import ChannelError, ContextServer, ContextSubscriber
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, build_cuda_preload_hook
from cbts.coverage.collection.pystart import PyStartTracker
from cbts.coverage.selection.touch_db import TouchDB

_HELPERS_SPEC = _importlib_util.spec_from_file_location(
    "_cbts_native_helpers_direct", Path(__file__).resolve().with_name("_native_helpers.py")
)
assert _HELPERS_SPEC is not None and _HELPERS_SPEC.loader is not None
_HELPERS_MOD = _importlib_util.module_from_spec(_HELPERS_SPEC)
_HELPERS_SPEC.loader.exec_module(_HELPERS_MOD)
_CBTS_OUTER_DIR = _HELPERS_MOD._CBTS_OUTER_DIR
_JSON_MARKER = _HELPERS_MOD._JSON_MARKER
_run_isolated_python = _HELPERS_MOD._run_isolated_python
_sanitized_child_env = _HELPERS_MOD._sanitized_child_env

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _isolate_ci_commit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CBTS_EXPECTED_COMMIT", raising=False)
    monkeypatch.delenv("gitlabCommit", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)


_REPO_ROOT = Path(__file__).resolve().parents[4]
_SOCK_SEQ = itertools.count()


def _is_ci_strict_probes() -> bool:
    return bool(
        os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1"
        or os.environ.get("JENKINS_URL")
        or os.environ.get("CI")
    )


def _find_c_compiler() -> str:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        if _is_ci_strict_probes():
            pytest.fail("C compiler required in CI / CBTS_REQUIRE_NATIVE_PROBES=1")
        pytest.skip("C compiler required")
    return cc


def _require_python_headers() -> tuple[str, str]:
    cc = _find_c_compiler()
    py_inc = sysconfig.get_paths().get("include", "")
    if not py_inc or not (Path(py_inc) / "Python.h").is_file():
        if _is_ci_strict_probes():
            pytest.fail("Python.h required in CI / CBTS_REQUIRE_NATIVE_PROBES=1")
        pytest.skip("C compiler and Python.h required")
    return cc, py_inc


def _sqlite_default_connect_supports_attach_uri() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "src.sqlite", Path(td) / "dst.sqlite"
        with sqlite3.connect(src) as cs:
            cs.execute("CREATE TABLE t(x INT)")
        with sqlite3.connect(dst) as cd:
            try:
                cd.execute("ATTACH DATABASE ? AS s", (compact_db_mod.read_only_uri(src),))
                cd.execute("DETACH DATABASE s")
                return True
            except sqlite3.OperationalError:
                return False


_HOST_SQLITE_NEEDS_URI_FLAG = not _sqlite_default_connect_supports_attach_uri()


@pytest.fixture(autouse=True)
def _compat_sqlite_attach_uri_on_non_uri_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow `merge_databases` tests to run on Python builds compiled with `SQLITE_USE_URI=0`."""
    if not _HOST_SQLITE_NEEDS_URI_FLAG:
        return
    real_connect = sqlite3.connect

    def _connect_with_uri(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("uri", True)
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(compact_db_mod.sqlite3, "connect", _connect_with_uri)


def _compile_c(
    out_path: Path,
    c_code: str,
    *,
    shared: bool = True,
    py_ext: bool = False,
    std_c11: bool = False,
    extra: Sequence[str | Path] = (),
) -> Path:
    cc, py_inc = _require_python_headers() if py_ext else (_find_c_compiler(), "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        c_src = Path(td) / "unit.c"
        c_src.write_text(textwrap.dedent(c_code), encoding="utf-8")
        cmd = [cc, *(["-std=c11"] if std_c11 else []), "-O2"]
        if shared:
            cmd.extend(["-shared", "-fPIC", f"-Wl,-soname,{out_path.name}"])
        if py_inc:
            cmd.append(f"-I{py_inc}")
        cmd.extend([str(c_src), *(str(x) for x in extra), "-o", str(out_path)])
        subprocess.run(cmd, check=True, timeout=60)
    return out_path


def _compile_py_ext(ext_dir: Path, mod_name: str, c_code: str) -> Path:
    ext_dir.mkdir(parents=True, exist_ok=True)
    so_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return _compile_c(ext_dir / f"{mod_name}{so_suffix}", c_code, py_ext=True)


def _invoke_report(
    glob_pat: str | Path,
    out_sqlite: Path,
    *,
    graphs: Sequence[NativeBuildGraph | Path] = (),
    source_root: Path | None = None,
):
    args = ["--glob", str(glob_pat), "--out-sqlite", str(out_sqlite)]
    for idx, g in enumerate(graphs):
        if isinstance(g, NativeBuildGraph):
            gp = out_sqlite.with_name(f".{out_sqlite.stem}_g{idx}.json.gz")
            g.save_json_gz(gp)
        else:
            gp = g
        args.extend(["--native-build-graph", str(gp)])
    if source_root is not None:
        args.extend(["--source-root", str(source_root)])
    return CliRunner().invoke(pystart_report_main, args)


@contextlib.contextmanager
def _mock_channel_listener(
    tag: str, on_accept: Callable[[socket.socket], None], backlog: int = 2
) -> Iterator[str]:
    addr = _short_sock_addr(tag)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(addr)
    listener.listen(backlog)

    def _serve() -> None:
        conn, _ = listener.accept()
        try:
            on_accept(conn)
        finally:
            conn.close()

    thr = threading.Thread(target=_serve, daemon=True)
    thr.start()
    try:
        yield addr
    finally:
        listener.close()
        thr.join(timeout=3.0)


def _short_sock_addr(tag: str = "rt") -> str:
    base = Path(tempfile.gettempdir()) / f"cbts-{os.getuid()}"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(base / f"{tag}-{os.getpid()}-{next(_SOCK_SEQ)}.sock")


def test_four_way_runtime_probes_cuda_graph_replay_and_file_v1_merge(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "py_mod.py").write_text("def host_entry():\n    return 1\n", "utf-8")
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    repo_so = _compile_c(
        repo / "tensorrt_llm" / "libcustom_c.so", "int c_api_compute(int x) { return x + 9; }\n"
    )
    data_dir = tmp_path / "cov_data"
    child_res = _run_isolated_python(
        """
        import ctypes, operator, sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes, instrument_binding_module,
            patch_torch_classes_module, patch_torch_ops_module, portal_tracker,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        repo = Path(PAYLOAD["repo"])
        hook_lib = ctypes.CDLL(PAYLOAD["hook_so"])
        portal_tracker.bind_cuda_hook_lib(hook_lib)
        portal_tracker.drain()
        install_native_runtime_probes([str(repo)])

        fake_torch_ops = ModuleType("torch._ops")
        class OpOverload:
            def __init__(self, qname: str) -> None: self._qualified_op_name = qname
            def __call__(self, x: int) -> int: return x + 1
        class OpOverloadPacket(OpOverload): pass
        fake_torch_ops.OpOverload, fake_torch_ops.OpOverloadPacket = OpOverload, OpOverloadPacket
        patch_torch_ops_module(fake_torch_ops)
        op_a, op_b = OpOverloadPacket("trtllm::op_a"), OpOverload("trtllm::op_b")
        aten_add = OpOverload("aten::add")

        fake_torch_classes = ModuleType("torch._classes")
        class EngineBind:
            def step(self) -> int: return 5
        class _Classes:
            name = "trtllm"
            def __getattr__(self, attr: str):
                if attr == "EngineBind": return EngineBind
                raise AttributeError(attr)
        fake_torch_classes._Classes = _Classes
        patch_torch_classes_module(fake_torch_classes)
        classes_ns = _Classes()

        nb_mod = ModuleType("tensorrt_llm.bindings.executor")
        nb_mod.__file__ = str(repo / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so")
        class ExecutorConfig:
            def __init__(self, max_bs: int) -> None: self._max_bs = max_bs
            @property
            def max_batch_size(self) -> int: return self._max_bs
        nb_mod.ExecutorConfig = ExecutorConfig
        instrument_binding_module(nb_mod)

        tracker = PyStartTracker(
            [str(repo)], PAYLOAD["data_dir"], stage="L0_GPU", repository_root=str(repo)
        )
        assert tracker.start()
        try:
            tracker.switch_test_context("unittest/test_ops.py::test_capture_and_op_a")
            _unused_registry = {op_b: True}
            assert _unused_registry[op_b] is True
            aten_add(1)
            op_a(10)
            stream_ptr = ctypes.c_void_p(0x1001)
            graph_ptr, graph_exec_ptr = ctypes.c_void_p(0x2002), ctypes.c_void_p(0x3003)
            hook_lib.cbts_cuda_simulate_stream_begin_capture(stream_ptr)
            hook_lib.cbts_cuda_simulate_launch(b"moe_gemm_kernel", stream_ptr)
            hook_lib.cbts_cuda_simulate_stream_end_capture(stream_ptr, graph_ptr)
            hook_lib.cbts_cuda_simulate_graph_instantiate(graph_exec_ptr, graph_ptr)
            tracker.record_outcome("unittest/test_ops.py::test_capture_and_op_a", "passed")

            tracker.switch_test_context("unittest/test_ops.py::test_replay_and_portals")
            operator.attrgetter("fn")(type("Holder", (), {"fn": op_b})())(20)
            assert classes_ns.EngineBind().step() == 5
            assert nb_mod.ExecutorConfig(8).max_batch_size == 8
            assert getattr(ctypes.CDLL(PAYLOAD["repo_so"]), "c_" + "api_compute")(3) == 12
            hook_lib.cbts_cuda_simulate_graph_launch(graph_exec_ptr)
            tracker.record_outcome("unittest/test_ops.py::test_replay_and_portals", "passed")

            py_mod = repo / "tensorrt_llm" / "sparse29.py"
            py_mod.write_text(
                "\\n".join(f"def fn_{i}():\\n    return {i}\\n" for i in range(29)), "utf-8"
            )
            ns29 = {"__file__": str(py_mod)}
            exec(compile(py_mod.read_text(encoding="utf-8"), str(py_mod), "exec"), ns29)
            tracker.switch_test_context("unittest/test_ops.py::test_sparse_29_plus_native")
            for i in range(29): ns29[f"fn_{i}"]()
            op_a(1)
            tracker.record_outcome("unittest/test_ops.py::test_sparse_29_plus_native", "passed")

            tracker.switch_test_context("")
            periodic_path = tracker.save(final=False)
            assert periodic_path is not None
            with sqlite3.connect(periodic_path) as pcon:
                p_diag = dict(pcon.execute("SELECT key, value FROM process_diagnostic_rows"))
            assert "cbts_native_final" not in p_diag
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        with sqlite3.connect(leaf_path) as fcon:
            f_diag = dict(fcon.execute("SELECT key, value FROM process_diagnostic_rows"))
        emit({"leaf_path": leaf_path, "diag": f_diag})
        """,
        payload={
            "repo": str(repo),
            "hook_so": str(hook_so),
            "repo_so": str(repo_so),
            "data_dir": str(data_dir),
        },
    )

    assert Path(child_res["leaf_path"]).is_file()
    assert child_res["diag"]["cbts_native_final"] == "1"
    assert child_res["diag"]["cbts_cuda_probe"] == "1"
    assert child_res["diag"]["cbts_torch_probe"] == "0"

    obj_files = {
        "op_a.o": {"cpp/tensorrt_llm/thop/op_a.cpp"},
        "op_b.o": {"cpp/tensorrt_llm/thop/op_b.cpp"},
        "moe.o": {"cpp/tensorrt_llm/kernels/moe_gemm.cu"},
        "eng.o": {"cpp/tensorrt_llm/runtime/engine_bind.cpp"},
        "nb_exec.o": {"cpp/tensorrt_llm/nanobind/executor_bindings.cpp"},
        "custom_c.o": {"cpp/tensorrt_llm/common/custom_c.c"},
    }
    graph = NativeBuildGraph(
        known_files={f for fs in obj_files.values() for f in fs},
        object_files=obj_files,
        portal_to_objects={
            "op_name:trtllm::op_a": {"op_a.o"},
            "op_name:trtllm::op_b": {"op_b.o"},
            "cuda_kernel:moe_gemm_kernel": {"moe.o"},
            "op_name:EngineBind.step": {"eng.o"},
            "so_sym:bindings.cpython-312-x86_64-linux-gnu.so:ExecutorConfig.max_batch_size": {
                "nb_exec.o"
            },
            "so_sym:libcustom_c.so:c_api_compute": {"custom_c.o"},
        },
        file_target_cones={
            "cpp/tensorrt_llm/thop/op_b.cpp": (("th_op_b",), ("th_op_b", "th_common")),
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": (("moe_k",), ("moe_k", "th_common")),
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/common/custom_c.c"},
    )
    out_sqlite = tmp_path / "cbts_touchmap.sqlite"
    res = _invoke_report(data_dir / ".cbtscov.*.sqlite", out_sqlite, graphs=[graph])
    assert res.exit_code == 0, res.output

    t1 = "L0_GPU/unittest/test_ops.py::test_capture_and_op_a"
    t2 = "L0_GPU/unittest/test_ops.py::test_replay_and_portals"
    t_sparse = "L0_GPU/unittest/test_ops.py::test_sparse_29_plus_native"
    with TouchDB.open(out_sqlite) as db:
        assert db.has_native_file_v1()
        assert db.known_native_files() == frozenset(graph.known_files)
        assert db.native_dlopen_initializer_files() == frozenset(
            {"cpp/tensorrt_llm/common/custom_c.c"}
        )
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_a.cpp") == {t1, t_sparse}
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_b.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/moe_gemm.cu") == {t1, t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/runtime/engine_bind.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/nanobind/executor_bindings.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/common/custom_c.c") == {t2}
        assert db.native_covered_stage_families() == frozenset({"L0_GPU"})
        assert {t1, t2, t_sparse} <= db.untrusted_tests(
            "tensorrt_llm/nonexistent_worker.py", (), min_funcs=30
        )


def test_instrumented_host_pytest_isolation_preserves_parent_and_unrelated_preload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running under an instrumented parent interpreter (ID 4 taken) succeeds cleanly."""
    unrelated_so = _compile_c(
        tmp_path / "libunrelated_keep.so", "int unrelated_probe_marker(void) { return 77; }\n"
    )
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    parent_src, parent_cov = tmp_path / "parent_src", tmp_path / "parent_cov"
    parent_src.mkdir()
    parent_cov.mkdir()
    (parent_src / "host_mod.py").write_text("def parent_fn():\n    return 42\n", encoding="utf-8")

    outer = _run_isolated_python(
        """
        import os, sys
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        parent_src = Path(PAYLOAD["parent_src"])
        sys.path.insert(0, str(parent_src))
        import host_mod

        os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
        outer_tracker = PyStartTracker(
            [str(parent_src)], PAYLOAD["parent_cov"], stage="OUTER", tool_id=4
        )
        assert outer_tracker.start()
        try:
            outer_tracker.switch_test_context("outer::test_host")
            portal_tracker.record("portal:outer_only.so:keep_me")
            assert host_mod.parent_fn() == 42
            os.environ["CBTS_COVERAGE_CONFIG"] = "/nonexistent/.coveragerc"
            os.environ["CBTS_TEST_ID"] = "outer::test_host"
            os.environ["LD_PRELOAD"] = f"{PAYLOAD['hook_so']}:{PAYLOAD['unrelated_so']}"

            from tests.unittest.scripts.cbts import test_native_runtime_and_merge as tmod
            inner_res = tmod._run_isolated_python(
                '''
                import ctypes, os
                from cbts.coverage.collection.pystart import PyStartTracker
                src = PAYLOAD["inner_src"]
                os.makedirs(src, exist_ok=True)
                tr = PyStartTracker([src], PAYLOAD["inner_cov"], stage="INNER", tool_id=4)
                started, spool_while_active = tr.start(), os.environ.get("CBTS_NATIVE_SPOOL_DIR")
                tr.stop()
                emit({
                    "started_id4": started,
                    "spool_while_active": spool_while_active,
                    "ld_preload": os.environ.get("LD_PRELOAD", ""),
                    "cbts_keys": [k for k in os.environ if k.startswith("CBTS_")],
                    "unrel_sym": ctypes.CDLL(None).unrelated_probe_marker(),
                })
                ''',
                payload={
                    "inner_src": str(Path(PAYLOAD["parent_cov"]) / "inner_s"),
                    "inner_cov": str(Path(PAYLOAD["parent_cov"]) / "inner_c"),
                },
            )
            outer_tracker.switch_test_context("")
        finally:
            outer_tracker.stop()

        outer_hits = sorted(outer_tracker._data.get("outer::test_host", set()))
        emit({"inner": inner_res, "outer_hits": [list(x) for x in outer_hits]})
        """,
        payload={
            "parent_src": str(parent_src),
            "parent_cov": str(parent_cov),
            "hook_so": str(hook_so),
            "unrelated_so": str(unrelated_so),
        },
        extra_env={"PYTHONPATH": os.pathsep.join([str(_CBTS_OUTER_DIR), str(_REPO_ROOT)])},
    )
    assert outer["inner"]["started_id4"] is True
    assert outer["inner"]["spool_while_active"] is not None
    assert outer["inner"]["cbts_keys"] == []
    assert outer["inner"]["unrel_sym"] == 77
    assert "libcbts_cuda_hook" not in outer["inner"]["ld_preload"]
    assert str(unrelated_so) in outer["inner"]["ld_preload"]
    assert [NATIVE_PORTAL_SENTINEL, "portal:outer_only.so:keep_me"] in outer["outer_hits"]


def test_pystart_report_fuses_x86_and_sbsa_graphs_with_stage_arch_expansion(tmp_path: Path) -> None:
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    for fname, stg, puid, tmap in (
        (
            "h100",
            "DGX_H100-PyTorch-1",
            "h100/p1",
            {"t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd_op")}},
        ),
        (
            "gh200",
            "GH200-PyTorch-1",
            "gh200/p1",
            {"t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd_op")}},
        ),
        (
            "b200_py_only",
            "DGX_B200-PyTorch-1",
            "b200/p1",
            {"t.py::test_py": {("tensorrt_llm/mod.py", "fn")}},
        ),
    ):
        write_leaf_database(
            str(cov_dir / f".cbtscov.{fname}.sqlite"),
            stage=stg,
            process_uid=puid,
            touches=tmap,
            outcomes=dict.fromkeys(tmap, "passed"),
            diagnostics={
                puid: {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                }
            },
        )

    graphs = [
        NativeBuildGraph(
            host_archs={arch},
            known_files={"cpp/tensorrt_llm/thop/simd.cpp", hdr},
            object_files={"simd.o": {"cpp/tensorrt_llm/thop/simd.cpp", hdr}},
            portal_to_objects={"op_name:trtllm::simd_op": {"simd.o"}},
        )
        for arch, hdr in (
            ("x86_64", "cpp/include/x86_avx.h"),
            ("aarch64", "cpp/include/arm_neon.h"),
        )
    ]
    out_db = tmp_path / "fused_touchmap.sqlite"
    res = _invoke_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=graphs)
    assert res.exit_code == 0, res.output

    with TouchDB.open(out_db) as db:
        assert db.native_host_archs() == frozenset({"x86_64", "aarch64"})
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/simd.cpp") == {
            "DGX_H100-PyTorch-1/t.py::test_simd",
            "GH200-PyTorch-1/t.py::test_simd",
        }
        assert db.tests_touching_file("cpp/include/x86_avx.h") == {
            "DGX_H100-PyTorch-1/t.py::test_simd"
        }
        assert db.tests_touching_file("cpp/include/arm_neon.h") == {
            "GH200-PyTorch-1/t.py::test_simd"
        }
        assert db.native_covered_stage_families() == frozenset(
            {"DGX_H100-PyTorch", "GH200-PyTorch"}
        )


def test_cu_get_proc_address_interposition_and_pure_cpp_child_spool(tmp_path: Path) -> None:
    """Verify `cuGetProcAddress_v2` interception (`cudart_static`) and pure-C++ child spooling."""
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    mock_cuda_so = _compile_c(
        tmp_path / "libcuda_mock.so",
        """
        #include <stdint.h>
        #include <string.h>
        static int internal_cuFuncGetName(const char** out, void* f) {
            *out = (const char*)f; return 0;
        }
        static int internal_cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, unsigned sm, void* s, void** p, void** ex) {
            (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
            (void)sm; (void)s; (void)p; (void)ex;
            return 0;
        }
        __attribute__((visibility("default")))
        int cuGetProcAddress_v2(const char* sym, void** pfn, int ver, uint64_t flags, void* st) {
            (void)ver; (void)flags; (void)st;
            if (!strcmp(sym, "cuFuncGetName")) { *pfn = (void*)&internal_cuFuncGetName; return 0; }
            if (!strcmp(sym, "cuLaunchKernel")) { *pfn = (void*)&internal_cuLaunchKernel; return 0; }
            return 1;
        }
        """,
        std_c11=True,
    )
    child_bin = _compile_c(
        tmp_path / "pure_cpp_gtest_child",
        """
        #include <stdint.h>
        extern int cuGetProcAddress_v2(const char*, void**, int, uint64_t, void*);
        typedef int (*launch_fn)(void*, unsigned, unsigned, unsigned,
            unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
        int main(void) {
            void *p_name = 0, *p_launch = 0;
            cuGetProcAddress_v2("cuFuncGetName", &p_name, 13000, 0, 0);
            if (cuGetProcAddress_v2("cuLaunchKernel", &p_launch, 13000, 0, 0) != 0 || !p_launch)
                return 2;
            void* k = (void*)"_Z21cudart_static_cubin_kPf";
            return ((launch_fn)p_launch)(k, 1, 1, 1, 32, 1, 1, 0, 0, 0, 0);
        }
        """,
        shared=False,
        std_c11=True,
        extra=[mock_cuda_so, "-Wl,-rpath,$ORIGIN"],
    )

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    write_leaf_database(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/outer",
        touches={"cpp/test_unit_tests.py::test_cubin": {("tensorrt_llm/wrapper.py", "run_bin")}},
        outcomes={"cpp/test_unit_tests.py::test_cubin": "passed"},
    )
    env = _sanitized_child_env(
        preload_libs=[hook_so, mock_cuda_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(cov_dir),
            "CBTS_STAGE": "DGX_H100-PyTorch-1",
            "CBTS_TEST_ID": "DGX_H100-PyTorch-1/cpp/test_unit_tests.py::test_cubin",
        },
    )
    subprocess.run([str(child_bin)], check=True, env=env, timeout=60)
    assert len(list(cov_dir.glob(".cbtsnative.*.spool"))) == 1

    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"},
        object_files={"cubin:fmha": {"cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"}},
        portal_to_objects={"cuda_kernel:cudart_static_cubin_k": {"cubin:fmha"}},
    )
    out_db = tmp_path / "merged.sqlite"
    res = _invoke_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=[graph])
    assert res.exit_code == 0, res.output
    with TouchDB.open(out_db) as db:
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst") == {
            "DGX_H100-PyTorch-1/cpp/test_unit_tests.py::test_cubin"
        }


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python 3.12+ sys.monitoring")
def test_immutable_c_extension_type_and_callable_instance_across_contexts(tmp_path: Path) -> None:
    """Verify immutable C-extension `__init__`, retained `__call__`, and override guard."""
    res = _run_isolated_python(
        """
        import sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import instrument_binding_module
        from cbts.coverage.collection.pystart import PyStartTracker

        orig_conn_call = vars(sqlite3.Connection)["__call__"]
        fake_bindings = ModuleType("tensorrt_llm.bindings")
        fake_bindings.__file__ = "/opt/tensorrt_llm/bindings.cpython-312-x86_64-linux-gnu.so"
        sub_mod = ModuleType("tensorrt_llm.bindings.executor")
        sub_mod.__file__ = fake_bindings.__file__
        sub_mod.sub_op = lambda x: x + 1

        class OuterBind:
            class NestedConfig:
                @staticmethod
                def make_default() -> int: return 7

        fake_bindings.executor, fake_bindings.OuterBind = sub_mod, OuterBind
        fake_bindings.ImmutableConn = sqlite3.Connection
        instrument_binding_module(fake_bindings)
        assert vars(sqlite3.Connection)["__call__"] is orig_conn_call

        class PyOverrideCallable(sqlite3.Connection):
            def __call__(self, other_conn): return 99

        root = Path(PAYLOAD["tmp"])
        src_dir, cov_dir = root / "src" / "tensorrt_llm", root / "cov"
        src_dir.mkdir(parents=True)
        cov_dir.mkdir()

        tracker = PyStartTracker([str(src_dir)], str(cov_dir), stage="S1")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_construct")
            assert fake_bindings.executor.sub_op(4) == 5
            assert fake_bindings.OuterBind.NestedConfig.make_default() == 7
            conn = fake_bindings.ImmutableConn(":memory:")
            py_over = PyOverrideCallable(":memory:")

            tracker.switch_test_context("t_call_retained")
            assert conn("SELECT 1") is not None

            tracker.switch_test_context("t_py_override_with_conn_arg")
            assert py_over(conn) == 99

            tracker.switch_test_context("t_imm_prop_only")
            _ = conn.in_transaction
            conn.close()
            py_over.close()
            tracker.switch_test_context(None)
        finally:
            tracker.stop()

        emit({
            "construct": portals_of(tracker, "t_construct"),
            "call_retained": portals_of(tracker, "t_call_retained"),
            "py_override": portals_of(tracker, "t_py_override_with_conn_arg"),
            "prop_only": portals_of(tracker, "t_imm_prop_only"),
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    so_base = "bindings.cpython-312-x86_64-linux-gnu.so"
    assert f"portal:{so_base}:sub_op" in res["construct"]
    assert f"portal:{so_base}:OuterBind.NestedConfig.make_default" in res["construct"]
    assert f"portal:{so_base}:ImmutableConn.__init__" in res["construct"]
    assert f"portal:{so_base}:ImmutableConn.__call__" not in res["construct"]
    assert f"portal:{so_base}:ImmutableConn.__call__" in res["call_retained"]
    assert f"portal:{so_base}:ImmutableConn.__init__" not in res["call_retained"]
    assert [p for p in res["py_override"] if not p.endswith(":<dlopen>")] == []
    assert f"portal:{so_base}:<dlopen>" in res["prop_only"]


def test_ctypes_non_mutating_abi_and_cuda_graph_update_and_overflow_taint(tmp_path: Path) -> None:
    """Preload fixture hook before `cudaGraphExecUpdate` mock, assert mock call & ABI."""
    c_so = _compile_c(
        tmp_path / "repo_root" / "tensorrt_llm" / "libptr64.so",
        "#include <stdint.h>\nuint64_t get_high_ptr(void) { return 0x7FFFDEADBEEF1234ULL; }\n",
        std_c11=True,
    )
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    mock_cudart_so = _compile_c(
        tmp_path / "libmock_cudart.so",
        """
        static int g_graph_update_calls = 0;
        __attribute__((visibility("default")))
        int cudaGraphExecUpdate(void* ge, void* g, void* err_node, void* upd_res) {
            (void)ge; (void)g; (void)err_node; (void)upd_res;
            return (++g_graph_update_calls, 0);
        }
        __attribute__((visibility("default")))
        int mock_get_graph_update_calls(void) { return g_graph_update_calls; }
        """,
        std_c11=True,
    )

    res = _run_isolated_python(
        """
        import ctypes
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        tracker = PyStartTracker([PAYLOAD["repo_root"]], PAYLOAD["cov_dir"], stage="S_ABI")
        assert tracker.start()
        errcheck_calls = []
        def my_errcheck(result, func, arguments):
            errcheck_calls.append(result)
            return result

        try:
            tracker.switch_test_context("t_ptr64")
            fn = ctypes.CDLL(PAYLOAD["c_so"])["get_high_ptr"]
            fn.restype, fn.errcheck = ctypes.c_uint64, my_errcheck
            assert fn.errcheck is my_errcheck
            assert fn() == 0x7FFFDEADBEEF1234
            assert errcheck_calls == [0x7FFFDEADBEEF1234]
            assert ctypes.cast(fn, ctypes.c_void_p).value is not None

            tracker.switch_test_context("t_graph_upd")
            proc = ctypes.CDLL(None)
            g_a, g_b, ge = ctypes.c_void_p(0xA001), ctypes.c_void_p(0xA002), ctypes.c_void_p(0xA003)
            proc.cbts_cuda_simulate_graph_add_kernel_node(g_a, b"kern_old")
            proc.cbts_cuda_simulate_graph_instantiate(ge, g_a)
            proc.cbts_cuda_simulate_graph_add_kernel_node(g_b, b"kern_updated")
            assert proc.cudaGraphExecUpdate(ge, g_b, ctypes.c_void_p(0), ctypes.c_void_p(0)) == 0
            assert proc.mock_get_graph_update_calls() == 1
            proc.cbts_cuda_simulate_graph_launch(ge)
            proc.cbts_cuda_simulate_graph_exec_destroy(ge)
            proc.cbts_cuda_simulate_graph_destroy(g_a)
            proc.cbts_cuda_simulate_graph_destroy(g_b)

            tracker.switch_test_context("")
            for idx in range(1400):
                proc.cbts_cuda_simulate_launch(
                    f"big_{idx:04d}_{'x' * 200}".encode(), ctypes.c_void_p(0)
                )
            big_hits, big_ov = portal_tracker.drain_with_status()
            assert not big_ov
            big_count = sum(1 for h in big_hits if h.startswith("cuda_kernel:big_"))

            # 2,100-char CUTLASS template kernel symbols must fit cleanly without overflow.
            proc.cbts_cuda_simulate_launch(("c" * 2100).encode(), ctypes.c_void_p(0))
            cutlass_hits, cutlass_ov = portal_tracker.drain_with_status()
            assert not cutlass_ov and f"cuda_kernel:{'c' * 2100}" in cutlass_hits

            proc.cbts_cuda_simulate_launch(("z" * 5000).encode(), ctypes.c_void_p(0))
            _ov_hits, had_ov = portal_tracker.drain_with_status()
        finally:
            tracker.stop()

        emit({
            "ptr64": portals_of(tracker, "t_ptr64"),
            "graph_upd": portals_of(tracker, "t_graph_upd"),
            "big_count": big_count,
            "had_ov": had_ov,
        })
        """,
        payload={
            "repo_root": str(tmp_path / "repo_root"),
            "cov_dir": str(tmp_path / "cov"),
            "c_so": str(c_so),
        },
        preload_libs=[hook_so, mock_cudart_so],
    )
    assert "portal:libptr64.so:<dlopen>" in res["ptr64"]
    assert "portal:libptr64.so:get_high_ptr" in res["ptr64"]
    assert "cuda_kernel:kern_updated" in res["graph_upd"]
    assert res["big_count"] == 1400
    assert res["had_ov"] is True


def test_real_cpython_non_basetype_heap_class_and_subclass_zero_mutation(tmp_path: Path) -> None:
    """Heap types (`Py_tp_call` + non-`BASETYPE`), Mock & bound-enum safety."""
    ext_dir = tmp_path / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_cbts_fake_pybind",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        typedef struct { PyObject_HEAD long val; } HeapReqObject;
        static unsigned long long g_init_tp_call_id = 0;

        static int HeapReq_init(HeapReqObject* self, PyObject* args, PyObject* kwds) {
            (void)kwds; long v = 7;
            if (!PyArg_ParseTuple(args, "|l", &v)) return -1;
            self->val = v; return 0;
        }
        static PyObject* HeapReq_add(HeapReqObject* self, PyObject* args) {
            long x = 0;
            return PyArg_ParseTuple(args, "l", &x) ? PyLong_FromLong(self->val + x) : NULL;
        }
        static PyObject* HeapReq_call(HeapReqObject* self, PyObject* args, PyObject* kwds) {
            (void)kwds; return HeapReq_add(self, args);
        }
        static PyObject* HeapReq_static_ping(PyObject* Py_UNUSED(s), PyObject* args) {
            long x = 0; return PyArg_ParseTuple(args, "l", &x) ? PyLong_FromLong(x * 10) : NULL;
        }
        static PyObject* HeapReq_get_val(HeapReqObject* self, void* Py_UNUSED(c)) {
            return PyLong_FromLong(self->val);
        }
        static PyMethodDef HeapReq_methods[] = {
            {"compute", (PyCFunction)HeapReq_add, METH_VARARGS, NULL},
            {"static_ping", (PyCFunction)HeapReq_static_ping, METH_STATIC | METH_VARARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static PyGetSetDef HeapReq_getset[] = {
            {"val", (getter)HeapReq_get_val, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL, NULL}
        };
        static PyType_Slot HeapReq_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_init, (void*)HeapReq_init},
            {Py_tp_call, (void*)HeapReq_call}, {Py_tp_methods, HeapReq_methods},
            {Py_tp_getset, HeapReq_getset}, {0, NULL}
        };
        static PyType_Spec HeapReq_spec = {
            "tensorrt_llm._cbts_fake_pybind.LlmRequestLike", sizeof(HeapReqObject), 0,
            Py_TPFLAGS_DEFAULT, HeapReq_slots
        };

        static PyObject* BaseAgent_transfer(PyObject* Py_UNUSED(s), PyObject* Py_UNUSED(a)) {
            return PyLong_FromLong(99);
        }
        static PyMethodDef BaseAgent_methods[] = {
            {"transfer", BaseAgent_transfer, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static PyType_Slot BaseAgent_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_methods, BaseAgent_methods}, {0, NULL}
        };
        static PyType_Spec BaseAgent_spec = {
            "tensorrt_llm._cbts_fake_pybind.BaseAgentLike", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, BaseAgent_slots
        };

        static PyObject* mod_free_op(PyObject* Py_UNUSED(s), PyObject* args) {
            long v = 0; return PyArg_ParseTuple(args, "l", &v) ? PyLong_FromLong(v + 100) : NULL;
        }
        static PyObject* mod_init_tp_call_id(PyObject* Py_UNUSED(s), PyObject* Py_UNUSED(a)) {
            return PyLong_FromUnsignedLongLong(g_init_tp_call_id);
        }
        static PyObject* Sched_call_method(PyObject* Py_UNUSED(s), PyObject* args) {
            long n = 0; return PyArg_ParseTuple(args, "l", &n) ? PyLong_FromLong(n + 10) : NULL;
        }
        static PyMethodDef Sched_call_def = {"__call__", Sched_call_method, METH_VARARGS, NULL};
        static PyObject* Sched_tp_call(PyObject* self, PyObject* args, PyObject* kwds) {
            (void)kwds; return Sched_call_method(self, args);
        }
        static PyType_Slot Sched_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_call, (void*)Sched_tp_call}, {0, NULL}
        };
        static PyType_Spec Sched_spec = {
            "tensorrt_llm._cbts_fake_pybind.CapacitySchedulerLike", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT, Sched_slots
        };

        static PyMethodDef Mod_methods[] = {
            {"free_op", mod_free_op, METH_VARARGS, NULL},
            {"init_tp_call_id", mod_init_tp_call_id, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef mod_def = {
            PyModuleDef_HEAD_INIT, "_cbts_fake_pybind", NULL, -1, Mod_methods
        };

        PyMODINIT_FUNC PyInit__cbts_fake_pybind(void) {
            PyObject* m = PyModule_Create(&mod_def);
            PyObject* req_t = PyType_FromSpec(&HeapReq_spec);
            PyObject* raw_c = PyDict_GetItemString(((PyTypeObject*)req_t)->tp_dict, "__call__");
            g_init_tp_call_id = (unsigned long long)(uintptr_t)raw_c;
            PyModule_AddObject(m, "LlmRequestLike", req_t);
            PyModule_AddObject(m, "BaseAgentLike", PyType_FromSpec(&BaseAgent_spec));
            PyObject* sched_t = PyType_FromSpec(&Sched_spec);
            PyObject* m_call = PyCFunction_New(&Sched_call_def, NULL);
            PyObject* im_call = PyInstanceMethod_New(m_call);
            Py_DECREF(m_call);
            PyDict_SetItemString(((PyTypeObject*)sched_t)->tp_dict, "__call__", im_call);
            Py_DECREF(im_call);
            PyType_Modified((PyTypeObject*)sched_t);
            PyModule_AddObject(m, "CapacitySchedulerLike", sched_t);
            return m;
        }
        """,
    )

    res = _run_isolated_python(
        """
        import enum, importlib.util
        from unittest.mock import Mock
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes, instrument_binding_module,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        install_native_runtime_probes([PAYLOAD["ext_dir"]])
        spec = importlib.util.spec_from_file_location(
            "tensorrt_llm._cbts_fake_pybind", PAYLOAD["so_path"]
        )
        ext_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext_mod)
        assert id(ext_mod.LlmRequestLike.__dict__["__call__"]) == ext_mod.init_tp_call_id()

        class _StaticEnumDescr:
            def __init__(self, value: int) -> None: self._value = value
            def __get__(self, inst: object, owner: object = None) -> int: return self._value
        class EnumLike:
            __module__ = "tensorrt_llm._cbts_fake_pybind"
            HALF = _StaticEnumDescr(2)
        class BoundIntEnum(enum.IntEnum):
            __module__ = "tensorrt_llm._cbts_fake_pybind"
            FAST = 5
        ext_mod.EnumLike, ext_mod.BoundIntEnum = EnumLike, BoundIntEnum

        orig_free_op = ext_mod.free_op
        orig_new = ext_mod.LlmRequestLike.__dict__["__new__"]
        orig_tp_call = ext_mod.LlmRequestLike.__dict__["__call__"]
        orig_sched_call = ext_mod.CapacitySchedulerLike.__dict__["__call__"]

        instrument_binding_module(ext_mod, force=True)
        assert BoundIntEnum in nr_mod._REGISTERED_PORTAL_TYPES
        assert object not in nr_mod._REGISTERED_PORTAL_TYPES
        assert int not in nr_mod._REGISTERED_PORTAL_TYPES
        assert ext_mod.free_op is orig_free_op
        assert ext_mod.LlmRequestLike.__dict__["__new__"] is orig_new
        assert ext_mod.LlmRequestLike.__dict__["__call__"] is orig_tp_call
        assert ext_mod.CapacitySchedulerLike.__dict__["__call__"] is orig_sched_call
        assert ext_mod.EnumLike.HALF == 2

        class PySubAgent(ext_mod.BaseAgentLike): pass
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_HEAP")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_heap")
            req, sched = ext_mod.LlmRequestLike(12), ext_mod.CapacitySchedulerLike()
            assert req.compute(8) == 20
            assert ext_mod.LlmRequestLike.static_ping(3) == 30
            assert req.static_ping(4) == 40
            assert PySubAgent().transfer() == 99
            assert ext_mod.free_op(5) == 105

            tracker.switch_test_context("t_retained_tp_call")
            assert req(5) == 17
            assert sched(2) == 12

            tracker.switch_test_context("t_mock_and_enum_bitlen")
            Mock()(req)
            class CustomSubMock(Mock): pass
            sub_mock = CustomSubMock()
            sub_mock(req)
            assert "raw_owner" not in sub_mock.__dict__
            enum_val = ext_mod.BoundIntEnum.FAST
            assert int.bit_length(enum_val) == 3
            assert enum_val.bit_length() == 3
            saved_bit_len = enum_val.bit_length
            assert saved_bit_len() == 3
            assert tracker.save(final=False) is not None

            tracker.switch_test_context("t_getset_only")
            assert ext_mod.LlmRequestLike.val is not None
            tracker.switch_test_context("t_getset_read")
            assert req.val == 12
            tracker.switch_test_context("")
            final_db = tracker.save(final=True)
        finally:
            tracker.stop()

        emit({"by_test": portal_rows_by_test(final_db)})
        """,
        payload={
            "so_path": str(so_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    so_name, by_test = so_path.name, res["by_test"]
    assert f"portal:{so_name}:LlmRequestLike.__init__" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:LlmRequestLike.compute" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:LlmRequestLike.static_ping" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:BaseAgentLike.__init__" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:BaseAgentLike.transfer" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:free_op" in by_test["S_HEAP/t_heap"]
    assert by_test["S_HEAP/t_retained_tp_call"] == [
        f"portal:{so_name}:CapacitySchedulerLike.__call__",
        f"portal:{so_name}:LlmRequestLike.__call__",
    ]
    assert by_test.get("S_HEAP/t_mock_and_enum_bitlen", []) == []
    assert by_test.get("S_HEAP/t_getset_only", []) == []
    assert by_test["S_HEAP/t_getset_read"] == [f"portal:{so_name}:LlmRequestLike.val"]


def _make_bootstrap_rc_env(tmp_path: Path, sock_addr: str) -> dict[str, str]:
    src = tmp_path / "prod_src"
    src.mkdir(exist_ok=True)
    cov = tmp_path / "prod_cov"
    cov.mkdir(exist_ok=True)
    rc = tmp_path / ".coveragerc"
    rc.write_text(
        f"[run]\nsource =\n    {src}/\ndata_file = {cov}/.coverage.unit\n",
        encoding="utf-8",
    )
    return {
        "CBTS_COVERAGE_CONFIG": str(rc),
        "CBTS_STAGE": "S_FORK",
        "CBTS_CONTEXT_SOCKET": sock_addr,
    }


def test_concurrent_record_save_context_switch_and_fork_safety(tmp_path: Path) -> None:
    """Serialize drain/switch/save, reject non-str hits, preserve parent channel on fork."""
    sock_addr = _short_sock_addr("fork")
    server = ContextServer.start(sock_addr)
    fork_done_flag = tmp_path / "fork_done"

    def _announce_b_once_fork_exits() -> None:
        deadline = time.monotonic() + 15.0
        while not fork_done_flag.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if fork_done_flag.exists():
            assert server.announce("suite.py::test_B_after_fork", ack_timeout=5.0) is True

    announcer = threading.Thread(target=_announce_b_once_fork_exits, daemon=True)
    try:
        server.announce("suite.py::test_A", ack_timeout=0)
        announcer.start()
        res = _run_isolated_python(
            """
            import os, threading, time
            from pathlib import Path
            from cbts.coverage.collection.native_runtime import portal_tracker
            import sitecustomize

            portal_tracker.drain()
            for bad in ("", None, 12345):
                portal_tracker.record(bad)
            assert portal_tracker.drain() == set()

            tracker = sitecustomize._tracker
            for round_idx in range(30):
                ctx_a, ctx_b = f"race.py::test_A_{round_idx}", f"race.py::test_B_{round_idx}"
                tracker.switch_test_context(ctx_a)
                done_a = threading.Event()
                def writer_a():
                    for k in range(25):
                        portal_tracker.record(f"portal:race.so:a_{round_idx}_{k}")
                    done_a.set()
                tw = threading.Thread(target=writer_a)
                ts = threading.Thread(target=lambda: tracker.save(final=False))
                tw.start(); ts.start(); tw.join(); done_a.wait()
                tracker.switch_test_context(ctx_b)
                ts.join()
                b_hits = {q for (_, q) in tracker._data.get(ctx_b, set())}
                assert not any(f"a_{round_idx}_" in h for h in b_hits), b_hits

            drain_entered, allow_drain_finish = threading.Event(), threading.Event()
            switched_to_b = threading.Event()
            orig_drain_fn = portal_tracker._cuda_drain_fn
            orig_resolved = portal_tracker._cuda_resolved
            portal_tracker._cuda_resolved = True

            def _reentrant_py_helper(): return len((1, 2))
            paused_calls = [0]
            def _paused_cuda_drain(buf, cap):
                paused_calls[0] += 1
                if paused_calls[0] == 1:
                    _reentrant_py_helper()
                    payload = b"cuda_kernel:paused_under_A\\n"
                    buf[: len(payload)] = payload
                    drain_entered.set()
                    allow_drain_finish.wait(timeout=5.0)
                    return len(payload)
                return 0

            tracker.switch_test_context("paused.py::test_A")
            portal_tracker._cuda_drain_fn = _paused_cuda_drain
            t_save = threading.Thread(target=lambda: tracker.save(final=False))
            t_switch = threading.Thread(
                target=lambda: (
                    drain_entered.wait(5.0),
                    tracker.switch_test_context("paused.py::test_B"),
                    switched_to_b.set(),
                )
            )
            t_save.start(); t_switch.start()
            assert drain_entered.wait(timeout=5.0)
            time.sleep(0.03)
            assert not switched_to_b.is_set()
            allow_drain_finish.set()
            t_save.join(timeout=5.0); t_switch.join(timeout=5.0)
            assert switched_to_b.is_set()

            fail_calls = [0]
            def _failing_partial_drain(buf, cap):
                fail_calls[0] += 1
                if fail_calls[0] == 1:
                    payload = b"cuda_kernel:partial_before_fail\\n"
                    buf[: len(payload)] = payload
                    return len(payload)
                raise RuntimeError("simulated mid-drain error")

            tracker.switch_test_context("paused.py::test_fail_drain")
            portal_tracker._cuda_drain_fn = _failing_partial_drain
            tracker.switch_test_context("paused.py::test_after_fail")
            portal_tracker._cuda_drain_fn = orig_drain_fn
            portal_tracker._cuda_resolved = orig_resolved

            sf_json = Path(PAYLOAD["fork_done_flag"]).parent / "stop_first_hits.json"
            pid_sf = os.fork()
            if pid_sf == 0:
                import json as _j
                stop_first_tr = sitecustomize.PyStartTracker(
                    sitecustomize._src, str(Path(PAYLOAD["fork_done_flag"]).parent / "stop_cov"),
                    stage="S_STOP_FIRST", tool_id=3,
                )
                assert stop_first_tr.start()
                stop_first_tr.switch_test_context("stop_first::test_last")
                portal_tracker.record("portal:stop_first.so:before_stop")
                stop_first_tr.stop()
                assert stop_first_tr.save(final=True) is not None
                sf_json.write_text(_j.dumps(portals_of(stop_first_tr, "stop_first::test_last")), "utf-8")
                os._exit(0)
            _, st_sf = os.waitpid(pid_sf, 0)
            assert os.WIFEXITED(st_sf) and os.WEXITSTATUS(st_sf) == 0
            stop_first_hits_val = __import__("json").loads(sf_json.read_text("utf-8"))

            tracker._save_lock.acquire()
            try:
                pid = os.fork()
                if pid == 0:
                    sitecustomize._final_save()
                    os._exit(0)
                _, status = os.waitpid(pid, 0)
                assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            finally:
                tracker._save_lock.release()

            Path(PAYLOAD["fork_done_flag"]).write_text("1", encoding="utf-8")
            deadline = time.monotonic() + 5.0
            while tracker._ctx != "suite.py::test_B_after_fork" and time.monotonic() < deadline:
                time.sleep(0.01)
            portal_tracker.record("portal:after_fork.so:fn_b")
            sitecustomize._final_save()

            emit({
                "final_ctx": tracker._ctx,
                "paused_a": portals_of(tracker, "paused.py::test_A"),
                "paused_b": portals_of(tracker, "paused.py::test_B"),
                "fail_drain_hits": portals_of(tracker, "paused.py::test_fail_drain"),
                "after_fail_hits": portals_of(tracker, "paused.py::test_after_fail"),
                "has_drain_taint": any(
                    r == "native_cuda_drain_failed" and k == "incomplete"
                    for (_u, _c, k, r) in tracker._taints
                ),
                "stop_first_hits": stop_first_hits_val,
                "b_portals": portals_of(tracker, "suite.py::test_B_after_fork"),
            })
            """,
            payload={"fork_done_flag": str(fork_done_flag)},
            include_injector=True,
            extra_env=_make_bootstrap_rc_env(tmp_path, sock_addr),
        )
        announcer.join(timeout=5.0)
        assert res["final_ctx"] == "suite.py::test_B_after_fork"
        assert res["paused_a"] == ["cuda_kernel:paused_under_A"]
        assert res["paused_b"] == []
        assert res["fail_drain_hits"] == ["cuda_kernel:partial_before_fail"]
        assert res["after_fail_hits"] == []
        assert res["has_drain_taint"] is True
        assert res["stop_first_hits"] == ["portal:stop_first.so:before_stop"]
        assert res["b_portals"] == ["portal:after_fork.so:fn_b"]
        assert server.taints == []
    finally:
        server.close(drain_timeout=1.0)


def test_switch_context_scan_fault_isolation_and_weak_module_rescan(tmp_path: Path) -> None:
    """Guard scan vs restart_events; weakref module cache handles GC and Path."""
    res = _run_isolated_python(
        """
        import builtins, gc, sys, weakref, _json
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.native_runtime import (
            instrument_binding_module, scan_loaded_native_modules,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        root = Path(PAYLOAD["tmp"])
        src_root = root / "tensorrt_llm"
        src_root.mkdir(parents=True)
        (src_root / "__init__.py").write_text("", encoding="utf-8")
        (src_root / "tracked_mod.py").write_text("def same_py_fn():\\n    return 11\\n", "utf-8")
        sys.path.insert(0, str(root))
        from tensorrt_llm import tracked_mod

        class BrokenLazyModule(ModuleType):
            def __getattr__(self, attr):
                if attr == "__file__": raise RuntimeError("lazy import exploded")
                raise AttributeError(attr)
        class PathNonModule: __file__ = Path("/tmp/non_module_with_path.so")
        class NamelessNonModule: pass

        instrument_binding_module(NamelessNonModule())  # type: ignore[arg-type]
        visit_counter = [0]
        class _CountingExportCallable:
            @property
            def __func__(self):
                visit_counter[0] += 1
                return None
            def __call__(self): return 1

        FORCED_MOD_ID, orig_id = 0x7BEEF001, builtins.id
        rep_key = "tensorrt_llm.bindings.replaceable"
        nr_mod.id = lambda obj: (
            FORCED_MOD_ID
            if isinstance(obj, ModuleType) and getattr(obj, "__name__", "") == rep_key
            else orig_id(obj)
        )

        mod1 = ModuleType(rep_key)
        mod1.__file__ = str(src_root / "rep.so")
        mod1.export_fn, mod1.c_fn = _CountingExportCallable(), _json.encode_basestring
        w_mod1 = weakref.ref(mod1)
        sys.modules[rep_key] = mod1

        scan_loaded_native_modules(); scan_loaded_native_modules()
        assert visit_counter[0] == 1
        assert nr_mod._INSTRUMENTED_MODULES.get(FORCED_MOD_ID) is mod1

        sys.modules.pop(rep_key, None)
        del mod1; gc.collect()
        assert w_mod1() is None
        assert nr_mod._INSTRUMENTED_MODULES.get(FORCED_MOD_ID) is None

        path_mod = ModuleType("000_real_mod_with_path")
        path_mod.__file__ = Path("/tmp/real_mod_with_path.so")  # type: ignore[assignment]
        sys.modules["000_real_mod_with_path"] = path_mod
        sys.modules["000_path_non_mod"] = PathNonModule()  # type: ignore[assignment]
        sys.modules["tensorrt_llm.bindings.000_nameless"] = NamelessNonModule()  # type: ignore
        sys.modules["001_broken_lazy"] = BrokenLazyModule("001_broken_lazy")

        mod2 = ModuleType(rep_key)
        mod2.__file__, mod2.export_fn = str(src_root / "rep.so"), _CountingExportCallable()
        sys.modules[rep_key] = mod2
        assert nr_mod.id(mod2) == FORCED_MOD_ID

        tracker = PyStartTracker(
            [str(root)], str(root / "cov"), stage="S_SCAN", repository_root=str(root)
        )
        assert tracker.start()
        try:
            tracker.switch_test_context("t_side_1")
            assert tracked_mod.same_py_fn() == 11

            ps_mod = sys.modules["cbts.coverage.collection.pystart"]
            orig_scan = ps_mod.scan_loaded_native_modules
            def raising_scan():
                orig_scan()
                raise RuntimeError("simulated scan crash")
            ps_mod.scan_loaded_native_modules = raising_scan
            try:
                tracker.switch_test_context("t_side_2")
            finally:
                ps_mod.scan_loaded_native_modules = orig_scan

            assert tracked_mod.same_py_fn() == 11
            assert mod2.export_fn() == 1
            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "s1": sorted(q for (_f, q) in tracker._data.get("t_side_1", set())),
            "s2": sorted(q for (_f, q) in tracker._data.get("t_side_2", set())),
            "visits": visit_counter[0],
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert "same_py_fn" in res["s1"]
    assert "same_py_fn" in res["s2"]
    assert "portal:rep.so:export_fn" in res["s2"]
    assert res["visits"] == 2


def test_torchbind_script_class_namespace_weak_ctor_and_script_method_owner(tmp_path: Path) -> None:
    """`_ClassNamespace` unchanged, weak `ScriptClass` ctor, `ScriptMethod` owner."""
    res = _run_isolated_python(
        """
        import gc, weakref
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import patch_torch_classes_module
        from cbts.coverage.collection.pystart import PyStartTracker

        class _FakeJitType:
            def __init__(self, qname: str, short: str) -> None: self._q, self._s = qname, short
            def qualified_name(self) -> str: return self._q
            def name(self) -> str: return self._s

        class ScriptMethod:
            def __init__(self, owner: "ScriptObject", mname: str, fn) -> None:
                self.raw_owner, self.name, self._fn = owner, mname, fn
            def __call__(self, *args, **kwargs): return self._fn(*args, **kwargs)

        class ScriptObject:
            def __init__(self, qname: str, short: str) -> None:
                self._jit_t, self._items = _FakeJitType(qname, short), []
            def _type(self) -> _FakeJitType: return self._jit_t
            def __getattr__(self, mname: str):
                ops = {
                    "push": lambda x: self._items.append(x),
                    "pop": lambda: self._items.pop(),
                    "send": lambda v: v + 1,
                }
                if mname in ops: return ScriptMethod(self, mname, ops[mname])
                raise AttributeError(mname)

        class ScriptClass:
            def __init__(self, ns: str, cname: str) -> None: self._ns, self._cname = ns, cname
            def __call__(self, *args, **kwargs) -> ScriptObject:
                qn = f"__torch__.torch.classes.{self._ns}.{self._cname}"
                return ScriptObject(qn, self._cname)

        class _ClassNamespace(ModuleType):
            def __init__(self, name: str) -> None:
                super().__init__("torch.classes." + name)
                self.name = name
            def __getattr__(self, attr: str): return ScriptClass(self.name, attr)

        class _Classes(ModuleType):
            def __init__(self) -> None: super().__init__("torch.classes")
            def __getattr__(self, name: str) -> _ClassNamespace:
                ns = _ClassNamespace(name)
                setattr(self, name, ns)
                return ns

        tc_mod = ModuleType("torch._classes")
        tc_mod._ClassNamespace, tc_mod._Classes = _ClassNamespace, _Classes
        classes = _Classes()
        patch_torch_classes_module(tc_mod)

        ns_obj = classes.aten
        assert type(ns_obj) is _ClassNamespace
        tmp_proxy = ns_obj._TensorQueue
        assert type(tmp_proxy) is ScriptClass
        w_tmp = weakref.ref(tmp_proxy)
        del tmp_proxy; gc.collect()
        assert w_tmp() is None

        root = Path(PAYLOAD["tmp"])
        (root / "src").mkdir()
        tracker = PyStartTracker([str(root / "src")], str(root / "cov"), stage="S_TB")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_lookup_only")
            tq_ctor = classes.aten._TensorQueue

            tracker.switch_test_context("t_ctor_and_ops")
            q = tq_ctor()
            q.push(10)
            assert q.pop() == 10

            tracker.switch_test_context("t_cpp_returned_mv2")
            cpp_obj = ScriptObject("__torch__.torch.classes.mv2_deepseek.CommPipe", "CommPipe")
            assert cpp_obj.send(4) == 5

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "lookup": portals_of(tracker, "t_lookup_only"),
            "ctor_ops": portals_of(tracker, "t_ctor_and_ops"),
            "mv2_cpp": portals_of(tracker, "t_cpp_returned_mv2"),
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert res["lookup"] == []
    assert res["ctor_ops"] == [
        "portal:torch_classes:aten._TensorQueue.__init__",
        "portal:torch_classes:aten._TensorQueue.pop",
        "portal:torch_classes:aten._TensorQueue.push",
    ]
    assert res["mv2_cpp"] == ["portal:torch_classes:mv2_deepseek.CommPipe.send"]

    tb_cov = tmp_path / "tb_cov"
    tb_cov.mkdir()
    write_leaf_database(
        str(tb_cov / ".cbtscov.tb.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t_comm": {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:mv2_deepseek.CommPipe.send")},
            "t_prop_only": {("tensorrt_llm/tb_user.py", "read_prop")},
        },
        outcomes={"t_comm": "passed", "t_prop_only": "passed"},
    )
    tb_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/thop/comm_pipe.cpp", "cpp/tensorrt_llm/thop/other_pipe.cpp"},
        object_files={
            "comm.o": {"cpp/tensorrt_llm/thop/comm_pipe.cpp"},
            "other.o": {"cpp/tensorrt_llm/thop/other_pipe.cpp"},
        },
        portal_to_objects={
            "op_name:mv2_deepseek.CommPipe.send": {"comm.o"},
            "op_name:other_ns.OtherPipe.send": {"other.o"},
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/thop/comm_pipe.cpp"},
    )
    tb_db_path = tmp_path / "tb_merged.sqlite"
    tb_run = _invoke_report(tb_cov / ".cbtscov.*.sqlite", tb_db_path, graphs=[tb_graph])
    assert tb_run.exit_code == 0, tb_run.output
    with TouchDB.open(tb_db_path) as tb_db:
        assert tb_db.tests_touching_file("cpp/tensorrt_llm/thop/comm_pipe.cpp") == {
            "A100X-PyTorch-1/t_comm"
        }
        assert "cpp/tensorrt_llm/thop/comm_pipe.cpp" in tb_db.native_dlopen_initializer_files()
        assert "A100X-PyTorch-1/t_prop_only" in tb_db.known_tests()
        assert tb_db.tests_touching_file("cpp/tensorrt_llm/thop/other_pipe.cpp") == set()


def test_channel_fragmented_join_and_subscriber_env_test_id_sync(tmp_path: Path) -> None:
    """Fragmented join, env ID sync before ACK, STOP clears env, local close != STOP."""
    ticket_file = tmp_path / "ticket.1"

    def _fragmented_producer(conn: socket.socket) -> None:
        conn.sendall(f"T {ticket_file}\nC 1 suite.py::".encode("utf-8"))
        time.sleep(0.08)
        conn.sendall(b"test_fragmented\n")
        conn.settimeout(2.0)
        _ = conn.recv(1024)
        time.sleep(0.2)

    seen_ctxs: list[str] = []
    stop_calls = [0]
    with _mock_channel_listener("frag", _fragmented_producer, backlog=4) as frag_sock:
        sub = ContextSubscriber.subscribe(
            frag_sock,
            on_context=seen_ctxs.append,
            on_stop=lambda: stop_calls.__setitem__(0, stop_calls[0] + 1),
            timeout=3.0,
        )
        assert sub is not None
        assert seen_ctxs == ["suite.py::test_fragmented"]
        sub.close()
        assert stop_calls[0] == 0

    def _stalled_producer(conn: socket.socket) -> None:
        conn.sendall(f"T {ticket_file}\nC 1 incomplete_without_newline".encode("utf-8"))
        time.sleep(0.4)

    with _mock_channel_listener("tmo", _stalled_producer) as timeout_sock:
        with pytest.raises(ChannelError):
            ContextSubscriber.subscribe(
                timeout_sock, on_context=lambda _c: None, on_stop=lambda: None, timeout=0.15
            )

    def _stalled_boot_producer(conn: socket.socket) -> None:
        conn.sendall(f"T {ticket_file}\nC 1 partial_no_nl".encode("utf-8"))
        time.sleep(2.3)

    (tmp_path / "boot_tmo").mkdir(exist_ok=True)
    with _mock_channel_listener("tmb", _stalled_boot_producer) as stall_boot_sock:
        boot_tmo_res = _run_isolated_python(
            """
            import os, sitecustomize
            emit({
                "env_id": os.environ.get("CBTS_TEST_ID"),
                "taints": sorted(list(t) for t in sitecustomize._tracker._taints),
            })
            """,
            include_injector=True,
            extra_env={
                **_make_bootstrap_rc_env(tmp_path / "boot_tmo", stall_boot_sock),
                "CBTS_TEST_ID": "stale_parent_test",
            },
        )
        assert boot_tmo_res["env_id"] is None
        assert any(t[3] == "context_channel_unreachable" for t in boot_tmo_res["taints"])

    prev_id = os.environ.get("CBTS_TEST_ID")
    os.environ["CBTS_TEST_ID"] = "outer_keep_id"
    try:
        standalone = PyStartTracker([], str(tmp_path / "standalone_cov"), stage="S")
        standalone.switch_test_context("other_ctx")
        standalone.switch_test_context("")
        standalone.stop()
        assert os.environ.get("CBTS_TEST_ID") == "outer_keep_id"
    finally:
        if prev_id is None:
            os.environ.pop("CBTS_TEST_ID", None)
        else:
            os.environ["CBTS_TEST_ID"] = prev_id

    live_sock = _short_sock_addr("sync")
    server = ContextServer.start(live_sock)
    joined_flag = tmp_path / "sub_joined"
    try:
        server.announce("suite.py::test_init", ack_timeout=0)

        def _drive_announcements() -> None:
            deadline = time.monotonic() + 10.0

            def _sync_flag(ack_f: str, chk_f: str) -> None:
                (tmp_path / ack_f).write_text("1", encoding="utf-8")
                while not (tmp_path / chk_f).exists() and time.monotonic() < deadline:
                    time.sleep(0.01)

            while not joined_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.announce("suite.py::test_B", ack_timeout=5.0) is True
            _sync_flag("b_acked", "b_checked")
            assert server.announce("", ack_timeout=5.0) is True
            _sync_flag("empty_acked", "empty_checked")
            assert server.announce("suite.py::test_final", ack_timeout=5.0) is True
            _sync_flag("final_acked", "step_done")
            server.close(drain_timeout=5.0)

        drv = threading.Thread(target=_drive_announcements, daemon=True)
        drv.start()
        sub_res = _run_isolated_python(
            """
            import os, subprocess, sys, time
            from pathlib import Path
            from cbts.coverage.collection.native_runtime import portal_tracker
            import sitecustomize

            root = Path(PAYLOAD["tmp"])
            init_env_id = os.environ.get("CBTS_TEST_ID")
            (root / "sub_joined").write_text("1", encoding="utf-8")
            deadline = time.monotonic() + 8.0

            def _wait_and_probe(ack_name, chk_name=None):
                while not (root / ack_name).exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if chk_name is None:
                    return None
                cmd = "import os; print(os.environ.get('CBTS_TEST_ID', '<none>'))"
                val = subprocess.check_output([sys.executable, "-S", "-c", cmd], text=True).strip()
                (root / chk_name).write_text("1", encoding="utf-8")
                return val

            b_helper = _wait_and_probe("b_acked", "b_checked")
            empty_helper = _wait_and_probe("empty_acked", "empty_checked")
            _wait_and_probe("final_acked")
            portal_tracker.record("portal:last.so:before_stop")
            (root / "step_done").write_text("1", encoding="utf-8")

            while not sitecustomize._stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            emit({
                "init_env_id": init_env_id,
                "b_helper": b_helper,
                "empty_helper": empty_helper,
                "env_after_stop": os.environ.get("CBTS_TEST_ID", "<cleared>"),
                "ctx_after_stop": sitecustomize._tracker._ctx,
                "final_hits": portals_of(sitecustomize._tracker, "suite.py::test_final"),
            })
            """,
            payload={"tmp": str(tmp_path)},
            include_injector=True,
            extra_env={
                **_make_bootstrap_rc_env(tmp_path, live_sock),
                "CBTS_TEST_ID": "stale_inherited_id",
            },
        )
        drv.join(timeout=5.0)
        assert sub_res["init_env_id"] == "suite.py::test_init"
        assert sub_res["b_helper"] == "suite.py::test_B"
        assert sub_res["empty_helper"] == "<none>"
        assert sub_res["env_after_stop"] == "<cleared>"
        assert sub_res["ctx_after_stop"] == "suite.py::test_final"
        assert sub_res["final_hits"] == ["portal:last.so:before_stop"]
    finally:
        server.close(drain_timeout=1.0)


def test_drain_failure_latch_and_lone_taint_publication(tmp_path: Path) -> None:
    """Latch failed drain reasons without altering `had_overflow`; publish lone taint."""
    res = _run_isolated_python(
        """
        import sqlite3
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        fake_ext = ModuleType("_cbts_torch_dispatch")
        class _ExplodingIter:
            def __iter__(self):
                yield "trtllm::ok_before_oom"
                raise MemoryError("simulated conversion OOM")
        fake_ext.drain = lambda: _ExplodingIter()
        portal_tracker._cpp_dispatch_ext, portal_tracker._cpp_dispatch_installed = fake_ext, True
        portal_tracker.record("portal:py_side.so:kept")

        hits, had_ov = portal_tracker.drain_with_status()
        assert had_ov is False
        assert "portal:py_side.so:kept" in hits
        assert "torch_op:trtllm::ok_before_oom" in hits
        assert "native_torch_dispatch_drain_failed" in portal_tracker.latched_drain_failures()

        ov_calls, loss_calls = [0], [0]
        portal_tracker._cuda_resolved = True
        portal_tracker._cuda_overflow_fn = lambda: (ov_calls.__setitem__(0, ov_calls[0] + 1) or 1)
        portal_tracker._cuda_loss_fn = lambda: (loss_calls.__setitem__(0, loss_calls[0] + 1) or 1)
        _h2, both_ov, both_loss = portal_tracker.drain_with_flags()
        assert both_ov is True and both_loss is True
        assert ov_calls[0] == 1 and loss_calls[0] == 1
        portal_tracker._cuda_overflow_fn, portal_tracker._cuda_loss_fn = (lambda: 0), (lambda: 1)

        tracker = PyStartTracker([PAYLOAD["src_dir"]], PAYLOAD["cov_dir"], stage="S_LONE")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_loss_only")
            tracker.switch_test_context("")
            portal_tracker._cuda_loss_fn = portal_tracker._cuda_overflow_fn = None
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        assert leaf_path is not None
        with sqlite3.connect(leaf_path) as con:
            rows = con.execute("SELECT test, kind, reason FROM taint_rows")
            emit({"taints": [list(r) for r in rows]})
        """,
        payload={"src_dir": str(tmp_path / "src"), "cov_dir": str(tmp_path / "cov")},
    )
    assert ["", "incomplete", "native_torch_dispatch_drain_failed"] in res["taints"]
    assert ["S_LONE/t_loss_only", "incomplete", "native_cuda_graph_loss"] in res["taints"]

    good_disp_so = _compile_c(
        tmp_path / "_cbts_torch_dispatch_rec.so",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static PyObject* inst(PyObject* s, PyObject* a) { (void)s;(void)a; Py_RETURN_NONE; }
        static PyObject* drn(PyObject* s, PyObject* a) { (void)s;(void)a; return PyList_New(0); }
        static PyMethodDef m[] = {
            {"install", inst, METH_NOARGS, NULL},
            {"drain", drn, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef d = {PyModuleDef_HEAD_INIT, "_cbts_torch_dispatch", NULL, -1, m};
        PyMODINIT_FUNC PyInit__cbts_torch_dispatch(void) { return PyModule_Create(&d); }
        """,
        py_ext=True,
    )
    r_probe = _run_isolated_python(
        """
        import io, os, shutil, sys
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            portal_tracker, try_install_torch_dispatch_probe,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.modules["torch"] = ModuleType("torch")
        buf, old_err = io.StringIO(), sys.stderr
        sys.stderr = buf
        try:
            os.environ.pop("CBTS_TORCH_DISPATCH_SO", None)
            assert try_install_torch_dispatch_probe() is False
            quiet_err = buf.getvalue()

            target_so = Path(PAYLOAD["tmp"]) / "delayed_disp.so"
            os.environ["CBTS_TORCH_DISPATCH_SO"] = str(target_so)
            tr = PyStartTracker([PAYLOAD["tmp"]], str(Path(PAYLOAD["tmp"]) / "c1"), stage="S_REC")
            assert tr.start()
            fail_err = buf.getvalue()
            assert str(target_so) in fail_err and "FileNotFoundError" in fail_err

            shutil.copyfile(PAYLOAD["good_so"], target_so)
            tr.switch_test_context("t_recovered")
            ready_after = portal_tracker.torch_probe_ready()
            tr.switch_test_context("")
            tr.stop()
            emit({
                "quiet_err": quiet_err,
                "ready_after": ready_after,
                "taints_recovered": sorted(list(t) for t in tr._taints),
            })
        finally:
            sys.stderr = old_err
        """,
        payload={"tmp": str(tmp_path), "good_so": str(good_disp_so)},
    )
    assert r_probe["quiet_err"] == ""
    assert r_probe["ready_after"] is True
    assert r_probe["taints_recovered"] == []

    r_unrec = _run_isolated_python(
        """
        import os, sys
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.modules["torch"] = ModuleType("torch")
        os.environ["CBTS_TORCH_DISPATCH_SO"] = str(Path(PAYLOAD["tmp"]) / "permanently_missing.so")
        tr = PyStartTracker([PAYLOAD["tmp"]], str(Path(PAYLOAD["tmp"]) / "c2"), stage="S_UNREC")
        assert tr.start()
        tr.switch_test_context("t_unrec"); tr.switch_test_context(""); tr.stop()
        emit({"taints": [list(t[1:]) for t in tr._taints]})
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert ["", "incomplete", "native_torch_dispatch_drain_failed"] in r_unrec["taints"]


def test_torch_ops_positional_only_receiver_allows_self_keyword(tmp_path: Path) -> None:
    """`op(self=x, other=y)` works on `OpOverloadPacket` and `OpOverload` after patching."""
    res = _run_isolated_python(
        """
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import patch_torch_ops_module, portal_tracker

        fake_ops = ModuleType("torch._ops")
        class OpOverload:
            def __init__(self, qname: str) -> None: self._qualified_op_name = qname
            def __call__(self, /, *args, **kwargs):
                return kwargs["self"] + kwargs["other"] if "self" in kwargs else args[0] + args[1]
        class OpOverloadPacket(OpOverload): pass
        fake_ops.OpOverload, fake_ops.OpOverloadPacket = OpOverload, OpOverloadPacket
        patch_torch_ops_module(fake_ops)
        portal_tracker.drain()

        aten_pkt, aten_ovl = OpOverloadPacket("aten::add"), OpOverload("aten::add.Tensor")
        custom_pkt = OpOverloadPacket("trtllm::custom_add")
        custom_ovl = OpOverload("trtllm::custom_add.default")
        assert aten_pkt(self=2, other=2) == 4
        assert aten_ovl(self=2, other=2) == 4
        assert aten_pkt(2, 2) == 4
        assert custom_pkt(self=3, other=5) == 8
        assert custom_ovl(self=10, other=20) == 30
        assert custom_pkt(3, 5) == 8
        emit({"hits": sorted(portal_tracker.drain())})
        """
    )
    assert res["hits"] == ["torch_op:trtllm::custom_add", "torch_op:trtllm::custom_add.default"]


def test_ctypes_loader_mapping_resolution_dlopen_exclusions_and_chdir(tmp_path: Path) -> None:
    """Resolve via loader mappings (`dlinfo`/`dladdr`/`/proc/self/maps`), not `cwd`."""
    repo, outside_dir = tmp_path / "repo", tmp_path / "outside_work"
    rel_lib_dir = repo / "tensorrt_llm" / "libs"
    dep_so = _compile_c(
        rel_lib_dir / "libdep_inner.so", "int repo_dep_fn(int x) { return x * 3; }\n"
    )
    opener_so = _compile_c(
        rel_lib_dir / "libopener_outer.so",
        "extern int repo_dep_fn(int);\nint repo_opener_fn(int x) { return repo_dep_fn(x) + 1; }\n",
        extra=[dep_so],
    )
    ucx_so = _compile_c(
        rel_lib_dir / "ucx" / "libucp_mock.so", "int ucx_bundled_fn(void) { return 5; }\n"
    )
    ext_real_so = _compile_c(
        outside_dir / "libexternal_real.so", "int ucx_bundled_fn(void) { return 5; }\n"
    )
    symlink_in_repo = rel_lib_dir / "libsymlink_to_external.so"
    symlink_in_repo.symlink_to(ext_real_so)
    alias_link = outside_dir / "libalias_name.so"
    alias_link.symlink_to(dep_so)

    res = _run_isolated_python(
        """
        import ctypes, os
        from pathlib import Path
        from cbts.coverage.collection.pystart import PyStartTracker

        repo, outside = Path(PAYLOAD["repo"]), Path(PAYLOAD["outside"])
        cached_pre_fn = ctypes.CDLL(PAYLOAD["dep_so"], mode=ctypes.RTLD_GLOBAL).repo_dep_fn

        tracker = PyStartTracker([str(repo)], str(outside / "cov"), stage="S_CT")
        assert tracker.start()
        try:
            os.chdir(repo / "tensorrt_llm")
            tracker.switch_test_context("t_sys_inside_root")
            assert ctypes.CDLL("libc.so.6").getpid() == os.getpid()

            os.chdir(repo)
            tracker.switch_test_context("t_load_only")
            opened = ctypes.CDLL("libopener_outer.so")

            os.chdir(outside)
            tracker.switch_test_context("t_lookup_only_after_chdir")
            dep_via_opener = opened["repo_dep_fn"]

            tracker.switch_test_context("t_call_dep_and_cdll_none")
            assert dep_via_opener(4) == 12
            assert ctypes.CDLL(None)["repo_dep_fn"](5) == 15

            tracker.switch_test_context("t_pre_cached_ptr")
            assert cached_pre_fn(6) == 18

            tracker.switch_test_context("t_adopted_and_noload_open")
            adopted = ctypes.CDLL("libopener_outer.so", handle=opened._handle)
            noload = ctypes.CDLL(PAYLOAD["opener_so"], mode=ctypes.DEFAULT_MODE | os.RTLD_NOLOAD)
            fn_ad, fn_nl = adopted["repo_opener_fn"], noload["repo_opener_fn"]

            tracker.switch_test_context("t_adopted_and_noload_call")
            assert fn_ad(2) == 7
            assert fn_nl(3) == 10

            tracker.switch_test_context("t_symlink_and_bundled_ucx")
            assert ctypes.CDLL(PAYLOAD["alias_link"]).repo_dep_fn(2) == 6
            assert ctypes.CDLL(PAYLOAD["ucx_so"]).ucx_bundled_fn() == 5
            assert ctypes.CDLL(PAYLOAD["symlink_in_repo"]).ucx_bundled_fn() == 5

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "sys_inside": portals_of(tracker, "t_sys_inside_root"),
            "load_only": portals_of(tracker, "t_load_only"),
            "lookup_only": portals_of(tracker, "t_lookup_only_after_chdir"),
            "call_dep": portals_of(tracker, "t_call_dep_and_cdll_none"),
            "pre_cached": portals_of(tracker, "t_pre_cached_ptr"),
            "adopted_open": portals_of(tracker, "t_adopted_and_noload_open"),
            "adopted_call": portals_of(tracker, "t_adopted_and_noload_call"),
            "symlink_ucx": portals_of(tracker, "t_symlink_and_bundled_ucx"),
        })
        """,
        payload={
            "repo": str(repo),
            "outside": str(outside_dir),
            "dep_so": str(dep_so),
            "opener_so": str(opener_so),
            "ucx_so": str(ucx_so),
            "symlink_in_repo": str(symlink_in_repo),
            "alias_link": str(alias_link),
        },
        cwd=repo,
        extra_env={"LD_LIBRARY_PATH": "tensorrt_llm/libs"},
    )
    assert res["sys_inside"] == []
    assert res["load_only"] == ["portal:libopener_outer.so:<dlopen>"]
    assert res["lookup_only"] == []
    assert res["call_dep"] == ["portal:libdep_inner.so:repo_dep_fn"]
    assert res["pre_cached"] == ["portal:libdep_inner.so:repo_dep_fn"]
    assert res["adopted_open"] == []
    assert res["adopted_call"] == ["portal:libopener_outer.so:repo_opener_fn"]
    assert res["symlink_ucx"] == [
        "portal:libdep_inner.so:<dlopen>",
        "portal:libdep_inner.so:repo_dep_fn",
    ]


def test_nanobind_static_property_class_and_subclass_rw_without_setter_invocation(
    tmp_path: Path,
) -> None:
    """Track `def_rw_static` class/subclass R/W without invoking setter on instrument."""
    ext_dir = tmp_path / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_nb_static_prop_ext",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static long g_steady_offset = 17, g_setter_calls = 0;
        static PyTypeObject* g_nb_sp_type = NULL;
        typedef struct { PyObject_HEAD } NbSpObj;
        typedef struct { PyHeapTypeObject ht; void* nb_extra_slot; } NbMetaObj;

        static PyObject* nb_sp_get(PyObject* s, PyObject* i, PyObject* o) {
            (void)s; (void)i; (void)o; return PyLong_FromLong(g_steady_offset);
        }
        static int nb_sp_set(PyObject* s, PyObject* i, PyObject* val) {
            (void)s; (void)i;
            if (!PyLong_CheckExact(val)) {
                PyErr_SetString(PyExc_TypeError, "native static setter expects exact int");
                return -1;
            }
            g_steady_offset = PyLong_AsLong(val); g_setter_calls += 1; return 0;
        }
        static PyType_Slot nb_sp_slots[] = {
            {Py_tp_descr_get, (void*)nb_sp_get}, {Py_tp_descr_set, (void*)nb_sp_set}, {0, NULL}
        };
        static PyType_Spec nb_sp_spec = {
            "tensorrt_llm._nb_static_prop_ext.nb_static_property", sizeof(NbSpObj), 0,
            Py_TPFLAGS_DEFAULT, nb_sp_slots
        };

        static int nb_meta_setattro(PyObject* o, PyObject* name, PyObject* value) {
            PyObject* mro = ((PyTypeObject*)o)->tp_mro;
            if (mro && PyTuple_Check(mro)) {
                for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(mro); ++k) {
                    PyObject* d = ((PyTypeObject*)PyTuple_GET_ITEM(mro, k))->tp_dict;
                    PyObject* cur = d ? PyDict_GetItemWithError(d, name) : NULL;
                    if (cur) {
                        if ((PyObject*)Py_TYPE(cur) == (PyObject*)g_nb_sp_type &&
                            (!value || (PyObject*)Py_TYPE(value) != (PyObject*)g_nb_sp_type))
                            return nb_sp_set(cur, o, value);
                        break;
                    }
                }
            }
            return PyType_Type.tp_setattro(o, name, value);
        }
        static PyType_Slot nb_meta_slots[] = {{Py_tp_setattro, (void*)nb_meta_setattro}, {0, NULL}};
        static PyObject* inst_get_metric(PyObject* s, void* c) {
            (void)s; (void)c; return PyLong_FromLong(128);
        }
        static PyGetSetDef req_getset[] = {
            {"kv_cache_size", inst_get_metric, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL, NULL}
        };
        static PyType_Slot req_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_getset, req_getset}, {0, NULL}
        };
        static PyType_Spec req_spec = {
            "tensorrt_llm._nb_static_prop_ext.LlmRequest", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, req_slots
        };

        static PyObject* get_setter_calls(PyObject* s, PyObject* a) {
            (void)s; (void)a; return PyLong_FromLong(g_setter_calls);
        }
        static PyMethodDef mod_methods[] = {
            {"setter_calls", get_setter_calls, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef mod_def = {
            PyModuleDef_HEAD_INIT, "_nb_static_prop_ext", NULL, -1, mod_methods
        };

        PyMODINIT_FUNC PyInit__nb_static_prop_ext(void) {
            PyObject* m = PyModule_Create(&mod_def);
            g_nb_sp_type = (PyTypeObject*)PyType_FromSpec(&nb_sp_spec);
            PyType_Spec meta_spec = {
                "tensorrt_llm._nb_static_prop_ext.nb_type", sizeof(NbMetaObj), 0,
                Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, nb_meta_slots
            };
            PyObject* bases = PyTuple_Pack(1, (PyObject*)&PyType_Type);
            PyTypeObject* nb_meta = (PyTypeObject*)PyType_FromSpecWithBases(&meta_spec, bases);
            Py_DECREF(bases);
            PyObject* req_cls = PyType_FromSpec(&req_spec);
            Py_INCREF(nb_meta);
            Py_SET_TYPE(req_cls, nb_meta);
            PyObject* sp_inst = g_nb_sp_type->tp_alloc(g_nb_sp_type, 0);
            PyObject_SetAttrString(req_cls, "global_steady_clock_offset", sp_inst);
            Py_DECREF(sp_inst);
            PyModule_AddObject(m, "nb_type", (PyObject*)nb_meta);
            PyModule_AddObject(m, "LlmRequest", req_cls);
            return m;
        }
        """,
    )

    res = _run_isolated_python(
        """
        import importlib.util
        from cbts.coverage.collection.native_runtime import instrument_binding_module
        from cbts.coverage.collection.pystart import PyStartTracker

        spec = importlib.util.spec_from_file_location(
            "tensorrt_llm._nb_static_prop_ext", PAYLOAD["so_path"]
        )
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        instrument_binding_module(ext)
        assert ext.setter_calls() == 0

        class SubLlmRequest(ext.LlmRequest): pass
        # Ordinary class attribute assignment on a C heap metaclass (`nanobind.nb_type_0`
        # pattern: `BatchDesc.__dataclass_fields__ = ...`) must succeed after `_hook_meta_setattr`.
        ext.LlmRequest.__dataclass_fields__ = {"steady": 1}
        SubLlmRequest.__dataclass_fields__ = {"steady_sub": 2}
        assert ext.LlmRequest.__dataclass_fields__ == {"steady": 1}
        assert SubLlmRequest.__dataclass_fields__ == {"steady_sub": 2}
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_SP")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_base_read")
            assert ext.LlmRequest.global_steady_clock_offset == 17

            tracker.switch_test_context("t_sub_read")
            assert SubLlmRequest.global_steady_clock_offset == 17

            tracker.switch_test_context("t_inspect_inst_descr")
            assert ext.LlmRequest.kv_cache_size is not None
            assert SubLlmRequest.kv_cache_size is not None

            tracker.switch_test_context("t_sub_write")
            SubLlmRequest.global_steady_clock_offset = 42

            tracker.switch_test_context("t_base_write")
            ext.LlmRequest.global_steady_clock_offset = 55

            tracker.switch_test_context("")
            assert ext.setter_calls() == 2
        finally:
            tracker.stop()

        assert ext.LlmRequest.global_steady_clock_offset == 55
        emit({
            "base_read": portals_of(tracker, "t_base_read"),
            "sub_read": portals_of(tracker, "t_sub_read"),
            "inspect": portals_of(tracker, "t_inspect_inst_descr"),
            "sub_write": portals_of(tracker, "t_sub_write"),
            "base_write": portals_of(tracker, "t_base_write"),
        })
        """,
        payload={
            "so_path": str(so_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    expected_portal = [f"portal:{so_path.name}:LlmRequest.global_steady_clock_offset"]
    assert res["base_read"] == expected_portal
    assert res["sub_read"] == expected_portal
    assert res["inspect"] == []
    assert res["sub_write"] == expected_portal
    assert res["base_write"] == expected_portal


def test_compiler_free_portal_pickle_abi_guard_meta_tensors_and_python_has_touches(
    tmp_path: Path,
) -> None:
    """Compiler-free checks: pickle, ABI guard, Meta/FakeTensorMode ops, and Python-only has_touches."""
    res = _run_isolated_python(
        """
        import pickle, sys, types
        import cbts.coverage.collection.native_runtime as nr
        from cbts.coverage.collection.pystart import PyStartTracker

        # 1) Pure-Python class pickle roundtrip & bad-state error through `instrument_binding_module`
        pkg_mod = types.ModuleType("tensorrt_llm")
        mod = types.ModuleType("tensorrt_llm._pure_pickle_mod")
        mod.__file__ = str(PAYLOAD["tmp"] + "/tensorrt_llm/_pure_pickle_mod.so")
        pkg_mod._pure_pickle_mod = mod
        sys.modules["tensorrt_llm"] = pkg_mod
        exec(
            "class PureState:\\n"
            "    def __init__(self, x=0): self.x = x\\n"
            "    def __getstate__(self): return (self.x,)\\n"
            "    def __setstate__(self, st):\\n"
            "        if not isinstance(st, tuple) or len(st) != 1:\\n"
            "            raise ValueError('bad PureState tuple')\\n"
            "        self.x = st[0]\\n",
            mod.__dict__,
        )
        sys.modules[mod.__name__] = mod
        nr.instrument_binding_module(mod)
        inst = mod.PureState(42)
        rt = pickle.loads(pickle.dumps(inst))
        assert rt.x == 42
        bad_err = ""
        try:
            rt.__setstate__((1, 2, 3))
        except ValueError as e:
            bad_err = str(e)

        # 2) ABI version mismatch on `bind_cuda_hook_lib` latches `native_cuda_hook_abi_mismatch`
        class _FakeOldHook:
            cbts_cuda_drain_kernels = staticmethod(lambda b, c: 0)
            cbts_cuda_hook_abi_version = staticmethod(lambda: 1)
        t_abi = nr.NativePortalTracker()
        t_abi.bind_cuda_hook_lib(_FakeOldHook())
        abi_fails = sorted(t_abi.latched_drain_failures())
        assert t_abi._cuda_drain_fn is None

        # 3) Meta tensor list (`torch_op_meta:`) & active `FakeTensorMode` scalar op ignore
        fake_torch = types.ModuleType("torch")
        class _BaseTensor:
            pass
        fake_torch.Tensor = _BaseTensor
        sys.modules["torch"] = fake_torch
        class _MetaTensor(_BaseTensor):
            is_meta = True
            device = "meta"
        class _RealTensor(_BaseTensor):
            is_meta = False
            device = "cuda:0"
        class OpOverloadPacket:
            def __init__(self, q): self._qualified_op_name = q
            def __call__(self, *a, **kw): return None
        ops_m = types.ModuleType("torch._ops")
        ops_m.OpOverloadPacket = OpOverloadPacket
        nr.patch_torch_ops_module(ops_m)
        nr.portal_tracker.drain()
        OpOverloadPacket("trtllm::alltoall_helix")([_MetaTensor(), _MetaTensor()], 1)
        OpOverloadPacket("trtllm::real_op")(_RealTensor())
        fake_c = types.ModuleType("torch._C")
        fake_c._TorchDispatchModeKey = types.SimpleNamespace(FAKE="fake")
        fake_c._get_dispatch_mode = lambda k: object() if k == "fake" else None
        sys.modules["torch._C"] = fake_c
        try:
            OpOverloadPacket("trtllm::ep2_p2p_wait")(0)
        finally:
            sys.modules.pop("torch._C", None)
        op_hits = sorted(nr.portal_tracker.drain())

        # 4) `PyStartTracker.has_touches` counts ONLY Python touches, ignoring `<native>` portals
        tr = PyStartTracker([PAYLOAD["tmp"]], PAYLOAD["tmp"] + "/cov", stage="A100X-PyTorch-1")
        tr._data["case_nat_only"] = {(nr.NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}
        tr._data["case_with_py"] = {("tensorrt_llm/a.py", "fn"), (nr.NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}
        emit({
            "bad_err": bad_err,
            "abi_fails": abi_fails,
            "op_hits": op_hits,
            "nat_only_has": tr.has_touches("case_nat_only"),
            "with_py_has": tr.has_touches("case_with_py"),
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert res["bad_err"] == "bad PureState tuple"
    assert res["abi_fails"] == ["native_cuda_hook_abi_mismatch"]
    assert res["op_hits"] == ["torch_op:trtllm::real_op", "torch_op_meta:trtllm::alltoall_helix"]
    assert res["nat_only_has"] is False
    assert res["with_py_has"] is True


def test_c_pickle_getstate_setstate_roundtrip_and_wrong_length_state_error(tmp_path: Path) -> None:
    """C `_pickle` round-trip records `__getstate__`/`__setstate__`, keeps `RuntimeError`."""
    ext_dir = tmp_path / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_nb_pickle_ext",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        typedef struct { PyObject_HEAD long a, b; } PairObj;
        static int Pair_init(PairObj* self, PyObject* args, PyObject* kw) {
            (void)kw; return PyArg_ParseTuple(args, "ll", &self->a, &self->b) ? 0 : -1;
        }
        static PyObject* Pair_tuple(PairObj* self, PyObject* Py_UNUSED(ig)) {
            return Py_BuildValue("(ll)", self->a, self->b);
        }
        static PyObject* Pair_setstate(PairObj* self, PyObject* state) {
            if (!PyTuple_Check(state) || PyTuple_Size(state) != 2) {
                PyErr_SetString(PyExc_RuntimeError, "Invalid Request state!"); return NULL;
            }
            self->a = PyLong_AsLong(PyTuple_GetItem(state, 0));
            self->b = PyLong_AsLong(PyTuple_GetItem(state, 1));
            if (PyErr_Occurred()) return NULL;
            Py_RETURN_NONE;
        }
        static PyMethodDef Pair_methods[] = {
            {"__getstate__", (PyCFunction)Pair_tuple, METH_NOARGS, NULL},
            {"__setstate__", (PyCFunction)Pair_setstate, METH_O, NULL},
            {"as_tuple", (PyCFunction)Pair_tuple, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static PyType_Slot Pair_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_init, (void*)Pair_init},
            {Py_tp_methods, Pair_methods}, {0, NULL}
        };
        static PyType_Spec Req_spec = {
            "tensorrt_llm._nb_pickle_ext.Request", sizeof(PairObj), 0,
            Py_TPFLAGS_DEFAULT, Pair_slots
        };
        static PyType_Spec Sched_spec = {
            "tensorrt_llm._nb_pickle_ext.SchedulerConfig", sizeof(PairObj), 0,
            Py_TPFLAGS_DEFAULT, Pair_slots
        };
        static struct PyModuleDef mod_def = {
            PyModuleDef_HEAD_INIT, "_nb_pickle_ext", NULL, -1, NULL
        };
        PyMODINIT_FUNC PyInit__nb_pickle_ext(void) {
            PyObject* m = PyModule_Create(&mod_def);
            PyModule_AddObject(m, "Request", PyType_FromSpec(&Req_spec));
            PyModule_AddObject(m, "SchedulerConfig", PyType_FromSpec(&Sched_spec));
            return m;
        }
        """,
    )
    (ext_dir / "__init__.py").write_text("", encoding="utf-8")

    res = _run_isolated_python(
        """
        import copyreg, io, pickle, sys
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.path.insert(0, PAYLOAD["parent_dir"])
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_PK")
        assert tracker.start()
        try:
            import tensorrt_llm._nb_pickle_ext as pk_ext
            tracker.switch_test_context("t_construct")
            req, scfg = pk_ext.Request(11, 22), pk_ext.SchedulerConfig(33, 44)

            tracker.switch_test_context("t_dump_req")
            req_bytes = pickle.dumps(req)
            tracker.switch_test_context("t_dump_scfg")
            scfg_bytes = pickle.dumps(scfg)
            tracker.switch_test_context("t_load_req")
            req_restored = pickle.loads(req_bytes)
            tracker.switch_test_context("t_load_scfg")
            scfg_restored = pickle.loads(scfg_bytes)
            tracker.switch_test_context("")
            assert req_restored.as_tuple() == (11, 22)
            assert scfg_restored.as_tuple() == (33, 44)

            class _BadPickler(pickle.Pickler):
                def reducer_override(self, obj):
                    if type(obj) is pk_ext.Request:
                        return (copyreg.__newobj__, (pk_ext.Request,), (999,))
                    return NotImplemented

            buf = io.BytesIO()
            _BadPickler(buf, protocol=4).dump(req)
            tracker.switch_test_context("t_load_bad_req")
            err_msg = ""
            try:
                pickle.loads(buf.getvalue())
            except RuntimeError as exc:
                err_msg = str(exc)
            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "dump_req": portals_of(tracker, "t_dump_req"),
            "dump_scfg": portals_of(tracker, "t_dump_scfg"),
            "load_req": portals_of(tracker, "t_load_req"),
            "load_scfg": portals_of(tracker, "t_load_scfg"),
            "load_bad_req": portals_of(tracker, "t_load_bad_req"),
            "err_msg": err_msg,
        })
        """,
        payload={
            "parent_dir": str(tmp_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    so_name = so_path.name
    assert res["dump_req"] == [f"portal:{so_name}:Request.__getstate__"]
    assert res["dump_scfg"] == [f"portal:{so_name}:SchedulerConfig.__getstate__"]
    assert res["load_req"] == [f"portal:{so_name}:Request.__setstate__"]
    assert res["load_scfg"] == [f"portal:{so_name}:SchedulerConfig.__setstate__"]
    assert res["load_bad_req"] == [f"portal:{so_name}:Request.__setstate__"]
    assert "Invalid Request state!" in res["err_msg"]


def test_opted_out_build_and_ray_subprocesses_strip_cbts_preload_and_disable_spool(
    tmp_path: Path,
) -> None:
    """Opt-out strips spool & CBTS preload, disables hook, keeps other preloads."""
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    other_so = _compile_c(
        tmp_path / "libuser_preload.so", "int user_preload_alive(void) { return 314; }\n"
    )
    pure_bin = _compile_c(
        tmp_path / "launch_child",
        """
        #define _GNU_SOURCE
        #include <dlfcn.h>
        typedef void (*sim_fn)(const char*, void*);
        int main(void) {
            sim_fn fn = (sim_fn)dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_launch");
            if (fn) fn("should_never_spool_kernel", 0);
            return 0;
        }
        """,
        shared=False,
        extra=["-ldl"],
    )

    spool_dir = tmp_path / "spool"
    spool_dir.mkdir()
    setup_py = tmp_path / "setup.py"
    setup_py.write_text(
        textwrap.dedent(
            f"""
            import ctypes, json, os, subprocess
            proc = ctypes.CDLL(None)
            assert proc.user_preload_alive() == 314
            sim = getattr(proc, "cbts_cuda_simulate_launch", None)
            if sim is not None:
                sim(b"opted_out_parent_kernel", ctypes.c_void_p(0))
            subprocess.run([{str(pure_bin)!r}], check=True)
            print({_JSON_MARKER!r} + json.dumps({{
                "cov_cfg": os.environ.get("CBTS_COVERAGE_CONFIG"),
                "spool_dir": os.environ.get("CBTS_NATIVE_SPOOL_DIR"),
                "ld_preload": os.environ.get("LD_PRELOAD", ""),
            }}))
            """
        ),
        encoding="utf-8",
    )
    env = _sanitized_child_env(
        include_injector=True,
        preload_libs=[hook_so, other_so],
        extra_env={
            "CBTS_COVERAGE_CONFIG": str(tmp_path / ".coveragerc"),
            "CBTS_NATIVE_SPOOL_DIR": str(spool_dir),
            "CBTS_STAGE": "S_OPT",
            "CBTS_TEST_ID": "S_OPT/test_should_not_be_polluted",
        },
    )
    proc = subprocess.run(
        [sys.executable, str(setup_py)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    line = next(ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(_JSON_MARKER))
    info = json.loads(line[len(_JSON_MARKER) :])
    assert info["cov_cfg"] is None
    assert info["spool_dir"] is None
    assert "libcbts_cuda_hook.so" not in info["ld_preload"]
    assert str(other_so) in info["ld_preload"]
    assert list(spool_dir.glob(".cbtsnative.*.spool")) == []

    fake_disp_so = _compile_c(
        tmp_path / "_cbts_torch_dispatch.so",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static int g_installed = 0;
        static PyObject* disp_install(PyObject* s, PyObject* a) {
            (void)s; (void)a; g_installed = 1; Py_RETURN_NONE;
        }
        static PyObject* disp_drain(PyObject* s, PyObject* a) {
            (void)s; (void)a; PyObject* lst = PyList_New(0);
            if (g_installed) {
                PyObject* item = PyUnicode_FromString("trtllm::deferred_op");
                PyList_Append(lst, item); Py_DECREF(item);
            }
            return lst;
        }
        static PyMethodDef methods[] = {
            {"install", disp_install, METH_NOARGS, NULL},
            {"drain", disp_drain, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef mdef = {
            PyModuleDef_HEAD_INIT, "_cbts_torch_dispatch", NULL, -1, methods
        };
        PyMODINIT_FUNC PyInit__cbts_torch_dispatch(void) { return PyModule_Create(&mdef); }
        """,
        py_ext=True,
    )
    fake_pkg_root = tmp_path / "fake_pkgs"
    (fake_pkg_root / "torch").mkdir(parents=True)
    (fake_pkg_root / "torch" / "__init__.py").write_text("x = 1\n", encoding="utf-8")

    lazy_res = _run_isolated_python(
        """
        import sys
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes, portal_tracker,
        )

        sys.path.insert(0, PAYLOAD["fake_pkg_root"])
        install_native_runtime_probes([PAYLOAD["fake_pkg_root"]])
        ready_before = portal_tracker.torch_probe_ready()
        import torch  # noqa: F401
        ready_after = portal_tracker.torch_probe_ready()
        emit({"before": ready_before, "after": ready_after, "hits": sorted(portal_tracker.drain())})
        """,
        payload={"fake_pkg_root": str(fake_pkg_root)},
        extra_env={"CBTS_TORCH_DISPATCH_SO": str(fake_disp_so)},
    )
    assert lazy_res["before"] is False
    assert lazy_res["after"] is True
    assert lazy_res["hits"] == ["torch_op:trtllm::deferred_op"]


def test_atomic_hook_build_and_pystart_report_records_commit_meta(tmp_path: Path) -> None:
    """Verify atomic `.so` build leaves no `.tmp-*` files and `pystart-report` records `commit`."""
    _find_c_compiler()
    hook_dir = tmp_path / "hooks"
    so_out = build_cuda_preload_hook(hook_dir / "libcbts_cuda_hook.so")
    assert so_out.is_file()
    assert not list(hook_dir.glob(".tmp-*"))

    fake_repo = tmp_path / "git_repo"
    (fake_repo / "tensorrt_llm").mkdir(parents=True)
    (fake_repo / "tensorrt_llm" / "m.py").write_text("def fn():\n    return 1\n", encoding="utf-8")
    for cmd in (
        ["git", "init", str(fake_repo)],
        ["git", "-C", str(fake_repo), "config", "user.email", "t@example.com"],
        ["git", "-C", str(fake_repo), "config", "user.name", "Test"],
        ["git", "-C", str(fake_repo), "add", "."],
        ["git", "-C", str(fake_repo), "commit", "-s", "-m", "init"],
    ):
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    expected_sha = subprocess.check_output(
        ["git", "-C", str(fake_repo), "rev-parse", "HEAD"], text=True
    ).strip()

    write_leaf_database(
        str(tmp_path / ".cbtscov.A100X-PyTorch-1.h.X1.pid1.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={"t_ok": {("tensorrt_llm/m.py", "fn")}},
        outcomes={"t_ok": "passed"},
        taints=set(),
    )
    out_db = tmp_path / "merged.sqlite"
    res = _invoke_report(tmp_path / ".cbtscov.*.sqlite", out_db, source_root=fake_repo)
    assert res.exit_code == 0, res.output
    with TouchDB.open(out_db) as tdb:
        assert tdb.collection_commit() == expected_sha


def test_external_site_packages_call_disable_and_streaming_dual_graph_flatten(
    tmp_path: Path,
) -> None:
    """Verify `_MON.DISABLE` on external `site-packages` and streaming dual-graph flattening."""
    code = """
import asyncio, contextlib, functools, gc, sqlite3, threading, weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from cbts.coverage.collection.native_runtime import instrument_binding_module
from cbts.coverage.collection.pystart import PyStartTracker

root = Path(PAYLOAD["tmp"])
repo_src = root / "repo" / "tensorrt_llm"
ext_pkg = root / "venv" / "lib" / "python3.12" / "site-packages" / "uvicorn_mock"
pytest_pkg = root / "venv" / "lib" / "python3.12" / "site-packages" / "_pytest"
for d in (repo_src, ext_pkg, pytest_pkg): d.mkdir(parents=True)

ext_mod_file = ext_pkg / "loop.py"
ext_mod_file.write_text(
    "def hot_gateway_step(n):\\n    acc = 0\\n"
    "    for i in range(n):\\n        acc += len((i,))\\n    return acc\\n",
    "utf-8",
)
repo_mod_file = repo_src / "poly_caller.py"
repo_mod_file.write_text("def run_poly(cbs):\\n    for cb in cbs:\\n        cb()\\n", "utf-8")
pytest_mod_file = pytest_pkg / "fixtures.py"
pytest_mod_file.write_text(
    "def run_finalizers(fins):\\n    for fin in fins:\\n        fin()\\n", "utf-8"
)

fake_b = ModuleType("tensorrt_llm.bindings")
fake_b.__file__ = str(repo_src / "bindings.cpython-312-x86_64-linux-gnu.so")
fake_b.ImmConn = sqlite3.Connection
instrument_binding_module(fake_b)

tracker = PyStartTracker(
    [str(repo_src)], str(root / "cov"), stage="S_PERF", repository_root=str(root / "repo")
)
orig_on_call, ext_call_fires = tracker._on_py_call, 0
def counting_on_call(code_obj, offset, fn, arg0):
    global ext_call_fires
    if code_obj.co_filename == str(ext_mod_file): ext_call_fires += 1
    return orig_on_call(code_obj, offset, fn, arg0)
tracker._on_py_call = counting_on_call

def _load_ns(f):
    ns = {"__file__": str(f)}
    exec(compile(f.read_text(), str(f), "exec"), ns)
    return ns
ext_ns, repo_ns = _load_ns(ext_mod_file), _load_ns(repo_mod_file)
pytest_ns = _load_ns(pytest_mod_file)

assert tracker.start()
try:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    tracker.switch_test_context("t_serve_qps")
    assert ext_ns["hot_gateway_step"](10) == 10
    repo_ns["run_poly"]([lambda: 1, conn.cursor])
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: 1).result()
        pool.submit(conn.commit).result()

    tracker.switch_test_context("t_thread_cb")
    for fn in (lambda: 1, conn.commit):
        t = threading.Thread(target=fn); t.start(); t.join()

    tracker.switch_test_context("t_exitstack_cb")
    with contextlib.ExitStack() as st:
        st.callback(conn.commit); st.callback(lambda: 1)

    tracker.switch_test_context("t_partial_cb")
    functools.partial(lambda: 1)(); functools.partial(conn.commit)()

    tracker.switch_test_context("t_map_cb")
    list(map(lambda x: x, [1])); list(map(conn, ["SELECT 1"]))

    tracker.switch_test_context("t_asyncio_cb")
    async def _run_async():
        loop = asyncio.get_running_loop()
        loop.call_soon(lambda: 1); loop.call_soon(conn.commit)
        await asyncio.sleep(0)
    asyncio.run(_run_async())

    tracker.switch_test_context("t_weakref_cb")
    class _Box: pass
    b1, b2 = _Box(), _Box()
    weakref.finalize(b1, lambda: 1); weakref.finalize(b2, conn.commit)
    del b1, b2; gc.collect()

    tracker.switch_test_context("t_pytest_runner_cb")
    pytest_ns["run_finalizers"]([lambda: 1, conn.commit])
    tracker.switch_test_context("")
    conn.close()
finally:
    tracker.stop()

assert ext_call_fires >= 10, f"Expected eligible external CALL offsets to stay armed, got {ext_call_fires}"
so_tag = "bindings.cpython-312-x86_64-linux-gnu.so"
hits = set(portals_of(tracker, "t_serve_qps"))
assert f"portal:{so_tag}:ImmConn.cursor" in hits
assert f"portal:{so_tag}:ImmConn.commit" in hits
cb_ctxs = (
    "t_thread_cb", "t_exitstack_cb", "t_partial_cb",
    "t_asyncio_cb", "t_weakref_cb", "t_pytest_runner_cb",
)
for ctx_name in cb_ctxs:
    assert f"portal:{so_tag}:ImmConn.commit" in portals_of(tracker, ctx_name), ctx_name
assert f"portal:{so_tag}:ImmConn.__call__" in portals_of(tracker, "t_map_cb")
emit({"ext_call_fires": ext_call_fires})
"""
    _run_isolated_python(code, payload={"tmp": str(tmp_path)})

    from cbts.command.coverage.collection import pystart_report as pr_mod
    from cbts.command.coverage.collection.pystart_report import _flatten_graph_paths_streaming
    from cbts.coverage.collection.compact_db import merge_databases

    gx_path, ga_path = tmp_path / "g_x86.json.gz", tmp_path / "g_arm.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/x1.cu", "cpp/x2.cu", "cpp/shared.h"},
        object_files={"x1.o": {"cpp/x1.cu", "cpp/shared.h"}, "x2.o": {"cpp/x2.cu", "cpp/shared.h"}},
        portal_to_objects={"cuda_kernel:kx1": {"x1.o"}, "cuda_kernel:kx2": {"x2.o"}},
    ).save_json_gz(gx_path)
    NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/a1.cu", "cpp/shared.h"},
        object_files={"a1.o": {"cpp/a1.cu", "cpp/shared.h"}},
        portal_to_objects={"cuda_kernel:ka1": {"a1.o"}},
    ).save_json_gz(ga_path)

    lx = tmp_path / ".cbtscov.A100X-PyTorch-1.h.X1.pid1.sqlite"
    la = tmp_path / ".cbtscov.GH200-PyTorch-1.h.X2.pid2.sqlite"
    write_leaf_database(
        str(lx),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t1": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx1"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx2"),
            },
            "t2": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx1")},
        },
        outcomes={"t1": "passed", "t2": "passed"},
    )
    write_leaf_database(
        str(la),
        stage="GH200-PyTorch-1",
        process_uid="GH200-PyTorch-1/p2",
        touches={"t3": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:ka1")}},
        outcomes={"t3": "passed"},
    )
    out_stream = tmp_path / "streamed.sqlite"
    con = merge_databases([str(lx), str(la)], str(out_stream))
    try:
        exp_pairs, unres, digests, meta_g = _flatten_graph_paths_streaming(
            con, [str(gx_path), str(ga_path)], batch_size=3
        )
    finally:
        con.close()
    assert unres == 0
    assert exp_pairs == 7
    assert set(digests) == {"x86_64", "aarch64"}
    assert meta_g is not None and meta_g.portal_to_objects == {}
    assert pr_mod._peek_json_gz_host_archs(gx_path) == {"x86_64"}
    assert pr_mod._peek_json_gz_host_archs(ga_path) == {"aarch64"}
    with TouchDB.open(out_stream) as db:
        assert db.native_host_archs() == frozenset({"x86_64", "aarch64"})
        assert db.tests_touching_file("cpp/shared.h") == {
            "A100X-PyTorch-1/t1",
            "A100X-PyTorch-1/t2",
            "GH200-PyTorch-1/t3",
        }


def test_pep489_multiphase_py_mod_exec_extension_loader_and_unresolved_ctypes(
    tmp_path: Path,
) -> None:
    """Real PEP 489 `{Py_mod_create, Py_mod_exec}` and unresolved ctypes taint."""
    pkg_root = tmp_path / "repo"
    ext_dir = pkg_root / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_pep489_nb_ext",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static long compute_cuda_arch_helper(void) { return 90; }
        static PyObject* NbEngine_run(PyObject* s, PyObject* Py_UNUSED(a)) {
            (void)s; return PyLong_FromLong(77);
        }
        static PyMethodDef NbEngine_methods[] = {
            {"run", NbEngine_run, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static PyType_Slot NbEngine_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_methods, NbEngine_methods}, {0, NULL}
        };
        static PyType_Spec NbEngine_spec = {
            "tensorrt_llm._pep489_nb_ext.NbEngine", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT, NbEngine_slots
        };

        static PyObject* deferred_op(PyObject* Py_UNUSED(s), PyObject* args) {
            long x = 0; return PyArg_ParseTuple(args, "l", &x) ? PyLong_FromLong(x * 2) : NULL;
        }
        static PyMethodDef pep489_methods[] = {
            {"deferred_op", deferred_op, METH_VARARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static PyObject* pep489_mod_create(PyObject* spec, PyModuleDef* def) {
            (void)def; PyObject* name = PyObject_GetAttrString(spec, "name");
            if (!name) return NULL;
            PyObject* mod = PyModule_NewObject(name); Py_DECREF(name); return mod;
        }
        static int pep489_mod_exec(PyObject* mod) {
            PyObject* arch = PyLong_FromLong(compute_cuda_arch_helper());
            if (!arch || PyModule_AddObject(mod, "CUDA_ARCHITECTURES", arch) < 0) {
                Py_XDECREF(arch); return -1;
            }
            PyObject* eng_cls = PyType_FromSpec(&NbEngine_spec);
            if (!eng_cls || PyModule_AddObject(mod, "NbEngine", eng_cls) < 0) {
                Py_XDECREF(eng_cls); return -1;
            }
            return 0;
        }
        static PyModuleDef_Slot pep489_slots[] = {
            {Py_mod_create, (void*)pep489_mod_create},
            {Py_mod_exec, (void*)pep489_mod_exec},
            {0, NULL}
        };
        static struct PyModuleDef pep489_def = {
            PyModuleDef_HEAD_INIT, "_pep489_nb_ext", NULL, 0,
            pep489_methods, pep489_slots, NULL, NULL, NULL
        };
        PyMODINIT_FUNC PyInit__pep489_nb_ext(void) { return PyModuleDef_Init(&pep489_def); }
        """,
    )
    (ext_dir / "__init__.py").write_text("", encoding="utf-8")

    cov_dir = tmp_path / "cov"
    res = _run_isolated_python(
        """
        import ctypes, sys
        from pathlib import Path
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.pystart import PyStartTracker

        repo = Path(PAYLOAD["repo"])
        (repo / "tensorrt_llm" / "const_reader.py").write_text(
            "import tensorrt_llm._pep489_nb_ext as ext\\n"
            "def read_arch():\\n    return ext.CUDA_ARCHITECTURES\\n",
            "utf-8",
        )
        sys.path.insert(0, str(repo))

        tracker = PyStartTracker(
            [str(repo)], PAYLOAD["cov_dir"], stage="A100X-PyTorch-1", repository_root=str(repo)
        )
        assert tracker.start()
        try:
            tracker.switch_test_context("t_const_only")
            from tensorrt_llm import const_reader
            assert const_reader.read_arch() == 90
            tracker.record_outcome("t_const_only", "passed")

            tracker.switch_test_context("t_call_deferred")
            import tensorrt_llm._pep489_nb_ext as ext
            assert ext.deferred_op(6) == 12
            assert ext.NbEngine().run() == 77
            tracker.record_outcome("t_call_deferred", "passed")
            tracker.switch_test_context("")
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        tr_unres = PyStartTracker([str(repo)], str(repo / "cov_unres"), stage="S_UNRES")
        assert tr_unres.start()
        orig_sym_res = nr_mod._resolve_symbol_mapped_path
        nr_mod._resolve_symbol_mapped_path = lambda _addr: ("", "")
        try:
            tr_unres.switch_test_context("t_unres_call")
            assert ctypes.CDLL("libc.so.6")["getpid"]() > 0
            tr_unres.switch_test_context("")
        finally:
            nr_mod._resolve_symbol_mapped_path = orig_sym_res
            tr_unres.stop()

        emit({
            "leaf_path": leaf_path,
            "const_portals": portals_of(tracker, "t_const_only"),
            "deferred_portals": portals_of(tracker, "t_call_deferred"),
            "unres_taints": [list(t[1:]) for t in tr_unres._taints],
        })
        """,
        payload={"repo": str(pkg_root), "cov_dir": str(cov_dir)},
    )
    so_name = so_path.name
    assert res["const_portals"] == []
    assert res["deferred_portals"] == [
        f"portal:{so_name}:NbEngine.__init__",
        f"portal:{so_name}:NbEngine.run",
        f"portal:{so_name}:deferred_op",
    ]
    assert ["", "incomplete", "native_portal_flush_failed"] in res["unres_taints"]

    g = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp",
            "cpp/tensorrt_llm/nanobind/deferred_op.cpp",
        },
        object_files={
            "arch.o": {"cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"},
            "def.o": {"cpp/tensorrt_llm/nanobind/deferred_op.cpp"},
        },
        portal_to_objects={
            f"so_sym:{so_name}:deferred_op": {"def.o"},
            f"so_sym:{so_name}:NbEngine.run": {"def.o"},
            f"so_sym:{so_name}:NbEngine.__init__": {"def.o"},
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"},
    )
    out_db = tmp_path / "pep489_touchmap.sqlite"
    m_res = _invoke_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=[g])
    assert m_res.exit_code == 0, m_res.output
    with TouchDB.open(out_db) as db:
        assert db.native_dlopen_initializer_files() == frozenset(
            {"cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"}
        )
        assert db.tests_touching_file("cpp/tensorrt_llm/nanobind/deferred_op.cpp") == {
            "A100X-PyTorch-1/t_call_deferred"
        }

    # Polymorphic site-packages call-site with `co_names` (calling `len` first, then native C fn)
    ext_site = tmp_path / "site-packages" / "ext_poly_pkg"
    ext_site.mkdir(parents=True)
    (ext_site / "__init__.py").write_text(
        "def forward_with_names(fn, arg):\n    _ = len([1, 2])\n    return fn(arg)\n",
        encoding="utf-8",
    )
    poly_res = _run_isolated_python(
        """
        import importlib.util, sys
        sys.path.insert(0, PAYLOAD["site_root"])
        import ext_poly_pkg
        from cbts.coverage.collection.native_runtime import instrument_binding_module
        from cbts.coverage.collection.pystart import PyStartTracker

        spec = importlib.util.spec_from_file_location("tensorrt_llm._pep489_nb_ext", PAYLOAD["so_path"])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        instrument_binding_module(mod)

        tr = PyStartTracker([PAYLOAD["repo"]], PAYLOAD["cov_dir"], stage="S_POLY")
        assert tr.start()
        try:
            tr.switch_test_context("t_poly")
            assert ext_poly_pkg.forward_with_names(len, [1, 2, 3]) == 3
            assert ext_poly_pkg.forward_with_names(mod.deferred_op, 10) == 20
            tr.switch_test_context("")
        finally:
            tr.stop()
        emit({"portals": portals_of(tr, "t_poly")})
        """,
        payload={
            "site_root": str(tmp_path / "site-packages"),
            "so_path": str(so_path),
            "repo": str(pkg_root),
            "cov_dir": str(tmp_path / "poly_cov"),
        },
    )
    assert f"portal:{so_name}:deferred_op" in poly_res["portals"]
