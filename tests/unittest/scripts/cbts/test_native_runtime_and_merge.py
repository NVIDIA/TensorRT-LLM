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
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Sequence

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
import importlib.util as _importlib_util

from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.channel import ContextServer
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, build_cuda_preload_hook
from cbts.coverage.selection.touch_db import TouchDB

_HELPERS_SPEC = _importlib_util.spec_from_file_location(
    "_cbts_native_helpers_direct", Path(__file__).resolve().with_name("_native_helpers.py")
)
assert _HELPERS_SPEC is not None and _HELPERS_SPEC.loader is not None
_HELPERS_MOD = _importlib_util.module_from_spec(_HELPERS_SPEC)
_HELPERS_SPEC.loader.exec_module(_HELPERS_MOD)
_CBTS_OUTER_DIR = _HELPERS_MOD._CBTS_OUTER_DIR
_JSON_MARKER = _HELPERS_MOD._JSON_MARKER
_run_isolated_python = _HELPERS_MOD.run_isolated_python
_sanitized_child_env = _HELPERS_MOD._sanitized_child_env
cbts_ci_env_fixture = pytest.fixture(autouse=True)(_HELPERS_MOD.isolate_cbts_ci_env)

pytestmark = pytest.mark.cpu_only
_requires_sys_monitoring = pytest.mark.skipif(
    not hasattr(sys, "monitoring"), reason="requires Python 3.12+ sys.monitoring"
)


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
    with contextlib.suppress(FileNotFoundError):
        os.unlink(addr)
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
        with contextlib.suppress(OSError):
            os.unlink(addr)


def _short_sock_addr(tag: str = "rt") -> str:
    base = Path(tempfile.gettempdir()) / f"cbts-{os.getuid()}"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(base / f"{tag}-{os.getpid()}-{next(_SOCK_SEQ)}.sock")


@_requires_sys_monitoring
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


@_requires_sys_monitoring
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


@_requires_sys_monitoring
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
                a_hits = {q for (_, q) in tracker._data.get(ctx_a, set())}
                b_hits = {q for (_, q) in tracker._data.get(ctx_b, set())}
                exp_a = {f"portal:race.so:a_{round_idx}_{k}" for k in range(25)}
                assert exp_a <= a_hits, (round_idx, exp_a - a_hits)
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
            saved_map = portal_rows_by_test(tracker._saved_path)
            for r_i in range(30):
                exp_db_a = {f"portal:race.so:a_{r_i}_{k}" for k in range(25)}
                got_db_a = {
                    q
                    for tk, qs in saved_map.items()
                    if tk == f"race.py::test_A_{r_i}" or tk.endswith(f"/race.py::test_A_{r_i}")
                    for q in qs
                }
                assert exp_db_a <= got_db_a, (r_i, exp_db_a - got_db_a)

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
        announcer.join(timeout=5.0)


@_requires_sys_monitoring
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
        ["git", "-C", str(fake_repo), "-c", "commit.gpgsign=false", "commit", "-s", "-m", "init"],
    ):
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    expected_sha = subprocess.check_output(
        ["git", "-C", str(fake_repo), "rev-parse", "HEAD"], text=True, timeout=60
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


@_requires_sys_monitoring
@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
def test_fork_child_wrapped_portal_issues_roster_ticket_before_os_exit(tmp_path: Path) -> None:
    """Verify `fork` child calling wrapped Python portals issues a `.cbtsroster` ticket even on `os._exit`."""
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "__init__.py").write_text("", encoding="utf-8")
    cov_d = tmp_path / "fork_wrap_cov"
    cov_d.mkdir()

    out = _run_isolated_python(
        """
        import os
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        cov_d = Path(PAYLOAD["cov_dir"])
        tr = PyStartTracker([PAYLOAD["repo"]], str(cov_d), stage="A100X-PyTorch-1")
        assert tr.start()
        try:
            tr.switch_test_context("suite.py::test_fork_wrapped")
            pid = os.fork()
            if pid == 0:
                # Wrapped Python portals (`torch.ops.*`, descriptors, `ctypes`) call `portal_tracker.record(...)`
                # directly without triggering `record_c_call_event` or repo `PY_START`, then exit via `os._exit`.
                portal_tracker.record("torch_op:trtllm::fork_only_op")
                os._exit(0)
            _, st = os.waitpid(pid, 0)
            assert st == 0
            tr.save(final=True)
        finally:
            tr.stop()
        emit({"pending": sorted(p.name for p in cov_d.glob(".cbtsroster.*.pending")), "child_pid": pid})
        """,
        payload={"repo": str(repo), "cov_dir": str(cov_d)},
    )
    assert any(f".{out['child_pid']}." in nm for nm in out["pending"]), out


def test_build_torch_dispatch_hook_with_real_torch_ops(tmp_path: Path) -> None:
    """When real `torch` is installed, compile `_cbts_torch_dispatch.so` and capture `torch.ops` CPU calls."""
    import importlib.util
    import shutil

    if not (shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")):
        pytest.skip("C++20 compiler required")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch not installed in current test environment")

    real_so = tmp_path / "real_torch_ext" / "_cbts_torch_dispatch.so"
    real_res = _run_isolated_python(
        """
        import importlib.util
        import torch
        from cbts.coverage.collection.native_runtime import build_torch_dispatch_hook

        so_p = build_torch_dispatch_hook(PAYLOAD["real_so"])
        spec = importlib.util.spec_from_file_location("_cbts_torch_dispatch", so_p)
        assert spec and spec.loader
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        ext.install()
        ext.drain()

        @torch.library.custom_op("cbts_ut::probe_op", mutates_args=())
        def probe_op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @probe_op.register_fake
        def _probe_fake(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.ops.cbts_ut.probe_op(torch.empty(2, device="meta"))
        meta_drained = list(ext.drain())
        torch.ops.cbts_ut.probe_op(torch.ones(2))
        cpu_drained = list(ext.drain())
        race_drops = int(ext.consume_ctx_race_drops())
        emit({"meta": meta_drained, "cpu": cpu_drained, "drops": race_drops})
        """,
        payload={"real_so": str(real_so)},
    )
    assert real_res == {"meta": [], "cpu": ["cbts_ut::probe_op"], "drops": 0}


@_requires_sys_monitoring
def test_probe_group_write_rejection_weakset_context_run_and_idle_fork(tmp_path: Path) -> None:
    """Verify 0775 rejection, WeakSet GC, Context.run after ctx.get, and idle fork / final unnamed."""
    c_meta_dir = tmp_path / "c_meta_ext"
    _compile_py_ext(
        c_meta_dir,
        "_c_heap_meta",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static int meta_setattro(PyObject* o, PyObject* n, PyObject* v) {
            return PyType_Type.tp_setattro(o, n, v);
        }
        static PyType_Slot mslots[] = {
            {Py_tp_base, NULL},
            {Py_tp_setattro, (void*)meta_setattro},
            {0, NULL}
        };
        static PyType_Spec mspec = {
            "_c_heap_meta.CHeapMeta", sizeof(PyHeapTypeObject), 0,
            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, mslots
        };
        static PyMethodDef methods[] = {{NULL, NULL, 0, NULL}};
        static struct PyModuleDef mdef = {PyModuleDef_HEAD_INIT, "_c_heap_meta", NULL, -1, methods};
        PyMODINIT_FUNC PyInit__c_heap_meta(void) {
            mslots[0].pfunc = &PyType_Type;
            PyObject* m = PyModule_Create(&mdef);
            if (!m) return NULL;
            PyObject* t = PyType_FromSpec(&mspec);
            if (!t) { Py_DECREF(m); return NULL; }
            PyModule_AddObject(m, "CHeapMeta", t);
            return m;
        }
        """,
    )
    res = _run_isolated_python(
        """
        import contextvars, gc, math, os, sys, weakref
        from pathlib import Path
        from cbts.coverage.collection import native_runtime as nr
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.path.insert(0, PAYLOAD["c_meta_dir"])
        import _c_heap_meta

        tmp = Path(PAYLOAD["tmp"])
        gw_dir = tmp / "gw_cand"
        gw_dir.mkdir(mode=0o755)
        gw_so = gw_dir / "libcbts_cuda_hook.so"
        gw_so.write_bytes(b"untrusted")
        os.chmod(gw_so, 0o775)
        assert not nr._is_trusted_probe_entry(gw_so, expect_dir=False, allow_root=True)
        built_calls = []
        dst_so = tmp / "priv_out" / "libcbts_cuda_hook.so"
        def _fake_build(p: Path) -> Path:
            built_calls.append(str(p))
            p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            p.write_bytes(b"trusted")
            os.chmod(p, 0o755)
            return p
        nr._install_probe(dst_so, [gw_dir], _fake_build)
        assert len(built_calls) == 1 and dst_so.read_bytes() == b"trusted"

        nr._register_portal_callable(math.sin, "portal:libm.so:sin")
        ctx = contextvars.copy_context()
        saved_run = ctx.run
        nr.record_c_call_event(saved_run, math.sin)
        d1 = sorted(nr.portal_tracker.drain_with_flags()[0])
        nr.record_c_call_event(ctx.copy, None)
        nr.record_c_call_event(saved_run, math.sin)
        d2 = sorted(nr.portal_tracker.drain_with_flags()[0])

        refs = []
        for i in range(50):
            cls = type(f"TmpList_{i}", (list,), {})
            inst = cls()
            nr.record_c_call_event(inst.append, 1)
            refs.append(weakref.ref(cls))
            del cls, inst
        gc.collect()
        alive_refs = sum(1 for r in refs if r() is not None)

        cov_d = tmp / "fork_cov"
        cov_d.mkdir()
        src_d = tmp / "fork_src"
        src_d.mkdir()
        (src_d / "m.py").write_text("x = 1\\n")
        os.environ["CBTS_NATIVE_COLLECTION_FLAG"] = "0"
        tr = PyStartTracker(stage="S_IDLE", data_dir=str(cov_d), source_roots=[str(src_d)])
        tr.start()
        pid = os.fork()
        if pid == 0:
            tr._atexit_flush_final()
            os._exit(0)
        _, st = os.waitpid(pid, 0)
        assert st == 0
        fork_files = list(cov_d.glob("*.sqlite"))

        nr.portal_tracker._latched_drain_failures.clear()
        nr.portal_tracker.record("torch_op:trtllm::raced", expected_epoch=nr.portal_tracker._ctx_epoch + 99)
        py_raced = sorted(nr.portal_tracker.latched_drain_failures())
        nr.portal_tracker._latched_drain_failures.clear()
        from types import SimpleNamespace
        nr.portal_tracker._cpp_dispatch_ext = SimpleNamespace(
            drain=lambda _b=False: [],
            consume_ctx_race_drops=lambda: 1,
        )
        try:
            nr.portal_tracker.drain_with_flags()
            cpp_raced = sorted(nr.portal_tracker.latched_drain_failures())
        finally:
            nr.portal_tracker._cpp_dispatch_ext = None
        raced_taints = sorted(set(py_raced) & set(cpp_raced))

        class _DescTarget:
            def __get__(self, inst, owner=None):
                return 42

        class _DescHolder:
            attr_p = nr._PortalDescriptorProxy(_DescTarget(), "portal:libm.so:mid_drain", is_static=True)

        tr.stop()
        os.environ["CBTS_NATIVE_COLLECTION_FLAG"] = "1"
        os.environ.pop("CBTS_DISABLE_CUDA_HOOK", None)
        nr.portal_tracker._cuda_disabled_in_proc = False
        tr_sw = PyStartTracker(
            stage="S_SW", data_dir=str(tmp / "sw_cov"), source_roots=[str(src_d)], tool_id=4
        )
        assert tr_sw.start()
        cuda_fired = []
        orig_cuda_drain = nr.portal_tracker._cuda_drain_fn
        orig_cuda_res = nr.portal_tracker._cuda_resolved
        nr.portal_tracker._cuda_resolved = True

        def _fake_cuda_drain(_buf, _cap):
            if not cuda_fired:
                cuda_fired.append(1)
                _ = _DescHolder.attr_p
            return 0

        try:
            tr_sw.switch_test_context("t_old")
            nr.portal_tracker._cuda_drain_fn = _fake_cuda_drain
            tr_sw.switch_test_context("t_new")
            tr_sw.switch_test_context("")
            mid_out = portals_of(tr_sw, "t_old")
            leak_next = portals_of(tr_sw, "t_new")
        finally:
            nr.portal_tracker._cuda_drain_fn = orig_cuda_drain
            nr.portal_tracker._cuda_resolved = orig_cuda_res
            tr_sw.stop()

        class _StaticRejProp:
            def __get__(self, inst, owner=None):
                return 7
            def __set__(self, inst, val):
                raise ValueError("bad_static_val")

        class _ClsRej(metaclass=_c_heap_meta.CHeapMeta):
            prop = nr._PortalDescriptorProxy(_StaticRejProp(), "portal:libm.so:sprop", is_static=True)

        assert getattr(_c_heap_meta.CHeapMeta.__setattr__, "__objclass__", None) is _c_heap_meta.CHeapMeta
        nr._hook_meta_setattr(_c_heap_meta.CHeapMeta)
        setter_raised = False
        try:
            _ClsRej.prop = 99
        except ValueError:
            setter_raised = True
        desc_intact = isinstance(vars(_ClsRej).get("prop"), nr._PortalDescriptorProxy)

        class _PyMetaStrict(type):
            def __setattr__(cls, attr, val):
                if attr == "locked_attr":
                    raise TypeError("readonly_meta_attr")
                super().__setattr__(attr, val)

        class _PyClsStrict(metaclass=_PyMetaStrict):
            pass

        nr._hook_meta_setattr(_PyMetaStrict)
        py_meta_type_err = False
        try:
            _PyClsStrict.locked_attr = 1
        except TypeError:
            py_meta_type_err = True

        emit({
            "d1": d1,
            "d2": d2,
            "alive": alive_refs,
            "fork_files": len(fork_files),
            "raced_taints": raced_taints,
            "mid_out": sorted(mid_out),
            "leak_next": sorted(leak_next),
            "setter_ok": setter_raised and desc_intact and py_meta_type_err and "locked_attr" not in vars(_PyClsStrict),
        })
        """,
        payload={"tmp": str(tmp_path), "c_meta_dir": str(c_meta_dir)},
    )
    assert res == {
        "d1": ["portal:libm.so:sin"],
        "d2": ["portal:libm.so:sin"],
        "alive": 0,
        "fork_files": 0,
        "raced_taints": ["native_torch_context_race"],
        "mid_out": ["portal:libm.so:mid_drain"],
        "leak_next": [],
        "setter_ok": True,
    }
