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
"""End-to-end tests for 4-way runtime probes, CUDA Graph replay, and TouchDB file-v1 merge."""

from __future__ import annotations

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
from typing import Any, Mapping, Sequence

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
import cbts.coverage.collection.compact_db as compact_db_mod
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.channel import ChannelError, ContextServer, ContextSubscriber
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, build_cuda_preload_hook
from cbts.coverage.collection.pystart import PyStartTracker
from cbts.coverage.selection.touch_db import TouchDB

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CBTS_OUTER_DIR = _REPO_ROOT / "jenkins" / "scripts" / "cbts"
_CBTS_INJECTORS_DIR = _CBTS_OUTER_DIR / "cbts_injectors"
_SOCK_SEQ = itertools.count()
_JSON_MARKER = "__CBTS_CHILD_JSON__="


def _find_c_compiler() -> str:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler required")
    return cc


def _require_python_headers() -> tuple[str, str]:
    cc = _find_c_compiler()
    py_inc = sysconfig.get_paths().get("include", "")
    if not py_inc or not (Path(py_inc) / "Python.h").is_file():
        pytest.skip("C compiler and Python.h required")
    return cc, py_inc


def _sqlite_default_connect_supports_attach_uri() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.sqlite"
        dst = Path(td) / "dst.sqlite"
        con_s = sqlite3.connect(src)
        con_s.execute("CREATE TABLE t(x INT)")
        con_s.commit()
        con_s.close()
        con_d = sqlite3.connect(dst)
        try:
            con_d.execute("ATTACH DATABASE ? AS s", (compact_db_mod.read_only_uri(src),))
            con_d.execute("DETACH DATABASE s")
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            con_d.close()


_HOST_SQLITE_NEEDS_URI_FLAG = not _sqlite_default_connect_supports_attach_uri()


@pytest.fixture(autouse=True)
def _compat_sqlite_attach_uri_on_non_uri_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow `merge_databases` tests to run on host Python builds compiled with `SQLITE_USE_URI=0`."""
    if not _HOST_SQLITE_NEEDS_URI_FLAG:
        return
    real_connect = sqlite3.connect

    def _connect_with_uri(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("uri", True)
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(compact_db_mod.sqlite3, "connect", _connect_with_uri)


def _sanitized_child_env(
    *,
    extra_env: Mapping[str, str] | None = None,
    preload_libs: Sequence[str | Path] = (),
    include_injector: bool = False,
) -> dict[str, str]:
    """Build a clean child environment preserving `cbts` and unrelated `LD_PRELOAD` entries."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CBTS_")}

    raw_py_path = env.get("PYTHONPATH", "")
    kept_py: list[str] = []
    if include_injector:
        kept_py.append(str(_CBTS_INJECTORS_DIR))
    kept_py.append(str(_CBTS_OUTER_DIR))
    for entry in raw_py_path.split(os.pathsep):
        if not entry:
            continue
        norm = os.path.normpath(entry)
        if not include_injector and os.path.basename(norm) == "cbts_injectors":
            continue
        if norm not in kept_py:
            kept_py.append(norm)
    env["PYTHONPATH"] = os.pathsep.join(kept_py)

    raw_preload = env.get("LD_PRELOAD", "")
    unrelated_preloads = [
        item
        for tok in raw_preload.split(":")
        for item in tok.split()
        if item and "libcbts_cuda_hook" not in os.path.basename(item)
    ]
    merged_preloads = [str(p) for p in preload_libs if p] + unrelated_preloads
    if merged_preloads:
        env["LD_PRELOAD"] = ":".join(merged_preloads)
    else:
        env.pop("LD_PRELOAD", None)

    if extra_env:
        env.update(extra_env)
    return env


def _run_isolated_python(
    script: str,
    *,
    payload: Mapping[str, Any] | None = None,
    extra_env: Mapping[str, str] | None = None,
    preload_libs: Sequence[str | Path] = (),
    include_injector: bool = False,
    cwd: str | Path | None = None,
    python_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute `script` in a fresh Python interpreter and decode its `emit(...)` JSON dict."""
    env = _sanitized_child_env(
        extra_env=extra_env,
        preload_libs=preload_libs,
        include_injector=include_injector,
    )
    if payload is not None:
        env["TEST_PAYLOAD_JSON"] = json.dumps(payload)

    prelude = textwrap.dedent(
        f"""
        import json as _cbts_json
        import os as _cbts_os
        PAYLOAD = _cbts_json.loads(_cbts_os.environ.get("TEST_PAYLOAD_JSON", "{{}}"))
        def emit(data):
            print({_JSON_MARKER!r} + _cbts_json.dumps(data), flush=True)
        """
    )
    full_code = prelude + "\n" + textwrap.dedent(script)
    proc = subprocess.run(
        [sys.executable, *python_args, "-c", full_code],
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"Child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_JSON_MARKER):
            return json.loads(line[len(_JSON_MARKER) :])
    return {}


def _short_sock_addr(tag: str = "rt") -> str:
    base = Path(tempfile.gettempdir()) / f"cbts-{os.getuid()}"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(base / f"{tag}-{os.getpid()}-{next(_SOCK_SEQ)}.sock")


def test_four_way_runtime_probes_cuda_graph_replay_and_file_v1_merge(tmp_path: Path) -> None:
    cc = _find_c_compiler()

    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "py_mod.py").write_text(
        "def host_entry():\n    return 1\n", encoding="utf-8"
    )

    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    c_src = tmp_path / "custom_c.c"
    c_src.write_text("int c_api_compute(int x) { return x + 9; }\n", encoding="utf-8")
    repo_so = repo / "tensorrt_llm" / "libcustom_c.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(c_src), "-o", str(repo_so)], check=True)

    data_dir = tmp_path / "cov_data"
    child_res = _run_isolated_python(
        """
        import ctypes, operator, sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes,
            instrument_binding_module,
            patch_torch_classes_module,
            patch_torch_ops_module,
            portal_tracker,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        repo = Path(PAYLOAD["repo"])
        hook_lib = ctypes.CDLL(PAYLOAD["hook_so"])
        portal_tracker.bind_cuda_hook_lib(hook_lib)
        portal_tracker.drain()
        install_native_runtime_probes([str(repo)])

        fake_torch_ops = ModuleType("torch._ops")
        class OpOverload:
            def __init__(self, qname: str) -> None:
                self._qualified_op_name = qname
            def __call__(self, x: int) -> int:
                return x + 1
        class OpOverloadPacket(OpOverload):
            pass
        fake_torch_ops.OpOverload = OpOverload
        fake_torch_ops.OpOverloadPacket = OpOverloadPacket
        patch_torch_ops_module(fake_torch_ops)

        op_a = OpOverloadPacket("trtllm::op_a")
        op_b = OpOverload("trtllm::op_b")
        aten_add = OpOverload("aten::add")

        fake_torch_classes = ModuleType("torch._classes")
        class EngineBind:
            def step(self) -> int:
                return 5
        class _Classes:
            name = "trtllm"
            def __getattr__(self, attr: str):
                if attr == "EngineBind":
                    return EngineBind
                raise AttributeError(attr)
        fake_torch_classes._Classes = _Classes
        patch_torch_classes_module(fake_torch_classes)
        classes_ns = _Classes()

        nb_mod = ModuleType("tensorrt_llm.bindings.executor")
        nb_mod.__file__ = str(repo / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so")
        class ExecutorConfig:
            def __init__(self, max_bs: int) -> None:
                self._max_bs = max_bs
            @property
            def max_batch_size(self) -> int:
                return self._max_bs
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
            graph_ptr = ctypes.c_void_p(0x2002)
            graph_exec_ptr = ctypes.c_void_p(0x3003)
            hook_lib.cbts_cuda_simulate_stream_begin_capture(stream_ptr)
            hook_lib.cbts_cuda_simulate_launch(b"moe_gemm_kernel", stream_ptr)
            hook_lib.cbts_cuda_simulate_stream_end_capture(stream_ptr, graph_ptr)
            hook_lib.cbts_cuda_simulate_graph_instantiate(graph_exec_ptr, graph_ptr)
            tracker.record_outcome("unittest/test_ops.py::test_capture_and_op_a", "passed")

            tracker.switch_test_context("unittest/test_ops.py::test_replay_and_portals")
            ns_holder = type("Holder", (), {"fn": op_b})()
            operator.attrgetter("fn")(ns_holder)(20)
            eng = classes_ns.EngineBind()
            assert eng.step() == 5
            cfg = nb_mod.ExecutorConfig(8)
            assert cfg.max_batch_size == 8
            c_lib = ctypes.CDLL(PAYLOAD["repo_so"])
            c_fn = getattr(c_lib, "c_" + "api_compute")
            assert c_fn(3) == 12
            hook_lib.cbts_cuda_simulate_graph_launch(graph_exec_ptr)
            tracker.record_outcome("unittest/test_ops.py::test_replay_and_portals", "passed")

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

    graph = NativeBuildGraph(
        known_files={
            "cpp/tensorrt_llm/thop/op_a.cpp",
            "cpp/tensorrt_llm/thop/op_b.cpp",
            "cpp/tensorrt_llm/kernels/moe_gemm.cu",
            "cpp/tensorrt_llm/runtime/engine_bind.cpp",
            "cpp/tensorrt_llm/nanobind/executor_bindings.cpp",
            "cpp/tensorrt_llm/common/custom_c.c",
        },
        object_files={
            "op_a.o": {"cpp/tensorrt_llm/thop/op_a.cpp"},
            "op_b.o": {"cpp/tensorrt_llm/thop/op_b.cpp"},
            "moe.o": {"cpp/tensorrt_llm/kernels/moe_gemm.cu"},
            "eng.o": {"cpp/tensorrt_llm/runtime/engine_bind.cpp"},
            "nb_exec.o": {"cpp/tensorrt_llm/nanobind/executor_bindings.cpp"},
            "custom_c.o": {"cpp/tensorrt_llm/common/custom_c.c"},
        },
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
    graph_gz = tmp_path / "native_build_graph.json.gz"
    graph.save_json_gz(graph_gz)
    out_sqlite = tmp_path / "cbts_touchmap.sqlite"

    res = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(data_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_sqlite),
            "--native-build-graph",
            str(graph_gz),
        ],
    )
    assert res.exit_code == 0, res.output

    t1 = "L0_GPU/unittest/test_ops.py::test_capture_and_op_a"
    t2 = "L0_GPU/unittest/test_ops.py::test_replay_and_portals"
    with TouchDB.open(out_sqlite) as db:
        assert db.has_native_file_v1()
        assert db.known_native_files() == frozenset(graph.known_files)
        assert db.native_dlopen_initializer_files() == frozenset(
            {"cpp/tensorrt_llm/common/custom_c.c"}
        )
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_a.cpp") == {t1}
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_b.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/moe_gemm.cu") == {t1, t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/runtime/engine_bind.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/nanobind/executor_bindings.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/common/custom_c.c") == {t2}
        assert db.native_covered_stage_families() == frozenset({"L0_GPU"})


def test_instrumented_host_pytest_isolation_preserves_parent_and_unrelated_preload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#07: Running under an already-instrumented parent interpreter (ID 4 taken) succeeds cleanly."""
    cc = _find_c_compiler()
    unrelated_c = tmp_path / "unrelated.c"
    unrelated_so = tmp_path / "libunrelated_keep.so"
    unrelated_c.write_text("int unrelated_probe_marker(void) { return 77; }\n", encoding="utf-8")
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", str(unrelated_c), "-o", str(unrelated_so)], check=True
    )
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")

    parent_src = tmp_path / "parent_src"
    parent_src.mkdir()
    (parent_src / "host_mod.py").write_text("def parent_fn():\n    return 42\n", encoding="utf-8")
    parent_cov = tmp_path / "parent_cov"
    parent_cov.mkdir()

    # Occupy default tool_id=4 in a dedicated outer process and run an inner probe subprocess.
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
        outer_tracker = PyStartTracker([str(parent_src)], PAYLOAD["parent_cov"], stage="OUTER", tool_id=4)
        assert outer_tracker.start()
        try:
            outer_tracker.switch_test_context("outer::test_host")
            portal_tracker.record("portal:outer_only.so:keep_me")
            assert host_mod.parent_fn() == 42

            # Simulate outer CBTS env + combined LD_PRELOAD before spawning isolated child check
            os.environ["CBTS_COVERAGE_CONFIG"] = "/nonexistent/.coveragerc"
            os.environ["CBTS_TEST_ID"] = "outer::test_host"
            os.environ["LD_PRELOAD"] = f"{PAYLOAD['hook_so']}:{PAYLOAD['unrelated_so']}"

            from tests.unittest.scripts.cbts.test_native_runtime_and_merge import _run_isolated_python
            inner_res = _run_isolated_python(
                '''
                import ctypes, os
                from cbts.coverage.collection.pystart import PyStartTracker
                src = PAYLOAD["inner_src"]
                os.makedirs(src, exist_ok=True)
                tr = PyStartTracker([src], PAYLOAD["inner_cov"], stage="INNER", tool_id=4)
                started = tr.start()
                tr.stop()
                # Unrelated LD_PRELOAD library must still be mapped in child, while CBTS vars are stripped!
                unrel_sym = ctypes.CDLL(None).unrelated_probe_marker()
                emit({
                    "started_id4": started,
                    "ld_preload": os.environ.get("LD_PRELOAD", ""),
                    "cbts_keys": [k for k in os.environ if k.startswith("CBTS_") and k != "CBTS_NATIVE_SPOOL_DIR"],
                    "unrel_sym": unrel_sym,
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
    assert outer["inner"]["cbts_keys"] == []
    assert outer["inner"]["unrel_sym"] == 77
    assert "libcbts_cuda_hook" not in outer["inner"]["ld_preload"]
    assert str(unrelated_so) in outer["inner"]["ld_preload"]
    assert [NATIVE_PORTAL_SENTINEL, "portal:outer_only.so:keep_me"] in outer["outer_hits"]


def test_pystart_report_fuses_x86_and_sbsa_graphs_with_stage_arch_expansion(tmp_path: Path) -> None:
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    write_leaf_database(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd_op")}},
        outcomes={"t.py::test_simd": "passed"},
    )
    write_leaf_database(
        str(cov_dir / ".cbtscov.gh200.sqlite"),
        stage="GH200-PyTorch-1",
        process_uid="gh200/p1",
        touches={"t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd_op")}},
        outcomes={"t.py::test_simd": "passed"},
    )
    write_leaf_database(
        str(cov_dir / ".cbtscov.b200_py_only.sqlite"),
        stage="DGX_B200-PyTorch-1",
        process_uid="b200/p1",
        touches={"t.py::test_py": {("tensorrt_llm/mod.py", "fn")}},
        outcomes={"t.py::test_py": "passed"},
    )

    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/thop/simd.cpp", "cpp/include/x86_avx.h"},
        object_files={"simd.o": {"cpp/tensorrt_llm/thop/simd.cpp", "cpp/include/x86_avx.h"}},
        portal_to_objects={"op_name:trtllm::simd_op": {"simd.o"}},
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/tensorrt_llm/thop/simd.cpp", "cpp/include/arm_neon.h"},
        object_files={"simd.o": {"cpp/tensorrt_llm/thop/simd.cpp", "cpp/include/arm_neon.h"}},
        portal_to_objects={"op_name:trtllm::simd_op": {"simd.o"}},
    )
    gx_path = tmp_path / "native_build_graph_x86_64.json.gz"
    ga_path = tmp_path / "native_build_graph_aarch64.json.gz"
    g_x86.save_json_gz(gx_path)
    g_arm.save_json_gz(ga_path)

    out_db = tmp_path / "fused_touchmap.sqlite"
    res = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_db),
            "--native-build-graph",
            str(gx_path),
            "--native-build-graph",
            str(ga_path),
        ],
    )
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
    """Verify `cuGetProcAddress_v2` interception (`cudart_static`) + pure-C++ child exit spooling."""
    cc = _find_c_compiler()
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")

    mock_cuda_c = tmp_path / "mock_cuda.c"
    mock_cuda_so = tmp_path / "libcuda_mock.so"
    mock_cuda_c.write_text(
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "static int internal_cuFuncGetName(const char** out, void* f) {\n"
        "    *out = (const char*)f;\n"
        "    return 0;\n"
        "}\n"
        "static int internal_cuLaunchKernel(\n"
        "    void* f, unsigned gx, unsigned gy, unsigned gz,\n"
        "    unsigned bx, unsigned by, unsigned bz, unsigned smem,\n"
        "    void* stream, void** params, void** extra\n"
        ") {\n"
        "    (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;\n"
        "    (void)smem; (void)stream; (void)params; (void)extra;\n"
        "    return 0;\n"
        "}\n"
        '__attribute__((visibility("default")))\n'
        "int cuGetProcAddress_v2(const char* sym, void** pfn, int ver, uint64_t flags, void* st) {\n"
        "    (void)ver; (void)flags; (void)st;\n"
        '    if (strcmp(sym, "cuFuncGetName") == 0) { *pfn = (void*)&internal_cuFuncGetName; return 0; }\n'
        '    if (strcmp(sym, "cuLaunchKernel") == 0) { *pfn = (void*)&internal_cuLaunchKernel; return 0; }\n'
        "    return 1;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", str(mock_cuda_c), "-o", str(mock_cuda_so)],
        check=True,
    )

    child_c = tmp_path / "pure_cpp_gtest_child.c"
    child_bin = tmp_path / "pure_cpp_gtest_child"
    child_c.write_text(
        "#include <stdint.h>\n"
        "extern int cuGetProcAddress_v2(const char*, void**, int, uint64_t, void*);\n"
        "typedef int (*launch_fn)(void*, unsigned, unsigned, unsigned,\n"
        "    unsigned, unsigned, unsigned, unsigned, void*, void**, void**);\n"
        "int main(void) {\n"
        "    void* p_name = 0;\n"
        "    void* p_launch = 0;\n"
        '    cuGetProcAddress_v2("cuFuncGetName", &p_name, 13000, 0, 0);\n'
        '    if (cuGetProcAddress_v2("cuLaunchKernel", &p_launch, 13000, 0, 0) != 0 || !p_launch) return 2;\n'
        '    return ((launch_fn)p_launch)((void*)"_Z21cudart_static_cubin_kPf", 1, 1, 1, 32, 1, 1, 0, 0, 0, 0);\n'
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            str(child_c),
            str(mock_cuda_so),
            f"-Wl,-rpath,{tmp_path}",
            "-o",
            str(child_bin),
        ],
        check=True,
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
    subprocess.run([str(child_bin)], check=True, env=env)

    spools = list(cov_dir.glob(".cbtsnative.*.spool"))
    assert len(spools) == 1

    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"},
        object_files={"cubin:fmha": {"cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"}},
        portal_to_objects={"cuda_kernel:cudart_static_cubin_k": {"cubin:fmha"}},
    )
    gpath = tmp_path / "graph.json.gz"
    graph.save_json_gz(gpath)
    out_db = tmp_path / "merged.sqlite"

    res = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(cov_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_db),
            "--native-build-graph",
            str(gpath),
        ],
    )
    assert res.exit_code == 0, res.output
    with TouchDB.open(out_db) as db:
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst") == {
            "DGX_H100-PyTorch-1/cpp/test_unit_tests.py::test_cubin"
        }


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python 3.12+ sys.monitoring")
def test_immutable_c_extension_type_and_callable_instance_across_contexts(tmp_path: Path) -> None:
    """#54: Verify immutable C-extension `__init__`, retained instance `__call__`, and Python override guard."""
    res = _run_isolated_python(
        """
        import sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            instrument_binding_module,
        )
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
                def make_default() -> int:
                    return 7

        fake_bindings.executor = sub_mod
        fake_bindings.OuterBind = OuterBind
        fake_bindings.ImmutableConn = sqlite3.Connection
        instrument_binding_module(fake_bindings)
        # Native `__call__` descriptor must be registered without replacing it on the class!
        assert vars(sqlite3.Connection)["__call__"] is orig_conn_call

        class PyOverrideCallable(sqlite3.Connection):
            def __call__(self, other_conn):
                return 99

        root = Path(PAYLOAD["tmp"])
        src_dir = root / "src" / "tensorrt_llm"
        src_dir.mkdir(parents=True)
        cov_dir = root / "cov"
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
            stmt = conn("SELECT 1")
            assert stmt is not None

            tracker.switch_test_context("t_py_override_with_conn_arg")
            assert py_over(conn) == 99

            tracker.switch_test_context("t_imm_prop_only")
            _ = conn.in_transaction
            conn.close()
            py_over.close()
            tracker.switch_test_context(None)
        finally:
            tracker.stop()

        def portals_for(ctx):
            return sorted(
                qual for (fpath, qual) in tracker._data.get(ctx, set())
                if fpath == NATIVE_PORTAL_SENTINEL
            )

        emit({
            "construct": portals_for("t_construct"),
            "call_retained": portals_for("t_call_retained"),
            "py_override": portals_for("t_py_override_with_conn_arg"),
            "prop_only": portals_for("t_imm_prop_only"),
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

    # Python override `__call__` invoked with `conn` as `arg0` must emit NO base/call native portal!
    non_sticky_override = [p for p in res["py_override"] if not p.endswith(":<dlopen>")]
    assert non_sticky_override == []
    assert f"portal:{so_base}:<dlopen>" in res["prop_only"]


def test_ctypes_non_mutating_abi_and_cuda_graph_update_and_overflow_taint(tmp_path: Path) -> None:
    """#07 & #56: Preload fixture hook before `cudaGraphExecUpdate` mock, assert mock call & ABI."""
    cc = _find_c_compiler()

    src_root = tmp_path / "repo_root" / "tensorrt_llm"
    src_root.mkdir(parents=True)
    c_src = tmp_path / "ptr64.c"
    c_so = src_root / "libptr64.so"
    c_src.write_text(
        "#include <stdint.h>\nuint64_t get_high_ptr(void) { return 0x7FFFDEADBEEF1234ULL; }\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], check=True
    )

    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    mock_cudart_c = tmp_path / "mock_cudart.c"
    mock_cudart_so = tmp_path / "libmock_cudart.so"
    mock_cudart_c.write_text(
        "static int g_graph_update_calls = 0;\n"
        '__attribute__((visibility("default")))\n'
        "int cudaGraphExecUpdate(void* ge, void* g, void* err_node, void* upd_res) {\n"
        "    (void)ge; (void)g; (void)err_node; (void)upd_res;\n"
        "    g_graph_update_calls += 1;\n"
        "    return 0;\n"
        "}\n"
        '__attribute__((visibility("default")))\n'
        "int mock_get_graph_update_calls(void) {\n"
        "    return g_graph_update_calls;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", str(mock_cudart_c), "-o", str(mock_cudart_so)],
        check=True,
    )

    res = _run_isolated_python(
        """
        import ctypes
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            portal_tracker,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        root = Path(PAYLOAD["repo_root"])
        cov_dir = Path(PAYLOAD["cov_dir"])
        tracker = PyStartTracker([str(root)], str(cov_dir), stage="S_ABI")
        assert tracker.start()
        errcheck_calls = []
        def my_errcheck(result, func, arguments):
            errcheck_calls.append(result)
            return result

        try:
            tracker.switch_test_context("t_ptr64")
            lib = ctypes.CDLL(PAYLOAD["c_so"])
            fn = lib["get_high_ptr"]
            fn.restype = ctypes.c_uint64
            fn.errcheck = my_errcheck
            assert fn.errcheck is my_errcheck
            assert fn() == 0x7FFFDEADBEEF1234
            assert errcheck_calls == [0x7FFFDEADBEEF1234]
            assert ctypes.cast(fn, ctypes.c_void_p).value is not None

            tracker.switch_test_context("t_graph_upd")
            proc = ctypes.CDLL(None)
            g_a = ctypes.c_void_p(0xA001)
            g_b = ctypes.c_void_p(0xA002)
            ge = ctypes.c_void_p(0xA003)
            proc.cbts_cuda_simulate_graph_add_kernel_node(g_a, b"kern_old")
            proc.cbts_cuda_simulate_graph_instantiate(ge, g_a)
            proc.cbts_cuda_simulate_graph_add_kernel_node(g_b, b"kern_updated")
            upd_rc = proc.cudaGraphExecUpdate(ge, g_b, ctypes.c_void_p(0), ctypes.c_void_p(0))
            mock_calls = proc.mock_get_graph_update_calls()
            assert upd_rc == 0
            assert mock_calls == 1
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

            proc.cbts_cuda_simulate_launch(("z" * 1200).encode(), ctypes.c_void_p(0))
            _ov_hits, had_ov = portal_tracker.drain_with_status()
        finally:
            tracker.stop()

        def portals(ctx):
            return sorted(
                q for (f, q) in tracker._data.get(ctx, set()) if f == NATIVE_PORTAL_SENTINEL
            )

        emit({
            "ptr64": portals("t_ptr64"),
            "graph_upd": portals("t_graph_upd"),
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
    """#07, #19, #54: Heap types (`Py_tp_call` + non-`BASETYPE`), Mock & bound-enum safety."""
    cc, py_inc = _require_python_headers()

    ext_dir = tmp_path / "tensorrt_llm"
    ext_dir.mkdir()
    c_file = tmp_path / "_cbts_fake_pybind.c"
    so_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = ext_dir / f"_cbts_fake_pybind{so_suffix}"

    c_file.write_text(
        """
#define PY_SSIZE_T_CLEAN
#include <Python.h>

typedef struct {
    PyObject_HEAD
    long val;
} HeapReqObject;

static int HeapReq_init(HeapReqObject* self, PyObject* args, PyObject* kwds) {
    (void)kwds;
    long v = 7;
    if (!PyArg_ParseTuple(args, "|l", &v)) return -1;
    self->val = v;
    return 0;
}

static PyObject* HeapReq_call(HeapReqObject* self, PyObject* args, PyObject* kwds) {
    (void)kwds;
    long delta = 0;
    if (!PyArg_ParseTuple(args, "l", &delta)) return NULL;
    return PyLong_FromLong(self->val + delta);
}

static PyObject* HeapReq_compute(HeapReqObject* self, PyObject* args) {
    long x = 0;
    if (!PyArg_ParseTuple(args, "l", &x)) return NULL;
    return PyLong_FromLong(self->val + x);
}

static PyObject* HeapReq_static_ping(PyObject* Py_UNUSED(null_self), PyObject* args) {
    long x = 0;
    if (!PyArg_ParseTuple(args, "l", &x)) return NULL;
    return PyLong_FromLong(x * 10);
}

static PyObject* HeapReq_get_val(HeapReqObject* self, void* Py_UNUSED(closure)) {
    return PyLong_FromLong(self->val);
}

static PyMethodDef HeapReq_methods[] = {
    {"compute", (PyCFunction)HeapReq_compute, METH_VARARGS, NULL},
    {"static_ping", (PyCFunction)HeapReq_static_ping, METH_STATIC | METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef HeapReq_getset[] = {
    {"val", (getter)HeapReq_get_val, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyType_Slot HeapReq_slots[] = {
    {Py_tp_new, (void*)PyType_GenericNew},
    {Py_tp_init, (void*)HeapReq_init},
    {Py_tp_call, (void*)HeapReq_call},
    {Py_tp_methods, HeapReq_methods},
    {Py_tp_getset, HeapReq_getset},
    {0, NULL}
};

static PyType_Spec HeapReq_spec = {
    .name = "tensorrt_llm._cbts_fake_pybind.LlmRequestLike",
    .basicsize = sizeof(HeapReqObject),
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = HeapReq_slots,
};

static PyObject* BaseAgent_transfer(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(args)) {
    return PyLong_FromLong(99);
}

static PyMethodDef BaseAgent_methods[] = {
    {"transfer", BaseAgent_transfer, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot BaseAgent_slots[] = {
    {Py_tp_new, (void*)PyType_GenericNew},
    {Py_tp_methods, BaseAgent_methods},
    {0, NULL}
};

static PyType_Spec BaseAgent_spec = {
    .name = "tensorrt_llm._cbts_fake_pybind.BaseAgentLike",
    .basicsize = sizeof(PyObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .slots = BaseAgent_slots,
};

static PyObject* mod_free_op(PyObject* Py_UNUSED(self), PyObject* args) {
    long v = 0;
    if (!PyArg_ParseTuple(args, "l", &v)) return NULL;
    return PyLong_FromLong(v + 100);
}

static PyMethodDef Mod_methods[] = {
    {"free_op", mod_free_op, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mod_def = {
    PyModuleDef_HEAD_INIT,
    "_cbts_fake_pybind",
    NULL,
    -1,
    Mod_methods
};

PyMODINIT_FUNC PyInit__cbts_fake_pybind(void) {
    PyObject* m = PyModule_Create(&mod_def);
    if (!m) return NULL;
    PyObject* req_t = PyType_FromSpec(&HeapReq_spec);
    if (!req_t) { Py_DECREF(m); return NULL; }
    PyModule_AddObject(m, "LlmRequestLike", req_t);

    PyObject* base_t = PyType_FromSpec(&BaseAgent_spec);
    if (!base_t) { Py_DECREF(m); return NULL; }
    PyModule_AddObject(m, "BaseAgentLike", base_t);
    return m;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", f"-I{py_inc}", str(c_file), "-o", str(so_path)],
        check=True,
    )

    res = _run_isolated_python(
        """
        import enum, importlib.util, sqlite3
        from pathlib import Path
        from unittest.mock import Mock
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            instrument_binding_module,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        so_path = Path(PAYLOAD["so_path"])
        spec = importlib.util.spec_from_file_location("tensorrt_llm._cbts_fake_pybind", so_path)
        ext_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext_mod)

        # Attach enums BEFORE the very first scan so both are registered on initial pass (#07/#19)
        class _StaticEnumDescr:
            def __init__(self, value: int) -> None:
                self._value = value
            def __get__(self, inst: object, owner: object = None) -> int:
                return self._value

        class EnumLike:
            __module__ = "tensorrt_llm._cbts_fake_pybind"
            HALF = _StaticEnumDescr(2)

        class BoundIntEnum(enum.IntEnum):
            __module__ = "tensorrt_llm._cbts_fake_pybind"
            FAST = 5

        ext_mod.EnumLike = EnumLike
        ext_mod.BoundIntEnum = BoundIntEnum

        orig_free_op = ext_mod.free_op
        orig_new = ext_mod.LlmRequestLike.__dict__["__new__"]
        orig_tp_call = ext_mod.LlmRequestLike.__dict__["__call__"]

        instrument_binding_module(ext_mod)

        assert BoundIntEnum in nr_mod._REGISTERED_PORTAL_TYPES
        assert object not in nr_mod._REGISTERED_PORTAL_TYPES
        assert int not in nr_mod._REGISTERED_PORTAL_TYPES
        assert ext_mod.free_op is orig_free_op
        assert ext_mod.LlmRequestLike.__dict__["__new__"] is orig_new
        assert ext_mod.LlmRequestLike.__dict__["__call__"] is orig_tp_call
        assert ext_mod.EnumLike.HALF == 2

        class PySubAgent(ext_mod.BaseAgentLike):
            pass

        cov_dir = Path(PAYLOAD["cov_dir"])
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], str(cov_dir), stage="S_HEAP")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_heap")
            req = ext_mod.LlmRequestLike(12)
            assert req.compute(8) == 20
            assert ext_mod.LlmRequestLike.static_ping(3) == 30
            assert req.static_ping(4) == 40
            sub = PySubAgent()
            assert sub.transfer() == 99
            assert ext_mod.free_op(5) == 105

            tracker.switch_test_context("t_retained_tp_call")
            assert req(5) == 17

            # #19: Unspecced Mock called with bound instance + unbound & saved bound `int.bit_length`
            tracker.switch_test_context("t_mock_and_enum_bitlen")
            unspecced_mock = Mock()
            unspecced_mock(req)
            enum_val = ext_mod.BoundIntEnum.FAST
            assert int.bit_length(enum_val) == 3
            saved_bound_bit_length = enum_val.bit_length
            assert saved_bound_bit_length() == 3
            first_save = tracker.save(final=False)
            assert first_save is not None

            tracker.switch_test_context("t_getset_only")
            # Class inspection of instance getset descriptor must NOT emit a portal (#57)
            assert ext_mod.LlmRequestLike.val is not None
            tracker.switch_test_context("t_getset_read")
            assert req.val == 12
            tracker.switch_test_context("")
            final_db = tracker.save(final=True)
        finally:
            tracker.stop()

        with sqlite3.connect(final_db) as con:
            db_rows = con.execute(
                "SELECT test, qualname FROM touch_rows WHERE file = ?",
                (NATIVE_PORTAL_SENTINEL,),
            ).fetchall()
        by_test = {}
        for tname, qname in db_rows:
            by_test.setdefault(tname, []).append(qname)
        emit({"by_test": {k: sorted(v) for k, v in by_test.items()}})
        """,
        payload={
            "so_path": str(so_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    so_name = so_path.name
    by_test = res["by_test"]
    assert f"portal:{so_name}:LlmRequestLike.__init__" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:LlmRequestLike.compute" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:LlmRequestLike.static_ping" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:BaseAgentLike.__init__" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:BaseAgentLike.transfer" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:free_op" in by_test["S_HEAP/t_heap"]

    assert by_test["S_HEAP/t_retained_tp_call"] == [f"portal:{so_name}:LlmRequestLike.__call__"]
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
    """#06: Serialize drain/switch/save, reject non-str hits, and preserve parent channel across fork."""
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
            from cbts.coverage.collection.native_runtime import (
                NATIVE_PORTAL_SENTINEL,
                portal_tracker,
            )
            import sitecustomize

            portal_tracker.drain()
            portal_tracker.record("")
            portal_tracker.record(None)
            portal_tracker.record(12345)
            assert portal_tracker.drain() == set()

            tracker = sitecustomize._tracker
            for round_idx in range(30):
                ctx_a = f"race.py::test_A_{round_idx}"
                ctx_b = f"race.py::test_B_{round_idx}"
                tracker.switch_test_context(ctx_a)
                done_a = threading.Event()
                def writer_a():
                    for k in range(25):
                        portal_tracker.record(f"portal:race.so:a_{round_idx}_{k}")
                    done_a.set()
                tw = threading.Thread(target=writer_a)
                ts = threading.Thread(target=lambda: tracker.save(final=False))
                tw.start()
                ts.start()
                tw.join()
                done_a.wait()
                tracker.switch_test_context(ctx_b)
                ts.join()
                b_hits = {q for (_, q) in tracker._data.get(ctx_b, set())}
                assert not any(f"a_{round_idx}_" in h for h in b_hits), b_hits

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
                "b_portals": sorted(
                    q for (f, q) in tracker._data.get("suite.py::test_B_after_fork", set())
                    if f == NATIVE_PORTAL_SENTINEL
                ),
            })
            """,
            payload={"fork_done_flag": str(fork_done_flag)},
            include_injector=True,
            extra_env=_make_bootstrap_rc_env(tmp_path, sock_addr),
        )
        announcer.join(timeout=5.0)
        assert res["final_ctx"] == "suite.py::test_B_after_fork"
        assert res["b_portals"] == ["portal:after_fork.so:fn_b"]
        assert server.taints == []
    finally:
        server.close(drain_timeout=1.0)


def test_switch_context_scan_fault_isolation_and_weak_module_rescan(tmp_path: Path) -> None:
    """#11 & #52: Guard scan vs restart_events separately; weakref module cache handles GC + Path."""
    res = _run_isolated_python(
        """
        import gc, sys, weakref
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            instrument_binding_module,
            scan_loaded_native_modules,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        root = Path(PAYLOAD["tmp"])
        src_root = root / "tensorrt_llm"
        src_root.mkdir(parents=True)
        (src_root / "__init__.py").write_text("", encoding="utf-8")
        py_file = src_root / "tracked_mod.py"
        py_file.write_text("def same_py_fn():\\n    return 11\\n", encoding="utf-8")
        sys.path.insert(0, str(root))
        from tensorrt_llm import tracked_mod

        class BrokenLazyModule(ModuleType):
            def __getattr__(self, attr):
                if attr == "__file__":
                    raise RuntimeError("lazy import exploded")
                raise AttributeError(attr)

        class PathNonModule:
            __file__ = Path("/tmp/non_module_with_path.so")

        class NamelessNonModule:
            pass

        # #52: non-module passed directly returns immediately
        instrument_binding_module(NamelessNonModule())  # type: ignore[arg-type]

        visit_counter = [0]
        class CountingDictMod(ModuleType):
            pass

        mod1 = ModuleType("tensorrt_llm.bindings.replaceable")
        mod1.__file__ = str(src_root / "rep.so")
        def export_fn():
            visit_counter[0] += 1
            return 1
        mod1.export_fn = export_fn
        w_mod1 = weakref.ref(mod1)
        sys.modules["tensorrt_llm.bindings.replaceable"] = mod1

        scan_loaded_native_modules()
        wrapped_once = mod1.export_fn
        scan_loaded_native_modules()
        assert mod1.export_fn is wrapped_once
        assert nr_mod._INSTRUMENTED_MODULES.get(id(mod1)) is mod1

        del wrapped_once
        sys.modules.pop("tensorrt_llm.bindings.replaceable", None)
        del mod1
        gc.collect()
        assert w_mod1() is None

        # Inject broken & Path non-modules ahead of replacement module under the same binding key!
        sys.modules["000_path_non_mod"] = PathNonModule()  # type: ignore[assignment]
        sys.modules["tensorrt_llm.bindings.000_nameless"] = NamelessNonModule()  # type: ignore[assignment]
        sys.modules["001_broken_lazy"] = BrokenLazyModule("001_broken_lazy")

        mod2 = ModuleType("tensorrt_llm.bindings.replaceable")
        mod2.__file__ = str(src_root / "rep.so")
        mod2.export_fn = lambda: 1
        sys.modules["tensorrt_llm.bindings.replaceable"] = mod2

        tracker = PyStartTracker([str(root)], str(root / "cov"), stage="S_SCAN", repository_root=str(root))
        assert tracker.start()
        try:
            tracker.switch_test_context("t_side_1")
            assert tracked_mod.same_py_fn() == 11

            # Force `scan_loaded_native_modules` itself to raise on switch to verify `#11`
            orig_scan = sys.modules["cbts.coverage.collection.pystart"].scan_loaded_native_modules
            def raising_scan():
                orig_scan()
                raise RuntimeError("simulated scan crash")
            sys.modules["cbts.coverage.collection.pystart"].scan_loaded_native_modules = raising_scan
            try:
                tracker.switch_test_context("t_side_2")
            finally:
                sys.modules["cbts.coverage.collection.pystart"].scan_loaded_native_modules = orig_scan

            assert tracked_mod.same_py_fn() == 11
            assert mod2.export_fn() == 1
            tracker.switch_test_context("")
        finally:
            tracker.stop()

        s1_quals = sorted(q for (_f, q) in tracker._data.get("t_side_1", set()))
        s2_quals = sorted(q for (_f, q) in tracker._data.get("t_side_2", set()))
        emit({"s1": s1_quals, "s2": s2_quals})
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert "same_py_fn" in res["s1"]
    assert "same_py_fn" in res["s2"]
    assert "portal:rep.so:export_fn" in res["s2"]


def test_torchbind_script_class_namespace_weak_ctor_and_script_method_owner(tmp_path: Path) -> None:
    """#20: `_ClassNamespace` unchanged, weak `ScriptClass` ctor tracking, `ScriptMethod` owner resolution."""
    res = _run_isolated_python(
        """
        import gc, weakref
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            patch_torch_classes_module,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        class _FakeJitType:
            def __init__(self, qname: str, short: str) -> None:
                self._q = qname
                self._s = short
            def qualified_name(self) -> str:
                return self._q
            def name(self) -> str:
                return self._s

        class ScriptMethod:
            def __init__(self, owner: "ScriptObject", mname: str, fn) -> None:
                self.raw_owner = owner
                self.name = mname
                self._fn = fn
            def __call__(self, *args, **kwargs):
                return self._fn(*args, **kwargs)

        class ScriptObject:
            def __init__(self, qname: str, short: str) -> None:
                self._jit_t = _FakeJitType(qname, short)
                self._items = []
            def _type(self) -> _FakeJitType:
                return self._jit_t
            def __getattr__(self, mname: str):
                if mname == "push":
                    return ScriptMethod(self, "push", lambda x: self._items.append(x))
                if mname == "pop":
                    return ScriptMethod(self, "pop", lambda: self._items.pop())
                if mname == "send":
                    return ScriptMethod(self, "send", lambda v: v + 1)
                raise AttributeError(mname)

        class ScriptClass:
            def __init__(self, ns: str, cname: str) -> None:
                self._ns = ns
                self._cname = cname
            def __call__(self, *args, **kwargs) -> ScriptObject:
                return ScriptObject(f"__torch__.torch.classes.{self._ns}.{self._cname}", self._cname)

        class _ClassNamespace(ModuleType):
            def __init__(self, name: str) -> None:
                super().__init__("torch.classes." + name)
                self.name = name
            def __getattr__(self, attr: str):
                # Mirrors PyTorch `torch._C._get_custom_class_python_wrapper`: fresh proxy per lookup!
                return ScriptClass(self.name, attr)

        class _Classes(ModuleType):
            def __init__(self) -> None:
                super().__init__("torch.classes")
            def __getattr__(self, name: str) -> _ClassNamespace:
                ns = _ClassNamespace(name)
                setattr(self, name, ns)
                return ns

        tc_mod = ModuleType("torch._classes")
        tc_mod._ClassNamespace = _ClassNamespace
        tc_mod._Classes = _Classes
        classes = _Classes()
        patch_torch_classes_module(tc_mod)

        # Verify `_ClassNamespace` instance is untouched and ephemeral `ScriptClass` weakref clears
        ns_obj = classes.aten
        assert type(ns_obj) is _ClassNamespace
        tmp_proxy = ns_obj._TensorQueue
        assert type(tmp_proxy) is ScriptClass
        w_tmp = weakref.ref(tmp_proxy)
        del tmp_proxy
        gc.collect()
        assert w_tmp() is None

        root = Path(PAYLOAD["tmp"])
        src = root / "src"
        src.mkdir()
        tracker = PyStartTracker([str(src)], str(root / "cov"), stage="S_TB")
        assert tracker.start()
        try:
            # Context 1: lookup ONLY -- must emit zero portals!
            tracker.switch_test_context("t_lookup_only")
            tq_ctor = classes.aten._TensorQueue

            # Context 2: constructor + push/pop on `ScriptObject`
            tracker.switch_test_context("t_ctor_and_ops")
            q = tq_ctor()
            q.push(10)
            assert q.pop() == 10

            # Context 3: C++-returned `mv2_` `ScriptObject` with NO prior Python class lookup,
            # calling ambiguous method name `send`!
            tracker.switch_test_context("t_cpp_returned_mv2")
            cpp_obj = ScriptObject("__torch__.torch.classes.mv2_deepseek.CommPipe", "CommPipe")
            assert cpp_obj.send(4) == 5

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        def portals(ctx):
            return sorted(
                q for (f, q) in tracker._data.get(ctx, set()) if f == NATIVE_PORTAL_SENTINEL
            )

        emit({
            "lookup": portals("t_lookup_only"),
            "ctor_ops": portals("t_ctor_and_ops"),
            "mv2_cpp": portals("t_cpp_returned_mv2"),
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


def test_channel_fragmented_join_and_subscriber_env_test_id_sync(tmp_path: Path) -> None:
    """#21: Fragmented initial join, env ID sync before ACK, STOP clears env only, local close != STOP."""
    # 1) Fragmented late join + local-close EOF is NOT a producer STOP
    frag_sock = _short_sock_addr("frag")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(frag_sock)
    listener.listen(4)
    ticket_file = tmp_path / "ticket.1"

    def _fragmented_producer() -> None:
        conn, _ = listener.accept()
        # Send TICKET frame first, then split CONTEXT frame across two delayed writes!
        conn.sendall(f"T {ticket_file}\nC 1 suite.py::".encode("utf-8"))
        time.sleep(0.08)
        conn.sendall(b"test_fragmented\n")
        # Read initial identity + ACK
        conn.settimeout(2.0)
        _ = conn.recv(1024)
        time.sleep(0.2)
        conn.close()

    t_prod = threading.Thread(target=_fragmented_producer, daemon=True)
    t_prod.start()
    seen_ctxs: list[str] = []
    stop_calls = [0]
    try:
        sub = ContextSubscriber.subscribe(
            frag_sock,
            on_context=seen_ctxs.append,
            on_stop=lambda: stop_calls.__setitem__(0, stop_calls[0] + 1),
            timeout=3.0,
        )
        assert sub is not None
        # `subscribe()` must not return until the complete `C 1 ...` frame was applied!
        assert seen_ctxs == ["suite.py::test_fragmented"]
        # Local `close()` must NOT invoke `on_stop()`!
        sub.close()
        assert stop_calls[0] == 0
    finally:
        listener.close()
        t_prod.join(timeout=2.0)

    # 2) Partial join timeout raises `ChannelError`
    timeout_sock = _short_sock_addr("tmo")
    t_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    t_listener.bind(timeout_sock)
    t_listener.listen(2)

    def _stalled_producer() -> None:
        conn, _ = t_listener.accept()
        conn.sendall(f"T {ticket_file}\nC 1 incomplete_without_newline".encode("utf-8"))
        time.sleep(0.4)
        conn.close()

    t_stall = threading.Thread(target=_stalled_producer, daemon=True)
    t_stall.start()
    try:
        with pytest.raises(ChannelError):
            ContextSubscriber.subscribe(
                timeout_sock,
                on_context=lambda _c: None,
                on_stop=lambda: None,
                timeout=0.15,
            )
    finally:
        t_listener.close()
        t_stall.join(timeout=2.0)

    # 3) Standalone tracker leaves `os.environ["CBTS_TEST_ID"]` untouched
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

    # 4) Bootstrap subscriber updates/clears `CBTS_TEST_ID` before ACK and keeps `_ctx` on `STOP`
    live_sock = _short_sock_addr("sync")
    server = ContextServer.start(live_sock)
    joined_flag = tmp_path / "sub_joined"
    step_done = tmp_path / "step_done"
    try:
        server.announce("suite.py::test_init", ack_timeout=0)

        def _drive_announcements() -> None:
            deadline = time.monotonic() + 10.0
            while not joined_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.announce("suite.py::test_B", ack_timeout=5.0) is True
            (tmp_path / "b_acked").write_text("1", encoding="utf-8")
            while not (tmp_path / "b_checked").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.announce("", ack_timeout=5.0) is True
            (tmp_path / "empty_acked").write_text("1", encoding="utf-8")
            while not (tmp_path / "empty_checked").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.announce("suite.py::test_final", ack_timeout=5.0) is True
            (tmp_path / "final_acked").write_text("1", encoding="utf-8")
            while not step_done.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            server.close(drain_timeout=5.0)

        drv = threading.Thread(target=_drive_announcements, daemon=True)
        drv.start()
        sub_res = _run_isolated_python(
            """
            import os, subprocess, sys, time
            from pathlib import Path
            from cbts.coverage.collection.native_runtime import (
                NATIVE_PORTAL_SENTINEL,
                portal_tracker,
            )
            import sitecustomize

            root = Path(PAYLOAD["tmp"])
            init_env_id = os.environ.get("CBTS_TEST_ID")
            (root / "sub_joined").write_text("1", encoding="utf-8")

            deadline = time.monotonic() + 8.0
            while not (root / "b_acked").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            # Spawn helper subprocess after B was ACKed -- must inherit `suite.py::test_B`!
            b_helper = subprocess.check_output(
                [sys.executable, "-S", "-c", "import os; print(os.environ.get('CBTS_TEST_ID', '<none>'))"],
                text=True,
            ).strip()
            (root / "b_checked").write_text("1", encoding="utf-8")

            while not (root / "empty_acked").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            empty_helper = subprocess.check_output(
                [sys.executable, "-S", "-c", "import os; print(os.environ.get('CBTS_TEST_ID', '<none>'))"],
                text=True,
            ).strip()
            (root / "empty_checked").write_text("1", encoding="utf-8")

            while not (root / "final_acked").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            portal_tracker.record("portal:last.so:before_stop")
            (root / "step_done").write_text("1", encoding="utf-8")

            while not sitecustomize._stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            env_after_stop = os.environ.get("CBTS_TEST_ID", "<cleared>")
            emit({
                "init_env_id": init_env_id,
                "b_helper": b_helper,
                "empty_helper": empty_helper,
                "env_after_stop": env_after_stop,
                "ctx_after_stop": sitecustomize._tracker._ctx,
                "final_hits": sorted(
                    q for (f, q) in sitecustomize._tracker._data.get("suite.py::test_final", set())
                    if f == NATIVE_PORTAL_SENTINEL
                ),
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
    """#51: Latch failed drain reasons without altering `had_overflow`, and publish lone stage taint."""
    res = _run_isolated_python(
        """
        import sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        # 1) Failing Torch dispatcher drain (`MemoryError` during conversion) keeps `had_overflow` False
        fake_ext = ModuleType("_cbts_torch_dispatch")
        class _ExplodingIter:
            def __iter__(self):
                yield "trtllm::ok_before_oom"
                raise MemoryError("simulated conversion OOM")
        fake_ext.drain = lambda: _ExplodingIter()
        portal_tracker._cpp_dispatch_ext = fake_ext
        portal_tracker._cpp_dispatch_installed = True
        portal_tracker.record("portal:py_side.so:kept")

        hits, had_ov = portal_tracker.drain_with_status()
        assert had_ov is False
        assert "portal:py_side.so:kept" in hits
        assert "native_torch_dispatch_drain_failed" in portal_tracker.latched_drain_failures()

        # 2) Even with zero Python touches and zero outcomes, `save()` publishes the lone stage taint!
        cov_dir = Path(PAYLOAD["cov_dir"])
        tracker = PyStartTracker([PAYLOAD["src_dir"]], str(cov_dir), stage="S_LONE")
        assert tracker.start()
        try:
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        assert leaf_path is not None
        with sqlite3.connect(leaf_path) as con:
            taints = con.execute("SELECT test, kind, reason FROM taint_rows").fetchall()
        emit({"taints": [list(r) for r in taints]})
        """,
        payload={
            "src_dir": str(tmp_path / "src"),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    assert ["", "incomplete", "native_torch_dispatch_drain_failed"] in res["taints"]


def test_torch_ops_positional_only_receiver_allows_self_keyword(tmp_path: Path) -> None:
    """#53: `op(self=x, other=y)` works on both `OpOverloadPacket` and `OpOverload` after patching."""
    res = _run_isolated_python(
        """
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import patch_torch_ops_module, portal_tracker

        fake_ops = ModuleType("torch._ops")
        class OpOverload:
            def __init__(self, qname: str) -> None:
                self._qualified_op_name = qname
            def __call__(self, /, *args, **kwargs):
                return kwargs["self"] + kwargs["other"] if "self" in kwargs else args[0] + args[1]

        class OpOverloadPacket(OpOverload):
            pass

        fake_ops.OpOverload = OpOverload
        fake_ops.OpOverloadPacket = OpOverloadPacket
        patch_torch_ops_module(fake_ops)
        portal_tracker.drain()

        aten_pkt = OpOverloadPacket("aten::add")
        aten_ovl = OpOverload("aten::add.Tensor")
        custom_pkt = OpOverloadPacket("trtllm::custom_add")
        custom_ovl = OpOverload("trtllm::custom_add.default")

        assert aten_pkt(self=2, other=2) == 4
        assert aten_ovl(self=2, other=2) == 4
        assert custom_pkt(self=3, other=5) == 8
        assert custom_ovl(self=10, other=20) == 30

        emit({"hits": sorted(portal_tracker.drain())})
        """
    )
    assert res["hits"] == [
        "torch_op:trtllm::custom_add",
        "torch_op:trtllm::custom_add.default",
    ]


def test_ctypes_loader_mapping_resolution_dlopen_exclusions_and_chdir(tmp_path: Path) -> None:
    """#56: Resolve via loader mappings (`dlinfo`/`dladdr`/`/proc/self/maps`), not `cwd`."""
    cc = _find_c_compiler()

    repo = tmp_path / "repo"
    rel_lib_dir = repo / "tensorrt_llm" / "libs"
    ucx_bundled_dir = rel_lib_dir / "ucx"
    outside_dir = tmp_path / "outside_work"
    rel_lib_dir.mkdir(parents=True)
    ucx_bundled_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    # `libdep_inner.so` inside repo + `libopener_outer.so` linking to `libdep_inner.so`
    dep_c = tmp_path / "dep_inner.c"
    dep_c.write_text("int repo_dep_fn(int x) { return x * 3; }\n", encoding="utf-8")
    dep_so = rel_lib_dir / "libdep_inner.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(dep_c), "-o", str(dep_so)], check=True)

    opener_c = tmp_path / "opener_outer.c"
    opener_c.write_text(
        "extern int repo_dep_fn(int);\nint repo_opener_fn(int x) { return repo_dep_fn(x) + 1; }\n",
        encoding="utf-8",
    )
    opener_so = rel_lib_dir / "libopener_outer.so"
    subprocess.run(
        [
            cc,
            "-O2",
            "-shared",
            "-fPIC",
            str(opener_c),
            str(dep_so),
            "-o",
            str(opener_so),
        ],
        check=True,
    )

    # Bundled external UCX library inside `tensorrt_llm/libs/ucx/` (`scripts/build_wheel.py:1482`)
    ucx_c = tmp_path / "ucx_ext.c"
    ucx_c.write_text("int ucx_bundled_fn(void) { return 5; }\n", encoding="utf-8")
    ucx_so = ucx_bundled_dir / "libucp_mock.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(ucx_c), "-o", str(ucx_so)], check=True)

    # External library symlinked INTO `repo/tensorrt_llm/libs` (`#07`: symlink into root is NOT repo code!)
    ext_real_so = outside_dir / "libexternal_real.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(ucx_c), "-o", str(ext_real_so)], check=True)
    symlink_in_repo = rel_lib_dir / "libsymlink_to_external.so"
    symlink_in_repo.symlink_to(ext_real_so)

    # Alias symlink outside pointing to real repo artifact `libdep_inner.so`
    alias_link = outside_dir / "libalias_name.so"
    alias_link.symlink_to(dep_so)

    res = _run_isolated_python(
        """
        import ctypes, os
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            portal_tracker,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        repo = Path(PAYLOAD["repo"])
        outside = Path(PAYLOAD["outside"])

        # Pre-instrumentation cached pointer check (`#56`)
        pre_lib = ctypes.CDLL(PAYLOAD["dep_so"], mode=ctypes.RTLD_GLOBAL)
        cached_pre_fn = pre_lib.repo_dep_fn

        tracker = PyStartTracker([str(repo)], str(outside / "cov"), stage="S_CT")
        assert tracker.start()
        try:
            # 1) Inside source root: loading & calling system `"libc.so.6"` emits ZERO portals!
            os.chdir(repo / "tensorrt_llm")
            tracker.switch_test_context("t_sys_inside_root")
            libc = ctypes.CDLL("libc.so.6")
            getpid_fn = libc.getpid
            assert getpid_fn() == os.getpid()

            # 2) Outside source root: load repo soname via relative `LD_LIBRARY_PATH`, then `chdir`!
            os.chdir(repo)
            tracker.switch_test_context("t_load_only")
            opened = ctypes.CDLL("libopener_outer.so")

            os.chdir(outside)
            tracker.switch_test_context("t_lookup_only_after_chdir")
            # Lookup dependency symbol defined in `libdep_inner.so` through `opened` handle after `chdir`!
            dep_via_opener = opened["repo_dep_fn"]

            tracker.switch_test_context("t_call_dep_and_cdll_none")
            assert dep_via_opener(4) == 12
            global_lookup = ctypes.CDLL(None)["repo_dep_fn"]
            assert global_lookup(5) == 15

            tracker.switch_test_context("t_pre_cached_ptr")
            assert cached_pre_fn(6) == 18

            # 3) Adopted `handle=` and `RTLD_NOLOAD` omit `<dlopen>` but preserve call hits!
            tracker.switch_test_context("t_adopted_and_noload_open")
            adopted = ctypes.CDLL("libopener_outer.so", handle=opened._handle)
            noload = ctypes.CDLL(PAYLOAD["opener_so"], mode=ctypes.DEFAULT_MODE | os.RTLD_NOLOAD)
            fn_ad = adopted["repo_opener_fn"]
            fn_nl = noload["repo_opener_fn"]

            tracker.switch_test_context("t_adopted_and_noload_call")
            assert fn_ad(2) == 7
            assert fn_nl(3) == 10

            # 4) Symlink alias uses verified artifact basename; bundled UCX & external symlink excluded!
            tracker.switch_test_context("t_symlink_and_bundled_ucx")
            via_alias = ctypes.CDLL(PAYLOAD["alias_link"])
            assert via_alias.repo_dep_fn(2) == 6
            ucx_lib = ctypes.CDLL(PAYLOAD["ucx_so"])
            assert ucx_lib.ucx_bundled_fn() == 5
            ext_sym_lib = ctypes.CDLL(PAYLOAD["symlink_in_repo"])
            assert ext_sym_lib.ucx_bundled_fn() == 5

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        def portals(ctx):
            return sorted(
                q for (f, q) in tracker._data.get(ctx, set()) if f == NATIVE_PORTAL_SENTINEL
            )

        emit({
            "sys_inside": portals("t_sys_inside_root"),
            "load_only": portals("t_load_only"),
            "lookup_only": portals("t_lookup_only_after_chdir"),
            "call_dep": portals("t_call_dep_and_cdll_none"),
            "pre_cached": portals("t_pre_cached_ptr"),
            "adopted_open": portals("t_adopted_and_noload_open"),
            "adopted_call": portals("t_adopted_and_noload_call"),
            "symlink_ucx": portals("t_symlink_and_bundled_ucx"),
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
    # Alias link resolved to canonical `libdep_inner.so`, while UCX and external symlink emitted nothing!
    assert res["symlink_ucx"] == [
        "portal:libdep_inner.so:<dlopen>",
        "portal:libdep_inner.so:repo_dep_fn",
    ]


def test_nanobind_static_property_class_and_subclass_rw_without_setter_invocation(
    tmp_path: Path,
) -> None:
    """#57: Track `def_rw_static` class/subclass reads & writes without invoking setter on instrument."""
    cc, py_inc = _require_python_headers()
    ext_dir = tmp_path / "tensorrt_llm"
    ext_dir.mkdir()
    so_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = ext_dir / f"_nb_static_prop_ext{so_suffix}"
    c_src = tmp_path / "_nb_static_prop_ext.c"
    c_src.write_text(
        """
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static long g_steady_offset = 17;
static long g_setter_calls = 0;
static PyTypeObject* g_nb_sp_type = NULL;

typedef struct { PyObject_HEAD } NbSpObj;

static PyObject* nb_sp_get(PyObject* s, PyObject* i, PyObject* o) {
    (void)s; (void)i; (void)o;
    return PyLong_FromLong(g_steady_offset);
}

static int nb_sp_set(PyObject* s, PyObject* i, PyObject* val) {
    (void)s; (void)i;
    if (!PyLong_CheckExact(val)) {
        PyErr_SetString(PyExc_TypeError, "native static setter expects exact int");
        return -1;
    }
    g_steady_offset = PyLong_AsLong(val);
    g_setter_calls += 1;
    return 0;
}

static PyType_Slot nb_sp_slots[] = {
    {Py_tp_descr_get, (void*)nb_sp_get},
    {Py_tp_descr_set, (void*)nb_sp_set},
    {0, NULL}
};

static PyType_Spec nb_sp_spec = {
    .name = "tensorrt_llm._nb_static_prop_ext.nb_static_property",
    .basicsize = sizeof(NbSpObj),
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = nb_sp_slots,
};

typedef struct {
    PyHeapTypeObject ht;
    void* nb_extra_slot;
} NbMetaObj;

static int nb_meta_setattro(PyObject* o, PyObject* name, PyObject* value) {
    PyObject* mro = ((PyTypeObject*)o)->tp_mro;
    if (mro && PyTuple_Check(mro)) {
        Py_ssize_t n = PyTuple_GET_SIZE(mro);
        for (Py_ssize_t k = 0; k < n; ++k) {
            PyObject* base = PyTuple_GET_ITEM(mro, k);
            PyObject* d = ((PyTypeObject*)base)->tp_dict;
            if (d) {
                PyObject* cur = PyDict_GetItemWithError(d, name);
                if (cur) {
                    if ((PyObject*)Py_TYPE(cur) == (PyObject*)g_nb_sp_type &&
                        (!value || (PyObject*)Py_TYPE(value) != (PyObject*)g_nb_sp_type)) {
                        return nb_sp_set(cur, o, value);
                    }
                    break;
                }
            }
        }
    }
    return PyType_Type.tp_setattro(o, name, value);
}

static PyType_Slot nb_meta_slots[] = {
    {Py_tp_setattro, (void*)nb_meta_setattro},
    {0, NULL}
};

static PyObject* inst_get_metric(PyObject* s, void* c) {
    (void)s; (void)c;
    return PyLong_FromLong(128);
}

static PyGetSetDef req_getset[] = {
    {"kv_cache_size", inst_get_metric, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyType_Slot req_slots[] = {
    {Py_tp_new, (void*)PyType_GenericNew},
    {Py_tp_getset, req_getset},
    {0, NULL}
};

static PyType_Spec req_spec = {
    .name = "tensorrt_llm._nb_static_prop_ext.LlmRequest",
    .basicsize = sizeof(PyObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .slots = req_slots,
};

static PyObject* get_setter_calls(PyObject* s, PyObject* a) {
    (void)s; (void)a;
    return PyLong_FromLong(g_setter_calls);
}

static PyMethodDef mod_methods[] = {
    {"setter_calls", get_setter_calls, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mod_def = {
    PyModuleDef_HEAD_INIT, "_nb_static_prop_ext", NULL, -1, mod_methods
};

PyMODINIT_FUNC PyInit__nb_static_prop_ext(void) {
    PyObject* m = PyModule_Create(&mod_def);
    g_nb_sp_type = (PyTypeObject*)PyType_FromSpec(&nb_sp_spec);
    PyType_Spec meta_spec = {
        .name = "tensorrt_llm._nb_static_prop_ext.nb_type",
        .basicsize = sizeof(NbMetaObj),
        .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
        .slots = nb_meta_slots,
    };
    PyObject* bases = PyTuple_Pack(1, (PyObject*)&PyType_Type);
    PyTypeObject* nb_meta = (PyTypeObject*)PyType_FromSpecWithBases(&meta_spec, bases);
    Py_DECREF(bases);

    PyObject* req_cls = PyType_FromSpec(&req_spec);
    Py_SET_TYPE(req_cls, nb_meta);
    PyObject* sp_inst = g_nb_sp_type->tp_alloc(g_nb_sp_type, 0);
    PyObject_SetAttrString(req_cls, "global_steady_clock_offset", sp_inst);
    Py_DECREF(sp_inst);

    PyModule_AddObject(m, "nb_type", (PyObject*)nb_meta);
    PyModule_AddObject(m, "LlmRequest", req_cls);
    return m;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", f"-I{py_inc}", str(c_src), "-o", str(so_path)],
        check=True,
    )

    res = _run_isolated_python(
        """
        import importlib.util
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            instrument_binding_module,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        so_path = Path(PAYLOAD["so_path"])
        spec = importlib.util.spec_from_file_location("tensorrt_llm._nb_static_prop_ext", so_path)
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)

        instrument_binding_module(ext)
        assert ext.setter_calls() == 0

        class SubLlmRequest(ext.LlmRequest):
            pass

        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_SP")
        assert tracker.start()
        try:
            # Native class read (`test_bindings_ut.py:333`)
            tracker.switch_test_context("t_base_read")
            v_base = ext.LlmRequest.global_steady_clock_offset
            assert v_base == 17

            # Subclass read + class inspection of instance descriptor `kv_cache_size`
            tracker.switch_test_context("t_sub_read")
            v_sub = SubLlmRequest.global_steady_clock_offset
            assert v_sub == 17

            tracker.switch_test_context("t_inspect_inst_descr")
            assert ext.LlmRequest.kv_cache_size is not None
            assert SubLlmRequest.kv_cache_size is not None

            # Outside read contexts: write distinct value through subclass and verify native base!
            tracker.switch_test_context("t_sub_write")
            SubLlmRequest.global_steady_clock_offset = 42

            tracker.switch_test_context("")
            assert ext.setter_calls() == 1
        finally:
            tracker.stop()

        assert ext.LlmRequest.global_steady_clock_offset == 42

        def portals(ctx):
            return sorted(
                q for (f, q) in tracker._data.get(ctx, set()) if f == NATIVE_PORTAL_SENTINEL
            )

        emit({
            "base_read": portals("t_base_read"),
            "sub_read": portals("t_sub_read"),
            "inspect": portals("t_inspect_inst_descr"),
            "sub_write": portals("t_sub_write"),
        })
        """,
        payload={
            "so_path": str(so_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    so_name = so_path.name
    expected_portal = [f"portal:{so_name}:LlmRequest.global_steady_clock_offset"]
    assert res["base_read"] == expected_portal
    assert res["sub_read"] == expected_portal
    assert res["inspect"] == []
    assert res["sub_write"] == expected_portal


def test_c_pickle_getstate_setstate_roundtrip_and_wrong_length_state_error(tmp_path: Path) -> None:
    """#58: C `_pickle` round-trip records `__getstate__`/`__setstate__` and preserves `RuntimeError`."""
    cc, py_inc = _require_python_headers()
    ext_dir = tmp_path / "tensorrt_llm"
    ext_dir.mkdir()
    (ext_dir / "__init__.py").write_text("", encoding="utf-8")
    so_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = ext_dir / f"_nb_pickle_ext{so_suffix}"
    c_src = tmp_path / "_nb_pickle_ext.c"
    c_src.write_text(
        """
#define PY_SSIZE_T_CLEAN
#include <Python.h>

typedef struct {
    PyObject_HEAD
    long a;
    long b;
} PairObj;

static int Pair_init(PairObj* self, PyObject* args, PyObject* kw) {
    (void)kw;
    if (!PyArg_ParseTuple(args, "ll", &self->a, &self->b)) return -1;
    return 0;
}

static PyObject* Pair_getstate(PairObj* self, PyObject* Py_UNUSED(ig)) {
    return Py_BuildValue("(ll)", self->a, self->b);
}

static PyObject* Pair_setstate(PairObj* self, PyObject* state) {
    if (!PyTuple_Check(state) || PyTuple_Size(state) != 2) {
        PyErr_SetString(PyExc_RuntimeError, "Invalid Request state!");
        return NULL;
    }
    self->a = PyLong_AsLong(PyTuple_GetItem(state, 0));
    self->b = PyLong_AsLong(PyTuple_GetItem(state, 1));
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject* Pair_tuple(PairObj* self, PyObject* Py_UNUSED(ig)) {
    return Py_BuildValue("(ll)", self->a, self->b);
}

static PyMethodDef Pair_methods[] = {
    {"__getstate__", (PyCFunction)Pair_getstate, METH_NOARGS, NULL},
    {"__setstate__", (PyCFunction)Pair_setstate, METH_O, NULL},
    {"as_tuple", (PyCFunction)Pair_tuple, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot Pair_slots[] = {
    {Py_tp_new, (void*)PyType_GenericNew},
    {Py_tp_init, (void*)Pair_init},
    {Py_tp_methods, Pair_methods},
    {0, NULL}
};

static PyType_Spec Req_spec = {
    .name = "tensorrt_llm._nb_pickle_ext.Request",
    .basicsize = sizeof(PairObj),
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = Pair_slots,
};

static PyType_Spec Sched_spec = {
    .name = "tensorrt_llm._nb_pickle_ext.SchedulerConfig",
    .basicsize = sizeof(PairObj),
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = Pair_slots,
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
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", f"-I{py_inc}", str(c_src), "-o", str(so_path)],
        check=True,
    )

    res = _run_isolated_python(
        """
        import copyreg, io, pickle, sys
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import (
            NATIVE_PORTAL_SENTINEL,
            portal_tracker,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.path.insert(0, PAYLOAD["parent_dir"])
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_PK")
        assert tracker.start()
        try:
            import tensorrt_llm._nb_pickle_ext as pk_ext

            # Construct BEFORE dump/load contexts
            tracker.switch_test_context("t_construct")
            req = pk_ext.Request(11, 22)
            scfg = pk_ext.SchedulerConfig(33, 44)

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

            # Craft wrong-length state stream for `Request` via `Pickler.reducer_override`
            class _BadPickler(pickle.Pickler):
                def reducer_override(self, obj):
                    if type(obj) is pk_ext.Request:
                        return (copyreg.__newobj__, (pk_ext.Request,), (999,))
                    return NotImplemented

            buf = io.BytesIO()
            _BadPickler(buf, protocol=4).dump(req)
            bad_req_bytes = buf.getvalue()

            tracker.switch_test_context("t_load_bad_req")
            err_msg = ""
            try:
                pickle.loads(bad_req_bytes)
            except RuntimeError as exc:
                err_msg = str(exc)

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        def portals(ctx):
            return sorted(
                q for (f, q) in tracker._data.get(ctx, set()) if f == NATIVE_PORTAL_SENTINEL
            )

        emit({
            "dump_req": portals("t_dump_req"),
            "dump_scfg": portals("t_dump_scfg"),
            "load_req": portals("t_load_req"),
            "load_scfg": portals("t_load_scfg"),
            "load_bad_req": portals("t_load_bad_req"),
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
    """#63 & #16: Opt-out strips `CBTS_NATIVE_SPOOL_DIR` & CBTS preload, disables hook, keeps other preloads."""
    cc, py_inc = _require_python_headers()
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")

    other_c = tmp_path / "other_preload.c"
    other_so = tmp_path / "libuser_preload.so"
    other_c.write_text("int user_preload_alive(void) { return 314; }\n", encoding="utf-8")
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(other_c), "-o", str(other_so)], check=True)

    pure_c = tmp_path / "launch_child.c"
    pure_bin = tmp_path / "launch_child"
    pure_c.write_text(
        "#define _GNU_SOURCE\n"
        "#include <dlfcn.h>\n"
        "typedef void (*sim_fn)(const char*, void*);\n"
        "int main(void) {\n"
        '    sim_fn fn = (sim_fn)dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_launch");\n'
        '    if (fn) fn("should_never_spool_kernel", 0);\n'
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run([cc, "-O2", str(pure_c), "-ldl", "-o", str(pure_bin)], check=True)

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

    # Verify deferred `import torch` installs `CBTS_TORCH_DISPATCH_SO` via `ImportCompletionWatcher` (#16)
    fake_disp_c = tmp_path / "_cbts_torch_dispatch.c"
    fake_disp_so = tmp_path / "_cbts_torch_dispatch.so"
    fake_disp_c.write_text(
        """
#define PY_SSIZE_T_CLEAN
#include <Python.h>
static int g_installed = 0;
static PyObject* disp_install(PyObject* s, PyObject* a) { (void)s; (void)a; g_installed = 1; Py_RETURN_NONE; }
static PyObject* disp_drain(PyObject* s, PyObject* a) {
    (void)s; (void)a;
    PyObject* lst = PyList_New(0);
    if (g_installed) {
        PyObject* item = PyUnicode_FromString("trtllm::deferred_op");
        PyList_Append(lst, item);
        Py_DECREF(item);
    }
    return lst;
}
static PyMethodDef methods[] = {
    {"install", disp_install, METH_NOARGS, NULL},
    {"drain", disp_drain, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mdef = { PyModuleDef_HEAD_INIT, "_cbts_torch_dispatch", NULL, -1, methods };
PyMODINIT_FUNC PyInit__cbts_torch_dispatch(void) { return PyModule_Create(&mdef); }
""",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", f"-I{py_inc}", str(fake_disp_c), "-o", str(fake_disp_so)],
        check=True,
    )
    fake_pkg_root = tmp_path / "fake_pkgs"
    (fake_pkg_root / "torch").mkdir(parents=True)
    (fake_pkg_root / "torch" / "__init__.py").write_text("x = 1\n", encoding="utf-8")

    lazy_res = _run_isolated_python(
        """
        import sys
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes,
            portal_tracker,
        )

        sys.path.insert(0, PAYLOAD["fake_pkg_root"])
        install_native_runtime_probes([PAYLOAD["fake_pkg_root"]])
        ready_before = portal_tracker.torch_probe_ready()
        import torch  # noqa: F401
        ready_after = portal_tracker.torch_probe_ready()
        hits = sorted(portal_tracker.drain())
        emit({"before": ready_before, "after": ready_after, "hits": hits})
        """,
        payload={"fake_pkg_root": str(fake_pkg_root)},
        extra_env={"CBTS_TORCH_DISPATCH_SO": str(fake_disp_so)},
    )
    assert lazy_res["before"] is False
    assert lazy_res["after"] is True
    assert lazy_res["hits"] == ["torch_op:trtllm::deferred_op"]


def test_atomic_hook_build_and_pystart_report_records_commit_meta(tmp_path: Path) -> None:
    """Verify atomic `.so` compilation leaves no `.tmp-*` artifacts and `pystart-report` records `commit`."""
    _find_c_compiler()
    hook_dir = tmp_path / "hooks"
    so_out = build_cuda_preload_hook(hook_dir / "libcbts_cuda_hook.so")
    assert so_out.is_file()
    assert not list(hook_dir.glob(".tmp-*"))

    fake_repo = tmp_path / "git_repo"
    (fake_repo / "tensorrt_llm").mkdir(parents=True)
    (fake_repo / "tensorrt_llm" / "m.py").write_text("def fn():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init", str(fake_repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(fake_repo), "config", "user.email", "t@example.com"], check=True
    )
    subprocess.run(["git", "-C", str(fake_repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(fake_repo), "commit", "-s", "-m", "init"],
        check=True,
        capture_output=True,
    )
    expected_sha = subprocess.check_output(
        ["git", "-C", str(fake_repo), "rev-parse", "HEAD"], text=True
    ).strip()

    leaf = tmp_path / ".cbtscov.A100X-PyTorch-1.h.X1.pid1.sqlite"
    write_leaf_database(
        str(leaf),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={"t_ok": {("tensorrt_llm/m.py", "fn")}},
        outcomes={"t_ok": "passed"},
        taints=set(),
    )
    out_db = tmp_path / "merged.sqlite"
    res = CliRunner().invoke(
        pystart_report_main,
        [
            "--glob",
            str(tmp_path / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(out_db),
            "--source-root",
            str(fake_repo),
        ],
    )
    assert res.exit_code == 0, res.output
    with TouchDB.open(out_db) as tdb:
        assert tdb.collection_commit() == expected_sha


def test_external_site_packages_call_disable_and_streaming_dual_graph_flatten(
    tmp_path: Path,
) -> None:
    """Verify `_MON.DISABLE` on external `site-packages` and streaming dual-graph flattening."""
    # 1) Isolated subprocess test for `_on_py_call` external `site-packages` `_MON.DISABLE` fast path
    code = """
import asyncio
import sqlite3
from pathlib import Path
from types import ModuleType
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    instrument_binding_module,
)
from cbts.coverage.collection.pystart import PyStartTracker

root = Path(PAYLOAD["tmp"])
repo_src = root / "repo" / "tensorrt_llm"
repo_src.mkdir(parents=True)
ext_pkg = root / "venv" / "lib" / "python3.12" / "site-packages" / "uvicorn_mock"
ext_pkg.mkdir(parents=True)

ext_mod_file = ext_pkg / "loop.py"
ext_mod_file.write_text(
    "def hot_gateway_step(n):\\n"
    "    acc = 0\\n"
    "    for i in range(n):\\n"
    "        acc += len((i,))\\n"
    "    return acc\\n",
    encoding="utf-8",
)
repo_mod_file = repo_src / "poly_caller.py"
repo_mod_file.write_text(
    "def run_poly(cbs):\\n"
    "    for cb in cbs:\\n"
    "        cb()\\n",
    encoding="utf-8",
)

fake_b = ModuleType("tensorrt_llm.bindings")
fake_b.__file__ = str(repo_src / "bindings.cpython-312-x86_64-linux-gnu.so")
fake_b.ImmConn = sqlite3.Connection
instrument_binding_module(fake_b)

tracker = PyStartTracker([str(repo_src)], str(root / "cov"), stage="S_PERF", repository_root=str(root / "repo"))
orig_on_call = tracker._on_py_call
ext_call_fires = 0
def counting_on_call(code_obj, offset, fn, arg0):
    global ext_call_fires
    if code_obj.co_filename == str(ext_mod_file):
        ext_call_fires += 1
    return orig_on_call(code_obj, offset, fn, arg0)
tracker._on_py_call = counting_on_call

ext_ns = {"__file__": str(ext_mod_file)}
exec(compile(ext_mod_file.read_text(), str(ext_mod_file), "exec"), ext_ns)
repo_ns = {"__file__": str(repo_mod_file)}
exec(compile(repo_mod_file.read_text(), str(repo_mod_file), "exec"), repo_ns)

assert tracker.start()
try:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    tracker.switch_test_context("t_serve_qps")
    # 50,000 iterations in external `site-packages/uvicorn_mock/loop.py`:
    # `range(n)` (1 call) + `len((i,))` (disabled on iter 1 -> 1 call) => <= 5 fires total, NOT 50,001!
    assert ext_ns["hot_gateway_step"](50000) == 50000
    # Polymorphic repo call site (`lambda` then C `conn.cursor`) MUST stay active:
    repo_ns["run_poly"]([lambda: 1, conn.cursor])
    # Stdlib `concurrent.futures` callback dispatcher (`thread.py`) MUST also stay active:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: 1).result()
        pool.submit(conn.commit).result()
    tracker.switch_test_context("")
    conn.close()
finally:
    tracker.stop()

assert ext_call_fires <= 5, f"Expected external site-packages CALL to disable on first hit, got {ext_call_fires}"
hits = {q for (f, q) in tracker._data.get("t_serve_qps", set()) if f == NATIVE_PORTAL_SENTINEL}
assert "portal:bindings.cpython-312-x86_64-linux-gnu.so:ImmConn.cursor" in hits
assert "portal:bindings.cpython-312-x86_64-linux-gnu.so:ImmConn.commit" in hits
emit({"ext_call_fires": ext_call_fires})
"""
    _run_isolated_python(code, payload={"tmp": str(tmp_path)})

    # 2) Verify multi-batch streaming dual-graph `pystart-report` (`batch_size=3`)
    from cbts.command.coverage.collection import pystart_report as pr_mod
    from cbts.command.coverage.collection.pystart_report import _flatten_graph_paths_streaming
    from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
    from cbts.coverage.collection.native_build_graph import NativeBuildGraph
    from cbts.coverage.selection.touch_db import TouchDB

    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/x1.cu", "cpp/x2.cu", "cpp/shared.h"},
        object_files={"x1.o": {"cpp/x1.cu", "cpp/shared.h"}, "x2.o": {"cpp/x2.cu", "cpp/shared.h"}},
        portal_to_objects={"cuda_kernel:kx1": {"x1.o"}, "cuda_kernel:kx2": {"x2.o"}},
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/a1.cu", "cpp/shared.h"},
        object_files={"a1.o": {"cpp/a1.cu", "cpp/shared.h"}},
        portal_to_objects={"cuda_kernel:ka1": {"a1.o"}},
    )
    gx_path = tmp_path / "g_x86.json.gz"
    ga_path = tmp_path / "g_arm.json.gz"
    g_x86.save_json_gz(gx_path)
    g_arm.save_json_gz(ga_path)

    lx = tmp_path / ".cbtscov.A100X-PyTorch-1.h.X1.pid1.sqlite"
    la = tmp_path / ".cbtscov.GH200-PyTorch-1.h.X2.pid2.sqlite"
    write_leaf_database(
        str(lx),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t1": {("<native_portal>", "cuda_kernel:kx1"), ("<native_portal>", "cuda_kernel:kx2")},
            "t2": {("<native_portal>", "cuda_kernel:kx1")},
        },
        outcomes={"t1": "passed", "t2": "passed"},
    )
    write_leaf_database(
        str(la),
        stage="GH200-PyTorch-1",
        process_uid="GH200-PyTorch-1/p2",
        touches={"t3": {("<native_portal>", "cuda_kernel:ka1")}},
        outcomes={"t3": "passed"},
    )
    out_stream = tmp_path / "streamed.sqlite"
    con = merge_databases([str(lx), str(la)], str(out_stream))
    try:
        exp_pairs, unres, digests, meta_g = _flatten_graph_paths_streaming(
            con,
            [str(gx_path), str(ga_path)],
            batch_size=3,  # Force multiple SQLite flush cycles across the 7 raw pairs -> 7 unique pairs
        )
    finally:
        con.close()
    assert unres == 0
    assert exp_pairs == 7  # t1:(x1,x2,shared)=3 + t2:(x1,shared)=2 + t3:(a1,shared)=2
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
