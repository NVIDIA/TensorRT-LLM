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

import ctypes
import operator
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    build_cuda_preload_hook,
    install_native_runtime_probes,
    instrument_binding_module,
    patch_torch_classes_module,
    patch_torch_ops_module,
    portal_tracker,
)
from cbts.coverage.collection.pystart import PyStartTracker
from cbts.coverage.selection.touch_db import TouchDB

pytestmark = pytest.mark.cpu_only


def test_four_way_runtime_probes_cuda_graph_replay_and_file_v1_merge(tmp_path: Path) -> None:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("C compiler required to test libcbts_cuda_hook.so and ctypes probe")

    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "py_mod.py").write_text(
        "def host_entry():\n    return 1\n", encoding="utf-8"
    )

    # 1. Build and bind real `libcbts_cuda_hook.so`
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    hook_lib = ctypes.CDLL(str(hook_so))
    portal_tracker.bind_cuda_hook_lib(hook_lib)
    portal_tracker.drain()

    # 2. Build a real repository C shared library for Probe 3 (`ctypes.CDLL`)
    c_src = tmp_path / "custom_c.c"
    c_src.write_text("int c_api_compute(int x) { return x + 9; }\n", encoding="utf-8")
    repo_so = repo / "tensorrt_llm" / "libcustom_c.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(c_src), "-o", str(repo_so)], check=True)

    install_native_runtime_probes([str(repo)])

    # 3. Synthetic `torch._ops` (`OpOverload` / `OpOverloadPacket`) & `torch._classes`
    fake_torch_ops = ModuleType("torch._ops")

    class OpOverload:
        def __init__(self, qname: str) -> None:
            self._qualified_op_name = qname

        def __call__(self, x: int) -> int:
            return x + 1

    class OpOverloadPacket(OpOverload):
        pass

    fake_torch_ops.OpOverload = OpOverload  # type: ignore[attr-defined]
    fake_torch_ops.OpOverloadPacket = OpOverloadPacket  # type: ignore[attr-defined]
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

    fake_torch_classes._Classes = _Classes  # type: ignore[attr-defined]
    patch_torch_classes_module(fake_torch_classes)
    classes_ns = _Classes()

    # 4. Synthetic `nanobind` module (`tensorrt_llm.bindings.executor`)
    nb_mod = ModuleType("tensorrt_llm.bindings.executor")
    nb_mod.__file__ = str(repo / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so")

    class ExecutorConfig:
        def __init__(self, max_bs: int) -> None:
            self._max_bs = max_bs

        @property
        def max_batch_size(self) -> int:
            return self._max_bs

    def launch_executor() -> int:
        return 1

    nb_mod.ExecutorConfig = ExecutorConfig  # type: ignore[attr-defined]
    nb_mod.launch_executor = launch_executor  # type: ignore[attr-defined]
    instrument_binding_module(nb_mod)

    # 5. Run per-test contexts under `PyStartTracker`
    data_dir = tmp_path / "cov_data"
    tracker = PyStartTracker([str(repo)], str(data_dir), stage="L0_GPU", repository_root=str(repo))
    assert tracker.start()
    try:
        # Test 1: captures a CUDA Graph containing `moe_gemm_kernel` and stores `op_b` in a dict
        #         WITHOUT calling `op_b` (verifying non-call inspection does NOT pollute Test 1!).
        tracker.switch_test_context("unittest/test_ops.py::test_capture_and_op_a")
        _unused_registry = {op_b: True}
        assert _unused_registry[op_b] is True
        aten_add(1)  # built-in aten op ignored
        op_a(10)
        stream_ptr = ctypes.c_void_p(0x1001)
        graph_ptr = ctypes.c_void_p(0x2002)
        graph_exec_ptr = ctypes.c_void_p(0x3003)
        hook_lib.cbts_cuda_simulate_stream_begin_capture(stream_ptr)
        hook_lib.cbts_cuda_simulate_launch(b"moe_gemm_kernel", stream_ptr)
        hook_lib.cbts_cuda_simulate_stream_end_capture(stream_ptr, graph_ptr)
        hook_lib.cbts_cuda_simulate_graph_instantiate(graph_exec_ptr, graph_ptr)
        tracker.record_outcome("unittest/test_ops.py::test_capture_and_op_a", "passed")

        # Test 2: invokes `op_b` via `operator.attrgetter` / first-class variable AND replays
        #         `cudaGraphLaunch(graph_exec_ptr)` + `TorchBind` + `nanobind` + `ctypes`!
        tracker.switch_test_context("unittest/test_ops.py::test_replay_and_portals")
        ns_holder = type("Holder", (), {"fn": op_b})()
        operator.attrgetter("fn")(ns_holder)(20)
        eng = classes_ns.EngineBind()
        assert eng.step() == 5
        cfg = nb_mod.ExecutorConfig(8)
        assert cfg.max_batch_size == 8
        c_lib = ctypes.CDLL(str(repo_so))
        c_fn = getattr(c_lib, "c_" + "api_compute")
        assert c_fn(3) == 12
        hook_lib.cbts_cuda_simulate_graph_launch(graph_exec_ptr)
        tracker.record_outcome("unittest/test_ops.py::test_replay_and_portals", "passed")

        tracker.switch_test_context("")
        leaf_path = tracker.save()
    finally:
        tracker.stop()

    assert leaf_path is not None and Path(leaf_path).is_file()

    # 6. Build corresponding `NativeBuildGraph` and flatten into `cbts_touchmap.sqlite` (`file-v1`)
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

    runner = CliRunner()
    res = runner.invoke(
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
        # `op_a` only ran in Test 1; `op_b` (stored in dict in Test 1, called in Test 2) ONLY in Test 2!
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_a.cpp") == {t1}
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_b.cpp") == {t2}
        # `moe_gemm.cu` was captured in Test 1 AND replayed via `cudaGraphLaunch` in Test 2!
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/moe_gemm.cu") == {t1, t2}
        # `TorchBind`, `nanobind` property, and dynamic `getattr` `ctypes` all attributed to Test 2!
        assert db.tests_touching_file("cpp/tensorrt_llm/runtime/engine_bind.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/nanobind/executor_bindings.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/common/custom_c.c") == {t2}
        assert db.native_covered_stage_families() == frozenset({"L0_GPU"})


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
        # Shared `.cpp` is touched on both CPU architectures, while `#ifdef` headers stay per-arch!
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
        # Only H100 and GH200 have `<native>` rows; B200 (Python-only capture) is excluded!
        assert db.native_covered_stage_families() == frozenset(
            {"DGX_H100-PyTorch", "GH200-PyTorch"}
        )


def test_cu_get_proc_address_interposition_and_pure_cpp_child_spool(tmp_path: Path) -> None:
    """Verify `cuGetProcAddress_v2` interception (`cudart_static`) + pure-C++ child exit spooling."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("C compiler required")

    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")

    # Build a mock `libcuda_mock.so` whose launch/name functions are `static` (NOT exported dynamic
    # symbols) and reachable ONLY via `cuGetProcAddress_v2`, matching `libcudart_static.a` behavior!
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

    # Build a pure-C executable (NO Python runtime!) that resolves `cuLaunchKernel` via `cuGetProcAddress_v2`
    child_c = tmp_path / "pure_cpp_gtest_child.c"
    child_bin = tmp_path / "pure_cpp_gtest_child"
    child_c.write_text(
        "#include <stdint.h>\n"
        "extern int cuGetProcAddress_v2(const char*, void**, int, uint64_t, void*);\n"
        "typedef int (*launch_fn)(void*, unsigned, unsigned, unsigned,\n"
        "    unsigned, unsigned, unsigned, unsigned, void*, void**, void**);\n"
        "typedef int (*getname_fn)(const char**, void*);\n"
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
    # Outer pytest leaf DB recorded the test passing, with 0 Python-side native hits
    write_leaf_database(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/outer",
        touches={"cpp/test_unit_tests.py::test_cubin": {("tensorrt_llm/wrapper.py", "run_bin")}},
        outcomes={"cpp/test_unit_tests.py::test_cubin": "passed"},
    )

    env = dict(os.environ)
    env["LD_PRELOAD"] = f"{hook_so}:{mock_cuda_so}"
    env["CBTS_NATIVE_SPOOL_DIR"] = str(cov_dir)
    env["CBTS_STAGE"] = "DGX_H100-PyTorch-1"
    env["CBTS_TEST_ID"] = "DGX_H100-PyTorch-1/cpp/test_unit_tests.py::test_cubin"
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
def test_immutable_c_extension_type_and_nested_submodule_capture(tmp_path: Path) -> None:
    """Verify `sys.monitoring` `CALL` captures immutable C-extension methods + nested submodules."""
    portal_tracker.drain()

    # `sqlite3.Connection` is a real C-extension `Py_TPFLAGS_IMMUTABLETYPE` class (`setattr` raises `TypeError`!)
    with pytest.raises(TypeError):
        setattr(sqlite3.Connection, "execute", lambda self, *a: None)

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

    src_dir = tmp_path / "src" / "tensorrt_llm"
    src_dir.mkdir(parents=True)
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()

    tracker = PyStartTracker([str(src_dir)], str(cov_dir), stage="S1", tool_id=3)
    assert tracker.start()
    try:
        tracker.switch_test_context("t_imm")
        assert fake_bindings.executor.sub_op(4) == 5
        assert fake_bindings.OuterBind.NestedConfig.make_default() == 7
        conn = sqlite3.connect(":memory:")
        conn.execute("SELECT 1")
        tracker.switch_test_context("t_imm_prop_only")
        _ = conn.in_transaction
        conn.close()
        tracker.switch_test_context(None)
    finally:
        tracker.stop()

    recorded_portals = {
        qual
        for (fpath, qual) in tracker._data.get("t_imm", set())
        if fpath == NATIVE_PORTAL_SENTINEL
    }
    prop_only_portals = {
        qual
        for (fpath, qual) in tracker._data.get("t_imm_prop_only", set())
        if fpath == NATIVE_PORTAL_SENTINEL
    }
    so_base = "bindings.cpython-312-x86_64-linux-gnu.so"
    assert f"portal:{so_base}:sub_op" in recorded_portals
    assert f"portal:{so_base}:OuterBind.NestedConfig.make_default" in recorded_portals
    assert f"portal:{so_base}:ImmutableConn.execute" in recorded_portals
    assert f"portal:{so_base}:<dlopen>" in prop_only_portals


def test_ctypes_non_mutating_abi_and_cuda_graph_update_and_overflow_taint(tmp_path: Path) -> None:
    """Verify non-mutating `ctypes._FuncPtr` 64-bit ABI + `cudaGraphExecUpdate` + stage-scoped overflow taint."""
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        pytest.skip("no C compiler available")

    c_src = tmp_path / "ptr64.c"
    src_root = tmp_path / "tensorrt_llm"
    src_root.mkdir()
    c_so = src_root / "libptr64.so"
    c_src.write_text(
        "#include <stdint.h>\nuint64_t get_high_ptr(void) { return 0x7FFFDEADBEEF1234ULL; }\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], check=True
    )

    from cbts.coverage.collection.native_runtime import patch_ctypes_cdll

    patch_ctypes_cdll()
    portal_tracker.set_source_roots([str(tmp_path)])
    portal_tracker.drain()

    lib = ctypes.CDLL(str(c_so))
    fn = lib["get_high_ptr"]
    fn.restype = ctypes.c_uint64
    assert fn() == 0x7FFFDEADBEEF1234
    assert ctypes.cast(fn, ctypes.c_void_p).value is not None
    ct_hits = portal_tracker.drain()
    assert "portal:libptr64.so:<dlopen>" in ct_hits
    assert "portal:libptr64.so:get_high_ptr" in ct_hits

    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    hook_lib = ctypes.CDLL(str(hook_so))
    portal_tracker.bind_cuda_hook_lib(hook_lib)
    portal_tracker.drain()

    g_a = ctypes.c_void_p(0xA001)
    g_b = ctypes.c_void_p(0xA002)
    ge = ctypes.c_void_p(0xA003)
    hook_lib.cbts_cuda_simulate_graph_add_kernel_node(g_a, b"kern_old")
    hook_lib.cbts_cuda_simulate_graph_instantiate(ge, g_a)
    hook_lib.cbts_cuda_simulate_graph_add_kernel_node(g_b, b"kern_updated")
    hook_lib.cudaGraphExecUpdate(ge, g_b, ctypes.c_void_p(0), ctypes.c_void_p(0))
    hook_lib.cbts_cuda_simulate_graph_launch(ge)
    upd_hits, upd_ov = portal_tracker.drain_with_status()
    assert not upd_ov
    assert "cuda_kernel:kern_updated" in upd_hits
    hook_lib.cbts_cuda_simulate_graph_exec_destroy(ge)
    hook_lib.cbts_cuda_simulate_graph_destroy(g_a)
    hook_lib.cbts_cuda_simulate_graph_destroy(g_b)

    for idx in range(1400):
        hook_lib.cbts_cuda_simulate_launch(
            f"big_{idx:04d}_{'x' * 200}".encode(), ctypes.c_void_p(0)
        )
    big_hits, big_ov = portal_tracker.drain_with_status()
    assert not big_ov
    assert sum(1 for h in big_hits if h.startswith("cuda_kernel:big_")) == 1400

    hook_lib.cbts_cuda_simulate_launch(("z" * 1200).encode(), ctypes.c_void_p(0))
    _ov_hits, had_ov = portal_tracker.drain_with_status()
    assert had_ov is True


def test_real_cpython_non_basetype_heap_class_and_subclass_zero_mutation(tmp_path: Path) -> None:
    """Verify `pybind11`/`nanobind`-style non-`BASETYPE` heap types (`LlmRequest` ABI) never break `__new__`."""
    import importlib.util
    import sysconfig

    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    py_inc = sysconfig.get_paths().get("include", "")
    if not cc or not py_inc or not (Path(py_inc) / "Python.h").is_file():
        pytest.skip("C compiler and Python.h required to build real CPython heap-type extension")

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
    long v = 7;
    if (!PyArg_ParseTuple(args, "|l", &v)) return -1;
    self->val = v;
    return 0;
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
    {Py_tp_methods, HeapReq_methods},
    {Py_tp_getset, HeapReq_getset},
    {0, NULL}
};

/* Exact pybind11/nanobind LlmRequest flags: heap type WITHOUT Py_TPFLAGS_BASETYPE! */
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

    spec = importlib.util.spec_from_file_location("tensorrt_llm._cbts_fake_pybind", so_path)
    assert spec and spec.loader
    ext_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext_mod)

    # Simulate `pybind11_static_property` / `nb_static_property` enum/constant descriptor on a class:
    # wrapping it with `property(...)` would turn `EnumLike.HALF` into `<property object>`!
    class _StaticEnumDescr:
        def __init__(self, value: int) -> None:
            self._value = value

        def __get__(self, inst: object, owner: object = None) -> int:
            return self._value

    class EnumLike:
        HALF = _StaticEnumDescr(2)

    import enum

    class BoundIntEnum(enum.IntEnum):
        FAST = 1

    ext_mod.EnumLike = EnumLike  # type: ignore[attr-defined]
    ext_mod.BoundIntEnum = BoundIntEnum  # type: ignore[attr-defined]

    orig_free_op = ext_mod.free_op
    orig_new = ext_mod.LlmRequestLike.__dict__["__new__"]

    instrument_binding_module(ext_mod)

    # Zero mutation on C module callables, C heap-type `__new__`, and class-level static descriptors,
    # and `Enum._member_type_` (`int` / `object`) must never pollute `_REGISTERED_PORTAL_TYPES`!
    from cbts.coverage.collection import native_runtime as nr_mod

    assert object not in nr_mod._REGISTERED_PORTAL_TYPES
    assert int not in nr_mod._REGISTERED_PORTAL_TYPES
    assert ext_mod.free_op is orig_free_op
    assert ext_mod.LlmRequestLike.__dict__["__new__"] is orig_new
    assert ext_mod.EnumLike.HALF == 2
    assert ext_mod.LlmRequestLike.val is not None

    class PySubAgent(ext_mod.BaseAgentLike):
        pass

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    tracker = PyStartTracker([str(ext_dir)], str(cov_dir), stage="S_HEAP", tool_id=2)
    assert tracker.start()
    try:
        tracker.switch_test_context("t_heap")
        req = ext_mod.LlmRequestLike(12)
        assert req.compute(8) == 20
        # Both class and instance invocations of METH_STATIC work without binding bogus `self`
        assert ext_mod.LlmRequestLike.static_ping(3) == 30
        assert req.static_ping(4) == 40
        sub = PySubAgent()
        assert sub.transfer() == 99
        assert ext_mod.free_op(5) == 105
        # Separate context verifying `PyGetSetDef` read (`req.val`) records `LlmRequestLike.val`
        tracker.switch_test_context("t_getset_only")
        assert req.val == 12
        tracker.switch_test_context(None)
    finally:
        tracker.stop()

    so_name = so_path.name
    portals = {
        qual
        for (fpath, qual) in tracker._data.get("t_heap", set())
        if fpath == NATIVE_PORTAL_SENTINEL
    }
    assert f"portal:{so_name}:LlmRequestLike.__init__" in portals
    assert f"portal:{so_name}:LlmRequestLike.compute" in portals
    assert f"portal:{so_name}:LlmRequestLike.static_ping" in portals
    assert f"portal:{so_name}:BaseAgentLike.__init__" in portals
    assert f"portal:{so_name}:BaseAgentLike.transfer" in portals
    assert f"portal:{so_name}:free_op" in portals
    getset_portals = {
        qual
        for (fpath, qual) in tracker._data.get("t_getset_only", set())
        if fpath == NATIVE_PORTAL_SENTINEL
    }
    assert f"portal:{so_name}:LlmRequestLike.val" in getset_portals


def test_atomic_hook_build_and_pystart_report_records_commit_meta(tmp_path: Path) -> None:
    """Verify atomic `.so` compilation leaves no `.tmp-*` artifacts and `pystart-report` records `commit`."""
    from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
    from cbts.coverage.collection.compact_db import write_leaf_database
    from click.testing import CliRunner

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
        ["git", "-C", str(fake_repo), "commit", "-m", "init"], check=True, capture_output=True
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
