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
"""Unit tests for `cbts.coverage.collection.native_build_graph` using real ELF builds."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import group as collection_group
from cbts.coverage.collection.native_build_graph import (
    NativeBuildGraph,
    build_native_graph,
    iter_ar_members,
    parse_elf_bytes,
    prepare_cmake_file_api,
    restore_symbol,
)

pytestmark = pytest.mark.cpu_only


def _require_cxx() -> tuple[str, str]:
    cxx = shutil.which("g++") or shutil.which("c++")
    ar = shutil.which("ar")
    if not cxx or not ar:
        pytest.skip("g++ and ar are required for native ELF build-graph tests")
    return cxx, ar


def _compiled_host_arch(elf_path: Path) -> str:
    facts = parse_elf_bytes(elf_path.read_bytes(), elf_path.name)
    assert facts is not None and facts.host_arch in ("x86_64", "aarch64")
    return facts.host_arch


def _patch_elf_as_cuda_cubin(elf_bytes: bytes, entry_names: set[str]) -> bytes:
    """Convert a 64-bit little-endian ELF into an `EM_CUDA` (190) cubin marking `entry_names` with `STO_CUDA_ENTRY`."""
    buf = bytearray(elf_bytes)
    assert buf[:4] == b"\x7fELF" and buf[4] == 2 and buf[5] == 1
    buf[18:20] = (190).to_bytes(2, "little")
    (e_shoff,) = struct.unpack_from("<Q", buf, 40)
    e_shentsize, e_shnum = struct.unpack_from("<HH", buf, 58)
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", buf, e_shoff + i * e_shentsize) for i in range(e_shnum)
    ]
    for sh in shdrs:
        sh_type, sh_off, sh_sz, sh_link, sh_entsz = sh[1], sh[4], sh[5], sh[6], sh[9]
        if sh_type != 2 or not (0 <= sh_link < len(shdrs)):
            continue
        str_off, str_sz = shdrs[sh_link][4], shdrs[sh_link][5]
        strtab = bytes(buf[str_off : str_off + str_sz])
        step = sh_entsz or 24
        for sym_i in range(sh_sz // step):
            pos = sh_off + sym_i * step
            (st_name,) = struct.unpack_from("<I", buf, pos)
            end_z = strtab.find(b"\x00", st_name)
            sname = strtab[st_name:end_z].decode("utf-8", errors="replace") if st_name else ""
            if sname in entry_names:
                buf[pos + 5] |= 0x10
            else:
                buf[pos + 5] &= ~0x10
    return bytes(buf)


def test_build_graph_real_elf_polymorphism_archive_and_init_array(tmp_path: Path) -> None:
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "include").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "kernels").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "thop").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "runtime").mkdir(parents=True)
    (repo / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "qwen" / "csrc").mkdir(
        parents=True
    )

    qfile = prepare_cmake_file_api(bdir)
    assert qfile.is_file()

    # 1. Polymorphic base header + computed `#include MACRO_HDR`
    base_h = repo / "cpp" / "include" / "base_runner.h"
    base_h.write_text(
        "struct BaseRunner {\n"
        "    virtual ~BaseRunner() = default;\n"
        "    virtual int step(int x) = 0;\n"
        "};\n"
        "BaseRunner* create_runner();\n",
        encoding="utf-8",
    )
    secret_h = repo / "cpp" / "include" / "secret_math.h"
    secret_h.write_text("inline int add_secret(int x) { return x + 7; }\n", encoding="utf-8")

    # 2. Derived class in `derived.cpp` implementing `BaseRunner::step`, plus static `.a` leaf
    archive_leaf_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "archive_leaf.cpp"
    archive_leaf_cpp.write_text(
        "int archive_compute(int v) { return v * 3; }\n"
        "void __device_stub__kda_decode_kernel(int* p) { if (p) *p = 1; }\n",
        encoding="utf-8",
    )
    derived_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "derived_runner.cpp"
    derived_cpp.write_text(
        '#define TARGET_HDR "secret_math.h"\n'
        '#include "base_runner.h"\n'
        "#include TARGET_HDR\n"
        "int archive_compute(int v);\n"
        "struct DerivedRunner : BaseRunner {\n"
        "    int step(int x) override { return archive_compute(add_secret(x)); }\n"
        "};\n"
        "BaseRunner* create_runner() { return new DerivedRunner(); }\n",
        encoding="utf-8",
    )

    # 3. `op_entry.cpp` registering `"helix_" "op"` via macro concatenation + TorchLibraryInit
    op_entry_cpp = repo / "cpp" / "tensorrt_llm" / "thop" / "op_entry.cpp"
    op_entry_cpp.write_text(
        '#include "base_runner.h"\n'
        "namespace torch {\n"
        "struct Library {\n"
        "    void _def(const char* schema, int (*fn)(int));\n"
        "};\n"
        "namespace detail {\n"
        "struct TorchLibraryInit {\n"
        "    TorchLibraryInit(const char*, void (*fn)(Library&));\n"
        "};\n"
        "}} // namespace torch\n"
        "int run_helix_op(int x) {\n"
        "    BaseRunner* r = create_runner();\n"
        "    int out = r->step(x);\n"
        "    delete r;\n"
        "    return out;\n"
        "}\n"
        '#define OP_PREFIX "helix_"\n'
        "static void TORCH_LIBRARY_init_trtllm(torch::Library& m) {\n"
        '    m._def(OP_PREFIX "op(Tensor x) -> Tensor", &run_helix_op);\n'
        "}\n"
        'static torch::detail::TorchLibraryInit g_reg("trtllm", &TORCH_LIBRARY_init_trtllm);\n',
        encoding="utf-8",
    )

    # 4. Separate sibling target `lora_cache.cpp` WITH a real user static constructor (`C58`)
    lora_cpp = repo / "cpp" / "tensorrt_llm" / "runtime" / "lora_cache.cpp"
    lora_cpp.write_text(
        "int archive_compute(int v);\n"
        "int lora_boot_hook() { return archive_compute(14); }\n"
        "static int g_boot = lora_boot_hook();\n"
        "int get_boot() { return g_boot; }\n",
        encoding="utf-8",
    )

    # 5. Modeling V2 isolated `.so` source
    mv2_cpp = (
        repo
        / "tensorrt_llm"
        / "_torch"
        / "modeling_v2"
        / "models"
        / "qwen"
        / "csrc"
        / "qwen_op.cpp"
    )
    mv2_cpp.write_text('extern "C" int qwen_entry(int x) { return x + 1; }\n', encoding="utf-8")

    # Compile objects into CMake-style `.dir` paths + static `.a`
    obj_derived = bdir / "CMakeFiles" / "kernels_src.dir" / "derived_runner.cpp.o"
    obj_op = bdir / "CMakeFiles" / "th_common.dir" / "op_entry.cpp.o"
    obj_lora = bdir / "CMakeFiles" / "lora_src.dir" / "lora_cache.cpp.o"
    obj_mv2 = bdir / "CMakeFiles" / "mv2_qwen.dir" / "qwen_op.cpp.o"
    obj_leaf_tmp = tmp_path / "archive_leaf.o"
    lib_archive = repo / "cpp" / "tensorrt_llm" / "kernels" / "libprecompiled_leaf.a"
    for p in (obj_derived, obj_op, obj_lora, obj_mv2):
        p.parent.mkdir(parents=True, exist_ok=True)

    inc = f"-I{repo / 'cpp' / 'include'}"
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(archive_leaf_cpp), "-o", str(obj_leaf_tmp)],
        check=True,
    )
    subprocess.run([ar, "rcs", str(lib_archive), str(obj_leaf_tmp)], check=True)
    shutil.copy2(lib_archive, bdir / "libprecompiled_leaf.a")

    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", inc, "-c", str(derived_cpp), "-o", str(obj_derived)],
        check=True,
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", inc, "-c", str(op_entry_cpp), "-o", str(obj_op)],
        check=True,
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(lora_cpp), "-o", str(obj_lora)], check=True
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(mv2_cpp), "-o", str(obj_mv2)], check=True
    )

    # Emit CMake File API `codemodel-v2` reply JSONs
    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    reply.mkdir(parents=True, exist_ok=True)
    target_specs = [
        (
            "kernels_src::@1",
            "kernels_src",
            "OBJECT_LIBRARY",
            ["cpp/tensorrt_llm/kernels/derived_runner.cpp"],
            [str(obj_derived.relative_to(bdir))],
            [],
        ),
        (
            "th_common::@2",
            "th_common",
            "SHARED_LIBRARY",
            ["cpp/tensorrt_llm/thop/op_entry.cpp"],
            [str(obj_op.relative_to(bdir)), "libth_common.so"],
            ["kernels_src::@1"],
        ),
        (
            "lora_src::@3",
            "lora_src",
            "OBJECT_LIBRARY",
            ["cpp/tensorrt_llm/runtime/lora_cache.cpp"],
            [str(obj_lora.relative_to(bdir))],
            [],
        ),
        (
            "mv2_qwen::@4",
            "mv2_qwen",
            "SHARED_LIBRARY",
            ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"],
            [str(obj_mv2.relative_to(bdir)), "libtrtllm_mv2_qwen.so"],
            [],
        ),
    ]
    tgt_refs = []
    for tid, name, ttype, srcs, arts, deps in target_specs:
        jname = f"target-{name}.json"
        (reply / jname).write_text(
            json.dumps(
                {
                    "id": tid,
                    "name": name,
                    "type": ttype,
                    "sources": [{"path": s} for s in srcs],
                    "artifacts": [{"path": a} for a in arts],
                    "dependencies": [{"id": d} for d in deps],
                }
            ),
            encoding="utf-8",
        )
        tgt_refs.append({"id": tid, "name": name, "jsonFile": jname})

    (reply / "codemodel-v2-test.json").write_text(
        json.dumps({"configurations": [{"name": "Release", "targets": tgt_refs}]}),
        encoding="utf-8",
    )

    ninja_deps = (
        f"{obj_derived.relative_to(bdir)}: #deps 3, deps mtime 1 (VALID)\n"
        f"    {derived_cpp}\n"
        f"    {base_h}\n"
        f"    {secret_h}\n"
        f"{obj_op.relative_to(bdir)}: #deps 2, deps mtime 1 (VALID)\n"
        f"    {op_entry_cpp}\n"
        f"    {base_h}\n"
        f"{obj_lora.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n"
        f"    {lora_cpp}\n"
        f"{obj_mv2.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n"
        f"    {mv2_cpp}\n"
    )

    graph = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps)

    # Round-trip through `.json.gz`
    gz_path = tmp_path / "native_build_graph.json.gz"
    graph.save_json_gz(gz_path)
    reloaded = NativeBuildGraph.load_json_gz(gz_path)

    # 1) `torch_op:trtllm::helix_op` resolves macro-concatenated `.rodata` string -> `op_entry.cpp`
    #    -> polymorphic `DerivedRunner` (`derived_runner.cpp` + computed `secret_math.h`)!
    touched = reloaded.files_for_portal("torch_op:trtllm::helix_op")
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" in touched
    assert "cpp/include/base_runner.h" in touched
    assert "cpp/tensorrt_llm/kernels/derived_runner.cpp" in touched
    assert "cpp/include/secret_math.h" in touched
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" not in touched

    # 2) CUDA kernel stub `__device_stub__kda_decode_kernel` resolves `cuda_kernel:kda_decode_kernel`
    assert reloaded.portal_to_objects.get("cuda_kernel:kda_decode_kernel")

    # 3) `.init_array` static constructor detection:
    #    `lora_cache.cpp` (`static int g_boot = lora_boot_hook()`) IS flagged,
    #    whereas `op_entry.cpp` (`TorchLibraryInit` registration only) is NOT flagged!
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" not in reloaded.dlopen_initializer_files

    # 4) Directed CMake target cone drift checks:
    #    Sibling `lora_cache.cpp` does NOT conflict with `derived_runner.cpp`,
    #    while downstream consumer `op_entry.cpp` (`th_common` -> `kernels_src`) DOES conflict!
    assert not reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        ["cpp/tensorrt_llm/runtime/lora_cache.cpp"],
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        ["cpp/tensorrt_llm/thop/op_entry.cpp"],
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        ["cpp/tensorrt_llm/kernels/CMakeLists.txt"],
    )

    # 5) Modeling V2 family isolation & ELF host_arch auto-detection
    assert reloaded.host_archs in ({"x86_64"}, {"aarch64"})
    assert reloaded.mv2_family_files == {
        "qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"}
    }

    # 6) CLI `--prepare-query` smoke check
    runner = CliRunner()
    cli_bdir = tmp_path / "cli_build"
    res = runner.invoke(
        collection_group,
        [
            "native-build-graph",
            "--build-dir",
            str(cli_bdir),
            "--repo-root",
            str(repo),
            "--prepare-query",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (cli_bdir / ".cmake" / "api" / "v1" / "query" / "codemodel-v2").is_file()


def test_cpu_arch_fusion_with_per_arch_auxiliary_subgraphs() -> None:
    """Verify CPU fusion-first spine (`merge`) + per-CPU-arch `.o` subgraph resolution."""
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/thop/shared_op.cpp",
            "cpp/include/avx_simd.h",
        },
        object_files={
            "shared.o": {
                "cpp/tensorrt_llm/thop/shared_op.cpp",
                "cpp/include/avx_simd.h",
            }
        },
        portal_to_objects={"op_name:trtllm::simd_op": {"shared.o"}},
        file_target_cones={"cpp/tensorrt_llm/thop/shared_op.cpp": (("t_x86",), ("t_x86", "t_th"))},
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={
            "cpp/tensorrt_llm/thop/shared_op.cpp",
            "cpp/include/neon_simd.h",
            "cpp/tensorrt_llm/kernels/sm121_only.cu",
        },
        object_files={
            "shared.o": {
                "cpp/tensorrt_llm/thop/shared_op.cpp",
                "cpp/include/neon_simd.h",
            },
            "sm121.o": {"cpp/tensorrt_llm/kernels/sm121_only.cu"},
        },
        portal_to_objects={
            "op_name:trtllm::simd_op": {"shared.o"},
            "cuda_kernel:sm121_gemm": {"sm121.o"},
        },
        file_target_cones={"cpp/tensorrt_llm/thop/shared_op.cpp": (("t_arm",), ("t_arm", "t_th"))},
        dlopen_initializer_files={"cpp/tensorrt_llm/kernels/sm121_only.cu"},
    )

    fused = NativeBuildGraph.merge([g_x86, g_arm])
    assert fused.host_archs == {"x86_64", "aarch64"}
    # Primary fusion: `known_files`, `dlopen_initializer_files`, and `file_target_cones` unioned!
    assert "cpp/include/avx_simd.h" in fused.known_files
    assert "cpp/include/neon_simd.h" in fused.known_files
    assert "cpp/tensorrt_llm/kernels/sm121_only.cu" in fused.dlopen_initializer_files
    assert fused.file_target_cones["cpp/tensorrt_llm/thop/shared_op.cpp"] == (
        ("t_arm", "t_x86"),
        ("t_arm", "t_th", "t_x86"),
    )

    # Auxiliary per-arch `.o` subgraphs: x86_64 stage sees `avx_simd.h` (not `neon_simd.h`),
    # aarch64 stage sees `neon_simd.h` (not `avx_simd.h`), while arch-only `sm121_gemm` resolves cleanly!
    assert fused.files_for_portal("torch_op:trtllm::simd_op", host_arch="x86_64") == {
        "cpp/tensorrt_llm/thop/shared_op.cpp",
        "cpp/include/avx_simd.h",
    }
    assert fused.files_for_portal("torch_op:trtllm::simd_op", host_arch="aarch64") == {
        "cpp/tensorrt_llm/thop/shared_op.cpp",
        "cpp/include/neon_simd.h",
    }
    assert fused.files_for_portal("cuda_kernel:sm121_gemm", host_arch="aarch64") == {
        "cpp/tensorrt_llm/kernels/sm121_only.cu"
    }
    # Without `host_arch`, falls back to the conservative fused union across both CPU architectures
    assert fused.files_for_portal("torch_op:trtllm::simd_op") == {
        "cpp/tensorrt_llm/thop/shared_op.cpp",
        "cpp/include/avx_simd.h",
        "cpp/include/neon_simd.h",
    }


def test_general_symbol_self_repair_and_sub_tu_function_isolation(tmp_path: Path) -> None:
    """Verify zero-hardcoded symbol self-repair and sub-TU `obj#sym` call-graph precision."""
    # 1) Generic wrapper + ABI tag + compiler clone + ELF version self-repair (zero hardcoded names)
    p1 = restore_symbol(
        "_ZN12tensorrt_llm7kernels31__any_vendor_stub__my_gemm_kernB5cxx11EPf.isra.0@@VERS_1"
    )
    assert p1.had_stub_wrapper
    assert p1.repaired_mangled == "_ZN12tensorrt_llm7kernels12my_gemm_kernEPf"
    assert p1.qualified_name == "tensorrt_llm::kernels::my_gemm_kern"
    assert p1.leaf_name == "my_gemm_kern"

    # 2) Sub-TU function-level isolation on real `g++`-compiled `.o`s:
    #    `shared_util.cpp` defines BOTH `used_helper()` (-> `leaf_a.cpp`) AND
    #    `unused_helper()` (-> `leaf_b.cpp`). Calling `entry_c` (-> `used_helper()`)
    #    must reach `shared_util.cpp` + `leaf_a.cpp`, WITHOUT falsely pulling in `leaf_b.cpp`!
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    src_dir = repo / "cpp" / "tensorrt_llm" / "common"
    src_dir.mkdir(parents=True)
    obj_dir = bdir / "CMakeFiles" / "common_src.dir"
    obj_dir.mkdir(parents=True)

    leaf_a = src_dir / "leaf_a.cpp"
    leaf_b = src_dir / "leaf_b.cpp"
    util_cpp = src_dir / "shared_util.cpp"
    entry_cpp = src_dir / "entry.cpp"

    leaf_a.write_text("int leaf_a_fn(int x) { return x + 10; }\n", encoding="utf-8")
    leaf_b.write_text("int leaf_b_fn(int x) { return x + 20; }\n", encoding="utf-8")
    util_cpp.write_text(
        "int leaf_a_fn(int);\nint leaf_b_fn(int);\n"
        "int used_helper(int x) { return leaf_a_fn(x); }\n"
        "int unused_helper(int x) { return leaf_b_fn(x); }\n",
        encoding="utf-8",
    )
    entry_cpp.write_text(
        'int used_helper(int);\nextern "C" int entry_portal(int x) { return used_helper(x); }\n',
        encoding="utf-8",
    )

    deps_lines: list[str] = []
    for sp in (leaf_a, leaf_b, util_cpp, entry_cpp):
        op = obj_dir / f"{sp.name}.o"
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(sp), "-o", str(op)], check=True
        )
        deps_lines.append(f"{op.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n    {sp}")

    graph = build_native_graph(bdir, repo, ninja_deps_text="\n".join(deps_lines))
    reached = graph.files_for_portal("portal:libcommon.so:entry_portal")
    assert "cpp/tensorrt_llm/common/entry.cpp" in reached
    assert "cpp/tensorrt_llm/common/shared_util.cpp" in reached
    assert "cpp/tensorrt_llm/common/leaf_a.cpp" in reached
    assert "cpp/tensorrt_llm/common/leaf_b.cpp" not in reached


def test_codemodel_backtrace_graph_drift_isolation_and_weak_hook_detection(tmp_path: Path) -> None:
    """Verify `backtraceGraph` CMake target-cone scoping and non-COMDAT `STB_WEAK` hook extraction."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    cpp_root = repo / "cpp"
    bdir = cpp_root / "build"
    reply_dir = bdir / ".cmake" / "api" / "v1" / "reply"
    reply_dir.mkdir(parents=True)

    kda_dir = cpp_root / "tensorrt_llm" / "kernels" / "kda"
    mla_dir = cpp_root / "tensorrt_llm" / "flash_mla"
    cmake_mod_dir = cpp_root / "cmake" / "modules"
    kda_dir.mkdir(parents=True)
    mla_dir.mkdir(parents=True)
    cmake_mod_dir.mkdir(parents=True)

    for script_p in (
        cpp_root / "CMakeLists.txt",
        cpp_root / "tensorrt_llm" / "kernels" / "CMakeLists.txt",
        kda_dir / "CMakeLists.txt",
        mla_dir / "CMakeLists.txt",
        cmake_mod_dir / "cuda_configuration.cmake",
        cmake_mod_dir / "visual_gen.cmake",
    ):
        script_p.parent.mkdir(parents=True, exist_ok=True)
        script_p.write_text("# cmake\n", encoding="utf-8")

    kda_cpp = kda_dir / "kdaDecode.cpp"
    mla_cpp = mla_dir / "flashMla.cpp"
    kda_cpp.write_text(
        "inline int comdat_inline_helper(int v) { return v + 1; }\n"
        "__attribute__((weak)) int custom_weak_hook(int v) { return v; }\n"
        "int run_kda(int v) { return comdat_inline_helper(v) + custom_weak_hook(v); }\n",
        encoding="utf-8",
    )
    mla_cpp.write_text("int run_mla(int v) { return v * 2; }\n", encoding="utf-8")

    kda_obj = bdir / "CMakeFiles" / "kda_src.dir" / "kdaDecode.cpp.o"
    mla_obj = bdir / "CMakeFiles" / "flash_mla_mod.dir" / "flashMla.cpp.o"
    kda_obj.parent.mkdir(parents=True)
    mla_obj.parent.mkdir(parents=True)
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(kda_cpp), "-o", str(kda_obj)], check=True
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(mla_cpp), "-o", str(mla_obj)], check=True
    )

    (reply_dir / "codemodel-v2-test.json").write_text(
        json.dumps(
            {
                "paths": {"source": str(cpp_root), "build": str(bdir)},
                "configurations": [
                    {
                        "name": "Release",
                        "targets": [
                            {"id": "kda_src::@1", "jsonFile": "target-kda_src.json"},
                            {"id": "th_common::@2", "jsonFile": "target-th_common.json"},
                            {"id": "flash_mla_mod::@3", "jsonFile": "target-flash_mla.json"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (reply_dir / "target-kda_src.json").write_text(
        json.dumps(
            {
                "id": "kda_src::@1",
                "name": "kda_src",
                "type": "OBJECT_LIBRARY",
                "paths": {
                    "source": "tensorrt_llm/kernels/kda",
                    "build": "tensorrt_llm/kernels/kda",
                },
                "sources": [{"path": "tensorrt_llm/kernels/kda/kdaDecode.cpp"}],
                "artifacts": [{"path": str(kda_obj.relative_to(bdir))}],
                "backtraceGraph": {
                    "files": [
                        "tensorrt_llm/kernels/kda/CMakeLists.txt",
                        "cmake/modules/cuda_configuration.cmake",
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (reply_dir / "target-th_common.json").write_text(
        json.dumps(
            {
                "id": "th_common::@2",
                "name": "th_common",
                "type": "SHARED_LIBRARY",
                "paths": {"source": "tensorrt_llm/thop", "build": "tensorrt_llm/thop"},
                "dependencies": [{"id": "kda_src::@1"}],
                "artifacts": [{"path": "libth_common.so"}],
                "backtraceGraph": {"files": ["CMakeLists.txt"]},
            }
        ),
        encoding="utf-8",
    )
    (reply_dir / "target-flash_mla.json").write_text(
        json.dumps(
            {
                "id": "flash_mla_mod::@3",
                "name": "flash_mla_mod",
                "type": "MODULE_LIBRARY",
                "paths": {"source": "tensorrt_llm/flash_mla", "build": "tensorrt_llm/flash_mla"},
                "sources": [{"path": "tensorrt_llm/flash_mla/flashMla.cpp"}],
                "artifacts": [{"path": str(mla_obj.relative_to(bdir))}],
                "backtraceGraph": {
                    "files": [
                        "tensorrt_llm/flash_mla/CMakeLists.txt",
                        "cmake/modules/visual_gen.cmake",
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    deps_txt = (
        f"{kda_obj.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n    {kda_cpp}\n"
        f"{mla_obj.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n    {mla_cpp}\n"
    )
    graph = build_native_graph(bdir, repo, ninja_deps_text=deps_txt)
    kda_rel = "cpp/tensorrt_llm/kernels/kda/kdaDecode.cpp"

    # CMake scripts stay out of `known_files` (Gate 1 still declines direct PR CMake edits)
    assert "cpp/tensorrt_llm/flash_mla/CMakeLists.txt" not in graph.known_files
    assert "cpp/tensorrt_llm/flash_mla/CMakeLists.txt" in graph.file_target_cones

    # Unrelated sibling `flash_mla/CMakeLists.txt`, `visual_gen.cmake`, and out-of-scope Makefiles do NOT conflict!
    assert not graph.has_target_cone_conflict(
        kda_rel,
        [
            "cpp/tensorrt_llm/flash_mla/CMakeLists.txt",
            "cpp/cmake/modules/visual_gen.cmake",
            "docs/Makefile",
            "cpp/micro_benchmarks/CMakeLists.txt",
        ],
    )
    # Parent directory `CMakeLists.txt`, own `kda/CMakeLists.txt`, shared `.cmake`, and untracked new CMake DO conflict!
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/kda/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/cmake/modules/cuda_configuration.cmake"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/brand_new/CMakeLists.txt"])

    # Non-COMDAT `__attribute__((weak))` hook is captured, while ODR COMDAT `inline` helper is excluded!
    assert "custom_weak_hook" in graph.weak_hook_symbols
    assert "comdat_inline_helper" not in graph.weak_hook_symbols


def test_indirect_init_array_ifunc_and_portal_disambiguation(tmp_path: Path) -> None:
    """Verify `.init_array` indirect pointer/vtable traversal, 1-char strings, and `owner_cls | leaf`."""
    from cbts.coverage.collection.native_build_graph import parse_elf_bytes

    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    src_dir = repo / "cpp" / "tensorrt_llm" / "thop"
    src_dir.mkdir(parents=True)
    obj_dir = bdir / "CMakeFiles" / "th_common.dir"
    obj_dir.mkdir(parents=True)

    # 1) Indirect `static` function-pointer + virtual dispatch inside `.init_array` + 1-char `"x"` registration
    ind_cpp = src_dir / "indirect_boot.cpp"
    ind_obj = obj_dir / "indirect_boot.cpp.o"
    ind_cpp.write_text(
        "int hidden_boot_fn() { return 42; }\n"
        "static int (* volatile g_fp)() = &hidden_boot_fn;\n"
        "struct BaseInit { virtual int vboot() = 0; };\n"
        "struct DerivedInit : BaseInit { int vboot() override { return g_fp(); } };\n"
        "static int run_v(BaseInit* b) { return b->vboot(); }\n"
        "static DerivedInit g_der;\n"
        "static int g_run = run_v(&g_der);\n"
        'extern "C" const char* single_char_reg() { return "z"; }\n',
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O2", "-fPIC", "-c", str(ind_cpp), "-o", str(ind_obj)], check=True
    )
    facts = parse_elf_bytes(ind_obj.read_bytes(), "indirect_boot.o")
    assert facts is not None
    assert any("hidden_boot_fn" in s for s in facts.init_called_symbols)
    assert "z" in facts.registration_strings

    # 2) `owner_cls | leaf` union in `files_for_portal`: renamed class `PyAlias` with inlined `.f()`
    #    must not stop early on an unrelated `leaf='f'` in another TU!
    g = NativeBuildGraph(
        known_files={"cpp/a_unrel.cpp", "cpp/b_alias.cpp"},
        object_files={
            "a.o": {"cpp/a_unrel.cpp"},
            "b.o": {"cpp/b_alias.cpp"},
        },
        portal_to_objects={
            "sym:f": {"a.o"},
            "op_name:PyAlias": {"b.o"},
        },
    )
    assert g.files_for_portal("portal:libbindings.so:PyAlias.f") == {
        "cpp/a_unrel.cpp",
        "cpp/b_alias.cpp",
    }


def _compress_zstd_via_libzstd(raw: bytes) -> bytes:
    import ctypes

    from cbts.coverage.collection import native_build_graph as nbg

    lib = nbg._load_libzstd()
    if lib is None:
        pytest.skip("libzstd.so.1 is required to synthesize .cubin.tar.zst test fixtures")
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    cap = int(lib.ZSTD_compressBound(len(raw)))
    dst = (ctypes.c_char * cap)()
    src = ctypes.create_string_buffer(raw, len(raw))
    written = int(lib.ZSTD_compress(dst, cap, src, len(raw), 1))
    assert not lib.ZSTD_isError(written)
    return bytes(memoryview(dst)[:written])


def test_cubin_tar_zst_extraction_without_zstd_cli_and_fail_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `EM_CUDA` `STO_CUDA_ENTRY` cubin extraction (#60), `libzstd` streaming, and fail-loud."""
    import io
    import sys
    import tarfile

    from cbts.coverage.collection import native_build_graph as nbg

    cxx, _ar = _require_cxx()
    cubin_src = tmp_path / "fmha_stub.cpp"
    cubin_raw_o = tmp_path / "fmha_sm80.raw.o"
    cubin_src.write_text(
        'extern "C" void fmha_sm80_kernel_entry(float* p) { if (p) *p = 1.0f; }\n'
        "namespace cubin_pkg {\n"
        "__attribute__((noinline, used)) void shared_token(float* p) { if (p) *p = 2.0f; }\n"
        "__attribute__((noinline, used)) static void unmarked_device_helper(float* p) { (void)p; }\n"
        "extern const int mangled_device_lut[4] = {1, 2, 3, 4};\n"
        "}\n"
        'extern "C" int data_only_export = 9;\n',
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-c", str(cubin_src), "-o", str(cubin_raw_o)], check=True
    )
    elf_bytes = _patch_elf_as_cuda_cubin(
        cubin_raw_o.read_bytes(),
        {"fmha_sm80_kernel_entry", "_ZN9cubin_pkg12shared_tokenEPf"},
    )

    # Build a multi-hundred-KB tar archive (> _ZSTD_OUT_CHUNK_BYTES = 256 KiB) to exercise
    # multi-iteration streaming output buffers AND concatenated multi-frame Zstandard streams.
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
        pad = b"\x00" * 300_000
        pad_info = tarfile.TarInfo(name="padding.bin")
        pad_info.size = len(pad)
        tf.addfile(pad_info, io.BytesIO(pad))

        cubin_info = tarfile.TarInfo(name="kernels/fmha_sm80.cubin")
        cubin_info.size = len(elf_bytes)
        tf.addfile(cubin_info, io.BytesIO(elf_bytes))

    tar_bytes = tar_buf.getvalue()
    mid = len(tar_bytes) // 2
    zst_multi_frame = _compress_zstd_via_libzstd(tar_bytes[:mid]) + _compress_zstd_via_libzstd(
        tar_bytes[mid:]
    )
    archive_path = tmp_path / "fmha_sm80.cubin.tar.zst"
    archive_path.write_bytes(zst_multi_frame)

    # 1) Block optional Python wheels AND `zstd` CLI (exact official TRT-LLM container layout):
    #    extraction must succeed purely in-process via `libzstd.so.1`!
    orig_which = shutil.which
    monkeypatch.setitem(sys.modules, "zstandard", None)
    monkeypatch.setitem(sys.modules, "compression", None)
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    monkeypatch.setattr(
        nbg.shutil,
        "which",
        lambda cmd, *a, **kw: None if cmd == "zstd" else orig_which(cmd, *a, **kw),
    )
    kernels = nbg.extract_cubin_tar_zst_kernels(archive_path)
    assert kernels == {"fmha_sm80_kernel_entry", "_ZN9cubin_pkg12shared_tokenEPf"}
    assert "data_only_export" not in kernels
    assert not any("unmarked_device_helper" in k for k in kernels)
    assert not any("mangled_device_lut" in k for k in kernels)

    #    Also verify exact `_ZSTD_OUT_CHUNK_BYTES` (256 KiB / 512 KiB) frame boundaries,
    #    multi-frame exact-chunk streams, valid empty frames, and truncated frames in `libzstd`:
    exact_chunk = b"\x5a\xa5\x12\x34" * (nbg._ZSTD_OUT_CHUNK_BYTES // 4)
    assert nbg._decompress_zstd_bytes(_compress_zstd_via_libzstd(exact_chunk)) == exact_chunk
    exact_2x = exact_chunk * 2
    zst_exact_2x = _compress_zstd_via_libzstd(exact_2x)
    assert nbg._decompress_zstd_bytes(zst_exact_2x) == exact_2x
    assert (
        nbg._decompress_zstd_bytes(
            _compress_zstd_via_libzstd(exact_chunk) + _compress_zstd_via_libzstd(exact_chunk)
        )
        == exact_2x
    )
    assert nbg._decompress_zstd_bytes(_compress_zstd_via_libzstd(b"")) == b""
    with pytest.raises(ValueError, match="incomplete or truncated"):
        nbg._decompress_zstd_bytes(b"")
    with pytest.raises(ValueError):
        nbg._decompress_zstd_bytes(zst_exact_2x[:-3])

    # 2) If `libzstd.so.1` is also absent, `cmake -E tar xf` fallback extracts the cubin cleanly
    if orig_which("cmake"):
        single_frame_path = tmp_path / "fmha_single.cubin.tar.zst"
        single_frame_path.write_bytes(_compress_zstd_via_libzstd(tar_bytes))
        monkeypatch.setattr(nbg, "_decompress_zstd_bytes", lambda _b: None)
        kernels_cmake = nbg.extract_cubin_tar_zst_kernels(single_frame_path)
        assert "fmha_sm80_kernel_entry" in kernels_cmake

    # 3) Unpulled Git LFS text pointer cleanly returns `set()` without failing
    lfs_ptr = tmp_path / "unpulled.cubin.tar.zst"
    lfs_ptr.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "size 98765\n",
        encoding="utf-8",
    )
    assert nbg.extract_cubin_tar_zst_kernels(lfs_ptr) == set()

    # 4) Corrupt binary archive or missing all decompressors raises `RuntimeError` (never silent!)
    corrupt_path = tmp_path / "corrupt.cubin.tar.zst"
    corrupt_path.write_bytes(b"\x28\xb5\x2f\xfd\xff\x00\x11\x22corrupt_payload")
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="Failed to extract cubin archive"):
        nbg.extract_cubin_tar_zst_kernels(corrupt_path)

    with monkeypatch.context() as mp:
        mp.setattr(nbg, "_decompress_zstd_bytes", lambda _cmd: None)
        mp.setattr(nbg.shutil, "which", lambda _cmd, *a, **kw: None)
        with pytest.raises(RuntimeError, match="no Zstandard decompressor available"):
            nbg.extract_cubin_tar_zst_kernels(archive_path)

    # 5) Full graph check (#60):
    #    - `GLOBAL OBJECT` `shared_token` in a data cubin and leaf-name collision
    #      `cubin_pkg::shared_token` must NOT hijack a `sym:`-only host match `shared_token`!
    #    - Ordinary `sym:` lookup finds unmarked local/host helpers & mangled data symbols on host,
    #      NEVER cubin nonentries or cubins.
    #    - When a host registration literal shares a verified cubin entry's raw name, exact lookup
    #      returns the union of BOTH the cubin and the host object!
    repo = tmp_path / "cuda_repo"
    bdir = repo / "cpp" / "build"
    kdir = repo / "cpp" / "tensorrt_llm" / "kernels"
    kdir.mkdir(parents=True)
    bdir.mkdir(parents=True)

    data_cubin_src = tmp_path / "data_cubin.cpp"
    data_cubin_o = tmp_path / "data_cubin.o"
    data_cubin_src.write_text('extern "C" int shared_token = 77;\n', encoding="utf-8")
    subprocess.run([cxx, "-O1", "-c", str(data_cubin_src), "-o", str(data_cubin_o)], check=True)
    (kdir / "data_only.cubin").write_bytes(
        _patch_elf_as_cuda_cubin(data_cubin_o.read_bytes(), set())
    )
    (kdir / "real_kern.cubin").write_bytes(elf_bytes)

    host_cpp = kdir / "host_launcher.cpp"
    host_o = bdir / "host_launcher.cpp.o"
    host_cpp.write_text(
        'extern "C" void shared_token() {}\n'
        "namespace host_pkg {\n"
        "void unmarked_device_helper() {}\n"
        "extern const int mangled_device_lut[2] = {5, 6};\n"
        "}\n"
        'extern "C" const char* host_reg_ref() { return "fmha_sm80_kernel_entry"; }\n',
        encoding="utf-8",
    )
    subprocess.run([cxx, "-O1", "-fPIC", "-c", str(host_cpp), "-o", str(host_o)], check=True)
    h_arch = _compiled_host_arch(host_o)
    cg = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=f"host_launcher.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {host_cpp}\n",
        host_arch=h_arch,
    )
    assert cg.files_for_portal("cuda_kernel:shared_token", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("cuda_kernel:fmha_sm80_kernel_entry", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/real_kern.cubin",
        "cpp/tensorrt_llm/kernels/host_launcher.cpp",
    }
    assert cg.files_for_portal("sym:unmarked_device_helper", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("sym:_ZN8host_pkg18mangled_device_lutE", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("sym:fmha_sm80_kernel_entry", host_arch=h_arch) == set()


def test_compact_v2_interned_schema_lossless_equivalence_and_v1_compat(tmp_path: Path) -> None:
    """Verify `native-build-graph-v2` interning + dead-unit pruning is 100% lossless and reads v1."""
    base_obj = "CMakeFiles/tensorrt_llm.dir/kernels/cutlass_kernels/moe_gemm/moe_gemm_fp16.cu.o"
    poly_objs = {
        f"CMakeFiles/tensorrt_llm.dir/kernels/derived_impl_{i:03d}.cu.o" for i in range(60)
    }
    known_files = {"cpp/tensorrt_llm/kernels/moe_gemm.cu"} | {
        f"cpp/tensorrt_llm/kernels/derived_{i:03d}.cu" for i in range(60)
    }
    object_files = {base_obj: {"cpp/tensorrt_llm/kernels/moe_gemm.cu"}}
    for idx, pobj in enumerate(sorted(poly_objs)):
        object_files[pobj] = {f"cpp/tensorrt_llm/kernels/derived_{idx:03d}.cu"}

    # Construct both an un-hubbed naive v1 dict (Cartesian product) and the hubbed + pruned v2 graph
    naive_fwd: dict[str, set[str]] = {}
    hub_fwd: dict[str, set[str]] = {f"{base_obj}#<shared>": set(poly_objs)}
    portals: dict[str, set[str]] = {}
    for fn_i in range(80):
        sym = f"_ZN12tensorrt_llm7kernels15moe_gemm_runnerILi{fn_i}EEEvPfS2_"
        uid = f"{base_obj}#{sym}"
        naive_fwd[uid] = set(poly_objs)
        hub_fwd[uid] = {f"{base_obj}#<shared>"}
        if fn_i < 20:
            for alias in (sym, f"moe_gemm_runner_{fn_i}", f"so_sym:libth_common.so:{sym}"):
                portals[f"sym:{alias}"] = {uid}

    g_naive = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files=set(known_files),
        object_files={k: set(v) for k, v in object_files.items()},
        object_forward_deps=naive_fwd,
        portal_to_objects={k: set(v) for k, v in portals.items()},
        file_target_cones={
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": (("th_common",), ("th_common",))
        },
        mv2_family_files={"qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"}},
        weak_hook_symbols={"weak_hook_a"},
    )
    g_v2 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files=set(known_files),
        object_files={k: set(v) for k, v in object_files.items()},
        object_forward_deps=hub_fwd,
        portal_to_objects={k: set(v) for k, v in portals.items()},
        file_target_cones={
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": (("th_common",), ("th_common",))
        },
        mv2_family_files={"qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"}},
        weak_hook_symbols={"weak_hook_a"},
    )
    g_v2.prune_unreachable_units()

    # Compare raw JSON sizes: v1 naive Cartesian strings vs v2 interned + hub + pruned
    v1_dict = {
        "schema": "native-build-graph-v1",
        "host_archs": sorted(g_naive.host_archs),
        "known_files": sorted(g_naive.known_files),
        "object_files": {k: sorted(v) for k, v in g_naive.object_files.items()},
        "object_forward_deps": {k: sorted(v) for k, v in g_naive.object_forward_deps.items()},
        "portal_to_objects": {k: sorted(v) for k, v in g_naive.portal_to_objects.items()},
        "file_target_cones": {
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": [["th_common"], ["th_common"]]
        },
        "dlopen_initializer_files": [],
        "mv2_family_files": {"qwen": ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"]},
        "weak_hook_symbols": ["weak_hook_a"],
    }
    raw_v1_bytes = len(json.dumps(v1_dict, separators=(",", ":")).encode("utf-8"))
    gz_v2_path = tmp_path / "compact_v2.json.gz"
    g_v2.save_json_gz(gz_v2_path)
    raw_v2_bytes = len(json.dumps(g_v2.to_dict(), separators=(",", ":")).encode("utf-8"))
    assert raw_v2_bytes * 10 < raw_v1_bytes

    # Backward compatibility with v1 AND lossless query equivalence on v2 + multi-arch merge
    loaded_v1 = NativeBuildGraph.from_dict(v1_dict)
    loaded_v2 = NativeBuildGraph.load_json_gz(gz_v2_path)
    assert loaded_v2.known_files == loaded_v1.known_files
    assert loaded_v2.object_files == loaded_v1.object_files
    assert loaded_v2.file_target_cones == loaded_v1.file_target_cones
    assert loaded_v2.mv2_family_files == loaded_v1.mv2_family_files
    assert loaded_v2.weak_hook_symbols == loaded_v1.weak_hook_symbols

    for pkey in list(portals.keys()) + ["sym:nonexistent_symbol"]:
        assert loaded_v2.files_for_portal(pkey) == loaded_v1.files_for_portal(pkey)

    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/tensorrt_llm/kernels/arm_only.cu"},
        object_files={"arm.o": {"cpp/tensorrt_llm/kernels/arm_only.cu"}},
        portal_to_objects={next(iter(portals.keys())): {"arm.o"}},
    )
    merged_v1 = NativeBuildGraph.merge([loaded_v1, g_arm])
    merged_v2 = NativeBuildGraph.merge([loaded_v2, g_arm])
    first_pkey = next(iter(portals.keys()))
    for arch in ("x86_64", "aarch64", None):
        assert merged_v2.files_for_portal(first_pkey, host_arch=arch) == merged_v1.files_for_portal(
            first_pkey, host_arch=arch
        )


def test_in_repo_build_dir_skips_deps_and_intermediate_ar_and_resolves_dynamic_so_sym(
    tmp_path: Path,
) -> None:
    """Verify in-repo `cpp/build` archive filtering, COMDAT hubs, and dynamic `so:` lookup."""
    import cbts.coverage.collection.native_build_graph as nbg

    cxx = shutil.which("g++") or shutil.which("clang++")
    ar = shutil.which("ar")
    if not cxx or not ar:
        pytest.skip("C++ toolchain (`g++`/`clang++` and `ar`) not available")

    # Exercise `_SectionRangeIndex` against overlapping, nested, and same-start alias intervals
    overlapping = [
        (100, 300, "outer_first"),
        (100, 200, "same_start_alias"),
        (150, 250, "nested_inner"),
        (150, 400, "nested_extending"),
        (500, 520, "disjoint_tail"),
    ]
    ridx = nbg._SectionRangeIndex(overlapping)
    for probe in range(80, 540, 5):
        linear_hit = next(
            ((st, ed, nm) for st, ed, nm in overlapping if st <= probe < ed),
            None,
        )
        assert ridx.find(probe) == linear_hit

    # Real TensorRT-LLM layout: `bdir` = `<repo>/cpp/build` INSIDE `repo`!
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "include").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "kernels").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "thop").mkdir(parents=True)
    (bdir / "_deps" / "abseil-build").mkdir(parents=True)

    comdat_h = repo / "cpp" / "include" / "comdat_inline.h"
    comdat_h.write_text(
        "inline __attribute__((noinline)) int shared_comdat_fn(int x) { return x + 7; }\n",
        encoding="utf-8",
    )

    # Precompiled `.a` living ONLY under `repo/cpp/tensorrt_llm/kernels/` (not in `cpp/build`)
    prebuilt_src = tmp_path / "trtllm_gen_ext.cpp"
    prebuilt_src.write_text(
        'extern "C" int shard_entry_01(int v);\n'
        "namespace trtllm { void fmha_gen_launch() {} }\n"
        "static int g_arch_init = shard_entry_01(1) + (trtllm::fmha_gen_launch(), 1);\n",
        encoding="utf-8",
    )
    prebuilt_o = tmp_path / "trtllm_gen_ext.o"
    prebuilt_a = repo / "cpp" / "tensorrt_llm" / "kernels" / "libTrtLlmGenFmha.a"
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(prebuilt_src), "-o", str(prebuilt_o)],
        check=True,
    )
    compiled_arch = _compiled_host_arch(prebuilt_o)
    subprocess.run([ar, "rcs", str(prebuilt_a), str(prebuilt_o)], check=True)
    # Cross-architecture precompiled `.a` checked into `repo/cpp/tensorrt_llm/kernels/`
    # (must be ignored automatically when `host_arch=None` infers `build_dir`'s architecture).
    cross_o_bytes = bytearray(prebuilt_o.read_bytes())
    orig_em = int.from_bytes(cross_o_bytes[18:20], "little")
    cross_o_bytes[18:20] = (183 if orig_em == 62 else 62).to_bytes(2, "little")
    cross_o = tmp_path / "trtllm_gen_cross_arch.o"
    cross_o.write_bytes(cross_o_bytes)
    cross_a = repo / "cpp" / "tensorrt_llm" / "kernels" / "libTrtLlmCrossArch.a"
    subprocess.run([ar, "rcs", str(cross_a), str(cross_o)], check=True)

    # Third-party `_deps` static archive with `.init_array` constructor inside `cpp/build/_deps/`
    deps_src = tmp_path / "absl_init.cpp"
    deps_src.write_text(
        'extern "C" __attribute__((noinline, used)) void absl_internal_boot() {}\n'
        "static int g_absl = (absl_internal_boot(), 1);\n",
        encoding="utf-8",
    )
    deps_o = bdir / "_deps" / "abseil-build" / "absl_init.o"
    deps_a = bdir / "_deps" / "abseil-build" / "libabsl_base.a"
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(deps_src), "-o", str(deps_o)],
        check=True,
    )
    subprocess.run([ar, "rcs", str(deps_a), str(deps_o)], check=True)

    # Generate 34 `.o` files (>= 32 threshold to exercise parallel batch pool + multi-definer COMDAT hub)
    inc_arg = f"-I{repo / 'cpp' / 'include'}"
    obj_rels: list[str] = []
    src_rels: list[str] = []
    ninja_lines: list[str] = []
    for i in range(34):
        s_path = repo / "cpp" / "tensorrt_llm" / "kernels" / f"shard_{i:02d}.cpp"
        extra_call = "trtllm::fmha_gen_launch();" if i == 0 else ""
        s_path.write_text(
            '#include "comdat_inline.h"\n'
            "namespace trtllm { void fmha_gen_launch(); }\n"
            f'extern "C" int shard_entry_{i:02d}(int v) {{ {extra_call} return shared_comdat_fn(v) + {i}; }}\n',
            encoding="utf-8",
        )
        o_path = bdir / "CMakeFiles" / "kernels_static.dir" / f"shard_{i:02d}.cpp.o"
        o_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-fPIC", inc_arg, "-c", str(s_path), "-o", str(o_path)],
            check=True,
        )
        orel = o_path.relative_to(bdir).as_posix()
        srel = s_path.relative_to(repo).as_posix()
        obj_rels.append(orel)
        src_rels.append(srel)
        ninja_lines.append(
            f"{orel}: #deps 3, deps mtime 1 (VALID)\n"
            f"    {s_path}\n"
            f"    {comdat_h}\n"
            f"    {bdir / '_deps' / 'abseil-build' / 'generated_cfg.h'}\n"
        )

    # CMake intermediate `STATIC_LIBRARY` `.a` bundling all 34 `.o`s (must be skipped, not double-parsed!)
    inter_a = bdir / "libkernels_static.a"
    subprocess.run(
        [ar, "rcs", str(inter_a), *(str(bdir / o) for o in obj_rels)],
        check=True,
    )

    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    reply.mkdir(parents=True, exist_ok=True)
    (reply / "target-kernels_static.json").write_text(
        json.dumps(
            {
                "id": "kernels_static::@1",
                "name": "kernels_static",
                "type": "STATIC_LIBRARY",
                "sources": [{"path": s} for s in src_rels],
                "artifacts": [{"path": "libkernels_static.a"}],
                "dependencies": [],
            }
        ),
        encoding="utf-8",
    )
    (reply / "target-bindings.json").write_text(
        json.dumps(
            {
                "id": "bindings::@2",
                "name": "bindings",
                "type": "MODULE_LIBRARY",
                "sources": [],
                "artifacts": [{"path": "libbindings.so"}],
                "dependencies": [{"id": "kernels_static::@1"}],
            }
        ),
        encoding="utf-8",
    )
    (reply / "codemodel-v2-test.json").write_text(
        json.dumps(
            {
                "paths": {"source": str(repo)},
                "configurations": [
                    {
                        "name": "Release",
                        "targets": [
                            {
                                "id": "kernels_static::@1",
                                "name": "kernels_static",
                                "jsonFile": "target-kernels_static.json",
                            },
                            {
                                "id": "bindings::@2",
                                "name": "bindings",
                                "jsonFile": "target-bindings.json",
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    graph = build_native_graph(bdir, repo, ninja_deps_text="".join(ninja_lines), host_arch=None)
    assert graph.host_archs == {compiled_arch}
    assert "cpp/tensorrt_llm/kernels/libTrtLlmCrossArch.a" not in graph.known_files
    gz_out = tmp_path / "perf_graph.json.gz"
    graph.save_json_gz(gz_out)
    reloaded = NativeBuildGraph.load_json_gz(gz_out)

    # Zero `so_sym:` Cartesian product materialized, yet `portal:` & `so_sym:` resolve identically!
    assert not any(k.startswith("so_sym:") for k in reloaded.portal_to_objects)
    assert "sym:absl_internal_boot" not in reloaded.portal_to_objects
    assert not any("libkernels_static.a(" in oid for oid in reloaded.object_files)
    assert not any(f.startswith("cpp/build/") for f in reloaded.known_files)
    assert not any(f.startswith("cpp/build/") for f in reloaded.dlopen_initializer_files)

    # Precompiled `cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a` WAS scanned (outside `known_files` per Gate 1)
    assert "cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/shard_01.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/shard_02.cpp" not in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a" not in reloaded.known_files

    hit_00 = reloaded.files_for_portal(
        "portal:libbindings.so:shard_entry_00",
        host_arch=compiled_arch,
    )
    assert "cpp/tensorrt_llm/kernels/shard_00.cpp" in hit_00
    assert "cpp/include/comdat_inline.h" in hit_00
    assert (
        reloaded.files_for_portal(
            "so_sym:libbindings.so:shard_entry_00",
            host_arch=compiled_arch,
        )
        == hit_00
    )


def test_cuda13_device_stub_local_template_and_long_rodata_kernels(tmp_path: Path) -> None:
    """Verify CUDA 13 single-underscore `__device_stub_`, `L<len>` local stubs, and >128B `.rodata` `_Z` names."""
    # 1. Single-underscore `__device_stub_` before `_Z...` and before plain C++ segment
    p_top = restore_symbol("__device_stub__ZN12tensorrt_llm3_v17kernels4mmha6launchEv")
    assert p_top.had_stub_wrapper
    assert "_ZN12tensorrt_llm3_v17kernels4mmha6launchEv" in p_top.lookup_keys()

    p_seg = restore_symbol(
        "_ZN12tensorrt_llm3_v17kernels4mmha47__device_stub_masked_multihead_attention_kernelIffEEvPT_"
    )
    assert p_seg.had_stub_wrapper
    assert (
        p_seg.repaired_mangled
        == "_ZN12tensorrt_llm3_v17kernels4mmha33masked_multihead_attention_kernelIffEEvPT_"
    )

    p_loc = restore_symbol(
        "_ZN12tensorrt_llm3_v17kernels14cuda_core_gemmL12cudaCoreGemmIffLi1ELi2ELi128EEEvPKT_S6_"
    )
    assert (
        p_loc.repaired_mangled
        == "_ZN12tensorrt_llm3_v17kernels14cuda_core_gemm12cudaCoreGemmIffLi1ELi2ELi128EEEvPKT_S6_"
    )

    # 2. Real compiled `.o` with `STB_LOCAL` template function & >200-byte `.rodata` `_ZN...` `deviceName`
    cxx, _ = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "tensorrt_llm" / "kernels").mkdir(parents=True)
    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    reply.mkdir(parents=True)

    long_mangled = (
        "_ZN12tensorrt_llm3_v17kernels4mmha33masked_multihead_attention_kernel"
        "I13__nv_bfloat16S4_S4_NS1_12KVBlockArrayENS1_14KVLinearBufferELj128ELb1ELb1ELb0EE"
        "EvNT_6ParamsEP11CUstream_st_padding_beyond_128_bytes_check"
    )
    assert len(long_mangled) > 180

    cu_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "mmha_stub.cpp"
    cu_cpp.write_text(
        f'static const char* kRegName = "{long_mangled}";\n'
        "namespace tensorrt_llm { namespace _v1 { namespace kernels {\n"
        "template <typename T, int N>\n"
        "__attribute__((noinline, used)) static void local_gemm_kern(const T* p) { (void)p; }\n"
        "const char* host_entry(const float* p) { local_gemm_kern<float, 128>(p); return kRegName; }\n"
        "}}} // namespace\n",
        encoding="utf-8",
    )
    obj_p = bdir / "mmha_stub.cpp.o"
    subprocess.run([cxx, "-O1", "-fPIC", "-c", str(cu_cpp), "-o", str(obj_p)], check=True)
    stub_arch = _compiled_host_arch(obj_p)

    (reply / "target-k.json").write_text(
        json.dumps(
            {
                "id": "k::@1",
                "name": "k",
                "type": "OBJECT_LIBRARY",
                "artifacts": [{"path": "mmha_stub.cpp.o"}],
                "sources": [{"path": "cpp/tensorrt_llm/kernels/mmha_stub.cpp"}],
            }
        ),
        encoding="utf-8",
    )
    (reply / "codemodel-v2-test.json").write_text(
        json.dumps(
            {
                "paths": {"source": str(repo)},
                "configurations": [
                    {
                        "name": "Release",
                        "targets": [{"id": "k::@1", "name": "k", "jsonFile": "target-k.json"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=f"mmha_stub.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {cu_cpp}\n\n",
        host_arch=stub_arch,
    )
    assert g.files_for_portal(f"cuda_kernel:{long_mangled}", host_arch=stub_arch) == {
        "cpp/tensorrt_llm/kernels/mmha_stub.cpp"
    }
    assert g.files_for_portal(
        "cuda_kernel:_ZN12tensorrt_llm3_v17kernels15local_gemm_kernIfLi128EEEvPKT_",
        host_arch=stub_arch,
    ) == {"cpp/tensorrt_llm/kernels/mmha_stub.cpp"}


def test_comdat_self_resolution_torch_vtable_and_test_obj_exclusion(tmp_path: Path) -> None:
    """Verify COMDAT header isolation, `c10::impl` registration vtable isolation, and `cpp/tests/` `.o` exclusion."""
    cxx, _ = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "include").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "thop").mkdir(parents=True)
    (repo / "cpp" / "tests" / "unit_tests").mkdir(parents=True)

    hdr = repo / "cpp" / "include" / "shared_log.h"
    hdr.write_text(
        "#pragma once\n"
        "namespace trtllm {\n"
        "template <typename T> __attribute__((noinline)) inline int log_val(T x) { return static_cast<int>(x) + 1; }\n"
        "}\n",
        encoding="utf-8",
    )

    op_a = repo / "cpp" / "tensorrt_llm" / "thop" / "op_a.cpp"
    op_a.write_text(
        '#include "shared_log.h"\n'
        "namespace c10 { namespace impl { namespace detail {\n"
        "struct BaseKernel { virtual ~BaseKernel() = default; virtual int call() = 0; };\n"
        "template <int (*Fn)()>\n"
        "struct WrapFunctionIntoFunctor_ : BaseKernel {\n"
        "    int call() override { return Fn(); }\n"
        "};\n"
        "void register_kernel(const char*, BaseKernel*);\n"
        "}}}\n"
        "int run_op_a() { int* p = new int(trtllm::log_val(3)); int r = *p; delete p; return r; }\n"
        "static int reg_a = (c10::impl::detail::register_kernel(\n"
        '    "trtllm::op_a", new c10::impl::detail::WrapFunctionIntoFunctor_<&run_op_a>()), 0);\n',
        encoding="utf-8",
    )

    op_b = repo / "cpp" / "tensorrt_llm" / "thop" / "op_b.cpp"
    op_b.write_text(
        '#include "shared_log.h"\nint run_op_b() { return trtllm::log_val(9); }\n',
        encoding="utf-8",
    )

    # Unit test under `cpp/tests/` overriding global `operator new` (`_Znwm`) + `.init_array`
    test_cpp = repo / "cpp" / "tests" / "unit_tests" / "allocTest.cpp"
    test_cpp.write_text(
        "#include <cstddef>\n"
        "#include <cstdlib>\n"
        "void* operator new(std::size_t n) { return std::malloc(n ? n : 1); }\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        'extern "C" __attribute__((noinline, used)) int test_boot_helper() { return 42; }\n'
        "static int g_test_reg = test_boot_helper();\n",
        encoding="utf-8",
    )

    bdir.mkdir(parents=True)
    inc = f"-I{repo / 'cpp' / 'include'}"
    for src, rel_o in (
        (op_a, "thop/op_a.cpp.o"),
        (op_b, "thop/op_b.cpp.o"),
        (test_cpp, "tests/unit_tests/allocTest.cpp.o"),
    ):
        out_o = bdir / rel_o
        out_o.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-fPIC", inc, "-c", str(src), "-o", str(out_o)], check=True
        )

    ninja_txt = (
        f"thop/op_a.cpp.o: #deps 2, deps mtime 1 (VALID)\n    {op_a}\n    {hdr}\n"
        f"thop/op_b.cpp.o: #deps 2, deps mtime 1 (VALID)\n    {op_b}\n    {hdr}\n"
        f"tests/unit_tests/allocTest.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {test_cpp}\n"
    )
    comdat_arch = _compiled_host_arch(bdir / "thop" / "op_a.cpp.o")
    g = build_native_graph(bdir, repo, ninja_deps_text=ninja_txt, host_arch=comdat_arch)
    assert "cpp/tensorrt_llm/thop/op_a.cpp" not in g.dlopen_initializer_files
    assert "cpp/tests/unit_tests/allocTest.cpp" not in g.dlopen_initializer_files
    assert "sym:test_boot_helper" not in g.portal_to_objects
    files_a = g.files_for_portal("torch_op:trtllm::op_a", host_arch=comdat_arch)
    assert files_a == {"cpp/tensorrt_llm/thop/op_a.cpp", "cpp/include/shared_log.h"}


def test_ubiquitous_paste_header_and_exception_zti_do_not_collapse_unrelated_tus(
    tmp_path: Path,
) -> None:
    """Verify `config.h` with `##` and `std::runtime_error` subclasses do not cross-link unrelated TUs."""
    cxx, _ = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "include").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "common").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "kernels").mkdir(parents=True)

    cfg_h = repo / "cpp" / "include" / "config.h"
    cfg_h.write_text("#pragma once\n#define TRTLLM_CAT(a, b) a##b\n", encoding="utf-8")

    exc_h = repo / "cpp" / "include" / "tllm_exc.h"
    exc_h.write_text(
        "#pragma once\n#include <stdexcept>\n"
        "struct TllmExc : std::runtime_error { using std::runtime_error::runtime_error; ~TllmExc() override; };\n",
        encoding="utf-8",
    )
    poly_h = repo / "cpp" / "include" / "poly_runner.h"
    poly_h.write_text(
        "#pragma once\n"
        "#define DECL_RUNNER(P) struct P##Runner { virtual ~P##Runner() = default; virtual int go() = 0; };\n"
        "DECL_RUNNER(Poly)\n",
        encoding="utf-8",
    )

    boot_cpp = repo / "cpp" / "tensorrt_llm" / "common" / "boot.cpp"
    boot_cpp.write_text(
        '#include "config.h"\n#include "tllm_exc.h"\n'
        "TllmExc::~TllmExc() = default;\n"
        "namespace {\n"
        '__attribute__((noinline)) int boot_probe(int v) { if (v < 0) throw TllmExc("bad"); return v + 1; }\n'
        "}\n"
        "int g_boot = boot_probe(1);\n",
        encoding="utf-8",
    )

    sub_exc_cpp = repo / "cpp" / "tensorrt_llm" / "common" / "sub_exc.cpp"
    sub_exc_cpp.write_text(
        '#include "config.h"\n#include "tllm_exc.h"\n#include "poly_runner.h"\n'
        "struct SubExc : TllmExc { using TllmExc::TllmExc; ~SubExc() override; };\n"
        "SubExc::~SubExc() = default;\n"
        "struct ImplRunner : PolyRunner { int go() override; };\n"
        "int ImplRunner::go() { return 7; }\n",
        encoding="utf-8",
    )

    kern_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "gemm.cpp"
    kern_cpp.write_text(
        '#include "config.h"\n#include "tllm_exc.h"\n'
        'extern "C" int run_gemm_only(int x) { if (x < 0) throw TllmExc("err"); return x * 2; }\n',
        encoding="utf-8",
    )

    poly_caller_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "poly_caller.cpp"
    poly_caller_cpp.write_text(
        '#include "config.h"\n#include "poly_runner.h"\n'
        'extern "C" int call_poly(PolyRunner* r) { return r->go(); }\n',
        encoding="utf-8",
    )

    bdir.mkdir(parents=True)
    inc = f"-I{repo / 'cpp' / 'include'}"
    for src, rel_o in (
        (boot_cpp, "common/boot.cpp.o"),
        (sub_exc_cpp, "common/sub_exc.cpp.o"),
        (kern_cpp, "kernels/gemm.cpp.o"),
        (poly_caller_cpp, "kernels/poly_caller.cpp.o"),
    ):
        out_o = bdir / rel_o
        out_o.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-fPIC", inc, "-c", str(src), "-o", str(out_o)], check=True
        )

    ninja_txt = (
        f"common/boot.cpp.o: #deps 3, deps mtime 1 (VALID)\n    {boot_cpp}\n    {cfg_h}\n    {exc_h}\n"
        f"common/sub_exc.cpp.o: #deps 4, deps mtime 1 (VALID)\n"
        f"    {sub_exc_cpp}\n    {cfg_h}\n    {exc_h}\n    {poly_h}\n"
        f"kernels/gemm.cpp.o: #deps 3, deps mtime 1 (VALID)\n    {kern_cpp}\n    {cfg_h}\n    {exc_h}\n"
        f"kernels/poly_caller.cpp.o: #deps 3, deps mtime 1 (VALID)\n    {poly_caller_cpp}\n    {cfg_h}\n    {poly_h}\n"
    )
    paste_arch = _compiled_host_arch(bdir / "common" / "boot.cpp.o")
    g = build_native_graph(bdir, repo, ninja_deps_text=ninja_txt, host_arch=paste_arch)

    # `boot.cpp` is a real dlopen initializer, while `gemm.cpp` and `sub_exc.cpp` MUST NOT be sucked in!
    assert "cpp/tensorrt_llm/common/boot.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/gemm.cpp" not in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/common/sub_exc.cpp" not in g.dlopen_initializer_files

    gemm_files = g.files_for_portal("sym:run_gemm_only", host_arch=paste_arch)
    assert "cpp/tensorrt_llm/kernels/gemm.cpp" in gemm_files
    assert "cpp/tensorrt_llm/common/sub_exc.cpp" not in gemm_files

    # Genuine `##` token-pasted `PolyRunner` in `poly_runner.h` STILL links `poly_caller` -> `sub_exc`!
    poly_files = g.files_for_portal("sym:call_poly", host_arch=paste_arch)
    assert "cpp/tensorrt_llm/common/sub_exc.cpp" in poly_files


def _make_ar_hdr(name: str, size: str, term: bytes = b"`\n") -> bytes:
    return (
        name.encode("latin1").ljust(16, b" ")
        + b"0           0     0     100644  "
        + size.encode("latin1").ljust(10, b" ")
        + term
    )


def test_iter_ar_members_strict_validation_and_zero_len(tmp_path: Path) -> None:
    """Verify #15 strict `iter_ar_members` header/size/BSD/GNU/EOF validation and zero-length members."""
    valid_ar = (
        b"!<arch>\n"
        + _make_ar_hdr("empty.o/", "0")
        + _make_ar_hdr("#1/8", "11")
        + b"bsd_fn.o"
        + b"xyz\n"
    )
    members = [(nm, bytes(mv)) for nm, mv in iter_ar_members(valid_ar)]
    assert members == [("empty.o", b""), ("bsd_fn.o", b"xyz")]

    bad_archives = [
        b"not_an_ar",
        b"!<arch>\n" + b"short_hdr",
        b"!<arch>\n" + _make_ar_hdr("badterm/", "0", term=b"XX"),
        b"!<arch>\n" + _make_ar_hdr("neg.o/", "-60"),
        b"!<arch>\n" + _make_ar_hdr("hex.o/", "0x10"),
        b"!<arch>\n" + _make_ar_hdr("odd_no_pad/", "3") + b"abc",
        b"!<arch>\n" + _make_ar_hdr("oob.o/", "50") + b"12",
        b"!<arch>\n" + _make_ar_hdr("#1/-4", "8") + b"12345678",
        b"!<arch>\n" + _make_ar_hdr("#1/20", "4") + b"1234",
        b"!<arch>\n" + _make_ar_hdr("/0", "2") + b"ab",
        b"!<arch>\n" + _make_ar_hdr("//", "4") + b"a.o/" + _make_ar_hdr("/0", "2") + b"ab",
        b"!<arch>\n" + _make_ar_hdr("//", "4") + b"a/\n\n" + _make_ar_hdr("/99", "2") + b"ab",
    ]
    for bad_buf in bad_archives:
        with pytest.raises(ValueError):
            list(iter_ar_members(bad_buf))

    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "tensorrt_llm" / "kernels").mkdir(parents=True)
    bdir.mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "kernels" / "libcorrupt.a").write_bytes(
        b"!<arch>\n" + _make_ar_hdr("loop.o/", "-60")
    )
    with pytest.raises(ValueError):
        build_native_graph(bdir, repo)


def test_same_section_reloc_free_helper_and_fno_plt_got_calls(tmp_path: Path) -> None:
    """Verify #30 same-section relocation-free local calls & stripped fallback and #31 `-fno-plt` GOT calls."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    sdir = repo / "cpp" / "tensorrt_llm" / "common"
    sdir.mkdir(parents=True)
    bdir.mkdir(parents=True)

    leaf_cpp = sdir / "leaf.cpp"
    other_leaf_cpp = sdir / "other_leaf.cpp"
    entry_cpp = sdir / "entry_same_sec.cpp"
    boot_call_cpp = sdir / "boot_call.cpp"
    boot_tail_cpp = sdir / "boot_tail.cpp"
    cb_only_cpp = sdir / "cb_only.cpp"
    init_plt_cpp = sdir / "init_plt.cpp"

    leaf_cpp.write_text('extern "C" int ext_leaf(int x) { return x + 5; }\n', encoding="utf-8")
    other_leaf_cpp.write_text(
        'extern "C" int other_ext(int x) { return x + 9; }\n', encoding="utf-8"
    )
    entry_cpp.write_text(
        'extern "C" int ext_leaf(int);\n'
        'extern "C" int other_ext(int);\n'
        "static __attribute__((noinline)) int local_helper(int x) { return ext_leaf(x) * 2; }\n"
        'extern "C" int entry_fn(int x) { return local_helper(x); }\n'
        'extern "C" int unrelated_other(int x) { return other_ext(x); }\n',
        encoding="utf-8",
    )
    boot_call_cpp.write_text(
        'extern "C" int boot_direct(int x) { return x + 1; }\n', encoding="utf-8"
    )
    boot_tail_cpp.write_text('extern "C" void boot_tail(int) {}\n', encoding="utf-8")
    cb_only_cpp.write_text(
        'extern "C" int deferred_cb(int x) { return x * 4; }\n', encoding="utf-8"
    )
    init_plt_cpp.write_text(
        "namespace torch { namespace detail {\n"
        "void register_cb(const char*, int (*)(int));\n"
        "}} // namespace torch::detail\n"
        'extern "C" int boot_direct(int);\n'
        'extern "C" void boot_tail(int);\n'
        'extern "C" int deferred_cb(int);\n'
        "namespace torch { void Library_reg(int (*)(int)); }\n"
        "static __attribute__((noinline)) void run_tail(int v) {\n"
        "    int r = boot_direct(v);\n"
        "    boot_tail(r);\n"
        "}\n"
        "static int g_init = (torch::Library_reg(&deferred_cb), run_tail(3), 0);\n",
        encoding="utf-8",
    )

    base_srcs = [leaf_cpp, other_leaf_cpp, entry_cpp, boot_call_cpp, boot_tail_cpp, cb_only_cpp]
    for sp in base_srcs:
        subprocess.run(
            [cxx, "-std=c++17", "-O2", "-fPIC", "-c", str(sp), "-o", str(bdir / f"{sp.name}.o")],
            check=True,
        )
    arch = _compiled_host_arch(bdir / "leaf.cpp.o")
    plt_flag_sets: list[list[str]] = [["-fplt"]]
    if arch == "x86_64":
        plt_flag_sets.append(["-fno-plt"])

    for plt_flags in plt_flag_sets:
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-fPIC",
                *plt_flags,
                "-c",
                str(init_plt_cpp),
                "-o",
                str(bdir / "init_plt.cpp.o"),
            ],
            check=True,
        )
        all_s = [*base_srcs, init_plt_cpp]
        nd = "".join(f"{sp.name}.o: #deps 1, deps mtime 1 (VALID)\n    {sp}\n" for sp in all_s)
        g = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)

        # #30: `entry_fn` reaches `leaf.cpp` via same-section `local_helper`, NOT `other_leaf.cpp`
        efiles = g.files_for_portal("sym:entry_fn", host_arch=arch)
        assert "cpp/tensorrt_llm/common/entry_same_sec.cpp" in efiles
        assert "cpp/tensorrt_llm/common/leaf.cpp" in efiles
        assert "cpp/tensorrt_llm/common/other_leaf.cpp" not in efiles

        # #31: Both direct call and tail-jump targets are marked in `dlopen_initializer_files`,
        #      while callback-only `deferred_cb` (`cb_only.cpp`) is NOT!
        assert "cpp/tensorrt_llm/common/init_plt.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_call.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_tail.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/cb_only.cpp" not in g.dlopen_initializer_files

    # Also verify whole-object fallback when local symbol metadata is stripped (`strip -x`)
    strip_bin = shutil.which("strip")
    if strip_bin:
        stripped_o = bdir / "entry_same_sec.cpp.o"
        subprocess.run([strip_bin, "-x", str(stripped_o)], check=True)
        g_strip = build_native_graph(
            bdir,
            repo,
            ninja_deps_text="".join(
                f"{sp.name}.o: #deps 1, deps mtime 1 (VALID)\n    {sp}\n"
                for sp in [*base_srcs, init_plt_cpp]
            ),
            host_arch=arch,
        )
        assert "cpp/tensorrt_llm/common/leaf.cpp" in g_strip.files_for_portal(
            "sym:entry_fn", host_arch=arch
        )


def test_portal_tiered_host_and_library_isolation() -> None:
    """Verify #32/#02/#10 per-host tier filtering and #48 library-scoped & constructor fallback."""
    # 1) #32: x86 exact `Config.value` and `cuda_kernel:K` must NOT mask Arm `Config` / `sym:K` fallback,
    #    and missing-host queries return `set()` without cross-host borrowing (#02/#10).
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/x86_cfg.cpp", "cpp/x86_kern.cu"},
        object_files={
            "cfg.o": {"cpp/x86_cfg.cpp"},
            "kern.o": {"cpp/x86_kern.cu"},
        },
        portal_to_objects={
            "so:libb.so": {"cfg.o"},
            "sym:Config::value": {"cfg.o# _ZN6Config5valueEv".replace(" ", "")},
            "cuda_kernel:my_kern": {"kern.o"},
        },
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/arm_cfg.cpp", "cpp/arm_kern.cpp"},
        object_files={
            "cfg.o": {"cpp/arm_cfg.cpp"},
            "kern.o": {"cpp/arm_kern.cpp"},
        },
        portal_to_objects={
            "so:libb.so": {"cfg.o"},
            "op_name:Config": {"cfg.o"},
            "sym:my_kern": {"kern.o"},
        },
    )
    assert g_x86.files_for_portal("portal:libb.so:Config.value", host_arch="aarch64") == set()
    fused = NativeBuildGraph.merge([g_x86, g_arm])
    assert fused.files_for_portal("portal:libb.so:Config.value", host_arch="x86_64") == {
        "cpp/x86_cfg.cpp"
    }
    assert fused.files_for_portal("portal:libb.so:Config.value", host_arch="aarch64") == {
        "cpp/arm_cfg.cpp"
    }
    assert fused.files_for_portal("cuda_kernel:my_kern", host_arch="aarch64") == {
        "cpp/arm_kern.cpp"
    }

    # 2) #48: Unlinked library's `"Runner.step"` string must NOT hijack `libreal.so` when `Runner::step`
    #    is inlined; `Other::f` in `libwrap.so` must NOT hide top-level `f` in `libdep.so`; explicit
    #    same-host `so_sym` works without `so:` row; unknown-membership `Alias.__init__` diagnostic
    #    must NOT hide bare `__init__` constructor registration!
    g_lib = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/real_bind.cpp",
            "cpp/unlinked_log.cpp",
            "cpp/wrap.cpp",
            "cpp/dep.cpp",
            "cpp/explicit.cpp",
        },
        object_files={
            "real.o": {"cpp/real_bind.cpp"},
            "unlinked.o": {"cpp/unlinked_log.cpp"},
            "wrap.o": {"cpp/wrap.cpp"},
            "dep.o": {"cpp/dep.cpp"},
            "exp.o": {"cpp/explicit.cpp"},
        },
        portal_to_objects={
            "so:libreal.so": {"real.o"},
            "op_name:Runner": {"real.o"},
            "op_name:Runner.step": {"unlinked.o"},
            "so:libwrap.so": {"wrap.o"},
            "so_dlopen:libwrap.so": {"wrap.o", "dep.o"},
            "sym:f": {"wrap.o#_ZN5Other1fEv", "dep.o#f"},
            "so_sym:libnomem.so:DirectCls.go": {"exp.o"},
        },
    )
    assert g_lib.files_for_portal("portal:libreal.so:Runner.step", host_arch="x86_64") == {
        "cpp/real_bind.cpp"
    }
    assert g_lib.files_for_portal("portal:libwrap.so:f", host_arch="x86_64") == {
        "cpp/wrap.cpp",
        "cpp/dep.cpp",
    }
    assert g_lib.files_for_portal("portal:libnomem.so:DirectCls.go", host_arch="x86_64") == {
        "cpp/explicit.cpp"
    }

    g_unknown = NativeBuildGraph(
        known_files={"cpp/diag.cpp", "cpp/ctor_bind.cpp", "cpp/other_init.cpp"},
        object_files={
            "diag.o": {"cpp/diag.cpp"},
            "ctor.o": {"cpp/ctor_bind.cpp"},
            "oinit.o": {"cpp/other_init.cpp"},
        },
        portal_to_objects={
            "op_name:Alias.__init__": {"diag.o"},
            "op_name:Alias": {"diag.o", "ctor.o"},
            "op_name:__init__": {"ctor.o", "oinit.o"},
        },
    )
    init_hits = g_unknown.files_for_portal("portal:libunk.so:Alias.__init__")
    assert "cpp/ctor_bind.cpp" in init_hits
    assert "cpp/diag.cpp" in init_hits


def test_cmake_generated_sources_ninja_provenance_link_edges_and_multiconfig(
    tmp_path: Path,
) -> None:
    """Verify #33, #34, #38, #49, #50, and #59 CMake/Ninja provenance, link ownership, and validation."""
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    cpp_dir = repo / "cpp"
    bdir = cpp_dir / "build"
    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    reply.mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (cpp_dir / "include").mkdir(parents=True)
    (cpp_dir / "tensorrt_llm" / "thop").mkdir(parents=True)
    (cpp_dir / "tensorrt_llm" / "nixl").mkdir(parents=True)
    (cpp_dir / "tensorrt_llm" / "kernels").mkdir(parents=True)
    (cpp_dir / "tests").mkdir(parents=True)

    gen_py = repo / "scripts" / "gen_fmha.py"
    gen_py.write_text("# generator\n", encoding="utf-8")
    attn_in = cpp_dir / "tensorrt_llm" / "thop" / "attentionOp.cpp"
    attn_in.write_text("int attn_seed() { return 12; }\n", encoding="utf-8")
    prod_in = cpp_dir / "tensorrt_llm" / "thop" / "prod_src.cpp"
    prod_in.write_text("int prod_fn() { return 5; }\n", encoding="utf-8")
    shared_h = cpp_dir / "include" / "shared_ stale.h".replace(" ", "")
    shared_h.write_text("inline int sh_val() { return 3; }\n", encoding="utf-8")

    gen_inc = bdir / "fmha_params_update.inc"
    gen_inc.write_text("constexpr int kFmhaGen = 12;\n", encoding="utf-8")
    gen_cpp = bdir / "gen_entry.cpp"
    gen_cpp.write_text('extern "C" int run_gen_entry() { return 99; }\n', encoding="utf-8")

    bind_cpp = cpp_dir / "tensorrt_llm" / "thop" / "bindings.cpp"
    bind_cpp.write_text(
        '#include "fmha_params_update.inc"\n'
        'extern "C" int read_fmha_binding() { return kFmhaGen; }\n',
        encoding="utf-8",
    )
    stale_cpp = cpp_dir / "tensorrt_llm" / "thop" / "stale_user.cpp"
    stale_cpp.write_text(
        '#include "shared_stale.h"\nextern "C" int run_stale() { return sh_val(); }\n',
        encoding="utf-8",
    )
    nixl_cpp = cpp_dir / "tensorrt_llm" / "nixl" / "nixl_mod.cpp"
    nixl_cpp.write_text("struct NixlImpl { int nested_m() { return 4; } };\n", encoding="utf-8")
    test_gen_cpp = cpp_dir / "tests" / "gen_test.cpp"
    test_gen_cpp.write_text(
        '#include "fmha_params_update.inc"\nint test_main() { return kFmhaGen; }\n',
        encoding="utf-8",
    )

    # Unlinked stray archive in `cpp/tensorrt_llm/kernels/` (must be ignored when `build.ninja` exists, #34)
    unlinked_src = tmp_path / "unlinked_ar.cpp"
    unlinked_o = tmp_path / "unlinked_ar.o"
    unlinked_src.write_text(
        "void __device_stub__stray_unlinked_kernel(int*) {}\n"
        "int stray_boot() { return 1; }\nstatic int g_stray = stray_boot();\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-O1", "-fPIC", "-c", str(unlinked_src), "-o", str(unlinked_o)], check=True
    )
    subprocess.run(
        [ar, "rcs", str(cpp_dir / "tensorrt_llm" / "kernels" / "libstray.a"), str(unlinked_o)],
        check=True,
    )

    inc_flags = [f"-I{bdir}", f"-I{cpp_dir / 'include'}"]
    objs = {
        "CMakeFiles/th_common.dir/prod_src.cpp.o": prod_in,
        "CMakeFiles/th_common.dir/gen_entry.cpp.o": gen_cpp,
        "CMakeFiles/bindings.dir/bindings.cpp.o": bind_cpp,
        "CMakeFiles/bindings.dir/stale_user.cpp.o": stale_cpp,
        "CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o": nixl_cpp,
        "CMakeFiles/unit_test.dir/gen_test.cpp.o": test_gen_cpp,
    }
    for rel_o, src_p in objs.items():
        op = bdir / rel_o
        op.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-fPIC", *inc_flags, "-c", str(src_p), "-o", str(op)],
            check=True,
        )
    arch = _compiled_host_arch(bdir / "CMakeFiles/bindings.dir/bindings.cpp.o")

    (bdir / "build.ninja").write_text(
        f"build fmha_params_update.inc: CUSTOM_COMMAND | {gen_py} {attn_in}\n"
        f"build gen_entry.cpp: CUSTOM_COMMAND | {gen_py} {prod_in}\n"
        "build CMakeFiles/th_common.dir/prod_src.cpp.o: CXX_COMPILER__th_common ../tensorrt_llm/thop/prod_src.cpp\n"
        "build CMakeFiles/th_common.dir/gen_entry.cpp.o: CXX_COMPILER__th_common gen_entry.cpp\n"
        "build libth_common.so: CXX_SHARED_LIBRARY_LINKER__th_common "
        "CMakeFiles/th_common.dir/prod_src.cpp.o CMakeFiles/th_common.dir/gen_entry.cpp.o\n"
        "build CMakeFiles/bindings.dir/bindings.cpp.o: CXX_COMPILER__bindings "
        "../tensorrt_llm/thop/bindings.cpp || fmha_params_update.inc\n"
        "build CMakeFiles/bindings.dir/stale_user.cpp.o: CXX_COMPILER__bindings ../tensorrt_llm/thop/stale_user.cpp\n"
        "build libbindings.so: CXX_MODULE_LIBRARY_LINKER__bindings "
        "CMakeFiles/bindings.dir/bindings.cpp.o CMakeFiles/bindings.dir/stale_user.cpp.o "
        "| libth_common.so || libnixl_mod.so\n"
        "build CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o: CXX_COMPILER__nixl_mod ../tensorrt_llm/nixl/nixl_mod.cpp\n"
        "build libnixl_mod.so: CXX_MODULE_LIBRARY_LINKER__nixl_mod CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o\n",
        encoding="utf-8",
    )

    # `-S cpp -B cpp/build`: `build/gen_entry.cpp` is relative to `cm_source_dir = cpp` (#33)!
    (reply / "target-th_common.json").write_text(
        json.dumps(
            {
                "id": "th_common::@1",
                "name": "th_common",
                "type": "SHARED_LIBRARY",
                "sources": [
                    {"path": "tensorrt_llm/thop/prod_src.cpp"},
                    {"path": "build/gen_entry.cpp", "isGenerated": True},
                ],
                "artifacts": [{"path": "libth_common.so"}],
                "dependencies": [],
            }
        ),
        encoding="utf-8",
    )
    (reply / "target-nixl_mod.json").write_text(
        json.dumps(
            {
                "id": "nixl_mod::@2",
                "name": "nixl_mod",
                "type": "MODULE_LIBRARY",
                "sources": [{"path": "tensorrt_llm/nixl/nixl_mod.cpp"}],
                "artifacts": [{"path": "libnixl_mod.so"}],
                "dependencies": [],
            }
        ),
        encoding="utf-8",
    )
    (reply / "target-bindings.json").write_text(
        json.dumps(
            {
                "id": "bindings::@3",
                "name": "bindings",
                "type": "MODULE_LIBRARY",
                "sources": [
                    {"path": "tensorrt_llm/thop/bindings.cpp"},
                    {"path": "tensorrt_llm/thop/stale_user.cpp"},
                ],
                "artifacts": [{"path": "libbindings.so"}],
                "dependencies": [{"id": "th_common::@1"}, {"id": "nixl_mod::@2"}],
                "link": {
                    "commandFragments": [
                        {"fragment": "libth_common.so", "role": "libraries"},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (reply / "codemodel-v2-main.json").write_text(
        json.dumps(
            {
                "paths": {"source": str(cpp_dir), "build": str(bdir)},
                "configurations": [
                    {
                        "name": "Debug",
                        "targets": [
                            {"id": "th_common::@1", "jsonFile": "target-th_common.json"},
                            {"id": "nixl_mod::@2", "jsonFile": "target-nixl_mod.json"},
                            {"id": "bindings::@3", "jsonFile": "target-bindings.json"},
                        ],
                    },
                    {
                        "name": "Release",
                        "targets": [
                            {"id": "th_common::@1", "jsonFile": "target-unbuilt-rel.json"},
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (reply / "target-unbuilt-rel.json").write_text(
        json.dumps(
            {
                "id": "th_common::@1",
                "name": "th_common_rel",
                "type": "SHARED_LIBRARY",
                "sources": [{"path": "tensorrt_llm/thop/prod_src.cpp"}],
                "artifacts": [{"path": "Release/libth_common_unbuilt.so"}],
            }
        ),
        encoding="utf-8",
    )
    # Materialize `libnixl_mod.so` artifact so multi-config Debug is uniquely detected as built
    (bdir / "libnixl_mod.so").write_bytes(
        (bdir / "CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o").read_bytes()
    )

    # Note `stale_user.cpp.o` has `(STALE)` Ninja deps to exercise #38 conservative header protection!
    ninja_deps = (
        f"CMakeFiles/th_common.dir/prod_src.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {prod_in}\n"
        f"CMakeFiles/th_common.dir/gen_entry.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {gen_cpp}\n"
        f"CMakeFiles/bindings.dir/bindings.cpp.o: #deps 2, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n"
        f"CMakeFiles/bindings.dir/stale_user.cpp.o: #deps 1, deps mtime 1 (STALE)\n    {stale_cpp}\n"
        f"CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {nixl_cpp}\n"
        f"CMakeFiles/unit_test.dir/gen_test.cpp.o: #deps 2, deps mtime 1 (VALID)\n    {test_gen_cpp}\n    {gen_inc}\n"
    )
    g = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps)

    # #33 & #49: Generated `gen_entry.cpp` traces to `prod_src.cpp`; unlisted `fmha_params_update.inc`
    #            traces to `attentionOp.cpp`; `scripts/gen_fmha.py` stays out of `known_files` & runtime hits!
    assert "scripts/gen_fmha.py" not in g.known_files
    assert "scripts/gen_fmha.py" in g.file_target_cones
    assert "cpp/tests/gen_test.cpp" not in g.known_files
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in g.files_for_portal(
        "sym:run_gen_entry", host_arch=arch
    )
    bind_files = g.files_for_portal("portal:libbindings.so:read_fmha_binding", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/bindings.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in bind_files
    assert "scripts/gen_fmha.py" not in bind_files

    # #50: `nixl_mod` (`add_dependencies`) is kept for drift cone ONLY, NEVER in `libbindings.so` members,
    #      whereas `<dlopen>` follows genuine `SHARED_LIBRARY` dependency `libth_common.so`!
    assert g.has_target_cone_conflict(
        "cpp/tensorrt_llm/nixl/nixl_mod.cpp", ["cpp/tensorrt_llm/thop/bindings.cpp"]
    )
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in bind_files
    dl_files = g.files_for_portal("portal:libbindings.so:<dlopen>", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in dl_files
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in dl_files

    # #34: Contradictory `host_arch` raises `ValueError`; unlinked `libstray.a` was excluded;
    #      untagged multi-host dict is rejected by `from_dict`.
    assert "cuda_kernel:stray_unlinked_kernel" not in g.portal_to_objects
    wrong_arch = "aarch64" if arch == "x86_64" else "x86_64"
    with pytest.raises(ValueError, match="contradicts"):
        build_native_graph(bdir, repo, ninja_deps_text=ninja_deps, host_arch=wrong_arch)
    bad_v1 = g.to_dict()
    bad_v1["host_archs"] = ["aarch64", "x86_64"]
    with pytest.raises(ValueError, match="Untagged"):
        NativeBuildGraph.from_dict(bad_v1)

    # #38: `(STALE)` `stale_user.cpp.o` vetoed `stale_user.cpp` AND attached `shared_stale.h`
    assert "cpp/tensorrt_llm/thop/stale_user.cpp" in g.dlopen_initializer_files
    assert "cpp/include/shared_stale.h" in g.files_for_portal("sym:run_stale", host_arch=arch)

    # #59: Ambiguous multi-config (when both Debug and Release artifacts exist) fails with config names
    (bdir / "Release").mkdir(exist_ok=True)
    (bdir / "Release" / "libth_common_unbuilt.so").write_bytes(b"placeholder")
    runner = CliRunner()
    cli_res = runner.invoke(
        collection_group,
        [
            "native-build-graph",
            "--build-dir",
            str(bdir),
            "--repo-root",
            str(repo),
            "--out",
            str(tmp_path / "out.json.gz"),
        ],
    )
    assert cli_res.exit_code != 0
    assert "Debug" in cli_res.output and "Release" in cli_res.output


def test_multi_copy_comdat_union_unexempt_init_pyinit_weak_undef_and_dlsym(
    tmp_path: Path,
) -> None:
    """Verify #42, #45, #46, #47, #55, and #72 on real compiled ELF objects."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    inc_d = repo / "cpp" / "include"
    src_d = repo / "cpp" / "tensorrt_llm" / "runtime"
    inc_d.mkdir(parents=True)
    src_d.mkdir(parents=True)
    bdir.mkdir(parents=True)

    # #42 & #47 headers: `tmpl.h` declares template, `helper_inl.h` has NO template name text,
    # and `def2_unique.h` is included ONLY by the second COMDAT definer!
    decl_h = inc_d / "tmpl_decl.h"
    decl_h.write_text(
        "#pragma once\ntemplate <typename T> int multi_comdat_op(T x);\n"
        "extern template int multi_comdat_op<int>(int);\n",
        encoding="utf-8",
    )
    helper_inl_h = inc_d / "helper_inl.h"
    helper_inl_h.write_text(
        "#pragma once\ninline int hidden_bias() { return 6; }\n", encoding="utf-8"
    )
    def2_unique_h = inc_d / "def2_unique.h"
    def2_unique_h.write_text(
        "#pragma once\ninline int extra_bias() { return 4; }\n", encoding="utf-8"
    )
    tmpl_h = inc_d / "tmpl_impl.h"
    tmpl_h.write_text(
        '#pragma once\n#include "helper_inl.h"\n'
        "int leaf_primary(int);\nint leaf_secondary(int);\n"
        "template <typename T> __attribute__((noinline)) inline int multi_comdat_op(T x) {\n"
        "#ifdef USE_SECONDARY\n"
        "    return leaf_secondary(x) + hidden_bias() + extra_bias();\n"
        "#else\n"
        "    return leaf_primary(x) + hidden_bias();\n"
        "#endif\n"
        "}\n",
        encoding="utf-8",
    )

    leaf1_cpp = src_d / "leaf_primary.cpp"
    leaf1_cpp.write_text("int leaf_primary(int x) { return x + 1; }\n", encoding="utf-8")
    leaf2_cpp = src_d / "leaf_secondary.cpp"
    leaf2_cpp.write_text("int leaf_secondary(int x) { return x + 2; }\n", encoding="utf-8")
    def1_cpp = src_d / "def1_reg.cpp"
    def1_cpp.write_text(
        '#include "tmpl_impl.h"\n'
        "static int reg_cb(int v) { return multi_comdat_op<int>(v); }\n"
        'extern "C" const char* op_tag_def1(int v) { (void)reg_cb(v); return "trtllm::multi_op"; }\n',
        encoding="utf-8",
    )
    def2_cpp = src_d / "def2_sec.cpp"
    def2_cpp.write_text(
        '#define USE_SECONDARY 1\n#include "def2_unique.h"\n#include "tmpl_impl.h"\n'
        "template int multi_comdat_op<int>(int);\n",
        encoding="utf-8",
    )
    decl_caller_cpp = src_d / "decl_caller.cpp"
    decl_caller_cpp.write_text(
        '#include "tmpl_decl.h"\n'
        "__attribute__((weak)) int optional_weak_hook(int);\n"
        'extern "C" int call_decl_only(int x) {\n'
        "    int h = optional_weak_hook ? optional_weak_hook(x) : 0;\n"
        "    return multi_comdat_op<int>(x) + h;\n"
        "}\n",
        encoding="utf-8",
    )

    # #45: Inlined helper writing exported state in `.init_array` with ZERO external function calls
    inlined_init_cpp = src_d / "inlined_init.cpp"
    inlined_init_cpp.write_text(
        "inline int calc_seed(int v) { return v * 3; }\n"
        "int g_table_val = ([](){ volatile int k = 1; return calc_seed(k); })();\n",
        encoding="utf-8",
    )

    # #55: `PyInit_my_ext` executing `getBuiltCudaArchitectures()` at import while registering `&deferred_op`
    arch_helper_cpp = src_d / "cuda_arch_helper.cpp"
    arch_helper_cpp.write_text("int getBuiltCudaArchitectures() { return 90; }\n", encoding="utf-8")
    deferred_op_cpp = src_d / "deferred_op.cpp"
    deferred_op_cpp.write_text("int deferred_op_fn(int x) { return x + 8; }\n", encoding="utf-8")
    pybind_cpp = src_d / "py_ext_bindings.cpp"
    pybind_cpp.write_text(
        "namespace nanobind { void def_fn(const char*, int (*)(int)); }\n"
        "int getBuiltCudaArchitectures();\n"
        "int deferred_op_fn(int);\n"
        'extern "C" void* PyInit_my_ext() {\n'
        "    int a = getBuiltCudaArchitectures();\n"
        '    nanobind::def_fn("deferred", &deferred_op_fn);\n'
        "    return reinterpret_cast<void*>(a);\n"
        "}\n",
        encoding="utf-8",
    )

    # #72: Cross-object `dlsym` wrapper + `-fno-plt` + factory + transitive helper + logging sibling
    fac_helper_cpp = src_d / "ucx_helper.cpp"
    fac_helper_cpp.write_text("int ucx_trans_helper() { return 77; }\n", encoding="utf-8")
    factory_cpp = src_d / "ucx_factory.cpp"
    factory_cpp.write_text(
        "int ucx_trans_helper();\n"
        'extern "C" int makeUcxConnectionManager() { return ucx_trans_helper(); }\n',
        encoding="utf-8",
    )
    wrapper_cpp = src_d / "dl_wrapper.cpp"
    wrapper_cpp.write_text(
        'extern "C" void* dlsym(void*, const char*);\n'
        "void* lookup_plugin_sym(void* h, const char* name) { return dlsym(h, name); }\n",
        encoding="utf-8",
    )
    loader_cpp = src_d / "cache_transceiver.cpp"
    loader_cpp.write_text(
        "void* lookup_plugin_sym(void*, const char*);\n"
        'extern "C" void log_msg(const char*);\n'
        'extern "C" int load_ucx_entry(void* h) {\n'
        '    auto fn = reinterpret_cast<int (*)()>(lookup_plugin_sym(h, "makeUcxConnectionManager"));\n'
        "    return fn();\n"
        "}\n"
        'extern "C" void log_sibling_only() { log_msg("makeUcxConnectionManager status ok"); }\n',
        encoding="utf-8",
    )

    compile_specs: list[tuple[Path, list[Path], list[str]]] = [
        (leaf1_cpp, [leaf1_cpp], []),
        (leaf2_cpp, [leaf2_cpp], []),
        (def1_cpp, [def1_cpp, tmpl_h, helper_inl_h], []),
        (def2_cpp, [def2_cpp, def2_unique_h, tmpl_h, helper_inl_h], []),
        (decl_caller_cpp, [decl_caller_cpp, decl_h], []),
        (inlined_init_cpp, [inlined_init_cpp], []),
        (arch_helper_cpp, [arch_helper_cpp], []),
        (deferred_op_cpp, [deferred_op_cpp], []),
        (pybind_cpp, [pybind_cpp], []),
        (fac_helper_cpp, [fac_helper_cpp], []),
        (factory_cpp, [factory_cpp], []),
        (wrapper_cpp, [wrapper_cpp], []),
        (loader_cpp, [loader_cpp], []),
    ]
    probe_o = tmp_path / "probe.o"
    subprocess.run([cxx, "-c", str(leaf1_cpp), "-o", str(probe_o)], check=True)
    arch = _compiled_host_arch(probe_o)
    extra_plt = ["-fno-plt"] if arch == "x86_64" else []

    ninja_lines: list[str] = []
    for sp, dep_list, cflags in compile_specs:
        oname = f"{sp.name}.o"
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O1",
                "-fPIC",
                f"-I{inc_d}",
                *extra_plt,
                *cflags,
                "-c",
                str(sp),
                "-o",
                str(bdir / oname),
            ],
            check=True,
        )
        deps_body = "".join(f"    {dp}\n" for dp in dep_list)
        ninja_lines.append(f"{oname}: #deps {len(dep_list)}, deps mtime 1 (VALID)\n{deps_body}")

    g = build_native_graph(bdir, repo, ninja_deps_text="".join(ninja_lines), host_arch=arch)

    # #42 & #47: Declaration-only caller AND `torch_op:` whole-object registration both reach
    #            `leaf_secondary.cpp`, `helper_inl.h`, AND `def2_unique.h`!
    for pkey in ("sym:call_decl_only", "torch_op:trtllm::multi_op"):
        reached = g.files_for_portal(pkey, host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/leaf_primary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/leaf_secondary.cpp" in reached
        assert "cpp/include/helper_inl.h" in reached
        assert "cpp/include/def2_unique.h" in reached

    # #45 & #55: Call-free state-writing `.init_array` AND `PyInit_my_ext` + `getBuiltCudaArchitectures`
    #            are in `dlopen_initializer_files`, while deferred `&deferred_op_fn` is NOT!
    assert "cpp/tensorrt_llm/runtime/inlined_init.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/py_ext_bindings.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/cuda_arch_helper.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/deferred_op.cpp" not in g.dlopen_initializer_files

    # #46: Undefined `STB_WEAK` (`NOTYPE WEAK UND`) hook published, while COMDAT template stays out!
    assert "optional_weak_hook" in g.weak_hook_symbols
    assert "multi_comdat_op" not in g.weak_hook_symbols

    # #72: Cross-object `dlsym` wrapper connects `load_ucx_entry` -> `ucx_factory.cpp` + `ucx_helper.cpp`,
    #      while `log_sibling_only` (printing the same string via `log_msg`) does NOT!
    loader_files = g.files_for_portal("sym:load_ucx_entry", host_arch=arch)
    assert "cpp/tensorrt_llm/runtime/ucx_factory.cpp" in loader_files
    assert "cpp/tensorrt_llm/runtime/ucx_helper.cpp" in loader_files
    sibling_files = g.files_for_portal("sym:log_sibling_only", host_arch=arch)
    assert "cpp/tensorrt_llm/runtime/cache_transceiver.cpp" in sibling_files
    assert "cpp/tensorrt_llm/runtime/ucx_factory.cpp" not in sibling_files


def test_toolchain_probe_canary_json_roundtrip_and_dynamic_rules(tmp_path: Path) -> None:
    """Verify dynamic compiler/repo `ToolchainFacts` probing, JSON config roundtrip, and custom ABI rules."""
    from cbts.command.coverage.collection.native_build_graph import main as nbg_cli_main
    from cbts.command.coverage.collection.toolchain_probe import main as probe_cli_main
    from cbts.coverage.collection.toolchain_probe import ToolchainFacts, probe_toolchain_facts
    from click.testing import CliRunner

    repo = tmp_path / "repo"
    (repo / "cpp" / "tensorrt_llm" / "kernels" / "drvK").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "kernels" / "drvK" / "launch.cpp").write_text(
        "void run() { /* CUDADriverWrapper */ }\n", encoding="utf-8"
    )
    ut_dir = repo / "tests" / "unittest" / "custom"
    ut_dir.mkdir(parents=True)
    (ut_dir / "test_reads_cu.py").write_text(
        "from pathlib import Path\n"
        "_R = Path(__file__).resolve().parents[3]\n"
        "def test_src():\n"
        '    assert (_R / "cpp/tensorrt_llm/kernels/drvK/launch.cpp").read_text()\n',
        encoding="utf-8",
    )

    facts_json = tmp_path / "toolchain_facts.json"
    res = CliRunner().invoke(probe_cli_main, ["--repo-root", str(repo), "--out", str(facts_json)])
    assert res.exit_code == 0, res.output
    loaded = ToolchainFacts.load_json(facts_json)
    assert "cpp/tensorrt_llm/kernels/drvK/" in loaded.driver_wrapper_prefixes
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/drvK/launch.cpp") == (
        "unittest/custom/test_reads_cu.py",
    )

    # Custom future-compiler clone suffix + custom CUDA stub marker dynamically drive `restore_symbol`
    future_facts = ToolchainFacts(
        clone_suffixes=("gcc19_ipa",),
        cuda_stub_markers=("__cuda16_host_stub_",),
    )
    proj = restore_symbol(
        "_Z38__cuda16_host_stub__ZN6trtllm6myKernEv.gcc19_ipa.3", toolchain_facts=future_facts
    )
    assert proj.had_stub_wrapper is True
    assert proj.leaf_name == "myKern"

    # CLI `--toolchain-facts` embeds the profile into `NativeBuildGraph` `.json.gz`
    bdir = tmp_path / "build"
    bdir.mkdir()
    future_json = tmp_path / "future_facts.json"
    future_facts.save_json(future_json)
    out_gz = tmp_path / "graph.json.gz"
    res_g = CliRunner().invoke(
        nbg_cli_main,
        [
            "--repo-root",
            str(repo),
            "--build-dir",
            str(bdir),
            "--toolchain-facts",
            str(future_json),
            "--out",
            str(out_gz),
        ],
    )
    assert res_g.exit_code == 0, res_g.output
    g_loaded = NativeBuildGraph.load_json_gz(out_gz)
    assert g_loaded.toolchain_facts is not None
    assert "gcc19_ipa" in g_loaded.toolchain_facts["clone_suffixes"]
    assert callable(probe_toolchain_facts)
