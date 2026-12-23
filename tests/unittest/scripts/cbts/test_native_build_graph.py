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


def _write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _compile_obj(cxx: str, src: Path, obj: Path, *flags: str, **opts: object) -> Path:
    obj.parent.mkdir(parents=True, exist_ok=True)
    std = opts.get("std", "-std=c++17")
    opt = str(opts.get("opt", "-O1"))
    pic = ("-fPIC",) if opts.get("pic", True) else ()
    stdf = (str(std),) if std else ()
    subprocess.run(
        [cxx, *stdf, opt, *pic, *flags, "-c", str(src), "-o", str(obj)], check=True, timeout=60
    )
    return obj


def _make_ar(ar: str, archive: Path, *objs: Path) -> Path:
    archive.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ar, "rcs", str(archive), *(str(o) for o in objs)], check=True, timeout=60)
    return archive


def _ninja_deps(entries: list[tuple[str | Path, list[Path]]], bdir: Path | None = None) -> str:
    chunks: list[str] = []
    for obj, deps in entries:
        orel = obj.relative_to(bdir).as_posix() if isinstance(obj, Path) and bdir else str(obj)
        body = "".join(f"    {d}\n" for d in deps)
        chunks.append(f"{orel}: #deps {len(deps)}, deps mtime 1 (VALID)\n{body}")
    return "".join(chunks)


def _write_target_json(
    reply: Path,
    tid: str,
    ttype: str,
    sources: list[str | dict[str, object]] = (),
    artifacts: list[str] = (),
    deps: list[str] = (),
    **extra: object,
) -> dict[str, str]:
    name = str(extra.get("name") or tid.split("::", 1)[0])
    jname = str(extra.get("json_name") or f"target-{name}.json")
    doc: dict[str, object] = {
        "id": tid,
        "name": name,
        "type": ttype,
        "sources": [s if isinstance(s, dict) else {"path": s} for s in sources],
        "artifacts": [{"path": a} for a in artifacts],
        "dependencies": [{"id": d} for d in deps],
    }
    if (paths := extra.get("paths")) is not None:
        src_p, bld_p = paths  # type: ignore[misc]
        doc["paths"] = {"source": src_p, "build": bld_p}
    if (bt := extra.get("backtrace_files")) is not None:
        doc["backtraceGraph"] = {"files": bt}
    if (libs := extra.get("link_libs")) is not None:
        doc["link"] = {"commandFragments": [{"fragment": f, "role": "libraries"} for f in libs]}  # type: ignore[attr-defined]
    _write_text(reply / jname, json.dumps(doc))
    return {"id": tid, "name": name, "jsonFile": jname}


def _write_codemodel_reply(bdir: Path, targets: list[dict[str, str]], **opts: object) -> Path:
    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    cfg = {"name": opts.get("config_name", "Release"), "targets": targets}
    extra_cfgs = list(opts.get("extra_configs") or [])  # type: ignore[arg-type]
    doc: dict[str, object] = {"configurations": [cfg, *extra_cfgs]}
    if (sdir := opts.get("source_dir")) is not None:
        doc["paths"] = {
            "source": str(sdir),
            **({"build": str(b)} if (b := opts.get("build_dir")) else {}),
        }
    _write_text(reply / str(opts.get("filename", "codemodel-v2-test.json")), json.dumps(doc))
    return reply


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
    qfile = prepare_cmake_file_api(bdir)
    assert qfile.is_file()

    # 1. Polymorphic base header + computed `#include MACRO_HDR`
    base_h = _write_text(
        repo / "cpp/include/base_runner.h",
        "struct BaseRunner { virtual ~BaseRunner() = default; virtual int step(int x) = 0; };\n"
        "BaseRunner* create_runner();\n",
    )
    secret_h = _write_text(
        repo / "cpp/include/secret_math.h", "inline int add_secret(int x) { return x + 7; }\n"
    )

    # 2. Derived class in `derived.cpp` implementing `BaseRunner::step`, plus static `.a` leaf
    archive_leaf_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/archive_leaf.cpp",
        "int archive_compute(int v) { return v * 3; }\n"
        "void __device_stub__kda_decode_kernel(int* p) { if (p) *p = 1; }\n",
    )
    derived_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        '#define TARGET_HDR "secret_math.h"\n#include "base_runner.h"\n#include TARGET_HDR\n'
        "int archive_compute(int v);\n"
        "struct DerivedRunner : BaseRunner { int step(int x) override { return archive_compute(add_secret(x)); } };\n"
        "BaseRunner* create_runner() { return new DerivedRunner(); }\n",
    )

    # 3. `op_entry.cpp` registering `"helix_" "op"` via macro concatenation + TorchLibraryInit
    op_entry_cpp = _write_text(
        repo / "cpp/tensorrt_llm/thop/op_entry.cpp",
        '#include "base_runner.h"\n'
        "namespace torch { struct Library { void _def(const char*, int (*)(int)); };\n"
        "namespace detail { struct TorchLibraryInit { TorchLibraryInit(const char*, void (*)(Library&)); }; }}\n"
        "int run_helix_op(int x) { BaseRunner* r = create_runner(); int out = r->step(x); delete r; return out; }\n"
        '#define OP_PREFIX "helix_"\n'
        "static void TORCH_LIBRARY_init_trtllm(torch::Library& m) {\n"
        '    m._def(OP_PREFIX "op(Tensor x) -> Tensor", &run_helix_op);\n'
        "}\n"
        'static torch::detail::TorchLibraryInit g_reg("trtllm", &TORCH_LIBRARY_init_trtllm);\n',
    )

    # 4. Separate sibling target `lora_cache.cpp` WITH a real user static constructor (`C58`)
    lora_cpp = _write_text(
        repo / "cpp/tensorrt_llm/runtime/lora_cache.cpp",
        "int archive_compute(int v);\nint lora_boot_hook() { return archive_compute(14); }\n"
        "static int g_boot = lora_boot_hook();\nint get_boot() { return g_boot; }\n",
    )

    # 5. Modeling V2 isolated `.so` source
    mv2_cpp = _write_text(
        repo / "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp",
        'extern "C" int qwen_entry(int x) { return x + 1; }\n',
    )

    # Compile objects into CMake-style `.dir` paths + static `.a`
    inc = f"-I{repo / 'cpp' / 'include'}"
    obj_leaf_tmp = _compile_obj(cxx, archive_leaf_cpp, tmp_path / "archive_leaf.o")
    lib_archive = _make_ar(
        ar, repo / "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a", obj_leaf_tmp
    )
    shutil.copy2(lib_archive, bdir / "libprecompiled_leaf.a")
    obj_derived = _compile_obj(
        cxx, derived_cpp, bdir / "CMakeFiles/kernels_src.dir/derived_runner.cpp.o", inc
    )
    obj_op = _compile_obj(cxx, op_entry_cpp, bdir / "CMakeFiles/th_common.dir/op_entry.cpp.o", inc)
    obj_lora = _compile_obj(cxx, lora_cpp, bdir / "CMakeFiles/lora_src.dir/lora_cache.cpp.o")
    obj_mv2 = _compile_obj(cxx, mv2_cpp, bdir / "CMakeFiles/mv2_qwen.dir/qwen_op.cpp.o")

    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    od, oo, ol, om = (str(p.relative_to(bdir)) for p in (obj_derived, obj_op, obj_lora, obj_mv2))
    target_specs = [
        (
            "kernels_src::@1",
            "OBJECT_LIBRARY",
            ["cpp/tensorrt_llm/kernels/derived_runner.cpp"],
            [od],
        ),
        (
            "th_common::@2",
            "SHARED_LIBRARY",
            ["cpp/tensorrt_llm/thop/op_entry.cpp"],
            [oo, "libth_common.so"],
            ["kernels_src::@1"],
        ),
        ("lora_src::@3", "OBJECT_LIBRARY", ["cpp/tensorrt_llm/runtime/lora_cache.cpp"], [ol]),
        (
            "mv2_qwen::@4",
            "SHARED_LIBRARY",
            ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"],
            [om, "libtrtllm_mv2_qwen.so"],
        ),
    ]
    _write_codemodel_reply(bdir, [_write_target_json(reply, *spec) for spec in target_specs])
    ninja_deps = _ninja_deps(
        [
            (obj_derived, [derived_cpp, base_h, secret_h]),
            (obj_op, [op_entry_cpp, base_h]),
            (obj_lora, [lora_cpp]),
            (obj_mv2, [mv2_cpp]),
        ],
        bdir,
    )

    host_arch_here = _compiled_host_arch(obj_derived)
    graph = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps, host_arch=host_arch_here)

    # Round-trip through `.json.gz`
    gz_path = tmp_path / "native_build_graph.json.gz"
    graph.save_json_gz(gz_path)
    reloaded = NativeBuildGraph.load_json_gz(gz_path)

    touched = reloaded.files_for_portal("torch_op:trtllm::helix_op", host_arch=host_arch_here)
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" in touched
    assert "cpp/include/base_runner.h" in touched
    assert "cpp/tensorrt_llm/kernels/derived_runner.cpp" in touched
    assert "cpp/include/secret_math.h" in touched
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" not in touched
    assert reloaded.portal_to_objects.get("cuda_kernel:kda_decode_kernel")
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" not in reloaded.dlopen_initializer_files
    assert not reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp", ["cpp/tensorrt_llm/runtime/lora_cache.cpp"]
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp", ["cpp/tensorrt_llm/thop/op_entry.cpp"]
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp", ["cpp/tensorrt_llm/kernels/CMakeLists.txt"]
    )

    # 5) Modeling V2 family isolation & ELF host_arch auto-detection
    assert reloaded.host_archs in ({"x86_64"}, {"aarch64"})
    assert reloaded.mv2_family_files == {
        "qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"}
    }

    # 6) CLI `--prepare-query` smoke check
    cli_bdir = tmp_path / "cli_build"
    res = CliRunner().invoke(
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
        known_files={"cpp/tensorrt_llm/thop/shared_op.cpp", "cpp/include/avx_simd.h"},
        object_files={
            "shared.o": {"cpp/tensorrt_llm/thop/shared_op.cpp", "cpp/include/avx_simd.h"}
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
            "shared.o": {"cpp/tensorrt_llm/thop/shared_op.cpp", "cpp/include/neon_simd.h"},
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
    # 1) Generic wrapper + ABI tag + compiler clone + ELF version + Itanium `I...E` self-repair
    p1 = restore_symbol(
        "_ZN12tensorrt_llm7kernels31__any_vendor_stub__my_gemm_kernB5cxx11EPf.isra.0@@VERS_1"
    )
    assert p1.had_stub_wrapper
    assert p1.repaired_mangled == "_ZN12tensorrt_llm7kernels12my_gemm_kernEPf"
    assert p1.qualified_name == "tensorrt_llm::kernels::my_gemm_kern"
    assert p1.leaf_name == "my_gemm_kern"

    p_box = restore_symbol("_ZN3BoxIiE3runEv")
    assert p_box.repaired_mangled == "_ZN3BoxIiE3runEv"
    assert p_box.qualified_name == "Box::run"
    assert p_box.leaf_name == "run"

    p_lit = restore_symbol("_ZN3BoxILi128EE3runEv")
    assert p_lit.qualified_name == "Box::run"
    assert p_lit.leaf_name == "run"

    p_fn_t = restore_symbol("_ZN3BoxIFvvEE20__device_stub_launchIdEEvT_")
    assert p_fn_t.had_stub_wrapper
    assert p_fn_t.repaired_mangled == "_ZN3BoxIFvvEE6launchIdEEvT_"
    assert p_fn_t.qualified_name == "Box::launch"
    assert p_fn_t.leaf_name == "launch"

    # 2) Sub-TU function-level isolation on real `g++`-compiled `.o`s:
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    src_dir = repo / "cpp" / "tensorrt_llm" / "common"
    obj_dir = bdir / "CMakeFiles" / "common_src.dir"
    leaf_a = _write_text(src_dir / "leaf_a.cpp", "int leaf_a_fn(int x) { return x + 10; }\n")
    leaf_b = _write_text(src_dir / "leaf_b.cpp", "int leaf_b_fn(int x) { return x + 20; }\n")
    util_cpp = _write_text(
        src_dir / "shared_util.cpp",
        "int leaf_a_fn(int);\nint leaf_b_fn(int);\n"
        "int used_helper(int x) { return leaf_a_fn(x); }\n"
        "int unused_helper(int x) { return leaf_b_fn(x); }\n",
    )
    entry_cpp = _write_text(
        src_dir / "entry.cpp",
        'int used_helper(int);\nextern "C" int entry_portal(int x) { return used_helper(x); }\n',
    )
    deps_entries = [
        (_compile_obj(cxx, sp, obj_dir / f"{sp.name}.o"), [sp])
        for sp in (leaf_a, leaf_b, util_cpp, entry_cpp)
    ]
    graph = build_native_graph(bdir, repo, ninja_deps_text=_ninja_deps(deps_entries, bdir))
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
    for rel_s in (
        "CMakeLists.txt",
        "tensorrt_llm/kernels/CMakeLists.txt",
        "tensorrt_llm/kernels/kda/CMakeLists.txt",
        "tensorrt_llm/flash_mla/CMakeLists.txt",
        "cmake/modules/cuda_configuration.cmake",
        "cmake/modules/visual_gen.cmake",
    ):
        _write_text(cpp_root / rel_s, "# cmake\n")

    kda_cpp = _write_text(
        cpp_root / "tensorrt_llm/kernels/kda/kdaDecode.cpp",
        "inline int comdat_inline_helper(int v) { return v + 1; }\n"
        "__attribute__((weak)) int custom_weak_hook(int v) { return v; }\n"
        "int run_kda(int v) { return comdat_inline_helper(v) + custom_weak_hook(v); }\n",
    )
    mla_cpp = _write_text(
        cpp_root / "tensorrt_llm/flash_mla/flashMla.cpp", "int run_mla(int v) { return v * 2; }\n"
    )
    kda_obj = _compile_obj(cxx, kda_cpp, bdir / "CMakeFiles/kda_src.dir/kdaDecode.cpp.o")
    mla_obj = _compile_obj(cxx, mla_cpp, bdir / "CMakeFiles/flash_mla_mod.dir/flashMla.cpp.o")

    t_refs = [
        _write_target_json(
            reply_dir,
            "kda_src::@1",
            "OBJECT_LIBRARY",
            ["tensorrt_llm/kernels/kda/kdaDecode.cpp"],
            [str(kda_obj.relative_to(bdir))],
            paths=("tensorrt_llm/kernels/kda", "tensorrt_llm/kernels/kda"),
            backtrace_files=[
                "tensorrt_llm/kernels/kda/CMakeLists.txt",
                "cmake/modules/cuda_configuration.cmake",
            ],
        ),
        _write_target_json(
            reply_dir,
            "th_common::@2",
            "SHARED_LIBRARY",
            artifacts=["libth_common.so"],
            deps=["kda_src::@1"],
            paths=("tensorrt_llm/thop", "tensorrt_llm/thop"),
            backtrace_files=["CMakeLists.txt"],
        ),
        _write_target_json(
            reply_dir,
            "flash_mla_mod::@3",
            "MODULE_LIBRARY",
            ["tensorrt_llm/flash_mla/flashMla.cpp"],
            [str(mla_obj.relative_to(bdir))],
            paths=("tensorrt_llm/flash_mla", "tensorrt_llm/flash_mla"),
            backtrace_files=[
                "tensorrt_llm/flash_mla/CMakeLists.txt",
                "cmake/modules/visual_gen.cmake",
            ],
            json_name="target-flash_mla.json",
        ),
    ]
    _write_codemodel_reply(bdir, t_refs, source_dir=cpp_root, build_dir=bdir)
    graph = build_native_graph(
        bdir, repo, ninja_deps_text=_ninja_deps([(kda_obj, [kda_cpp]), (mla_obj, [mla_cpp])], bdir)
    )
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
    # Parent directory `CMakeLists.txt`, own `kda/CMakeLists.txt`, shared `.cmake`, untracked new CMake,
    # and global `scripts/build_wheel.py` DO conflict (matching `TouchDB.has_target_cone_drift_conflict`)!
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/kda/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/cmake/modules/cuda_configuration.cmake"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/brand_new/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["scripts/build_wheel.py"])

    # Non-COMDAT `__attribute__((weak))` hook is captured, while ODR COMDAT `inline` helper is excluded!
    assert "custom_weak_hook" in graph.weak_hook_symbols
    assert "comdat_inline_helper" not in graph.weak_hook_symbols


def test_indirect_init_array_ifunc_and_portal_disambiguation(tmp_path: Path) -> None:
    """Verify `.init_array` indirect pointer/vtable traversal, 1-char strings, and `owner_cls | leaf`."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    ind_cpp = _write_text(
        repo / "cpp/tensorrt_llm/thop/indirect_boot.cpp",
        "int hidden_boot_fn() { return 42; }\n"
        "static int (* volatile g_fp)() = &hidden_boot_fn;\n"
        "struct BaseInit { virtual int vboot() = 0; };\n"
        "struct DerivedInit : BaseInit { int vboot() override { return g_fp(); } };\n"
        "static int run_v(BaseInit* b) { return b->vboot(); }\n"
        "static DerivedInit g_der;\n"
        "static int g_run = run_v(&g_der);\n"
        'extern "C" const char* single_char_reg() { return "z"; }\n',
    )
    ind_obj = _compile_obj(
        cxx, ind_cpp, bdir / "CMakeFiles/th_common.dir/indirect_boot.cpp.o", opt="-O2"
    )
    facts = parse_elf_bytes(ind_obj.read_bytes(), "indirect_boot.o")
    assert facts is not None
    assert any("hidden_boot_fn" in s for s in facts.init_called_symbols)
    assert "z" in facts.registration_strings

    # 2) `owner_cls | leaf` union in `files_for_portal`: renamed class `PyAlias` with inlined `.f()`
    # must not stop early on an unrelated `leaf='f'` in another TU!
    g = NativeBuildGraph(
        known_files={"cpp/a_unrel.cpp", "cpp/b_alias.cpp"},
        object_files={"a.o": {"cpp/a_unrel.cpp"}, "b.o": {"cpp/b_alias.cpp"}},
        portal_to_objects={"sym:f": {"a.o"}, "op_name:PyAlias": {"b.o"}},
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
    """Verify `EM_CUDA` `STO_CUDA_ENTRY` cubin extraction, `libzstd` streaming, and fail-loud."""
    import io
    import sys
    import tarfile

    from cbts.coverage.collection import native_build_graph as nbg

    cxx, _ar = _require_cxx()
    cubin_src = _write_text(
        tmp_path / "fmha_stub.cpp",
        'extern "C" void fmha_sm80_kernel_entry(float* p) { if (p) *p = 1.0f; }\n'
        "namespace cubin_pkg {\n"
        "__attribute__((noinline, used)) void shared_token(float* p) { if (p) *p = 2.0f; }\n"
        "__attribute__((noinline, used)) static void unmarked_device_helper(float* p) { (void)p; }\n"
        "extern const int mangled_device_lut[4] = {1, 2, 3, 4};\n"
        '}\nextern "C" int data_only_export = 9;\n',
    )
    cubin_raw_o = _compile_obj(cxx, cubin_src, tmp_path / "fmha_sm80.raw.o", pic=False)
    elf_bytes = _patch_elf_as_cuda_cubin(
        cubin_raw_o.read_bytes(), {"fmha_sm80_kernel_entry", "_ZN9cubin_pkg12shared_tokenEPf"}
    )

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
        for tname, payload in (
            ("padding.bin", b"\x00" * 300_000),
            ("kernels/fmha_sm80.cubin", elf_bytes),
        ):
            tinfo = tarfile.TarInfo(name=tname)
            tinfo.size = len(payload)
            tf.addfile(tinfo, io.BytesIO(payload))

    tar_bytes = tar_buf.getvalue()
    mid = len(tar_bytes) // 2
    zst_multi_frame = _compress_zstd_via_libzstd(tar_bytes[:mid]) + _compress_zstd_via_libzstd(
        tar_bytes[mid:]
    )
    archive_path = tmp_path / "fmha_sm80.cubin.tar.zst"
    archive_path.write_bytes(zst_multi_frame)

    # 1) Block optional Python wheels AND `zstd` CLI (exact official TRT-LLM container layout):
    # extraction must succeed purely in-process via `libzstd.so.1`!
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

    # Also verify exact `_ZSTD_OUT_CHUNK_BYTES` (256 KiB / 512 KiB) frame boundaries,
    # multi-frame exact-chunk streams, valid empty frames, and truncated frames in `libzstd`:
    def _stream_decomp(raw_b: bytes) -> bytes:
        if not raw_b:
            raise ValueError("incomplete or truncated Zstandard frame")
        with nbg._ZstdStreamReader(io.BytesIO(raw_b), nbg._load_libzstd()) as zr:
            return io.BufferedReader(zr).read()

    exact_chunk = b"\x5a\xa5\x12\x34" * (nbg._ZSTD_OUT_CHUNK_BYTES // 4)
    assert _stream_decomp(_compress_zstd_via_libzstd(exact_chunk)) == exact_chunk
    exact_2x = exact_chunk * 2
    zst_exact_2x = _compress_zstd_via_libzstd(exact_2x)
    assert _stream_decomp(zst_exact_2x) == exact_2x
    assert (
        _stream_decomp(
            _compress_zstd_via_libzstd(exact_chunk) + _compress_zstd_via_libzstd(exact_chunk)
        )
        == exact_2x
    )
    assert _stream_decomp(_compress_zstd_via_libzstd(b"")) == b""
    with pytest.raises(ValueError, match="incomplete or truncated"):
        _stream_decomp(b"")
    with pytest.raises(ValueError):
        _stream_decomp(zst_exact_2x[:-3])

    # 2) If `libzstd.so.1` is also absent, `cmake -E tar xf` fallback extracts the cubin cleanly
    if orig_which("cmake"):
        single_frame_path = tmp_path / "fmha_single.cubin.tar.zst"
        single_frame_path.write_bytes(_compress_zstd_via_libzstd(tar_bytes))
        monkeypatch.setattr(nbg, "_load_libzstd", lambda: None)
        kernels_cmake = nbg.extract_cubin_tar_zst_kernels(single_frame_path)
        assert "fmha_sm80_kernel_entry" in kernels_cmake

    # 3) Unpulled Git LFS text pointer cleanly returns `set()` without failing
    lfs_ptr = _write_text(
        tmp_path / "unpulled.cubin.tar.zst",
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "size 98765\n",
    )
    assert nbg.extract_cubin_tar_zst_kernels(lfs_ptr) == set()

    # 4) Corrupt binary archive or missing all decompressors raises `RuntimeError` (never silent!)
    corrupt_path = tmp_path / "corrupt.cubin.tar.zst"
    corrupt_path.write_bytes(b"\x28\xb5\x2f\xfd\xff\x00\x11\x22corrupt_payload")
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="Failed to extract cubin archive"):
        nbg.extract_cubin_tar_zst_kernels(corrupt_path)

    with monkeypatch.context() as mp:
        mp.setattr(nbg, "_load_libzstd", lambda: None)
        mp.setattr(nbg.shutil, "which", lambda _cmd, *a, **kw: None)
        with pytest.raises(RuntimeError, match="no Zstandard decompressor available"):
            nbg.extract_cubin_tar_zst_kernels(archive_path)

    # 5) Full graph check:
    repo = tmp_path / "cuda_repo"
    bdir = repo / "cpp" / "build"
    kdir = repo / "cpp" / "tensorrt_llm" / "kernels"
    kdir.mkdir(parents=True)

    data_cubin_src = _write_text(tmp_path / "data_cubin.cpp", 'extern "C" int shared_token = 77;\n')
    data_cubin_o = _compile_obj(cxx, data_cubin_src, tmp_path / "data_cubin.o", std=None, pic=False)
    (kdir / "data_only.cubin").write_bytes(
        _patch_elf_as_cuda_cubin(data_cubin_o.read_bytes(), set())
    )
    (kdir / "real_kern.cubin").write_bytes(elf_bytes)

    host_cpp = _write_text(
        kdir / "host_launcher.cpp",
        'extern "C" void shared_token() {}\n'
        "namespace host_pkg { void unmarked_device_helper() {}\n"
        "extern const int mangled_device_lut[2] = {5, 6}; }\n"
        'extern "C" const char* host_reg_ref() { return "fmha_sm80_kernel_entry"; }\n',
    )
    host_o = _compile_obj(cxx, host_cpp, bdir / "host_launcher.cpp.o", std=None)
    h_arch = _compiled_host_arch(host_o)
    cg = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([("host_launcher.cpp.o", [host_cpp])]),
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
    """Verify `native-build-graph-v3` interning + dead-unit pruning is lossless and rejects legacy v1/v2."""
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
            for alias in (sym, f"moe_gemm_runner_{fn_i}"):
                portals[f"sym:{alias}"] = {uid}
            portals[f"so_sym:libth_common.so:{sym}"] = {uid}

    common_kw: dict[str, object] = dict(
        host_archs={"x86_64"},
        file_target_cones={
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": (("th_common",), ("th_common",))
        },
        mv2_family_files={"qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"}},
        weak_hook_symbols={"weak_hook_a"},
    )
    g_naive = NativeBuildGraph(
        known_files=set(known_files),
        object_files={k: set(v) for k, v in object_files.items()},
        object_forward_deps=naive_fwd,
        portal_to_objects={k: set(v) for k, v in portals.items()},
        **common_kw,
    )
    g_v2 = NativeBuildGraph(
        known_files=set(known_files),
        object_files={k: set(v) for k, v in object_files.items()},
        object_forward_deps=hub_fwd,
        portal_to_objects={k: set(v) for k, v in portals.items()},
        **common_kw,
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

    with pytest.raises(ValueError, match="Unsupported build graph schema"):
        NativeBuildGraph.from_dict(v1_dict)
    v2_stale = dict(g_v2.to_dict(), schema="native-build-graph-v2")
    with pytest.raises(ValueError, match="Unsupported build graph schema"):
        NativeBuildGraph.from_dict(v2_stale)
    loaded_v2 = NativeBuildGraph.load_json_gz(gz_v2_path)
    assert loaded_v2.known_files == g_naive.known_files
    assert loaded_v2.file_target_cones == g_naive.file_target_cones
    assert loaded_v2.mv2_family_files == g_naive.mv2_family_files
    assert loaded_v2.weak_hook_symbols == g_naive.weak_hook_symbols

    for pkey in list(portals.keys()) + ["sym:nonexistent_symbol"]:
        assert loaded_v2.files_for_portal(pkey) == g_naive.files_for_portal(pkey)

    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/tensorrt_llm/kernels/arm_only.cu"},
        object_files={"arm.o": {"cpp/tensorrt_llm/kernels/arm_only.cu"}},
        portal_to_objects={next(iter(portals.keys())): {"arm.o"}},
    )
    merged_v1 = NativeBuildGraph.merge([g_naive, g_arm])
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
        linear_hit = next(((st, ed, nm) for st, ed, nm in overlapping if st <= probe < ed), None)
        assert ridx.find(probe) == linear_hit

    # Real TensorRT-LLM layout: `bdir` = `<repo>/cpp/build` INSIDE `repo`!
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    comdat_h = _write_text(
        repo / "cpp/include/comdat_inline.h",
        "inline __attribute__((noinline)) int shared_comdat_fn(int x) { return x + 7; }\n",
    )

    # Precompiled `.a` living ONLY under `repo/cpp/tensorrt_llm/kernels/` (not in `cpp/build`)
    prebuilt_src = _write_text(
        tmp_path / "trtllm_gen_ext.cpp",
        'extern "C" int shard_entry_01(int v);\n'
        "namespace trtllm { void fmha_gen_launch() {} }\n"
        "static int g_arch_init = shard_entry_01(1) + (trtllm::fmha_gen_launch(), 1);\n",
    )
    prebuilt_o = _compile_obj(cxx, prebuilt_src, tmp_path / "trtllm_gen_ext.o")
    compiled_arch = _compiled_host_arch(prebuilt_o)
    _make_ar(ar, repo / "cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a", prebuilt_o)
    # Cross-architecture precompiled `.a` checked into `repo/cpp/tensorrt_llm/kernels/`
    cross_o_bytes = bytearray(prebuilt_o.read_bytes())
    orig_em = int.from_bytes(cross_o_bytes[18:20], "little")
    cross_o_bytes[18:20] = (183 if orig_em == 62 else 62).to_bytes(2, "little")
    cross_o = tmp_path / "trtllm_gen_cross_arch.o"
    cross_o.write_bytes(cross_o_bytes)
    _make_ar(ar, repo / "cpp/tensorrt_llm/kernels/libTrtLlmCrossArch.a", cross_o)

    # Third-party `_deps` static archive with `.init_array` constructor inside `cpp/build/_deps/`
    deps_src = _write_text(
        tmp_path / "absl_init.cpp",
        'extern "C" __attribute__((noinline, used)) void absl_internal_boot() {}\n'
        "static int g_absl = (absl_internal_boot(), 1);\n",
    )
    deps_o = _compile_obj(cxx, deps_src, bdir / "_deps/abseil-build/absl_init.o")
    _make_ar(ar, bdir / "_deps/abseil-build/libabsl_base.a", deps_o)

    # Generate 34 `.o` files (>= 32 threshold), reusing compiled `shard_02.cpp.o` for `03..33`
    inc_arg = f"-I{repo / 'cpp' / 'include'}"
    obj_paths: list[Path] = []
    src_rels: list[str] = []
    ninja_entries: list[tuple[Path, list[Path]]] = []
    template_o: Path | None = None
    gen_cfg_h = bdir / "_deps/abseil-build/generated_cfg.h"
    for i in range(34):
        extra_call = "trtllm::fmha_gen_launch();" if i == 0 else ""
        fn_idx = i if i <= 2 else 2
        s_path = _write_text(
            repo / f"cpp/tensorrt_llm/kernels/shard_{i:02d}.cpp",
            '#include "comdat_inline.h"\n'
            "namespace trtllm { void fmha_gen_launch(); }\n"
            f'extern "C" int shard_entry_{fn_idx:02d}(int v) '
            f"{{ {extra_call} return shared_comdat_fn(v) + {fn_idx}; }}\n",
        )
        o_path = bdir / f"CMakeFiles/kernels_static.dir/shard_{i:02d}.cpp.o"
        if i <= 2:
            _compile_obj(cxx, s_path, o_path, inc_arg)
            if i == 2:
                template_o = o_path
        else:
            assert template_o is not None
            shutil.copyfile(template_o, o_path)
        obj_paths.append(o_path)
        src_rels.append(s_path.relative_to(repo).as_posix())
        ninja_entries.append((o_path, [s_path, comdat_h, gen_cfg_h]))

    # CMake intermediate `STATIC_LIBRARY` `.a` bundling all 34 `.o`s (must be skipped, not double-parsed!)
    _make_ar(ar, bdir / "libkernels_static.a", *obj_paths)

    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    _write_codemodel_reply(
        bdir,
        [
            _write_target_json(
                reply, "kernels_static::@1", "STATIC_LIBRARY", src_rels, ["libkernels_static.a"]
            ),
            _write_target_json(
                reply,
                "bindings::@2",
                "MODULE_LIBRARY",
                [],
                ["libbindings.so"],
                ["kernels_static::@1"],
            ),
        ],
        source_dir=repo,
    )

    graph = build_native_graph(
        bdir, repo, ninja_deps_text=_ninja_deps(ninja_entries, bdir), host_arch=compiled_arch
    )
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
        "portal:libbindings.so:shard_entry_00", host_arch=compiled_arch
    )
    assert "cpp/tensorrt_llm/kernels/shard_00.cpp" in hit_00
    assert "cpp/include/comdat_inline.h" in hit_00
    assert (
        reloaded.files_for_portal("so_sym:libbindings.so:shard_entry_00", host_arch=compiled_arch)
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
    reply = bdir / ".cmake" / "api" / "v1" / "reply"

    long_mangled = (
        "_ZN12tensorrt_llm3_v17kernels4mmha33masked_multihead_attention_kernel"
        "I13__nv_bfloat16S4_S4_NS1_12KVBlockArrayENS1_14KVLinearBufferELj128ELb1ELb1ELb0EE"
        "EvNT_6ParamsEP11CUstream_st_padding_beyond_128_bytes_check"
    )
    assert len(long_mangled) > 180

    cu_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/mmha_stub.cpp",
        f'static const char* kRegName = "{long_mangled}";\n'
        "namespace tensorrt_llm { namespace _v1 { namespace kernels {\n"
        "template <typename T, int N>\n"
        "__attribute__((noinline, used)) static void local_gemm_kern(const T* p) { (void)p; }\n"
        "const char* host_entry(const float* p) { local_gemm_kern<float, 128>(p); return kRegName; }\n"
        "}}} // namespace\n",
    )
    obj_p = _compile_obj(cxx, cu_cpp, bdir / "mmha_stub.cpp.o", std=None)
    stub_arch = _compiled_host_arch(obj_p)
    _write_codemodel_reply(
        bdir,
        [
            _write_target_json(
                reply,
                "k::@1",
                "OBJECT_LIBRARY",
                ["cpp/tensorrt_llm/kernels/mmha_stub.cpp"],
                ["mmha_stub.cpp.o"],
            )
        ],
        source_dir=repo,
    )
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([("mmha_stub.cpp.o", [cu_cpp])]),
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
    hdr = _write_text(
        repo / "cpp/include/shared_log.h",
        "#pragma once\nnamespace trtllm {\n"
        "template <typename T> __attribute__((noinline)) inline int log_val(T x) {\n"
        "    return static_cast<int>(x) + 1;\n}\n}\n",
    )
    op_a = _write_text(
        repo / "cpp/tensorrt_llm/thop/op_a.cpp",
        '#include "shared_log.h"\n'
        "namespace c10 { namespace impl { namespace detail {\n"
        "struct BaseKernel { virtual ~BaseKernel() = default; virtual int call() = 0; };\n"
        "template <int (*Fn)()> struct WrapFunctionIntoFunctor_ : BaseKernel {\n"
        "    int call() override { return Fn(); }\n};\n"
        "void register_kernel(const char*, BaseKernel*); }}}\n"
        "int run_op_a() { int* p = new int(trtllm::log_val(3)); int r = *p; delete p; return r; }\n"
        "static int reg_a = (c10::impl::detail::register_kernel(\n"
        '    "trtllm::op_a", new c10::impl::detail::WrapFunctionIntoFunctor_<&run_op_a>()), 0);\n',
    )
    op_b = _write_text(
        repo / "cpp/tensorrt_llm/thop/op_b.cpp",
        '#include "shared_log.h"\nint run_op_b() { return trtllm::log_val(9); }\n',
    )
    test_cpp = _write_text(
        repo / "cpp/tests/unit_tests/allocTest.cpp",
        "#include <cstddef>\n#include <cstdlib>\n"
        "void* operator new(std::size_t n) { return std::malloc(n ? n : 1); }\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        'extern "C" __attribute__((noinline, used)) int test_boot_helper() { return 42; }\n'
        "static int g_test_reg = test_boot_helper();\n",
    )

    inc = f"-I{repo / 'cpp' / 'include'}"
    specs = [
        ("thop/op_a.cpp.o", op_a, [op_a, hdr]),
        ("thop/op_b.cpp.o", op_b, [op_b, hdr]),
        ("tests/unit_tests/allocTest.cpp.o", test_cpp, [test_cpp]),
    ]
    for rel_o, src, _ in specs:
        _compile_obj(cxx, src, bdir / rel_o, inc)
    comdat_arch = _compiled_host_arch(bdir / "thop" / "op_a.cpp.o")
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(ro, ds) for ro, _, ds in specs]),
        host_arch=comdat_arch,
    )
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
    cfg_h = _write_text(
        repo / "cpp/include/config.h", "#pragma once\n#define TRTLLM_CAT(a, b) a##b\n"
    )
    exc_h = _write_text(
        repo / "cpp/include/tllm_exc.h",
        "#pragma once\n#include <stdexcept>\n"
        "struct TllmExc : std::runtime_error { using std::runtime_error::runtime_error; ~TllmExc() override; };\n",
    )
    poly_h = _write_text(
        repo / "cpp/include/poly_runner.h",
        "#pragma once\n#include <memory>\n"
        "#define DECL_RUNNER(P) struct P##Runner : std::enable_shared_from_this<P##Runner> { \\\n"
        "    virtual ~P##Runner() = default; virtual int go() = 0; }\n"
        "DECL_RUNNER(Poly);\n",
    )
    boot_cpp = _write_text(
        repo / "cpp/tensorrt_llm/common/boot.cpp",
        '#include "config.h"\n#include "tllm_exc.h"\nTllmExc::~TllmExc() = default;\n'
        "namespace { __attribute__((noinline)) int boot_probe(int v) {\n"
        '    if (v < 0) throw TllmExc("bad"); return v + 1;\n} }\n'
        "int g_boot = boot_probe(1);\n",
    )
    sub_exc_cpp = _write_text(
        repo / "cpp/tensorrt_llm/common/sub_exc.cpp",
        '#include "config.h"\n#include "tllm_exc.h"\n#include "poly_runner.h"\n'
        "struct SubExc : TllmExc { using TllmExc::TllmExc; ~SubExc() override; };\n"
        "SubExc::~SubExc() = default;\n"
        "struct MixedRunner : std::runtime_error, PolyRunner {\n"
        '    MixedRunner() : std::runtime_error("m") {}\n'
        "    int go() override;\n};\n"
        "int MixedRunner::go() { return 7; }\n",
    )
    kern_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/gemm.cpp",
        '#include "config.h"\n#include "tllm_exc.h"\n'
        'extern "C" int run_gemm_only(int x) { if (x < 0) throw TllmExc("err"); return x * 2; }\n',
    )
    poly_caller_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/poly_caller.cpp",
        '#include "config.h"\n#include "poly_runner.h"\n'
        'extern "C" int call_poly(PolyRunner* r) { return r->go(); }\n',
    )

    inc = f"-I{repo / 'cpp' / 'include'}"
    tu_specs = [
        ("common/boot.cpp.o", boot_cpp, [boot_cpp, cfg_h, exc_h]),
        ("common/sub_exc.cpp.o", sub_exc_cpp, [sub_exc_cpp, cfg_h, exc_h, poly_h]),
        ("kernels/gemm.cpp.o", kern_cpp, [kern_cpp, cfg_h, exc_h]),
        ("kernels/poly_caller.cpp.o", poly_caller_cpp, [poly_caller_cpp, cfg_h, poly_h]),
    ]
    for rel_o, src, _ in tu_specs:
        _compile_obj(cxx, src, bdir / rel_o, inc)
    paste_arch = _compiled_host_arch(bdir / "common" / "boot.cpp.o")
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(ro, ds) for ro, _, ds in tu_specs]),
        host_arch=paste_arch,
    )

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
    """Verify strict `iter_ar_members` header/size/BSD/GNU/EOF validation and zero-length members."""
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
    bdir.mkdir(parents=True)
    corrupt_a = repo / "cpp/tensorrt_llm/kernels/libcorrupt.a"
    corrupt_a.parent.mkdir(parents=True)
    corrupt_a.write_bytes(b"!<arch>\n" + _make_ar_hdr("loop.o/", "-60"))
    with pytest.raises(ValueError):
        build_native_graph(bdir, repo)


def test_same_section_reloc_free_helper_and_fno_plt_got_calls(tmp_path: Path) -> None:
    """Verify same-section relocation-free local calls & stripped fallback and `-fno-plt` GOT calls."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    sdir = repo / "cpp" / "tensorrt_llm" / "common"
    base_srcs = [
        _write_text(sdir / fn, body)
        for fn, body in {
            "leaf.cpp": 'extern "C" int ext_leaf(int x) { return x + 5; }\n',
            "other_leaf.cpp": 'extern "C" int other_ext(int x) { return x + 9; }\n',
            "entry_same_sec.cpp": (
                'extern "C" int ext_leaf(int);\nextern "C" int other_ext(int);\n'
                "static __attribute__((noinline)) int local_helper(int x) { return ext_leaf(x) * 2; }\n"
                'extern "C" int entry_fn(int x) { return local_helper(x); }\n'
                'extern "C" int unrelated_other(int x) { return other_ext(x); }\n'
            ),
            "boot_call.cpp": 'extern "C" int boot_direct(int x) { return x + 1; }\n',
            "boot_tail.cpp": 'extern "C" void boot_tail(int) {}\n',
            "cb_only.cpp": 'extern "C" int deferred_cb(int x) { return x * 4; }\n',
        }.items()
    ]
    init_plt_cpp = _write_text(
        sdir / "init_plt.cpp",
        "namespace torch { namespace detail { void register_cb(const char*, int (*)(int)); }}\n"
        'extern "C" int boot_direct(int);\nextern "C" void boot_tail(int);\nextern "C" int deferred_cb(int);\n'
        "namespace torch { void Library_reg(int (*)(int)); }\n"
        "static __attribute__((noinline)) void run_tail(int v) { int r = boot_direct(v); boot_tail(r); }\n"
        "static int g_init = (torch::Library_reg(&deferred_cb), run_tail(3), 0);\n",
    )

    for sp in base_srcs:
        _compile_obj(cxx, sp, bdir / f"{sp.name}.o", opt="-O2")
    arch = _compiled_host_arch(bdir / "leaf.cpp.o")
    plt_flag_sets: list[list[str]] = [["-fplt"], *([["-fno-plt"]] if arch == "x86_64" else [])]
    nd = _ninja_deps([(f"{sp.name}.o", [sp]) for sp in [*base_srcs, init_plt_cpp]])

    for plt_flags in plt_flag_sets:
        _compile_obj(cxx, init_plt_cpp, bdir / "init_plt.cpp.o", *plt_flags, opt="-O2")
        g = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)

        # `entry_fn` reaches `leaf.cpp` via same-section `local_helper`, NOT `other_leaf.cpp`
        efiles = g.files_for_portal("sym:entry_fn", host_arch=arch)
        assert "cpp/tensorrt_llm/common/entry_same_sec.cpp" in efiles
        assert "cpp/tensorrt_llm/common/leaf.cpp" in efiles
        assert "cpp/tensorrt_llm/common/other_leaf.cpp" not in efiles

        # Both direct call and tail-jump targets are marked in `dlopen_initializer_files`,
        # while callback-only `deferred_cb` (`cb_only.cpp`) is NOT!
        assert "cpp/tensorrt_llm/common/init_plt.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_call.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_tail.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/cb_only.cpp" not in g.dlopen_initializer_files

    # Also verify whole-object fallback when local symbol metadata is stripped (`strip -x`)
    strip_bin = shutil.which("strip")
    if strip_bin:
        subprocess.run(
            [strip_bin, "-x", str(bdir / "entry_same_sec.cpp.o")], check=True, timeout=60
        )
        g_strip = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)
        assert "cpp/tensorrt_llm/common/leaf.cpp" in g_strip.files_for_portal(
            "sym:entry_fn", host_arch=arch
        )


def test_portal_tiered_host_and_library_isolation() -> None:
    """Verify per-host tier filtering and library-scoped & constructor fallback."""
    # 1) x86 exact `Config.value` and `cuda_kernel:K` must NOT mask Arm `Config` / `sym:K` fallback,
    # and missing-host queries return `set()` without cross-host borrowing.
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/x86_cfg.cpp", "cpp/x86_kern.cu"},
        object_files={"cfg.o": {"cpp/x86_cfg.cpp"}, "kern.o": {"cpp/x86_kern.cu"}},
        portal_to_objects={
            "so:libb.so": {"cfg.o"},
            "sym:Config::value": {"cfg.o# _ZN6Config5valueEv".replace(" ", "")},
            "cuda_kernel:my_kern": {"kern.o"},
        },
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/arm_cfg.cpp", "cpp/arm_kern.cpp"},
        object_files={"cfg.o": {"cpp/arm_cfg.cpp"}, "kern.o": {"cpp/arm_kern.cpp"}},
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

    # 2) Unlinked library's `"Runner.step"` string must NOT hijack `libreal.so` when `Runner::step`
    # is inlined; `Other::f` in `libwrap.so` must NOT hide top-level `f` in `libdep.so`; explicit
    # same-host `so_sym` works without `so:` row; unknown-membership `Alias.__init__` diagnostic
    # must NOT hide bare `__init__` constructor registration!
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
    """Verify CMake/Ninja provenance, link ownership, stale-dep protection, and validation."""
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    cpp_dir = repo / "cpp"
    bdir = cpp_dir / "build"
    reply = bdir / ".cmake" / "api" / "v1" / "reply"

    gen_py = _write_text(repo / "scripts/gen_fmha.py", "# generator\n")
    attn_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/attentionOp.cpp", "int attn_seed() { return 12; }\n"
    )
    prod_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/prod_src.cpp", "int prod_fn() { return 5; }\n"
    )
    _write_text(cpp_dir / "include/shared_stale.h", "inline int sh_val() { return 3; }\n")
    gen_inc = _write_text(bdir / "fmha_params_update.inc", "constexpr int kFmhaGen = 12;\n")
    cfg_only_inc = _write_text(bdir / "cfg_only_params.inc", "constexpr int kCfgOnly = 7;\n")
    cfg_seed_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/cfg_seed.h", "constexpr int kSeed = 7;\n"
    )
    _write_text(bdir / "cfg_only_params.inc.d", f"{cfg_only_inc}: {gen_py} {cfg_seed_in}\n")
    gen_cpp = _write_text(bdir / "gen_entry.cpp", 'extern "C" int run_gen_entry() { return 99; }\n')

    bind_cpp = _write_text(
        cpp_dir / "tensorrt_llm/thop/bindings.cpp",
        '#include "fmha_params_update.inc"\n#include "cfg_only_params.inc"\n'
        'extern "C" int read_fmha_binding() { return kFmhaGen + kCfgOnly; }\n',
    )
    stale_cpp = _write_text(
        cpp_dir / "tensorrt_llm/thop/stale_user.cpp",
        '#include "shared_stale.h"\nextern "C" int run_stale() { return sh_val(); }\n',
    )
    nixl_cpp = _write_text(
        cpp_dir / "tensorrt_llm/nixl/nixl_mod.cpp",
        "struct NixlImpl { int nested_m() { return 4; } };\n",
    )
    test_gen_cpp = _write_text(
        cpp_dir / "tests/gen_test.cpp",
        '#include "fmha_params_update.inc"\nint test_main() { return kFmhaGen; }\n',
    )

    # Unlinked stray archive in `cpp/tensorrt_llm/kernels/` (must be ignored when `build.ninja` exists)
    unlinked_src = _write_text(
        tmp_path / "unlinked_ar.cpp",
        "void __device_stub__stray_unlinked_kernel(int*) {}\n"
        "int stray_boot() { return 1; }\nstatic int g_stray = stray_boot();\n",
    )
    unlinked_o = _compile_obj(cxx, unlinked_src, tmp_path / "unlinked_ar.o", std=None)
    _make_ar(ar, cpp_dir / "tensorrt_llm/kernels/libstray.a", unlinked_o)

    inc_flags = [f"-I{bdir}", f"-I{cpp_dir / 'include'}"]
    for rel_o, src_p in (
        ("CMakeFiles/th_common.dir/prod_src.cpp.o", prod_in),
        ("CMakeFiles/th_common.dir/gen_entry.cpp.o", gen_cpp),
        ("CMakeFiles/bindings.dir/bindings.cpp.o", bind_cpp),
        ("CMakeFiles/bindings.dir/stale_user.cpp.o", stale_cpp),
        ("CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o", nixl_cpp),
        ("CMakeFiles/unit_test.dir/gen_test.cpp.o", test_gen_cpp),
    ):
        _compile_obj(cxx, src_p, bdir / rel_o, *inc_flags)
    arch = _compiled_host_arch(bdir / "CMakeFiles/bindings.dir/bindings.cpp.o")

    _write_text(
        bdir / "build.ninja",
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
    )

    # `-S cpp -B cpp/build`: `build/gen_entry.cpp` is relative to `cm_source_dir = cpp` !
    th = "tensorrt_llm/thop"
    gen_src_entry: dict[str, object] = {"path": "build/gen_entry.cpp", "isGenerated": True}
    dbg_targets = [
        _write_target_json(
            reply,
            "th_common::@1",
            "SHARED_LIBRARY",
            [f"{th}/prod_src.cpp", gen_src_entry],
            ["libth_common.so"],
        ),
        _write_target_json(
            reply,
            "nixl_mod::@2",
            "MODULE_LIBRARY",
            ["tensorrt_llm/nixl/nixl_mod.cpp"],
            ["libnixl_mod.so"],
        ),
        _write_target_json(
            reply,
            "bindings::@3",
            "MODULE_LIBRARY",
            [f"{th}/bindings.cpp", f"{th}/stale_user.cpp"],
            ["libbindings.so"],
            ["th_common::@1", "nixl_mod::@2"],
            link_libs=["libth_common.so"],
        ),
    ]
    unbuilt_rel = _write_target_json(
        reply,
        "th_common::@1",
        "SHARED_LIBRARY",
        [f"{th}/prod_src.cpp"],
        ["Release/libth_common_unbuilt.so"],
        name="th_common_rel",
        json_name="target-unbuilt-rel.json",
    )
    _write_codemodel_reply(
        bdir,
        dbg_targets,
        source_dir=cpp_dir,
        build_dir=bdir,
        config_name="Release",
        extra_configs=[],
        filename="codemodel-v2-main.json",
    )
    (bdir / "libnixl_mod.so").write_bytes(
        (bdir / "CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o").read_bytes()
    )

    # Note `stale_user.cpp.o` has `(STALE)` Ninja deps to exercise conservative header protection!
    ninja_deps = _ninja_deps(
        [
            ("CMakeFiles/th_common.dir/prod_src.cpp.o", [prod_in]),
            ("CMakeFiles/th_common.dir/gen_entry.cpp.o", [gen_cpp]),
            ("CMakeFiles/bindings.dir/bindings.cpp.o", [bind_cpp, gen_inc, cfg_only_inc]),
            (
                "CMakeFiles/bindings.dir/stale_user.cpp.o",
                [stale_cpp, repo / "cpp/include/shared_stale.h"],
            ),
            ("CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o", [nixl_cpp]),
            ("CMakeFiles/unit_test.dir/gen_test.cpp.o", [test_gen_cpp, gen_inc]),
        ]
    )
    stale_ninja_deps = ninja_deps.replace(
        f"#deps 2, deps mtime 1 (VALID)\n    {stale_cpp}\n    {repo / 'cpp/include/shared_stale.h'}",
        f"#deps 1, deps mtime 1 (STALE)\n    {stale_cpp}",
    )
    with pytest.raises(ValueError, match="Incomplete or stale Ninja"):
        build_native_graph(bdir, repo, ninja_deps_text=stale_ninja_deps)

    g = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps)

    assert "scripts/gen_fmha.py" not in g.known_files
    assert "scripts/gen_fmha.py" in g.file_target_cones
    assert "cpp/tests/gen_test.cpp" not in g.known_files
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in g.files_for_portal(
        "sym:run_gen_entry", host_arch=arch
    )
    bind_files = g.files_for_portal("portal:libbindings.so:read_fmha_binding", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/bindings.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/cfg_seed.h" in bind_files
    assert "scripts/gen_fmha.py" not in bind_files

    assert g.has_target_cone_conflict(
        "cpp/tensorrt_llm/nixl/nixl_mod.cpp", ["cpp/tensorrt_llm/thop/bindings.cpp"]
    )
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in bind_files
    dl_files = g.files_for_portal("portal:libbindings.so:<dlopen>", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in dl_files
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in dl_files

    assert "cuda_kernel:stray_unlinked_kernel" not in g.portal_to_objects
    wrong_arch = "aarch64" if arch == "x86_64" else "x86_64"
    with pytest.raises(ValueError, match="contradicts"):
        build_native_graph(bdir, repo, ninja_deps_text=ninja_deps, host_arch=wrong_arch)
    bad_v1 = g.to_dict()
    bad_v1["host_archs"] = ["aarch64", "x86_64"]
    with pytest.raises(ValueError, match="Untagged"):
        NativeBuildGraph.from_dict(bad_v1)

    assert "cpp/include/shared_stale.h" in g.files_for_portal("sym:run_stale", host_arch=arch)
    ver_py = _write_text(repo / "scripts/version.py", "# version\n")
    _write_text(
        cpp_dir / "CMakeLists.txt",
        f"set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS {ver_py})\n",
    )
    unbounded_inc = _write_text(
        bdir / "generated/mystery_unbounded.inc", "constexpr int kMystery = 1;\n"
    )
    orig_bind_dep = (
        f"#deps 3, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n    {cfg_only_inc}"
    )
    unbounded_deps = ninja_deps.replace(
        orig_bind_dep,
        f"#deps 4, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n    {cfg_only_inc}\n    {unbounded_inc}",
    )
    with pytest.raises(ValueError, match="Unverified generated build inputs"):
        build_native_graph(bdir, repo, ninja_deps_text=unbounded_deps)

    # Pure-script generated output (`scr_f` only, `nat_f` empty, as in `cutlass_instantiations`) succeeds!
    script_only_inc = _write_text(
        bdir / "cutlass_instantiations/kernel_inst.inc", "constexpr int kCutlass = 2;\n"
    )
    _write_text(bdir / "cutlass_instantiations/kernel_inst.inc.d", f"{script_only_inc}: {gen_py}\n")
    script_only_deps = ninja_deps.replace(
        orig_bind_dep,
        f"#deps 4, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n    {cfg_only_inc}\n    {script_only_inc}",
    )
    g_scr = build_native_graph(bdir, repo, ninja_deps_text=script_only_deps)
    assert g_scr.host_archs == {arch}

    # Verify `_resolve_configure_gen_inputs` directly on real repository `cpp/` CMakeLists!
    from cbts.coverage.collection.native_build_graph import _resolve_configure_gen_inputs

    real_repo = Path(__file__).resolve().parents[4]
    if (real_repo / "cpp" / "tensorrt_llm" / "CMakeLists.txt").is_file():
        cfg_ctx = (real_repo / "cpp/build", real_repo / "cpp", real_repo, "cpp/build")
        fmha_nat, fmha_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/generated/tensorrt_llm/thop/fmha_params_update.inc", *cfg_ctx
        )
        assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in fmha_nat
        assert "scripts/generate_fmha_params.py" in fmha_scr

        cut_nat, cut_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/kernels/cutlass_kernels/cutlass_instantiations/80/gemm_0.cu", *cfg_ctx
        )
        assert not cut_nat
        assert "cpp/tensorrt_llm/kernels/cutlass_kernels/python/generate_kernels.py" in cut_scr

        cub_nat, cub_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/kernels/trtllmGenKernels/fmha/trtllm_gen_fmha_cubin_aggregator.cpp",
            *cfg_ctx,
        )
        assert cub_nat or cub_scr

        mv2_nat, mv2_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/modeling_v2/deepseek_v3/registration.cpp", *cfg_ctx
        )
        assert "cpp/cmake/modules/modeling_v2.cmake" in mv2_scr

        cache_bdir = tmp_path / "real_cache_bdir"
        cache_bdir.mkdir(exist_ok=True)
        (cache_bdir / "CMakeCache.txt").write_text(
            f"TRTLLM_VERSION_H_INCLUDE_DIR:PATH={cache_bdir / 'generated-include'}\n",
            encoding="utf-8",
        )
        ver_nat, ver_scr = _resolve_configure_gen_inputs(
            "generated-include/tensorrt_llm/executor/version.h",
            cache_bdir,
            real_repo / "cpp",
            real_repo,
            None,
        )
        assert ver_nat or ver_scr

        for bad_gb in ("tensorrt_llm/thop/mystery_unbounded.inc", "mystery_root.inc"):
            assert _resolve_configure_gen_inputs(bad_gb, *cfg_ctx) == (set(), set())

    # Multi-configuration CMake reply is rejected with a diagnostic naming its configurations
    _write_codemodel_reply(
        bdir,
        dbg_targets,
        source_dir=cpp_dir,
        build_dir=bdir,
        config_name="Debug",
        extra_configs=[{"name": "Release", "targets": [unbuilt_rel]}],
        filename="codemodel-v2-main.json",
    )
    mc_args = [
        "native-build-graph",
        "--build-dir",
        str(bdir),
        "--repo-root",
        str(repo),
        "--out",
        str(tmp_path / "out.json.gz"),
    ]
    cli_res = CliRunner().invoke(collection_group, mc_args)
    assert cli_res.exit_code != 0
    assert "Debug" in cli_res.output and "Release" in cli_res.output


def test_multi_copy_comdat_union_unexempt_init_pyinit_weak_undef_and_dlsym(tmp_path: Path) -> None:
    """Verify multi-copy COMDAT union, unexempt init, PyInit, weak undef, and dlsym on compiled ELFs."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    inc_d = repo / "cpp" / "include"
    src_d = repo / "cpp" / "tensorrt_llm" / "runtime"

    decl_h = _write_text(
        inc_d / "tmpl_decl.h",
        "#pragma once\ntemplate <typename T> int multi_comdat_op(T x);\n"
        "extern template int multi_comdat_op<int>(int);\n",
    )
    helper_inl_h = _write_text(
        inc_d / "helper_inl.h", "#pragma once\ninline int hidden_bias() { return 6; }\n"
    )
    def2_unique_h = _write_text(
        inc_d / "def2_unique.h", "#pragma once\ninline int extra_bias() { return 4; }\n"
    )
    tmpl_h = _write_text(
        inc_d / "tmpl_impl.h",
        '#pragma once\n#include "helper_inl.h"\n'
        "int leaf_primary(int);\nint leaf_secondary(int);\n"
        "template <typename T> __attribute__((noinline)) inline int multi_comdat_op(T x) {\n"
        "#ifdef USE_SECONDARY\n"
        "    return leaf_secondary(x) + hidden_bias() + extra_bias();\n"
        "#else\n"
        "    return leaf_primary(x) + hidden_bias();\n"
        "#endif\n"
        "}\n",
    )

    leaf1_cpp = _write_text(
        src_d / "leaf_primary.cpp", "int leaf_primary(int x) { return x + 1; }\n"
    )
    leaf2_cpp = _write_text(
        src_d / "leaf_secondary.cpp", "int leaf_secondary(int x) { return x + 2; }\n"
    )
    def1_cpp = _write_text(
        src_d / "def1_reg.cpp",
        '#include "tmpl_impl.h"\n'
        "static int reg_cb(int v) { return multi_comdat_op<int>(v); }\n"
        'extern "C" const char* op_tag_def1(int v) { (void)reg_cb(v); return "trtllm::multi_op"; }\n',
    )
    def2_cpp = _write_text(
        src_d / "def2_sec.cpp",
        '#define USE_SECONDARY 1\n#include "def2_unique.h"\n'
        "static __attribute__((noinline)) int def2_tu_local_helper(int v) { return v + 11; }\n"
        "#undef extra_bias\n#define extra_bias() (def2_tu_local_helper(0))\n"
        '#include "tmpl_impl.h"\ntemplate int multi_comdat_op<int>(int);\n',
    )
    decl_caller_cpp = _write_text(
        src_d / "decl_caller.cpp",
        '#include "tmpl_decl.h"\n'
        "__attribute__((weak)) int optional_weak_hook(int);\n"
        "template <typename T> struct WeakBox { __attribute__((weak)) static int run_hook(T); };\n"
        'extern "C" int call_decl_only(int x) {\n'
        "    int h = optional_weak_hook ? optional_weak_hook(x) : 0;\n"
        "    int w = WeakBox<int>::run_hook ? WeakBox<int>::run_hook(x) : 0;\n"
        "    return multi_comdat_op<int>(x) + h + w;\n"
        "}\n",
    )

    single_tus = {
        "inlined_init.cpp": (
            "inline int calc_seed(int v) { return v * 3; }\n"
            "int g_table_val = ([](){ volatile int k = 1; return calc_seed(k); })();\n"
        ),
        "cuda_arch_helper.cpp": "int getBuiltCudaArchitectures() { return 90; }\n",
        "pep489_const_helper.cpp": "int computePep489Const() { return 120; }\n",
        "deferred_op.cpp": "int deferred_op_fn(int x) { return x + 8; }\n",
        "deferred_c_method.cpp": 'extern "C" void* deferred_c_meth(void*, void*) { return nullptr; }\n',
        "py_ext_bindings.cpp": (
            "namespace nanobind { void def_fn(const char*, int (*)(int)); }\n"
            "int getBuiltCudaArchitectures();\nint deferred_op_fn(int);\n"
            'extern "C" void* PyInit_my_ext() {\n'
            '    int a = getBuiltCudaArchitectures(); nanobind::def_fn("deferred", &deferred_op_fn);\n'
            "    return reinterpret_cast<void*>(a);\n}\n"
        ),
        "pep489_nb_bindings.cpp": (
            "#include <cstdint>\nnamespace nanobind { void def_fn(const char*, int (*)(int)); }\n"
            "int computePep489Const();\nint deferred_op_fn(int);\n"
            'extern "C" void* deferred_c_meth(void*, void*);\nextern "C" void* PyModuleDef_Init(void*);\n'
            "struct FakeMethodDef { const char* name; void* (*meth)(void*, void*); int flags; const char* doc; };\n"
            "struct FakeModSlot { int slot; void* value; };\n"
            "struct FakeModDef {\n"
            "    std::uintptr_t head[5]; const char* name; const char* doc;\n"
            "    std::intptr_t size; FakeMethodDef* methods; FakeModSlot* slots;\n};\n"
            "static __attribute__((noinline)) void nanobind_pep489_body() {\n"
            '    volatile int c = computePep489Const(); (void)c; nanobind::def_fn("deferred", &deferred_op_fn);\n}\n'
            "static int nanobind_pep489_slot_exec(void*) { nanobind_pep489_body(); return 0; }\n"
            'static FakeMethodDef s_methods[] = {{"c_fn", &deferred_c_meth, 1, nullptr},\n'
            "    {nullptr, nullptr, 0, nullptr}};\n"
            "static FakeModSlot s_slots[] = {{2, reinterpret_cast<void*>(&nanobind_pep489_slot_exec)}, {0, nullptr}};\n"
            'static FakeModDef s_def = {{1, 0, 0, 0, 0}, "pep489_ext", nullptr, 0, s_methods, s_slots};\n'
            'extern "C" void* PyInit_pep489_ext() { return PyModuleDef_Init(&s_def); }\n'
        ),
        "ucx_helper.cpp": "int ucx_trans_helper() { return 77; }\n",
        "ucx_factory.cpp": (
            "int ucx_trans_helper();\n"
            'extern "C" int makeUcxConnectionManager() { return ucx_trans_helper(); }\n'
        ),
        "dl_wrapper.cpp": (
            'extern "C" void* dlsym(void*, const char*);\n'
            "void* lookup_plugin_sym(void* h, const char* name) { return dlsym(h, name); }\n"
        ),
        "cache_transceiver.cpp": (
            'void* lookup_plugin_sym(void*, const char*);\nextern "C" void log_msg(const char*);\n'
            'extern "C" int load_ucx_entry(void* h) {\n'
            '    auto fn = reinterpret_cast<int (*)()>(lookup_plugin_sym(h, "makeUcxConnectionManager"));\n'
            "    return fn();\n}\n"
            'extern "C" void log_sibling_only() { log_msg("makeUcxConnectionManager status ok"); }\n'
        ),
    }

    compile_specs: list[tuple[Path, list[Path]]] = [
        (leaf1_cpp, [leaf1_cpp]),
        (leaf2_cpp, [leaf2_cpp]),
        (def1_cpp, [def1_cpp, tmpl_h, helper_inl_h]),
        (def2_cpp, [def2_cpp, def2_unique_h, tmpl_h, helper_inl_h]),
        (decl_caller_cpp, [decl_caller_cpp, decl_h]),
        *((_write_text(src_d / fn, body), [src_d / fn]) for fn, body in single_tus.items()),
    ]
    probe_o = _compile_obj(cxx, leaf1_cpp, tmp_path / "probe.o", std=None, pic=False)
    arch = _compiled_host_arch(probe_o)
    extra_plt = ["-fno-plt"] if arch == "x86_64" else []
    for sp, _ in compile_specs:
        _compile_obj(cxx, sp, bdir / f"{sp.name}.o", f"-I{inc_d}", *extra_plt)
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(f"{sp.name}.o", ds) for sp, ds in compile_specs]),
        host_arch=arch,
    )

    for pkey in ("sym:call_decl_only", "torch_op:trtllm::multi_op"):
        reached = g.files_for_portal(pkey, host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/leaf_primary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/leaf_secondary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/def2_sec.cpp" in reached
        assert "cpp/include/helper_inl.h" in reached
        assert "cpp/include/def2_unique.h" in reached

    assert "cpp/tensorrt_llm/runtime/inlined_init.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/py_ext_bindings.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/cuda_arch_helper.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/pep489_nb_bindings.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/pep489_const_helper.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/deferred_op.cpp" not in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/deferred_c_method.cpp" not in g.dlopen_initializer_files

    assert "optional_weak_hook" in g.weak_hook_symbols
    assert "WeakBox::run_hook" in g.weak_hook_symbols
    assert "run_hook" in g.weak_hook_symbols
    assert "multi_comdat_op" not in g.weak_hook_symbols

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

    repo = tmp_path / "repo"
    (repo / "cpp/tensorrt_llm/thop/moe").mkdir(parents=True)
    for rel_f, txt in {
        "cpp/kernels/xqa/mha.cu": "__device__ int xqa_dev() { return 1; }\n",
        "cpp/tensorrt_llm/kernels/drvK/launch.cpp": "void run() { /* CUDADriverWrapper */ }\n",
        "cpp/tensorrt_llm/kernels/drvK/CMakeLists.txt": (
            "add_subdirectory(${TRT_LLM_ROOT_DIR}/cpp/kernels/xqa xqa_build)\n"
        ),
        "cpp/tensorrt_llm/thop/CMakeLists.txt": "add_subdirectory(moe)\n",
        "cpp/tensorrt_llm/thop/someOp.cpp": "void op() { /* CUDADriverWrapper */ }\n",
        "tests/unittest/custom/test_lora_reads_cu.py": (
            "from pathlib import Path\n_R = Path(__file__).resolve().parents[3]\n"
            "def test_src():\n"
            '    assert (_R / "cpp/tensorrt_llm/kernels/drvK/launch.cpp").read_text()\n'
            '    kdir = _R / "cpp/tensorrt_llm/kernels"\n'
            '    hits = [p for p in kdir.iterdir() if p.suffix in {".cu", ".h"} and p.read_text()]\n'
            '    rec = [p.read_text() for p in (_R / "cpp/tensorrt_llm/modeling_v2").rglob("*")]\n'
        ),
        "tests/unittest/comm/test_lamport_layout.py": (
            "from pathlib import Path\n_R = Path(__file__).resolve().parents[3]\n"
            "_CK = _R / 'cpp/tensorrt_llm/kernels/commK'\n"
            "_AR = _R / 'tensorrt_llm/_torch/distributed/allreduce_helper.py'\n"
            "def test_l():\n    assert (_CK / 'ar.cu').read_text() and _AR.read_text()\n"
        ),
        "tests/unittest/comm/test_companion_boundary.py": "def test_b(): assert True\n",
    }.items():
        _write_text(repo / rel_f, txt)

    facts_json = tmp_path / "toolchain_facts.json"
    res = CliRunner().invoke(probe_cli_main, ["--repo-root", str(repo), "--out", str(facts_json)])
    assert res.exit_code == 0, res.output
    loaded = ToolchainFacts.load_json(facts_json)
    assert "cpp/tensorrt_llm/kernels/drvK/" in loaded.driver_wrapper_prefixes
    assert "cpp/kernels/xqa/" in loaded.driver_wrapper_prefixes
    assert "cpp/tensorrt_llm/thop/someOp.cpp" in loaded.driver_wrapper_prefixes
    assert "cpp/tensorrt_llm/thop/moe/" not in loaded.driver_wrapper_prefixes
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/drvK/launch.cpp") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/*.cu") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/*.h") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert "cpp/tensorrt_llm/kernels" not in loaded.source_scan_prefix_map
    assert "cpp/tensorrt_llm/kernels/" not in loaded.source_scan_prefix_map
    assert "cpp/tensorrt_llm/kernels/commK" not in loaded.source_scan_prefix_map
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/modeling_v2/") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert loaded.source_scan_prefix_map.get(
        "tensorrt_llm/_torch/distributed/allreduce_helper.py"
    ) == ("unittest/comm/test_companion_boundary.py", "unittest/comm/test_lamport_layout.py")
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/commK/ar.cu") == (
        "unittest/comm/test_companion_boundary.py",
        "unittest/comm/test_lamport_layout.py",
    )
    assert ToolchainFacts.matches_source_scan_key(
        "cpp/tensorrt_llm/kernels/*.cu", "cpp/tensorrt_llm/kernels/delayStream.cu"
    )
    assert not ToolchainFacts.matches_source_scan_key(
        "cpp/tensorrt_llm/kernels/*.cu", "cpp/tensorrt_llm/kernels/sub/nested.cu"
    )
    assert ToolchainFacts.matches_source_scan_key(
        "cpp/tensorrt_llm/modeling_v2/", "cpp/tensorrt_llm/modeling_v2/sub/a.cu"
    )

    # Custom future-compiler clone suffix + custom CUDA stub marker dynamically drive `restore_symbol`
    future_facts = ToolchainFacts(
        clone_suffixes=("gcc19_ipa",), cuda_stub_markers=("__cuda16_host_stub_",)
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
    cli_g = [
        "--repo-root",
        str(repo),
        "--build-dir",
        str(bdir),
        "--toolchain-facts",
        str(future_json),
        "--out",
        str(out_gz),
    ]
    res_g = CliRunner().invoke(nbg_cli_main, cli_g)
    assert res_g.exit_code == 0, res_g.output
    g_loaded = NativeBuildGraph.load_json_gz(out_gz)
    assert g_loaded.toolchain_facts is not None
    assert "gcc19_ipa" in g_loaded.toolchain_facts["clone_suffixes"]
    assert callable(probe_toolchain_facts)


def test_device_link_builders_dir_merge_facts_and_itanium_hof_functor(tmp_path: Path) -> None:
    """Verify record-less device-link, builders/ scan, merge_toolchain_facts, and Itanium HOF functors."""
    from cbts.coverage.collection.native_build_graph import (
        ToolchainFacts,
        _is_hof_invoker,
        parse_ninja_build_manifest,
        restore_symbol,
    )
    from cbts.coverage.collection.toolchain_probe import _is_skipped_scan_dir, merge_toolchain_facts

    assert _is_skipped_scan_dir("build") and _is_skipped_scan_dir("build_x86_64")
    assert not _is_skipped_scan_dir("builders") and not _is_skipped_scan_dir("builder")

    a = ToolchainFacts(cxx_compiler="/a/g++", external_namespaces=("std", "c10"))
    b = ToolchainFacts(cuda_compiler="/b/nvcc", external_namespaces=("c10", "cutlass"))
    m = merge_toolchain_facts(a, b)
    assert m is not None and m.cxx_compiler == "/a/g++" and m.cuda_compiler == "/b/nvcc"
    assert m.external_namespaces == ("std", "c10", "cutlass")

    tc = ToolchainFacts()
    for pos in (
        "_ZSt8for_eachIPi11EvilFunctorET0_T_S3_S2_",
        "_ZSt4sortIPiN6trtllm7EvilCmpEEvT_S4_T0_",
        "_ZSt8for_eachIPiN3c108OptionalI11EvilFunctorEEET0_T_S5_S4_",
        "_ZSt8for_eachINSt4spanIiLm20EEE11EvilFunctorET0_T_S4_S3_",
    ):
        assert _is_hof_invoker(restore_symbol(pos), tc), pos
    for neg in (
        "_ZSt8_DestroyIPN3c109AliasInfoEEvT_S3_",
        "_ZSt4endlIcSt11char_traitsIcEERSt13basic_ostreamIT_T0_ES6_",
    ):
        assert not _is_hof_invoker(restore_symbol(neg), tc), neg

    bdir = tmp_path / "build"
    bdir.mkdir()
    (tmp_path / "a.cpp").write_text("int a = 1;\n", encoding="utf-8")
    (bdir / "build.ninja").write_text(
        "rule CXX_COMPILER\n  deps = gcc\n  depfile = $DEP_FILE\n  command = g++ -c $in -o $out\n"
        "rule CUDA_DEVICE_LINKER\n  command = nvcc -dlink $in -o $out\n"
        "build a.cpp.o: CXX_COMPILER ../a.cpp\n"
        "build dlink.o: CUDA_DEVICE_LINKER a.cpp.o\n",
        encoding="utf-8",
    )
    mf = parse_ninja_build_manifest(bdir, tmp_path)
    assert "a.cpp.o" in mf.expected_compile_objs
    assert "dlink.o" in mf.record_less_inputs and "dlink.o" not in mf.expected_compile_objs

    from cbts.coverage.collection.native_build_graph import _EM_X86_64, _scan_exec_range

    sec_jmp = b"\xe9\x0b\x00\x00\x00" + b"\x90" * 15
    _, _, _, _, ub_x86 = _scan_exec_range(_EM_X86_64, sec_jmp, 0, 10, set(), {0: [(0, 10, "fn")]})
    assert ub_x86 is True
    p_op = restore_symbol("_ZN7WeakBoxIiEclEi")
    assert p_op.qualified_name == "WeakBox::operator()" and p_op.leaf_name == "operator()"

    g_exact_k = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/a.cubin", "cpp/b.cubin", "cpp/host_a.cu", "cpp/host_unrel.cpp"},
        object_files={
            "cubin:cpp/a.cubin": {"cpp/a.cubin"},
            "cubin:cpp/b.cubin": {"cpp/b.cubin"},
            "host_a.o": {"cpp/host_a.cu"},
            "unrel.o": {"cpp/host_unrel.cpp"},
        },
        portal_to_objects={
            "cuda_kernel_exact:_ZN4pkgA6invokeEPf": {"cubin:cpp/a.cubin"},
            "cuda_kernel_exact:_ZN4pkgB6invokeEPi": {"cubin:cpp/b.cubin"},
            "op_name:_ZN4pkgA6invokeEPf": {"host_a.o"},
            "cuda_kernel:invoke": {"cubin:cpp/a.cubin", "cubin:cpp/b.cubin"},
            "sym:invoke": {"unrel.o"},
        },
    )
    assert g_exact_k.files_for_portal("cuda_kernel:_ZN4pkgA6invokeEPf", host_arch="x86_64") == {
        "cpp/a.cubin",
        "cpp/host_a.cu",
    }

    # Recursive generator `.py` submodule discovery + anonymous lambda implicit slot closure
    gen_repo = tmp_path / "gen_sub_repo"
    (gen_repo / "scripts/sub").mkdir(parents=True)
    (gen_repo / "cpp/inc").mkdir(parents=True)
    (gen_repo / "cpp/inc/spec.h").write_text("int k = 1;\n", encoding="utf-8")
    (gen_repo / "scripts/sub/helper.py").write_text('HDR = "cpp/inc/spec.h"\n', encoding="utf-8")
    (gen_repo / "scripts/gen.py").write_text("import sub.helper\n", encoding="utf-8")
    from cbts.coverage.collection.native_build_graph import (
        _EM_X86_64,
        _discover_generator_script_inputs,
        _scan_exec_range,
    )

    gn, gp = _discover_generator_script_inputs("scripts/gen.py", gen_repo, {})
    assert "cpp/inc/spec.h" in gn and "scripts/sub/helper.py" in gp

    # Negative `jmp rel32` ending in `0xff 0xff` followed by `66 2e 0f 1f ...` (`cs nopw`)
    # or `66 0f 1f ...` (`nopw`) must not hallucinate `<mem_ind>` (`jmp *disp8(%rsi)`).
    nop_pad_fn = (
        b"\x90" * 16
        + b"\xe9\xeb\xff\xff\xff"
        + b"\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00"
        + b"\xe9\xdc\xff\xff\xff"
        + b"\x66\x0f\x1f\x44\x00\x00"
        + b"\xc3"
    )
    dc_np, _, _, hr_np, ub_np = _scan_exec_range(
        _EM_X86_64, nop_pad_fn, 0, len(nop_pad_fn), set(), {}
    )
    assert not hr_np and not ub_np and "<mem_ind>" not in {x[2] for x in dc_np}

    # RIP-relative GOT call `ff 15 <rel32>` (`got_calls_at={2}`): clean on its own, while
    # PIC switch `3e ff e0` (`hr_unk_sw == True`) and non-GOT `ff 15 <rel32>` (`hr_bad == True`) report unresolved!
    got_only_call = b"\xff\x15\x00\x00\x00\x00\xc3"
    dc_gs, _, _, hr_gs, _ = _scan_exec_range(
        _EM_X86_64, got_only_call, 0, len(got_only_call), {2}, {}, got_calls_at={2}
    )
    assert not hr_gs and "<mem_ind>" not in {x[2] for x in dc_gs}
    got_and_sw = (
        b"\xff\x15\x00\x00\x00\x00"  # 0:  call *f@GOTPCREL(%rip) (disp_off = 2)
        b"\x48\x8d\x15\x00\x00\x00\x00"  # 6:  lea .Ljtbl(%rip), %rdx (disp_off = 9)
        b"\x48\x63\x04\x82"  # 13: movslq (%rdx,%rax,4), %rax
        b"\x48\x01\xd0"  # 17: add %rdx, %rax
        b"\x3e\xff\xe0"  # 20: notrack jmp *%rax
        b"\xc3"  # 23: ret
    )
    _, _, _, hr_unk_sw, _ = _scan_exec_range(
        _EM_X86_64, got_and_sw, 0, len(got_and_sw), {2, 9}, {}, got_calls_at={2}
    )
    assert hr_unk_sw is True
    _, _, _, hr_bad, _ = _scan_exec_range(_EM_X86_64, got_and_sw, 0, len(got_and_sw), {2, 9}, {})
    assert hr_bad is True
    # `cmp $0x14, %edi` (`83 ff 14`) and `cmp $0x15, %edi` (`83 ff 15`) must NOT be misread as `ff 14`/`ff 15`
    cmp_imm = b"\x83\xff\x14\x83\xff\x15\xc3"
    _, _, _, hr_cmp, ub_cmp = _scan_exec_range(_EM_X86_64, cmp_imm, 0, len(cmp_imm), set(), {})
    assert not hr_cmp and not ub_cmp
    g_sm = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/bind.cpp", "cpp/unrelated_kernel.cu"},
        object_files={
            "x86_64@bind.o": {"cpp/bind.cpp"},
            "x86_64@k.cu.o": {"cpp/unrelated_kernel.cu"},
        },
        portal_to_objects={
            "so:bindings.so": {"x86_64@bind.o"},
            "so_dlopen:bindings.so": {"x86_64@bind.o", "x86_64@k.cu.o"},
            "op_name:MpiComm": {"x86_64@bind.o"},
            "op_name:local_init": {"x86_64@bind.o"},
        },
    )
    assert g_sm.files_for_portal("portal:bindings.so:MpiComm.local_init", host_arch="x86_64") == {
        "cpp/bind.cpp"
    }


def test_aliases_static_callbacks_tail_got_bss_hook_std_vec_and_dual_so_dlsym(
    tmp_path: Path,
) -> None:
    """Verify aliases, indirect def-use, exception polymorphism, std::vector<Foo>, and dual-SO dlsym."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    inc = repo / "cpp" / "include"
    src = repo / "cpp" / "tensorrt_llm" / "runtime"
    bdir = repo / "cpp" / "build"

    # C1/C2 out-of-line ctor/dtor aliases, static callback in non-pybind `.o`, `.fini_array`,
    # `std::enable_shared_from_this` polymorphism, mixed `std::runtime_error` + repo interface,
    # and `std::vector<Foo>` (both intra-object and cross-object `extern template`).
    foo_h = _write_text(
        inc / "foo.h",
        "#pragma once\n#include <memory>\n#include <stdexcept>\n#include <vector>\n"
        "struct Foo {\n    int v = 0;\n    Foo() = default;\n    explicit Foo(int x);\n"
        "    Foo(const Foo&) = default;\n    Foo& operator=(const Foo&) = default;\n"
        "    Foo(Foo&& o) noexcept;\n    Foo& operator=(Foo&&) noexcept = default;\n    ~Foo();\n};\n"
        "struct PolyRunner : std::enable_shared_from_this<PolyRunner> {\n"
        "    virtual ~PolyRunner() = default;\n    virtual int go() = 0;\n};\n"
        "struct IRepoErr { virtual ~IRepoErr() = default; virtual int code() const = 0; };\n"
        "struct MixedErr : std::runtime_error, IRepoErr {\n"
        '    MixedErr() : std::runtime_error("e") {}\n    int code() const override;\n};\n',
    )
    init_leaf = _write_text(src / "init_leaf.cpp", "int compute_init(int x) { return x + 10; }\n")
    fini_leaf = _write_text(src / "fini_leaf.cpp", "void record_fini(int) {}\n")
    move_leaf = _write_text(src / "move_leaf.cpp", "int compute_move(int x) { return x + 20; }\n")
    foo_cpp = _write_text(
        src / "foo.cpp",
        '#include "foo.h"\nint compute_init(int);\nvoid record_fini(int);\nint compute_move(int);\n'
        "Foo::Foo(int x) : v(compute_init(x)) {}\n"
        "Foo::Foo(Foo&& o) noexcept : v(compute_move(o.v)) {}\n"
        "Foo::~Foo() { record_fini(v); }\n",
    )
    cb_leaf = _write_text(src / "cb_leaf.cpp", "int disk_transfer_leaf(void*) { return 3; }\n")
    fini_arr_leaf = _write_text(src / "fini_arr_leaf.cpp", "void on_dlclose_leaf() {}\n")
    entry_cpp = _write_text(
        src / "entry.cpp",
        '#include "foo.h"\nint disk_transfer_leaf(void*);\nvoid on_dlclose_leaf();\n'
        'extern "C" int cuLaunchHostFunc(void*, void (*)(void*), void*);\n'
        "static void hostFnRunDiskTransfer(void* p) { (void)disk_transfer_leaf(p); }\n"
        "__attribute__((destructor)) static void mod_dtor() { on_dlclose_leaf(); }\n"
        "int entry_fn(int x) {\n    Foo f(x);\n"
        "    (void)cuLaunchHostFunc(nullptr, &hostFnRunDiskTransfer, nullptr);\n    return f.v;\n}\n",
    )
    poly_impl = _write_text(
        src / "poly_impl.cpp",
        '#include "foo.h"\nstruct ImplRunner : PolyRunner { int go() override { return 9; } };\n'
        "PolyRunner* make_poly() { return new ImplRunner(); }\n"
        "int MixedErr::code() const { return 42; }\n",
    )
    poly_call = _write_text(
        src / "poly_caller.cpp",
        '#include "foo.h"\nint call_poly(PolyRunner* r, IRepoErr* e) { return r->go() + e->code(); }\n',
    )
    vec_inst = _write_text(
        src / "vec_inst.cpp",
        '#include "foo.h"\ntemplate class std::vector<Foo>;\n'
        "void fill_vec_cross_obj(std::vector<Foo>& v) {\n"
        "    for (int i = 0; i < 4; ++i) v.emplace_back(i);\n}\n",
    )
    vec_init = _write_text(
        src / "vec_init.cpp",
        '#include "foo.h"\nextern template class std::vector<Foo>;\n'
        "void fill_vec_cross_obj(std::vector<Foo>&);\n"
        "std::vector<Foo> g_vec = []{\n    std::vector<Foo> v;\n"
        "    fill_vec_cross_obj(v);\n    return v;\n}();\n",
    )
    # Cross-object `(sel ? d4a : d4b)` GOT tail jump under both `-fplt` and `-fno-plt`
    d4a_cpp = _write_text(src / "d4a.cpp", "int d4a(int x) { return x + 1; }\n")
    d4b_cpp = _write_text(src / "d4b.cpp", "int d4b(int x) { return x + 2; }\n")
    m4_cpp = _write_text(
        src / "m4.cpp",
        "int d4a(int);\nint d4b(int);\nextern int g_sel;\n"
        "int m4(int x) { return (g_sel ? d4a : d4b)(x); }\n",
    )
    t4_init = _write_text(src / "t4_init.cpp", "int g_sel = 1;\nint m4(int);\nint g4 = m4(4);\n")
    # Mixed local static `l1` vs GOT `mix_cb` next to a local vtable (`LocalPoly`)
    mix_leaf = _write_text(src / "mix_leaf.cpp", "int mix_leaf_fn(int x) { return x + 9; }\n")
    mix_cb = _write_text(
        src / "mix_cb.cpp",
        "int mix_leaf_fn(int);\nint mix_cb_fn(int x) { return mix_leaf_fn(x); }\n",
    )
    mix_init = _write_text(
        src / "mix_init.cpp",
        "extern int g_sel;\nint mix_cb_fn(int);\n"
        "struct LocalPoly { virtual int v() { return 1; } virtual ~LocalPoly() {} };\n"
        "LocalPoly g_lpoly;\n"
        "static __attribute__((noinline)) int l1_fn(int x) { return x + 1; }\n"
        "int g_mix_val = []{\n"
        "    int (*f)(int) = l1_fn;\n"
        "    if (g_sel > 3) f = mix_cb_fn;\n"
        "    return f(3);\n}();\n",
    )
    # Chained `DynLibLoader::getInstance().getFuncPointer(...)` across two `.so` targets
    dl_hdr = _write_text(
        inc / "dl_loader.h",
        "#pragma once\nstruct DynLibLoader {\n    static DynLibLoader& getInstance();\n"
        "    void* getFuncPointer(const char* lib, const char* name);\n};\n",
    )
    dl_cpp = _write_text(
        src / "dl_loader.cpp",
        '#include "dl_loader.h"\nextern "C" void* dlsym(void*, const char*);\n'
        "DynLibLoader& DynLibLoader::getInstance() { static DynLibLoader s; return s; }\n"
        "void* DynLibLoader::getFuncPointer(const char*, const char* n) { return dlsym(nullptr, n); }\n",
    )
    nixl_cpp = _write_text(
        src / "nixl_agent.cpp", 'extern "C" int createNixlTransferAgent() { return 101; }\n'
    )
    moon_cpp = _write_text(
        src / "moon_agent.cpp", 'extern "C" int createMooncakeTransferAgent() { return 202; }\n'
    )
    rem_cpp = _write_text(
        src / "remote_transfer.cpp",
        '#include "dl_loader.h"\nextern "C" void log_info(const char*);\n'
        "int makeTransferAgent(int kind) {\n"
        "    auto& ldr = DynLibLoader::getInstance();\n"
        "    if (kind == 0) {\n"
        '        auto f = reinterpret_cast<int(*)()>(ldr.getFuncPointer("libnixl.so", "createNixlTransferAgent"));\n'
        "        return f();\n    }\n"
        '    auto f = reinterpret_cast<int(*)()>(ldr.getFuncPointer("libmoon.so", "createMooncakeTransferAgent"));\n'
        "    return f();\n}\n"
        'void log_transfer_sibling() { log_info("createNixlTransferAgent status ready"); }\n',
    )

    specs = [
        (init_leaf, [init_leaf]),
        (fini_leaf, [fini_leaf]),
        (move_leaf, [move_leaf]),
        (foo_cpp, [foo_cpp, foo_h]),
        (cb_leaf, [cb_leaf]),
        (fini_arr_leaf, [fini_arr_leaf]),
        (entry_cpp, [entry_cpp, foo_h]),
        (poly_impl, [poly_impl, foo_h]),
        (poly_call, [poly_call, foo_h]),
        (vec_inst, [vec_inst, foo_h]),
        (vec_init, [vec_init, foo_h]),
        (d4a_cpp, [d4a_cpp]),
        (d4b_cpp, [d4b_cpp]),
        (m4_cpp, [m4_cpp]),
        (t4_init, [t4_init]),
        (dl_cpp, [dl_cpp, dl_hdr]),
        (nixl_cpp, [nixl_cpp]),
        (moon_cpp, [moon_cpp]),
        (rem_cpp, [rem_cpp, dl_hdr]),
    ]
    mix_specs = [
        (mix_leaf, [mix_leaf]),
        (mix_cb, [mix_cb]),
        (mix_init, [mix_init]),
    ]
    probe_o = _compile_obj(cxx, init_leaf, tmp_path / "probe_a.o", std=None, pic=False)
    arch = _compiled_host_arch(probe_o)
    plt_modes = (["-fno-plt"], ["-fplt"]) if arch == "x86_64" else ([],)
    for plt_flags in plt_modes:
        sub_b = bdir / ("noplt" if "-fno-plt" in plt_flags else "plt")
        for sp, _ in specs:
            _compile_obj(cxx, sp, sub_b / f"{sp.name}.o", "-O2", f"-I{inc}", *plt_flags)
        # Link real two-library `.so` artifacts (`libmain.so` + `libplugin.so`)
        subprocess.run(
            [
                cxx,
                "-shared",
                str(sub_b / "nixl_agent.cpp.o"),
                str(sub_b / "moon_agent.cpp.o"),
                "-o",
                str(sub_b / "libplugin.so"),
            ],
            check=True,
            timeout=60,
        )
        subprocess.run(
            [
                cxx,
                "-shared",
                *(
                    str(sub_b / f"{sp.name}.o")
                    for sp, _ in specs
                    if sp.name not in ("nixl_agent.cpp", "moon_agent.cpp")
                ),
                "-ldl",
                "-o",
                str(sub_b / "libmain.so"),
            ],
            check=True,
            timeout=60,
        )
        g = build_native_graph(
            sub_b,
            repo,
            ninja_deps_text=_ninja_deps([(f"{sp.name}.o", ds) for sp, ds in specs]),
            host_arch=arch,
        )
        assert not g.withheld_reason, g.withheld_reason

        # Constructor/destructor C1/C2 aliases & non-pybind static callback
        ent_f = g.files_for_portal("sym:entry_fn", host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/init_leaf.cpp" in ent_f
        assert "cpp/tensorrt_llm/runtime/fini_leaf.cpp" in ent_f
        assert "cpp/tensorrt_llm/runtime/cb_leaf.cpp" in ent_f
        assert "cpp/tensorrt_llm/runtime/fini_arr_leaf.cpp" in g.dlopen_initializer_files

        # `std::enable_shared_from_this` & mixed `std::runtime_error + IRepoErr` keep derived impl
        poly_f = g.files_for_portal("sym:call_poly", host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/poly_impl.cpp" in poly_f

        # `std::vector<Foo>` load-time construction vetoes `foo.cpp`, `init_leaf.cpp`, `move_leaf.cpp`
        assert "cpp/tensorrt_llm/runtime/foo.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/runtime/init_leaf.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/runtime/move_leaf.cpp" in g.dlopen_initializer_files

        # Cross-object `(sel ? d4a : d4b)` tail jump publishes cleanly; mixed `(l1 vs mix_cb)` tested
        # separately in its own 3-object fixture (retains `mix_cb`/`mix_leaf` and either publishes or withholds)
        assert "cpp/tensorrt_llm/runtime/d4a.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/runtime/d4b.cpp" in g.dlopen_initializer_files
        mix_b = sub_b / "mix_sub"
        for m_sp, _ in mix_specs:
            _compile_obj(cxx, m_sp, mix_b / f"{m_sp.name}.o", "-O2", f"-I{inc}", *plt_flags)
        g_mix = build_native_graph(
            mix_b,
            repo,
            ninja_deps_text=_ninja_deps([(f"{sp.name}.o", ds) for sp, ds in mix_specs]),
            host_arch=arch,
        )
        assert "cpp/tensorrt_llm/runtime/mix_cb.cpp" in g_mix.dlopen_initializer_files
        assert "cpp/tensorrt_llm/runtime/mix_leaf.cpp" in g_mix.dlopen_initializer_files
        assert g_mix.withheld_reason in ("", "unresolved_init_indirect:mix_init.cpp.o")

        # Chained `getInstance().getFuncPointer(...)` resolves plugin factories, excluding log sibling
        rem_f = g.files_for_portal("sym:makeTransferAgent", host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/nixl_agent.cpp" in rem_f
        assert "cpp/tensorrt_llm/runtime/moon_agent.cpp" in rem_f
        sib_f = g.files_for_portal("sym:log_transfer_sibling", host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/nixl_agent.cpp" not in sib_f

    # Own-slot `.bss` hook (with setter), external pointer hook, and runtime SIB table call MUST withhold
    for idx_case, i_src in enumerate(
        (
            "static int (*s_hk)(int) = nullptr;\nvoid set_hk(int (*f)(int)) { s_hk = f; }\n"
            "int g_v = s_hk ? s_hk(1) : 0;\n",
            "extern int (*g_hk)(int);\nint (*g_hk)(int) = nullptr;\nint g_v = g_hk(1);\n",
            "extern int (*g_tbl[4])(int);\nextern int g_idx;\nint g_v = g_tbl[g_idx](2);\n",
        )
    ):
        w_repo = tmp_path / f"withhold_{idx_case}"
        w_src = w_repo / "cpp"
        w_bld = w_repo / "build"
        i_p = _write_text(w_src / "init.cpp", i_src)
        _compile_obj(cxx, i_p, w_bld / "init.cpp.o", "-O2", *plt_modes[0])
        gw = build_native_graph(
            w_bld,
            w_repo,
            ninja_deps_text=_ninja_deps([("init.cpp.o", [i_p])]),
            host_arch=arch,
        )
        assert "unresolved_init_indirect" in gw.withheld_reason, (idx_case, gw.withheld_reason)

    # `PyInit_*`-only -> `profiler.cpp` virtual `error.what()` MUST publish the host graph while
    # recording `profiler.cpp` in `dlopen_initializer_files` (split from real `.init_array` slots)!
    co_repo = tmp_path / "cross_obj_pub"
    co_src = co_repo / "cpp"
    co_bld = co_repo / "build"
    prof_p = _write_text(
        co_src / "profiler.cpp",
        "#include <stdexcept>\n"
        "const char* initProfilerRegions(int v) {\n"
        '    try { if (v < 0) throw std::invalid_argument("bad"); } catch (std::invalid_argument const& e) {\n'
        "        return e.what();\n    }\n    return nullptr;\n}\n",
    )
    bind_p = _write_text(
        co_src / "bindings.cpp",
        "const char* initProfilerRegions(int);\n"
        'extern "C" void* PyInit_bindings() { (void)initProfilerRegions(0); return nullptr; }\n',
    )
    for sp_co in (prof_p, bind_p):
        _compile_obj(cxx, sp_co, co_bld / f"{sp_co.name}.o", "-O2", *plt_modes[0])
    subprocess.run(
        [
            cxx,
            "-shared",
            str(co_bld / "profiler.cpp.o"),
            str(co_bld / "bindings.cpp.o"),
            "-o",
            str(co_bld / "bindings.so"),
        ],
        check=True,
        timeout=60,
    )
    g_co = build_native_graph(
        co_bld,
        co_repo,
        ninja_deps_text=_ninja_deps(
            [
                ("profiler.cpp.o", [prof_p]),
                ("bindings.cpp.o", [bind_p]),
            ]
        ),
        host_arch=arch,
    )
    assert not g_co.withheld_reason, g_co.withheld_reason
    assert "cpp/profiler.cpp" in g_co.dlopen_initializer_files

    # Real `.init_array` slot calling a cross-object helper that invokes an unresolved function pointer
    # MUST withhold fail-closed, while `g_co` (`PyInit_*`) above continues to publish!
    ri_repo = tmp_path / "real_init_cross_repo"
    ri_bld = ri_repo / "build"
    ri_hlp = _write_text(
        ri_repo / "cpp/helper.cpp",
        "extern void (*g_ext_fp)(void);\nvoid (*g_ext_fp)(void) = nullptr;\n"
        "void invoke_ext() { if (g_ext_fp) g_ext_fp(); }\n",
    )
    ri_boot = _write_text(
        ri_repo / "cpp/boot.cpp",
        "void invoke_ext();\n__attribute__((constructor)) static void on_load() { invoke_ext(); }\n",
    )
    _compile_obj(cxx, ri_hlp, ri_bld / "helper.cpp.o", "-O2", *plt_modes[0])
    _compile_obj(cxx, ri_boot, ri_bld / "boot.cpp.o", "-O2", *plt_modes[0])
    g_ri_cross = build_native_graph(
        ri_bld,
        ri_repo,
        ninja_deps_text=_ninja_deps([("helper.cpp.o", [ri_hlp]), ("boot.cpp.o", [ri_boot])]),
        host_arch=arch,
    )
    assert g_ri_cross.withheld_reason == "unresolved_init_indirect:helper.cpp.o"

    # Static wrapper helper folding propagates `unresolved_exec_syms`, whereas merely
    # storing `&cb_with_fp` without calling it at startup still publishes.
    st_hlp = _write_text(
        ri_repo / "cpp/st_helper.cpp",
        "extern void (*g_fp2)(void);\nvoid (*g_fp2)(void) = nullptr;\n"
        "static __attribute__((noinline)) void inner_fp() { if (g_fp2) g_fp2(); }\n"
        "void outer_wrap() { inner_fp(); }\n",
    )
    st_boot = _write_text(
        ri_repo / "cpp/st_boot.cpp",
        "void outer_wrap();\n__attribute__((constructor)) static void boot2() { outer_wrap(); }\n",
    )
    st_bld = tmp_path / "st_wrap_bld"
    _compile_obj(cxx, st_hlp, st_bld / "st_helper.cpp.o", "-O2", *plt_modes[0])
    _compile_obj(cxx, st_boot, st_bld / "st_boot.cpp.o", "-O2", *plt_modes[0])
    g_st_wrap = build_native_graph(
        st_bld,
        ri_repo,
        ninja_deps_text=_ninja_deps([("st_helper.cpp.o", [st_hlp]), ("st_boot.cpp.o", [st_boot])]),
        host_arch=arch,
    )
    assert g_st_wrap.withheld_reason == "unresolved_init_indirect:st_helper.cpp.o"

    # `SHN_XINDEX` (`e_shnum == 0`, section count in section 0 `sh_size`), malformed EI_CLASS,
    # `_scan_elf_rodata_cubin_digests` on a real `-fdata-sections -Wl,--gc-sections` `.so`
    # retaining `live.cubin` while dropping `idle.cubin`, and `pthread_once` class static method!
    from cbts.coverage.collection.native_build_graph import (
        _cubin_bytes_digest,
        _scan_elf_rodata_cubin_digests,
    )

    sh0_hdr = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 2, 0, 0, 0, 0)
    sh1_a = struct.pack("<IIQQQQIIQQ", 0, 1, 0, 0, 192, 8, 0, 0, 1, 0)
    sh1_b = struct.pack("<IIQQQQIIQQ", 0, 1, 0, 0, 192, 8, 0, 0, 1, 0)
    elf_hdr_xidx = (
        b"\x7fELF\x02\x01\x01"
        + b"\x00" * 9
        + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, 64, 0, 64, 0, 0, 64, 0, 0)
    )
    cb_a = elf_hdr_xidx + sh0_hdr + sh1_a + b"KERNEL_A"
    cb_b = elf_hdr_xidx + sh0_hdr + sh1_b + b"KERNEL_B"
    dg_cb_a = _cubin_bytes_digest(cb_a)
    dg_cb_b = _cubin_bytes_digest(cb_b)
    assert dg_cb_a != dg_cb_b
    assert len(_cubin_bytes_digest(b"\x7fELF\x03\x01" + b"\x00" * 64)) == 64

    gc_so_dir = tmp_path / "gc_so_cubin"
    gc_so_dir.mkdir()
    c_arr_a = ",".join(str(b) for b in cb_a)
    c_arr_b = ",".join(str(b) for b in cb_b)
    gc_cpp = _write_text(
        gc_so_dir / "embed.cpp",
        f"extern const unsigned char k_live[] = {{{c_arr_a}}};\n"
        f"static const unsigned char k_idle[] = {{{c_arr_b}}};\n"
        'extern "C" const unsigned char* get_live_cubin() { return k_live; }\n',
    )
    gc_o = gc_so_dir / "embed.cpp.o"
    gc_so = gc_so_dir / "libembed.so"
    _compile_obj(cxx, gc_cpp, gc_o, "-O2", "-fPIC", "-fdata-sections", "-ffunction-sections")
    subprocess.run(
        [cxx, "-shared", "-Wl,--gc-sections", str(gc_o), "-o", str(gc_so)],
        check=True,
        timeout=60,
    )
    scanned_so_dgs = _scan_elf_rodata_cubin_digests(gc_so)
    assert scanned_so_dgs == {dg_cb_a}

    once_hlp = _write_text(
        ri_repo / "cpp/once_reg.cpp",
        "#include <pthread.h>\n"
        "extern void (*g_once_fp)(void);\nvoid (*g_once_fp)(void) = nullptr;\n"
        "struct MyReg {\n"
        "    static __attribute__((noinline)) void initOnce() { if (g_once_fp) g_once_fp(); }\n"
        "    static void ensure() {\n"
        "        static pthread_once_t s_o = PTHREAD_ONCE_INIT;\n"
        "        pthread_once(&s_o, &MyReg::initOnce);\n"
        "    }\n"
        "};\n"
        "void trigger_reg() { MyReg::ensure(); }\n",
    )
    once_boot = _write_text(
        ri_repo / "cpp/once_boot.cpp",
        "void trigger_reg();\n__attribute__((constructor)) static void boot_once() { trigger_reg(); }\n",
    )
    for vis_idx, vis_flags in enumerate(((), ("-fvisibility=hidden",))):
        once_bld = tmp_path / f"once_reg_bld_{vis_idx}"
        _compile_obj(cxx, once_hlp, once_bld / "once_reg.cpp.o", "-O2", *plt_modes[0], *vis_flags)
        _compile_obj(cxx, once_boot, once_bld / "once_boot.cpp.o", "-O2", *plt_modes[0], *vis_flags)
        g_once = build_native_graph(
            once_bld,
            ri_repo,
            ninja_deps_text=_ninja_deps(
                [("once_reg.cpp.o", [once_hlp]), ("once_boot.cpp.o", [once_boot])]
            ),
            host_arch=arch,
        )
        assert g_once.withheld_reason == "unresolved_init_indirect:once_reg.cpp.o"

    # Multi-iteration loop GOT rotation fixpoint (both x86_64 and AArch64) & non-convergence cap withhold
    import cbts.coverage.collection.native_build_graph as nbg_mod
    from cbts.coverage.collection.native_build_graph import (
        _EM_AARCH64,
        _EM_X86_64,
        _scan_exec_range,
    )

    # x86_64 4-register rotation loop (`rax <- rcx <- rdx <- rsi <- rax`, requiring 5 passes to reach fixpoint):
    #   0:  48 8b 05 00 00 00 00   mov f1@GOTPCREL(%rip), %rax   (disp_off = 3)
    #   7:  48 8b 0d 00 00 00 00   mov f2@GOTPCREL(%rip), %rcx   (disp_off = 10)
    #  14:  48 8b 15 00 00 00 00   mov f3@GOTPCREL(%rip), %rdx   (disp_off = 17)
    #  21:  48 8b 35 00 00 00 00   mov f4@GOTPCREL(%rip), %rsi   (disp_off = 24)
    # .Lloop (offset 28):
    #  28:  48 89 c3               mov %rax, %rbx
    #  31:  48 89 c8               mov %rcx, %rax
    #  34:  48 89 d1               mov %rdx, %rcx
    #  37:  48 89 f2               mov %rsi, %rdx
    #  40:  48 89 de               mov %rbx, %rsi
    #  43:  83 ff 00 / 75 ec       cmp $0,%edi ; jne .Lloop ; jmp *%rax
    x86_rot = (
        b"\x48\x8b\x05\x00\x00\x00\x00"
        b"\x48\x8b\x0d\x00\x00\x00\x00"
        b"\x48\x8b\x15\x00\x00\x00\x00"
        b"\x48\x8b\x35\x00\x00\x00\x00"
        b"\x48\x89\xc3"
        b"\x48\x89\xc8"
        b"\x48\x89\xd1"
        b"\x48\x89\xf2"
        b"\x48\x89\xde"
        b"\x83\xff\x00"
        b"\x75\xec"  # offset 46 + 2 + (-20) = 28 (.Lloop)
        b"\xff\xe0"  # jmp *%rax
    )
    x86_gloads = {3: "f1", 10: "f2", 17: "f3", 24: "f4"}
    _, _, gc_x86, hr_x86, ub_x86 = _scan_exec_range(
        _EM_X86_64, x86_rot, 0, len(x86_rot), set(x86_gloads), {}, got_loads_at=x86_gloads
    )
    assert gc_x86 == {"f1", "f2", "f3", "f4"} and not hr_x86 and not ub_x86

    # AArch64 4-register rotation loop (`x0 <- x1 <- x2 <- x3 <- x0`):
    def _a64(w: int) -> bytes:
        return struct.pack("<I", w)

    a64_rot = (
        _a64(0x90000000 | 0)  # 0:  adrp x0, f1
        + _a64(0xF9400000 | (0 << 5) | 0)  # 4:  ldr x0, [x0]
        + _a64(0x90000000 | 1)  # 8:  adrp x1, f2
        + _a64(0xF9400000 | (1 << 5) | 1)  # 12: ldr x1, [x1]
        + _a64(0x90000000 | 2)  # 16: adrp x2, f3
        + _a64(0xF9400000 | (2 << 5) | 2)  # 20: ldr x2, [x2]
        + _a64(0x90000000 | 3)  # 24: adrp x3, f4
        + _a64(0xF9400000 | (3 << 5) | 3)  # 28: ldr x3, [x3]
        # .Lloop (offset 32):
        + _a64(0xAA0003E0 | (0 << 16) | 4)  # 32: mov x4, x0
        + _a64(0xAA0003E0 | (1 << 16) | 0)  # 36: mov x0, x1
        + _a64(0xAA0003E0 | (2 << 16) | 1)  # 40: mov x1, x2
        + _a64(0xAA0003E0 | (3 << 16) | 2)  # 44: mov x2, x3
        + _a64(0xAA0003E0 | (4 << 16) | 3)  # 48: mov x3, x4
        + _a64(0x54000001 | (((-5) & 0x7FFFF) << 5))  # 52: b.ne .Lloop (52 - 20 = 32)
        + _a64(0xD61F0000 | (0 << 5))  # 56: br x0
    )
    a64_gloads = {0: "f1", 4: "f1", 8: "f2", 12: "f2", 16: "f3", 20: "f3", 24: "f4", 28: "f4"}
    _, _, gc_a64, hr_a64, ub_a64 = _scan_exec_range(
        _EM_AARCH64, a64_rot, 0, len(a64_rot), set(a64_gloads), {}, got_loads_at=a64_gloads
    )
    assert gc_a64 == {"f1", "f2", "f3", "f4"} and not hr_a64 and not ub_a64
    # Removing `f4` from `got_loads_at` retains `{f1, f2, f3}` while reporting `has_unres_ind == True`
    x86_gl_3 = {3: "f1", 10: "f2", 17: "f3"}
    _, _, gc_x3, hr_x3, _ = _scan_exec_range(
        _EM_X86_64, x86_rot, 0, len(x86_rot), set(x86_gloads), {}, got_loads_at=x86_gl_3
    )
    assert gc_x3 == {"f1", "f2", "f3"} and hr_x3 is True
    a64_gl_3 = {0: "f1", 4: "f1", 8: "f2", 12: "f2", 16: "f3", 20: "f3"}
    _, _, gc_a3, hr_a3, _ = _scan_exec_range(
        _EM_AARCH64, a64_rot, 0, len(a64_rot), set(a64_gloads), {}, got_loads_at=a64_gl_3
    )
    assert gc_a3 == {"f1", "f2", "f3"} and hr_a3 is True

    # Non-convergence within `_MAX_FIXPOINT_PASSES` conservatively flags `has_unres_ind == True`
    orig_cap = nbg_mod._MAX_FIXPOINT_PASSES
    try:
        nbg_mod._MAX_FIXPOINT_PASSES = 2
        _, _, _, hr_cap_x86, _ = _scan_exec_range(
            _EM_X86_64, x86_rot, 0, len(x86_rot), set(x86_gloads), {}, got_loads_at=x86_gloads
        )
        _, _, _, hr_cap_a64, _ = _scan_exec_range(
            _EM_AARCH64, a64_rot, 0, len(a64_rot), set(a64_gloads), {}, got_loads_at=a64_gloads
        )
        assert hr_cap_x86 is True and hr_cap_a64 is True
    finally:
        nbg_mod._MAX_FIXPOINT_PASSES = orig_cap

    # Byte-level write-set & PIC switch tests:
    # 1) x86_64 `lock cmpxchg %rcx, (%rdi)` (`f0 48 0f b1 0f`) clobbers `%rax` -> `jmp *%rax` is unresolved!
    x86_cmpx = b"\x48\x8b\x05\x00\x00\x00\x00\xf0\x48\x0f\xb1\x0f\xff\xe0"
    _, _, gc_cx, hr_cx, _ = _scan_exec_range(
        _EM_X86_64, x86_cmpx, 0, len(x86_cmpx), {3}, {}, got_loads_at={3: "f1"}
    )
    assert gc_cx == set() and hr_cx is True

    # 2) x86_64 Group `add $8, %rsp` (`48 83 c4 08`) + store `mov %rax, (%rsp)` (`48 89 04 24`)
    #    + unreached back-edge block (`jmp .Lcond; .Lbody: mov %rbx,%rax; .Lcond: cmp $0,%edi; jne .Lbody; jmp *%rax`)
    x86_keep = (
        b"\x48\x8b\x05\x00\x00\x00\x00"  # 0: mov f1@GOTPCREL(%rip), %rax
        b"\x48\x8b\x1d\x00\x00\x00\x00"  # 7: mov f2@GOTPCREL(%rip), %rbx
        b"\x48\x89\x04\x24"  # 14: mov %rax, (%rsp)  (store: must NOT clobber %rax)
        b"\x48\x83\xc4\x08"  # 18: add $8, %rsp      (Group /0: must NOT clobber %rax!)
        b"\xeb\x03"  # 22: jmp .Lcond (24 + 3 = 27)
        b"\x48\x89\xd8"  # 24: .Lbody: mov %rbx, %rax (reached ONLY via back-edge!)
        b"\x83\xff\x00"  # 27: .Lcond: cmp $0, %edi
        b"\x75\xf8"  # 30: jne .Lbody (32 - 8 = 24)
        b"\xff\xe0"  # 32: jmp *%rax
    )
    _, _, gc_kp, hr_kp, _ = _scan_exec_range(
        _EM_X86_64, x86_keep, 0, len(x86_keep), {3, 10}, {}, got_loads_at={3: "f1", 10: "f2"}
    )
    assert gc_kp == {"f1", "f2"} and not hr_kp

    # 3) AArch64 non-`eq` `csel x0, x0, x1, gt` (`cond = 0xC`) + `:lo12:` ADD + shifted ADD PIC switch
    #    propagating switch register state `x19` into a target block `68` that ALSO has an ordinary
    #    branch predecessor (`b.eq 68`), plus unknown-target withholding!
    a64_csel_sw = (
        _a64(0x90000000 | 0)  # 0:  adrp x0, f1
        + _a64(0xF9400000 | (0 << 5) | 0)  # 4:  ldr x0, [x0]
        + _a64(0x90000000 | 1)  # 8:  adrp x1, f2
        + _a64(0xF9400000 | (1 << 5) | 1)  # 12: ldr x1, [x1]
        + _a64(0x9A800000 | (1 << 16) | (0xC << 12) | (0 << 5) | 0)  # 16: csel x0, x0, x1, gt
        + _a64(0xF90003E0)  # 20: str x0, [sp] (store preserves x0!)
        + _a64(0xD63F0000 | (0 << 5))  # 24: blr x0
        + _a64(0x90000000 | 19)  # 28: adrp x19, f_ord
        + _a64(0xF9400000 | (19 << 5) | 19)  # 32: ldr x19, [x19] (`x19 = GOT(f_ord)`)
        + _a64(0x54000000 | (8 << 5))  # 36: b.eq 68 (36 + 32 = 68: ordinary pred!)
        + _a64(0x90000000 | 19)  # 40: adrp x19, f_sw
        + _a64(0xF9400000 | (19 << 5) | 19)  # 44: ldr x19, [x19] (`x19 = GOT(f_sw)`)
        + _a64(0x90000000 | 8)  # 48: adrp x8, .Ljtbl (reloc)
        + _a64(0x91000000 | (8 << 5) | 8)  # 52: add x8, x8, :lo12:.Ljtbl (reloc)
        + _a64(0xB8A97909)  # 56: ldrsw x9, [x8, x9, lsl #2]
        + _a64(0x8B090908)  # 60: add x8, x8, x9, lsl #2 (shifted ADD -> PIC_TGT!)
        + _a64(0xD61F0000 | (8 << 5))  # 64: br x8 (PIC switch -> target 68!)
        + _a64(0xD61F0000 | (19 << 5))  # 68: shared block: br x19 (`f_ord | f_sw`!)
    )
    a64_sw_gl = {
        0: "f1",
        4: "f1",
        8: "f2",
        12: "f2",
        28: "f_ord",
        32: "f_ord",
        40: "f_sw",
        44: "f_sw",
    }
    a64_roffs = {0, 4, 8, 12, 28, 32, 40, 44, 48, 52}
    _, _, gc_csel, hr_csel, _ = _scan_exec_range(
        _EM_AARCH64,
        a64_csel_sw[:28],
        0,
        28,
        {0, 4, 8, 12},
        {},
        got_loads_at={0: "f1", 4: "f1", 8: "f2", 12: "f2"},
    )
    assert gc_csel == {"f1", "f2"} and not hr_csel
    # PIC switch `br x8` unconditionally reports `has_unres_ind == True` while retaining prior `f1`/`f2`/`f_ord`!
    _, _, gc_asw_unk, hr_asw_unk, _ = _scan_exec_range(
        _EM_AARCH64, a64_csel_sw, 0, len(a64_csel_sw), a64_roffs, {}, got_loads_at=a64_sw_gl
    )
    assert hr_asw_unk is True and {"f1", "f2", "f_ord"} <= gc_asw_unk

    # 4) AArch64 `UMOV` (`mov x0, v0.d[0]` = `0x4e083c00`), `SMOV` (`smov x0, v0.b[0]` = `0x4e012c00`),
    #    `FMOV Xd, Dn` (`0x9e660000`), and fixed-point `FCVTZS` (`0x9e58f000`) clobber GP `x0`,
    #    whereas pure SIMD `eor v0.16b` (`0x6e201c00`) and scalar FP `fadd d0, d0, d8` (`0x1e682800`) preserve `x0`!
    for simd_to_gp in (0x4E083C00, 0x4E012C00, 0x9E660000, 0x9E58F000):
        a64_umov = (
            _a64(0x90000000 | 0)
            + _a64(0xF9400000 | (0 << 5) | 0)
            + _a64(simd_to_gp)
            + _a64(0xD61F0000 | (0 << 5))
        )
        _, _, gc_um, hr_um, _ = _scan_exec_range(
            _EM_AARCH64, a64_umov, 0, len(a64_umov), {0, 4}, {}, got_loads_at={0: "f1", 4: "f1"}
        )
        assert gc_um == set() and hr_um is True
    for pure_fp_simd in (0x6E201C00, 0x1E682800):
        a64_veor = (
            _a64(0x90000000 | 0)
            + _a64(0xF9400000 | (0 << 5) | 0)
            + _a64(pure_fp_simd)
            + _a64(0xD61F0000 | (0 << 5))
        )
        _, _, gc_ve, hr_ve, _ = _scan_exec_range(
            _EM_AARCH64, a64_veor, 0, len(a64_veor), {0, 4}, {}, got_loads_at={0: "f1", 4: "f1"}
        )
        assert gc_ve == {"f1"} and not hr_ve

    # 5) Real compiled 8-case PIC `switch` where `def_lbl` is reached BOTH via `if (k == 99) goto def_lbl;`
    #    (`fn = JT_init`, verifying `JT*`-prefixed ELF symbols are NEVER filtered out!) AND via `.rodata`
    #    jump table (`fn = sw_f1`), plus cross-section (`.text` + `.text.unlikely`) whole-table rejection!
    _, _, gc_jt_x86, hr_jt_x86, _ = _scan_exec_range(
        _EM_X86_64,
        b"\x48\x8b\x05\x00\x00\x00\x00\xff\xe0",
        0,
        9,
        {3},
        {},
        got_loads_at={3: "JT_init"},
    )
    _, _, gc_jt_a64, hr_jt_a64, _ = _scan_exec_range(
        _EM_AARCH64,
        _a64(0x90000000) + _a64(0xF9400000) + _a64(0xD61F0000),
        0,
        12,
        {0, 4},
        {},
        got_loads_at={0: "JT_init", 4: "JT_init"},
    )
    assert gc_jt_x86 == {"JT_init"} and not hr_jt_x86
    assert gc_jt_a64 == {"JT_init"} and not hr_jt_a64

    sw_repo = tmp_path / "real_sw_repo"
    sw_src = sw_repo / "cpp"
    sw_bld = sw_repo / "build"
    sw_files = []
    jt_fp = _write_text(
        sw_src / "jt_init.cpp", 'extern "C" int JT_init(int x) { return x + 100; }\n'
    )
    _compile_obj(cxx, jt_fp, sw_bld / "jt_init.cpp.o", "-O2", *plt_modes[0])
    sw_files.append(("jt_init.cpp.o", [jt_fp]))
    for k_i in range(1, 7):
        fp = _write_text(
            sw_src / f"sw_f{k_i}.cpp", f"int sw_f{k_i}(int x) {{ return x + {k_i}; }}\n"
        )
        _compile_obj(cxx, fp, sw_bld / f"sw_f{k_i}.cpp.o", "-O2", *plt_modes[0])
        sw_files.append((f"sw_f{k_i}.cpp.o", [fp]))
    sw_init = _write_text(
        sw_src / "sw_init.cpp",
        'extern "C" int JT_init(int);\n'
        "int sw_f1(int); int sw_f2(int); int sw_f3(int);\n"
        "int sw_f4(int); int sw_f5(int); int sw_f6(int);\n"
        "struct UnrelatedLocalPoly { virtual int v() { return 1; } virtual ~UnrelatedLocalPoly() = default; };\n"
        "static UnrelatedLocalPoly s_local_poly;\n"
        '__attribute__((section(".text.unlikely"), noinline)) int cold_case_fn(int x) { return x - 1; }\n'
        "static volatile int s_sw_k = 6;\n"
        "__attribute__((noinline)) int run_sw(int k, int x) {\n"
        "    static const void* const k_tbl[] = {&&L0, &&L1, &&L2, &&L3, &&L4, &&L5, &&L6, &&L7};\n"
        "    int (*fn)(int) = JT_init;\n"
        "    if (k == 99) goto L6;\n"
        "    fn = sw_f1;\n"
        "    goto *k_tbl[k & 7];\n"
        "    L0: return sw_f2(x);\n"
        "    L1: return sw_f3(x);\n"
        "    L2: return sw_f4(x);\n"
        "    L3: return sw_f5(x);\n"
        "    L4: return sw_f6(x);\n"
        "    L5: fn = sw_f4; goto L6;\n"
        "    L6: return fn(x);\n"
        "    L7: return cold_case_fn(x) + 7;\n"
        "}\n"
        "int g_sw_val = s_local_poly.v() + run_sw(s_sw_k, 1);\n",
    )
    _compile_obj(cxx, sw_init, sw_bld / "sw_init.cpp.o", "-O2", *plt_modes[0])
    sw_files.append(("sw_init.cpp.o", [sw_init]))
    g_sw = build_native_graph(
        sw_bld, sw_repo, ninja_deps_text=_ninja_deps(sw_files), host_arch=arch
    )
    # Relocated case callees stay in `dlopen_initializer_files`, AND any `.rodata` label-table
    # indirect jump in `.init_array` withholds fail-closed!
    assert "cpp/jt_init.cpp" in g_sw.dlopen_initializer_files
    assert "cpp/sw_f1.cpp" in g_sw.dlopen_initializer_files
    assert "cpp/sw_f2.cpp" in g_sw.dlopen_initializer_files
    assert g_sw.withheld_reason == "unresolved_init_indirect:sw_init.cpp.o"

    # Parse-only arch-independent checks: x86_64 `mulsd`/`vzeroupper`/`movsq`/`ljmp`,
    # post-`ret` unrelocated landing pads & local `call rel32`,
    # AArch64 `swp x9,x8,[x8]` + relocated `ldrsw` vs `str`, and `SHT_REL`!
    x86_xmm_code = b"\x48\x8b\x05\x00\x00\x00\x00\xf2\x0f\x59\xc1\xc5\xf8\x77\x48\xa5\xff\xe0"
    _dc_x, _la_x, gc_xmm, unres_xmm, _ = _scan_exec_range(
        _EM_X86_64, x86_xmm_code, 0, len(x86_xmm_code), {3}, None, got_loads_at={3: "xmm_cb"}
    )
    assert gc_xmm == {"xmm_cb"} and not unres_xmm
    assert _scan_exec_range(_EM_X86_64, b"\xff\x2f\xc3", 0, 3, set(), None)[3] is True
    assert (
        _scan_exec_range(_EM_X86_64, b"\xc3\x48\x8b\x08\xff\x11\xc3", 0, 7, set(), None)[3] is True
    )
    assert (
        _scan_exec_range(
            _EM_AARCH64, struct.pack("<III", 0xD65F03C0, 0xD63F0100, 0xD65F03C0), 0, 12, set(), None
        )[3]
        is True
    )
    x86_lcall = b"\xe8\x01\x00\x00\x00\xc3\x48\x8b\x05\x00\x00\x00\x00\xff\xe0"
    _, _, gc_lc, hr_lc, _ = _scan_exec_range(
        _EM_X86_64, x86_lcall, 0, len(x86_lcall), {9}, None, got_loads_at={9: "lc_cb"}
    )
    assert gc_lc == {"lc_cb"} and not hr_lc

    # AArch64 `adrp x8,f1` + `ldr x8,[x8]` + `swp x9,x8,[x8]` + `blr x8` invalidates `x8` -> unresolved!
    arm_swp_code = struct.pack("<IIII", 0x90000008, 0xF9400108, 0xF8298108, 0xD63F0100)
    _dc_s, _la_s, _gc_s, unres_swp, _ = _scan_exec_range(
        _EM_AARCH64,
        arm_swp_code,
        0,
        len(arm_swp_code),
        {0, 4},
        None,
        got_loads_at={0: "f1", 4: "f1"},
    )
    assert unres_swp is True
    arm_ldrsw = struct.pack("<IIII", 0x90000008, 0xF9400108, 0xB9800128, 0xD63F0100)
    assert _scan_exec_range(
        _EM_AARCH64, arm_ldrsw, 0, 16, {0, 4, 8}, None, got_loads_at={0: "f1", 4: "f1"}
    )[2:4] == (set(), True)
    arm_str = struct.pack("<IIII", 0x90000008, 0xF9400108, 0xF9000128, 0xD63F0100)
    assert _scan_exec_range(
        _EM_AARCH64, arm_str, 0, 16, {0, 4, 8}, None, got_loads_at={0: "f1", 4: "f1"}
    )[2:4] == ({"f1"}, False)

    # Convert `.rela.text` (`sh_type = 4`) into `SHT_REL` (`sh_type = 9`, 16-byte entries): must withhold!
    rel_elf = bytearray((ri_bld / "helper.cpp.o").read_bytes())
    r_shoff = struct.unpack_from("<Q", rel_elf, 40)[0]
    r_esz, r_snum = struct.unpack_from("<HH", rel_elf, 58)
    for s_i in range(r_snum):
        hdr_off = r_shoff + s_i * r_esz
        sh_nm, sh_t, sh_f, sh_addr, sh_o, sh_sz, sh_lk, sh_inf, sh_al, _ = struct.unpack_from(
            "<IIQQQQIIQQ", rel_elf, hdr_off
        )
        if sh_t == 4 and sh_sz >= 24:
            n_e = sh_sz // 24
            packed_rel = b"".join(
                struct.pack("<QQ", *struct.unpack_from("<QQ", rel_elf, sh_o + k * 24))
                for k in range(n_e)
            )
            rel_elf[sh_o : sh_o + len(packed_rel)] = packed_rel
            struct.pack_into(
                "<IIQQQQIIQQ",
                rel_elf,
                hdr_off,
                sh_nm,
                9,
                sh_f,
                sh_addr,
                sh_o,
                len(packed_rel),
                sh_lk,
                sh_inf,
                sh_al,
                16,
            )
            rel_b = tmp_path / "sht_rel_bld"
            rel_b.mkdir()
            (rel_b / "helper.cpp.o").write_bytes(bytes(rel_elf))
            g_srel = build_native_graph(
                rel_b,
                ri_repo,
                ninja_deps_text=_ninja_deps([("helper.cpp.o", [ri_hlp])]),
                host_arch=arch,
            )
            assert g_srel.withheld_reason == "unsupported_rel_implicit_addend:helper.cpp.o"
            break

    # 6) 140-byte unmangled FMHA kernel launcher order-independence + delivered `.cubin` byte matching
    #    (excluding `sm80_only` & `extra_not_linked` under Make/CMake targets) + `host_meta`/`build_commit`
    fmha_140_name = "fmha_v2_fp16_causal_b128_s4096_h32_d128_warps4_stages3_" + ("x" * 85)
    assert len(fmha_140_name) == 140
    mk_repo = tmp_path / "make_cubin_repo"
    mk_src = mk_repo / "cpp" / "tensorrt_llm" / "kernels"
    mk_bld = mk_repo / "build"
    cub_stub_90 = _write_text(
        tmp_path / "cub_stub_90.cpp",
        f'extern "C" void {fmha_140_name}(void* p) {{ (void)p; }}\n',
    )
    cub_stub_80 = _write_text(
        tmp_path / "cub_stub_80.cpp",
        'extern "C" void sm80_excluded_kern(void* p) { (void)p; }\n',
    )
    sm90_bytes = _patch_elf_as_cuda_cubin(
        _compile_obj(cxx, cub_stub_90, tmp_path / "cub_stub_90.o", pic=False).read_bytes(),
        {fmha_140_name},
    )
    sm80_bytes = _patch_elf_as_cuda_cubin(
        _compile_obj(cxx, cub_stub_80, tmp_path / "cub_stub_80.o", pic=False).read_bytes(),
        {"sm80_excluded_kern"},
    )
    (mk_src / "sm90_live.cubin").parent.mkdir(parents=True, exist_ok=True)
    (mk_src / "sm90_live.cubin").write_bytes(sm90_bytes)
    (mk_src / "sm80_only.cubin").write_bytes(sm80_bytes)
    (mk_src / "extra_not_linked.cubin").write_bytes(sm80_bytes)

    c_arr = ", ".join(str(b) for b in sm90_bytes)
    lnch_cpp = _write_text(
        mk_src / "aaa_launcher.cpp",
        f'extern "C" __attribute__((used)) const unsigned char kSm90Img[] = {{ {c_arr} }};\n'
        f'extern "C" const char* get_fmha_140() {{ return "{fmha_140_name}"; }}\n',
    )
    _compile_obj(cxx, lnch_cpp, mk_bld / "aaa_launcher.cpp.o", "-O2")
    mk_reply = mk_bld / ".cmake" / "api" / "v1" / "reply"
    _write_codemodel_reply(
        mk_bld,
        [
            _write_target_json(
                mk_reply,
                "k::@1",
                "SHARED_LIBRARY",
                ["cpp/tensorrt_llm/kernels/aaa_launcher.cpp"],
                ["libk.so"],
                backtrace_files=["cpp/tensorrt_llm/kernels/CMakeLists.txt"],
            )
        ],
        source_dir=mk_repo,
    )
    sha_c = "c" * 40
    g_mk = build_native_graph(
        mk_bld,
        mk_repo,
        ninja_deps_text=_ninja_deps([("aaa_launcher.cpp.o", [lnch_cpp])]),
        host_arch=arch,
        build_commit=sha_c,
    )
    assert g_mk.build_commit == sha_c
    assert "cpp/tensorrt_llm/kernels/sm90_live.cubin" in g_mk.known_files
    assert "cpp/tensorrt_llm/kernels/sm80_only.cubin" not in g_mk.known_files
    assert "cpp/tensorrt_llm/kernels/extra_not_linked.cubin" not in g_mk.known_files
    exp_mk_f = {
        "cpp/tensorrt_llm/kernels/sm90_live.cubin",
        "cpp/tensorrt_llm/kernels/aaa_launcher.cpp",
    }
    assert g_mk.files_for_portal(f"cuda_kernel:{fmha_140_name}", host_arch=arch) == exp_mk_f
    assert g_mk.files_for_portal(f"cubin:{fmha_140_name}", host_arch=arch) == exp_mk_f
    assert g_mk.files_for_portal("cuda_kernel:sm80_excluded_kern", host_arch=arch) == set()

    # Multi-host merge preserves per-host `host_meta` & `build_commit` and rejects conflicts
    other_arch = "aarch64" if arch == "x86_64" else "x86_64"
    g_other = NativeBuildGraph(
        known_files={"cpp/arm_only.cpp"},
        host_archs={other_arch},
        object_files={"arm.o": {"cpp/arm_only.cpp"}},
        build_commit=sha_c,
    )
    g_fused = NativeBuildGraph.from_dict(NativeBuildGraph.merge([g_mk, g_other]).to_dict())
    assert g_fused.build_commit == sha_c
    assert set(g_fused.host_meta[arch]["known_files"]) == g_mk.known_files
    assert set(g_fused.host_meta[other_arch]["known_files"]) == {"cpp/arm_only.cpp"}
    with pytest.raises(ValueError):
        NativeBuildGraph.merge([g_mk, g_mk])
    with pytest.raises(ValueError):
        NativeBuildGraph.merge(
            [g_mk, NativeBuildGraph(host_archs={other_arch}, build_commit="d" * 40)]
        )
