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

from scripts.cbts._native_helpers import isolate_cbts_ci_env

pytestmark = pytest.mark.cpu_only
cbts_ci_env_fixture = pytest.fixture(autouse=True)(isolate_cbts_ci_env)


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

    # 5) ELF host_arch auto-detection & legacy `mv2_family_files_idx` JSON backward compatibility
    assert reloaded.host_archs in ({"x86_64"}, {"aarch64"})
    legacy_with_mv2 = dict(reloaded.to_dict(), mv2_family_files_idx={"qwen": [0]})
    assert NativeBuildGraph.from_dict(legacy_with_mv2).known_files == reloaded.known_files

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
        dlopen_initializer_files={"cpp/tensorrt_llm/kernels/sm121_only.cu"},
    )

    fused = NativeBuildGraph.merge([g_x86, g_arm])
    assert fused.host_archs == {"x86_64", "aarch64"}
    assert "cpp/include/avx_simd.h" in fused.known_files
    assert "cpp/include/neon_simd.h" in fused.known_files
    assert "cpp/tensorrt_llm/kernels/sm121_only.cu" in fused.dlopen_initializer_files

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
    assert kda_rel in graph.known_files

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
    with monkeypatch.context() as mp_zst:
        mp_zst.setitem(sys.modules, "zstandard", None)
        mp_zst.setitem(sys.modules, "compression", None)
        mp_zst.setitem(sys.modules, "compression.zstd", None)
        mp_zst.setattr(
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

        # 2) If `libzstd.so.1` is also absent, `cmake -E tar xf` fallback extracts regular cubins
        #    and rejects symlink entries (`S_ISLNK` / `realpath` confinement)!
        ran_post_cmake_checks = False
        if orig_which("cmake"):
            single_frame_path = tmp_path / "fmha_single.cubin.tar.zst"
            single_frame_path.write_bytes(_compress_zstd_via_libzstd(tar_bytes))
            sym_tar_buf = io.BytesIO()
            with tarfile.open(fileobj=sym_tar_buf, mode="w") as stf:
                s_info = tarfile.TarInfo("evil_link.cubin")
                s_info.type = tarfile.SYMTYPE
                s_info.linkname = "/etc/hosts"
                stf.addfile(s_info)
            sym_arc = tmp_path / "evil_sym.cubin.tar.zst"
            sym_arc.write_bytes(_compress_zstd_via_libzstd(sym_tar_buf.getvalue()))
            with monkeypatch.context() as mp_cm:
                mp_cm.setattr(nbg, "_load_libzstd", lambda: None)
                kernels_cmake = nbg.extract_cubin_tar_zst_kernels(single_frame_path)
                assert "fmha_sm80_kernel_entry" in kernels_cmake
                with pytest.raises(RuntimeError, match="Untrusted symlink|Failed to extract"):
                    nbg.extract_cubin_tar_zst_kernels(sym_arc)
            ran_post_cmake_checks = True
        assert not orig_which("cmake") or ran_post_cmake_checks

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


def test_compact_v3_interned_schema_lossless_equivalence_and_rejects_stale_schemas(
    tmp_path: Path,
) -> None:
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
        "dlopen_initializer_files": [],
        "mv2_family_files": {"qwen": ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"]},
        "weak_hook_symbols": ["weak_hook_a"],
    }
    raw_v1_bytes = len(json.dumps(v1_dict, separators=(",", ":")).encode("utf-8"))
    gz_v2_path = tmp_path / "compact_v2.json.gz"
    # `save_json_gz` MUST stream through `gzip.open`, never calling whole-buffer `gzip.compress`!
    import gzip as _gz_mod

    orig_gz_comp = _gz_mod.compress

    def _forbid_whole_buf_compress(*_a: object, **_kw: object) -> bytes:
        raise AssertionError("save_json_gz must stream via gzip.open, not gzip.compress")

    _gz_mod.compress = _forbid_whole_buf_compress  # type: ignore[assignment]
    try:
        g_v2.save_json_gz(gz_v2_path)
    finally:
        _gz_mod.compress = orig_gz_comp  # type: ignore[assignment]
    raw_v2_bytes = len(json.dumps(g_v2.to_dict(), separators=(",", ":")).encode("utf-8"))
    assert raw_v2_bytes * 10 < raw_v1_bytes

    with pytest.raises(ValueError, match="Unsupported build graph schema"):
        NativeBuildGraph.from_dict(v1_dict)
    v2_stale = dict(g_v2.to_dict(), schema="native-build-graph-v2")
    with pytest.raises(ValueError, match="Unsupported build graph schema"):
        NativeBuildGraph.from_dict(v2_stale)
    loaded_v2 = NativeBuildGraph.load_json_gz(gz_v2_path)
    assert loaded_v2.known_files == g_naive.known_files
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
    assert "cpp/tests/gen_test.cpp" not in g.known_files
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in g.files_for_portal(
        "sym:run_gen_entry", host_arch=arch
    )
    bind_files = g.files_for_portal("portal:libbindings.so:read_fmha_binding", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/bindings.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/cfg_seed.h" in bind_files
    assert "scripts/gen_fmha.py" not in bind_files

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
    from cbts.coverage.collection.native_build_graph import (
        _discover_generator_script_inputs,
        _resolve_configure_gen_inputs,
    )

    real_repo = Path(__file__).resolve().parents[4]
    if (real_repo / "cpp" / "tensorrt_llm" / "CMakeLists.txt").is_file():
        cfg_ctx = (tmp_path / "empty_real_bdir", real_repo / "cpp", real_repo, None)
        fmha_nat, fmha_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/generated/tensorrt_llm/thop/fmha_params_update.inc", *cfg_ctx
        )
        assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in fmha_nat
        assert "scripts/generate_fmha_params.py" in fmha_scr
        fmha_dn, fmha_dp = _discover_generator_script_inputs(
            "scripts/generate_fmha_params.py", real_repo, {}
        )
        assert "cpp/tensorrt_llm/thop/attentionOp.h" in fmha_dn
        assert "tensorrt_llm/_torch/attention/backends/fmha/phased.py" in fmha_dp
        assert "tensorrt_llm/__init__.py" not in fmha_dp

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


def test_ninja_generator_allowlist_and_iter_suffix_filters(tmp_path: Path) -> None:
    """Verify Ninja generator positive data allowlist, dynamic-exec rejection, and suffix filters."""
    import ast as _ast

    from cbts.coverage.collection.native_build_graph import parse_ninja_build_manifest
    from cbts.coverage.collection.toolchain_probe import _extract_iter_suffix_filters

    overlap_and = _ast.parse(
        "p.suffix in ('.h', '.cu') and p.name.endswith(('.impl.h', '.cu'))", mode="eval"
    ).body
    slice_end = _ast.parse("p.name.endswith('_impl.h', 0, -1)", mode="eval").body
    parent_end = _ast.parse("p.parent.name.endswith('.cu')", mode="eval").body
    assert _extract_iter_suffix_filters("p", [overlap_and]) == {".impl.h", ".cu"}
    assert _extract_iter_suffix_filters("p", [slice_end]) == set()
    assert _extract_iter_suffix_filters("p", [parent_end]) == set()

    repo = tmp_path / "repo"
    bdir = repo / "build"
    (repo / "scripts").mkdir(parents=True)
    (repo / "cpp/inc").mkdir(parents=True)
    bdir.mkdir(parents=True)
    (repo / "cpp/inc/spec.h").write_text("int s = 1;\n", encoding="utf-8")
    (repo / "cpp/inc/spec.txt").write_text("DATA=1\n", encoding="utf-8")
    (repo / "scripts/gen_ok.py").write_text(
        "_ = open('cpp/inc/spec.h').read()\n_ = open('cpp/inc/spec.txt').read()\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_node.js").write_text("console.log(1);\n", encoding="utf-8")
    (repo / "scripts/gen_runpy.py").write_text(
        "import runpy\n_ = open('cpp/inc/spec.h').read()\nrunpy.run_path('scripts/x.py')\n",
        encoding="utf-8",
    )
    (bdir / "build.ninja").write_text(
        "rule GEN\n  command = python3 $in $out\n"
        "build gen_ok.h: GEN ../scripts/gen_ok.py ../cpp/inc/spec.txt\n"
        "build gen_js.h: GEN ../scripts/gen_ok.py ../scripts/gen_node.js\n"
        "build gen_rpy.h: GEN ../scripts/gen_runpy.py\n",
        encoding="utf-8",
    )
    mf = parse_ninja_build_manifest(bdir, repo)
    assert "gen_ok.h" in mf.verified_generated_outputs
    assert {"scripts/gen_ok.py", "cpp/inc/spec.txt"} <= mf.generated_script_inputs["gen_ok.h"]
    assert "gen_js.h" not in mf.verified_generated_outputs
    assert "gen_js.h" in mf.rejected_generated_outputs
    assert "gen_rpy.h" not in mf.verified_generated_outputs
    assert "gen_rpy.h" in mf.rejected_generated_outputs

    # 1) `protoc` verifies `.proto` schemas on engine-wire `.pb.cc`/`.pb.h`, while unknown rules stay unverified
    # 2) Same-named `path` parameter in a separate writer helper MUST NOT mask an unresolved read (`scan_fn`),
    #    unless a target-matched Ninja `depfile` (with `\ ` spaces) or `.ninja_deps` proves inputs
    # 3) Real-repo `cpp/kernels/xqa/gen_cpp_header.py` verifies `xqa_sources.h` and retains `specDec.h`
    (repo / "contracts/engine/v1").mkdir(parents=True, exist_ok=True)
    for pn in ("common", "request"):
        (repo / f"contracts/engine/v1/{pn}.proto").write_text(
            "syntax = 'proto3';\n", encoding="utf-8"
        )
    (repo / "cpp/inc/space dir").mkdir(parents=True, exist_ok=True)
    (repo / "cpp/inc/space dir/in.h").write_text("int sp = 1;\n", encoding="utf-8")
    (repo / "scripts/gen_same_param.py").write_text(
        "from pathlib import Path\n"
        "path = 'cpp/inc/spec.h'\n"
        "def write_out(path: Path, s: str) -> None:\n    path.write_text(s)\n"
        "def scan_fn(paths):\n"
        "    for path in paths:\n        _ = path.read_text()\n",
        encoding="utf-8",
    )
    (bdir / "gen_dep.d").write_text(
        "gen_dep.h: ../cpp/inc/space\\ dir/in.h ../scripts/gen_same_param.py\n",
        encoding="utf-8",
    )
    p1 = "../contracts/engine/v1/common.proto"
    p2 = "../contracts/engine/v1/request.proto"
    (bdir / "build.ninja").write_text(
        "rule PROTOC\n  command = /usr/bin/protoc -I ../contracts --cpp_out=. $in\n"
        "rule UNK\n  command = ./mystery_tool $in $out\n"
        "rule GEN_DEP\n  depfile = $DEP_FILE\n  command = python3 $in $out\n"
        "rule GEN\n  command = python3 $in $out\n"
        f"build common.pb.cc common.pb.h: PROTOC {p1} {p2}\n"
        f"build unk_proto.h: UNK {p1}\n"
        "build gen_unverified.h: GEN ../scripts/gen_same_param.py\n"
        "build gen_dep.h: GEN_DEP ../scripts/gen_same_param.py\n  DEP_FILE = gen_dep.d\n",
        encoding="utf-8",
    )
    mf2 = parse_ninja_build_manifest(bdir, repo)
    assert {"common.pb.cc", "common.pb.h"} <= mf2.verified_generated_outputs
    assert {
        "contracts/engine/v1/common.proto",
        "contracts/engine/v1/request.proto",
    } <= mf2.generated_script_inputs["common.pb.cc"]
    assert "unk_proto.h" not in mf2.verified_generated_outputs
    assert "gen_unverified.h" not in mf2.verified_generated_outputs
    assert "gen_unverified.h" in mf2.rejected_generated_outputs
    assert "gen_dep.h" in mf2.verified_generated_outputs
    assert "cpp/inc/space dir/in.h" in mf2.generated_native_inputs["gen_dep.h"]

    # Missing declared `depfile` leaves output unverified; ambiguous CMake helpers stay unverified;
    # and `discover_source_reading_tests` retains sibling `test_*.py` regardless of >=5 file count!
    (bdir / "build.ninja").write_text(
        (bdir / "build.ninja").read_text(encoding="utf-8")
        + "build gen_miss_df.h: GEN_DEP ../scripts/gen_ok.py\n  DEP_FILE = missing.d\n",
        encoding="utf-8",
    )
    mf_miss = parse_ninja_build_manifest(bdir, repo)
    assert "gen_miss_df.h" not in mf_miss.verified_generated_outputs
    assert "gen_miss_df.h" in mf_miss.rejected_generated_outputs

    # Reassigned read-before-write variable and default-argument file read stay unverified,
    # while real `generate_kernels.py` (unmutated parameter read-before-write) stays verified!
    from cbts.coverage.collection.native_build_graph import _parse_generator_py_one_hop

    (repo / "scripts/gen_def_arg.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "def gen(txt=Path(sys.argv[1]).read_text()):\n    Path(sys.argv[2]).write_text(txt)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_reassign.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "def gen():\n"
        "    p = Path(sys.argv[1])\n    s = p.read_text()\n"
        "    p = Path(sys.argv[2])\n    p.write_text(s)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_attr_mut.py").write_text(
        "import sys\nclass C: pass\nc = C()\n"
        "c.p = sys.argv[1]\ns = open(c.p).read()\n"
        "c.p = sys.argv[2]\nopen(c.p, 'w').write(s)\n",
        encoding="utf-8",
    )
    assert _parse_generator_py_one_hop("scripts/gen_def_arg.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_reassign.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_attr_mut.py", repo)[3] is False
    (repo / "scripts/gen_match_rebind.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "def gen(path):\n"
        "    s = Path(path).read_text()\n"
        "    match sys.argv[1:]:\n"
        "        case [path]:\n"
        "            open(path, 'w').write(s)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_import_rebind.py").write_text(
        "from pathlib import Path\n"
        "def gen(path):\n"
        "    s = Path(path).read_text()\n"
        "    import os as path\n"
        "    open(path, 'w').write(s)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_builtins_alias.py").write_text(
        "from builtins import open as read_input\nimport sys\n"
        "text = read_input(sys.argv[1]).read()\nopen(sys.argv[2], 'w').write(text)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_kw_open.py").write_text(
        "import sys\ntext = open(file=sys.argv[1]).read()\nopen(sys.argv[2], 'w').write(text)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_rplus_open.py").write_text(
        "import sys\ntext = open(sys.argv[1], 'r+').read()\nopen(sys.argv[2], 'w').write(text)\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_aplus_open.py").write_text(
        "import sys\nf = open(sys.argv[1], 'a+')\nf.seek(0)\nopen(sys.argv[2], 'w').write(f.read())\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_path_alias.py").write_text(
        "from pathlib import Path\nimport sys\n"
        "rd = Path(sys.argv[1]).read_text\nopen(sys.argv[2], 'w').write(rd())\n",
        encoding="utf-8",
    )
    assert _parse_generator_py_one_hop("scripts/gen_match_rebind.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_import_rebind.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_builtins_alias.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_kw_open.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_rplus_open.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_aplus_open.py", repo)[3] is False
    assert _parse_generator_py_one_hop("scripts/gen_path_alias.py", repo)[3] is False
    (repo / "scripts/gen_path_readback_ok.py").write_text(
        "from pathlib import Path\n"
        "def gen(path):\n"
        "    if Path(path).read_text() != 'v':\n"
        "        open(path, 'w').write('v')\n",
        encoding="utf-8",
    )
    (repo / "scripts/gen_pathlib_readback_ok.py").write_text(
        "import pathlib\n"
        "def gen(path):\n"
        "    if pathlib.Path(path).read_text() != 'v':\n"
        "        pathlib.Path(path).write_text('v')\n",
        encoding="utf-8",
    )
    assert _parse_generator_py_one_hop("scripts/gen_path_readback_ok.py", repo)[3] is True
    assert _parse_generator_py_one_hop("scripts/gen_pathlib_readback_ok.py", repo)[3] is True

    # Numeric addition (`1 + 2`), symlink input canonicalization, and unexpanded Ninja `$template`!
    (repo / "cpp/inc/spec3.h").write_text("int s3 = 3;\n", encoding="utf-8")
    (repo / "cpp/inc/spec12.h").write_text("int s12 = 12;\n", encoding="utf-8")
    (repo / "scripts/gen_num_add.py").write_text(
        "from pathlib import Path\nn = 1 + 2\ns = Path(f'cpp/inc/spec{n}.h').read_text()\n",
        encoding="utf-8",
    )
    assert _parse_generator_py_one_hop("scripts/gen_num_add.py", repo)[3] is False

    (repo / "cpp/inc/alias_spec.h").symlink_to("spec.h")
    (repo / "scripts/gen_symlink_in.py").write_text(
        "from pathlib import Path\n_ = Path('cpp/inc/alias_spec.h').read_text()\n",
        encoding="utf-8",
    )
    sym_nat, _, _, sym_ok = _parse_generator_py_one_hop("scripts/gen_symlink_in.py", repo)
    assert sym_ok is True and "cpp/inc/spec.h" in sym_nat

    unexp_b = repo / "unexp_b"
    unexp_b.mkdir()
    (unexp_b / "build.ninja").write_text(
        f"cmake_ninja_workdir = {unexp_b}/\n"
        "rule GEN_U\n  command = python3 $in $out\n"
        "build gen_unexp.h: GEN_U ../scripts/gen_ok.py $template\n"
        "build gen_wd_ok.h: GEN_U ${cmake_ninja_workdir}../scripts/gen_ok.py "
        "${cmake_ninja_workdir}../cpp/inc/spec.txt\n",
        encoding="utf-8",
    )
    mf_unexp = parse_ninja_build_manifest(unexp_b, repo)
    assert "gen_unexp.h" not in mf_unexp.verified_generated_outputs
    assert "gen_unexp.h" in mf_unexp.rejected_generated_outputs
    assert "gen_wd_ok.h" in mf_unexp.verified_generated_outputs
    real_cutlass_gen = "cpp/tensorrt_llm/kernels/cutlass_kernels/python/generate_kernels.py"
    if (Path(__file__).resolve().parents[4] / real_cutlass_gen).is_file():
        assert (
            _parse_generator_py_one_hop(real_cutlass_gen, Path(__file__).resolve().parents[4])[3]
            is True
        )

    from cbts.coverage.collection.native_build_graph import _scan_cmake_gen_helpers
    from cbts.coverage.collection.toolchain_probe import discover_source_reading_tests

    cm_amb = tmp_path / "cm_amb"
    (cm_amb / "a").mkdir(parents=True)
    (cm_amb / "b").mkdir(parents=True)
    (cm_amb / "a/h1.cmake").write_text("function(dup_gen)\n  file(WRITE x y)\nendfunction()\n")
    (cm_amb / "b/h2.cmake").write_text("function(dup_gen)\n  file(WRITE x z)\nendfunction()\n")
    assert "dup_gen" not in dict(_scan_cmake_gen_helpers(str(cm_amb)))

    sr_repo = tmp_path / "sr_repo"
    (sr_repo / "cpp/k").mkdir(parents=True)
    (sr_repo / "cpp/k/a.cu").write_text("int k;\n")
    (sr_repo / "tensorrt_llm/m/csrc").mkdir(parents=True)
    (sr_repo / "tensorrt_llm/__init__.py").write_text("")
    (sr_repo / "tensorrt_llm/m/csrc/b.cu").write_text("int b;\n")
    ut_d = sr_repo / "tests/unittest/ops"
    ut_d.mkdir(parents=True)
    (ut_d / "test_reader.py").write_text(
        "from pathlib import Path\n"
        "def read_k():\n"
        "    return Path('cpp/k/a.cu').read_text() + Path('tensorrt_llm/m/csrc/b.cu').read_text()\n"
    )
    for extra_n in ("test_user.py", "test_c.py", "test_d.py", "test_fifth.py"):
        (ut_d / extra_n).write_text("def test_noop(): pass\n")
    assert "unittest/ops/test_user.py" in discover_source_reading_tests(sr_repo)["cpp/k/a.cu"]

    real_repo = Path(__file__).resolve().parents[4]
    if (real_repo / "cpp/kernels/xqa/gen_cpp_header.py").is_file():
        xqa_b = tmp_path / "xqa_b"
        xqa_b.mkdir()
        (xqa_b / "build.ninja").write_text(
            "rule XQA\n  command = python3 $in -o $out\n"
            f"build xqa_sources.h: XQA {real_repo / 'cpp/kernels/xqa/gen_cpp_header.py'} "
            f"{real_repo / 'cpp/kernels/xqa/mha.cu'}\n",
            encoding="utf-8",
        )
        mf_xqa = parse_ninja_build_manifest(xqa_b, real_repo)
        assert "xqa_sources.h" in mf_xqa.verified_generated_outputs
        assert "cpp/kernels/xqa/specDec.h" in mf_xqa.generated_native_inputs["xqa_sources.h"]


def test_ninja_deps_gcc_merges_explicit_edge_inputs(tmp_path: Path) -> None:
    """Verify Ninja `deps = gcc` promotion merges explicit `build.ninja` edge headers with `.ninja_deps`."""
    cxx_bin, _ = _require_cxx()
    gcc_gen_repo = tmp_path / "gcc_gen_repo"
    (gcc_gen_repo / "cpp/inc").mkdir(parents=True)
    (gcc_gen_repo / "cpp/src").mkdir(parents=True)
    (gcc_gen_repo / "scripts").mkdir(parents=True)
    (gcc_gen_repo / "cpp/inc/explicit_tmpl.h").write_text("int tmpl_v = 1;\n", encoding="utf-8")
    (gcc_gen_repo / "cpp/inc/depfile_only.h").write_text("int df_v = 2;\n", encoding="utf-8")
    (gcc_gen_repo / "cpp/src/u.cpp").write_text(
        '#include "gen_gcc.h"\nint use_v() { return tmpl_v + df_v; }\n', encoding="utf-8"
    )
    (gcc_gen_repo / "scripts/gen_gcc.py").write_text("import sys\n", encoding="utf-8")
    gcc_b = gcc_gen_repo / "build"
    (gcc_b / ".cmake/api/v1/reply").mkdir(parents=True)
    u_o = gcc_b / "u.cpp.o"
    (gcc_b / "gen_gcc.h").write_text(
        '#include "explicit_tmpl.h"\n#include "depfile_only.h"\n', encoding="utf-8"
    )
    subprocess.run(
        [
            cxx_bin,
            "-c",
            "-fPIC",
            str(gcc_gen_repo / "cpp/src/u.cpp"),
            f"-I{gcc_gen_repo / 'cpp/inc'}",
            f"-I{gcc_b}",
            "-o",
            str(u_o),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run(
        [cxx_bin, "-shared", str(u_o), "-o", str(gcc_b / "libu.so")],
        check=True,
        timeout=30,
    )
    (gcc_b / "build.ninja").write_text(
        "rule GEN_GCC\n  deps = gcc\n  depfile = gen_gcc.h.d\n  command = python3 $in $out\n"
        "rule CXX\n  deps = gcc\n  command = c++ -c $in -o $out\n"
        "rule SOLINK\n  command = c++ -shared $in -o $out\n"
        "build gen_gcc.h: GEN_GCC ../scripts/gen_gcc.py ../cpp/inc/explicit_tmpl.h\n"
        "build u.cpp.o: CXX ../cpp/src/u.cpp | gen_gcc.h\n"
        "build libu.so: SOLINK u.cpp.o\n",
        encoding="utf-8",
    )
    nd_txt = (
        "gen_gcc.h: #deps 2, deps mtime 1 (VALID)\n"
        "    ../scripts/gen_gcc.py\n"
        "    ../cpp/inc/depfile_only.h\n"
        "u.cpp.o: #deps 2, deps mtime 1 (VALID)\n"
        "    ../cpp/src/u.cpp\n"
        "    gen_gcc.h\n"
    )
    g_gcc = build_native_graph(gcc_b, gcc_gen_repo, ninja_deps_text=nd_txt)
    u_files = set().union(*g_gcc.object_files.values())
    assert "cpp/inc/depfile_only.h" in u_files
    assert "cpp/inc/explicit_tmpl.h" in u_files
