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
"""Dynamic toolchain ABI & repository fact probe and JSON configuration generator.

Replaces brittle static tables (compiler clone suffixes, synthesized `.init_array` symbols,
NVCC fatbin/stub conventions, external C++ namespace prefixes, `CUDADriverWrapper` consumer
paths, and source-reading Python unit tests) by compiling tiny canary translation units with
the active C++/CUDA compilers and scanning the repository/build tree to emit a versioned JSON
fact profile (`cbts-toolchain-facts-v1`).
"""

from __future__ import annotations

import ast
import functools
import json
import os
import posixpath
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

FACTS_SCHEMA = "cbts-toolchain-facts-v1"

# Minimal ABI fallbacks used only when running offline synthetic tests without a C++/CUDA compiler.
_FALLBACK_CLONE_SUFFIXES = (
    "part",
    "isra",
    "constprop",
    "cold",
    "lto_priv",
    "localalias",
    "ipcp",
    "omp_fn",
)
_FALLBACK_SYNTH_INIT_PATTERNS = (
    r"_GLOBAL__sub_I[_.]",
    r"_GLOBAL__I[_.]",
    r"__cxx_global_var_init",
    r"__dtor_",
    r"_Z(?:L)?\d+__static_initialization_and_destruction",
    r"(?:_ZL\d+)?(?:__sti__|____cudaRegisterAll|__cudaUnregisterBinaryUtil|"
    r"__nv_cudaEntityRegisterCallback|__nv_init_managed_rt)",
)
_FALLBACK_NVCC_STI_PATTERNS = (r"(?:_ZL\d+)?(?:__sti____cudaRegisterAll|____cudaRegisterAll)",)
_FALLBACK_CUDA_STUB_MARKERS = ("__device_stub_",)
_FALLBACK_CUDA_RT_PREFIXES = (
    "__cudaRegister",
    "__cudaUnregister",
    "__nv_cudaEntityRegister",
    "__nv_init_managed_rt",
    "atexit",
    "__cxa_atexit",
    "_ZNSt8ios_base4Init",
)
_FALLBACK_IGNORED_DATA_PATTERNS = (
    r"_ZStL\d+__ioinit",
    r"__dso_handle",
    r"_ZGV",
    r"_ZTV",
    r"_ZTI",
    r"_ZTS",
    r"(?:_ZL\d+)?__fatDeviceText",
    r"(?:_ZL\d+)?__cudaFatCubinHandle",
    r"_ZZ.*__device_stub_",
)
_FALLBACK_CXX_ABI_PREFIXES = (
    "_Znwm",
    "_Znam",
    "_ZdlPv",
    "_ZdaPv",
    "__cxa_",
    "__gxx_",
    "__clang_call_terminate",
    "_Unwind_",
)
_FALLBACK_WEAK_UNDEF_PREFIXES = (
    "__cxa_",
    "__gxx_",
    "_ITM_",
    "__pthread_",
    "pthread_",
    "__gmon_start__",
    "_Jv_",
    "_Unwind_",
    "_ZTI",
    "_ZTV",
    "_ZTS",
    "_ZGV",
    "_Znwm",
    "_Znam",
    "_ZdlPv",
    "_ZdaPv",
)
_FALLBACK_EXT_NAMESPACES = (
    "std",
    "__gnu_cxx",
    "c10",
    "torch",
    "at",
    "pybind11",
    "nanobind",
    "google::protobuf",
    "absl",
    "testing",
)
_FALLBACK_REG_QUAL_PREFIXES = (
    "std::",
    "__gnu_cxx::",
    "torch::detail::TorchLibraryInit",
    "torch::jit::RegisterOperators",
    "torch::Library",
    "torch::class_",
    "c10::",
    "TORCH_LIBRARY_",
    "at::Register",
    "pybind11::",
    "nanobind::",
    "google::protobuf::",
    "absl::",
    "descriptor_table_",
    "protobuf_",
)


def _ns_to_mangled_prefixes(namespaces: tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = ["_ZSt", "_ZNSt", "_ZNKSt"]
    for ns in namespaces:
        if ns == "std":
            continue
        segs = [s for s in ns.split("::") if s]
        body = "".join(f"{len(s)}{s}" for s in segs)
        for pfx in (f"_ZN{body}", f"_ZNK{body}"):
            if pfx not in out:
                out.append(pfx)
    return tuple(out)


def _ns_to_vtable_regex(namespaces: tuple[str, ...]) -> str:
    parts: list[str] = []
    for ns in namespaces:
        if ns in ("std", "__gnu_cxx", "testing"):
            continue
        segs = [s for s in ns.split("::") if s]
        parts.append("".join(f"{len(s)}{s}" for s in segs))
    joined = "|".join(dict.fromkeys(parts)) or "3c10|5torch"
    return rf"^(?:\.data\.rel\.ro\.)?_ZTVN(?:{joined})"


@dataclass
class ToolchainFacts:
    """Dynamically probed compiler/CUDA ABI and repository coupling configuration."""

    schema: str = FACTS_SCHEMA
    cxx_compiler: str = ""
    cuda_compiler: str = ""
    clone_suffixes: tuple[str, ...] = _FALLBACK_CLONE_SUFFIXES
    synth_init_patterns: tuple[str, ...] = _FALLBACK_SYNTH_INIT_PATTERNS
    nvcc_sti_patterns: tuple[str, ...] = _FALLBACK_NVCC_STI_PATTERNS
    cuda_stub_markers: tuple[str, ...] = _FALLBACK_CUDA_STUB_MARKERS
    cuda_rt_prefixes: tuple[str, ...] = _FALLBACK_CUDA_RT_PREFIXES
    ignored_init_data_patterns: tuple[str, ...] = _FALLBACK_IGNORED_DATA_PATTERNS
    cxx_abi_prefixes: tuple[str, ...] = _FALLBACK_CXX_ABI_PREFIXES
    sys_weak_undef_prefixes: tuple[str, ...] = _FALLBACK_WEAK_UNDEF_PREFIXES
    external_namespaces: tuple[str, ...] = _FALLBACK_EXT_NAMESPACES
    framework_reg_prefixes: tuple[str, ...] = _FALLBACK_REG_QUAL_PREFIXES
    # Repository dynamic couplings:
    driver_wrapper_prefixes: tuple[str, ...] = ()
    # Maps repository path prefix/substring -> tuple of `unittest/...` test paths to retain:
    source_scan_prefix_map: dict[str, tuple[str, ...]] = field(default_factory=dict)
    source_scan_keywords: dict[str, str] = field(default_factory=dict)

    @functools.cached_property
    def clone_suffix_re(self) -> re.Pattern[str]:
        alts = "|".join(re.escape(s) for s in self.clone_suffixes if s)
        return re.compile(rf"(?:\.(?:{alts})(?:\.\d+)?|\$local)+$")

    @functools.cached_property
    def compiler_synth_init_re(self) -> re.Pattern[str]:
        return re.compile("^(?:" + "|".join(self.synth_init_patterns) + ")")

    @functools.cached_property
    def nvcc_sti_re(self) -> re.Pattern[str]:
        return re.compile("^(?:" + "|".join(self.nvcc_sti_patterns) + ")")

    @functools.cached_property
    def cuda_rt_boilerplate_re(self) -> re.Pattern[str]:
        return re.compile("^(?:" + "|".join(re.escape(p) for p in self.cuda_rt_prefixes) + ")")

    @functools.cached_property
    def init_ignored_data_re(self) -> re.Pattern[str]:
        return re.compile("^(?:" + "|".join(self.ignored_init_data_patterns) + ")")

    @functools.cached_property
    def framework_reg_re(self) -> re.Pattern[str]:
        return re.compile(
            "^(?:" + "|".join(re.escape(p) for p in self.framework_reg_prefixes) + ")"
        )

    @functools.cached_property
    def std_or_framework_mangled_prefixes(self) -> tuple[str, ...]:
        return _ns_to_mangled_prefixes(self.external_namespaces)

    @functools.cached_property
    def framework_vtable_re(self) -> re.Pattern[str]:
        return re.compile(_ns_to_vtable_regex(self.external_namespaces))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": FACTS_SCHEMA,
            "cxx_compiler": self.cxx_compiler,
            "cuda_compiler": self.cuda_compiler,
            "clone_suffixes": list(self.clone_suffixes),
            "synth_init_patterns": list(self.synth_init_patterns),
            "nvcc_sti_patterns": list(self.nvcc_sti_patterns),
            "cuda_stub_markers": list(self.cuda_stub_markers),
            "cuda_rt_prefixes": list(self.cuda_rt_prefixes),
            "ignored_init_data_patterns": list(self.ignored_init_data_patterns),
            "cxx_abi_prefixes": list(self.cxx_abi_prefixes),
            "sys_weak_undef_prefixes": list(self.sys_weak_undef_prefixes),
            "external_namespaces": list(self.external_namespaces),
            "framework_reg_prefixes": list(self.framework_reg_prefixes),
            "driver_wrapper_prefixes": list(self.driver_wrapper_prefixes),
            "source_scan_prefix_map": {
                k: list(v) for k, v in sorted(self.source_scan_prefix_map.items())
            },
            "source_scan_keywords": dict(sorted(self.source_scan_keywords.items())),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolchainFacts:
        raw_map = data.get("source_scan_prefix_map") or {}
        return cls(
            schema=str(data.get("schema") or FACTS_SCHEMA),
            cxx_compiler=str(data.get("cxx_compiler") or ""),
            cuda_compiler=str(data.get("cuda_compiler") or ""),
            clone_suffixes=tuple(data.get("clone_suffixes") or _FALLBACK_CLONE_SUFFIXES),
            synth_init_patterns=tuple(
                data.get("synth_init_patterns") or _FALLBACK_SYNTH_INIT_PATTERNS
            ),
            nvcc_sti_patterns=tuple(data.get("nvcc_sti_patterns") or _FALLBACK_NVCC_STI_PATTERNS),
            cuda_stub_markers=tuple(data.get("cuda_stub_markers") or _FALLBACK_CUDA_STUB_MARKERS),
            cuda_rt_prefixes=tuple(data.get("cuda_rt_prefixes") or _FALLBACK_CUDA_RT_PREFIXES),
            ignored_init_data_patterns=tuple(
                data.get("ignored_init_data_patterns") or _FALLBACK_IGNORED_DATA_PATTERNS
            ),
            cxx_abi_prefixes=tuple(data.get("cxx_abi_prefixes") or _FALLBACK_CXX_ABI_PREFIXES),
            sys_weak_undef_prefixes=tuple(
                data.get("sys_weak_undef_prefixes") or _FALLBACK_WEAK_UNDEF_PREFIXES
            ),
            external_namespaces=tuple(data.get("external_namespaces") or _FALLBACK_EXT_NAMESPACES),
            framework_reg_prefixes=tuple(
                data.get("framework_reg_prefixes") or _FALLBACK_REG_QUAL_PREFIXES
            ),
            driver_wrapper_prefixes=tuple(data.get("driver_wrapper_prefixes") or ()),
            source_scan_prefix_map={
                str(k): tuple(str(x) for x in v) for k, v in raw_map.items() if isinstance(v, list)
            },
            source_scan_keywords={
                str(k): str(v) for k, v in (data.get("source_scan_keywords") or {}).items()
            },
        )

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".tmp-{out.name}.{os.getpid()}"
        tmp.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(tmp, out)

    @classmethod
    def load_json(cls, path: str | Path) -> ToolchainFacts:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _read_elf_sym_summary(elf_bytes: bytes) -> tuple[list[tuple[str, int, int, int]], set[str]]:
    """Lightweight ELF64/32 symbol reader returning `(syms, section_names)`."""
    if len(elf_bytes) < 64 or elf_bytes[:4] != b"\x7fELF" or elf_bytes[5] != 1:
        return [], set()
    is64 = elf_bytes[4] == 2
    eh = struct.unpack_from("<16sHHIQQQIHHHHHH" if is64 else "<16sHHIIIIIHHHHHH", elf_bytes, 0)
    e_shoff, e_shentsize, e_shnum, e_shstrndx = eh[6], eh[11], eh[12], eh[13]
    sh_fmt = "<IIQQQQIIQQ" if is64 else "<IIIIIIIIII"
    sym_fmt = "<IBBHQQ" if is64 else "<IIIBBH"
    if e_shoff == 0 or e_shnum == 0 or e_shoff + e_shnum * e_shentsize > len(elf_bytes):
        return [], set()
    secs = [
        struct.unpack_from(sh_fmt, elf_bytes, e_shoff + i * e_shentsize) for i in range(e_shnum)
    ]
    sec_names: set[str] = set()
    if 0 <= e_shstrndx < len(secs):
        so, ssz = secs[e_shstrndx][4], secs[e_shstrndx][5]
        shstr = elf_bytes[so : so + ssz]
        for sh in secs:
            end = shstr.find(b"\x00", sh[0])
            if end > sh[0]:
                sec_names.add(shstr[sh[0] : end].decode("ascii", errors="ignore"))
    syms: list[tuple[str, int, int, int]] = []
    sym_sz = struct.calcsize(sym_fmt)
    for sh in secs:
        if sh[1] not in (2, 11):
            continue
        off, sz, link, entsz = sh[4], sh[5], sh[6], max(sh[9], sym_sz)
        if off + sz > len(elf_bytes) or not (0 <= link < len(secs)):
            continue
        strtab = elf_bytes[secs[link][4] : secs[link][4] + secs[link][5]]
        for idx in range(sz // entsz):
            pos = off + idx * entsz
            if is64:
                st_name, st_info, _o, st_shndx, _v, _s = struct.unpack_from(sym_fmt, elf_bytes, pos)
            else:
                st_name, _v, _s, st_info, _o, st_shndx = struct.unpack_from(sym_fmt, elf_bytes, pos)
            if not st_name or st_name >= len(strtab):
                continue
            end = strtab.find(b"\x00", st_name)
            nm = (strtab[st_name:end] if end >= 0 else strtab[st_name:]).decode(
                "ascii", errors="ignore"
            )
            if nm:
                syms.append((nm.split("@", 1)[0], st_info >> 4, st_info & 0xF, st_shndx))
    return syms, sec_names


def _discover_compilers_from_build(
    build_dir: Optional[Path],
) -> tuple[str, str, set[str]]:
    """Extract `(cxx_compiler, cuda_compiler, external_isystem_namespaces)` from CMake build files."""
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or ""
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc") or ""
    ext_ns: set[str] = set(_FALLBACK_EXT_NAMESPACES)
    if build_dir is None or not build_dir.is_dir():
        return cxx, nvcc, ext_ns

    cc_json = build_dir / "compile_commands.json"
    if cc_json.is_file():
        try:
            # Read bounded prefix/entries so multi-MB compile_commands.json stays < 50ms
            entries = json.loads(cc_json.read_text(encoding="utf-8", errors="ignore"))
            saw_cxx = False
            saw_cuda = False
            for ent in entries[:200]:
                cmd_str = ent.get("command") or ""
                f_str = ent.get("file") or ""
                if not cmd_str:
                    continue
                toks = shlex.split(cmd_str)
                exe = next(
                    (t for t in toks if not t.endswith(("ccache", "sccache")) and "=" not in t),
                    "",
                )
                if f_str.endswith(".cu") and exe and not saw_cuda:
                    nvcc = exe
                    saw_cuda = True
                elif f_str.endswith((".cpp", ".cc")) and exe and not saw_cxx:
                    cxx = exe
                    saw_cxx = True
                for j, tok in enumerate(toks):
                    inc_p = ""
                    if tok == "-isystem" and j + 1 < len(toks):
                        inc_p = toks[j + 1]
                    elif tok.startswith("-isystem") and len(tok) > 8:
                        inc_p = tok[8:]
                    if inc_p:
                        low = inc_p.lower()
                        for marker, ns in (
                            ("torch", "torch"),
                            ("c10", "c10"),
                            ("aten", "at"),
                            ("nanobind", "nanobind"),
                            ("pybind11", "pybind11"),
                            ("protobuf", "google::protobuf"),
                            ("absl", "absl"),
                            ("gtest", "testing"),
                        ):
                            if marker in low:
                                ext_ns.add(ns)
        except Exception:
            pass
    return cxx, nvcc, ext_ns


def _probe_cxx_canary(
    cxx: str,
    clone_set: set[str],
    synth_init: list[str],
    ignored_data: list[str],
    cxx_abi: set[str],
    weak_undef: set[str],
) -> None:
    if not cxx or not shutil.which(cxx):
        return
    src = (
        "#include <iostream>\n"
        "__attribute__((noinline)) static int cbts_clone_probe(int a, int b) { return a + (b * 0); }\n"
        "static int s_cbts_canary = ([]() { return cbts_clone_probe(7, 42); })();\n"
        "int cbts_export_entry(int x) {\n"
        "    int* p = new int(x + s_cbts_canary + cbts_clone_probe(x, 99));\n"
        "    int v = *p; delete p; return v;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="cbts_cxx_probe_") as td:
        cpp_f = Path(td) / "canary.cpp"
        obj_f = Path(td) / "canary.o"
        cpp_f.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [cxx, "-std=c++17", "-O3", "-fPIC", "-c", str(cpp_f), "-o", str(obj_f)],
            capture_output=True,
            timeout=15,
            check=False,
        )
        if res.returncode != 0 or not obj_f.is_file():
            return
        syms, _secs = _read_elf_sym_summary(obj_f.read_bytes())
        for nm, bind, st_type, shndx in syms:
            # 1) Clone suffixes on `cbts_clone_probe.<suffix>...`
            if "cbts_clone_probe" in nm and "." in nm:
                for part in nm.split(".")[1:]:
                    if part and not part.isdigit():
                        clone_set.add(part)
            # 2) Synthesized TU constructor symbols (`FUNC` in `.text.startup` not matching user names)
            if (
                shndx != 0
                and st_type == 2
                and "cbts_" not in nm
                and ("GLOBAL__" in nm or "init" in nm or "sub_I" in nm or "__sti" in nm)
            ):
                m_head = re.match(r"^(_GLOBAL__[A-Za-z0-9_]+?[_.]|__cxx_global_var_init)", nm)
                if m_head:
                    pat = re.escape(m_head.group(1))
                    if pat not in synth_init:
                        synth_init.append(pat)
            # 3) Undefined ABI / weak runtime hooks
            if shndx == 0:
                if bind == 2:  # STB_WEAK
                    pfx = nm[:8] if nm.startswith("__") else nm
                    if not any(nm.startswith(w) for w in weak_undef):
                        weak_undef.add(pfx)
                elif nm.startswith(("_Zn", "_Zd", "__cxa_", "__gxx_", "_Unwind_")):
                    if not any(nm.startswith(a) for a in cxx_abi):
                        cxx_abi.add(nm[:6])
            elif st_type == 1 and "ioinit" in nm:
                pat_io = re.escape(nm)
                if pat_io not in ignored_data:
                    ignored_data.append(pat_io)


def _probe_cuda_canary(
    nvcc: str,
    synth_init: list[str],
    nvcc_sti: list[str],
    stub_markers: set[str],
    cuda_rt: set[str],
) -> None:
    if not nvcc or not shutil.which(nvcc):
        return
    cu_src = (
        "static __global__ void cbts_kern_probe(int* out) { *out = 1; }\n"
        "void cbts_host_launch(int* out) { cbts_kern_probe<<<1, 1>>>(out); }\n"
    )
    with tempfile.TemporaryDirectory(prefix="cbts_cuda_probe_") as td:
        cu_f = Path(td) / "canary.cu"
        obj_f = Path(td) / "canary.cu.o"
        cu_f.write_text(cu_src, encoding="utf-8")
        res = subprocess.run(
            [nvcc, "-O2", "-Xcompiler=-fPIC", "-c", str(cu_f), "-o", str(obj_f)],
            capture_output=True,
            timeout=25,
            check=False,
        )
        if res.returncode != 0 or not obj_f.is_file():
            return
        syms, _secs = _read_elf_sym_summary(obj_f.read_bytes())
        for nm, _bind, st_type, shndx in syms:
            if shndx == 0 and ("cudaRegister" in nm or "cudaUnregister" in nm or "nv_cuda" in nm):
                m_rt = re.match(r"^(__[A-Za-z0-9_]+?Register|__[A-Za-z0-9_]+?Unregister)", nm)
                cuda_rt.add(m_rt.group(1) if m_rt else nm)
            elif shndx != 0 and st_type == 2 and "cbts_" not in nm:
                if "cudaRegisterAll" in nm or "__sti__" in nm:
                    stripped = re.sub(r"^_ZL\d+", "", nm).rstrip("v")
                    pat = rf"(?:_ZL\d+)?{re.escape(stripped)}"
                    if pat not in nvcc_sti:
                        nvcc_sti.append(pat)
                    if pat not in synth_init:
                        synth_init.append(pat)
            if "cbts_kern_probe" in nm and "stub" in nm:
                m_st = re.search(r"(__[A-Za-z0-9_]*stub[A-Za-z0-9_]*?_)", nm)
                if m_st:
                    stub_markers.add(m_st.group(1))


def discover_driver_wrapper_prefixes(repo_root: Path) -> tuple[str, ...]:
    """Scan `cpp/` for subdirectories referencing `CUDADriverWrapper` or `cuLaunchKernel`."""
    cpp_dir = repo_root / "cpp"
    if not cpp_dir.is_dir():
        return ()
    needle_re = re.compile(
        r"\b(?:CUDADriverWrapper|cudaDriverWrapper|cuLaunchKernel(?:Ex)?|cuGetProcAddress)\b"
    )
    found: set[str] = set()
    for dirpath, dirs, files in os.walk(str(cpp_dir)):
        dirs[:] = [
            d
            for d in dirs
            if d not in ("build", "_deps", "tests", "micro_benchmarks")
            and not d.startswith("build")
        ]
        for fn in files:
            if not fn.endswith((".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu")):
                continue
            fp = Path(dirpath) / fn
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not needle_re.search(txt):
                continue
            rel = fp.resolve().relative_to(repo_root.resolve()).as_posix()
            parts = rel.split("/")
            # Collapse deep kernel subtrees (`cpp/tensorrt_llm/kernels/<group>/...`) to `<group>/`
            if len(parts) >= 5 and parts[:3] == ["cpp", "tensorrt_llm", "kernels"]:
                found.add("/".join(parts[:4]) + "/")
            else:
                found.add(rel)
    return tuple(sorted(found))


def _eval_repo_rel_expr(
    node: ast.AST,
    env: dict[str, str],
    test_rel_dir: str,
) -> list[str]:
    """Evaluate `Path` `/` expressions in a unit test AST to repo-relative path prefixes."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Name) and node.id in env:
        return [env[node.id]]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            out.extend(_eval_repo_rel_expr(elt, env, test_rel_dir))
        return out
    # Match `Path(__file__).resolve().parents[N]`
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        up = int(node.slice.value)
        segs = [s for s in test_rel_dir.split("/") if s]
        kept = segs[: max(0, len(segs) - up)]
        return ["/".join(kept)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        lhs = _eval_repo_rel_expr(node.left, env, test_rel_dir)
        rhs = _eval_repo_rel_expr(node.right, env, test_rel_dir)
        if lhs and rhs:
            return [posixpath.normpath(f"{lp}/{rp}").lstrip("./") for lp in lhs for rp in rhs]
        if lhs:
            # Dynamic right-hand variable (`_REPO_ROOT / "cpp/tensorrt_llm/kernels" / filename`)
            return [lp.rstrip("/") + "/" for lp in lhs if lp]
    return []


def discover_source_reading_tests(
    repo_root: Path,
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """Scan `tests/unittest` for Python tests that read `cpp/` or `/csrc/` native sources."""
    ut_root = repo_root / "tests" / "unittest"
    if not ut_root.is_dir():
        return {}, {}

    prefix_to_tests: dict[str, set[str]] = {}
    prefix_to_kw: dict[str, str] = {}

    for dirpath, dirs, files in os.walk(str(ut_root)):
        dirs[:] = [d for d in dirs if d != "cbts"]
        for fn in sorted(files):
            if not (fn.startswith("test_") and fn.endswith(".py")):
                continue
            fp = Path(dirpath) / fn
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if ("read_text" not in raw and "open(" not in raw) or (
                "cpp" not in raw and "csrc" not in raw
            ):
                continue
            try:
                tree = ast.parse(raw)
            except SyntaxError:
                continue

            rel_repo = fp.resolve().relative_to(repo_root.resolve()).as_posix()
            ut_rel = rel_repo[len("tests/") :]  # `unittest/...`
            rel_dir = posixpath.dirname(rel_repo)

            env: dict[str, str] = {}
            referenced_paths: set[str] = set()
            for stmt in ast.walk(tree):
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    tgt = stmt.targets[0]
                    vals = _eval_repo_rel_expr(stmt.value, env, rel_dir)
                    if isinstance(tgt, ast.Name) and len(vals) == 1:
                        env[tgt.id] = vals[0]
                    for v in vals:
                        if v.startswith(("cpp/", "tensorrt_llm/")) and (
                            "/csrc/" in v
                            or v.startswith("cpp/tensorrt_llm/")
                            or v.endswith((".cu", ".cuh", ".cpp", ".h", ".py"))
                        ):
                            referenced_paths.add(v)
                elif isinstance(stmt, ast.BinOp) and isinstance(stmt.op, ast.Div):
                    for v in _eval_repo_rel_expr(stmt, env, rel_dir):
                        if v.startswith(("cpp/tensorrt_llm/", "tensorrt_llm/")) and (
                            v.endswith("/") or v.endswith((".cu", ".cuh", ".cpp", ".h", ".py"))
                        ):
                            referenced_paths.add(v)

            if not referenced_paths:
                continue

            # Include sibling `test_*.py` in the same narrow `comm/` or leaf test directory when
            # a protocol layout check guards its companion boundary test (e.g. Lamport + mhcArBoundary)
            companion_uts = {ut_rel}
            if "lamport" in fn.lower():
                for sib in Path(dirpath).glob("test_*.py"):
                    sib_rel = (
                        sib.resolve().relative_to(repo_root.resolve()).as_posix()[len("tests/") :]
                    )
                    companion_uts.add(sib_rel)

            for rp in referenced_paths:
                if rp in ("cpp/", "cpp/tensorrt_llm/"):
                    continue
                prefix_to_tests.setdefault(rp, set()).update(companion_uts)
                if "lamport" in fn.lower():
                    prefix_to_kw[rp] = "lamport"

    out_map = {k: tuple(sorted(v)) for k, v in sorted(prefix_to_tests.items())}
    return out_map, prefix_to_kw


def probe_toolchain_facts(
    repo_root: Optional[str | Path] = None,
    build_dir: Optional[str | Path] = None,
    *,
    run_compiler_canaries: bool = True,
) -> ToolchainFacts:
    """Dynamically probe active C++/CUDA compilers and repository couplings."""
    rroot = Path(repo_root).resolve() if repo_root is not None else None
    bdir = Path(build_dir).resolve() if build_dir is not None else None

    cxx, nvcc, ext_ns = _discover_compilers_from_build(bdir)
    clone_set = set(_FALLBACK_CLONE_SUFFIXES)
    synth_init = list(_FALLBACK_SYNTH_INIT_PATTERNS)
    nvcc_sti = list(_FALLBACK_NVCC_STI_PATTERNS)
    stub_markers = set(_FALLBACK_CUDA_STUB_MARKERS)
    cuda_rt = set(_FALLBACK_CUDA_RT_PREFIXES)
    ignored_data = list(_FALLBACK_IGNORED_DATA_PATTERNS)
    cxx_abi = set(_FALLBACK_CXX_ABI_PREFIXES)
    weak_undef = set(_FALLBACK_WEAK_UNDEF_PREFIXES)

    if run_compiler_canaries:
        _probe_cxx_canary(cxx, clone_set, synth_init, ignored_data, cxx_abi, weak_undef)
        _probe_cuda_canary(nvcc, synth_init, nvcc_sti, stub_markers, cuda_rt)

    drv_prefixes: tuple[str, ...] = ()
    src_map: dict[str, tuple[str, ...]] = {}
    src_kw: dict[str, str] = {}
    if rroot is not None and rroot.is_dir():
        drv_prefixes = discover_driver_wrapper_prefixes(rroot)
        src_map, src_kw = discover_source_reading_tests(rroot)

    return ToolchainFacts(
        schema=FACTS_SCHEMA,
        cxx_compiler=cxx,
        cuda_compiler=nvcc,
        clone_suffixes=tuple(sorted(clone_set)),
        synth_init_patterns=tuple(synth_init),
        nvcc_sti_patterns=tuple(nvcc_sti),
        cuda_stub_markers=tuple(sorted(stub_markers)),
        cuda_rt_prefixes=tuple(sorted(cuda_rt)),
        ignored_init_data_patterns=tuple(ignored_data),
        cxx_abi_prefixes=tuple(sorted(cxx_abi)),
        sys_weak_undef_prefixes=tuple(sorted(weak_undef)),
        external_namespaces=tuple(sorted(ext_ns)),
        framework_reg_prefixes=_FALLBACK_REG_QUAL_PREFIXES,
        driver_wrapper_prefixes=drv_prefixes,
        source_scan_prefix_map=src_map,
        source_scan_keywords=src_kw,
    )


@functools.lru_cache(maxsize=8)
def get_cached_repo_facts(repo_root_str: str) -> ToolchainFacts:
    """Cached lightweight repository-coupling probe for `tier.py` when DB metadata is absent."""
    return probe_toolchain_facts(
        repo_root=Path(repo_root_str),
        build_dir=None,
        run_compiler_canaries=False,
    )
