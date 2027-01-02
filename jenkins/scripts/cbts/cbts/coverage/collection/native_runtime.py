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
"""Four-way runtime cross-language portal and CUDA kernel one-shot probes."""

from __future__ import annotations

import builtins
import contextlib
import contextvars
import ctypes
import functools
import gc
import importlib.machinery
import importlib.util
import inspect
import os
import posixpath
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import weakref
from pathlib import Path
from types import (
    BuiltinFunctionType,
    FunctionType,
    GetSetDescriptorType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
)
from typing import Any, Callable, Iterable, Iterator, Optional

from cbts.coverage.collection.compact_db import inspect_installed_wheel_commit
from cbts.coverage.collection.import_watch import ImportCompletionWatcher
from cbts.coverage.collection.toolchain_probe import BUILTIN_TORCH_NAMESPACES

NATIVE_PORTAL_SENTINEL = "<native_portal>"
NATIVE_TOUCH_QUALNAME = "<native>"
NATIVE_REPORT_ONLY_QUALNAME = "<native_report_only>"

_NON_NATIVE_STAGE_TOKENS = (
    "TensorRT",
    "CPP",
    "-Ray-",
    "PackageSanityCheck",
    "-Sanity-Test",
    "single-device",
    "llvm",
    "Build_Docs",
    "WheelRelease",
    "Check-Test-List",
    "Release-Check",
    "OSS-Compliance",
)


def is_native_cbts_stage(stage: str) -> bool:
    """Return True iff `stage` uses the canonical build graph and is eligible for native probes."""
    if not stage:
        return True
    base = stage.removesuffix("-cbts")
    if not base:
        return False
    if "Perf" in base and "-Disagg-PerfSanity-FUNCTIONAL-ONLY-" not in base:
        return False
    return not any(tok in base for tok in _NON_NATIVE_STAGE_TOKENS)


def is_native_collection_enabled(stage: str = "") -> bool:
    """Return True iff native collection is enabled by kill switch and stage eligibility."""
    raw_sw = os.environ.get("CBTS_NATIVE_COLLECTION_FLAG", "").strip().lower()
    if raw_sw in ("0", "false", "no", "off"):
        return False
    return is_native_cbts_stage(stage)


_PY_TPFLAGS_IMMUTABLETYPE = 1 << 8
_RTLD_NOLOAD = getattr(os, "RTLD_NOLOAD", 4)
_RTLD_DI_LINKMAP = 2
_DEFAULT_REPO_PREFIX = os.path.realpath(Path(__file__).resolve().parents[6]).rstrip("/") + "/"

_ORIG_CDLL_INIT = ctypes.CDLL.__init__
_ORIG_CDLL_GETITEM = ctypes.CDLL.__getitem__
_CDLL_HOOK_BYPASS = threading.local()

_BUNDLED_EXTERNAL_LIB_RE = re.compile(r"/tensorrt_llm/libs/[^/]+/")
_BUILTIN_TORCH_NAMESPACES: frozenset[str] = frozenset(BUILTIN_TORCH_NAMESPACES)
_STDLIB_ROOT_MODULES: frozenset[str] = sys.stdlib_module_names | frozenset(sys.builtin_module_names)
_BUILTIN_TYPES: frozenset[type] = frozenset(
    v for v in vars(builtins).values() if isinstance(v, type)
)
_PICKLE_HOOK_NAMES = frozenset("__getstate__ __setstate__ __reduce__ __reduce_ex__".split())
_OBJECT_DEFAULT_PICKLE_HOOK_IDS = frozenset(
    id(h) for n in _PICKLE_HOOK_NAMES if (h := getattr(object, n, None)) is not None
)
_C_BUILTIN_FUNC_TYPES = (BuiltinFunctionType, type(_BUNDLED_EXTERNAL_LIB_RE.match))
_TORCH_OP_KEY_CACHE: dict[str, tuple[bool, str, str]] = {}

_CPP_BUILTIN_NS = ", ".join(f'"{ns}"' for ns in sorted(_BUILTIN_TORCH_NAMESPACES))
TORCH_DISPATCH_EXT_CPP = f"""#include <ATen/record_function.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/extension.h>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_set>
namespace {{
struct SvHash {{
    using is_transparent = void;
    size_t operator()(std::string_view v) const noexcept {{ return std::hash<std::string_view>{{}}(v); }}
}};
std::mutex g_mu; std::unordered_set<std::string, SvHash, std::equal_to<>> g_ops;
std::atomic<uint64_t> g_drain_gen{{1}}; std::atomic<uint64_t> g_ctx_gen{{1}};
std::atomic<uint64_t> g_ctx_race_drops{{0}};
at::CallbackHandle g_h = 0; pid_t g_pid = 0;
bool is_custom_op(const char* nm) {{
    const char* s = nm ? std::strstr(nm, "::") : nullptr;
    static const std::unordered_set<std::string_view> kB = {{{_CPP_BUILTIN_NS}}};
    return s && kB.find(std::string_view(nm, static_cast<size_t>(s - nm))) == kB.end();
}}
bool is_meta_or_fake_call(const at::RecordFunction& fn) {{
    const auto tls_ks = c10::impl::tls_local_dispatch_key_set();
    const bool py_excluded = tls_ks.excluded_.has(c10::DispatchKey::Python);
    const auto ks = tls_ks.included_;
    if (ks.has(c10::DispatchKey::Meta) || (ks.has(c10::DispatchKey::Python) && !py_excluded)) return true;
    bool has_real = false;
    bool has_meta = false;
    for (const auto& iv : fn.inputs()) {{
        if (iv.isTensor() && iv.toTensor().defined()) {{
            const auto& t = iv.toTensor();
            const auto tks = t.key_set();
            if (tks.has(c10::DispatchKey::Python) && !py_excluded) return true;
            if (tks.has(c10::DispatchKey::Meta) || t.is_meta()) has_meta = true;
            else has_real = true;
        }}
        if (iv.isTensorList()) {{
            const auto tl = iv.toTensorList();
            for (size_t i = 0, n = tl.size(); i < n; ++i) {{
                const auto& t = tl.get(i);
                if (t.defined()) {{
                    const auto tks = t.key_set();
                    if (tks.has(c10::DispatchKey::Python) && !py_excluded) return true;
                    if (tks.has(c10::DispatchKey::Meta) || t.is_meta()) has_meta = true;
                    else has_real = true;
                }}
            }}
        }}
    }}
    if (has_meta && !has_real) return true;
    if (ks.has(c10::DispatchKey::PythonTLSSnapshot) && !has_real) return true;
    return false;
}}
void install_cbts_callback() {{
    pid_t cur = getpid();
    if (g_h && g_pid == cur) return;
    if (g_pid != cur) g_ctx_race_drops.store(0, std::memory_order_relaxed);
    g_pid = cur;
    if (g_h) return;
    g_h = at::addGlobalCallback(at::RecordFunctionCallback(
        [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {{
            const char* nm = fn.name();
            if (getpid() == g_pid && is_custom_op(nm)) {{
                thread_local pid_t t_pid = 0;
                thread_local uint64_t t_gen = 0;
                thread_local std::unordered_set<std::string, SvHash, std::equal_to<>> t_seen;
                const uint64_t cur_gen = g_drain_gen.load(std::memory_order_acquire);
                if (t_pid != g_pid || t_gen != cur_gen) {{
                    t_seen.clear();
                    t_pid = g_pid;
                    t_gen = cur_gen;
                }}
                const uint64_t cur_ctx = g_ctx_gen.load(std::memory_order_acquire);
                const std::string_view sv(nm);
                if (t_seen.find(sv) == t_seen.end() && !is_meta_or_fake_call(fn)) {{
                    std::lock_guard<std::mutex> lk(g_mu);
                    if (g_ctx_gen.load(std::memory_order_relaxed) == cur_ctx) {{
                        t_seen.emplace(sv);
                        g_ops.emplace(sv);
                    }} else {{
                        g_ctx_race_drops.fetch_add(1, std::memory_order_relaxed);
                    }}
                }}
            }}
            return nullptr;
        }}, [](const at::RecordFunction&, at::ObserverContext*) {{}}).scopes({{at::RecordScope::FUNCTION}})
        .needsInputs(true));
}}
pybind11::list drain_cbts_ops(bool bump_ctx = false) {{
    if (getpid() != g_pid) return pybind11::list();
    std::lock_guard<std::mutex> lk(g_mu); pybind11::list out;
    for (const auto& op : g_ops) out.append(pybind11::str(op));
    g_ops.clear();
    if (bump_ctx) g_ctx_gen.fetch_add(1, std::memory_order_release);
    g_drain_gen.fetch_add(1, std::memory_order_release);
    return out;
}}
uint64_t consume_cbts_ctx_race_drops() {{
    if (getpid() != g_pid) return 0;
    return g_ctx_race_drops.exchange(0, std::memory_order_acq_rel);
}}
}} // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("install", &install_cbts_callback);
    m.def("drain", &drain_cbts_ops, pybind11::arg("bump_ctx") = false);
    m.def("consume_ctx_race_drops", &consume_cbts_ctx_race_drops);
}}
"""


def _safe_fspath_str(raw: object) -> str:
    if isinstance(raw, os.PathLike):
        try:
            raw = os.fspath(raw)
        except Exception:
            return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="surrogateescape")
    return raw if isinstance(raw, str) else ""


def _try_setattr(target: object, name: str, val: object) -> None:
    with contextlib.suppress(Exception):
        setattr(target, name, val)


class _LinkMap(ctypes.Structure):
    _fields_ = [("l_addr", ctypes.c_void_p), ("l_name", ctypes.c_char_p)]


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


_DL_LOCK = threading.Lock()
_DL_STATE: Optional[tuple[Optional[ctypes.CDLL], Optional[Callable], Optional[Callable]]] = None


def _with_cdll_bypass(fn: Callable, *args):
    prev = getattr(_CDLL_HOOK_BYPASS, "active", False)
    _CDLL_HOOK_BYPASS.active = True
    try:
        return fn(*args)
    finally:
        _CDLL_HOOK_BYPASS.active = prev


def _dl_resolver() -> tuple[Optional[ctypes.CDLL], Optional[Callable], Optional[Callable]]:
    global _DL_STATE
    if _DL_STATE is not None:
        return _DL_STATE
    with _DL_LOCK:
        if _DL_STATE is None:
            raw: Optional[ctypes.CDLL] = None
            fns: list[Optional[Callable]] = [None, None]
            with contextlib.suppress(Exception):
                raw = object.__new__(ctypes.CDLL)
                _with_cdll_bypass(_ORIG_CDLL_INIT, raw, None, ctypes.DEFAULT_MODE)
                specs = (
                    ("dlinfo", [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]),
                    ("dladdr", [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]),
                )
                for idx, (sym, argtypes) in enumerate(specs):
                    with contextlib.suppress(Exception):
                        fn = _with_cdll_bypass(_ORIG_CDLL_GETITEM, raw, sym)
                        fn.argtypes, fn.restype = argtypes, ctypes.c_int
                        fns[idx] = fn
            _DL_STATE = (raw, fns[0], fns[1])
        return _DL_STATE


def _lookup_proc_maps_path(
    *, contain_addr: Optional[int] = None, base_addr: Optional[int] = None
) -> str:
    with contextlib.suppress(Exception):
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps_fh:
            for line in maps_fh:
                parts = line.split(None, 5)
                if len(parts) < 6 or not (raw_path := parts[5].strip()) or raw_path.startswith("["):
                    continue
                start_s, sep, end_s = parts[0].partition("-")
                if not sep:
                    continue
                start, end = int(start_s, 16), int(end_s, 16)
                if (contain_addr is not None and start <= contain_addr < end) or (
                    base_addr is not None and start == base_addr
                ):
                    return os.path.realpath(raw_path.removesuffix(" (deleted)"))
    return ""


def _verified_file(primary: str, fallback: str = "") -> str:
    if primary and os.path.isfile(primary):
        return primary
    return os.path.realpath(fallback) if fallback and os.path.isfile(fallback) else ""


def _resolve_symbol_mapped_path(func_addr: Optional[int]) -> tuple[str, str]:
    if not func_addr:
        return "", ""
    _, _, dladdr_fn = _dl_resolver()
    sname, fname, fbase = "", "", 0
    if dladdr_fn is not None:
        with contextlib.suppress(Exception):
            info = _DlInfo()
            if dladdr_fn(ctypes.c_void_p(func_addr), ctypes.byref(info)) != 0:
                sname, fname, fbase = (
                    _safe_fspath_str(info.dli_sname),
                    _safe_fspath_str(info.dli_fname),
                    info.dli_fbase or 0,
                )
    mapped = _lookup_proc_maps_path(contain_addr=func_addr) or (
        _lookup_proc_maps_path(base_addr=fbase) if fbase else ""
    )
    return _verified_file(mapped, fname if fname and os.path.isabs(fname) else ""), sname


def _find_compiler(env_var: str, candidates: tuple[str, ...], target: str) -> str:
    if found := os.environ.get(env_var) or next(
        (p for c in candidates if (p := shutil.which(c))), None
    ):
        return found
    names = ", ".join(f"`{c}`" for c in candidates[:-1]) + f", or `{candidates[-1]}`"
    raise RuntimeError(f"Cannot build {target}: no compiler ({names}) found on PATH")


def _is_trusted_probe_entry(target: Path, *, expect_dir: bool, allow_root: bool = False) -> bool:
    import stat

    raw_abs = Path(os.path.abspath(target))
    try:
        st = raw_abs.lstat()
        pst_raw = raw_abs.parent.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or stat.S_ISLNK(pst_raw.st_mode):
        return False
    if allow_root:
        try:
            real_t = Path(os.path.realpath(raw_abs))
            rst = real_t.lstat()
            rpst = real_t.parent.lstat()
        except OSError:
            return False
        if expect_dir and not stat.S_ISDIR(rst.st_mode):
            return False
        if not expect_dir and not stat.S_ISREG(rst.st_mode):
            return False
        if rst.st_uid not in (os.getuid(), 0) or rpst.st_uid not in (os.getuid(), 0):
            return False
        if (rst.st_mode & 0o022) != 0:
            return False
        is_sticky_root_tmp = rpst.st_uid == 0 and bool(rpst.st_mode & stat.S_ISVTX)
        return is_sticky_root_tmp or (rpst.st_mode & 0o022) == 0

    if expect_dir and not stat.S_ISDIR(st.st_mode):
        return False
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        return False
    return st.st_uid == os.getuid() and (st.st_mode & 0o022) == 0


@contextlib.contextmanager
def _shared_output(out_so: str | Path) -> Iterator[Path]:
    out_path = Path(out_so)
    parent = out_path.parent
    existed = parent.exists()
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not existed:
        with contextlib.suppress(OSError):
            os.chmod(parent, 0o700)
    if not _is_trusted_probe_entry(parent, expect_dir=True):
        raise PermissionError(
            f"Untrusted CBTS probe directory (uid {os.getuid()} mode 0o700 required): {parent}"
        )
    with tempfile.NamedTemporaryFile(
        prefix=f".tmp-{out_path.name}.", dir=parent, delete=False
    ) as tmp:
        tmp_so = Path(tmp.name)
    try:
        yield tmp_so
        if not tmp_so.stat().st_size:
            raise OSError(f"Empty shared library: {tmp_so}")
        with contextlib.suppress(OSError):
            os.chmod(tmp_so, 0o755)
        os.replace(tmp_so, out_path)
    finally:
        with contextlib.suppress(OSError):
            tmp_so.unlink(missing_ok=True)


def strip_own_cuda_hook_preload(raw_preload: str) -> str:
    """Strip only exact `libcbts_cuda_hook.so` entries while preserving other preloaded libraries."""
    if not raw_preload:
        return ""
    sep = ":" if ":" in raw_preload or " " not in raw_preload else " "
    kept = [
        tok
        for tok in raw_preload.replace(":", " ").split()
        if os.path.basename(tok) != "libcbts_cuda_hook.so"
    ]
    return sep.join(kept) if kept else ""


def _atomic_compile_shared(cmd_builder: Callable[[Path], list[str]], out_so: str | Path) -> Path:
    clean_env = dict(os.environ)
    if "LD_PRELOAD" in clean_env:
        stripped = strip_own_cuda_hook_preload(clean_env["LD_PRELOAD"])
        if stripped:
            clean_env["LD_PRELOAD"] = stripped
        else:
            clean_env.pop("LD_PRELOAD", None)
    clean_env.pop("CBTS_NATIVE_SPOOL_DIR", None)
    clean_env["CBTS_NATIVE_COLLECTION_FLAG"] = "0"
    with _shared_output(out_so) as tmp_so:
        subprocess.run(cmd_builder(tmp_so), check=True, stdout=sys.stderr, env=clean_env)
    return Path(out_so)


def build_cuda_preload_hook(out_so: str | Path) -> Path:
    import shlex

    cc = _find_compiler("CC", ("gcc", "cc", "clang"), "libcbts_cuda_hook.so")
    c_src = str(Path(__file__).with_name("cbts_cuda_hook.c"))
    user_cflags = shlex.split(os.environ.get("CFLAGS", ""))
    flags = [*user_cflags, *"-std=c11 -shared -fPIC -O2 -foptimize-sibling-calls".split()]
    return _atomic_compile_shared(
        lambda tmp: [cc, *flags, c_src, "-o", str(tmp), "-ldl", "-lpthread"], out_so
    )


def build_torch_dispatch_hook(out_so: str | Path) -> Path:
    cxx = _find_compiler("CXX", ("g++", "c++", "clang++"), "_cbts_torch_dispatch.so")
    import torch
    from torch.utils import cpp_extension

    py_inc = sysconfig.get_paths().get("include") or ""
    inc = [f"-I{p}" for p in (*cpp_extension.include_paths(), py_inc) if p]
    libs = [
        f for lp in cpp_extension.library_paths() if lp for f in (f"-L{lp}", f"-Wl,-rpath,{lp}")
    ]
    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
    with tempfile.TemporaryDirectory(prefix="cbts_torch_ext_") as tmpdir:
        cpp_file = Path(tmpdir) / "cbts_torch_dispatch.cpp"
        cpp_file.write_text(TORCH_DISPATCH_EXT_CPP, encoding="utf-8")
        c_flags = [
            *"-std=c++20 -O2 -shared -fPIC -DTORCH_EXTENSION_NAME=_cbts_torch_dispatch".split(),
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        ]
        l_flags = "-ltorch -ltorch_cpu -ltorch_python -lc10".split()
        return _atomic_compile_shared(
            lambda tmp: [cxx, *c_flags, *inc, str(cpp_file), *libs, *l_flags, "-o", str(tmp)],
            out_so,
        )


def _wheel_matches(expected: str) -> bool:
    exp = expected.strip().lower()
    if len(exp) != 40 or not all(ch in "0123456789abcdef" for ch in exp):
        return False
    pkg_origin: Optional[str] = None
    tllm_mod = sys.modules.get("tensorrt_llm")
    tllm_file = getattr(tllm_mod, "__file__", None) if tllm_mod is not None else None
    if isinstance(tllm_file, str) and tllm_file:
        mod_abs = os.path.realpath(tllm_file)
        if not mod_abs.startswith(_DEFAULT_REPO_PREFIX):
            pkg_origin = tllm_file
    kind, val = inspect_installed_wheel_commit(pkg_origin)
    if kind == "valid":
        return val == exp
    if kind == "editable_unstamped" and val:
        with contextlib.suppress(Exception):
            proc = subprocess.run(
                ["git", "-C", val, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip().lower() == exp:
                return True
    return False


def issue_roster_ticket(
    stage: str = "", default_dir: str = "", init_test: str = "", process_uid: str = ""
) -> str:
    if not is_native_collection_enabled(stage or os.environ.get("CBTS_STAGE", "")):
        return ""
    rdir = (
        os.environ.get("CBTS_NATIVE_ROSTER_DIR", "").strip()
        or default_dir.strip()
        or os.environ.get("CBTS_NATIVE_SPOOL_DIR", "").strip()
    )
    if not rdir:
        return ""
    with contextlib.suppress(OSError):
        os.makedirs(rdir, exist_ok=True)
        eff_stage = stage or os.environ.get("CBTS_STAGE", "")
        st_clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", eff_stage or "stage")[:48]
        rhex = os.urandom(6).hex()
        pid = os.getpid()
        tmp = os.path.join(rdir, f".tmp-cbtsroster.{st_clean}.{pid}.{rhex}")
        fpath = os.path.join(rdir, f".cbtsroster.{st_clean}.{pid}.{rhex}.pending")
        Path(tmp).write_text(
            f"STAGE\t{eff_stage}\nPID\t{pid}\nPROCESS_UID\t{process_uid}\nINIT_TEST\t{init_test}\n",
            encoding="utf-8",
        )
        os.replace(tmp, fpath)
        return fpath
    return ""


def promote_roster_ticket_stage_wide(
    ticket_path: str, stage: str = "", process_uid: str = ""
) -> None:
    r"""Rewrite a worker's `.pending` ticket to `INIT_TEST\t` once it serves multiple tests."""
    if not ticket_path:
        return
    with contextlib.suppress(OSError):
        p = Path(ticket_path)
        if not p.is_file():
            return
        eff_stage = stage or os.environ.get("CBTS_STAGE", "")
        pid = os.getpid()
        tmp = p.parent / f".tmp-upd-{p.name}"
        tmp.write_text(
            f"STAGE\t{eff_stage}\nPID\t{pid}\nPROCESS_UID\t{process_uid}\nINIT_TEST\t\n",
            encoding="utf-8",
        )
        os.replace(tmp, p)


def clear_roster_ticket(ticket_path: str = "") -> None:
    target = ticket_path or os.environ.get("CBTS_NATIVE_ROSTER_FILE", "")
    if target:
        with contextlib.suppress(OSError):
            os.unlink(target)
        if os.environ.get("CBTS_NATIVE_ROSTER_FILE") == target:
            os.environ.pop("CBTS_NATIVE_ROSTER_FILE", None)


def _install_probe(path: Path, candidates: list[Path], build: Callable[[Path], Path]) -> None:
    import stat

    for directory in candidates:
        src = directory / path.name
        try:
            if not _is_trusted_probe_entry(directory, expect_dir=True, allow_root=True):
                continue
            if not _is_trusted_probe_entry(src, expect_dir=False, allow_root=True):
                continue
            fd = os.open(src, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                fst = os.fstat(fd)
                if (
                    not stat.S_ISREG(fst.st_mode)
                    or fst.st_size <= 0
                    or fst.st_uid not in (os.getuid(), 0)
                    or (fst.st_mode & 0o022) != 0
                ):
                    continue
                with _shared_output(path) as tmp:
                    fd_path = Path(f"/proc/self/fd/{fd}")
                    shutil.copyfile(fd_path if fd_path.exists() else src, tmp)
                return
            finally:
                if fd >= 0:
                    os.close(fd)
        except OSError as exc:
            print(f"WARNING: CBTS cannot copy {src}: {exc}", file=sys.stderr)
    build(path)


_CUDA_PROBE = "libcbts_cuda_hook.so"
_DISPATCH_PROBE = "_cbts_torch_dispatch.so"
_PROBE_BUILDERS = {_CUDA_PROBE: build_cuda_preload_hook, _DISPATCH_PROBE: build_torch_dispatch_hook}


def _prepare_probes(
    root: Path,
    candidates: list[Path],
    *,
    enabled: bool = True,
    reuse: bool = False,
    clean: bool = True,
) -> set[str]:
    """Publish independently successful probes and discard an older binary on failure."""
    active = set()
    for name, build in _PROBE_BUILDERS.items():
        path = root / name
        if enabled:
            try:
                can_reuse = (
                    reuse
                    and _is_trusted_probe_entry(root, expect_dir=True)
                    and _is_trusted_probe_entry(path, expect_dir=False)
                    and path.stat().st_size > 0
                )
                if not can_reuse:
                    _install_probe(path, candidates, build)
                active.add(name)
                continue
            except Exception as exc:
                print(f"WARNING: CBTS cannot prepare {name}: {exc}", file=sys.stderr)
        if clean:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
    return active


def _prepare_worker_probes(source: str = "") -> None:
    """Emit only the worker's probe variables. Manual rcfile setup reuses existing binaries."""
    import fcntl

    env_native_dir = os.environ.get("CBTS_NATIVE_DIR") or ""
    root = Path(env_native_dir or f"/tmp/cbts_native_{os.getuid()}")
    raw_exp = (os.environ.get("CBTS_EXPECTED_COMMIT") or "").strip() or None
    expected = raw_exp.lower() if raw_exp else ""
    external = os.environ.get("CBTS_EXTERNAL_WHEEL", "").lower() == "true"
    stage_ok = is_native_collection_enabled(os.environ.get("CBTS_STAGE", ""))
    enabled = stage_ok and not external and (raw_exp is None or _wheel_matches(expected))
    if not enabled:
        reason = (
            "native collection disabled for stage/switch"
            if not stage_ok
            else ("external wheel" if external else f"wheel commit differs from {expected}")
        )
        print(f"WARNING: CBTS skipping native probes ({reason})", file=sys.stderr)

    candidates: list[Path] = []
    if env_dir := os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
        candidates.append(Path(env_dir))
    elif source:
        checkout = Path(source)
        candidates.append(checkout / "attribution" / "cbts_native")
        sys_tmps = {
            Path(tempfile.gettempdir()).resolve(),
            Path("/tmp").resolve(),
            Path("/var/tmp").resolve(),
        }
        if checkout.resolve().parent not in sys_tmps:
            candidates.append(checkout.parent / "attribution" / "cbts_native")
        if res_node := os.environ.get("resourcePathNode"):
            candidates.append(Path(res_node) / "TensorRT-LLM" / "attribution" / "cbts_native")
        if img_env := os.environ.get("CBTS_IMAGE_NATIVE_DIR"):
            candidates.append(Path(img_env))
    job = os.environ.get("SLURM_JOB_ID") if source else None
    clean = not source or os.environ.get("SLURM_LOCALID", "0") == "0"
    active = set()
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not _is_trusted_probe_entry(root, expect_dir=True):
            raise PermissionError(
                f"Untrusted CBTS probe directory (uid {os.getuid()} mode 0o700 required): {root}"
            )
        clean_eff = clean and (enabled or bool(env_native_dir))
        if job and (enabled or clean_eff):
            # Ranks share one container per node. Serialize fallback builds and reuse only
            # successful installs from this job, even if a follower starts first.
            lock_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            lock_fd = os.open(root / ".install.lock", lock_flags, 0o600)
            with os.fdopen(lock_fd, "r+", encoding="utf-8") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                key = f"{job}:{expected}:{sys.implementation.cache_tag}"
                lock.seek(0)
                reuse = enabled and (lock.read() == key)
                lock.seek(0)
                lock.truncate(0)
                active = _prepare_probes(
                    root, candidates, enabled=enabled, reuse=reuse, clean=clean_eff
                )
                if enabled and active == _PROBE_BUILDERS.keys():
                    lock.write(key)
                    lock.flush()
        else:
            active = _prepare_probes(
                root, candidates, enabled=enabled, reuse=not source, clean=clean_eff
            )
    except OSError as exc:
        print(f"WARNING: CBTS cannot prepare {root}: {exc}", file=sys.stderr)

    stripped_pl = strip_own_cuda_hook_preload(os.getenv("LD_PRELOAD", ""))
    preload = stripped_pl.replace(":", " ").split() if stripped_pl else []
    if _CUDA_PROBE in active:
        preload.insert(0, str(root / _CUDA_PROBE))
    print("LD_PRELOAD=" + ":".join(preload))
    print(
        "CBTS_TORCH_DISPATCH_SO="
        + (str(root / _DISPATCH_PROBE) if _DISPATCH_PROBE in active else "")
    )


_CUDA_HOOK_ABI_VERSION = 2
_CUDA_HOOK_SPECS: tuple[tuple[str, str, list[type], Optional[type]], ...] = (
    ("_cuda_abi_fn", "cbts_cuda_hook_abi_version", [], ctypes.c_int),
    (
        "_cuda_drain_fn",
        "cbts_cuda_drain_kernels",
        [ctypes.c_char_p, ctypes.c_size_t],
        ctypes.c_size_t,
    ),
    ("_cuda_overflow_fn", "cbts_cuda_consume_overflow", [], ctypes.c_int),
    ("_cuda_loss_fn", "cbts_cuda_consume_loss", [], ctypes.c_int),
    ("_cuda_ready_fn", "cbts_cuda_probe_ready", [], ctypes.c_int),
    ("_cuda_dlsym_fn", "cbts_cuda_has_dlsym_interposer", [], ctypes.c_int),
    ("_cuda_disable_fn", "cbts_cuda_disable_in_process", [], None),
    ("_cuda_notify_saved_fn", "cbts_cuda_notify_python_final_saved", [], None),
    ("_cuda_set_uid_fn", "cbts_cuda_set_process_uid", [ctypes.c_char_p], None),
)


class NativePortalTracker:
    """Per-process thread-safe collector for native portal and CUDA kernel hits."""

    def __init__(self, source_roots: Iterable[str] = ()) -> None:
        self._owner_pid = os.getpid()
        self._forked_child = False
        self._fork_child_record_cb: Optional[Callable[[], None]] = None
        self._sticky_portals: set[str] = set()
        self._source_roots: tuple[str, ...] = ()
        self._cuda_disabled_in_proc = self._cuda_resolved = False
        self._reset_proc_state()
        self.set_source_roots(source_roots)

    def _reset_proc_state(self) -> None:
        self._lock = threading.Lock()
        self._drain_lock = threading.RLock()
        self._fork_notified = False
        self._ctx_epoch = 1
        self._hits: set[str] = set()
        self._latched_drain_failures: set[str] = set()
        self._cpp_dispatch_ext: Optional[ModuleType] = None
        self._cpp_dispatch_installed = self._torch_dispatch_load_failed = False
        self._torch_dispatch_failed_sig: Optional[tuple[str, int, int, int]] = None
        self._reported_dispatch_errors: set[tuple[str, str]] = set()
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def _check_fork(self) -> None:
        if (cur_pid := os.getpid()) != self._owner_pid:
            self._owner_pid, self._forked_child = cur_pid, True
            self._reset_proc_state()

    reset_after_fork = _check_fork

    def set_source_roots(self, roots: Iterable[str]) -> None:
        self._check_fork()
        self._source_roots = tuple(os.path.realpath(r).rstrip("/") + "/" for r in roots if r)

    def is_repo_shared_lib(self, path: str | os.PathLike[str]) -> bool:
        path_str = _safe_fspath_str(path)
        if not path_str or (
            not os.path.isabs(path_str) and ("/" not in path_str or not os.path.isfile(path_str))
        ):
            return False
        real = os.path.realpath(path_str)
        norm = real.replace("\\", "/")
        if _BUNDLED_EXTERNAL_LIB_RE.search(norm):
            return False
        return (
            real.startswith(self._source_roots)
            if self._source_roots
            else ("/tensorrt_llm/" in norm or "/tensorrt_llm_" in norm)
        )

    def set_fork_child_record_hook(self, cb: Optional[Callable[[], None]]) -> None:
        self._fork_child_record_cb = cb

    def _locked_add(self, attr: str, val: object, *, expected_epoch: Optional[int] = None) -> None:
        if isinstance(val, str) and val:
            with contextlib.suppress(Exception):
                self._check_fork()
                notify_cb: Optional[Callable[[], None]] = None
                with self._lock:
                    if expected_epoch is not None and self._ctx_epoch != expected_epoch:
                        if attr == "_hits":
                            self._latched_drain_failures.add("native_torch_context_race")
                            if self._forked_child and not self._fork_notified:
                                self._fork_notified = True
                                notify_cb = self._fork_child_record_cb
                        if notify_cb is None:
                            return
                    else:
                        getattr(self, attr).add(val)
                        if (
                            attr in ("_hits", "_sticky_portals", "_latched_drain_failures")
                            and self._forked_child
                            and not self._fork_notified
                        ):
                            self._fork_notified = True
                            notify_cb = self._fork_child_record_cb
                if notify_cb is not None:
                    notify_cb()

    def _locked_copy(self, attr: str) -> set[str]:
        self._check_fork()
        if not (target := getattr(self, attr)):
            return set()
        with self._lock:
            return set(target)

    def record(self, portal_key: str, *, expected_epoch: Optional[int] = None) -> None:
        if (
            isinstance(portal_key, str)
            and portal_key
            and os.getpid() == self._owner_pid
            and not (self._forked_child and not self._fork_notified)
            and (expected_epoch is None or expected_epoch == self._ctx_epoch)
            and portal_key in self._hits
        ):
            return
        self._locked_add("_hits", portal_key, expected_epoch=expected_epoch)

    def add_sticky_portal(self, portal_key: str) -> None:
        self._locked_add("_sticky_portals", portal_key)

    def sticky_portals(self) -> set[str]:
        return self._locked_copy("_sticky_portals")

    def note_drain_failure(self, reason: str) -> None:
        self._locked_add("_latched_drain_failures", reason)

    def latched_drain_failures(self) -> set[str]:
        return self._locked_copy("_latched_drain_failures")

    def bind_cuda_hook_lib(self, handle: ctypes.CDLL) -> None:
        self._check_fork()
        self._forked_child = self._cuda_disabled_in_proc = False
        found: dict[str, Any] = {}
        for attr, sym_name, argtypes, restype in _CUDA_HOOK_SPECS:
            try:
                fn = _with_cdll_bypass(_ORIG_CDLL_GETITEM, handle, sym_name)
            except Exception:
                fn = getattr(handle, sym_name, None)
            if fn is not None:
                fn.argtypes, fn.restype = argtypes, restype
                found[attr] = fn
        if "_cuda_drain_fn" in found:
            abi_fn = found.get("_cuda_abi_fn")
            abi_ok = False
            if abi_fn is not None:
                with contextlib.suppress(Exception):
                    abi_ok = int(abi_fn()) == _CUDA_HOOK_ABI_VERSION
            if not abi_ok:
                for attr, *_ in _CUDA_HOOK_SPECS:
                    setattr(self, attr, None)
                # `cbts_cuda_hook_disable(void)` has a stable zero-arg signature across hook versions;
                # retain it so `disable_cuda_in_process()` can silence a preloaded older hook.
                self._cuda_disable_fn = found.get("_cuda_disable_fn")
                self._cuda_resolved = True
                self.note_drain_failure("native_cuda_hook_abi_mismatch")
                return
            self._cuda_resolved = True
        for attr, fn in found.items():
            setattr(self, attr, fn)

    def _resolve_cuda_drain(self) -> None:
        if self._cuda_resolved or self._forked_child or self._cuda_disabled_in_proc:
            return
        self._cuda_resolved = True
        with contextlib.suppress(Exception):
            if (raw := _dl_resolver()[0]) is not None:
                self.bind_cuda_hook_lib(raw)

    def _query_cuda_flag(self, fn_attr: str, *, fallback_to_drain: bool = False) -> bool:
        self._check_fork()
        if self._forked_child or self._cuda_disabled_in_proc:
            return False
        self._resolve_cuda_drain()
        if (fn := getattr(self, fn_attr)) is not None:
            try:
                return bool(fn())
            except Exception:
                return False
        return self._cuda_drain_fn is not None if fallback_to_drain else False

    def cuda_probe_ready(self) -> bool:
        return self._query_cuda_flag("_cuda_ready_fn", fallback_to_drain=True)

    def cuda_has_dlsym_interposer(self) -> bool:
        return self._query_cuda_flag("_cuda_dlsym_fn")

    def torch_probe_ready(self) -> bool:
        self._check_fork()
        return bool(
            not self._forked_child and self._cpp_dispatch_installed and self._cpp_dispatch_ext
        )

    def _consume_cuda_taint(self, fn_attr: str, *, record_err: bool = False) -> bool:
        if (fn := getattr(self, fn_attr)) is None:
            return False
        try:
            return fn() != 0
        except Exception:
            if record_err:
                self.note_drain_failure(
                    "native_cuda_loss_read_failed"
                    if "loss" in fn_attr
                    else "native_cuda_overflow_read_failed"
                )
            return False

    def _drain_cuda_buf(
        self, out: Optional[set[str]], cap: int, max_rounds: int, *, bump_epoch: bool = True
    ) -> bool:
        buf = ctypes.create_string_buffer(cap)
        no_bump_bit = 1 << (ctypes.sizeof(ctypes.c_size_t) * 8 - 2)
        for idx in range(max_rounds):
            call_cap = cap | (no_bump_bit if idx > 0 or not bump_epoch else 0)
            if not (nbytes := self._cuda_drain_fn(buf, call_cap)):  # type: ignore[misc]
                return False
            if out is not None:
                out.update(
                    ln
                    for ln in buf.raw[:nbytes].decode("utf-8", errors="ignore").splitlines()
                    if ln
                )
        return True

    def disable_cuda_in_process(self) -> None:
        self._check_fork()
        self._resolve_cuda_drain()
        if self._cuda_disable_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_disable_fn()
        elif self._cuda_drain_fn is not None:
            with contextlib.suppress(Exception):
                self._drain_cuda_buf(None, 65536, 16)
            self._consume_cuda_taint("_cuda_overflow_fn")
            self._consume_cuda_taint("_cuda_loss_fn")
        self._cuda_disabled_in_proc = True
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def set_process_uid(self, uid: str) -> None:
        self._check_fork()
        if self._forked_child or self._cuda_disabled_in_proc:
            return
        self._resolve_cuda_drain()
        if self._cuda_set_uid_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_set_uid_fn(uid.encode("utf-8", "ignore"))

    def notify_python_final_saved(self) -> None:
        self._check_fork()
        if self._forked_child or self._cuda_disabled_in_proc:
            return
        self._resolve_cuda_drain()
        if self._cuda_notify_saved_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_notify_saved_fn()

    def drain_with_flags(self, *, bump_epoch: bool = True) -> tuple[set[str], bool, bool]:
        """Atomically drain portal/CUDA/Torch hits and return `(hits, had_overflow, had_loss)`."""
        self._check_fork()
        with self._drain_lock:
            with self._lock:
                if bump_epoch:
                    self._ctx_epoch += 1
                out = set(self._hits)
                self._hits.clear()
            if self._forked_child:
                return out, False, False

            self._resolve_cuda_drain()
            had_overflow = False
            if self._cuda_drain_fn is not None:
                try:
                    had_overflow = self._drain_cuda_buf(out, 262144, 256, bump_epoch=bump_epoch)
                except Exception:
                    self.note_drain_failure("native_cuda_drain_failed")

            if self._consume_cuda_taint("_cuda_overflow_fn", record_err=True):
                had_overflow = True
            had_loss = self._consume_cuda_taint("_cuda_loss_fn", record_err=True)

            if self._cpp_dispatch_ext is not None:
                try:
                    try:
                        drained_ops = self._cpp_dispatch_ext.drain(bump_epoch)
                    except TypeError:
                        drained_ops = self._cpp_dispatch_ext.drain()
                    out.update(f"torch_op:{op}" for op in drained_ops if op)
                    consume_race = getattr(self._cpp_dispatch_ext, "consume_ctx_race_drops", None)
                    if callable(consume_race) and int(consume_race()) > 0:
                        self.note_drain_failure("native_torch_context_race")
                except Exception:
                    self.note_drain_failure("native_torch_dispatch_drain_failed")
            if self._hits:
                with self._lock:
                    out.update(self._hits)
                    self._hits.clear()
            return out, had_overflow, had_loss

    def drain_with_status(self) -> tuple[set[str], bool]:
        return self.drain_with_flags()[:2]

    def drain(self) -> set[str]:
        return self.drain_with_flags()[0]


portal_tracker = NativePortalTracker()
disable_cuda_hook_in_process = portal_tracker.disable_cuda_in_process
_INSTRUMENTED_MODULES: weakref.WeakValueDictionary[int, ModuleType] = weakref.WeakValueDictionary()
_INSTRUMENTED_OBJS: set[int] = set()
_REGISTERED_PORTAL_TYPES: dict[type, tuple[str, str]] = {}
_REGISTERED_PORTAL_CALLABLES: dict[int, tuple[object, bool, str]] = {}
_NON_PORTAL_INSTANCE_TYPES: weakref.WeakSet[type] = weakref.WeakSet()
_NON_PORTAL_CLASS_TYPES: weakref.WeakSet[type] = weakref.WeakSet()
_NON_PORTAL_SELF_TYPES: weakref.WeakSet[type] = weakref.WeakSet()
_C_CALLABLE_DESC_TYPES: tuple[type, ...] = (
    type(list.append),
    type(object.__init__),
    type(dict.__dict__["fromkeys"]),
)
_MODULE_SO_TAGS: dict[str, str] = {}
_PROBES_INSTALLED = False
_TORCH_WATCHER_INSTALLED = False


def _is_non_binding_class(cls: type, so_tag: str = "") -> bool:
    cls_mod = getattr(cls, "__module__", "") or ""
    top = cls_mod.partition(".")[0]
    if cls in _BUILTIN_TYPES or top == "builtins":
        return True
    if not so_tag.endswith(".so") and type(cls) is type and cls_mod:
        cmod = sys.modules.get(cls_mod)
        cfile = _safe_fspath_str(getattr(cmod, "__file__", None)) if cmod is not None else ""
        if cfile.endswith((".py", ".pyc")):
            return True
    if (
        not cls_mod
        or cls_mod == "__main__"
        or so_tag == "torch_classes"
        or (so_tag.endswith(".so") and _is_immutable_type(cls))
        or top in ("tensorrt_llm", "trtllm", "torch")
        or cls_mod.startswith("__torch__")
    ):
        return False
    if top in _STDLIB_ROOT_MODULES:
        return True
    mod_obj = sys.modules.get(cls_mod) or sys.modules.get(top)
    mfile = _safe_fspath_str(getattr(mod_obj, "__file__", None)) if mod_obj is not None else ""
    if not mfile or not os.path.isfile(mfile):
        return False
    real = os.path.realpath(mfile)
    if _BUNDLED_EXTERNAL_LIB_RE.search(real.replace("\\", "/")):
        return True
    return not real.startswith(portal_tracker._source_roots or (_DEFAULT_REPO_PREFIX,))


def _register_portal_callable(obj: object, portal_key: str) -> None:
    if obj is None or not isinstance(portal_key, str) or not portal_key:
        return
    c_desc = None
    if (
        type(obj) in _C_BUILTIN_FUNC_TYPES
        and (bself := getattr(obj, "__self__", None)) is not None
        and not isinstance(bself, ModuleType)
        and bself not in _BUILTIN_TYPES
        and type(bself) not in _BUILTIN_TYPES
        and isinstance(bname := getattr(obj, "__name__", None), str)
    ):
        c_desc = inspect.getattr_static(type(bself), bname, None)
    for target in (obj, getattr(obj, "__func__", None), c_desc):
        if target is None:
            continue
        oid = id(target)
        try:
            ref: object = weakref.ref(
                target, lambda _dead, _oid=oid: _REGISTERED_PORTAL_CALLABLES.pop(_oid, None)
            )
            is_weak = True
        except TypeError:
            ref, is_weak = target, False
        _REGISTERED_PORTAL_CALLABLES[oid] = (ref, is_weak, portal_key)


def _lookup_portal_type(
    cls: Optional[type], mname: Optional[str] = None
) -> Optional[tuple[str, str]]:
    if cls is None:
        return None
    if mname is None:
        return _REGISTERED_PORTAL_TYPES.get(cls) or next(
            (h for b in getattr(cls, "__mro__", ())[1:] if (h := _REGISTERED_PORTAL_TYPES.get(b))),
            None,
        )
    if not mname:
        return _REGISTERED_PORTAL_TYPES.get(cls)
    for base in getattr(cls, "__mro__", ()):
        with contextlib.suppress(Exception):
            if mname in vars(base):
                return _REGISTERED_PORTAL_TYPES.get(base)
    return None


def _record_callable_hit(target: object) -> bool:
    if not _REGISTERED_PORTAL_CALLABLES:
        return False
    if (reg := _REGISTERED_PORTAL_CALLABLES.get(id(target))) is not None:
        live = reg[0]() if reg[1] else reg[0]  # type: ignore[operator]
        if live is target:
            portal_tracker.record(reg[2])
            return True
        if reg[1] and live is None:
            _REGISTERED_PORTAL_CALLABLES.pop(id(target), None)
    if (
        type(target) in _C_BUILTIN_FUNC_TYPES
        and (tself := getattr(target, "__self__", None)) is not None
        and not isinstance(tself, ModuleType)
        and isinstance(tname := getattr(target, "__name__", None), str)
        and (cand := inspect.getattr_static(type(tself), tname, None)) is not None
        and (reg2 := _REGISTERED_PORTAL_CALLABLES.get(id(cand))) is not None
    ):
        live2 = reg2[0]() if reg2[1] else reg2[0]  # type: ignore[operator]
        if live2 is cand:
            portal_tracker.record(reg2[2])
            return True
        if reg2[1] and live2 is None:
            _REGISTERED_PORTAL_CALLABLES.pop(id(cand), None)
    return False


def _record_script_method(owner: object, mname: object) -> bool:
    if not (
        isinstance(mname, str) and mname and callable(type_fn := getattr(owner, "_type", None))
    ):
        return False
    tobj = type_fn()
    qname = qfn() if callable(qfn := getattr(tobj, "qualified_name", None)) else ""
    if isinstance(qname, str) and qname:
        oq = next(
            (
                qname[len(p) :]
                for p in ("__torch__.torch.classes.", "torch.classes.")
                if qname.startswith(p)
            ),
            qname.lstrip("."),
        )
    else:
        nval = nfn() if callable(nfn := getattr(tobj, "name", None)) else ""
        oq = nval if isinstance(nval, str) else ""
    if oq:
        portal_tracker.record(f"portal:torch_classes:{oq}.{mname}")
        return True
    return False


def _ctypes_portal_key(def_path: str, sym: str) -> str:
    return (
        f"portal:{os.path.basename(def_path)}:{sym}"
        if portal_tracker.is_repo_shared_lib(def_path)
        else ""
    )


def _record_mod_qual(fn: object, fmod: object, prefixes: tuple[str, ...], suffix: str = "") -> bool:
    if not isinstance(fmod, str) or not (fmod in _MODULE_SO_TAGS or fmod.startswith(prefixes)):
        return False
    if (
        isinstance(qn := (getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")), str)
        and qn
    ):
        portal_tracker.record(f"portal:{_MODULE_SO_TAGS.get(fmod, fmod)}:{qn}{suffix}")
    return True


def record_c_call_event(fn: object, arg0: object) -> bool:
    """Record C-extension callable/constructor/method/ctypes invocations from `sys.monitoring` `CALL`."""
    fn_type = type(fn)
    if fn_type is FunctionType:
        return False
    if fn_type is MethodType and not (
        _REGISTERED_PORTAL_CALLABLES and id(fn) in _REGISTERED_PORTAL_CALLABLES
    ):
        arg0 = fn.__self__  # type: ignore[attr-defined]
        fn = fn.__func__  # type: ignore[attr-defined]
        fn_type = type(fn)
        if fn_type is FunctionType:
            return False
    if not (_REGISTERED_PORTAL_CALLABLES and id(fn) in _REGISTERED_PORTAL_CALLABLES):
        if fn_type in _C_BUILTIN_FUNC_TYPES:
            bself_fast = fn.__self__  # type: ignore[attr-defined]
            if bself_fast is builtins:
                return False
            if bself_fast is None:
                bm_n = getattr(fn, "__module__", None)
                if not isinstance(bm_n, str) or (
                    bm_n not in _MODULE_SO_TAGS and not bm_n.startswith(("tensorrt_llm", "trtllm"))
                ):
                    return False
            elif isinstance(bself_fast, ModuleType):
                bm_name = bself_fast.__name__
                if bm_name not in _MODULE_SO_TAGS and not bm_name.startswith(
                    ("tensorrt_llm", "trtllm")
                ):
                    return False
            else:
                bself_t = bself_fast if isinstance(bself_fast, type) else type(bself_fast)
                if not (
                    bself_t is contextvars.Context and getattr(fn, "__name__", "") == "run"
                ) and (bself_t in _BUILTIN_TYPES or bself_t in _NON_PORTAL_SELF_TYPES):
                    return False
        elif fn_type is type and fn is not map and fn is not filter:
            if fn in _BUILTIN_TYPES or fn in _NON_PORTAL_CLASS_TYPES:
                return False
        elif fn_type in _NON_PORTAL_INSTANCE_TYPES:
            return False
        elif (
            fn_type in _C_CALLABLE_DESC_TYPES
            and (objcls_fast := getattr(fn, "__objclass__", None)) is not None
            and (objcls_fast in _BUILTIN_TYPES or objcls_fast in _NON_PORTAL_SELF_TYPES)
        ):
            return False
    saw_poly = False
    try:
        while fn_type is functools.partial or (
            fn_type is MethodType
            and not (_REGISTERED_PORTAL_CALLABLES and id(fn) in _REGISTERED_PORTAL_CALLABLES)
        ):
            if fn_type is functools.partial:
                saw_poly = True
                if fn.args:  # type: ignore[attr-defined]
                    arg0 = fn.args[0]  # type: ignore[attr-defined]
                fn = fn.func  # type: ignore[attr-defined]
            else:
                arg0 = fn.__self__  # type: ignore[attr-defined]
                fn = fn.__func__  # type: ignore[attr-defined]
            fn_type = type(fn)
            if fn_type is FunctionType:
                return saw_poly

        if (
            fn is map
            or fn is filter
            or (
                fn_type is BuiltinFunctionType
                and getattr(fn, "__name__", "") == "run"
                and isinstance(getattr(fn, "__self__", None), contextvars.Context)
            )
        ):
            if arg0 is not None and type(arg0) is not FunctionType:
                record_c_call_event(arg0, None)
            return True

        if _record_callable_hit(fn):
            return True

        if (fn_type is type and fn in _BUILTIN_TYPES) or (
            fn_type in _C_BUILTIN_FUNC_TYPES
            and ((bself := fn.__self__) is builtins or type(bself) in _BUILTIN_TYPES)  # type: ignore[attr-defined]
        ):
            return saw_poly

        if getattr(fn_type, "__module__", "") == "unittest.mock" or (
            (um := sys.modules.get("unittest.mock")) is not None
            and isinstance(fn, um.NonCallableMock)
        ):
            return saw_poly

        if isinstance(fn, ctypes._CFuncPtr):
            fn_dict = object.__getattribute__(fn, "__dict__")
            if (ct_key := fn_dict.get("_cbts_portal_key")) is None:
                addr = ctypes.cast(fn, ctypes.c_void_p).value
                def_path, def_sym = _resolve_symbol_mapped_path(addr)
                if def_path:
                    ct_key = _ctypes_portal_key(
                        def_path, def_sym or getattr(fn, "__name__", "") or "<dlopen>"
                    )
                    with contextlib.suppress(Exception):
                        fn_dict["_cbts_portal_key"] = ct_key
                elif addr:
                    portal_tracker.note_drain_failure("native_portal_flush_failed")
                    return True
            if isinstance(ct_key, str) and ct_key:
                portal_tracker.record(ct_key)
                return True
            return saw_poly

        if (
            (
                getattr(fn_type, "__name__", "") == "ScriptMethod"
                or inspect.getattr_static(fn, "raw_owner", None) is not None
            )
            and (raw_owner := getattr(fn, "raw_owner", None)) is not None
            and _record_script_method(
                raw_owner, getattr(fn, "name", None) or getattr(fn, "__name__", "")
            )
        ):
            return True

        if (
            inner_fn := inspect.getattr_static(fn, "__func__", None)
        ) is not None and _record_callable_hit(inner_fn):
            return True

        if isinstance(fn, type):
            if (reg := _lookup_portal_type(fn)) is not None:
                portal_tracker.record(f"portal:{reg[0]}:{reg[1]}.__init__")
                return True
            if _is_non_binding_class(fn):
                with contextlib.suppress(TypeError):
                    _NON_PORTAL_CLASS_TYPES.add(fn)
                return saw_poly
            if _record_mod_qual(
                fn,
                getattr(fn, "__module__", ""),
                ("tensorrt_llm", "trtllm", "torch.classes"),
                ".__init__",
            ):
                return True

        if _lookup_portal_type(fn_type) is not None:
            for base in getattr(fn_type, "__mro__", ()):
                if "__call__" in vars(base):
                    _record_callable_hit(vars(base)["__call__"])
                    break
            return True

        if (
            not isinstance(fn, type)
            and type(fn_type) is type
            and _is_non_binding_class(fn_type)
            and getattr(fn_type, "__name__", "") not in ("ScriptMethod", "ScriptFunction")
            and inspect.getattr_static(fn, "__func__", None) is None
            and inspect.getattr_static(fn, "__self__", None) is None
            and inspect.getattr_static(fn, "__objclass__", None) is None
        ):
            with contextlib.suppress(TypeError):
                _NON_PORTAL_INSTANCE_TYPES.add(fn_type)
            return saw_poly

        self_obj = getattr(fn, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, ModuleType):
            if (
                getattr(type(self_obj), "__name__", "") == "ScriptObject"
                or inspect.getattr_static(self_obj, "_type", None) is not None
            ) and _record_script_method(self_obj, getattr(fn, "__name__", "")):
                return True
            s_cls = self_obj if isinstance(self_obj, type) else type(self_obj)
            mname = getattr(fn, "__name__", "")
            if (
                reg := _lookup_portal_type(s_cls, mname if isinstance(mname, str) else "")
            ) is not None:
                portal_tracker.record(
                    f"portal:{reg[0]}:{reg[1]}.{mname}"
                    if isinstance(mname, str) and mname
                    else f"portal:{reg[0]}:{reg[1]}"
                )
                return True
            if (
                _lookup_portal_type(s_cls) is None
                and getattr(s_cls, "__name__", "") != "ScriptObject"
            ):
                with contextlib.suppress(TypeError):
                    _NON_PORTAL_SELF_TYPES.add(s_cls)
            return saw_poly

        if (
            self_obj is None
            and arg0 is not None
            and isinstance(decl_cls := getattr(fn, "__objclass__", None), type)
        ):
            if (reg := _REGISTERED_PORTAL_TYPES.get(decl_cls)) is not None:
                mname = getattr(fn, "__name__", "") or getattr(fn, "__qualname__", "")
                if isinstance(mname, str) and "." in mname:
                    mname = mname.rsplit(".", 1)[-1]
                portal_tracker.record(
                    f"portal:{reg[0]}:{reg[1]}.{mname}"
                    if isinstance(mname, str) and mname
                    else f"portal:{reg[0]}:{reg[1]}"
                )
                return True
            if (
                _lookup_portal_type(decl_cls) is None
                and getattr(decl_cls, "__name__", "") != "ScriptObject"
            ):
                with contextlib.suppress(TypeError):
                    _NON_PORTAL_SELF_TYPES.add(decl_cls)
            return saw_poly

        fmod = getattr(fn, "__module__", "") or (
            getattr(self_obj, "__name__", "") if isinstance(self_obj, ModuleType) else ""
        )
        if _record_mod_qual(fn, fmod, ("tensorrt_llm", "trtllm")):
            return True
    except Exception:
        return saw_poly
    return saw_poly


def _wrap_callable(fn: object, portal_key: str, *, descr_bind: bool = False) -> Callable:
    if getattr(fn, "_cbts_native_wrapped", False):
        return fn  # type: ignore[return-value]
    dget = getattr(fn, "__get__", None) if descr_bind else None
    if descr_bind:

        def _wrapped(self, /, *args, **kwargs):
            portal_tracker.record(portal_key)
            return dget(self, type(self))(*args, **kwargs) if dget else fn(self, *args, **kwargs)  # type: ignore[operator]
    else:

        def _wrapped(*args, **kwargs):  # type: ignore[misc]
            portal_tracker.record(portal_key)
            return fn(*args, **kwargs)  # type: ignore[operator]

    with contextlib.suppress(Exception):
        _wrapped.__name__ = getattr(fn, "__name__", _wrapped.__name__)
        _wrapped.__qualname__ = getattr(fn, "__qualname__", _wrapped.__qualname__)
        _wrapped.__doc__ = getattr(fn, "__doc__", None)
    setattr(_wrapped, "_cbts_native_wrapped", True)
    return _wrapped


def instrument_binding_module(
    mod: ModuleType, *, parent_so_tag: str = "", force: bool = False
) -> None:
    if not isinstance(mod, ModuleType) or (not force and _INSTRUMENTED_MODULES.get(id(mod)) is mod):
        return
    _INSTRUMENTED_MODULES[id(mod)] = mod

    mod_file = _safe_fspath_str(getattr(mod, "__file__", None)) or _safe_fspath_str(
        getattr(getattr(mod, "__spec__", None), "origin", None)
    )
    mod_name = getattr(mod, "__name__", "") or ""
    so_tag = (
        posixpath.basename(os.path.realpath(mod_file) if os.path.isfile(mod_file) else mod_file)
        if mod_file.endswith(".so")
        else (parent_so_tag or mod_name)
    )
    if mod_name:
        _MODULE_SO_TAGS[mod_name] = so_tag
        _NON_PORTAL_SELF_TYPES.clear()

    mod_vars = vars(mod)
    if callable(raw_ga := mod_vars.get("__getattr__")) and not getattr(
        raw_ga, "_cbts_native_wrapped", False
    ):

        def _patched_mod_getattr(attr: str, _orig: Callable = raw_ga, _tag: str = so_tag):
            val = _orig(attr)
            portal_tracker.record(f"portal:{_tag}:{attr}")
            return val

        setattr(_patched_mod_getattr, "_cbts_native_wrapped", True)
        _try_setattr(mod, "__getattr__", _patched_mod_getattr)

    is_py_wrapper_mod = mod_file.endswith((".py", ".pyc"))
    for attr_name, obj in list(mod_vars.items()):
        if attr_name.startswith("__"):
            continue
        try:
            if isinstance(obj, ModuleType):
                sub_name = getattr(obj, "__name__", "") or ""
                sub_file = _safe_fspath_str(getattr(obj, "__file__", None))
                if (
                    not sub_file.endswith((".py", ".pyc"))
                    or sub_name.startswith("tensorrt_llm.bindings")
                ) and (
                    (mod_name and sub_name.startswith(f"{mod_name}."))
                    or (mod_file and sub_file == mod_file)
                ):
                    instrument_binding_module(
                        obj, parent_so_tag="" if is_py_wrapper_mod else so_tag
                    )
            elif inspect.isclass(obj):
                _instrument_binding_class(obj, so_tag, attr_name)
            elif type(obj) is FunctionType:
                if not is_py_wrapper_mod:
                    _try_setattr(
                        mod, attr_name, _wrap_callable(obj, f"portal:{so_tag}:{attr_name}")
                    )
            elif callable(obj):
                _register_portal_callable(obj, f"portal:{so_tag}:{attr_name}")
        except Exception:
            if so_tag:
                portal_tracker.add_sticky_portal(f"portal:{so_tag}:<dlopen>")


def _is_immutable_type(cls: type) -> bool:
    return isinstance(f := getattr(cls, "__flags__", 0), int) and bool(
        f & _PY_TPFLAGS_IMMUTABLETYPE
    )


def _set_cls_attr_or_sticky(
    cls: type,
    mname: str,
    val: object,
    sticky: str,
    *,
    bypass_meta: bool = False,
    force_dict: bool = False,
) -> None:
    try:
        if _is_immutable_type(cls):
            raise TypeError("immutable C type")
        if force_dict or (bypass_meta and type(cls) is not type):
            cls_dict = vars(cls)
            if isinstance(cls_dict, dict):
                cls_dict[mname] = val
                return
            for ref in gc.get_referents(cls_dict):
                if type(ref) is dict:
                    ref[mname] = val
                    with contextlib.suppress(Exception):
                        ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))
                    return
            portal_tracker.add_sticky_portal(sticky)
        else:
            setattr(cls, mname, val)
    except TypeError:
        portal_tracker.add_sticky_portal(sticky)
    except Exception:
        pass


def _is_static_prop(cls: type, m: object) -> bool:
    if isinstance(m, _PortalDescriptorProxy):
        return m._is_static
    if "static_property" in type(m).__name__.lower():
        return True
    if (
        type(cls) is not type
        and type(m) not in (GetSetDescriptorType, MemberDescriptorType, property)
        and not callable(m)
        and hasattr(m, "__get__")
        and hasattr(m, "__set__")
    ):
        with contextlib.suppress(Exception):
            return not isinstance(m, cls)
        return True
    return False


def _hook_meta_setattr(mcls: type) -> None:
    if mcls is type or _is_immutable_type(mcls) or getattr(mcls, "_cbts_patched_mset", False):
        return
    orig_mset = mcls.__setattr__
    # Installing a Python `__setattr__` on a C heap metaclass (e.g. `nanobind.nb_type_0`)
    # switches `mcls->tp_setattro` to `slot_tp_setattro`; CPython's `wrap_setattr` then
    # rejects calling the saved C `wrapper_descriptor` (`orig_mset`) with `TypeError`.
    use_type_setattro = (
        not isinstance(orig_mset, FunctionType) and getattr(orig_mset, "__objclass__", None) is mcls
    )

    def _patched_mset(target_cls: type, attr: str, val: object) -> None:
        setter_desc: object = None
        for base in getattr(target_cls, "__mro__", ()):
            try:
                cur = vars(base).get(attr)
            except Exception:
                continue
            if cur is not None:
                if (
                    isinstance(cur, _PortalDescriptorProxy)
                    and cur._is_static
                    and not isinstance(val, _PortalDescriptorProxy)
                ) or (_is_static_prop(base, cur) and type(val) is not type(cur)):
                    setter_desc = cur
                break
        if setter_desc is not None:
            setter_desc.__set__(target_cls, val)  # type: ignore[attr-defined]
            return
        if isinstance(orig_mset, FunctionType):
            orig_mset(target_cls, attr, val)
            return
        if use_type_setattro:
            type.__setattr__(target_cls, attr, val)
            return
        try:
            orig_mset(target_cls, attr, val)
        except TypeError:
            type.__setattr__(target_cls, attr, val)

    with contextlib.suppress(Exception):
        type.__setattr__(mcls, "__setattr__", _patched_mset)
        type.__setattr__(mcls, "_cbts_patched_mset", True)


def _instrument_binding_class(cls: type, so_tag: str, cls_qual: str) -> None:
    if id(cls) in _INSTRUMENTED_OBJS or _is_non_binding_class(cls, so_tag):
        return
    cls_mod = getattr(cls, "__module__", "") or ""
    _INSTRUMENTED_OBJS.add(id(cls))
    _REGISTERED_PORTAL_TYPES[cls] = (so_tag, cls_qual)
    _NON_PORTAL_INSTANCE_TYPES.clear()
    _NON_PORTAL_CLASS_TYPES.clear()
    _NON_PORTAL_SELF_TYPES.clear()
    sticky_dlopen = f"portal:{so_tag}:<dlopen>"

    for mname, raw_member in list(vars(cls).items()):
        if (
            len(mname) >= 3
            and mname[0] == "_"
            and mname[-1] == "_"
            and not (mname.startswith("__") and mname.endswith("__"))
        ):
            continue
        portal_key = f"portal:{so_tag}:{cls_qual}.{mname}"
        try:
            if mname.startswith("__") and mname.endswith("__"):
                if mname in ("__init__", "__call__") and type(raw_member) is FunctionType:
                    _try_setattr(cls, mname, _wrap_callable(raw_member, portal_key))
                elif mname == "__call__" and (
                    callable(raw_member) or hasattr(raw_member, "__get__")
                ):
                    _register_portal_callable(raw_member, portal_key)
                elif (
                    mname in _PICKLE_HOOK_NAMES
                    and id(raw_member) not in _OBJECT_DEFAULT_PICKLE_HOOK_IDS
                    and (callable(raw_member) or hasattr(raw_member, "__get__"))
                ):
                    _set_cls_attr_or_sticky(
                        cls,
                        mname,
                        _wrap_callable(raw_member, portal_key, descr_bind=True),
                        sticky_dlopen,
                    )
                continue

            if inspect.isclass(raw_member):
                sub_mod = getattr(raw_member, "__module__", "") or ""
                if (
                    (not mname.startswith("_") or sub_mod == cls_mod)
                    and not _is_non_binding_class(raw_member, so_tag)
                    and (
                        sub_mod == cls_mod
                        or sub_mod.startswith((f"{cls_mod}.", "tensorrt_llm", "trtllm", "torch"))
                    )
                ):
                    _instrument_binding_class(raw_member, so_tag, f"{cls_qual}.{mname}")
                continue

            if isinstance(raw_member, _PortalDescriptorProxy):
                continue
            if isinstance(raw_member, (staticmethod, classmethod)):
                fn = raw_member.__func__
                if type(fn) is FunctionType:
                    _try_setattr(cls, mname, type(raw_member)(_wrap_callable(fn, portal_key)))
                else:
                    _register_portal_callable(fn, portal_key)
            elif type(raw_member) is property:
                fget = _wrap_callable(raw_member.fget, portal_key) if raw_member.fget else None
                fset = _wrap_callable(raw_member.fset, portal_key) if raw_member.fset else None
                _try_setattr(cls, mname, property(fget, fset, raw_member.fdel, raw_member.__doc__))
            elif _is_static_prop(cls, raw_member):
                if not _is_immutable_type(type(cls)):
                    _hook_meta_setattr(type(cls))
                    _set_cls_attr_or_sticky(
                        cls,
                        mname,
                        _PortalDescriptorProxy(raw_member, portal_key, is_static=True),
                        sticky_dlopen,
                        force_dict=True,
                    )
                else:
                    portal_tracker.add_sticky_portal(sticky_dlopen)
            elif type(raw_member) is FunctionType:
                _try_setattr(cls, mname, _wrap_callable(raw_member, portal_key))
            elif callable(raw_member):
                _register_portal_callable(raw_member, portal_key)
            elif type(raw_member) in (GetSetDescriptorType, MemberDescriptorType) or (
                not mname.startswith("__")
                and hasattr(raw_member, "__get__")
                and hasattr(raw_member, "__set__")
            ):
                _set_cls_attr_or_sticky(
                    cls,
                    mname,
                    _PortalDescriptorProxy(raw_member, portal_key, is_static=False),
                    sticky_dlopen,
                    bypass_meta=True,
                )
        except Exception:
            portal_tracker.add_sticky_portal(sticky_dlopen)


class _PortalDescriptorProxy:
    def __init__(self, desc: object, portal_key: str, *, is_static: bool = False) -> None:
        self._desc, self._pkey, self._is_static = desc, portal_key, is_static
        self.__doc__ = getattr(desc, "__doc__", None)

    def __get__(self, inst: object, owner: Optional[type] = None) -> object:
        if inst is None and not self._is_static:
            return self._desc.__get__(None, owner)  # type: ignore[attr-defined]
        portal_tracker.record(self._pkey)
        return self._desc.__get__(
            inst, owner if owner is not None else (type(inst) if inst is not None else None)
        )  # type: ignore[attr-defined]

    def __set__(self, inst: object, val: object) -> None:
        portal_tracker.record(self._pkey)
        self._desc.__set__(inst, val)  # type: ignore[attr-defined]

    def __delete__(self, inst: object) -> None:
        portal_tracker.record(self._pkey)
        self._desc.__delete__(inst)  # type: ignore[attr-defined]


def _classify_tensor_tree(
    obj: object, depth: int = 0, _tbase: Optional[type] = None, _torch: object = None
) -> tuple[bool, bool, bool]:
    """Return `(has_fake_tensor, has_meta_tensor, has_real_tensor)` up to depth 3."""
    t_cls = type(obj)
    if t_cls.__name__ == "FakeTensor":
        return True, False, False
    if depth == 0:
        _torch = sys.modules.get("torch")
        tb = getattr(_torch, "Tensor", None) if _torch is not None else None
        _tbase = tb if isinstance(tb, type) else None
    if _tbase is not None and isinstance(obj, _tbase):
        try:
            if t_cls.__name__ == "FunctionalTensor":
                to_unw = getattr(getattr(_torch, "_C", None), "_from_functional_tensor", None)
                if callable(to_unw):
                    inner = to_unw(obj)
                    if type(inner).__name__ == "FakeTensor":
                        return True, False, False
                if _is_fake_tensor_mode_active():
                    return True, False, False
            is_meta_desc = getattr(_tbase, "is_meta", None)
            is_m = (
                bool(is_meta_desc.__get__(obj, t_cls))
                if is_meta_desc is not None and hasattr(is_meta_desc, "__get__")
                else bool(getattr(obj, "is_meta", False))
            )
            if is_m:
                return False, True, False
            return False, False, True
        except Exception:
            pass
    if depth >= 3:
        return False, False, False
    items: Iterable[object] = ()
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = obj
    elif isinstance(obj, dict):
        items = (*obj.keys(), *obj.values())
    hf = hm = hr = False
    for x in items:
        cf, cm, cr = _classify_tensor_tree(x, depth + 1, _tbase, _torch)
        hf = hf or cf
        hm = hm or cm
        hr = hr or cr
        if hf:
            break
    return hf, hm, hr


def _is_fake_tensor_mode_active() -> bool:
    if (tc := sys.modules.get("torch._C")) is not None:
        get_dm = getattr(tc, "_get_dispatch_mode", None)
        dm_key = getattr(getattr(tc, "_TorchDispatchModeKey", None), "FAKE", None)
        if get_dm is not None and dm_key is not None:
            with contextlib.suppress(Exception):
                return get_dm(dm_key) is not None
    return False


def patch_torch_ops_module(torch_ops_mod: ModuleType) -> None:
    for cls_name in ("OpOverloadPacket", "OpOverload"):
        if (cls := getattr(torch_ops_mod, cls_name, None)) is None or getattr(
            cls, "_cbts_patched_call", False
        ):
            continue

        def _make_op_wrapper(orig_call):
            def _patched_call(self, /, *args, **kwargs):
                try:
                    raw_qn = (
                        getattr(self, "_qualified_op_name", None)
                        or getattr(self, "_name", None)
                        or getattr(self, "__name__", "")
                    )
                    qname = raw_qn if isinstance(raw_qn, str) else str(raw_qn)
                    cached = _TORCH_OP_KEY_CACHE.get(qname)
                    if cached is None:
                        is_cust = (
                            "::" in qname
                            and qname.split("::", 1)[0] not in _BUILTIN_TORCH_NAMESPACES
                        )
                        cached = (is_cust, f"torch_op:{qname}", f"torch_op_meta:{qname}")
                        if len(_TORCH_OP_KEY_CACHE) < 16384:
                            _TORCH_OP_KEY_CACHE[qname] = cached
                    is_cust, real_key, meta_key = cached
                    if is_cust and not (
                        real_key in portal_tracker._hits
                        and os.getpid() == portal_tracker._owner_pid
                        and not (portal_tracker._forked_child and not portal_tracker._fork_notified)
                    ):
                        sampled_ep = portal_tracker._ctx_epoch
                        hf1, hm1, hr1 = _classify_tensor_tree(args)
                        hf2, hm2, hr2 = (
                            _classify_tensor_tree(kwargs) if kwargs else (False, False, False)
                        )
                        has_fake = hf1 or hf2
                        has_meta = hm1 or hm2
                        has_real = hr1 or hr2
                        if not has_fake and not (_is_fake_tensor_mode_active() and not has_real):
                            portal_tracker.record(
                                meta_key if (has_meta and not has_real) else real_key,
                                expected_epoch=sampled_ep,
                            )
                except Exception:
                    pass
                return orig_call(self, *args, **kwargs)

            return _patched_call

        with contextlib.suppress(Exception):
            cls.__call__ = _make_op_wrapper(cls.__call__)
            setattr(cls, "_cbts_patched_call", True)


def patch_torch_classes_module(torch_classes_mod: ModuleType) -> None:
    ns_cls = getattr(torch_classes_mod, "_ClassNamespace", None)
    for target_cls, skip_ns in (
        (ns_cls, False),
        (getattr(torch_classes_mod, "_Classes", None), True),
    ):
        if target_cls is None or getattr(target_cls, "_cbts_patched_getattr", False):
            continue

        def _patched_getattr(self, attr: str, _orig=target_cls.__getattr__, _skip: bool = skip_ns):
            cls_obj = _orig(self, attr)
            with contextlib.suppress(Exception):
                if (
                    cls_obj is not None
                    and not isinstance(cls_obj, ModuleType)
                    and not (_skip and ns_cls is not None and isinstance(cls_obj, ns_cls))
                ):
                    ns = getattr(self, "name", "torch_classes") or "torch_classes"
                    if inspect.isclass(cls_obj):
                        _instrument_binding_class(cls_obj, "torch_classes", f"{ns}.{attr}")
                    elif callable(cls_obj):
                        _register_portal_callable(
                            cls_obj, f"portal:torch_classes:{ns}.{attr}.__init__"
                        )
            return cls_obj

        with contextlib.suppress(Exception):
            target_cls.__getattr__ = _patched_getattr
            setattr(target_cls, "_cbts_patched_getattr", True)


def patch_ctypes_cdll() -> None:
    if getattr(ctypes.CDLL, "_cbts_patched_getitem", False):
        return

    def _patched_init(
        self: ctypes.CDLL, name, mode: int = ctypes.DEFAULT_MODE, handle=None, *args, **kwargs
    ):
        _ORIG_CDLL_INIT(self, name, mode, handle, *args, **kwargs)
        if getattr(_CDLL_HOOK_BYPASS, "active", False):
            return
        with contextlib.suppress(Exception):
            if (
                not _safe_fspath_str(name)
                or handle is not None
                or (isinstance(mode, int) and (mode & _RTLD_NOLOAD))
            ):
                return
            hval = getattr(self, "_handle", None)
            _, dlinfo_fn, _ = _dl_resolver() if hval else (None, None, None)
            mapped_path = ""
            if dlinfo_fn is not None:
                lm_ptr = ctypes.POINTER(_LinkMap)()
                if (
                    dlinfo_fn(ctypes.c_void_p(hval), _RTLD_DI_LINKMAP, ctypes.byref(lm_ptr)) == 0
                    and lm_ptr
                ):
                    lname, l_addr = (
                        _safe_fspath_str(lm_ptr.contents.l_name),
                        lm_ptr.contents.l_addr or 0,
                    )
                    if lname or l_addr:
                        mapped_path = _verified_file(
                            _lookup_proc_maps_path(base_addr=l_addr) if l_addr else "",
                            lname if (lname and os.path.isabs(lname)) else "",
                        )
            if mapped_path:
                in_torch_load_lib = False
                f = sys._getframe(1)
                for _ in range(4):
                    if f is None:
                        break
                    if f.f_code.co_name == "load_library" and "_ops" in (
                        f.f_code.co_filename or ""
                    ):
                        in_torch_load_lib = True
                        break
                    f = f.f_back
                dl_kind = "<torch_load_library>" if in_torch_load_lib else "<dlopen>"
                if pkey := _ctypes_portal_key(mapped_path, dl_kind):
                    portal_tracker.record(pkey)
            else:
                portal_tracker.note_drain_failure("native_portal_flush_failed")

    def _patched_getitem(self: ctypes.CDLL, name_or_ordinal):
        func_ptr = _ORIG_CDLL_GETITEM(self, name_or_ordinal)
        if (
            not getattr(_CDLL_HOOK_BYPASS, "active", False)
            and isinstance(name_or_ordinal, str)
            and name_or_ordinal
        ):
            with contextlib.suppress(Exception):
                addr = ctypes.cast(func_ptr, ctypes.c_void_p).value
                def_path, _ = _resolve_symbol_mapped_path(addr)
                if def_path:
                    object.__getattribute__(func_ptr, "__dict__")["_cbts_portal_key"] = (
                        _ctypes_portal_key(def_path, name_or_ordinal)
                    )
                elif addr:
                    portal_tracker.note_drain_failure("native_portal_flush_failed")
        return func_ptr

    ctypes.CDLL.__init__ = _patched_init  # type: ignore[method-assign]
    ctypes.CDLL.__getitem__ = _patched_getitem  # type: ignore[method-assign]
    setattr(ctypes.CDLL, "_cbts_patched_getitem", True)


def _maybe_instrument_extension(
    module: object, loader: object = None, *, force: bool = False, sys_key: str = ""
) -> None:
    if not isinstance(module, ModuleType):
        return
    mname = getattr(module, "__name__", "") or sys_key or ""
    if not isinstance(mname, str) or mname == "_cbts_torch_dispatch":
        return
    mfile = _safe_fspath_str(getattr(module, "__file__", None)) or _safe_fspath_str(
        getattr(loader, "path", None)
    )
    if (
        ((loader is not None or mfile.endswith(".so")) and portal_tracker.is_repo_shared_lib(mfile))
        or (loader is not None and mname.startswith(("tensorrt_llm", "trtllm")))
        or (mname.startswith(("tensorrt_llm.", "trtllm.")) and mfile.endswith(".so"))
        or mname.startswith("tensorrt_llm.bindings")
        or sys_key.startswith("tensorrt_llm.bindings")
    ):
        tag = (
            posixpath.basename(os.path.realpath(mfile) if os.path.isfile(mfile) else mfile)
            if mfile.endswith(".so")
            else ""
        )
        instrument_binding_module(module, parent_so_tag=tag, force=force)


def patch_extension_loader() -> None:
    loader_cls = importlib.machinery.ExtensionFileLoader
    if getattr(loader_cls, "_cbts_patched_exec", False):
        return

    def _wrap_loader(orig: Callable, *, force: bool) -> Callable:
        def _hook(self: importlib.machinery.ExtensionFileLoader, arg):
            res = orig(self, arg)
            with contextlib.suppress(Exception):
                _maybe_instrument_extension(arg if force else res, self, force=force)
            return res

        return _hook

    loader_cls.create_module = _wrap_loader(loader_cls.create_module, force=False)  # type: ignore[method-assign]
    loader_cls.exec_module = _wrap_loader(loader_cls.exec_module, force=True)  # type: ignore[method-assign]
    setattr(loader_cls, "_cbts_patched_exec", True)


def try_install_torch_dispatch_probe() -> bool:
    if portal_tracker.torch_probe_ready():
        return True
    if portal_tracker._forked_child:
        return False
    precompiled_so = os.environ.get("CBTS_TORCH_DISPATCH_SO", "").strip()
    if not precompiled_so:
        portal_tracker._torch_dispatch_load_failed = False
        return False
    if not isinstance(sys.modules.get("torch"), ModuleType):
        return False
    priv_dir: Optional[Path] = None
    cur_sig: Optional[tuple[str, int, int, int]] = None
    try:
        so_path = Path(precompiled_so)
        if not os.path.lexists(precompiled_so):
            raise FileNotFoundError(f"dispatcher probe library not found: {precompiled_so}")
        if not _is_trusted_probe_entry(
            so_path.parent, expect_dir=True, allow_root=True
        ) or not _is_trusted_probe_entry(so_path, expect_dir=False, allow_root=True):
            raise PermissionError(f"refusing untrusted dispatcher probe library: {precompiled_so}")
        import atexit as _atexit_mod
        import stat as _st_mod

        fd = os.open(precompiled_so, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            fst = os.fstat(fd)
            if (
                not _st_mod.S_ISREG(fst.st_mode)
                or fst.st_size <= 0
                or fst.st_uid not in (os.getuid(), 0)
                or (fst.st_mode & 0o022) != 0
            ):
                raise PermissionError(
                    f"refusing untrusted dispatcher probe library: {precompiled_so}"
                )
            cur_sig = (precompiled_so, fst.st_dev, fst.st_ino, fst.st_mtime_ns)
            if (
                portal_tracker._torch_dispatch_load_failed
                and portal_tracker._torch_dispatch_failed_sig == cur_sig
            ):
                return False
            priv_dir = Path(tempfile.mkdtemp(prefix=f"cbts-torch-{os.getpid()}-"))
            os.chmod(priv_dir, 0o700)
            priv_so = priv_dir / "_cbts_torch_dispatch.so"
            fd_p = Path(f"/proc/self/fd/{fd}")
            shutil.copyfile(fd_p if fd_p.exists() else so_path, priv_so)
            os.chmod(priv_so, 0o755)
        finally:
            os.close(fd)
        spec = importlib.util.spec_from_file_location("_cbts_torch_dispatch", priv_so)
        if spec is None or spec.loader is None:
            raise ImportError(f"unable to create module spec for {precompiled_so}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        ext.install()
        _atexit_mod.register(shutil.rmtree, priv_dir, True)
        portal_tracker._cpp_dispatch_ext, portal_tracker._cpp_dispatch_installed = ext, True
        portal_tracker._torch_dispatch_load_failed = False
        portal_tracker._torch_dispatch_failed_sig = None
        return True
    except Exception as exc:
        if priv_dir is not None:
            shutil.rmtree(priv_dir, ignore_errors=True)
        if cur_sig is not None:
            portal_tracker._torch_dispatch_failed_sig = cur_sig
        portal_tracker._torch_dispatch_load_failed = True
        if (err_key := (precompiled_so, repr(exc))) not in portal_tracker._reported_dispatch_errors:
            portal_tracker._reported_dispatch_errors.add(err_key)
            with contextlib.suppress(Exception):
                print(
                    f"[cbts] failed to load dispatcher probe {precompiled_so!r}: {exc!r}",
                    file=sys.stderr,
                )
        return False


_SCANNED_MODULE_STATE: dict[object, tuple[int, tuple[str, ...]]] = {}


def scan_loaded_native_modules() -> None:
    try:
        try_install_torch_dispatch_probe()
    except Exception:
        pass
    for mkey, patch_fn in (
        ("torch._ops", patch_torch_ops_module),
        ("torch._classes", patch_torch_classes_module),
    ):
        try:
            if isinstance(mod := sys.modules.get(mkey), ModuleType):
                patch_fn(mod)
        except Exception:
            pass
    cur_roots = portal_tracker._source_roots
    for _mname, mod in list(sys.modules.items()):
        if not isinstance(mod, ModuleType):
            continue
        st_val = (id(mod), cur_roots)
        if _SCANNED_MODULE_STATE.get(_mname) == st_val:
            continue
        _SCANNED_MODULE_STATE[_mname] = st_val
        try:
            _maybe_instrument_extension(mod, sys_key=_mname if isinstance(_mname, str) else "")
        except Exception:
            pass


def install_native_runtime_probes(source_roots: Iterable[str] = ()) -> None:
    global _PROBES_INSTALLED, _TORCH_WATCHER_INSTALLED
    if source_roots:
        portal_tracker.set_source_roots(source_roots)
    if not _TORCH_WATCHER_INSTALLED:
        _TORCH_WATCHER_INSTALLED = True
        sys.meta_path.insert(
            0,
            ImportCompletionWatcher(
                dict.fromkeys(("torch", "torch._ops", "torch._classes"), scan_loaded_native_modules)
            ),
        )
    if not _PROBES_INSTALLED:
        _PROBES_INSTALLED = True
        patch_ctypes_cdll()
        patch_extension_loader()
    scan_loaded_native_modules()


if __name__ == "__main__":
    import argparse

    portal_tracker.disable_cuda_in_process()
    parser = argparse.ArgumentParser(
        description="Prepare CBTS native probes for a worker or package."
    )
    parser.add_argument("source", nargs="?", default="")
    parser.add_argument("--prebuild", type=Path)
    args = parser.parse_args()
    if args.prebuild:
        args.prebuild.mkdir(mode=0o700, parents=True, exist_ok=True)
        _prepare_probes(args.prebuild, [])
    else:
        _prepare_worker_probes(args.source)
