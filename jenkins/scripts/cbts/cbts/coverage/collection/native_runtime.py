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

import contextlib
import ctypes
import gc
import importlib.machinery
import importlib.util
import inspect
import os
import posixpath
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import weakref
from pathlib import Path
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType
from typing import Callable, Iterable, Optional

from cbts.coverage.collection.import_watch import ImportCompletionWatcher

NATIVE_PORTAL_SENTINEL = "<native_portal>"
NATIVE_TOUCH_QUALNAME = "<native>"

_PY_TPFLAGS_IMMUTABLETYPE = 1 << 8
_RTLD_NOLOAD = getattr(os, "RTLD_NOLOAD", 4)
_RTLD_DI_LINKMAP = 2

_ORIG_CDLL_INIT = ctypes.CDLL.__init__
_ORIG_CDLL_GETITEM = ctypes.CDLL.__getitem__
_CDLL_HOOK_BYPASS = threading.local()

_BUNDLED_EXTERNAL_LIB_SEGMENTS: tuple[str, ...] = (
    "/tensorrt_llm/libs/ucx/",
    "/tensorrt_llm/libs/nixl/",
    "/tensorrt_llm/libs/nvshmem/",
)
_BUILTIN_TORCH_NAMESPACES: frozenset[str] = frozenset(
    "aten prim prims profiler inductor quantized c10d c10d_functional torchvision torchaudio _c10d_functional".split()
)
_STDLIB_NON_BINDING_CLASS_MODULES = frozenset(
    "builtins enum typing types abc collections collections.abc".split()
)
_PICKLE_HOOK_NAMES = frozenset("__getstate__ __setstate__ __reduce__ __reduce_ex__".split())
_OBJECT_DEFAULT_PICKLE_HOOKS = frozenset(
    h for n in _PICKLE_HOOK_NAMES if (h := getattr(object, n, None)) is not None
)

TORCH_DISPATCH_EXT_CPP = r"""
#include <ATen/record_function.h>
#include <torch/extension.h>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_set>

namespace {
std::mutex g_cbts_mu;
std::unordered_set<std::string> g_cbts_ops;
at::CallbackHandle g_handle = 0;
pid_t g_cbts_owner_pid = 0;

bool is_custom_op(const char* name) {
    if (!name) return false;
    const char* sep = std::strstr(name, "::");
    if (!sep) return false;
    std::string ns(name, static_cast<size_t>(sep - name));
    return ns != "aten" && ns != "prim" && ns != "prims" && ns != "profiler" && ns != "c10d";
}

void install_cbts_callback() {
    pid_t cur_pid = getpid();
    if (g_handle != 0 && g_cbts_owner_pid == cur_pid) return;
    g_cbts_owner_pid = cur_pid;
    if (g_handle != 0) return;
    g_handle = at::addGlobalCallback(
        at::RecordFunctionCallback(
            [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {
                if (getpid() != g_cbts_owner_pid) return nullptr;
                const char* nm = fn.name();
                if (is_custom_op(nm)) {
                    std::lock_guard<std::mutex> lk(g_cbts_mu);
                    g_cbts_ops.emplace(nm);
                }
                return nullptr;
            },
            [](const at::RecordFunction&, at::ObserverContext*) {}
        ).scopes({at::RecordScope::FUNCTION})
    );
}

pybind11::list drain_cbts_ops() {
    if (getpid() != g_cbts_owner_pid) return pybind11::list();
    std::lock_guard<std::mutex> lk(g_cbts_mu);
    pybind11::list out;
    for (const auto& op_name : g_cbts_ops) out.append(pybind11::str(op_name));
    g_cbts_ops.clear();
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("install", &install_cbts_callback);
    m.def("drain", &drain_cbts_ops);
}
"""


def _safe_fspath_str(raw: object) -> str:
    if raw is None:
        return ""
    if isinstance(raw, os.PathLike):
        try:
            raw = os.fspath(raw)
        except Exception:
            return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="surrogateescape")
    return raw if isinstance(raw, str) else ""


class _LinkMap(ctypes.Structure):
    _fields_ = [("l_addr", ctypes.c_void_p), ("l_name", ctypes.c_char_p)]


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


_DL_FUNCS_LOCK = threading.Lock()
_DL_FUNCS_RESOLVED = False
_RAW_PROC_HANDLE: Optional[ctypes.CDLL] = None
_DLINFO_FN: Optional[Callable[..., int]] = None
_DLADDR_FN: Optional[Callable[..., int]] = None


def _with_cdll_bypass(fn: Callable, *args):
    prev = getattr(_CDLL_HOOK_BYPASS, "active", False)
    _CDLL_HOOK_BYPASS.active = True
    try:
        return fn(*args)
    finally:
        _CDLL_HOOK_BYPASS.active = prev


def _open_raw_cdll(name: Optional[str], mode: int = ctypes.DEFAULT_MODE) -> ctypes.CDLL:
    def _init() -> ctypes.CDLL:
        inst = object.__new__(ctypes.CDLL)
        _ORIG_CDLL_INIT(inst, name, mode)
        return inst

    return _with_cdll_bypass(_init)


def _raw_cdll_sym(handle: ctypes.CDLL, sym_name: str):
    return _with_cdll_bypass(_ORIG_CDLL_GETITEM, handle, sym_name)


def _ensure_dl_resolver_funcs() -> Optional[ctypes.CDLL]:
    global _DL_FUNCS_RESOLVED, _RAW_PROC_HANDLE, _DLINFO_FN, _DLADDR_FN
    if _DL_FUNCS_RESOLVED:
        return _RAW_PROC_HANDLE
    with _DL_FUNCS_LOCK:
        if not _DL_FUNCS_RESOLVED:
            with contextlib.suppress(Exception):
                raw = _open_raw_cdll(None)
                _RAW_PROC_HANDLE = raw
                with contextlib.suppress(Exception):
                    fn_info = _raw_cdll_sym(raw, "dlinfo")
                    fn_info.argtypes, fn_info.restype = (
                        [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p],
                        ctypes.c_int,
                    )
                    _DLINFO_FN = fn_info
                with contextlib.suppress(Exception):
                    fn_addr = _raw_cdll_sym(raw, "dladdr")
                    fn_addr.argtypes, fn_addr.restype = (
                        [ctypes.c_void_p, ctypes.POINTER(_DlInfo)],
                        ctypes.c_int,
                    )
                    _DLADDR_FN = fn_addr
            _DL_FUNCS_RESOLVED = True
        return _RAW_PROC_HANDLE


def _lookup_proc_maps_path(
    *, contain_addr: Optional[int] = None, base_addr: Optional[int] = None
) -> str:
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps_fh:
            for line in maps_fh:
                parts = line.split(None, 5)
                if len(parts) < 6 or not (raw_path := parts[5].strip()) or raw_path.startswith("["):
                    continue
                raw_path = raw_path.removesuffix(" (deleted)")
                start_s, sep, end_s = parts[0].partition("-")
                if not sep:
                    continue
                start, end = int(start_s, 16), int(end_s, 16)
                if (contain_addr is not None and start <= contain_addr < end) or (
                    base_addr is not None and start == base_addr
                ):
                    return os.path.realpath(raw_path)
    except Exception:
        return ""
    return ""


def _resolve_handle_mapped_path(handle_val: Optional[int]) -> str:
    if not handle_val:
        return ""
    _ensure_dl_resolver_funcs()
    if _DLINFO_FN is None:
        return ""
    try:
        lm_ptr = ctypes.POINTER(_LinkMap)()
        if _DLINFO_FN(
            ctypes.c_void_p(handle_val), _RTLD_DI_LINKMAP, ctypes.byref(lm_ptr)
        ) != 0 or not bool(lm_ptr):
            return ""
        raw_name, l_addr = lm_ptr.contents.l_name, lm_ptr.contents.l_addr or 0
        lname = raw_name.decode("utf-8", errors="surrogateescape") if raw_name else ""
        if not lname:
            return ""
        if (
            l_addr
            and (mapped := _lookup_proc_maps_path(base_addr=l_addr))
            and os.path.isfile(mapped)
        ):
            return mapped
        return os.path.realpath(lname) if os.path.isfile(lname) else ""
    except Exception:
        return ""


def _resolve_symbol_mapped_path(func_addr: Optional[int]) -> tuple[str, str]:
    if not func_addr:
        return "", ""
    _ensure_dl_resolver_funcs()
    sname, fname, fbase = "", "", 0
    if _DLADDR_FN is not None:
        with contextlib.suppress(Exception):
            info = _DlInfo()
            if _DLADDR_FN(ctypes.c_void_p(func_addr), ctypes.byref(info)) != 0:
                sname = (
                    info.dli_sname.decode("utf-8", errors="surrogateescape")
                    if info.dli_sname
                    else ""
                )
                fname = (
                    info.dli_fname.decode("utf-8", errors="surrogateescape")
                    if info.dli_fname
                    else ""
                )
                fbase = info.dli_fbase or 0
    mapped = _lookup_proc_maps_path(contain_addr=func_addr) or (
        _lookup_proc_maps_path(base_addr=fbase) if fbase else ""
    )
    if mapped and os.path.isfile(mapped):
        return mapped, sname
    return (
        (os.path.realpath(fname), sname)
        if fname and os.path.isabs(fname) and os.path.isfile(fname)
        else ("", sname)
    )


def _atomic_compile_shared(cmd_builder: Callable[[Path], list[str]], out_so: str | Path) -> Path:
    out_path = Path(out_so)
    existed = out_path.parent.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not existed:
        with contextlib.suppress(OSError):
            os.chmod(out_path.parent, 0o1777)
    tmp_so = out_path.with_name(f".tmp-{out_path.name}.{os.getpid()}.{threading.get_ident()}")
    try:
        subprocess.run(cmd_builder(tmp_so), check=True)
        with contextlib.suppress(OSError):
            os.chmod(tmp_so, 0o755)
        os.replace(tmp_so, out_path)
    finally:
        with contextlib.suppress(OSError):
            tmp_so.unlink(missing_ok=True)
    return out_path


def build_cuda_preload_hook(out_so: str | Path) -> Path:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        raise RuntimeError(
            "Cannot build libcbts_cuda_hook.so: no C compiler (`gcc`, `cc`, or `clang`) found on PATH"
        )
    c_src = str(Path(__file__).with_name("cbts_cuda_hook.c"))
    return _atomic_compile_shared(
        lambda tmp: [
            cc,
            "-std=c11",
            "-O2",
            "-shared",
            "-fPIC",
            c_src,
            "-o",
            str(tmp),
            "-ldl",
            "-lpthread",
        ],
        out_so,
    )


def build_torch_dispatch_hook(out_so: str | Path) -> Path:
    cxx = (
        os.environ.get("CXX")
        or shutil.which("g++")
        or shutil.which("c++")
        or shutil.which("clang++")
    )
    if not cxx:
        raise RuntimeError(
            "Cannot build _cbts_torch_dispatch.so: no C++ compiler (`g++`, `c++`, or `clang++`) found"
        )
    import torch
    from torch.utils import cpp_extension

    py_inc = sysconfig.get_paths().get("include") or ""
    inc_flags = [f"-I{p}" for p in cpp_extension.include_paths() if p] + (
        [f"-I{py_inc}"] if py_inc else []
    )
    lib_flags = [
        flag
        for lp in cpp_extension.library_paths()
        if lp
        for flag in (f"-L{lp}", f"-Wl,-rpath,{lp}")
    ]
    cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
    with tempfile.TemporaryDirectory(prefix="cbts_torch_ext_") as tmpdir:
        cpp_file = Path(tmpdir) / "cbts_torch_dispatch.cpp"
        cpp_file.write_text(TORCH_DISPATCH_EXT_CPP, encoding="utf-8")
        return _atomic_compile_shared(
            lambda tmp: [
                cxx,
                "-std=c++20",
                "-O2",
                "-shared",
                "-fPIC",
                f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
                "-DTORCH_EXTENSION_NAME=_cbts_torch_dispatch",
                *inc_flags,
                str(cpp_file),
                *lib_flags,
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_python",
                "-lc10",
                "-o",
                str(tmp),
            ],
            out_so,
        )


_CUDA_HOOK_SPECS: tuple[tuple[str, str, list[type], Optional[type]], ...] = (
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
)


class NativePortalTracker:
    """Per-process thread-safe collector for native portal and CUDA kernel hits."""

    def __init__(self, source_roots: Iterable[str] = ()) -> None:
        self._owner_pid = os.getpid()
        self._forked_child = False
        self._lock = threading.Lock()
        self._hits: set[str] = set()
        self._sticky_portals: set[str] = set()
        self._latched_drain_failures: set[str] = set()
        self._source_roots: tuple[str, ...] = tuple(
            os.path.realpath(r).rstrip("/") + "/" for r in source_roots if r
        )
        self._cuda_disabled_in_proc = False
        self._cuda_resolved = False
        self._cpp_dispatch_ext: Optional[ModuleType] = None
        self._cpp_dispatch_installed = False
        self._clear_cuda_fns()

    def _clear_cuda_fns(self) -> None:
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def _check_fork(self) -> None:
        cur_pid = os.getpid()
        if cur_pid != self._owner_pid:
            self._owner_pid = cur_pid
            self._forked_child = True
            self._lock = threading.Lock()
            self._hits = set()
            self._latched_drain_failures = set()
            self._clear_cuda_fns()
            self._cpp_dispatch_ext = None
            self._cpp_dispatch_installed = False

    def reset_after_fork(self) -> None:
        self._check_fork()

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
        if any(seg in norm for seg in _BUNDLED_EXTERNAL_LIB_SEGMENTS):
            return False
        return (
            real.startswith(self._source_roots)
            if self._source_roots
            else ("/tensorrt_llm/" in norm or "/tensorrt_llm_" in norm)
        )

    def _locked_add(self, attr: str, val: object) -> None:
        if isinstance(val, str) and val:
            self._check_fork()
            with self._lock:
                getattr(self, attr).add(val)

    def _locked_copy(self, attr: str) -> set[str]:
        self._check_fork()
        if not (target := getattr(self, attr)):
            return set()
        with self._lock:
            return set(target)

    def record(self, portal_key: str) -> None:
        self._locked_add("_hits", portal_key)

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
        self._forked_child = False
        self._cuda_disabled_in_proc = False
        for attr, sym_name, argtypes, restype in _CUDA_HOOK_SPECS:
            try:
                fn = _raw_cdll_sym(handle, sym_name)
            except Exception:
                fn = getattr(handle, sym_name, None)
            if fn is not None:
                fn.argtypes, fn.restype = argtypes, restype
                setattr(self, attr, fn)
                if attr == "_cuda_drain_fn":
                    self._cuda_resolved = True

    def _resolve_cuda_drain(self) -> None:
        if self._cuda_resolved or self._forked_child or self._cuda_disabled_in_proc:
            return
        self._cuda_resolved = True
        with contextlib.suppress(Exception):
            self.bind_cuda_hook_lib(_ensure_dl_resolver_funcs() or _open_raw_cdll(None))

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
            not self._forked_child
            and self._cpp_dispatch_installed
            and self._cpp_dispatch_ext is not None
        )

    def disable_cuda_in_process(self) -> None:
        self._check_fork()
        self._resolve_cuda_drain()
        if self._cuda_disable_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_disable_fn()
        elif self._cuda_drain_fn is not None:
            with contextlib.suppress(Exception):
                buf = ctypes.create_string_buffer(65536)
                for _ in range(16):
                    if not self._cuda_drain_fn(buf, 65536):
                        break
            if self._cuda_overflow_fn is not None:
                with contextlib.suppress(Exception):
                    self._cuda_overflow_fn()
        self._cuda_disabled_in_proc = True
        self._clear_cuda_fns()

    def drain_with_status(self) -> tuple[set[str], bool]:
        """Atomically drain portal/CUDA hits and return `(hits, had_overflow_taint)`."""
        self._check_fork()
        with self._lock:
            out = set(self._hits)
            self._hits.clear()
        if self._forked_child:
            return out, False

        self._resolve_cuda_drain()
        had_overflow = False
        if self._cuda_drain_fn is not None:
            try:
                cap = 262144
                buf = ctypes.create_string_buffer(cap)
                for _ in range(256):
                    if not (nbytes := self._cuda_drain_fn(buf, cap)):
                        break
                    out.update(
                        ln
                        for ln in buf.raw[:nbytes].decode("utf-8", errors="ignore").splitlines()
                        if ln
                    )
                else:
                    had_overflow = True
            except Exception:
                self.note_drain_failure("native_cuda_drain_failed")

        if self._cuda_overflow_fn is not None or self._cuda_loss_fn is not None:
            try:
                if (self._cuda_overflow_fn is not None and self._cuda_overflow_fn() != 0) or (
                    self._cuda_loss_fn is not None and self._cuda_loss_fn() != 0
                ):
                    had_overflow = True
            except Exception:
                self.note_drain_failure("native_cuda_overflow_read_failed")

        if self._cpp_dispatch_ext is not None:
            try:
                out.update(f"torch_op:{op}" for op in self._cpp_dispatch_ext.drain() if op)
            except Exception:
                self.note_drain_failure("native_torch_dispatch_drain_failed")
        return out, had_overflow

    def drain(self) -> set[str]:
        hits, _ = self.drain_with_status()
        return hits


def disable_cuda_hook_in_process() -> None:
    portal_tracker.disable_cuda_in_process()


portal_tracker = NativePortalTracker()
_INSTRUMENTED_MODULES: weakref.WeakValueDictionary[int, ModuleType] = weakref.WeakValueDictionary()
_INSTRUMENTED_OBJS: set[int] = set()
_REGISTERED_PORTAL_TYPES: dict[type, tuple[str, str]] = {}
_REGISTERED_PORTAL_CALLABLES: dict[int, tuple[object, str]] = {}
_REGISTERED_TORCH_SCRIPT_CLASSES: dict[int, tuple[weakref.ReferenceType[object], str]] = {}
_MODULE_SO_TAGS: dict[str, str] = {}
_PROBES_INSTALLED = False
_TORCH_WATCHER_INSTALLED = False


def _register_portal_callable(obj: object, portal_key: str) -> None:
    if obj is not None and isinstance(portal_key, str) and portal_key:
        _REGISTERED_PORTAL_CALLABLES[id(obj)] = (obj, portal_key)
        if (inner := getattr(obj, "__func__", None)) is not None:
            _REGISTERED_PORTAL_CALLABLES[id(inner)] = (inner, portal_key)


def _register_torch_script_class(proxy: object, portal_key: str) -> None:
    if proxy is None or not portal_key:
        return
    obj_id = id(proxy)
    try:
        ref = weakref.ref(
            proxy, lambda _dead, _oid=obj_id: _REGISTERED_TORCH_SCRIPT_CLASSES.pop(_oid, None)
        )
    except TypeError:
        _register_portal_callable(proxy, portal_key)
        return
    _REGISTERED_TORCH_SCRIPT_CLASSES[obj_id] = (ref, portal_key)


def _lookup_portal_type(cls: Optional[type]) -> Optional[tuple[str, str]]:
    if cls is None:
        return None
    if (direct := _REGISTERED_PORTAL_TYPES.get(cls)) is not None:
        return direct
    return next(
        (
            hit
            for b in getattr(cls, "__mro__", ())[1:]
            if (hit := _REGISTERED_PORTAL_TYPES.get(b)) is not None
        ),
        None,
    )


def _resolve_bound_method_owner(cls: type, mname: str) -> Optional[tuple[str, str]]:
    if not mname:
        return _REGISTERED_PORTAL_TYPES.get(cls)
    for base in getattr(cls, "__mro__", ()):
        with contextlib.suppress(Exception):
            if mname in vars(base):
                return _REGISTERED_PORTAL_TYPES.get(base)
    return None


def _extract_torch_script_type_qual(obj: object) -> str:
    if not callable(type_fn := getattr(obj, "_type", None)):
        return ""
    tobj = type_fn()
    qname = qfn() if callable(qfn := getattr(tobj, "qualified_name", None)) else ""
    if isinstance(qname, str) and qname:
        for prefix in ("__torch__.torch.classes.", "torch.classes."):
            if qname.startswith(prefix):
                return qname[len(prefix) :]
        return qname.lstrip(".")
    nval = nfn() if callable(nfn := getattr(tobj, "name", None)) else ""
    return nval if isinstance(nval, str) else ""


def _record_callable_hit(target: object) -> bool:
    if (reg := _REGISTERED_PORTAL_CALLABLES.get(id(target))) is not None and reg[0] is target:
        portal_tracker.record(reg[1])
        return True
    return False


def _record_script_method(owner: object, mname: object) -> bool:
    owner_qual = _extract_torch_script_type_qual(owner)
    if owner_qual and isinstance(mname, str) and mname:
        portal_tracker.record(f"portal:torch_classes:{owner_qual}.{mname}")
        return True
    return False


def record_c_call_event(fn: object, arg0: object) -> None:
    """Record C-extension callable/constructor/method/ctypes invocations from `sys.monitoring` `CALL`."""
    fn_type = type(fn)
    if fn_type is FunctionType:
        return
    with contextlib.suppress(Exception):
        if getattr(fn_type, "__module__", "") == "unittest.mock":
            return

        if isinstance(fn, ctypes._CFuncPtr):
            fn_dict = object.__getattribute__(fn, "__dict__")
            if (ct_key := fn_dict.get("_cbts_portal_key")) is None:
                def_path, def_sym = _resolve_symbol_mapped_path(
                    ctypes.cast(fn, ctypes.c_void_p).value
                )
                ct_key = (
                    f"portal:{os.path.basename(def_path)}:{def_sym or getattr(fn, '__name__', '') or '<dlopen>'}"
                    if def_path and portal_tracker.is_repo_shared_lib(def_path)
                    else ""
                )
                with contextlib.suppress(Exception):
                    fn_dict["_cbts_portal_key"] = ct_key
            if isinstance(ct_key, str) and ct_key:
                portal_tracker.record(ct_key)
            return

        if (sc_entry := _REGISTERED_TORCH_SCRIPT_CLASSES.get(id(fn))) is not None:
            if sc_entry[0]() is fn:
                portal_tracker.record(sc_entry[1])
                return
            _REGISTERED_TORCH_SCRIPT_CLASSES.pop(id(fn), None)

        if (getattr(fn_type, "__name__", "") == "ScriptMethod" or hasattr(fn, "raw_owner")) and (
            raw_owner := getattr(fn, "raw_owner", None)
        ) is not None:
            if _record_script_method(
                raw_owner, getattr(fn, "name", None) or getattr(fn, "__name__", "")
            ):
                return

        if _record_callable_hit(fn) or (
            (inner_fn := getattr(fn, "__func__", None)) is not None
            and _record_callable_hit(inner_fn)
        ):
            return

        if isinstance(fn, type):
            if (reg := _lookup_portal_type(fn)) is not None:
                portal_tracker.record(f"portal:{reg[0]}:{reg[1]}.__init__")
                return
            fmod = getattr(fn, "__module__", "") or ""
            if fmod in _MODULE_SO_TAGS or fmod.startswith(("tensorrt_llm", "torch.classes")):
                if qn := (getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")):
                    portal_tracker.record(f"portal:{_MODULE_SO_TAGS.get(fmod, fmod)}:{qn}.__init__")
                return

        if _lookup_portal_type(fn_type) is not None:
            for base in getattr(fn_type, "__mro__", ()):
                if "__call__" in vars(base):
                    _record_callable_hit(vars(base)["__call__"])
                    break
            return

        self_obj = getattr(fn, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, ModuleType):
            if (
                getattr(type(self_obj), "__name__", "") == "ScriptObject"
                or hasattr(self_obj, "_type")
            ) and _record_script_method(self_obj, getattr(fn, "__name__", "")):
                return
            s_cls = self_obj if isinstance(self_obj, type) else type(self_obj)
            mname = getattr(fn, "__name__", "")
            if (
                reg := _resolve_bound_method_owner(s_cls, mname if isinstance(mname, str) else "")
            ) is not None:
                portal_tracker.record(
                    f"portal:{reg[0]}:{reg[1]}.{mname}" if mname else f"portal:{reg[0]}:{reg[1]}"
                )
            return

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
            return

        fmod = getattr(fn, "__module__", "") or (
            getattr(self_obj, "__name__", "") if isinstance(self_obj, ModuleType) else ""
        )
        if isinstance(fmod, str) and (fmod in _MODULE_SO_TAGS or fmod.startswith("tensorrt_llm")):
            if (
                isinstance(
                    qn := (getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")), str
                )
                and qn
            ):
                portal_tracker.record(f"portal:{_MODULE_SO_TAGS.get(fmod, fmod)}:{qn}")


def _finish_wrapper(wrapper: Callable, orig: object) -> Callable:
    with contextlib.suppress(Exception):
        wrapper.__name__ = getattr(orig, "__name__", wrapper.__name__)
        wrapper.__qualname__ = getattr(orig, "__qualname__", wrapper.__qualname__)
        wrapper.__doc__ = getattr(orig, "__doc__", None)
    setattr(wrapper, "_cbts_native_wrapped", True)
    return wrapper


def _wrap_callable(fn: Callable, portal_key: str) -> Callable:
    if getattr(fn, "_cbts_native_wrapped", False):
        return fn

    def _wrapper(*args, **kwargs):
        with contextlib.suppress(Exception):
            portal_tracker.record(portal_key)
        return fn(*args, **kwargs)

    return _finish_wrapper(_wrapper, fn)


def _wrap_pickle_hook(raw_member: object, portal_key: str) -> Callable:
    if getattr(raw_member, "_cbts_native_wrapped", False):
        return raw_member  # type: ignore[return-value]
    descr_get = getattr(raw_member, "__get__", None)

    def _hook_wrapper(self, /, *args, **kwargs):
        with contextlib.suppress(Exception):
            portal_tracker.record(portal_key)
        return (
            descr_get(self, type(self))(*args, **kwargs)
            if descr_get is not None
            else raw_member(self, *args, **kwargs)
        )  # type: ignore[operator]

    return _finish_wrapper(_hook_wrapper, raw_member)


def instrument_binding_module(mod: ModuleType, *, parent_so_tag: str = "") -> None:
    if not isinstance(mod, ModuleType) or _INSTRUMENTED_MODULES.get(id(mod)) is mod:
        return
    _INSTRUMENTED_MODULES[id(mod)] = mod

    mod_file = _safe_fspath_str(getattr(mod, "__file__", None))
    mod_name = getattr(mod, "__name__", "") or ""
    so_tag = (
        posixpath.basename(os.path.realpath(mod_file) if os.path.isfile(mod_file) else mod_file)
        if mod_file.endswith(".so")
        else (parent_so_tag or mod_name)
    )
    if mod_name:
        _MODULE_SO_TAGS[mod_name] = so_tag

    mod_vars = vars(mod)
    if callable(raw_mod_getattr := mod_vars.get("__getattr__")) and not getattr(
        raw_mod_getattr, "_cbts_native_wrapped", False
    ):

        def _make_mod_getattr(orig_ga: Callable, tag: str):
            def _patched_mod_getattr(attr: str):
                val = orig_ga(attr)
                with contextlib.suppress(Exception):
                    portal_tracker.record(f"portal:{tag}:{attr}")
                return val

            setattr(_patched_mod_getattr, "_cbts_native_wrapped", True)
            return _patched_mod_getattr

        with contextlib.suppress(Exception):
            setattr(mod, "__getattr__", _make_mod_getattr(raw_mod_getattr, so_tag))

    for attr_name, obj in list(mod_vars.items()):
        if attr_name.startswith("__"):
            continue
        if isinstance(obj, ModuleType):
            sub_name = getattr(obj, "__name__", "") or ""
            sub_file = _safe_fspath_str(getattr(obj, "__file__", None))
            if (mod_name and sub_name.startswith(f"{mod_name}.")) or (
                mod_file and sub_file == mod_file
            ):
                instrument_binding_module(obj, parent_so_tag=so_tag)
        elif inspect.isclass(obj):
            _instrument_binding_class(obj, so_tag, attr_name)
        elif type(obj) is FunctionType:
            with contextlib.suppress(Exception):
                setattr(mod, attr_name, _wrap_callable(obj, f"portal:{so_tag}:{attr_name}"))
        elif callable(obj):
            _register_portal_callable(obj, f"portal:{so_tag}:{attr_name}")


def _is_immutable_type(cls: type) -> bool:
    return bool(
        isinstance(flags := getattr(cls, "__flags__", 0), int)
        and (flags & _PY_TPFLAGS_IMMUTABLETYPE)
    )


def _ensure_metaclass_static_setattr_hook(mcls: type) -> None:
    if mcls is type or _is_immutable_type(mcls) or getattr(mcls, "_cbts_patched_mset", False):
        return
    orig_mset = mcls.__setattr__

    def _patched_meta_setattr(target_cls: type, attr: str, val: object) -> None:
        for base in getattr(target_cls, "__mro__", ()):
            with contextlib.suppress(Exception):
                if (cur := vars(base).get(attr)) is not None:
                    if (
                        isinstance(cur, _PortalDescriptorProxy)
                        and cur._is_static
                        and not isinstance(val, _PortalDescriptorProxy)
                    ):
                        cur.__set__(target_cls, val)
                        return
                    break
        orig_mset(target_cls, attr, val)

    with contextlib.suppress(Exception):
        type.__setattr__(mcls, "__setattr__", _patched_meta_setattr)
        type.__setattr__(mcls, "_cbts_patched_mset", True)


def _inject_class_dict_without_metaclass_setter(cls: type, mname: str, proxy: object) -> bool:
    if _is_immutable_type(cls):
        return False
    cls_dict_proxy = vars(cls)
    if isinstance(cls_dict_proxy, dict):
        cls_dict_proxy[mname] = proxy
        return True
    for ref_obj in gc.get_referents(cls_dict_proxy):
        if type(ref_obj) is dict:
            ref_obj[mname] = proxy
            with contextlib.suppress(Exception):
                ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))
            return True
    return False


def _is_static_property_descriptor(cls: type, raw_member: object) -> bool:
    if isinstance(raw_member, _PortalDescriptorProxy):
        return raw_member._is_static
    if "static_property" in type(raw_member).__name__.lower():
        return True
    if (
        type(cls) is not type
        and type(raw_member) not in (GetSetDescriptorType, MemberDescriptorType, property)
        and not callable(raw_member)
        and hasattr(raw_member, "__get__")
        and hasattr(raw_member, "__set__")
    ):
        with contextlib.suppress(Exception):
            if isinstance(raw_member, cls):
                return False
        return True
    return False


def _set_cls_attr_or_sticky(
    cls: type, mname: str, val: object, sticky_dlopen: str, *, bypass_meta: bool = False
) -> None:
    try:
        if _is_immutable_type(cls):
            raise TypeError("immutable C type")
        if bypass_meta and type(cls) is not type:
            if not _inject_class_dict_without_metaclass_setter(cls, mname, val):
                portal_tracker.add_sticky_portal(sticky_dlopen)
        else:
            setattr(cls, mname, val)
    except TypeError:
        portal_tracker.add_sticky_portal(sticky_dlopen)
    except Exception:
        pass


def _instrument_binding_class(cls: type, so_tag: str, cls_qual: str) -> None:
    cls_mod = getattr(cls, "__module__", "") or ""
    if (
        cls is object
        or cls is type
        or cls_mod in _STDLIB_NON_BINDING_CLASS_MODULES
        or id(cls) in _INSTRUMENTED_OBJS
    ):
        return
    _INSTRUMENTED_OBJS.add(id(cls))
    _REGISTERED_PORTAL_TYPES[cls] = (so_tag, cls_qual)
    sticky_dlopen = f"portal:{so_tag}:<dlopen>"

    for mname, raw_member in list(vars(cls).items()):
        portal_key = f"portal:{so_tag}:{cls_qual}.{mname}"
        if mname.startswith("__") and mname.endswith("__"):
            if mname in ("__init__", "__call__") and type(raw_member) is FunctionType:
                with contextlib.suppress(Exception):
                    setattr(cls, mname, _wrap_callable(raw_member, portal_key))
            elif mname == "__call__" and callable(raw_member):
                _register_portal_callable(raw_member, portal_key)
            elif (
                mname in _PICKLE_HOOK_NAMES
                and raw_member not in _OBJECT_DEFAULT_PICKLE_HOOKS
                and (callable(raw_member) or hasattr(raw_member, "__get__"))
            ):
                _set_cls_attr_or_sticky(
                    cls, mname, _wrap_pickle_hook(raw_member, portal_key), sticky_dlopen
                )
            continue

        if inspect.isclass(raw_member):
            sub_mod = getattr(raw_member, "__module__", "") or ""
            if (
                (not mname.startswith("_") or sub_mod == cls_mod)
                and sub_mod not in _STDLIB_NON_BINDING_CLASS_MODULES
                and (
                    sub_mod == cls_mod
                    or sub_mod.startswith((f"{cls_mod}.", "tensorrt_llm", "torch.classes"))
                )
            ):
                _instrument_binding_class(raw_member, so_tag, f"{cls_qual}.{mname}")
            continue

        if isinstance(raw_member, _PortalDescriptorProxy):
            continue
        if isinstance(raw_member, (staticmethod, classmethod)):
            fn = raw_member.__func__
            if type(fn) is FunctionType:
                with contextlib.suppress(Exception):
                    setattr(cls, mname, type(raw_member)(_wrap_callable(fn, portal_key)))
            else:
                _register_portal_callable(fn, portal_key)
        elif type(raw_member) is property:
            fget = _wrap_callable(raw_member.fget, portal_key) if raw_member.fget else None
            fset = _wrap_callable(raw_member.fset, portal_key) if raw_member.fset else None
            with contextlib.suppress(Exception):
                setattr(cls, mname, property(fget, fset, raw_member.fdel, raw_member.__doc__))
        elif _is_static_property_descriptor(cls, raw_member):
            _ensure_metaclass_static_setattr_hook(type(cls))
            if not _inject_class_dict_without_metaclass_setter(
                cls, mname, _PortalDescriptorProxy(raw_member, portal_key, is_static=True)
            ):
                portal_tracker.add_sticky_portal(sticky_dlopen)
        elif type(raw_member) is FunctionType:
            with contextlib.suppress(Exception):
                setattr(cls, mname, _wrap_callable(raw_member, portal_key))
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


class _PortalDescriptorProxy:
    def __init__(self, desc: object, portal_key: str, *, is_static: bool = False) -> None:
        self._desc, self._pkey, self._is_static = desc, portal_key, is_static
        self.__doc__ = getattr(desc, "__doc__", None)

    def __get__(self, inst: object, owner: Optional[type] = None) -> object:
        if inst is None and not self._is_static:
            return self._desc.__get__(None, owner)  # type: ignore[attr-defined]
        with contextlib.suppress(Exception):
            portal_tracker.record(self._pkey)
        return self._desc.__get__(
            inst, owner if owner is not None else (type(inst) if inst is not None else None)
        )  # type: ignore[attr-defined]

    def __set__(self, inst: object, val: object) -> None:
        with contextlib.suppress(Exception):
            portal_tracker.record(self._pkey)
        self._desc.__set__(inst, val)  # type: ignore[attr-defined]

    def __delete__(self, inst: object) -> None:
        with contextlib.suppress(Exception):
            portal_tracker.record(self._pkey)
        self._desc.__delete__(inst)  # type: ignore[attr-defined]


def patch_torch_ops_module(torch_ops_mod: ModuleType) -> None:
    for cls_name in ("OpOverloadPacket", "OpOverload"):
        if (cls := getattr(torch_ops_mod, cls_name, None)) is None or getattr(
            cls, "_cbts_patched_call", False
        ):
            continue
        orig_call = cls.__call__

        def _make_patched(orig):
            def _patched_call(self, /, *args, **kwargs):
                with contextlib.suppress(Exception):
                    qname = getattr(self, "_qualified_op_name", None) or str(
                        getattr(self, "_name", "") or getattr(self, "__name__", "")
                    )
                    if "::" in qname and qname.split("::", 1)[0] not in _BUILTIN_TORCH_NAMESPACES:
                        portal_tracker.record(f"torch_op:{qname}")
                return orig(self, *args, **kwargs)

            return _patched_call

        with contextlib.suppress(Exception):
            cls.__call__ = _make_patched(orig_call)
            setattr(cls, "_cbts_patched_call", True)


def _register_torch_class_lookup(cls_obj: object, ns: str, attr: str) -> None:
    if cls_obj is None or isinstance(cls_obj, ModuleType):
        return
    if inspect.isclass(cls_obj):
        _instrument_binding_class(cls_obj, "torch_classes", f"{ns}.{attr}")
    elif callable(cls_obj):
        _register_torch_script_class(cls_obj, f"portal:torch_classes:{ns}.{attr}.__init__")


def patch_torch_classes_module(torch_classes_mod: ModuleType) -> None:
    ns_cls = getattr(torch_classes_mod, "_ClassNamespace", None)
    for target_cls, skip_ns in (
        (ns_cls, False),
        (getattr(torch_classes_mod, "_Classes", None), True),
    ):
        if target_cls is None or getattr(target_cls, "_cbts_patched_getattr", False):
            continue
        orig_ga = target_cls.__getattr__

        def _make_patched(orig, skip_sub_ns: bool):
            def _patched_getattr(self, attr: str):
                cls_obj = orig(self, attr)
                with contextlib.suppress(Exception):
                    if not (skip_sub_ns and ns_cls is not None and isinstance(cls_obj, ns_cls)):
                        _register_torch_class_lookup(
                            cls_obj, getattr(self, "name", "torch_classes") or "torch_classes", attr
                        )
                return cls_obj

            return _patched_getattr

        with contextlib.suppress(Exception):
            target_cls.__getattr__ = _make_patched(orig_ga, skip_ns)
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
            if (
                mapped_path := _resolve_handle_mapped_path(getattr(self, "_handle", None))
            ) and portal_tracker.is_repo_shared_lib(mapped_path):
                portal_tracker.record(f"portal:{os.path.basename(mapped_path)}:<dlopen>")

    def _patched_getitem(self: ctypes.CDLL, name_or_ordinal):
        func_ptr = _ORIG_CDLL_GETITEM(self, name_or_ordinal)
        if getattr(_CDLL_HOOK_BYPASS, "active", False):
            return func_ptr
        with contextlib.suppress(Exception):
            if isinstance(name_or_ordinal, str) and name_or_ordinal:
                defining_path, _ = _resolve_symbol_mapped_path(
                    ctypes.cast(func_ptr, ctypes.c_void_p).value
                )
                object.__getattribute__(func_ptr, "__dict__")["_cbts_portal_key"] = (
                    f"portal:{os.path.basename(defining_path)}:{name_or_ordinal}"
                    if defining_path and portal_tracker.is_repo_shared_lib(defining_path)
                    else ""
                )
        return func_ptr

    ctypes.CDLL.__init__ = _patched_init  # type: ignore[method-assign]
    ctypes.CDLL.__getitem__ = _patched_getitem  # type: ignore[method-assign]
    setattr(ctypes.CDLL, "_cbts_patched_getitem", True)


def patch_extension_loader() -> None:
    loader_cls = importlib.machinery.ExtensionFileLoader
    if getattr(loader_cls, "_cbts_patched_exec", False):
        return
    orig_exec = loader_cls.exec_module

    def _patched_exec_module(
        self: importlib.machinery.ExtensionFileLoader, module: ModuleType
    ) -> None:
        orig_exec(self, module)
        with contextlib.suppress(Exception):
            mfile = _safe_fspath_str(getattr(module, "__file__", None)) or _safe_fspath_str(
                getattr(self, "path", None)
            )
            mname = getattr(module, "__name__", "") or ""
            if mname != "_cbts_torch_dispatch" and (
                portal_tracker.is_repo_shared_lib(mfile) or mname.startswith("tensorrt_llm")
            ):
                instrument_binding_module(module)

    loader_cls.exec_module = _patched_exec_module  # type: ignore[method-assign]
    setattr(loader_cls, "_cbts_patched_exec", True)


def try_install_torch_dispatch_probe() -> bool:
    portal_tracker._check_fork()
    if portal_tracker._forked_child:
        return False
    if portal_tracker._cpp_dispatch_installed and portal_tracker._cpp_dispatch_ext is not None:
        return True
    if not isinstance(sys.modules.get("torch"), ModuleType):
        return False
    precompiled_so = os.environ.get("CBTS_TORCH_DISPATCH_SO", "").strip()
    if not precompiled_so or not os.path.isfile(precompiled_so):
        return False
    with contextlib.suppress(Exception):
        spec = importlib.util.spec_from_file_location("_cbts_torch_dispatch", precompiled_so)
        if spec and spec.loader:
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
            ext.install()
            portal_tracker._cpp_dispatch_ext = ext
            portal_tracker._cpp_dispatch_installed = True
            return True
    return False


def scan_loaded_native_modules() -> None:
    with contextlib.suppress(Exception):
        try_install_torch_dispatch_probe()
    for mkey, patch_fn in (
        ("torch._ops", patch_torch_ops_module),
        ("torch._classes", patch_torch_classes_module),
    ):
        with contextlib.suppress(Exception):
            if isinstance(mod := sys.modules.get(mkey), ModuleType):
                patch_fn(mod)
    for mname, mod in list(sys.modules.items()):
        with contextlib.suppress(Exception):
            if (
                not isinstance(mname, str)
                or mname == "_cbts_torch_dispatch"
                or not isinstance(mod, ModuleType)
            ):
                continue
            mod_file = _safe_fspath_str(getattr(mod, "__file__", None))
            if (
                (mod_file.endswith(".so") and portal_tracker.is_repo_shared_lib(mod_file))
                or (mname.startswith("tensorrt_llm.") and mod_file.endswith(".so"))
                or mname.startswith("tensorrt_llm.bindings")
            ):
                instrument_binding_module(mod)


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
    if _PROBES_INSTALLED:
        scan_loaded_native_modules()
        return
    _PROBES_INSTALLED = True
    patch_ctypes_cdll()
    patch_extension_loader()
    try_install_torch_dispatch_probe()
    scan_loaded_native_modules()
