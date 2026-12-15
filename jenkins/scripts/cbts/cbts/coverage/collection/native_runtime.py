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
"""Four-way runtime cross-language portal and CUDA kernel one-shot probes.

Records native C++/CUDA entry hits per test context without AST bridge guessing:
1. PyTorch custom operators (`torch_op:<ns>::<op>`): C++ `at::addGlobalCallback`
   extension when loaded plus `torch._ops.OpOverloadPacket`/`OpOverload.__call__`;
2. `TorchBind` (`torch.classes.*`) and `nanobind`/`pybind11` (`tensorrt_llm.bindings*`)
   callable/property one-shot wrappers (`portal:<so_or_mod>:<qualname>`);
3. `ctypes.CDLL` repository shared-library function lookups (`portal:<so>:<sym>`);
4. `libcbts_cuda_hook.so` (`LD_PRELOAD`) CUDA Runtime/Driver launches and CUDA Graph
   replay kernels drained directly in-memory via `cbts_cuda_drain_kernels`.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.machinery
import inspect
import os
import posixpath
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType
from typing import Callable, Iterable, Optional

NATIVE_PORTAL_SENTINEL = "<native_portal>"
NATIVE_TOUCH_QUALNAME = "<native>"

_BUILTIN_TORCH_NAMESPACES: frozenset[str] = frozenset(
    {
        "aten",
        "prim",
        "prims",
        "profiler",
        "inductor",
        "quantized",
        "c10d",
        "c10d_functional",
        "torchvision",
        "torchaudio",
        "_c10d_functional",
    }
)

# Optional C++ `at::addGlobalCallback` extension source for C++-to-C++ dispatcher hops.
TORCH_DISPATCH_EXT_CPP = r"""
#include <ATen/record_function.h>
#include <torch/extension.h>
#include <mutex>
#include <string>
#include <unordered_set>

namespace {
std::mutex g_cbts_mu;
std::unordered_set<std::string> g_cbts_ops;
at::CallbackHandle g_handle = 0;

bool is_custom_op(const char* name) {
    if (!name) return false;
    const char* sep = std::strstr(name, "::");
    if (!sep) return false;
    std::string ns(name, static_cast<size_t>(sep - name));
    return ns != "aten" && ns != "prim" && ns != "prims" && ns != "profiler" && ns != "c10d";
}

void install_cbts_callback() {
    if (g_handle != 0) return;
    g_handle = at::addGlobalCallback(
        at::RecordFunctionCallback(
            [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {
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

std::vector<std::string> drain_cbts_ops() {
    std::vector<std::string> out;
    std::lock_guard<std::mutex> lk(g_cbts_mu);
    out.assign(g_cbts_ops.begin(), g_cbts_ops.end());
    g_cbts_ops.clear();
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("install", &install_cbts_callback);
    m.def("drain", &drain_cbts_ops);
}
"""


def build_cuda_preload_hook(out_so: str | Path) -> Path:
    """Compile `cbts_cuda_hook.c` into `libcbts_cuda_hook.so` using system C compiler."""
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        raise RuntimeError(
            "Cannot build libcbts_cuda_hook.so: no C compiler (`gcc`, `cc`, or `clang`) found on PATH"
        )
    c_src = Path(__file__).with_name("cbts_cuda_hook.c")
    out_path = Path(out_so)
    existed = out_path.parent.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not existed:
        with contextlib.suppress(OSError):
            os.chmod(out_path.parent, 0o1777)
    tmp_so = out_path.with_name(f".tmp-{out_path.name}.{os.getpid()}.{threading.get_ident()}")
    try:
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-shared",
                "-fPIC",
                str(c_src),
                "-o",
                str(tmp_so),
                "-ldl",
                "-lpthread",
            ],
            check=True,
        )
        with contextlib.suppress(OSError):
            os.chmod(tmp_so, 0o755)
        os.replace(tmp_so, out_path)
    finally:
        with contextlib.suppress(OSError):
            tmp_so.unlink(missing_ok=True)
    return out_path


def build_torch_dispatch_hook(out_so: str | Path) -> Path:
    """Compile `TORCH_DISPATCH_EXT_CPP` (`at::addGlobalCallback`) into a shared extension `.so`."""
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
    inc_flags = [f"-I{p}" for p in cpp_extension.include_paths() if p]
    if py_inc:
        inc_flags.append(f"-I{py_inc}")
    lib_dirs = [p for p in cpp_extension.library_paths() if p]
    lib_flags: list[str] = []
    for lp in lib_dirs:
        lib_flags.extend([f"-L{lp}", f"-Wl,-rpath,{lp}"])
    cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))

    out_path = Path(out_so)
    existed = out_path.parent.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not existed:
        with contextlib.suppress(OSError):
            os.chmod(out_path.parent, 0o1777)
    tmp_so = out_path.with_name(f".tmp-{out_path.name}.{os.getpid()}.{threading.get_ident()}")
    with tempfile.TemporaryDirectory(prefix="cbts_torch_ext_") as tmpdir:
        cpp_file = Path(tmpdir) / "cbts_torch_dispatch.cpp"
        cpp_file.write_text(TORCH_DISPATCH_EXT_CPP, encoding="utf-8")
        try:
            cmd = [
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
                str(tmp_so),
            ]
            subprocess.run(cmd, check=True)
            with contextlib.suppress(OSError):
                os.chmod(tmp_so, 0o755)
            os.replace(tmp_so, out_path)
        finally:
            with contextlib.suppress(OSError):
                tmp_so.unlink(missing_ok=True)
    return out_path


class NativePortalTracker:
    """Per-process thread-safe collector for native portal and CUDA kernel hits."""

    def __init__(self, source_roots: Iterable[str] = ()) -> None:
        self._lock = threading.Lock()
        self._hits: set[str] = set()
        self._sticky_portals: set[str] = set()
        self._source_roots: tuple[str, ...] = tuple(
            os.path.realpath(r).rstrip("/") + "/" for r in source_roots if r
        )
        self._cuda_drain_fn: Optional[Callable[[ctypes.Array[ctypes.c_char], int], int]] = None
        self._cuda_overflow_fn: Optional[Callable[[], int]] = None
        self._cuda_resolved = False
        self._cpp_dispatch_ext: Optional[ModuleType] = None

    def set_source_roots(self, roots: Iterable[str]) -> None:
        self._source_roots = tuple(os.path.realpath(r).rstrip("/") + "/" for r in roots if r)

    def is_repo_shared_lib(self, path: str) -> bool:
        if not path:
            return False
        real = os.path.realpath(path)
        if self._source_roots and real.startswith(self._source_roots):
            return True
        norm = real.replace("\\", "/")
        return "/tensorrt_llm/" in norm or "/tensorrt_llm_" in norm

    def record(self, portal_key: str) -> None:
        if portal_key:
            self._hits.add(portal_key)

    def add_sticky_portal(self, portal_key: str) -> None:
        if portal_key:
            with self._lock:
                self._sticky_portals.add(portal_key)

    def sticky_portals(self) -> set[str]:
        if not self._sticky_portals:
            return set()
        with self._lock:
            return set(self._sticky_portals)

    def bind_cuda_hook_lib(self, handle: ctypes.CDLL) -> None:
        fn = getattr(handle, "cbts_cuda_drain_kernels", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            fn.restype = ctypes.c_size_t
            self._cuda_drain_fn = fn
            self._cuda_resolved = True
        ov_fn = getattr(handle, "cbts_cuda_consume_overflow", None)
        if ov_fn is not None:
            ov_fn.argtypes = []
            ov_fn.restype = ctypes.c_int
            self._cuda_overflow_fn = ov_fn

    def _resolve_cuda_drain(self) -> None:
        if self._cuda_resolved:
            return
        self._cuda_resolved = True
        with contextlib.suppress(Exception):
            proc_handle = ctypes.CDLL(None)
            self.bind_cuda_hook_lib(proc_handle)

    def drain_with_status(self) -> tuple[set[str], bool]:
        """Atomically drain portal/CUDA hits and return `(hits, had_overflow_taint)`."""
        self._resolve_cuda_drain()
        with self._lock:
            out = set(self._hits)
            self._hits.clear()

        had_overflow = False
        if self._cuda_drain_fn is not None:
            with contextlib.suppress(Exception):
                cap = 262144
                buf = ctypes.create_string_buffer(cap)
                # Loop until C pending table reports 0 remaining bytes (prevents 256 KB truncation).
                for _ in range(256):
                    nbytes = self._cuda_drain_fn(buf, cap)
                    if not nbytes:
                        break
                    text = buf.raw[:nbytes].decode("utf-8", errors="ignore")
                    for line in text.splitlines():
                        if line:
                            out.add(line)
                else:
                    had_overflow = True
        if self._cuda_overflow_fn is not None:
            with contextlib.suppress(Exception):
                if self._cuda_overflow_fn() != 0:
                    had_overflow = True

        if self._cpp_dispatch_ext is not None:
            with contextlib.suppress(Exception):
                for op_name in self._cpp_dispatch_ext.drain():
                    out.add(f"torch_op:{op_name}")

        return out, had_overflow

    def drain(self) -> set[str]:
        """Atomically drain accumulated Python-side portal hits and C/C++ hook buffers."""
        hits, _overflow = self.drain_with_status()
        return hits


# Singleton per-process native portal collector.
portal_tracker = NativePortalTracker()
_INSTRUMENTED_OBJS: set[int] = set()
_REGISTERED_PORTAL_TYPES: dict[type, tuple[str, str]] = {}
# `id(callable_obj) -> (callable_obj_ref, portal_key)` for zero-mutation C callable lookup.
_REGISTERED_PORTAL_CALLABLES: dict[int, tuple[object, str]] = {}
_MODULE_SO_TAGS: dict[str, str] = {}
_PROBES_INSTALLED = False


def _register_portal_callable(obj: object, portal_key: str) -> None:
    if obj is not None and portal_key:
        _REGISTERED_PORTAL_CALLABLES[id(obj)] = (obj, portal_key)
        inner = getattr(obj, "__func__", None)
        if inner is not None:
            _REGISTERED_PORTAL_CALLABLES[id(inner)] = (inner, portal_key)


def _lookup_portal_type(cls: Optional[type]) -> Optional[tuple[str, str]]:
    if cls is None:
        return None
    direct = _REGISTERED_PORTAL_TYPES.get(cls)
    if direct is not None:
        return direct
    for base in getattr(cls, "__mro__", ())[1:]:
        hit = _REGISTERED_PORTAL_TYPES.get(base)
        if hit is not None:
            return hit
    return None


def record_c_call_event(fn: object, arg0: object) -> None:
    """Record C-extension callable/constructor/method/ctypes invocations from `sys.monitoring` `CALL`."""
    if type(fn) is FunctionType:
        return
    with contextlib.suppress(Exception):
        # 0) Non-mutating `ctypes._FuncPtr` tag or registered C-extension callable/method
        ct_key = getattr(fn, "_cbts_portal_key", None)
        if ct_key:
            portal_tracker.record(ct_key)
            return

        reg_call = _REGISTERED_PORTAL_CALLABLES.get(id(fn))
        if reg_call is not None and reg_call[0] is fn:
            portal_tracker.record(reg_call[1])
            return
        inner_fn = getattr(fn, "__func__", None)
        if inner_fn is not None:
            reg_inner = _REGISTERED_PORTAL_CALLABLES.get(id(inner_fn))
            if reg_inner is not None and reg_inner[0] is inner_fn:
                portal_tracker.record(reg_inner[1])
                return

        # 1) Direct call to a registered C++ bound class constructor (`tp_call`) or its subclass
        if isinstance(fn, type):
            reg = _lookup_portal_type(fn)
            if reg is not None:
                so_tag, cls_qual = reg
                portal_tracker.record(f"portal:{so_tag}:{cls_qual}.__init__")
                return
            fmod = getattr(fn, "__module__", "") or ""
            if fmod in _MODULE_SO_TAGS or fmod.startswith(("tensorrt_llm", "torch.classes")):
                so_tag = _MODULE_SO_TAGS.get(fmod, fmod)
                qn = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")
                if qn:
                    portal_tracker.record(f"portal:{so_tag}:{qn}.__init__")
                return

        # 2) Bound C method / classmethod (`fn.__self__` holds the true receiver, whereas `arg0` is
        #    the first method parameter!). Module-level C functions (`builtins.id`, `ext.free_op`)
        #    have `isinstance(self_obj, ModuleType)`, so their `arg0` is NEVER a method receiver.
        self_obj = getattr(fn, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, ModuleType):
            s_cls = self_obj if isinstance(self_obj, type) else type(self_obj)
            reg = _lookup_portal_type(s_cls)
            if reg is not None:
                so_tag, cls_qual = reg
                mname = getattr(fn, "__name__", "")
                portal_tracker.record(
                    f"portal:{so_tag}:{cls_qual}.{mname}"
                    if mname
                    else f"portal:{so_tag}:{cls_qual}"
                )
                return

        # 3) Unbound method/slot descriptor (`self_obj is None`, e.g. `LOAD_ATTR` method fast-path
        #    or explicit `Cls.method(inst, ...)`), where `arg0` is the bound instance receiver.
        if self_obj is None and arg0 is not None:
            arg_cls = type(arg0)
            reg = _lookup_portal_type(arg_cls)
            if reg is not None:
                so_tag, cls_qual = reg
                mname = getattr(fn, "__name__", "") or getattr(fn, "__qualname__", "")
                if "." in mname:
                    mname = mname.rsplit(".", 1)[-1]
                if mname:
                    portal_tracker.record(f"portal:{so_tag}:{cls_qual}.{mname}")
                else:
                    portal_tracker.record(f"portal:{so_tag}:{cls_qual}")
                return

        fmod = getattr(fn, "__module__", "") or ""
        if not fmod and isinstance(self_obj, ModuleType):
            fmod = getattr(self_obj, "__name__", "") or ""
        if fmod in _MODULE_SO_TAGS or fmod.startswith("tensorrt_llm"):
            so_tag = _MODULE_SO_TAGS.get(fmod, fmod)
            qn = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")
            if qn:
                portal_tracker.record(f"portal:{so_tag}:{qn}")


def _wrap_callable(fn: Callable, portal_key: str) -> Callable:
    if getattr(fn, "_cbts_native_wrapped", False):
        return fn

    def _wrapper(*args, **kwargs):
        with contextlib.suppress(Exception):
            portal_tracker.record(portal_key)
        return fn(*args, **kwargs)

    with contextlib.suppress(Exception):
        _wrapper.__name__ = getattr(fn, "__name__", "_wrapper")
        _wrapper.__qualname__ = getattr(fn, "__qualname__", "_wrapper")
        _wrapper.__doc__ = getattr(fn, "__doc__", None)
    setattr(_wrapper, "_cbts_native_wrapped", True)
    return _wrapper


def instrument_binding_module(mod: ModuleType, *, parent_so_tag: str = "") -> None:
    """Register C-extension functions, submodules, and classes without mutating C type slots."""
    if id(mod) in _INSTRUMENTED_OBJS:
        return
    _INSTRUMENTED_OBJS.add(id(mod))

    mod_file = getattr(mod, "__file__", "") or ""
    so_tag = (
        posixpath.basename(mod_file)
        if mod_file.endswith(".so")
        else (parent_so_tag or mod.__name__)
    )
    if getattr(mod, "__name__", ""):
        _MODULE_SO_TAGS[mod.__name__] = so_tag

    for attr_name, obj in list(vars(mod).items()):
        if attr_name.startswith("__"):
            continue
        if isinstance(obj, ModuleType):
            sub_name = getattr(obj, "__name__", "") or ""
            sub_file = getattr(obj, "__file__", "") or ""
            if sub_name.startswith(f"{mod.__name__}.") or (mod_file and sub_file == mod_file):
                instrument_binding_module(obj, parent_so_tag=so_tag)
        elif inspect.isclass(obj):
            _instrument_binding_class(obj, so_tag, attr_name)
        elif type(obj) is FunctionType:
            with contextlib.suppress(Exception):
                setattr(mod, attr_name, _wrap_callable(obj, f"portal:{so_tag}:{attr_name}"))
        elif callable(obj):
            _register_portal_callable(obj, f"portal:{so_tag}:{attr_name}")


_STDLIB_NON_BINDING_CLASS_MODULES = frozenset(
    {"builtins", "enum", "typing", "types", "abc", "collections", "collections.abc"}
)


def _instrument_binding_class(cls: type, so_tag: str, cls_qual: str) -> None:
    """Register `cls` and its C callables for `sys.monitoring` `CALL` without mutating C `tp_*` slots.

    Setting Python wrappers onto C++ `pybind11`/`nanobind` heap types (`setattr(cls, "__new__", ...)`
    or C static/instance descriptors) triggers CPython `update_one_slot` (`slot_tp_new`), breaking
    non-`Py_TPFLAGS_BASETYPE` classes with `TypeError: X.__new__(X) is not safe, use object.__new__()`
    and binding a bogus `self` onto `METH_STATIC` C functions. Only pure-Python `FunctionType`
    methods and exact `type(...) is property` descriptors are wrapped; all C callables and C slots
    stay 100% untouched and are observed via `sys.monitoring.events.CALL`.
    """
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls is object or cls is type or cls_mod in _STDLIB_NON_BINDING_CLASS_MODULES:
        return
    if id(cls) in _INSTRUMENTED_OBJS:
        return
    _INSTRUMENTED_OBJS.add(id(cls))
    _REGISTERED_PORTAL_TYPES[cls] = (so_tag, cls_qual)

    for mname, raw_member in list(vars(cls).items()):
        if mname.startswith("__") and mname.endswith("__"):
            if mname in ("__init__", "__call__") and type(raw_member) is FunctionType:
                portal_key = f"portal:{so_tag}:{cls_qual}.{mname}"
                with contextlib.suppress(Exception):
                    setattr(cls, mname, _wrap_callable(raw_member, portal_key))
            continue
        if inspect.isclass(raw_member):
            sub_mod = getattr(raw_member, "__module__", "") or ""
            if (
                not mname.startswith("_") or sub_mod == cls_mod
            ) and sub_mod not in _STDLIB_NON_BINDING_CLASS_MODULES:
                if sub_mod == cls_mod or sub_mod.startswith(
                    (f"{cls_mod}.", "tensorrt_llm", "torch.classes")
                ):
                    _instrument_binding_class(raw_member, so_tag, f"{cls_qual}.{mname}")
            continue
        portal_key = f"portal:{so_tag}:{cls_qual}.{mname}"
        if isinstance(raw_member, staticmethod):
            fn = raw_member.__func__
            if type(fn) is FunctionType:
                with contextlib.suppress(Exception):
                    setattr(cls, mname, staticmethod(_wrap_callable(fn, portal_key)))
            else:
                _register_portal_callable(fn, portal_key)
        elif isinstance(raw_member, classmethod):
            fn = raw_member.__func__
            if type(fn) is FunctionType:
                with contextlib.suppress(Exception):
                    setattr(cls, mname, classmethod(_wrap_callable(fn, portal_key)))
            else:
                _register_portal_callable(fn, portal_key)
        elif type(raw_member) is property:
            fget = _wrap_callable(raw_member.fget, portal_key) if raw_member.fget else None
            fset = _wrap_callable(raw_member.fset, portal_key) if raw_member.fset else None
            with contextlib.suppress(Exception):
                setattr(cls, mname, property(fget, fset, raw_member.fdel, raw_member.__doc__))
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
            # Proxy standard CPython instance `getset_descriptor` / `member_descriptor` and mutable
            # `.def_rw` data descriptors via `_PortalDescriptorProxy` (preserving `Cls.attr` class
            # reads and leaving static read-only `pybind11_static_property` enum constants untouched);
            # on `Py_TPFLAGS_IMMUTABLETYPE` C types where `setattr` raises `TypeError`, fall back to a
            # sticky `<dlopen>` portal so pure descriptor-read tests still record the `.so`.
            try:
                setattr(cls, mname, _PortalDescriptorProxy(raw_member, portal_key))
            except TypeError:
                portal_tracker.add_sticky_portal(f"portal:{so_tag}:<dlopen>")
            except Exception:
                pass


class _PortalDescriptorProxy:
    """Transparent descriptor proxy for CPython `GetSetDescriptorType` / `MemberDescriptorType`."""

    def __init__(self, desc: object, portal_key: str) -> None:
        self._desc = desc
        self._pkey = portal_key
        self.__doc__ = getattr(desc, "__doc__", None)

    def __get__(self, inst: object, owner: Optional[type] = None) -> object:
        if inst is None:
            return self._desc.__get__(None, owner)  # type: ignore[attr-defined]
        with contextlib.suppress(Exception):
            portal_tracker.record(self._pkey)
        return self._desc.__get__(inst, owner or type(inst))  # type: ignore[attr-defined]

    def __set__(self, inst: object, val: object) -> None:
        with contextlib.suppress(Exception):
            portal_tracker.record(self._pkey)
        self._desc.__set__(inst, val)  # type: ignore[attr-defined]

    def __delete__(self, inst: object) -> None:
        with contextlib.suppress(Exception):
            portal_tracker.record(self._pkey)
        self._desc.__delete__(inst)  # type: ignore[attr-defined]


def patch_torch_ops_module(torch_ops_mod: ModuleType) -> None:
    """Patch `OpOverloadPacket.__call__` and `OpOverload.__call__` on `torch._ops`."""
    for cls_name in ("OpOverloadPacket", "OpOverload"):
        cls = getattr(torch_ops_mod, cls_name, None)
        if cls is None or getattr(cls, "_cbts_patched_call", False):
            continue
        orig_call = cls.__call__

        def _make_patched(orig):
            def _patched_call(self, *args, **kwargs):
                with contextlib.suppress(Exception):
                    qname = getattr(self, "_qualified_op_name", None) or str(
                        getattr(self, "_name", "") or getattr(self, "__name__", "")
                    )
                    if "::" in qname:
                        ns = qname.split("::", 1)[0]
                        if ns not in _BUILTIN_TORCH_NAMESPACES:
                            portal_tracker.record(f"torch_op:{qname}")
                return orig(self, *args, **kwargs)

            return _patched_call

        with contextlib.suppress(Exception):
            cls.__call__ = _make_patched(orig_call)
            setattr(cls, "_cbts_patched_call", True)


def patch_torch_classes_module(torch_classes_mod: ModuleType) -> None:
    """Patch `torch._classes._Classes.__getattr__` to instrument TorchBind classes."""
    classes_ns_cls = getattr(torch_classes_mod, "_Classes", None)
    if classes_ns_cls is None or getattr(classes_ns_cls, "_cbts_patched_getattr", False):
        return
    orig_getattr = classes_ns_cls.__getattr__

    def _patched_getattr(self, attr: str):
        cls_obj = orig_getattr(self, attr)
        with contextlib.suppress(Exception):
            ns = getattr(self, "name", "torch_classes")
            if inspect.isclass(cls_obj) or hasattr(cls_obj, "__init__"):
                _instrument_binding_class(cls_obj, "torch_classes", f"{ns}.{attr}")
        return cls_obj

    with contextlib.suppress(Exception):
        classes_ns_cls.__getattr__ = _patched_getattr
        setattr(classes_ns_cls, "_cbts_patched_getattr", True)


def patch_ctypes_cdll() -> None:
    """Tag repository `ctypes.CDLL` handles and `_FuncPtr` objects without replacing `_FuncPtr`."""
    if getattr(ctypes.CDLL, "_cbts_patched_getitem", False):
        return
    orig_init = ctypes.CDLL.__init__
    orig_getitem = ctypes.CDLL.__getitem__

    def _patched_init(self: ctypes.CDLL, name, *args, **kwargs):
        orig_init(self, name, *args, **kwargs)
        with contextlib.suppress(Exception):
            lib_name = str(name) if isinstance(name, (str, os.PathLike)) else ""
            if lib_name and portal_tracker.is_repo_shared_lib(lib_name):
                so_base = posixpath.basename(lib_name)
                setattr(self, "_cbts_so_base", so_base)
                portal_tracker.record(f"portal:{so_base}:<dlopen>")

    def _patched_getitem(self: ctypes.CDLL, name_or_ordinal):
        func_ptr = orig_getitem(self, name_or_ordinal)
        with contextlib.suppress(Exception):
            lib_name = getattr(self, "_name", "") or ""
            so_base = getattr(self, "_cbts_so_base", "") or (
                posixpath.basename(lib_name) if portal_tracker.is_repo_shared_lib(lib_name) else ""
            )
            if so_base and isinstance(name_or_ordinal, str):
                # Attach metadata attribute onto the native `_FuncPtr` WITHOUT wrapping it,
                # preserving `.restype`, `.argtypes`, and `ctypes.cast(...)` semantics 100%!
                setattr(func_ptr, "_cbts_portal_key", f"portal:{so_base}:{name_or_ordinal}")
                if getattr(func_ptr, "_cbts_errcheck_installed", False) is False:
                    orig_errcheck = getattr(func_ptr, "errcheck", None)
                    pkey_val = f"portal:{so_base}:{name_or_ordinal}"

                    def _errcheck(result, func, arguments, _pkey=pkey_val, _orig=orig_errcheck):
                        portal_tracker.record(_pkey)
                        if _orig is not None:
                            return _orig(result, func, arguments)
                        return result

                    func_ptr.errcheck = _errcheck
                    setattr(func_ptr, "_cbts_errcheck_installed", True)
        return func_ptr

    ctypes.CDLL.__init__ = _patched_init
    ctypes.CDLL.__getitem__ = _patched_getitem
    setattr(ctypes.CDLL, "_cbts_patched_getitem", True)


def patch_extension_loader() -> None:
    """Hook `ExtensionFileLoader.exec_module` so every repository `.so` C-extension is instrumented on load."""
    loader_cls = importlib.machinery.ExtensionFileLoader
    if getattr(loader_cls, "_cbts_patched_exec", False):
        return
    orig_exec = loader_cls.exec_module

    def _patched_exec_module(
        self: importlib.machinery.ExtensionFileLoader, module: ModuleType
    ) -> None:
        orig_exec(self, module)
        with contextlib.suppress(Exception):
            mfile = getattr(module, "__file__", "") or getattr(self, "path", "") or ""
            mname = getattr(module, "__name__", "") or ""
            if mname != "_cbts_torch_dispatch" and (
                portal_tracker.is_repo_shared_lib(mfile) or mname.startswith("tensorrt_llm")
            ):
                instrument_binding_module(module)

    loader_cls.exec_module = _patched_exec_module  # type: ignore[method-assign]
    setattr(loader_cls, "_cbts_patched_exec", True)


def scan_loaded_native_modules() -> None:
    """Instrument any already-imported `torch._ops`, `torch._classes`, or repository `.so` C-extension."""
    tops = sys.modules.get("torch._ops")
    if tops is not None:
        patch_torch_ops_module(tops)
    tcls = sys.modules.get("torch._classes")
    if tcls is not None:
        patch_torch_classes_module(tcls)
    for mname, mod in list(sys.modules.items()):
        if mod is None or mname == "_cbts_torch_dispatch":
            continue
        mod_file = getattr(mod, "__file__", "") or ""
        if (
            (mod_file.endswith(".so") and portal_tracker.is_repo_shared_lib(mod_file))
            or mname.startswith("tensorrt_llm.")
            and mod_file.endswith(".so")
            or mname.startswith("tensorrt_llm.bindings")
        ):
            instrument_binding_module(mod)


def install_native_runtime_probes(source_roots: Iterable[str] = ()) -> None:
    """Activate all Python-side cross-language portal hooks idempotently."""
    global _PROBES_INSTALLED
    if source_roots:
        portal_tracker.set_source_roots(source_roots)
    if _PROBES_INSTALLED:
        scan_loaded_native_modules()
        return
    _PROBES_INSTALLED = True

    patch_ctypes_cdll()
    patch_extension_loader()

    precompiled_so = os.environ.get("CBTS_TORCH_DISPATCH_SO", "").strip()
    if precompiled_so and os.path.isfile(precompiled_so):
        with contextlib.suppress(Exception):
            import importlib.util

            spec = importlib.util.spec_from_file_location("_cbts_torch_dispatch", precompiled_so)
            if spec and spec.loader:
                ext = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(ext)
                ext.install()
                portal_tracker._cpp_dispatch_ext = ext

    scan_loaded_native_modules()
