# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""AutoTuner timings that later processes reuse (``TRTLLM_AUTOTUNER_TIMING_CACHE_DIR``).

The AutoTuner times each (runner, tactic) of each shape that it tunes. With the variable set, it
keeps each timing in the directory, with what the timing depends on, and a later process uses the
timing instead of timing the tactic again while all of it is unchanged:

* the op, the runner (class and ``unique_id``), the shapes, dtypes and layouts of the inputs, the
  tactic, and how the AutoTuner times (cold L2, CUDA graphs, timer);
* the GPU (name and compute capability), the CUDA and driver versions;
* the Python source that the runner runs: its class and bases, and the functions, classes and
  constants of the kernel modules that their code uses, transitively (:func:`runner_fingerprint`).
  A change elsewhere in these files does not change it. It also includes the versions of the
  libraries that build kernels at run time (CuTe DSL, Triton, FlashInfer, torch);
* each TensorRT-LLM kernel that the tactic launched, by its device code
  (:mod:`tensorrt_llm._torch.autotuner_kernel_ids`). An entry names the libraries that hold its
  kernels, and a later process computes the identities of these libraries only.

Kernels that every tactic of a shape launches (for example a MoE routing kernel) add the same time
to every tactic. They do not take part in the identity of one tactic. Instead, the timings of a
shape that this process uses all have the same identities of these kernels, so they compare.

A process keeps the timings of a tuning pass in memory. At the end of the pass, it writes the
timings of each shape to one file, ``entries/<unit>/<writer>.json``. A file is written once and
never changed. Processes and jobs can thus share the directory, or copies of it, without locks.
Set ``TRTLLM_AUTOTUNER_TIMING_CACHE_WRITE=0`` to only read it.
"""

import atexit
import dis
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from tensorrt_llm.logger import logger

from .autotuner_kernel_ids import KernelIds, canonical_name, start_prefetch

TIMING_CACHE_DIR_ENV = "TRTLLM_AUTOTUNER_TIMING_CACHE_DIR"
#: Set to 0 to read the directory only.
TIMING_CACHE_WRITE_ENV = "TRTLLM_AUTOTUNER_TIMING_CACHE_WRITE"
#: Format of the files of entries; a change of what a file holds or means takes another value.
FORMAT = 3
ENTRIES_DIR = "entries"
#: Modules of the kernels that runners call, whose source is part of a runner's fingerprint.
_KERNEL_PACKAGES = (
    "tensorrt_llm._torch.custom_ops",
    "tensorrt_llm._torch.kernels",
    "tensorrt_llm._torch.cute_dsl_kernels",
    "tensorrt_llm._torch.modules",
    "tensorrt_llm._torch.moe",
    "tensorrt_llm._torch.attention",
    "tensorrt_llm._torch.modeling_v2",
)
#: Libraries that build or hold kernels at run time, by version.
_LIBRARIES = ("torch", "triton", "flashinfer-python", "apache-tvm-ffi", "nvidia-cutlass-dsl",
              "nvidia-cutlass-dsl-libs-base", "cuda-python")
#: Kernels that the AutoTuner itself launches around each tactic, and copies.
_HELPER_KERNELS = re.compile(
    r"delayStreamKernel|delay_kernel|readGlobalTimerKernel|globaltimer|global_timer|flush_l2|"
    r"l2_flush|cold_l2|FillFunctor|^Memcpy|^Memset")


def _version(name: str) -> str:
    import importlib.metadata
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _digest(obj: Any, length: int = 32) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def _stable(value: Any) -> Tuple[bool, Any]:
    """``value`` as JSON primitives that are the same in every process, if it has such a form."""
    if value is None or isinstance(value, (bool, int, str)):
        return (" at 0x" not in value, value) if isinstance(value, str) else (True, value)
    if isinstance(value, float):
        return math.isfinite(value), value
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            ok, item = _stable(item)
            if not ok:
                return False, None
            out.append(item)
        return True, out
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            ok, v = _stable(v)
            if not ok or not isinstance(k, str):
                return False, None
            out[k] = v
        return True, out
    text = repr(value)
    return " at 0x" not in text, f"{type(value).__qualname__}:{text}"


def tactic_id(tactic: Any) -> Optional[str]:
    """A string that names ``tactic`` in every process, or None."""
    ok, value = _stable(tactic)
    return json.dumps(value, separators=(",", ":")) if ok else None


_FINGERPRINTS: Dict[type, Optional[str]] = {}
_FILE_DIGESTS: Dict[str, str] = {}
_LOCK = threading.Lock()
#: Constants whose value is part of a fingerprint, when their repr is at most this long.
_MAX_CONSTANT_REPR = 1 << 16


def _in_kernel_package(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in _KERNEL_PACKAGES)


def _file_digest(path: str) -> str:
    with _LOCK:
        if path in _FILE_DIGESTS:
            return _FILE_DIGESTS[path]
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with _LOCK:
        _FILE_DIGESTS[path] = digest
    return digest


def _code_objects(code: types.CodeType) -> Iterable[types.CodeType]:
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _code_objects(const)


def _functions(obj: Any) -> List[types.FunctionType]:
    """The Python functions of a function or of the attributes of a class."""
    if isinstance(obj, types.FunctionType):
        return [obj]
    out = []
    for value in vars(obj).values():
        if isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
        if isinstance(value, property):
            out += [f for f in (value.fget, value.fset, value.fdel) if f is not None]
        elif isinstance(value, types.FunctionType):
            out.append(value)
        elif isinstance(value, type) and value.__module__ == obj.__module__:
            out += _functions(value)
    return [inspect.unwrap(f) for f in out]


def _references(function: types.FunctionType) -> Iterable[Tuple[str, Any]]:
    """``(name, value)`` of the module globals, imports and module attributes that ``function``
    uses."""
    scope = function.__globals__
    package = scope.get("__package__") or ""
    for code in _code_objects(function.__code__):
        names = set(code.co_names)
        modules = []
        for name in names:
            if name in scope:
                yield name, scope[name]
                if isinstance(scope[name], types.ModuleType):
                    modules.append(scope[name])
        instructions = list(dis.get_instructions(code))
        for index, instruction in enumerate(instructions):
            if instruction.opname != "IMPORT_NAME":
                continue
            level = instructions[index - 2].argval if index >= 2 else 0
            level = level if isinstance(level, int) else 0
            try:
                full = importlib.util.resolve_name("." * level + instruction.argval, package)
            except (ImportError, ValueError, TypeError):
                continue
            module = sys.modules.get(full)
            if module is not None:
                modules.append(module)
        for module in modules:
            for name in names:
                if name in vars(module):
                    yield f"{module.__name__}.{name}", vars(module)[name]


def _in_scope(obj: Any, modules: Set[str]) -> bool:
    module = getattr(obj, "__module__", None) or ""
    return module in modules or _in_kernel_package(module)


def _source_parts(cls: type) -> Dict[str, str]:
    """Digests of the source of ``cls``, of its bases, and of the functions, classes and constants
    of the kernel modules that their code uses, transitively."""
    bases = [b for b in cls.__mro__ if b.__module__.startswith("tensorrt_llm")
             and b.__module__ != "tensorrt_llm._torch.autotuner"]
    modules = {b.__module__ for b in bases}
    parts: Dict[str, str] = {}
    queue: List[Any] = list(bases)
    seen: Set[int] = set()
    while queue:
        obj = queue.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        key = f"{obj.__module__}.{obj.__qualname__}"
        try:
            parts[key] = hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
        except (OSError, TypeError):
            path = getattr(sys.modules.get(obj.__module__), "__file__", None)
            if not path:
                raise OSError(f"no source of {key}")
            parts[key] = _file_digest(path)
        for function in _functions(obj):
            for name, value in _references(function):
                try:
                    value = inspect.unwrap(value) if callable(value) else value
                except ValueError:  # a cycle of __wrapped__
                    continue
                if isinstance(value, (types.FunctionType, type)):
                    if _in_scope(value, modules):
                        queue.append(value)
                elif isinstance(value, (bool, int, float, str, bytes, tuple, frozenset, list,
                                        dict)):
                    text = repr(value)
                    if len(text) <= _MAX_CONSTANT_REPR and " at 0x" not in text:
                        parts[f"{function.__module__}:{name}"] = text
    return parts


def runner_fingerprint(cls: type) -> Optional[str]:
    """Digest of the Python source that runner class ``cls`` runs (:func:`_source_parts`) and of
    the libraries of :data:`_LIBRARIES`, or None when its source is not found."""
    with _LOCK:
        if cls in _FINGERPRINTS:
            return _FINGERPRINTS[cls]
    try:
        parts = _source_parts(cls)
        parts.update({name: _version(name) for name in _LIBRARIES})
        fingerprint = _digest([f"{cls.__module__}.{cls.__qualname__}", parts])
    except OSError:
        fingerprint = None
    with _LOCK:
        _FINGERPRINTS[cls] = fingerprint
    return fingerprint


def _device() -> Dict[str, str]:
    import torch
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    driver = ""
    try:
        from cuda.bindings import driver as cuda_driver
        err, value = cuda_driver.cuDriverGetVersion()
        driver = str(value) if int(err) == 0 else ""
    except (ImportError, AttributeError):
        pass
    return {"gpu": props.name, "cc": f"{props.major}.{props.minor}", "sms":
            str(props.multi_processor_count), "cuda": str(torch.version.cuda), "driver": driver}


def kernel_names(run: Callable[[], Any]) -> Optional[Set[str]]:
    """Canonical names of the GPU kernels that ``run()`` launches, but the AutoTuner's helpers."""
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    try:
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            run()
            torch.cuda.synchronize()
        names = {e.name for e in prof.events() if e.device_type == DeviceType.CUDA}
    except RuntimeError as e:  # another profiler is active: no names, no entry
        logger.debug(f"[AutoTuner] timing cache: kernel names not recorded: {e}")
        return None
    return {canonical_name(n) for n in names if not _HELPER_KERNELS.search(n)}


class TimingCache:
    """The timings of :envvar:`TRTLLM_AUTOTUNER_TIMING_CACHE_DIR`, for one process."""

    def __init__(self, directory: Path, write: bool = True):
        self.directory = directory
        self.write = write
        self._device: Optional[Dict[str, str]] = None
        self._ids: Optional[KernelIds] = None
        self._units: Dict[str, Dict[str, List[dict]]] = {}
        #: Timings not written yet: by unit, the unit's description and the entries.
        self._pending: Dict[str, Tuple[dict, List[dict]]] = {}
        self._writer = _digest([socket.gethostname(), os.getpid(), time.time_ns()], 16)
        self._flushes = 0
        self._lock = threading.Lock()
        atexit.register(self.flush)
        self.hits = 0
        self.misses = 0
        self.written = 0

    @classmethod
    def from_env(cls) -> Optional["TimingCache"]:
        path = os.environ.get(TIMING_CACHE_DIR_ENV, "").strip()
        if not path:
            return None
        return cls(Path(os.path.expanduser(path)), os.environ.get(TIMING_CACHE_WRITE_ENV, "1") != "0")

    def device(self) -> Dict[str, str]:
        if self._device is None:
            self._device = _device()
        return self._device

    def kernel_ids(self) -> KernelIds:
        if self._ids is None:
            self._ids = KernelIds(self.directory, int(self.device()["cc"].split(".")[0]))
        return self._ids

    def unit(self, custom_op: str, runner: Any, tensors: List[Any], shapes: Any,
             context: Dict[str, Any]) -> Optional[Tuple[str, dict]]:
        """``(digest, description)`` of the timings of ``runner`` at one shape, or None."""
        import torch
        cls = type(runner)
        if not getattr(cls, "supports_timing_cache", True):
            return None
        fingerprint = runner_fingerprint(cls)
        ok, uid = _stable(runner.unique_id())
        if fingerprint is None or not ok:
            return None
        inputs = [[list(t.shape), str(t.dtype), bool(t.is_contiguous())]
                  if isinstance(t, torch.Tensor) else type(t).__name__ for t in tensors]
        ok, shape_key = _stable(shapes)
        if not ok:
            return None
        description = {"v": FORMAT, "op": custom_op, "runner": f"{cls.__module__}.{cls.__qualname__}",
                       "uid": uid, "shapes": shape_key, "inputs": inputs, "context": context,
                       "device": self.device(), "source": fingerprint}
        return _digest(description), description

    def _entries(self, unit: str) -> Dict[str, List[dict]]:
        """Entries of ``unit`` by tactic id, newest first."""
        with self._lock:
            if unit in self._units:
                return self._units[unit]
        found: Dict[str, List[dict]] = {}
        directory = self.directory / ENTRIES_DIR / unit[:2] / unit
        try:
            names = os.listdir(directory)
        except OSError:
            names = []
        for name in names:
            if not name.endswith(".json"):
                continue
            try:
                with open(directory / name) as f:
                    data = json.load(f)
                if data.get("v") != FORMAT:
                    continue
                for entry in data["entries"]:
                    if isinstance(entry.get("libraries"), list):
                        found.setdefault(entry["tactic"], []).append(entry)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        for entries in found.values():
            entries.sort(key=lambda e: -e.get("time", 0))
        with self._lock:
            self._units[unit] = found
        return found

    def reusable(self, unit: str, tactics: Iterable[Any]) -> Dict[str, float]:
        """Timings of ``unit`` that this process can use instead of timing, by tactic id.

        A timing is used when every kernel that only some tactics launch has the identity it had.
        The timings used, and those that the process measures, all have the same identities of
        the kernels that every tactic launches: if one tactic must be timed, those of the others
        are used only when these kernels are unchanged.
        """
        ids = [tactic_id(t) for t in tactics]
        if not ids or any(i is None for i in ids):
            return {}
        entries = self._entries(unit)
        if not entries:
            return {}
        libraries = {lib for i in ids for e in entries.get(i, ()) for lib in e["libraries"]}
        table = self.kernel_ids().table_of(libraries)
        if table is None:
            return {}

        def current(name: str) -> Optional[str]:
            return table.get(name, "")

        first = [entries[i][0] for i in ids if i in entries]
        shared = (set.intersection(*(set(e["kernels"]) for e in first))
                  if len(set(ids)) > 1 and len(first) == len(ids) else set())
        chosen: Dict[str, dict] = {}
        for i in ids:
            for entry in entries.get(i, ()):
                if all(current(k) == v for k, v in entry["kernels"].items() if k not in shared):
                    chosen[i] = entry
                    break
        if not chosen:
            return {}
        fresh = {k: current(k) for k in shared}
        if len(chosen) < len(set(ids)):
            # Some tactics are timed now, with the current kernels.
            chosen = {i: e for i, e in chosen.items()
                      if all(e["kernels"][k] == fresh[k] for k in shared)}
        elif len({tuple(e["kernels"][k] for k in sorted(shared)) for e in chosen.values()}) > 1:
            chosen = {i: e for i, e in chosen.items()
                      if all(e["kernels"][k] == fresh[k] for k in shared)}
            if len(chosen) < len(set(ids)):
                chosen = {}
        return {i: float(e["ms"]) for i, e in chosen.items()}

    def add(self, unit: str, description: dict, tactic: Any, ms: float,
            names: Optional[Set[str]]) -> None:
        """Keep the timing ``ms`` of ``tactic``, which launched the kernels ``names``.

        The timing is written with the others of its unit by :meth:`flush`.
        """
        i = tactic_id(tactic)
        if not self.write or i is None or names is None or not math.isfinite(ms) or ms <= 0:
            return
        table = self.kernel_ids().table()
        if not table:
            return
        kernels = {name: table.get(name, "") for name in sorted(names)}
        if any(e["kernels"] == kernels for e in self._entries(unit).get(i, ())):
            return
        entry = {"tactic": i, "ms": ms, "kernels": kernels, "time": time.time(),
                 "libraries": self.kernel_ids().libraries_of(names)}
        with self._lock:
            entries = self._pending.setdefault(unit, (description, []))[1]
            if any(e["tactic"] == i and e["kernels"] == kernels for e in entries):
                return
            entries.append(entry)
            self.written += 1

    def flush(self) -> None:
        """Write the timings that :meth:`add` kept, one file for each unit."""
        with self._lock:
            pending, self._pending = self._pending, {}
            self._flushes += 1
            name = f"{self._writer}-{self._flushes}.json"
        for unit, (description, entries) in pending.items():
            if not self.write:
                return
            directory = self.directory / ENTRIES_DIR / unit[:2] / unit
            try:
                directory.mkdir(parents=True, exist_ok=True)
                tmp = directory / f".{name}.tmp"
                with open(tmp, "w") as f:
                    json.dump({"v": FORMAT, "unit": description, "entries": entries}, f,
                              sort_keys=True)
                os.replace(tmp, directory / name)
            except OSError as e:
                logger.warning_once(f"[AutoTuner] timing cache: cannot write {directory}: {e}",
                                    key="autotuner_timing_cache_write")
                self.write = False


_PREFETCHED: Set[str] = set()


def prefetch_kernel_ids() -> None:
    """Start the computation of the kernel identity tables that the cache of
    :envvar:`TRTLLM_AUTOTUNER_TIMING_CACHE_DIR` needs, in a background process, once per process.

    A process that writes timings needs the tables of all libraries; a process that only reads
    them needs the tables of the libraries that the timings name.
    """
    path = os.environ.get(TIMING_CACHE_DIR_ENV, "").strip()
    if not path or path in _PREFETCHED:
        return
    _PREFETCHED.add(path)
    directory = Path(os.path.expanduser(path))
    write = os.environ.get(TIMING_CACHE_WRITE_ENV, "1") != "0"
    start_prefetch(directory, None if write else directory / ENTRIES_DIR)


def eligible(runner: Any, tuning_config: Any) -> bool:
    """Whether the timings of ``runner`` under ``tuning_config`` can be kept and reused: not for
    collective ops, which time with the other ranks, nor for ops kept out of the AutoTuner cache."""
    from .autotuner import DistributedTuningStrategy
    return (getattr(type(runner), "supports_timing_cache", True)
            and not tuning_config.exclude_from_cache
            and not getattr(tuning_config, "collective_graph", False)
            and tuning_config.distributed_tuning_strategy != DistributedTuningStrategy.MERGE)
