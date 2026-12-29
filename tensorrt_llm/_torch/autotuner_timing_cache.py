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
* the Python source of the runner: the files of its class and of its bases, and of the kernel
  modules that they reference (:func:`runner_fingerprint`), and the versions of the libraries that
  build kernels at run time (CuTe DSL, Triton, FlashInfer, torch);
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
import hashlib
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

from .autotuner_kernel_ids import KernelIds, canonical_name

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


def _in_kernel_package(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in _KERNEL_PACKAGES)


def _source_files(cls: type) -> List[str]:
    """The files of ``cls`` and its bases, and of the kernel modules that they reference, two
    imports deep."""
    files, queue, seen = set(), [], set()
    for base in cls.__mro__:
        module = sys.modules.get(base.__module__)
        path = getattr(module, "__file__", None)
        if (module is None or base.__module__ == "tensorrt_llm._torch.autotuner"
                or not path or not base.__module__.startswith("tensorrt_llm")):
            continue
        files.add(os.path.realpath(path))
        queue.append((module, 0))
    while queue:
        module, depth = queue.pop(0)
        if module.__name__ in seen or depth >= 2:
            continue
        seen.add(module.__name__)
        for value in list(vars(module).values()):
            target = value if isinstance(value, types.ModuleType) else sys.modules.get(
                getattr(value, "__module__", None) or "")
            if target is None or not _in_kernel_package(target.__name__):
                continue
            path = getattr(target, "__file__", None)
            if path and os.path.isfile(path):
                files.add(os.path.realpath(path))
                queue.append((target, depth + 1))
    return sorted(files)


def _file_digest(path: str) -> str:
    with _LOCK:
        if path in _FILE_DIGESTS:
            return _FILE_DIGESTS[path]
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with _LOCK:
        _FILE_DIGESTS[path] = digest
    return digest


def runner_fingerprint(cls: type) -> Optional[str]:
    """Digest of the Python source of runner class ``cls`` and of the libraries of
    :data:`_LIBRARIES`, or None when its source is not found."""
    with _LOCK:
        if cls in _FINGERPRINTS:
            return _FINGERPRINTS[cls]
    try:
        files = _source_files(cls)
        parts = [f"{cls.__module__}.{cls.__qualname__}"]
        for path in files:
            marker = path.rfind("/tensorrt_llm/")
            parts.append(f"{path[marker + 1:] if marker >= 0 else path}:{_file_digest(path)}")
        parts += [f"{name}=={_version(name)}" for name in _LIBRARIES]
        fingerprint = _digest(parts) if files else None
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


def eligible(runner: Any, tuning_config: Any) -> bool:
    """Whether the timings of ``runner`` under ``tuning_config`` can be kept and reused: not for
    collective ops, which time with the other ranks, nor for ops kept out of the AutoTuner cache."""
    from .autotuner import DistributedTuningStrategy
    return (getattr(type(runner), "supports_timing_cache", True)
            and not tuning_config.exclude_from_cache
            and not getattr(tuning_config, "collective_graph", False)
            and tuning_config.distributed_tuning_strategy != DistributedTuningStrategy.MERGE)
