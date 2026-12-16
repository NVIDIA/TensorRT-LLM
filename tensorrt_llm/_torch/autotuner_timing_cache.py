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
"""Persistent per-kernel AutoTuner timing store keyed by kernel implementation hash.

Unlike ``TLLM_AUTOTUNER_CACHE_PATH`` (which stores only the winning tactic), this
cache persists individual ``(op, shape, runner, tactic)`` timing measurements,
each tagged with a hash of the kernel implementation that produced it. On reuse:

* Unchanged tactics reuse their recorded timing without GPU profiling.
* Added or modified kernels miss because their hash does not match, are timed
  live, and their new timing overwrites any older record for that tactic.
* Removed tactics are never returned by ``get_valid_tactics()`` and are ignored.
* Winner selection always runs ``argmin`` over the current valid tactic set,
  while ``AutoTuner``'s existing distributed strategies (``BROADCAST``,
  ``PARALLEL``) guarantee cross-rank agreement even across nodes.

Topology-dependent collective operations (``DistributedTuningStrategy.MERGE`` or
runners with ``supports_timing_cache = False``) are excluded.
"""

from __future__ import annotations

import csv
import enum
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import struct
import sys
import threading
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tensorrt_llm.logger import logger

#: Directory holding per-kernel AutoTuner timing files (set by ``tensorrt_llm.kernel_cache``).
AUTOTUNER_TIMING_CACHE_DIR_ENV = "TRTLLM_AUTOTUNER_TIMING_CACHE_DIR"
#: Kill switch to disable persistent kernel timing reuse even when the directory is configured.
DISABLE_AUTOTUNER_TIMING_CACHE_ENV = "TRTLLM_DISABLE_AUTOTUNER_TIMING_CACHE"

FORMAT_VERSION = 1

_NATIVE_MARKERS = (
    b"torch.classes.trtllm",
    b"torch.ops.trtllm",
    b"tensorrt_llm.bindings",
    b"_TrtllmGenMoERunner",
    b"trtllm_gen",
)
_TRTLLM_GEN_MARKERS = (b"trtllm_gen", b"_TrtllmGenMoERunner")
_DEEP_GEMM_MARKERS = (b"deep_gemm",)
_FLASHINFER_MARKERS = (b"flashinfer",)
_TRITON_MARKERS = (b"triton",)
_CUTE_MARKERS = (b"cutlass", b"cute.")

# Kernel-bearing subpackages under tensorrt_llm/_torch whose imported modules
# are folded into a runner's source fingerprint.
_KERNEL_SUBPACKAGES = (
    "tensorrt_llm._torch.custom_ops",
    "tensorrt_llm._torch.cute_dsl_kernels",
    "tensorrt_llm._torch.moe",
    "tensorrt_llm._torch.modules",
    "tensorrt_llm._torch.attention",
    "tensorrt_llm._torch.modeling_v2",
    "tensorrt_llm._torch.visual_gen",
    "tensorrt_llm._torch.peft",
    "tensorrt_llm._torch.locality_domain",
)

# Process-level memoization for file, native-library, and runner-class digests.
_CACHE_LOCK = threading.Lock()
_FILE_DIGEST_CACHE: Dict[Tuple[str, int, int], Tuple[str, bytes]] = {}
_RUNNER_CLASS_HASH_CACHE: Dict[type, Optional[str]] = {}
_NATIVE_DIGEST_CACHE: Optional[Dict[str, Optional[str]]] = None
_DIST_VERSION_CACHE: Dict[str, str] = {}
_DEVICE_INFO_CACHE: Dict[int, Tuple[str, str]] = {}


def _clear_hash_caches() -> None:
    """Clear memoized kernel hashes (intended for tests)."""
    global _NATIVE_DIGEST_CACHE
    with _CACHE_LOCK:
        _FILE_DIGEST_CACHE.clear()
        _RUNNER_CLASS_HASH_CACHE.clear()
        _NATIVE_DIGEST_CACHE = None
        _DIST_VERSION_CACHE.clear()
        _DEVICE_INFO_CACHE.clear()


def _dist_version(name: str) -> str:
    with _CACHE_LOCK:
        cached = _DIST_VERSION_CACHE.get(name)
        if cached is not None:
            return cached
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        version = "none"
    with _CACHE_LOCK:
        _DIST_VERSION_CACHE[name] = version
    return version


def _read_elf_build_id(path: Path) -> Optional[str]:
    """Read the ELF64 ``NT_GNU_BUILD_ID`` note from ``path`` without reading the whole binary."""
    try:
        with open(path, "rb") as f:
            header = f.read(64)
            if len(header) < 64 or header[:4] != b"\x7fELF" or header[4] != 2:
                return None
            endian = "<" if header[5] == 1 else ">"
            e_phoff = struct.unpack(f"{endian}Q", header[32:40])[0]
            e_phentsize, e_phnum = struct.unpack(f"{endian}HH", header[54:58])
            if e_phentsize < 56 or e_phnum == 0 or e_phnum > 512:
                return None
            f.seek(e_phoff)
            phdrs = f.read(e_phentsize * e_phnum)
            for i in range(e_phnum):
                off = i * e_phentsize
                p_type, _p_flags, p_offset, _v, _p, p_filesz = struct.unpack(
                    f"{endian}IIQQQQ", phdrs[off : off + 40]
                )
                # PT_NOTE == 4
                if p_type != 4 or p_filesz == 0 or p_filesz > 1 << 20:
                    continue
                f.seek(p_offset)
                notes = f.read(p_filesz)
                pos = 0
                while pos + 12 <= len(notes):
                    namesz, descsz, ntype = struct.unpack(f"{endian}III", notes[pos : pos + 12])
                    pos += 12
                    name_end = pos + namesz
                    desc_start = (name_end + 3) & ~3
                    desc_end = desc_start + descsz
                    if desc_end > len(notes):
                        break
                    # NT_GNU_BUILD_ID == 3
                    if ntype == 3 and notes[pos:name_end].rstrip(b"\x00") == b"GNU":
                        return notes[desc_start:desc_end].hex()
                    pos = (desc_end + 3) & ~3
    except OSError:
        return None
    return None


def _compute_native_digests() -> Dict[str, Optional[str]]:
    """Compute digests of installed TensorRT-LLM native binaries and kernel headers.

    In a wheel install, reads SHA-256 hashes directly from ``RECORD`` (zero `.so` reads).
    In an editable/source install without ``RECORD``, falls back to ELF ``NT_GNU_BUILD_ID``
    for ``libth_common.so`` / ``libtensorrt_llm.so`` / ``bindings*.so``.
    """
    global _NATIVE_DIGEST_CACHE
    with _CACHE_LOCK:
        if _NATIVE_DIGEST_CACHE is not None:
            return _NATIVE_DIGEST_CACHE

    import tensorrt_llm

    package_dir = Path(tensorrt_llm.__file__).resolve().parent
    libs_hash = hashlib.sha256()
    trtllm_gen_hash = hashlib.sha256()
    deep_gemm_hash = hashlib.sha256()
    libs_count = trtllm_gen_count = deep_gemm_count = 0

    record_rows: List[Tuple[str, str]] = []
    try:
        dist = importlib.metadata.distribution("tensorrt_llm")
        located = dist.locate_file(package_dir.name)
        if os.path.realpath(located) == os.path.realpath(package_dir):
            text = dist.read_text("RECORD") or ""
            for row in csv.reader(text.splitlines()):
                if len(row) >= 2 and row[1].startswith("sha256="):
                    record_rows.append((row[0], row[1]))
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        record_rows = []

    if record_rows:
        for name, recorded in sorted(record_rows):
            if "/__pycache__/" in name:
                continue
            if name.startswith("tensorrt_llm/libs/") or (
                name.startswith("tensorrt_llm/bindings") and ".so" in name
            ):
                libs_hash.update(f"{name}\0{recorded}\n".encode())
                libs_count += 1
            elif name.startswith("tensorrt_llm/include/trtllm_gen_kernels/"):
                trtllm_gen_hash.update(f"{name}\0{recorded}\n".encode())
                trtllm_gen_count += 1
            elif name.startswith("tensorrt_llm/deep_gemm/"):
                deep_gemm_hash.update(f"{name}\0{recorded}\n".encode())
                deep_gemm_count += 1
    else:
        # Source / editable install: read ELF Build-IDs of the native libraries.
        candidates: List[Path] = []
        libs_dir = package_dir / "libs"
        if libs_dir.is_dir():
            candidates.extend(sorted(libs_dir.glob("*.so*")))
        candidates.extend(sorted(package_dir.glob("bindings*.so")))
        for so_path in candidates:
            if so_path.is_symlink() or not so_path.is_file():
                continue
            build_id = _read_elf_build_id(so_path)
            if build_id is None:
                continue
            rel = so_path.relative_to(package_dir).as_posix()
            libs_hash.update(f"{rel}\0buildid={build_id}\n".encode())
            libs_count += 1

    result: Dict[str, Optional[str]] = {
        "libs": libs_hash.hexdigest()[:24] if libs_count else None,
        "trtllm_gen": trtllm_gen_hash.hexdigest()[:16] if trtllm_gen_count else None,
        "deep_gemm": deep_gemm_hash.hexdigest()[:16] if deep_gemm_count else None,
    }
    with _CACHE_LOCK:
        _NATIVE_DIGEST_CACHE = result
    return result


def _file_digest_and_bytes(path: str) -> Optional[Tuple[str, bytes]]:
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except OSError:
        return None
    cache_key = (real, st.st_size, st.st_mtime_ns)
    with _CACHE_LOCK:
        cached = _FILE_DIGEST_CACHE.get(cache_key)
        if cached is not None:
            return cached
    try:
        data = Path(real).read_bytes()
    except OSError:
        return None
    digest = hashlib.sha256(data).hexdigest()
    entry = (digest, data)
    with _CACHE_LOCK:
        _FILE_DIGEST_CACHE[cache_key] = entry
    return entry


def _is_kernel_module(mod_name: str) -> bool:
    return any(
        mod_name == prefix or mod_name.startswith(prefix + ".") for prefix in _KERNEL_SUBPACKAGES
    )


def _collect_runner_source_files(cls: type) -> Optional[List[str]]:
    """Collect the Python source files that implement ``cls`` and its kernel imports."""
    files: set[str] = set()
    seed_modules: List[types.ModuleType] = []

    for base in cls.__mro__:
        mod_name = getattr(base, "__module__", "")
        if not mod_name or mod_name == "builtins" or mod_name.startswith("abc"):
            continue
        if mod_name == "tensorrt_llm._torch.autotuner":
            continue
        mod = sys.modules.get(mod_name)
        src: Optional[str] = None
        try:
            src = inspect.getsourcefile(base)
        except TypeError:
            src = None
        if not src and mod is not None:
            src = getattr(mod, "__file__", None)
        if src and os.path.isfile(src):
            files.add(os.path.realpath(src))
            if mod is not None:
                seed_modules.append(mod)

    if not files:
        return None

    # Walk direct + 1-hop kernel module imports referenced from the runner's modules.
    visited_mods: set[str] = set()
    queue: List[Tuple[types.ModuleType, int]] = [(m, 0) for m in seed_modules]
    while queue:
        mod, depth = queue.pop(0)
        mod_name = getattr(mod, "__name__", "")
        if mod_name in visited_mods:
            continue
        visited_mods.add(mod_name)
        if depth >= 2:
            continue
        for value in vars(mod).values():
            target_mod: Optional[types.ModuleType] = None
            if isinstance(value, types.ModuleType):
                target_mod = value
            else:
                val_mod_name = getattr(value, "__module__", None)
                if isinstance(val_mod_name, str) and _is_kernel_module(val_mod_name):
                    target_mod = sys.modules.get(val_mod_name)
            if target_mod is None:
                continue
            tname = getattr(target_mod, "__name__", "")
            if not _is_kernel_module(tname) or tname in visited_mods:
                continue
            tfile = getattr(target_mod, "__file__", None)
            if tfile and os.path.isfile(tfile):
                files.add(os.path.realpath(tfile))
                queue.append((target_mod, depth + 1))

    return sorted(files)


def _runner_class_fingerprint(cls: type) -> Optional[str]:
    """Compute a stable SHA-256 fingerprint of ``cls``'s kernel code and backing libraries."""
    with _CACHE_LOCK:
        if cls in _RUNNER_CLASS_HASH_CACHE:
            return _RUNNER_CLASS_HASH_CACHE[cls]

    source_files = _collect_runner_source_files(cls)
    if not source_files:
        with _CACHE_LOCK:
            _RUNNER_CLASS_HASH_CACHE[cls] = None
        return None

    h = hashlib.sha256()
    h.update(f"cls:{cls.__module__}.{cls.__qualname__}\n".encode())
    uses_native = False
    uses_trtllm_gen = False
    uses_deep_gemm = False
    uses_flashinfer = False
    uses_triton = False
    uses_cute = False

    for filepath in source_files:
        entry = _file_digest_and_bytes(filepath)
        if entry is None:
            with _CACHE_LOCK:
                _RUNNER_CLASS_HASH_CACHE[cls] = None
            return None
        digest, data = entry
        # Key by basename/package-relative suffix rather than install prefix so
        # identical wheels installed at different paths hash identically.
        rel = filepath
        marker = "/tensorrt_llm/"
        idx = filepath.rfind(marker)
        if idx >= 0:
            rel = filepath[idx + 1 :]
        else:
            rel = os.path.basename(filepath)
        h.update(f"py:{rel}\0{digest}\n".encode())
        if not uses_native and any(m in data for m in _NATIVE_MARKERS):
            uses_native = True
        if not uses_trtllm_gen and any(m in data for m in _TRTLLM_GEN_MARKERS):
            uses_trtllm_gen = True
        if not uses_deep_gemm and any(m in data for m in _DEEP_GEMM_MARKERS):
            uses_deep_gemm = True
        if not uses_flashinfer and any(m in data for m in _FLASHINFER_MARKERS):
            uses_flashinfer = True
        if not uses_triton and any(m in data for m in _TRITON_MARKERS):
            uses_triton = True
        if not uses_cute and any(m in data for m in _CUTE_MARKERS):
            uses_cute = True

    if uses_native or uses_trtllm_gen or uses_deep_gemm:
        native = _compute_native_digests()
        if uses_native:
            if native["libs"] is None:
                with _CACHE_LOCK:
                    _RUNNER_CLASS_HASH_CACHE[cls] = None
                return None
            h.update(f"native_libs:{native['libs']}\n".encode())
        if uses_trtllm_gen and native["trtllm_gen"] is not None:
            h.update(f"trtllm_gen:{native['trtllm_gen']}\n".encode())
        if uses_deep_gemm and native["deep_gemm"] is not None:
            h.update(f"deep_gemm:{native['deep_gemm']}\n".encode())

    if uses_flashinfer:
        h.update(f"flashinfer:{_dist_version('flashinfer-python')}\n".encode())
    if uses_triton:
        h.update(f"triton:{_dist_version('triton')}\n".encode())
    if uses_cute:
        h.update(
            f"cute:{_dist_version('nvidia-cutlass-dsl')}:{_dist_version('nvidia-cutlass-dsl-libs-base')}\n".encode()
        )

    fp = h.hexdigest()[:32]
    with _CACHE_LOCK:
        _RUNNER_CLASS_HASH_CACHE[cls] = fp
    return fp


def _canonicalize_value(value: Any) -> Tuple[bool, Any]:
    """Convert a tactic or key value to deterministic JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        if isinstance(value, str) and " at 0x" in value:
            return False, None
        return True, value
    if isinstance(value, float):
        if not math.isfinite(value):
            return False, None
        return True, value
    if isinstance(value, enum.Enum):
        ok, inner = _canonicalize_value(value.value)
        if not ok:
            return False, None
        return True, {"__enum__": f"{type(value).__qualname__}.{value.name}", "v": inner}
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            ok, c = _canonicalize_value(item)
            if not ok:
                return False, None
            out.append(c)
        return True, out
    if isinstance(value, dict):
        out_dict = {}
        for k, v in value.items():
            if not isinstance(k, str):
                return False, None
            ok, c = _canonicalize_value(v)
            if not ok:
                return False, None
            out_dict[k] = c
        return True, out_dict
    rep = repr(value)
    if " at 0x" in rep:
        return False, None
    return True, {"__repr__": rep}


def canonical_tactic_id(runner: Any, tactic: Any) -> Optional[str]:
    """Deterministic string identifier for ``tactic`` on ``runner``, or ``None`` if unstable."""
    ok, canon = _canonicalize_value(tactic)
    if not ok:
        return None
    tac_repr = json.dumps(canon, sort_keys=True, separators=(",", ":"))
    tactic_name: Optional[str] = None
    fn = getattr(runner, "tactic_name", None)
    if callable(fn):
        try:
            tactic_name = fn(tactic)
        except Exception:  # noqa: BLE001 - fall back to tactic value alone
            tactic_name = None
    if tactic_name is not None:
        if not isinstance(tactic_name, str) or " at 0x" in tactic_name:
            return None
        return json.dumps([tactic_name, tac_repr], separators=(",", ":"))
    return tac_repr


def default_kernel_hash(runner: Any, tactic: Any, profile: Any) -> Optional[str]:
    """Default per-kernel hash combining runner kernel sources, native libs, and tactic ID."""
    cls = type(runner)
    if not getattr(cls, "supports_timing_cache", True):
        return None
    tactic_id = canonical_tactic_id(runner, tactic)
    if tactic_id is None:
        return None
    class_fp = _runner_class_fingerprint(cls)
    if class_fp is None:
        return None
    return hashlib.sha256(f"{class_fp}\0{tactic_id}".encode()).hexdigest()[:32]


def _device_identity() -> Tuple[str, str]:
    """``(device_name, compute_cap)`` of the current CUDA device, or ``('cpu', '0.0')``."""
    try:
        import torch

        if not torch.cuda.is_available():
            return ("cpu", "0.0")
        idx = torch.cuda.current_device()
        with _CACHE_LOCK:
            cached = _DEVICE_INFO_CACHE.get(idx)
            if cached is not None:
                return cached
        props = torch.cuda.get_device_properties(idx)
        info = (props.name, f"{props.major}.{props.minor}")
        with _CACHE_LOCK:
            _DEVICE_INFO_CACHE[idx] = info
        return info
    except Exception:  # noqa: BLE001
        return ("unknown", "0.0")


class AutoTunerTimingCache:
    """Disk-backed per-kernel timing cache stored under ``TRTLLM_AUTOTUNER_TIMING_CACHE_DIR``.

    Each ``(op, runner, runner_uid, profile_shapes, dtypes, timing_ctx)`` maps to one
    sharded JSON file ``<shard>/<unit_digest>.json`` containing per-tactic records::

        {
            "v": 1,
            "op": "<custom_op>",
            "runner": "<runner_name>",
            "tactics": {
                "<tactic_id>": {"h": "<kernel_hash>", "ms": 0.4231, "ts": 1765768800000000000}
            },
        }

    Reads do not rewrite files (preserving ``mtime < loaded_at`` so ``kernel_cache store``
    tracks hits as ``used`` without re-uploading). Writes acquire an advisory ``flock``
    and atomically merge per-tactic entries with newest ``ts`` winning.
    """

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        # unit_digest -> loaded tactics dict {tactic_id: {"h": str, "ms": float, "ts": int}}
        self._loaded: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # unit_digest -> (custom_op, runner_name) metadata for disk writes
        self._meta: Dict[str, Tuple[str, str]] = {}

    @classmethod
    def from_env(cls) -> Optional["AutoTunerTimingCache"]:
        if os.environ.get(DISABLE_AUTOTUNER_TIMING_CACHE_ENV, "0") == "1":
            return None
        path = os.environ.get(AUTOTUNER_TIMING_CACHE_DIR_ENV, "").strip()
        if not path:
            return None
        return cls(Path(os.path.expanduser(path)))

    def clear_memory(self) -> None:
        with self._lock:
            self._loaded.clear()
            self._meta.clear()

    def _unit_path(self, unit_digest: str) -> Path:
        return self.cache_dir / unit_digest[:2] / f"{unit_digest}.json"

    def _lock_path(self, unit_digest: str) -> Path:
        return self.cache_dir / unit_digest[:2] / f".{unit_digest}.lock"

    def make_unit_key(
        self,
        custom_op: str,
        runner: Any,
        input_tensors: List[Any],
        profile_shapes: Tuple[Tuple[int, ...], ...],
        timing_ctx: Dict[str, Any],
    ) -> Optional[str]:
        """Compute the sharded unit digest for ``(custom_op, runner, profile, timing_ctx)``."""
        cls = type(runner)
        if not getattr(cls, "supports_timing_cache", True):
            return None
        uid_str = str(runner.unique_id())
        if " at 0x" in uid_str:
            return None
        space = runner.tactic_space_key()
        space_str = str(space) if space is not None else ""
        if " at 0x" in space_str:
            return None

        dtypes: List[str] = []
        contiguous: List[Optional[bool]] = []
        for t in input_tensors:
            if t is None:
                dtypes.append("None")
                contiguous.append(None)
            elif hasattr(t, "dtype") and hasattr(t, "is_contiguous"):
                dtypes.append(str(t.dtype))
                try:
                    contiguous.append(bool(t.is_contiguous()))
                except Exception:  # noqa: BLE001
                    contiguous.append(None)
            else:
                dtypes.append(type(t).__name__)
                contiguous.append(None)

        payload = {
            "v": FORMAT_VERSION,
            "op": custom_op,
            "runner": f"{cls.__module__}.{cls.__qualname__}",
            "uid": uid_str,
            "space": space_str,
            "shapes": [list(s) if s is not None else None for s in profile_shapes],
            "dtypes": dtypes,
            "contiguous": contiguous,
            "ctx": timing_ctx,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:32]
        with self._lock:
            self._meta[digest] = (custom_op, cls.__name__)
        return digest

    def _load_unit(self, unit_digest: str) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            cached = self._loaded.get(unit_digest)
            if cached is not None:
                return cached

        tactics: Dict[str, Dict[str, Any]] = {}
        path = self._unit_path(unit_digest)
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if (
                isinstance(data, dict)
                and data.get("v") == FORMAT_VERSION
                and isinstance(data.get("tactics"), dict)
            ):
                for tac_id, entry in data["tactics"].items():
                    if (
                        isinstance(tac_id, str)
                        and isinstance(entry, dict)
                        and isinstance(entry.get("h"), str)
                        and isinstance(entry.get("ms"), (int, float))
                        and math.isfinite(entry["ms"])
                        and entry["ms"] > 0
                    ):
                        ts = entry.get("ts", 0)
                        tactics[tac_id] = {
                            "h": entry["h"],
                            "ms": float(entry["ms"]),
                            "ts": int(ts) if isinstance(ts, int) else 0,
                        }
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as exc:
            logger.warning_once(
                f"[Autotuner] Ignoring unreadable timing cache file {path}: {exc}",
                key=("timing_cache_read_error", str(path)),
            )

        with self._lock:
            existing = self._loaded.get(unit_digest)
            if existing is None:
                self._loaded[unit_digest] = tactics
                return tactics
            # Merge into existing in-memory entries (newer ts wins).
            for tac_id, entry in tactics.items():
                prev = existing.get(tac_id)
                if prev is None or entry["ts"] > prev["ts"]:
                    existing[tac_id] = entry
            return existing

    def lookup(
        self,
        unit_digest: str,
        tactic_id: str,
        kernel_hash: str,
    ) -> Optional[float]:
        """Return cached ``time_ms`` iff ``kernel_hash`` matches, else ``None``."""
        tactics = self._load_unit(unit_digest)
        with self._lock:
            entry = tactics.get(tactic_id)
            if entry is not None and entry["h"] == kernel_hash:
                return entry["ms"]
        return None

    def put_in_memory(
        self,
        unit_digest: str,
        tactic_id: str,
        kernel_hash: str,
        time_ms: float,
        ts_ns: int,
    ) -> None:
        """Record a measured timing in memory (newer ``ts_ns`` overwrites older)."""
        if not (isinstance(time_ms, (int, float)) and math.isfinite(time_ms) and time_ms > 0):
            return
        tactics = self._load_unit(unit_digest)
        with self._lock:
            prev = tactics.get(tactic_id)
            if prev is None or ts_ns >= prev["ts"]:
                tactics[tactic_id] = {
                    "h": kernel_hash,
                    "ms": float(time_ms),
                    "ts": int(ts_ns),
                }

    def flush_entries(
        self,
        entries: List[Tuple[str, str, str, str, str, float, int]],
    ) -> None:
        """Atomically merge and write ``(unit_digest, op, runner, tactic_id, hash, ms, ts)`` records."""
        if not entries:
            return
        by_unit: Dict[str, List[Tuple[str, str, str, str, float, int]]] = {}
        for unit_digest, op, runner_name, tac_id, khash, ms, ts in entries:
            if not (isinstance(ms, (int, float)) and math.isfinite(ms) and ms > 0):
                continue
            by_unit.setdefault(unit_digest, []).append(
                (op, runner_name, tac_id, khash, float(ms), int(ts))
            )
            self.put_in_memory(unit_digest, tac_id, khash, float(ms), int(ts))

        for unit_digest, items in by_unit.items():
            self._write_unit(unit_digest, items)

    def _write_unit(
        self,
        unit_digest: str,
        items: List[Tuple[str, str, str, str, float, int]],
    ) -> None:
        path = self._unit_path(unit_digest)
        lock_path = self._lock_path(unit_digest)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(lock_path, "a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    tactics: Dict[str, Dict[str, Any]] = {}
                    op_name, runner_name = items[-1][0], items[-1][1]
                    if path.is_file():
                        try:
                            existing = json.loads(path.read_text(encoding="utf-8"))
                            if (
                                isinstance(existing, dict)
                                and existing.get("v") == FORMAT_VERSION
                                and isinstance(existing.get("tactics"), dict)
                            ):
                                for tid, rec in existing["tactics"].items():
                                    if (
                                        isinstance(tid, str)
                                        and isinstance(rec, dict)
                                        and isinstance(rec.get("h"), str)
                                        and isinstance(rec.get("ms"), (int, float))
                                        and math.isfinite(rec["ms"])
                                        and rec["ms"] > 0
                                    ):
                                        tactics[tid] = {
                                            "h": rec["h"],
                                            "ms": float(rec["ms"]),
                                            "ts": int(rec.get("ts", 0))
                                            if isinstance(rec.get("ts", 0), int)
                                            else 0,
                                        }
                        except (OSError, ValueError, TypeError):
                            tactics = {}

                    changed = False
                    for _op, _rn, tac_id, khash, ms, ts in items:
                        prev = tactics.get(tac_id)
                        if prev is None or ts >= prev["ts"]:
                            new_rec = {"h": khash, "ms": ms, "ts": ts}
                            if prev != new_rec:
                                tactics[tac_id] = new_rec
                                changed = True

                    if not changed and path.is_file():
                        return

                    payload = {
                        "v": FORMAT_VERSION,
                        "op": op_name,
                        "runner": runner_name,
                        "tactics": tactics,
                    }
                    tmp = path.with_name(
                        f".tmp.{unit_digest}.{os.getpid()}.{threading.get_ident()}"
                    )
                    try:
                        tmp.write_text(
                            json.dumps(payload, sort_keys=True, separators=(",", ":")),
                            encoding="utf-8",
                        )
                        os.chmod(tmp, 0o644)
                        os.replace(tmp, path)
                    finally:
                        tmp.unlink(missing_ok=True)
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            logger.warning_once(
                f"[Autotuner] Failed to write timing cache file {path}: {exc}",
                key=("timing_cache_write_error", str(path.parent)),
            )


def build_timing_context(
    *,
    use_cold_l2_cache: bool,
    cold_l2_flush_bytes: int,
    use_cuda_graph: bool,
    use_global_timer: bool,
) -> Dict[str, Any]:
    """Environment and profiling parameters that affect measured kernel runtimes."""
    device_name, compute_cap = _device_identity()
    return {
        "device": device_name,
        "cc": compute_cap,
        "cold_l2": bool(use_cold_l2_cache),
        "flush_bytes": int(cold_l2_flush_bytes) if use_cold_l2_cache else 0,
        "cuda_graph": bool(use_cuda_graph),
        "global_timer": bool(use_global_timer),
        "pdl": os.environ.get("TRTLLM_ENABLE_PDL", os.environ.get("TLLM_ENABLE_PDL", "")),
        "dummy_dist": os.environ.get("TRTLLM_AUTOTUNE_DUMMY_DISTRIBUTION", ""),
    }
