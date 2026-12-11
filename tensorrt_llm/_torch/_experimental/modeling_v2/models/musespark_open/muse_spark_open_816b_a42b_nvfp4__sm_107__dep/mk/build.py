# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build and load a megakernel region's CUDA source at run time (``sm_107a``).

A region's ``.cu`` sources (which include ``common/*.cuh``) are compiled with
``torch.utils.cpp_extension.load(is_python_module=False)`` into one shared library per
(region, compile mode, source digest), and their ``extern "C"`` entry points are called through
``ctypes``, as the TEP megakernel's ``library.py`` does. No TRT-LLM C++ rebuild is involved: the
sources ride the target's Python package.

The library key is a digest of every source and header byte, the compile flags and the target
arch, so a changed header always yields a new library.

Where a library comes from, in order:

1. ``MUSESPARK_OPEN_DEP_MK_EXT_DIR`` (``PREBUILT_ENV``): a read-only directory of prebuilt
   libraries named ``<extension>-<key>.so``. A deployed rank loads its library from there and
   never compiles, so the ranks of a deployment never build concurrently on a shared
   filesystem. A library missing there is an error that names the key this tree's sources
   give and the keys the directory holds: the libraries must be built from the same tree.
2. A build into this process's build directory (``TORCH_EXTENSIONS_DIR`` or torch's default,
   under a per-key subdirectory), optionally published into a writable prebuilt directory with
   ``publish``.

Compile modes: ``check`` (assertions and watchdogs on) and ``lean`` (``-DDEP_MK_LEAN=1``: no
checks, no stamps).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.retired_env import check_retired_env

#: The headers every region includes (``#include "common/<name>"`` from ``mk/``).
COMMON_DIR = Path(__file__).resolve().parent / "common"
MK_DIR = COMMON_DIR.parent

#: The directory of prebuilt libraries a deployed rank loads from (read-only). When it is set, a
#: library missing from it is an error instead of a build.
PREBUILT_ENV = "MUSESPARK_OPEN_DEP_MK_EXT_DIR"
#: Retired switches of the prebuilt directory; a set one raises.
RETIRED_ENVS: Mapping[str, str] = {
    "MUSESPARK_OPEN_DEP_MK_EXT_REQUIRE": f"{PREBUILT_ENV}=<dir> (a set directory requires its "
    "libraries)",
}

NVCC_FLAGS: Tuple[str, ...] = (
    "-O3",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "-lineinfo",
)

#: Compile mode -> extra flags.
MODES: Mapping[str, Tuple[str, ...]] = {
    "check": ("-DDEP_MK_LEAN=0", "-DDEP_MK_STAMPS=0"),
    "lean": ("-DDEP_MK_LEAN=1", "-DDEP_MK_STAMPS=0"),
}

_LOCK = threading.Lock()
_LOADED: Dict[Tuple[str, str], ctypes.CDLL] = {}


def arch_target(capability: Optional[Tuple[int, int]] = None) -> str:
    """The arch-specific target of ``capability`` (the current device by default).

    Raises:
        RuntimeError: on a device the regions are not written for.
    """
    major, minor = capability if capability is not None else torch.cuda.get_device_capability()
    if (major, minor) == (10, 7):
        return "107a"
    raise RuntimeError(f"the DEP megakernel regions are built for sm_107a, not sm_{major}{minor}")


def _files(sources: Sequence[Path], include_dirs: Sequence[Path]) -> Iterable[Path]:
    seen = set()
    for path in list(sources) + sorted(
        p for d in [COMMON_DIR, *include_dirs] for p in Path(d).glob("*.cuh")
    ):
        path = Path(path).resolve()
        if path not in seen:
            seen.add(path)
            yield path


def library_key(
    sources: Sequence[Path],
    mode: str,
    target: str,
    flags: Sequence[str] = (),
    include_dirs: Sequence[Path] = (),
) -> str:
    """The digest a library is named by: every source / header byte, the flags and the arch."""
    h = hashlib.sha256()
    for path in _files(sources, include_dirs):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    h.update(repr((tuple(NVCC_FLAGS), tuple(MODES[mode]), tuple(flags), target)).encode())
    return h.hexdigest()[:16]


def extension_name(region: str, mode: str, target: str) -> str:
    """The torch extension (and library file) name of a region build."""
    return f"dep_mk_{region}_sm{target}_{mode}"


def _prebuilt(name: str, key: str) -> Optional[Path]:
    check_retired_env(RETIRED_ENVS, context="[musespark_open dep] megakernel build:")
    root = os.environ.get(PREBUILT_ENV, "").strip()
    if not root:
        return None
    path = Path(root) / f"{name}-{key}.so"
    if path.is_file():
        return path
    held = sorted(p.name[len(name) + 1 : -len(".so")] for p in Path(root).glob(f"{name}-*.so"))
    raise RuntimeError(
        f"{PREBUILT_ENV}={root} has no {path.name}: the sources of this tree give {name} the "
        f"library key {key}, and the directory holds "
        f"{'the keys ' + ', '.join(held) if held else 'no ' + name + ' library'}. The prebuilt "
        f"libraries must be built from this tree (build, then build.publish into {PREBUILT_ENV}), "
        f"or leave {PREBUILT_ENV} unset to build at run time"
    )


def build(
    region: str,
    sources: Sequence[Path],
    mode: str = "check",
    flags: Sequence[str] = (),
    include_dirs: Sequence[Path] = (),
    verbose: bool = False,
) -> Path:
    """The shared library of ``region``'s ``sources`` in ``mode``: prebuilt, or built now.

    Raises:
        RuntimeError: an unsupported device, a required prebuilt library that is missing, or
            a compile error.
    """
    if mode not in MODES:
        raise ValueError(f"unknown compile mode {mode!r}; expected one of {sorted(MODES)}")
    target = arch_target()
    sources = [Path(s).resolve() for s in sources]
    key = library_key(sources, mode, target, flags, include_dirs)
    name = extension_name(region, mode, target)
    prebuilt = _prebuilt(name, key)
    if prebuilt is not None:
        return prebuilt
    from torch.utils.cpp_extension import _get_build_directory, load

    build_dir = Path(_get_build_directory(f"{name}-{key}", verbose)) / "b"
    build_dir.mkdir(parents=True, exist_ok=True)
    path = load(
        name=name,
        sources=[str(s) for s in sources],
        extra_cuda_cflags=list(NVCC_FLAGS)
        + list(MODES[mode])
        + list(flags)
        + [f"-gencode=arch=compute_{target},code=sm_{target}", f"-I{MK_DIR}"]
        + [f"-I{Path(d).resolve()}" for d in include_dirs],
        extra_include_paths=[str(MK_DIR)] + [str(Path(d).resolve()) for d in include_dirs],
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=verbose,
    )
    out = Path(str(path))
    # The build names the library ``<name>.so``; keep a copy under its key so that ``publish``
    # and a later load find exactly this build.
    keyed = build_dir / f"{name}-{key}.so"
    if not keyed.exists():
        shutil.copy2(out, keyed)
    return keyed


def publish(library: Path, directory: Path) -> Path:
    """Copy a built library into a prebuilt directory (``PREBUILT_ENV`` of the deployed ranks)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / Path(library).name
    tmp = dst.with_suffix(f".tmp{os.getpid()}")
    shutil.copy2(library, tmp)
    os.replace(tmp, dst)
    return dst


def load_library(
    region: str,
    sources: Sequence[Path],
    mode: str = "check",
    flags: Sequence[str] = (),
    include_dirs: Sequence[Path] = (),
) -> ctypes.CDLL:
    """``build``'s library opened with ``ctypes`` (one handle per library and process)."""
    with _LOCK:
        path = build(region, sources, mode, flags, include_dirs)
        handle = _LOADED.get((region, str(path)))
        if handle is None:
            handle = ctypes.CDLL(str(path))
            _LOADED[(region, str(path))] = handle
        return handle
