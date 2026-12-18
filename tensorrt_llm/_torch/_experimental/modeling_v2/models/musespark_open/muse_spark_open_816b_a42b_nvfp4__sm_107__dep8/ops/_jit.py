# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The machinery the target's JIT-built CUDA libraries share: build, digest, per-process cache and
the agreed load.

Each library is a ``Spec``: its name, the directory of its sources, the sources (the first is the
translation unit, the rest the files it includes), its nvcc flags, its host compiler flags and
defines, and whether the source directory is on the include path. ``build`` compiles it with
``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's extension build
root (``TORCH_EXTENSIONS_DIR``), passing each library exactly its own flags (no flag is shared
between libraries: a kernel's register allocation can depend on them), for the device's
architecture-specific target (``ARCH_TARGETS``: sm_103a on GB300, sm_107a on VR). The library name
is ``<name>_sm<target>_<digest>`` (``..._sm107a_<digest>`` on VR, as before sm103 was added), the
digest 12 hex digits of SHA-256 over the sources (name and bytes) and the flags, so a changed source
or flag never loads a stale build. ``load`` builds, loads and binds a library once per process
(the binding is the library module's own ``ctypes`` code); ``load_agreed`` does it on every rank of
the TP group and agrees on the outcome, so a rank whose build fails does not leave its peers
waiting in a collective it cannot run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Tuple

import torch

#: The log tag of the target (``dispatch.TAG``; op modules do not import ``dispatch``).
TAG = "[musespark_open]"


@dataclasses.dataclass(frozen=True)
class Spec:
    """One JIT-built library and exactly the flags it is built with."""

    library_name: str
    source_dir: pathlib.Path
    #: The translation unit first, then every file it includes (all digested).
    sources: Tuple[str, ...]
    nvcc_flags: Tuple[str, ...]
    #: Host compiler flags (``extra_cflags``); digested after the nvcc flags.
    host_flags: Tuple[str, ...] = ()
    #: Extra nvcc flags after the arch flag (e.g. a test build's define); digested last.
    defines: Tuple[str, ...] = ()
    #: Whether the source directory is on the include path (the translation unit includes the rest).
    include_source_dir: bool = True
    #: Whether every source is handed to the compiler (a library of one translation unit per file).
    compile_all_sources: bool = False
    #: Linker flags (``extra_ldflags``), e.g. a host-code library linked to the engine's own library;
    #: digested after the defines (an empty tuple leaves every other library's digest as it was).
    ld_flags: Tuple[str, ...] = ()
    #: What the library is, for the errors (``"the dep8 all-to-all kernels"``).
    what: str = "the dep8 kernels"


#: The nvcc target of each GPU the libraries built here are written for (compute capability ->
#: ``<sm>a``). Their sources use sm_90+ PTX only (system-scope acquire / release, cp.async,
#: griddepcontrol; no tcgen05), so one source builds for both. A library with an ISA of one GPU
#: (the owned context FMHA's K = 64 FP8 MMA, the sliding-window kernel) carries its own arch function.
ARCH_TARGETS: Dict[Tuple[int, int], str] = {(10, 3): "103a", (10, 7): "107a"}


def arch_target(what: str) -> str:
    """The device's ``ARCH_TARGETS`` entry (``103a`` on sm_103, ``107a`` on sm_107); other devices are refused."""
    capability = tuple(torch.cuda.get_device_capability())
    target = ARCH_TARGETS.get(capability)
    if target is None:
        raise RuntimeError(
            f"{what}: built for sm_{'/sm_'.join(ARCH_TARGETS.values())} only, "
            f"not sm_{capability[0]}{capability[1]}"
        )
    return target


def source_digest(spec: Spec) -> str:
    """12 hex digits of SHA-256 over the sources (name, bytes) and the flags, in that order (the linker
    flags last, and only when there are any)."""
    digest = hashlib.sha256()
    for name in spec.sources:
        digest.update(name.encode() + b"\0")
        digest.update((spec.source_dir / name).read_bytes())
    digest.update(
        "\0".join(spec.nvcc_flags + spec.host_flags + spec.defines + spec.ld_flags).encode()
    )
    return digest.hexdigest()[:12]


def build(spec: Spec, verbose: bool = False) -> str:
    """Compile ``spec`` (if needed) under torch's extension build root; the library's path."""
    from torch.utils.cpp_extension import load

    target = arch_target(spec.what)
    name = f"{spec.library_name}_sm{target}_{source_digest(spec)}"
    sources = spec.sources if spec.compile_all_sources else spec.sources[:1]
    kwargs: Dict[str, Any] = {}
    if spec.host_flags:
        kwargs["extra_cflags"] = list(spec.host_flags)
    if spec.include_source_dir:
        kwargs["extra_include_paths"] = [str(spec.source_dir)]
    if spec.ld_flags:
        kwargs["extra_ldflags"] = list(spec.ld_flags)
    path = load(
        name=name,
        sources=[str(spec.source_dir / s) for s in sources],
        extra_cuda_cflags=list(spec.nvcc_flags)
        + [f"-gencode=arch=compute_{target},code=sm_{target}"]
        + list(spec.defines),
        is_python_module=False,
        verbose=verbose,
        **kwargs,
    )
    return str(path) if path else name


_LOCK = threading.Lock()
_LOADED: Dict[str, SimpleNamespace] = {}


def load(spec: Spec, bind: Callable[[str], SimpleNamespace]) -> SimpleNamespace:
    """Build, load and bind ``spec`` once per process; the binding carries ``digest``."""
    with _LOCK:
        loaded = _LOADED.get(spec.library_name)
        if loaded is None:
            loaded = bind(build(spec))
            loaded.digest = source_digest(spec)
            _LOADED[spec.library_name] = loaded
        return loaded


def load_agreed(mapping: Any, loader: Callable[[], SimpleNamespace], what: str) -> SimpleNamespace:
    """``loader()`` on every rank of ``mapping``'s TP group, then an agreement (collective).

    Raises:
        RuntimeError: on every rank when the library failed to build or load on any rank.
    """
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _mnnvl_workspace_all_succeeded,
    )

    comm = _get_mnnvl_workspace_comm(mapping)
    error: Optional[BaseException] = None
    lib = None
    try:
        lib = loader()
    except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
        error = exc
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError(
            f"{TAG} {what} failed to load on at least one rank"
            f"{f' (this rank: {error!r})' if error is not None else ''}"
        ) from error
    return lib
