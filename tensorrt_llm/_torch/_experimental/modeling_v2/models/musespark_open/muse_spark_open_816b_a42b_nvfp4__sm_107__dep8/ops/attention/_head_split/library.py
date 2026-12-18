# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_head_split``'s CUDA helpers (``head_split.cu``): JIT build under torch's extension root, C ABI via ``ctypes``.

The library name carries a digest of the source and the flags, so a changed source never loads a stale build. It links
``libcuda`` (``cuStreamWaitValue32``) through the toolkit's stub directory.
"""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Optional

import torch

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
SOURCE = "head_split.cu"
LIBRARY_NAME = "dep8_head_split"
ABI = 1
NVCC_FLAGS = ("-O3", "-std=c++17")
_LOCK = threading.Lock()
_LOADED: Optional[SimpleNamespace] = None


def _target() -> str:
    major, minor = torch.cuda.get_device_capability()
    return f"{major}{minor}a"


def _ldflags() -> list:
    from torch.utils import cpp_extension

    home = pathlib.Path(cpp_extension.CUDA_HOME or "/usr/local/cuda")
    return [f"-L{home / 'lib64' / 'stubs'}", "-lcuda"]


def source_digest(target: str) -> str:
    h = hashlib.sha256((SOURCE_DIR / SOURCE).read_bytes())
    h.update("\0".join(NVCC_FLAGS + (target,)).encode())
    return h.hexdigest()[:12]


def build(verbose: bool = False) -> str:
    from torch.utils.cpp_extension import load

    target = _target()
    name = f"{LIBRARY_NAME}_sm{target}_{source_digest(target)}"
    path = load(
        name=name,
        sources=[str(SOURCE_DIR / SOURCE)],
        extra_cuda_cflags=list(NVCC_FLAGS) + [f"-gencode=arch=compute_{target},code=sm_{target}"],
        extra_ldflags=_ldflags(),
        is_python_module=False,
        verbose=verbose,
    )
    return str(path) if path else name


def _bind(path: str) -> SimpleNamespace:
    vp, i, ll, u, sz = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_uint,
        ctypes.c_size_t,
    )
    lib = ctypes.CDLL(path)
    lib.dep8_hs_abi.restype = i
    lib.dep8_hs_last_error.restype = ctypes.c_char_p
    for fn, args in (
        ("dep8_hs_gather", [vp, ll, vp, vp, vp, i, i, i, vp]),
        ("dep8_hs_copy2d", [vp, sz, vp, sz, sz, sz, vp]),
        ("dep8_hs_flag_write", [vp, u, vp]),
        ("dep8_hs_flag_wait", [vp, u, i, vp]),
        ("dep8_hs_signal", [vp, vp]),
    ):
        f = getattr(lib, fn)
        f.restype, f.argtypes = i, args
    if lib.dep8_hs_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_hs_abi()}, expected {ABI}")

    def call(fn: str, *args) -> None:
        r = getattr(lib, fn)(*args)
        if r:
            raise RuntimeError(
                f"dep8 ctx_head_split {fn} failed ({r}): {(lib.dep8_hs_last_error() or b'').decode()}"
            )

    return SimpleNamespace(path=path, lib=lib, call=call)


def library() -> SimpleNamespace:
    """Build, load and bind once per process."""
    global _LOADED
    with _LOCK:
        if _LOADED is None:
            _LOADED = _bind(build())
        return _LOADED
