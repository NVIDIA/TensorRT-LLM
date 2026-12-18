# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA gen router tail's library (``router_tail.cu``): JIT build, C ABI binding.

Built by ``ops/_jit`` (the target's shared JIT machinery) with ``torch.utils.cpp_extension.load(...,
is_python_module=False)``; the library name carries a digest of the source and the flags. The C ABI is bound with
``ctypes`` and checked against the library's own report (ABI version).
"""

from __future__ import annotations

import ctypes
import pathlib
from types import SimpleNamespace
from typing import Tuple

from ... import _jit

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
SOURCES = ("router_tail.cu",)
LIBRARY_NAME = "musespark_open_dep8_router_tail"
#: No fast-math: the kernel's float operations must be the served Triton kernel's (IEEE, no flush to zero).
NVCC_FLAGS = ("-O3", "-std=c++17", "-lineinfo")
ABI = 1
SPEC = _jit.Spec(
    library_name=LIBRARY_NAME,
    source_dir=SOURCE_DIR,
    sources=SOURCES,
    nvcc_flags=NVCC_FLAGS,
    include_source_dir=False,
    what="the dep8 CUDA router tail",
)


def source_digest() -> str:
    return _jit.source_digest(SPEC)


def _bind(path: str) -> SimpleNamespace:
    c_vp, c_i, c_ll, c_f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
    lib = ctypes.CDLL(path)
    lib.dep8_router_tail_abi.restype = c_i
    lib.dep8_router_tail_last_error.restype = ctypes.c_char_p
    lib.dep8_router_tail_info.restype = c_i
    lib.dep8_router_tail_info.argtypes = [ctypes.POINTER(c_ll), c_i]
    lib.dep8_router_tail_t64.restype = c_i
    lib.dep8_router_tail_t64.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_f,
        c_i,
        c_i,
        c_f,
        c_i,
        c_vp,
    ]
    if lib.dep8_router_tail_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_router_tail_abi()}, expected {ABI}")

    def error() -> str:
        return (lib.dep8_router_tail_last_error() or b"").decode(errors="replace")

    def kernel_info() -> Tuple[int, ...]:
        """(registers, local bytes, static shared bytes, CTAs per SM, candidate capacity) on the current device."""
        out = (c_ll * 5)()
        if lib.dep8_router_tail_info(out, 5):
            raise RuntimeError(f"dep8 CUDA router tail kernel_info: {error()}")
        return tuple(int(v) for v in out)

    return SimpleNamespace(path=path, lib=lib, error=error, kernel_info=kernel_info)


def library() -> SimpleNamespace:
    """Build, load and bind the library once per process."""
    return _jit.load(SPEC, _bind)
