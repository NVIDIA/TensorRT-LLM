# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The C14 finalize's CUDA library (``finalize_c14.cu``): JIT build, C ABI binding, agreed load.

Built by ``ops/_jit`` (the target's shared JIT machinery) with ``torch.utils.cpp_extension.load(...,
is_python_module=False)``; the library name carries a digest of the source and the flags. The C ABI is bound with
``ctypes`` and checked against the library's own report (ABI version). ``check_kernel`` pins the measured build's
resources (``KERNEL_*``: the K 8 / cfg 4 build, 128 registers, no local memory, 4 CTAs per SM), for the served
kernel and for the SKIP kernel of the ctx lever ``finalize_skip`` (the SKIP flag: the same body without the
zero-row stores; the same resources are required).
"""

from __future__ import annotations

import ctypes
import pathlib
from types import SimpleNamespace
from typing import Any, Optional, Tuple

from ... import _jit

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
SOURCES = ("finalize_c14.cu",)
LIBRARY_NAME = "musespark_open_dep8_finalize_c14"
#: The measured build's nvcc flags (-O3); the arch flag is added per device.
NVCC_FLAGS = ("-O3", "-std=c++17", "-lineinfo")
ABI = 2
#: The measured build's resources (128 registers, 4 CTAs per SM, no spill).
KERNEL_REGISTERS = 128
KERNEL_LOCAL_BYTES = 0
KERNEL_CTAS_PER_SM = 4
SPEC = _jit.Spec(
    library_name=LIBRARY_NAME,
    source_dir=SOURCE_DIR,
    sources=SOURCES,
    nvcc_flags=NVCC_FLAGS,
    include_source_dir=False,
    what="the dep8 C14 finalize",
)


def source_digest() -> str:
    return _jit.source_digest(SPEC)


def _bind(path: str) -> SimpleNamespace:
    c_vp, c_i, c_ll, c_f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
    lib = ctypes.CDLL(path)
    lib.dep8_fin_c14_abi.restype = c_i
    lib.dep8_fin_c14_last_error.restype = ctypes.c_char_p
    lib.dep8_fin_c14_info.restype = c_i
    lib.dep8_fin_c14_info.argtypes = [ctypes.POINTER(c_ll), c_i]
    lib.dep8_fin_c14_info_skip.restype = c_i
    lib.dep8_fin_c14_info_skip.argtypes = [ctypes.POINTER(c_ll), c_i]
    for fn in (lib.dep8_fin_c14, lib.dep8_fin_c14_skip, lib.dep8_fin_c14_f32w):
        fn.restype = c_i
        fn.argtypes = [c_vp, c_ll, c_i, c_vp, c_vp, c_vp, c_vp, c_i, c_f, c_vp]
    if lib.dep8_fin_c14_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_fin_c14_abi()}, expected {ABI}")

    def error() -> str:
        return (lib.dep8_fin_c14_last_error() or b"").decode(errors="replace")

    def kernel_info(skip: bool = False) -> Tuple[int, ...]:
        """(registers, local bytes, CTAs per SM, NS, MINB, dynamic smem, K) of the served kernel (``skip`` False) or the
        SKIP kernel on the current device."""
        out = (c_ll * 7)()
        if (lib.dep8_fin_c14_info_skip if skip else lib.dep8_fin_c14_info)(out, 7):
            raise RuntimeError(f"dep8 C14 finalize kernel_info: {error()}")
        return tuple(int(v) for v in out)

    return SimpleNamespace(path=path, lib=lib, error=error, kernel_info=kernel_info)


def library() -> SimpleNamespace:
    """Build, load and bind the library once per process."""
    return _jit.load(SPEC, _bind)


def load_agreed(mapping: Any) -> SimpleNamespace:
    """``library()`` on every rank of ``mapping``'s TP group, agreed (``_jit.load_agreed``)."""
    return _jit.load_agreed(mapping, library, SPEC.what)


def check_kernel(lib: SimpleNamespace, skip: bool = False) -> Optional[str]:
    """Why the loaded served kernel (``skip`` False) or SKIP kernel is not the measured build's resources, or None."""
    regs, local, ctas, *_ = lib.kernel_info(True) if skip else lib.kernel_info()
    if (regs, local, ctas) != (KERNEL_REGISTERS, KERNEL_LOCAL_BYTES, KERNEL_CTAS_PER_SM):
        return (
            f"the C14 finalize{' SKIP kernel' if skip else ''} compiled to {regs} registers, "
            f"{local} B of local memory, "
            f"{ctas} CTAs per SM; the measured build to {KERNEL_REGISTERS}, {KERNEL_LOCAL_BYTES}, {KERNEL_CTAS_PER_SM}"
        )
    return None
