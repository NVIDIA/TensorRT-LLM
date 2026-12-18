# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die-local decode attention's CUDA library: JIT build, C ABI binding.

``dep8_dielocal.cu`` (the translation unit) + ``dielocal.cuh`` (the kernels) beside this file are
built by ``ops/_jit`` (the target's shared JIT machinery) with
``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's extension
build root (``TORCH_EXTENSIONS_DIR``) with the flags the kernels were measured with
(``NVCC_FLAGS``: the kernel's register allocation, and so its speed, depends on them). The library
name carries a digest of the sources and the flags, so a changed source never loads a stale build.
The C ABI is bound with ``ctypes`` and checked against the library's own report (ABI version, the
argument block's size, the stage layout); the compiled resources (registers, local memory) of both
served kernels (``KERNELS``: ``k2::k_attnK`` without and with the L2 prefetch) are read back once and
must be the measured builds' (``check_kernel``).
"""

from __future__ import annotations

import ctypes
import pathlib
from types import SimpleNamespace
from typing import Optional, Tuple

from ... import _jit

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
#: The translation unit first, then every file it includes.
SOURCES: Tuple[str, ...] = ("dep8_dielocal.cu", "dielocal.cuh")
#: nvcc flags of the measured builds of these kernels; the arch flag is added per device
#: (``arch_target``).
NVCC_FLAGS: Tuple[str, ...] = ("-O3", "-std=c++20", "-lineinfo", "-Xptxas=-v")
#: Host compiler flags of the same builds.
CFLAGS: Tuple[str, ...] = ("-O2", "-std=c++20")
#: ABI version the bindings below are written for (``kAbi`` in the translation unit). 2: the
#: served launch is one k_attnK node (the merge is its epilogue) and takes the ``fm`` counters and ``pf``.
ABI = 2
LIBRARY_NAME = "musespark_open_dep8_dielocal"
#: The served kernels by their producer's L2 prefetch distance (``DlArgs.pf``) -> (``kernel_info``'s
#: index, name). FM1 (no prefetch) and FM1PF2 (prefetch two blocks ahead).
KERNELS = {
    0: (0, "k2::k_attnK<4, 0, 0, 0, 0, 1, 1, 0, 0>"),
    2: (1, "k2::k_attnK<4, 2, 0, 0, 0, 1, 1, 0, 0>"),
}
#: Both served kernels' compiled resources: 96 registers (the 576-thread, one-CTA-per-SM bound), no local
#: memory (builds of both: 96 / 0 / 2,048 B static; an instrumented build of the same
#: family spills and is about 44 us/layer slower).
KERNEL_REGISTERS = 96
KERNEL_LOCAL_BYTES = 0
#: Names of the doubles ``learn`` returns, in the ABI's order.
LEARN_STATS: Tuple[str, ...] = (
    "pages",
    "thr_cycles",
    "near_mean",
    "far_mean",
    "sm_seen",
    "sm_die0",
    "sm_die1",
    "sm_missing",
    "census_min_sep_cycles",
    "parity_minor_vote_frac",
    "parity_unanimous_frac",
    "validate_agree_sm0",
    "validate_agree_die1",
    "probers_die0",
    "probers_die1",
    "t_boot_s",
    "t_census_s",
    "t_pages_s",
    "t_validate_s",
    "t_total_learn_s",
)


class DlArgs(ctypes.Structure):
    """``DlArgs`` of ``dep8_dielocal.cu``, field by field."""

    _fields_ = [
        ("pool", ctypes.c_void_p),
        ("table", ctypes.c_void_p),
        ("kv_lens", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("par", ctypes.c_void_p),
        ("dtab", ctypes.c_void_p),
        ("tickets", ctypes.c_void_p),
        ("done", ctypes.c_void_p),
        ("err", ctypes.c_void_p),
        ("fm", ctypes.c_void_p),
        ("part_o", ctypes.c_void_p),
        ("part_ml", ctypes.c_void_p),
        ("entry_bytes", ctypes.c_longlong),
        ("koff", ctypes.c_longlong),
        ("voff", ctypes.c_longlong),
        ("part_o_numel", ctypes.c_longlong),
        ("part_ml_numel", ctypes.c_longlong),
        ("done_numel", ctypes.c_longlong),
        ("tickets_numel", ctypes.c_longlong),
        ("fm_numel", ctypes.c_longlong),
        ("gmask_bits", ctypes.c_ulonglong),
        ("sm_scale", ctypes.c_double),
        ("B", ctypes.c_int),
        ("row_stride", ctypes.c_int),
        ("nbcap", ctypes.c_int),
        ("chunk", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("steal", ctypes.c_int),
        ("hint", ctypes.c_int),
        ("pf", ctypes.c_int),
    ]


#: The define of the test build (``build(test=True)``): adds the delayed-producer entry
#: ``dep8_dielocal_attn_delayed`` (the DBG kernels with and without the epilogue's wait) and the two-kernel
#: form ``dep8_dielocal_attn_s6a`` (the served kernel's bitwise reference); never served.
TEST_DEFINE = "-DDEP8_DIELOCAL_TEST_KERNELS"


def spec(test: bool = False) -> _jit.Spec:
    """The build spec (``ops/_jit``): the served library, or the test library (another name, the
    test define after the arch flag; the served one never carries the test entry)."""
    return _jit.Spec(
        library_name=f"{LIBRARY_NAME}{'_test' if test else ''}",
        source_dir=SOURCE_DIR,
        sources=SOURCES,
        nvcc_flags=NVCC_FLAGS,
        host_flags=CFLAGS,
        defines=(TEST_DEFINE,) if test else (),
        what="the dep8 die-local attention",
    )


def source_digest(test: bool = False) -> str:
    """12 hex digits of SHA-256 over the sources and the flags (``_jit.source_digest``)."""
    return _jit.source_digest(spec(test))


def build(verbose: bool = False, test: bool = False) -> str:
    """Compile the library (if needed) under torch's extension build root; its path. ``test`` builds
    the test library (a different name: the served one never carries the test entry)."""
    return _jit.build(spec(test), verbose)


def _bind(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64, c_ll, c_ull = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_longlong,
        ctypes.c_ulonglong,
    )
    lib = ctypes.CDLL(path)
    lib.dep8_dielocal_abi.restype = c_i
    lib.dep8_dielocal_last_error.restype = ctypes.c_char_p
    lib.dep8_dielocal_sizes.restype = c_i
    lib.dep8_dielocal_sizes.argtypes = [ctypes.POINTER(c_i64), c_i]
    lib.dep8_dielocal_kernel_info.restype = c_i
    lib.dep8_dielocal_kernel_info.argtypes = [c_i, ctypes.POINTER(c_i64), c_i]
    lib.dep8_dielocal_attn.restype = c_i
    lib.dep8_dielocal_attn.argtypes = [ctypes.POINTER(DlArgs), c_vp]
    lib.dep8_dielocal_learn.restype = c_i
    lib.dep8_dielocal_learn.argtypes = [
        c_vp,
        c_ll,
        c_ull,
        c_i,
        c_ll,
        c_vp,
        c_ll,
        c_vp,
        c_ll,
        c_vp,
        c_vp,
        c_i,
        c_vp,
    ]
    lib.dep8_dielocal_probe_pairs.restype = c_i
    lib.dep8_dielocal_probe_pairs.argtypes = [c_vp, c_vp, c_i, c_ll, c_i, c_vp, c_vp, c_ll, c_vp]
    if lib.dep8_dielocal_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_dielocal_abi()}, expected {ABI}")
    report = (c_i64 * 10)()
    lib.dep8_dielocal_sizes(report, 10)
    sizes = [int(v) for v in report]
    if sizes[0] != ctypes.sizeof(DlArgs):
        raise RuntimeError(
            f"{path}: DlArgs is {sizes[0]} B in the library, {ctypes.sizeof(DlArgs)} B here"
        )

    def error() -> str:
        return (lib.dep8_dielocal_last_error() or b"").decode(errors="replace")

    if hasattr(lib, "dep8_dielocal_attn_delayed"):
        lib.dep8_dielocal_attn_delayed.restype = c_i
        lib.dep8_dielocal_attn_delayed.argtypes = [ctypes.POINTER(DlArgs), c_vp, c_ll, c_i]
    if hasattr(lib, "dep8_dielocal_attn_s6a"):
        lib.dep8_dielocal_attn_s6a.restype = c_i
        lib.dep8_dielocal_attn_s6a.argtypes = [ctypes.POINTER(DlArgs), c_vp]

    def kernel_info(which: int) -> Tuple[int, ...]:
        """(registers, local bytes, static smem, max dynamic smem, opt-in smem, max threads, SMs) of the
        served kernel without (0) or with (1) the L2 prefetch (``KERNELS``) on the current device."""
        out = (c_i64 * 7)()
        if lib.dep8_dielocal_kernel_info(which, out, 7):
            raise RuntimeError(f"dep8 dielocal kernel_info: {error()}")
        return tuple(int(v) for v in out)

    return SimpleNamespace(
        path=path,
        lib=lib,
        error=error,
        kernel_info=kernel_info,
        npm=sizes[1],
        stage_bytes=sizes[2],
        stages=(sizes[3], sizes[4]),
        threads=sizes[5],
        dyn_smem=sizes[6],
        max_chunk=sizes[7],
        max_batch=sizes[8],
        nstats=sizes[9],
    )


_SERVED: Optional[SimpleNamespace] = None


def library() -> SimpleNamespace:
    """Build, load and bind the library once per process."""
    global _SERVED
    if _SERVED is None:
        _SERVED = _jit.load(spec(), _bind)
    return _SERVED


def test_library() -> SimpleNamespace:
    """The test build (``build(test=True)``), once per process; for tests only."""
    return _jit.load(spec(test=True), _bind)


def check_kernel(lib: SimpleNamespace) -> Optional[str]:
    """Why a loaded served kernel (either prefetch distance) is not the measured build (registers, local
    memory), or None."""
    for _, (which, name) in sorted(KERNELS.items()):
        regs, local, *_ = lib.kernel_info(which)
        if regs != KERNEL_REGISTERS or local != KERNEL_LOCAL_BYTES:
            return (
                f"{name} compiled to {regs} registers and {local} B of local memory, the measured build to "
                f"{KERNEL_REGISTERS} and {KERNEL_LOCAL_BYTES}"
            )
    return None
