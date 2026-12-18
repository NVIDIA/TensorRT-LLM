# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vocab-parallel head's CUDA library (``lm_head_vp.cu``): JIT build, C ABI binding, agreed load.

Built by ``ops/_jit`` (the target's shared JIT machinery) with
``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's
extension build root (``TORCH_EXTENSIONS_DIR``); the library name carries a digest of the
source and the flags, so a changed source never loads a stale build. The C ABI is bound
with ``ctypes`` and checked against the library's own report (ABI version, argument struct
sizes). ``load_agreed`` loads it on every rank of the TP group and agrees on the outcome,
so a rank whose build fails does not leave its peers waiting in the head's first exchange.
"""

from __future__ import annotations

import ctypes
import pathlib
from types import SimpleNamespace
from typing import Any

from ... import _jit

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
SOURCES = ("lm_head_vp.cu",)
LIBRARY_NAME = "musespark_open_dep8_lm_head_vp"
#: nvcc flags (the measured build's, without the static runtime: torch's loader links
#: the shared one). The arch flag is added per device (``_jit.arch_target``).
NVCC_FLAGS = ("-O3", "-std=c++17", "-lineinfo")
ABI = 2
#: The build spec (``ops/_jit``): one translation unit, compiled as before without an include path.
SPEC = _jit.Spec(
    library_name=LIBRARY_NAME,
    source_dir=SOURCE_DIR,
    sources=SOURCES,
    nvcc_flags=NVCC_FLAGS,
    include_source_dir=False,
    compile_all_sources=True,
    what="the dep8 vocab-parallel head",
)


def source_digest() -> str:
    """12 hex digits of SHA-256 over the sources and ``NVCC_FLAGS`` (``_jit.source_digest``)."""
    return _jit.source_digest(SPEC)


def build(verbose: bool = False) -> str:
    """Compile (if needed) under torch's extension build root; the library's path."""
    return _jit.build(SPEC, verbose)


def _bind(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class GatherArgs(ctypes.Structure):
        _fields_ = [
            ("hidden", c_vp),
            ("hidden_ld", c_i64),
            ("seq_lens", c_vp),
            ("idx", c_vp),
            ("row_off", c_i64),
            ("mode", c_i),
            ("rows", c_i),
            ("S", c_i),
            ("H", c_i),
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("x_off", c_i64),
            ("tp", c_i),
            ("me", c_i),
            ("nchunk", c_i),
            ("pad", c_i),
            ("timeout", c_i64),
        ]

    class PullArgs(ctypes.Structure):
        _fields_ = [
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("y_off", c_i64),
            ("out", c_vp),
            ("out_ld", c_i64),
            ("lut", c_vp),
            ("S", c_i),
            ("Vs", c_i),
            ("tp", c_i),
            ("me", c_i),
            ("rows", c_i),
            ("out_mode", c_i),
            ("sig_fence", c_i),
            ("ctas_per_src", c_i),
            ("timeout", c_i64),
        ]

    class PushArgs(ctypes.Structure):
        _fields_ = [
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("y_off", c_i64),
            ("z_off", c_i64),
            ("out", c_vp),
            ("out_ld", c_i64),
            ("lut", c_vp),
            ("S", c_i),
            ("Vs", c_i),
            ("tp", c_i),
            ("me", c_i),
            ("rows", c_i),
            ("out_mode", c_i),
            ("nchunk", c_i),
            ("pad", c_i),
            ("timeout", c_i64),
        ]

    lib = ctypes.CDLL(path)
    lib.dep8_lmvp_abi.restype = c_i
    lib.dep8_lmvp_layout.restype = c_i
    lib.dep8_lmvp_layout.argtypes = [ctypes.POINTER(c_i64), c_i]
    for fn, args in (
        ("dep8_lmvp_gather", GatherArgs),
        ("dep8_lmvp_pull", PullArgs),
        ("dep8_lmvp_push", PushArgs),
    ):
        f = getattr(lib, fn)
        f.restype = c_i
        f.argtypes = [ctypes.POINTER(args), c_vp]
    if lib.dep8_lmvp_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_lmvp_abi()}, expected {ABI}")
    lay = (c_i64 * 7)()
    lib.dep8_lmvp_layout(lay, 7)
    sizes = (ctypes.sizeof(GatherArgs), ctypes.sizeof(PullArgs), ctypes.sizeof(PushArgs))
    if (lay[0], lay[1], lay[6]) != sizes:
        raise RuntimeError(f"{path}: argument struct sizes {list(lay)} do not match {sizes}")
    return SimpleNamespace(
        path=path,
        lib=lib,
        GatherArgs=GatherArgs,
        PullArgs=PullArgs,
        PushArgs=PushArgs,
        header=int(lay[2]),
        max_tp=int(lay[3]),
        max_chunks=int(lay[4]),
        max_rows_per_chunk=int(lay[5]),
    )


def library() -> SimpleNamespace:
    """Build, load and bind the library once per process."""
    return _jit.load(SPEC, _bind)


def load_agreed(mapping: Any) -> SimpleNamespace:
    """``library`` on every rank of ``mapping``'s TP group, then an agreement (collective)."""
    return _jit.load_agreed(
        mapping, lambda: library(), "dep8 vocab_parallel_head: the head library"
    )
