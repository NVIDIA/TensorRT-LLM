# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The owned context FMHA's CUDA library: JIT build, C ABI binding.

``dep8_fuse_fmha.cu`` (the translation unit: the served knob settings and the C ABI) + ``fuse_fmha.cuh`` (the kernel)
beside this file are built with ``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's extension
build root (``TORCH_EXTENSIONS_DIR``), once per MMA K: ``mma_k=64`` adds ``-DK64ID=0x20000000u`` (the sm_107a FP8 MMA
with K = 64 per instruction), ``mma_k=32`` builds the K = 32 instructions every earlier
owned FMHA used. The ctx lever ``fuse_regbal`` (``ctx_levers``; default off) builds the K = 64 library with the register
split ``REGBAL_DEFINES`` as well (a separate library: its own name and digest); unnamed, the K = 64 build's flags are
the served ones. The nvcc flags are those of the builds that measured the kernel (``NVCC_FLAGS``; its register
allocation, and so its speed, depends on them). The library name carries a digest of the sources, the flags and the MMA
K, so a changed source never loads a stale build. The C ABI is bound with ``ctypes`` and checked against the library's
own report (ABI version); the kernel's compiled resources are read back and must be the measured build's
(``check_kernel``: 161 registers, no local memory, both MMA K)."""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import torch

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
#: The translation unit first, then every file it includes.
SOURCES: Tuple[str, ...] = ("dep8_fuse_fmha.cu", "fuse_fmha.cuh")
#: nvcc flags of the builds that measured the kernel; the arch flag is added per device (``arch_target``).
NVCC_FLAGS: Tuple[str, ...] = ("-O3", "-std=c++17", "-lineinfo", "-Xptxas=-v")
#: Host compiler flags.
CFLAGS: Tuple[str, ...] = ("-O2", "-std=c++17")
#: The instruction-descriptor bit of the K = 64 FP8 MMA.
K64_DEFINE = "-DK64ID=0x20000000u"
#: The register split (``setmaxnreg``: the two softmax warpgroups get 224 registers, warpgroup 2
#: = PV / QK / producer keeps 56; bitwise equal to the build without it; faster per layer on
#: KORD 2). Only with MMA K 64 and only when the ctx lever ``fuse_regbal`` is named.
REGBAL_DEFINES: Tuple[str, ...] = ("-DREGBAL=1", "-DREGHI=224", "-DREGLO=56")
#: ABI version the bindings below are written for (``kAbi`` in the translation unit).
ABI = 2
LIBRARY_NAME = "musespark_open_dep8_fuse_fmha"
#: Per nvcc target, defines added to every build there (``dep8_fuse_fmha.cu``): sm_103a builds the GB300 schedule
#: (SUSP 0, NSTGV 4, PEEL 0: scheduling only, bitwise the VR schedule's results; + REGBAL 56 / 224 and
#: the packed row sum RSUM2: register allocation / instruction selection only, bitwise).
TARGET_DEFINES: Dict[str, Tuple[str, ...]] = {"103a": ("-DDEP8_FUSE_GB300_SCHEDULE=1",)}
#: The measured kernel's compiled resources per nvcc target, every MMA K built there. FP32 softmax (SM32 1, the served
#: build): sm_103a (K = 32, GB300 schedule = REGBAL 56 / 224 + RSUM2) 168 registers at launch, 40
#: B of local memory (the role warps at 56 registers);
#: sm_107a NOT YET MEASURED -- the VR build refuses (exact check) until its count is recorded here. Former f16
#: softmax (SM32 0): sm_107a 161 (the 384-thread, one-CTA-per-SM bound leaves 170), sm_103a 162.
KERNEL_RESOURCES: Dict[str, Tuple[int, int]] = {"107a": (161, 0), "103a": (168, 40)}
#: The REGBAL build's resources (K = 64): 168 registers at launch (setmaxnreg needs 168 x 384 = 56 x 128 + 2 x 224 x
#: 128) and 24 B of local memory (spill in the producer's unit / prefetch loops at 56 registers).
REGBAL_KERNEL_REGISTERS = 168
REGBAL_KERNEL_LOCAL_BYTES = 24
#: Dynamic shared memory of the served configuration: 4 Q tiles of 8 KiB, 6 K/V stages of 16 KiB, 1 KiB align;
#: per target where it differs (sm_103a: 4 K/V stages).
KERNEL_DYNAMIC_SMEM = 132096
KERNEL_DYNAMIC_SMEM_BY_TARGET: Dict[str, int] = {"103a": 4 * 8192 + 4 * 16384 + 1024}
MMA_KS = (32, 64)

_LOCK = threading.Lock()
_LOADED: Dict[Tuple[int, bool], SimpleNamespace] = {}


#: The nvcc target and the MMA K builds of each GPU the kernel builds for: the K = 32 FP8 MMA
#: (``tcgen05.mma kind::f8f6f4``, K = 32 per instruction) is the Blackwell-family instruction; the K = 64 one
#: (``K64_DEFINE``) is sm_107a only. On sm_103a the softmax step's one-instruction
#: f16x2 down-convert is two instructions, the same truncation except that sm_107a flushes an f16-subnormal sum to
#: zero (``fuse_fmha.cuh`` ``fhadd_dn``: P is unchanged, a row-sum partial can differ by 2^-11).
ARCH_BUILDS: Dict[Tuple[int, int], Tuple[str, Tuple[int, ...]]] = {
    (10, 3): ("103a", (32,)),
    (10, 7): ("107a", MMA_KS),
}


def arch_target(mma_k: int) -> str:
    """The device's nvcc target (``ARCH_BUILDS``) for an ``mma_k`` build; other devices and builds are refused."""
    capability = tuple(torch.cuda.get_device_capability())
    entry = ARCH_BUILDS.get(capability)
    if entry is None or mma_k not in entry[1]:
        raise RuntimeError(
            f"the dep8 owned context FMHA has no MMA K {mma_k} build for sm_{capability[0]}{capability[1]} "
            f"(builds: {', '.join(f'sm_{t} K {list(ks)}' for t, ks in ARCH_BUILDS.values())})"
        )
    return entry[0]


def mma_ks_here() -> Tuple[int, ...]:
    """The MMA K builds of the current device (empty off ``ARCH_BUILDS``)."""
    entry = ARCH_BUILDS.get(tuple(torch.cuda.get_device_capability()))
    return entry[1] if entry else ()


def regbal_named() -> bool:
    """Whether the ctx lever ``fuse_regbal`` is named in this process's environment (``ctx_levers``)."""
    from .... import ctx_levers as _ctx_levers  # the target package

    return _ctx_levers.enabled("fuse_regbal")


def _flags(mma_k: int, regbal: bool = False, target: Optional[str] = None) -> Tuple[str, ...]:
    """nvcc flags of the ``mma_k`` (``regbal``) build for nvcc ``target`` (its ``TARGET_DEFINES``; None: none)."""
    if mma_k not in MMA_KS:
        raise ValueError(f"the owned context FMHA is built with MMA K 32 or 64, not {mma_k}")
    if regbal and mma_k != 64:
        raise ValueError("the REGBAL register split is built with MMA K 64 only")
    return (
        NVCC_FLAGS
        + ((K64_DEFINE,) if mma_k == 64 else ())
        + (REGBAL_DEFINES if regbal else ())
        + TARGET_DEFINES.get(target, ())
    )


def source_digest(mma_k: int, regbal: bool = False, target: Optional[str] = None) -> str:
    """12 hex digits of SHA-256 over the sources and the flags of the ``mma_k`` (``regbal``) build for ``target``."""
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    digest.update("\0".join(_flags(mma_k, regbal, target) + CFLAGS).encode())
    return digest.hexdigest()[:12]


def build(mma_k: int, verbose: bool = False, regbal: bool = False) -> str:
    """Compile the ``mma_k`` (``regbal``) library (if needed) under torch's extension build root; its path."""
    from torch.utils.cpp_extension import load

    target = arch_target(mma_k)
    name = f"{LIBRARY_NAME}_k{mma_k}{'_rb' if regbal else ''}_sm{target}_{source_digest(mma_k, regbal, target)}"
    path = load(
        name=name,
        sources=[str(SOURCE_DIR / SOURCES[0])],
        extra_cuda_cflags=list(_flags(mma_k, regbal, target))
        + [f"-gencode=arch=compute_{target},code=sm_{target}"],
        extra_cflags=list(CFLAGS),
        extra_include_paths=[str(SOURCE_DIR)],
        is_python_module=False,
        verbose=verbose,
    )
    return str(path) if path else name


def _bind(path: str, mma_k: int) -> SimpleNamespace:
    c_vp, c_i, c_ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    lib = ctypes.CDLL(path)
    lib.dep8_fuse_abi.restype = c_i
    lib.dep8_fuse_last_error.restype = ctypes.c_char_p
    lib.dep8_fuse_kernel_info.restype = c_i
    lib.dep8_fuse_kernel_info.argtypes = [ctypes.POINTER(c_ll), c_i]
    lib.dep8_fuse_attn.restype = c_i
    lib.dep8_fuse_attn.argtypes = [
        c_vp,
        c_i,
        c_vp,
        c_ll,
        c_vp,
        c_i,
        c_vp,
        c_vp,
        c_i,
        c_vp,
        c_vp,
        c_vp,
        c_i,
        c_vp,
        c_i,
        c_vp,
    ]
    lib.dep8_fuse_attn_heads.restype = c_i
    lib.dep8_fuse_attn_heads.argtypes = [
        c_vp,
        c_i,
        c_vp,
        c_ll,
        c_vp,
        c_i,
        c_vp,
        c_vp,
        c_i,
        c_vp,
        c_vp,
        c_vp,
        c_i,
        c_vp,
        c_i,
        c_vp,
        c_i,
        c_i,
    ]
    lib.dep8_fuse_fold_q.restype = c_i
    lib.dep8_fuse_fold_q.argtypes = [c_vp, c_ll, c_vp, c_i, c_vp, c_vp, c_vp]
    if lib.dep8_fuse_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_fuse_abi()}, expected {ABI}")

    def error() -> str:
        return (lib.dep8_fuse_last_error() or b"").decode(errors="replace")

    def kernel_info() -> Tuple[int, ...]:
        """(registers, local bytes, static smem, dynamic smem, max threads, MMA K, SMs) of the kernel
        on the current device."""
        out = (c_ll * 7)()
        if lib.dep8_fuse_kernel_info(out, 7):
            raise RuntimeError(f"dep8 fuse kernel_info: {error()}")
        return tuple(int(v) for v in out)

    built_k = kernel_info()[5]
    if built_k != mma_k:
        raise RuntimeError(f"{path}: built with MMA K {built_k}, loaded as {mma_k}")
    return SimpleNamespace(path=path, lib=lib, error=error, kernel_info=kernel_info, mma_k=mma_k)


def library(mma_k: int, regbal: Optional[bool] = None) -> SimpleNamespace:
    """Build, load and bind the ``mma_k`` library once per process. ``regbal`` None: the K = 64 library carries the
    REGBAL split exactly when the ctx lever ``fuse_regbal`` is named (``regbal_named``); K = 32 never does."""
    if regbal is None:
        regbal = mma_k == 64 and regbal_named()
    with _LOCK:
        loaded = _LOADED.get((mma_k, regbal))
        if loaded is None:
            loaded = _bind(build(mma_k, regbal=regbal), mma_k)
            loaded.target = arch_target(mma_k)
            loaded.digest = source_digest(mma_k, regbal, loaded.target)
            loaded.regbal = regbal
            _LOADED[(mma_k, regbal)] = loaded
        return loaded


def check_kernel(lib: SimpleNamespace) -> Optional[str]:
    """Why the loaded kernel is not the measured build (registers, local memory, dynamic shared
    memory), or None."""
    regs, local, _, dyn, *_ = lib.kernel_info()
    regbal = getattr(lib, "regbal", False)
    if regbal:
        want_regs, want_local = REGBAL_KERNEL_REGISTERS, REGBAL_KERNEL_LOCAL_BYTES
    else:
        want_regs, want_local = KERNEL_RESOURCES[lib.target]
    want_dyn = KERNEL_DYNAMIC_SMEM_BY_TARGET.get(getattr(lib, "target", None), KERNEL_DYNAMIC_SMEM)
    if regs != want_regs or local != want_local or dyn != want_dyn:
        return (
            f"the owned context FMHA (MMA K {lib.mma_k}{', REGBAL' if regbal else ''}) compiled to {regs} registers, "
            f"{local} B of local memory and {dyn} B of dynamic shared memory, the measured build to {want_regs}, "
            f"{want_local} and {want_dyn}"
        )
    return None
