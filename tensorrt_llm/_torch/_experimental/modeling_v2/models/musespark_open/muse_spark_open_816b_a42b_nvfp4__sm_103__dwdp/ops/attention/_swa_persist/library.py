# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The swa_persist kernel's CUDA library (``swaf.cu``): JIT build, C ABI binding, launch.

``swaf.cu`` beside this file is built with ``torch.utils.cpp_extension.load(..., is_python_module=False)``
under torch's extension build root (``TORCH_EXTENSIONS_DIR``) with the flags of the study that measured
the kernel (``NVCC_FLAGS``) plus ``SWAF_NO_TEST_PATHS`` (``SERVED_DEFINES``: the served build has no
test-only branch). The library name carries a digest of the source and the flags, so a changed source
never loads a stale build. The C ABI is bound with ``ctypes`` and checked against the library's own
report (ABI version, the argument block's size, the shape constants). ``test_library`` is a second
build with the test-only entries (``TEST_DEFINES``), for tests only.

The layers' installer loads the library on every rank and agrees the outcome over the eight ranks
(``layers.install_swa_persist``, through ``dispatch.agreed_install``), as the other JIT libraries of
this target are loaded.
"""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Optional, Tuple

import torch

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
SOURCES: Tuple[str, ...] = ("swaf.cu",)
#: nvcc flags of the study's builds; the arch flag is added per device (``arch_target``).
NVCC_FLAGS: Tuple[str, ...] = ("-O3", "-std=c++20", "-lineinfo", "-Xptxas=-v")
#: Host compiler flags.
CFLAGS: Tuple[str, ...] = ("-O2", "-std=c++20")
#: The served build: no test-only branch in the kernel (the no-wait control flag).
SERVED_DEFINES: Tuple[str, ...] = ("-DSWAF_NO_TEST_PATHS",)
#: The test build: the test-only entries (norm-gate epilogue alone, delayed PDL producer) and the
#: no-wait control flag. Never served.
TEST_DEFINES: Tuple[str, ...] = ("-DDEP8_SWAF_TEST_KERNELS",)
#: ABI version the bindings below are written for (``kAbi`` in ``swaf.cu``).
ABI = 1
LIBRARY_NAME = "musespark_open_dep8_swa_persist"

#: Launch configuration the kernel was measured with: a 32-slot ring of 4 KiB units, 4 producer
#: warps issuing bulk (TMA) copies, flags 3 = trigger the dependents after the last unit + the lazy
#: softmax reference max.
RING = 32
PRODUCER_WARPS = 4
FLAGS = 3
#: Threads per CTA: 16 consumer + 4 producer + 1 merge warps.
THREADS = (16 + PRODUCER_WARPS + 1) * 32

_LOCK = threading.Lock()
_LOADED: Optional[SimpleNamespace] = None
_TEST: Optional[SimpleNamespace] = None


class SwafArgs(ctypes.Structure):
    """``SwafArgs`` of ``swaf.cu``, field by field."""

    _fields_ = [
        ("qkv", ctypes.c_void_p),
        ("qkv_stride", ctypes.c_longlong),
        ("cos_sin", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("bt", ctypes.c_void_p),
        ("bt_sb", ctypes.c_longlong),
        ("bt_skv", ctypes.c_longlong),
        ("pool", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("cnt", ctypes.c_void_p),
        ("dbg_q8", ctypes.c_void_p),
        ("dbg_attn", ctypes.c_void_p),
        ("xo", ctypes.c_void_p),
        ("launches", ctypes.c_void_p),
        ("eps_qk", ctypes.c_double),
        ("q_scale", ctypes.c_double),
        ("sm_scale", ctypes.c_double),
        ("eps_o", ctypes.c_double),
        ("B", ctypes.c_int),
        ("W", ctypes.c_int),
        ("maxpages", ctypes.c_int),
        ("ring", ctypes.c_int),
        ("flags", ctypes.c_int),
        ("grid", ctypes.c_int),
        ("pdl", ctypes.c_int),
        ("npw", ctypes.c_int),
    ]


def arch_target() -> str:
    capability = torch.cuda.get_device_capability()
    if capability == (10, 7):
        return "107a"
    raise RuntimeError(
        f"the dep8 swa_persist kernel is built for sm_107a, not sm_{capability[0]}{capability[1]}"
    )


def source_digest(test: bool = False) -> str:
    """12 hex digits of SHA-256 over the source and the flags."""
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    defines = TEST_DEFINES if test else SERVED_DEFINES
    digest.update("\0".join(NVCC_FLAGS + CFLAGS + defines).encode())
    return digest.hexdigest()[:12]


def build(verbose: bool = False, test: bool = False) -> str:
    """Compile the library (if needed) under torch's extension build root; its path. ``test`` builds
    the test library (a different name: the served one never carries the test entries)."""
    from torch.utils.cpp_extension import load

    target = arch_target()
    name = f"{LIBRARY_NAME}{'_test' if test else ''}_sm{target}_{source_digest(test)}"
    path = load(
        name=name,
        sources=[str(SOURCE_DIR / SOURCES[0])],
        extra_cuda_cflags=list(NVCC_FLAGS)
        + [f"-gencode=arch=compute_{target},code=sm_{target}"]
        + list(TEST_DEFINES if test else SERVED_DEFINES),
        extra_cflags=list(CFLAGS),
        is_python_module=False,
        verbose=verbose,
    )
    return str(path) if path else name


def _bind(path: str, test: bool) -> SimpleNamespace:
    c_vp, c_i, c_ll, c_d = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_double
    lib = ctypes.CDLL(path)
    lib.dep8_swaf_abi.restype = c_i
    lib.dep8_swaf_last_error.restype = ctypes.c_char_p
    lib.dep8_swaf_sizes.restype = c_i
    lib.dep8_swaf_sizes.argtypes = [ctypes.POINTER(c_ll), c_i]
    lib.dep8_swaf_pieces_bound.restype = c_ll
    lib.dep8_swaf_pieces_bound.argtypes = [c_ll, c_ll, c_ll]
    lib.dep8_swaf_smem_bytes.restype = c_ll
    lib.dep8_swaf_smem_bytes.argtypes = [c_i]
    lib.dep8_swaf_kernel_info.restype = c_i
    lib.dep8_swaf_kernel_info.argtypes = [c_i, ctypes.POINTER(c_ll), c_i]
    lib.dep8_swaf_prepare.restype = c_i
    lib.dep8_swaf_prepare.argtypes = [c_i, c_i]
    lib.dep8_swaf_launch.restype = c_i
    lib.dep8_swaf_launch.argtypes = [ctypes.POINTER(SwafArgs), c_vp]
    if lib.dep8_swaf_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_swaf_abi()}, expected {ABI}")
    report = (c_ll * 12)()
    count = lib.dep8_swaf_sizes(report, 12)
    sizes = [int(v) for v in report][:count]
    if count != 12 or sizes[0] != ctypes.sizeof(SwafArgs):
        raise RuntimeError(
            f"{path}: SwafArgs is {sizes[0]} B in the library, {ctypes.sizeof(SwafArgs)} B here"
        )
    if test:
        lib.dep8_swaf_ng_test.restype = c_i
        lib.dep8_swaf_ng_test.argtypes = [c_vp, c_vp, c_ll, c_vp, c_i, c_d, c_vp]
        lib.dep8_swaf_delay_copy.restype = c_i
        lib.dep8_swaf_delay_copy.argtypes = [c_vp, c_vp, c_ll, c_ll, c_vp]

    def error() -> str:
        return (lib.dep8_swaf_last_error() or b"").decode(errors="replace")

    def kernel_info(npw: int = PRODUCER_WARPS) -> Tuple[int, ...]:
        """(registers, local bytes, static smem, max dynamic smem, max threads, binary version) of k_swaf<npw>."""
        out = (c_ll * 6)()
        if lib.dep8_swaf_kernel_info(npw, out, 6):
            raise RuntimeError(f"dep8 swa_persist kernel_info: {error()}")
        return tuple(int(v) for v in out)

    def prepare(npw: int = PRODUCER_WARPS, ring: int = RING) -> None:
        """k_swaf<npw>'s dynamic shared memory limit for ``ring`` on the current device (eagerly)."""
        if lib.dep8_swaf_prepare(npw, ring):
            raise RuntimeError(f"dep8 swa_persist prepare: {error()}")

    return SimpleNamespace(
        path=path,
        lib=lib,
        error=error,
        kernel_info=kernel_info,
        prepare=prepare,
        test=test,
        args_bytes=sizes[0],
        max_batch=sizes[1],
        max_pieces=sizes[2],
        heads=sizes[3],
        kv_heads=sizes[4],
        head_dim=sizes[5],
        page=sizes[6],
        width=sizes[7],
        partial_floats=sizes[8],
        max_ring=sizes[9],
        dyn_smem=sizes[10],
        out_width=sizes[11],
        pieces_bound=lambda batch, maxpages, grid: int(
            lib.dep8_swaf_pieces_bound(batch, maxpages, grid)
        ),
        smem_bytes=lambda ring: int(lib.dep8_swaf_smem_bytes(ring)),
    )


def library() -> SimpleNamespace:
    """Build, load and bind the served library once per process."""
    global _LOADED
    with _LOCK:
        if _LOADED is None:
            loaded = _bind(build(), test=False)
            loaded.digest = source_digest()
            _LOADED = loaded
        return _LOADED


def test_library() -> SimpleNamespace:
    """The test build, once per process; for tests only."""
    global _TEST
    with _LOCK:
        if _TEST is None:
            loaded = _bind(build(test=True), test=True)
            loaded.digest = source_digest(test=True)
            _TEST = loaded
        return _TEST


def check_kernel(lib: SimpleNamespace) -> Optional[str]:
    """Why the loaded k_swaf cannot run one CTA of the served launch per SM, or None: the static plus the
    dynamic shared memory of the served ring within the device's per-block opt-in limit, and the threads
    and registers of one CTA within one SM."""
    regs, local, static, _, max_threads, _ = lib.kernel_info(PRODUCER_WARPS)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    optin = getattr(props, "shared_memory_per_block_optin", None)
    need = static + lib.smem_bytes(RING)
    problems = []
    if optin is not None and need > optin:
        problems.append(f"{need} B of shared memory per CTA, the device allows {optin}")
    if max_threads < THREADS:
        problems.append(f"at most {max_threads} threads per CTA, the launch has {THREADS}")
    if regs * THREADS > getattr(props, "regs_per_multiprocessor", 65536):
        problems.append(f"{regs} registers x {THREADS} threads exceed one SM's register file")
    return "; ".join(problems) or None


def describe(lib: SimpleNamespace) -> str:
    """The library and its kernel's compiled resources, for the install line."""
    regs, local, static, *_ = lib.kernel_info(PRODUCER_WARPS)
    return (
        f"library {pathlib.Path(lib.path).name} (sources {lib.digest}), k_swaf<{PRODUCER_WARPS}> {regs} registers, "
        f"{local} B local, {static} B static + {lib.smem_bytes(RING)} B dynamic shared memory, ring {RING}, "
        f"{PRODUCER_WARPS} producer warps, flags {FLAGS}, at most {lib.max_pieces} pieces per CTA"
    )


def launch(
    lib: SimpleNamespace,
    qkv: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: Optional[torch.Tensor],
    seq_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    cache: torch.Tensor,
    out: torch.Tensor,
    ws: torch.Tensor,
    cnt: torch.Tensor,
    launches: Optional[torch.Tensor],
    batch: int,
    window: int,
    eps_qk: float,
    q_scale: float,
    sm_scale: float,
    eps_o: float,
    pdl: bool,
    grid: int,
    ring: int = RING,
    flags: int = FLAGS,
    npw: int = PRODUCER_WARPS,
    dbg_q8: Optional[torch.Tensor] = None,
    dbg_attn: Optional[torch.Tensor] = None,
    xo: Optional[torch.Tensor] = None,
) -> None:
    """One k_swaf launch on the current stream (the C ABI's argument checks raise ``RuntimeError``)."""

    def ptr(t: Optional[torch.Tensor]) -> Optional[int]:
        return None if t is None else t.data_ptr()

    args = SwafArgs(
        qkv=qkv.data_ptr(),
        qkv_stride=qkv.stride(0),
        cos_sin=cos_sin.data_ptr(),
        positions=ptr(positions),
        seq_lens=seq_lens.data_ptr(),
        bt=block_offsets.data_ptr(),
        bt_sb=block_offsets.stride(0),
        bt_skv=block_offsets.stride(1),
        pool=cache.data_ptr(),
        out=out.data_ptr(),
        ws=ws.data_ptr(),
        cnt=cnt.data_ptr(),
        dbg_q8=ptr(dbg_q8),
        dbg_attn=ptr(dbg_attn),
        xo=ptr(xo),
        launches=ptr(launches),
        eps_qk=eps_qk,
        q_scale=q_scale,
        sm_scale=sm_scale,
        eps_o=eps_o,
        B=batch,
        W=window,
        maxpages=window // lib.page + 1 + (1 if window % lib.page else 0),
        ring=ring,
        flags=flags,
        grid=grid,
        pdl=1 if pdl else 0,
        npw=npw,
    )
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    if lib.lib.dep8_swaf_launch(ctypes.byref(args), ctypes.c_void_p(stream)):
        raise RuntimeError(f"dep8 swa_persist: {lib.error()}")
