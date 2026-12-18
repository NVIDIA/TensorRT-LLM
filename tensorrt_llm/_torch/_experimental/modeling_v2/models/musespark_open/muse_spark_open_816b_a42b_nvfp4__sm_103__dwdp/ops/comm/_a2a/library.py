# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE all-to-all CUDA libraries of this target: JIT build, C ABI binding, agreed load.

One library per kernel family, each built from the ``.cu`` / ``.cuh`` sources beside this file:

* ``a2a_v2`` (``dep8_a2a_v2.cu`` + ``a2a_v2.cuh``): the one-kernel dispatch (LL rows, routing per
  CTA, fused sanitize) and the pull combine of decode-sized rounds, with their epoch resync;
* ``a2a_ctx`` (``dep8_ctx_a2a.cu`` + ``ctx_a2a.cuh``): the persistent-grid combine of the stock
  protocol's large rounds (its prepare: ``flag_val += 1``), on the stock flags and workspace words.
* ``a2a_stack`` (``dep8_a2a_stack.cu`` + ``as_kernels.cuh`` + ``hop_kernels.cuh``): the composed decode
  stack's three kernels -- the one-hop dispatch that writes the rows straight into the expert input
  layout with in-band word validity and the experts' routing metadata (``lxm_dispatch_kernel``), the
  finalize that pushes each finalized row into its source's combine-in buffer and resets the
  consumed dispatch chunks (``fin2_kernel``), and the polling combine (``shc_combine_kernel``) --
  with the region helpers of their transport (sentinel fill, hygiene count, epoch resync).

Each is built by ``ops/_jit`` (the target's shared JIT machinery) with
``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's
extension build root (``TORCH_EXTENSIONS_DIR``); the library name carries a digest of its sources
and the flags, so a changed source never loads a stale build. The C ABI is bound with ``ctypes`` and
checked against the library's own report (ABI version, argument struct sizes). ``load_agreed``
loads one on every rank of the TP group and agrees on the outcome, so a rank whose build fails does
not leave its peers spinning in the first round of a protocol it cannot run.
"""

from __future__ import annotations

import ctypes
import dataclasses
import pathlib
from types import SimpleNamespace
from typing import Any, Callable, Dict, Tuple

from ... import _jit

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
#: nvcc flags (the measured build's, without the static runtime: torch's loader links the
#: shared one). The arch flag is added per device (``_jit.arch_target``).
NVCC_FLAGS = ("-O3", "-std=c++17", "-lineinfo")


@dataclasses.dataclass(frozen=True)
class Spec:
    """One library: its name, its sources (the first is the translation unit), its ABI version and
    the binder that checks and describes its C ABI."""

    key: str
    library_name: str
    sources: Tuple[str, ...]
    abi: int
    bind: Callable[[str], SimpleNamespace]

    def jit(self) -> _jit.Spec:
        """The build spec (``ops/_jit``): this file's directory and flags, the translation unit
        compiled with the directory on the include path."""
        return _jit.Spec(
            library_name=self.library_name,
            source_dir=SOURCE_DIR,
            sources=self.sources,
            nvcc_flags=NVCC_FLAGS,
            what="the dep8 all-to-all kernels",
        )


def source_digest(spec: Spec) -> str:
    """12 hex digits of SHA-256 over the sources and ``NVCC_FLAGS`` (``_jit.source_digest``)."""
    return _jit.source_digest(spec.jit())


def build(spec: Spec, verbose: bool = False) -> str:
    """Compile ``spec`` (if needed) under torch's extension build root; the library's path."""
    return _jit.build(spec.jit(), verbose)


# --------------------------------------------------------------------------------------------------
# a2a_v2
# --------------------------------------------------------------------------------------------------


def _bind_a2a_v2(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class DispatchArgs(ctypes.Structure):
        _fields_ = [
            ("experts", c_vp),
            ("src", c_vp * 4),
            ("bytes", c_i * 4),
            ("vec_begin", c_i * 5),
            ("recv_off", c_i64 * 4),
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("sy0", c_vp),
            ("sy_stride", c_i64),
            ("off_topk_target", c_i64),
            ("off_topk_send", c_i64),
            ("np", c_i),
            ("ep", c_i),
            ("me", c_i),
            ("L", c_i),
            ("rmax", c_i),
            ("ep_base", c_i),
            ("ep_rem", c_i),
            ("expert_payload", c_i),
            ("invalid_id", c_i),
            ("timeout", c_i64),
            ("stamps", c_vp),
            ("real_rows", c_vp),
        ]

    class CombineArgs(ctypes.Structure):
        _fields_ = [
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("sy0", c_vp),
            ("sy_stride", c_i64),
            ("comb_off", c_i64),
            ("off_topk_target", c_i64),
            ("off_topk_send", c_i64),
            ("out", c_vp),
            ("ep", c_i),
            ("me", c_i),
            ("L", c_i),
            ("rmax", c_i),
            ("hidden", c_i),
            ("split", c_i),
            ("sig_fence", c_i),
            ("timeout", c_i64),
            ("stamps", c_vp),
        ]

    lib = ctypes.CDLL(path)
    lib.dep8_a2a_v2_abi.restype = c_i
    lib.dep8_a2a_v2_sizes.restype = c_i
    lib.dep8_a2a_v2_sizes.argtypes = [ctypes.POINTER(c_i64), c_i]
    lib.dep8_a2a_v2_dispatch.restype = c_i
    lib.dep8_a2a_v2_dispatch.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    lib.dep8_a2a_v2_combine.restype = c_i
    lib.dep8_a2a_v2_combine.argtypes = [ctypes.POINTER(CombineArgs), c_i, c_vp]
    lib.dep8_a2a_v2_epoch_resync.restype = c_i
    lib.dep8_a2a_v2_epoch_resync.argtypes = [c_vp, c_vp]
    if lib.dep8_a2a_v2_abi() != A2A_V2.abi:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_a2a_v2_abi()}, expected {A2A_V2.abi}")

    def sizes(ep: int) -> Tuple[int, ...]:
        """The library's layout report for ``ep`` ranks: (sizeof DispatchArgs, sizeof CombineArgs,
        fence-protocol sync bytes, LL sync bytes, max tokens per rank, max ep, LL dispatch row bytes,
        LL combine row bytes)."""
        out = (c_i64 * 8)()
        lib.dep8_a2a_v2_sizes(out, c_i(ep))
        return tuple(int(v) for v in out)

    report = sizes(8)
    if report[0] != ctypes.sizeof(DispatchArgs) or report[1] != ctypes.sizeof(CombineArgs):
        raise RuntimeError(
            f"{path}: argument struct sizes {list(report[:2])} do not match "
            f"{[ctypes.sizeof(DispatchArgs), ctypes.sizeof(CombineArgs)]}"
        )
    return SimpleNamespace(
        path=path,
        lib=lib,
        ctypes=ctypes,
        DispatchArgs=DispatchArgs,
        CombineArgs=CombineArgs,
        sizes=sizes,
        max_tokens=report[4],
        max_ep=report[5],
        ll_row_bytes=report[6],
        llc_row_bytes=report[7],
    )


A2A_V2 = Spec(
    "a2a_v2", "musespark_open_dep8_a2a_v2", ("dep8_a2a_v2.cu", "a2a_v2.cuh"), 3, _bind_a2a_v2
)


# --------------------------------------------------------------------------------------------------
# a2a_ctx
# --------------------------------------------------------------------------------------------------


def _bind_a2a_ctx(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class CombineArgs(ctypes.Structure):
        _fields_ = [
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("comb_off", c_i64),
            ("off_flag_val", c_i64),
            ("off_combine_flags", c_i64),
            ("off_topk_target", c_i64),
            ("off_topk_send", c_i64),
            ("out", c_vp),
            ("ep", c_i),
            ("me", c_i),
            ("L", c_i),
            ("rmax", c_i),
            ("hidden", c_i),
            ("timeout", c_i64),
            ("stamps", c_vp),
        ]

    lib = ctypes.CDLL(path)
    lib.dep8_ctx_a2a_abi.restype = c_i
    lib.dep8_ctx_a2a_sizes.restype = c_i
    lib.dep8_ctx_a2a_sizes.argtypes = [ctypes.POINTER(c_i64)]
    lib.dep8_ctx_a2a_combine.restype = c_i
    lib.dep8_ctx_a2a_combine.argtypes = [ctypes.POINTER(CombineArgs), c_i, c_vp]
    if lib.dep8_ctx_a2a_abi() != A2A_CTX.abi:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_ctx_a2a_abi()}, expected {A2A_CTX.abi}")
    report = (c_i64 * 3)()
    lib.dep8_ctx_a2a_sizes(report)
    if report[0] != ctypes.sizeof(CombineArgs) or report[2] != 8:
        raise RuntimeError(
            f"{path}: argument struct size / top_k {list(report)} do not match "
            f"{[ctypes.sizeof(CombineArgs), 8]}"
        )
    return SimpleNamespace(
        path=path, lib=lib, ctypes=ctypes, CombineArgs=CombineArgs, max_ep=int(report[1])
    )


A2A_CTX = Spec(
    "a2a_ctx", "musespark_open_dep8_a2a_ctx", ("dep8_ctx_a2a.cu", "ctx_a2a.cuh"), 2, _bind_a2a_ctx
)

# --------------------------------------------------------------------------------------------------
# a2a_stack
# --------------------------------------------------------------------------------------------------


def _bind_a2a_stack(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64, c_f = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float

    class DispatchArgs(ctypes.Structure):  # astk::LXMArgs
        _fields_ = [
            ("experts", c_vp),
            ("q", c_vp),
            ("qs", c_vp),
            ("sc", c_vp),
            ("lx0", c_vp),
            ("lx_stride", c_i64),
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("sy0", c_vp),
            ("sy_stride", c_i64),
            ("off_topk_target", c_i64),
            ("off_topk_send", c_i64),
            ("e2p", c_vp),
            ("p2t", c_vp),
            ("cta_batch", c_vp),
            ("cta_mnlim", c_vp),
            ("num_nonexit", c_vp),
            ("perm_size", c_vp),
            ("timeout", c_i64),
            ("spin_pre_ns", c_i64),
            ("spin_post_ns", c_i64),
            ("stamps", c_vp),
            ("ep", c_i),
            ("me", c_i),
            ("L", c_i),
            ("rmax", c_i),
            ("ep_base", c_i),
            ("ep_rem", c_i),
            ("par", c_i),
            ("loc_off", c_i),
            ("nloc", c_i),
            ("tile_log2", c_i),
            ("trig_mode", c_i),
            ("pad_", c_i),
        ]

    class FinalizeArgs(ctypes.Structure):  # astk::FinArgs
        _fields_ = [
            ("g2", c_vp),
            ("g2_rs", c_i64),
            ("e2p", c_vp),
            ("w", c_vp),
            ("nw", c_vp),
            ("out", c_vp),
            ("lx0", c_vp),
            ("lx_stride", c_i64),
            ("sy0", c_vp),
            ("sy_stride", c_i64),
            ("eps", c_f),
            ("g2_rows", c_i),
            ("me", c_i),
            ("ep", c_i),
            ("rmax", c_i),
            ("par", c_i),
            ("flags", c_i),
            ("trig_mode", c_i),
            ("meta", c_i),
            ("pad_", c_i),
        ]

    class CombineArgs(ctypes.Structure):  # dep8a2a::V2CombineArgs (the a2a_v2 library's)
        _fields_ = [
            ("ws0", c_vp),
            ("ws_stride", c_i64),
            ("sy0", c_vp),
            ("sy_stride", c_i64),
            ("comb_off", c_i64),
            ("off_topk_target", c_i64),
            ("off_topk_send", c_i64),
            ("out", c_vp),
            ("ep", c_i),
            ("me", c_i),
            ("L", c_i),
            ("rmax", c_i),
            ("hidden", c_i),
            ("split", c_i),
            ("sig_fence", c_i),
            ("timeout", c_i64),
            ("stamps", c_vp),
        ]

    lib = ctypes.CDLL(path)
    lib.dep8_a2a_stack_abi.restype = c_i
    lib.dep8_a2a_stack_sizes.restype = c_i
    lib.dep8_a2a_stack_sizes.argtypes = [ctypes.POINTER(c_i64), c_i]
    lib.dep8_a2a_stack_dispatch.restype = c_i
    lib.dep8_a2a_stack_dispatch.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    lib.dep8_a2a_stack_dispatch_tok.restype = c_i
    lib.dep8_a2a_stack_dispatch_tok.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    # diagnostics only: the served token-grid dispatch's STAMP instantiation (DispatchArgs.stamps = rmax x 32 u64)
    lib.dep8_a2a_stack_dispatch_tok_stamp.restype = c_i
    lib.dep8_a2a_stack_dispatch_tok_stamp.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    # the lean token-grid dispatch (gen lever a2a_dispatch_lean) + its STAMP instantiation (diagnostics only)
    lib.dep8_a2a_stack_dispatch_tok_lean.restype = c_i
    lib.dep8_a2a_stack_dispatch_tok_lean.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    lib.dep8_a2a_stack_dispatch_tok_lean_stamp.restype = c_i
    lib.dep8_a2a_stack_dispatch_tok_lean_stamp.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    lib.dep8_a2a_stack_finalize.restype = c_i
    lib.dep8_a2a_stack_finalize.argtypes = [ctypes.POINTER(FinalizeArgs), c_i, c_i, c_vp]
    lib.dep8_a2a_stack_combine.restype = c_i
    lib.dep8_a2a_stack_combine.argtypes = [ctypes.POINTER(CombineArgs), c_i, c_vp]
    for name in ("dep8_a2a_stack_fill32", "dep8_a2a_stack_garbage"):
        getattr(lib, name).restype = c_i
        getattr(lib, name).argtypes = [c_vp, c_i64, ctypes.c_uint32, c_vp]
    lib.dep8_a2a_stack_fill64.restype = c_i
    lib.dep8_a2a_stack_fill64.argtypes = [c_vp, c_i64, ctypes.c_uint64, c_vp]
    lib.dep8_a2a_stack_count_ne32.restype = c_i
    lib.dep8_a2a_stack_count_ne32.argtypes = [c_vp, c_i64, ctypes.c_uint32, c_vp, c_vp]
    lib.dep8_a2a_stack_count_ne64.restype = c_i
    lib.dep8_a2a_stack_count_ne64.argtypes = [c_vp, c_i64, ctypes.c_uint64, c_vp, c_vp]
    lib.dep8_a2a_stack_epoch_resync.restype = c_i
    lib.dep8_a2a_stack_epoch_resync.argtypes = [c_vp, c_vp]
    if lib.dep8_a2a_stack_abi() != A2A_STACK.abi:
        raise RuntimeError(
            f"{path}: ABI version {lib.dep8_a2a_stack_abi()}, expected {A2A_STACK.abi}"
        )

    def sizes(ep: int) -> Tuple[int, ...]:
        """The library's layout report for ``ep`` ranks: (sizeof DispatchArgs, sizeof FinalizeArgs, sizeof
        CombineArgs, LX bytes, LX bytes of one parity, hop region bytes, CIN offset of parity 0, max tokens per
        rank, max local experts, E_d offset, E_c offset, max ep, two layout probes)."""
        out = (c_i64 * 14)()
        lib.dep8_a2a_stack_sizes(out, c_i(ep))
        return tuple(int(v) for v in out)

    report = sizes(8)
    if report[:3] != (
        ctypes.sizeof(DispatchArgs),
        ctypes.sizeof(FinalizeArgs),
        ctypes.sizeof(CombineArgs),
    ):
        raise RuntimeError(
            f"{path}: argument struct sizes {list(report[:3])} do not match "
            f"{[ctypes.sizeof(DispatchArgs), ctypes.sizeof(FinalizeArgs), ctypes.sizeof(CombineArgs)]}"
        )
    if report[12:] != (256 * 2352 + 9 * 16, 256 * 2368 + 3 * 64 + 2 * 16):
        raise RuntimeError(
            f"{path}: dispatch-region layout probes {list(report[12:])} are not the shipped layout's"
        )
    return SimpleNamespace(
        path=path,
        lib=lib,
        ctypes=ctypes,
        DispatchArgs=DispatchArgs,
        FinalizeArgs=FinalizeArgs,
        CombineArgs=CombineArgs,
        sizes=sizes,
        max_tokens=report[7],
        max_local=report[8],
        epoch_d_offset=report[9],
        epoch_c_offset=report[10],
        max_ep=report[11],
    )


A2A_STACK = Spec(
    "a2a_stack",
    "musespark_open_dep8_a2a_stack",
    ("dep8_a2a_stack.cu", "as_kernels.cuh", "hop_kernels.cuh", "a2a_v2.cuh"),
    1,
    _bind_a2a_stack,
)

#: Every library, by key.
SPECS: Dict[str, Spec] = {spec.key: spec for spec in (A2A_V2, A2A_CTX, A2A_STACK)}


#: The bound libraries of this process, by key (the ops call ``library`` on every round: no build
#: spec is made and no lock taken once a library is bound).
_BOUND: Dict[str, SimpleNamespace] = {}


def library(key: str) -> SimpleNamespace:
    """Build, load and bind library ``key`` once per process."""
    lib = _BOUND.get(key)
    if lib is None:
        spec = SPECS[key]
        lib = _BOUND[key] = _jit.load(spec.jit(), spec.bind)
    return lib


def a2a_v2() -> SimpleNamespace:
    """The ``a2a_v2`` library (built and bound on first use)."""
    return library("a2a_v2")


def a2a_ctx() -> SimpleNamespace:
    """The ``a2a_ctx`` library (built and bound on first use)."""
    return library("a2a_ctx")


def a2a_stack() -> SimpleNamespace:
    """The ``a2a_stack`` library (built and bound on first use)."""
    return library("a2a_stack")


def load_agreed(mapping: Any, key: str) -> SimpleNamespace:
    """``library(key)`` on every rank of ``mapping``'s TP group, then an agreement (collective).

    Raises:
        RuntimeError: on every rank when the library failed to build or load on any rank.
    """
    return _jit.load_agreed(mapping, lambda: library(key), f"dep8 all-to-all: the {key} library")
