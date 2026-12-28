# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch CuTe DSL ``InGraph.prologue_op`` for ``device_copy.CopyPlan``.

Replaces the default three-launch Triton prologue (``_graph_scatter_kernel`` H2D +
``_graph_scatter_kernel`` D2D + ``window[:16].zero_()``) with a single 1-CTA (8-warp)
TVM-FFI CuTe DSL launch reading from the early-copied device window.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

_THREADS = 256
_WARPS = _THREADS // 32
_HEADER_BYTES = 16
_DESC_BYTES = 24

_COMPILED: dict[tuple[int, int], Any] = {}
# Populated lazily on first GPU launch so CPU-only callers stay importable without CuTe DSL.
cuda_driver: Any = None
cutlass: Any = None
cute: Any = None
_copy_plan_prologue_kernel: Any = None
_copy_plan_prologue_jit: Any = None


def _i64_at(address, index):
    ptr = cute.make_ptr(
        cutlass.Int64,
        address + cutlass.Int64(index) * cutlass.Int64(8),
        cute.AddressSpace.gmem,
        assumed_align=8,
    )
    return cute.make_tensor(ptr, cute.make_layout((1,)))


def _u32_at(address, offset):
    ptr = cute.make_ptr(
        cutlass.Uint32,
        address + cutlass.Int64(offset),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    return cute.make_tensor(ptr, cute.make_layout((1,)))


def _u8_at(address, offset):
    ptr = cute.make_ptr(
        cutlass.Uint8,
        address + cutlass.Int64(offset),
        cute.AddressSpace.gmem,
        assumed_align=1,
    )
    return cute.make_tensor(ptr, cute.make_layout((1,)))


def _ensure_cutedsl_defs() -> None:
    """Lazy-import CuTe DSL and bind kernel/jit callables in module globals."""
    global cuda_driver, cutlass, cute, _copy_plan_prologue_kernel, _copy_plan_prologue_jit
    if _copy_plan_prologue_jit is not None:
        return

    import cuda.bindings.driver as _cuda_driver
    import cutlass as _cutlass
    import cutlass.cute as _cute

    cuda_driver = _cuda_driver
    cutlass = _cutlass
    cute = _cute

    @cute.kernel
    def _kernel(
        window_addr: cutlass.Int64,
        epoch_addr: cutlass.Int64,
        max_desc: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)

        raw_h2d = _i64_at(window_addr, cutlass.Int64(0))[0]
        raw_d2d = _i64_at(window_addr, cutlass.Int64(1))[0]
        max_d = cutlass.Int64(max_desc)
        num_h2d = raw_h2d
        num_d2d = raw_d2d
        if num_h2d > max_d:
            num_h2d = max_d
        if num_d2d > max_d:
            num_d2d = max_d

        # Phase 1: all staged host copies (src is byte offset into window_addr).
        idx = cutlass.Int64(warp)
        while idx < num_h2d:
            d = cutlass.Int64(2) + cutlass.Int64(3) * idx
            dst = _i64_at(window_addr, d)[0]
            src = window_addr + _i64_at(window_addr, d + cutlass.Int64(1))[0]
            nbytes = _i64_at(window_addr, d + cutlass.Int64(2))[0]
            aligned4 = ((dst | src) & cutlass.Int64(3)) == cutlass.Int64(0)
            if aligned4:
                n4 = nbytes & ~cutlass.Int64(3)
                o = cutlass.Int64(lane) * cutlass.Int64(4)
                while o < n4:
                    _u32_at(dst, o)[0] = _u32_at(src, o)[0]
                    o = o + cutlass.Int64(128)
                rem = nbytes - n4
                if cutlass.Int64(lane) < rem:
                    o_tail = n4 + cutlass.Int64(lane)
                    _u8_at(dst, o_tail)[0] = _u8_at(src, o_tail)[0]
            else:
                o = cutlass.Int64(lane)
                while o < nbytes:
                    _u8_at(dst, o)[0] = _u8_at(src, o)[0]
                    o = o + cutlass.Int64(32)
            idx = idx + cutlass.Int64(_WARPS)

        cute.arch.barrier()

        # Phase 2: all staged device copies (src is a device pointer; sees Phase 1 writes).
        # Use raw_h2d as the D2D descriptor base so clamping Phase 1 does not alias into H2D descriptors.
        idx = cutlass.Int64(warp)
        while idx < num_d2d:
            d = cutlass.Int64(2) + cutlass.Int64(3) * (raw_h2d + idx)
            dst = _i64_at(window_addr, d)[0]
            src = _i64_at(window_addr, d + cutlass.Int64(1))[0]
            nbytes = _i64_at(window_addr, d + cutlass.Int64(2))[0]
            aligned4 = ((dst | src) & cutlass.Int64(3)) == cutlass.Int64(0)
            if aligned4:
                n4 = nbytes & ~cutlass.Int64(3)
                o = cutlass.Int64(lane) * cutlass.Int64(4)
                while o < n4:
                    _u32_at(dst, o)[0] = _u32_at(src, o)[0]
                    o = o + cutlass.Int64(128)
                rem = nbytes - n4
                if cutlass.Int64(lane) < rem:
                    o_tail = n4 + cutlass.Int64(lane)
                    _u8_at(dst, o_tail)[0] = _u8_at(src, o_tail)[0]
            else:
                o = cutlass.Int64(lane)
                while o < nbytes:
                    _u8_at(dst, o)[0] = _u8_at(src, o)[0]
                    o = o + cutlass.Int64(32)
            idx = idx + cutlass.Int64(_WARPS)

        cute.arch.barrier()

        # Phase 3: clear the window header (empty for any un-updated replay) and bump optional epoch.
        if tidx == cutlass.Int32(0):
            _i64_at(window_addr, cutlass.Int64(0))[0] = cutlass.Int64(0)
            _i64_at(window_addr, cutlass.Int64(1))[0] = cutlass.Int64(0)
            if epoch_addr != cutlass.Int64(0):
                _i64_at(epoch_addr, cutlass.Int64(0))[0] = _i64_at(epoch_addr, cutlass.Int64(0))[
                    0
                ] + cutlass.Int64(1)

    _copy_plan_prologue_kernel = _kernel

    @cute.jit
    def _jit(
        window_addr: cutlass.Int64,
        epoch_addr: cutlass.Int64,
        max_desc: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _copy_plan_prologue_kernel(window_addr, epoch_addr, max_desc).launch(
            grid=(1, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    _copy_plan_prologue_jit = _jit


def _get_compiled(device: torch.device) -> Any:
    """Compile and cache the prologue kernel per SM capability."""
    cap = torch.cuda.get_device_capability(device)
    compiled = _COMPILED.get(cap)
    if compiled is not None:
        return compiled
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("copy_plan_prologue must be warmed up before CUDA graph capture")
    _ensure_cutedsl_defs()
    with torch.cuda.device(device):
        compiled = cute.compile(
            _copy_plan_prologue_jit,
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            cute.runtime.make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    _COMPILED[cap] = compiled
    return compiled


def copy_plan_prologue(window: torch.Tensor, epoch: Optional[torch.Tensor], max_desc: int) -> None:
    """One-launch ``device_copy.PrologueOp`` backed by TVM-FFI CuTe DSL."""
    if max_desc <= 0:
        raise ValueError(f"max_desc must be > 0, got {max_desc}")
    min_bytes = _HEADER_BYTES + _DESC_BYTES * max_desc
    if (
        not window.is_cuda
        or not window.is_contiguous()
        or window.dtype != torch.uint8
        or window.numel() < min_bytes
        or window.data_ptr() % 8 != 0
    ):
        raise ValueError(
            f"window must be 8-byte aligned contiguous CUDA uint8 with at least {min_bytes} bytes, "
            f"got device={window.device} dtype={window.dtype} numel={window.numel()} "
            f"contiguous={window.is_contiguous()} ptr=0x{window.data_ptr():x}"
        )
    if epoch is not None and (
        not epoch.is_cuda
        or not epoch.is_contiguous()
        or epoch.dtype != torch.int64
        or epoch.numel() != 1
        or epoch.device != window.device
    ):
        raise ValueError(
            f"epoch must be contiguous CUDA int64[1] on {window.device}, "
            f"got device={epoch.device} dtype={epoch.dtype} numel={epoch.numel()} "
            f"contiguous={epoch.is_contiguous()}"
        )
    compiled = _get_compiled(window.device)
    epoch_addr = 0 if epoch is None else int(epoch.data_ptr())
    stream = cuda_driver.CUstream(int(torch.cuda.current_stream(window.device).cuda_stream))
    compiled(int(window.data_ptr()), epoch_addr, int(max_desc), stream)
