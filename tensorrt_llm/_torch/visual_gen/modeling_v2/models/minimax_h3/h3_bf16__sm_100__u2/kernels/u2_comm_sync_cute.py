# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 2-GPU (Ulysses=2) SM100 BF16 CE/asymmetric-split path.

"""SM100 Blackwell CuTe-DSL communication & synchronization micro-kernels for MiniMax-H3 V2 U2.

Provides two silicon-verified (``i2b_screen002``) primitives:
  - **``run_sm_p2p_copy_norm_512b`` (Fix C):** 1-CTA (128-thread) SM NVLink P2P copy of the
    512 B ``qk_max`` norm buffer with fused ``st.relaxed.gpu.global`` zeroing of the local send
    slot, eliminating ``peer_norm_u8.copy_`` CE contention and the async send-norm zero event
    chain before ``pool.barrier`` (``-49.16 us/call`` 2-orient mean, bit-for-bit exact).
  - **``put_slab_signal_i32``:** 1-thread ``st.release.sys.global.u32`` monotonic slab-arrival
    signal used by ``LinearGemmTwoSourceLocalFirstC21Sm100`` (3-slab local-first FullK,
    ``-20.01 us/call`` 2-orient mean, 16/16 ABBA pairs faster).

Design invariant: intentionally omits ``from __future__ import annotations`` so every
``@dsl_user_op`` / ``@cute.kernel`` / ``@cute.jit`` annotation evaluates eagerly under CuTe-DSL.
"""

from typing import Any

import torch

try:
    from tensorrt_llm._utils import get_sm_version as _get_sm_version
except Exception:  # pragma: no cover - standalone import fallback
    _get_sm_version = None

_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
try:
    import cutlass
    import cutlass.cute as cute
    import tvm_ffi  # noqa: F401
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import T, dsl_user_op

    _CUTE_DSL_AVAILABLE = True
except ImportError:
    _CUTE_DSL_AVAILABLE = False


_DISPATCH_COUNTS: dict[str, int] = {
    "sm_p2p_copy_norm_512b": 0,
    "put_slab_signal": 0,
}


def get_u2_comm_sync_dispatch_counts() -> dict[str, int]:
    """Return a snapshot of dispatch counts for U2 comm-sync CuTe kernels."""
    return dict(_DISPATCH_COUNTS)


def reset_u2_comm_sync_dispatch_counts() -> None:
    """Reset dispatch counts for U2 comm-sync CuTe kernels."""
    for key in _DISPATCH_COUNTS:
        _DISPATCH_COUNTS[key] = 0


def wrap_s32(val: int) -> int:
    """Wrap an integer to signed 32-bit two's complement."""
    masked = int(val) & 0xFFFFFFFF
    if masked >= 0x80000000:
        return masked - 0x100000000
    return masked


def next_seq_s32(seq: int) -> int:
    """Return the next monotonic signed 32-bit sequence counter."""
    return wrap_s32(int(seq) + 1)


def compute_slab_edges(total_rows: int, boundaries: tuple[int, ...]) -> tuple[int, ...]:
    """Return monotonic clamped row edges ``(0, b0, ..., total_rows)`` for CE slab copies."""
    n_rows = max(0, int(total_rows))
    edges = [0]
    for bound in boundaries:
        edges.append(min(max(edges[-1], int(bound)), n_rows))
    edges.append(n_rows)
    return tuple(edges)


def u2_comm_sync_cute_available() -> bool:
    """Return True when CuTe-DSL and an SM100/SM103 Blackwell GPU are available."""
    if not (_CUTE_DSL_AVAILABLE and torch.cuda.is_available()):
        return False
    if _get_sm_version is not None:
        return _get_sm_version() in (100, 103)
    return tuple(torch.cuda.get_device_capability()) in ((10, 0), (10, 3))


if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:

    @dsl_user_op
    def _ld_acquire_gpu_u32(addr: cutlass.Int64, *, loc=None, ip=None):
        res = llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return cutlass.Uint32(res)

    @dsl_user_op
    def _st_release_sys_u32(addr: cutlass.Int64, val: cutlass.Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "st.release.sys.global.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_relaxed_gpu_u32(addr: cutlass.Int64, val: cutlass.Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "st.relaxed.gpu.global.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_acquire_sys_s32(addr: cutlass.Int64, *, loc=None, ip=None):
        res = llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.sys.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return cutlass.Int32(res)

    @dsl_user_op
    def _st_release_sys_s32(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "st.release.sys.global.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _nanosleep_u32(ns: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Int32(ns).ir_value(loc=loc, ip=ip)],
            "nanosleep.u32 $0;",
            "r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _warp_sync_all(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "bar.warp.sync 0xffffffff;",
            "",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _fence_proxy_async_global(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "fence.proxy.async.global;",
            "",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.kernel
    def h3_sm_p2p_copy_norm_512b_kernel(
        src: cute.Tensor,
        dst: cute.Tensor,
        n_elems: cutlass.Int32,
        zero_src: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        src_addr = src.iterator.toint().to(cutlass.Int64)  # pyrefly: ignore[missing-attribute]
        dst_addr = dst.iterator.toint().to(cutlass.Int64)  # pyrefly: ignore[missing-attribute]
        idx = tidx
        while idx < n_elems:
            off = cutlass.Int64(idx) * cutlass.Int64(4)
            val = _ld_acquire_gpu_u32(src_addr + off)
            _st_release_sys_u32(dst_addr + off, val)
            if zero_src != cutlass.Int32(0):
                _st_relaxed_gpu_u32(src_addr + off, cutlass.Uint32(0))
            idx = idx + cutlass.Int32(128)

    @cute.jit
    def _launch_sm_p2p_copy_norm_512b(
        src: cute.Tensor,
        dst: cute.Tensor,
        zero_src: cutlass.Int32,
        stream,
    ):
        n_elems = src.shape[0]
        h3_sm_p2p_copy_norm_512b_kernel(src, dst, n_elems, zero_src).launch(
            grid=(1, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def h3_put_slab_signal_kernel(
        sig_buf: cute.Tensor,
        elem_idx: cutlass.Int32,
        seq_val: cutlass.Int32,
    ):
        # pyrefly: ignore[missing-attribute]
        addr = sig_buf.iterator.toint().to(cutlass.Int64) + cutlass.Int64(elem_idx) * cutlass.Int64(
            4
        )
        _st_release_sys_s32(addr, seq_val)

    @cute.jit
    def _launch_put_slab_signal(
        sig_buf: cute.Tensor,
        elem_idx: cutlass.Int32,
        seq_val: cutlass.Int32,
        stream,
    ):
        h3_put_slab_signal_kernel(sig_buf, elem_idx, seq_val).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            stream=stream,
        )


_cache_sm_p2p_copy_norm: dict[int, Any] = {}
_cache_put_slab_signal: dict[int, Any] = {}


def cache_sizes() -> dict[str, int]:
    """Return current compile-cache entry counts for U2 comm-sync kernels."""
    return {
        "sm_p2p_copy_norm_512b": len(_cache_sm_p2p_copy_norm),
        "put_slab_signal": len(_cache_put_slab_signal),
    }


def _dev_index(device: int | torch.device | None) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, torch.device):
        return int(device.index if device.index is not None else torch.cuda.current_device())
    return int(device)


def _get_compiled_sm_p2p_copy_norm(device: int | torch.device | None):
    dev_idx = _dev_index(device)
    fn = _cache_sm_p2p_copy_norm.get(dev_idx)
    if fn is None:
        assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
        with torch.cuda.device(dev_idx), torch.inference_mode(False), torch.no_grad():
            n_sym = cute.sym_int()
            src_f = make_fake_tensor(cutlass.Int32, (n_sym,), stride=(1,), assumed_align=16)
            dst_f = make_fake_tensor(cutlass.Int32, (n_sym,), stride=(1,), assumed_align=16)
            fn = cute.compile(
                _launch_sm_p2p_copy_norm_512b,
                src_f,
                dst_f,
                cutlass.Int32(1),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _cache_sm_p2p_copy_norm[dev_idx] = fn
    return fn


def _get_compiled_put_slab_signal(device: int | torch.device | None):
    dev_idx = _dev_index(device)
    fn = _cache_put_slab_signal.get(dev_idx)
    if fn is None:
        assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
        with torch.cuda.device(dev_idx), torch.inference_mode(False), torch.no_grad():
            n_sym = cute.sym_int()
            sig_f = make_fake_tensor(cutlass.Int32, (n_sym,), stride=(1,), assumed_align=16)
            fn = cute.compile(
                _launch_put_slab_signal,
                sig_f,
                cutlass.Int32(0),
                cutlass.Int32(1),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _cache_put_slab_signal[dev_idx] = fn
    return fn


def run_sm_p2p_copy_norm_512b(
    src_u8: torch.Tensor,
    dst_u8: torch.Tensor,
    *,
    zero_src: bool = True,
) -> None:
    """Copy a 16B-aligned norm buffer (typically 512 B) to peer symm_mem via 1 SM CTA."""
    assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
    if (
        src_u8.numel() != dst_u8.numel()
        or (src_u8.numel() % 4) != 0
        or (src_u8.data_ptr() & 15) != 0
        or (dst_u8.data_ptr() & 15) != 0
    ):
        raise ValueError(
            f"Expected 16B-aligned equal-sized uint8 buffers (multiple of 4 B), "
            f"got src={src_u8.numel()}@{src_u8.data_ptr():#x}, "
            f"dst={dst_u8.numel()}@{dst_u8.data_ptr():#x}"
        )
    src_i32 = src_u8.reshape(-1).view(torch.int32)
    dst_i32 = dst_u8.reshape(-1).view(torch.int32)
    fn = _get_compiled_sm_p2p_copy_norm(src_u8.device)
    with torch.cuda.device(src_u8.device), torch.inference_mode(False), torch.no_grad():
        fn(src_i32, dst_i32, 1 if zero_src else 0)
    _DISPATCH_COUNTS["sm_p2p_copy_norm_512b"] += 1


def put_slab_signal_i32(
    peer_sig_i32: torch.Tensor,
    elem_idx: int,
    seq_val: int,
) -> None:
    """Emit a 1-thread ``st.release.sys.global.u32`` monotonic slab-arrival signal on current stream."""
    assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
    if (
        peer_sig_i32.dtype != torch.int32
        or not peer_sig_i32.is_contiguous()
        or peer_sig_i32.ndim != 1
        or (peer_sig_i32.data_ptr() & 15) != 0
    ):
        raise ValueError(
            f"Expected 16B-aligned contiguous 1D int32 signal buffer, "
            f"got dtype={peer_sig_i32.dtype} shape={tuple(peer_sig_i32.shape)} "
            f"ptr={peer_sig_i32.data_ptr():#x}"
        )
    fn = _get_compiled_put_slab_signal(peer_sig_i32.device)
    with torch.cuda.device(peer_sig_i32.device), torch.inference_mode(False), torch.no_grad():
        fn(peer_sig_i32, int(elem_idx), int(seq_val))
    _DISPATCH_COUNTS["put_slab_signal"] += 1


def precompile_u2_comm_sync_kernels(
    device: int | torch.device | None = None,
) -> dict[str, int]:
    """Precompile Fix C SM P2P copy and slab-signal put kernels at startup."""
    if not u2_comm_sync_cute_available():
        return cache_sizes()
    dev_idx = _dev_index(device)
    _get_compiled_sm_p2p_copy_norm(dev_idx)
    _get_compiled_put_slab_signal(dev_idx)
    return cache_sizes()
