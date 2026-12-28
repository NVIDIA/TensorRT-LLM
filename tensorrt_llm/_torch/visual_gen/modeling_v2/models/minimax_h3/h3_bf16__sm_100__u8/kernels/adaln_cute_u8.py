# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Blackwell SM100+ CuTe-DSL standalone AdaLN kernels for Ulysses-8 sharded regime.

Provides two dynamic-M, dynamic-mod-rows/cols SM100 CuTe-DSL kernels for ``D = 5376``:
1. ``adaln_norm_mod_cute``: fast SM100 CuTe-DSL ``norm_mod`` for Block 0 entry, replacing
   Triton ``_minimax_h3_adaln_kernel`` for ``1024 <= M <= 8192``.
2. ``adaln_gate_res_norm_mod_ext_cute``: fast SM100 CuTe-DSL replacement for Triton
   ``_minimax_h3_adaln_pow2_bf16_kernel`` (``gate_res_norm_mod_ext``) for ``1024 <= M <= 8192``.
"""

from __future__ import annotations

import torch

from ...kernels.adaln_cute import (
    _CUTE_AVAILABLE,
    KEEP,
    PF_DIST,
    PF_GRP,
    ROW_BYTES,
    STREAM,
    THREADS,
    WPT,
    D,
    _ensure_aligned_32,
    adaln_cute_available,
)

U8_MIN_ROWS = 1024
U8_MAX_ROWS = 8192

if _CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    from ...kernels.adaln_cute import (
        _ld_row,
        _st_row,
        fhadd2,
        fhmul2,
        fma_bf16x2,
        ld_shared_v4f,
        mul2,
        pack_bf16x2,
        prefetch_l2,
        sumsq_bf16x2,
    )

    @cute.kernel
    def _norm_mod_kernel(
        mX: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mM: cute.Tensor,
        mod_row_bytes: Int64,
        scale_off_bytes: Int64,
        shift_off_bytes: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        k = mIdx[row]
        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        row_off = Int64(row) * Int64(ROW_BYTES)
        x_p = mX.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
        m_p = mM.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
        w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        mod_p = (
            mMod.iterator.toint() + Int64(k) * mod_row_bytes  # pyrefly: ignore[missing-attribute]
        )

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    prefetch_l2(
                        mX.iterator.toint()  # pyrefly: ignore[missing-attribute]  # fmt: skip
                        + Int64(rp) * Int64(ROW_BYTES),  # pyrefly: ignore[missing-attribute]
                        nrow * ROW_BYTES,
                    )

        xv = _ld_row(x_p, off8, off4, STREAM)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(xv[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(xv[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
        hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)
        o2 = []
        for q in cutlass.range_constexpr(WPT):
            t = mul2(fhmul2(xv[q], wv[q]), rs2)
            nb = pack_bf16x2(t[0], t[1])
            u = fhmul2(nb, sv[q])
            v = fhadd2(nb, u[0], u[1])
            mm = fhadd2(hv[q], v[0], v[1])
            o2.append(pack_bf16x2(mm[0], mm[1]))
        _st_row(m_p, off8, off4, o2)

    @cute.jit
    def _launch_norm_mod(
        mX: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mM: cute.Tensor,
        scale_col: Int32,
        shift_col: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        rows = mX.shape[0]
        mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
        scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
        shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
        _norm_mod_kernel(
            mX,
            mW,
            mMod,
            mIdx,
            mM,
            mod_row_bytes,
            scale_off_bytes,
            shift_off_bytes,
            eps,
        ).launch(
            grid=[rows, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.kernel
    def _gate_res_norm_mod_ext_kernel(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        gate_row_bytes: Int64,
        mod_row_bytes: Int64,
        scale_off_bytes: Int64,
        shift_off_bytes: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        k = mIdx[row]
        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        row_off = Int64(row) * Int64(ROW_BYTES)
        x_p = mX.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
        a_p = mA.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
        x1_p = mX1.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
        m_p = mM.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
        w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        gate_p = (
            mGate.iterator.toint() + Int64(k) * gate_row_bytes  # pyrefly: ignore[missing-attribute]
        )
        mod_p = (
            mMod.iterator.toint() + Int64(k) * mod_row_bytes  # pyrefly: ignore[missing-attribute]
        )

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    pf_off = Int64(rp) * Int64(ROW_BYTES)
                    prefetch_l2(
                        mX.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                        nrow * ROW_BYTES,
                    )
                    prefetch_l2(
                        mA.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                        nrow * ROW_BYTES,
                    )

        xv = _ld_row(x_p, off8, off4, STREAM)
        av = _ld_row(a_p, off8, off4, STREAM)
        gv = _ld_row(gate_p, off8, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
        _st_row(x1_p, off8, off4, x1w)
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
        hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)
        o2 = []
        for q in cutlass.range_constexpr(WPT):
            t = mul2(fhmul2(x1w[q], wv[q]), rs2)
            nb = pack_bf16x2(t[0], t[1])
            u = fhmul2(nb, sv[q])
            v = fhadd2(nb, u[0], u[1])
            mm = fhadd2(hv[q], v[0], v[1])
            o2.append(pack_bf16x2(mm[0], mm[1]))
        _st_row(m_p, off8, off4, o2)

    @cute.jit
    def _launch_gate_res_norm_mod_ext(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        scale_col: Int32,
        shift_col: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        rows = mX.shape[0]
        gate_row_bytes = Int64(mGate.stride[0]) * Int64(2)
        mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
        scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
        shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
        _gate_res_norm_mod_ext_kernel(
            mX,
            mA,
            mGate,
            mW,
            mMod,
            mIdx,
            mX1,
            mM,
            gate_row_bytes,
            mod_row_bytes,
            scale_off_bytes,
            shift_off_bytes,
            eps,
        ).launch(
            grid=[rows, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    _compiled_norm_mod: dict[int, object] = {}
    _compiled_ext: dict[int, object] = {}

    def _get_compiled_norm_mod(device_idx: int):
        fn = _compiled_norm_mod.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            m_cols = cute.sym_int(divisibility=16)
            bf = cutlass.BFloat16
            fx = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fw = make_fake_compact_tensor(bf, (D,), stride_order=(0,), assumed_align=32)
            fmod = make_fake_compact_tensor(
                bf, (m_rows, m_cols), stride_order=(1, 0), assumed_align=32
            )
            fidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fm = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fn = cute.compile(
                _launch_norm_mod,
                fx,
                fw,
                fmod,
                fidx,
                fm,
                Int32(0),
                Int32(0),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_norm_mod[device_idx] = fn
        return fn

    def _get_compiled_ext(device_idx: int):
        fn = _compiled_ext.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            g_rows = cute.sym_int()
            g_stride = cute.sym_int(divisibility=16)
            m_rows = cute.sym_int()
            m_cols = cute.sym_int(divisibility=16)
            bf = cutlass.BFloat16
            fx = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fa = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fg = cute.runtime.make_fake_tensor(
                bf, (g_rows, D), stride=(g_stride, 1), assumed_align=32
            )
            fw = make_fake_compact_tensor(bf, (D,), stride_order=(0,), assumed_align=32)
            fmod = make_fake_compact_tensor(
                bf, (m_rows, m_cols), stride_order=(1, 0), assumed_align=32
            )
            fidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fx1 = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fm = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fn = cute.compile(
                _launch_gate_res_norm_mod_ext,
                fx,
                fa,
                fg,
                fw,
                fmod,
                fidx,
                fx1,
                fm,
                Int32(0),
                Int32(0),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_ext[device_idx] = fn
        return fn


def adaln_cute_u8_available(device: torch.device | None = None) -> bool:
    """Return True when SM100+ Blackwell CuTe-DSL U8 AdaLN kernels are usable."""
    if not _CUTE_AVAILABLE or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    return adaln_cute_available(dev)


def adaln_cute_u8_rows_ok(rows: int) -> bool:
    """Return True when token count M is in the sharded Ulysses-8 regime."""
    return U8_MIN_ROWS <= rows <= U8_MAX_ROWS


def _ensure_idx_i32(idx: torch.Tensor) -> torch.Tensor:
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    return idx1 if idx1.is_contiguous() else idx1.contiguous()


def _ensure_gate_aligned(gate: torch.Tensor) -> torch.Tensor:
    if (
        gate.ndim == 2
        and gate.stride(1) == 1
        and (gate.stride(0) % 16) == 0
        and (gate.data_ptr() % 32) == 0
    ):
        return gate
    return _ensure_aligned_32(gate)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_norm_mod_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_norm_mod_cute_op(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> torch.Tensor:
    """Opaque Blackwell SM100+ CuTe-DSL RMSNorm+AdaLN (D=5376, arbitrary scale/shift columns)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    if rows == 0:
        return m.view(x.shape)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    idx1 = _ensure_idx_i32(idx)
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_norm_mod(device_idx)(
            x2, w1, mod2, idx1, m, int(scale_col), int(shift_col), float(eps)
        )
    return m.view(x.shape)


@_adaln_norm_mod_cute_op.register_fake
def _(x, w, mod, idx, eps, scale_col, shift_col):
    del w, mod, idx, eps, scale_col, shift_col
    return x.new_empty(x.shape)


def adaln_norm_mod_cute(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL RMSNorm+AdaLN."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL norm_mod does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_norm_mod_cute_u8(
        x, w, mod, idx, eps, scale_col, shift_col
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_ext_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_ext_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque Blackwell SM100+ CuTe-DSL cross-block gate_res_norm_mod_ext (D=5376)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    if rows == 0:
        return x1.view(x.shape), m.view(x.shape)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    g2 = _ensure_gate_aligned(gate)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    idx1 = _ensure_idx_i32(idx)
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_ext(device_idx)(
            x2, a2, g2, w1, mod2, idx1, x1, m, int(scale_col), int(shift_col), float(eps)
        )
    return x1.view(x.shape), m.view(x.shape)


@_adaln_gate_res_norm_mod_ext_cute_op.register_fake
def _(x, a, gate, w, mod, idx, eps, scale_col, shift_col):
    del a, gate, w, mod, idx, eps, scale_col, shift_col
    return x.new_empty(x.shape), x.new_empty(x.shape)


def adaln_gate_res_norm_mod_ext_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL cross-block gate_res_norm_mod_ext."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_ext does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_ext_cute_u8(
        x, a, gate, w, mod, idx, eps, scale_col, shift_col
    )
