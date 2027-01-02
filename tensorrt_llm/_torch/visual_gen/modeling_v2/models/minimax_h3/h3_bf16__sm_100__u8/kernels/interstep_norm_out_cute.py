# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Blackwell SM100+ CuTe-DSL final-block AdaLN kernels for MiniMax-H3 ``norm_out``.

Replaces the Triton ``_minimax_h3_adaln_pow2_bf16_kernel`` (``h3_gate_res_norm_mod_final``)
AND the unvectorized ATen ``direct_copy_kernel_cuda`` BF16->FP32 cast before
``proj_out`` / ``audio_proj_out`` with SM100 CuTe-DSL kernels:

1. ``_minimax_h3_norm_out_gate_res_final_fp32_cute_kernel`` (primary inter-step path):
   - Separate ``gate_idx`` (modality+timestep) and ``mod_idx`` (timestep-only) per row, plus
     native ``row_offset`` / ``out_rows`` slicing (skips Rank-0 dead text rows and Rank-7
     trailing pad rows with zero Python view/slice overhead).
   - 100% warp-contiguous 3-segment layout (``D = 5376 = 3 * 224 * 8``):
     * Loads ``x`` and ``a`` via three 16B ``ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32``
       (``512 B/warp`` = 4 full 128B cache lines, strictly ``L2::evict_first``, NO ``evict_last``
       prefetch pollution of GB200's 126 MB L2 cache).
     * Omits the dead ``x1`` residual store (-50.9 MB/step).
     * Rounds modulated output to exact BF16 (``cvt.rn.bf16x2.f32``), unpacks bit-exact to
       IEEE-754 FP32 (``shl.b32`` / ``and.b32``), and immediately streams each segment via
       three 32B warp-contiguous ``st.global.L1::no_allocate.v8.u32`` stores (``1024 B/warp``
       = 8 full 128B cache lines, ``evict_normal`` priority over ``x, a``'s ``evict_first``)
       so the ~101.9 MB FP32 activation lands hot inside GB200's 126 MB L2 cache for
       NVIDIA's 2CTA ``tcgen05`` ``nvjet_sm100_sss_tf32`` ``proj_out`` GEMM.
   - Completely eliminates ``direct_copy_kernel_cuda`` (0.0 us) with zero TF32 rounding drift.
2. ``_minimax_h3_norm_out_gate_res_final_cute_kernel`` (BF16 output fallback / general path):
   - Identical 3-segment SM100 CuTe-DSL kernel storing BF16 (when caller needs BF16).

Both kernels compile ONCE per device with ``cute.sym_int()`` on all variable dimensions
(``s_in``, ``s_out``, ``g_rows``, ``g_stride``, ``m_rows``, ``m_cols``), guaranteeing ZERO
cold-shape recompilations across ``vgx4_disjoint`` (``bike-repair -> V00 -> V03 -> V11 -> V19``),
odd/non-div-4 row counts (``4739, 4737, 4736, 4738, 4720``), and ``c03`` asymmetric shards
(``[4352, 5120]``).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from ...kernels.adaln_cute import (
    _CUTE_AVAILABLE,
    KEEP,
    ROW_BYTES,
    STREAM,
    THREADS,
    WPT,
    D,
    _ensure_aligned_32,
    adaln_cute_available,
)

SEG_ELEMS = THREADS * 8  # 224 * 8 = 1792 elements per segment (3 * 1792 = 5376 = D)
SEG_BYTES_BF16 = SEG_ELEMS * 2  # 3584 B = 28 * 128 B L2 cache lines
SEG_BYTES_F32 = SEG_ELEMS * 4  # 7168 B = 56 * 128 B L2 cache lines
ROW_BYTES_F32 = D * 4  # 21504 B = 168 * 128 B L2 cache lines

if _CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
    from cutlass.cutlass_dsl import T, dsl_user_op

    from ...kernels.adaln_cute import (
        _asm,
        _ext,
        fhadd2,
        fhmul2,
        fma_bf16x2,
        ld_shared_v4f,
        ld_v4h,
        mul2,
        pack_bf16x2,
        sumsq_bf16x2,
    )

    @dsl_user_op
    def _st_v4_l2keep(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_v8_l2keep(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _unpack_bf16x2_u32(v: Uint32, *, loc=None, ip=None):
        """Bit-exact conversion of packed bf16x2 to two IEEE-754 float32 bit-patterns."""
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.i32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\nshl.b32 $0, $2, 16;\nand.b32 $1, $2, 0xFFFF0000;\n}",
            "=r,=r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.i32(), 2, Uint32, loc=loc, ip=ip))

    @cute.jit
    def _ld_row_3x4(base: Int64, off4: Int64, hint: cutlass.Constexpr):
        """Load 24 BF16 elements (12 bf16x2 words) as three 16B warp-contiguous segments."""
        s0 = ld_v4h(base + off4, hint)
        s1 = ld_v4h(base + Int64(SEG_BYTES_BF16) + off4, hint)
        s2 = ld_v4h(base + Int64(2 * SEG_BYTES_BF16) + off4, hint)
        return tuple(s0) + tuple(s1) + tuple(s2)

    @cute.kernel
    def _minimax_h3_norm_out_gate_res_final_cute_kernel(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mGateIdx: cute.Tensor,
        mModIdx: cute.Tensor,
        mM: cute.Tensor,
        gate_row_bytes: Int64,
        mod_row_bytes: Int64,
        scale_off_bytes: Int64,
        shift_off_bytes: Int64,
        row_offset: Int32,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        src_row = row + row_offset
        kg = mGateIdx[src_row]
        km = mModIdx[src_row]
        off4 = Int64(tidx * 16)
        src_row_off = Int64(src_row) * Int64(ROW_BYTES)
        dst_row_off = Int64(row) * Int64(ROW_BYTES)
        x_p = mX.iterator.toint() + src_row_off  # pyrefly: ignore[missing-attribute]
        a_p = mA.iterator.toint() + src_row_off  # pyrefly: ignore[missing-attribute]
        m_p = mM.iterator.toint() + dst_row_off  # pyrefly: ignore[missing-attribute]
        w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        gate_p = (
            mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
            + Int64(kg) * gate_row_bytes
        )
        mod_p = (
            mMod.iterator.toint() + Int64(km) * mod_row_bytes  # pyrefly: ignore[missing-attribute]
        )

        xv = _ld_row_3x4(x_p, off4, STREAM)
        av = _ld_row_3x4(a_p, off4, STREAM)
        gv = _ld_row_3x4(gate_p, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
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

        wv = _ld_row_3x4(w_p, off4, KEEP)
        sv = _ld_row_3x4(mod_p + scale_off_bytes, off4, KEEP)
        hv = _ld_row_3x4(mod_p + shift_off_bytes, off4, KEEP)
        for seg in cutlass.range_constexpr(3):
            out4 = []
            for i in cutlass.range_constexpr(4):
                q = seg * 4 + i
                t = mul2(fhmul2(x1w[q], wv[q]), rs2)
                nb = pack_bf16x2(t[0], t[1])
                u = fhmul2(nb, sv[q])
                v = fhadd2(nb, u[0], u[1])
                mm = fhadd2(hv[q], v[0], v[1])
                out4.append(pack_bf16x2(mm[0], mm[1]))
            _st_v4_l2keep(m_p + Int64(seg * SEG_BYTES_BF16) + off4, out4)

    @cute.kernel
    def _minimax_h3_norm_out_gate_res_final_fp32_cute_kernel(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mGateIdx: cute.Tensor,
        mModIdx: cute.Tensor,
        mM: cute.Tensor,
        gate_row_bytes: Int64,
        mod_row_bytes: Int64,
        scale_off_bytes: Int64,
        shift_off_bytes: Int64,
        row_offset: Int32,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        src_row = row + row_offset
        kg = mGateIdx[src_row]
        km = mModIdx[src_row]
        off4 = Int64(tidx * 16)
        off8 = Int64(tidx * 32)
        src_row_off = Int64(src_row) * Int64(ROW_BYTES)
        dst_row_off_f32 = Int64(row) * Int64(ROW_BYTES_F32)
        x_p = mX.iterator.toint() + src_row_off  # pyrefly: ignore[missing-attribute]
        a_p = mA.iterator.toint() + src_row_off  # pyrefly: ignore[missing-attribute]
        m_p = mM.iterator.toint() + dst_row_off_f32  # pyrefly: ignore[missing-attribute]
        w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        gate_p = (
            mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
            + Int64(kg) * gate_row_bytes
        )
        mod_p = (
            mMod.iterator.toint() + Int64(km) * mod_row_bytes  # pyrefly: ignore[missing-attribute]
        )

        xv = _ld_row_3x4(x_p, off4, STREAM)
        av = _ld_row_3x4(a_p, off4, STREAM)
        gv = _ld_row_3x4(gate_p, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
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

        wv = _ld_row_3x4(w_p, off4, KEEP)
        sv = _ld_row_3x4(mod_p + scale_off_bytes, off4, KEEP)
        hv = _ld_row_3x4(mod_p + shift_off_bytes, off4, KEEP)
        for seg in cutlass.range_constexpr(3):
            out8 = []
            for i in cutlass.range_constexpr(4):
                q = seg * 4 + i
                t = mul2(fhmul2(x1w[q], wv[q]), rs2)
                nb = pack_bf16x2(t[0], t[1])
                u = fhmul2(nb, sv[q])
                v = fhadd2(nb, u[0], u[1])
                mm = fhadd2(hv[q], v[0], v[1])
                lo, hi = _unpack_bf16x2_u32(pack_bf16x2(mm[0], mm[1]))
                out8.append(lo)
                out8.append(hi)
            _st_v8_l2keep(m_p + Int64(seg * SEG_BYTES_F32) + off8, out8)

    @cute.jit
    def _launch_norm_out_gate_res_final(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mGateIdx: cute.Tensor,
        mModIdx: cute.Tensor,
        mM: cute.Tensor,
        scale_col: Int32,
        shift_col: Int32,
        row_offset: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        out_rows = mM.shape[0]
        gate_row_bytes = Int64(mGate.stride[0]) * Int64(2)
        mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
        scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
        shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
        _minimax_h3_norm_out_gate_res_final_cute_kernel(
            mX,
            mA,
            mGate,
            mW,
            mMod,
            mGateIdx,
            mModIdx,
            mM,
            gate_row_bytes,
            mod_row_bytes,
            scale_off_bytes,
            shift_off_bytes,
            row_offset,
            eps,
        ).launch(
            grid=[out_rows, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_norm_out_gate_res_final_fp32(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mGateIdx: cute.Tensor,
        mModIdx: cute.Tensor,
        mM: cute.Tensor,
        scale_col: Int32,
        shift_col: Int32,
        row_offset: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        out_rows = mM.shape[0]
        gate_row_bytes = Int64(mGate.stride[0]) * Int64(2)
        mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
        scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
        shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
        _minimax_h3_norm_out_gate_res_final_fp32_cute_kernel(
            mX,
            mA,
            mGate,
            mW,
            mMod,
            mGateIdx,
            mModIdx,
            mM,
            gate_row_bytes,
            mod_row_bytes,
            scale_off_bytes,
            shift_off_bytes,
            row_offset,
            eps,
        ).launch(
            grid=[out_rows, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    _compiled_final: dict[int, object] = {}
    _compiled_final_fp32: dict[int, object] = {}

    def _compile_final_variant(launcher, out_elem_ty):
        s_in = cute.sym_int()
        s_out = cute.sym_int()
        g_rows = cute.sym_int()
        g_stride = cute.sym_int(divisibility=16)
        m_rows = cute.sym_int()
        m_cols = cute.sym_int(divisibility=16)
        bf = cutlass.BFloat16
        fx = make_fake_compact_tensor(bf, (s_in, D), stride_order=(1, 0), assumed_align=16)
        fa = make_fake_compact_tensor(bf, (s_in, D), stride_order=(1, 0), assumed_align=16)
        fg = cute.runtime.make_fake_tensor(bf, (g_rows, D), stride=(g_stride, 1), assumed_align=16)
        fw = make_fake_compact_tensor(bf, (D,), stride_order=(0,), assumed_align=16)
        fmod = make_fake_compact_tensor(bf, (m_rows, m_cols), stride_order=(1, 0), assumed_align=16)
        fgidx = make_fake_compact_tensor(Int32, (s_in,), stride_order=(0,), assumed_align=4)
        fmidx = make_fake_compact_tensor(Int32, (s_in,), stride_order=(0,), assumed_align=4)
        fm = make_fake_compact_tensor(
            out_elem_ty, (s_out, D), stride_order=(1, 0), assumed_align=32
        )
        return cute.compile(
            launcher,
            fx,
            fa,
            fg,
            fw,
            fmod,
            fgidx,
            fmidx,
            fm,
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(1e-5),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    def _get_compiled_final(device_idx: int):
        fn = _compiled_final.get(device_idx)
        if fn is None:
            fn = _compile_final_variant(_launch_norm_out_gate_res_final, cutlass.BFloat16)
            _compiled_final[device_idx] = fn
        return fn

    def _get_compiled_final_fp32(device_idx: int):
        fn = _compiled_final_fp32.get(device_idx)
        if fn is None:
            fn = _compile_final_variant(_launch_norm_out_gate_res_final_fp32, Float32)
            _compiled_final_fp32[device_idx] = fn
        return fn


@lru_cache(maxsize=1)
def _norm_out_cute_default_available() -> bool:
    return bool(
        _CUTE_AVAILABLE
        and torch.cuda.is_available()
        and adaln_cute_available(torch.device("cuda", 0))
    )


def norm_out_cute_available(device: torch.device | None = None) -> bool:
    """Return True when SM100+ Blackwell CuTe-DSL ``norm_out`` kernels are usable."""
    if not _CUTE_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is None:
        return _norm_out_cute_default_available()
    return bool(adaln_cute_available(device))


def _ensure_idx_i32(idx: torch.Tensor) -> torch.Tensor:
    if idx.dtype == torch.int32 and idx.is_contiguous():
        return idx
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    return idx1 if idx1.is_contiguous() else idx1.contiguous()


def _ensure_aligned_16(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous() and (t.data_ptr() & 15) == 0:
        return t
    return _ensure_aligned_32(t)


def _ensure_gate_aligned(gate: torch.Tensor) -> torch.Tensor:
    if (
        gate.ndim == 2
        and gate.stride(1) == 1
        and (gate.stride(0) & 15) == 0
        and (gate.data_ptr() & 15) == 0
    ):
        return gate
    return _ensure_aligned_32(gate)


def can_use_adaln_gate_res_norm_mod_final_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    row_offset: int = 0,
    out_rows: int | None = None,
) -> bool:
    del eps
    if (
        not _norm_out_cute_default_available()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or mod.dtype != torch.bfloat16
        or a.device != x.device
        or gate.device != x.device
        or w.device != x.device
        or mod.device != x.device
        or gate_idx.device != x.device
        or mod_idx.device != x.device
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.shape[0] != 1)
        or a.shape != x.shape
        or x.shape[-1] != D
        or w.ndim != 1
        or w.shape[0] != D
        or gate.ndim != 2
        or gate.shape[1] != D
        or mod.ndim != 2
        or mod.shape[0] < 1
        or (mod.shape[1] % D) != 0
        or gate_idx.ndim != 1
        or mod_idx.ndim != 1
        or gate_idx.dtype not in (torch.int32, torch.int64)
        or mod_idx.dtype not in (torch.int32, torch.int64)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)))
    ):
        return False
    num_cols = mod.shape[1] // D
    rows = x.shape[-2]
    eff_out = rows - row_offset if out_rows is None else out_rows
    return (
        rows > 0
        and 0 <= row_offset < rows
        and 0 < eff_out <= rows - row_offset
        and 0 <= scale_col < num_cols
        and 0 <= shift_col < num_cols
        and gate_idx.shape[0] == rows
        and mod_idx.shape[0] == rows
    )


def _run_final_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    row_offset: int,
    out_rows: int,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    in_rows = x.shape[-2]
    eff_out = (in_rows - row_offset) if out_rows < 0 else out_rows
    out_shape = (1, eff_out, D) if x.ndim == 3 else (eff_out, D)
    m = torch.empty((eff_out, D), dtype=out_dtype, device=x.device)
    if eff_out == 0:
        return m.view(out_shape)
    x2 = _ensure_aligned_16(x.view(in_rows, D) if x.is_contiguous() else x.reshape(in_rows, D))
    a2 = _ensure_aligned_16(a.view(in_rows, D) if a.is_contiguous() else a.reshape(in_rows, D))
    g2 = _ensure_gate_aligned(gate)
    w1 = _ensure_aligned_16(w)
    mod2 = _ensure_aligned_16(mod if mod.ndim == 2 else mod.reshape(mod.shape[0], -1))
    gidx1 = _ensure_idx_i32(gate_idx)
    midx1 = _ensure_idx_i32(mod_idx)
    dev_idx = x2.device.index
    cur_idx = torch.cuda.current_device()
    if dev_idx is None:
        dev_idx = cur_idx
    launcher = (
        _get_compiled_final_fp32(dev_idx)
        if out_dtype == torch.float32
        else _get_compiled_final(dev_idx)
    )
    if dev_idx == cur_idx:
        launcher(
            x2,
            a2,
            g2,
            w1,
            mod2,
            gidx1,
            midx1,
            m,
            int(scale_col),
            int(shift_col),
            int(row_offset),
            float(eps),
        )
    else:
        with torch.cuda.device(x2.device):
            launcher(
                x2,
                a2,
                g2,
                w1,
                mod2,
                gidx1,
                midx1,
                m,
                int(scale_col),
                int(shift_col),
                int(row_offset),
                float(eps),
            )
    return m.view(out_shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_final_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_final_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    row_offset: int,
    out_rows: int,
) -> torch.Tensor:
    """Opaque Blackwell SM100+ CuTe-DSL final-block gate_res_norm_mod (D=5376, BF16 output)."""
    return _run_final_cute(
        x,
        a,
        gate,
        w,
        mod,
        gate_idx,
        mod_idx,
        eps,
        scale_col,
        shift_col,
        row_offset,
        out_rows,
        out_dtype=torch.bfloat16,
    )


@_adaln_gate_res_norm_mod_final_cute_op.register_fake
def _(x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col, row_offset, out_rows):
    del a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
    eff_out = (x.shape[-2] - row_offset) if out_rows < 0 else out_rows
    out_shape = (1, eff_out, x.shape[-1]) if x.ndim == 3 else (eff_out, x.shape[-1])
    return x.new_empty(out_shape, dtype=torch.bfloat16)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_final_fp32_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_final_fp32_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    row_offset: int,
    out_rows: int,
) -> torch.Tensor:
    """Opaque Blackwell SM100+ CuTe-DSL final-block gate_res_norm_mod emitting BF16-rounded FP32."""
    return _run_final_cute(
        x,
        a,
        gate,
        w,
        mod,
        gate_idx,
        mod_idx,
        eps,
        scale_col,
        shift_col,
        row_offset,
        out_rows,
        out_dtype=torch.float32,
    )


@_adaln_gate_res_norm_mod_final_fp32_cute_op.register_fake
def _(x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col, row_offset, out_rows):
    del a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
    eff_out = (x.shape[-2] - row_offset) if out_rows < 0 else out_rows
    out_shape = (1, eff_out, x.shape[-1]) if x.ndim == 3 else (eff_out, x.shape[-1])
    return x.new_empty(out_shape, dtype=torch.float32)


def adaln_gate_res_norm_mod_final_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    row_offset: int = 0,
    out_rows: int | None = None,
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL final-block ``norm_out`` with fused Block-49 gated residual (BF16)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_final does not support autograd")
    eff_out = -1 if out_rows is None else int(out_rows)
    if not torch.compiler.is_compiling():
        return _run_final_cute(
            x,
            a,
            gate,
            w,
            mod,
            gate_idx,
            mod_idx,
            eps,
            scale_col,
            shift_col,
            int(row_offset),
            eff_out,
            out_dtype=torch.bfloat16,
        )
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_final_cute_u8(
        x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col, int(row_offset), eff_out
    )


def adaln_gate_res_norm_mod_final_fp32_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    row_offset: int = 0,
    out_rows: int | None = None,
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL final-block ``norm_out`` emitting BF16-rounded FP32 directly."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError(
            "MiniMax-H3 CuTe-DSL gate_res_norm_mod_final_fp32 does not support autograd"
        )
    eff_out = -1 if out_rows is None else int(out_rows)
    if not torch.compiler.is_compiling():
        return _run_final_cute(
            x,
            a,
            gate,
            w,
            mod,
            gate_idx,
            mod_idx,
            eps,
            scale_col,
            shift_col,
            int(row_offset),
            eff_out,
            out_dtype=torch.float32,
        )
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_final_fp32_cute_u8(
        x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col, int(row_offset), eff_out
    )
