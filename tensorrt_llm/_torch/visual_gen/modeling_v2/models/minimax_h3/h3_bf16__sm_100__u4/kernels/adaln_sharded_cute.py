# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 hetero-FMHA / P2P-overlap path.

"""Blackwell SM100+ CuTe-DSL standalone AdaLN kernels for Ulysses-4/8 sharded regimes (R3).

Provides five dynamic-M, dynamic-mod-rows/cols SM100 CuTe-DSL kernels for ``D = 5376``:
1. ``adaln_norm_mod_cute``: SM100 CuTe-DSL ``norm_mod`` for Block 0 entry (BF16 in -> BF16 out).
2. ``adaln_norm_mod_fp32_in_cute`` (R3): bit-exact Block-0 fused ``FP32 -> BF16`` conversion +
   RMSNorm + AdaLN modulation. Consumes ``proj_in`` FP32 output directly and emits
   ``(x_bf16, m_bf16)`` bit-exact to ``x_bf16 = x_f32.to(bf16); m = norm_mod(x_bf16, ...)``,
   eliminating the intermediate ``pack_local`` BF16 write + Block-0 BF16 read round-trip
   (203 MB/step on Ranks 1-3 where ``full_rank_video_only=True``).
3. ``adaln_gate_res_norm_mod_ext_cute``: SM100 CuTe-DSL cross-block ``gate_res_norm_mod_ext``
   (2,401 calls/req), upgraded in R3 with ``persist_w``, ``persist_smem``, and ``pf_mode``.
4. ``adaln_gate_res_norm_mod_final_cute``: SM100 CuTe-DSL end-of-step ``gate_res_norm_mod_final``
   (BF16 output, zero ``x1`` HBM traffic).
5. ``adaln_gate_res_norm_mod_final_fp32_cute``: SM100 CuTe-DSL end-of-step
   ``gate_res_norm_mod_final`` with bit-exact BF16-rounded FP32 output written via coalesced
   256-bit ``st.global.v8.u32`` stores.
"""

# Intentionally omit ``from __future__ import annotations`` so CuTe-DSL resolves
# ``cute.Tensor``, ``cutlass.Constexpr``, ``Int32``, and ``cuda.CUstream`` annotations.

import torch

from .adaln_cute import (
    _CUTE_AVAILABLE,
    KEEP,
    P96_DEFAULT_CTAS,
    PF_DIST,
    PF_DIST_SHORT,
    PF_GRP,
    PF_SHORT_M_THRESHOLD,
    PSMEM_DEFAULT_CTAS,
    ROW_BYTES,
    ROW_BYTES_F32,
    SMEM_W_CHUNK_BYTES,
    SMEM_W_WORDS,
    STREAM,
    THREADS,
    THREADS_P96,
    WPT,
    D,
    _ensure_aligned_32,
    adaln_cute_available,
)

U8_MIN_ROWS = 1024
U8_MAX_ROWS = 65536

if _CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    from .adaln_cute import (
        _ld_row,
        _ld_row_f32_as_bf16x2,
        _ld_row_p96,
        _mod_words,
        _resolve_adaln_runtime_cfg,
        _st_row,
        _st_row_f32_from_bf16x2,
        _st_row_normal,
        _st_row_p96,
        fma_bf16x2,
        ld_shared_v4,
        ld_shared_v4f,
        prefetch_l2,
        st_shared_v4,
        sumsq_bf16x2,
    )

    @cute.jit
    def _resolve_pf_dist_device(rows: Int32, pf_mode: cutlass.Constexpr) -> Int32:
        pf_dist = Int32(PF_DIST)
        if cutlass.const_expr(pf_mode == "off"):
            pf_dist = Int32(0)
        elif cutlass.const_expr(pf_mode == "short"):
            pf_dist = Int32(PF_DIST_SHORT)
        elif cutlass.const_expr(pf_mode == "auto"):
            if rows <= Int32(PF_SHORT_M_THRESHOLD):
                pf_dist = Int32(PF_DIST_SHORT)
        return pf_dist

    def _make_norm_mod_launcher(
        hide_latency: bool, minb: int, m_normal: bool, pf_mode: str = "off"
    ):
        use_pf = pf_mode != "off"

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
            pf_dist: Int32,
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
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * mod_row_bytes
            )

            if cutlass.const_expr(use_pf):
                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + pf_dist
                        nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                        if nrow > 0:
                            prefetch_l2(
                                mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
                                + Int64(rp)
                                * Int64(ROW_BYTES),  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )

            xv = _ld_row(x_p, off8, off4, STREAM)

            if cutlass.const_expr(hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(xv[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(xv[q], acc1[0], acc1[1])
            ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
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

            if cutlass.const_expr(not hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            o2 = _mod_words(xv, wv, sv, hv, rs2, WPT)
            if cutlass.const_expr(m_normal):
                _st_row_normal(m_p, off8, off4, o2)
            else:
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
            pf_dist = _resolve_pf_dist_device(rows, pf_mode)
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
                pf_dist,
            ).launch(
                grid=[rows, 1, 1],
                block=[THREADS, 1, 1],
                min_blocks_per_mp=minb,
                preferred_smem_carveout=0,
                stream=stream,
            )

        return _launch_norm_mod

    def _make_norm_mod_fp32_in_launcher(
        hide_latency: bool, minb: int, m_normal: bool, pf_mode: str = "off"
    ):
        use_pf = pf_mode != "off"

        @cute.kernel
        def _norm_mod_fp32_in_kernel(
            mXf32: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mXbf16: cute.Tensor,
            mM: cute.Tensor,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
            pf_dist: Int32,
        ):
            """Bit-exact fused FP32->BF16 cast + RMSNorm + AdaLN for Block 0 entry."""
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
            row_off_bf16 = Int64(row) * Int64(ROW_BYTES)
            row_off_f32 = Int64(row) * Int64(ROW_BYTES_F32)
            xf_p = mXf32.iterator.toint() + row_off_f32  # pyrefly: ignore[missing-attribute]
            xb_p = mXbf16.iterator.toint() + row_off_bf16  # pyrefly: ignore[missing-attribute]
            m_p = mM.iterator.toint() + row_off_bf16  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_p = (
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * mod_row_bytes
            )

            if cutlass.const_expr(use_pf):
                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + pf_dist
                        nrow = cutlass.min(mXf32.shape[0] - rp, PF_GRP)
                        if nrow > 0:
                            prefetch_l2(
                                mXf32.iterator.toint()  # pyrefly: ignore[missing-attribute]
                                + Int64(rp)
                                * Int64(ROW_BYTES_F32),  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES_F32,
                            )

            # Read 24 FP32 elements via 3x 256-bit v8 loads and round exact RNE -> 12 bf16x2 words.
            xv = _ld_row_f32_as_bf16x2(xf_p, tidx)
            # Emit bit-exact BF16 residual tensor x_bf16 = x_f32.to(bf16) for Block 0 residual add.
            _st_row(xb_p, off8, off4, xv)

            if cutlass.const_expr(hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(xv[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(xv[q], acc1[0], acc1[1])
            ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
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

            if cutlass.const_expr(not hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            o2 = _mod_words(xv, wv, sv, hv, rs2, WPT)
            if cutlass.const_expr(m_normal):
                _st_row_normal(m_p, off8, off4, o2)
            else:
                _st_row(m_p, off8, off4, o2)

        @cute.jit
        def _launch_norm_mod_fp32_in(
            mXf32: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mXbf16: cute.Tensor,
            mM: cute.Tensor,
            scale_col: Int32,
            shift_col: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mXf32.shape[0]
            mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
            scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
            shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
            pf_dist = _resolve_pf_dist_device(rows, pf_mode)
            _norm_mod_fp32_in_kernel(
                mXf32,
                mW,
                mMod,
                mIdx,
                mXbf16,
                mM,
                mod_row_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
                pf_dist,
            ).launch(
                grid=[rows, 1, 1],
                block=[THREADS, 1, 1],
                min_blocks_per_mp=minb,
                preferred_smem_carveout=0,
                stream=stream,
            )

        return _launch_norm_mod_fp32_in

    def _make_norm_mod_pack_fp32_launcher(
        hide_latency: bool, minb: int, m_normal: bool, pf_mode: str = "off"
    ):
        del pf_mode

        @cute.kernel
        def _norm_mod_pack_fp32_kernel(
            mStatic: cute.Tensor,
            mVideoF32: cute.Tensor,
            mAudioF32: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mXbf16: cute.Tensor,
            mM: cute.Tensor,
            v_start: Int32,
            v_end: Int32,
            a_start: Int32,
            a_end: Int32,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            """R4 bit-exact Block-0 fused mixed/padded pack + FP32->BF16 + RMSNorm + AdaLN.

            Eliminates explicit ``pack_local`` FP32->BF16 ``.copy_()`` kernels on mixed
            Rank-0 shards (``[text | cond | audio_f32 | video_f32]``) and padded Rank-3
            shards (``[video_f32 | zero_pad]``) while keeping ``mStatic`` read-only and
            emitting bit-exact ``(x_bf16, m_bf16)`` in one kernel launch.
            """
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
            row_off_bf16 = Int64(row) * Int64(ROW_BYTES)
            s_p = mStatic.iterator.toint() + row_off_bf16  # pyrefly: ignore[missing-attribute]
            xb_p = mXbf16.iterator.toint() + row_off_bf16  # pyrefly: ignore[missing-attribute]
            m_p = mM.iterator.toint() + row_off_bf16  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_p = (
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * mod_row_bytes
            )

            # CTA-uniform source selection (zero warp divergence, pure scalar SSA):
            #   [v_start, v_end) -> video FP32 row (row - v_start)
            #   [a_start, a_end) -> audio FP32 row (row - a_start)
            #   otherwise        -> static BF16 row (text / cond / zero-pad)
            is_fp32 = Int32(0)
            fp32_p = Int64(0)
            if row >= v_start:
                if row < v_end:
                    is_fp32 = Int32(1)

                    fp32_p = (
                        mVideoF32.iterator.toint()  # pyrefly: ignore[missing-attribute]
                        + Int64(  # pyrefly: ignore[missing-attribute]
                            row - v_start
                        )
                        * Int64(  # pyrefly: ignore[missing-attribute]
                            ROW_BYTES_F32
                        )
                    )
            if is_fp32 == Int32(0):
                if row >= a_start:
                    if row < a_end:
                        is_fp32 = Int32(1)

                        fp32_p = (
                            mAudioF32.iterator.toint()  # pyrefly: ignore[missing-attribute]
                            + Int64(  # pyrefly: ignore[missing-attribute]
                                row - a_start
                            )
                            * Int64(  # pyrefly: ignore[missing-attribute]
                                ROW_BYTES_F32
                            )
                        )

            x0 = Uint32(0)
            x1 = Uint32(0)
            x2 = Uint32(0)
            x3 = Uint32(0)
            x4 = Uint32(0)
            x5 = Uint32(0)
            x6 = Uint32(0)
            x7 = Uint32(0)
            x8 = Uint32(0)
            x9 = Uint32(0)
            x10 = Uint32(0)
            x11 = Uint32(0)
            if is_fp32 != Int32(0):
                xf_tmp = _ld_row_f32_as_bf16x2(fp32_p, tidx)
                x0 = xf_tmp[0]
                x1 = xf_tmp[1]
                x2 = xf_tmp[2]
                x3 = xf_tmp[3]
                x4 = xf_tmp[4]
                x5 = xf_tmp[5]
                x6 = xf_tmp[6]
                x7 = xf_tmp[7]
                x8 = xf_tmp[8]
                x9 = xf_tmp[9]
                x10 = xf_tmp[10]
                x11 = xf_tmp[11]
            else:
                xs_tmp = _ld_row(s_p, off8, off4, STREAM)
                x0 = xs_tmp[0]
                x1 = xs_tmp[1]
                x2 = xs_tmp[2]
                x3 = xs_tmp[3]
                x4 = xs_tmp[4]
                x5 = xs_tmp[5]
                x6 = xs_tmp[6]
                x7 = xs_tmp[7]
                x8 = xs_tmp[8]
                x9 = xs_tmp[9]
                x10 = xs_tmp[10]
                x11 = xs_tmp[11]
            xv = (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11)

            # Emit bit-exact packed BF16 residual for Block 0 attention residual add.
            _st_row(xb_p, off8, off4, xv)

            if cutlass.const_expr(hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(xv[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(xv[q], acc1[0], acc1[1])
            ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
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

            if cutlass.const_expr(not hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            o2 = _mod_words(xv, wv, sv, hv, rs2, WPT)
            if cutlass.const_expr(m_normal):
                _st_row_normal(m_p, off8, off4, o2)
            else:
                _st_row(m_p, off8, off4, o2)

        @cute.jit
        def _launch_norm_mod_pack_fp32(
            mStatic: cute.Tensor,
            mVideoF32: cute.Tensor,
            mAudioF32: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mXbf16: cute.Tensor,
            mM: cute.Tensor,
            v_start: Int32,
            v_end: Int32,
            a_start: Int32,
            a_end: Int32,
            scale_col: Int32,
            shift_col: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mStatic.shape[0]
            mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
            scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
            shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
            _norm_mod_pack_fp32_kernel(
                mStatic,
                mVideoF32,
                mAudioF32,
                mW,
                mMod,
                mIdx,
                mXbf16,
                mM,
                v_start,
                v_end,
                a_start,
                a_end,
                mod_row_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=[rows, 1, 1],
                block=[THREADS, 1, 1],
                min_blocks_per_mp=minb,
                preferred_smem_carveout=0,
                stream=stream,
            )

        return _launch_norm_mod_pack_fp32

    def _make_ext_launcher(mode: str, minb: int, m_normal: bool, pf_mode: str = "off"):
        hide_latency = mode == "v1"
        use_pf = pf_mode != "off"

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
            pf_dist: Int32,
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
                mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * gate_row_bytes
            )
            mod_p = (
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * mod_row_bytes
            )

            if cutlass.const_expr(use_pf):
                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + pf_dist
                        nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                        if nrow > 0:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)

                            prefetch_l2(
                                mX.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )  # pyrefly: ignore[missing-attribute]

                            prefetch_l2(
                                mA.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )  # pyrefly: ignore[missing-attribute]

            xv = _ld_row(x_p, off8, off4, STREAM)
            av = _ld_row(a_p, off8, off4, STREAM)
            gv = _ld_row(gate_p, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
            _st_row(x1_p, off8, off4, x1w)

            if cutlass.const_expr(hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
            ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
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

            if cutlass.const_expr(not hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            o2 = _mod_words(x1w, wv, sv, hv, rs2, WPT)
            if cutlass.const_expr(m_normal):
                _st_row_normal(m_p, off8, off4, o2)
            else:
                _st_row(m_p, off8, off4, o2)

        @cute.kernel
        def _ext_persist_w_kernel(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mGate: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            grid_x: Int32,
            gate_row_bytes: Int64,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            """R3 3-warp (96-thread/CTA) persistent cross-block gate_res_norm_mod_ext."""
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
            red_base = red.iterator.toint()
            if tidx == 3:
                red[3] = Float32(0.0)

            off32 = Int64(tidx * 32)
            off16 = Int64(tidx * 16)
            wv = _ld_row_p96(
                mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                off32,
                off16,
                KEEP,
            )

            x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
            a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
            g_base = mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
            x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
            m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_base = mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]

            row = Int32(cta)
            while row < rows:
                if cutlass.const_expr(use_pf):
                    if tidx == 0:
                        rp = row + grid_x
                        if rp < rows:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(x_base + pf_off, Int32(ROW_BYTES))
                            prefetch_l2(a_base + pf_off, Int32(ROW_BYTES))

                k = mIdx[row]
                row_off = Int64(row) * Int64(ROW_BYTES)
                x_p = x_base + row_off
                a_p = a_base + row_off
                x1_p = x1_base + row_off
                m_p = m_base + row_off
                gate_p = g_base + Int64(k) * gate_row_bytes
                mod_p = mod_base + Int64(k) * mod_row_bytes

                xv = _ld_row_p96(x_p, off32, off16, STREAM)
                av = _ld_row_p96(a_p, off32, off16, STREAM)
                gv = _ld_row_p96(gate_p, off32, off16, KEEP)

                x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(28)]
                _st_row_p96(x1_p, off32, off16, x1w, False)

                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for q in cutlass.range_constexpr(28):
                    if q % 2 == 0:
                        acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                    else:
                        acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
                ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
                if lane == 0:
                    red[warp] = ss
                cute.arch.barrier()
                r0 = ld_shared_v4f(red_base)
                tot = (r0[0] + r0[1]) + (r0[2] + r0[3])
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
                rs2 = (rstd, rstd)

                sv = _ld_row_p96(mod_p + scale_off_bytes, off32, off16, KEEP)
                hv = _ld_row_p96(mod_p + shift_off_bytes, off32, off16, KEEP)
                o2 = _mod_words(x1w, wv, sv, hv, rs2, 28)
                _st_row_p96(m_p, off32, off16, o2, m_normal)
                cute.arch.barrier()
                row = row + grid_x

        @cute.kernel
        def _ext_persist_smem_kernel(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mGate: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            grid_x: Int32,
            gate_row_bytes: Int64,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            """R3 7-warp persistent cross-block gate_res_norm_mod_ext with conflict-free sW."""
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            sW = smem.allocate_tensor(Uint32, cute.make_layout((SMEM_W_WORDS,)), byte_alignment=128)
            red_base = red.iterator.toint()
            sw_base = sW.iterator.toint()

            off8 = Int64(tidx * 32)
            off4 = Int64(tidx * 16)
            sw_off0 = sw_base + Int32(tidx * 16)
            sw_off1 = sw_base + Int32(SMEM_W_CHUNK_BYTES + tidx * 16)
            sw_off2 = sw_base + Int32(2 * SMEM_W_CHUNK_BYTES + tidx * 16)

            w_init = _ld_row(
                mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                off8,
                off4,
                KEEP,
            )
            st_shared_v4(sw_off0, [w_init[0], w_init[1], w_init[2], w_init[3]])
            st_shared_v4(sw_off1, [w_init[4], w_init[5], w_init[6], w_init[7]])
            st_shared_v4(sw_off2, [w_init[8], w_init[9], w_init[10], w_init[11]])
            if tidx == 7:
                red[7] = Float32(0.0)
            cute.arch.barrier()

            x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
            a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
            g_base = mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
            x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
            m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_base = mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]

            row = Int32(cta)
            while row < rows:
                if cutlass.const_expr(use_pf):
                    if tidx == 0:
                        rp = row + grid_x
                        if rp < rows:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(x_base + pf_off, Int32(ROW_BYTES))
                            prefetch_l2(a_base + pf_off, Int32(ROW_BYTES))

                k = mIdx[row]
                row_off = Int64(row) * Int64(ROW_BYTES)
                x_p = x_base + row_off
                a_p = a_base + row_off
                x1_p = x1_base + row_off
                m_p = m_base + row_off
                gate_p = g_base + Int64(k) * gate_row_bytes
                mod_p = mod_base + Int64(k) * mod_row_bytes

                xv = _ld_row(x_p, off8, off4, STREAM)
                av = _ld_row(a_p, off8, off4, STREAM)
                gv = _ld_row(gate_p, off8, off4, KEEP)

                x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
                _st_row(x1_p, off8, off4, x1w)

                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for q in cutlass.range_constexpr(WPT):
                    if q % 2 == 0:
                        acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                    else:
                        acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
                ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
                if lane == 0:
                    red[warp] = ss
                cute.arch.barrier()
                r0 = ld_shared_v4f(red_base)
                r1 = ld_shared_v4f(red_base + 16)
                tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
                rs2 = (rstd, rstd)

                wv0 = ld_shared_v4(sw_off0)
                wv1 = ld_shared_v4(sw_off1)
                wv2 = ld_shared_v4(sw_off2)
                wv = tuple(wv0) + tuple(wv1) + tuple(wv2)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

                o2 = _mod_words(x1w, wv, sv, hv, rs2, WPT)
                if cutlass.const_expr(m_normal):
                    _st_row_normal(m_p, off8, off4, o2)
                else:
                    _st_row(m_p, off8, off4, o2)
                cute.arch.barrier()
                row = row + grid_x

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
            if cutlass.const_expr(mode == "persist_w"):
                grid_x = cutlass.min(rows, Int32(P96_DEFAULT_CTAS))
                _ext_persist_w_kernel(
                    mX,
                    mA,
                    mGate,
                    mW,
                    mMod,
                    mIdx,
                    mX1,
                    mM,
                    rows,
                    grid_x,
                    gate_row_bytes,
                    mod_row_bytes,
                    scale_off_bytes,
                    shift_off_bytes,
                    eps,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[THREADS_P96, 1, 1],
                    min_blocks_per_mp=8,
                    preferred_smem_carveout=0,
                    stream=stream,
                )
            elif cutlass.const_expr(mode == "persist_smem"):
                grid_x = cutlass.min(rows, Int32(PSMEM_DEFAULT_CTAS))
                _ext_persist_smem_kernel(
                    mX,
                    mA,
                    mGate,
                    mW,
                    mMod,
                    mIdx,
                    mX1,
                    mM,
                    rows,
                    grid_x,
                    gate_row_bytes,
                    mod_row_bytes,
                    scale_off_bytes,
                    shift_off_bytes,
                    eps,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[THREADS, 1, 1],
                    min_blocks_per_mp=minb,
                    stream=stream,
                )
            else:
                pf_dist = _resolve_pf_dist_device(rows, pf_mode)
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
                    pf_dist,
                ).launch(
                    grid=[rows, 1, 1],
                    block=[THREADS, 1, 1],
                    min_blocks_per_mp=minb,
                    preferred_smem_carveout=0,
                    stream=stream,
                )

        return _launch_gate_res_norm_mod_ext

    def _make_final_launcher(
        hide_latency: bool, minb: int, m_normal: bool, fp32_out: bool, pf_mode: str = "off"
    ):
        use_pf = pf_mode != "off"

        @cute.kernel
        def _gate_res_norm_mod_final_kernel(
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
            eps: Float32,
            pf_dist: Int32,
        ):
            """SM100 CuTe-DSL gate_res_norm_mod_final (no x1 write; BF16 or bit-exact FP32 out)."""
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_base = red.iterator.toint()

            kg = mGateIdx[row]
            km = mModIdx[row]
            off8 = Int64(tidx * 32)
            off4 = Int64(tidx * 16)
            row_off = Int64(row) * Int64(ROW_BYTES)
            x_p = mX.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            a_p = mA.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            if cutlass.const_expr(fp32_out):
                m_p = mM.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    row
                ) * Int64(ROW_BYTES_F32)
            else:
                m_p = mM.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
            gate_p = (
                mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(kg) * gate_row_bytes
            )
            mod_p = (
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(km) * mod_row_bytes
            )

            if cutlass.const_expr(use_pf):
                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + pf_dist
                        nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                        if nrow > 0:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)

                            prefetch_l2(
                                mX.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )  # pyrefly: ignore[missing-attribute]

                            prefetch_l2(
                                mA.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )  # pyrefly: ignore[missing-attribute]

            xv = _ld_row(x_p, off8, off4, STREAM)
            av = _ld_row(a_p, off8, off4, STREAM)
            gv = _ld_row(gate_p, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]

            if cutlass.const_expr(hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
            ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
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

            if cutlass.const_expr(not hide_latency):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + scale_off_bytes, off8, off4, KEEP)
                hv = _ld_row(mod_p + shift_off_bytes, off8, off4, KEEP)

            o2 = _mod_words(x1w, wv, sv, hv, rs2, WPT)
            if cutlass.const_expr(fp32_out):
                _st_row_f32_from_bf16x2(m_p, tidx, o2, m_normal)
            elif cutlass.const_expr(m_normal):
                _st_row_normal(m_p, off8, off4, o2)
            else:
                _st_row(m_p, off8, off4, o2)

        @cute.jit
        def _launch_gate_res_norm_mod_final(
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
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            gate_row_bytes = Int64(mGate.stride[0]) * Int64(2)
            mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
            scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
            shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
            pf_dist = _resolve_pf_dist_device(rows, pf_mode)
            _gate_res_norm_mod_final_kernel(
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
                eps,
                pf_dist,
            ).launch(
                grid=[rows, 1, 1],
                block=[THREADS, 1, 1],
                min_blocks_per_mp=minb,
                preferred_smem_carveout=0,
                stream=stream,
            )

        return _launch_gate_res_norm_mod_final

    _compiled_norm_mod: dict[tuple[int, bool, int, bool, str], object] = {}
    _compiled_norm_mod_fp32_in: dict[tuple[int, bool, int, bool, str], object] = {}
    _compiled_norm_mod_pack_fp32: dict[tuple[int, bool, int, bool, str], object] = {}
    _compiled_ext: dict[tuple[int, str, int, bool, str], object] = {}
    _compiled_final: dict[tuple[int, bool, int, bool, bool, str], object] = {}

    def _get_u8_cfg() -> tuple[str, bool, int, bool, str]:
        mode, minb, m_normal, pf_mode = _resolve_adaln_runtime_cfg()
        return mode, (mode == "v1"), minb, m_normal, pf_mode

    def _get_compiled_norm_mod(device_idx: int):
        _, hide_latency, minb, m_normal, pf_mode = _get_u8_cfg()
        key = (device_idx, hide_latency, minb, m_normal, pf_mode)
        fn = _compiled_norm_mod.get(key)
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
            launcher = _make_norm_mod_launcher(hide_latency, minb, m_normal, pf_mode)
            fn = cute.compile(
                launcher,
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
            _compiled_norm_mod[key] = fn
        return fn

    def _get_compiled_norm_mod_fp32_in(device_idx: int):
        _, hide_latency, minb, m_normal, pf_mode = _get_u8_cfg()
        key = (device_idx, hide_latency, minb, m_normal, pf_mode)
        fn = _compiled_norm_mod_fp32_in.get(key)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            m_cols = cute.sym_int(divisibility=16)
            bf = cutlass.BFloat16
            fxf = make_fake_compact_tensor(Float32, (s, D), stride_order=(1, 0), assumed_align=32)
            fw = make_fake_compact_tensor(bf, (D,), stride_order=(0,), assumed_align=32)
            fmod = make_fake_compact_tensor(
                bf, (m_rows, m_cols), stride_order=(1, 0), assumed_align=32
            )
            fidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fxb = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fm = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            launcher = _make_norm_mod_fp32_in_launcher(hide_latency, minb, m_normal, pf_mode)
            fn = cute.compile(
                launcher,
                fxf,
                fw,
                fmod,
                fidx,
                fxb,
                fm,
                Int32(0),
                Int32(0),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_norm_mod_fp32_in[key] = fn
        return fn

    def _get_compiled_norm_mod_pack_fp32(device_idx: int):
        _, hide_latency, minb, m_normal, pf_mode = _get_u8_cfg()
        key = (device_idx, hide_latency, minb, m_normal, pf_mode)
        fn = _compiled_norm_mod_pack_fp32.get(key)
        if fn is None:
            s = cute.sym_int()
            vs = cute.sym_int()
            as_ = cute.sym_int()
            m_rows = cute.sym_int()
            m_cols = cute.sym_int(divisibility=16)
            bf = cutlass.BFloat16
            fstat = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fvid = make_fake_compact_tensor(Float32, (vs, D), stride_order=(1, 0), assumed_align=32)
            faud = make_fake_compact_tensor(
                Float32, (as_, D), stride_order=(1, 0), assumed_align=32
            )
            fw = make_fake_compact_tensor(bf, (D,), stride_order=(0,), assumed_align=32)
            fmod = make_fake_compact_tensor(
                bf, (m_rows, m_cols), stride_order=(1, 0), assumed_align=32
            )
            fidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fxb = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            fm = make_fake_compact_tensor(bf, (s, D), stride_order=(1, 0), assumed_align=32)
            launcher = _make_norm_mod_pack_fp32_launcher(hide_latency, minb, m_normal, pf_mode)
            fn = cute.compile(
                launcher,
                fstat,
                fvid,
                faud,
                fw,
                fmod,
                fidx,
                fxb,
                fm,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_norm_mod_pack_fp32[key] = fn
        return fn

    def _get_compiled_ext(device_idx: int):
        mode, _, minb, m_normal, pf_mode = _get_u8_cfg()
        ext_mode = mode if mode in ("stock", "v1", "persist_w", "persist_smem") else "stock"
        key = (device_idx, ext_mode, minb, m_normal, pf_mode)
        fn = _compiled_ext.get(key)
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
            launcher = _make_ext_launcher(ext_mode, minb, m_normal, pf_mode)
            fn = cute.compile(
                launcher,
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
            _compiled_ext[key] = fn
        return fn

    def _get_compiled_final(device_idx: int, fp32_out: bool):
        _, hide_latency, minb, m_normal, pf_mode = _get_u8_cfg()
        key = (device_idx, hide_latency, minb, m_normal, fp32_out, pf_mode)
        fn = _compiled_final.get(key)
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
            fgidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fmidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            out_dt = Float32 if fp32_out else bf
            fm = make_fake_compact_tensor(out_dt, (s, D), stride_order=(1, 0), assumed_align=32)
            launcher = _make_final_launcher(hide_latency, minb, m_normal, fp32_out, pf_mode)
            fn = cute.compile(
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
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_final[key] = fn
        return fn


def adaln_cute_u8_available(device: torch.device | None = None) -> bool:
    """Return True when SM100+ Blackwell CuTe-DSL U8 AdaLN kernels are usable."""
    if not _CUTE_AVAILABLE or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    return adaln_cute_available(dev)


def adaln_cute_u8_rows_ok(rows: int) -> bool:
    """Return True when token count M is in the supported CuTe-DSL AdaLN regime."""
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
    "trtllm::minimax_h3_v2_adaln_norm_mod_cute_u4",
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
    return torch.ops.trtllm.minimax_h3_v2_adaln_norm_mod_cute_u4(
        x, w, mod, idx, eps, scale_col, shift_col
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_norm_mod_fp32_in_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_norm_mod_fp32_in_cute_op(
    x_f32: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL fused FP32->BF16 + RMSNorm + AdaLN returning ``(x_bf16, m_bf16)``."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if x_f32.dtype != torch.float32 or not x_f32.is_cuda:
        raise ValueError("adaln_norm_mod_fp32_in_cute requires CUDA float32 x_f32")
    x2 = _ensure_aligned_32(x_f32.reshape(-1, D))
    rows = x2.shape[0]
    x_bf16 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    if rows == 0:
        return x_bf16.view(x_f32.shape), m.view(x_f32.shape)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    idx1 = _ensure_idx_i32(idx)
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_norm_mod_fp32_in(device_idx)(
            x2, w1, mod2, idx1, x_bf16, m, int(scale_col), int(shift_col), float(eps)
        )
    return x_bf16.view(x_f32.shape), m.view(x_f32.shape)


@_adaln_norm_mod_fp32_in_cute_op.register_fake
def _(x_f32, w, mod, idx, eps, scale_col, shift_col):
    del w, mod, idx, eps, scale_col, shift_col
    return (
        x_f32.new_empty(x_f32.shape, dtype=torch.bfloat16),
        x_f32.new_empty(x_f32.shape, dtype=torch.bfloat16),
    )


def adaln_norm_mod_fp32_in_cute(
    x_f32: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused FP32->BF16 + RMSNorm + AdaLN returning ``(x_bf16, m_bf16)``."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x_f32, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL norm_mod_fp32_in does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_norm_mod_fp32_in_cute_u4(
        x_f32, w, mod, idx, eps, scale_col, shift_col
    )


def _validate_pack_spans(
    rows: int,
    v_start: int,
    v_end: int,
    v_rows: int,
    a_start: int,
    a_end: int,
    a_rows: int,
) -> None:
    if not (0 <= v_start <= v_end <= rows):
        raise ValueError(f"Invalid video pack span [{v_start}, {v_end}) for rows={rows}")
    if not (0 <= a_start <= a_end <= rows):
        raise ValueError(f"Invalid audio pack span [{a_start}, {a_end}) for rows={rows}")
    if (v_end - v_start) > v_rows:
        raise ValueError(
            f"Video pack span length {v_end - v_start} exceeds video_f32 rows={v_rows}"
        )
    if (a_end - a_start) > a_rows:
        raise ValueError(
            f"Audio pack span length {a_end - a_start} exceeds audio_f32 rows={a_rows}"
        )
    if v_end > v_start and a_end > a_start and not (v_end <= a_start or a_end <= v_start):
        raise ValueError(
            f"Video span [{v_start}, {v_end}) overlaps audio span [{a_start}, {a_end})"
        )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_norm_mod_pack_fp32_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_norm_mod_pack_fp32_cute_op(
    static_buf: torch.Tensor,
    video_f32: torch.Tensor,
    audio_f32: torch.Tensor,
    v_start: int,
    v_end: int,
    a_start: int,
    a_end: int,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL fused mixed/padded pack + FP32->BF16 + RMSNorm + AdaLN."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        static_buf.dtype != torch.bfloat16
        or video_f32.dtype != torch.float32
        or audio_f32.dtype != torch.float32
        or not static_buf.is_cuda
    ):
        raise ValueError(
            "adaln_norm_mod_pack_fp32_cute requires CUDA bf16 static_buf and fp32 video/audio"
        )
    s2 = _ensure_aligned_32(static_buf.reshape(-1, D))
    rows = s2.shape[0]
    x_bf16 = torch.empty((rows, D), dtype=torch.bfloat16, device=s2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=s2.device)
    if rows == 0:
        return x_bf16.view(static_buf.shape), m.view(static_buf.shape)
    v2 = _ensure_aligned_32(video_f32.reshape(-1, D))
    a2 = _ensure_aligned_32(audio_f32.reshape(-1, D))
    _validate_pack_spans(rows, v_start, v_end, v2.shape[0], a_start, a_end, a2.shape[0])
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    idx1 = _ensure_idx_i32(idx)
    device_idx = s2.device.index if s2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(s2.device):
        _get_compiled_norm_mod_pack_fp32(device_idx)(
            s2,
            v2,
            a2,
            w1,
            mod2,
            idx1,
            x_bf16,
            m,
            int(v_start),
            int(v_end),
            int(a_start),
            int(a_end),
            int(scale_col),
            int(shift_col),
            float(eps),
        )
    return x_bf16.view(static_buf.shape), m.view(static_buf.shape)


@_adaln_norm_mod_pack_fp32_cute_op.register_fake
def _(
    static_buf,
    video_f32,
    audio_f32,
    v_start,
    v_end,
    a_start,
    a_end,
    w,
    mod,
    idx,
    eps,
    scale_col,
    shift_col,
):
    del video_f32, audio_f32, v_start, v_end, a_start, a_end, w, mod, idx, eps, scale_col, shift_col
    return (
        static_buf.new_empty(static_buf.shape, dtype=torch.bfloat16),
        static_buf.new_empty(static_buf.shape, dtype=torch.bfloat16),
    )


def adaln_norm_mod_pack_fp32_cute(
    static_buf: torch.Tensor,
    video_f32: torch.Tensor | None,
    audio_f32: torch.Tensor | None,
    v_start: int,
    v_end: int,
    a_start: int,
    a_end: int,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused mixed/padded pack + FP32->BF16 + RMSNorm + AdaLN."""
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (static_buf, video_f32, audio_f32, w, mod)
    ):
        raise ValueError("MiniMax-H3 CuTe-DSL norm_mod_pack_fp32 does not support autograd")
    if video_f32 is None or v_end <= v_start:
        v_start = 0
        v_end = 0
        if audio_f32 is not None and audio_f32.numel() > 0:
            v_arg = audio_f32.reshape(-1, D)[:1]
        else:
            v_arg = torch.empty((1, D), dtype=torch.float32, device=static_buf.device)
    else:
        v_arg = video_f32
    if audio_f32 is None or a_end <= a_start:
        a_start = 0
        a_end = 0
        if video_f32 is not None and video_f32.numel() > 0:
            a_arg = video_f32.reshape(-1, D)[:1]
        else:
            a_arg = torch.empty((1, D), dtype=torch.float32, device=static_buf.device)
    else:
        a_arg = audio_f32
    return torch.ops.trtllm.minimax_h3_v2_adaln_norm_mod_pack_fp32_cute_u4(
        static_buf,
        v_arg,
        a_arg,
        int(v_start),
        int(v_end),
        int(a_start),
        int(a_end),
        w,
        mod,
        idx,
        float(eps),
        int(scale_col),
        int(shift_col),
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_ext_cute_u4",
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
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_ext_cute_u4(
        x, a, gate, w, mod, idx, eps, scale_col, shift_col
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_final_cute_u4",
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
) -> torch.Tensor:
    """Opaque Blackwell SM100+ CuTe-DSL end-of-step gate_res_norm_mod_final (D=5376, BF16 out)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    if rows == 0:
        return m.view(x.shape)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    g2 = _ensure_gate_aligned(gate)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    gidx1 = _ensure_idx_i32(gate_idx)
    midx1 = _ensure_idx_i32(mod_idx)
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_final(device_idx, fp32_out=False)(
            x2, a2, g2, w1, mod2, gidx1, midx1, m, int(scale_col), int(shift_col), float(eps)
        )
    return m.view(x.shape)


@_adaln_gate_res_norm_mod_final_cute_op.register_fake
def _(x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
    del a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
    return x.new_empty(x.shape)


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
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL end-of-step gate_res_norm_mod_final (BF16 output)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_final does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_final_cute_u4(
        x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_final_fp32_cute_u4",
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
) -> torch.Tensor:
    """Opaque Blackwell SM100+ CuTe-DSL gate_res_norm_mod_final (D=5376, bit-exact FP32 out)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    m = torch.empty((rows, D), dtype=torch.float32, device=x2.device)
    if rows == 0:
        return m.view(x.shape)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    g2 = _ensure_gate_aligned(gate)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    gidx1 = _ensure_idx_i32(gate_idx)
    midx1 = _ensure_idx_i32(mod_idx)
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_final(device_idx, fp32_out=True)(
            x2, a2, g2, w1, mod2, gidx1, midx1, m, int(scale_col), int(shift_col), float(eps)
        )
    return m.view(x.shape)


@_adaln_gate_res_norm_mod_final_fp32_cute_op.register_fake
def _(x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
    del a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
    return x.new_empty(x.shape, dtype=torch.float32)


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
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL gate_res_norm_mod_final returning bit-exact FP32 output."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError(
            "MiniMax-H3 CuTe-DSL gate_res_norm_mod_final_fp32 does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_final_fp32_cute_u4(
        x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
    )
