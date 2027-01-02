# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL kernels for `x @ w.T` with a few BF16 activation rows on Hopper (SM90).

`w` is a row-major `[N, K]` BF16 weight and `x` holds `M` BF16 rows of length `K`.
Every kernel accumulates in FP32 and rounds each output to BF16 once.

* `Bf16GemvWarpKernel`: one warp per output column, for `K % 256 == 0`.
* `Bf16GemvSubWarpKernel`: eight lanes per output column, for `K % 64 == 0`.
* `Bf16TcKSplitKernel`: `mma.sync.m16n8k16` with the weight as operand A, 16 output
  columns per CTA, and the K range split over the warps of the CTA.
* `Bf16TcBn8KSplitKernel`: the same MMA with the activations as operand A, for up
  to 16 rows and 8 output columns per CTA.

The tensor-core kernels reduce their per-warp partial sums in shared memory, so no
second reduction kernel runs. With programmatic dependent launch, they stream the
first weight tile before they wait for the previous kernel.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator


@dsl_user_op
def _ld_nc_v4_u32(addr: Uint64, *, loc=None, ip=None):
    """Read 16 bytes of a weight through the non-coherent cache."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_v4_u32(addr: Uint64, *, loc=None, ip=None):
    """Read 16 bytes of an activation; the side effect keeps the load after the PDL wait."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _unpack_bf16x4(u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b16 h0, h1, h2, h3;
        mov.b32 {h0, h1}, $4;
        mov.b32 {h2, h3}, $5;
        cvt.f32.bf16 $0, h0;
        cvt.f32.bf16 $1, h1;
        cvt.f32.bf16 $2, h2;
        cvt.f32.bf16 $3, h3;
        }""",
        "=f,=f,=f,=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _fma4(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    b0: Float32,
    b1: Float32,
    b2: Float32,
    b3: Float32,
    acc: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [
                Float32(a0).ir_value(loc=loc, ip=ip),
                Float32(a1).ir_value(loc=loc, ip=ip),
                Float32(a2).ir_value(loc=loc, ip=ip),
                Float32(a3).ir_value(loc=loc, ip=ip),
                Float32(b0).ir_value(loc=loc, ip=ip),
                Float32(b1).ir_value(loc=loc, ip=ip),
                Float32(b2).ir_value(loc=loc, ip=ip),
                Float32(b3).ir_value(loc=loc, ip=ip),
                Float32(acc).ir_value(loc=loc, ip=ip),
            ],
            """{
            .reg .f32 t;
            fma.rn.f32 t, $1, $5, $9;
            fma.rn.f32 t, $2, $6, t;
            fma.rn.f32 t, $3, $7, t;
            fma.rn.f32 $0, $4, $8, t;
            }""",
            "=f,f,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(v: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(v).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_bf16(addr: Uint64, v: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_m16n8k16_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


class Bf16GemvWarpKernel:
    """One warp per output column for `K % 256 == 0`; each lane reads 8 BF16 per step."""

    def __init__(self, m_static: int, warps_per_cta: int) -> None:
        self.m_static = m_static
        self.warps_per_cta = warps_per_cta

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        o_ptr: Uint64,
        n_rows: Int32,
        k_cols: Int32,
        x_stride: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        lane = tid & Int32(31)
        row = bid * Int32(self.warps_per_cta) + warp
        if row < n_rows:
            acc = [Float32(0.0) for _ in range(self.m_static)]
            w_row_ptr = w_ptr + Uint64(row) * Uint64(k_cols) * Uint64(2)
            k = Int32(lane * 8)
            while k < k_cols:
                w0, w1, w2, w3 = _ld_nc_v4_u32(w_row_ptr + Uint64(k) * Uint64(2))
                fw0, fw1, fw2, fw3 = _unpack_bf16x4(w0, w1)
                fw4, fw5, fw6, fw7 = _unpack_bf16x4(w2, w3)
                for m in cutlass.range_constexpr(self.m_static):
                    x_base = x_ptr + (Uint64(m) * Uint64(x_stride) + Uint64(k)) * Uint64(2)
                    x0, x1, x2, x3 = _ld_nc_v4_u32(x_base)
                    fx0, fx1, fx2, fx3 = _unpack_bf16x4(x0, x1)
                    fx4, fx5, fx6, fx7 = _unpack_bf16x4(x2, x3)
                    a = acc[m]
                    a = _fma4(fw0, fw1, fw2, fw3, fx0, fx1, fx2, fx3, a)
                    a = _fma4(fw4, fw5, fw6, fw7, fx4, fx5, fx6, fx7, a)
                    acc[m] = a
                k = k + Int32(256)
            for m in cutlass.range_constexpr(self.m_static):
                a = acc[m]
                a = a + _shfl_xor_f32(a, Int32(16))
                a = a + _shfl_xor_f32(a, Int32(8))
                a = a + _shfl_xor_f32(a, Int32(4))
                a = a + _shfl_xor_f32(a, Int32(2))
                a = a + _shfl_xor_f32(a, Int32(1))
                if lane == Int32(0):
                    _st_bf16(o_ptr + (Uint64(m) * Uint64(n_rows) + Uint64(row)) * Uint64(2), a)

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        o_ptr: Uint64,
        n_rows: Int32,
        k_cols: Int32,
        x_stride: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, o_ptr, n_rows, k_cols, x_stride).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )


class Bf16GemvSubWarpKernel:
    """Eight lanes per output column for `K % 64 == 0`; four columns per warp."""

    def __init__(self, m_static: int, warps_per_cta: int) -> None:
        self.m_static = m_static
        self.warps_per_cta = warps_per_cta

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        o_ptr: Uint64,
        n_rows: Int32,
        k_cols: Int32,
        x_stride: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        sub_id = tid // Int32(8)
        sub_lane = tid & Int32(7)
        row = bid * Int32(self.warps_per_cta * 4) + sub_id
        acc = [Float32(0.0) for _ in range(self.m_static)]
        if row < n_rows:
            w_row_ptr = w_ptr + Uint64(row) * Uint64(k_cols) * Uint64(2)
            k = Int32(sub_lane * 8)
            while k < k_cols:
                w0, w1, w2, w3 = _ld_nc_v4_u32(w_row_ptr + Uint64(k) * Uint64(2))
                fw0, fw1, fw2, fw3 = _unpack_bf16x4(w0, w1)
                fw4, fw5, fw6, fw7 = _unpack_bf16x4(w2, w3)
                for m in cutlass.range_constexpr(self.m_static):
                    x_base = x_ptr + (Uint64(m) * Uint64(x_stride) + Uint64(k)) * Uint64(2)
                    x0, x1, x2, x3 = _ld_nc_v4_u32(x_base)
                    fx0, fx1, fx2, fx3 = _unpack_bf16x4(x0, x1)
                    fx4, fx5, fx6, fx7 = _unpack_bf16x4(x2, x3)
                    a = acc[m]
                    a = _fma4(fw0, fw1, fw2, fw3, fx0, fx1, fx2, fx3, a)
                    a = _fma4(fw4, fw5, fw6, fw7, fx4, fx5, fx6, fx7, a)
                    acc[m] = a
                k = k + Int32(64)
        # Every lane joins the shuffles; lanes past the last column hold zeros.
        for m in cutlass.range_constexpr(self.m_static):
            a = acc[m]
            a = a + _shfl_xor_f32(a, Int32(4))
            a = a + _shfl_xor_f32(a, Int32(2))
            a = a + _shfl_xor_f32(a, Int32(1))
            if row < n_rows and sub_lane == Int32(0):
                _st_bf16(o_ptr + (Uint64(m) * Uint64(n_rows) + Uint64(row)) * Uint64(2), a)

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        o_ptr: Uint64,
        n_rows: Int32,
        k_cols: Int32,
        x_stride: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, o_ptr, n_rows, k_cols, x_stride).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )


class Bf16TcKSplitKernel:
    """`mma.sync` GEMM with 16 output columns and `8 * m_tiles` rows per CTA.

    The weight is operand A (`[16, 16]`) and the activations are operand B. Each
    lane quad reads 64 consecutive bytes per operand, which matches the MMA
    fragment layout without a shared-memory transpose. Needs `K % 64 == 0`.
    """

    def __init__(self, m_tiles: int, num_warps: int, use_pdl: bool) -> None:
        self.m_tiles = m_tiles
        self.num_warps = num_warps
        self.bn = 16
        self.bm = 8 * m_tiles
        self.use_pdl = use_pdl

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
        x_stride: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta_n, _, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        smem = SmemAllocator()
        part = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps * self.bn * self.bm,)), byte_alignment=16
        )

        row0_cta = cta_n * Int32(16)
        r_lo = row0_cta + gid
        r_hi = r_lo + Int32(8)
        w_lo_base = w_ptr + Uint64(r_lo) * Uint64(k_dim) * Uint64(2)
        w_hi_base = w_ptr + Uint64(r_hi) * Uint64(k_dim) * Uint64(2)

        c0 = [Float32(0.0) for _ in range(self.m_tiles)]
        c1 = [Float32(0.0) for _ in range(self.m_tiles)]
        c2 = [Float32(0.0) for _ in range(self.m_tiles)]
        c3 = [Float32(0.0) for _ in range(self.m_tiles)]

        k_step = Int32(self.num_warps * 64)
        # Four lanes (tid4) read 32 consecutive BF16 at `k_col` and 32 more at `k_col + 32`.
        # As a result, one warp covers 64 K elements per step without gaps.
        k_col = warp * Int32(64) + tid4 * Int32(8)
        while k_col < k_dim:
            k_bytes = Uint64(k_col) * Uint64(2)
            wlo0_0 = Uint32(0)
            wlo0_1 = Uint32(0)
            wlo0_2 = Uint32(0)
            wlo0_3 = Uint32(0)
            wlo1_0 = Uint32(0)
            wlo1_1 = Uint32(0)
            wlo1_2 = Uint32(0)
            wlo1_3 = Uint32(0)
            if r_lo < n_dim:
                wlo0_0, wlo0_1, wlo0_2, wlo0_3 = _ld_nc_v4_u32(w_lo_base + k_bytes)
                wlo1_0, wlo1_1, wlo1_2, wlo1_3 = _ld_nc_v4_u32(w_lo_base + k_bytes + Uint64(64))
            whi0_0 = Uint32(0)
            whi0_1 = Uint32(0)
            whi0_2 = Uint32(0)
            whi0_3 = Uint32(0)
            whi1_0 = Uint32(0)
            whi1_1 = Uint32(0)
            whi1_2 = Uint32(0)
            whi1_3 = Uint32(0)
            if r_hi < n_dim:
                whi0_0, whi0_1, whi0_2, whi0_3 = _ld_nc_v4_u32(w_hi_base + k_bytes)
                whi1_0, whi1_1, whi1_2, whi1_3 = _ld_nc_v4_u32(w_hi_base + k_bytes + Uint64(64))

            # Wait for the previous kernel only after the first weight tile is in flight.
            if cutlass.const_expr(self.use_pdl):
                if k_col < k_step:
                    cute.arch.griddepcontrol_wait()

            wlo0 = (wlo0_0, wlo0_1, wlo0_2, wlo0_3)
            wlo1 = (wlo1_0, wlo1_1, wlo1_2, wlo1_3)
            whi0 = (whi0_0, whi0_1, whi0_2, whi0_3)
            whi1 = (whi1_0, whi1_1, whi1_2, whi1_3)

            xa = []
            xb = []
            for mt in cutlass.range_constexpr(self.m_tiles):
                m_row = Int32(mt * 8) + gid
                v0_0 = Uint32(0)
                v0_1 = Uint32(0)
                v0_2 = Uint32(0)
                v0_3 = Uint32(0)
                v1_0 = Uint32(0)
                v1_1 = Uint32(0)
                v1_2 = Uint32(0)
                v1_3 = Uint32(0)
                if m_row < m_dim:
                    base_x = x_ptr + (Uint64(m_row) * Uint64(x_stride) + Uint64(k_col)) * Uint64(2)
                    v0_0, v0_1, v0_2, v0_3 = _ld_v4_u32(base_x)
                    v1_0, v1_1, v1_2, v1_3 = _ld_v4_u32(base_x + Uint64(64))
                xa.append((v0_0, v0_1, v0_2, v0_3))
                xb.append((v1_0, v1_1, v1_2, v1_3))

            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(j < 2):
                    a0 = wlo0[j * 2]
                    a2 = wlo0[j * 2 + 1]
                    a1 = whi0[j * 2]
                    a3 = whi0[j * 2 + 1]
                else:
                    a0 = wlo1[(j - 2) * 2]
                    a2 = wlo1[(j - 2) * 2 + 1]
                    a1 = whi1[(j - 2) * 2]
                    a3 = whi1[(j - 2) * 2 + 1]
                for mt in cutlass.range_constexpr(self.m_tiles):
                    if cutlass.const_expr(j < 2):
                        b0 = xa[mt][j * 2]
                        b1 = xa[mt][j * 2 + 1]
                    else:
                        b0 = xb[mt][(j - 2) * 2]
                        b1 = xb[mt][(j - 2) * 2 + 1]
                    c0[mt], c1[mt], c2[mt], c3[mt] = _mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1, c0[mt], c1[mt], c2[mt], c3[mt]
                    )

            k_col = k_col + k_step

        w_off = warp * Int32(16 * self.bm)
        rl0 = gid
        rl1 = gid + Int32(8)
        for mt in cutlass.range_constexpr(self.m_tiles):
            m0 = Int32(mt * 8) + tid4 * Int32(2)
            m1 = m0 + Int32(1)
            part[w_off + rl0 * Int32(self.bm) + m0] = c0[mt]
            part[w_off + rl0 * Int32(self.bm) + m1] = c1[mt]
            part[w_off + rl1 * Int32(self.bm) + m0] = c2[mt]
            part[w_off + rl1 * Int32(self.bm) + m1] = c3[mt]

        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        total_out = 16 * self.bm
        stride_w = Int32(total_out)
        n_threads = Int32(self.num_warps * 32)
        elem = tid
        while elem < Int32(total_out):
            rl = elem // Int32(self.bm)
            ml = elem % Int32(self.bm)
            row = row0_cta + rl
            if row < n_dim and ml < m_dim:
                s_val = Float32(0.0)
                for w_i in cutlass.range_constexpr(self.num_warps):
                    s_val = s_val + part[Int32(w_i) * stride_w + elem]
                _st_bf16(out_ptr + (Uint64(ml) * Uint64(n_dim) + Uint64(row)) * Uint64(2), s_val)
            elem = elem + n_threads

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
        x_stride: Int32,
        grid_n: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, out_ptr, m_dim, n_dim, k_dim, x_stride).launch(
            grid=(grid_n, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


class Bf16TcBn8KSplitKernel:
    """`mma.sync` GEMM with up to 16 rows and 8 output columns per CTA.

    The activations are operand A (`[16, 16]`) and the weight is operand B, so a
    CTA covers 8 output columns. Needs `K % 64 == 0` and contiguous activation rows.
    """

    def __init__(self, num_warps: int, use_pdl: bool) -> None:
        self.num_warps = num_warps
        self.use_pdl = use_pdl

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta_n, _, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        smem = SmemAllocator()
        part = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps * 16 * 8,)), byte_alignment=16
        )

        col0_cta = cta_n * Int32(8)
        n_row = col0_cta + gid
        w_base = w_ptr + Uint64(n_row) * Uint64(k_dim) * Uint64(2)
        m_lo = gid
        m_hi = gid + Int32(8)
        x_lo_base = x_ptr + Uint64(m_lo) * Uint64(k_dim) * Uint64(2)
        x_hi_base = x_ptr + Uint64(m_hi) * Uint64(k_dim) * Uint64(2)

        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)

        k_step = Int32(self.num_warps * 64)
        k_col = warp * Int32(64) + tid4 * Int32(8)
        while k_col < k_dim:
            k_bytes = Uint64(k_col) * Uint64(2)
            w0_0 = Uint32(0)
            w0_1 = Uint32(0)
            w0_2 = Uint32(0)
            w0_3 = Uint32(0)
            w1_0 = Uint32(0)
            w1_1 = Uint32(0)
            w1_2 = Uint32(0)
            w1_3 = Uint32(0)
            if n_row < n_dim:
                w0_0, w0_1, w0_2, w0_3 = _ld_nc_v4_u32(w_base + k_bytes)
                w1_0, w1_1, w1_2, w1_3 = _ld_nc_v4_u32(w_base + k_bytes + Uint64(64))
            if cutlass.const_expr(self.use_pdl):
                if k_col < k_step:
                    cute.arch.griddepcontrol_wait()
            xlo0_0 = Uint32(0)
            xlo0_1 = Uint32(0)
            xlo0_2 = Uint32(0)
            xlo0_3 = Uint32(0)
            xlo1_0 = Uint32(0)
            xlo1_1 = Uint32(0)
            xlo1_2 = Uint32(0)
            xlo1_3 = Uint32(0)
            if m_lo < m_dim:
                xlo0_0, xlo0_1, xlo0_2, xlo0_3 = _ld_v4_u32(x_lo_base + k_bytes)
                xlo1_0, xlo1_1, xlo1_2, xlo1_3 = _ld_v4_u32(x_lo_base + k_bytes + Uint64(64))
            xhi0_0 = Uint32(0)
            xhi0_1 = Uint32(0)
            xhi0_2 = Uint32(0)
            xhi0_3 = Uint32(0)
            xhi1_0 = Uint32(0)
            xhi1_1 = Uint32(0)
            xhi1_2 = Uint32(0)
            xhi1_3 = Uint32(0)
            if m_hi < m_dim:
                xhi0_0, xhi0_1, xhi0_2, xhi0_3 = _ld_v4_u32(x_hi_base + k_bytes)
                xhi1_0, xhi1_1, xhi1_2, xhi1_3 = _ld_v4_u32(x_hi_base + k_bytes + Uint64(64))

            c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                xlo0_0, xhi0_0, xlo0_1, xhi0_1, w0_0, w0_1, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                xlo0_2, xhi0_2, xlo0_3, xhi0_3, w0_2, w0_3, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                xlo1_0, xhi1_0, xlo1_1, xhi1_1, w1_0, w1_1, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                xlo1_2, xhi1_2, xlo1_3, xhi1_3, w1_2, w1_3, c0, c1, c2, c3
            )
            k_col = k_col + k_step

        w_off = warp * Int32(128)
        nl0 = tid4 * Int32(2)
        nl1 = nl0 + Int32(1)
        part[w_off + m_lo * Int32(8) + nl0] = c0
        part[w_off + m_lo * Int32(8) + nl1] = c1
        part[w_off + m_hi * Int32(8) + nl0] = c2
        part[w_off + m_hi * Int32(8) + nl1] = c3

        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if tid < Int32(128):
            ml = tid // Int32(8)
            nl = tid & Int32(7)
            col = col0_cta + nl
            if ml < m_dim and col < n_dim:
                s_val = Float32(0.0)
                for w_i in cutlass.range_constexpr(self.num_warps):
                    s_val = s_val + part[Int32(w_i) * Int32(128) + tid]
                _st_bf16(out_ptr + (Uint64(ml) * Uint64(n_dim) + Uint64(col)) * Uint64(2), s_val)

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
        grid_n: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, out_ptr, m_dim, n_dim, k_dim).launch(
            grid=(grid_n, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


Bf16GemvWarpKernel.kernel.set_name_prefix(
    Bf16GemvWarpKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
Bf16GemvSubWarpKernel.kernel.set_name_prefix(
    Bf16GemvSubWarpKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
Bf16TcKSplitKernel.kernel.set_name_prefix(
    Bf16TcKSplitKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
Bf16TcBn8KSplitKernel.kernel.set_name_prefix(
    Bf16TcBn8KSplitKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


#: Warps per CTA of both GEMV kernels.
GEMV_WARPS_PER_CTA = 4


def compile_small_m_kernel(kind: str, size: int, warps: int, use_pdl: bool) -> Callable[..., None]:
    """Compile one kernel variant for the current device.

    Args:
        kind: "gemv", "tc" (16 columns per CTA) or "tc_bn8" (8 columns per CTA).
        size: Rows per launch for "gemv", row tiles of 8 for "tc", unused for "tc_bn8".
        warps: 32 or 8 lanes per column for "gemv"; warps per CTA for the K-split kernels.
        use_pdl: Launch the K-split kernels with programmatic dependent launch.
    """
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if kind == "gemv":
        kernel_cls = Bf16GemvWarpKernel if warps == 32 else Bf16GemvSubWarpKernel
        kernel = kernel_cls(size, GEMV_WARPS_PER_CTA)
        args = (Uint64(0), Uint64(0), Uint64(0), Int32(0), Int32(0), Int32(0), Int32(1))
    elif kind == "tc":
        kernel = Bf16TcKSplitKernel(size, warps, use_pdl)
        args = (Uint64(0), Uint64(0), Uint64(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(1))
    elif kind == "tc_bn8":
        kernel = Bf16TcBn8KSplitKernel(warps, use_pdl)
        args = (Uint64(0), Uint64(0), Uint64(0), Int32(0), Int32(0), Int32(0), Int32(1))
    else:
        raise ValueError(f"unknown small-M kernel kind {kind!r}")
    return cute.compile(kernel, *args, stream)


def launch_small_m_kernel(
    compiled: Callable[..., None],
    kind: str,
    warps: int,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Launch a compiled variant for `out[m, n] = x[m, k] @ weight[n, k].T` on the current stream.

    "gemv" and "tc" read `x` with its row stride; "tc_bn8" needs contiguous rows.
    """
    m, k = x.shape
    n = weight.shape[0]
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    pointers = (Uint64(x.data_ptr()), Uint64(weight.data_ptr()), Uint64(out.data_ptr()))
    if kind == "gemv":
        columns_per_cta = GEMV_WARPS_PER_CTA * (1 if warps == 32 else 4)
        grid = (n + columns_per_cta - 1) // columns_per_cta
        compiled(*pointers, Int32(n), Int32(k), Int32(x.stride(0)), Int32(grid), stream)
    elif kind == "tc":
        grid = (n + 15) // 16
        compiled(*pointers, Int32(m), Int32(n), Int32(k), Int32(x.stride(0)), Int32(grid), stream)
    else:
        compiled(*pointers, Int32(m), Int32(n), Int32(k), Int32(n // 8), stream)
