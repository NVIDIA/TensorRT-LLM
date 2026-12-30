# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL W8A16 rowwise GEMV of the Hopper (SM90) ModelCore: up to 8 BF16 rows, E4M3 weights.

The kernel launches without programmatic dependent launch (PDL). ``compile_gemv`` compiles one
variant and ``launch_gemv`` runs it. The rowwise W8A16 op of ``w8a8.py`` chooses the variant,
keeps the compiled kernels and allocates the output.

Each CTA computes ``rows_per_cta`` weight rows for all ``m_static`` activation rows. Its four
warps split K: lane ``l`` of warp ``w`` takes 16 consecutive K elements every 2048, multiplies
them in FP32 (E4M3 and BF16 both widen exactly) with a chain of ``fma.rn.f32``, the lanes of a
warp add by butterfly shuffles and the four warp sums add in warp order in shared memory. The
FP32 row scale multiplies the sum, which rounds once to BF16. No atomics, no workspace: two
calls on one input give the same bits. K must be a multiple of 16.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator


@dsl_user_op
def _ld_global_v4_u32(addr: Uint64, *, loc=None, ip=None):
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
def _unpack_bf16x4_to_f32x4(x01: Uint32, x23: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [Uint32(x01).ir_value(loc=loc, ip=ip), Uint32(x23).ir_value(loc=loc, ip=ip)],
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
def _unpack_e4m3x4_to_f32x4(w4: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [Uint32(w4).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b16 wlo, whi, h0, h1, h2, h3;
        .reg .b32 f16_01, f16_23;
        mov.b32 {wlo, whi}, $4;
        cvt.rn.f16x2.e4m3x2 f16_01, wlo;
        cvt.rn.f16x2.e4m3x2 f16_23, whi;
        mov.b32 {h0, h1}, f16_01;
        mov.b32 {h2, h3}, f16_23;
        cvt.f32.f16 $0, h0;
        cvt.f32.f16 $1, h1;
        cvt.f32.f16 $2, h2;
        cvt.f32.f16 $3, h3;
        }""",
        "=f,=f,=f,=f,r",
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
def _st_global_bf16(addr: Uint64, v: Float32, *, loc=None, ip=None) -> None:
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
def _ld_global_f32(addr: Uint64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _Fp8RowwiseKSplitGemvKernel:
    """1-kernel sm_90a W8A16 FP8 rowwise GEMV: 4 warps cooperate along K and reduce in SMEM.

    Each CTA computes `rows_per_cta` output rows across `m_static` input tokens.
    Uses 16-byte coalesced `ld.global.nc.v4.u32` loads (stride 2048 elements/iter across 4 warps),
    Hopper `cvt.rn.f16x2.e4m3x2`, and SMEM warp reduction (zero atomics, zero memset).
    """

    def __init__(self, m_static: int, rows_per_cta: int) -> None:
        assert rows_per_cta * m_static <= 32
        self.m_static = m_static
        self.rows_per_cta = rows_per_cta
        self.warps_per_cta = 4

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        s_ptr: Uint64,
        o_ptr: Uint64,
        n_rows: Int32,
        k_cols: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        lane = tid & Int32(31)
        row0 = bid * Int32(self.rows_per_cta)
        rm = self.rows_per_cta * self.m_static

        smem = SmemAllocator()
        part = smem.allocate_tensor(Float32, cute.make_layout((4 * rm,)), byte_alignment=16)

        if row0 < n_rows:
            acc = [Float32(0.0) for _ in range(rm)]
            k = (warp * Int32(32) + lane) * Int32(16)
            while k < k_cols:
                # Load BF16 activations compactly as Uint32 pairs (low register pressure even at M=8)
                x_raw = []
                for m in cutlass.range_constexpr(self.m_static):
                    x_base = x_ptr + (Uint64(m) * Uint64(k_cols) + Uint64(k)) * Uint64(2)
                    x0, x1, x2, x3 = _ld_global_v4_u32(x_base)
                    x4, x5, x6, x7 = _ld_global_v4_u32(x_base + Uint64(16))
                    x_raw.append((x0, x1, x2, x3, x4, x5, x6, x7))

                for r in cutlass.range_constexpr(self.rows_per_cta):
                    row = row0 + Int32(r)
                    w0, w1, w2, w3 = _ld_global_v4_u32(
                        w_ptr + Uint64(row) * Uint64(k_cols) + Uint64(k)
                    )
                    # Unpack 4 weights at a time to keep few FP32 values live.
                    fw0, fw1, fw2, fw3 = _unpack_e4m3x4_to_f32x4(w0)
                    for m in cutlass.range_constexpr(self.m_static):
                        xr = x_raw[m]
                        fx0, fx1, fx2, fx3 = _unpack_bf16x4_to_f32x4(xr[0], xr[1])
                        idx = r * self.m_static + m
                        acc[idx] = _fma4(fw0, fw1, fw2, fw3, fx0, fx1, fx2, fx3, acc[idx])

                    fw4, fw5, fw6, fw7 = _unpack_e4m3x4_to_f32x4(w1)
                    for m in cutlass.range_constexpr(self.m_static):
                        xr = x_raw[m]
                        fx4, fx5, fx6, fx7 = _unpack_bf16x4_to_f32x4(xr[2], xr[3])
                        idx = r * self.m_static + m
                        acc[idx] = _fma4(fw4, fw5, fw6, fw7, fx4, fx5, fx6, fx7, acc[idx])

                    fw8, fw9, fw10, fw11 = _unpack_e4m3x4_to_f32x4(w2)
                    for m in cutlass.range_constexpr(self.m_static):
                        xr = x_raw[m]
                        fx8, fx9, fx10, fx11 = _unpack_bf16x4_to_f32x4(xr[4], xr[5])
                        idx = r * self.m_static + m
                        acc[idx] = _fma4(fw8, fw9, fw10, fw11, fx8, fx9, fx10, fx11, acc[idx])

                    fw12, fw13, fw14, fw15 = _unpack_e4m3x4_to_f32x4(w3)
                    for m in cutlass.range_constexpr(self.m_static):
                        xr = x_raw[m]
                        fx12, fx13, fx14, fx15 = _unpack_bf16x4_to_f32x4(xr[6], xr[7])
                        idx = r * self.m_static + m
                        acc[idx] = _fma4(fw12, fw13, fw14, fw15, fx12, fx13, fx14, fx15, acc[idx])

                k = k + Int32(2048)

            for idx in cutlass.range_constexpr(rm):
                a = acc[idx]
                a = a + _shfl_xor_f32(a, Int32(16))
                a = a + _shfl_xor_f32(a, Int32(8))
                a = a + _shfl_xor_f32(a, Int32(4))
                a = a + _shfl_xor_f32(a, Int32(2))
                a = a + _shfl_xor_f32(a, Int32(1))
                if lane == Int32(0):
                    part[warp * Int32(rm) + Int32(idx)] = a

        cute.arch.sync_threads()

        if row0 < n_rows and tid < Int32(rm):
            r_out = tid // Int32(self.m_static)
            m_out = tid % Int32(self.m_static)
            row = row0 + r_out
            if row < n_rows:
                total = (
                    part[tid]
                    + part[Int32(rm) + tid]
                    + part[Int32(2 * rm) + tid]
                    + part[Int32(3 * rm) + tid]
                )
                scale = _ld_global_f32(s_ptr + Uint64(row) * Uint64(4))
                _st_global_bf16(
                    o_ptr + (Uint64(m_out) * Uint64(n_rows) + Uint64(row)) * Uint64(2),
                    total * scale,
                )

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        s_ptr: Uint64,
        o_ptr: Uint64,
        n_rows: Int32,
        k_cols: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, s_ptr, o_ptr, n_rows, k_cols).launch(
            grid=(grid_x, 1, 1),
            block=(self.warps_per_cta * 32, 1, 1),
            stream=stream,
        )


_Fp8RowwiseKSplitGemvKernel.kernel.set_name_prefix(
    _Fp8RowwiseKSplitGemvKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def compile_gemv(m_static: int, rows_per_cta: int) -> object:
    """Compile the GEMV for ``m_static`` rows and ``rows_per_cta`` weight rows per CTA.

    Runs on the current CUDA device and stream; the arguments only fix the signature.
    """
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        _Fp8RowwiseKSplitGemvKernel(m_static=m_static, rows_per_cta=rows_per_cta),
        Uint64(0),
        Uint64(0),
        Uint64(0),
        Uint64(0),
        Int32(0),
        Int32(0),
        Int32(1),
        stream,
    )


def launch_gemv(
    kernel: object,
    x: torch.Tensor,
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    out: torch.Tensor,
    rows_per_cta: int,
) -> None:
    """Write ``out[M, N] = (x @ weight[:N].T) * row_scales[:N]`` on the current stream.

    ``x`` is a contiguous, 16-byte aligned [M, K] BF16 tensor with M the kernel's rows,
    ``weight`` a contiguous [rows padded to a multiple of 16, K] E4M3 tensor, ``row_scales``
    its contiguous FP32 row scales and ``out`` a contiguous [M, N] BF16 tensor. The last CTA
    reads weight rows past N up to its ``rows_per_cta`` (within the padding) and stores none.
    """
    n, k = out.shape[1], x.shape[1]
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    kernel(
        Uint64(x.data_ptr()),
        Uint64(weight.data_ptr()),
        Uint64(row_scales.data_ptr()),
        Uint64(out.data_ptr()),
        Int32(n),
        Int32(k),
        Int32((n + rows_per_cta - 1) // rows_per_cta),
        stream,
    )
