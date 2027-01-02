# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense NVFP4 projections of few tokens on Hopper (SM90), on BF16 tensor cores.

The kernel reads the linear NVFP4 layout of ``ops/gemm/nvfp4_w4a16.py`` as it is: uint8
``[N, K/2]`` E2M1 nibbles (element ``2i`` in the low nibble of byte ``i``), uint8
``[N, K/16]`` E4M3 block scales and an FP32 ``weight_scale_2`` with one element. It computes
``bf16(x @ W.T)`` for BF16 ``x`` ``[M, K]``, M up to 64, K a multiple of 128.

Each lane decodes the weights in registers: every E2M1 value times its E4M3 block scale and
``2^-8`` is exact in BF16, subnormal block scales included. The kernel multiplies them with
the BF16 activations on ``mma.sync.m16n8k16`` (``A`` = weights, ``B`` = activations), so the
products are exact and the sum is in FP32, and multiplies the sum by ``weight_scale_2 * 256``
once in FP32. A lane reads 32 contiguous K values of each of its weight rows per step; the
activations of the same K are permuted in registers to the order of the decoded weights.

A CTA computes ``BN = 16 * n_warps * nt_per_warp`` weight rows for ``BM = 8 * m_tiles``
tokens. Its ``k_warps`` warps along K add their FP32 partial sums in shared memory in a
fixed order, and one thread writes each output element: the kernel has no atomics, and two
calls on the same input give the same bits.

`precompile` compiles the variants at load, before CUDA graph capture. `run` raises
RuntimeError for a variant that `precompile` did not compile.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:  # Earlier CuTe DSL releases have the allocator in cutlass.utils.
    from cutlass.utils import SmemAllocator

__all__ = ["K_TILE", "precompile", "run"]

#: K of one warp step: 32 contiguous values of each of 4 lanes, two NVFP4 blocks each.
K_TILE = 128
#: Compile options of the kernel.
_COMPILE_OPTIONS = "--opt-level 3 --gpu-arch sm_90a"
#: Compiled launchers, keyed by (m_tiles, n_warps, nt_per_warp, k_warps, use_prefetch).
_COMPILED: dict[tuple[int, int, int, int, bool], Any] = {}


@dsl_user_op
def _ld_f32(addr: Uint64, *, loc=None, ip=None) -> Float32:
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


@dsl_user_op
def _ld_w_v4_u32(addr: Uint64, *, loc=None, ip=None):
    """128-bit weight load that streams past L1 and asks L2 for 256 bytes."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_x_v4_u32(addr: Uint64, *, loc=None, ip=None):
    """128-bit activation load kept in L1, where the warps along N of a CTA share it."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_u16_to_u32(addr: Uint64, *, loc=None, ip=None) -> Uint32:
    """Two E4M3 block scales, zero-extended."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x2_u32_to_bf16x2_pair(raw_u32: Uint32, *, loc=None, ip=None):
    """Two E4M3 scales s0, s1 to ({s0, s0}, {s1, s1}) times 2^118 in BF16, exactly.

    Each byte shifted left by 4 is ``s * 2^-120`` in BF16, also for a subnormal E4M3 value.
    Two BF16 multiplies by 2^126 and 2^112 give ``s * 2^118``, a normal BF16 value.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type]),
        [Uint32(raw_u32).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b32 t, z, c1, c2;
        mov.b32 z,  0;
        mov.b32 c1, 0x7e807e80;
        mov.b32 c2, 0x77807780;
        prmt.b32 t, $2, z, 0x4140;
        shl.b32  t, t, 4;
        mul.rn.bf16x2 t, t, c1;
        mul.rn.bf16x2 t, t, c2;
        prmt.b32 $0, t, t, 0x1010;
        prmt.b32 $1, t, t, 0x3232;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e2m1x8_scaled_to_bf16x2_strided4(w4: Uint32, s_bf16x2: Uint32, *, loc=None, ip=None):
    """Eight E2M1 nibbles e0..e7 times ``s * 2^-8`` to the BF16 pairs (e0,e4), (e1,e5), (e2,e6),
    (e3,e7).

    ``(sign << 15) | (magnitude << 6)`` is ``e2m1 * 2^-126`` in BF16; one BF16 multiply by
    ``s * 2^118`` gives ``e2m1 * s * 2^-8``, exact and normal.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint32(w4).ir_value(loc=loc, ip=ip), Uint32(s_bf16x2).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b32 s, m, q, msign, mmag;
        mov.b32 msign, 0x80008000;
        mov.b32 mmag,  0x01c001c0;
        shr.u32  m, $4, 6;
        and.b32  m, m, mmag;
        lop3.b32 q, $4, msign, m, 0xea;
        mul.rn.bf16x2 $3, q, $5;
        shl.b32  s, $4, 4;
        shr.u32  m, $4, 2;
        and.b32  m, m, mmag;
        lop3.b32 q, s, msign, m, 0xea;
        mul.rn.bf16x2 $2, q, $5;
        shl.b32  s, $4, 8;
        shl.b32  m, $4, 2;
        and.b32  m, m, mmag;
        lop3.b32 q, s, msign, m, 0xea;
        mul.rn.bf16x2 $1, q, $5;
        shl.b32  s, $4, 12;
        shl.b32  m, $4, 6;
        and.b32  m, m, mmag;
        lop3.b32 q, s, msign, m, 0xea;
        mul.rn.bf16x2 $0, q, $5;
        }""",
        "=r,=r,=r,=r,r,r",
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
def _bf16x8_to_strided4(x01: Uint32, x23: Uint32, x45: Uint32, x67: Uint32, *, loc=None, ip=None):
    """Eight contiguous BF16 activations to the pairs (x0,x4), (x1,x5), (x2,x6), (x3,x7)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [
            Uint32(x01).ir_value(loc=loc, ip=ip),
            Uint32(x23).ir_value(loc=loc, ip=ip),
            Uint32(x45).ir_value(loc=loc, ip=ip),
            Uint32(x67).ir_value(loc=loc, ip=ip),
        ],
        """{
        prmt.b32 $0, $4, $6, 0x5410;
        prmt.b32 $1, $4, $6, 0x7632;
        prmt.b32 $2, $5, $7, 0x5410;
        prmt.b32 $3, $5, $7, 0x7632;
        }""",
        "=r,=r,=r,=r,r,r,r,r",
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


@dsl_user_op
def _shfl_xor_f32(v: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(v).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_u32(v: Uint32, mask: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(v).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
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
def _st_bf16x2(addr: Uint64, v01: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip), Uint32(v01).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2_u32(addr: Uint64, v0: Uint32, v1: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Uint64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Nvfp4TcDenseKernel:
    """``n_warps`` warps along N times ``k_warps`` along K; each N warp holds ``nt_per_warp``
    16-row tiles. With ``use_prefetch``, each step loads the weights of the next step first.
    """

    def __init__(
        self, m_tiles: int, n_warps: int, nt_per_warp: int, k_warps: int, use_prefetch: bool
    ) -> None:
        self.m_tiles = m_tiles
        self.n_warps = n_warps
        self.nt_per_warp = nt_per_warp
        self.k_warps = k_warps
        self.total_warps = n_warps * k_warps
        self.bn = n_warps * nt_per_warp * 16
        self.bm = 8 * m_tiles
        # Row stride of the FP32 partial sums [k_warps, BM, BN + 4]; the padding keeps the
        # stores and loads of a warp on different banks.
        self.bn_stride = self.bn + 4
        self.kw_stride = self.bm * self.bn_stride
        self.use_prefetch = use_prefetch

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        s2_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta_n, cta_m, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        n_warp = warp // Int32(self.k_warps)
        k_warp = warp % Int32(self.k_warps)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        smem = SmemAllocator()
        smem_elems = self.k_warps * self.kw_stride if self.k_warps > 1 else 1
        part = smem.allocate_tensor(Float32, cute.make_layout((smem_elems,)), byte_alignment=16)

        row0_cta = cta_n * Int32(self.bn)
        m0_cta = cta_m * Int32(self.bm)
        k_half = Uint64(k_dim // Int32(2))
        k_blk = Uint64(k_dim // Int32(16))
        k_dim_bytes = Uint64(k_dim) * Uint64(2)

        r_lo = []
        r_hi = []
        w_lo_base = []
        w_hi_base = []
        sf_lo_base = []
        sf_hi_base = []
        for nt in cutlass.range_constexpr(self.nt_per_warp):
            rl = row0_cta + (n_warp * Int32(self.nt_per_warp) + Int32(nt)) * Int32(16) + gid
            rh = rl + Int32(8)
            r_lo.append(rl)
            r_hi.append(rh)
            w_lo_base.append(w_ptr + Uint64(rl) * k_half)
            w_hi_base.append(w_ptr + Uint64(rh) * k_half)
            sf_lo_base.append(sf_ptr + Uint64(rl) * k_blk)
            sf_hi_base.append(sf_ptr + Uint64(rh) * k_blk)

        x_row_base = []
        if cutlass.const_expr(self.m_tiles <= 3):
            for mt in cutlass.range_constexpr(self.m_tiles):
                x_row_base.append(x_ptr + Uint64(m0_cta + Int32(mt * 8) + gid) * k_dim_bytes)
        x_base0 = x_ptr + Uint64(m0_cta + gid) * k_dim_bytes
        x_mt_stride = k_dim_bytes * Uint64(8)

        acc_len = self.nt_per_warp * self.m_tiles
        c0 = [Float32(0.0) for _ in range(acc_len)]
        c1 = [Float32(0.0) for _ in range(acc_len)]
        c2 = [Float32(0.0) for _ in range(acc_len)]
        c3 = [Float32(0.0) for _ in range(acc_len)]

        cur_wl0 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wl1 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wl2 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wl3 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wh0 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wh1 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wh2 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_wh3 = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_sfl = [Uint32(0) for _ in range(self.nt_per_warp)]
        cur_sfh = [Uint32(0) for _ in range(self.nt_per_warp)]

        # K % 128 == 0, so the loop condition is the same for the 32 lanes of a warp, as the
        # MMAs need. Rows at or past N load zeros.
        k_step = Int32(self.k_warps * K_TILE)
        k_col = k_warp * Int32(K_TILE) + tid4 * Int32(32)

        if cutlass.const_expr(self.use_prefetch):
            w_off0 = Uint64(k_col // Int32(2))
            sf_off0 = Uint64(k_col // Int32(16))
            for nt in cutlass.range_constexpr(self.nt_per_warp):
                pw0, pw1, pw2, pw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                ps_raw = Uint32(0)
                if k_col < k_dim and r_lo[nt] < n_dim:
                    pw0, pw1, pw2, pw3 = _ld_w_v4_u32(w_lo_base[nt] + w_off0)
                    ps_raw = _ld_u16_to_u32(sf_lo_base[nt] + sf_off0)
                cur_wl0[nt], cur_wl1[nt], cur_wl2[nt], cur_wl3[nt] = pw0, pw1, pw2, pw3
                cur_sfl[nt] = ps_raw

                pw0, pw1, pw2, pw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                ps_raw = Uint32(0)
                if k_col < k_dim and r_hi[nt] < n_dim:
                    pw0, pw1, pw2, pw3 = _ld_w_v4_u32(w_hi_base[nt] + w_off0)
                    ps_raw = _ld_u16_to_u32(sf_hi_base[nt] + sf_off0)
                cur_wh0[nt], cur_wh1[nt], cur_wh2[nt], cur_wh3[nt] = pw0, pw1, pw2, pw3
                cur_sfh[nt] = ps_raw

        while k_col < k_dim:
            k_next = k_col + k_step
            nxt_wl0 = []
            nxt_wl1 = []
            nxt_wl2 = []
            nxt_wl3 = []
            nxt_wh0 = []
            nxt_wh1 = []
            nxt_wh2 = []
            nxt_wh3 = []
            nxt_sfl = []
            nxt_sfh = []

            if cutlass.const_expr(self.use_prefetch):
                w_off_n = Uint64(k_next // Int32(2))
                sf_off_n = Uint64(k_next // Int32(16))
                for nt in cutlass.range_constexpr(self.nt_per_warp):
                    w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    s_raw = Uint32(0)
                    if k_next < k_dim and r_lo[nt] < n_dim:
                        w0, w1, w2, w3 = _ld_w_v4_u32(w_lo_base[nt] + w_off_n)
                        s_raw = _ld_u16_to_u32(sf_lo_base[nt] + sf_off_n)
                    nxt_wl0.append(w0)
                    nxt_wl1.append(w1)
                    nxt_wl2.append(w2)
                    nxt_wl3.append(w3)
                    nxt_sfl.append(s_raw)

                    w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    s_raw = Uint32(0)
                    if k_next < k_dim and r_hi[nt] < n_dim:
                        w0, w1, w2, w3 = _ld_w_v4_u32(w_hi_base[nt] + w_off_n)
                        s_raw = _ld_u16_to_u32(sf_hi_base[nt] + sf_off_n)
                    nxt_wh0.append(w0)
                    nxt_wh1.append(w1)
                    nxt_wh2.append(w2)
                    nxt_wh3.append(w3)
                    nxt_sfh.append(s_raw)
            else:
                w_off = Uint64(k_col // Int32(2))
                sf_off = Uint64(k_col // Int32(16))
                for nt in cutlass.range_constexpr(self.nt_per_warp):
                    w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    s_raw = Uint32(0)
                    if r_lo[nt] < n_dim:
                        w0, w1, w2, w3 = _ld_w_v4_u32(w_lo_base[nt] + w_off)
                        s_raw = _ld_u16_to_u32(sf_lo_base[nt] + sf_off)
                    cur_wl0[nt], cur_wl1[nt], cur_wl2[nt], cur_wl3[nt] = w0, w1, w2, w3
                    cur_sfl[nt] = s_raw

                    w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    s_raw = Uint32(0)
                    if r_hi[nt] < n_dim:
                        w0, w1, w2, w3 = _ld_w_v4_u32(w_hi_base[nt] + w_off)
                        s_raw = _ld_u16_to_u32(sf_hi_base[nt] + sf_off)
                    cur_wh0[nt], cur_wh1[nt], cur_wh2[nt], cur_wh3[nt] = w0, w1, w2, w3
                    cur_sfh[nt] = s_raw

            # Decode the two block scales of this step for each 16-row tile.
            wl_snap = []
            wh_snap = []
            sl0_list = []
            sl1_list = []
            sh0_list = []
            sh1_list = []
            for nt in cutlass.range_constexpr(self.nt_per_warp):
                wl_snap.append((cur_wl0[nt], cur_wl1[nt], cur_wl2[nt], cur_wl3[nt]))
                wh_snap.append((cur_wh0[nt], cur_wh1[nt], cur_wh2[nt], cur_wh3[nt]))
                sl0, sl1 = _e4m3x2_u32_to_bf16x2_pair(cur_sfl[nt])
                sh0, sh1 = _e4m3x2_u32_to_bf16x2_pair(cur_sfh[nt])
                sl0_list.append(sl0)
                sl1_list.append(sl1)
                sh0_list.append(sh0)
                sh1_list.append(sh1)

            x_k_off = Uint64(k_col) * Uint64(2)

            if cutlass.const_expr(self.m_tiles == 1):
                m_row0 = m0_cta + gid
                x00, x01, x02, x03 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                x10, x11, x12, x13 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                x20, x21, x22, x23 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                x30, x31, x32, x33 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if m_row0 < m_dim:
                    bx = x_row_base[0] + x_k_off
                    x00, x01, x02, x03 = _ld_x_v4_u32(bx)
                    x10, x11, x12, x13 = _ld_x_v4_u32(bx + Uint64(16))
                    x20, x21, x22, x23 = _ld_x_v4_u32(bx + Uint64(32))
                    x30, x31, x32, x33 = _ld_x_v4_u32(bx + Uint64(48))
                x_quads = (
                    (x00, x01, x02, x03),
                    (x10, x11, x12, x13),
                    (x20, x21, x22, x23),
                    (x30, x31, x32, x33),
                )
                for w_idx in cutlass.range_constexpr(4):
                    xq = x_quads[w_idx]
                    p0, p1, p2, p3 = _bf16x8_to_strided4(xq[0], xq[1], xq[2], xq[3])
                    for nt in cutlass.range_constexpr(self.nt_per_warp):
                        s_lo = sl0_list[nt] if cutlass.const_expr(w_idx < 2) else sl1_list[nt]
                        s_hi = sh0_list[nt] if cutlass.const_expr(w_idx < 2) else sh1_list[nt]
                        a_lo = _e2m1x8_scaled_to_bf16x2_strided4(wl_snap[nt][w_idx], s_lo)
                        a_hi = _e2m1x8_scaled_to_bf16x2_strided4(wh_snap[nt][w_idx], s_hi)
                        c0[nt], c1[nt], c2[nt], c3[nt] = _mma_m16n8k16_bf16(
                            a_lo[0],
                            a_hi[0],
                            a_lo[1],
                            a_hi[1],
                            p0,
                            p1,
                            c0[nt],
                            c1[nt],
                            c2[nt],
                            c3[nt],
                        )
                        c0[nt], c1[nt], c2[nt], c3[nt] = _mma_m16n8k16_bf16(
                            a_lo[2],
                            a_hi[2],
                            a_lo[3],
                            a_hi[3],
                            p2,
                            p3,
                            c0[nt],
                            c1[nt],
                            c2[nt],
                            c3[nt],
                        )
            else:
                for w_idx in cutlass.range_constexpr(4):
                    a_lo_list = []
                    a_hi_list = []
                    for nt in cutlass.range_constexpr(self.nt_per_warp):
                        s_lo = sl0_list[nt] if cutlass.const_expr(w_idx < 2) else sl1_list[nt]
                        s_hi = sh0_list[nt] if cutlass.const_expr(w_idx < 2) else sh1_list[nt]
                        a_lo_list.append(
                            _e2m1x8_scaled_to_bf16x2_strided4(wl_snap[nt][w_idx], s_lo)
                        )
                        a_hi_list.append(
                            _e2m1x8_scaled_to_bf16x2_strided4(wh_snap[nt][w_idx], s_hi)
                        )
                    x_w_off = x_k_off + Uint64(w_idx * 16)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        m_row = m0_cta + Int32(mt * 8) + gid
                        x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if m_row < m_dim:
                            bx = (
                                (x_row_base[mt] + x_w_off)
                                if cutlass.const_expr(self.m_tiles <= 3)
                                else (x_base0 + Uint64(mt) * x_mt_stride + x_w_off)
                            )
                            x0, x1, x2, x3 = _ld_x_v4_u32(bx)
                        p0, p1, p2, p3 = _bf16x8_to_strided4(x0, x1, x2, x3)
                        for nt in cutlass.range_constexpr(self.nt_per_warp):
                            idx = nt * self.m_tiles + mt
                            a_lo = a_lo_list[nt]
                            a_hi = a_hi_list[nt]
                            c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                a_lo[0],
                                a_hi[0],
                                a_lo[1],
                                a_hi[1],
                                p0,
                                p1,
                                c0[idx],
                                c1[idx],
                                c2[idx],
                                c3[idx],
                            )
                            c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                a_lo[2],
                                a_hi[2],
                                a_lo[3],
                                a_hi[3],
                                p2,
                                p3,
                                c0[idx],
                                c1[idx],
                                c2[idx],
                                c3[idx],
                            )

            if cutlass.const_expr(self.use_prefetch):
                for nt in cutlass.range_constexpr(self.nt_per_warp):
                    cur_wl0[nt] = nxt_wl0[nt]
                    cur_wl1[nt] = nxt_wl1[nt]
                    cur_wl2[nt] = nxt_wl2[nt]
                    cur_wl3[nt] = nxt_wl3[nt]
                    cur_wh0[nt] = nxt_wh0[nt]
                    cur_wh1[nt] = nxt_wh1[nt]
                    cur_wh2[nt] = nxt_wh2[nt]
                    cur_wh3[nt] = nxt_wh3[nt]
                    cur_sfl[nt] = nxt_sfl[nt]
                    cur_sfh[nt] = nxt_sfh[nt]

            k_col = k_next

        # The decoded weights carry 2^-8; weight_scale_2 * 256 cancels it, once in FP32.
        g_scale = _ld_f32(s2_ptr) * Float32(256.0)

        if cutlass.const_expr(self.k_warps == 1):
            # C fragment: c0/c1 are row gid for tokens tid4*2, tid4*2+1; c2/c3 row gid+8. A
            # shuffle with lane ^ 4 pairs rows gid and gid^1 of a token for one 32-bit store.
            n_mod2 = n_dim & Int32(1)
            for nt in cutlass.range_constexpr(self.nt_per_warp):
                rl0 = r_lo[nt]
                rl1 = r_hi[nt]
                for mt in cutlass.range_constexpr(self.m_tiles):
                    idx = nt * self.m_tiles + mt
                    m0 = m0_cta + Int32(mt * 8) + tid4 * Int32(2)
                    m1 = m0 + Int32(1)
                    v0 = c0[idx] * g_scale
                    v1 = c1[idx] * g_scale
                    v2 = c2[idx] * g_scale
                    v3 = c3[idx] * g_scale
                    p0 = _shfl_xor_f32(v0, Int32(4))
                    p1 = _shfl_xor_f32(v1, Int32(4))
                    p2 = _shfl_xor_f32(v2, Int32(4))
                    p3 = _shfl_xor_f32(v3, Int32(4))
                    if n_mod2 == Int32(0):
                        if (gid & Int32(1)) == Int32(0):
                            if rl0 < n_dim and m0 < m_dim:
                                _st_bf16x2(
                                    out_ptr
                                    + (Uint64(m0) * Uint64(n_dim) + Uint64(rl0)) * Uint64(2),
                                    _cvt_f32x2_to_bf16x2(v0, p0),
                                )
                            if rl0 < n_dim and m1 < m_dim:
                                _st_bf16x2(
                                    out_ptr
                                    + (Uint64(m1) * Uint64(n_dim) + Uint64(rl0)) * Uint64(2),
                                    _cvt_f32x2_to_bf16x2(v1, p1),
                                )
                            if rl1 < n_dim and m0 < m_dim:
                                _st_bf16x2(
                                    out_ptr
                                    + (Uint64(m0) * Uint64(n_dim) + Uint64(rl1)) * Uint64(2),
                                    _cvt_f32x2_to_bf16x2(v2, p2),
                                )
                            if rl1 < n_dim and m1 < m_dim:
                                _st_bf16x2(
                                    out_ptr
                                    + (Uint64(m1) * Uint64(n_dim) + Uint64(rl1)) * Uint64(2),
                                    _cvt_f32x2_to_bf16x2(v3, p3),
                                )
                    else:
                        if rl0 < n_dim and m0 < m_dim:
                            _st_bf16(
                                out_ptr + (Uint64(m0) * Uint64(n_dim) + Uint64(rl0)) * Uint64(2),
                                v0,
                            )
                        if rl0 < n_dim and m1 < m_dim:
                            _st_bf16(
                                out_ptr + (Uint64(m1) * Uint64(n_dim) + Uint64(rl0)) * Uint64(2),
                                v1,
                            )
                        if rl1 < n_dim and m0 < m_dim:
                            _st_bf16(
                                out_ptr + (Uint64(m0) * Uint64(n_dim) + Uint64(rl1)) * Uint64(2),
                                v2,
                            )
                        if rl1 < n_dim and m1 < m_dim:
                            _st_bf16(
                                out_ptr + (Uint64(m1) * Uint64(n_dim) + Uint64(rl1)) * Uint64(2),
                                v3,
                            )
        else:
            kw_off = k_warp * Int32(self.kw_stride)
            for nt in cutlass.range_constexpr(self.nt_per_warp):
                rl0 = (n_warp * Int32(self.nt_per_warp) + Int32(nt)) * Int32(16) + gid
                rl1 = rl0 + Int32(8)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    idx = nt * self.m_tiles + mt
                    m0 = Int32(mt * 8) + tid4 * Int32(2)
                    m1 = m0 + Int32(1)
                    part[kw_off + m0 * Int32(self.bn_stride) + rl0] = c0[idx]
                    part[kw_off + m1 * Int32(self.bn_stride) + rl0] = c1[idx]
                    part[kw_off + m0 * Int32(self.bn_stride) + rl1] = c2[idx]
                    part[kw_off + m1 * Int32(self.bn_stride) + rl1] = c3[idx]

            cute.arch.sync_threads()

            # One thread for each (token, row): the k_warps partial sums in a fixed order.
            # Shuffles gather four rows of a token for one 64-bit store.
            total_out = self.bn * self.bm
            n_threads = Int32(self.total_warps * 32)
            n_mod4 = n_dim & Int32(3)
            n_mod2 = n_dim & Int32(1)
            elem = tid
            while elem < Int32(total_out):
                ml = elem // Int32(self.bn)
                rl = elem % Int32(self.bn)
                row = row0_cta + rl
                m_glob = m0_cta + ml
                s_val = Float32(0.0)
                if row < n_dim and m_glob < m_dim:
                    base_off = ml * Int32(self.bn_stride) + rl
                    for w_i in cutlass.range_constexpr(self.k_warps):
                        s_val = s_val + part[Int32(w_i) * Int32(self.kw_stride) + base_off]
                val_scaled = s_val * g_scale
                val_p1 = _shfl_xor_f32(val_scaled, Int32(1))
                b01 = _cvt_f32x2_to_bf16x2(val_scaled, val_p1)
                b23 = _shfl_xor_u32(b01, Int32(2))
                if n_mod4 == Int32(0):
                    if (rl & Int32(3)) == Int32(0) and row < n_dim and m_glob < m_dim:
                        _st_v2_u32(
                            out_ptr + (Uint64(m_glob) * Uint64(n_dim) + Uint64(row)) * Uint64(2),
                            b01,
                            b23,
                        )
                else:
                    if n_mod2 == Int32(0):
                        if (rl & Int32(1)) == Int32(0) and row < n_dim and m_glob < m_dim:
                            _st_bf16x2(
                                out_ptr
                                + (Uint64(m_glob) * Uint64(n_dim) + Uint64(row)) * Uint64(2),
                                b01,
                            )
                    else:
                        if row < n_dim and m_glob < m_dim:
                            _st_bf16(
                                out_ptr
                                + (Uint64(m_glob) * Uint64(n_dim) + Uint64(row)) * Uint64(2),
                                val_scaled,
                            )
                elem = elem + n_threads

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        s2_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
        grid_n: Int32,
        grid_m: Int32,
        stream: cuda_driver.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, sf_ptr, s2_ptr, out_ptr, m_dim, n_dim, k_dim).launch(
            grid=(grid_n, grid_m, 1), block=(self.total_warps * 32, 1, 1), stream=stream
        )


Nvfp4TcDenseKernel.kernel.set_name_prefix(
    Nvfp4TcDenseKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def precompile(device: torch.device, configs: Iterable[tuple[int, int, int, int, bool]]) -> None:
    """Compile the ``(m_tiles, n_warps, nt_per_warp, k_warps, use_prefetch)`` variants on
    ``device``.

    Call this at load, before CUDA graph capture. A variant that is already compiled is not
    compiled again.
    """
    with torch.cuda.device(device):
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        for config in sorted(set(configs)):
            if config in _COMPILED:
                continue
            _COMPILED[config] = cute.compile(
                Nvfp4TcDenseKernel(*config),
                *(Uint64(0),) * 5,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(1),
                Int32(1),
                stream,
                options=_COMPILE_OPTIONS,
            )


def run(
    config: tuple[int, int, int, int, bool],
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Return BF16 ``x @ W.T`` ``[M, N]`` for the linear NVFP4 ``W`` of the module docstring.

    ``x`` is a contiguous, 16-byte aligned BF16 ``[M, K]``; ``weight`` a contiguous, 16-byte
    aligned uint8 ``[N, K/2]``; ``weight_scale`` a contiguous, 2-byte aligned uint8
    ``[N, K/16]``; K % 128 == 0. The op of ``ops/gemm`` checks these.
    """
    launcher = _COMPILED.get(config)
    if launcher is None:
        raise RuntimeError(
            f"the NVFP4 TC dense kernel variant {config} is not compiled; call precompile() at load"
        )
    m_tiles, n_warps, nt_per_warp, _, _ = config
    rows, k = x.shape
    n = weight.shape[0]
    bn, bm = 16 * n_warps * nt_per_warp, 8 * m_tiles
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    launcher(
        Uint64(x.data_ptr()),
        Uint64(weight.data_ptr()),
        Uint64(weight_scale.data_ptr()),
        Uint64(weight_scale_2.data_ptr()),
        Uint64(out.data_ptr()),
        Int32(rows),
        Int32(n),
        Int32(k),
        Int32((n + bn - 1) // bn),
        Int32((rows + bm - 1) // bm),
        stream,
    )
    return out
