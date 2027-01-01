# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 BF16 CSA scores on SM103.

Each group sums four weighted ReLU dot products in FP32. Decode streams
paged summaries through registers or a shared-memory ring. Prefill computes
a tile of 128 regions by 32 queries using tcgen05 and stores the scores
directly. Only regions completed before the query position are visible.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

BF16 = cutlass.BFloat16


# ==============================================================================
# Shared Inline PTX Helpers
# ==============================================================================


@dsl_user_op
def _tcgen05_fence_before(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _tcgen05_fence_after(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _ldg_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_v4_cs_pred(addr: Int64, pred: Int32, *, loc=None, ip=None):
    """Predicated streaming 16B load (`ld.global.cs.v4.b32`); returns (0,0,0,0) when pred == 0."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip), pred.ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.s32 p, $5, 0; "
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_v4_cs(addr: Int64, *, loc=None, ip=None):
    """Unconditional streaming 16B load (`ld.global.cs.v4.b32`)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_v4(addr: Int64, *, loc=None, ip=None):
    """Cached 16B load (`ld.global.v4.b32`)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _sts_v4(saddr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            saddr.ir_value(loc=loc, ip=ip),
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            d.ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _canon_zero(x: Float32, *, loc=None, ip=None) -> Float32:
    """Canonicalize IEEE-754 `-0.0` to `+0.0` so radix/bit-order Top-K never separates zeros."""
    res = llvm.inline_asm(
        T.f32(),
        [x.ir_value(loc=loc, ip=ip)],
        "add.rn.f32 $0, $1, 0f00000000;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _stg1f(addr: Int64, a: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), a.ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg2f(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg2f_cs(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "st.global.cs.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(saddr: Int32, *, loc=None, ip=None):
    st_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    r = llvm.inline_asm(
        st_ty,
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _lds4f(saddr: Int32, *, loc=None, ip=None):
    st_ty = llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()])
    r = llvm.inline_asm(
        st_ty,
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _cp_commit(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_wait_n(n: cutlass.Constexpr, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"cp.async.wait_group {int(n)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg4f(
    addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            d.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp16_cg(saddr: Int32, gaddr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp16z_cg(saddr: Int32, gaddr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            saddr.ir_value(loc=loc, ip=ip),
            gaddr.ir_value(loc=loc, ip=ip),
            nbytes.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16_m16n8k16(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            a2.ir_value(loc=loc, ip=ip),
            a3.ir_value(loc=loc, ip=ip),
            b0.ir_value(loc=loc, ip=ip),
            b1.ir_value(loc=loc, ip=ip),
            c0.ir_value(loc=loc, ip=ip),
            c1.ir_value(loc=loc, ip=ip),
            c2.ir_value(loc=loc, ip=ip),
            c3.ir_value(loc=loc, ip=ip),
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
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


# ==============================================================================
# Kernel 1A: Zero-SMEM Register-Pipelined SM103 CuTe DSL Decode Scorer
# ==============================================================================


class Step5CsaIndexDecodeCute:
    """Stream eight 256-element BF16 summaries per warp with a two-tile register pipeline."""

    def __init__(
        self,
        num_groups: int = 4,
        warps: int = 4,
        chunk_tiles: int = 4,
        region_size: int = 8,
        rpb: int = 4,
        fill_oob: bool = False,
        shared_table: bool = False,
        aligned_out: bool = True,
    ):
        assert num_groups in (1, 4)
        self.num_groups = num_groups
        self.warps = warps
        self.threads = 32 * warps
        self.chunk_tiles = chunk_tiles
        self.region_size = region_size
        self.rpb = rpb
        self.fill_oob = bool(fill_oob)
        self.shared_table = bool(shared_table)
        self.aligned_out = bool(aligned_out)

    @cute.jit
    def __call__(
        self,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        req_base: Int64,
        out_base: Int64,
        rows: Int32,
        ctas_per_row: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        bt_stride_row: Int32,
        out_stride_row: Int32,
        num_columns: Int32,
        bt_width: Int32,
        pos_elem_bytes: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            q_base,
            w_base,
            cache_base,
            bt_base,
            pos_base,
            req_base,
            out_base,
            rows,
            ctas_per_row,
            q_stride_row,
            q_stride_head,
            w_stride_row,
            w_stride_head,
            page_stride_bytes,
            reg_stride_bytes,
            bt_stride_row,
            out_stride_row,
            num_columns,
            bt_width,
            pos_elem_bytes,
        ).launch(grid=[rows, ctas_per_row, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.jit
    def _load_tile(
        self,
        tile: Int32,
        vis: Int32,
        bt_row: Int64,
        bt_width: Int32,
        cache_base: Int64,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        g_lane: Int32,
        c_lane: Int32,
        lane: Int32,
        full_tile: cutlass.Constexpr,
    ):
        """Load eight BF16 summaries into 32 packed registers per lane."""
        rpb: cutlass.Constexpr = self.rpb
        col = tile * Int32(8) + g_lane

        # Fast page lookup: when rpb == 4, 8 aligned regions touch at most 2 pages!
        if const_expr(rpb == 4):
            lp0 = tile * Int32(2)
            pg_lane = Int32(-1)
            if lane < Int32(2):
                lp_l = lp0 + lane
                if (lp_l < bt_width) & (lp_l * Int32(4) < vis):
                    pg_lane = _ldg_u32(bt_row + Int64(lp_l) * 4)
            pg0 = cute.arch.shuffle_sync(pg_lane, 0)
            pg1 = cute.arch.shuffle_sync(pg_lane, 1)
            pg = Int32(cutlass.select_(g_lane < Int32(4), pg0, pg1))
            in_p = g_lane & Int32(3)
        else:
            lp = col // Int32(rpb)
            in_p = col - lp * Int32(rpb)
            pg = Int32(-1)
            if c_lane == Int32(0):
                if (lp < bt_width) & (col < vis):
                    pg = _ldg_u32(bt_row + Int64(lp) * 4)
            pg = cute.arch.shuffle_sync(pg, g_lane * Int32(4))

        buf = cute.make_rmem_tensor(cute.make_layout((32,)), Int32)
        valid = pg >= Int32(0)
        if const_expr(not full_tile):
            valid = valid & (col < vis)
        ok_i = Int32(cutlass.select_(valid, Int32(1), Int32(0)))
        row_addr = (
            cache_base
            + Int64(cutlass.max(pg, Int32(0))) * page_stride_bytes
            + Int64(in_p) * reg_stride_bytes
            + Int64(c_lane * Int32(16))
        )
        for ch in cutlass.range_constexpr(8):
            w0, w1, w2, w3 = _ldg_v4_cs_pred(row_addr + Int64(ch * 64), ok_i)
            buf[ch * 4 + 0] = w0
            buf[ch * 4 + 1] = w1
            buf[ch * 4 + 2] = w2
            buf[ch * 4 + 3] = w3
        return buf

    @cute.jit
    def _store2(self, addr: Int64, a: Float32, b: Float32):
        if const_expr(self.aligned_out):
            _stg2f(addr, a, b)
        else:
            _stg1f(addr, a)
            _stg1f(addr + 4, b)

    @cute.jit
    def _mma_and_store_tile(
        self,
        tile: Int32,
        buf,
        qa0,
        qa1,
        qa2,
        qa3,
        wa: Float32,
        wb: Float32,
        vis: Int32,
        num_columns: Int32,
        out_a: Int64,
        out_b: Int64,
        g_lane: Int32,
        c_lane: Int32,
        full_tile: cutlass.Constexpr,
    ):
        num_groups: cutlass.Constexpr = self.num_groups
        fill_oob: cutlass.Constexpr = self.fill_oob
        zero = Float32(0.0)
        neg_inf = Float32(-float("inf"))

        d0, d1, d2, d3 = zero, zero, zero, zero
        for ch in cutlass.range_constexpr(8):
            m0 = ch * 2
            m1 = ch * 2 + 1
            d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                qa0[m0], qa1[m0], qa2[m0], qa3[m0], buf[ch * 4 + 0], buf[ch * 4 + 1], d0, d1, d2, d3
            )
            d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                qa0[m1], qa1[m1], qa2[m1], qa3[m1], buf[ch * 4 + 2], buf[ch * 4 + 3], d0, d1, d2, d3
            )

        s0 = cutlass.max(d0, zero) * wa
        s1 = cutlass.max(d1, zero) * wa
        s2 = cutlass.max(d2, zero) * wb
        s3 = cutlass.max(d3, zero) * wb
        for off in (4, 8):
            s0 = s0 + cute.arch.shuffle_sync_bfly(s0, off)
            s1 = s1 + cute.arch.shuffle_sync_bfly(s1, off)
            s2 = s2 + cute.arch.shuffle_sync_bfly(s2, off)
            s3 = s3 + cute.arch.shuffle_sync_bfly(s3, off)
        s0, s1, s2, s3 = _canon_zero(s0), _canon_zero(s1), _canon_zero(s2), _canon_zero(s3)

        if (g_lane & Int32(3)) == Int32(0):
            col = tile * Int32(8) + c_lane * Int32(2)
            if const_expr(full_tile):
                if const_expr(num_groups == 4):
                    self._store2(out_a + Int64(col) * 4, s0, s1)
                    self._store2(out_b + Int64(col) * 4, s2, s3)
                else:
                    if g_lane == Int32(0):
                        self._store2(out_a + Int64(col) * 4, s0, s1)
            else:
                if const_expr(num_groups == 4):
                    if col + Int32(1) < vis:
                        self._store2(out_a + Int64(col) * 4, s0, s1)
                        self._store2(out_b + Int64(col) * 4, s2, s3)
                    elif col < vis:
                        _stg1f(out_a + Int64(col) * 4, s0)
                        _stg1f(out_b + Int64(col) * 4, s2)
                        if const_expr(fill_oob):
                            if col + Int32(1) < num_columns:
                                _stg1f(out_a + Int64(col + Int32(1)) * 4, neg_inf)
                                _stg1f(out_b + Int64(col + Int32(1)) * 4, neg_inf)
                    elif const_expr(fill_oob):
                        if col + Int32(1) < num_columns:
                            self._store2(out_a + Int64(col) * 4, neg_inf, neg_inf)
                            self._store2(out_b + Int64(col) * 4, neg_inf, neg_inf)
                        elif col < num_columns:
                            _stg1f(out_a + Int64(col) * 4, neg_inf)
                            _stg1f(out_b + Int64(col) * 4, neg_inf)
                else:
                    if g_lane == Int32(0):
                        if col + Int32(1) < vis:
                            self._store2(out_a + Int64(col) * 4, s0, s1)
                        elif col < vis:
                            _stg1f(out_a + Int64(col) * 4, s0)
                            if const_expr(fill_oob):
                                if col + Int32(1) < num_columns:
                                    _stg1f(out_a + Int64(col + Int32(1)) * 4, neg_inf)
                        elif const_expr(fill_oob):
                            if col + Int32(1) < num_columns:
                                self._store2(out_a + Int64(col) * 4, neg_inf, neg_inf)
                            elif col < num_columns:
                                _stg1f(out_a + Int64(col) * 4, neg_inf)

    @cute.kernel
    def kernel(
        self,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        req_base: Int64,
        out_base: Int64,
        rows: Int32,
        ctas_per_row: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        bt_stride_row: Int32,
        out_stride_row: Int32,
        num_columns: Int32,
        bt_width: Int32,
        pos_elem_bytes: Int32,
    ):
        row, cta_n, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        g_lane = lane >> 2
        c_lane = lane & 3

        warps: cutlass.Constexpr = self.warps
        chunk_tiles: cutlass.Constexpr = self.chunk_tiles
        num_groups: cutlass.Constexpr = self.num_groups
        fill_oob: cutlass.Constexpr = self.fill_oob

        w_id = cta_n * Int32(warps) + warp
        w_total = ctas_per_row * Int32(warps)

        # Read position (int32 or low 32b of int64 — safe up to 2B tokens!)
        p32 = _ldg_u32(pos_base + Int64(row) * Int64(pos_elem_bytes))
        vis = cutlass.min(p32 // Int32(self.region_size), num_columns)
        vis_tiles = (vis + Int32(7)) // Int32(8)

        # Phase 1: Visible tiles (idle warps immediately skip both phases, zero barriers!)
        first_chunk_tile = w_id * Int32(chunk_tiles)
        if first_chunk_tile < vis_tiles:
            if const_expr(self.shared_table):
                bt_row = bt_base
            else:
                req = Int64(_ldg_u32(req_base + Int64(row) * 4))
                bt_row = bt_base + req * Int64(bt_stride_row) * 4

            # Load Q in the EXACT permuted-K layout matching 16B coalesced summary loads!
            qa0 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
            qa1 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
            qa2 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
            qa3 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)

            h_a_safe = cutlass.min(g_lane, Int32(3)) if const_expr(num_groups == 1) else g_lane
            q_row_a = (
                q_base
                + (Int64(row) * Int64(q_stride_row) + Int64(h_a_safe) * Int64(q_stride_head)) * 2
            )
            q_row_b = (
                q_base
                + (
                    Int64(row) * Int64(q_stride_row)
                    + Int64(g_lane + Int32(8)) * Int64(q_stride_head)
                )
                * 2
            )

            for ch in cutlass.range_constexpr(8):
                # Each vector supplies two K=16 MMA instructions, with the same K order as the keys.
                off_b = Int64((32 * ch + 8 * c_lane) * 2)
                a0, a1, a2, a3 = _ldg_v4(q_row_a + off_b)
                qa0[ch * 2] = a0
                qa2[ch * 2] = a1
                qa0[ch * 2 + 1] = a2
                qa2[ch * 2 + 1] = a3
                if const_expr(num_groups == 4):
                    b0, b1, b2, b3 = _ldg_v4(q_row_b + off_b)
                    qa1[ch * 2] = b0
                    qa3[ch * 2] = b1
                    qa1[ch * 2 + 1] = b2
                    qa3[ch * 2 + 1] = b3
                else:
                    qa1[ch * 2] = Int32(0)
                    qa3[ch * 2] = Int32(0)
                    qa1[ch * 2 + 1] = Int32(0)
                    qa3[ch * 2 + 1] = Int32(0)

            wa = Float32(0.0)
            wb = Float32(0.0)
            if const_expr(num_groups == 4):
                wa = _ldg_f32(
                    w_base
                    + (Int64(row) * Int64(w_stride_row) + Int64(g_lane) * Int64(w_stride_head)) * 4
                )
                wb = _ldg_f32(
                    w_base
                    + (
                        Int64(row) * Int64(w_stride_row)
                        + Int64(g_lane + Int32(8)) * Int64(w_stride_head)
                    )
                    * 4
                )
            else:
                if g_lane < Int32(4):
                    wa = _ldg_f32(
                        w_base
                        + (Int64(row) * Int64(w_stride_row) + Int64(g_lane) * Int64(w_stride_head))
                        * 4
                    )

            ga = g_lane >> 2
            gb = (g_lane + Int32(8)) >> 2
            out_a = out_base + (Int64(ga) * Int64(rows) + Int64(row)) * Int64(out_stride_row) * 4
            out_b = out_base + (Int64(gb) * Int64(rows) + Int64(row)) * Int64(out_stride_row) * 4

            stride_tiles = w_total * Int32(chunk_tiles)
            full_vis_tiles = vis // Int32(8)

            # Contiguous chunk loop: 2-tile software pipelined fast path for interior chunks!
            chunk_base = first_chunk_tile
            while chunk_base < vis_tiles:
                if chunk_base + Int32(chunk_tiles) <= full_vis_tiles:
                    # 100% interior chunk: software-pipelined across all `chunk_tiles` tiles!
                    cur_buf = self._load_tile(
                        chunk_base,
                        vis,
                        bt_row,
                        bt_width,
                        cache_base,
                        page_stride_bytes,
                        reg_stride_bytes,
                        g_lane,
                        c_lane,
                        lane,
                        True,
                    )
                    for ti in cutlass.range_constexpr(chunk_tiles - 1):
                        nxt_buf = self._load_tile(
                            chunk_base + Int32(ti + 1),
                            vis,
                            bt_row,
                            bt_width,
                            cache_base,
                            page_stride_bytes,
                            reg_stride_bytes,
                            g_lane,
                            c_lane,
                            lane,
                            True,
                        )
                        self._mma_and_store_tile(
                            chunk_base + Int32(ti),
                            cur_buf,
                            qa0,
                            qa1,
                            qa2,
                            qa3,
                            wa,
                            wb,
                            vis,
                            num_columns,
                            out_a,
                            out_b,
                            g_lane,
                            c_lane,
                            True,
                        )
                        for r_i in cutlass.range_constexpr(16):
                            cur_buf[r_i] = nxt_buf[r_i]
                    self._mma_and_store_tile(
                        chunk_base + Int32(chunk_tiles - 1),
                        cur_buf,
                        qa0,
                        qa1,
                        qa2,
                        qa3,
                        wa,
                        wb,
                        vis,
                        num_columns,
                        out_a,
                        out_b,
                        g_lane,
                        c_lane,
                        True,
                    )
                else:
                    # Tail chunk containing boundary tile
                    for ti in cutlass.range_constexpr(chunk_tiles):
                        t_idx = chunk_base + Int32(ti)
                        if t_idx < vis_tiles:
                            b_buf = self._load_tile(
                                t_idx,
                                vis,
                                bt_row,
                                bt_width,
                                cache_base,
                                page_stride_bytes,
                                reg_stride_bytes,
                                g_lane,
                                c_lane,
                                lane,
                                False,
                            )
                            self._mma_and_store_tile(
                                t_idx,
                                b_buf,
                                qa0,
                                qa1,
                                qa2,
                                qa3,
                                wa,
                                wb,
                                vis,
                                num_columns,
                                out_a,
                                out_b,
                                g_lane,
                                c_lane,
                                False,
                            )
                chunk_base = chunk_base + stride_tiles

        # Phase 2: Pure OOB `-inf` fill (only when fill_oob=True)
        if const_expr(fill_oob):
            neg_inf = Float32(-float("inf"))
            # Each warp writes 32 floats (128B) per step across [vis_tiles * 8 .. num_columns)
            oob_col0 = vis_tiles * Int32(8)
            col_start = oob_col0 + w_id * Int32(128) + lane * Int32(4)
            col_step = w_total * Int32(128)
            c_pos = col_start
            while c_pos < num_columns:
                if const_expr(self.aligned_out):
                    if c_pos + Int32(3) < num_columns:
                        for gi in cutlass.range_constexpr(num_groups):
                            o_p = (
                                out_base
                                + (
                                    (Int64(gi) * Int64(rows) + Int64(row)) * Int64(out_stride_row)
                                    + Int64(c_pos)
                                )
                                * 4
                            )
                            _stg4f(o_p, neg_inf, neg_inf, neg_inf, neg_inf)
                    else:
                        for k in cutlass.range_constexpr(4):
                            if c_pos + Int32(k) < num_columns:
                                for gi in cutlass.range_constexpr(num_groups):
                                    o_p = (
                                        out_base
                                        + (
                                            (Int64(gi) * Int64(rows) + Int64(row))
                                            * Int64(out_stride_row)
                                            + Int64(c_pos + Int32(k))
                                        )
                                        * 4
                                    )
                                    _stg1f(o_p, neg_inf)
                else:
                    for k in cutlass.range_constexpr(4):
                        if c_pos + Int32(k) < num_columns:
                            for gi in cutlass.range_constexpr(num_groups):
                                o_p = (
                                    out_base
                                    + (
                                        (Int64(gi) * Int64(rows) + Int64(row))
                                        * Int64(out_stride_row)
                                        + Int64(c_pos + Int32(k))
                                    )
                                    * 4
                                )
                                _stg1f(o_p, neg_inf)
                c_pos = c_pos + col_step


Step5CsaIndexDecodeCute.kernel.set_name_prefix(
    Step5CsaIndexDecodeCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class Step5CsaIndexDecodeSmemRingCute:
    """Stage eight BF16 regions per warp in a double-buffered shared-memory ring.

    Each lane copies one 16-byte segment of each half-row pair. XOR swizzling
    keeps adjacent rows in distinct banks for the two K=16 MMAs per vector.
    """

    def __init__(
        self,
        num_groups: int = 4,
        warps: int = 4,
        stages: int = 2,
        tiles_per_stage: int = 1,
        region_size: int = 8,
        fill_oob: bool = False,
        group_verify: bool = False,
    ):
        assert num_groups in (1, 4)
        self.num_groups = num_groups
        self.warps = warps
        self.stages = stages
        self.tiles_per_stage = tiles_per_stage
        self.region_size = region_size
        self.fill_oob = bool(fill_oob)
        self.group_verify = group_verify

    @cute.jit
    def __call__(
        self,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        req_base: Int64,
        out_t: cute.Tensor,
        rows: Int32,
        cpr: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        bt_stride_row: Int32,
        out_stride_row: Int32,
        num_cols: Int32,
        bt_w: Int32,
        pos_elem_bytes: Int32,
        stream: cuda_drv.CUstream,
    ):
        smem_bytes: cutlass.Constexpr = self.warps * self.stages * self.tiles_per_stage * 4096

        @cute.struct
        class S:
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, smem_bytes], 128]

        self.shared_storage = S
        self.kernel(
            q_base,
            w_base,
            cache_base,
            bt_base,
            pos_base,
            req_base,
            Int64(out_t.iterator.toint()),
            rows,
            cpr,
            q_stride_row,
            q_stride_head,
            w_stride_row,
            w_stride_head,
            page_stride_bytes,
            reg_stride_bytes,
            bt_stride_row,
            out_stride_row,
            num_cols,
            bt_w,
            pos_elem_bytes,
        ).launch(grid=[rows, cpr, 1], block=[self.warps * 32, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        req_base: Int64,
        out_base: Int64,
        rows: Int32,
        cpr: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        bt_stride_row: Int32,
        out_stride_row: Int32,
        num_cols: Int32,
        bt_w: Int32,
        pos_elem_bytes: Int32,
    ):
        row, cta_n, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        g_lane = lane >> 2
        c_lane = lane & Int32(3)
        r2 = lane >> 4
        k16 = lane & Int32(15)
        k_swz_in = k16 ^ (r2 << 2)
        off_src_lo = Int64(r2) * reg_stride_bytes + Int64(k16 * Int32(16))
        off_src_hi = Int64(r2 + Int32(2)) * reg_stride_bytes + Int64(k16 * Int32(16))
        off_dst = r2 * Int32(512) + k_swz_in * Int32(16)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tps: cutlass.Constexpr = self.tiles_per_stage
        stage_bytes: cutlass.Constexpr = tps * 4096
        warp_smem = Int32(storage.buf.data_ptr().toint()) + warp * Int32(self.stages * stage_bytes)

        w_id = cta_n * Int32(self.warps) + warp
        w_total = cpr * Int32(self.warps)
        # Four verify tokens share the same block table. Compute through the
        # last visible region and let TopK cap visibility at each token's position.
        verify_rows: cutlass.Constexpr = 4 if self.group_verify else 1
        first = row * Int32(verify_rows)
        vis = Int32(0)
        if pos_elem_bytes == Int32(8):
            p64 = _ldg_i64(pos_base + Int64(first) * 8)
            for k in cutlass.range_constexpr(1, verify_rows):
                p64 = cutlass.max(p64, _ldg_i64(pos_base + Int64(first + k) * 8))
            vis_64 = cutlass.min(
                cutlass.max(p64, Int64(0)) // Int64(self.region_size), Int64(num_cols)
            )
            vis = Int32(vis_64)
        else:
            p32 = _ldg_u32(pos_base + Int64(first) * 4)
            for k in cutlass.range_constexpr(1, verify_rows):
                p32 = cutlass.max(p32, _ldg_u32(pos_base + Int64(first + k) * 4))
            vis = cutlass.min(cutlass.max(p32, Int32(0)) // Int32(self.region_size), num_cols)

        req = Int64(_ldg_u32(req_base + Int64(first) * 4))
        bt_row = bt_base + req * Int64(bt_stride_row) * 4

        qa0 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
        qa1 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
        qa2 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
        qa3 = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)
        ng: cutlass.Constexpr = self.num_groups
        ha = cutlass.min(g_lane, Int32(3)) if const_expr(ng == 1) else g_lane
        q_row_a = q_base + (Int64(row) * Int64(q_stride_row) + Int64(ha) * Int64(q_stride_head)) * 2
        q_row_b = (
            q_base
            + (Int64(row) * Int64(q_stride_row) + Int64(g_lane + Int32(8)) * Int64(q_stride_head))
            * 2
        )
        for ch in cutlass.range_constexpr(8):
            # Each vector supplies two K=16 MMA instructions, with the same K order as the keys.
            off_b = Int64((32 * ch + 8 * c_lane) * 2)
            a0, a1, a2, a3 = _ldg_v4(q_row_a + off_b)
            qa0[ch * 2] = a0
            qa2[ch * 2] = a1
            qa0[ch * 2 + 1] = a2
            qa2[ch * 2 + 1] = a3
            if const_expr(ng == 4):
                b0, b1, b2, b3 = _ldg_v4(q_row_b + off_b)
                qa1[ch * 2] = b0
                qa3[ch * 2] = b1
                qa1[ch * 2 + 1] = b2
                qa3[ch * 2 + 1] = b3
            else:
                qa1[ch * 2] = Int32(0)
                qa3[ch * 2] = Int32(0)
                qa1[ch * 2 + 1] = Int32(0)
                qa3[ch * 2 + 1] = Int32(0)

        wa = _ldg_f32(
            w_base + (Int64(row) * Int64(w_stride_row) + Int64(ha) * Int64(w_stride_head)) * 4
        )
        wb = (
            _ldg_f32(
                w_base
                + (
                    Int64(row) * Int64(w_stride_row)
                    + Int64(g_lane + Int32(8)) * Int64(w_stride_head)
                )
                * 4
            )
            if const_expr(ng == 4)
            else Float32(0.0)
        )
        ga = g_lane >> 2
        gb = (g_lane + Int32(8)) >> 2
        if const_expr(self.group_verify):
            out_a = out_base + Int64(first + ga) * Int64(out_stride_row) * 4
            out_b = out_base + Int64(first + gb) * Int64(out_stride_row) * 4
        else:
            out_a = out_base + (Int64(ga) * Int64(rows) + Int64(row)) * Int64(out_stride_row) * 4
            out_b = out_base + (Int64(gb) * Int64(rows) + Int64(row)) * Int64(out_stride_row) * 4

        # Full super-tiles of `tps * 8` visible columns (all 8*tps columns < vis)
        n_super = vis // Int32(tps * 8)
        super_per_w = (n_super + w_total - Int32(1)) // w_total
        s_start = w_id * super_per_w
        s_end = cutlass.min(s_start + super_per_w, n_super)
        n_my = s_end - s_start
        stages: cutlass.Constexpr = self.stages
        zero = Float32(0.0)
        odd_xor = (g_lane & Int32(1)) << 2

        if n_my > Int32(0):
            pg_base_idx = Int32(-100)
            pg_cache = Int32(-1)
            issued = Int32(0)
            for si in cutlass.range_constexpr(stages - 1):
                if Int32(si) < n_my:
                    t0 = (s_start + Int32(si)) * Int32(tps)
                    p0 = t0 * Int32(2)
                    blk = p0 & Int32(-32)
                    if blk != pg_base_idx:
                        pg_base_idx = blk
                        pg_cache = Int32(-1)
                        if blk + lane < bt_w:
                            pg_cache = _ldg_u32(bt_row + Int64(blk + lane) * 4)
                    st_saddr = warp_smem + Int32(si * stage_bytes)
                    for ti in cutlass.range_constexpr(tps):
                        pp = (p0 + Int32(ti * 2)) - pg_base_idx
                        pg0 = cute.arch.shuffle_sync(pg_cache, pp)
                        pg1 = cute.arch.shuffle_sync(pg_cache, pp + Int32(1))
                        nb0 = Int32(cutlass.select_(pg0 >= Int32(0), Int32(16), Int32(0)))
                        nb1 = Int32(cutlass.select_(pg1 >= Int32(0), Int32(16), Int32(0)))
                        pa0 = cache_base + Int64(cutlass.max(pg0, Int32(0))) * page_stride_bytes
                        pa1 = cache_base + Int64(cutlass.max(pg1, Int32(0))) * page_stride_bytes
                        sa = st_saddr + Int32(ti * 4096)
                        for part in cutlass.range_constexpr(2):
                            dst = sa + off_dst + Int32(part * 256)
                            src_lo = off_src_lo + Int64(part * 256)
                            src_hi = off_src_hi + Int64(part * 256)
                            _cp16z_cg(dst, pa0 + src_lo, nb0)
                            _cp16z_cg(dst + Int32(1024), pa0 + src_hi, nb0)
                            _cp16z_cg(dst + Int32(2048), pa1 + src_lo, nb1)
                            _cp16z_cg(dst + Int32(3072), pa1 + src_hi, nb1)
                    _cp_commit()
                    issued = issued + Int32(1)

            rd_st = Int32(0)
            wr_st = issued % Int32(stages)
            for idx in cutlass.range(0, n_my, 1, unroll=1):
                if idx + Int32(stages - 1) < n_my:
                    t0 = (s_start + idx + Int32(stages - 1)) * Int32(tps)
                    p0 = t0 * Int32(2)
                    blk = p0 & Int32(-32)
                    if blk != pg_base_idx:
                        pg_base_idx = blk
                        pg_cache = Int32(-1)
                        if blk + lane < bt_w:
                            pg_cache = _ldg_u32(bt_row + Int64(blk + lane) * 4)
                    st_saddr = warp_smem + wr_st * Int32(stage_bytes)
                    for ti in cutlass.range_constexpr(tps):
                        pp = (p0 + Int32(ti * 2)) - pg_base_idx
                        pg0 = cute.arch.shuffle_sync(pg_cache, pp)
                        pg1 = cute.arch.shuffle_sync(pg_cache, pp + Int32(1))
                        nb0 = Int32(cutlass.select_(pg0 >= Int32(0), Int32(16), Int32(0)))
                        nb1 = Int32(cutlass.select_(pg1 >= Int32(0), Int32(16), Int32(0)))
                        pa0 = cache_base + Int64(cutlass.max(pg0, Int32(0))) * page_stride_bytes
                        pa1 = cache_base + Int64(cutlass.max(pg1, Int32(0))) * page_stride_bytes
                        sa = st_saddr + Int32(ti * 4096)
                        for part in cutlass.range_constexpr(2):
                            dst = sa + off_dst + Int32(part * 256)
                            src_lo = off_src_lo + Int64(part * 256)
                            src_hi = off_src_hi + Int64(part * 256)
                            _cp16z_cg(dst, pa0 + src_lo, nb0)
                            _cp16z_cg(dst + Int32(1024), pa0 + src_hi, nb0)
                            _cp16z_cg(dst + Int32(2048), pa1 + src_lo, nb1)
                            _cp16z_cg(dst + Int32(3072), pa1 + src_hi, nb1)
                    _cp_commit()
                    wr_st = (wr_st + Int32(1)) % Int32(stages)
                    _cp_wait_n(stages - 1)
                else:
                    _cp_wait_n(0)
                cute.arch.sync_warp()

                for ti in cutlass.range_constexpr(tps):
                    s_cur = (
                        warp_smem
                        + rd_st * Int32(stage_bytes)
                        + Int32(ti * 4096)
                        + g_lane * Int32(512)
                    )
                    d0, d1, d2, d3 = zero, zero, zero, zero
                    for ch in cutlass.range_constexpr(8):
                        k_swz = (Int32(ch * 4) + c_lane) ^ odd_xor
                        w0, w1, w2, w3 = _lds_v4(s_cur + k_swz * Int32(16))
                        d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                            qa0[ch * 2],
                            qa1[ch * 2],
                            qa2[ch * 2],
                            qa3[ch * 2],
                            w0,
                            w1,
                            d0,
                            d1,
                            d2,
                            d3,
                        )
                        d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                            qa0[ch * 2 + 1],
                            qa1[ch * 2 + 1],
                            qa2[ch * 2 + 1],
                            qa3[ch * 2 + 1],
                            w2,
                            w3,
                            d0,
                            d1,
                            d2,
                            d3,
                        )
                    s0 = cutlass.max(d0, zero) * wa
                    s1 = cutlass.max(d1, zero) * wa
                    s2 = cutlass.max(d2, zero) * wb
                    s3 = cutlass.max(d3, zero) * wb
                    for off in (4, 8):
                        s0 = s0 + cute.arch.shuffle_sync_bfly(s0, off)
                        s1 = s1 + cute.arch.shuffle_sync_bfly(s1, off)
                        s2 = s2 + cute.arch.shuffle_sync_bfly(s2, off)
                        s3 = s3 + cute.arch.shuffle_sync_bfly(s3, off)
                    s0, s1 = _canon_zero(s0), _canon_zero(s1)
                    s2, s3 = _canon_zero(s2), _canon_zero(s3)
                    if (g_lane & Int32(3)) == Int32(0):
                        col = ((s_start + idx) * Int32(tps) + Int32(ti)) * Int32(
                            8
                        ) + c_lane * Int32(2)
                        if const_expr(ng == 4):
                            _stg2f_cs(out_a + Int64(col) * 4, s0, s1)
                            _stg2f_cs(out_b + Int64(col) * 4, s2, s3)
                        else:
                            if g_lane == Int32(0):
                                _stg2f_cs(out_a + Int64(col) * 4, s0, s1)
                rd_st = (rd_st + Int32(1)) % Int32(stages)

        # Tail visible columns `[n_super * tps * 8 .. vis)` handled by warp 0 (`w_id == 0`)
        tail_col0 = n_super * Int32(tps * 8)
        if (w_id == Int32(0)) & (tail_col0 < vis):
            n_tail_tiles = (vis - tail_col0 + Int32(7)) // Int32(8)
            for tt_i in cutlass.range(0, n_tail_tiles, 1, unroll=1):
                tile = n_super * Int32(tps) + tt_i
                lp0 = tile * Int32(2)
                pg0 = Int32(-1)
                pg1 = Int32(-1)
                if (lp0 < bt_w) & (lp0 * Int32(4) < vis):
                    pg0 = _ldg_u32(bt_row + Int64(lp0) * 4)
                if (lp0 + Int32(1) < bt_w) & ((lp0 + Int32(1)) * Int32(4) < vis):
                    pg1 = _ldg_u32(bt_row + Int64(lp0 + Int32(1)) * 4)
                nb0 = Int32(cutlass.select_(pg0 >= Int32(0), Int32(16), Int32(0)))
                nb1 = Int32(cutlass.select_(pg1 >= Int32(0), Int32(16), Int32(0)))
                pa0 = cache_base + Int64(cutlass.max(pg0, Int32(0))) * page_stride_bytes
                pa1 = cache_base + Int64(cutlass.max(pg1, Int32(0))) * page_stride_bytes
                sa = warp_smem
                for part in cutlass.range_constexpr(2):
                    dst = sa + off_dst + Int32(part * 256)
                    src_lo = off_src_lo + Int64(part * 256)
                    src_hi = off_src_hi + Int64(part * 256)
                    _cp16z_cg(dst, pa0 + src_lo, nb0)
                    _cp16z_cg(dst + Int32(1024), pa0 + src_hi, nb0)
                    _cp16z_cg(dst + Int32(2048), pa1 + src_lo, nb1)
                    _cp16z_cg(dst + Int32(3072), pa1 + src_hi, nb1)
                _cp_commit()
                _cp_wait_n(0)
                cute.arch.sync_warp()

                s_cur = sa + g_lane * Int32(512)
                d0, d1, d2, d3 = zero, zero, zero, zero
                for ch in cutlass.range_constexpr(8):
                    k_swz = (Int32(ch * 4) + c_lane) ^ odd_xor
                    w0, w1, w2, w3 = _lds_v4(s_cur + k_swz * Int32(16))
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                        qa0[ch * 2], qa1[ch * 2], qa2[ch * 2], qa3[ch * 2], w0, w1, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                        qa0[ch * 2 + 1],
                        qa1[ch * 2 + 1],
                        qa2[ch * 2 + 1],
                        qa3[ch * 2 + 1],
                        w2,
                        w3,
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                s0 = cutlass.max(d0, zero) * wa
                s1 = cutlass.max(d1, zero) * wa
                s2 = cutlass.max(d2, zero) * wb
                s3 = cutlass.max(d3, zero) * wb
                for off in (4, 8):
                    s0 = s0 + cute.arch.shuffle_sync_bfly(s0, off)
                    s1 = s1 + cute.arch.shuffle_sync_bfly(s1, off)
                    s2 = s2 + cute.arch.shuffle_sync_bfly(s2, off)
                    s3 = s3 + cute.arch.shuffle_sync_bfly(s3, off)
                s0, s1 = _canon_zero(s0), _canon_zero(s1)
                s2, s3 = _canon_zero(s2), _canon_zero(s3)
                if (g_lane & Int32(3)) == Int32(0):
                    col = tile * Int32(8) + c_lane * Int32(2)
                    if const_expr(ng == 4):
                        if col < vis:
                            _stg1f(out_a + Int64(col) * 4, s0)
                            _stg1f(out_b + Int64(col) * 4, s2)
                        if col + Int32(1) < vis:
                            _stg1f(out_a + Int64(col + Int32(1)) * 4, s1)
                            _stg1f(out_b + Int64(col + Int32(1)) * 4, s3)
                    else:
                        if g_lane == Int32(0):
                            if col < vis:
                                _stg1f(out_a + Int64(col) * 4, s0)
                            if col + Int32(1) < vis:
                                _stg1f(out_a + Int64(col + Int32(1)) * 4, s1)

        # Optional `-inf` fill for OOB columns `[vis .. num_cols)` distributed across all warps!
        if const_expr(self.fill_oob):
            if vis < num_cols:
                neg_inf = Float32(-float("inf"))
                n_oob = num_cols - vis
                tot_thr = w_total * Int32(32)
                tid_global = w_id * Int32(32) + lane
                ci = tid_global
                while ci < n_oob:
                    col = vis + ci
                    for gi in cutlass.range_constexpr(ng):
                        g_out = (
                            out_base
                            + (Int64(gi) * Int64(rows) + Int64(row)) * Int64(out_stride_row) * 4
                        )
                        _stg1f(g_out + Int64(col) * 4, neg_inf)
                    ci = ci + tot_thr


Step5CsaIndexDecodeSmemRingCute.kernel.set_name_prefix(
    Step5CsaIndexDecodeSmemRingCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Kernel 1B: Blackwell tcgen05 BF16 UMMA Prefill Scorer (Shared 1-Row Table)
# ==============================================================================

_PF_HEADS = 4
_PF_DIM = 256
_PF_QROWS = 32
_PF_BN = _PF_QROWS * _PF_HEADS
_PF_BM = 128
_PF_STAGES = 2
_PF_EPI_WARPS = 8
_PF_MMA_WARP = 8
_PF_LOAD_WARP0 = 9
_PF_LOAD_WARPS = 8
_PF_THREADS = 32 * (_PF_EPI_WARPS + 1 + _PF_LOAD_WARPS)
_PF_LOAD_THREADS = 32 * _PF_LOAD_WARPS
_PF_EPI_COLS = 64
_PF_EPI_ROWS = 8
_PF_OUT_BUFS = _PF_QROWS // (2 * _PF_EPI_ROWS)


class Step5CsaIndexPrefillCute:
    """Compute BF16 region scores in a 128 x 128 x 256 tcgen05 tile.

    Each CTA holds two 64 KiB summary stages and one stationary 64 KiB
    query tile. Eight epilogue warps reduce four heads and store FP32 scores
    in 32 x 8 TMA boxes or apply the causal mask on boundary tiles.
    """

    def __init__(
        self,
        num_groups: int = 4,
        rpb: int = 4,
        region_size: int = 8,
        fill_oob: bool = False,
        use_tma: bool = True,
    ):
        assert num_groups in (1, 4)
        assert _PF_BM % rpb == 0 and (_PF_BM // rpb) <= 32
        self.num_groups = num_groups
        self.rpb = rpb
        self.region_size = region_size
        self.pages_per_tile = _PF_BM // rpb  # 32 for rpb=4
        self.fill_oob = bool(fill_oob)
        self.use_tma = bool(use_tma)

    @cute.jit
    def __call__(
        self,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        out_t: cute.Tensor,
        rows: Int32,
        num_columns: Int32,
        bt_width: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        out_stride_row: Int32,
        pos_elem_bytes: Int32,
        chunk_tiles: Int32,
        num_ctas: Int32,
        stream: cuda_drv.CUstream,
    ):
        out = out_t.iterator

        def make_mma():
            return sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PF_BM, _PF_BN),
                tcgen05.OperandSource.SMEM,
            )

        mma, mma_acc = make_mma(), make_mma()
        a_layout = sm100_utils.make_smem_layout_a(mma, (_PF_BM, _PF_BN, _PF_DIM), BF16, _PF_STAGES)
        b_layout = sm100_utils.make_smem_layout_b(mma, (_PF_BM, _PF_BN, _PF_DIM), BF16, 1)

        out_smem_elems = 32 * _PF_EPI_ROWS * _PF_OUT_BUFS * _PF_EPI_WARPS if self.use_tma else 32

        @cute.struct
        class SharedStorage:
            k_full: cute.struct.MemRange[Int64, _PF_STAGES]
            k_empty: cute.struct.MemRange[Int64, _PF_STAGES]
            q_full: cute.struct.MemRange[Int64, 1]
            q_empty: cute.struct.MemRange[Int64, 1]
            acc_full: cute.struct.MemRange[Int64, 2]
            acc_empty: cute.struct.MemRange[Int64, 2]
            tmem_holding: Int32
            vis: cute.struct.MemRange[Int32, _PF_QROWS]
            sW: cute.struct.Align[cute.struct.MemRange[Float32, _PF_BN], 128]
            sA: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(a_layout)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(b_layout)], 1024]
            sOut: cute.struct.Align[cute.struct.MemRange[Float32, out_smem_elems], 1024]

        total_out_rows = Int32(self.num_groups) * rows
        tma_stride = out_stride_row if const_expr(self.use_tma) else Int32(32)
        tma_cols = num_columns if const_expr(self.use_tma) else Int32(32)
        m_out = cute.make_tensor(
            out, cute.make_layout((tma_cols, total_out_rows), stride=(1, tma_stride))
        )
        tma_atom_out, tma_out = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            m_out,
            cute.make_layout((32, _PF_EPI_ROWS), stride=(1, 32)),
            (32, _PF_EPI_ROWS),
        )

        self.shared_storage = SharedStorage
        self.kernel(
            mma,
            mma_acc,
            a_layout,
            b_layout,
            tma_atom_out,
            tma_out,
            q_base,
            w_base,
            cache_base,
            bt_base,
            pos_base,
            out.toint(),
            rows,
            num_columns,
            bt_width,
            q_stride_row,
            q_stride_head,
            w_stride_row,
            w_stride_head,
            page_stride_bytes,
            reg_stride_bytes,
            out_stride_row,
            pos_elem_bytes,
            chunk_tiles,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[_PF_THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _item_geom(
        self, item: Int32, nrt: Int32, rows: Int32, num_columns: Int32, chunk_cols: Int32
    ):
        """Decode persistent item index -> (group, row0, rows_in, c0, c1)."""
        ng: cutlass.Constexpr = self.num_groups
        items_per_chunk = nrt * Int32(ng)
        ch = item // items_per_chunk
        rem = item - ch * items_per_chunk
        g = rem // nrt
        rt = rem - g * nrt
        row0 = rt * Int32(_PF_QROWS)
        rows_in = cutlass.min(rows - row0, Int32(_PF_QROWS))
        c0 = ch * chunk_cols
        c1 = cutlass.min(c0 + chunk_cols, num_columns)
        return g, row0, rows_in, c0, c1

    @cute.jit
    def _tile_vis_bounds(
        self,
        pos_base: Int64,
        pos_elem_bytes: Int32,
        row0: Int32,
        rows_in: Int32,
        num_columns: Int32,
        lane: Int32,
    ):
        """Return warp-uniform (min_vis, max_vis) across the tile's `rows_in` query rows."""
        vmax = Int32(0)
        vmin = num_columns
        for half in cutlass.range_constexpr(_PF_QROWS // 32):
            j = lane + Int32(32 * half)
            if j < rows_in:
                vc = Int32(0)
                if pos_elem_bytes == Int32(8):
                    p64 = _ldg_i64(pos_base + Int64(row0 + j) * 8)
                    vc = Int32(
                        cutlass.min(
                            cutlass.max(p64, Int64(0)) // Int64(self.region_size),
                            Int64(num_columns),
                        )
                    )
                else:
                    p32 = _ldg_u32(pos_base + Int64(row0 + j) * 4)
                    vc = cutlass.min(
                        cutlass.max(p32, Int32(0)) // Int32(self.region_size), num_columns
                    )
                vmax = cutlass.max(vmax, vc)
                vmin = cutlass.min(vmin, vc)
        vmax = cute.arch.warp_redux_sync(vmax, "max")
        vmin = cute.arch.warp_redux_sync(vmin, "min")
        return vmin, vmax

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        mma_acc: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        tma_atom_out: cute.CopyAtom,
        tma_out: cute.Tensor,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        out_base: Int64,
        rows: Int32,
        num_columns: Int32,
        bt_width: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        out_stride_row: Int32,
        pos_elem_bytes: Int32,
        chunk_tiles: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma.set(tcgen05.Field.ACCUMULATE, False)
        mma_acc.set(tcgen05.Field.ACCUMULATE, True)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        k_full = storage.k_full.data_ptr()
        k_empty = storage.k_empty.data_ptr()
        q_full = storage.q_full.data_ptr()
        q_empty = storage.q_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()

        if tidx == Int32(0):
            for i in cutlass.range_constexpr(_PF_STAGES):
                cute.arch.mbarrier_init(k_full + i, _PF_LOAD_THREADS)
                cute.arch.mbarrier_init(k_empty + i, 1)
            cute.arch.mbarrier_init(q_full, _PF_LOAD_THREADS)
            cute.arch.mbarrier_init(q_empty, 1 + 32 * _PF_EPI_WARPS)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 32 * _PF_EPI_WARPS)
        cute.arch.mbarrier_init_fence()

        tmem_users = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (_PF_EPI_WARPS + 1))
        if warp_idx == Int32(_PF_MMA_WARP):
            cute.arch.alloc_tmem(2 * _PF_BN, storage.tmem_holding.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        thr = mma.get_slice(0)
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sW = cute.make_tensor(storage.sW.data_ptr(), cute.make_layout((_PF_BN,)))
        sW_raw = Int32(storage.sW.data_ptr().toint())
        sVis = cute.make_tensor(storage.vis.data_ptr(), cute.make_layout((_PF_QROWS,)))

        # Compute global max visible column across all rows to bound active chunks when fill_oob=False
        vmax_all = Int32(0)
        for i in cutlass.range(tidx, rows, _PF_THREADS, unroll=4):
            vi = Int32(0)
            if pos_elem_bytes == Int32(8):
                p64 = _ldg_i64(pos_base + Int64(i) * 8)
                vi = Int32(
                    cutlass.min(
                        cutlass.max(p64, Int64(0)) // Int64(self.region_size), Int64(num_columns)
                    )
                )
            else:
                p32 = _ldg_u32(pos_base + Int64(i) * 4)
                vi = cutlass.min(cutlass.max(p32, Int32(0)) // Int32(self.region_size), num_columns)
            vmax_all = cutlass.max(vmax_all, vi)
        vmax_all = cute.arch.warp_redux_sync(vmax_all, "max")
        if lane == Int32(0):
            sVis[warp_idx] = vmax_all
        cute.arch.sync_threads()
        vmax_all = Int32(0)
        if lane < Int32(_PF_THREADS // 32):
            vmax_all = sVis[lane]
        vmax_all = cute.arch.warp_redux_sync(vmax_all, "max")
        active_cols = (
            num_columns if const_expr(self.fill_oob) else cutlass.min(num_columns, vmax_all)
        )
        cute.arch.sync_threads()

        chunk_cols = chunk_tiles * Int32(_PF_BM)
        nrt = (rows + Int32(_PF_QROWS - 1)) // Int32(_PF_QROWS)
        nch = (active_cols + chunk_cols - Int32(1)) // chunk_cols
        items = nrt * Int32(self.num_groups) * nch

        if warp_idx >= Int32(_PF_LOAD_WARP0):
            self._load_role(
                tidx - Int32(32 * _PF_LOAD_WARP0),
                lane,
                bid,
                nctas,
                items,
                nrt,
                chunk_cols,
                Int32(storage.sA.data_ptr().toint()),
                Int32(storage.sB.data_ptr().toint()),
                sW,
                q_base,
                w_base,
                cache_base,
                bt_base,
                pos_base,
                rows,
                num_columns,
                bt_width,
                q_stride_row,
                q_stride_head,
                w_stride_row,
                w_stride_head,
                page_stride_bytes,
                reg_stride_bytes,
                pos_elem_bytes,
                k_full,
                k_empty,
                q_full,
                q_empty,
            )
        elif warp_idx == Int32(_PF_MMA_WARP):
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding.ptr)
            self._mma_role(
                mma,
                mma_acc,
                thr,
                sA,
                sB,
                tmem_ptr,
                lane,
                bid,
                nctas,
                items,
                nrt,
                chunk_cols,
                pos_base,
                pos_elem_bytes,
                rows,
                num_columns,
                k_full,
                k_empty,
                q_full,
                q_empty,
                acc_full,
                acc_empty,
            )
            tmem_users.arrive_and_wait()
            cute.arch.dealloc_tmem(tmem_ptr, 2 * _PF_BN)
        else:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding.ptr)
            self._epilogue_role(
                thr,
                tmem_ptr,
                tma_atom_out,
                tma_out,
                storage.sOut.data_ptr(),
                sW_raw,
                sVis,
                tidx,
                lane,
                bid,
                nctas,
                items,
                nrt,
                chunk_cols,
                pos_base,
                pos_elem_bytes,
                out_base,
                rows,
                num_columns,
                out_stride_row,
                q_full,
                q_empty,
                acc_full,
                acc_empty,
            )
            tmem_users.arrive_and_wait()

    @cute.jit
    def _load_role(
        self,
        lt: Int32,
        lane: Int32,
        bid: Int32,
        nctas: Int32,
        items: Int32,
        nrt: Int32,
        chunk_cols: Int32,
        sA_raw: Int32,
        sB_raw: Int32,
        sW,
        q_base: Int64,
        w_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        rows: Int32,
        num_columns: Int32,
        bt_width: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        w_stride_row: Int32,
        w_stride_head: Int32,
        page_stride_bytes: Int64,
        reg_stride_bytes: Int64,
        pos_elem_bytes: Int32,
        k_full,
        k_empty,
        q_full,
        q_empty,
    ):
        rpb: cutlass.Constexpr = self.rpb
        pages_per_tile: cutlass.Constexpr = self.pages_per_tile
        chunk = lt & Int32(31)
        r_in_grp = lt >> 5  # 0..7
        k_block = chunk >> 3  # Four 128-byte sectors per BF16 row
        c8 = chunk & Int32(7)  # 0..7
        swz_c = c8 ^ r_in_grp  # Constant across all it!

        ring = Int32(0)
        ring_phase = Int32(1)
        q_phase = Int32(1)

        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - Int32(1)) // nctas

        for li in cutlass.range(0, nmine, 1, unroll=1):
            g, row0, rows_in, c0, c1 = self._item_geom(
                bid + li * nctas, nrt, rows, num_columns, chunk_cols
            )
            _, vmax = self._tile_vis_bounds(
                pos_base, pos_elem_bytes, row0, rows_in, num_columns, lane
            )
            hi = cutlass.min(vmax, c1)
            ntiles = Int32(0)
            if hi > c0:
                ntiles = (hi - c0 + Int32(_PF_BM - 1)) // Int32(_PF_BM)

            if ntiles > Int32(0):
                cute.arch.mbarrier_wait(q_empty, q_phase)
                q_phase = q_phase ^ Int32(1)

                if lt < Int32(_PF_BN):
                    idx = lt
                    qr = idx // Int32(_PF_HEADS)
                    qh = idx - qr * Int32(_PF_HEADS)
                    wv = Float32(0.0)
                    if qr < rows_in:
                        wv = _ldg_f32(
                            w_base
                            + (
                                Int64(row0 + qr) * Int64(w_stride_row)
                                + Int64(g * Int32(_PF_HEADS) + qh) * Int64(w_stride_head)
                            )
                            * 4
                        )
                    sW[idx] = wv

                sB_base = sB_raw + k_block * Int32(_PF_BN * 128) + swz_c * Int32(16)
                for it in cutlass.range_constexpr(_PF_BN // 8):
                    n = Int32(it * 8) + r_in_grp
                    qr = n >> 2
                    qh = n & Int32(3)
                    dst_b = sB_base + n * Int32(128)
                    if qr < rows_in:
                        src_q = (
                            q_base
                            + (
                                Int64(row0 + qr) * Int64(q_stride_row)
                                + Int64(g * Int32(_PF_HEADS) + qh) * Int64(q_stride_head)
                                + Int64(chunk * Int32(8))
                            )
                            * 2
                        )
                        _cp16_cg(dst_b, src_q)
                    else:
                        _cp16z_cg(dst_b, q_base, Int32(0))
                cute.arch.cp_async_mbarrier_arrive_noinc(q_full)

                for j in cutlass.range(0, ntiles, 1, unroll=1):
                    b0 = c0 + j * Int32(_PF_BM)
                    lp0 = b0 // Int32(rpb)
                    pg_lane = Int32(-1)
                    if lane < Int32(pages_per_tile):
                        lp_l = lp0 + lane
                        if (lp_l < bt_width) & (b0 + lane * Int32(rpb) < hi):
                            pg_lane = _ldg_u32(bt_base + Int64(lp_l) * 4)

                    cute.arch.mbarrier_wait(k_empty + ring, ring_phase)
                    s_stage = (
                        sA_raw
                        + ring * Int32(_PF_BM * _PF_DIM * 2)
                        + k_block * Int32(_PF_BM * 128)
                        + swz_c * Int32(16)
                    )
                    full = b0 + Int32(_PF_BM) <= hi

                    for it in cutlass.range_constexpr(_PF_BM // 8):
                        m = Int32(it * 8) + r_in_grp
                        p_rel = m // Int32(rpb)
                        in_p = m - p_rel * Int32(rpb)
                        pg = cute.arch.shuffle_sync(pg_lane, p_rel)
                        dst_a = s_stage + m * Int32(128)
                        src_a = (
                            cache_base
                            + Int64(cutlass.max(pg, Int32(0))) * page_stride_bytes
                            + Int64(in_p) * reg_stride_bytes
                            + Int64(chunk * Int32(16))
                        )
                        if full & (pg >= Int32(0)):
                            _cp16_cg(dst_a, src_a)
                        else:
                            ok = (b0 + m < hi) & (pg >= Int32(0))
                            nb = Int32(cutlass.select_(ok, Int32(16), Int32(0)))
                            _cp16z_cg(dst_a, src_a, nb)
                    cute.arch.cp_async_mbarrier_arrive_noinc(k_full + ring)

                    ring = ring + Int32(1)
                    if ring == Int32(_PF_STAGES):
                        ring = Int32(0)
                        ring_phase = ring_phase ^ Int32(1)

        for _ in cutlass.range_constexpr(_PF_STAGES):
            cute.arch.mbarrier_wait(k_empty + ring, ring_phase)
            ring = ring + Int32(1)
            if ring == Int32(_PF_STAGES):
                ring = Int32(0)
                ring_phase = ring_phase ^ Int32(1)

    @cute.jit
    def _mma_role(
        self,
        mma: cute.TiledMma,
        mma_acc: cute.TiledMma,
        thr,
        sA,
        sB,
        tmem_ptr,
        lane: Int32,
        bid: Int32,
        nctas: Int32,
        items: Int32,
        nrt: Int32,
        chunk_cols: Int32,
        pos_base: Int64,
        pos_elem_bytes: Int32,
        rows: Int32,
        num_columns: Int32,
        k_full,
        k_empty,
        q_full,
        q_empty,
        acc_full,
        acc_empty,
    ):
        tCrA = thr.make_fragment_A(sA)
        tCrB = thr.make_fragment_B(sB)
        tAcc_f = thr.make_fragment_C(thr.partition_shape_C((_PF_BM, _PF_BN)))

        ring = Int32(0)
        ring_phase = Int32(0)
        q_phase = Int32(0)
        t = Int32(0)

        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - Int32(1)) // nctas

        for li in cutlass.range(0, nmine, 1, unroll=1):
            _, row0, rows_in, c0, c1 = self._item_geom(
                bid + li * nctas, nrt, rows, num_columns, chunk_cols
            )
            _, vmax = self._tile_vis_bounds(
                pos_base, pos_elem_bytes, row0, rows_in, num_columns, lane
            )
            hi = cutlass.min(vmax, c1)
            ntiles = Int32(0)
            if hi > c0:
                ntiles = (hi - c0 + Int32(_PF_BM - 1)) // Int32(_PF_BM)

            if ntiles > Int32(0):
                cute.arch.mbarrier_wait(q_full, q_phase)
                q_phase = q_phase ^ Int32(1)
                for _ in cutlass.range(0, ntiles, 1, unroll=1):
                    ab = t & Int32(1)
                    cute.arch.mbarrier_wait(k_full + ring, ring_phase)
                    cute.arch.mbarrier_wait(acc_empty + ab, ((t >> 1) & Int32(1)) ^ Int32(1))
                    _tcgen05_fence_after()
                    tAcc = cute.make_tensor(tmem_ptr + ab * Int32(_PF_BN), tAcc_f.layout)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        if const_expr(kb == 0):
                            cute.gemm(
                                mma, tAcc, tCrA[None, None, kb, ring], tCrB[None, None, kb, 0], tAcc
                            )
                        else:
                            cute.gemm(
                                mma_acc,
                                tAcc,
                                tCrA[None, None, kb, ring],
                                tCrB[None, None, kb, 0],
                                tAcc,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(k_empty + ring)
                        tcgen05.commit(acc_full + ab)
                    ring = ring + Int32(1)
                    if ring == Int32(_PF_STAGES):
                        ring = Int32(0)
                        ring_phase = ring_phase ^ Int32(1)
                    t = t + Int32(1)
                with cute.arch.elect_one():
                    tcgen05.commit(q_empty)

    @cute.jit
    def _epilogue_role(
        self,
        thr,
        tmem_ptr,
        tma_atom_out: cute.CopyAtom,
        tma_out: cute.Tensor,
        out_smem: cute.Pointer,
        sW_raw: Int32,
        sVis,
        tidx: Int32,
        lane: Int32,
        bid: Int32,
        nctas: Int32,
        items: Int32,
        nrt: Int32,
        chunk_cols: Int32,
        pos_base: Int64,
        pos_elem_bytes: Int32,
        out_base: Int64,
        rows: Int32,
        num_columns: Int32,
        out_stride_row: Int32,
        q_full,
        q_empty,
        acc_full,
        acc_empty,
    ):
        fill_oob: cutlass.Constexpr = self.fill_oob
        epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * _PF_EPI_WARPS)
        tAcc_f = thr.make_fragment_C(thr.partition_shape_C((_PF_BM, _PF_BN)))
        half = tidx >> 7  # Each warp group handles 16 rows.
        warp = tidx >> 5
        zero = Float32(0.0)
        neg_inf = Float32(-float("inf"))

        tAcc0 = cute.make_tensor(tmem_ptr, tAcc_f.layout)
        tAcc_c = cute.make_tensor(
            tAcc0.iterator, cute.composition(tAcc0.layout, cute.make_layout((_PF_BM, _PF_EPI_COLS)))
        )
        cAcc = cute.make_identity_tensor((_PF_BM, _PF_BN))
        tCcAcc = thr.partition_C(cAcc)
        tCcAcc_c = cute.make_tensor(
            tCcAcc.iterator,
            cute.composition(tCcAcc.layout, cute.make_layout((_PF_BM, _PF_EPI_COLS))),
        )
        load = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(_PF_EPI_COLS)), Float32
            ),
            tAcc_c,
        )
        thr_load = load.get_slice(tidx & Int32(127))
        tL = thr_load.partition_S(tAcc_c)
        tLc = thr_load.partition_D(tCcAcc_c)
        m = tLc[0][0]  # region offset within 128-region tile (0..127)

        sBox = cute.make_tensor(
            out_smem,
            cute.make_layout(
                (32, _PF_EPI_ROWS, _PF_OUT_BUFS, _PF_EPI_WARPS),
                stride=(1, 32, 32 * _PF_EPI_ROWS, 32 * _PF_EPI_ROWS * _PF_OUT_BUFS),
            ),
        )
        tOsO, tOgO = cpasync.tma_partition(
            tma_atom_out,
            0,
            cute.make_layout(1),
            cute.group_modes(sBox, 0, 2),
            cute.group_modes(cute.flat_divide(tma_out, (32, _PF_EPI_ROWS)), 0, 2),
        )

        t = Int32(0)
        q_phase = Int32(0)
        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - Int32(1)) // nctas

        for li in cutlass.range(0, nmine, 1, unroll=1):
            g, row0, rows_in, c0, c1 = self._item_geom(
                bid + li * nctas, nrt, rows, num_columns, chunk_cols
            )
            vmin, vmax = self._tile_vis_bounds(
                pos_base, pos_elem_bytes, row0, rows_in, num_columns, lane
            )
            hi = cutlass.min(vmax, c1)
            ntiles = Int32(0)
            if hi > c0:
                ntiles = (hi - c0 + Int32(_PF_BM - 1)) // Int32(_PF_BM)

            out_g_row0 = g * rows + row0

            if ntiles > Int32(0):
                cute.arch.mbarrier_wait(q_full, q_phase)
                q_phase = q_phase ^ Int32(1)

                all_interior = (rows_in == Int32(_PF_QROWS)) & (c0 + ntiles * Int32(_PF_BM) <= vmin)
                need_vis = (not all_interior) if const_expr(self.use_tma) else True
                if need_vis:
                    epi_bar.arrive_and_wait()
                    if tidx < Int32(_PF_QROWS):
                        v = Int32(0)
                        if tidx < rows_in:
                            if pos_elem_bytes == Int32(8):
                                p64 = _ldg_i64(pos_base + Int64(row0 + tidx) * 8)
                                v = Int32(
                                    cutlass.min(
                                        cutlass.max(p64, Int64(0)) // Int64(self.region_size),
                                        Int64(num_columns),
                                    )
                                )
                            else:
                                p32 = _ldg_u32(pos_base + Int64(row0 + tidx) * 4)
                                v = cutlass.min(
                                    cutlass.max(p32, Int32(0)) // Int32(self.region_size),
                                    num_columns,
                                )
                        sVis[tidx] = v
                    epi_bar.arrive_and_wait()

                for j in cutlass.range(0, ntiles, 1, unroll=1):
                    ab = t & Int32(1)
                    b0 = c0 + j * Int32(_PF_BM)
                    b = b0 + m
                    cute.arch.mbarrier_wait(acc_full + ab, (t >> 1) & Int32(1))
                    _tcgen05_fence_after()

                    tile_interior = (rows_in == Int32(_PF_QROWS)) & (b0 + Int32(_PF_BM) <= vmin)
                    if const_expr(self.use_tma):
                        if tile_interior:
                            box_b = b >> 5
                            for cc in cutlass.range_constexpr(_PF_BN // (2 * _PF_EPI_COLS)):
                                rv = cute.make_rmem_tensor(tLc.shape, Float32)
                                col0 = half * Int32(_PF_BN // 2) + Int32(cc * _PF_EPI_COLS)
                                cute.copy(
                                    load,
                                    cute.make_tensor(
                                        tL.iterator + ab * Int32(_PF_BN) + col0, tL.layout
                                    ),
                                    rv,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if const_expr(cc == _PF_BN // (2 * _PF_EPI_COLS) - 1):
                                    _tcgen05_fence_before()
                                    cute.arch.mbarrier_arrive(acc_empty + ab)

                                for sub in cutlass.range_constexpr(2):
                                    b_idx: cutlass.Constexpr = cc * 2 + sub
                                    if lane == Int32(0):
                                        cute.arch.cp_async_bulk_wait_group(
                                            _PF_OUT_BUFS - 1, read=True
                                        )
                                    cute.arch.sync_warp()
                                    r_base = half * Int32(_PF_QROWS // 2) + Int32(
                                        b_idx * _PF_EPI_ROWS
                                    )
                                    for rr in cutlass.range_constexpr(_PF_EPI_ROWS):
                                        w0, w1, w2, w3 = _lds4f(
                                            sW_raw + (r_base + Int32(rr)) * Int32(16)
                                        )
                                        rv_o: cutlass.Constexpr = sub * 32 + 4 * rr
                                        sc = (
                                            cute.arch.fmax(rv[rv_o + 0], zero) * w0
                                            + cute.arch.fmax(rv[rv_o + 1], zero) * w1
                                            + cute.arch.fmax(rv[rv_o + 2], zero) * w2
                                            + cute.arch.fmax(rv[rv_o + 3], zero) * w3
                                        )
                                        sBox[m & Int32(31), rr, b_idx, warp] = sc
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp()
                                    if lane == Int32(0):
                                        box_r = (out_g_row0 + r_base) >> 3
                                        cute.copy(
                                            tma_atom_out,
                                            tOsO[None, b_idx, warp],
                                            tOgO[None, box_b, box_r],
                                        )
                                        cute.arch.cp_async_bulk_commit_group()
                        else:
                            for cc in cutlass.range_constexpr(_PF_BN // (2 * _PF_EPI_COLS)):
                                rv = cute.make_rmem_tensor(tLc.shape, Float32)
                                col0 = half * Int32(_PF_BN // 2) + Int32(cc * _PF_EPI_COLS)
                                cute.copy(
                                    load,
                                    cute.make_tensor(
                                        tL.iterator + ab * Int32(_PF_BN) + col0, tL.layout
                                    ),
                                    rv,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if const_expr(cc == _PF_BN // (2 * _PF_EPI_COLS) - 1):
                                    _tcgen05_fence_before()
                                    cute.arch.mbarrier_arrive(acc_empty + ab)

                                r_base = half * Int32(_PF_QROWS // 2) + Int32(cc * 16)
                                for rr in cutlass.range_constexpr(16):
                                    r_loc = r_base + Int32(rr)
                                    if r_loc < rows_in:
                                        vis_r = sVis[r_loc]
                                        if b < vis_r:
                                            w0, w1, w2, w3 = _lds4f(sW_raw + r_loc * Int32(16))
                                            sc = _canon_zero(
                                                cute.arch.fmax(rv[4 * rr + 0], zero) * w0
                                                + cute.arch.fmax(rv[4 * rr + 1], zero) * w1
                                                + cute.arch.fmax(rv[4 * rr + 2], zero) * w2
                                                + cute.arch.fmax(rv[4 * rr + 3], zero) * w3
                                            )
                                            o_addr = (
                                                out_base
                                                + (
                                                    Int64(out_g_row0 + r_loc)
                                                    * Int64(out_stride_row)
                                                    + Int64(b)
                                                )
                                                * 4
                                            )
                                            _stg1f(o_addr, sc)
                                        elif const_expr(fill_oob):
                                            if b < c1:
                                                o_addr = (
                                                    out_base
                                                    + (
                                                        Int64(out_g_row0 + r_loc)
                                                        * Int64(out_stride_row)
                                                        + Int64(b)
                                                    )
                                                    * 4
                                                )
                                                _stg1f(o_addr, neg_inf)
                    else:
                        for cc in cutlass.range_constexpr(_PF_BN // (2 * _PF_EPI_COLS)):
                            rv = cute.make_rmem_tensor(tLc.shape, Float32)
                            col0 = half * Int32(_PF_BN // 2) + Int32(cc * _PF_EPI_COLS)
                            cute.copy(
                                load,
                                cute.make_tensor(
                                    tL.iterator + ab * Int32(_PF_BN) + col0, tL.layout
                                ),
                                rv,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            if const_expr(cc == _PF_BN // (2 * _PF_EPI_COLS) - 1):
                                _tcgen05_fence_before()
                                cute.arch.mbarrier_arrive(acc_empty + ab)

                            r_base = half * Int32(_PF_QROWS // 2) + Int32(cc * 16)
                            for rr in cutlass.range_constexpr(16):
                                r_loc = r_base + Int32(rr)
                                if r_loc < rows_in:
                                    vis_r = sVis[r_loc]
                                    if b < vis_r:
                                        w0, w1, w2, w3 = _lds4f(sW_raw + r_loc * Int32(16))
                                        sc = _canon_zero(
                                            cute.arch.fmax(rv[4 * rr + 0], zero) * w0
                                            + cute.arch.fmax(rv[4 * rr + 1], zero) * w1
                                            + cute.arch.fmax(rv[4 * rr + 2], zero) * w2
                                            + cute.arch.fmax(rv[4 * rr + 3], zero) * w3
                                        )
                                        o_addr = (
                                            out_base
                                            + (
                                                Int64(out_g_row0 + r_loc) * Int64(out_stride_row)
                                                + Int64(b)
                                            )
                                            * 4
                                        )
                                        _stg1f(o_addr, sc)
                                    elif const_expr(fill_oob):
                                        if b < c1:
                                            o_addr = (
                                                out_base
                                                + (
                                                    Int64(out_g_row0 + r_loc)
                                                    * Int64(out_stride_row)
                                                    + Int64(b)
                                                )
                                                * 4
                                            )
                                            _stg1f(o_addr, neg_inf)
                    t = t + Int32(1)

                cute.arch.mbarrier_arrive(q_empty)

            if const_expr(fill_oob):
                oob_c0 = c0 + ntiles * Int32(_PF_BM)
                if oob_c0 < c1:
                    n_oob_cols = c1 - oob_c0
                    for r_loc in cutlass.range(warp, rows_in, _PF_EPI_WARPS, unroll=1):
                        row_ptr = (
                            out_base
                            + (Int64(out_g_row0 + r_loc) * Int64(out_stride_row) + Int64(oob_c0))
                            * 4
                        )
                        c_i = lane
                        while c_i < n_oob_cols:
                            _stg1f(row_ptr + Int64(c_i) * 4, neg_inf)
                            c_i = c_i + Int32(32)

        if const_expr(self.use_tma):
            if lane == Int32(0):
                cute.arch.cp_async_bulk_wait_group(0, read=True)


Step5CsaIndexPrefillCute.kernel.set_name_prefix(
    Step5CsaIndexPrefillCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Compilation Caches & Public API
# ==============================================================================

_DECODE_CACHE: dict = {}
_DECODE_RING_CACHE: dict = {}
_PREFILL_CACHE: dict = {}


def _pick_decode_ctas_per_row(rows: int, sm_count: int) -> int:
    # Target ~8 CTAs/SM (~1216 CTAs on GB300) for small/medium T, scaling smoothly down with T
    target_ctas = 8 * sm_count
    cpr = max(1, (target_ctas + rows - 1) // rows)
    return min(cpr, 512)


def _pick_decode_ring_cpr(
    rows: int, num_columns: int, sm_count: int, warps: int = 4, group_verify: bool = False
) -> int:
    target_w_sm = 48 if rows * num_columns >= 524288 else 32
    if group_verify and rows <= 8:
        # The grouped queries already share the auxiliary cache. Limit redundant
        # query loads on small batches while keeping enough warps for long prompts.
        target_w_sm = 24
    cpr = max(1, (sm_count * target_w_sm) // (rows * warps))
    max_useful_cpr = max(1, (num_columns // 8 + warps - 1) // warps)
    return min(cpr, max_useful_cpr, 256)


def _run_decode_cute(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    region_size: int,
    num_columns: int,
    fill_oob: bool,
    out: torch.Tensor,
    *,
    warps: int = 4,
    chunk_tiles: int = 4,
    ctas_per_row: int | None = None,
    group_verify: bool = False,
) -> torch.Tensor:
    rows = q.shape[0]
    rpb = summary_cache.shape[1]
    shared_table = block_table.shape[0] == 1
    aligned_out = (out.stride(0) % 4 == 0) and (out.data_ptr() % 16 == 0)
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count

    use_ring = (rpb == 4) and aligned_out and (not shared_table) and (num_columns >= 128)
    if use_ring:
        # A ring MMA has room for 16 query heads. With one local KV group,
        # consume the four consecutive 4-head queries from one MTP3 request.
        group_verify = (
            group_verify
            and num_groups == 1
            and not fill_oob
            and rows == block_table.shape[0] * 4
            and q.stride(0) == 4 * q.stride(1)
            and weights.stride(0) == 4 * weights.stride(1)
        )
        if group_verify:
            rows //= 4
            num_groups = 4
            q = q.view(rows, 16, 256)
            weights = weights.view(rows, 16)
        ring_warps = 4
        ring_stages = 2
        ring_tps = 1
        cpr = (
            ctas_per_row
            if ctas_per_row is not None
            else _pick_decode_ring_cpr(rows, num_columns, sm_count, ring_warps, group_verify)
        )
        key = (
            num_groups,
            ring_warps,
            ring_stages,
            ring_tps,
            region_size,
            bool(fill_oob),
            group_verify,
        )
        fn = _DECODE_RING_CACHE.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Warm up Step5CsaIndexDecodeSmemRingCute{key} before CUDA graph capture"
                )
            kern = Step5CsaIndexDecodeSmemRingCute(
                num_groups=num_groups,
                warps=ring_warps,
                stages=ring_stages,
                tiles_per_stage=ring_tps,
                region_size=region_size,
                fill_oob=fill_oob,
                group_verify=group_verify,
            )
            fn = cute.compile(
                kern,
                Int64(q.data_ptr()),
                Int64(weights.data_ptr()),
                Int64(summary_cache.data_ptr()),
                Int64(block_table.data_ptr()),
                Int64(positions.data_ptr()),
                Int64(request_indices.data_ptr()),
                from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1),
                Int32(rows),
                Int32(cpr),
                Int32(q.stride(0)),
                Int32(q.stride(1)),
                Int32(weights.stride(0)),
                Int32(weights.stride(1)),
                Int64(summary_cache.stride(0) * summary_cache.element_size()),
                Int64(summary_cache.stride(1) * summary_cache.element_size()),
                Int32(block_table.stride(0)),
                Int32(out.stride(0)),
                Int32(num_columns),
                Int32(block_table.shape[1]),
                Int32(positions.element_size()),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _DECODE_RING_CACHE[key] = fn

        fn(
            q.data_ptr(),
            weights.data_ptr(),
            summary_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            request_indices.data_ptr(),
            out,
            rows,
            cpr,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            weights.stride(1),
            summary_cache.stride(0) * summary_cache.element_size(),
            summary_cache.stride(1) * summary_cache.element_size(),
            block_table.stride(0),
            out.stride(0),
            num_columns,
            block_table.shape[1],
            positions.element_size(),
        )
        return out

    cpr = ctas_per_row if ctas_per_row is not None else _pick_decode_ctas_per_row(rows, sm_count)
    key = (
        num_groups,
        warps,
        chunk_tiles,
        region_size,
        rpb,
        bool(fill_oob),
        shared_table,
        aligned_out,
    )
    fn = _DECODE_CACHE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5CsaIndexDecodeCute{key} before CUDA graph capture")
        kern = Step5CsaIndexDecodeCute(
            num_groups=num_groups,
            warps=warps,
            chunk_tiles=chunk_tiles,
            region_size=region_size,
            rpb=rpb,
            fill_oob=fill_oob,
            shared_table=shared_table,
            aligned_out=aligned_out,
        )
        fn = cute.compile(
            kern,
            Int64(q.data_ptr()),
            Int64(weights.data_ptr()),
            Int64(summary_cache.data_ptr()),
            Int64(block_table.data_ptr()),
            Int64(positions.data_ptr()),
            Int64(request_indices.data_ptr()),
            Int64(out.data_ptr()),
            Int32(rows),
            Int32(cpr),
            Int32(q.stride(0)),
            Int32(q.stride(1)),
            Int32(weights.stride(0)),
            Int32(weights.stride(1)),
            Int64(summary_cache.stride(0) * summary_cache.element_size()),
            Int64(summary_cache.stride(1) * summary_cache.element_size()),
            Int32(block_table.stride(0)),
            Int32(out.stride(0)),
            Int32(num_columns),
            Int32(block_table.shape[1]),
            Int32(positions.element_size()),
            cuda_drv.CUstream(0),
        )
        _DECODE_CACHE[key] = fn

    fn(
        Int64(q.data_ptr()),
        Int64(weights.data_ptr()),
        Int64(summary_cache.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(positions.data_ptr()),
        Int64(request_indices.data_ptr()),
        Int64(out.data_ptr()),
        Int32(rows),
        Int32(cpr),
        Int32(q.stride(0)),
        Int32(q.stride(1)),
        Int32(weights.stride(0)),
        Int32(weights.stride(1)),
        Int64(summary_cache.stride(0) * summary_cache.element_size()),
        Int64(summary_cache.stride(1) * summary_cache.element_size()),
        Int32(block_table.stride(0)),
        Int32(out.stride(0)),
        Int32(num_columns),
        Int32(block_table.shape[1]),
        Int32(positions.element_size()),
        cuda_drv.CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    return out


def _pick_prefill_chunk_tiles(rows: int, num_groups: int, active_cols: int, sm_count: int) -> int:
    nrt = (rows + _PF_QROWS - 1) // _PF_QROWS
    total_k_tiles = max(1, (active_cols + _PF_BM - 1) // _PF_BM)
    base_items = nrt * num_groups
    best_ct = 36
    best_cost = float("inf")
    cand_nchs = {1, total_k_tiles}
    for w in range(1, 9):
        n_lo = max(1, (w * sm_count) // base_items)
        for d in (-1, 0, 1):
            nc = n_lo + d
            if 1 <= nc <= total_k_tiles:
                cand_nchs.add(nc)
    for nc in sorted(cand_nchs):
        ct = max(1, (total_k_tiles + nc - 1) // nc)
        actual_nch = (total_k_tiles + ct - 1) // ct
        items = base_items * actual_nch
        waves = (items + sm_count - 1) // sm_count
        cost = waves * (ct + 1.5)
        if cost < best_cost:
            best_cost = cost
            best_ct = ct
    return best_ct


def _run_prefill_cute(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    region_size: int,
    num_columns: int,
    fill_oob: bool,
    out: torch.Tensor,
    active_cols_hint: int | None = None,
) -> torch.Tensor:
    rows = q.shape[0]
    rpb = summary_cache.shape[1]
    # A TMA box starts at a multiple of _PF_EPI_ROWS in the flattened [group, row] axis.
    aligned_groups = num_groups == 1 or rows % _PF_EPI_ROWS == 0
    use_tma = aligned_groups and out.stride(0) % 4 == 0 and out.data_ptr() % 16 == 0
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count

    ac = (
        num_columns if active_cols_hint is None else max(1, min(num_columns, int(active_cols_hint)))
    )
    chunk_tiles = _pick_prefill_chunk_tiles(rows, num_groups, ac, sm_count)
    nrt = (rows + _PF_QROWS - 1) // _PF_QROWS
    nch = (ac + _PF_BM * chunk_tiles - 1) // (_PF_BM * chunk_tiles)
    num_ctas = min(sm_count, max(1, nrt * num_groups * nch))

    key = (num_groups, rpb, region_size, bool(fill_oob), use_tma)
    fn = _PREFILL_CACHE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5CsaIndexPrefillCute{key} before CUDA graph capture")
        kern = Step5CsaIndexPrefillCute(
            num_groups=num_groups,
            rpb=rpb,
            region_size=region_size,
            fill_oob=fill_oob,
            use_tma=use_tma,
        )
        out_align = 16 if use_tma else 4
        fn = cute.compile(
            kern,
            Int64(q.data_ptr()),
            Int64(weights.data_ptr()),
            Int64(summary_cache.data_ptr()),
            Int64(block_table.data_ptr()),
            Int64(positions.data_ptr()),
            from_dlpack(out, assumed_align=out_align).mark_layout_dynamic(leading_dim=1),
            Int32(rows),
            Int32(num_columns),
            Int32(block_table.shape[1]),
            Int32(q.stride(0)),
            Int32(q.stride(1)),
            Int32(weights.stride(0)),
            Int32(weights.stride(1)),
            Int64(summary_cache.stride(0) * summary_cache.element_size()),
            Int64(summary_cache.stride(1) * summary_cache.element_size()),
            Int32(out.stride(0)),
            Int32(positions.element_size()),
            Int32(chunk_tiles),
            Int32(num_ctas),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _PREFILL_CACHE[key] = fn

    fn(
        q.data_ptr(),
        weights.data_ptr(),
        summary_cache.data_ptr(),
        block_table.data_ptr(),
        positions.data_ptr(),
        out,
        rows,
        num_columns,
        block_table.shape[1],
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
        summary_cache.stride(0) * summary_cache.element_size(),
        summary_cache.stride(1) * summary_cache.element_size(),
        out.stride(0),
        positions.element_size(),
        chunk_tiles,
        num_ctas,
    )
    return out


def cute_csa_index_scores(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    region_size: int,
    num_columns: int,
    *,
    fill_oob: bool = True,
    out: torch.Tensor | None = None,
    force_mode: str = "auto",  # "auto" | "decode" | "prefill"
    active_cols_hint: int | None = None,
    group_verify: bool = False,
) -> torch.Tensor:
    """Pure SM103 CuTe DSL Step-5 CSA index scores (Decode + Prefill BF16 tcgen05).

    Set group_verify only for four consecutive query rows per request. When fill_oob
    is false, only scores preceding each row's visible region count are defined.
    """
    rows, heads, dim = q.shape
    if heads % num_groups:
        raise ValueError(f"{heads} q heads do not split into {num_groups} groups")
    if weights.shape != (rows, heads):
        raise ValueError(f"weights must be [{rows}, {heads}], got {tuple(weights.shape)}")
    assert dim == 256 and heads // num_groups == 4
    assert q.dtype == summary_cache.dtype == torch.bfloat16

    if out is None:
        out = torch.empty((num_groups * rows, num_columns), dtype=torch.float32, device=q.device)
    if rows == 0 or num_columns == 0:
        return out

    # Shared 1-row block_table with >= 64 rows -> Blackwell BF16 tcgen05 UMMA prefill kernel!
    use_prefill = force_mode == "prefill" or (
        force_mode == "auto" and block_table.shape[0] == 1 and rows >= 64
    )
    if use_prefill:
        return _run_prefill_cute(
            q,
            weights,
            summary_cache,
            block_table,
            positions,
            num_groups,
            region_size,
            num_columns,
            fill_oob,
            out,
            active_cols_hint=active_cols_hint,
        )
    return _run_decode_cute(
        q,
        weights,
        summary_cache,
        block_table,
        request_indices,
        positions,
        num_groups,
        region_size,
        num_columns,
        fill_oob,
        out,
        group_verify=group_verify,
    )


def should_use_cute_csa_index_scores(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    num_columns: int,
    *,
    is_prefill: bool | None = None,
) -> bool:
    """Empirical SM10x hybrid dispatch predicate (host-int only, 100% CUDA-graph safe)."""
    if not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] != 10:
        return False
    rows, heads, dim = q.shape
    if (
        dim != 256
        or num_groups not in (1, 4)
        or heads != num_groups * 4
        or rows <= 0
        or num_columns <= 0
        or q.dtype != torch.bfloat16
        or weights.dtype != torch.float32
        or summary_cache.dtype != torch.bfloat16
        or block_table.dtype != torch.int32
        or request_indices.dtype != torch.int32
        or positions.dtype not in (torch.int32, torch.int64)
        or q.stride(2) != 1
        or summary_cache.stride(2) != 1
        or block_table.stride(1) != 1
        or not positions.is_contiguous()
        or not request_indices.is_contiguous()
    ):
        return False
    shared = block_table.shape[0] == 1 if is_prefill is None else is_prefill
    if shared:
        return rows >= 1024 and num_columns >= 1536
    return rows <= 4 or (rows * num_columns >= 2_000_000)
