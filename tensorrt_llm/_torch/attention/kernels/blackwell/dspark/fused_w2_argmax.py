# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fuse the BF16 Markov W2 projection and tile argmax for a DSpark vocabulary shard on SM103."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cu_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._utils import get_sm_version

from ..sparse_mla.kernel import (
    _asm,
    _tma_desc,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
)
from ..sparse_mla.kernel_gb300 import _tma_load_tile_evict_first, mbar_wait
from .tp_argmax import _COMPILE_OPTIONS, _fake_rows, _takes


@dsl_user_op
def _tma_load_tile_evict_last(atom, dst, mbar, col, row, *, loc=None, ip=None):
    _asm(
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            _tma_desc(atom, loc, ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
            Int32(col).ir_value(loc=loc, ip=ip),
            Int32(row).ir_value(loc=loc, ip=ip),
            Int64(0x14F0000000000000).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1, {$3, $4}], [$2], $5;",
        "r,l,r,r,r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v2_f32_i32(addr: Int32, v: Float32, idx: Int32, *, loc=None, ip=None):
    _asm(
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(v).ir_value(loc=loc, ip=ip),
            Int32(idx).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .b32 vb;\nmov.b32 vb, $1;\nst.shared.v2.b32 [$0], {vb, $2};\n}",
        "r,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v2_f32_i32(addr: Int32, *, loc=None, ip=None):
    f32 = T.f32()
    i32 = T.i32()
    res = _asm(
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 vb;\nld.shared.v2.b32 {vb, $1}, [$2];\nmov.b32 $0, vb;\n}",
        "=f,=r,r",
        result=llvm.StructType.get_literal([f32, i32]),
        loc=loc,
        ip=ip,
        pure=False,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v2_f32(addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None):
    _asm(
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_named(bar_id: Int32, nthreads: Int32, *, loc=None, ip=None):
    _asm(
        [Int32(bar_id).ir_value(loc=loc, ip=ip), Int32(nthreads).ir_value(loc=loc, ip=ip)],
        "bar.sync $0, $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _exact_argmax16_tree(
    best_in: Float32,
    id_in: Int32,
    c0_global: Int32,
    base_words,
    accumulators,
    is_first: bool = False,
    tag: int = 0,
    *,
    loc=None,
    ip=None,
):
    """Round W2 to BF16, add each base logit in FP32, and select the first maximum.

    Visit groups in ascending column order. Keep the earlier winner on ties.
    A NaN wins over every number. The reverse scan selects the first NaN.
    """
    args = [
        Float32(best_in).ir_value(loc=loc, ip=ip),
        Int32(id_in).ir_value(loc=loc, ip=ip),
        Int32(c0_global).ir_value(loc=loc, ip=ip),
        *(Uint32(word).ir_value(loc=loc, ip=ip) for word in base_words),
        *(Float32(value).ir_value(loc=loc, ip=ip) for value in accumulators),
    ]
    lbl_done = f"DONE_A16_{tag}"
    lbl_nan = f"NAN_A16_{tag}"
    lines = [
        "{",
        ".reg .f32 cur, out_v, cm;",
        ".reg .f32 " + ", ".join(f"v{j}" for j in range(16)) + ";",
        ".reg .f32 m0, m1, m2, m3, m4, m5, m6, m7;",
        ".reg .f32 bf0, bf1, bh0, bh1;",
        ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;",
        ".reg .b16 lo, hi, hlo, hhi, z;",
        ".reg .s32 cid, idx;",
        ".reg .pred p_cnum, p_gtu, p_beat, p_cmnan, p_eq;",
        "mov.b16 z, 0;",
        "mov.f32 cur, $2;",
        "mov.s32 cid, $3;",
    ]
    # 8 packed cvt.rn.bf16x2.f32 + 16 independent exact add.rn.f32
    for i in range(8):
        t_lo = 13 + 2 * i
        t_hi = 14 + 2 * i
        lines.append(f"cvt.rn.bf16x2.f32 h{i}, ${t_hi}, ${t_lo};")
    for i in range(8):
        b_arg = 5 + i
        lines.extend(
            [
                f"mov.b32 {{lo, hi}}, ${b_arg};",
                f"mov.b32 {{hlo, hhi}}, h{i};",
                "mov.b32 bf0, {z, lo};",
                "mov.b32 bf1, {z, hi};",
                "mov.b32 bh0, {z, hlo};",
                "mov.b32 bh1, {z, hhi};",
                f"add.rn.f32 v{2 * i}, bf0, bh0;",
                f"add.rn.f32 v{2 * i + 1}, bf1, bh1;",
            ]
        )
    # Depth-4 balanced max.NaN.f32 tree
    lines.extend(
        [
            "max.NaN.f32 m0, v0, v1;",
            "max.NaN.f32 m1, v2, v3;",
            "max.NaN.f32 m2, v4, v5;",
            "max.NaN.f32 m3, v6, v7;",
            "max.NaN.f32 m4, v8, v9;",
            "max.NaN.f32 m5, v10, v11;",
            "max.NaN.f32 m6, v12, v13;",
            "max.NaN.f32 m7, v14, v15;",
            "max.NaN.f32 m0, m0, m1;",
            "max.NaN.f32 m1, m2, m3;",
            "max.NaN.f32 m2, m4, m5;",
            "max.NaN.f32 m3, m6, m7;",
            "max.NaN.f32 m0, m0, m1;",
            "max.NaN.f32 m2, m2, m3;",
            "max.NaN.f32 cm, m0, m2;",
        ]
    )
    if not is_first:
        lines.extend(
            [
                "setp.eq.f32 p_cnum, cur, cur;",
                "setp.gtu.f32 p_gtu, cm, cur;",
                "and.pred p_beat, p_cnum, p_gtu;",
                f"@!p_beat bra {lbl_done};",
            ]
        )
    lines.extend(
        [
            "setp.nan.f32 p_cmnan, cm, cm;",
            f"@p_cmnan bra {lbl_nan};",
            "mov.s32 idx, 15;",
            "mov.f32 out_v, v15;",
        ]
    )
    for j in range(14, -1, -1):
        lines.extend(
            [
                f"setp.eq.f32 p_eq, v{j}, cm;",
                f"selp.s32 idx, {j}, idx, p_eq;",
                f"selp.f32 out_v, v{j}, out_v, p_eq;",
            ]
        )
    lines.extend(
        [
            "add.s32 cid, $4, idx;",
            "mov.f32 cur, out_v;",
            f"bra {lbl_done};",
            f"{lbl_nan}:",
            "mov.s32 idx, 15;",
            "mov.f32 out_v, v15;",
        ]
    )
    for j in range(14, -1, -1):
        lines.extend(
            [
                f"setp.nan.f32 p_eq, v{j}, v{j};",
                f"selp.s32 idx, {j}, idx, p_eq;",
                f"selp.f32 out_v, v{j}, out_v, p_eq;",
            ]
        )
    lines.extend(
        [
            "add.s32 cid, $4, idx;",
            "mov.f32 cur, out_v;",
            f"{lbl_done}:",
            "mov.f32 $0, cur;",
            "mov.s32 $1, cid;",
            "}",
        ]
    )
    ptx = "\n".join(lines)
    f32 = T.f32()
    i32 = T.i32()
    cons = "=f,=r,f,r,r," + ",".join(["r"] * 8 + ["f"] * 16)
    res = _asm(
        args, ptx, cons, result=llvm.StructType.get_literal([f32, i32]), loc=loc, ip=ip, pure=True
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _tmem_ld_x16_issue(taddr: Int32, tile_m: int, *, loc=None, ip=None):
    f32 = T.f32()
    regs = ", ".join(f"${k}" for k in range(16))
    if tile_m == 64:
        # Lanes 0..15 and 16..31 share a row, reading groups 32 columns apart.
        text = f"tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {{{regs}}}, [$16], 32;"
    else:
        text = f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [$16];"
    res = _asm(
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        text,
        ",".join(["=f"] * 16 + ["r"]),
        result=llvm.StructType.get_literal([f32] * 16),
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(f32, res, [k], loc=loc, ip=ip)) for k in range(16)]


@dsl_user_op
def _tmem_wait_ld(*, loc=None, ip=None):
    _asm([], "tcgen05.wait::ld.sync.aligned;", "", loc=loc, ip=ip)


class DSparkFusedW2Argmax:
    """Compute one FP32 value and global token ID for each 128-column tile.

    Eight warps read the accumulator
    while two warps issue the TMA loads and the matrix operations.
    """

    def __init__(self, local_vocab: int, offset: int, tile_m: int, stages: int) -> None:
        self.tile_m = tile_m
        self.stages = stages
        self.offset = offset
        self.n_tiles = local_vocab // 128

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        base: cute.Tensor,
        packet: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        box = cute.tile_to_shape(k128, (self.tile_m, 64), (0, 1))
        weight_box = cute.tile_to_shape(k128, (128, 64), (0, 1))
        op = cpasync.CopyBulkTensorTileG2SOp()
        base_atom, _ = cpasync.make_tiled_tma_atom(op, base, box, (self.tile_m, 64))
        a_atom, _ = cpasync.make_tiled_tma_atom(op, a, box, (self.tile_m, 64))
        b_atom, _ = cpasync.make_tiled_tma_atom(op, b, weight_box, (128, 64))
        mma = cu_utils.sm100.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (self.tile_m, 128),
        )
        rows = a.shape[0]
        self.kernel(a_atom, b_atom, base_atom, mma, packet.iterator, rows).launch(
            grid=[self.n_tiles, (rows + self.tile_m - 1) // self.tile_m, 1],
            block=[320, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom: cute.CopyAtom,
        b_atom: cute.CopyAtom,
        base_atom: cute.CopyAtom,
        mma: cute.TiledMma,
        pkt_ptr: cute.Pointer,
        M: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        nt, by, _ = cute.arch.block_idx()
        m0 = by * self.tile_m
        A_BYTES = self.tile_m * 64 * 2
        B_BYTES = 128 * 64 * 2
        BASE_BYTES = A_BYTES * 2

        A_FULL = 0  # 4 barriers (ks = 0..3)
        B_FULL = 4  # 4 barriers (ks = 0..3)
        K_DONE = 8  # 2 barriers (ks = 0..1)
        BASE_FULL = 10  # 1 barrier
        T_FULL = 11  # 1 barrier
        NUM_BARS = 12

        TMA_WARP = 8
        MMA_WARP = 9

        smem = SmemAllocator()
        bars = smem.allocate_array(Int64, NUM_BARS, byte_alignment=8)
        tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)

        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        a_layout = cute.tile_to_shape(k128, (self.tile_m, 64, self.stages), (0, 1, 2))
        b_layout = cute.tile_to_shape(k128, (128, 64, self.stages), (0, 1, 2))
        sB = smem.allocate_tensor(BFloat16, b_layout.outer, 1024, b_layout.inner)
        sA = smem.allocate_tensor(BFloat16, a_layout.outer, 1024, a_layout.inner)
        sBase = smem.allocate_array(cutlass.Uint8, BASE_BYTES, byte_alignment=1024)

        if warp == 0:
            if lane == 0:
                for s in cutlass.range_constexpr(NUM_BARS):
                    cute.arch.mbarrier_init(bars + s, 1)
                cute.arch.mbarrier_init_fence()

        if warp == MMA_WARP:
            cute.arch.alloc_tmem(128, tmem_holder, arch="sm_103")
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05_before_thread_sync()

        if (warp == TMA_WARP) & (lane == 0):
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
            cpasync.prefetch_descriptor(base_atom)

        cute.arch.sync_threads()
        tcgen05_after_thread_sync()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder)
        tmem_base = cute.make_tensor(tmem_holder, cute.make_layout(1))[0]
        thr_mma = mma.get_slice(Int32(0))
        tCrA = mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = mma.make_fragment_B(thr_mma.partition_B(sB))
        tC_layout = mma.make_fragment_C(mma.partition_shape_C((self.tile_m, 128))).layout

        if warp == TMA_WARP:
            if lane == 0:
                n0 = nt * 128
                cute.arch.mbarrier_arrive_and_expect_tx(bars + BASE_FULL, BASE_BYTES)
                for half in cutlass.range_constexpr(2):
                    _tma_load_tile_evict_first(
                        base_atom,
                        sBase.toint() + half * A_BYTES,
                        (bars + BASE_FULL).toint(),
                        n0 + half * 64,
                        m0,
                    )
                for ks in cutlass.range_constexpr(4):
                    # In the two-stage pipeline, wait until MMA releases the buffer pair.
                    if cutlass.const_expr(ks >= self.stages):
                        mbar_wait((bars + K_DONE + ks - self.stages).toint(), 0)
                    cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL + ks, B_BYTES)
                    _tma_load_tile_evict_last(
                        b_atom,
                        sB.iterator.toint() + (ks % self.stages) * B_BYTES,
                        (bars + B_FULL + ks).toint(),
                        ks * 64,
                        n0,
                    )
                    cute.arch.mbarrier_arrive_and_expect_tx(bars + A_FULL + ks, A_BYTES)
                    _tma_load_tile_evict_last(
                        a_atom,
                        sA.iterator.toint() + (ks % self.stages) * A_BYTES,
                        (bars + A_FULL + ks).toint(),
                        ks * 64,
                        m0,
                    )
        if warp == MMA_WARP:
            tC = cute.make_tensor(tmem_ptr, tC_layout)
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for ks in cutlass.range_constexpr(4):
                mbar_wait((bars + A_FULL + ks).toint(), 0)
                mbar_wait((bars + B_FULL + ks).toint(), 0)
                tcgen05_after_thread_sync()
                for kb in cutlass.range_constexpr(4):
                    cute.gemm(
                        mma,
                        tC,
                        tCrA[None, None, kb, ks % self.stages],
                        tCrB[None, None, kb, ks % self.stages],
                        tC,
                    )
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                if cutlass.const_expr(ks < 4 - self.stages):
                    with cute.arch.elect_one():
                        tcgen05.commit(bars + K_DONE + ks)
            with cute.arch.elect_one():
                tcgen05.commit(bars + T_FULL)

        best = -Float32.inf
        best_id = Int32(0)
        if warp < 8:
            wg = warp // 4
            w_in = warp % 4
            # A 64-row MMA uses 16 of the 32 datapaths in each subpartition.
            r_loc = w_in * (self.tile_m // 4) + lane % (self.tile_m // 4)
            column = (lane // (self.tile_m // 4)) * 32
            lane_addr = (w_in * 32) << 16
            r_in_8 = r_loc % 8
            box_row = sBase.toint() + wg * A_BYTES + (r_loc // 8) * 1024 + r_in_8 * 128
            col_wg_off = wg * 64

            mbar_wait((bars + T_FULL).toint(), 0)
            mbar_wait((bars + BASE_FULL).toint(), 0)
            tcgen05_after_thread_sync()
            col_base = nt * 128 + col_wg_off + self.offset + column
            tcol_addr = tmem_base + col_wg_off + lane_addr

            # Double-buffered TMEM x16 loads + direct depth-4 exact argmax tree
            tv_cur = _tmem_ld_x16_issue(tcol_addr, self.tile_m)
            b_lo_cur = _ld_shared_v4_u32(box_row + ((column // 8) ^ r_in_8) * 16)
            b_hi_cur = _ld_shared_v4_u32(box_row + ((column // 8 + 1) ^ r_in_8) * 16)
            for q4 in cutlass.range_constexpr(self.tile_m // 32):
                _tmem_wait_ld()
                tv_use = tv_cur
                b_lo_use = b_lo_cur
                b_hi_use = b_hi_cur
                if cutlass.const_expr(q4 + 1 < self.tile_m // 32):
                    tv_cur = _tmem_ld_x16_issue(tcol_addr + (q4 + 1) * 16, self.tile_m)
                    b_lo_cur = _ld_shared_v4_u32(
                        box_row + ((column // 8 + 2 * (q4 + 1)) ^ r_in_8) * 16
                    )
                    b_hi_cur = _ld_shared_v4_u32(
                        box_row + ((column // 8 + 2 * (q4 + 1) + 1) ^ r_in_8) * 16
                    )
                best, best_id = _exact_argmax16_tree(
                    best,
                    best_id,
                    col_base + q4 * 16,
                    b_lo_use + b_hi_use,
                    tv_use,
                    is_first=(q4 == 0),
                    tag=q4,
                )

            # The MMA warp has released the operand buffers. Reuse them for the two half-row winners.
            if cutlass.const_expr(self.tile_m == 64):
                other = cute.arch.shuffle_sync_bfly(best, offset=16)
                other_id = cute.arch.shuffle_sync_bfly(best_id, offset=16)
                if _takes(best, best_id, other, other_id):
                    best = other
                    best_id = other_id
            merge_addr = sB.iterator.toint() + r_loc * 8
            if (wg == 1) & (column == 0):
                _st_shared_v2_f32_i32(merge_addr, best, best_id)
            _bar_sync_named(Int32(1), Int32(256))
            if (wg == 0) & (column == 0):
                row = m0 + r_loc
                if row < M:
                    value, index = _ld_shared_v2_f32_i32(merge_addr)
                    if _takes(best, best_id, value, index):
                        best = value
                        best_id = index
                    address = pkt_ptr.toint() + (
                        Int64(row) * Int64(self.n_tiles) + Int64(nt)
                    ) * Int64(8)
                    _st_global_v2_f32(address, best, best_id.to(Float32))
        cute.arch.sync_threads()
        if warp == MMA_WARP:
            cute.arch.dealloc_tmem(tmem_ptr, 128, arch="sm_103")


DSparkFusedW2Argmax.kernel.set_name_prefix(
    DSparkFusedW2Argmax.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_w2(local_vocab: int, offset: int, tile_m: int, stages: int):
    if get_sm_version() != 103:
        raise RuntimeError("The fused DSpark W2 projection and argmax require SM103")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the DSpark group head before CUDA graph capture")
    rows = cute.sym_int()
    return cute.compile(
        DSparkFusedW2Argmax(local_vocab, offset, tile_m, stages),
        _fake_rows(BFloat16, rows, 256, 256),
        _fake_rows(BFloat16, local_vocab, 256, 256),
        _fake_rows(BFloat16, rows, local_vocab),
        cute.runtime.make_fake_compact_tensor(
            Float32, (rows, local_vocab // 128, 2), stride_order=(2, 1, 0), assumed_align=16
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=_COMPILE_OPTIONS,
    )


def w2_argmax(
    latent: torch.Tensor, w2: torch.Tensor, base: torch.Tensor, offset: int, packet: torch.Tensor
) -> None:
    """Reduce BF16 base [M, V] plus the BF16 projection [M, 256] by [V, 256].

    The SM103 caller supplies whole 128-column tiles and an aligned FP32 packet [M, V/128, 2].
    """
    # Only a single 64-row tile profits from keeping all four K stages resident.
    tile_m = 64 if latent.shape[0] in (64, 192) else 128
    stages = 4 if latent.shape[0] == 64 else 2
    _compile_w2(w2.shape[0], offset, tile_m, stages)(latent, w2, base, packet)
