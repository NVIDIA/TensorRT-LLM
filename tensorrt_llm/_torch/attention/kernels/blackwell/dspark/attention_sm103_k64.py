# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One persistent CTA per SM for single-token DSpark attention with 64 heads.

The TMA warp streams two 64-key history tiles and a zero-padded draft tile.
Separate warps issue QK and PV. Four softmax warps share the running maximum
across both history tiles before rounding probabilities to BF16. Four output
warps rescale the accumulator if the draft raises the maximum, then apply inverse RoPE.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.kernel import (
    _asm,
    _tma_desc,
    scale_bf16x2,
    st_shared_v4,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
    tree_max,
)
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.kernel_gb300 import (
    _EVICT_FIRST,
    _tma_load_tile_evict_first,
    bf16_round,
    keep_branch,
    ld_shared_v2_f32x2,
    mbar_wait,
    stmatrix_x4_trans,
    tmem_ld_16x256b_x8_pair,
    tmem_ld_32x32b_x8_x4,
    tmem_ld_red_16x32bx2_x32,
    tmem_st_32x32b_x8_x4,
    tmem_wait_st,
)
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

HEADS = 64
DIM = 512
DIM_CHUNKS = DIM // 64  # 8
LOG2E = 1.4426950408889634074
Q_BYTES = HEADS * DIM * 2  # 65536 B (64 KB)
OBUF_BYTES = HEADS * 64 * 2  # 8192 B (8 KB)

O_SLOTS = 7
O_COL0 = 512 - 64 * O_SLOTS  # 64

THREADS = 384
SM_WARP0 = 0
CO_WARP0 = 4
QK_WARP = 8
PV_WARP = 9
TMA_WARP = 10
CO_BAR = 1


@dsl_user_op
def tmem_ld_16x32bx2_x8(taddr: Int32, *, loc=None, ip=None) -> list[Float32]:
    f32 = T.f32()
    regs = ", ".join(f"${k}" for k in range(8))
    text = f"tcgen05.ld.sync.aligned.16x32bx2.x8.b32 {{{regs}}}, [$8], 8;\ntcgen05.wait::ld.sync.aligned;"
    res = _asm(
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        text,
        ",".join(["=f"] * 8 + ["r"]),
        result=llvm.StructType.get_literal([f32] * 8),
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(f32, res, [k], loc=loc, ip=ip)) for k in range(8)]


@dsl_user_op
def pack_bf16x2_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r, f, f",
            result=T.i32(),
            loc=loc,
            ip=ip,
            pure=True,
        )
    )


@dsl_user_op
def exp2_f32_fma(s: Float32, scale: Float32, neg_m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            [
                Float32(s).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
                Float32(neg_m).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .f32 t;\nfma.rn.f32 t, $1, $2, $3;\nex2.approx.ftz.f32 $0, t;\n}",
            "=f, f, f, f",
            result=T.f32(),
            loc=loc,
            ip=ip,
            pure=True,
        )
    )


@dsl_user_op
def tma_load_3d_ef(
    atom: cute.CopyAtom,
    dst: Int32,
    mbar: Int32,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            _tma_desc(atom, loc, ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(c2).ir_value(loc=loc, ip=ip),
            Int64(_EVICT_FIRST).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1, {$3, $4, $5}], [$2], $6;",
        "r, l, r, r, r, r, l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tma_store_2d_ef(
    atom: cute.CopyAtom, src: Int32, col: Int32, row: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        [
            _tma_desc(atom, loc, ip),
            Int32(src).ir_value(loc=loc, ip=ip),
            Int32(col).ir_value(loc=loc, ip=ip),
            Int32(row).ir_value(loc=loc, ip=ip),
            Int64(_EVICT_FIRST).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [$0, {$2, $3}], [$1], $4;",
        "l, r, r, r, l",
        loc=loc,
        ip=ip,
    )


K64_KEYS = 64
K64_DRAFT_KEYS = 16
K64_WIN_BYTES = K64_KEYS * DIM * 2  # 65536
K64_DRAFT_BYTES = K64_DRAFT_KEYS * DIM * 2  # 16384

K64_KV_FULL0 = 0
K64_KV_FULL1 = 1
K64_KV_FULLD = 2
K64_KV_EMPTY0 = 3
K64_KV_EMPTY1 = 4
K64_KV_EMPTYD = 5
K64_Q_FULL = 6
K64_Q_EMPTY = 7
K64_S_FULL = 8  # 2: 8, 9
K64_S_EMPTY = 10  # 2: 10, 11
K64_P_FULL = 12  # 1
K64_P_EMPTY = 13  # 1
K64_STAT_FULL = 14  # 4: 14..17
K64_STAT_EMPTY = 18  # 4: 18..21
K64_EPI_FULL = 22  # 2: 22..23
K64_EPI_EMPTY = 24  # 2: 24..25
K64_O_DONE = 26  # 1
K64_O_READY = 27  # 1
K64_O_FULL = 28  # 1
K64_O_FREE = 29  # 7: 29..35
K64_NUM_BARS = 36


class DSparkAttentionSM103K64:
    """SM103 BF16 attention with FP32 accumulators and a 128-token window."""

    def __init__(self, pdl: bool, num_ctas: int) -> None:
        self.num_ctas = num_ctas
        self.pdl = pdl
        self.arch = "sm_103"
        self.history_tiles = (1, 4, 16, 64)

    @cute.jit
    def __call__(
        self,
        batch_size: Int32,
        num_pages: Int32,
        page_stride: Int64,
        table_width: Int32,
        table_stride: Int64,
        q_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        draft_ptr: cute.Pointer,
        page_table_ptr: cute.Pointer,
        cache_seqs_ptr: cute.Pointer,
        valid_len_ptr: cute.Pointer,
        capacities_ptr: cute.Pointer,
        attn_sink_ptr: cute.Pointer,
        inverse_rope_freqs_ptr: cute.Pointer,
        o_tensor: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        total_q_rows = batch_size * HEADS
        q = cute.make_tensor(q_ptr, cute.make_layout((total_q_rows, DIM), stride=(DIM, 1)))
        q_box = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16),
            (HEADS, 64),
            (0, 1),
        )
        q_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q, q_box, (HEADS, 64)
        )

        pages = cute.make_tensor(
            pages_ptr, cute.make_layout((DIM, 128, num_pages), stride=(1, DIM, page_stride))
        )
        win_atoms = []
        for i in cutlass.range_constexpr(len(self.history_tiles)):
            rows = self.history_tiles[i]
            box = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((64, rows, 1)),
            )
            atom, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), pages, box, (64, rows, 1)
            )
            win_atoms.append(atom)
        win_atom = tuple(win_atoms)

        d_rows = 1
        draft = cute.make_tensor(
            draft_ptr, cute.make_layout((DIM, d_rows, batch_size), stride=(1, DIM, 8 * DIM))
        )
        draft_box = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.MN_SW128, BFloat16),
            (64, K64_DRAFT_KEYS, 1),
            (0, 1, 2),
        )
        draft_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), draft, draft_box, (64, K64_DRAFT_KEYS, 1)
        )

        out = cute.make_tensor(
            o_tensor.iterator, cute.make_layout((total_q_rows, DIM), stride=(DIM, 1))
        )
        o_box = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16),
            (HEADS, 64),
            (0, 1),
        )
        o_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out, o_box, (HEADS, 64)
        )

        K = OperandMajorMode.K
        MN = OperandMajorMode.MN
        qk_mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, K, K, Float32, tcgen05.CtaGroup.ONE, (HEADS, K64_KEYS)
        )
        qk_draft_mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, K, K, Float32, tcgen05.CtaGroup.ONE, (HEADS, K64_DRAFT_KEYS)
        )
        pv_mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, MN, K, Float32, tcgen05.CtaGroup.ONE, (64, HEADS)
        )

        scale_log2 = softmax_scale * Float32(LOG2E)
        self.kernel(
            q_atom,
            win_atom,
            draft_atom,
            o_atom,
            qk_mma,
            qk_draft_mma,
            pv_mma,
            page_table_ptr,
            cache_seqs_ptr,
            valid_len_ptr,
            capacities_ptr,
            attn_sink_ptr,
            inverse_rope_freqs_ptr,
            batch_size,
            table_stride,
            scale_log2,
        ).launch(grid=[self.num_ctas, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(
        self,
        q_atom: cute.CopyAtom,
        win_atom: tuple,
        draft_atom: cute.CopyAtom,
        o_atom: cute.CopyAtom,
        qk_mma: cute.TiledMma,
        qk_draft_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        page_table_ptr: cute.Pointer,
        cache_seqs_ptr: cute.Pointer,
        valid_len_ptr: cute.Pointer,
        capacities_ptr: cute.Pointer,
        attn_sink_ptr: cute.Pointer,
        inverse_rope_freqs_ptr: cute.Pointer,
        batch_size: Int32,
        table_stride: Int64,
        scale_log2: Float32,
    ) -> None:
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        bars = smem.allocate_array(Int64, K64_NUM_BARS, byte_alignment=8)
        tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)
        cfac = smem.allocate_array(Float32, 4 * HEADS, byte_alignment=16)
        cflag = smem.allocate_array(Int32, 4 * 4, byte_alignment=16)
        estat = smem.allocate_array(Float32, 2 * HEADS, byte_alignment=16)
        einv = smem.allocate_array(Float32, 2 * HEADS, byte_alignment=16)
        ecs = smem.allocate_array(Float32, 2 * 64, byte_alignment=16)

        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        mn128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.MN_SW128, BFloat16)
        kint = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_INTER, BFloat16)

        q_layout = cute.tile_to_shape(k128, (HEADS, DIM), (0, 1))
        kw_layout = cute.tile_to_shape(k128, (K64_KEYS, DIM, 2), (0, 1, 2))
        vtw_layout = cute.tile_to_shape(mn128, (64, K64_KEYS, 2 * DIM_CHUNKS), (1, 0, 2))
        kd_layout = cute.tile_to_shape(k128, (K64_DRAFT_KEYS, DIM), (0, 1))
        vtd_layout = cute.tile_to_shape(mn128, (64, K64_DRAFT_KEYS, DIM_CHUNKS), (1, 0, 2))
        p_layout = cute.tile_to_shape(kint, (HEADS, K64_KEYS), (0, 1))
        pd_layout = cute.tile_to_shape(kint, (HEADS, K64_DRAFT_KEYS), (0, 1))

        sQ = smem.allocate_tensor(BFloat16, q_layout.outer, 1024, q_layout.inner)
        sKW = smem.allocate_tensor(BFloat16, kw_layout.outer, 1024, kw_layout.inner)
        sVtW = cute.make_tensor(sKW.iterator, vtw_layout.outer)
        sKD = smem.allocate_tensor(BFloat16, kd_layout.outer, 1024, kd_layout.inner)
        sVtD = cute.make_tensor(sKD.iterator, vtd_layout.outer)
        sP = smem.allocate_tensor(BFloat16, p_layout.outer, 1024, p_layout.inner)
        sPD = cute.make_tensor(sP.iterator, pd_layout.outer)
        sO = smem.allocate_array(cutlass.Uint8, OBUF_BYTES, byte_alignment=1024)

        if warp == 0:
            if lane == 0:
                for b in cutlass.range_constexpr(8):
                    cute.arch.mbarrier_init(bars + b, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(bars + K64_S_FULL + b, 1)
                    cute.arch.mbarrier_init(bars + K64_S_EMPTY + b, 4)
                    cute.arch.mbarrier_init(bars + K64_EPI_FULL + b, 4)
                    cute.arch.mbarrier_init(bars + K64_EPI_EMPTY + b, 4)
                for b in cutlass.range_constexpr(4):
                    cute.arch.mbarrier_init(bars + K64_STAT_FULL + b, 4)
                    cute.arch.mbarrier_init(bars + K64_STAT_EMPTY + b, 4)
                cute.arch.mbarrier_init(bars + K64_P_FULL, 4)
                cute.arch.mbarrier_init(bars + K64_P_EMPTY, 1)
                cute.arch.mbarrier_init(bars + K64_O_DONE, 1)
                cute.arch.mbarrier_init(bars + K64_O_READY, 1)
                cute.arch.mbarrier_init(bars + K64_O_FULL, 1)
                for b in cutlass.range_constexpr(O_SLOTS):
                    cute.arch.mbarrier_init(bars + K64_O_FREE + b, 4)
                cute.arch.mbarrier_init_fence()

        if warp == QK_WARP:
            cute.arch.alloc_tmem(512, tmem_holder, arch=self.arch)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05_before_thread_sync()

        if (warp == TMA_WARP) & (lane == 0):
            cpasync.prefetch_descriptor(q_atom)
            for i in cutlass.range_constexpr(len(self.history_tiles)):
                cpasync.prefetch_descriptor(win_atom[i])
            cpasync.prefetch_descriptor(draft_atom)
            cpasync.prefetch_descriptor(o_atom)

        cute.arch.sync_threads()
        tcgen05_after_thread_sync()
        if cutlass.const_expr(self.pdl):
            griddepcontrol_wait()

        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder)
        tmem_base = cute.make_tensor(tmem_holder, cute.make_layout(1))[0]

        thr_qk = qk_mma.get_slice(0)
        thr_qkd = qk_draft_mma.get_slice(0)
        thr_pv = pv_mma.get_slice(0)
        tCrQ = qk_mma.make_fragment_A(thr_qk.partition_A(sQ))
        tCrKW = qk_mma.make_fragment_B(thr_qk.partition_B(sKW))
        tCrQD = qk_draft_mma.make_fragment_A(thr_qkd.partition_A(sQ))
        tCrKD = qk_draft_mma.make_fragment_B(thr_qkd.partition_B(sKD))
        tCrVtW = pv_mma.make_fragment_A(thr_pv.partition_A(sVtW))
        tCrPt = pv_mma.make_fragment_B(thr_pv.partition_B(sP))
        tCrVtD = pv_mma.make_fragment_A(thr_pv.partition_A(sVtD))
        tCrPtD = pv_mma.make_fragment_B(thr_pv.partition_B(sPD))
        tS_layout = qk_mma.make_fragment_C(qk_mma.partition_shape_C((HEADS, K64_KEYS))).layout
        tSD_layout = qk_draft_mma.make_fragment_C(
            qk_draft_mma.partition_shape_C((HEADS, K64_DRAFT_KEYS))
        ).layout
        tO_layout = pv_mma.make_fragment_C(pv_mma.partition_shape_C((64, HEADS))).layout

        total_work = batch_size

        if warp >= QK_WARP:
            cute.arch.setmaxregister_decrease(40)
            if warp == TMA_WARP:
                self.load_tma(
                    q_atom,
                    win_atom,
                    draft_atom,
                    sQ,
                    sKW,
                    sKD,
                    bars,
                    page_table_ptr,
                    table_stride,
                    cache_seqs_ptr,
                    valid_len_ptr,
                    capacities_ptr,
                    total_work,
                )
            if warp == QK_WARP:
                self.mma_qk(
                    qk_mma,
                    qk_draft_mma,
                    tCrQ,
                    tCrKW,
                    tCrQD,
                    tCrKD,
                    tmem_ptr,
                    tS_layout,
                    tSD_layout,
                    bars,
                    total_work,
                )
            if warp == PV_WARP:
                self.mma_pv(
                    pv_mma,
                    tCrVtW,
                    tCrPt,
                    tCrVtD,
                    tCrPtD,
                    tmem_ptr,
                    tO_layout,
                    cflag,
                    bars,
                    total_work,
                )
        else:
            cute.arch.setmaxregister_increase(208)
            if warp < CO_WARP0:
                self.softmax(
                    tmem_base,
                    sP,
                    cfac,
                    cflag,
                    estat,
                    bars,
                    cache_seqs_ptr,
                    valid_len_ptr,
                    capacities_ptr,
                    attn_sink_ptr,
                    scale_log2,
                    total_work,
                )
            else:
                self.correction(
                    tmem_base,
                    cfac,
                    cflag,
                    estat,
                    einv,
                    ecs,
                    sO,
                    o_atom,
                    bars,
                    inverse_rope_freqs_ptr,
                    total_work,
                )

        cute.arch.sync_threads()
        if warp == QK_WARP:
            cute.arch.dealloc_tmem(tmem_ptr, 512, arch=self.arch)
        if cutlass.const_expr(self.pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def wait(self, bar: cute.Pointer, phase: Int32) -> None:
        mbar_wait(bar.toint(), phase)

    @cute.jit
    def warp_arrive(self, bar: cute.Pointer) -> None:
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(bar)

    @cute.jit
    def load_history(
        self,
        atoms: tuple,
        base: Int32,
        bar: cute.Pointer,
        table: cute.Tensor,
        end: Int32,
        start: Int32,
        limit: Int32,
        ring_page: Int32,
        first: cutlass.Constexpr,
    ) -> None:
        """Split a cyclic tile at the page boundary and zero-fill all invalid rows."""
        cute.arch.mbarrier_arrive_and_expect_tx(bar, K64_WIN_BYTES)
        row = Int32(0)
        if ring_page >= 0:
            # A full rolling window aliases both page-table columns.
            for c in cutlass.range_constexpr(DIM_CHUNKS):
                tma_load_3d_ef(
                    atoms[-1], base + c * K64_KEYS * 128, bar.toint(), c * 64, first, ring_page
                )
            row = Int32(K64_KEYS)
        while row < K64_KEYS:
            col = first + row
            pos = end - 1 - ((end - 1 - col + 128) % 128)
            page = Int32(-1)
            count = min(K64_KEYS - row, end - pos)
            if pos < start:
                count = min(count, start - pos)
            elif pos < limit:
                page = table[pos // 128]
                count = min(count, limit - pos)
            # A negative page selects TMA out-of-bounds zero fill. This prevents
            # masked NaNs from entering PV, even for an empty history.
            for i in cutlass.range_constexpr(len(self.history_tiles)):
                idx = len(self.history_tiles) - 1 - i
                rows = self.history_tiles[idx]
                if count >= rows and row % rows == 0:
                    for c in cutlass.range_constexpr(DIM_CHUNKS):
                        tma_load_3d_ef(
                            atoms[idx],
                            base + (c * K64_KEYS + row) * 128,
                            bar.toint(),
                            c * 64,
                            first + row,
                            page,
                        )
                    row = row + rows
                    count = Int32(0)

    @cute.jit
    def load_tma(
        self,
        q_atom: cute.CopyAtom,
        win_atom: tuple,
        draft_atom: cute.CopyAtom,
        sQ: cute.Tensor,
        sKW: cute.Tensor,
        sKD: cute.Tensor,
        bars: cute.Pointer,
        page_table_ptr: cute.Pointer,
        table_stride: Int64,
        cache_seqs_ptr: cute.Pointer,
        valid_len_ptr: cute.Pointer,
        capacities_ptr: cute.Pointer,
        total_work: Int32,
    ) -> None:
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        if lane == 0:
            q_base = sQ.iterator.toint()
            kw0_base = sKW.iterator.toint()
            kw1_base = kw0_base + K64_WIN_BYTES
            kd_base = sKD.iterator.toint()
            pt_base = page_table_ptr.toint()
            wi = Int32(0)
            tok_it = Int32(0)
            for w in cutlass.range(bid, total_work, nblk, unroll=1):
                b = w
                table = cute.make_tensor(
                    cute.make_ptr(
                        Int32, pt_base + Int64(b) * table_stride * 4, cute.AddressSpace.gmem
                    ),
                    cute.make_layout(table_stride),
                )
                end = Int32(cute.make_tensor(cache_seqs_ptr, cute.make_layout(total_work))[b])
                length = Int32(cute.make_tensor(valid_len_ptr, cute.make_layout(total_work))[b])
                capacity = Int32(cute.make_tensor(capacities_ptr, cute.make_layout(total_work))[b])
                start = max(0, end - min(128, max(0, length)))
                limit = min(end, capacity)
                ring_page = Int32(-1)
                if limit - start == 128:
                    page = table[start // 128]
                    if page == table[(limit - 1) // 128]:
                        ring_page = page
                if tok_it > 0:
                    self.wait(bars + K64_Q_EMPTY, (tok_it - 1) & 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars + K64_Q_FULL, Q_BYTES)
                q_row0 = b * HEADS
                for c in cutlass.range_constexpr(DIM_CHUNKS):
                    _tma_load_tile_evict_first(
                        q_atom,
                        q_base + c * (HEADS * 64 * 2),
                        (bars + K64_Q_FULL).toint(),
                        c * 64,
                        q_row0,
                    )
                tok_it = tok_it + 1

                if wi > 0:
                    self.wait(bars + K64_KV_EMPTY0, (wi - 1) & 1)
                self.load_history(
                    win_atom, kw0_base, bars + K64_KV_FULL0, table, end, start, limit, ring_page, 0
                )
                if wi > 0:
                    self.wait(bars + K64_KV_EMPTY1, (wi - 1) & 1)
                self.load_history(
                    win_atom, kw1_base, bars + K64_KV_FULL1, table, end, start, limit, ring_page, 64
                )
                if wi > 0:
                    self.wait(bars + K64_KV_EMPTYD, (wi - 1) & 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars + K64_KV_FULLD, K64_DRAFT_BYTES)
                for c in cutlass.range_constexpr(DIM_CHUNKS):
                    tma_load_3d_ef(
                        draft_atom,
                        kd_base + c * (K64_DRAFT_KEYS * 64 * 2),
                        (bars + K64_KV_FULLD).toint(),
                        c * 64,
                        0,
                        b,
                    )

                wi = wi + 1

    @cute.jit
    def mma_qk(
        self,
        qk_mma: cute.TiledMma,
        qk_draft_mma: cute.TiledMma,
        tCrQ: cute.Tensor,
        tCrKW: cute.Tensor,
        tCrQD: cute.Tensor,
        tCrKD: cute.Tensor,
        tmem_ptr: cute.Pointer,
        tS_layout: cute.Layout,
        tSD_layout: cute.Layout,
        bars: cute.Pointer,
        total_work: Int32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        wi = Int32(0)
        tok_it = Int32(0)
        g = Int32(0)
        for w in cutlass.range(bid, total_work, nblk, unroll=1):
            self.wait(bars + K64_Q_FULL, tok_it & 1)
            self.wait(bars + K64_KV_FULL0, wi & 1)
            b0 = g % 2
            if g >= 2:
                self.wait(bars + K64_S_EMPTY + b0, (g // 2 - 1) & 1)
            tcgen05_after_thread_sync()
            tS0 = cute.make_tensor(tmem_ptr + b0 * (16 * 65536), tS_layout)
            qk_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(DIM // 16):
                cute.gemm(qk_mma, tS0, tCrQ[None, None, kb], tCrKW[None, None, kb, 0], tS0)
                qk_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(bars + K64_S_FULL + b0)
            g = g + 1

            self.wait(bars + K64_KV_FULL1, wi & 1)
            b1 = g % 2
            if g >= 2:
                self.wait(bars + K64_S_EMPTY + b1, (g // 2 - 1) & 1)
            tcgen05_after_thread_sync()
            tS1 = cute.make_tensor(tmem_ptr + b1 * (16 * 65536), tS_layout)
            qk_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(DIM // 16):
                cute.gemm(qk_mma, tS1, tCrQ[None, None, kb], tCrKW[None, None, kb, 1], tS1)
                qk_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(bars + K64_S_FULL + b1)
            g = g + 1

            self.wait(bars + K64_KV_FULLD, wi & 1)
            bd = g % 2
            if g >= 2:
                self.wait(bars + K64_S_EMPTY + bd, (g // 2 - 1) & 1)
            tcgen05_after_thread_sync()
            tSD = cute.make_tensor(tmem_ptr + bd * (16 * 65536), tSD_layout)
            qk_draft_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(DIM // 16):
                cute.gemm(qk_draft_mma, tSD, tCrQD[None, None, kb], tCrKD[None, None, kb], tSD)
                qk_draft_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(bars + K64_S_FULL + bd)
                tcgen05.commit(bars + K64_Q_EMPTY)
            g = g + 1
            tok_it = tok_it + 1
            wi = wi + 1

    @cute.jit
    def mma_pv(
        self,
        pv_mma: cute.TiledMma,
        tCrVtW: cute.Tensor,
        tCrPt: cute.Tensor,
        tCrVtD: cute.Tensor,
        tCrPtD: cute.Tensor,
        tmem_ptr: cute.Pointer,
        tO_layout: cute.Layout,
        cflag: cute.Pointer,
        bars: cute.Pointer,
        total_work: Int32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        flags = cute.make_tensor(cflag, cute.make_layout(4 * 4))
        tok_it = Int32(0)
        p_it = Int32(0)
        rs_it = Int32(0)
        nr = Int32(0)
        for w in cutlass.range(bid, total_work, nblk, unroll=1):
            self.wait(bars + K64_P_FULL, p_it & 1)
            for c in cutlass.range_constexpr(4):
                u = tok_it * 4 + c
                slot = u % O_SLOTS
                if u >= O_SLOTS:
                    self.wait(bars + K64_O_FREE + slot, (u // O_SLOTS - 1) & 1)
                tcgen05_after_thread_sync()
                tO0 = cute.make_tensor(tmem_ptr + O_COL0 + 64 * slot, tO_layout)
                tO1 = cute.make_tensor(tmem_ptr + O_COL0 + 64 * slot + (16 * 65536), tO_layout)
                pv_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kk in cutlass.range_constexpr(K64_KEYS // 16):
                    cute.gemm(
                        pv_mma, tO0, tCrVtW[None, None, kk, 2 * c], tCrPt[None, None, kk], tO0
                    )
                    pv_mma.set(tcgen05.Field.ACCUMULATE, True)
                pv_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kk in cutlass.range_constexpr(K64_KEYS // 16):
                    cute.gemm(
                        pv_mma, tO1, tCrVtW[None, None, kk, 2 * c + 1], tCrPt[None, None, kk], tO1
                    )
                    pv_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(bars + K64_P_EMPTY)
                tcgen05.commit(bars + K64_KV_EMPTY0)
            p_it = p_it + 1

            # Tile 1: win1 PV
            self.wait(bars + K64_P_FULL, p_it & 1)
            tcgen05_after_thread_sync()
            for c in cutlass.range_constexpr(4):
                slot = (tok_it * 4 + c) % O_SLOTS
                tO0 = cute.make_tensor(tmem_ptr + O_COL0 + 64 * slot, tO_layout)
                tO1 = cute.make_tensor(tmem_ptr + O_COL0 + 64 * slot + (16 * 65536), tO_layout)
                pv_mma.set(tcgen05.Field.ACCUMULATE, True)
                for kk in cutlass.range_constexpr(K64_KEYS // 16):
                    cute.gemm(
                        pv_mma,
                        tO0,
                        tCrVtW[None, None, kk, DIM_CHUNKS + 2 * c],
                        tCrPt[None, None, kk],
                        tO0,
                    )
                for kk in cutlass.range_constexpr(K64_KEYS // 16):
                    cute.gemm(
                        pv_mma,
                        tO1,
                        tCrVtW[None, None, kk, DIM_CHUNKS + 2 * c + 1],
                        tCrPt[None, None, kk],
                        tO1,
                    )
            with cute.arch.elect_one():
                tcgen05.commit(bars + K64_P_EMPTY)
                tcgen05.commit(bars + K64_KV_EMPTY1)
            p_it = p_it + 1

            # Tile 2: draft PV
            self.wait(bars + K64_P_FULL, p_it & 1)
            fsd = rs_it % 4
            needd = flags[fsd * 4] | flags[fsd * 4 + 1] | flags[fsd * 4 + 2] | flags[fsd * 4 + 3]
            if needd != 0:
                with cute.arch.elect_one():
                    tcgen05.commit(bars + K64_O_DONE)
                self.wait(bars + K64_O_READY, nr & 1)
                nr = nr + 1
            rs_it = rs_it + 1
            tcgen05_after_thread_sync()
            for c in cutlass.range_constexpr(4):
                slot = (tok_it * 4 + c) % O_SLOTS
                tO0 = cute.make_tensor(tmem_ptr + O_COL0 + 64 * slot, tO_layout)
                tO1 = cute.make_tensor(tmem_ptr + O_COL0 + 64 * slot + (16 * 65536), tO_layout)
                pv_mma.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(pv_mma, tO0, tCrVtD[None, None, 0, 2 * c], tCrPtD[None, None, 0], tO0)
                cute.gemm(pv_mma, tO1, tCrVtD[None, None, 0, 2 * c + 1], tCrPtD[None, None, 0], tO1)
            with cute.arch.elect_one():
                tcgen05.commit(bars + K64_P_EMPTY)
                tcgen05.commit(bars + K64_O_FULL)
                tcgen05.commit(bars + K64_KV_EMPTYD)
            p_it = p_it + 1
            tok_it = tok_it + 1

    @cute.jit
    def softmax(
        self,
        tmem_base: Int32,
        sP: cute.Tensor,
        cfac: cute.Pointer,
        cflag: cute.Pointer,
        estat: cute.Pointer,
        bars: cute.Pointer,
        cache_seqs_ptr: cute.Pointer,
        valid_len_ptr: cute.Pointer,
        capacities_ptr: cute.Pointer,
        attn_sink_ptr: cute.Pointer,
        scale_log2: Float32,
        total_work: Int32,
    ) -> None:
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        neg_inf = Float32(-math.inf)
        q = warp - SM_WARP0
        kh = lane // 16
        row = q * 16 + (lane % 16)

        pos_t = cute.make_tensor(cache_seqs_ptr, cute.make_layout(total_work))
        vlen_t = cute.make_tensor(valid_len_ptr, cute.make_layout(total_work))
        cap_t = cute.make_tensor(capacities_ptr, cute.make_layout(total_work))
        sinks = cute.make_tensor(attn_sink_ptr, cute.make_layout(HEADS))
        my_sink_s = sinks[row] * Float32(LOG2E) / scale_log2

        fac = cute.make_tensor(cfac, cute.make_layout(4 * HEADS))
        flags = cute.make_tensor(cflag, cute.make_layout(4 * 4))
        es = cute.make_tensor(estat, cute.make_layout(2 * HEADS))

        p_base = sP.iterator.toint() + row * 16 + (4 * kh) * 1024
        rS0 = cute.make_rmem_tensor((32,), Float32)
        rS1 = cute.make_rmem_tensor((32,), Float32)

        g = Int32(0)
        p_it = Int32(0)
        tok_it = Int32(0)
        rs_it = Int32(0)

        for w in cutlass.range(bid, total_work, nblk, unroll=1):
            b = w
            pos = Int32(pos_t[b])
            vlen_raw = Int32(vlen_t[b])
            cap = Int32(cap_t[b])
            vlen = vlen_raw
            if vlen < 0:
                vlen = Int32(0)
            p_clip = pos
            if p_clip > 128:
                p_clip = Int32(128)
            if vlen > p_clip:
                vlen = p_clip
            if cap <= 0:
                vlen = Int32(0)
            full_win = (vlen >= 128) & (cap >= pos)

            b0 = g % 2
            b1 = (g + 1) % 2
            self.wait(bars + K64_S_FULL + b0, (g // 2) & 1)
            tcgen05_after_thread_sync()
            v0, max0 = tmem_ld_red_16x32bx2_x32(tmem_base + ((q * 32 + b0 * 16) << 16))
            for k in cutlass.range_constexpr(32):
                rS0[k] = v0[k]
            tcgen05_before_thread_sync()
            self.warp_arrive(bars + K64_S_EMPTY + b0)

            if not full_win:
                keep_branch()
                for k in cutlass.range_constexpr(32):
                    col = kh * 32 + k
                    age = (pos - 1 - col + 128) % 128
                    if (age >= vlen) | (pos - 1 - age >= cap):
                        rS0[k] = neg_inf
                max0 = tree_max([rS0[k] for k in range(32)])

            self.wait(bars + K64_S_FULL + b1, ((g + 1) // 2) & 1)
            tcgen05_after_thread_sync()
            v1, max1 = tmem_ld_red_16x32bx2_x32(tmem_base + ((q * 32 + b1 * 16) << 16))
            for k in cutlass.range_constexpr(32):
                rS1[k] = v1[k]
            tcgen05_before_thread_sync()
            self.warp_arrive(bars + K64_S_EMPTY + b1)
            if not full_win:
                keep_branch()
                for k in cutlass.range_constexpr(32):
                    col = 64 + kh * 32 + k
                    age = (pos - 1 - col + 128) % 128
                    if (age >= vlen) | (pos - 1 - age >= cap):
                        rS1[k] = neg_inf
                max1 = tree_max([rS1[k] for k in range(32)])

            m_win = cute.arch.fmax(my_sink_s, cute.arch.fmax(max0, max1))
            m_win = cute.arch.fmax(m_win, cute.arch.shuffle_sync_bfly(m_win, offset=16))
            # An empty window with a disabled sink has zero mass. Use a finite
            # shift for its exponentials. Keep -inf for the draft merge below.
            shift = Float32(0.0) if m_win == neg_inf else m_win
            neg_m_scaled = (Float32(0.0) - shift) * scale_log2
            l_sum = cute.math.exp2((my_sink_s - shift) * scale_log2, fastmath=True) * Float32(0.5)

            if p_it > 0:
                self.wait(bars + K64_P_EMPTY, (p_it - 1) & 1)
            for u in cutlass.range_constexpr(4):
                ws = []
                for j in cutlass.range_constexpr(4):
                    p0 = exp2_f32_fma(rS0[8 * u + 2 * j], scale_log2, neg_m_scaled)
                    p1 = exp2_f32_fma(rS0[8 * u + 2 * j + 1], scale_log2, neg_m_scaled)
                    rS0[8 * u + 2 * j] = p0
                    rS0[8 * u + 2 * j + 1] = p1
                    ws.append(pack_bf16x2_f32(p0, p1))
                st_shared_v4(p_base + u * 1024, ws[0], ws[1], ws[2], ws[3])
            cute.arch.fence_view_async_shared()
            tcgen05_before_thread_sync()
            self.warp_arrive(bars + K64_P_FULL)
            p_it = p_it + 1

            self.wait(bars + K64_P_EMPTY, (p_it - 1) & 1)
            for u in cutlass.range_constexpr(4):
                ws = []
                for j in cutlass.range_constexpr(4):
                    p0 = exp2_f32_fma(rS1[8 * u + 2 * j], scale_log2, neg_m_scaled)
                    p1 = exp2_f32_fma(rS1[8 * u + 2 * j + 1], scale_log2, neg_m_scaled)
                    rS1[8 * u + 2 * j] = p0
                    rS1[8 * u + 2 * j + 1] = p1
                    ws.append(pack_bf16x2_f32(p0, p1))
                st_shared_v4(p_base + u * 1024, ws[0], ws[1], ws[2], ws[3])
            cute.arch.fence_view_async_shared()
            tcgen05_before_thread_sync()
            self.warp_arrive(bars + K64_P_FULL)
            p_it = p_it + 1

            # Match the two N partitions of the paged kernel. Each lane holds
            # half of each tile. Exchange the inner halves, then sum even and
            # odd columns separately in increasing order before adding the sink.
            amounts = cute.make_rmem_tensor((64,), Float32)
            for j in cutlass.range_constexpr(32):
                inner = rS1[j] if kh == 0 else rS0[j]
                peer = cute.arch.shuffle_sync_bfly(inner, offset=16)
                amounts[j] = rS0[j] if kh == 0 else peer
                amounts[j + 32] = peer if kh == 0 else rS1[j]
            total = (0.0, 0.0)
            for j in cutlass.range_constexpr(0, 64, 2):
                total = cute.arch.add_packed_f32x2(total, (amounts[j], amounts[j + 1]))
            l_sum = total[0] + total[1] + l_sum

            # Draft tile
            bd = (g + 2) % 2
            self.wait(bars + K64_S_FULL + bd, ((g + 2) // 2) & 1)
            tcgen05_after_thread_sync()
            vd = tmem_ld_16x32bx2_x8(tmem_base + ((q * 32 + bd * 16) << 16))
            tcgen05_before_thread_sync()
            self.warp_arrive(bars + K64_S_EMPTY + bd)

            # Only column zero of the draft is live. Both halves must
            # apply the same rescale before the epilogue exchanges their sums.
            draft_score = vd[0] if kh == 0 else neg_inf
            maxd = cute.arch.fmax(draft_score, cute.arch.shuffle_sync_bfly(draft_score, offset=16))
            m_new = cute.arch.fmax(m_win, maxd)
            factor = cute.math.exp2((m_win - m_new) * scale_log2, fastmath=True)

            fsd = rs_it % 4
            if rs_it >= 4:
                self.wait(bars + K64_STAT_EMPTY + fsd, ((rs_it - 4) // 4) & 1)
            if kh == 0:
                fac[fsd * HEADS + row] = factor
            _mvd_b = cute.arch.vote_any_sync(factor != Float32(1.0))
            mvd = Int32(0)
            if _mvd_b:
                mvd = Int32(1)
            if lane == 0:
                flags[fsd * 4 + q] = mvd
            self.warp_arrive(bars + K64_STAT_FULL + fsd)
            rs_it = rs_it + 1

            neg_md = (Float32(0.0) - m_new) * scale_log2
            self.wait(bars + K64_P_EMPTY, (p_it - 1) & 1)
            p = exp2_f32_fma(draft_score, scale_log2, neg_md)
            l_sum = p + l_sum * factor
            zero = Int32(0)
            st_shared_v4(
                sP.iterator.toint() + kh * 1024 + row * 16,
                pack_bf16x2_f32(p, Float32(0.0)),
                zero,
                zero,
                zero,
            )
            cute.arch.fence_view_async_shared()
            tcgen05_before_thread_sync()
            self.warp_arrive(bars + K64_P_FULL)
            p_it = p_it + 1

            l_tot = l_sum + cute.arch.shuffle_sync_bfly(l_sum, offset=16)
            eb = tok_it % 2
            if tok_it >= 2:
                self.wait(bars + K64_EPI_EMPTY + eb, ((tok_it - 2) // 2) & 1)
            if kh == 0:
                es[eb * HEADS + row] = l_tot
            self.warp_arrive(bars + K64_EPI_FULL + eb)

            g = g + 3
            tok_it = tok_it + 1

    @cute.jit
    def correction(
        self,
        tmem_base: Int32,
        cfac: cute.Pointer,
        cflag: cute.Pointer,
        estat: cute.Pointer,
        einv: cute.Pointer,
        ecs: cute.Pointer,
        sO: cute.Pointer,
        o_atom: cute.CopyAtom,
        bars: cute.Pointer,
        inverse_rope_freqs_ptr: cute.Pointer,
        total_work: Int32,
    ) -> None:
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        q = warp - CO_WARP0
        tid = q * 32 + lane

        fac = cute.make_tensor(cfac, cute.make_layout(4 * HEADS))
        flags = cute.make_tensor(cflag, cute.make_layout(4 * 4))
        es = cute.make_tensor(estat, cute.make_layout(2 * HEADS))
        inv_t = cute.make_tensor(einv, cute.make_layout(2 * HEADS))
        cs_t = cute.make_tensor(ecs, cute.make_layout(2 * 64))
        freqs_g = cute.make_tensor(inverse_rope_freqs_ptr, cute.make_layout(total_work * 64))

        lane_addr = (q * 32) << 16
        inv_base = einv.toint()
        o_base = sO.toint()

        st_r = lane % 8
        st_m = lane // 8
        st_off = [
            (2 * kp + st_m // 2) * 1024 + st_r * 128 + (((2 * q + (st_m % 2)) ^ st_r) * 16)
            for kp in range(4)
        ]
        is_im = (lane & 4) != 0
        pair0 = 8 * q + (lane // 8)
        pair1 = pair0 + 4

        tok_it = Int32(0)
        rs_it = Int32(0)
        nr = Int32(0)
        for w in cutlass.range(bid, total_work, nblk, unroll=1):
            b = w
            fs = rs_it % 4
            self.wait(bars + K64_STAT_FULL + fs, (rs_it // 4) & 1)
            need = flags[fs * 4] | flags[fs * 4 + 1] | flags[fs * 4 + 2] | flags[fs * 4 + 3]
            if need != 0:
                self.wait(bars + K64_O_DONE, nr & 1)
                tcgen05_after_thread_sync()
                cb = [
                    tmem_base + O_COL0 + 64 * ((tok_it * 4 + c) % O_SLOTS) + lane_addr
                    for c in range(4)
                ]
                for ch in cutlass.range_constexpr(HEADS // 8):
                    f = [fac[fs * HEADS + ch * 8 + i] for i in range(8)]
                    moved = (
                        (f[0] != Float32(1.0))
                        | (f[1] != Float32(1.0))
                        | (f[2] != Float32(1.0))
                        | (f[3] != Float32(1.0))
                        | (f[4] != Float32(1.0))
                        | (f[5] != Float32(1.0))
                        | (f[6] != Float32(1.0))
                        | (f[7] != Float32(1.0))
                    )
                    if moved:
                        v = tmem_ld_32x32b_x8_x4(
                            cb[0] + ch * 8, cb[1] + ch * 8, cb[2] + ch * 8, cb[3] + ch * 8
                        )
                        tmem_st_32x32b_x8_x4(
                            cb[0] + ch * 8,
                            cb[1] + ch * 8,
                            cb[2] + ch * 8,
                            cb[3] + ch * 8,
                            [v[8 * c + i] * f[i] for c in range(4) for i in range(8)],
                        )
                tmem_wait_st()
                tcgen05_before_thread_sync()
                cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)
                if tid == 0:
                    cute.arch.mbarrier_arrive(bars + K64_O_READY)
                nr = nr + 1
            self.warp_arrive(bars + K64_STAT_EMPTY + fs)
            rs_it = rs_it + 1

            eb = tok_it % 2
            self.wait(bars + K64_EPI_FULL + eb, (tok_it // 2) & 1)
            if tid < HEADS:
                inv_t[eb * HEADS + tid] = cute.arch.rcp_approx(es[eb * HEADS + tid])
                f_off = b * 64 + tid
                cs_t[eb * 64 + tid] = freqs_g[f_off]
            cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)
            inv2 = [
                ld_shared_v2_f32x2(inv_base + (eb * HEADS + 8 * k + 2 * (lane % 4)) * 4)
                for k in range(8)
            ]
            cos0 = cs_t[eb * 64 + 2 * pair0]
            sin0 = cs_t[eb * 64 + 2 * pair0 + 1]
            cos1 = cs_t[eb * 64 + 2 * pair1]
            sin1 = cs_t[eb * 64 + 2 * pair1 + 1]
            self.warp_arrive(bars + K64_EPI_EMPTY + eb)

            self.wait(bars + K64_O_FULL, tok_it & 1)
            tcgen05_after_thread_sync()
            o_row = b * HEADS

            for c in cutlass.range_constexpr(4):
                slot = (tok_it * 4 + c) % O_SLOTS
                col = O_COL0 + 64 * slot
                addr = tmem_base + col + lane_addr
                values = tmem_ld_16x256b_x8_pair(addr, addr + (16 << 16))
                v0, v1 = values[:32], values[32:]
                tcgen05_before_thread_sync()
                self.warp_arrive(bars + K64_O_FREE + slot)

                if cutlass.const_expr(c > 0):
                    if tid == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)
                else:
                    if tok_it > 0:
                        if tid == 0:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)

                for kp in cutlass.range_constexpr(4):
                    w0 = scale_bf16x2(v0[8 * kp + 0], v0[8 * kp + 1], inv2[2 * kp])
                    w1 = scale_bf16x2(v0[8 * kp + 2], v0[8 * kp + 3], inv2[2 * kp])
                    w2 = scale_bf16x2(v0[8 * kp + 4], v0[8 * kp + 5], inv2[2 * kp + 1])
                    w3 = scale_bf16x2(v0[8 * kp + 6], v0[8 * kp + 7], inv2[2 * kp + 1])
                    stmatrix_x4_trans(o_base + st_off[kp], w0, w1, w2, w3)
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)
                if tid == 0:
                    tma_store_2d_ef(o_atom, o_base, c * 128, o_row)
                    cute.arch.cp_async_bulk_commit_group()

                if tid == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)

                if cutlass.const_expr(c < 3):
                    for kp in cutlass.range_constexpr(4):
                        w0 = scale_bf16x2(v1[8 * kp + 0], v1[8 * kp + 1], inv2[2 * kp])
                        w1 = scale_bf16x2(v1[8 * kp + 2], v1[8 * kp + 3], inv2[2 * kp])
                        w2 = scale_bf16x2(v1[8 * kp + 4], v1[8 * kp + 5], inv2[2 * kp + 1])
                        w3 = scale_bf16x2(v1[8 * kp + 6], v1[8 * kp + 7], inv2[2 * kp + 1])
                        stmatrix_x4_trans(o_base + st_off[kp], w0, w1, w2, w3)
                else:
                    inv_s = [inv_t[eb * HEADS + 8 * k + 2 * (lane % 4)] for k in range(8)]
                    inv_s1 = [inv_t[eb * HEADS + 8 * k + 2 * (lane % 4) + 1] for k in range(8)]
                    for kp in cutlass.range_constexpr(4):
                        ws = []
                        for kk in (2 * kp, 2 * kp + 1):
                            r0 = 4 * kk
                            a0 = bf16_round(v1[r0 + 0] * inv_s[kk])
                            a1 = bf16_round(v1[r0 + 1] * inv_s1[kk])
                            b0 = bf16_round(v1[r0 + 2] * inv_s[kk])
                            b1 = bf16_round(v1[r0 + 3] * inv_s1[kk])
                            pa0 = cute.arch.shuffle_sync_bfly(a0, offset=4)
                            pa1 = cute.arch.shuffle_sync_bfly(a1, offset=4)
                            pb0 = cute.arch.shuffle_sync_bfly(b0, offset=4)
                            pb1 = cute.arch.shuffle_sync_bfly(b1, offset=4)
                            ra0 = (a0 * cos0 - pa0 * sin0) if is_im else (a0 * cos0 + pa0 * sin0)
                            ra1 = (a1 * cos0 - pa1 * sin0) if is_im else (a1 * cos0 + pa1 * sin0)
                            rb0 = (b0 * cos1 - pb0 * sin1) if is_im else (b0 * cos1 + pb0 * sin1)
                            rb1 = (b1 * cos1 - pb1 * sin1) if is_im else (b1 * cos1 + pb1 * sin1)
                            ws.append(pack_bf16x2_f32(ra0, ra1))
                            ws.append(pack_bf16x2_f32(rb0, rb1))
                        stmatrix_x4_trans(o_base + st_off[kp], ws[0], ws[1], ws[2], ws[3])

                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=CO_BAR, number_of_threads=128)
                if tid == 0:
                    tma_store_2d_ef(o_atom, o_base, c * 128 + 64, o_row)
                    cute.arch.cp_async_bulk_commit_group()

            tok_it = tok_it + 1

        if tid == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=False)


DSparkAttentionSM103K64.kernel.set_name_prefix(
    DSparkAttentionSM103K64.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
