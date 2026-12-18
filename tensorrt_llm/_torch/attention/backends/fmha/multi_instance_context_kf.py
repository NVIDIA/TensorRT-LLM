# Paged FP8 context FMHA for sm_103, derived from the served multi-instance
# kernel, its host launch and Triton merge. Structural change: Q_j and P_j get their own TMEM
# columns and the four instances share two S buffers, so QK_j(t + 1) is issued as soon as softmax j
# has loaded S_j(t) and computes while softmax j works on S_j(t) (served: P over S, so QK_j(t + 1)
# waited for P.V_j(t)); QK reads Q from TMEM and only K from shared memory. Two warps issue the
# QKs (one per S buffer) and a third the P.Vs, from raw tcgen05 descriptors.

import functools

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

F8 = cutlass.Float8E4M3FN
BF16 = cutlass.BFloat16

#: Tokens per KV page, head width, query rows per instance.
PAGE = 32
D = 64
M_TILE = 128
#: int32 fields per work unit.
UNIT_FIELDS = 8
#: Page ids one load-warp lane holds per batch (one per lane).
IDS_PER_BATCH = 32
#: P = 2^(s - max + P_PRESCALE_LOG2) uses E4M3's range (max 448) with the maximum raised on every
#: increase: floor(log2(448)).
P_PRESCALE_LOG2 = 8.0
#: Diagnostic trace (``trace=True`` builds): int64 timestamps per work unit, then per-step cycle
#: counts of the first unit of CTA 0 (see ``MultiInstancePagedContextFmha``).
TRACE_FIELDS = 24
TRACE_STEPS = 64
TRACE_STEP_WORDS = 16 * TRACE_STEPS


@dsl_user_op
def _cvt_f32x4_to_e4m3x4(a, b, c, d, *, loc=None, ip=None) -> Int32:
    """Four fp32 values rounded (satfinite) to E4M3 and packed into one 32-bit word, a lowest."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
            "{\n\t.reg .b16 lo, hi;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
            "mov.b32 $0, {lo, hi};\n\t}\n",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


#: Upper word of every shared-memory MMA descriptor here: SBO 512 B (8 rows of 64 B), version 1,
#: 64B swizzle (K-major Q / K and MN-major V tiles of 64-byte rows).
DESC_HI = 0x80004020


@dsl_user_op
def _umma_pv(d_tmem, a_tmem, b_lo, acc, idesc: int, kblocks: int, *, loc=None, ip=None):
    """O (+)= P V: P (E4M3) from TMEM, V from a shared-memory descriptor, ``kblocks`` MMAs of 32
    keys (one 2 KiB page box of V and 8 TMEM columns of P each); the first accumulates iff
    ``acc`` != 0."""
    body = (
        "{\n\t.reg .pred p0, p1;\n\t.reg .b64 bd;\n\t.reg .b32 bl, ta;\n\t"
        "setp.ne.b32 p0, $3, 0;\n\tsetp.eq.b32 p1, $3, $3;\n\t"
        f"mov.b64 bd, {{$2, {hex(DESC_HI)}}};\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], bd, {hex(idesc)}, p0;\n\t"
    )
    for k in range(1, kblocks):
        body += (
            f"add.u32 bl, $2, {hex(k * 0x80)};\n\tadd.u32 ta, $1, {8 * k};\n\t"
            f"mov.b64 bd, {{bl, {hex(DESC_HI)}}};\n\t"
            f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [ta], bd, {hex(idesc)}, p1;\n\t"
        )
    body += "}\n"
    llvm.inline_asm(
        None,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (d_tmem, a_tmem, b_lo, acc)],
        body,
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbar_wait_32ns(mbar_ptr, parity, *, loc=None, ip=None):
    """Wait with a 32 ns suspend hint, between a busy test loop and CuTe's long timed wait."""
    llvm.inline_asm(
        None,
        [Int32(mbar_ptr.toint()).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred p;\n\t"
        "WAIT32_${:uid}:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, 32;\n\t"
        "@!p bra WAIT32_${:uid};\n\t}\n",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


#: S buffers shared by the instances of a CTA (TMEM pool, ``tile_n`` columns each): instances j
#: and j + 2 alternate on buffer j % 2.
NUM_SBUF = 2


@dsl_user_op
def _umma_qk_ts(d_tmem, a_tmem, b_lo, idesc: int, *, loc=None, ip=None):
    """S = Q K^T with Q (E4M3, 16 columns) in TMEM and K from a shared-memory descriptor: two
    K = 32 MMAs (Q columns a / a + 8, K descriptor k-blocks 0 / 1); D fresh."""
    llvm.inline_asm(
        None,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (d_tmem, a_tmem, b_lo)],
        "{\n\t.reg .b64 b0, b1;\n\t.reg .b32 bl, ta;\n\t"
        f"mov.b64 b0, {{$2, {hex(DESC_HI)}}};\n\t"
        "add.u32 bl, $2, 2;\n\tadd.u32 ta, $1, 8;\n\t"
        f"mov.b64 b1, {{bl, {hex(DESC_HI)}}};\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], b0, {hex(idesc)}, 0;\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [ta], b1, {hex(idesc)}, 1;\n\t"
        "}\n",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class MultiInstancePagedContextFmha:
    """Compiled per (heads, KV heads, key tile, options); sizes and pointers are runtime arguments.

    Four instances (128 query rows of one head each, the heads of one KV group) per CTA, as served.
    TMEM (512 columns): two S buffers (64 columns each), then O_j (64 columns per instance), P_j
    (E4M3, 16 columns per instance) and Q_j (E4M3, 16 columns per instance; the A operand of
    QK_j, written by softmax ``j`` from global memory once per unit). Instances j and j + 2 share
    S buffer j % 2 and alternate in it. P has its own columns, so an S buffer is free as soon as
    its softmax warpgroup has loaded the tile.

    Warps: 0 QK issue for instances 0 / 2 (and TMEM allocation), 1 TMA loads of K / V, 2 P.V
    issue, 3 QK issue for instances 1 / 3, 4 .. 19 softmax (instance (w - 4) // 4, TMEM lane
    quadrant w % 4).

    S tiles of a CTA are numbered i = 4 n + j (n the running tile index of the CTA, j the
    instance); the previous tile of buffer j % 2 is i - 2: instance j + 2's tile n - 1 (j < 2) or
    instance j - 2's tile n (j >= 2). ``s_full[j]`` (tcgen05.commit after QK_j, once per tile of
    ``j``) / ``s_empty[j]`` (one arrival per softmax warp once it has loaded its tile): QK_j(n) is
    issued after tile i - 2 was loaded; that load follows softmax ``j``'s load of S_j(n - 1), so
    ``s_full[j]`` never runs two phases ahead of its waiter. ``p_full[j]`` (one arrival per
    softmax warp after its P store) / ``p_empty[j]`` (commit after P.V_j): softmax ``j`` waits
    for P.V_j(t - 1) before it rescales O_j or overwrites P_j at step t (not at a unit's first
    step), and once after a unit's last step (drain) before its epilogue reads O_j.
    ``q_ready[j]`` (one arrival per softmax warp after its Q store, once per unit): the QK warp
    waits for it before the unit's first QK_j; softmax ``j`` rewrites Q_j only after it loaded
    its last S tile of the previous unit, i.e. after every QK_j that reads it completed.

    K / V ring order: K(t0), then per tile t: K(t + 1), V(t). A K slot is released by one commit
    of each QK warp, a V slot by two commits of the P.V warp (``kv_empty`` counts two).
    """

    arch_str = "sm_103"

    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 4,
        *,
        num_inst: int = 4,
        tile_n: int = 64,
        kv_stage: int = 12,
        rescale_cols: int = 16,
        window_left: int = -1,
        early_q: bool = False,
    ):
        #: window_left >= 0 (MUSESPARK_OPEN_MI_FMHA_SWA): sliding-window attention, row at position p sees keys p -
        #: window_left .. p; the host plan (plan_window) gives each 128-row block its first tile, and tiles that cross a
        #: row's left edge take the masked step with a lower bound as well.
        self.window_left = int(window_left)
        #: early_q: softmax j loads the next unit's Q rows during this unit and writes Q_j right after its last P of
        #: this unit (every QK_j of the unit has completed: it loaded their S), before the drain and epilogue. Bitwise.
        self.early_q = early_q
        assert num_heads % num_kv_heads == 0
        assert (num_heads // num_kv_heads) % num_inst == 0, "instances must share one KV head"
        # The pool indexing (instances j and j + 2 share buffer j % 2) needs four instances and
        # two buffers.
        assert num_inst == 4 and tile_n == 64 and NUM_SBUF == 2
        assert rescale_cols in (16, 32, 64)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.h_r = num_heads // num_kv_heads
        self.ni = num_inst
        self.tile_n = tile_n
        self.pages_per_tile = tile_n // PAGE
        self.tiles_per_batch = IDS_PER_BATCH // self.pages_per_tile
        self.slot_words = tile_n * D // 4
        self.row_words = D // 4
        self.kv_stage = kv_stage
        self.rescale_cols = rescale_cols
        self.qk_mma_tiler = (M_TILE, tile_n, D)
        self.pv_mma_tiler = (M_TILE, D, tile_n)
        # TMEM columns: S pool from 0, O_j from o_off + 64 j, P_j from p_off + tile_n / 4 j, Q_j
        # from q_off + 16 j.
        self.nsb = NUM_SBUF
        self.o_off = NUM_SBUF * tile_n
        self.p_cols = tile_n // 4
        self.p_off = self.o_off + num_inst * D
        #: Q_j (E4M3, 16 columns): the A operand of QK_j, written by softmax j once per unit.
        self.q_off = self.p_off + num_inst * self.p_cols
        assert self.q_off + num_inst * (D // 4) <= 512, "TMEM columns"

        # Warp 0 QK issue for instances 0 / 2 (and TMEM allocation), warp 1 TMA loads, warp 2 P.V
        # issue, warp 3 QK issue for instances 1 / 3, warps 4 .. 4 + 4 num_inst - 1 softmax
        # (instance (w - 4) // 4, TMEM lane quadrant w % 4).
        self.mma_warp_id = 0
        self.load_warp_id = 1
        self.pv_warp_id = 2
        self.qk_warp1_id = 3
        self.softmax_warp0 = 4
        self.num_warps = 4 * num_inst + 4
        self.threads_per_cta = 32 * self.num_warps
        launch_regs = min(256, (65536 // self.threads_per_cta) // 8 * 8)
        self.num_regs_other = 32
        softmax_regs = (launch_regs * self.threads_per_cta - 128 * self.num_regs_other) // (
            128 * num_inst
        )
        self.num_regs_softmax = min(248, softmax_regs // 8 * 8)
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.threads_per_cta
        )
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads_per_cta
        )
        self.buffer_align_bytes = 1024
        # E4M3 x E4M3 -> F32, M = 128: N / 8 in bits 17-22, M / 16 in bits 24-28, B MN-major bit 16.
        self.idesc_qk = 0x10 | ((tile_n >> 3) << 17) | ((M_TILE >> 4) << 24)
        self.idesc_pv = 0x10 | (1 << 16) | ((D >> 3) << 17) | ((M_TILE >> 4) << 24)
        self.kv_slot_desc = tile_n * D // 16

    # ------------------------------------------------------------------ host side
    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        pool_ptr: cute.Pointer,
        table_ptr: cute.Pointer,
        cu_q_ptr: cute.Pointer,
        kv_lens_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        units_ptr: cute.Pointer,
        cta_off_ptr: cute.Pointer,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        scale_qk_ptr: cute.Pointer,
        scale_o_ptr: cute.Pointer,
        total_q: Int32,
        batch: Int32,
        num_blocks: Int32,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        num_units: Int32,
        num_ctas: Int32,
        stream,
    ):
        h_q, h_k = self.num_heads, self.num_kv_heads
        o = cute.make_tensor(o_ptr, cute.make_layout((total_q, D, h_q), stride=(h_q * D, 1, D)))
        # The pool as boxes of one page of one KV head: (token 32, dim 64, box).
        kv_boxes = cute.make_tensor(
            pool_ptr, cute.make_layout((PAGE, D, h_k * num_blocks), stride=(D, 1, PAGE * D))
        )
        table = cute.make_tensor(table_ptr, cute.make_layout(batch * table_stride_b))
        cu_q = cute.make_tensor(cu_q_ptr, cute.make_layout(batch + 1))
        kv_lens = cute.make_tensor(kv_lens_ptr, cute.make_layout(batch))
        units = cute.make_tensor(units_ptr, cute.make_layout(num_units * UNIT_FIELDS))
        cta_off = cute.make_tensor(cta_off_ptr, cute.make_layout(num_ctas + 1))
        scale_qk = cute.make_tensor(scale_qk_ptr, cute.make_layout(1))
        scale_o = cute.make_tensor(scale_o_ptr, cute.make_layout(1))

        cta_group = tcgen05.CtaGroup.ONE
        K = OperandMajorMode.K
        MN = OperandMajorMode.MN
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, cta_group, self.qk_mma_tiler[:2]
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, MN, Float32, cta_group, self.pv_mma_tiler[:2], tcgen05.OperandSource.TMEM
        )
        # The K operand of one page (N = 32): the shape of one TMA box in shared memory.
        qk_box_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, cta_group, (M_TILE, PAGE)
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (qk_tiled_mma.thr_id.shape,)
        )

        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, F8, self.kv_stage
        )
        box_shape = cute.dice((M_TILE, PAGE, D), (None, 1, 1))
        box_shape = qk_box_mma.partition_shape_B(box_shape)
        box_atom = sm100_utils.make_smem_layout_atom(sm100_utils.SmemLayoutAtomKind.K_SW64, F8)
        box_smem_layout_staged = tcgen05.tile_to_mma_shape(
            box_atom, cute.append(box_shape, self.pages_per_tile * self.kv_stage), order=(1, 2, 3)
        )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        box_smem_layout = cute.select(box_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_kv, tma_tensor_kv = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, kv_boxes, box_smem_layout, (M_TILE, PAGE, D), qk_box_mma,
            self.cluster_layout_vmnk.shape,
        )  # fmt: skip
        self.kv_bytes = self.pages_per_tile * cute.size_in_bytes(F8, box_smem_layout)

        ni = self.ni

        @cute.struct
        class SharedStorage:
            kv_full: cute.struct.MemRange[Int64, self.kv_stage]
            kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
            s_full: cute.struct.MemRange[Int64, ni]
            s_empty: cute.struct.MemRange[Int64, ni]
            p_full: cute.struct.MemRange[Int64, ni]
            p_empty: cute.struct.MemRange[Int64, ni]
            q_ready: cute.struct.MemRange[Int64, ni]
            tmem_holding_buf: Int32
            sK: cute.struct.Align[
                cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            qk_box_mma,
            tma_atom_kv,
            tma_tensor_kv,
            o,
            q_ptr,
            table,
            cu_q,
            kv_lens,
            units,
            cta_off,
            part_o_ptr,
            part_ml_ptr,
            scale_qk,
            scale_o,
            table_stride_b,
            table_stride_kv,
            box_smem_layout_staged,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------ device side
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        qk_box_mma: cute.TiledMma,
        tma_atom_kv: cute.CopyAtom,
        mKV: cute.Tensor,
        mO: cute.Tensor,
        q_raw: cute.Pointer,
        table: cute.Tensor,
        cu_q: cute.Tensor,
        kv_lens: cute.Tensor,
        units: cute.Tensor,
        cta_off: cute.Tensor,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        scale_qk: cute.Tensor,
        scale_o: cute.Tensor,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        box_smem_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ni = self.ni

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_kv)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        s_empty = storage.s_empty.data_ptr()
        p_full = storage.p_full.data_ptr()
        p_empty = storage.p_empty.data_ptr()
        q_ready = storage.q_ready.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.kv_stage):
                    cute.arch.mbarrier_init(kv_full + i, 1)
                    # Released by both QK warps (K tiles) or twice by the P.V warp (V tiles).
                    cute.arch.mbarrier_init(kv_empty + i, 2)
                for i in cutlass.range_constexpr(ni):
                    cute.arch.mbarrier_init(s_full + i, 1)
                    cute.arch.mbarrier_init(s_empty + i, 4)
                    cute.arch.mbarrier_init(p_full + i, 4)
                    cute.arch.mbarrier_init(p_empty + i, 1)
                    cute.arch.mbarrier_init(q_ready + i, 4)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            arch=self.arch_str,
        )
        pipeline_init_arrive(is_relaxed=True)

        sBox = storage.sK.get_tensor(
            box_smem_layout_staged.outer, swizzle=box_smem_layout_staged.inner
        )
        ring_words = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), dtype=Int32),
            cute.make_layout(self.kv_stage * self.slot_words),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        gBox = cute.flat_divide(mKV, (PAGE, D))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_kv,
            0,
            cute.make_layout(1),
            cute.group_modes(sBox, 0, 3),
            cute.group_modes(qk_box_mma.get_slice(0).partition_B(gBox), 0, 3),
        )

        # Every role reads the unit list, cu_q / kv_lens (and the load warp Q, the table and the
        # pool) from here on, so every warp waits for the grids this launch depends on.
        cute.arch.griddepcontrol_wait()
        pipeline_init_wait()
        # The allocator rendezvous is a named barrier of the full CTA (only the allocator warp
        # executes the allocation itself).
        tmem.allocate(512)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)

        u_begin = cta_off[bidx]
        u_end = cta_off[bidx + 1]

        # //////////////////////////////////////////////////////////////// IDLE
        if warp_idx >= self.load_warp_id + 1 and warp_idx < self.softmax_warp0:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # //////////////////////////////////////////////////////////////// LOAD
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            lane = cute.arch.lane_idx()
            oob_box = cute.size(mKV, mode=[2])
            tpb = self.tiles_per_batch
            kv_idx = Int32(0)
            kv_ph = Int32(1)
            for u in cutlass.range(u_begin, u_end, 1, unroll=1):
                b = units[u * UNIT_FIELDS + 0]
                hg = units[u * UNIT_FIELDS + 2]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                num_pages = (kv_len + PAGE - 1) // PAGE
                kvh = (hg * ni) // self.h_r
                # Page ids of key tiles [tpb * bj, tpb * (bj + 1)): one K id and one V id per lane;
                # the next batch is read one batch ahead of its use.
                bj = t0 // tpb
                kid, vid = self.load_page_ids(
                    table, b, bj, num_pages, lane, table_stride_b, table_stride_kv
                )
                kid_n, vid_n = self.load_page_ids(
                    table, b, bj + 1, num_pages, lane, table_stride_b, table_stride_kv
                )
                kv_ring = (tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty)
                # K(t0), then per tile t: K(t + 1), V(t) (the MMA warp's order).
                kv_idx, kv_ph = self.load_tile(kv_ring, kid, t0, kv_idx, kv_ph)
                for t in cutlass.range(t0, t1, 1, unroll=1):
                    if t // tpb != bj:
                        bj = t // tpb
                        kid = kid_n
                        vid = vid_n
                        kid_n, vid_n = self.load_page_ids(
                            table, b, bj + 1, num_pages, lane, table_stride_b, table_stride_kv
                        )
                    kid_next = cutlass.select_((t + 1) // tpb == bj, kid, kid_n)
                    if t + 1 < t1:
                        kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, t + 1, kv_idx, kv_ph)
                    kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)

        # //////////////////////////////////////////////////////////////// QK ISSUE
        # Warp 0 issues the QKs of instances 0 / 2 (S buffer 0), warp 3 those of 1 / 3 (buffer 1).
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.qk_issue(
                0,
                tmem_ptr.toint(),
                storage,
                units,
                u_begin,
                u_end,
                (kv_full, kv_empty, s_full, s_empty, q_ready),
            )
            cute.arch.griddepcontrol_launch_dependents()
            tmem.relinquish_alloc_permit()
            self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
        if warp_idx == self.qk_warp1_id:
            self.qk_issue(
                1,
                tmem_ptr.toint(),
                storage,
                units,
                u_begin,
                u_end,
                (kv_full, kv_empty, s_full, s_empty, q_ready),
            )

        # //////////////////////////////////////////////////////////////// P.V ISSUE
        if warp_idx == self.pv_warp_id:
            tmem_base = tmem_ptr.toint()
            lane = cute.arch.lane_idx()
            kv_desc0 = ((storage.sK.data_ptr().toint() & 0x3FFFF) >> 4) | 0x10000
            kv_idx = Int32(0)
            kv_ph = Int32(0)
            p_ph = Int32(0)
            for u in cutlass.range(u_begin, u_end, 1, unroll=1):
                b = units[u * UNIT_FIELDS + 0]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                last_tile = (kv_len - 1) // self.tile_n
                # Skip K(t0).
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                for t in cutlass.range(t0, t1, 1, unroll=1):
                    if t + 1 < t1:
                        # Skip K(t + 1).
                        kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                    v_slot = kv_idx
                    cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                    if t == last_tile:
                        # Zero the V rows past the request's last key (any bytes, see the record).
                        rows_valid = kv_len - t * self.tile_n
                        if rows_valid < self.tile_n:
                            n_words = (self.tile_n - rows_valid) * self.row_words
                            base = v_slot * self.slot_words + rows_valid * self.row_words
                            for w in cutlass.range(lane, n_words, 32, unroll=1):
                                ring_words[base + w] = Int32(0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                    v_lo = kv_desc0 + v_slot * self.kv_slot_desc
                    acc = cutlass.select_(t > t0, Int32(1), Int32(0))
                    for j in cutlass.range_constexpr(ni):
                        _mbar_wait_32ns(p_full + j, p_ph)
                        with cute.arch.elect_one():
                            _umma_pv(
                                tmem_base + (self.o_off + j * D),
                                tmem_base + (self.p_off + j * self.p_cols),
                                v_lo, acc, self.idesc_pv, self.tile_n // PAGE,
                            )  # fmt: skip
                            tcgen05.commit(p_empty + j)
                    p_ph ^= 1
                    self.commit(kv_empty + v_slot)
                    self.commit(kv_empty + v_slot)

        # //////////////////////////////////////////////////////////////// SOFTMAX
        if warp_idx >= self.softmax_warp0:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            self.softmax(
                (warp_idx - self.softmax_warp0) // 4,
                tidx % 128,
                tmem_ptr,
                qk_thr_mma,
                pv_thr_mma,
                (s_full, s_empty, p_full, p_empty, q_ready),
                (units, u_begin, u_end, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, q_raw),
                (scale_qk, scale_o),
            )
            self.tmem_dealloc_barrier.arrive()
        if (warp_idx > self.mma_warp_id) & (warp_idx < self.softmax_warp0):
            self.tmem_dealloc_barrier.arrive()
        return

    # ------------------------------------------------------------------ helpers
    @cute.jit
    def ring_advance(self, idx, ph, stages: int):
        idx += 1
        if idx == stages:
            idx = Int32(0)
            ph ^= 1
        return idx, ph

    @cute.jit
    def commit(self, mbar_ptr):
        with cute.arch.elect_one():
            tcgen05.commit(mbar_ptr)

    @cute.jit
    def qk_issue(self, jp: cutlass.Constexpr, tmem_base, storage, units, u_begin, u_end, bars):
        """QK issue of instances ``jp`` and ``jp + 2`` (pool buffer ``jp``): walks the unit list
        and the K tiles of the ring (K(t0), then per tile t: K(t + 1), V(t)) like the load warp,
        and releases each K slot with one of its two commits."""
        kv_full, kv_empty, s_full, s_empty, q_ready = bars
        kv_desc0 = ((storage.sK.data_ptr().toint() & 0x3FFFF) >> 4) | 0x10000
        q_ph = Int32(0)
        kv_idx = Int32(0)
        kv_ph = Int32(0)
        # S tiles of this CTA's earlier units (the softmax warps count the same).
        n0 = Int32(0)
        for u in cutlass.range(u_begin, u_end, 1, unroll=1):
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            # Q_j of this unit is in TMEM (softmax j wrote it after loading its last S tile of
            # the previous unit).
            _mbar_wait_32ns(q_ready + jp, q_ph)
            _mbar_wait_32ns(q_ready + (jp + 2), q_ph)
            q_ph ^= 1
            for t in cutlass.range(t0, t1, 1, unroll=1):
                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                k_slot = kv_idx
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                k_lo = kv_desc0 + k_slot * self.kv_slot_desc
                self.pool_qk(tmem_base, k_lo, s_full, s_empty, jp, n0 + t - t0)
                self.pool_qk(tmem_base, k_lo, s_full, s_empty, jp + 2, n0 + t - t0)
                self.commit(kv_empty + k_slot)
                # Skip V(t - 1) (t > t0); V(t1 - 1) follows the unit's last K.
                if t > t0:
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
            n0 += t1 - t0

    @cute.jit
    def pool_qk(self, tmem_base, k_lo, s_full, s_empty, j: cutlass.Constexpr, m):
        """S_j(m) (Q_j from TMEM, K descriptor word ``k_lo``) into pool buffer ``j % 2`` once the
        buffer's previous tile was loaded (tile 4 m + j - 2: instance j + 2's tile m - 1, or
        instance j - 2's tile m); commits ``s_full[j]``. That load follows softmax j's load of
        S_j(m - 1) (its QK waited for it), so ``s_full[j]`` never runs two phases ahead. Phase -1
        of a fresh barrier (parity 1) counts as complete."""
        if cutlass.const_expr(j < 2):
            _mbar_wait_32ns(s_empty + (j + 2), (m + 1) & 1)
        else:
            _mbar_wait_32ns(s_empty + (j - 2), m & 1)
        with cute.arch.elect_one():
            _umma_qk_ts(
                tmem_base + (j % 2) * self.tile_n,
                tmem_base + (self.q_off + j * (D // 4)),
                k_lo,
                self.idesc_qk,
            )
            tcgen05.commit(s_full + j)

    @cute.jit
    def load_tile(self, kv_ring, ids, x, kv_idx, kv_ph):
        """Copy key tile ``x`` (K or V, by ``ids``) of the unit into ring slot ``kv_idx``."""
        tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty = kv_ring
        cute.arch.mbarrier_wait(kv_empty + kv_idx, kv_ph)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(kv_full + kv_idx, self.kv_bytes)
        for p in cutlass.range_constexpr(self.pages_per_tile):
            pid = cute.arch.shuffle_sync(ids, (x % self.tiles_per_batch) * self.pages_per_tile + p)
            box = cutlass.select_(pid >= 0, pid * self.num_kv_heads + kvh, oob_box)
            cute.copy(
                tma_atom_kv,
                tBgB[None, 0, 0, box],
                tBsB[None, kv_idx * self.pages_per_tile + p],
                tma_bar_ptr=kv_full + kv_idx,
            )
        return self.ring_advance(kv_idx, kv_ph, self.kv_stage)

    @cute.jit
    def load_page_ids(self, table, b, bj, num_pages, lane, stride_b, stride_kv):
        """Lane ``l``: the K and V blocks of page ``32 bj + l`` of request ``b``, -1 past its last
        page."""
        page = bj * IDS_PER_BATCH + lane
        kid = Int32(-1)
        vid = Int32(-1)
        if page < num_pages:
            kid = table[b * stride_b + page]
            vid = table[b * stride_b + stride_kv + page]
        return kid, vid

    @cute.jit
    def ex2(self, x):
        return cute.math.exp2(x, fastmath=True)

    # ------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, inst, row, tmem_ptr, qk_thr_mma, pv_thr_mma, bars, work, scales):
        """Softmax warpgroup of instance ``inst``; thread ``row`` owns TMEM lane / query row
        ``row`` of every unit."""
        s_full, s_empty, p_full, p_empty, q_ready = bars
        units, u_begin, u_end, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, q_raw = work
        total_q = cute.size(mO, mode=[0])
        p_full_j = p_full + inst
        p_empty_j = p_empty + inst
        n = self.tile_n
        tStS_fake = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        )
        # S pool buffer 0 (buffer b at + b * tile_n columns).
        tStS = cute.make_tensor(tmem_ptr, tStS_fake.layout)
        tOtO_fake = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        )
        tOtO = cute.make_tensor(tmem_ptr + (self.o_off + inst * D), tOtO_fake.layout)
        # S loads with the per-32-column max (tcgen05.ld.red.max).
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.LdRed32x32bOp(
                tcgen05.copy.Repetition(self.tile_n), redOp=tcgen05.TmemLoadRedOp.MAX
            ),
            Float32,
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
        thr_tmem_load = tiled_tmem_load.get_slice(row)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStS)
        cS = cute.make_identity_tensor((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        tScS = qk_thr_mma.partition_C(cS)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        # P_j (E4M3, tile_n / 4 columns) in its own columns.
        p_cols = self.p_cols
        tStS_P = cute.make_tensor(
            tmem_ptr + (self.p_off + inst * p_cols),
            cute.composition(tStS.layout, cute.make_layout((M_TILE, p_cols))),
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_cols)), Float32
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(row)
        tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_P)
        tScS_P = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((M_TILE, p_cols)))
        )
        tTMEM_STOREcP = thr_tmem_store.partition_S(tScS_P)
        n_chunks = cute.size(tTMEM_LOADtS, mode=[1])
        # Q_j (E4M3, 16 columns, the same lane-per-row layout as P): the A operand of QK_j.
        tStS_Q = cute.make_tensor(
            tmem_ptr + (self.q_off + inst * (D // 4)),
            cute.composition(tStS.layout, cute.make_layout((M_TILE, D // 4))),
        )
        tTMEM_STOREtQ = thr_tmem_store.partition_D(tStS_Q)

        scale = scales[0][0]
        scale_out = scales[1][0]
        atoms = (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
                 tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row)  # fmt: skip
        sbars = (s_full, s_empty, p_full_j, p_empty_j)
        # S tiles of this CTA's earlier units (the MMA warp counts the same); P.V completions
        # waited so far (parity).
        n0 = Int32(0)
        pe_ph = Int32(0)
        rQn = cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32)
        rQn_i32 = cute.make_tensor(
            cute.recast_ptr(rQn.iterator, dtype=Int32), cute.make_layout(D // 4)
        )
        if cutlass.const_expr(self.early_q):
            if u_begin < u_end:
                self.load_q_row(rQn_i32, units, u_begin, cu_q, q_raw, total_q, row, inst)
        for u in cutlass.range(u_begin, u_end, 1, unroll=1):
            b = units[u * UNIT_FIELDS + 0]
            m = units[u * UNIT_FIELDS + 1]
            hg = units[u * UNIT_FIELDS + 2]
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            mode = units[u * UNIT_FIELDS + 5]
            slot = units[u * UNIT_FIELDS + 6]
            q0 = cu_q[b]
            q_len = cu_q[b + 1] - q0
            kv_len = kv_lens[b]
            off = kv_len - q_len
            r_req = m * M_TILE + row
            # Q row of this thread (64 bytes) into its TMEM lane of Q_j; rows past the tensor are
            # zero (rows past the request belong to the next one and are never stored). Every
            # QK_j of the previous unit has completed: its S tiles were all loaded.
            rQ = cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32)
            rQ_i32 = cute.make_tensor(
                cute.recast_ptr(rQ.iterator, dtype=Int32), cute.make_layout(D // 4)
            )
            q_row = q0 + r_req
            if cutlass.const_expr(self.early_q):
                if u == u_begin:
                    cute.copy(tiled_tmem_store, rQn, tTMEM_STOREtQ)
                    cute.arch.fence_view_async_tmem_store()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(q_ready + inst)
                if u + 1 < u_end:
                    self.load_q_row(rQn_i32, units, u + 1, cu_q, q_raw, total_q, row, inst)
            else:
                if q_row < total_q:
                    src = cute.make_tensor(
                        cute.recast_ptr(
                            (q_raw + (q_row * self.num_heads + hg * self.ni + inst) * D).align(16),
                            dtype=Int32,
                        ),
                        cute.make_layout(D // 4),
                    )
                    cute.autovec_copy(src, rQ_i32)
                else:
                    for i in cutlass.range_constexpr(D // 4):
                        rQ_i32[i] = Int32(0)
                cute.copy(tiled_tmem_store, rQ, tTMEM_STOREtQ)
                cute.arch.fence_view_async_tmem_store()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(q_ready + inst)
            # Row r keeps keys k <= min(off + r, kv_len - 1); tiles from first_masked on need it.
            key_limit = cutlass.min(off + r_req, kv_len - 1)
            first_masked = (off + m * M_TILE + 1) // n
            t_mid = cutlass.max(t0, cutlass.min(t1, first_masked))
            row_max = -Float32.inf
            row_sum = Float32(0.0)
            row_sum_b = Float32(0.0)
            key_lo = Int32(0)
            if cutlass.const_expr(self.window_left >= 0):
                wl = self.window_left
                key_lo = cutlass.max(Int32(0), off + r_req - wl)
                # Tiles before t_left may hold keys left of some row's window (the block's last row has the highest
                # bound).
                lo_last = off + m * M_TILE + (M_TILE - 1) - wl
                t_left = cutlass.max(
                    t0, cutlass.min(t_mid, (cutlass.max(lo_last, Int32(0)) + n - 1) // n)
                )
                if (t0 < t_left) | (t0 >= t_mid):
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        True, True, t0, key_limit, key_lo, row_max, row_sum, row_sum_b, n0, pe_ph, scale,
                        inst, sbars, atoms,
                    )  # fmt: skip
                else:
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        False, True, t0, key_limit, key_lo, row_max, row_sum, row_sum_b, n0, pe_ph, scale,
                        inst, sbars, atoms,
                    )  # fmt: skip
                for t in cutlass.range(t0 + 1, t_left, 1, unroll=1):
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        True, False, t, key_limit, key_lo, row_max, row_sum, row_sum_b,
                        n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                    )  # fmt: skip
                for t in cutlass.range(cutlass.max(t0 + 1, t_left), t_mid, 1, unroll=2):
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        False, False, t, key_limit, key_lo, row_max, row_sum, row_sum_b,
                        n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                    )  # fmt: skip
                for t in cutlass.range(cutlass.max(t0 + 1, t_mid), t1, 1, unroll=1):
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        True, False, t, key_limit, key_lo, row_max, row_sum, row_sum_b,
                        n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                    )  # fmt: skip
            else:
                if t0 < t_mid:
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        False, True, t0, key_limit, key_lo, row_max, row_sum, row_sum_b, n0, pe_ph, scale,
                        inst, sbars, atoms,
                    )  # fmt: skip
                    for t in cutlass.range(t0 + 1, t_mid, 1, unroll=2):
                        row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                            False, False, t, key_limit, key_lo, row_max, row_sum, row_sum_b,
                            n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                        )  # fmt: skip
                masked_begin = t_mid
                if t0 == t_mid:
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        True, True, t0, key_limit, key_lo, row_max, row_sum, row_sum_b, n0, pe_ph, scale,
                        inst, sbars, atoms,
                    )  # fmt: skip
                    masked_begin = t0 + 1
                for t in cutlass.range(masked_begin, t1, 1, unroll=2):
                    row_max, row_sum, row_sum_b, pe_ph = self.softmax_step(
                        True, False, t, key_limit, key_lo, row_max, row_sum, row_sum_b,
                        n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                    )  # fmt: skip
            if cutlass.const_expr(self.early_q):
                # The next unit's Q_j now (this unit's QK_j all completed), so its first QKs overlap the drain and
                # the epilogue.
                if u + 1 < u_end:
                    cute.copy(tiled_tmem_store, rQn, tTMEM_STOREtQ)
                    cute.arch.fence_view_async_tmem_store()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(q_ready + inst)
            # Drain: the unit's last P.V of this instance has completed.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            row_sum = row_sum + row_sum_b
            n0 += t1 - t0
            head = hg * self.ni + inst
            r_local = row
            row_ok = m * M_TILE + r_local < q_len
            inv = Float32(0.0)
            if row_sum > Float32(0.0):
                inv = Float32(1.0) / row_sum
            if mode == 0:
                o_row = mO.iterator + ((q0 + m * M_TILE + r_local) * self.num_heads + head) * D
                self.store_o(pv_thr_mma, tOtO, o_row, scale_out * inv, row_ok, row)
            else:
                prow = (slot * self.ni + inst) * M_TILE + r_local
                self.store_partial(pv_thr_mma, tOtO, part_o_ptr + prow * D, scale_out * inv, row)
                ml = cute.make_tensor(part_ml_ptr + prow * 2, cute.make_layout(2))
                ml[0] = row_max * scale
                ml[1] = row_sum

    @cute.jit
    def load_q_row(self, dst_i32, units, u, cu_q, q_raw, total_q, row, inst):
        """early_q: this thread's Q row (64 bytes) of unit ``u`` into ``dst_i32`` (zero past the tensor)."""
        b = units[u * UNIT_FIELDS + 0]
        m = units[u * UNIT_FIELDS + 1]
        hg = units[u * UNIT_FIELDS + 2]
        q_row = cu_q[b] + m * M_TILE + row
        if q_row < total_q:
            src = cute.make_tensor(
                cute.recast_ptr(
                    (q_raw + (q_row * self.num_heads + hg * self.ni + inst) * D).align(16),
                    dtype=Int32,
                ),
                cute.make_layout(D // 4),
            )
            cute.autovec_copy(src, dst_i32)
        else:
            for i in cutlass.range_constexpr(D // 4):
                dst_i32[i] = Int32(0)

    @cute.jit
    def softmax_step(
        self,
        masked: cutlass.Constexpr,
        is_first: cutlass.Constexpr,
        t,
        key_limit,
        key_lo,
        row_max,
        row_sum,
        row_sum_b,
        n_step,
        pe_ph,
        scale,
        inst,
        bars,
        atoms,
    ):
        s_full, s_empty, p_full_j, p_empty_j = bars
        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row) = atoms  # fmt: skip
        n = self.tile_n
        # Instance j's S tiles are in pool buffer j % 2.
        sb = inst % self.nsb
        cute.arch.mbarrier_wait(s_full + inst, n_step & 1)
        rS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, Float32)
        rMax = cute.make_rmem_tensor(cute.make_layout((1, n_chunks)), Float32)
        tS = cute.make_tensor(tTMEM_LOADtS.iterator + sb * n, tTMEM_LOADtS.layout)
        for c in cutlass.range_constexpr(n_chunks):
            cute.copy_atom_call(
                tiled_tmem_load, tS[None, c, 0, 0], (rS[None, c, 0, 0], rMax[None, c])
            )
        cute.arch.fence_view_async_tmem_load()
        # The buffer is free for the next QK once every warp of the group has loaded it (one
        # arrival per warp after its tcgen05.wait::ld).
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(s_empty + inst)
        tile_max = -Float32.inf
        if cutlass.const_expr(masked):
            # Register i of a 32x32b TMEM load holds column i of this thread's row.
            lim = key_limit - t * n
            if cutlass.const_expr(self.window_left >= 0):
                lo = key_lo - t * n
                for i in cutlass.range_constexpr(cute.size(rS)):
                    rS[i] = cutlass.select_((lim < i) | (i < lo), -Float32.inf, rS[i])
            else:
                for i in cutlass.range_constexpr(cute.size(rS)):
                    rS[i] = cutlass.select_(lim < i, -Float32.inf, rS[i])
            tile_max = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        else:
            tile_max = rMax.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        old_max = row_max
        new_max = cute.arch.fmax(tile_max, row_max)
        if new_max == -Float32.inf:
            new_max = Float32(0.0)
        acc_log2 = scale * (old_max - new_max)
        neg = (Float32(0.0) - new_max) * scale + Float32(P_PRESCALE_LOG2)
        corr = cute.math.exp2(acc_log2, fastmath=True)
        sum2 = cute.arch.mul_packed_f32x2((row_sum, row_sum_b), (corr, corr))
        rP = cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32)
        rP_i32 = cute.recast_tensor(rP, Int32)
        for i in cutlass.range_constexpr(0, cute.size(rS), 4):
            a0, a1 = cute.arch.fma_packed_f32x2((rS[i], rS[i + 1]), (scale, scale), (neg, neg))
            a2, a3 = cute.arch.fma_packed_f32x2((rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg))
            e0 = self.ex2(a0)
            e1 = self.ex2(a1)
            e2 = self.ex2(a2)
            e3 = self.ex2(a3)
            sum2 = cute.arch.add_packed_f32x2(sum2, (e0, e1))
            sum2 = cute.arch.add_packed_f32x2(sum2, (e2, e3))
            rP_i32[i // 4] = _cvt_f32x4_to_e4m3x4(e0, e1, e2, e3)
        if not is_first:
            # P.V of the previous step has completed: O is stable and P_j may be overwritten.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            if cute.arch.vote_ballot_sync(old_max != new_max) != 0:
                self.rescale_o(pv_thr_mma, tOtO, corr, row)
        cute.copy(tiled_tmem_store, rP, tTMEM_STOREtP)
        cute.arch.fence_view_async_tmem_store()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(p_full_j)
        return new_max, sum2[0], sum2[1], pe_ph

    @cute.jit
    def rescale_o(self, thr_mma, tOtO, scale, row):
        """O *= scale for this thread's row (``rescale_cols`` columns at a time through registers)."""
        corr = self.rescale_cols
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        st_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        tiled_st = tcgen05.make_tmem_copy(st_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        thr_st = tiled_st.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        tSTtO = thr_st.partition_D(tOtO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            cute.copy(tiled_st, r, cute.make_tensor(tSTtO.iterator + i * corr, tSTtO.layout))

    @cute.jit
    def store_o(self, thr_mma, tOtO, dst_ptr, scale, row_ok, row):
        """O * scale to BF16 into this thread's 64-element output row at ``dst_ptr`` (16 columns
        per TMEM load, 32-byte row pieces)."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            rb = cute.make_rmem_tensor(cute.make_layout(corr), BF16)
            rb.store(r.load().to(BF16))
            if row_ok:
                # A row starts at a multiple of 64 elements (128 B), a piece at 32 B.
                dst = cute.make_tensor((dst_ptr + i * corr).align(32), cute.make_layout(corr))
                cute.autovec_copy(rb, dst)
        # Every O read of this unit is complete before this thread's next P commit.
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def store_partial(self, thr_mma, tOtO, dst_ptr, scale, row):
        """O * scale in fp32 to this thread's 64-float workspace row at ``dst_ptr``."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            dst = cute.make_tensor(dst_ptr + i * corr, cute.make_layout(r.shape))
            cute.autovec_copy(r, dst)
        cute.arch.fence_view_async_tmem_load()


# ============================================================================================
# Served host side (trimmed): the compiled-kernel cache, the Triton merge of cut units, and the
# launch.
# ============================================================================================
HEAD_DIM = 64
ITEM_OVERHEAD = 8.0
PIECE_OVERHEAD = 13.0
NUM_INST = 4
TILE_N = 64
NUM_HEADS = 32
NUM_KV_HEADS = 4


@functools.lru_cache(maxsize=8)
def _compiled_kernel(
    device_index, num_heads, num_kv_heads, num_inst, tile_n, kv_stage, window_left=-1, early_q=False
):
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import make_ptr

    kernel = MultiInstancePagedContextFmha(
        num_heads,
        num_kv_heads,
        num_inst=num_inst,
        tile_n=tile_n,
        kv_stage=kv_stage,
        window_left=window_left,
        early_q=early_q,
    )
    gmem = cute.AddressSpace.gmem
    ptrs = [
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),  # q
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),  # pool
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # table
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # cu_q
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # kv_lens
        make_ptr(cutlass.BFloat16, 16, gmem, assumed_align=16),  # out
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=16),  # units
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # cta_off
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=16),  # part_o
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=8),  # part_ml
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),  # scale_log2
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),  # scale_out
    ]
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            kernel,
            *ptrs,
            *[cutlass.Int32(1)] * 7,
            stream,
            options="--enable-tvm-ffi --opt-level=1",
        )


_MERGE_KERNEL = None


def _merge_kernel():
    global _MERGE_KERNEL
    if _MERGE_KERNEL is not None:
        return _MERGE_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["maxp"])
    def _merge(
        out_ptr,
        stats_ptr,
        part_o_ptr,
        part_ml_ptr,
        meta_ptr,
        slots_ptr,
        cu_q_ptr,
        maxp,
        H: tl.constexpr,
        NI: tl.constexpr,
        DH: tl.constexpr,
        MT: tl.constexpr,
        WRITE_STATS: tl.constexpr,
    ):
        e = tl.program_id(0)
        j = tl.program_id(1)
        b = tl.load(meta_ptr + e * 4 + 0)
        m = tl.load(meta_ptr + e * 4 + 1)
        hg = tl.load(meta_ptr + e * 4 + 2)
        npc = tl.load(meta_ptr + e * 4 + 3)
        q0 = tl.load(cu_q_ptr + b)
        q_len = tl.load(cu_q_ptr + b + 1) - q0
        rows = tl.arange(0, MT)
        d = tl.arange(0, DH)
        mx = tl.full([MT], float("-inf"), tl.float32)
        for p in range(0, npc):
            s = tl.load(slots_ptr + e * maxp + p).to(tl.int64)
            base = (s * NI + j) * MT + rows
            ml = tl.load(part_ml_ptr + base * 2)
            lp = tl.load(part_ml_ptr + base * 2 + 1)
            mx = tl.where(lp > 0, tl.maximum(mx, ml), mx)
        acc = tl.zeros([MT, DH], tl.float32)
        den = tl.zeros([MT], tl.float32)
        for p in range(0, npc):
            s = tl.load(slots_ptr + e * maxp + p).to(tl.int64)
            base = (s * NI + j) * MT + rows
            ml = tl.load(part_ml_ptr + base * 2)
            lp = tl.load(part_ml_ptr + base * 2 + 1)
            w = tl.where(lp > 0, lp * tl.exp2(ml - mx), 0.0)
            o = tl.load(part_o_ptr + base[:, None] * DH + d[None, :])
            acc += w[:, None] * o
            den += w
        res = acc / tl.where(den > 0, den, 1.0)[:, None]
        r = m * MT + rows
        ok = r < q_len
        head = hg * NI + j
        dst = (q0 + r).to(tl.int64) * H + head
        tl.store(out_ptr + dst[:, None] * DH + d[None, :], res.to(tl.bfloat16), mask=ok[:, None])

    _MERGE_KERNEL = _merge
    return _MERGE_KERNEL


_WS = {}


def _workspace(device, num_ctas):
    """Served: reserved once for any plan over num_ctas CTAs (max_slots = 2 (num_ctas - 1))."""
    key = (str(device), num_ctas)
    if key not in _WS:
        need = max(2 * max(num_ctas - 1, 1), 1) * NUM_INST * M_TILE
        _WS[key] = (
            torch.empty(need * HEAD_DIM, dtype=torch.float32, device=device),
            torch.empty(need * 2, dtype=torch.float32, device=device),
        )
    return _WS[key]


def served_launch(
    q,
    kv_pool,
    table,
    cu_q,
    kv_lens,
    scale_log2,
    scale_out,
    units,
    cta_off,
    merge_meta,
    merge_slots,
    out,
):
    """paged_context_fmha_multi_instance as served (no stats, kv_stage 12, s_stages 1)."""
    import cuda.bindings.driver as cuda

    dev = q.device
    num_ctas = cta_off.shape[0] - 1
    compiled = _compiled_kernel(
        dev.index if dev.index is not None else torch.cuda.current_device(),
        q.shape[1],
        kv_pool.shape[1],
        NUM_INST,
        TILE_N,
        12,
    )
    part_o, part_ml = _workspace(dev, num_ctas)
    compiled(
        q.data_ptr(),
        kv_pool.data_ptr(),
        table.data_ptr(),
        cu_q.data_ptr(),
        kv_lens.data_ptr(),
        out.data_ptr(),
        units.data_ptr(),
        cta_off.data_ptr(),
        part_o.data_ptr(),
        part_ml.data_ptr(),
        scale_log2.data_ptr(),
        scale_out.data_ptr(),
        q.shape[0],
        kv_lens.shape[0],
        kv_pool.shape[0],
        table.stride(0),
        table.stride(1),
        max(units.shape[0], 1),
        num_ctas,
        cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    if merge_meta.shape[0] > 0:
        _merge_kernel()[(merge_meta.shape[0], NUM_INST)](
            out,
            part_ml,
            part_o,
            part_ml,
            merge_meta,
            merge_slots,
            cu_q,
            merge_slots.shape[1],
            H=q.shape[1],
            NI=NUM_INST,
            DH=HEAD_DIM,
            MT=M_TILE,
            WRITE_STATS=False,
            num_warps=4,
        )
    return out


def run(
    q,
    kv_pool,
    table,
    cu_q,
    kv_lens,
    q_lens_host,
    kv_lens_host,
    scale_log2,
    scale_out,
    units,
    cta_off,
    merge_meta,
    merge_slots,
    out,
):
    served_launch(
        q,
        kv_pool,
        table,
        cu_q,
        kv_lens,
        scale_log2,
        scale_out,
        units,
        cta_off,
        merge_meta,
        merge_slots,
        out,
    )


# ============================================================================================
# Sliding-window context calls (MUSESPARK_OPEN_MI_FMHA_SWA=1, default off): the KF kernel with window_left and early_q,
# on a host plan of whole units (one per (request, 128-row block, head group) over the block's window tiles,
# contiguous runs per CTA balanced by tile count; no partial units, no merge).
# ============================================================================================
@functools.lru_cache(maxsize=1)
def swa_requested() -> bool:
    import os

    return os.environ.get("MUSESPARK_OPEN_MI_FMHA_SWA", "0") == "1"


@functools.lru_cache(maxsize=256)
def _window_plan_host(q_lens, kv_lens, window_left, num_heads, num_ctas):
    units, work = [], []
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        off, T = kl - ql, (kl + TILE_N - 1) // TILE_N
        for hg in range(num_heads // NUM_INST):
            for m in range((ql + M_TILE - 1) // M_TILE):
                p0 = off + M_TILE * m
                t0 = max(0, (p0 - window_left) // TILE_N)
                t1 = min(T, min(p0 + M_TILE - 1, kl - 1) // TILE_N + 1)
                units += [b, m, hg, t0, t1, 0, 0, 0]
                work.append(t1 - t0)
    tot, cta_off, acc = sum(work), [0], 0
    for i, w in enumerate(work):
        acc += w
        if acc >= tot * len(cta_off) / num_ctas and len(cta_off) < num_ctas:
            cta_off.append(i + 1)
    while len(cta_off) < num_ctas + 1:
        cta_off.append(len(work))
    return units, cta_off


_WPLANS = {}


def plan_window(q_lens, kv_lens, window_left, num_heads, num_ctas, device):
    key = (tuple(q_lens), tuple(kv_lens), int(window_left), num_heads, num_ctas, str(device))
    p = _WPLANS.get(key)
    if p is None:
        units, cta_off = _window_plan_host(
            tuple(q_lens), tuple(kv_lens), int(window_left), num_heads, num_ctas
        )
        p = (
            torch.tensor(units, dtype=torch.int32).to(device, non_blocking=True),
            torch.tensor(cta_off, dtype=torch.int32).to(device, non_blocking=True),
        )
        if len(_WPLANS) > 512:
            _WPLANS.clear()
        _WPLANS[key] = p
    return p


def served_launch_window(
    q, kv_pool, table, cu_q, kv_lens, scale_log2, scale_out, units, cta_off, window_left, out
):
    """A sliding-window context call: no partials, so no merge."""
    import cuda.bindings.driver as cuda

    dev = q.device
    num_ctas = cta_off.shape[0] - 1
    compiled = _compiled_kernel(
        dev.index if dev.index is not None else torch.cuda.current_device(),
        q.shape[1],
        kv_pool.shape[1],
        NUM_INST,
        TILE_N,
        12,
        int(window_left),
        True,
    )
    part_o, part_ml = _workspace(dev, num_ctas)
    compiled(
        q.data_ptr(),
        kv_pool.data_ptr(),
        table.data_ptr(),
        cu_q.data_ptr(),
        kv_lens.data_ptr(),
        out.data_ptr(),
        units.data_ptr(),
        cta_off.data_ptr(),
        part_o.data_ptr(),
        part_ml.data_ptr(),
        scale_log2.data_ptr(),
        scale_out.data_ptr(),
        q.shape[0],
        kv_lens.shape[0],
        kv_pool.shape[0],
        table.stride(0),
        table.stride(1),
        max(units.shape[0], 1),
        num_ctas,
        cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    return out
