# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-batch NVFP4 routed experts: FC1 -> activation -> FC2 in one persistent swap-AB launch.

This engine builds on ``PersistentMoeEngine`` in ``kernels/blackwell/moe_persistent_engine.py``.
The five pipeline methods ``_setup``, ``_a_atoms``, ``load_a``, ``_b_stage``, and ``mma`` come from
``kernels/blackwell/moe_nvfp4_engine.py``.
We keep this subclass decoupled from ``MoeNvfp4Engine`` because FC1 is single-projection (non-gated),
uses LUT activation, routes inline, and accumulates FP32 atomically.

Weights form the MMA M operand (128-row tiles) and an expert's rows form N (``n_max`` in 16, 32, 64).
Each active expert splits into segments of at most ``n_max`` rows with ``I / 128`` FC1 and ``L / 128`` FC2 units.
Each CTA queues its round-robin units, streaming FC2 weights while FC1 finishes.
The activation loader acquires the segment's FC1 counter before reading intermediate rows.

The engine routes tokens inline from ``[T, topk]`` global expert ids (``T <= 256``).
Each CTA builds a T-bit token mask per local expert in shared memory.
Active experts appear in ascending order with rows in token order, padded to multiples of 8.
Token counts 1..32 use ``n_max`` 16 or 32; 33..128 use ``n_max = 32`` (64 above 256 experts);
129..256 use ``n_max = 64``.
Each token's top-k expert ids must be distinct.

The FC1 epilogue computes ``h = bf16(alpha1[e] * acc)`` and ``a = bf16(relu(bf16(clamp * tanh(h / clamp)))^2)``.
It multiplies by router weight ``w_r`` in BF16 and quantizes 16-wide NVFP4 blocks with scalar ``down_inv_input_scale``.
Intermediate rows land in row-major scratch with 8x4 scales that FC2 reads back.

The FC2 epilogue accumulates ``out[token, col] += alpha2[e] * acc`` in FP32 with ``red.global.add.f32``.
Every CTA zeroes its slice of ``out`` and increments the zeroed counter before any epilogue adds.
"""

from __future__ import annotations

import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineAsync,
    PipelineUmmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr, sm_reserve
from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import _bit, _popc, _red_or_shared
from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import (
    _cp_async_4,
    _e2m1x2,
    _e4m3_bits,
    _e4m3_to_f32,
    _st_global_u8,
)
from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import (
    _CNT_OFFSET,
    CNT_CAP,
    EPI_BAR,
    EPI_GROUPS,
    EPI_WARP0,
    NUM_ACC,
    QD,
    THREADS,
    TILE_M,
    PersistentMoeEngine,
    launch,
    new_state,
    ring_smem_bytes,
)
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_commit,
    _ld_acquire_u32,
    _ld_nc_f32,
    _ld_s32,
    _mul_rn,
    _policy_evict_first,
    _rcp,
    _red_release_add,
    _st_relaxed_u32,
    s2t_copy,
)


@dsl_user_op
def _round_bf16(a, *, loc=None, ip=None) -> cutlass.Float32:
    """Round to the nearest-even bfloat16 value and widen it back to fp32."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\ncvt.f32.bf16 $0, h;\n}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _bf16_bits(a, *, loc=None, ip=None) -> cutlass.Int32:
    """The sign-extended bfloat16 bit pattern of an fp32 value holding a bfloat16."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nmov.b32 t, $1;\nshr.s32 $0, t, 16;\n}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


SF_VEC = 16
N_MAX = (16, 32, 64)  # MMA N (rows per segment) the engine compiles for
#: Maximum tokens per call.
#: ``LOCAL_CAP`` gives the maximum local experts per mask width (32-bit words per expert).
MAX_TOKENS = 256
MASK_WORDS = (2, 4, 8)
LOCAL_CAP = {2: 512, 4: 256, 8: 256}
MAX_TOPK = 32
# Call-state bytes of the CTAs' "output zeroed" counts, one int32 per parity.
# Bytes 0..15 hold gen, done, and the two ticket pools; segment counters begin at _CNT_OFFSET.
_ZERO_OFFSET = 16
assert _ZERO_OFFSET + 8 <= _CNT_OFFSET, "zeroed counts must fit before segment counters"
#: Minimum int32 element count of a call-state tensor from ``new_state``.
STATE_WORDS = _CNT_OFFSET // 4 + 2 * CNT_CAP
_ACT_TABLES: dict[tuple[float, torch.device], tuple[torch.Tensor, int, int]] = {}
_ACT_TABLES_LOCK = threading.Lock()

__all__ = [
    "MAX_TOKENS",
    "MAX_TOPK",
    "N_MAX",
    "STATE_WORDS",
    "SmallMExpertEngine",
    "activation_table",
    "new_state",
    "scratch_rows",
    "small_m_experts",
    "small_m_supported",
]


# ----------------------------------------------------------------------------------------------------------------
# PTX helpers
# ----------------------------------------------------------------------------------------------------------------
def _st_global_zero_v4(addr: Int64) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b32 z; mov.b32 z, 0; st.global.v4.b32 [{$r0}], {z, z, z, z}; }",
        read_only_args=[addr],
    )


def _red_add_f32(addr: Int64, v: cutlass.Float32) -> None:
    cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _abs_f32(x: cutlass.Float32) -> cutlass.Float32:
    return cute.arch.inline_ptx(
        "abs.f32 {$w0}, {$r0};", write_only_types=[cutlass.Float32], read_only_args=[x]
    )


def _max_f32(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:
    return cute.arch.inline_ptx(
        "max.f32 {$w0}, {$r0}, {$r1};", write_only_types=[cutlass.Float32], read_only_args=[a, b]
    )


# ----------------------------------------------------------------------------------------------------------------
class SmallMExpertEngine(PersistentMoeEngine):
    """Persistent swap-AB NVFP4 routed-expert engine for small token counts.

    Compile-time settings specify ``hidden``, ``inter``, ``n_max``, ``num_stages``, ``tile_k``, ``topk``,
    and ``mask_words``.
    Warps 0..3 handle weight TMA, activation loading, MMA, and unit scheduling.
    Warps 4..11 form two epilogue groups taking alternate units.
    """

    def __init__(
        self,
        hidden: int,
        inter: int,
        n_max: int,
        num_stages: int,
        tile_k: int,
        topk: int,
        mask_words: int,
    ) -> None:
        assert tile_k in (256, 512) and n_max in N_MAX and 1 <= topk <= MAX_TOPK
        assert mask_words in MASK_WORDS
        super().__init__(hidden, inter, n_max, num_stages, tile_k)
        # One I-wide projection: I / 128 weight tiles per segment.
        self.m1_tiles = inter // TILE_M
        self.topk = topk
        self.mask_words = mask_words
        self.local_cap = LOCAL_CAP[mask_words]
        # Each active expert takes one segment, plus extra segments when rows exceed n_max.
        # Calls with mask_words == 2 only dispatch with tokens <= n_max, so every expert fits in one segment.
        t_max = n_max if mask_words == 2 else 32 * mask_words
        self.t_max = t_max
        slots = t_max * topk
        base = min(self.local_cap, slots)
        extra = (slots - base) // n_max if t_max > n_max else 0
        self.seg_cap = (base + extra + 31) // 32 * 32
        assert self.seg_cap <= CNT_CAP, "segment counters per call"
        self.groups = inter // 64  # 4-scale groups per intermediate row (8x4 layout)
        self.sfb_n = 128
        self.b_stage_bytes = n_max * tile_k // 2
        self.sfb_stage_bytes = self.sfb_n * (tile_k // SF_VEC)
        self.kchunks = tile_k // 32  # 16-byte chunks of one activation row per stage
        self.kgroups = tile_k // 64  # 4-scale groups per row per stage

    def _setup(self):
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, self.n_max),
        )
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.mma_inst_tile_k = self.tile_k // mma_inst_k
        self.num_sfa_tmem_cols = (TILE_M // 32) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = self.mma_inst_tile_k * (self.sfb_n // 32)
        total = NUM_ACC * self.n_max + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        assert total <= 512, f"TMEM: {NUM_ACC} x {self.n_max} accumulator columns + scales > 512"
        cols = 32
        while cols < total:
            cols *= 2
        self.num_tmem_cols = cols
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        tiler = (TILE_M, self.n_max, self.tile_k)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, self.num_stages
        )
        self.tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.sfb_n),
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, self.sfb_n, self.tile_k), SF_VEC, self.num_stages
        )

    def _a_atoms(self, w_ptr, wsf_ptr, rows, k, e):
        w = cute.make_tensor(w_ptr, cute.make_ordered_layout((rows, k, e), order=(1, 0, 2)))
        wsf = cute.make_tensor(wsf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w.shape, SF_VEC))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        atom, tens = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w,
            a_smem_layout,
            (TILE_M, self.n_max, self.tile_k),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        atom_sf, tens_sf = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            wsf,
            sfa_smem_layout,
            (TILE_M, self.n_max, self.tile_k),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem_layout
        )
        return atom, tens, atom_sf, tens_sf

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w1sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2sf_ptr: cute.Pointer,
        b_dummy_ptr: cute.Pointer,
        xq_addr: Int64,
        xsf_addr: Int64,
        ids_addr: Int64,
        wts_addr: Int64,
        m_rows: Int32,
        local_start: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        table_addr: Int64,
        table_lo: Int32,
        table_last: Int32,
        h_addr: Int64,
        hsf_addr: Int64,
        out_addr: Int64,
        out_vec4: Int32,
        state_addr: Int64,
        num_experts: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        e = num_experts
        self.a_dtype = w1_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        self.sf_dtype = w1sf_ptr.value_type
        w_probe = cute.make_tensor(
            w1_ptr, cute.make_ordered_layout((self.inter, self.hidden, e), order=(1, 0, 2))
        )
        b_probe = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((self.n_max, self.tile_k, 1), order=(1, 0, 2))
        )
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(w_probe).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b_probe).mma_major_mode()
        self._setup()
        a1, t1, a1s, t1s = self._a_atoms(w1_ptr, w1sf_ptr, self.inter, self.hidden, e)
        a2, t2, a2s, t2s = self._a_atoms(w2_ptr, w2sf_ptr, self.hidden, self.inter, e)
        self.kernel(
            self.tiled_mma,
            a1,
            t1,
            a1s,
            t1s,
            a2,
            t2,
            a2s,
            t2s,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            xq_addr,
            xsf_addr,
            ids_addr,
            wts_addr,
            m_rows,
            local_start,
            scale_c_addr,
            alpha1_addr,
            alpha2_addr,
            table_addr,
            table_lo,
            table_last,
            h_addr,
            hsf_addr,
            out_addr,
            out_vec4,
            state_addr,
            num_experts,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a1s: cute.CopyAtom,
        mA1s: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_a2s: cute.CopyAtom,
        mA2s: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        xq_addr: Int64,
        xsf_addr: Int64,
        ids_addr: Int64,
        wts_addr: Int64,
        m_rows: Int32,
        local_start: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        table_addr: Int64,
        table_lo: Int32,
        table_last: Int32,
        h_addr: Int64,
        hsf_addr: Int64,
        out_addr: Int64,
        out_vec4: Int32,
        state_addr: Int64,
        n_exp: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages
        NT = THREADS
        MW = self.mask_words

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NUM_ACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            nseg: cute.struct.MemRange[cutlass.Int32, 4]
            mask: cute.struct.MemRange[cutlass.Int32, MW * self.local_cap]
            seg_e: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            seg_r0: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            seg_n: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            seg_j: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            tok: cute.struct.MemRange[cutlass.Int32, 64]
            uq: cute.struct.MemRange[cutlass.Int32, QD]
            q_bars: cute.struct.MemRange[cutlass.Int64, 3 * QD]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_nseg = storage.nseg.get_tensor(cute.make_layout(4))
        s_mask = storage.mask.get_tensor(cute.make_layout(MW * self.local_cap))
        s_seg_e = storage.seg_e.get_tensor(cute.make_layout(self.seg_cap))
        s_seg_r0 = storage.seg_r0.get_tensor(cute.make_layout(self.seg_cap))
        s_seg_n = storage.seg_n.get_tensor(cute.make_layout(self.seg_cap))
        s_seg_j = storage.seg_j.get_tensor(cute.make_layout(self.seg_cap))
        s_tok = storage.tok.get_tensor(cute.make_layout(64))
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a1s)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_a2s)
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_bars.data_ptr(),
            num_stages=Stages,
            producer_group=CooperativeGroup(Agent.Thread, 1 + 32),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full = ab_pipeline.sync_object_full.barrier_storage
        ab_empty = ab_pipeline.sync_object_empty.barrier_storage
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bars.data_ptr(),
            num_stages=NUM_ACC,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        acc_full = acc_pipeline.sync_object_full.barrier_storage
        acc_empty = acc_pipeline.sync_object_empty.barrier_storage
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        s_q = storage.uq.get_tensor(cute.make_layout(QD))
        q_full = storage.q_bars.data_ptr()  # full [QD], empty [QD], taken [QD]
        self.init_barriers(warp_idx, tmem_bar, q_full)
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfa_smem_layout_staged, byte_alignment=128
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfb_smem_layout_staged, byte_alignment=128
        )
        sb_base = sB.iterator.toint()
        sfb_base = sSFB.iterator.toint()
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)

        # gen is loaded here and first used after the routing, so its latency overlaps the routing's loads
        gen = self.wait_dependency(state_addr)
        # this CTA's share of the FP32 output, zeroed before the CTA counts itself below
        for i in cutlass.range(bidx * NT + tidx, out_vec4, gdx * NT, unroll=1):
            _st_global_zero_v4(out_addr + Int64(i) * 16)

        # ---- routing (whole CTA). (1) each local expert's token mask: bit t of word MW e + t / 32.
        for i in cutlass.range(tidx, MW * n_exp, NT, unroll=1):
            s_mask[i] = Int32(0)
        cute.arch.barrier()
        # A thread's slots are i = tidx + NT j, j < SLOT_ROUNDS; their ids load in one round.
        slots = m_rows * self.topk
        mask_base = s_mask.iterator.toint()
        SLOT_ROUNDS = (32 * MW * self.topk + NT - 1) // NT
        els = cute.make_rmem_tensor((SLOT_ROUNDS,), Int32)
        for j in cutlass.range_constexpr(SLOT_ROUNDS):
            i = tidx + NT * j
            els[j] = Int32(-1)
            if i < slots:
                els[j] = _ld_s32(ids_addr + Int64(i) * 4) - local_start
        for j in cutlass.range_constexpr(SLOT_ROUNDS):
            el = els[j]
            if el >= 0:
                if el < n_exp:
                    t = (tidx + NT * j) // self.topk
                    _red_or_shared(mask_base + (el * MW + (t >> 5)) * 4, _bit(t & 31))
        cute.arch.barrier()
        # (2) warp 0: the active experts in ascending order (lane j: experts EPL j .. EPL j + EPL - 1), each split
        # into segments of at most n_max rows, with row offsets (each expert padded to 8 rows) from warp prefix sums
        if warp_idx == 0:
            EPL = self.local_cap // 32
            cnts = cute.make_rmem_tensor((EPL,), Int32)
            nsg = Int32(0)
            npad = Int32(0)
            for q in cutlass.range_constexpr(EPL):
                e = lane * EPL + q
                c = Int32(0)
                if e < n_exp:
                    for w in cutlass.range_constexpr(MW):
                        c = c + _popc(s_mask[MW * e + w])
                cnts[q] = c
                if c > 0:
                    nsg = nsg + (c + (self.n_max - 1)) // self.n_max
                    npad = npad + ((c + 7) & Int32(-8))
            ia = nsg
            ip = npad
            for off in (1, 2, 4, 8, 16):
                ta = cute.arch.shuffle_sync_up(ia, off)
                tp = cute.arch.shuffle_sync_up(ip, off)
                if lane >= off:
                    ia = ia + ta
                    ip = ip + tp
            sa = ia - nsg
            sp = ip - npad
            for q in cutlass.range_constexpr(EPL):
                c = cnts[q]
                if c > 0:
                    e = lane * EPL + q
                    for jj in cutlass.range((c + (self.n_max - 1)) // self.n_max, unroll=1):
                        s_seg_e[sa] = e
                        s_seg_j[sa] = jj * self.n_max
                        s_seg_r0[sa] = sp + jj * self.n_max
                        s_seg_n[sa] = cutlass.min(c - jj * self.n_max, self.n_max)
                        sa = sa + 1
                    sp = sp + ((c + 7) & Int32(-8))
            if lane == 31:
                s_nseg[0] = ia
        cute.arch.barrier()
        par = gen & Int32(1)
        zero_addr = state_addr + Int64(_ZERO_OFFSET) + Int64(par) * 4
        if tidx == 0:
            # every thread's zeroing stores precede the barrier above
            _red_release_add(zero_addr, Int32(1))
            if bidx == 0:
                _st_relaxed_u32(state_addr + Int64(_ZERO_OFFSET) + Int64(1 - par) * 4, Int32(0))
        nseg = s_nseg[0]
        cnt_base, _pool, u1, u2, _n1 = self.begin_call(state_addr, gen, nseg, bidx, tidx, gdx)

        if warp_idx == 0:
            self.load_a(
                ab_full,
                ab_empty,
                tma_a1,
                mA1,
                tma_a1s,
                mA1s,
                tma_a2,
                mA2,
                tma_a2s,
                mA2s,
                sA,
                sSFA,
                tiled_mma,
                cluster_layout_vmnk,
                s_seg_e,
                s_q,
                q_full,
                u1,
                bidx,
            )
        elif warp_idx == 1:
            self.load_b(
                ab_full,
                ab_empty,
                s_seg_e,
                s_seg_r0,
                s_seg_n,
                s_seg_j,
                s_mask,
                s_tok,
                sb_base,
                sfb_base,
                xq_addr,
                xsf_addr,
                h_addr,
                hsf_addr,
                cnt_base,
                s_q,
                q_full,
                u1,
                lane,
                bidx,
            )
        elif warp_idx == 2:
            self.mma(
                ab_full,
                ab_empty,
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                s_q,
                q_full,
                u1,
            )
        elif warp_idx == 3:
            self.schedule(s_q, q_full, u1, u2, bidx, gdx, lane)
        elif warp_idx >= EPI_WARP0:
            self.epilogue(
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                s_seg_e,
                s_seg_r0,
                s_seg_n,
                s_seg_j,
                s_mask,
                ids_addr,
                wts_addr,
                local_start,
                scale_c_addr,
                alpha1_addr,
                alpha2_addr,
                table_addr,
                table_lo,
                table_last,
                h_addr,
                hsf_addr,
                out_addr,
                cnt_base,
                zero_addr,
                gdx,
                (tidx - EPI_WARP0 * 32) % 128,
                (tidx - EPI_WARP0 * 32) // 128,
                s_q,
                q_full,
                u1,
            )
        self.end_call(warp_idx, tidx, gdx, tmem_base_smem_ptr, state_addr, gen)
        return

    # ------------------------------------------------------------------------------------------------------------
    @cute.jit
    def schedule(self, s_q, q_full, u1, u2, bidx, gdx, lane):
        """Push this CTA's units round-robin over the grid (FC1 then FC2) and end markers.

        Executed by warp 3, lane 0.
        """
        if lane == 0:
            k = Int32(0)
            for g in cutlass.range(bidx, u1 + u2, gdx, unroll=1):
                self._push(s_q, q_full, k, g)
                k = k + 1
            self._push(s_q, q_full, k, Int32(-1))
            # the group that does not own entry k reads entry k + 1 (the other roles stop at k)
            self._push(s_q, q_full, k + 1, Int32(-1))

    @cute.jit
    def _nth_set(self, s_mask, base, n):
        """Return token position of set bit ``n`` (0-based) in mask words ``base..base+MW-1``.

        Meaningless when the mask has fewer than ``n + 1`` bits set.
        """
        k = n
        word = Int32(0)
        found = Int32(0)
        for w in cutlass.range_constexpr(self.mask_words):
            c = _popc(s_mask[base + w])
            if found == 0:
                if k < c:
                    found = Int32(1)
                    word = Int32(w)
                else:
                    k = k - c
        m = s_mask[base + word]
        pos = Int32(0)
        for width in (16, 8, 4, 2, 1):
            c = _popc(m & Int32((1 << width) - 1))
            if k >= c:
                k = k - c
                m = m >> width
                pos = pos + width
        return word * 32 + pos

    @cute.jit
    def _slot_weight(self, ids_addr, wts_addr, t, eg):
        """The router weight of token t's slot that chose global expert eg."""
        w = cutlass.Float32(0.0)
        for j in cutlass.range_constexpr(self.topk):
            if _ld_s32(ids_addr + (Int64(t) * self.topk + j) * 4) == eg:
                w = _ld_nc_f32(wts_addr + (Int64(t) * self.topk + j) * 4)
        return w

    @cute.jit
    def load_a(
        self,
        ab_full,
        ab_empty,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a1s: cute.CopyAtom,
        mA1s: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_a2s: cute.CopyAtom,
        mA2s: cute.Tensor,
        sA: cute.Tensor,
        sSFA: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        s_seg_e: cute.Tensor,
        s_q: cute.Tensor,
        q_full,
        u1,
        bidx,
    ):
        """Weights + scales of every unit, back to back through the ring (constant data)."""
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        g1 = cute.local_tile(mA1, (TILE_M, self.tile_k), (None, None, None))
        t1s, t1g = cpasync.tma_partition(
            tma_a1,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g1), 0, 3),
        )
        g1s = cute.local_tile(mA1s, (TILE_M, self.tile_k), (None, None, None))
        t1ss, t1sg = cpasync.tma_partition(
            tma_a1s,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g1s), 0, 3),
        )
        t1ss = cute.filter_zeros(t1ss)
        t1sg = cute.filter_zeros(t1sg)
        g2 = cute.local_tile(mA2, (TILE_M, self.tile_k), (None, None, None))
        t2s, t2g = cpasync.tma_partition(
            tma_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g2), 0, 3),
        )
        g2s = cute.local_tile(mA2s, (TILE_M, self.tile_k), (None, None, None))
        t2ss, t2sg = cpasync.tma_partition(
            tma_a2s,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g2s), 0, 3),
        )
        t2ss = cute.filter_zeros(t2ss)
        t2sg = cute.filter_zeros(t2sg)
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        wp = _policy_evict_first()
        k = Int32(0)
        g = self.first_unit(s_q, q_full, u1, bidx)
        self.take(q_full, 0)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            ex = s_seg_e[seg]
            if is1 != 0:
                for kt in cutlass.range(self.k1_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full + st.index, self.tma_bytes_a
                        )
                    cute.copy(
                        tma_a1,
                        t1g[(None, mt, kt, ex)],
                        t1s[(None, st.index)],
                        tma_bar_ptr=ab_full + st.index,
                        cache_policy=wp,
                    )
                    cute.copy(
                        tma_a1s,
                        t1sg[(None, mt, kt, ex)],
                        t1ss[(None, st.index)],
                        tma_bar_ptr=ab_full + st.index,
                        cache_policy=wp,
                    )
                    st.advance()
            else:
                for kt in cutlass.range(self.k2_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full + st.index, self.tma_bytes_a
                        )
                    cute.copy(
                        tma_a2,
                        t2g[(None, mt, kt, ex)],
                        t2s[(None, st.index)],
                        tma_bar_ptr=ab_full + st.index,
                        cache_policy=wp,
                    )
                    cute.copy(
                        tma_a2s,
                        t2sg[(None, mt, kt, ex)],
                        t2ss[(None, st.index)],
                        tma_bar_ptr=ab_full + st.index,
                        cache_policy=wp,
                    )
                    st.advance()
            k = k + 1
            g, slot = self.unit(s_q, q_full, k)
            self.take(q_full, slot)

    @cute.jit
    def _b_stage(
        self,
        is1,
        kt,
        rows,
        r0,
        sb_stage,
        sfb_stage,
        xq_addr,
        xsf_addr,
        h_addr,
        hsf_addr,
        s_tok,
        lane,
    ):
        """Issue one stage's activation rows and scale words via cp.async.

        Rows use 128-byte swizzle (row n at 128 n, chunk c at c ^ (n % 8)) and scales fill the
        stage's 128x4 SFB atom (word g of row n at 512 g + 16 (n % 32) + 4 (n / 32)).
        """
        kc = self.kchunks
        kg = self.kgroups
        rb = (self.n_max // 8) * 1024  # bytes of one 128-byte-wide K column of swizzle atoms
        if is1 != 0:
            for n in cutlass.range(lane, rows, 32, unroll=1):
                t = s_tok[n]
                src = xq_addr + Int64(t) * Int64(self.hidden // 2) + Int64(kt * (kc * 16))
                ssrc = xsf_addr + Int64(t) * Int64(self.hidden // SF_VEC) + Int64(kt * (kg * 4))
                dbase = sb_stage + (n >> 3) * 1024 + (n & 7) * 128
                n7 = n & 7
                for c in cutlass.range_constexpr(kc):
                    _cp_async_16(
                        dbase + ((c >> 3) * rb) + (((c & 7) ^ n7) << 4), src + Int64(c * 16)
                    )
                sbase = sfb_stage + (n & 31) * 16 + (n >> 5) * 4
                for g in cutlass.range_constexpr(kg):
                    _cp_async_4(sbase + g * 512, ssrc + Int64(g * 4))
        else:
            # the segment's intermediate scales: final once its counter is complete (the lines of an 8-row group
            # belong to one segment, so this SM has not cached them earlier in the call; L1 starts each kernel clean)
            for n in cutlass.range(lane, rows, 32, unroll=1):
                r = r0 + n
                src = h_addr + Int64(r) * Int64(self.inter // 2) + Int64(kt * (kc * 16))
                ssrc = (
                    hsf_addr
                    + (Int64(r >> 3) * Int64(self.groups) + Int64(kt * kg)) * 32
                    + Int64(r & 7) * 4
                )
                dbase = sb_stage + (n >> 3) * 1024 + (n & 7) * 128
                n7 = n & 7
                for c in cutlass.range_constexpr(kc):
                    _cp_async_16(
                        dbase + ((c >> 3) * rb) + (((c & 7) ^ n7) << 4), src + Int64(c * 16)
                    )
                sbase = sfb_stage + (n & 31) * 16 + (n >> 5) * 4
                for g in cutlass.range_constexpr(kg):
                    _cp_async_4(sbase + g * 512, ssrc + Int64(g * 32))
        _cp_async_commit()

    @cute.jit
    def load_b(
        self,
        ab_full,
        ab_empty,
        s_seg_e,
        s_seg_r0,
        s_seg_n,
        s_seg_j,
        s_mask,
        s_tok,
        sb_base,
        sfb_base,
        xq_addr,
        xsf_addr,
        h_addr,
        hsf_addr,
        cnt_base,
        s_q,
        q_full,
        u1,
        lane,
        bidx,
    ):
        """Load activation rows for every unit and signal the stage barrier.

        FC1 gathers x rows of the expert's tokens in mask order; FC2 reads intermediate rows
        after acquiring the segment's FC1 completion counter.
        """
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        k = Int32(0)
        g = self.first_unit(s_q, q_full, u1, bidx)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            rows = s_seg_n[seg]
            r0 = s_seg_r0[seg]
            kts = self.k2_tiles
            if is1 != 0:
                kts = self.k1_tiles
                # token of each row (read only while issuing: in-flight copies already hold their addresses)
                mb = s_seg_e[seg] * self.mask_words
                j0 = s_seg_j[seg]
                cute.arch.sync_warp()
                for n in cutlass.range(lane, rows, 32, unroll=1):
                    s_tok[n] = self._nth_set(s_mask, mb, j0 + n)
                cute.arch.sync_warp()
            else:
                self.wait_fc1_done(cnt_base, seg)
            for kt in cutlass.range(kts, unroll=1):
                cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                self._b_stage(
                    is1,
                    kt,
                    rows,
                    r0,
                    sb_base + st.index * self.b_stage_bytes,
                    sfb_base + st.index * self.sfb_stage_bytes,
                    xq_addr,
                    xsf_addr,
                    h_addr,
                    hsf_addr,
                    s_tok,
                    lane,
                )
                _cp_async_arrive_noinc((ab_full + st.index).toint())
                st.advance()
            k = k + 1
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def mma(
        self,
        ab_full,
        ab_empty,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        s_q: cute.Tensor,
        q_full,
        u1,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.n_max))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        sfa_col = NUM_ACC * self.n_max
        sfb_col = sfa_col + self.num_sfa_tmem_cols
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            tiled_mma.shape_mnk,
            SF_VEC,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            tiled_mma.shape_mnk,
            SF_VEC,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(sSFA, tCtSFA, self.cta_group, self.sf_dtype)
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(sSFB, tCtSFB, self.cta_group, self.sf_dtype)
        num_kphases = cute.size(tCrA, mode=[2])
        ab_st = make_pipeline_state(PipelineUserType.Consumer, self.num_stages)
        acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)
        k = Int32(0)
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            kts = self.k2_tiles
            if g < u1:
                kts = self.k1_tiles
            cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * self.n_max, tCtAcc_fake.layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _kt in cutlass.range(kts, unroll=1):
                cute.arch.mbarrier_wait(ab_full + ab_st.index, ab_st.phase)
                cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t)
                cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t)
                for kp in cutlass.range(num_kphases, unroll_full=True):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, kp, ab_st.index)],
                        tCrB[(None, None, kp, ab_st.index)],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(ab_empty + ab_st.index, None, self.cta_group)
                ab_st.advance()
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + acc_st.index, None, self.cta_group)
            acc_st.advance()
            k = k + 1
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def epilogue(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        s_seg_e,
        s_seg_r0,
        s_seg_n,
        s_seg_j,
        s_mask,
        ids_addr,
        wts_addr,
        local_start,
        scale_c_addr,
        alpha1_addr,
        alpha2_addr,
        table_addr,
        table_lo,
        table_last,
        h_addr,
        hsf_addr,
        out_addr,
        cnt_base,
        zero_addr,
        gdx,
        epi_tid,
        grp,
        s_q,
        q_full,
        u1,
    ):
        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, row0 = self.epilogue_tmem(
            tiled_mma, tmem_bar, tmem_base_smem_ptr, epi_tid
        )
        lane = cute.arch.lane_idx()
        zero = cutlass.Float32(0.0)
        zero_i32 = Int32(0)
        rcp_six = _rcp(cutlass.Float32(6.0))
        # one line of the activation table per epilogue thread into L1 while the first units load
        line = (grp * 128 + epi_tid) * 32
        if line <= table_last:
            _ld_nc_f32(table_addr + Int64(line) * 4)
        # every CTA's output zeroing, acquired by each thread before its first FC2 addition
        zeroed = Int32(0)
        # this group's units: k = grp, grp + EPI_GROUPS, ...; unit k's accumulator is buffer k % NUM_ACC
        bar_id = Int32(EPI_BAR) + grp
        k = grp
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            ex = s_seg_e[seg]
            rows = s_seg_n[seg]
            r0 = s_seg_r0[seg]
            buf = k % NUM_ACC
            nch = (rows + 7) // 8
            col = mt * TILE_M + row0  # this lane's output feature
            # the tokens of rows lane and lane + 32, read while the MMA runs (rows past the count are not used)
            mb = ex * self.mask_words
            j0 = s_seg_j[seg]
            t0 = self._nth_set(s_mask, mb, j0 + lane)
            t1 = t0
            if cutlass.const_expr(self.n_max > 32):
                t1 = self._nth_set(s_mask, mb, j0 + lane + 32)
            if is1 != 0:
                a = _ld_nc_f32(alpha1_addr + Int64(ex) * 4)
                c = _ld_nc_f32(scale_c_addr)
                rc = _rcp(c)
                # the router weights of rows lane and lane + 32
                eg = local_start + ex
                w0 = zero
                w1 = zero
                if lane < rows:
                    w0 = self._slot_weight(ids_addr, wts_addr, t0, eg)
                if cutlass.const_expr(self.n_max > 32):
                    if lane + 32 < rows:
                        w1 = self._slot_weight(ids_addr, wts_addr, t1, eg)
                cute.arch.mbarrier_wait(acc_full + buf, (k // NUM_ACC) & 1)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        nrow = ch * 8 + t
                        # nrow is warp-uniform: every lane of the warp takes the branch and its shuffles
                        if nrow < rows:
                            src = w0
                            if cutlass.const_expr(self.n_max > 32):
                                if nrow >= 32:
                                    src = w1
                            rw = cute.arch.shuffle_sync(src, nrow & 31)
                            r = r0 + nrow
                            h = _round_bf16(_mul_rn(rAcc[t], a))
                            idx = _bf16_bits(h) - table_lo
                            entry = _ld_nc_f32(
                                table_addr
                                + Int64(cutlass.min(cutlass.max(idx, zero_i32), table_last)) * 4
                            )
                            act = _round_bf16(_mul_rn(h, h)) if idx < zero_i32 else entry
                            act = act if h > zero else zero
                            w = _round_bf16(_mul_rn(act, rw))
                            m = _abs_f32(w)
                            for off in (1, 2, 4, 8):
                                m = _max_f32(m, cute.arch.shuffle_sync_bfly(m, off))
                            sfb = _e4m3_bits(_mul_rn(c, _mul_rn(m, rcp_six)))
                            osc = _rcp(_mul_rn(_e4m3_to_f32(sfb), rc))
                            osc = osc if sfb != zero_i32 else zero
                            qv = _mul_rn(w, osc)
                            byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 1), qv)
                            if (lane & 1) == 0:
                                _st_global_u8(
                                    h_addr + Int64(r) * Int64(self.inter // 2) + Int64(col >> 1),
                                    byte,
                                )
                            if (lane & 15) == 0:
                                blk = col >> 4
                                _st_global_u8(
                                    hsf_addr
                                    + (Int64(r >> 3) * Int64(self.groups) + Int64(blk >> 2)) * 32
                                    + Int64(r & 7) * 4
                                    + Int64(blk & 3),
                                    sfb,
                                )
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, True)
            else:
                s = _ld_nc_f32(alpha2_addr + Int64(ex) * 4)
                while zeroed == 0:
                    if _ld_acquire_u32(zero_addr) >= gdx:
                        zeroed = Int32(1)
                cute.arch.mbarrier_wait(acc_full + buf, (k // NUM_ACC) & 1)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        nrow = ch * 8 + t
                        if nrow < rows:
                            src = t0
                            if cutlass.const_expr(self.n_max > 32):
                                if nrow >= 32:
                                    src = t1
                            token = cute.arch.shuffle_sync(src, nrow & 31)
                            _red_add_f32(
                                out_addr + (Int64(token) * Int64(self.hidden) + Int64(col)) * 4,
                                _mul_rn(rAcc[t], s),
                            )
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, False)
            k = k + EPI_GROUPS
            g, slot = self.unit(s_q, q_full, k)


SmallMExpertEngine.kernel.set_name_prefix(
    SmallMExpertEngine.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ----------------------------------------------------------------------------------------------------------------
def activation_table(clamp: float, device: torch.device) -> tuple[torch.Tensor, int, int]:
    """Build and cache ``(table, first_bit, last_idx)`` for clamped squared ReLU over positive BF16.

    Below ``first_bit``, ``clamped_relu2(h, clamp) == bf16(h * h)``.
    At or above ``first_bit + last_idx``, values saturate to ``table[last_idx]``.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"activation_table requires a CUDA device, got {device}")
    dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
    key = (float(clamp), dev)
    cached = _ACT_TABLES.get(key)
    if cached is not None:
        return cached
    with _ACT_TABLES_LOCK:
        cached = _ACT_TABLES.get(key)
        if cached is None:
            with torch.cuda.device(dev):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "build the small-M activation table before CUDA graph capture"
                    )
                bits = torch.arange(1, 0x7F80, dtype=torch.int32, device=dev)
                h = bits.to(torch.int16).view(torch.bfloat16)
                act = (
                    (float(clamp) * torch.tanh(h.float() / float(clamp)))
                    .to(torch.bfloat16)
                    .relu()
                    .square()
                )
                differ = (act != h.square()).nonzero()
                first = int(differ[0]) if differ.numel() else act.numel() - 1
                unsaturated = (act != act[-1]).nonzero()
                last = int(unsaturated[-1]) + 1 if unsaturated.numel() else first
                if last < first:
                    last = first
                cached = (act[first : last + 1].float().contiguous(), first + 1, last - first)
                # Wait for the FP32 conversion on the calling stream before publishing to other streams.
                torch.cuda.current_stream(dev).synchronize()
                _ACT_TABLES[key] = cached
    return cached


def shape_for(tokens: int, experts: int = 0) -> tuple[int, int]:
    """Select ``(n_max, mask_words)`` for a small-M call.

    Up to 32 tokens use 2 mask words.
    Counts 33..64 with over 256 local experts use ``(64, 2)``.
    Counts 33..128 otherwise use ``(32, 4)``, and 129..256 use ``(64, 8)``.
    """
    if tokens <= 32:
        return next(n for n in (16, 32) if tokens <= n), 2
    if tokens <= 64 and experts > LOCAL_CAP[4]:
        return 64, 2
    if tokens <= 128:
        return 32, 4
    return 64, 8


def tile_k_for(hidden: int, inter: int) -> int:
    """Return K per ring stage: 512 when both GEMMs' K divide by 512, else 256."""
    return 512 if hidden % 512 == 0 and inter % 512 == 0 else 256


def small_m_supported(
    tokens: int,
    topk: int,
    hidden: int,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    down_inv_input_scale: torch.Tensor | None = None,
    up_alpha: torch.Tensor | None = None,
    down_alpha: torch.Tensor | None = None,
) -> bool:
    """Check whether ``SmallMExpertEngine`` supports the given token count and expert weights.

    Validates token/topk caps, local expert mask capacity, 256-aligned K dimensions, and optional
    scale/alpha contiguity and lengths.
    """
    if up_weight.ndim != 3 or down_weight.ndim != 3:
        return False
    e, inter, half_h = up_weight.shape
    if not (
        0 < tokens <= MAX_TOKENS
        and 0 < topk <= MAX_TOPK
        and e > 0
        and e <= LOCAL_CAP[shape_for(tokens, e)[1]]
        and 2 * half_h == hidden
        and down_weight.shape[0] == e
        and down_weight.shape[1] == hidden
        and 2 * down_weight.shape[2] == inter
        and hidden % 256 == 0
        and inter % 256 == 0
    ):
        return False
    if down_inv_input_scale is not None and not (
        down_inv_input_scale.dtype == torch.float32
        and down_inv_input_scale.is_contiguous()
        and down_inv_input_scale.numel() == 1
    ):
        return False
    if up_alpha is not None and not (
        up_alpha.dtype == torch.float32 and up_alpha.is_contiguous() and up_alpha.numel() == e
    ):
        return False
    if down_alpha is not None and not (
        down_alpha.dtype == torch.float32 and down_alpha.is_contiguous() and down_alpha.numel() == e
    ):
        return False
    return True


def scratch_rows(tokens: int, topk: int, experts: int) -> int:
    """Rows of the FC2 input scratch: every routed slot, each active expert padded to 8 rows."""
    slots = tokens * topk
    return slots + 7 * min(experts, slots)


_STATES: dict[tuple[torch.device, int], torch.Tensor] = {}


def small_m_experts(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    up_alpha: torch.Tensor,
    down_weight: torch.Tensor,
    down_scales: torch.Tensor,
    down_inv_input_scale: torch.Tensor,
    down_alpha: torch.Tensor,
    out: torch.Tensor,
    table: tuple[torch.Tensor, int, int],
    *,
    ep_rank: int,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    state: torch.Tensor | None = None,
    spare_sms: int = 0,
) -> torch.Tensor:
    """Run ``SmallMExpertEngine``; ``out`` (FP32 ``[tokens, hidden]``) receives the rank's partial.

    ``x_q`` and ``x_sf`` hold quantized tokens with row-major linear scales.
    ``ids`` and ``weights`` hold contiguous int32 global expert ids and FP32 router weights ``[tokens, topk]``.
    This rank owns experts ``[ep_rank * E, (ep_rank + 1) * E)``.
    ``down_inv_input_scale`` is the scalar ``[1]`` FC2 inverse input scale.
    Pass ``state`` from ``new_state`` to isolate concurrent launches, and ``spare_sms`` to reserve SMs.
    """
    dev = x_q.device
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    reserved = sm_reserve()
    if spare_sms < 0 or spare_sms + reserved >= sm_count:
        raise ValueError(
            f"spare_sms ({spare_sms}) + sm_reserve() ({reserved}) must be in [0, {sm_count}) on {dev}"
        )
    e, inter, half_h = up_weight.shape
    hidden = 2 * half_h
    tokens, topk = ids.shape
    act, lo, last = table
    if act.device != dev or not act.is_contiguous() or act.dtype != torch.float32:
        raise ValueError(f"activation table tensor must be contiguous float32 on {dev}")
    for name, tensor, align in (
        ("up_weight", up_weight, 32),
        ("up_scales", up_scales, 16),
        ("down_weight", down_weight, 32),
        ("down_scales", down_scales, 16),
        ("out", out, 16),
    ):
        if tensor.data_ptr() % align != 0:
            raise ValueError(f"{name} must be {align}-byte aligned")
    if state is not None and (
        not state.is_contiguous()
        or state.device != dev
        or state.dtype != torch.int32
        or state.numel() < STATE_WORDS
        or state.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"state must be a contiguous 4-byte-aligned int32 tensor on {dev} "
            f"with at least {STATE_WORDS} elements"
        )
    n_max, mask_words = shape_for(tokens, e)
    tile_k = tile_k_for(hidden, inter)
    per_stage = (128 + n_max) * tile_k // 2 + 2 * 128 * tile_k // SF_VEC
    num_stages = min(10, ring_smem_bytes(dev) // per_stage)
    with torch.cuda.device(dev):
        if not x_q.is_contiguous() or x_q.data_ptr() % 16 != 0:
            x_q = x_q.clone(memory_format=torch.contiguous_format)
        if not x_sf.is_contiguous() or x_sf.data_ptr() % 4 != 0:
            x_sf = x_sf.clone(memory_format=torch.contiguous_format)
        if scratch is None:
            rows = scratch_rows(tokens, topk, e)
            h = torch.empty((rows, inter // 2), dtype=torch.uint8, device=dev)
            hsf = torch.empty((rows * inter // SF_VEC,), dtype=torch.uint8, device=dev)
        else:
            h, hsf = scratch
            if h.data_ptr() % 16 != 0:
                raise ValueError("scratch h must be 16-byte aligned")
            if hsf.data_ptr() % 4 != 0:
                raise ValueError("scratch hsf must be 4-byte aligned")
        if state is None:
            stream_id = torch.cuda.current_stream(dev).cuda_stream
            state_key = (dev, stream_id)
            state = _STATES.get(state_key)
            if state is None:
                if torch.cuda.is_current_stream_capturing():
                    state = new_state(dev)
                else:
                    state = _STATES[state_key] = new_state(dev)
        args = (
            gmem_ptr(up_weight, cutlass.Float4E2M1FN, 32),
            gmem_ptr(up_scales, cutlass.Float8E4M3FN, 16),
            gmem_ptr(down_weight, cutlass.Float4E2M1FN, 32),
            gmem_ptr(down_scales, cutlass.Float8E4M3FN, 16),
            gmem_ptr(down_weight, cutlass.Float4E2M1FN, 32),
            Int64(x_q.data_ptr()),
            Int64(x_sf.data_ptr()),
            Int64(ids.data_ptr()),
            Int64(weights.data_ptr()),
            Int32(tokens),
            Int32(ep_rank * e),
            Int64(down_inv_input_scale.data_ptr()),
            Int64(up_alpha.data_ptr()),
            Int64(down_alpha.data_ptr()),
            Int64(act.data_ptr()),
            Int32(lo),
            Int32(last),
            Int64(h.data_ptr()),
            Int64(hsf.data_ptr()),
            Int64(out.data_ptr()),
            Int32(out.numel() // 4),
            Int64(state.data_ptr()),
            Int32(e),
        )
        config = (hidden, inter, n_max, num_stages, tile_k, topk, mask_words)
        launch(
            lambda: SmallMExpertEngine(*config),
            (SmallMExpertEngine, e, *config),
            args,
            dev,
            spare_sms=spare_sms,
        )
    return out
