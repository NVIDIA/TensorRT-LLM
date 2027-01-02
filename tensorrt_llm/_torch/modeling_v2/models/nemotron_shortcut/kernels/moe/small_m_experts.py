# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-batch NVFP4 routed experts: FC1 -> activation -> FC2 in one persistent swap-AB launch.

A family variant of ``kernels/blackwell/moe_nvfp4_engine.py`` on main's unit queue and call
state (``PersistentMoeEngine``). The weights are the MMA's M operand (128-row tiles) and an expert's
rows its N (``n_max`` 16, 32 or 64), so an epilogue thread owns one output feature and loops
over the expert's rows only. Each active expert is one segment with I / 128 FC1 and L / 128
FC2 units. The units go round-robin over the grid, FC1 units first, and a CTA queues all of its
units at once: its weight loader streams an FC2 unit's weights while the segment's FC1 units
finish, and its activation loader acquires the segment's FC1 counter before it reads the
intermediate rows.

The engine routes the call itself from the router's ids and weights (``[T, topk]``, global
expert ids, T <= 256): every CTA ORs a T-bit token mask per local expert into shared memory and
takes the active experts in ascending order (rows in token order, each expert's rows padded to
8), split into segments of at most ``n_max`` rows. Up to 64 tokens ``n_max`` holds a whole
expert; above, it is 32. A row's token is the mask's set bit of its rank, its router weight the
slot of that token that chose the expert (a token's ids must be distinct, as top-k ids are).

FC1 epilogue, per feature f of row r (expert e, router weight w_r):
h = bf16(alpha1[e] * acc); a = bf16(relu(bf16(clamp * tanh(h / clamp)))^2) from the exact
activation table; w = bf16(a * w_r); then FlashInfer's NVFP4 arithmetic over 16 features,
sf = e4m3(c * (amax * rcp(6))) and code = e2m1(w * (sf != 0 ? rcp(sf * rcp(c)) : 0)) with
c = norm_const[e]: the values ``gather_up_clamped_relu2`` writes. The rows go to a row-major
scratch, their scales to main's 8x4 layout, which FC2 reads back.

FC2 epilogue: ``out[token, col] += alpha2[e] * acc`` as FP32 reductions, the values the
finalize kernel adds. Every CTA zeroes its share of ``out`` after its dependency wait and
counts itself on the call state; each epilogue thread acquires the full count before its first
addition.
"""

from __future__ import annotations

import contextlib
import os
import threading
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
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
from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import (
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
    ring_smem_bytes,
)
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _atom_add_relaxed,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_commit,
    _ld_acquire_u32,
    _ld_nc_f32,
    _ld_relaxed_u32,
    _ld_s32,
    _mul_rn,
    _policy_evict_first,
    _rcp,
    _red_release_add,
    _st_relaxed_u32,
)

from ..rubin_tcgen05 import (
    blockscaled_gemm,
    is_die_alternating_tensor,
    is_sm107,
    make_blockscaled_tiled_mma,
    s2t_copy_arch,
    sm_die_info_tensor,
    tmem_alloc_cols,
    tmem_sf_cols,
)
from .rubin_gather_up_clamped_relu2 import _bf16_bits, _round_bf16

SF_VEC = 16
N_MAX = (16, 32, 64, 128)  # MMA N (rows per segment) the engine compiles for
#: Tokens per call the engine takes, and the local experts its shared token masks hold for each mask width
#: (32-bit words per expert): calls of up to 64 tokens keep every expert in one segment (n_max >= T); larger calls
#: split an expert's rows into segments of n_max = 32.
MAX_TOKENS = 256
MASK_WORDS = (2, 4, 8, 16, 32)
# Diagnostic A/B override (default unset -> 512 on SM107, 256 on SM103): cap token rows routed to SmallMExpertEngine.
_SME_MAX_TOKENS_ENV = os.environ.get("TLLM_SHORTCUT_SME_MAX_TOKENS")
STATE_WORDS = 1408
_ACT_TABLES: dict = {}
_ACT_TABLES_LOCK = threading.Lock()
LOCAL_CAP = {2: 512, 4: 256, 8: 256, 16: 160, 32: 160}
MAX_TOPK = 32
# Call-state bytes of the CTAs' "output zeroed" counts, one int32 per parity (free words of
# main's state layout: gen, done and the ticket pools take bytes 0-15, the counters start at 64).
_ZERO_OFFSET = 16
# Per-parity cache-line-isolated atomic work-stealing cursors for dual-die SM107:
# [fc1_d0, fc1_d1, fc2_d0, fc2_d1] x 2 parities, 128 B stride each to eliminate cross-die
# L2 false sharing (placed at byte 4608, strictly above _CNT_OFFSET + 2 * CNT_CAP * 4 = 4160).
_DIE_CUR_OFFSET = 4608
_DIE_CUR_STRIDE = 128
_STATE_WORDS = (_DIE_CUR_OFFSET + 2 * 4 * _DIE_CUR_STRIDE) // 4

_SPARE_SMS_TLS = threading.local()


@contextlib.contextmanager
def small_m_spare_sms(n: int):
    """Temporarily reserve ``n`` SMs out of ``small_m_experts``'s persistent grid."""
    prev = getattr(_SPARE_SMS_TLS, "n", 0)
    _SPARE_SMS_TLS.n = int(n)
    try:
        yield
    finally:
        _SPARE_SMS_TLS.n = prev


__all__ = ["N_MAX", "scratch_rows", "small_m_experts", "small_m_spare_sms", "small_m_supported"]


# ----------------------------------------------------------------------------------------------------------------
# PTX helpers
# ----------------------------------------------------------------------------------------------------------------
def _st_global_u8(addr: Int64, v) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u8 [{$r0}], t; }", read_only_args=[addr, v]
    )


def _st_global_u16(addr: Int64, v) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u16 [{$r0}], t; }", read_only_args=[addr, v]
    )


def _st_global_v4_u32(addr: Int64, w0, w1, w2, w3) -> None:
    cute.arch.inline_ptx(
        "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[addr, w0, w1, w2, w3],
    )


def _st_global_zero_v4(addr: Int64) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b32 z; mov.b32 z, 0; st.global.v4.b32 [{$r0}], {z, z, z, z}; }",
        read_only_args=[addr],
    )


def _cp_async_4(dst: Int32, src: Int64) -> None:
    cute.arch.inline_ptx(
        "cp.async.ca.shared.global [{$r0}], [{$r1}], 4;", read_only_args=[dst, src]
    )


def _red_add_f32(addr: Int64, v) -> None:
    cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _abs_f32(x):
    return cute.arch.inline_ptx(
        "abs.f32 {$w0}, {$r0};", write_only_types=[cutlass.Float32], read_only_args=[x]
    )


def _max_f32(a, b):
    return cute.arch.inline_ptx(
        "max.f32 {$w0}, {$r0}, {$r1};", write_only_types=[cutlass.Float32], read_only_args=[a, b]
    )


def _e4m3_bits(x):
    """e4m3 (nearest even, saturating) of x as 0..255."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, {$r0}; cvt.u32.u16 {$w0}, t; }",
        write_only_types=[Int32],
        read_only_args=[x],
    ) & Int32(0xFF)


def _e4m3_to_f32(b):
    return cute.arch.inline_ptx(
        "{ .reg .b16 t, l, u; .reg .b32 h; cvt.u16.u32 t, {$r0}; cvt.rn.f16x2.e4m3x2 h, t; mov.b32 {l, u}, h;"
        " cvt.f32.f16 {$w0}, l; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[b],
    )


def _e2m1x2(hi, lo):
    """One byte of two E2M1 codes (lo in the low nibble), nearest even, saturating."""
    return cute.arch.inline_ptx(
        "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, {$r0}, {$r1}; cvt.u32.u8 {$w0}, t; }",
        write_only_types=[Int32],
        read_only_args=[hi, lo],
    )


# ----------------------------------------------------------------------------------------------------------------
class SmallMExpertEngine(PersistentMoeEngine):
    """Compile-time configuration: ``hidden`` (FC1 K and FC2 N), ``inter`` (FC1 N and FC2 K),
    ``n_max`` (MMA N, rows per segment), ``num_stages`` (ring depth), ``tile_k`` (K per ring
    stage), ``topk``, ``mask_words`` (32-bit token-mask words per expert: up to 32 x mask_words
    tokens). Warps: 0 weight TMA, 1 activation loader, 2 MMA, 3 unit scheduler, 4-11 two epilogue
    groups taking alternate units."""

    fc2_wait_in_scheduler = False

    def __init__(
        self,
        hidden,
        inter,
        n_max,
        num_stages,
        tile_k,
        topk,
        mask_words,
        die_mode=0,
        l2_prefetch=0,
        vec_store=True,
        num_acc=NUM_ACC,
        cross_pf=False,
        heavy_first=False,
        coalesced_b=False,
        interleave_lag=0,
    ):
        assert tile_k in (256, 512) and n_max in N_MAX and 1 <= topk <= MAX_TOPK
        assert mask_words in MASK_WORDS
        assert num_acc in (2, 4)
        super().__init__(hidden, inter, n_max, num_stages, tile_k)
        # One I-wide projection: I / 128 weight tiles per segment.
        self.m1_tiles = inter // TILE_M
        self.topk = topk
        self.mask_words = mask_words
        self.die_mode = int(die_mode)
        assert self.die_mode in (0, 2)
        self.l2_prefetch = int(l2_prefetch)
        self.vec_store = bool(vec_store)
        self.num_acc = int(num_acc)
        self.cross_pf = bool(cross_pf)
        self.heavy_first = int(heavy_first)
        self.coalesced_b = bool(coalesced_b)
        self.interleave_lag = max(0, int(interleave_lag))
        assert self.heavy_first in (0, 1, 2, 3, 4)
        self.local_cap = LOCAL_CAP[mask_words]
        # segments: one per active expert, plus one per further n_max rows of an expert
        # (mask_words == 2 guarantees tokens <= n_max, so every active expert fits in 1 segment)
        t_max = 32 * mask_words
        slots = t_max * topk
        extra = slots // n_max if (mask_words > 2 and t_max > n_max) else 0
        self.seg_cap = (min(self.local_cap, slots) + extra + 31) // 32 * 32
        assert self.seg_cap <= CNT_CAP, "segment counters per call"
        self.groups = inter // 64  # 4-scale groups per intermediate row (8x4 layout)
        self.sfb_n = 128
        self.sm107 = is_sm107()
        self.b_stage_bytes = n_max * tile_k // 2
        self.sfb_stage_bytes = self.sfb_n * (tile_k // SF_VEC)
        self.kchunks = tile_k // 32  # 16-byte chunks of one activation row per stage
        self.kgroups = tile_k // 64  # 4-scale groups per row per stage

    def _setup(self):
        self.tiled_mma = make_blockscaled_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, self.n_max),
            sm107=self.sm107,
        )
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.mma_inst_tile_k = self.tile_k // mma_inst_k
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
        self.tiled_mma_sfb = make_blockscaled_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.sfb_n),
            sm107=self.sm107,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, self.sfb_n, self.tile_k), SF_VEC, self.num_stages
        )
        sfa_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
            self.tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
        )
        sfb_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
            self.tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
        )
        self.num_sfa_tmem_cols = tmem_sf_cols(sfa_tmem_layout, self.sf_dtype)
        self.num_sfb_tmem_cols = tmem_sf_cols(sfb_tmem_layout, self.sf_dtype)
        total = self.num_acc * self.n_max + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_tmem_cols = tmem_alloc_cols(total, sm107=self.sm107)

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
        w1_addr: Int64,
        w2_addr: Int64,
        die_mask_addr: Int64,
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
            w1_addr,
            w2_addr,
            die_mask_addr,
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
        w1_addr: Int64,
        w2_addr: Int64,
        die_mask_addr: Int64,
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
            acc_bars: cute.struct.MemRange[cutlass.Int64, self.num_acc * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            nseg: cute.struct.MemRange[cutlass.Int32, 4]
            mask: cute.struct.MemRange[cutlass.Int32, MW * self.local_cap]
            seg_e: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            seg_r0: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            seg_n: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            seg_j: cute.struct.MemRange[cutlass.Int32, self.seg_cap]
            tok: cute.struct.MemRange[cutlass.Int32, self.n_max]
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
        s_tok = storage.tok.get_tensor(cute.make_layout(self.n_max))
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
            num_stages=self.num_acc,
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
        par = gen & Int32(1)
        if cutlass.const_expr(self.die_mode == 3 or self.die_mode == 5):
            if tidx == 0:
                smid = Int32(cute.arch.smid())
                info = _ld_s32(die_mask_addr + Int64(smid) * 4)
                my_die = (info >> Int32(24)) & Int32(1)
                cur_base = (
                    state_addr + Int64(_DIE_CUR_OFFSET) + Int64(par) * Int64(4 * _DIE_CUR_STRIDE)
                )
                my_rank = _atom_add_relaxed(
                    cur_base + Int64(my_die) * Int64(_DIE_CUR_STRIDE), Int32(1)
                )
                s_nseg[1] = my_die
                s_nseg[2] = my_rank
                _red_release_add(cur_base + Int64(2 * _DIE_CUR_STRIDE), Int32(1))
        # In mode 0, each CTA zeroes its share of the FP32 output before the all-CTA barrier;
        # guided mode (die_mode == 2) zeroes `out` on the stream prior to launch.
        if cutlass.const_expr(self.die_mode == 0):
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
            if cutlass.const_expr(self.heavy_first == 1):
                nsg_hi = Int32(0)
                nsg_md = Int32(0)
                nsg_lo = Int32(0)
                npad = Int32(0)
                for q in cutlass.range_constexpr(EPL):
                    e = lane * EPL + q
                    c = Int32(0)
                    if e < n_exp:
                        for w in cutlass.range_constexpr(MW):
                            c = c + _popc(s_mask[MW * e + w])
                    cnts[q] = c
                    if c > 0:
                        nsegs_e = (c + (self.n_max - 1)) // self.n_max
                        for jj in cutlass.range(nsegs_e, unroll=1):
                            rn = cutlass.min(c - jj * self.n_max, self.n_max)
                            if rn > Int32(16):
                                nsg_hi = nsg_hi + Int32(1)
                            elif rn > Int32(4):
                                nsg_md = nsg_md + Int32(1)
                            else:
                                nsg_lo = nsg_lo + Int32(1)
                        npad = npad + ((c + 7) & Int32(-8))
                ia_hi = nsg_hi
                ia_md = nsg_md
                ia_lo = nsg_lo
                ip = npad
                for off in (1, 2, 4, 8, 16):
                    th = cute.arch.shuffle_sync_up(ia_hi, off)
                    tm = cute.arch.shuffle_sync_up(ia_md, off)
                    tl = cute.arch.shuffle_sync_up(ia_lo, off)
                    tp = cute.arch.shuffle_sync_up(ip, off)
                    if lane >= off:
                        ia_hi = ia_hi + th
                        ia_md = ia_md + tm
                        ia_lo = ia_lo + tl
                        ip = ip + tp
                tot_hi = cute.arch.shuffle_sync(ia_hi, 31)
                tot_md = cute.arch.shuffle_sync(ia_md, 31)
                sa_hi = ia_hi - nsg_hi
                sa_md = tot_hi + (ia_md - nsg_md)
                sa_lo = tot_hi + tot_md + (ia_lo - nsg_lo)
                sp = ip - npad
                for q in cutlass.range_constexpr(EPL):
                    c = cnts[q]
                    if c > 0:
                        e = lane * EPL + q
                        for jj in cutlass.range((c + (self.n_max - 1)) // self.n_max, unroll=1):
                            rn = cutlass.min(c - jj * self.n_max, self.n_max)
                            sa = sa_lo
                            if rn > Int32(16):
                                sa = sa_hi
                                sa_hi = sa_hi + Int32(1)
                            elif rn > Int32(4):
                                sa = sa_md
                                sa_md = sa_md + Int32(1)
                            else:
                                sa_lo = sa_lo + Int32(1)
                            s_seg_e[sa] = e
                            s_seg_j[sa] = jj * self.n_max
                            s_seg_r0[sa] = sp + jj * self.n_max
                            s_seg_n[sa] = rn
                        sp = sp + ((c + 7) & Int32(-8))
                if lane == 31:
                    s_nseg[0] = ia_hi + ia_md + ia_lo
            elif cutlass.const_expr(self.heavy_first >= 2):
                hf_thr = 16 if self.heavy_first == 2 else (24 if self.heavy_first == 3 else 32)
                nsg_hi = Int32(0)
                nsg_lo = Int32(0)
                npad = Int32(0)
                for q in cutlass.range_constexpr(EPL):
                    e = lane * EPL + q
                    c = Int32(0)
                    if e < n_exp:
                        for w in cutlass.range_constexpr(MW):
                            c = c + _popc(s_mask[MW * e + w])
                    cnts[q] = c
                    if c > 0:
                        nsegs_e = (c + (self.n_max - 1)) // self.n_max
                        for jj in cutlass.range(nsegs_e, unroll=1):
                            rn = cutlass.min(c - jj * self.n_max, self.n_max)
                            if rn > Int32(hf_thr):
                                nsg_hi = nsg_hi + Int32(1)
                            else:
                                nsg_lo = nsg_lo + Int32(1)
                        npad = npad + ((c + 7) & Int32(-8))
                ia_hi = nsg_hi
                ia_lo = nsg_lo
                ip = npad
                for off in (1, 2, 4, 8, 16):
                    th = cute.arch.shuffle_sync_up(ia_hi, off)
                    tl = cute.arch.shuffle_sync_up(ia_lo, off)
                    tp = cute.arch.shuffle_sync_up(ip, off)
                    if lane >= off:
                        ia_hi = ia_hi + th
                        ia_lo = ia_lo + tl
                        ip = ip + tp
                tot_hi = cute.arch.shuffle_sync(ia_hi, 31)
                sa_hi = ia_hi - nsg_hi
                sa_lo = tot_hi + (ia_lo - nsg_lo)
                sp = ip - npad
                for q in cutlass.range_constexpr(EPL):
                    c = cnts[q]
                    if c > 0:
                        e = lane * EPL + q
                        for jj in cutlass.range((c + (self.n_max - 1)) // self.n_max, unroll=1):
                            rn = cutlass.min(c - jj * self.n_max, self.n_max)
                            sa = sa_lo
                            if rn > Int32(hf_thr):
                                sa = sa_hi
                                sa_hi = sa_hi + Int32(1)
                            else:
                                sa_lo = sa_lo + Int32(1)
                            s_seg_e[sa] = e
                            s_seg_j[sa] = jj * self.n_max
                            s_seg_r0[sa] = sp + jj * self.n_max
                            s_seg_n[sa] = rn
                        sp = sp + ((c + 7) & Int32(-8))
                if lane == 31:
                    s_nseg[0] = ia_hi + ia_lo
            else:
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
        zero_addr = state_addr + Int64(_ZERO_OFFSET) + Int64(par) * 4
        if tidx == 0:
            # every thread's zeroing stores precede the barrier above
            _red_release_add(zero_addr, Int32(1))
            if bidx == 0:
                _st_relaxed_u32(state_addr + Int64(_ZERO_OFFSET) + Int64(1 - par) * 4, Int32(0))
                # Always clear next parity's work-stealing cursors even on non-die-aware calls
                # so alternating die_aware=False/True on the same device never sees stale cursors.
                nxt_cur = (
                    state_addr
                    + Int64(_DIE_CUR_OFFSET)
                    + Int64(1 - par) * Int64(4 * _DIE_CUR_STRIDE)
                )
                for c_idx in cutlass.range_constexpr(4):
                    _st_relaxed_u32(nxt_cur + Int64(c_idx * _DIE_CUR_STRIDE), Int32(0))
                    _st_relaxed_u32(nxt_cur + Int64(c_idx * _DIE_CUR_STRIDE + 4), Int32(0))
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
                nseg,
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
            self.schedule(
                s_q,
                q_full,
                s_seg_e,
                s_nseg,
                nseg,
                u1,
                u2,
                bidx,
                gdx,
                lane,
                state_addr,
                zero_addr,
                par,
                w1_addr,
                w2_addr,
                die_mask_addr,
            )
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
    def first_unit(self, s_q, q_full, u1, bidx):
        """A loader's first unit: from the scheduler queue when die-aware, else static round-robin."""
        g = Int32(-1)
        if cutlass.const_expr(self.die_mode > 0):
            cute.arch.mbarrier_wait(q_full, 0)
            g = s_q[0]
        else:
            if bidx < u1:
                g = bidx
            else:
                cute.arch.mbarrier_wait(q_full, 0)
                g = s_q[0]
        return g

    @cute.jit
    def _count_die_units(
        self,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
    ):
        """Return (die0_units, die1_units) for one phase across all active segments."""
        chunk_bytes = 2 << 20
        total = nseg * Int32(m_tiles)
        n_u0 = Int32(0)
        if cutlass.const_expr(
            ex_bytes % (2 * chunk_bytes) == 0
            and tile_bytes <= chunk_bytes
            and chunk_bytes % tile_bytes == 0
        ):
            n_u0 = nseg * Int32(m_tiles // 2)
        elif cutlass.const_expr(ex_bytes == chunk_bytes):
            c0 = Int32(0)
            for seg in cutlass.range(nseg, unroll=1):
                if (s_seg_e[seg] & Int32(1)) == Int32(0):
                    c0 = c0 + Int32(1)
            n_u0 = c0 * Int32(m_tiles)
        else:
            for seg in cutlass.range(nseg, unroll=1):
                ex_base = w_addr + Int64(s_seg_e[seg]) * Int64(ex_bytes)
                pos = Int32(0)
                while pos < Int32(m_tiles):
                    addr = ex_base + Int64(pos) * Int64(tile_bytes)
                    udie = Int32((addr >> Int64(21)) & Int64(1))
                    rem_bytes = Int32(chunk_bytes) - Int32(addr & Int64(chunk_bytes - 1))
                    step = (rem_bytes + Int32(tile_bytes - 1)) // Int32(tile_bytes)
                    run_end = cutlass.min(pos + step, Int32(m_tiles))
                    if udie == Int32(0):
                        n_u0 = n_u0 + (run_end - pos)
                    pos = run_end
        return n_u0, total - n_u0

    @cute.jit
    def _push_die_units_range(
        self,
        s_q,
        q_full,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        base_unit,
        target_die,
        lo,
        hi,
        my_rank,
        n_my_die,
        k,
    ):
        """Zero-atomic static round-robin over target_die's unit indices in [lo, hi)."""
        chunk_bytes = 2 << 20
        if lo < hi:
            if cutlass.const_expr(
                ex_bytes % (2 * chunk_bytes) == 0
                and tile_bytes <= chunk_bytes
                and chunk_bytes % tile_bytes == 0
            ):
                half = m_tiles // 2
                t_per_chunk = chunk_bytes // tile_bytes
                for idx in cutlass.range(lo + my_rank, hi, n_my_die, unroll=1):
                    seg = idx // Int32(half)
                    rem = idx % Int32(half)
                    mt = ((rem // Int32(t_per_chunk)) * Int32(2) + target_die) * Int32(
                        t_per_chunk
                    ) + (rem % Int32(t_per_chunk))
                    self._push(s_q, q_full, k, base_unit + seg * Int32(m_tiles) + mt)
                    k = k + 1
            elif cutlass.const_expr(ex_bytes == chunk_bytes):
                seen = Int32(0)
                next_mine = lo + my_rank
                for seg in cutlass.range(nseg, unroll=1):
                    if (s_seg_e[seg] & Int32(1)) == target_die:
                        end_s = seen + Int32(m_tiles)
                        lim = cutlass.min(end_s, hi)
                        while next_mine < lim:
                            self._push(
                                s_q,
                                q_full,
                                k,
                                base_unit + seg * Int32(m_tiles) + (next_mine - seen),
                            )
                            k = k + 1
                            next_mine = next_mine + n_my_die
                        seen = end_s
            else:
                seen = Int32(0)
                next_mine = lo + my_rank
                for seg in cutlass.range(nseg, unroll=1):
                    ex_base = w_addr + Int64(s_seg_e[seg]) * Int64(ex_bytes)
                    pos = Int32(0)
                    while pos < Int32(m_tiles):
                        addr = ex_base + Int64(pos) * Int64(tile_bytes)
                        udie = Int32((addr >> Int64(21)) & Int64(1))
                        rem_bytes = Int32(chunk_bytes) - Int32(addr & Int64(chunk_bytes - 1))
                        step = (rem_bytes + Int32(tile_bytes - 1)) // Int32(tile_bytes)
                        run_end = cutlass.min(pos + step, Int32(m_tiles))
                        if udie == target_die:
                            end_s = seen + (run_end - pos)
                            lim = cutlass.min(end_s, hi)
                            while next_mine < lim:
                                self._push(
                                    s_q,
                                    q_full,
                                    k,
                                    base_unit + seg * Int32(m_tiles) + pos + (next_mine - seen),
                                )
                                k = k + 1
                                next_mine = next_mine + n_my_die
                            seen = end_s
                        pos = run_end
        return k

    @cute.jit
    def _count_die_units_warp(
        self,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        lane,
    ):
        """Warp-parallel (32-lane) die-0/die-1 unit count for one phase (~40ns for nseg<=128)."""
        chunk_bytes = 2 << 20
        total = nseg * Int32(m_tiles)
        n_u0 = Int32(0)
        if cutlass.const_expr(
            ex_bytes % (2 * chunk_bytes) == 0
            and tile_bytes <= chunk_bytes
            and chunk_bytes % tile_bytes == 0
        ):
            n_u0 = nseg * Int32(m_tiles // 2)
        elif cutlass.const_expr(ex_bytes == chunk_bytes):
            c0 = Int32(0)
            for seg in cutlass.range(lane, nseg, 32, unroll=1):
                if (s_seg_e[seg] & Int32(1)) == Int32(0):
                    c0 = c0 + Int32(1)
            for off in (16, 8, 4, 2, 1):
                c0 = c0 + cute.arch.shuffle_sync_bfly(c0, off)
            n_u0 = c0 * Int32(m_tiles)
        else:
            u0 = Int32(0)
            for seg in cutlass.range(lane, nseg, 32, unroll=1):
                ex_base = w_addr + Int64(s_seg_e[seg]) * Int64(ex_bytes)
                pos = Int32(0)
                while pos < Int32(m_tiles):
                    addr = ex_base + Int64(pos) * Int64(tile_bytes)
                    udie = Int32((addr >> Int64(21)) & Int64(1))
                    rem_bytes = Int32(chunk_bytes) - Int32(addr & Int64(chunk_bytes - 1))
                    step = (rem_bytes + Int32(tile_bytes - 1)) // Int32(tile_bytes)
                    run_end = cutlass.min(pos + step, Int32(m_tiles))
                    if udie == Int32(0):
                        u0 = u0 + (run_end - pos)
                    pos = run_end
            for off in (16, 8, 4, 2, 1):
                u0 = u0 + cute.arch.shuffle_sync_bfly(u0, off)
            n_u0 = u0
        return n_u0, total - n_u0

    @cute.jit
    def _push_die_balanced_precounted(
        self,
        s_q,
        q_full,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        base_unit,
        my_die,
        other_die,
        my_rank,
        n_my_die,
        n_other_die,
        n_u0,
        n_u1,
        k,
    ):
        """Zero-atomic die-local scheduling with exact static spillover using precounted (n_u0, n_u1)."""
        n_tot = n_u0 + n_u1
        n_d0 = n_my_die if my_die == Int32(0) else n_other_die
        n_d1 = n_other_die if my_die == Int32(0) else n_my_die
        g_tot = n_d0 + n_d1
        t_d0 = Int32(0)
        if n_d0 == Int32(0):
            t_d0 = Int32(0)
        elif n_d1 == Int32(0):
            t_d0 = n_tot
        else:
            t_d0 = (n_tot * n_d0 + (g_tot >> Int32(1))) // g_tot
        t_d1 = n_tot - t_d0
        my_u = n_u0 if my_die == Int32(0) else n_u1
        my_t = t_d0 if my_die == Int32(0) else t_d1
        peer_u = n_u1 if my_die == Int32(0) else n_u0
        peer_t = t_d1 if my_die == Int32(0) else t_d0
        local_hi = cutlass.min(my_u, my_t)
        k = self._push_die_units_range(
            s_q,
            q_full,
            s_seg_e,
            nseg,
            m_tiles,
            ex_bytes,
            tile_bytes,
            w_addr,
            base_unit,
            my_die,
            Int32(0),
            local_hi,
            my_rank,
            n_my_die,
            k,
        )
        if peer_u > peer_t:
            k = self._push_die_units_range(
                s_q,
                q_full,
                s_seg_e,
                nseg,
                m_tiles,
                ex_bytes,
                tile_bytes,
                w_addr,
                base_unit,
                other_die,
                peer_t,
                peer_u,
                my_rank,
                n_my_die,
                k,
            )
        return k

    @cute.jit
    def _push_die_balanced(
        self,
        s_q,
        q_full,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        base_unit,
        my_die,
        other_die,
        my_rank,
        n_my_die,
        n_other_die,
        k,
    ):
        """Zero-atomic die-local scheduling with exact static spillover when dies or SM counts are imbalanced."""
        n_u0, n_u1 = self._count_die_units(s_seg_e, nseg, m_tiles, ex_bytes, tile_bytes, w_addr)
        return self._push_die_balanced_precounted(
            s_q,
            q_full,
            s_seg_e,
            nseg,
            m_tiles,
            ex_bytes,
            tile_bytes,
            w_addr,
            base_unit,
            my_die,
            other_die,
            my_rank,
            n_my_die,
            n_other_die,
            n_u0,
            n_u1,
            k,
        )

    @cute.jit
    def _push_one_seg_die_static(
        self,
        s_q,
        q_full,
        seg,
        ex,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        base_unit,
        target_die,
        seen,
        next_mine,
        n_my_die,
        k,
    ):
        """Emit one segment's tiles homed on ``target_die`` using static round-robin cursors."""
        chunk_bytes = 2 << 20
        if cutlass.const_expr(
            ex_bytes % (2 * chunk_bytes) == 0
            and tile_bytes <= chunk_bytes
            and chunk_bytes % tile_bytes == 0
        ):
            half = m_tiles // 2
            t_per_chunk = chunk_bytes // tile_bytes
            end_s = seen + Int32(half)
            while next_mine < end_s:
                rem = next_mine - seen
                mt = ((rem // Int32(t_per_chunk)) * Int32(2) + target_die) * Int32(t_per_chunk) + (
                    rem % Int32(t_per_chunk)
                )
                self._push(s_q, q_full, k, base_unit + seg * Int32(m_tiles) + mt)
                k = k + 1
                next_mine = next_mine + n_my_die
            seen = end_s
        elif cutlass.const_expr(ex_bytes == chunk_bytes):
            if (ex & Int32(1)) == target_die:
                end_s = seen + Int32(m_tiles)
                while next_mine < end_s:
                    self._push(
                        s_q, q_full, k, base_unit + seg * Int32(m_tiles) + (next_mine - seen)
                    )
                    k = k + 1
                    next_mine = next_mine + n_my_die
                seen = end_s
        else:
            ex_base = w_addr + Int64(ex) * Int64(ex_bytes)
            pos = Int32(0)
            while pos < Int32(m_tiles):
                addr = ex_base + Int64(pos) * Int64(tile_bytes)
                udie = Int32((addr >> Int64(21)) & Int64(1))
                rem_bytes = Int32(chunk_bytes) - Int32(addr & Int64(chunk_bytes - 1))
                step = (rem_bytes + Int32(tile_bytes - 1)) // Int32(tile_bytes)
                run_end = cutlass.min(pos + step, Int32(m_tiles))
                if udie == target_die:
                    end_s = seen + (run_end - pos)
                    while next_mine < end_s:
                        self._push(
                            s_q,
                            q_full,
                            k,
                            base_unit + seg * Int32(m_tiles) + pos + (next_mine - seen),
                        )
                        k = k + 1
                        next_mine = next_mine + n_my_die
                    seen = end_s
                pos = run_end
        return seen, next_mine, k

    @cute.jit
    def _push_die_units_static(
        self,
        s_q,
        q_full,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        base_unit,
        my_die,
        my_rank,
        n_my_die,
        k,
    ):
        """Zero-atomic O(1)/run static die-local round-robin when 1-CTA/SM bijection holds."""
        chunk_bytes = 2 << 20
        if cutlass.const_expr(
            ex_bytes % (2 * chunk_bytes) == 0
            and tile_bytes <= chunk_bytes
            and chunk_bytes % tile_bytes == 0
        ):
            half = m_tiles // 2
            t_per_chunk = chunk_bytes // tile_bytes
            for idx in cutlass.range(my_rank, nseg * Int32(half), n_my_die, unroll=1):
                seg = idx // Int32(half)
                rem = idx % Int32(half)
                mt = ((rem // Int32(t_per_chunk)) * Int32(2) + my_die) * Int32(t_per_chunk) + (
                    rem % Int32(t_per_chunk)
                )
                self._push(s_q, q_full, k, base_unit + seg * Int32(m_tiles) + mt)
                k = k + 1
        elif cutlass.const_expr(ex_bytes == chunk_bytes):
            seen = Int32(0)
            next_mine = my_rank
            for seg in cutlass.range(nseg, unroll=1):
                if (s_seg_e[seg] & Int32(1)) == my_die:
                    end_s = seen + Int32(m_tiles)
                    while next_mine < end_s:
                        self._push(
                            s_q, q_full, k, base_unit + seg * Int32(m_tiles) + (next_mine - seen)
                        )
                        k = k + 1
                        next_mine = next_mine + n_my_die
                    seen = end_s
        else:
            seen = Int32(0)
            next_mine = my_rank
            for seg in cutlass.range(nseg, unroll=1):
                ex_base = w_addr + Int64(s_seg_e[seg]) * Int64(ex_bytes)
                pos = Int32(0)
                while pos < Int32(m_tiles):
                    addr = ex_base + Int64(pos) * Int64(tile_bytes)
                    udie = Int32((addr >> Int64(21)) & Int64(1))
                    rem_bytes = Int32(chunk_bytes) - Int32(addr & Int64(chunk_bytes - 1))
                    step = (rem_bytes + Int32(tile_bytes - 1)) // Int32(tile_bytes)
                    run_end = cutlass.min(pos + step, Int32(m_tiles))
                    if udie == my_die:
                        end_s = seen + (run_end - pos)
                        while next_mine < end_s:
                            self._push(
                                s_q,
                                q_full,
                                k,
                                base_unit + seg * Int32(m_tiles) + pos + (next_mine - seen),
                            )
                            k = k + 1
                            next_mine = next_mine + n_my_die
                        seen = end_s
                    pos = run_end
        return k

    @cute.jit
    def _claim_chunk(self, cur_addr, big_chunk, tail_start, cur_idx, is_steal: cutlass.Constexpr):
        c = Int32(1)
        if cutlass.const_expr(not is_steal):
            if cur_idx < tail_start:
                c = big_chunk
        lo = _atom_add_relaxed(cur_addr, c)
        return lo, lo + c

    @cute.jit
    def _push_die_pass_ws(
        self,
        s_q,
        q_full,
        s_seg_e,
        nseg,
        m_tiles: cutlass.Constexpr,
        ex_bytes: cutlass.Constexpr,
        tile_bytes: cutlass.Constexpr,
        w_addr,
        base_unit,
        target_die,
        cur_addr,
        gdx,
        is_steal: cutlass.Constexpr,
        k,
        use_big_chunk: cutlass.Constexpr = True,
    ):
        """Claim units homed on ``target_die`` via guided chunked work-stealing.

        ``w_addr`` is 4 MiB-aligned with alternating 2 MiB chunks per die (bit 21 = die).
        """
        chunk_bytes = 2 << 20
        max_units = nseg * Int32(m_tiles)
        half_est = max_units >> Int32(1)
        die_gdx = cutlass.max(Int32(1), gdx >> Int32(1))
        tail_start = half_est - die_gdx
        big_chunk = Int32(1)
        if cutlass.const_expr((not is_steal) and use_big_chunk):
            if half_est >= die_gdx * Int32(4):
                big_chunk = Int32(4)
            elif half_est >= die_gdx * Int32(2):
                big_chunk = Int32(2)

        if cutlass.const_expr(
            ex_bytes % (2 * chunk_bytes) == 0
            and tile_bytes <= chunk_bytes
            and chunk_bytes % tile_bytes == 0
        ):
            half = m_tiles // 2
            t_per_chunk = chunk_bytes // tile_bytes
            total = nseg * Int32(half)
            do_work = Int32(1)
            if cutlass.const_expr(is_steal):
                if _ld_relaxed_u32(cur_addr) >= total:
                    do_work = Int32(0)
            if do_work != 0:
                idx, idx_hi = self._claim_chunk(cur_addr, big_chunk, tail_start, Int32(0), is_steal)
                while idx < total:
                    end_c = cutlass.min(idx_hi, total)
                    while idx < end_c:
                        seg = idx // Int32(half)
                        rem = idx % Int32(half)
                        mt = ((rem // Int32(t_per_chunk)) * Int32(2) + target_die) * Int32(
                            t_per_chunk
                        ) + (rem % Int32(t_per_chunk))
                        self._push(s_q, q_full, k, base_unit + seg * Int32(m_tiles) + mt)
                        k = k + 1
                        idx = idx + 1
                    idx, idx_hi = self._claim_chunk(cur_addr, big_chunk, tail_start, idx, is_steal)
        elif cutlass.const_expr(ex_bytes == chunk_bytes):
            done_addr = cur_addr + Int64(4)
            do_work = Int32(1)
            if _ld_relaxed_u32(done_addr) != 0:
                do_work = Int32(0)
            if do_work != 0:
                seen = Int32(0)
                claim_lo, claim_hi = self._claim_chunk(
                    cur_addr, big_chunk, tail_start, Int32(0), is_steal
                )
                seg = Int32(0)
                keep = Int32(1) if claim_lo < max_units else Int32(0)
                while keep != 0:
                    if (s_seg_e[seg] & Int32(1)) == target_die:
                        end_s = seen + Int32(m_tiles)
                        while claim_lo < end_s:
                            self._push(
                                s_q,
                                q_full,
                                k,
                                base_unit + seg * Int32(m_tiles) + (claim_lo - seen),
                            )
                            k = k + 1
                            claim_lo = claim_lo + 1
                            if claim_lo == claim_hi:
                                if _ld_relaxed_u32(done_addr) != 0:
                                    claim_lo = max_units
                                    claim_hi = max_units
                                else:
                                    claim_lo, claim_hi = self._claim_chunk(
                                        cur_addr, big_chunk, tail_start, claim_lo, is_steal
                                    )
                        seen = end_s
                    seg = seg + 1
                    if seg >= nseg:
                        _st_relaxed_u32(done_addr, Int32(1))
                        keep = Int32(0)
                    elif claim_lo >= seen + (nseg - seg) * Int32(m_tiles):
                        keep = Int32(0)
        else:
            done_addr = cur_addr + Int64(4)
            do_work = Int32(1)
            if _ld_relaxed_u32(done_addr) != 0:
                do_work = Int32(0)
            if do_work != 0:
                seen = Int32(0)
                claim_lo, claim_hi = self._claim_chunk(
                    cur_addr, big_chunk, tail_start, Int32(0), is_steal
                )
                seg = Int32(0)
                keep = Int32(1) if claim_lo < max_units else Int32(0)
                while keep != 0:
                    ex_base = w_addr + Int64(s_seg_e[seg]) * Int64(ex_bytes)
                    pos = Int32(0)
                    while pos < Int32(m_tiles):
                        addr = ex_base + Int64(pos) * Int64(tile_bytes)
                        udie = Int32((addr >> Int64(21)) & Int64(1))
                        rem_bytes = Int32(chunk_bytes) - Int32(addr & Int64(chunk_bytes - 1))
                        step = (rem_bytes + Int32(tile_bytes - 1)) // Int32(tile_bytes)
                        run_end = cutlass.min(pos + step, Int32(m_tiles))
                        if udie == target_die:
                            end_s = seen + (run_end - pos)
                            while claim_lo < end_s:
                                self._push(
                                    s_q,
                                    q_full,
                                    k,
                                    base_unit + seg * Int32(m_tiles) + pos + (claim_lo - seen),
                                )
                                k = k + 1
                                claim_lo = claim_lo + 1
                                if claim_lo == claim_hi:
                                    if _ld_relaxed_u32(done_addr) != 0:
                                        claim_lo = max_units
                                        claim_hi = max_units
                                    else:
                                        claim_lo, claim_hi = self._claim_chunk(
                                            cur_addr, big_chunk, tail_start, claim_lo, is_steal
                                        )
                            seen = end_s
                        pos = run_end
                    seg = seg + 1
                    if seg >= nseg:
                        _st_relaxed_u32(done_addr, Int32(1))
                        keep = Int32(0)
                    elif claim_lo >= seen + (nseg - seg) * Int32(m_tiles):
                        keep = Int32(0)
        return k

    @cute.jit
    def schedule(
        self,
        s_q,
        q_full,
        s_seg_e,
        s_nseg,
        nseg,
        u1,
        u2,
        bidx,
        gdx,
        lane,
        state_addr,
        zero_addr,
        par,
        w1_addr,
        w2_addr,
        die_mask_addr,
    ):
        """Warp 3: this CTA's units (zero-atomic static die-local round-robin when
        1-CTA/SM bijection holds, self-counting static per-die when die_mode == 3, warp-parallel
        die-balanced static spillover when die_mode == 5, guided die-local work-stealing for
        die_mode == 2/4, else grid round-robin), FC1 units first then FC2 units, then end markers."""
        n_u0_1 = Int32(0)
        n_u1_1 = Int32(0)
        n_u0_2 = Int32(0)
        n_u1_2 = Int32(0)
        if cutlass.const_expr(self.die_mode == 5):
            if nseg > 0:
                n_u0_1, n_u1_1 = self._count_die_units_warp(
                    s_seg_e,
                    nseg,
                    self.m1_tiles,
                    self.inter * (self.hidden // 2),
                    TILE_M * (self.hidden // 2),
                    w1_addr,
                    lane,
                )
                n_u0_2, n_u1_2 = self._count_die_units_warp(
                    s_seg_e,
                    nseg,
                    self.m2_tiles,
                    self.hidden * (self.inter // 2),
                    TILE_M * (self.inter // 2),
                    w2_addr,
                    lane,
                )
        if lane == 0:
            k = Int32(0)
            if cutlass.const_expr(self.die_mode == 1):
                if nseg > 0:
                    smid = Int32(cute.arch.smid())
                    info = _ld_s32(die_mask_addr + Int64(smid) * 4)
                    my_die = (info >> Int32(24)) & Int32(1)
                    my_rank = (info >> Int32(12)) & Int32(0xFFF)
                    n_my_die = info & Int32(0xFFF)
                    k = self._push_die_units_static(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m1_tiles,
                        self.inter * (self.hidden // 2),
                        TILE_M * (self.hidden // 2),
                        w1_addr,
                        Int32(0),
                        my_die,
                        my_rank,
                        n_my_die,
                        k,
                    )
                    k = self._push_die_units_static(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m2_tiles,
                        self.hidden * (self.inter // 2),
                        TILE_M * (self.inter // 2),
                        w2_addr,
                        u1,
                        my_die,
                        my_rank,
                        n_my_die,
                        k,
                    )
            elif cutlass.const_expr(self.die_mode == 3):
                if nseg > 0:
                    cur_base = (
                        state_addr
                        + Int64(_DIE_CUR_OFFSET)
                        + Int64(par) * Int64(4 * _DIE_CUR_STRIDE)
                    )
                    die_ready_addr = cur_base + Int64(2 * _DIE_CUR_STRIDE)
                    ready = Int32(0)
                    while ready == 0:
                        if _ld_acquire_u32(die_ready_addr) >= gdx:
                            ready = Int32(1)
                    my_die = s_nseg[1]
                    my_rank = s_nseg[2]
                    other_die = Int32(1) - my_die
                    n_my_die = _ld_relaxed_u32(cur_base + Int64(my_die) * Int64(_DIE_CUR_STRIDE))
                    n_other_die = _ld_relaxed_u32(
                        cur_base + Int64(other_die) * Int64(_DIE_CUR_STRIDE)
                    )
                    if cutlass.const_expr(self.interleave_lag > 0):
                        lag = Int32(self.interleave_lag)
                        seen1 = Int32(0)
                        next1 = my_rank
                        seen1o = Int32(0)
                        next1o = my_rank
                        seen2 = Int32(0)
                        next2 = my_rank
                        seen2o = Int32(0)
                        next2o = my_rank
                        for step in cutlass.range(nseg + lag, unroll=1):
                            if step < nseg:
                                ex1 = s_seg_e[step]
                                seen1, next1, k = self._push_one_seg_die_static(
                                    s_q,
                                    q_full,
                                    step,
                                    ex1,
                                    self.m1_tiles,
                                    self.inter * (self.hidden // 2),
                                    TILE_M * (self.hidden // 2),
                                    w1_addr,
                                    Int32(0),
                                    my_die,
                                    seen1,
                                    next1,
                                    n_my_die,
                                    k,
                                )
                                if n_other_die == Int32(0):
                                    seen1o, next1o, k = self._push_one_seg_die_static(
                                        s_q,
                                        q_full,
                                        step,
                                        ex1,
                                        self.m1_tiles,
                                        self.inter * (self.hidden // 2),
                                        TILE_M * (self.hidden // 2),
                                        w1_addr,
                                        Int32(0),
                                        other_die,
                                        seen1o,
                                        next1o,
                                        n_my_die,
                                        k,
                                    )
                            if step >= lag:
                                seg2 = step - lag
                                ex2 = s_seg_e[seg2]
                                seen2, next2, k = self._push_one_seg_die_static(
                                    s_q,
                                    q_full,
                                    seg2,
                                    ex2,
                                    self.m2_tiles,
                                    self.hidden * (self.inter // 2),
                                    TILE_M * (self.inter // 2),
                                    w2_addr,
                                    u1,
                                    my_die,
                                    seen2,
                                    next2,
                                    n_my_die,
                                    k,
                                )
                                if n_other_die == Int32(0):
                                    seen2o, next2o, k = self._push_one_seg_die_static(
                                        s_q,
                                        q_full,
                                        seg2,
                                        ex2,
                                        self.m2_tiles,
                                        self.hidden * (self.inter // 2),
                                        TILE_M * (self.inter // 2),
                                        w2_addr,
                                        u1,
                                        other_die,
                                        seen2o,
                                        next2o,
                                        n_my_die,
                                        k,
                                    )
                    else:
                        k = self._push_die_units_static(
                            s_q,
                            q_full,
                            s_seg_e,
                            nseg,
                            self.m1_tiles,
                            self.inter * (self.hidden // 2),
                            TILE_M * (self.hidden // 2),
                            w1_addr,
                            Int32(0),
                            my_die,
                            my_rank,
                            n_my_die,
                            k,
                        )
                        if n_other_die == Int32(0):
                            k = self._push_die_units_static(
                                s_q,
                                q_full,
                                s_seg_e,
                                nseg,
                                self.m1_tiles,
                                self.inter * (self.hidden // 2),
                                TILE_M * (self.hidden // 2),
                                w1_addr,
                                Int32(0),
                                other_die,
                                my_rank,
                                n_my_die,
                                k,
                            )
                        k = self._push_die_units_static(
                            s_q,
                            q_full,
                            s_seg_e,
                            nseg,
                            self.m2_tiles,
                            self.hidden * (self.inter // 2),
                            TILE_M * (self.inter // 2),
                            w2_addr,
                            u1,
                            my_die,
                            my_rank,
                            n_my_die,
                            k,
                        )
                        if n_other_die == Int32(0):
                            k = self._push_die_units_static(
                                s_q,
                                q_full,
                                s_seg_e,
                                nseg,
                                self.m2_tiles,
                                self.hidden * (self.inter // 2),
                                TILE_M * (self.inter // 2),
                                w2_addr,
                                u1,
                                other_die,
                                my_rank,
                                n_my_die,
                                k,
                            )
            elif cutlass.const_expr(self.die_mode == 5):
                if nseg > 0:
                    cur_base = (
                        state_addr
                        + Int64(_DIE_CUR_OFFSET)
                        + Int64(par) * Int64(4 * _DIE_CUR_STRIDE)
                    )
                    die_ready_addr = cur_base + Int64(2 * _DIE_CUR_STRIDE)
                    ready = Int32(0)
                    while ready == 0:
                        if _ld_acquire_u32(die_ready_addr) >= gdx:
                            ready = Int32(1)
                    my_die = s_nseg[1]
                    my_rank = s_nseg[2]
                    other_die = Int32(1) - my_die
                    n_my_die = _ld_relaxed_u32(cur_base + Int64(my_die) * Int64(_DIE_CUR_STRIDE))
                    n_other_die = _ld_relaxed_u32(
                        cur_base + Int64(other_die) * Int64(_DIE_CUR_STRIDE)
                    )
                    k = self._push_die_balanced_precounted(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m1_tiles,
                        self.inter * (self.hidden // 2),
                        TILE_M * (self.hidden // 2),
                        w1_addr,
                        Int32(0),
                        my_die,
                        other_die,
                        my_rank,
                        n_my_die,
                        n_other_die,
                        n_u0_1,
                        n_u1_1,
                        k,
                    )
                    k = self._push_die_balanced_precounted(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m2_tiles,
                        self.hidden * (self.inter // 2),
                        TILE_M * (self.inter // 2),
                        w2_addr,
                        u1,
                        my_die,
                        other_die,
                        my_rank,
                        n_my_die,
                        n_other_die,
                        n_u0_2,
                        n_u1_2,
                        k,
                    )
            elif cutlass.const_expr(self.die_mode == 2 or self.die_mode == 4):
                if nseg > 0:
                    smid = Int32(cute.arch.smid())
                    info = _ld_s32(die_mask_addr + Int64(smid) * 4)
                    my_die = (info >> Int32(24)) & Int32(1)
                    other_die = Int32(1) - my_die
                    cur_base = (
                        state_addr
                        + Int64(_DIE_CUR_OFFSET)
                        + Int64(par) * Int64(4 * _DIE_CUR_STRIDE)
                    )
                    # FC1: claim own die first, then steal from peer die (deadlock-free for any grid).
                    k = self._push_die_pass_ws(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m1_tiles,
                        self.inter * (self.hidden // 2),
                        TILE_M * (self.hidden // 2),
                        w1_addr,
                        Int32(0),
                        my_die,
                        cur_base + Int64(my_die) * Int64(_DIE_CUR_STRIDE),
                        gdx,
                        False,
                        k,
                        self.die_mode == 2,
                    )
                    k = self._push_die_pass_ws(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m1_tiles,
                        self.inter * (self.hidden // 2),
                        TILE_M * (self.hidden // 2),
                        w1_addr,
                        Int32(0),
                        other_die,
                        cur_base + Int64(other_die) * Int64(_DIE_CUR_STRIDE),
                        gdx,
                        True,
                        k,
                        self.die_mode == 2,
                    )
                    # FC2: claim own die first, then steal from peer die.
                    k = self._push_die_pass_ws(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m2_tiles,
                        self.hidden * (self.inter // 2),
                        TILE_M * (self.inter // 2),
                        w2_addr,
                        u1,
                        my_die,
                        cur_base + Int64(2 + my_die) * Int64(_DIE_CUR_STRIDE),
                        gdx,
                        False,
                        k,
                        self.die_mode == 2,
                    )
                    k = self._push_die_pass_ws(
                        s_q,
                        q_full,
                        s_seg_e,
                        nseg,
                        self.m2_tiles,
                        self.hidden * (self.inter // 2),
                        TILE_M * (self.inter // 2),
                        w2_addr,
                        u1,
                        other_die,
                        cur_base + Int64(2 + other_die) * Int64(_DIE_CUR_STRIDE),
                        gdx,
                        True,
                        k,
                        self.die_mode == 2,
                    )
            else:
                for g in cutlass.range(bidx, u1 + u2, gdx, unroll=1):
                    self._push(s_q, q_full, k, g)
                    k = k + 1
            self._push(s_q, q_full, k, Int32(-1))
            # the group that does not own entry k reads entry k + 1 (the other roles stop at k)
            self._push(s_q, q_full, k + 1, Int32(-1))

    @cute.jit
    def _nth_set(self, s_mask, base, n):
        """Position (token) of set bit ``n`` (from 0) of the token mask at words ``base .. base + MW - 1``;
        meaningless when the mask has fewer bits set."""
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
        nseg,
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
        pf = self.l2_prefetch
        k = Int32(0)
        g = self.first_unit(s_q, q_full, u1, bidx)
        self.take(q_full, 0)
        if cutlass.const_expr(self.cross_pf and pf > 0):
            pf_eff = min(pf, self.k1_tiles, self.k2_tiles)
            if g >= 0:
                is1_0, seg_0, mt_0 = self.decode(g, u1)
                ex_0 = s_seg_e[seg_0]
                if is1_0 != 0:
                    for pk in cutlass.range_constexpr(pf_eff):
                        cute.prefetch(tma_a1, t1g[(None, mt_0, pk, ex_0)])
                        cute.prefetch(tma_a1s, t1sg[(None, mt_0, pk, ex_0)])
                else:
                    for pk in cutlass.range_constexpr(pf_eff):
                        cute.prefetch(tma_a2, t2g[(None, mt_0, pk, ex_0)])
                        cute.prefetch(tma_a2s, t2sg[(None, mt_0, pk, ex_0)])
            while g >= 0:
                is1, seg, mt = self.decode(g, u1)
                ex = s_seg_e[seg]
                g_next = Int32(-1)
                slot_next = Int32(0)
                is1_n = Int32(0)
                mt_n = Int32(0)
                ex_n = Int32(0)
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
                        if kt == 0:
                            g_next, slot_next = self.unit(s_q, q_full, k + 1)
                            if g_next >= 0:
                                is1_n, seg_n, mt_n = self.decode(g_next, u1)
                                ex_n = s_seg_e[seg_n]
                        p = kt + pf_eff
                        if p < self.k1_tiles:
                            cute.prefetch(tma_a1, t1g[(None, mt, p, ex)])
                            cute.prefetch(tma_a1s, t1sg[(None, mt, p, ex)])
                        elif g_next >= 0:
                            pn = p - self.k1_tiles
                            if is1_n != 0:
                                cute.prefetch(tma_a1, t1g[(None, mt_n, pn, ex_n)])
                                cute.prefetch(tma_a1s, t1sg[(None, mt_n, pn, ex_n)])
                            else:
                                cute.prefetch(tma_a2, t2g[(None, mt_n, pn, ex_n)])
                                cute.prefetch(tma_a2s, t2sg[(None, mt_n, pn, ex_n)])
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
                        if kt == 0:
                            g_next, slot_next = self.unit(s_q, q_full, k + 1)
                            if g_next >= 0:
                                is1_n, seg_n, mt_n = self.decode(g_next, u1)
                                ex_n = s_seg_e[seg_n]
                        p = kt + pf_eff
                        if p < self.k2_tiles:
                            cute.prefetch(tma_a2, t2g[(None, mt, p, ex)])
                            cute.prefetch(tma_a2s, t2sg[(None, mt, p, ex)])
                        elif g_next >= 0:
                            pn = p - self.k2_tiles
                            if is1_n != 0:
                                cute.prefetch(tma_a1, t1g[(None, mt_n, pn, ex_n)])
                                cute.prefetch(tma_a1s, t1sg[(None, mt_n, pn, ex_n)])
                            else:
                                cute.prefetch(tma_a2, t2g[(None, mt_n, pn, ex_n)])
                                cute.prefetch(tma_a2s, t2sg[(None, mt_n, pn, ex_n)])
                        st.advance()
                k = k + 1
                g = g_next
                self.take(q_full, slot_next)
        else:
            while g >= 0:
                is1, seg, mt = self.decode(g, u1)
                ex = s_seg_e[seg]
                if is1 != 0:
                    if cutlass.const_expr(pf > 0):
                        for pk in cutlass.range_constexpr(min(pf, self.k1_tiles)):
                            cute.prefetch(tma_a1, t1g[(None, mt, pk, ex)])
                            cute.prefetch(tma_a1s, t1sg[(None, mt, pk, ex)])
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
                        if cutlass.const_expr(pf > 0):
                            if kt + pf < self.k1_tiles:
                                cute.prefetch(tma_a1, t1g[(None, mt, kt + pf, ex)])
                                cute.prefetch(tma_a1s, t1sg[(None, mt, kt + pf, ex)])
                        st.advance()
                else:
                    if cutlass.const_expr(pf > 0):
                        for pk in cutlass.range_constexpr(min(pf, self.k2_tiles)):
                            cute.prefetch(tma_a2, t2g[(None, mt, pk, ex)])
                            cute.prefetch(tma_a2s, t2sg[(None, mt, pk, ex)])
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
                        if cutlass.const_expr(pf > 0):
                            if kt + pf < self.k2_tiles:
                                cute.prefetch(tma_a2, t2g[(None, mt, kt + pf, ex)])
                                cute.prefetch(tma_a2s, t2sg[(None, mt, kt + pf, ex)])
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
        """Issue one stage's activation rows (cp.async, 128-byte swizzle: row n at 128 n, chunk c at c ^ (n % 8))
        and their scale words into the stage's 128x4 SFB atom (word g of row n at 512 g + 16 (n % 32) + 4 (n / 32))."""
        kc = self.kchunks
        kg = self.kgroups
        rb = (self.n_max // 8) * 1024  # bytes of one 128-byte-wide K column of swizzle atoms
        if cutlass.const_expr(self.coalesced_b):
            cl = lane & 7
            r_off = lane >> 3
            if is1 != 0:
                for n0 in cutlass.range(0, rows, 4, unroll=1):
                    n = n0 + r_off
                    if n < rows:
                        t = s_tok[n]
                        src = xq_addr + Int64(t) * Int64(self.hidden // 2) + Int64(kt * (kc * 16))
                        ssrc = (
                            xsf_addr
                            + Int64(t) * Int64(self.hidden // SF_VEC)
                            + Int64(kt * (kg * 4))
                        )
                        dbase = sb_stage + (n >> 3) * 1024 + (n & 7) * 128
                        n7 = n & 7
                        for ci in cutlass.range_constexpr(kc // 8):
                            _cp_async_16(
                                dbase + (ci * rb) + ((cl ^ n7) << 4),
                                src + Int64((ci * 8 + cl) * 16),
                            )
                        sbase = sfb_stage + (n & 31) * 16 + (n >> 5) * 4
                        if cl < kg:
                            _cp_async_4(sbase + cl * 512, ssrc + Int64(cl * 4))
            else:
                for n0 in cutlass.range(0, rows, 4, unroll=1):
                    n = n0 + r_off
                    if n < rows:
                        r = r0 + n
                        src = h_addr + Int64(r) * Int64(self.inter // 2) + Int64(kt * (kc * 16))
                        ssrc = (
                            hsf_addr
                            + (Int64(r >> 3) * Int64(self.groups) + Int64(kt * kg)) * 32
                            + Int64(r & 7) * 4
                        )
                        dbase = sb_stage + (n >> 3) * 1024 + (n & 7) * 128
                        n7 = n & 7
                        for ci in cutlass.range_constexpr(kc // 8):
                            _cp_async_16(
                                dbase + (ci * rb) + ((cl ^ n7) << 4),
                                src + Int64((ci * 8 + cl) * 16),
                            )
                        sbase = sfb_stage + (n & 31) * 16 + (n >> 5) * 4
                        if cl < kg:
                            _cp_async_4(sbase + cl * 512, ssrc + Int64(cl * 32))
        elif is1 != 0:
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
        """Activation rows of every unit: FC1 gathers the x rows of the expert's tokens (mask order), FC2 reads
        the segment's intermediate rows once this lane acquired the segment's FC1 counter. Every lane arms an
        asynchronous arrival on the stage's full barrier after issuing its copies."""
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
        sfa_col = self.num_acc * self.n_max
        sfb_col = sfa_col + self.num_sfa_tmem_cols
        tiler = (TILE_M, self.n_max, self.tile_k)
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy_arch(
            sSFA, tCtSFA, self.cta_group, self.sf_dtype, sm107=self.sm107
        )
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy_arch(
            sSFB, tCtSFB, self.cta_group, self.sf_dtype, sm107=self.sm107
        )
        num_kphases = cute.size(tCrA, mode=[2])
        ab_st = make_pipeline_state(PipelineUserType.Consumer, self.num_stages)
        acc_st = make_pipeline_state(PipelineUserType.Producer, self.num_acc)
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
                    blockscaled_gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, kp, ab_st.index)],
                        tCtSFA[(None, None, kp)],
                        tCrB[(None, None, kp, ab_st.index)],
                        tCtSFB[(None, None, kp)],
                        sm107=self.sm107,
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
        first = Int32(0)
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
            buf = k % self.num_acc
            nch = (rows + 7) // 8
            col = mt * TILE_M + row0  # this lane's output feature
            # the tokens of rows lane + 32*q, read while the MMA runs (rows past the count are not used)
            mb = ex * self.mask_words
            j0 = s_seg_j[seg]
            t0 = self._nth_set(s_mask, mb, j0 + lane)
            t1 = t0
            t2 = t0
            t3 = t0
            if cutlass.const_expr(self.n_max > 32):
                if rows > 32:
                    t1 = self._nth_set(s_mask, mb, j0 + lane + 32)
            if cutlass.const_expr(self.n_max > 64):
                if rows > 64:
                    t2 = self._nth_set(s_mask, mb, j0 + lane + 64)
                if rows > 96:
                    t3 = self._nth_set(s_mask, mb, j0 + lane + 96)
            if is1 != 0:
                a = _ld_nc_f32(alpha1_addr + Int64(ex) * 4)
                c = _ld_nc_f32(scale_c_addr + Int64(ex) * 4)
                rc = _rcp(c)
                # the router weights of rows lane + 32*q
                eg = local_start + ex
                w0 = zero
                w1 = zero
                w2 = zero
                w3 = zero
                if lane < rows:
                    w0 = self._slot_weight(ids_addr, wts_addr, t0, eg)
                if cutlass.const_expr(self.n_max > 32):
                    if lane + 32 < rows:
                        w1 = self._slot_weight(ids_addr, wts_addr, t1, eg)
                if cutlass.const_expr(self.n_max > 64):
                    if lane + 64 < rows:
                        w2 = self._slot_weight(ids_addr, wts_addr, t2, eg)
                    if lane + 96 < rows:
                        w3 = self._slot_weight(ids_addr, wts_addr, t3, eg)
                cute.arch.mbarrier_wait(acc_full + buf, (k // self.num_acc) & 1)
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
                            if cutlass.const_expr(self.n_max > 64):
                                if nrow >= 64:
                                    src = w2
                                if nrow >= 96:
                                    src = w3
                            rw = cute.arch.shuffle_sync(src, nrow & 31)
                            r = r0 + nrow
                            h = _round_bf16(_mul_rn(rAcc[t], a))
                            idx = _bf16_bits(h) - table_lo
                            entry = _ld_nc_f32(
                                table_addr
                                + Int64(cutlass.min(cutlass.max(idx, first), table_last)) * 4
                            )
                            act = _round_bf16(_mul_rn(h, h)) if idx < first else entry
                            act = act if h > zero else zero
                            w = _round_bf16(_mul_rn(act, rw))
                            m = _abs_f32(w)
                            for off in (1, 2, 4, 8):
                                m = _max_f32(m, cute.arch.shuffle_sync_bfly(m, off))
                            sfb = _e4m3_bits(_mul_rn(c, _mul_rn(m, rcp_six)))
                            osc = _rcp(_mul_rn(_e4m3_to_f32(sfb), rc))
                            osc = osc if sfb != first else zero
                            qv = _mul_rn(w, osc)
                            byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 1), qv)
                            if cutlass.const_expr(self.vec_store):
                                qb1 = cute.arch.shuffle_sync_down(byte, 2)
                                q16 = (byte & Int32(0xFF)) | ((qb1 & Int32(0xFF)) << Int32(8))
                                q16_hi = cute.arch.shuffle_sync_down(q16, 4)
                                qw0 = q16 | (q16_hi << Int32(16))
                                qw1 = cute.arch.shuffle_sync_down(qw0, 8)
                                qw2 = cute.arch.shuffle_sync_down(qw0, 16)
                                qw3 = cute.arch.shuffle_sync_down(qw0, 24)
                                qsfb_hi = cute.arch.shuffle_sync_down(sfb, 16)
                                if lane == 0:
                                    _st_global_v4_u32(
                                        h_addr
                                        + Int64(r) * Int64(self.inter // 2)
                                        + Int64(col >> 1),
                                        qw0,
                                        qw1,
                                        qw2,
                                        qw3,
                                    )
                                    blk = col >> 4
                                    _st_global_u16(
                                        hsf_addr
                                        + (Int64(r >> 3) * Int64(self.groups) + Int64(blk >> 2))
                                        * 32
                                        + Int64(r & 7) * 4
                                        + Int64(blk & 3),
                                        (sfb & Int32(0xFF)) | ((qsfb_hi & Int32(0xFF)) << Int32(8)),
                                    )
                            else:
                                if (lane & 1) == 0:
                                    _st_global_u8(
                                        h_addr
                                        + Int64(r) * Int64(self.inter // 2)
                                        + Int64(col >> 1),
                                        byte,
                                    )
                                if (lane & 15) == 0:
                                    blk = col >> 4
                                    _st_global_u8(
                                        hsf_addr
                                        + (Int64(r >> 3) * Int64(self.groups) + Int64(blk >> 2))
                                        * 32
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
                if cutlass.const_expr(self.die_mode == 0):
                    while zeroed == 0:
                        if _ld_acquire_u32(zero_addr) >= gdx:
                            zeroed = Int32(1)
                else:
                    zeroed = Int32(1)
                cute.arch.mbarrier_wait(acc_full + buf, (k // self.num_acc) & 1)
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
                            if cutlass.const_expr(self.n_max > 64):
                                if nrow >= 64:
                                    src = t2
                                if nrow >= 96:
                                    src = t3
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
def shape_for(tokens: int, experts: int = 0, topk: int = MAX_TOPK) -> tuple:
    """``(n_max, mask_words)`` of a call: up to 32 tokens (or 64 when >256 local experts) uses
    2 mask words; 33..128 uses N = 32 with 4 words; 129..256 uses N = 64 with 8 words (beats N = 32
    by 9-11us/layer under skewed routing; above 256 CUTLASS gather_up_clamped_relu2 is 38-102us faster)."""
    n_override = 0
    if tokens <= 32:
        n_auto, mw = next(n for n in (16, 32) if tokens <= n), 2
    elif tokens <= 64 and experts > LOCAL_CAP[4]:
        n_auto, mw = 64, 2
    elif tokens <= 128:
        n_auto, mw = 32, 4
    elif tokens <= 256:
        n_auto, mw = 64, 8
    elif tokens <= 512:
        n_auto, mw = 64, 16
    else:
        mw = next(w for w in MASK_WORDS if tokens <= 32 * w)
        slots_64 = 32 * mw * topk
        n_auto = (
            64
            if (min(LOCAL_CAP[mw], slots_64) + slots_64 // 64 + 31) // 32 * 32 <= CNT_CAP
            else 128
        )
    if n_override in N_MAX and (mw > 2 or n_override >= tokens):
        t_max = 32 * mw
        slots = t_max * topk
        extra = slots // n_override if (mw > 2 and t_max > n_override) else 0
        if (min(LOCAL_CAP[mw], slots) + extra + 31) // 32 * 32 <= CNT_CAP:
            return n_override, mw
    return n_auto, mw


def tile_k_for(n_max: int, hidden: int, inter: int) -> int:
    """K per ring stage: 512 whenever both GEMMs' K divide by it (fits 3+ stages on sm_103), else 256."""
    tk_override = 0
    if tk_override in (256, 512) and hidden % tk_override == 0 and inter % tk_override == 0:
        return tk_override
    if n_max >= 128:
        return 256
    return 512 if hidden % 512 == 0 and inter % 512 == 0 else 256


def _sme_ring_smem_bytes(
    device: torch.device, mask_words: int, n_max: int, topk: int, num_acc: int
) -> int:
    from tensorrt_llm._torch.cute_dsl_utils import smem_optin_bytes

    local_cap = LOCAL_CAP[mask_words]
    t_max = 32 * mask_words
    slots = t_max * topk
    extra = slots // n_max if (mask_words > 2 and t_max > n_max) else 0
    seg_cap = (min(local_cap, slots) + extra + 31) // 32 * 32
    non_ring = (
        10 * 2 * 8
        + num_acc * 2 * 8
        + 32
        + mask_words * local_cap * 4
        + 4 * seg_cap * 4
        + n_max * 4
        + QD * 4
        + 3 * QD * 8
        + 4096
    )
    return smem_optin_bytes(device) - non_ring


def auto_max_tokens(device: torch.device | int | None = None) -> int:
    """Automatic Small-M dispatch cutoff (honors TLLM_SHORTCUT_SME_MAX_TOKENS; <=0 disables)."""
    default_max = 512 if is_sm107(device) else MAX_TOKENS
    if _SME_MAX_TOKENS_ENV is not None:
        return min(1024, max(0, int(_SME_MAX_TOKENS_ENV)))
    return default_max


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


def new_state(device: torch.device | str) -> torch.Tensor:
    return torch.zeros(_STATE_WORDS, dtype=torch.int32, device=device)


def small_m_supported(
    tokens: int,
    topk: int,
    hidden: int,
    up_or_w,
    down_or_w,
    down_inv_input_scale: torch.Tensor | None = None,
    up_alpha: torch.Tensor | None = None,
    down_alpha: torch.Tensor | None = None,
) -> bool:
    """Whether the engine takes a call of ``tokens`` rows of width ``hidden`` on these banks:
    at most ``_max_tokens()`` tokens and ``MAX_TOPK`` slots per token, local experts within the
    token masks' capacity, both K multiples of 256, FC1 N equal to FC2 K and FC2 N equal to
    ``hidden``."""
    if isinstance(up_or_w, torch.Tensor):
        up = SimpleNamespace(weight=up_or_w, alpha=up_alpha, uniform_input_scale=True)
        down = SimpleNamespace(
            weight=down_or_w,
            inverse_input_scale=down_inv_input_scale,
            alpha=down_alpha,
            uniform_input_scale=True,
        )
    else:
        up, down = up_or_w, down_or_w
    e, inter, half_h = up.weight.shape
    if not (0 < tokens <= 1024 and 0 < topk <= MAX_TOPK):
        return False
    n_max, mw = shape_for(tokens, e, topk)
    t_max = 32 * mw
    slots = t_max * topk
    extra = slots // n_max if (mw > 2 and t_max > n_max) else 0
    seg_cap = (min(LOCAL_CAP[mw], slots) + extra + 31) // 32 * 32
    if not (
        e <= LOCAL_CAP[mw]
        and seg_cap <= CNT_CAP
        and 2 * half_h == hidden
        and down.weight.shape[1] == hidden
        and 2 * down.weight.shape[2] == inter
        and hidden % 256 == 0
        and inter % 256 == 0
    ):
        return False
    if up.weight.is_cuda:
        dev = up.weight.device
        sm107_dev = is_sm107(dev)
        tk = tile_k_for(n_max, hidden, inter)
        num_acc = 4 if (sm107_dev and tokens > 12 and n_max <= 64) else NUM_ACC
        tmem_limit = 576 if sm107_dev else 512
        sf_tmem = 2 * (tk // 64) * 4 * (2 if n_max > 64 else 1)
        if num_acc * n_max + sf_tmem > tmem_limit:
            return False
        per_stage = (128 + n_max) * tk // 2 + 2 * 128 * tk // SF_VEC
        if _sme_ring_smem_bytes(dev, mw, n_max, topk, num_acc) < 2 * per_stage:
            return False
    return True


def scratch_rows(tokens: int, topk: int, experts: int) -> int:
    """Rows of the FC2 input scratch: every routed slot, each active expert padded to 8 rows."""
    slots = tokens * topk
    return slots + 7 * min(experts, slots)


_STATES: dict = {}


def _small_m_experts_impl(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up,
    down,
    out: torch.Tensor,
    table: tuple,
    *,
    ep_rank: int,
    scratch: tuple | None = None,
    state: torch.Tensor | None = None,
    spare_sms: int = 0,
) -> torch.Tensor:
    """Run the engine; ``out`` (FP32 ``[tokens, hidden]``) receives the rank's expert partial.

    ``x_q`` / ``x_sf`` are the quantized tokens (linear scales), ``ids`` / ``weights`` the
    router's int32 global expert ids and FP32 weights ``[tokens, topk]`` (contiguous), of which
    this rank holds ``[ep_rank * E, (ep_rank + 1) * E)``, and ``table`` the
    ``activation_table``. The call must pass ``small_m_supported``. ``scratch`` optionally
    gives the FC2 input buffers ``(rows [P, I / 2] uint8, scales [P * I / 16] uint8)`` for
    ``P = scratch_rows(...)`` rows, in the 8x4 scale layout.
    """
    e, inter, half_h = up.weight.shape
    hidden = 2 * half_h
    tokens, topk = ids.shape
    dev = x_q.device
    eff_spare = max(int(spare_sms), int(getattr(_SPARE_SMS_TLS, "n", 0)))
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    reserved = sm_reserve()
    if eff_spare < 0 or eff_spare + reserved >= sm_count:
        raise ValueError(
            f"spare_sms ({eff_spare}) + sm_reserve() ({reserved}) must be in [0, {sm_count}) on {dev}"
        )
    act, lo, last = table
    if act.device != dev or not act.is_contiguous() or act.dtype != torch.float32:
        raise ValueError(f"activation table tensor must be contiguous float32 on {dev}")
    for name, tensor, align in (
        ("up_weight", up.weight, 32),
        ("up_scales", up.block_scales, 16),
        ("down_weight", down.weight, 32),
        ("down_scales", down.block_scales, 16),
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
    n_max, mask_words = shape_for(tokens, e, topk)
    assert mask_words > 2 or tokens <= n_max, (
        f"mw={mask_words} requires tokens={tokens} <= n_max={n_max}"
    )
    tile_k = tile_k_for(n_max, hidden, inter)
    sm107_dev = is_sm107(dev)
    num_acc_env = None
    if num_acc_env is not None:
        num_acc_req = int(num_acc_env)
    else:
        num_acc_req = 4 if (sm107_dev and tokens > 12 and n_max <= 64) else NUM_ACC
    num_acc = 4 if (num_acc_req == 4 and n_max <= 64) else NUM_ACC
    exact_smem = bool(sm107_dev and eff_spare == 0)
    avail_ring = _sme_ring_smem_bytes(dev, mask_words, n_max, topk, num_acc)
    ring_bytes = avail_ring if exact_smem else min(ring_smem_bytes(dev), avail_ring)
    per_stage = (128 + n_max) * tile_k // 2 + 2 * 128 * tile_k // SF_VEC
    num_stages = min(10, ring_bytes // per_stage)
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
            if torch.cuda.is_current_stream_capturing():
                state = new_state(dev)
            else:
                stream_id = torch.cuda.current_stream(dev).cuda_stream
                skey = (dev, stream_id)
                state = _STATES.get(skey)
                if state is None:
                    state = _STATES[skey] = new_state(dev)
    down_inv_scale_vec = (
        down.inverse_input_scale.expand(e).contiguous()
        if down.inverse_input_scale.numel() == 1 and e > 1
        else down.inverse_input_scale
    )
    args = (
        gmem_ptr(up.weight, cutlass.Float4E2M1FN, 32),
        gmem_ptr(up.block_scales, cutlass.Float8E4M3FN, 16),
        gmem_ptr(down.weight, cutlass.Float4E2M1FN, 32),
        gmem_ptr(down.block_scales, cutlass.Float8E4M3FN, 16),
        gmem_ptr(down.weight, cutlass.Float4E2M1FN, 32),
        Int64(x_q.data_ptr()),
        Int64(x_sf.data_ptr()),
        Int64(ids.data_ptr()),
        Int64(weights.data_ptr()),
        Int32(tokens),
        Int32(ep_rank * e),
        Int64(down_inv_scale_vec.data_ptr()),
        Int64(up.alpha.data_ptr()),
        Int64(down.alpha.data_ptr()),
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
    # Hybrid dual-die scheduler:
    # - die_mode == 1: zero-atomic static O(1) run-jump when 1-CTA/SM bijection holds (full grid,
    #   no reserved SMs, SMEM > half an SM -> peak HBM4 BW on DEP4 & non-overlapped calls).
    # - die_mode == 2: guided chunked work-stealing when SMs are reserved for concurrent streams
    #   (e.g. TP4 overlap with spare_sms > 0 -> deadlock-free for any grid size).
    props = torch.cuda.get_device_properties(dev)
    die_info_entry = (
        sm_die_info_tensor(dev)
        if (is_die_alternating_tensor(up.weight) and is_die_alternating_tensor(down.weight))
        else None
    )
    has_dual_die = die_info_entry is not None and die_info_entry[1] == props.multi_processor_count
    die_mode = 2 if has_dual_die else 0
    pf_env = None
    if pf_env is not None:
        l2_prefetch = int(pf_env)
    else:
        l2_prefetch = (2 if (12 < tokens < 256 and eff_spare > 0) else 4) if sm107_dev else 0
    vec_store = False
    cpf_env = None
    cross_pf = (cpf_env == "1") if cpf_env is not None else (sm107_dev and tokens >= 192)
    hf_env = None
    if hf_env is not None:
        heavy_first = int(hf_env)
    else:
        heavy_first = 4 if (sm107_dev and eff_spare == 0 and tokens >= 48) else 0
    if heavy_first not in (0, 1, 2, 3, 4):
        heavy_first = 0
    cb_env = None
    coalesced_b = (cb_env == "1") if cb_env is not None else (sm107_dev and tokens >= 48)
    interleave_lag = 0
    tail_args = (
        Int64(up.weight.data_ptr()),
        Int64(down.weight.data_ptr()),
        Int64(die_info_entry[0].data_ptr() if die_mode > 0 else 0),
    )
    config = (
        hidden,
        inter,
        n_max,
        num_stages,
        tile_k,
        topk,
        mask_words,
        die_mode,
        l2_prefetch,
        vec_store,
        num_acc,
        cross_pf,
        heavy_first,
        coalesced_b,
        interleave_lag,
    )
    with torch.cuda.device(dev):
        if die_mode == 2:
            out.zero_()
        launch(
            lambda: SmallMExpertEngine(*config),
            (SmallMExpertEngine, e, *config),
            args,
            dev,
            spare_sms=eff_spare,
            tail_args=tail_args,
        )
    return out


def small_m_experts(
    *pos,
    ep_rank: int,
    scratch: tuple | None = None,
    state: torch.Tensor | None = None,
    spare_sms: int = 0,
) -> torch.Tensor:
    """Dispatch SmallMExpertEngine from either (up, down) objects or explicit weight/scale tensors."""
    if len(pos) == 8:
        x_q, x_sf, ids, weights, up, down, out, table = pos
    elif len(pos) == 13:
        (
            x_q,
            x_sf,
            ids,
            weights,
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
            out,
            table,
        ) = pos
        up = SimpleNamespace(weight=up_weight, block_scales=up_scales, alpha=up_alpha)
        down = SimpleNamespace(
            weight=down_weight,
            block_scales=down_scales,
            inverse_input_scale=down_inv_input_scale,
            alpha=down_alpha,
        )
    else:
        raise TypeError(f"small_m_experts expected 8 or 13 positional args, got {len(pos)}")
    return _small_m_experts_impl(
        x_q,
        x_sf,
        ids,
        weights,
        up,
        down,
        out,
        table,
        ep_rank=ep_rank,
        scratch=scratch,
        state=state,
        spare_sms=spare_sms,
    )
