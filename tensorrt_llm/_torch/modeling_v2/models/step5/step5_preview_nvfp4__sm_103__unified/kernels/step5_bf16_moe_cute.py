# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure SM103 CuTe DSL Clamped BF16 MoE Engine for Step-5 Preview (Layers 88-90).

Supports BOTH TP4 (E=352, I=384, H=4096, K=8) and DEP4 (E_loc=88, I=1536, H=4096, K=8,
arbitrary local_start) across T in [1, 8192+]:
- Consumes BlockMajorK TRTLLM-Gen row-shuffled BF16 weights (`w1: [E_loc, H/64, 2I, 64]`,
  `w2: [E_loc, I/64, H, 64]`).
- Accepts pre-routed `topk_ids [T, K]` (int32, -1 for padding rows) and `topk_weights [T, K]`
  (fp32 or bf16).
- Exact Step-5 clamped SwiGLU epilogue (`clamp_after_silu=True`, `swiglu_limit=7.0`):
    `h = bf16_rn(min(silu(gate), limit) * clamp(up, -limit, limit))`
- Two-tier pure CuTe DSL execution:
  1. Decode fast path (`T <= 64`): `Step5Bf16MoeDecodeEngine` builds routing masks/segments in
     SMEM prologue (zero prep kernel launch!), executes persistent `tcgen05` `kind::f16`
     FC1 -> Clamped SwiGLU -> FC2 in one launch, followed by PDL-chained vectorized
     `Step5Bf16MoeFinalizeKernel`.
  2. General path (`T >= 1`, optimal for `T > 64` up to `8192+`): single-CTA SMEM-atomic
     `Step5Bf16MoePrepKernel` builds segment/row tables + zeroes counters in ~4-15 us,
     `Step5Bf16MoeGeneralEngine` executes persistent `tcgen05` FC1+FC2 with dynamic
     `n_max in (8, 16, 32, 64, 128)` and L2-aware weight caching, followed by PDL-chained
     `Step5Bf16MoeFinalizeKernel`.

Every class-based CuTe DSL kernel sets its profiler-visible name via
`KernelClass.kernel.set_name_prefix(KernelClass.__name__, remove_cutlass_symbol=True, keep_mangled_name=False)`.
"""

from __future__ import annotations

import functools
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op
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

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr, sm_reserve, smem_optin_bytes
from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import (
    _below,
    _bit,
    _popc,
    _red_or_shared,
    _sel_lt,
    _st_b32,
)
from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import (
    EPI_BAR,
    EPI_GROUPS,
    EPI_WARP0,
    LOG2E,
    QD,
    THREADS,
    TILE_M,
    PersistentMoeEngine,
)
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _add_rn,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_commit,
    _ex2,
    _ld_s32,
    _mul_rn,
    _pack_bf16x2_rn,
    _policy_evict_first,
    _policy_evict_last,
    _rcp,
    _st_global_b32,
    _st_global_b32_hint,
)
from tensorrt_llm.quantization.utils.fp4_utils import (
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
)

TILE_K = 128  # BF16 elements per ring stage (256 bytes per row)
KB = 64  # BlockMajorK block (128 bytes of BF16)
_EPILOGUE_TILE_M = 128  # Row-shuffle tile matching tcgen05 BlockMajorK layout
DECODE_M_MAX = 64  # Max tokens for zero-prep in-prologue decode path
DECODE_CNT_CAP = 512  # Max segments for decode path (64 * 8 = 512)
_STATE_CNT_OFFSET = 64  # Byte offset of counters in decode call state
PREP_THREADS = 1024
_PREP_MAX_LOCAL_EXPERTS = 512


# ==============================================================================
# Inline PTX Helpers
# ==============================================================================


def _fmin(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx(
        "min.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[a, b],
    )


def _fmax(a: Float32, b: Float32) -> Float32:
    return cute.arch.inline_ptx(
        "max.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[a, b],
    )


def _pack_bf16x2_satfinite(lo: Float32, hi: Float32) -> Int32:
    return cute.arch.inline_ptx(
        "cvt.rn.satfinite.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[lo, hi],
    )


def _atom_add_shared_u32(saddr: Int32, val: Int32) -> Int32:
    return cute.arch.inline_ptx(
        "atom.shared.add.u32 {$w0}, [{$r0}], {$r1};",
        write_only_types=[Int32],
        read_only_args=[saddr, val],
    )


def _red_add_shared_u32(saddr: Int32, val: Int32) -> None:
    cute.arch.inline_ptx(
        "red.shared.add.u32 [{$r0}], {$r1};",
        read_only_args=[saddr, val],
    )


@dsl_user_op
def _ldg_v4_u32(addr: Int64, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([_T.i32(), _T.i32(), _T.i32(), _T.i32()])
    out = llvm.inline_asm(
        st,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(_T.i32(), out, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(_T.i32(), out, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(_T.i32(), out, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(_T.i32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stg_v4_u32(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(w0).ir_value(loc=loc, ip=ip),
            Int32(w1).ir_value(loc=loc, ip=ip),
            Int32(w2).ir_value(loc=loc, ip=ip),
            Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_f32_scalar(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_bf16_as_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.global.u16 h, [$1]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Int32, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([_T.f32(), _T.f32()])
    out = llvm.inline_asm(
        st,
        [Int32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(_T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(_T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ==============================================================================
# Kernel 1: Single-CTA SMEM-Atomic Pre-Routing Table Builder (T = 1..16384+)
# ==============================================================================


class Step5Bf16MoePrepKernel:
    """Builds global segment & permutation tables from pre-routed `topk_ids [T, K]`
    in a single 1024-thread CTA using SMEM atomics, and resets FC1 counters + ticket pool.

    Zero host synchronization; 100% CUDA Graph safe.
    """

    def __init__(self, num_local: int, top_k: int, n_max: int, use_pdl: bool = True):
        assert 1 <= num_local <= _PREP_MAX_LOCAL_EXPERTS
        self.num_local = num_local
        self.nloc_pad = ((num_local + 31) // 32) * 32
        self.top_k = top_k
        self.n_max = n_max
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        ids_addr: Int64,
        m: Int32,
        local_start: Int32,
        seg_e_addr: Int64,
        seg_r0_addr: Int64,
        seg_n_addr: Int64,
        p2t_addr: Int64,
        e2p_addr: Int64,
        nseg_addr: Int64,
        pool_addr: Int64,
        cnt_addr: Int64,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            ids_addr,
            m,
            local_start,
            seg_e_addr,
            seg_r0_addr,
            seg_n_addr,
            p2t_addr,
            e2p_addr,
            nseg_addr,
            pool_addr,
            cnt_addr,
        ).launch(
            grid=[1, 1, 1],
            block=[PREP_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        ids_addr: Int64,
        m: Int32,
        local_start: Int32,
        seg_e_addr: Int64,
        seg_r0_addr: Int64,
        seg_n_addr: Int64,
        p2t_addr: Int64,
        e2p_addr: Int64,
        nseg_addr: Int64,
        pool_addr: Int64,
        cnt_addr: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = tidx >> 5
        lane = tidx & 31
        NLOC = self.num_local
        NPAD = self.nloc_pad
        TOPK = self.top_k
        NMAX = self.n_max
        Q = NPAD // 32

        @cute.struct
        class PrepStorage:
            cnt: cute.struct.MemRange[Int32, NPAD]
            cur: cute.struct.MemRange[Int32, NPAD]
            nseg_s: cute.struct.MemRange[Int32, 4]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(PrepStorage)
        s_cnt = st.cnt.get_tensor(cute.make_layout(NPAD))
        s_cur = st.cur.get_tensor(cute.make_layout(NPAD))
        s_nseg = st.nseg_s.get_tensor(cute.make_layout(4))
        cnt_saddr = s_cnt.iterator.toint()
        cur_saddr = s_cur.iterator.toint()

        _gdc_wait()

        if tidx < NPAD:
            s_cnt[tidx] = Int32(0)
        cute.arch.barrier()

        total_picks = m * TOPK
        for idx in cutlass.range(tidx, total_picks, PREP_THREADS, unroll=1):
            eid = _ld_s32(ids_addr + Int64(idx) * Int64(4))
            lid = eid - local_start
            # Unsigned comparison lid < NLOC rejects negative lid and >= NLOC
            in_win = _sel_lt(lid, Int32(NLOC), Int32(1), Int32(0))
            if in_win != Int32(0):
                _red_add_shared_u32(cnt_saddr + lid * Int32(4), Int32(1))
        cute.arch.barrier()

        # Warp 0 computes exclusive prefix sum for rows and segments, and emits segment descriptors
        if warp_idx == 0:
            rc = cute.make_rmem_tensor(cute.make_layout((Q,)), Int32)
            ns = cute.make_rmem_tensor(cute.make_layout((Q,)), Int32)
            rows_l = Int32(0)
            segs_l = Int32(0)
            for q in cutlass.range_constexpr(Q):
                e = lane * Q + q
                c = s_cnt[e]
                s = (c + (NMAX - 1)) // NMAX
                rc[q] = c
                ns[q] = s
                rows_l = rows_l + c
                segs_l = segs_l + s
            ri = rows_l
            si = segs_l
            for off in (1, 2, 4, 8, 16):
                t1 = cute.arch.shuffle_sync_up(ri, off)
                t2 = cute.arch.shuffle_sync_up(si, off)
                if lane >= off:
                    ri = ri + t1
                    si = si + t2
            roff = ri - rows_l
            soff = si - segs_l
            for q in cutlass.range_constexpr(Q):
                e = lane * Q + q
                s_cur[e] = roff
                c = rc[q]
                for j in cutlass.range(ns[q], unroll=1):
                    _st_b32(seg_e_addr + Int64(soff) * Int64(4), e)
                    _st_b32(seg_r0_addr + Int64(soff) * Int64(4), roff + j * NMAX)
                    _st_b32(seg_n_addr + Int64(soff) * Int64(4), cutlass.min(c - j * NMAX, NMAX))
                    soff = soff + Int32(1)
                roff = roff + c
            if lane == 31:
                s_nseg[0] = si
                _st_b32(nseg_addr, si)
                _st_b32(pool_addr, Int32(0))
        cute.arch.barrier()

        # Zero FC1 completion counters for [0, total_segs)
        total_segs = s_nseg[0]
        for s in cutlass.range(tidx, total_segs, PREP_THREADS, unroll=1):
            _st_b32(cnt_addr + Int64(s) * Int64(4), Int32(0))

        # Scatter p2t and e2p using SMEM atomic counters
        for idx in cutlass.range(tidx, total_picks, PREP_THREADS, unroll=1):
            eid = _ld_s32(ids_addr + Int64(idx) * Int64(4))
            lid = eid - local_start
            in_win = _sel_lt(lid, Int32(NLOC), Int32(1), Int32(0))
            if in_win != Int32(0):
                r = _atom_add_shared_u32(cur_saddr + lid * Int32(4), Int32(1))
                _st_b32(p2t_addr + Int64(r) * Int64(4), idx // TOPK)
                _st_b32(e2p_addr + Int64(idx) * Int64(4), r)
            else:
                _st_b32(e2p_addr + Int64(idx) * Int64(4), Int32(-1))

        cute.arch.barrier()
        _gdc_launch()


Step5Bf16MoePrepKernel.kernel.set_name_prefix(
    Step5Bf16MoePrepKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Kernel 2: Persistent Decode Engine (T <= 64, Zero Prep Launch, Clamped SwiGLU)
# ==============================================================================


class Step5Bf16MoeDecodeEngine(PersistentMoeEngine):
    """Single-persistent-launch SM103 BF16 MoE engine for T <= 64 with pre-routed topk_ids
    and exact Step-5 post-SiLU clamped SwiGLU (`min(silu(gate), limit) * clamp(up, -limit, limit)`).
    """

    fc2_wait_in_scheduler = False

    def __init__(
        self,
        hidden: int,
        inter: int,
        top_k: int,
        num_local: int,
        n_max: int,
        num_stages: int,
        swiglu_limit: float = 7.0,
        num_acc: int = 4,
    ):
        assert n_max in (8, 16, 32, 64)
        super().__init__(hidden, inter, n_max, num_stages, TILE_K)
        self.top_k = top_k
        self.num_local = num_local
        self.nloc_pad = ((num_local + 31) // 32) * 32
        self.swiglu_limit = float(swiglu_limit)
        self.has_clamp = self.swiglu_limit > 0.0
        self.num_acc = num_acc
        self.b_stage_bytes = n_max * TILE_K * 2
        self.kchunks = TILE_K * 2 // 16

    def _setup(self):
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            (TILE_M, self.n_max),
        )
        total = self.num_acc * self.n_max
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

    def _a_atoms(self, w_ptr, rows, k, e):
        w = cute.make_tensor(
            w_ptr, cute.make_layout((rows, (KB, k // KB), e), stride=(KB, (1, rows * KB), rows * k))
        )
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
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        return atom, tens

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        b_dummy_ptr: cute.Pointer,
        x_addr: Int64,
        x_row_bytes: Int64,
        ids_addr: Int64,
        m: Int32,
        local_start: Int32,
        e2p_addr: Int64,
        h_addr: Int64,
        out_addr: Int64,
        state_addr: Int64,
        num_local: Int32,
        grid_ctas: Int32,
        stream: cuda_drv.CUstream,
    ):
        e = num_local
        self.a_dtype = w1_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        w_probe = cute.make_tensor(
            w1_ptr, cute.make_ordered_layout((2 * self.inter, self.hidden, e), order=(1, 0, 2))
        )
        b_probe = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((self.n_max, self.tile_k, 1), order=(1, 0, 2))
        )
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(w_probe).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b_probe).mma_major_mode()
        self._setup()
        a1, t1 = self._a_atoms(w1_ptr, 2 * self.inter, self.hidden, e)
        a2, t2 = self._a_atoms(w2_ptr, self.hidden, self.inter, e)
        self.kernel(
            self.tiled_mma,
            a1,
            t1,
            a2,
            t2,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            x_addr,
            x_row_bytes,
            ids_addr,
            m,
            local_start,
            e2p_addr,
            h_addr,
            out_addr,
            state_addr,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        x_addr: Int64,
        x_row_bytes: Int64,
        ids_addr: Int64,
        m: Int32,
        local_start: Int32,
        e2p_addr: Int64,
        h_addr: Int64,
        out_addr: Int64,
        state_addr: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages
        NT = THREADS
        NPAD = self.nloc_pad
        SEGS = DECODE_M_MAX * self.top_k
        NACC = self.num_acc

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            nseg: cute.struct.MemRange[cutlass.Int32, 4]
            seg_e: cute.struct.MemRange[cutlass.Int32, SEGS]
            seg_r0: cute.struct.MemRange[cutlass.Int32, SEGS]
            seg_n: cute.struct.MemRange[cutlass.Int32, SEGS]
            mask_lo: cute.struct.MemRange[cutlass.Int32, NPAD]
            mask_hi: cute.struct.MemRange[cutlass.Int32, NPAD]
            eoff: cute.struct.MemRange[cutlass.Int32, NPAD + 1]
            pick: cute.struct.MemRange[cutlass.Int32, SEGS]
            p2t: cute.struct.MemRange[cutlass.Int32, SEGS]
            uq: cute.struct.MemRange[cutlass.Int32, QD]
            q_bars: cute.struct.MemRange[cutlass.Int64, 3 * QD]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_nseg = storage.nseg.get_tensor(cute.make_layout(4))
        s_seg_e = storage.seg_e.get_tensor(cute.make_layout(SEGS))
        s_seg_r0 = storage.seg_r0.get_tensor(cute.make_layout(SEGS))
        s_seg_n = storage.seg_n.get_tensor(cute.make_layout(SEGS))
        s_mask_lo = storage.mask_lo.get_tensor(cute.make_layout(NPAD))
        s_mask_hi = storage.mask_hi.get_tensor(cute.make_layout(NPAD))
        s_eoff = storage.eoff.get_tensor(cute.make_layout(NPAD + 1))
        s_pick = storage.pick.get_tensor(cute.make_layout(SEGS))
        s_p2t = storage.p2t.get_tensor(cute.make_layout(SEGS))

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a2)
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
            num_stages=NACC,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        acc_full = acc_pipeline.sync_object_full.barrier_storage
        acc_empty = acc_pipeline.sync_object_empty.barrier_storage
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        s_q = storage.uq.get_tensor(cute.make_layout(QD))
        q_full = storage.q_bars.data_ptr()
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
        sb_base = sB.iterator.toint()
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)

        for i in cutlass.range(tidx, NPAD, NT, unroll=1):
            s_mask_lo[i] = Int32(0)
            s_mask_hi[i] = Int32(0)
        gen = self.wait_dependency(state_addr)
        cute.arch.barrier()

        # ---- Pre-routed prologue: load topk_ids [m, top_k] into 64-bit token masks per local expert
        self.ingest_topk(ids_addr, m, local_start, s_mask_lo, s_mask_hi, s_pick, tidx)
        cute.arch.barrier()

        # ---- Warp 0: scan local experts into segments of <= n_max rows
        if warp_idx == 0:
            self.segments_64(s_mask_lo, s_mask_hi, s_eoff, s_seg_e, s_seg_r0, s_seg_n, s_nseg, lane)
        cute.arch.barrier()

        # ---- Expand permuted row -> token (every CTA) & write e2p (CTA 0)
        self.rows_64(m, s_mask_lo, s_mask_hi, s_eoff, s_pick, s_p2t, e2p_addr, tidx, bidx)
        cute.arch.barrier()

        nseg = s_nseg[0]
        cnt_base, pool_addr, u1, u2, n1 = self.begin_call(state_addr, gen, nseg, bidx, tidx, gdx)

        if warp_idx == 0:
            self.load_a(
                ab_full,
                ab_empty,
                tma_a1,
                mA1,
                tma_a2,
                mA2,
                sA,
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
                s_seg_r0,
                s_seg_n,
                s_p2t,
                sb_base,
                x_addr,
                x_row_bytes,
                h_addr,
                s_q,
                q_full,
                u1,
                lane,
                bidx,
                cnt_base,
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
                s_q,
                q_full,
                u1,
            )
        elif warp_idx == 3:
            self.scheduler(s_q, q_full, n1, u1, u2, bidx, gdx, pool_addr, cnt_base, lane)
        elif warp_idx >= EPI_WARP0:
            self.epilogue(
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                s_seg_r0,
                s_seg_n,
                h_addr,
                out_addr,
                cnt_base,
                (tidx - EPI_WARP0 * 32) % 128,
                (tidx - EPI_WARP0 * 32) // 128,
                s_q,
                q_full,
                u1,
            )
        self.end_call(warp_idx, tidx, gdx, tmem_base_smem_ptr, state_addr, gen)
        return

    @cute.jit
    def ingest_topk(self, ids_addr, m, local_start, s_mask_lo, s_mask_hi, s_pick, tidx):
        NLOC = self.num_local
        TOPK = self.top_k
        mask_lo_addr = s_mask_lo.iterator.toint()
        mask_hi_addr = s_mask_hi.iterator.toint()
        for idx in cutlass.range(tidx, m * TOPK, THREADS, unroll=1):
            eid = _ld_s32(ids_addr + Int64(idx) * Int64(4))
            lid = eid - local_start
            pick = _sel_lt(lid, Int32(NLOC), lid, Int32(-1))
            if pick >= Int32(0):
                tok = idx // TOPK
                if tok < Int32(32):
                    _red_or_shared(mask_lo_addr + pick * Int32(4), _bit(tok))
                else:
                    _red_or_shared(mask_hi_addr + pick * Int32(4), _bit(tok - Int32(32)))
            s_pick[idx] = pick

    @cute.jit
    def segments_64(self, s_mask_lo, s_mask_hi, s_eoff, s_seg_e, s_seg_r0, s_seg_n, s_nseg, lane):
        NPAD = self.nloc_pad
        Q = NPAD // 32
        cnt = cute.make_rmem_tensor(cute.make_layout((Q,)), Int32)
        nsg = cute.make_rmem_tensor(cute.make_layout((Q,)), Int32)
        rows_l = Int32(0)
        segs_l = Int32(0)
        for q in cutlass.range_constexpr(Q):
            e = lane * Q + q
            c = _popc(s_mask_lo[e]) + _popc(s_mask_hi[e])
            ns = (c + (self.n_max - 1)) // self.n_max
            cnt[q] = c
            nsg[q] = ns
            rows_l = rows_l + c
            segs_l = segs_l + ns
        ri = rows_l
        si = segs_l
        for off in (1, 2, 4, 8, 16):
            t1 = cute.arch.shuffle_sync_up(ri, off)
            t2 = cute.arch.shuffle_sync_up(si, off)
            if lane >= off:
                ri = ri + t1
                si = si + t2
        roff = ri - rows_l
        soff = si - segs_l
        for q in cutlass.range_constexpr(Q):
            e = lane * Q + q
            s_eoff[e] = roff
            for j in cutlass.range(nsg[q], unroll=1):
                s_seg_e[soff] = e
                s_seg_r0[soff] = roff + j * self.n_max
                s_seg_n[soff] = cutlass.min(cnt[q] - j * self.n_max, self.n_max)
                soff = soff + Int32(1)
            roff = roff + cnt[q]
        if lane == 31:
            s_nseg[0] = si
            s_eoff[NPAD] = ri

    @cute.jit
    def rows_64(self, m, s_mask_lo, s_mask_hi, s_eoff, s_pick, s_p2t, e2p_addr, tidx, bidx):
        NLOC = self.num_local
        TOPK = self.top_k
        for e in cutlass.range(tidx, NLOC, THREADS, unroll=1):
            mk = s_mask_lo[e]
            r = s_eoff[e]
            while mk != Int32(0):
                low = mk & (Int32(0) - mk)
                s_p2t[r] = _popc(low - Int32(1))
                r = r + Int32(1)
                mk = mk ^ low
            mk2 = s_mask_hi[e]
            while mk2 != Int32(0):
                low = mk2 & (Int32(0) - mk2)
                s_p2t[r] = Int32(32) + _popc(low - Int32(1))
                r = r + Int32(1)
                mk2 = mk2 ^ low
        if bidx == 0:
            for i in cutlass.range(tidx, m * TOPK, THREADS, unroll=1):
                lid = s_pick[i]
                v = Int32(-1)
                if lid >= Int32(0):
                    tok = i // TOPK
                    if tok < Int32(32):
                        v = s_eoff[lid] + _popc(s_mask_lo[lid] & _below(tok))
                    else:
                        v = (
                            s_eoff[lid]
                            + _popc(s_mask_lo[lid])
                            + _popc(s_mask_hi[lid] & _below(tok - Int32(32)))
                        )
                _st_b32(e2p_addr + Int64(i) * Int64(4), v)

    @cute.jit
    def load_a(
        self,
        ab_full,
        ab_empty,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        sA: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        s_seg_e: cute.Tensor,
        s_q: cute.Tensor,
        q_full,
        u1,
        bidx,
    ):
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
        g2 = cute.local_tile(mA2, (TILE_M, self.tile_k), (None, None, None))
        t2s, t2g = cpasync.tma_partition(
            tma_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g2), 0, 3),
        )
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
                    st.advance()
            k = k + Int32(1)
            g, slot = self.unit(s_q, q_full, k)
            self.take(q_full, slot)

    @cute.jit
    def _b_stage(self, is1, kt, rows, r0, sb_stage, x_addr, x_row_bytes, h_addr, s_p2t, lane):
        kc = self.kchunks
        rb = (self.n_max // 8) * 1024
        if is1 != 0:
            for n in cutlass.range(lane, rows, 32, unroll=1):
                t = s_p2t[r0 + n]
                src = x_addr + Int64(t) * x_row_bytes + Int64(kt * (kc * 16))
                dbase = sb_stage + (n >> 3) * 1024 + (n & 7) * 128
                n7 = n & 7
                for c in cutlass.range_constexpr(kc):
                    _cp_async_16(
                        dbase + ((c >> 3) * rb) + (((c & 7) ^ n7) << 4), src + Int64(c * 16)
                    )
        else:
            for n in cutlass.range(lane, rows, 32, unroll=1):
                r = r0 + n
                src = h_addr + Int64(r) * Int64(self.inter * 2) + Int64(kt * (kc * 16))
                dbase = sb_stage + (n >> 3) * 1024 + (n & 7) * 128
                n7 = n & 7
                for c in cutlass.range_constexpr(kc):
                    _cp_async_16(
                        dbase + ((c >> 3) * rb) + (((c & 7) ^ n7) << 4), src + Int64(c * 16)
                    )
        _cp_async_commit()

    @cute.jit
    def load_b(
        self,
        ab_full,
        ab_empty,
        s_seg_r0,
        s_seg_n,
        s_p2t,
        sb_base,
        x_addr,
        x_row_bytes,
        h_addr,
        s_q,
        q_full,
        u1,
        lane,
        bidx,
        cnt_base,
    ):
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
                    x_addr,
                    x_row_bytes,
                    h_addr,
                    s_p2t,
                    lane,
                )
                _cp_async_arrive_noinc((ab_full + st.index).toint())
                st.advance()
            k = k + Int32(1)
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
            tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * self.n_max, tCtAcc_fake.layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _kt in cutlass.range(kts, unroll=1):
                cute.arch.mbarrier_wait(ab_full + ab_st.index, ab_st.phase)
                for kp in cutlass.range(num_kphases, unroll_full=True):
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
            k = k + Int32(1)
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def epilogue(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        s_seg_r0,
        s_seg_n,
        h_addr,
        out_addr,
        cnt_base,
        epi_tid,
        grp,
        s_q: cute.Tensor,
        q_full,
        u1,
    ):
        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, row0 = self.epilogue_tmem(
            tiled_mma, tmem_bar, tmem_base_smem_ptr, epi_tid
        )
        lane = cute.arch.lane_idx()
        wq = row0 // 32
        q = row0 % 32
        hcol = wq * 32 + (q % 8) * 4 + q // 8
        lead = (q // 8) % 2 == 0
        bar_id = Int32(EPI_BAR) + grp
        NACC = self.num_acc
        k = grp
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            rows = s_seg_n[seg]
            r0 = s_seg_r0[seg]
            buf = k % NACC
            cute.arch.mbarrier_wait(acc_full + buf, (k // NACC) & 1)
            nch = (rows + 7) // 8
            if is1 != 0:
                hc = Int64(mt * 64 + wq * 16 + lane * 2)
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        nrow = ch * 8 + t
                        xv = rAcc[t]
                        gate = cute.arch.shuffle_sync_bfly(xv, 8)
                        sgm = _rcp(
                            _add_rn(
                                _ex2(-_mul_rn(gate, Float32(LOG2E))),
                                Float32(1.0),
                            )
                        )
                        silu_g = _mul_rn(gate, sgm)
                        if cutlass.const_expr(self.has_clamp):
                            lim = Float32(self.swiglu_limit)
                            neg_lim = Float32(-self.swiglu_limit)
                            silu_g = _fmin(silu_g, lim)
                            xv = _fmax(_fmin(xv, lim), neg_lim)
                        hv = _mul_rn(xv, silu_g)
                        hi = cute.arch.shuffle_sync_down(hv, 16)
                        if lane < 8:
                            if nrow < rows:
                                r = r0 + nrow
                                _st_global_b32(
                                    h_addr + (Int64(r) * Int64(self.inter) + hc) * Int64(2),
                                    _pack_bf16x2_rn(hv, hi),
                                )
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, True)
            else:
                col = Int64(mt * TILE_M + hcol)
                op = _policy_evict_last()
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        partner = cute.arch.shuffle_sync_down(rAcc[t], 8)
                        nrow = ch * 8 + t
                        if lead:
                            if nrow < rows:
                                r = r0 + nrow
                                _st_global_b32_hint(
                                    out_addr + (Int64(r) * Int64(self.hidden) + col) * Int64(2),
                                    _pack_bf16x2_satfinite(rAcc[t], partner),
                                    op,
                                )
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, False)
            k = k + EPI_GROUPS
            g, slot = self.unit(s_q, q_full, k)


Step5Bf16MoeDecodeEngine.kernel.set_name_prefix(
    Step5Bf16MoeDecodeEngine.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Kernel 3: General Persistent Engine (Arbitrary T up to 8192+, n_max <= 128)
# ==============================================================================


GEN_LOADB_WARP0 = 4
GEN_EPI_WARP0 = 8
GEN_THREADS = 512  # 0:load_a, 2:mma, 3:sched, 4..7:load_b (128 thr), 8..15:epilogue (256 thr)


class Step5Bf16MoeGeneralEngine(PersistentMoeEngine):
    """Persistent SM103 BF16 MoE engine reading global segment/permutation tables produced by
    `Step5Bf16MoePrepKernel`. Supports arbitrary T (1..16384+), `n_max in (8, 16, 32, 64, 128, 256)`,
    4-warp (128-thread) vectorized B-loader with hoisted row indices, L2-aware weight/output
    caching (`evict_first_weights`), and exact post-SiLU clamped SwiGLU.
    """

    fc2_wait_in_scheduler = False

    def __init__(
        self,
        hidden: int,
        inter: int,
        n_max: int,
        num_stages: int,
        swiglu_limit: float = 7.0,
        num_acc: int = 4,
        evict_first_weights: bool = True,
    ):
        assert n_max in (8, 16, 32, 64, 128, 256)
        super().__init__(hidden, inter, n_max, num_stages, TILE_K)
        self.swiglu_limit = float(swiglu_limit)
        self.has_clamp = self.swiglu_limit > 0.0
        self.num_acc = num_acc
        self.evict_first_weights = evict_first_weights
        self.b_stage_bytes = n_max * TILE_K * 2
        self.kchunks = TILE_K * 2 // 16

    def _setup(self):
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            (TILE_M, self.n_max),
        )
        total = self.num_acc * self.n_max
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

    def _a_atoms(self, w_ptr, rows, k, e):
        w = cute.make_tensor(
            w_ptr, cute.make_layout((rows, (KB, k // KB), e), stride=(KB, (1, rows * KB), rows * k))
        )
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
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        return atom, tens

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        b_dummy_ptr: cute.Pointer,
        x_addr: Int64,
        x_row_bytes: Int64,
        seg_e_addr: Int64,
        seg_r0_addr: Int64,
        seg_n_addr: Int64,
        p2t_addr: Int64,
        nseg_addr: Int64,
        pool_addr: Int64,
        cnt_addr: Int64,
        h_addr: Int64,
        out_addr: Int64,
        num_local: Int32,
        grid_ctas: Int32,
        stream: cuda_drv.CUstream,
    ):
        e = num_local
        self.a_dtype = w1_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        w_probe = cute.make_tensor(
            w1_ptr, cute.make_ordered_layout((2 * self.inter, self.hidden, e), order=(1, 0, 2))
        )
        b_probe = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((self.n_max, self.tile_k, 1), order=(1, 0, 2))
        )
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(w_probe).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b_probe).mma_major_mode()
        self._setup()
        a1, t1 = self._a_atoms(w1_ptr, 2 * self.inter, self.hidden, e)
        a2, t2 = self._a_atoms(w2_ptr, self.hidden, self.inter, e)
        self.kernel(
            self.tiled_mma,
            a1,
            t1,
            a2,
            t2,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            x_addr,
            x_row_bytes,
            seg_e_addr,
            seg_r0_addr,
            seg_n_addr,
            p2t_addr,
            nseg_addr,
            pool_addr,
            cnt_addr,
            h_addr,
            out_addr,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[GEN_THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        x_addr: Int64,
        x_row_bytes: Int64,
        seg_e_addr: Int64,
        seg_r0_addr: Int64,
        seg_n_addr: Int64,
        p2t_addr: Int64,
        nseg_addr: Int64,
        pool_addr: Int64,
        cnt_addr: Int64,
        h_addr: Int64,
        out_addr: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages
        NACC = self.num_acc

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            uq: cute.struct.MemRange[cutlass.Int32, QD]
            q_bars: cute.struct.MemRange[cutlass.Int64, 3 * QD]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a2)
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_bars.data_ptr(),
            num_stages=Stages,
            producer_group=CooperativeGroup(Agent.Thread, 1 + 128),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full = ab_pipeline.sync_object_full.barrier_storage
        ab_empty = ab_pipeline.sync_object_empty.barrier_storage
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bars.data_ptr(),
            num_stages=NACC,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        acc_full = acc_pipeline.sync_object_full.barrier_storage
        acc_empty = acc_pipeline.sync_object_empty.barrier_storage
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        s_q = storage.uq.get_tensor(cute.make_layout(QD))
        q_full = storage.q_bars.data_ptr()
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
        sb_base = sB.iterator.toint()
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)

        _gdc_wait()
        nseg = _ld_s32(nseg_addr)
        u1 = nseg * self.m1_tiles
        u2 = nseg * self.m2_tiles
        n1 = Int32(0)
        if bidx < u1:
            n1 = (u1 - Int32(1) - bidx) // gdx + Int32(1)

        if warp_idx == 0:
            self.load_a_gen(
                ab_full,
                ab_empty,
                tma_a1,
                mA1,
                tma_a2,
                mA2,
                sA,
                tiled_mma,
                cluster_layout_vmnk,
                seg_e_addr,
                s_q,
                q_full,
                u1,
                bidx,
            )
        elif warp_idx == 2:
            self.mma_gen(
                ab_full,
                ab_empty,
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                sA,
                sB,
                s_q,
                q_full,
                u1,
            )
        elif warp_idx == 3:
            self.scheduler(s_q, q_full, n1, u1, u2, bidx, gdx, pool_addr, cnt_addr, lane)
        elif warp_idx >= GEN_LOADB_WARP0 and warp_idx < GEN_EPI_WARP0:
            self.load_b_gen(
                ab_full,
                ab_empty,
                seg_r0_addr,
                seg_n_addr,
                p2t_addr,
                sb_base,
                x_addr,
                x_row_bytes,
                h_addr,
                s_q,
                q_full,
                u1,
                tidx - GEN_LOADB_WARP0 * 32,
                bidx,
                cnt_addr,
            )
        elif warp_idx >= GEN_EPI_WARP0:
            self.epilogue_gen(
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                seg_r0_addr,
                seg_n_addr,
                h_addr,
                out_addr,
                cnt_addr,
                (tidx - GEN_EPI_WARP0 * 32) % 128,
                (tidx - GEN_EPI_WARP0 * 32) // 128,
                s_q,
                q_full,
                u1,
            )
        cute.arch.barrier()
        if warp_idx == 2:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols)
        _gdc_launch()
        return

    @cute.jit
    def load_a_gen(
        self,
        ab_full,
        ab_empty,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        sA: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        seg_e_addr: Int64,
        s_q: cute.Tensor,
        q_full,
        u1,
        bidx,
    ):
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
        g2 = cute.local_tile(mA2, (TILE_M, self.tile_k), (None, None, None))
        t2s, t2g = cpasync.tma_partition(
            tma_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g2), 0, 3),
        )
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        wp = _policy_evict_first()
        k = Int32(0)
        g = self.first_unit(s_q, q_full, u1, bidx)
        self.take(q_full, 0)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            ex = _ld_s32(seg_e_addr + Int64(seg) * Int64(4))
            if is1 != 0:
                for kt in cutlass.range(self.k1_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full + st.index, self.tma_bytes_a
                        )
                    if cutlass.const_expr(self.evict_first_weights):
                        cute.copy(
                            tma_a1,
                            t1g[(None, mt, kt, ex)],
                            t1s[(None, st.index)],
                            tma_bar_ptr=ab_full + st.index,
                            cache_policy=wp,
                        )
                    else:
                        cute.copy(
                            tma_a1,
                            t1g[(None, mt, kt, ex)],
                            t1s[(None, st.index)],
                            tma_bar_ptr=ab_full + st.index,
                        )
                    st.advance()
            else:
                for kt in cutlass.range(self.k2_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full + st.index, self.tma_bytes_a
                        )
                    if cutlass.const_expr(self.evict_first_weights):
                        cute.copy(
                            tma_a2,
                            t2g[(None, mt, kt, ex)],
                            t2s[(None, st.index)],
                            tma_bar_ptr=ab_full + st.index,
                            cache_policy=wp,
                        )
                    else:
                        cute.copy(
                            tma_a2,
                            t2g[(None, mt, kt, ex)],
                            t2s[(None, st.index)],
                            tma_bar_ptr=ab_full + st.index,
                        )
                    st.advance()
            k = k + Int32(1)
            g, slot = self.unit(s_q, q_full, k)
            self.take(q_full, slot)

    @cute.jit
    def load_b_gen(
        self,
        ab_full,
        ab_empty,
        seg_r0_addr: Int64,
        seg_n_addr: Int64,
        p2t_addr: Int64,
        sb_base,
        x_addr,
        x_row_bytes,
        h_addr,
        s_q,
        q_full,
        u1,
        b_tid,
        bidx,
        cnt_addr,
    ):
        """4-warp (128-thread) 100%-coalesced B-operand loader (16 threads per row).

        All 8 half-warps (`hw = b_tid >> 4`, `c = b_tid & 15`) issue contiguous 256B
        (16 x 16B) `cp.async` bursts per row, eliminating the 32x scattered-row sector
        amplification at large T (2048..8192). Per-row token indices `p2t[r0 + n]` are
        preloaded once per segment into 1-2 registers across the half-warp and broadcast
        via `shfl.sync` with zero SMEM overhead.
        """
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        rb = (self.n_max // 8) * 1024
        hw = b_tid >> Int32(4)
        c = b_tid & Int32(15)
        hw_lane0 = b_tid & Int32(16)
        dst_const = (
            hw * Int32(128) + (c >> Int32(3)) * Int32(rb) + (((c & Int32(7)) ^ hw) << Int32(4))
        )
        c_off = Int64(c * Int32(16))
        rows_per_hw = self.n_max // 8
        k = Int32(0)
        g = self.first_unit(s_q, q_full, u1, bidx)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            rows = _ld_s32(seg_n_addr + Int64(seg) * Int64(4))
            r0 = _ld_s32(seg_r0_addr + Int64(seg) * Int64(4))
            kts = self.k2_tiles
            if is1 != 0:
                kts = self.k1_tiles
            else:
                if (b_tid & 31) == 0:
                    self.wait_fc1_done(cnt_addr, seg)
                cute.arch.sync_warp()

            if cutlass.const_expr(rows_per_hw <= 16):
                t_lane = Int32(0)
                if is1 != 0:
                    if c < Int32(rows_per_hw):
                        n_own = hw + c * Int32(8)
                        if n_own < rows:
                            t_lane = _ld_s32(p2t_addr + Int64(r0 + n_own) * Int64(4))
                if is1 != 0:
                    for kt in cutlass.range(kts, unroll=1):
                        cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                        dst_base = sb_base + st.index * self.b_stage_bytes + dst_const
                        kc_off = Int64(kt * 256) + c_off
                        for ri in cutlass.range_constexpr(rows_per_hw):
                            t = cute.arch.shuffle_sync(t_lane, hw_lane0 + Int32(ri))
                            n = hw + Int32(ri * 8)
                            if n < rows:
                                _cp_async_16(
                                    dst_base + Int32(ri * 1024),
                                    x_addr + Int64(t) * x_row_bytes + kc_off,
                                )
                        _cp_async_commit()
                        _cp_async_arrive_noinc((ab_full + st.index).toint())
                        st.advance()
                else:
                    h_row_bytes = Int64(self.inter * 2)
                    h_hw_base = h_addr + Int64(r0 + hw) * h_row_bytes + c_off
                    h_step = Int64(8) * h_row_bytes
                    for kt in cutlass.range(kts, unroll=1):
                        cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                        dst_base = sb_base + st.index * self.b_stage_bytes + dst_const
                        k_off = Int64(kt * 256)
                        for ri in cutlass.range_constexpr(rows_per_hw):
                            n = hw + Int32(ri * 8)
                            if n < rows:
                                _cp_async_16(
                                    dst_base + Int32(ri * 1024),
                                    h_hw_base + Int64(ri) * h_step + k_off,
                                )
                        _cp_async_commit()
                        _cp_async_arrive_noinc((ab_full + st.index).toint())
                        st.advance()
            else:
                # n_max == 256: rows_per_hw == 32 (2 preloaded token indices per lane)
                t_lane0 = Int32(0)
                t_lane1 = Int32(0)
                if is1 != 0:
                    n_own0 = hw + c * Int32(8)
                    if n_own0 < rows:
                        t_lane0 = _ld_s32(p2t_addr + Int64(r0 + n_own0) * Int64(4))
                    n_own1 = hw + (c + Int32(16)) * Int32(8)
                    if n_own1 < rows:
                        t_lane1 = _ld_s32(p2t_addr + Int64(r0 + n_own1) * Int64(4))
                if is1 != 0:
                    for kt in cutlass.range(kts, unroll=1):
                        cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                        dst_base = sb_base + st.index * self.b_stage_bytes + dst_const
                        kc_off = Int64(kt * 256) + c_off
                        for ri in cutlass.range_constexpr(16):
                            t = cute.arch.shuffle_sync(t_lane0, hw_lane0 + Int32(ri))
                            n = hw + Int32(ri * 8)
                            if n < rows:
                                _cp_async_16(
                                    dst_base + Int32(ri * 1024),
                                    x_addr + Int64(t) * x_row_bytes + kc_off,
                                )
                        for ri in cutlass.range_constexpr(16):
                            t = cute.arch.shuffle_sync(t_lane1, hw_lane0 + Int32(ri))
                            n = hw + Int32((ri + 16) * 8)
                            if n < rows:
                                _cp_async_16(
                                    dst_base + Int32((ri + 16) * 1024),
                                    x_addr + Int64(t) * x_row_bytes + kc_off,
                                )
                        _cp_async_commit()
                        _cp_async_arrive_noinc((ab_full + st.index).toint())
                        st.advance()
                else:
                    h_row_bytes = Int64(self.inter * 2)
                    h_hw_base = h_addr + Int64(r0 + hw) * h_row_bytes + c_off
                    h_step = Int64(8) * h_row_bytes
                    for kt in cutlass.range(kts, unroll=1):
                        cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                        dst_base = sb_base + st.index * self.b_stage_bytes + dst_const
                        k_off = Int64(kt * 256)
                        for ri in cutlass.range_constexpr(32):
                            n = hw + Int32(ri * 8)
                            if n < rows:
                                _cp_async_16(
                                    dst_base + Int32(ri * 1024),
                                    h_hw_base + Int64(ri) * h_step + k_off,
                                )
                        _cp_async_commit()
                        _cp_async_arrive_noinc((ab_full + st.index).toint())
                        st.advance()

            k = k + Int32(1)
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def mma_gen(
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
            tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * self.n_max, tCtAcc_fake.layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _kt in cutlass.range(kts, unroll=1):
                cute.arch.mbarrier_wait(ab_full + ab_st.index, ab_st.phase)
                for kp in cutlass.range(num_kphases, unroll_full=True):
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
            k = k + Int32(1)
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def epilogue_gen(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        seg_r0_addr: Int64,
        seg_n_addr: Int64,
        h_addr,
        out_addr,
        cnt_addr,
        epi_tid,
        grp,
        s_q: cute.Tensor,
        q_full,
        u1,
    ):
        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, row0 = self.epilogue_tmem(
            tiled_mma, tmem_bar, tmem_base_smem_ptr, epi_tid
        )
        lane = cute.arch.lane_idx()
        wq = row0 // 32
        q = row0 % 32
        hcol = wq * 32 + (q % 8) * 4 + q // 8
        lead = (q // 8) % 2 == 0
        bar_id = Int32(EPI_BAR) + grp
        NACC = self.num_acc
        k = grp
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            rows = _ld_s32(seg_n_addr + Int64(seg) * Int64(4))
            r0 = _ld_s32(seg_r0_addr + Int64(seg) * Int64(4))
            buf = k % NACC
            cute.arch.mbarrier_wait(acc_full + buf, (k // NACC) & 1)
            nch = (rows + 7) // 8
            if is1 != 0:
                hc = Int64(mt * 64 + wq * 16 + lane * 2)
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        nrow = ch * 8 + t
                        xv = rAcc[t]
                        gate = cute.arch.shuffle_sync_bfly(xv, 8)
                        sgm = _rcp(
                            _add_rn(
                                _ex2(-_mul_rn(gate, Float32(LOG2E))),
                                Float32(1.0),
                            )
                        )
                        silu_g = _mul_rn(gate, sgm)
                        if cutlass.const_expr(self.has_clamp):
                            lim = Float32(self.swiglu_limit)
                            neg_lim = Float32(-self.swiglu_limit)
                            silu_g = _fmin(silu_g, lim)
                            xv = _fmax(_fmin(xv, lim), neg_lim)
                        hv = _mul_rn(xv, silu_g)
                        hi = cute.arch.shuffle_sync_down(hv, 16)
                        if lane < 8:
                            if nrow < rows:
                                r = r0 + nrow
                                _st_global_b32(
                                    h_addr + (Int64(r) * Int64(self.inter) + hc) * Int64(2),
                                    _pack_bf16x2_rn(hv, hi),
                                )
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_addr, seg, True)
            else:
                col = Int64(mt * TILE_M + hcol)
                op = (
                    _policy_evict_last()
                    if cutlass.const_expr(self.evict_first_weights)
                    else _policy_evict_first()
                )
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        partner = cute.arch.shuffle_sync_down(rAcc[t], 8)
                        nrow = ch * 8 + t
                        if lead:
                            if nrow < rows:
                                r = r0 + nrow
                                _st_global_b32_hint(
                                    out_addr + (Int64(r) * Int64(self.hidden) + col) * Int64(2),
                                    _pack_bf16x2_satfinite(rAcc[t], partner),
                                    op,
                                )
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_addr, seg, False)
            k = k + EPI_GROUPS
            g, slot = self.unit(s_q, q_full, k)


Step5Bf16MoeGeneralEngine.kernel.set_name_prefix(
    Step5Bf16MoeGeneralEngine.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Kernel 4: Vectorized 16B PDL-Chained Weighted-Sum Finalize
# ==============================================================================


class Step5Bf16MoeFinalizeKernel:
    """Vectorized 16-byte (8 BF16/thread) FP32-accumulated MoE weighted-sum finalize:
    `out[t, h] = bf16(sum_{k=0..K-1, p=e2p[t,k] >= 0} topk_weights[t, k] * out_perm[p, h])`.

    Zero SMEM, zero barriers, PDL-chained (`griddepcontrol.wait`) after the persistent engine.
    Each CTA covers `block_threads * 8` hidden columns of 1 token (`hidden // (block_threads * 8)`
    CTAs per token), maximizing SM utilization even at T = 1.
    """

    def __init__(
        self,
        hidden: int,
        top_k: int,
        weights_bf16: bool = False,
        block_threads: int = 128,
        use_pdl: bool = True,
    ):
        assert hidden % (block_threads * 8) == 0
        self.hidden = hidden
        self.top_k = top_k
        self.weights_bf16 = weights_bf16
        self.block_threads = block_threads
        self.cols_per_cta = block_threads * 8
        self.ctas_per_row = hidden // self.cols_per_cta
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        out_perm_addr: Int64,
        e2p_addr: Int64,
        wts_addr: Int64,
        out_addr: Int64,
        m: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(out_perm_addr, e2p_addr, wts_addr, out_addr, m).launch(
            grid=[self.ctas_per_row, m, 1],
            block=[self.block_threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        out_perm_addr: Int64,
        e2p_addr: Int64,
        wts_addr: Int64,
        out_addr: Int64,
        m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, tok, _ = cute.arch.block_idx()
        TOPK = self.top_k
        H_BYTES = Int64(self.hidden * 2)
        col_byte_off = Int64(bx * self.cols_per_cta + tidx * 8) * Int64(2)

        _gdc_wait()

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        acc2 = Float32(0.0)
        acc3 = Float32(0.0)
        acc4 = Float32(0.0)
        acc5 = Float32(0.0)
        acc6 = Float32(0.0)
        acc7 = Float32(0.0)

        base_idx = Int64(tok) * Int64(TOPK)
        for k in cutlass.range_constexpr(TOPK):
            p = _ld_s32(e2p_addr + (base_idx + Int64(k)) * Int64(4))
            if p >= Int32(0):
                if cutlass.const_expr(self.weights_bf16):
                    w = _ldg_bf16_as_f32(wts_addr + (base_idx + Int64(k)) * Int64(2))
                else:
                    w = _ldg_f32_scalar(wts_addr + (base_idx + Int64(k)) * Int64(4))
                v0, v1, v2, v3 = _ldg_v4_u32(out_perm_addr + Int64(p) * H_BYTES + col_byte_off)
                f0, f1 = _bf16x2_to_f32x2(v0)
                f2, f3 = _bf16x2_to_f32x2(v1)
                f4, f5 = _bf16x2_to_f32x2(v2)
                f6, f7 = _bf16x2_to_f32x2(v3)
                acc0 = _fma_rn(f0, w, acc0)
                acc1 = _fma_rn(f1, w, acc1)
                acc2 = _fma_rn(f2, w, acc2)
                acc3 = _fma_rn(f3, w, acc3)
                acc4 = _fma_rn(f4, w, acc4)
                acc5 = _fma_rn(f5, w, acc5)
                acc6 = _fma_rn(f6, w, acc6)
                acc7 = _fma_rn(f7, w, acc7)

        p0 = _pack_bf16x2_satfinite(acc0, acc1)
        p1 = _pack_bf16x2_satfinite(acc2, acc3)
        p2 = _pack_bf16x2_satfinite(acc4, acc5)
        p3 = _pack_bf16x2_satfinite(acc6, acc7)
        _stg_v4_u32(out_addr + Int64(tok) * H_BYTES + col_byte_off, p0, p1, p2, p3)
        _gdc_launch()


Step5Bf16MoeFinalizeKernel.kernel.set_name_prefix(
    Step5Bf16MoeFinalizeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Weight Repacking (BlockMajorK Row-Shuffled BF16), Workspace & Entry Point
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _bf16_gemm1_row_indices(rows: int) -> torch.Tensor:
    shape_only = torch.empty(rows, 1)
    gated = get_reorder_rows_for_gated_act_gemm_row_indices(shape_only)
    return gated[get_shuffle_matrix_a_row_indices(shape_only, epilogue_tile_m=_EPILOGUE_TILE_M)]


@functools.lru_cache(maxsize=None)
def _bf16_gemm2_row_indices(rows: int) -> torch.Tensor:
    return get_shuffle_matrix_a_row_indices(torch.empty(rows, 1), epilogue_tile_m=_EPILOGUE_TILE_M)


def _to_block_major_k(weights: torch.Tensor) -> torch.Tensor:
    experts, m, k = weights.shape
    return weights.view(experts, m, k // KB, KB).permute(0, 2, 1, 3).contiguous()


def repack_fc1_up_gate_to_block_major_k(fc1_up_gate: torch.Tensor) -> torch.Tensor:
    """Repack `[E_loc, 2 * I_loc, H]` BF16 `[up | gate]` into `[E_loc, H // 64, 2 * I_loc, 64]`."""
    rows = _bf16_gemm1_row_indices(fc1_up_gate.shape[1]).to(fc1_up_gate.device)
    return _to_block_major_k(fc1_up_gate[:, rows])


def repack_fc2_to_block_major_k(fc2: torch.Tensor) -> torch.Tensor:
    """Repack `[E_loc, H, I_loc]` BF16 into `[E_loc, I_loc // 64, H, 64]`."""
    rows = _bf16_gemm2_row_indices(fc2.shape[1]).to(fc2.device)
    return _to_block_major_k(fc2[:, rows])


class Step5Bf16MoeWorkspace:
    """Reusable GPU workspace for CUDA-graph-safe zero-allocation Step-5 BF16 MoE execution."""

    def __init__(
        self,
        max_tokens: int,
        hidden: int,
        inter: int,
        top_k: int,
        num_local: int,
        device: torch.device,
    ):
        self.max_tokens = max_tokens
        self.hidden = hidden
        self.inter = inter
        self.top_k = top_k
        self.num_local = num_local
        self.device = device
        max_rows = max_tokens * top_k
        # Conservative max segments (even with n_max = 8)
        max_segs = num_local + (max_rows + 7) // 8 + 32

        self.h = torch.empty((max_rows, inter), dtype=torch.bfloat16, device=device)
        self.out_perm = torch.empty((max_rows, hidden), dtype=torch.bfloat16, device=device)
        self.e2p = torch.empty((max_tokens, top_k), dtype=torch.int32, device=device)
        # Decode engine double-buffered persistent call state
        self.decode_state = torch.zeros(
            _STATE_CNT_OFFSET // 4 + 2 * DECODE_CNT_CAP, dtype=torch.int32, device=device
        )
        # General engine tables
        self.seg_e = torch.empty((max_segs,), dtype=torch.int32, device=device)
        self.seg_r0 = torch.empty((max_segs,), dtype=torch.int32, device=device)
        self.seg_n = torch.empty((max_segs,), dtype=torch.int32, device=device)
        self.p2t = torch.empty((max_rows,), dtype=torch.int32, device=device)
        self.nseg = torch.zeros((4,), dtype=torch.int32, device=device)
        self.pool = torch.zeros((4,), dtype=torch.int32, device=device)
        self.cnt = torch.zeros((max_segs,), dtype=torch.int32, device=device)


_COMPILED_PREP: dict = {}
_COMPILED_DECODE: dict = {}
_COMPILED_GENERAL: dict = {}
_COMPILED_FINALIZE: dict = {}


def _stages_for_decode(n_max: int, num_local: int, top_k: int, device: torch.device) -> int:
    nloc_pad = ((num_local + 31) // 32) * 32
    segs = DECODE_M_MAX * top_k
    # Exact SharedStorage overhead + 1024B alignments
    non_ring = (5 * segs + 3 * nloc_pad) * 4 + 4096
    budget = smem_optin_bytes(device) - non_ring
    return max(2, min(10, budget // ((TILE_M + n_max) * TILE_K * 2)))


def _stages_for_general(n_max: int, device: torch.device) -> int:
    # General engine has minimal SharedStorage (< 2 KB)
    budget = smem_optin_bytes(device) - 4096
    return max(2, min(10, budget // ((TILE_M + n_max) * TILE_K * 2)))


def _grid_ctas(device: torch.device) -> Int32:
    return Int32(torch.cuda.get_device_properties(device).multi_processor_count - sm_reserve())


def default_tactic(
    tokens: int,
    num_local: int,
    inter: int,
    top_k: int = 8,
) -> tuple[str, int, bool]:
    """Selects (path, n_max, evict_first_weights) tuned for GB300 SM103 Step-5 Layer 88-90.

    - T <= 64: zero-prep-launch decode path with n_max sized so almost every active expert
      fits in a single segment (reading weights once from HBM!).
    - T > 64: general path with n_max scaled to average tokens/expert, disabling L2
      evict_first on weights once experts span multiple segments (T >= 512).
    """
    if tokens <= 16:
        return ("decode", 8, True)
    if tokens <= 64:
        return ("decode", 16, True)
    if tokens <= 128:
        return ("general", 16, True)
    if tokens <= 256:
        return ("general", 32, True)
    if tokens <= 512:
        return ("general", 64, False)
    return ("general", 128, False)


def _get_or_compile_prep(num_local: int, top_k: int, n_max: int, use_pdl: bool, sample_args: tuple):
    key = (num_local, top_k, n_max, use_pdl)
    fn = _COMPILED_PREP.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Bf16MoePrepKernel{key} before CUDA graph capture")
        eng = Step5Bf16MoePrepKernel(num_local, top_k, n_max, use_pdl=use_pdl)
        fn = _COMPILED_PREP[key] = cute.compile(eng, *sample_args)
    return fn


def _get_or_compile_decode(
    hidden: int,
    inter: int,
    top_k: int,
    num_local: int,
    n_max: int,
    num_stages: int,
    swiglu_limit: float,
    use_pdl: bool,
    sample_args: tuple,
):
    key = (hidden, inter, top_k, num_local, n_max, num_stages, round(swiglu_limit, 6), use_pdl)
    fn = _COMPILED_DECODE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Bf16MoeDecodeEngine{key} before CUDA graph capture")
        eng = Step5Bf16MoeDecodeEngine(
            hidden, inter, top_k, num_local, n_max, num_stages, swiglu_limit=swiglu_limit
        )
        eng.use_pdl = use_pdl
        fn = _COMPILED_DECODE[key] = cute.compile(eng, *sample_args)
    return fn


def _get_or_compile_general(
    hidden: int,
    inter: int,
    n_max: int,
    num_stages: int,
    swiglu_limit: float,
    evict_first_weights: bool,
    use_pdl: bool,
    sample_args: tuple,
):
    num_acc = 2 if n_max >= 256 else 4
    key = (
        hidden,
        inter,
        n_max,
        num_stages,
        round(swiglu_limit, 6),
        num_acc,
        evict_first_weights,
        use_pdl,
    )
    fn = _COMPILED_GENERAL.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Bf16MoeGeneralEngine{key} before CUDA graph capture")
        eng = Step5Bf16MoeGeneralEngine(
            hidden,
            inter,
            n_max,
            num_stages,
            swiglu_limit=swiglu_limit,
            num_acc=num_acc,
            evict_first_weights=evict_first_weights,
        )
        eng.use_pdl = use_pdl
        fn = _COMPILED_GENERAL[key] = cute.compile(eng, *sample_args)
    return fn


def _get_or_compile_finalize(
    hidden: int,
    top_k: int,
    weights_bf16: bool,
    block_threads: int,
    use_pdl: bool,
    sample_args: tuple,
):
    key = (hidden, top_k, weights_bf16, block_threads, use_pdl)
    fn = _COMPILED_FINALIZE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Bf16MoeFinalizeKernel{key} before CUDA graph capture")
        eng = Step5Bf16MoeFinalizeKernel(
            hidden, top_k, weights_bf16=weights_bf16, block_threads=block_threads, use_pdl=use_pdl
        )
        fn = _COMPILED_FINALIZE[key] = cute.compile(eng, *sample_args)
    return fn


def step5_bf16_moe_cute(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    local_start: int = 0,
    swiglu_limit: float = 7.0,
    workspace: Optional[Step5Bf16MoeWorkspace] = None,
    out: Optional[torch.Tensor] = None,
    tactic: Optional[tuple[str, int, bool]] = None,
    use_pdl: bool,
) -> torch.Tensor:
    """Run Step-5 clamped BF16 MoE in pure SM103 CuTe DSL.

    Args:
        x: `[T, H]` BF16 hidden states (`stride(1) == 1`, 16B-aligned rows).
        topk_ids: `[T, K]` int32 global expert ids (`-1` for inactive/padding slots).
        topk_weights: `[T, K]` float32 or bfloat16 routing weights (contiguous).
        w1: `[E_loc, H // 64, 2 * I_loc, 64]` BF16 BlockMajorK row-shuffled FC1 weights.
        w2: `[E_loc, I_loc // 64, H, 64]` BF16 BlockMajorK row-shuffled FC2 weights.
        local_start: First global expert id owned by this rank (`0` for TP4, `ep_rank * 88` for DEP4).
        swiglu_limit: Post-SiLU SwiGLU clamp limit (`7.0` for Step-5; `<= 0.0` disables clamping).
        workspace: Optional pre-allocated `Step5Bf16MoeWorkspace` (required for CUDA Graph capture).
        out: Optional `[T, H]` BF16 output tensor.
        tactic: Optional `(path, n_max, evict_first_weights)` override (`path in ("decode", "general")`).
        use_pdl: PDL setting fixed at model load.

    Returns:
        `[T, H]` BF16 finalized MoE output (partial sum for this rank's local experts).
    """
    m, hidden = x.shape
    m2, top_k = topk_ids.shape
    assert m == m2 and tuple(topk_weights.shape) == (m, top_k)
    e_loc, hb, two_i, kb = w1.shape
    inter = two_i // 2
    assert kb == KB and hb * kb == hidden
    assert tuple(w2.shape) == (e_loc, inter // KB, hidden, KB)
    assert x.dtype == torch.bfloat16 and w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
    assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    assert topk_weights.dtype in (torch.float32, torch.bfloat16) and topk_weights.is_contiguous()
    assert x.stride(1) == 1 and (x.stride(0) * 2) % 16 == 0 and x.data_ptr() % 16 == 0

    dev = x.device
    if out is None:
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    if m == 0:
        return out

    if workspace is None:
        workspace = Step5Bf16MoeWorkspace(m, hidden, inter, top_k, e_loc, dev)
    assert workspace.max_tokens >= m and workspace.hidden == hidden and workspace.inter == inter

    if tactic is None:
        path, n_max, evict_first = default_tactic(m, e_loc, inter, top_k)
    else:
        path, n_max, evict_first = tactic
    if path == "decode" and m > DECODE_M_MAX:
        path = "general"

    pdl = use_pdl
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    grid_ctas = _grid_ctas(dev)

    w1_p = gmem_ptr(w1, cutlass.BFloat16, 128)
    w2_p = gmem_ptr(w2, cutlass.BFloat16, 128)

    if path == "decode":
        num_stages = _stages_for_decode(n_max, e_loc, top_k, dev)
        dec_args = (
            w1_p,
            w2_p,
            w2_p,
            Int64(x.data_ptr()),
            Int64(x.stride(0) * 2),
            Int64(topk_ids.data_ptr()),
            Int32(m),
            Int32(local_start),
            Int64(workspace.e2p.data_ptr()),
            Int64(workspace.h.data_ptr()),
            Int64(workspace.out_perm.data_ptr()),
            Int64(workspace.decode_state.data_ptr()),
            Int32(e_loc),
            grid_ctas,
            stream,
        )
        fn_dec = _get_or_compile_decode(
            hidden, inter, top_k, e_loc, n_max, num_stages, swiglu_limit, pdl, dec_args
        )
        fn_dec(*dec_args)
    else:
        prep_args = (
            Int64(topk_ids.data_ptr()),
            Int32(m),
            Int32(local_start),
            Int64(workspace.seg_e.data_ptr()),
            Int64(workspace.seg_r0.data_ptr()),
            Int64(workspace.seg_n.data_ptr()),
            Int64(workspace.p2t.data_ptr()),
            Int64(workspace.e2p.data_ptr()),
            Int64(workspace.nseg.data_ptr()),
            Int64(workspace.pool.data_ptr()),
            Int64(workspace.cnt.data_ptr()),
            stream,
        )
        fn_prep = _get_or_compile_prep(e_loc, top_k, n_max, pdl, prep_args)
        fn_prep(*prep_args)

        num_stages = _stages_for_general(n_max, dev)
        gen_args = (
            w1_p,
            w2_p,
            w2_p,
            Int64(x.data_ptr()),
            Int64(x.stride(0) * 2),
            Int64(workspace.seg_e.data_ptr()),
            Int64(workspace.seg_r0.data_ptr()),
            Int64(workspace.seg_n.data_ptr()),
            Int64(workspace.p2t.data_ptr()),
            Int64(workspace.nseg.data_ptr()),
            Int64(workspace.pool.data_ptr()),
            Int64(workspace.cnt.data_ptr()),
            Int64(workspace.h.data_ptr()),
            Int64(workspace.out_perm.data_ptr()),
            Int32(e_loc),
            grid_ctas,
            stream,
        )
        fn_gen = _get_or_compile_general(
            hidden, inter, n_max, num_stages, swiglu_limit, evict_first, pdl, gen_args
        )
        fn_gen(*gen_args)

    return step5_bf16_moe_finalize(
        workspace.out_perm, workspace.e2p, topk_weights, out, use_pdl=pdl
    )


def step5_bf16_moe_finalize(
    out_perm: torch.Tensor,
    e2p: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    use_pdl: bool,
) -> torch.Tensor:
    """Sum local BF16 FC2 rows in top-k order, ignoring non-local slots marked by negative indices."""
    m, top_k = topk_weights.shape
    hidden = out_perm.shape[1]
    if out is None:
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=out_perm.device)
    pdl = use_pdl
    stream = cuda_drv.CUstream(torch.cuda.current_stream(out_perm.device).cuda_stream)
    # Finalize: use finer CTAs per token for small T to spread across SMs
    fin_threads = 32 if m <= 16 else 128
    weights_bf16 = topk_weights.dtype == torch.bfloat16
    fin_args = (
        Int64(out_perm.data_ptr()),
        Int64(e2p.data_ptr()),
        Int64(topk_weights.data_ptr()),
        Int64(out.data_ptr()),
        Int32(m),
        stream,
    )
    fn_fin = _get_or_compile_finalize(hidden, top_k, weights_bf16, fin_threads, pdl, fin_args)
    fn_fin(*fin_args)
    return out


def step5_nvfp4_lowm_moe(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    expert_offset: int,
    pdl: bool,
) -> torch.Tensor:
    """Run Step-5's pre-routed tile-8 NVFP4 experts and combine this rank's local rows."""
    m, top_k = ids.shape
    local, hidden, packed_inter = w2.shape
    device = xq.device
    sms = max(1, torch.cuda.get_device_properties(device).multi_processor_count - sm_reserve())
    # Each touched expert takes one tile and each additional tile requires eight more routes.
    routes = m * top_k
    touched = min(local, routes)
    tiles = touched + (routes - touched) // 8
    e2p = torch.empty_like(ids)
    p2t = ids.new_empty((tiles * 8,))
    batch = ids.new_empty((tiles,))
    limit = ids.new_empty((tiles,))
    count = ids.new_empty((1,))
    torch.ops.trtllm.sm103_build_tile8_tables(
        ids, expert_offset, local, e2p, p2t, batch, limit, count, pdl
    )

    fc1_g2, fc1_global, fc2_global, clamp = scales
    h = torch.empty((tiles * 8, packed_inter), dtype=torch.uint8, device=device)
    hsf = torch.empty(tiles * packed_inter, dtype=torch.uint8, device=device)
    torch.ops.trtllm.sm103_lowm_moe_fc1(
        xq.view(torch.uint8),
        xsf.view(torch.uint8).view(m, hidden // 16),
        p2t,
        batch,
        limit,
        count,
        tiles,
        w1.view(torch.uint8),
        s1.view(torch.uint8),
        fc1_g2,
        fc1_global,
        clamp,
        h,
        hsf,
        False,
        min(sms, tiles * (packed_inter // 32)),
        3,
        pdl,
        max(0, hidden // 512 - 3),
    )
    # FC2 variant 1 uses two CTAs per SM, variant 0 uses three.
    pipelined = local == 44 and m == 4
    grid = min(sms * (2 if pipelined else 3), tiles * (hidden // 128))
    out = torch.empty((tiles * 8, hidden), dtype=torch.bfloat16, device=device)
    torch.ops.trtllm.sm103_lowm_moe_fc2(
        h,
        hsf,
        w2.view(torch.uint8),
        s2.view(torch.uint8),
        fc2_global,
        batch,
        limit,
        count,
        tiles,
        out,
        int(pipelined),
        grid,
        pdl,
        0,
        False,
    )
    return step5_bf16_moe_finalize(out, e2p, weights, use_pdl=pdl)
