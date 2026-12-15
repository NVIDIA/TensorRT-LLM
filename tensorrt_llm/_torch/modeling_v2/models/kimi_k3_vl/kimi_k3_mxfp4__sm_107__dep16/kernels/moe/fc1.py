# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from FlashInfer (05ebb2d79)
# flashinfer/fused_moe/cute_dsl/blackwell/blockscaled_swapab_grouped_gemm.py, Apache-2.0.
"""Kimi K3 decode MoE FC1 (SM107): gathered MXFP8 rows x MXFP4 gate_up weights, SiTU-GLU, MXFP8 output.

Swap-AB block-scaled grouped GEMM: the MMA M operand is a 128-row tile of the expert's gate_up weights (TMA), the N
operand is up to two consecutive ``tile_n``-row token tiles (tile_n 8 / 16 / 32) of the same expert, gathered from the
received activations by cp.async warps (row ``permuted_idx_to_expanded_idx[p] // 16``). SM107 ``kind::mxf8f6f4`` with
K = 64 per instruction, reading the E2M1 weights from their packed shared-memory image.

The weights are read in place in the TRTLLM-Gen W4A8_MXFP4_MXFP8 layout: rows [up; gate] interleaved per row pair,
then permuted in 32-row blocks (physical row p of a block holds interleaved row 4 * (p % 8) + p // 8); the scales
follow the same row order in the 128x4 scale-factor atom the MMA consumes. In weight tile t, TMEM lane 32 * w + L
therefore holds intermediate channel 64 * t + 16 * w + 2 * (L % 8) + L // 16, as the up row when bit 3 of L is clear
and as the gate row otherwise (its partner is lane L ^ 8). An MXFP8 output group of 32 channels spans warps 2h and
2h + 1.

Work items are (token tiles, weight tile), weight tile fastest, dealt evenly over a persistent grid in token-tile
order, so a token tile's 48 weight tiles finish close together. Each output row depends only on its own activation row
(no cross-row reduction), so results are independent of the permutation and the tile composition.

Epilogue numerics: SiTU-GLU in fp32, act = (gate_cap * tanh(g / gate_cap) * sigmoid(g)) * (linear_cap *
tanh(u / linear_cap)), with tanh and sigmoid to about 2^-22 relative; per 32 channels the UE8M0 scale is
2^ceil(log2(amax / 448)) (byte 0 when amax is 0), and the elements are scaled by its exact inverse and rounded to E4M3
(RN, saturating). Rows past the tile's ``tile_idx_to_mn_limit`` are not written.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
import torch
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import T, dsl_user_op

from ....ops.common.sm107_launch import USE_PDL

HIDDEN = 3584
INTER = 3072
TOP_K = 16
SF_VEC = 32
W_ROWS = 2 * INTER
M_TILE = 128
NUM_M_TILES = W_ROWS // M_TILE
SMEM_ARCH = "sm_107"
# Above this the L1 carveout drops to a few KB and the cp.async row gather slows down sharply.
SMEM_BUDGET = 227 * 1024


@dsl_user_op
def _f32_bits(x, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bits_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# tanh(y) = y * (1 + y^2 * P(y^2)) for |y| < 0.6 (least-squares fit, 1e-7 relative in fp32).
_TANH_POLY = (
    -0.3333333134651184,
    0.13333244621753693,
    -0.053952112793922424,
    0.021732505410909653,
    -0.008262349292635918,
    0.0022267044987529516,
)
_LOG2E = 1.4426950408889634


def _tanh(y):
    """Branch-free tanh with about 2^-22 relative error: the polynomial below |y| = 0.6, 1 - 2 / (e^(2|y|) + 1)
    above, so neither side cancels."""
    ay = cute.arch.fmax(y, -y)
    big = cutlass.Float32(1.0) - cutlass.Float32(2.0) * _rcp(
        _ex2(ay * (2.0 * _LOG2E)) + cutlass.Float32(1.0)
    )
    big = cutlass.select_(y < cutlass.Float32(0.0), -big, big)
    y2 = y * y
    poly = cutlass.Float32(_TANH_POLY[-1])
    for c in reversed(_TANH_POLY[:-1]):
        poly = poly * y2 + cutlass.Float32(c)
    small = y + y * (y2 * poly)
    return cutlass.select_(ay < cutlass.Float32(0.6), small, big)


def _sigmoid(x):
    return _rcp(cutlass.Float32(1.0) + _ex2(x * (-_LOG2E)))


@dsl_user_op
def _e4m3x2(hi, lo, *, loc=None, ip=None):
    """Two fp32 -> E4M3 codes (round to nearest even, saturating), packed as (hi << 8) | lo in an Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 h;\ncvt.rn.satfinite.e4m3x2.f32 h, $1, $2;\ncvt.u32.u16 $0, h;\n}",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tma_store_2d(tma_atom, smem_src, c0, c1, *, loc=None, ip=None):
    """One ``cp.async.bulk.tensor.2d`` store of the atom's box from shared address ``smem_src`` to global
    coordinates (``c0``, ``c1``), tracked by the issuing thread's bulk async-group."""
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(tma_atom._trait.value, loc=loc, ip=ip)
    desc_ptr_ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64
    )
    desc = (
        _cute_nvgpu_ir.get_tma_desc_addr(desc_ptr_ty, exec_atom, loc=loc, ip=ip)
        .toint()
        .ir_value(loc=loc, ip=ip)
    )
    llvm.inline_asm(
        None,
        [desc] + [cutlass.Int32(v).ir_value(loc=loc, ip=ip) for v in (smem_src, c0, c1)],
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {$2, $3}], [$1];",
        "l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4(addr, w, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(w).ir_value(loc=loc, ip=ip)] * 4,
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tmem_load_16x256b(addrs, *, loc=None, ip=None):
    """One tcgen05.ld.16x256b.x1 per TMEM address, then tcgen05.wait::ld. For each address, thread T
    receives lane T // 4 (values 0, 1) and lane T // 4 + 8 (values 2, 3), both at columns 2 * (T % 4) and
    2 * (T % 4) + 1."""
    n = len(addrs)
    asm = []
    for k in range(n):
        regs = ", ".join(f"${4 * k + r}" for r in range(4))
        asm.append(f"tcgen05.ld.sync.aligned.16x256b.x1.b32 {{{regs}}}, [${4 * n + k}];")
    asm.append("tcgen05.wait::ld.sync.aligned;")
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * (4 * n)),
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip) for a in addrs],
        "\n".join(asm),
        ",".join(["=f"] * (4 * n) + ["r"] * n),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [k], loc=loc, ip=ip)) for k in range(4 * n)
    ]


@dsl_user_op
def _tcgen05_fence(kind: str, *, loc=None, ip=None):
    """``tcgen05.fence::before_thread_sync`` / ``after_thread_sync`` around the TMEM accumulator handoff."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{kind}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    """Named barrier for warps that meet at different instruction sites (non-aligned form)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(barrier_id).ir_value(loc=loc, ip=ip),
            cutlass.Int32(num_threads).ir_value(loc=loc, ip=ip),
        ],
        "barrier.sync $0, $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dataclass(frozen=True)
class _UnalignedBarrier:
    barrier_id: int
    num_threads: int

    def arrive_and_wait(self):
        _bar_sync(self.barrier_id, self.num_threads)

    def wait_unaligned(self):
        _bar_sync(self.barrier_id, self.num_threads)


@dataclass(frozen=True)
class _CpAsyncUmmaPipeline(pipeline.PipelineAsync):
    """cp.async producer warp(s) -> tcgen05 MMA consumer: each producer thread arrives (noinc) on the full barrier
    when its copies have landed; the MMA releases a stage with tcgen05.commit."""

    cta_group: tcgen05.CtaGroup

    @staticmethod
    def create(num_stages: int, num_producer_threads: int, barrier_storage: cute.Pointer):
        full = pipeline.MbarrierArray(
            barrier_storage=barrier_storage,
            num_stages=num_stages,
            agent=(
                pipeline.PipelineOp.AsyncLoad,
                pipeline.CooperativeGroup(pipeline.Agent.Thread, num_producer_threads),
            ),
        )
        empty = pipeline.MbarrierArray(
            barrier_storage=barrier_storage + num_stages,
            num_stages=num_stages,
            agent=(
                pipeline.PipelineOp.TCGen05Mma,
                pipeline.CooperativeGroup(pipeline.Agent.Thread),
            ),
        )
        return _CpAsyncUmmaPipeline(full, empty, num_stages, None, None, tcgen05.CtaGroup.ONE)

    def consumer_release(self, state: pipeline.PipelineState):
        self.sync_object_empty.arrive(state.index, self.consumer_mask, self.cta_group)


class K3MoeFc1Kernel:
    """Persistent warp-specialized FC1. Warps: epilogue 0-3, MMA 4, weight TMA 5, scheduler 6, row gather 7 ..
    (1, 2 or 4 warps). An item multiplies one 128-row weight tile with up to two consecutive token tiles of the
    same expert (MMA N = 2 * n_tile), so a weight tile streams once per pair of token tiles."""

    def __init__(
        self,
        n_tile: int,
        gate_cap: float,
        linear_cap: float,
        use_pdl: bool,
        max_ab_stages: int = 16,
        num_acc_stages: int = 2,
        num_tile_stages: int = 6,
        num_stored_stages: int = 4,
        lamport: bool = False,
        rearm_prev: bool = False,
    ):
        if n_tile not in (8, 16, 32):
            raise ValueError(f"n_tile must be 8, 16 or 32, got {n_tile}")
        self.n_tile = n_tile
        self.n_mma = 2 * n_tile
        # Scale-factor blocks (of 32 K) per mainloop stage.
        self.k_blocks = 16 if self.n_mma == 16 else 8
        self.gate_cap = float(gate_cap)
        self.linear_cap = float(linear_cap)
        self.use_pdl = use_pdl
        # lamport: act / act_sf are FC1 -> FC2 slots armed with 0x80 / 0xFF. Each item's act tile is staged in token
        # order and written by TMA store, so every 16 B chunk lands whole for FC2's TMA check of element 0 of each
        # chunk; the padding rows of an expert's last token tile are stored as zeros (a TMA box covers the whole tile)
        # and their scale bytes as 0.
        self.lamport = lamport
        # rearm_prev: before their first accumulator the epilogue warps store the sentinel over the rows the previous
        # MoE layer's FC2 used in that layer's slot pair.
        self.rearm_prev = rearm_prev
        self.act_tma_store = lamport
        self.act16 = lamport
        self.store_stages = 2 if lamport else 0
        # The Lamport build releases its PDL dependent at the scheduler's start.
        self.early_trigger = lamport
        # Staging: the TMA store keeps store_stages item tiles (n_mma rows x 64 B, token order).
        self.stage16_bytes = self.store_stages * self.n_mma * 64 if lamport else 16
        self.info_fields = 5
        self.max_ab_stages = max_ab_stages
        self.num_acc_stage = num_acc_stages
        self.num_tile_stage = num_tile_stages
        self.num_stored_stage = num_stored_stages
        self.sf_vec_size = SF_VEC
        self.acc_dtype = cutlass.Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)

        self.num_gather_warps = {16: 1, 32: 2, 64: 4}[self.n_mma]
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.gather_warp_id = 7
        self.threads_per_warp = 32
        self.threads_per_cta = 32 * (self.gather_warp_id + self.num_gather_warps)
        self.num_epilog_threads = 32 * len(self.epilog_warp_id)
        # Tile-info consumers: every warp but the scheduler.
        self.num_info_consumers = self.threads_per_cta - 32

        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.threads_per_cta
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.num_epilog_threads
        )
        self.tmem_alloc_barrier = _UnalignedBarrier(
            barrier_id=3, num_threads=32 * (1 + len(self.epilog_warp_id))
        )
        self.smem_capacity = min(utils.get_smem_capacity_in_bytes(SMEM_ARCH), SMEM_BUDGET)

    def _setup_attributes(self):
        self.mma_inst_shape_mn = (M_TILE, self.n_mma)
        # The row operand's scale factors keep the 128-row SF atom the S2T copy expects; rows [0, n_mma) are filled.
        self.mma_inst_shape_mn_sfb = (M_TILE, 128)
        tiled_mma = self._make_tiled_mma(self.mma_inst_shape_mn)
        tiled_mma_sfb = self._make_tiled_mma(self.mma_inst_shape_mn_sfb)
        self.mma_tiler = (M_TILE, self.n_mma, SF_VEC * self.k_blocks)
        self.mma_tiler_sfb = (M_TILE, 128, self.mma_tiler[2])
        self.k_stage = self.mma_tiler[2]
        self.num_k_tiles = HIDDEN // self.k_stage
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )

        a_one = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, 1)
        b_one = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, 1)
        sfa_one = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb_one = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_sfb, self.mma_tiler_sfb, self.sf_vec_size, 1
        )
        buffer_bytes = (
            cute.size_in_bytes(cutlass.Float4E2M1FN, a_one),
            cute.size_in_bytes(cutlass.Float8E4M3FN, b_one),
            cute.size_in_bytes(cutlass.Float8E8M0FNU, sfa_one),
            cute.size_in_bytes(cutlass.Float8E8M0FNU, sfb_one),
        )
        stage_bytes = sum(buffer_bytes)
        # Barriers, the tile-info and row rings, the amax exchange, 1 KB alignment of the four stage buffers, slack.
        reserved = (
            2048
            + (self.info_fields + self.n_mma) * 4 * self.num_tile_stage
            + 2 * 4 * self.n_mma * 4
            + self.stage16_bytes
            + 4 * 1024
            + 2048
        )
        self.num_ab_stage = min((self.smem_capacity - reserved) // stage_bytes, self.max_ab_stages)
        if self.num_ab_stage < 2:
            raise ValueError("not enough shared memory for two mainloop stages")

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_sfb, self.mma_tiler_sfb, self.sf_vec_size, self.num_ab_stage
        )

        sfa_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
        )
        sfb_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma_sfb,
            self.mma_tiler_sfb,
            self.sf_vec_size,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
        )
        # TMEM addresses carry the column in the low 16 bits; each SF region starts on a 16-column boundary.
        self.num_sfa_tmem_cols = cute.round_up(
            cute.cosize(cute.recast_layout(32, 8, sfa_tmem_layout)) & 0xFFFF, 16
        )
        self.num_sfb_tmem_cols = cute.round_up(
            cute.cosize(cute.recast_layout(32, 8, sfb_tmem_layout)) & 0xFFFF, 16
        )
        self.num_acc_tmem_cols = self.n_mma * self.num_acc_stage
        total = self.num_acc_tmem_cols + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        alloc = 32
        while alloc < total:
            alloc *= 2
        self.num_tmem_alloc_cols = alloc

    def _make_tiled_mma(self, inst_shape_mn: Tuple[int, int]):
        return sm107_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            self.sf_vec_size,
            self.cta_group,
            (*inst_shape_mn, 64),
        )

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        w_sf_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        x_sf_ptr: cute.Pointer,
        act_ptr: cute.Pointer,
        act_sf_ptr: cute.Pointer,
        p2e_ptr: cute.Pointer,
        t2e_ptr: cute.Pointer,
        t2l_ptr: cute.Pointer,
        ntiles_ptr: cute.Pointer,
        rearm_act_ptr: Optional[cute.Pointer],
        rearm_sf_ptr: Optional[cute.Pointer],
        rearm_bound_ptr: Optional[cute.Pointer],
        num_experts: cutlass.Int32,
        num_rows: cutlass.Int32,
        num_permuted: cutlass.Int32,
        num_tiles_cap: cutlass.Int32,
        num_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self._setup_attributes()
        # Weights [E, 2I, H/2] bytes as E2M1 (2I, H, E), K-major.
        a = cute.make_tensor(
            w_ptr,
            cute.make_layout((W_ROWS, HIDDEN, num_experts), stride=(HIDDEN, 1, W_ROWS * HIDDEN)),
        )
        sfa = cute.make_tensor(
            w_sf_ptr,
            blockscaled_utils.tile_atom_to_shape_SF(
                (W_ROWS, HIDDEN, num_experts), self.sf_vec_size
            ),
        )
        x = cute.make_tensor(x_ptr, cute.make_layout((num_rows, HIDDEN), stride=(HIDDEN, 1)))
        x_sf = cute.make_tensor(
            x_sf_ptr, cute.make_layout((num_rows, HIDDEN // SF_VEC), stride=(HIDDEN // SF_VEC, 1))
        )
        act = cute.make_tensor(act_ptr, cute.make_layout((num_permuted, INTER), stride=(INTER, 1)))
        act_sf = cute.make_tensor(
            act_sf_ptr,
            cute.make_layout((num_permuted, INTER // SF_VEC), stride=(INTER // SF_VEC, 1)),
        )
        p2e = cute.make_tensor(p2e_ptr, cute.make_layout((num_permuted,)))
        t2e = cute.make_tensor(t2e_ptr, cute.make_layout((num_tiles_cap,)))
        t2l = cute.make_tensor(t2l_ptr, cute.make_layout((num_tiles_cap,)))
        ntiles = cute.make_tensor(ntiles_ptr, cute.make_layout((1,)))
        rearm_act = rearm_sf = rearm_bound = None
        if cutlass.const_expr(self.rearm_prev):
            rearm_act = cute.make_tensor(rearm_act_ptr, cute.make_layout((1,)))
            rearm_sf = cute.make_tensor(rearm_sf_ptr, cute.make_layout((1,)))
            rearm_bound = cute.make_tensor(rearm_bound_ptr, cute.make_layout((1,)))

        tiled_mma = self._make_tiled_mma(self.mma_inst_shape_mn)
        tiled_mma_sfb = self._make_tiled_mma(self.mma_inst_shape_mn_sfb)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.num_tma_load_bytes = cute.size_in_bytes(
            cutlass.Float4E2M1FN, a_smem_layout
        ) + cute.size_in_bytes(cutlass.Float8E8M0FNU, sfa_smem_layout)
        tma_atom_act = None
        if cutlass.const_expr(self.act_tma_store):
            # One token tile's 64 channels of a weight tile: a (64 B x n_tile rows) box of act viewed (channel, row).
            tma_atom_act, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                cute.make_tensor(
                    act_ptr, cute.make_layout((INTER, num_permuted), stride=(1, INTER))
                ),
                cute.make_layout((64, self.n_tile), stride=(1, 64)),
                (64, self.n_tile),
            )

        @cute.struct
        class SharedStorage:
            info: cute.struct.MemRange[cutlass.Int32, self.info_fields * self.num_tile_stage]
            rows: cute.struct.MemRange[cutlass.Int32, self.n_mma * self.num_tile_stage]
            amax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2 * 4 * self.n_mma], 16]
            stage16: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint16, self.stage16_bytes // 2],
                128 if self.act_tma_store else 16,
            ]
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            info_mbar: cute.struct.MemRange[cutlass.Int64, self.num_tile_stage * 2]
            stored_mbar: cute.struct.MemRange[cutlass.Int64, self.num_stored_stage * 2]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float4E2M1FN, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E8M0FNU, cute.cosize(self.sfa_smem_layout_staged)
                ],
                1024,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E8M0FNU, cute.cosize(self.sfb_smem_layout_staged)
                ],
                1024,
            ]

        self.shared_storage = SharedStorage
        smem_bytes = self.shared_storage.size_in_bytes()

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_act,
            x,
            x_sf,
            act,
            act_sf,
            p2e,
            t2e,
            t2l,
            ntiles,
            rearm_act,
            rearm_sf,
            rearm_bound,
            num_ctas,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _rearm_prev(self, mRearmAct, mRearmSf, mRearmBound, tidx, bidx, num_ctas):
        """Epilogue warps of every CTA share the 16 B pieces of the previous slot pair's used rows. The kernel's grid
        wait orders them after the previous layer's FC2 (its reads and its rows word)."""
        rows = mRearmBound[0]
        first = bidx * self.num_epilog_threads + tidx
        stride = num_ctas * self.num_epilog_threads
        for base, pieces, word in (
            (mRearmAct.iterator.toint(), rows * (INTER // 16), cutlass.Int32(-0x7F7F7F80)),
            (mRearmSf.iterator.toint(), rows * (INTER // SF_VEC // 16), cutlass.Int32(-1)),
        ):
            rounds = (pieces - first + stride - 1) // stride
            for r in cutlass.range(0, rounds, 1, unroll=1):
                _st_v4(base + cutlass.Int64(first + r * stride) * 16, word)

    def _s2t_copy_and_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), cutlass.Float8E8M0FNU
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_act: Optional[cute.CopyAtom],
        mX: cute.Tensor,
        mXsf: cute.Tensor,
        mAct: cute.Tensor,
        mActSf: cute.Tensor,
        mP2e: cute.Tensor,
        mT2e: cute.Tensor,
        mT2l: cute.Tensor,
        mNumTiles: cute.Tensor,
        mRearmAct: Optional[cute.Tensor],
        mRearmSf: Optional[cute.Tensor],
        mRearmBound: Optional[cute.Tensor],
        num_ctas: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n_tile = self.n_tile
        n_mma = self.n_mma

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        b_pipeline = _CpAsyncUmmaPipeline.create(
            self.num_ab_stage,
            self.threads_per_warp * self.num_gather_warps,
            storage.b_mbar.data_ptr(),
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_epilog_threads
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.info_mbar.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_info_consumers
            ),
        )

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
        )
        tmem.allocate(self.num_tmem_alloc_cols)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        nf = self.info_fields
        sInfo = storage.info.get_tensor(cute.make_layout((nf, self.num_tile_stage), stride=(1, nf)))
        sRows = storage.rows.get_tensor(
            cute.make_layout((n_mma, self.num_tile_stage), stride=(1, n_mma))
        )
        sAmax = storage.amax.get_tensor(
            cute.make_layout((n_mma, 4, 2), stride=(1, n_mma, 4 * n_mma))
        )
        sStage16 = None
        if cutlass.const_expr(self.act_tma_store):
            # (uint16 of the chunk, token row, epilogue warp, stage): a stage is an item tile in token order, 64 B
            # per row, the TMA store's box layout.
            sStage16 = storage.stage16.get_tensor(
                cute.make_layout((8, n_mma, 4, self.store_stages), stride=(1, 32, 8, 32 * n_mma))
            )

        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Every read of a predecessor's output and every global write comes after this wait.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        self.cta_sync_barrier.arrive_and_wait()

        # Scheduler warp. The tiles of one expert pair up from its first tile: tile t leads an item when it is an even
        # number of tiles past the expert's first tile, and the item also covers tile t + 1 when that tile belongs to
        # the same expert. Leading tiles are numbered in tile order; the r-th one owns work items r * 48 .. r * 48 + 47
        # (weight tile fastest) and CTA c takes the items equal to c modulo the grid, so every CTA gets the same
        # number of items whatever the routing. The ring carries (weight tile, token tile, expert, row limit, valid)
        # and the source row of each of the n_mma token rows (-1 at or past the row limit). The row limit is the
        # tile_idx_to_mn_limit of the item's last tile, clipped to that tile's end.
        if warp_idx == self.sched_warp_id:
            # The dependent (FC2) may start once the plan it also reads is complete.
            if cutlass.const_expr(self.use_pdl and self.early_trigger):
                cute.arch.griddepcontrol_launch_dependents()
            info_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_tile_stage
            )
            lane = tidx & 31
            lanes_below = cutlass.Int32(cute.arch.lanemask_lt())
            lanes_upto = cutlass.Int32(cute.arch.lanemask_le())
            num_rows = mX.shape[0]
            last_prow = mP2e.shape[0] - 1
            n_lane_rows = (n_mma + 31) // 32
            expanded = cute.make_rmem_tensor((n_lane_rows,), cutlass.Int32)
            num_tiles = mNumTiles[0]
            num_leads = cutlass.Int32(0)
            prev_expert = cutlass.Int32(-1)
            prev_run_start = cutlass.Int32(0)
            for step in cutlass.range((num_tiles + 31) // 32, unroll=1):
                tile = step * 32 + lane
                in_range = tile < num_tiles
                expert = mT2e[cutlass.min(tile, num_tiles - 1)]
                next_expert = mT2e[cutlass.min(tile + 1, num_tiles - 1)]
                limit = mT2l[cutlass.min(tile, num_tiles - 1)]
                next_limit = mT2l[cutlass.min(tile + 1, num_tiles - 1)]
                expert_before = cutlass.select_(
                    lane == 0, prev_expert, cute.arch.shuffle_sync_up(expert, 1)
                )
                starts = (
                    cute.arch.vote_ballot_sync(in_range & (expert_before != expert)) & lanes_upto
                )
                run_start = cutlass.select_(
                    starts != 0,
                    step * 32 + 31 - cutlass.Int32(cute.arch.clz(starts)),
                    prev_run_start,
                )
                leads = in_range & (((tile - run_start) & 1) == 0)
                pairs = (tile + 1 < num_tiles) & (next_expert == expert)
                item_limit = cutlass.select_(
                    pairs,
                    cutlass.min(next_limit, (tile + 2) * n_tile),
                    cutlass.min(limit, (tile + 1) * n_tile),
                )
                lead_mask = cute.arch.vote_ballot_sync(leads)
                first_item = (num_leads + cute.arch.popc(lead_mask & lanes_below)) * NUM_M_TILES
                m_first = bidx - (first_item - (first_item // num_ctas) * num_ctas)
                m_first = m_first + cutlass.select_(m_first < 0, num_ctas, cutlass.Int32(0))
                pending = cute.arch.vote_ballot_sync(leads & (m_first < NUM_M_TILES))
                while pending != 0:
                    src = cute.arch.popc((pending & (0 - pending)) - 1)
                    pending = pending & (pending - 1)
                    item_tile = cute.arch.shuffle_sync(tile, src)
                    m_tile = cute.arch.shuffle_sync(m_first, src)
                    item_expert = cute.arch.shuffle_sync(expert, src)
                    row_base = item_tile * n_tile
                    row_limit = cute.arch.shuffle_sync(item_limit, src)
                    for r in cutlass.range_constexpr(n_lane_rows):
                        expanded[r] = mP2e[cutlass.min(row_base + r * 32 + lane, last_prow)]
                    while m_tile < NUM_M_TILES:
                        info_pipeline.producer_acquire(info_state)
                        sInfo[(0, info_state.index)] = m_tile
                        sInfo[(1, info_state.index)] = item_tile
                        sInfo[(2, info_state.index)] = item_expert
                        sInfo[(3, info_state.index)] = row_limit
                        sInfo[(4, info_state.index)] = cutlass.Int32(1)
                        for r in cutlass.range_constexpr(n_lane_rows):
                            row = r * 32 + lane
                            if row < n_mma:
                                src_row = expanded[r] // TOP_K
                                ok = (
                                    (row_base + row < row_limit)
                                    & (expanded[r] >= 0)
                                    & (src_row < num_rows)
                                )
                                sRows[(row, info_state.index)] = cutlass.select_(
                                    ok, src_row, cutlass.Int32(-1)
                                )
                        info_pipeline.producer_commit(info_state)
                        info_state.advance()
                        m_tile = m_tile + num_ctas
                num_leads = num_leads + cute.arch.popc(lead_mask)
                prev_expert = cute.arch.shuffle_sync(expert, 31)
                prev_run_start = cute.arch.shuffle_sync(run_start, 31)
            info_pipeline.producer_acquire(info_state)
            sInfo[(4, info_state.index)] = cutlass.Int32(0)
            info_pipeline.producer_commit(info_state)
            info_state.advance()
            info_pipeline.producer_tail(info_state)

        if warp_idx == self.tma_warp_id:
            ab_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            info_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            info = cute.make_rmem_tensor((nf,), cutlass.Int32)
            info_pipeline.consumer_wait(info_state)
            for i in cutlass.range_constexpr(nf):
                info[i] = sInfo[(i, info_state.index)]
            info_pipeline.consumer_release(info_state)
            info_state.advance()
            k_first = cutlass.Int32(0)
            while info[4] == 1:
                tAgA_t = tAgA[(None, info[0], None, info[2])]
                tAgSFA_t = tAgSFA[(None, info[0], None, info[2])]
                for k_tile in cutlass.range(k_first, self.num_k_tiles, unroll=1):
                    ab_pipeline.producer_acquire(ab_state)
                    tma_bar = ab_pipeline.producer_get_barrier(ab_state)
                    cute.copy(
                        tma_atom_a,
                        tAgA_t[(None, k_tile)],
                        tAsA[(None, ab_state.index)],
                        tma_bar_ptr=tma_bar,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_t[(None, k_tile)],
                        tAsSFA[(None, ab_state.index)],
                        tma_bar_ptr=tma_bar,
                    )
                    ab_state.advance()
                info_pipeline.consumer_wait(info_state)
                for i in cutlass.range_constexpr(nf):
                    info[i] = sInfo[(i, info_state.index)]
                info_pipeline.consumer_release(info_state)
                info_state.advance()
            ab_pipeline.producer_tail(ab_state)

        if warp_idx >= self.gather_warp_id:
            gather_sub = warp_idx - self.gather_warp_id
            b_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            info_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            info = cute.make_rmem_tensor((nf,), cutlass.Int32)
            lane = tidx & 31
            # Logical smem byte of (row, k) in a stage of the SW128 K-major operand: kt * n_mma * 128 + row * 128 +
            # (k % 128), kt = k // 128; the swizzled sB iterator applies the 128 B XOR. SF atom byte of (row, k block):
            # kt * 512 + (row % 32) * 16 + (row // 32) * 4 + k block % 4.
            chunk = lane & 7
            row_in_pass = lane // 8
            # Passes of 4 rows are dealt round-robin over the gather warps; warp 0 also moves the scale bytes.
            n_pass = n_mma // 4 // self.num_gather_warps
            n_sf = (n_mma + 31) // 32
            n_kt = self.k_stage // 128
            b_bytes_per_stage = n_mma * self.k_stage
            sf_bytes_per_stage = 512 * n_kt
            b_atom_copy = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                cutlass.Float8E4M3FN,
                num_bits_per_copy=128,
            )
            sf_atom_copy = cute.make_copy_atom(
                cpasync.CopyG2SOp(), cutlass.Uint8, num_bits_per_copy=32
            )
            row_src = cute.make_rmem_tensor((n_pass,), cutlass.Int32)
            row_ok = cute.make_rmem_tensor((n_pass,), cutlass.Boolean)
            sf_src = cute.make_rmem_tensor((n_sf,), cutlass.Int32)
            sf_ok = cute.make_rmem_tensor((n_sf,), cutlass.Boolean)
            pred1 = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)

            info_pipeline.consumer_wait(info_state)
            for i in cutlass.range_constexpr(nf):
                info[i] = sInfo[(i, info_state.index)]
            for i in cutlass.range_constexpr(n_pass):
                src = sRows[
                    ((gather_sub + self.num_gather_warps * i) * 4 + row_in_pass, info_state.index)
                ]
                row_ok[i] = src >= 0
                row_src[i] = cutlass.max(src, cutlass.Int32(0))
            for q in cutlass.range_constexpr(n_sf):
                src = sRows[(cutlass.min(q * 32 + lane, n_mma - 1), info_state.index)]
                sf_ok[q] = (q * 32 + lane < n_mma) & (src >= 0)
                sf_src[q] = cutlass.max(src, cutlass.Int32(0))
            info_pipeline.consumer_release(info_state)
            info_state.advance()
            # cp.async with a false predicate still zero-fills its destination: padding rows become zeros.
            while info[4] == 1:
                for k_tile in cutlass.range(self.num_k_tiles, unroll=1):
                    b_pipeline.producer_acquire(b_state)
                    sB_stage = sB.iterator + b_state.index * b_bytes_per_stage
                    sSFB_stage = sSFB.iterator + b_state.index * sf_bytes_per_stage
                    k0 = k_tile * self.k_stage
                    for kt in cutlass.range_constexpr(n_kt):
                        for i in cutlass.range_constexpr(n_pass):
                            row = (gather_sub + self.num_gather_warps * i) * 4 + row_in_pass
                            dst_off = kt * n_mma * 128 + row * 128 + chunk * 16
                            src_off = cute.assume(
                                row_src[i] * HIDDEN + k0 + kt * 128 + chunk * 16, divby=16
                            )
                            g_b = cute.make_tensor(mX.iterator + src_off, cute.make_layout((16,)))
                            s_b = cute.make_tensor(sB_stage + dst_off, cute.make_layout((16,)))
                            pred1[0] = row_ok[i]
                            cute.copy_atom_call(b_atom_copy, g_b, s_b, pred=pred1)
                        if gather_sub == 0:
                            for q in cutlass.range_constexpr(n_sf):
                                sf_src_off = cute.assume(
                                    sf_src[q] * (HIDDEN // SF_VEC)
                                    + k_tile * self.k_blocks
                                    + kt * 4,
                                    divby=4,
                                )
                                g_sf = cute.make_tensor(
                                    mXsf.iterator + sf_src_off, cute.make_layout((4,))
                                )
                                s_sf = cute.make_tensor(
                                    cute.recast_ptr(
                                        sSFB_stage + kt * 512 + lane * 16 + q * 4,
                                        dtype=cutlass.Uint8,
                                    ),
                                    cute.make_layout((4,)),
                                )
                                pred1[0] = sf_ok[q]
                                cute.copy_atom_call(sf_atom_copy, g_sf, s_sf, pred=pred1)
                    b_pipeline.producer_commit(b_state)
                    b_state.advance()

                info_pipeline.consumer_wait(info_state)
                for i in cutlass.range_constexpr(nf):
                    info[i] = sInfo[(i, info_state.index)]
                for i in cutlass.range_constexpr(n_pass):
                    src = sRows[
                        (
                            (gather_sub + self.num_gather_warps * i) * 4 + row_in_pass,
                            info_state.index,
                        )
                    ]
                    row_ok[i] = src >= 0
                    row_src[i] = cutlass.max(src, cutlass.Int32(0))
                for q in cutlass.range_constexpr(n_sf):
                    src = sRows[(cutlass.min(q * 32 + lane, n_mma - 1), info_state.index)]
                    sf_ok[q] = (q * 32 + lane < n_mma) & (src >= 0)
                    sf_src[q] = cutlass.max(src, cutlass.Int32(0))
                info_pipeline.consumer_release(info_state)
                info_state.advance()
            b_pipeline.producer_tail(b_state)

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_tmem_cols, dtype=cutlass.Float8E8M0FNU
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_tmem_cols + self.num_sfa_tmem_cols,
                dtype=cutlass.Float8E8M0FNU,
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            # The MMA reads n_mma SF rows; the S2T copy fills the whole 128-row atom at the same base.
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB_full_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma_sfb,
                self.mma_tiler_sfb,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tCtSFB_full = cute.make_tensor(sfb_tmem_ptr, tCtSFB_full_layout)
            copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_copy_and_partition(sSFA, tCtSFA)
            copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_copy_and_partition(sSFB, tCtSFB_full)

            ab_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            b_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            info_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            info = cute.make_rmem_tensor((nf,), cutlass.Int32)
            info_pipeline.consumer_wait(info_state)
            for i in cutlass.range_constexpr(nf):
                info[i] = sInfo[(i, info_state.index)]
            info_pipeline.consumer_release(info_state)
            info_state.advance()
            num_kblocks = cute.size(tCrA, mode=[2])
            while info[4] == 1:
                acc_pipeline.producer_acquire(acc_state)
                _tcgen05_fence("after")
                tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(self.num_k_tiles, unroll=1):
                    ab_pipeline.consumer_wait(ab_state)
                    b_pipeline.consumer_wait(b_state)
                    # cp.async (generic proxy) writes -> tcgen05 (async proxy) reads.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.copy(
                        copy_s2t_sfa,
                        tCsSFA_s2t[(None, None, None, None, ab_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(
                        copy_s2t_sfb,
                        tCsSFB_s2t[(None, None, None, None, b_state.index)],
                        tCtSFB_s2t,
                    )
                    for kblock in cutlass.range_constexpr(num_kblocks):
                        sf_coord = (None, None, kblock)
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_coord].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kblock, ab_state.index)],
                            tCrB[(None, None, kblock, b_state.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_state)
                    ab_state.advance()
                    b_pipeline.consumer_release(b_state)
                    b_state.advance()
                acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
                info_pipeline.consumer_wait(info_state)
                for i in cutlass.range_constexpr(nf):
                    info[i] = sInfo[(i, info_state.index)]
                info_pipeline.consumer_release(info_state)
                info_state.advance()
            acc_pipeline.producer_tail(acc_state)

        # Epilogue warp w reads TMEM lanes 32 * w .. + 31 in 8-column chunks with two 16x256b loads (lane offsets 0
        # and 16), so each thread holds the up and gate rows of two adjacent channels at two adjacent columns.
        if warp_idx <= self.epilog_warp_id[-1]:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            if cutlass.const_expr(self.rearm_prev):
                self._rearm_prev(mRearmAct, mRearmSf, mRearmBound, tidx, bidx, num_ctas)
            if cutlass.const_expr(self.act_tma_store):
                if warp_idx == self.epilog_warp_id[0]:
                    cpasync.prefetch_descriptor(tma_atom_act)
            n_chunk = n_mma // 8
            mAct16 = cute.make_tensor(
                cute.recast_ptr(mAct.iterator, dtype=cutlass.Uint16),
                cute.make_layout((mAct.shape[0], INTER // 2), stride=(INTER // 2, 1)),
            )

            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            info_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            info = cute.make_rmem_tensor((nf,), cutlass.Int32)
            acc = cute.make_rmem_tensor((8 * n_chunk,), cutlass.Float32)
            act = cute.make_rmem_tensor((4 * n_chunk,), cutlass.Float32)
            amax = cute.make_rmem_tensor((2 * n_chunk,), cutlass.Float32)
            info_pipeline.consumer_wait(info_state)
            for i in cutlass.range_constexpr(nf):
                info[i] = sInfo[(i, info_state.index)]
            info_pipeline.consumer_release(info_state)
            info_state.advance()

            quad = tidx // self.threads_per_warp
            lane = tidx & 31
            col_in_chunk = 2 * (lane & 3)
            # Up lane 16 * b + lane // 4 (b = 0, 1) holds channel 16 * quad + 2 * (lane // 4) + b; the gate row of
            # the same channel is 8 lanes up.
            act16_col = 8 * quad + (lane >> 2)
            sf_group = quad >> 1
            partner = quad ^ 1
            stage_base = storage.stage16.data_ptr().toint()
            store_slot = cutlass.Int32(0)
            tmem_quad = tmem_ptr.toint() + ((32 * quad) << 16)
            gate_cap = cutlass.Float32(self.gate_cap)
            inv_gate_cap = cutlass.Float32(1.0 / self.gate_cap)
            linear_cap = cutlass.Float32(self.linear_cap)
            inv_linear_cap = cutlass.Float32(1.0 / self.linear_cap)
            parity = cutlass.Int32(0)

            while info[4] == 1:
                m_tile = info[0]
                row_base = info[1] * n_tile
                limit = info[3]
                num_valid = limit - row_base
                store_end = limit
                if cutlass.const_expr(self.act16):
                    store_end = (limit + n_tile - 1) // n_tile * n_tile

                acc_pipeline.consumer_wait(acc_state)
                _tcgen05_fence("after")
                tmem_stage = tmem_quad + acc_state.index * n_mma
                addrs = []
                for i in cutlass.range_constexpr(n_chunk):
                    for b in cutlass.range_constexpr(2):
                        addrs.append(tmem_stage + ((16 * b) << 16) + 8 * i)
                loaded = _tmem_load_16x256b(addrs)
                for k in cutlass.range_constexpr(8 * n_chunk):
                    acc[k] = loaded[k]
                _tcgen05_fence("before")
                acc_pipeline.consumer_release(acc_state)
                acc_state.advance()

                # act = (gate_cap * tanh(g / gate_cap) * sigmoid(g)) * (linear_cap * tanh(u / linear_cap)); chunks at
                # or past the last valid row are skipped (warp-uniform). The 32-channel amax of a column spans the 8
                # threads with the same lane % 4 and the partner warp (quad ^ 1).
                for i in cutlass.range_constexpr(n_chunk):
                    chunk_col = 8 * i
                    if chunk_col < num_valid:
                        for j in cutlass.range_constexpr(2):
                            for b in cutlass.range_constexpr(2):
                                g = acc[8 * i + 4 * b + 2 + j]
                                u = acc[8 * i + 4 * b + j]
                                gate = (gate_cap * _tanh(g * inv_gate_cap)) * _sigmoid(g)
                                act[4 * i + 2 * j + b] = gate * (
                                    linear_cap * _tanh(u * inv_linear_cap)
                                )
                        for j in cutlass.range_constexpr(2):
                            v0 = act[4 * i + 2 * j]
                            v1 = act[4 * i + 2 * j + 1]
                            amax[2 * i + j] = cute.arch.fmax(
                                cute.arch.fmax(v0, -v0), cute.arch.fmax(v1, -v1)
                            )
                        for sh in cutlass.range_constexpr(2, 5):
                            for j in cutlass.range_constexpr(2):
                                amax[2 * i + j] = cute.arch.fmax(
                                    amax[2 * i + j],
                                    cute.arch.shuffle_sync_bfly(amax[2 * i + j], 1 << sh),
                                )
                        for j in cutlass.range_constexpr(2):
                            sAmax[(chunk_col + col_in_chunk + j, quad, parity)] = amax[2 * i + j]
                if cutlass.const_expr(self.act_tma_store):
                    # The store issued store_stages items ago read the staging slot this item rewrites.
                    if quad == 0:
                        cute.arch.cp_async_bulk_wait_group(self.store_stages - 1, read=True)
                self.epilog_sync_barrier.arrive_and_wait()

                for i in cutlass.range_constexpr(n_chunk):
                    chunk_col = 8 * i
                    if chunk_col < num_valid:
                        for j in cutlass.range_constexpr(2):
                            col = chunk_col + col_in_chunk + j
                            prow = row_base + col
                            g_amax = cute.arch.fmax(amax[2 * i + j], sAmax[(col, partner, parity)])
                            # e = ceil(log2(g_amax / 448)), 448 = 1.75 * 2^8: one more than the binary exponent
                            # minus 8 when the mantissa exceeds 1.75.
                            bits = _f32_bits(g_amax) & cutlass.Int32(0x7FFFFFFF)
                            e = (bits >> 23) - 135
                            e = e + cutlass.select_(
                                (bits & cutlass.Int32(0x7FFFFF)) > cutlass.Int32(0x600000),
                                cutlass.Int32(1),
                                cutlass.Int32(0),
                            )
                            e = cutlass.max(cutlass.min(e, cutlass.Int32(126)), cutlass.Int32(-127))
                            sf_byte = cutlass.select_(bits == 0, cutlass.Int32(0), e + 127)
                            inv_scale = cutlass.select_(
                                bits == 0, cutlass.Float32(1.0), _bits_f32((127 - e) << 23)
                            )
                            codes = _e4m3x2(
                                act[4 * i + 2 * j + 1] * inv_scale, act[4 * i + 2 * j] * inv_scale
                            )
                            if cutlass.const_expr(self.lamport):
                                # E4M3 -0 is the slot sentinel: store +0 (the same value).
                                zero_signs = cutlass.select_(
                                    (codes & 0x7F) == 0, cutlass.Int32(0x80), cutlass.Int32(0)
                                ) | cutlass.select_(
                                    (codes & 0x7F00) == 0, cutlass.Int32(0x8000), cutlass.Int32(0)
                                )
                                codes = codes & (zero_signs ^ cutlass.Int32(-1))
                            if cutlass.const_expr(self.act_tma_store):
                                sStage16[(lane >> 2, col, quad, store_slot)] = cutlass.Uint16(
                                    cutlass.select_(prow < limit, codes, cutlass.Int32(0))
                                )
                                if prow < limit:
                                    if (quad & 1) == 0:
                                        mActSf[(prow, m_tile * 2 + sf_group)] = cutlass.Uint8(
                                            sf_byte
                                        )
                            elif prow < limit:
                                mAct16[(prow, m_tile * 32 + act16_col)] = cutlass.Uint16(codes)
                                if (quad & 1) == 0:
                                    mActSf[(prow, m_tile * 2 + sf_group)] = cutlass.Uint8(sf_byte)
                if cutlass.const_expr(self.act16):
                    # Padding rows of the expert's last token tile (limit .. store_end): zero act bytes (each row's
                    # chunk still written by one instruction) and scale byte 0, so a TMA box over the whole tile
                    # never meets a sentinel there.
                    if store_end > limit:
                        for i in cutlass.range_constexpr(n_chunk):
                            if (8 * i + 8 > num_valid) & (row_base + 8 * i < store_end):
                                for j in cutlass.range_constexpr(2):
                                    pad_row = row_base + 8 * i + col_in_chunk + j
                                    if pad_row >= limit:
                                        if cutlass.const_expr(self.act_tma_store):
                                            sStage16[
                                                (lane >> 2, pad_row - row_base, quad, store_slot)
                                            ] = cutlass.Uint16(0)
                                        else:
                                            mAct16[(pad_row, m_tile * 32 + act16_col)] = (
                                                cutlass.Uint16(0)
                                            )
                                        if (quad & 1) == 0:
                                            mActSf[(pad_row, m_tile * 2 + sf_group)] = (
                                                cutlass.Uint8(0)
                                            )
                if cutlass.const_expr(self.act_tma_store):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self.epilog_sync_barrier.arrive_and_wait()
                    if quad == 0:
                        if lane == 0:
                            src = stage_base + store_slot * (n_mma * 64)
                            _tma_store_2d(tma_atom_act, src, m_tile * 64, row_base)
                            if store_end > row_base + n_tile:
                                _tma_store_2d(
                                    tma_atom_act, src + n_tile * 64, m_tile * 64, row_base + n_tile
                                )
                            cute.arch.cp_async_bulk_commit_group()
                    store_slot = cutlass.select_(
                        store_slot + 1 == self.store_stages, cutlass.Int32(0), store_slot + 1
                    )
                parity = parity ^ 1

                info_pipeline.consumer_wait(info_state)
                for i in cutlass.range_constexpr(nf):
                    info[i] = sInfo[(i, info_state.index)]
                info_pipeline.consumer_release(info_state)
                info_state.advance()

            if cutlass.const_expr(self.act_tma_store):
                if quad == 0:
                    cute.arch.cp_async_bulk_wait_group(0)
            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


K3MoeFc1Kernel.kernel.set_name_prefix(
    K3MoeFc1Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _gmem_ptr(dtype, tensor: torch.Tensor, align: int):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def num_ctas_for(x: torch.Tensor, plan) -> int:
    """The persistent FC1 grid for this plan."""
    return min(_num_sms(x.device.index), plan.tile_idx_to_expert_idx.shape[0] * NUM_M_TILES)


def _launch_args(x, x_sf, weights, plan, act, act_sf, rearm_prev):
    num_experts = weights.w3_w1_weight.shape[0]
    num_tiles_cap = plan.tile_idx_to_expert_idx.shape[0]
    num_ctas = num_ctas_for(x, plan)
    rearm = (None, None, None)
    if rearm_prev is not None:
        prev_act, prev_sf, prev_rows = rearm_prev
        rearm = (
            _gmem_ptr(cutlass.Int32, prev_act, 16),
            _gmem_ptr(cutlass.Int32, prev_sf, 16),
            _gmem_ptr(cutlass.Int32, prev_rows, 4),
        )
    return (
        _gmem_ptr(cutlass.Float4E2M1FN, weights.w3_w1_weight, 128),
        _gmem_ptr(cutlass.Float8E8M0FNU, weights.w3_w1_weight_scale, 128),
        _gmem_ptr(cutlass.Float8E4M3FN, x, 16),
        _gmem_ptr(cutlass.Uint8, x_sf, 4),
        _gmem_ptr(cutlass.Uint8, act, 16),
        _gmem_ptr(cutlass.Uint8, act_sf, 16),
        _gmem_ptr(cutlass.Int32, plan.permuted_idx_to_expanded_idx, 4),
        _gmem_ptr(cutlass.Int32, plan.tile_idx_to_expert_idx, 4),
        _gmem_ptr(cutlass.Int32, plan.tile_idx_to_mn_limit, 4),
        _gmem_ptr(cutlass.Int32, plan.num_non_exiting_tiles, 4),
        *rearm,
        cutlass.Int32(num_experts),
        cutlass.Int32(x.shape[0]),
        cutlass.Int32(act.shape[0]),
        cutlass.Int32(num_tiles_cap),
        cutlass.Int32(num_ctas),
    )


_compiled = {}


def _check(x, x_sf, weights, plan, act, act_sf):
    rows = x.shape[0]
    p = plan.permuted_idx_to_expanded_idx.shape[0]
    if x.dtype != torch.float8_e4m3fn or tuple(x.shape) != (rows, HIDDEN) or not x.is_contiguous():
        raise ValueError(
            f"x must be contiguous float8_e4m3fn [R, {HIDDEN}], got {x.dtype} {tuple(x.shape)}"
        )
    if (
        x_sf.dtype != torch.uint8
        or tuple(x_sf.shape) != (rows, HIDDEN // SF_VEC)
        or not x_sf.is_contiguous()
    ):
        raise ValueError(
            f"x_sf must be contiguous uint8 [R, {HIDDEN // SF_VEC}], got {tuple(x_sf.shape)}"
        )
    if x.data_ptr() % 16 or x_sf.data_ptr() % 4:
        raise ValueError("x must be 16-byte and x_sf 4-byte aligned")
    w, w_sf = weights.w3_w1_weight, weights.w3_w1_weight_scale
    if (
        w.dtype != torch.uint8
        or tuple(w.shape[1:]) != (W_ROWS, HIDDEN // 2)
        or not w.is_contiguous()
    ):
        raise ValueError(f"w3_w1_weight must be contiguous uint8 [E, {W_ROWS}, {HIDDEN // 2}]")
    if tuple(w_sf.shape) != (w.shape[0], W_ROWS, HIDDEN // SF_VEC) or not w_sf.is_contiguous():
        raise ValueError(f"w3_w1_weight_scale must be contiguous [E, {W_ROWS}, {HIDDEN // SF_VEC}]")
    if (
        act.dtype != torch.float8_e4m3fn
        or tuple(act.shape) != (p, INTER)
        or not act.is_contiguous()
    ):
        raise ValueError(f"act must be contiguous float8_e4m3fn [{p}, {INTER}]")
    if (
        act_sf.dtype != torch.uint8
        or tuple(act_sf.shape) != (p, INTER // SF_VEC)
        or not act_sf.is_contiguous()
    ):
        raise ValueError(f"act_sf must be contiguous uint8 [{p}, {INTER // SF_VEC}]")
    if plan.tile_idx_to_expert_idx.shape[0] * plan.tile_n > p:
        raise ValueError("plan tiles exceed the permuted rows")


def run(x, x_sf, weights, plan, act, act_sf, *, lamport=False, rearm_prev=None):
    """FC1 of the expert path: act[p], act_sf[p] = MXFP8(SiTU-GLU(x[p2e[p] // 16] @ W31[e]^T)) for every
    valid permuted row p of expert e; rows past each tile's mn_limit are left untouched. Launches one kernel on the
    current stream; no allocation, no host synchronization.

    ``lamport`` makes it the Lamport FC1 -> FC2 producer: ``act`` / ``act_sf`` are slots armed with 0x80 / 0xFF,
    FC1 never writes those bytes (E4M3 -0 is stored as +0, a scale byte is at most 253), writes each item's act tile
    by TMA store (the padding rows of an expert's last token tile as zeros), and releases FC2 at the scheduler's
    start.

    ``rearm_prev`` (``(act, act_sf, rows)``, with ``lamport``): the previous MoE layer's slot pair and its int32 [1]
    rows word; this FC1 re-arms the first ``rows`` rows of both."""
    _check(x, x_sf, weights, plan, act, act_sf)
    key = (
        plan.tile_n,
        weights.gate_cap,
        weights.linear_cap,
        USE_PDL,
        lamport,
        rearm_prev is not None,
    )
    args = _launch_args(x, x_sf, weights, plan, act, act_sf, rearm_prev)
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = K3MoeFc1Kernel(*key[:4], lamport=lamport, rearm_prev=key[5])
        compiled = _compiled[key] = cute.compile(kernel, *args, stream)
    compiled(*args, stream)
