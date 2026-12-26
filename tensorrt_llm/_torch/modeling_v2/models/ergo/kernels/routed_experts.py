# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block-scaled routed MoE for short decode steps. One cooperative CTA per SM performs both
GEMMs. A per-tile release/acquire counter publishes the MXFP8 intermediate from FC1 to FC2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from .mxfp8_scale import MXFP8_SCALE_PTX

#: Weight rows per MMA (UMMA M).
MMA_M = 128
#: K extent of one pipeline stage: four 32-deep MMAs; 128 bytes per row of either operand.
KBLK = 128
SF_VEC = 32
#: Bytes of one stage of scale factors (one 32x4x4 atom: 128 rows x 4 scales).
SF_STAGE_BYTES = 512
#: Token tiles (UMMA N) supported (one token-gather warp, one epilogue chunk).
SUPPORTED_N_TILES = (8, 16, 32)
TOP_K = 8
HIDDEN = 8192
INTER = 4096

_EPI_WARPS = 4
_MMA_WARP = 4
_TMA_WARP = 5
_GATHER_WARP = 6
_THREADS = 32 * 7
#: Named barrier of the epilogue warps (0 is the CTA barrier).
_EPI_BAR = 1
_RANK_BAR = 2
#: L2 eviction hint for the streamed expert weights (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000
#: Spin iterations before a waiting FC2 gather traps (a hang would otherwise be silent).
_SPIN_LIMIT = 1 << 24
#: Bits of a packed tile entry: expert (8), rows (8), first route row (16).
_TILE_ROWS_SHIFT = 8
_TILE_ROW0_SHIFT = 16
# Entries of the shared-memory ring that hands dynamically claimed units to the consumer warps.
_QUEUE = 8
# Consumer arrivals per ring entry: the gather warp, the MMA warp and the four epilogue warps.
_QUEUE_READERS = 2 + _EPI_WARPS
# Launches of at most this many units per CTA keep the fixed assignment: claiming does not pay there.
_STATIC_ROUNDS = 3
# K blocks per pipeline slot of the short launcher: each slot costs one barrier round trip per warp.
_SHORT_GROUP = 2
# Largest launch whose ranking warps hold every route id of their slots in registers (five per lane).
_PRELOAD_ROWS = 160


# ---------------------------------------------------------------------- inline PTX
def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _cp_async_16(dst, src, *, loc=None, ip=None):
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l",
         loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _cp_async_4(dst, src, *, loc=None, ip=None):
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)], "cp.async.ca.shared.global [$0], [$1], 4;", "r,l",
         loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _shfl_xor_f32(v, mask, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(v, loc, ip), _i32(mask, loc, ip)],
             "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _shfl_up_i32(v, delta, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i32(v, loc, ip), _i32(delta, loc, ip)],
             "shfl.sync.up.b32 $0, $1, $2, 0x0, 0xffffffff;", "=r,r,r", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _match_any(v, *, loc=None, ip=None):
    """Mask of the warp's lanes holding the same 32-bit value (all lanes take part)."""
    return Int32(
        _asm(T.i32(), [_i32(v, loc, ip)], "match.any.sync.b32 $0, $1, 0xffffffff;", "=r,r", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _popc(v, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(v, loc, ip)], "popc.b32 $0, $1;", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %lanemask_lt;", "=r", loc=loc, ip=ip))


@dsl_user_op
def _rcp_approx(x, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _relu2(x, *, loc=None, ip=None):
    """``relu(x)^2`` in fp32: ``max(x, 0)`` (a NaN gives 0), then one ``mul.rn``."""
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)],
             "{\n.reg .f32 r;\nmax.f32 r, $1, 0f00000000;\nmul.rn.f32 $0, r, r;\n}", "=f,f", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(a, loc, ip), _f32(b, loc, ip)], "mul.rn.f32 $0, $1, $2;", "=f,f,f", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def mxfp8_scale(amax: Float32, rcp448: Float32, *, loc=None, ip=None) -> tuple[Int32, Float32]:
    """Return the scale byte and the reciprocal for one 32-value block."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [_f32(amax, loc, ip), _f32(rcp448, loc, ip)],
        MXFP8_SCALE_PTX,
        "=r,=f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e4m3_byte(a, *, loc=None, ip=None):
    """One FP32 value as E4M3 (round to nearest even, saturating), in the low byte."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip)],
            "{\n.reg .b16 lo;\n.reg .b32 w;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, 0f00000000, $1;\n"
            "cvt.u32.u16 w, lo;\n"
            "and.b32 $0, w, 255;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2(a, b, *, loc=None, ip=None):
    """Two FP32 values as BF16 (round to nearest even), ``a`` in the low half."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )  # fmt: skip
    )


@dsl_user_op
def _ldg_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc=loc, ip=ip)
    )


@dsl_user_op
def _ld_acquire_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_release_add(addr, v, *, loc=None, ip=None):
    """``fence.acq_rel.gpu`` then a relaxed GPU-scope add (CUTLASS's ``red_release``)."""
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)],
         "fence.acq_rel.gpu;\nred.relaxed.gpu.global.add.s32 [$0], $1;", "l,r", loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _atom_acq_rel_add(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip), _i32(v, loc, ip)],
             "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _atom_add(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip), _i32(v, loc, ip)],
             "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _stg_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _sts_u8(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "st.shared.u8 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_b16(addr, v, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(v, loc, ip)],
         "{\n.reg .b16 t;\ncvt.u16.u32 t, $1;\nst.shared.b16 [$0], t;\n}", "r,r", loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _lds_u16(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.u16 $0, [$1];", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _red_shared_add(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "red.shared.add.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bar_sync(bar_id, nthreads, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(bar_id, loc, ip), _i32(nthreads, loc, ip)],
        "bar.sync $0, $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    _asm(None, [], "bar.warp.sync 0xffffffff;", "", loc=loc, ip=ip)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm(None, [], "trap;", "", loc=loc, ip=ip)


@dsl_user_op
def _tmem_fence_before(*, loc=None, ip=None):
    """Order this thread's tcgen05 operations before publishing a barrier arrival."""
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _tmem_fence_after(*, loc=None, ip=None):
    """Order this thread's tcgen05 operations after a barrier wait."""
    _asm(None, [], "tcgen05.fence::after_thread_sync;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


# ---------------------------------------------------------------------- layout helpers
def max_tiles_for(max_rows: int, local_experts: int, n_tile: int) -> int:
    """Upper bound of the tile count for up to ``max_rows`` tokens (every route local, at most one partial
    tile per expert)."""
    routes = max_rows * TOP_K
    filled = min(local_experts, routes)
    return filled + (routes - filled) // n_tile


def _route_layout(local_experts: int, max_rows: int, n_tile: int) -> dict:
    """Byte offsets of the routing tables in shared memory: per-(slot, expert) counts / bases, expert
    route starts, expert tile starts, two words (tiles, routes), the packed tiles, the route tokens (u16)."""
    cnt = 0
    estart = cnt + 4 * TOP_K * local_experts
    tstart = estart + 4 * (local_experts + 1)
    misc = tstart + 4 * (local_experts + 1)
    tiles = (misc + 16 + 15) // 16 * 16
    toks = tiles + 4 * max_tiles_for(max_rows, local_experts, n_tile)
    total = (toks + 2 * max_rows * TOP_K + 127) // 128 * 128
    return dict(
        cnt=cnt, estart=estart, tstart=tstart, misc=misc, tiles=tiles, toks=toks, bytes=total
    )


class ErgoRoutedExpertsKernel:
    """Run FC1, squared ReLU, MXFP8 quantization and FC2 in one cooperative launch.

    Args:
        n_tile: route rows per tile (UMMA N), one of :data:`SUPPORTED_N_TILES`.
        local_experts: this rank's owner or replica slots, even and at most 64.
        max_rows: the most tokens a launch may carry (sizes the shared-memory routing tables).
        hidden, inter: the model width (FC1 K, FC2 rows) and the expert width (FC1 rows, FC2 K).
        max_stages: bound of the shared-memory ring (the stage count is what fits, at most this).
        smem_capacity: shared memory per SM in bytes (default: the SM100 family's).
        enable_pdl: enable programmatic dependent launch and its grid synchronization.
        early_tma: let the weight warp start loading as soon as the tile table is complete.
        dynamic: after its first unit, each CTA claims the next unit from a global counter, so CTAs that
            finish early take the remaining work instead of a fixed share of it. Launches of at most
            ``_STATIC_ROUNDS`` units per CTA keep the fixed assignment.
        group: K blocks per pipeline slot; the warps wait, signal and fence once per slot.
        preload_ids: each ranking warp loads all of its slots' routes in one round after the PDL
            wait and builds the histogram from them in launches of up to ``_PRELOAD_ROWS`` tokens.
    """

    def __init__(
        self,
        n_tile: int,
        local_experts: int,
        max_rows: int,
        hidden: int = HIDDEN,
        inter: int = INTER,
        max_stages: int = 16,
        smem_capacity: int | None = None,
        *,
        enable_pdl: bool,
        early_tma: bool = False,
        dynamic: bool = False,
        group: int = 1,
        preload_ids: bool = False,
    ) -> None:
        assert n_tile in SUPPORTED_N_TILES, n_tile
        assert group in (1, 2) and hidden % (KBLK * group) == 0 and inter % (KBLK * group) == 0
        assert 2 <= local_experts <= 64 and local_experts % 2 == 0, local_experts
        assert (
            hidden % MMA_M == 0 and inter % MMA_M == 0 and hidden % KBLK == 0 and inter % KBLK == 0
        )
        assert max_rows * TOP_K < (1 << 16), "a packed tile keeps the first route row in 16 bits"
        self.enable_pdl = enable_pdl
        self.early_tma = early_tma
        self.dynamic = dynamic
        self.rank_warps = _THREADS // 32 - int(early_tma)
        self.preload_ids = preload_ids and max_rows <= _PRELOAD_ROWS
        # 32-token groups of a slot, each one route id a lane in the ranking warps' registers.
        self.id_groups = (max_rows + 31) // 32
        self.n_tile = n_tile
        self.local = local_experts
        self.max_rows = max_rows
        self.hidden = hidden
        self.inter = inter
        self.mt1 = inter // MMA_M
        self.kt1 = hidden // KBLK
        self.mt2 = hidden // MMA_M
        self.kt2 = inter // KBLK
        self.max_tiles = max_tiles_for(max_rows, local_experts, n_tile)
        self.route = _route_layout(local_experts, max_rows, n_tile)
        self.mma_tiler = (MMA_M, n_tile, KBLK)
        self.b_stage_bytes = n_tile * KBLK
        stage = MMA_M * KBLK + self.b_stage_bytes + 2 * SF_STAGE_BYTES
        self.epi_n = n_tile
        # epilogue staging: FC2 [epi_n][128] BF16 (FC1 uses [epi_n][128] bytes of it)
        self.epi_bytes = self.epi_n * MMA_M * 2
        cap = smem_capacity or utils.get_smem_capacity_in_bytes("sm_100")
        reserve = 4096 + self.epi_bytes + self.route["bytes"]
        self.num_stages = max(2, min(max_stages, (cap - reserve) // stage)) // group * group
        assert self.num_stages >= 2 * group
        self.group = group
        # one CTA per SM at any stage count: the launch asks for more than half the SM's shared memory
        self.smem_floor = cap // 2 + 1024
        cols = 2 * n_tile + 32
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.acc_cols = 2 * n_tile

    # ------------------------------------------------------------------ host
    def _a_tensors(self, tiled_mma, a_layout, sfa_layout, cl, w_ptr, w_sf_ptr, m, k, num_experts):
        a = cute.make_tensor(w_ptr, cute.make_ordered_layout((m, k, num_experts), order=(1, 0, 2)))
        sfa = cute.make_tensor(w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
        )
        tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, sfa, sfa_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int16
        )
        return tma_a, tA, tma_sfa, tSFA

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w1_sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2_sf_ptr: cute.Pointer,
        num_experts: Int32,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        ids_addr: Int64,
        e2p_addr: Int64,
        done1_addr: Int64,
        done2_addr: Int64,
        num_tokens: Int32,
        local_offset: Int32,
        grid_ctas: Int32,
        queue_addr: Int64,
        stream: cuda.CUstream,
    ):
        S = self.num_stages
        Q = _QUEUE if self.dynamic else 1
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, S)
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, SF_VEC, S)
        cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        tma_a1, tA1, tma_sfa1, tSFA1 = self._a_tensors(
            tiled_mma,
            a_layout,
            sfa_layout,
            cl,
            w1_ptr,
            w1_sf_ptr,
            self.inter,
            self.hidden,
            num_experts,
        )
        tma_a2, tA2, tma_sfa2, tSFA2 = self._a_tensors(
            tiled_mma,
            a_layout,
            sfa_layout,
            cl,
            w2_ptr,
            w2_sf_ptr,
            self.hidden,
            self.inter,
            num_experts,
        )
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        self.tx_bytes = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one) + cute.size_in_bytes(
            cutlass.Float8E8M0FNU, sfa_one
        )

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            uq_full: cute.struct.MemRange[cutlass.Int64, Q]
            uq_empty: cute.struct.MemRange[cutlass.Int64, Q]
            uq: cute.struct.MemRange[cutlass.Int32, Q]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, cute.cosize(a_layout.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, self.epi_bytes], 16]
            sRoute: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, self.route["bytes"]], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            tiled_mma,
            tma_a1,
            tA1,
            tma_sfa1,
            tSFA1,
            tma_a2,
            tA2,
            tma_sfa2,
            tSFA2,
            x_addr,
            x_sf_addr,
            h_addr,
            h_sf_addr,
            y_addr,
            ids_addr,
            e2p_addr,
            done1_addr,
            done2_addr,
            num_tokens,
            local_offset,
            queue_addr,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            cl,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=[_THREADS, 1, 1],
            cluster=(1, 1, 1),
            smem=max(self.shared_storage.size_in_bytes(), self.smem_floor),
            stream=stream,
            # FC2 can wait for another CTA's FC1; every CTA must be admitted together.
            cooperative=True,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_sfa1: cute.CopyAtom,
        mSFA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_sfa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        ids_addr: Int64,
        e2p_addr: Int64,
        done1_addr: Int64,
        done2_addr: Int64,
        num_tokens: Int32,
        local_offset: Int32,
        queue_addr: Int64,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        cl: cute.Layout,
    ):
        S = self.num_stages
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid_, _, _ = cute.arch.block_idx()
        nctas_, _, _ = cute.arch.grid_dim()
        bid = Int32(bid_)
        nctas = Int32(nctas_)

        st = utils.SmemAllocator().allocate(self.shared_storage)
        if warp == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_sfa1)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_sfa2)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    # the weight TMA's expect-tx arrival + one cp.async arrival per token-gather lane
                    cute.arch.mbarrier_init(st.full.data_ptr() + i, 1 + 32)
                    cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS)
                cute.arch.mbarrier_init(st.tmem_ready, 1)
                cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS)
                if const_expr(self.dynamic):
                    for i in cutlass.range_constexpr(_QUEUE):
                        cute.arch.mbarrier_init(st.uq_full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.uq_empty.data_ptr() + i, _QUEUE_READERS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if warp == _MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
            _tmem_fence_before()  # Publish the allocation through tmem_ready.
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_ready)
        # Everything below reads what earlier kernels wrote (ids, x).
        if const_expr(self.enable_pdl):
            _griddepcontrol_wait()
        rbase = st.sRoute.data_ptr().toint()
        self._route(rbase, ids_addr, e2p_addr, num_tokens, local_offset, bid, tidx, warp)
        nt = _lds_b32(rbase + self.route["misc"])
        if warp == _TMA_WARP:
            self._produce_weights(st, tiled_mma, tma_a1, mA1, tma_sfa1, mSFA1, tma_a2, mA2, tma_sfa2, mSFA2,
                                  a_layout, sfa_layout, cl, rbase, nt, bid, nctas, queue_addr)  # fmt: skip
        elif warp == _GATHER_WARP:
            self._produce_tokens(
                st, x_addr, x_sf_addr, h_addr, h_sf_addr, done1_addr, rbase, nt, bid, nctas
            )
        elif warp == _MMA_WARP:
            self._mma(st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas)
        elif warp < _EPI_WARPS:
            self._epilogue(st, tiled_mma, rbase, h_addr, h_sf_addr, y_addr, done1_addr, done2_addr, nt, bid,
                           nctas, tidx)  # fmt: skip
        # Only now: a dependent launched earlier could hold an SM a CTA of this grid still needs.
        if const_expr(self.enable_pdl):
            _griddepcontrol_launch_dependents()

    # ------------------------------------------------------------------ routing
    @cute.jit
    def _route(self, rbase: Int32, ids_addr: Int64, e2p_addr: Int64, num_tokens: Int32, local_offset: Int32,
               bid: Int32, tidx, warp):  # fmt: skip
        """The tile tables of this launch in shared memory, the same in every CTA (deterministic). Route
        positions are expert-major; within an expert, slot-major (k) and token order within a slot. A
        tile is ``n_tile`` consecutive positions of one expert. CTA 0 also writes ``e2p[t * 8 + k]`` (the
        route's position, -1 for another rank's expert)."""
        L = self.local
        lay = self.route
        cnt = rbase + lay["cnt"]
        estart = rbase + lay["estart"]
        tstart = rbase + lay["tstart"]
        misc = rbase + lay["misc"]
        tiles = rbase + lay["tiles"]
        toks = rbase + lay["toks"]
        tid = Int32(tidx)
        lane = tid % 32
        # Ranking warps' slots: every route id of a slot, one per lane and 32-token group.
        idv = cute.make_rmem_tensor((2 * self.id_groups,), Int32)
        worker = warp
        if const_expr(self.early_tma):
            worker = cutlass.select_(warp > _TMA_WARP, warp - Int32(1), warp)
        if const_expr(self.preload_ids):
            self._load_ids(idv, ids_addr, num_tokens, local_offset, lane, warp, worker)
        # 1. zero the per-(slot, expert) counts
        i = tid
        while i < TOP_K * L:
            _sts_b32(cnt + 4 * i, Int32(0))
            i += _THREADS
        _bar_sync(0, _THREADS)
        # 2. histogram of the local routes per (slot, expert)
        if const_expr(self.preload_ids):
            self._count_ids(idv, cnt, worker)
        else:
            nslots = num_tokens * TOP_K
            s = tid
            while s < nslots:
                e = _ldg_b32(ids_addr + Int64(s) * 4) - local_offset
                if (e >= 0) & (e < L):
                    _red_shared_add(cnt + 4 * ((s % TOP_K) * L + e), Int32(1))
                s += _THREADS
        _bar_sync(0, _THREADS)
        # 3. one warp: per expert, the slot bases (exclusive over k), the route and tile starts (scans
        #    over the experts, two a lane), the tile entries
        if warp == 0:
            e0 = 2 * lane
            e1 = e0 + 1
            tot0 = Int32(0)
            tot1 = Int32(0)
            if e0 < L:
                for k in cutlass.range_constexpr(TOP_K):
                    c0 = _lds_b32(cnt + 4 * (k * L + e0))
                    _sts_b32(cnt + 4 * (k * L + e0), tot0)
                    tot0 = tot0 + c0
                    c1 = _lds_b32(cnt + 4 * (k * L + e1))
                    _sts_b32(cnt + 4 * (k * L + e1), tot1)
                    tot1 = tot1 + c1
            nt0 = (tot0 + (self.n_tile - 1)) // self.n_tile
            nt1 = (tot1 + (self.n_tile - 1)) // self.n_tile
            sr = tot0 + tot1
            stl = nt0 + nt1
            for d in cutlass.range_constexpr(5):
                o_r = _shfl_up_i32(sr, Int32(1 << d))
                o_t = _shfl_up_i32(stl, Int32(1 << d))
                if lane >= (1 << d):
                    sr = sr + o_r
                    stl = stl + o_t
            ex_r = sr - (tot0 + tot1)
            ex_t = stl - (nt0 + nt1)
            if e0 < L:
                _sts_b32(estart + 4 * e0, ex_r)
                _sts_b32(tstart + 4 * e0, ex_t)
                _sts_b32(estart + 4 * e1, ex_r + tot0)
                _sts_b32(tstart + 4 * e1, ex_t + nt0)
            if lane == 31:
                _sts_b32(misc, stl)
                _sts_b32(misc + 4, sr)
            j = Int32(0)
            while j < nt0:
                rows = cutlass.min(Int32(self.n_tile), tot0 - j * self.n_tile)
                row0 = ex_r + j * self.n_tile
                _sts_b32(
                    tiles + 4 * (ex_t + j),
                    e0 | (rows << _TILE_ROWS_SHIFT) | (row0 << _TILE_ROW0_SHIFT),
                )
                j += 1
            j = Int32(0)
            while j < nt1:
                rows = cutlass.min(Int32(self.n_tile), tot1 - j * self.n_tile)
                row0 = ex_r + tot0 + j * self.n_tile
                _sts_b32(
                    tiles + 4 * (ex_t + nt0 + j),
                    e1 | (rows << _TILE_ROWS_SHIFT) | (row0 << _TILE_ROW0_SHIFT),
                )
                j += 1
        _bar_sync(0, _THREADS)
        # Weight TMA only reads the tile table. The remaining warps rank the eight slots.
        if const_expr(self.early_tma):
            if warp != _TMA_WARP:
                self._rank(
                    cnt,
                    estart,
                    toks,
                    ids_addr,
                    e2p_addr,
                    num_tokens,
                    local_offset,
                    bid,
                    lane,
                    worker,
                    idv,
                )
                _bar_sync(_RANK_BAR, _THREADS - 32)
        else:
            self._rank(
                cnt,
                estart,
                toks,
                ids_addr,
                e2p_addr,
                num_tokens,
                local_offset,
                bid,
                lane,
                warp,
                idv,
            )
            _bar_sync(0, _THREADS)

    @cute.jit
    def _load_ids(self, idv, ids_addr, num_tokens, local_offset, lane, warp, worker):
        """Every route id of the ranking warp's slots, -1 past the launch's tokens. All loads issue
        before the first use: one L2 round trip instead of one per 32-token group."""
        for kk in cutlass.range_constexpr(2):
            slot = worker + self.rank_warps * kk
            for gi in cutlass.range_constexpr(self.id_groups):
                tok = Int32(32 * gi) + lane
                take = (slot < TOP_K) & (tok < num_tokens)
                if const_expr(self.early_tma):
                    take = take & (warp != _TMA_WARP)
                pid = Int32(-1)
                if take:
                    pid = _ldg_b32(ids_addr + (Int64(tok) * TOP_K + Int64(slot)) * 4) - local_offset
                idv[kk * self.id_groups + gi] = pid

    @cute.jit
    def _count_ids(self, idv, cnt, worker):
        """The per-(slot, expert) histogram from the ranking warps' route ids."""
        L = self.local
        for kk in cutlass.range_constexpr(2):
            slot = worker + self.rank_warps * kk
            for gi in cutlass.range_constexpr(self.id_groups):
                cid = idv[kk * self.id_groups + gi]
                # The weight warp's ids, slots past eight and tokens past the launch stay -1.
                if (slot < TOP_K) & (cid >= 0) & (cid < L):
                    _red_shared_add(cnt + 4 * (slot * L + cid), Int32(1))

    @cute.jit
    def _rank(
        self, cnt, estart, toks, ids_addr, e2p_addr, num_tokens, local_offset, bid, lane, warp, idv
    ):
        lt = _lanemask_lt()
        for kk in cutlass.range_constexpr(2):
            k = warp + self.rank_warps * kk
            if k < TOP_K:
                if const_expr(self.preload_ids):
                    for gi in cutlass.range_constexpr(self.id_groups):
                        gp = Int32(32 * gi)
                        if gp < num_tokens:
                            self._rank_group(
                                cnt, estart, toks, e2p_addr, num_tokens, bid, lane, lt, k, gp,
                                idv[kk * self.id_groups + gi],
                            )  # fmt: skip
                else:
                    g0 = Int32(0)
                    while g0 < num_tokens:
                        t = g0 + lane
                        e = Int32(-1)
                        if t < num_tokens:
                            e = (
                                _ldg_b32(ids_addr + (Int64(t) * TOP_K + Int64(k)) * 4)
                                - local_offset
                            )
                        self._rank_group(
                            cnt, estart, toks, e2p_addr, num_tokens, bid, lane, lt, k, g0, e
                        )
                        g0 += 32

    @cute.jit
    def _rank_group(self, cnt, estart, toks, e2p_addr, num_tokens, bid, lane, lt, k, g0, e):
        """Positions of slot ``k``'s routes of tokens ``g0`` to ``g0 + 31`` (``e``: this lane's local id)."""
        L = self.local
        t = g0 + lane
        valid = t < num_tokens
        loc = valid & (e >= 0) & (e < L)
        key = Int32(4096) + lane
        if loc:
            key = e
        peers = _match_any(key)
        rank = _popc(peers & lt)
        cur = Int32(0)
        if loc:
            cur = _lds_b32(cnt + 4 * (k * L + e))
        _syncwarp()
        if loc & (rank == 0):
            _sts_b32(cnt + 4 * (k * L + e), cur + _popc(peers))
        _syncwarp()
        if loc:
            pos = _lds_b32(estart + 4 * e) + cur + rank
            _sts_b16(toks + 2 * pos, t)
            if bid == 0:
                _stg_b32(e2p_addr + (Int64(t) * TOP_K + Int64(k)) * 4, pos)
        else:
            if valid & (bid == 0):
                _stg_b32(e2p_addr + (Int64(t) * TOP_K + Int64(k)) * 4, Int32(-1))

    @cute.jit
    def _tile(self, rbase: Int32, c: Int32):
        """``(local expert, rows, first route row)`` of tile ``c``."""
        v = _lds_b32(rbase + self.route["tiles"] + 4 * c)
        return v & 0xFF, (v >> _TILE_ROWS_SHIFT) & 0xFF, (v >> _TILE_ROW0_SHIFT) & 0xFFFF

    @cute.jit
    def _unit(self, u: Int32, n1: Int32):
        """``(fc2, tile, m-index)`` of unit ``u``: the FC1 units (tile-major), then the FC2 units."""
        fc2 = u >= n1
        c = u // self.mt1
        mi = u - c * self.mt1
        if fc2:
            v = u - n1
            c = v // self.mt2
            mi = v - c * self.mt2
        return fc2, c, mi

    # ------------------------------------------------------------------ unit queue
    @cute.jit
    def _claim(self, st, w: Int32, u: Int32, nctas: Int32, end: Int32, queue: Int64) -> Int32:
        """The TMA warp's next unit: ``u + nctas``, or with ``dynamic`` (and more than ``_STATIC_ROUNDS`` units per
        CTA) the next unclaimed one, published in ring entry ``w - 1`` for the consumer warps."""
        nxt = u + nctas
        if const_expr(self.dynamic):
            if end > nctas * _STATIC_ROUNDS:
                nxt = self._claim_next(st, w, nctas, queue)
        return nxt

    @cute.jit
    def _claim_next(self, st, w: Int32, nctas: Int32, queue: Int64) -> Int32:
        slot = (w - 1) % _QUEUE
        if w > _QUEUE:
            cute.arch.mbarrier_wait(st.uq_empty.data_ptr() + slot, ((w - 1) // _QUEUE - 1) & 1)
        uq = st.uq.data_ptr().toint() + 4 * slot
        if cute.arch.lane_idx() == 0:
            _sts_b32(uq, nctas + _atom_add(queue, Int32(1)))
            cute.arch.mbarrier_arrive(st.uq_full.data_ptr() + slot)
        _syncwarp()
        return _lds_b32(uq)

    @cute.jit
    def _take(self, st, w: Int32, u: Int32, nctas: Int32, end: Int32) -> Int32:
        """A consumer warp's next unit, in the TMA warp's order."""
        nxt = u + nctas
        if const_expr(self.dynamic):
            if end > nctas * _STATIC_ROUNDS:
                nxt = self._take_next(st, w)
        return nxt

    @cute.jit
    def _take_next(self, st, w: Int32) -> Int32:
        slot = (w - 1) % _QUEUE
        cute.arch.mbarrier_wait(st.uq_full.data_ptr() + slot, ((w - 1) // _QUEUE) & 1)
        nxt = _lds_b32(st.uq.data_ptr().toint() + 4 * slot)
        _syncwarp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.uq_empty.data_ptr() + slot)
        return nxt

    @cute.jit
    def _retire(self, nctas: Int32, end: Int32, queue: Int64) -> None:
        """After its last claim each CTA counts itself out; the last one re-arms the counter for the next launch."""
        if const_expr(self.dynamic):
            if (end > nctas * _STATIC_ROUNDS) & (cute.arch.lane_idx() == 0):
                # Release and acquire order every CTA's claims before the reset.
                if _atom_acq_rel_add(queue + 4, Int32(1)) == nctas - 1:
                    _stg_b32(queue, Int32(0))
                    _stg_b32(queue + 4, Int32(0))

    # ------------------------------------------------------------------ weight producer
    @cute.jit
    def _a_partition(self, st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl):
        sA = st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sSFA = st.sSFA.get_tensor(sfa_layout)
        thr_mma = tiled_mma.get_slice(0)
        tiler = cute.slice_(self.mma_tiler, (None, 0, None))
        tCgA = thr_mma.partition_A(cute.local_tile(mA, tiler, (None, None, None)))
        tCgSFA = thr_mma.partition_A(cute.local_tile(mSFA, tiler, (None, None, None)))
        a_cta = cute.make_layout(cute.slice_(cl, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, a_cta, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_sfa, 0, a_cta, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
        )
        return tAsA, tAgA, cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)

    @cute.jit
    def _produce_weights(self, st, tiled_mma, tma_a1, mA1, tma_sfa1, mSFA1, tma_a2, mA2, tma_sfa2, mSFA2,
                         a_layout, sfa_layout, cl, rbase: Int32, nt: Int32, bid: Int32, nctas: Int32,
                         queue: Int64):  # fmt: skip
        G = self.group
        P = self.num_stages // G
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        tAsA1, tAgA1, tAsSFA1, tAgSFA1 = self._a_partition(
            st, tiled_mma, tma_a1, mA1, tma_sfa1, mSFA1, a_layout, sfa_layout, cl
        )
        tAsA2, tAgA2, tAsSFA2, tAgSFA2 = self._a_partition(
            st, tiled_mma, tma_a2, mA2, tma_sfa2, mSFA2, a_layout, sfa_layout, cl
        )
        n1 = nt * self.mt1
        end = n1 + nt * self.mt2
        g = Int32(0)
        w = Int32(0)
        u = bid
        while u < end:
            fc2, c, mi = self._unit(u, n1)
            e, _rows, _row0 = self._tile(rbase, c)
            if fc2:
                for kk in cutlass.range(0, self.kt2 // G, 1, unroll=1):
                    p = g % P
                    if g >= P:
                        cute.arch.mbarrier_wait(empty + p, ((g // P) & 1) ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + p, self.tx_bytes * G)
                    for gi in cutlass.range_constexpr(G):
                        cute.copy(tma_a2, tAgA2[(None, mi, kk * G + gi, e)], tAsA2[(None, p * G + gi)],
                                  tma_bar_ptr=full + p, cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                        cute.copy(tma_sfa2, tAgSFA2[(None, mi, kk * G + gi, e)], tAsSFA2[(None, p * G + gi)],
                                  tma_bar_ptr=full + p, cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                    g += 1
            else:
                for kk in cutlass.range(0, self.kt1 // G, 1, unroll=1):
                    p = g % P
                    if g >= P:
                        cute.arch.mbarrier_wait(empty + p, ((g // P) & 1) ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + p, self.tx_bytes * G)
                    for gi in cutlass.range_constexpr(G):
                        cute.copy(tma_a1, tAgA1[(None, mi, kk * G + gi, e)], tAsA1[(None, p * G + gi)],
                                  tma_bar_ptr=full + p, cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                        cute.copy(tma_sfa1, tAgSFA1[(None, mi, kk * G + gi, e)], tAsSFA1[(None, p * G + gi)],
                                  tma_bar_ptr=full + p, cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                    g += 1
            w += 1
            u = self._claim(st, w, u, nctas, end, queue)
        self._retire(nctas, end, queue)

    @cute.jit
    def _produce_tokens(self, st, x_addr: Int64, x_sf_addr: Int64, h_addr: Int64, h_sf_addr: Int64,
                        done1_addr: Int64, rbase: Int32, nt: Int32, bid: Int32, nctas: Int32):  # fmt: skip
        """Stage token rows and scales for the MMA with ``cp.async``.

        Eight lanes copy each 128-byte K block in 16-byte segments into the swizzled K-major layout.
        The warp skips invalid rows. FC1 reads token rows from ``x``.
        FC2 waits for all FC1 units of the tile before it reads route rows from ``h``.
        Each lane signals the full barrier when its copies finish."""
        G = self.group
        P = self.num_stages // G
        n_tile = self.n_tile
        cpl = n_tile * (KBLK // 16) // 32  # 16-byte chunks per lane and stage
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        toks = rbase + self.route["toks"]
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        n1 = nt * self.mt1
        end = n1 + nt * self.mt2
        ready = Int32(-1)
        g = Int32(0)
        w = Int32(0)
        u = bid
        while u < end:
            fc2, c, mi = self._unit(u, n1)
            _e, rows, row0 = self._tile(rbase, c)
            # this unit's row sources: token rows of x (FC1) or route rows of h (FC2)
            for i in cutlass.range_constexpr(cpl):
                idx = lane + 32 * i
                r = idx // 8
                ok[i] = r < rows
                src[i] = Int64(0)
                if r < rows:
                    if fc2:
                        src[i] = h_addr + Int64(row0 + r) * self.inter + Int64((idx % 8) * 16)
                    else:
                        tok = _lds_u16(toks + 2 * (row0 + r))
                        src[i] = x_addr + Int64(tok) * self.hidden + Int64((idx % 8) * 16)
            sf_ok = lane < rows
            sf_src = Int64(0)
            if sf_ok:
                if fc2:
                    # the tile's scale slots: [K block][n_tile][16 bytes], this lane's row
                    sf_src = h_sf_addr + (Int64(c) * self.kt2 * n_tile + Int64(lane)) * 16
                else:
                    tok = _lds_u16(toks + 2 * (row0 + lane))
                    sf_src = x_sf_addr + Int64(tok) * (self.hidden // SF_VEC)
            kt = Int32(self.kt1)
            if fc2:
                kt = Int32(self.kt2)
                if c != ready:
                    # every FC1 unit of this tile has stored its h rows (release by its epilogue)
                    spins = Int32(0)
                    v = _ld_acquire_b32(done1_addr + Int64(c) * 4)
                    while v < self.mt1:
                        spins += 1
                        if spins > _SPIN_LIMIT:
                            _trap()
                        v = _ld_acquire_b32(done1_addr + Int64(c) * 4)
                    ready = c
            for kk in cutlass.range(0, kt // G, 1, unroll=1):
                p = g % P
                if g >= P:
                    cute.arch.mbarrier_wait(empty + p, ((g // P) & 1) ^ 1)
                for gi in cutlass.range_constexpr(G):
                    s = p * G + gi
                    k = kk * G + gi
                    b_stage = sb_base + s * self.b_stage_bytes
                    for i in cutlass.range_constexpr(cpl):
                        if ok[i]:
                            idx = lane + 32 * i
                            n = idx // 8
                            ch = idx % 8
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            _cp_async_16(dst, src[i] + Int64(k * KBLK))
                    if sf_ok:
                        # the row's word of the scale atom: (n % 32) * 16 + (n // 32) * 4, n = lane < 32
                        dst = sfb_base + s * SF_STAGE_BYTES + lane * 16
                        if fc2:
                            _cp_async_16(dst, sf_src + Int64(k) * (n_tile * 16))
                        else:
                            _cp_async_4(dst, sf_src + Int64(k * (KBLK // SF_VEC)))
                # the slot's full barrier gets one arrival per lane once that lane's copies landed
                cute.arch.cp_async_mbarrier_arrive_noinc(full + p)
                g += 1
            w += 1
            u = self._take(st, w, u, nctas, end)

    # ------------------------------------------------------------------ MMA
    @cute.jit
    def _mma(self, st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt: Int32, bid: Int32,
             nctas: Int32):  # fmt: skip
        G = self.group
        P = self.num_stages // G
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        cute.arch.mbarrier_wait(st.tmem_ready, 0)
        _tmem_fence_after()  # The MMA warp can use the allocated columns.
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, sfa_one),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols + 16, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(tiled_mma, self.mma_tiler, SF_VEC, sfb_one),
        )
        s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition(
            st.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition(
            st.sSFB.get_tensor(sfb_layout), tCtSFB
        )
        tCrA = tiled_mma.make_fragment_A(st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner))
        tCrB = tiled_mma.make_fragment_B(st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner))
        nkp = cute.size(tCrA, mode=[2])

        n1 = nt * self.mt1
        end = n1 + nt * self.mt2
        g = Int32(0)
        j = Int32(0)
        w = Int32(0)
        u = bid
        while u < end:
            kt = Int32(self.kt1)
            if u >= n1:
                kt = Int32(self.kt2)
            a = j % 2
            if j >= 2:
                cute.arch.mbarrier_wait(acc_empty + a, ((j // 2) & 1) ^ 1)
            _tmem_fence_after()  # Finish the epilogue's reads before reusing the accumulator.
            tAcc = tAcc_base[(None, None, None, a)]
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _kk in cutlass.range(0, kt // G, 1, unroll=1):
                p = g % P
                cute.arch.mbarrier_wait(full + p, (g // P) & 1)
                # the token rows came through cp.async (generic proxy): order them before the MMA reads
                cute.arch.fence_proxy("async.shared", space="cta")
                for gi in cutlass.range_constexpr(G):
                    s = p * G + gi
                    cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                    cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                    for kp in cutlass.range_constexpr(nkp):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                        cute.gemm(tiled_mma, tAcc[(None, 0, 0)], tCrA[(None, 0, kp, s)], tCrB[(None, 0, kp, s)],
                                  tAcc[(None, 0, 0)])  # fmt: skip
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + p)
                g += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            j += 1
            w += 1
            u = self._take(st, w, u, nctas, end)
        cute.arch.mbarrier_wait(st.tmem_free, 0)
        _tmem_fence_after()  # All epilogue warps have released their TMEM columns.
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    # ------------------------------------------------------------------ epilogue
    @cute.jit
    def _epilogue(self, st, tiled_mma, rbase: Int32, h_addr: Int64, h_sf_addr: Int64, y_addr: Int64,
                  done1_addr: Int64, done2_addr: Int64, nt: Int32, bid: Int32, nctas: Int32, tidx):  # fmt: skip
        """Per unit: the accumulator (TMEM -> registers, ``n_tile`` token columns), then the FC1 epilogue
        (ReLU^2 + MXFP8 -> h, then the tile's FC1 counter) or the FC2 epilogue (BF16 -> y, then the
        tile's FC2 counter, whose last arrival re-arms both)."""
        epi_n = self.epi_n
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        cute.arch.mbarrier_wait(st.tmem_ready, 0)
        _tmem_fence_after()  # The epilogue warps can use the allocated columns.
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(epi_n)), Float32)
        tAcc_epi = cute.flat_divide(tAcc_base[((None, None), 0, 0, None)], (MMA_M, epi_n))
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, tAcc_epi[(None, None, 0, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(tidx)
        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, epi_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        epi_base = st.sEpi.data_ptr().toint()
        rcp448 = _rcp_approx(Float32(448.0))
        warp = tidx // 32
        lane = tidx % 32
        # this lane's accumulator row's position in its 32-row block (undo the 32-row shuffle)
        col = 4 * (lane % 8) + lane // 8

        n1 = nt * self.mt1
        end = n1 + nt * self.mt2
        j = Int32(0)
        w = Int32(0)
        u = bid
        while u < end:
            fc2, c, mi = self._unit(u, n1)
            _e, rows, row0 = self._tile(rbase, c)
            a = j % 2
            cute.arch.mbarrier_wait(acc_full + a, (j // 2) & 1)
            _tmem_fence_after()  # Read the accumulator after the MMA commit.
            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
            cute.arch.fence_view_async_tmem_load()
            _tmem_fence_before()  # Order the completed loads before signaling acc_empty.
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(acc_empty + a)
            if fc2:
                self._epi_fc2(rAcc, tTR_cAcc, epi_base, warp, col, y_addr, row0, rows, mi, tidx)
                if tidx == 0:
                    old = _atom_acq_rel_add(done2_addr + Int64(c) * 4, Int32(1))
                    if old == self.mt2 - 1:
                        # every FC2 unit of the tile is past its wait: re-arm both counters
                        _stg_b32(done1_addr + Int64(c) * 4, Int32(0))
                        _stg_b32(done2_addr + Int64(c) * 4, Int32(0))
            else:
                self._epi_fc1(rAcc, tTR_cAcc, epi_base, rcp448, warp, lane, col, h_addr,
                              h_sf_addr + (Int64(c) * self.kt2 + Int64(mi)) * (self.n_tile * 16), row0, rows,
                              mi)  # fmt: skip
                if tidx == 0:
                    # the epilogue warps' h stores are ordered before this by the barrier that ended _epi_fc1
                    _red_release_add(done1_addr + Int64(c) * 4, Int32(1))
            j += 1
            w += 1
            u = self._take(st, w, u, nctas, end)
        _tmem_fence_before()  # Release the final reads through tmem_free.
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.tmem_free)

    @cute.jit
    def _epi_fc1(self, rAcc, tTR_cAcc, epi_base, rcp448, warp, lane, col, h_addr: Int64, sf_slots: Int64,
                 row0, rows, mi):  # fmt: skip
        """Apply squared ReLU and quantize each valid token column to MXFP8.

        Each warp finds the maximum of 32 intermediate values.
        Lane 0 writes the scale to byte ``warp`` of the token's slot in ``sf_slots``.
        Each lane stages its E4M3 byte in column order.
        The warp stores two 16-byte vectors per token. The four epilogue warps then synchronize."""
        epi_n = self.epi_n
        for i in cutlass.range_constexpr(cute.size(rAcc)):
            _r, n = tTR_cAcc[i]
            if n < rows:
                act = _relu2(rAcc[i])
                amax = act
                for m in cutlass.range_constexpr(5):
                    amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, 1 << m))
                sf, sc = mxfp8_scale(amax, rcp448)
                _sts_u8(epi_base + n * MMA_M + 32 * warp + col, _e4m3_byte(_mul_rn(act, sc)))
                if lane == 0:
                    _stg_u8(sf_slots + Int64(n) * 16 + warp, sf)
        _syncwarp()
        for rd in cutlass.range_constexpr((epi_n * 2 + 31) // 32):
            q = lane + 32 * rd
            n = q // 2
            half = q % 2
            if (q < epi_n * 2) & (n < rows):
                v0, v1, v2, v3 = _lds_v4(epi_base + n * MMA_M + 32 * warp + 16 * half)
                _stg_v4(
                    h_addr + Int64(row0 + n) * self.inter + mi * MMA_M + 32 * warp + 16 * half,
                    v0,
                    v1,
                    v2,
                    v3,
                )
        _bar_sync(_EPI_BAR, 128)

    @cute.jit
    def _epi_fc2(self, rAcc, tTR_cAcc, epi_base, warp, col, y_addr: Int64, row0, rows, mi, tidx):
        """BF16 rows of the valid token columns: staged token-major at their output positions
        (``[n][128]``), then 16-byte stores (16 a token row of the m-tile). Ends with an epilogue-warp
        barrier."""
        epi_n = self.epi_n
        hidden_col = 32 * warp + col
        for i in cutlass.range_constexpr(cute.size(rAcc)):
            _r, n = tTR_cAcc[i]
            _sts_b16(epi_base + (n * MMA_M + hidden_col) * 2, _bf16x2(rAcc[i], Float32(0.0)))
        _bar_sync(_EPI_BAR, 128)
        for rd in cutlass.range_constexpr((epi_n * 16 + 127) // 128):
            q = tidx + 128 * rd
            n = q // 16
            c16 = q % 16
            if (q < epi_n * 16) & (n < rows):
                v0, v1, v2, v3 = _lds_v4(epi_base + (n * MMA_M + 8 * c16) * 2)
                _stg_v4(
                    y_addr + (Int64(row0 + n) * self.hidden + mi * MMA_M + 8 * c16) * 2,
                    v0,
                    v1,
                    v2,
                    v3,
                )
        _bar_sync(_EPI_BAR, 128)


def _s2t_copy_and_partition(sSF: cute.Tensor, tSF: cute.Tensor):
    """tcgen05.cp (SMEM -> TMEM) partitions of a scale-factor operand."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom_s2t = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E8M0FNU
    )
    tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
    thr_copy_s2t = tiled_copy_s2t.get_slice(0)
    tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
    tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
    tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
    return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t


# ---------------------------------------------------------------------- launch
_SMALL_ROWS, _SMALL_TILE = 64, 8
_LARGE_ROWS, _LARGE_TILE = 512, 16


def _fp4_ptr(addr: int):
    return make_ptr(cutlass.Float4E2M1FN, addr, cute.AddressSpace.gmem, assumed_align=32)


def _sf_ptr(addr: int):
    return make_ptr(cutlass.Float8E8M0FNU, addr, cute.AddressSpace.gmem, assumed_align=32)


ErgoRoutedExpertsKernel.kernel.set_name_prefix(
    ErgoRoutedExpertsKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _compile_routed_experts(
    n_tile: int,
    local_experts: int,
    max_rows: int,
    enable_pdl: bool,
    *,
    early_tma: bool = False,
    dynamic: bool = False,
    group: int = 1,
    preload_ids: bool = False,
) -> Callable:
    """Compile the launcher for one load-time shape bucket."""
    from cutlass.cute.runtime import make_fake_stream

    kernel = ErgoRoutedExpertsKernel(
        n_tile,
        local_experts,
        max_rows,
        enable_pdl=enable_pdl,
        early_tma=early_tma,
        dynamic=dynamic,
        group=group,
        preload_ids=preload_ids,
    )
    a = Int64(1 << 20)
    return cute.compile(
        kernel,
        _fp4_ptr(1 << 20),
        _sf_ptr(1 << 20),
        _fp4_ptr(1 << 20),
        _sf_ptr(1 << 20),
        Int32(local_experts),
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(0),
        Int32(1),
        a,
        make_fake_stream(),
    )


@dataclass(frozen=True)
class DecodeExpertPlan:
    """Launchers and tile counters for one rank.

    Order all uses of a plan on the GPU, including graph replays. The final FC2
    arrival on each active tile resets both of its counters for the next launch,
    and the last CTA of a claiming launch resets the unit counters in `queue`.
    """

    small: Callable | None
    large: Callable
    num_sms: int
    local_experts: int
    counters: torch.Tensor
    prefill: bool = False
    max_rows: int = _LARGE_ROWS
    # Launcher for up to `short_rows` tokens whose CTAs claim units from `queue` (claim and exit counters).
    short: Callable | None = None
    short_rows: int = 0
    queue: torch.Tensor | None = None
    # The large launcher's CTAs claim units from `queue` too (balanced plans).
    large_claims: bool = False

    @classmethod
    def build(
        cls,
        device: torch.device,
        local_experts: int,
        *,
        enable_pdl: bool,
        prefill: bool = False,
        balanced_rows: int | None = None,
        short_rows: int = 0,
        preload_ids: bool = False,
    ) -> DecodeExpertPlan:
        """Balanced verification always uses the same 16-row tile as its slot assignment. Its
        launches, and those of at most `short_rows` tokens, claim their units dynamically."""
        balanced = balanced_rows is not None
        max_rows = balanced_rows if balanced_rows is not None else _LARGE_ROWS
        if not 0 < max_rows <= _LARGE_ROWS or (balanced and prefill):
            raise ValueError("Invalid balanced verification plan")
        if not 0 <= short_rows <= _SMALL_ROWS or (short_rows and balanced):
            raise ValueError("Short expert launches need an unbalanced plan of at most 64 rows")
        with torch.cuda.device(device):
            tiles = max_tiles_for(max_rows, local_experts, _LARGE_TILE)
            return cls(
                None
                if balanced
                else _compile_routed_experts(
                    _SMALL_TILE, local_experts, _SMALL_ROWS, enable_pdl, preload_ids=preload_ids
                ),
                # A balanced launch hands each CTA many units of two sizes: claiming evens out
                # the last round.
                _compile_routed_experts(
                    _LARGE_TILE,
                    local_experts,
                    max_rows,
                    enable_pdl,
                    early_tma=balanced,
                    dynamic=balanced,
                    preload_ids=preload_ids,
                ),
                torch.cuda.get_device_properties(device).multi_processor_count,
                local_experts,
                torch.zeros((2, tiles), dtype=torch.int32, device=device),
                prefill,
                max_rows,
                _compile_routed_experts(
                    _SMALL_TILE,
                    local_experts,
                    short_rows,
                    enable_pdl,
                    dynamic=True,
                    group=_SHORT_GROUP,
                    preload_ids=preload_ids,
                )
                if short_rows
                else None,
                short_rows,
                torch.zeros(2, dtype=torch.int32, device=device)
                if short_rows or balanced
                else None,
                balanced,
            )

    def routed_rows(
        self,
        xq: torch.Tensor,
        sf: torch.Tensor,
        ids: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return BF16 FC2 rows and the local row index (or -1) of each token's eight routes."""
        tokens, hidden = xq.shape
        routes = ids.numel()
        device = xq.device
        if not 0 < tokens <= self.max_rows:
            raise ValueError(f"Expected 1 to {self.max_rows} expert input rows, got {tokens}")
        queue = 0
        if self.short is not None and tokens <= self.short_rows:
            launcher, tile, queue = self.short, _SMALL_TILE, self.queue.data_ptr()
        elif self.small is not None and tokens <= _SMALL_ROWS:
            launcher, tile = self.small, _SMALL_TILE
        else:
            launcher, tile = self.large, _LARGE_TILE
            if self.large_claims:
                queue = self.queue.data_ptr()
        tiles = max_tiles_for(tokens, self.local_experts, tile)
        counters = self.counters
        if counters.device != device or tiles > counters.shape[1]:
            raise ValueError("The expert plan must cover every route tile on the input device")
        intermediate = fc1_w.shape[1]
        rows = torch.empty((routes, hidden), dtype=torch.bfloat16, device=device)
        permutation = torch.empty(routes, dtype=torch.int32, device=device)
        inter = torch.empty((routes, intermediate), dtype=torch.uint8, device=device)
        inter_sf = torch.empty(
            tiles * (intermediate // KBLK) * tile * 16, dtype=torch.uint8, device=device
        )
        launcher(
            _fp4_ptr(fc1_w.data_ptr()),
            _sf_ptr(fc1_s.data_ptr()),
            _fp4_ptr(fc2_w.data_ptr()),
            _sf_ptr(fc2_s.data_ptr()),
            Int32(self.local_experts),
            Int64(xq.data_ptr()),
            Int64(sf.data_ptr()),
            Int64(inter.data_ptr()),
            Int64(inter_sf.data_ptr()),
            Int64(rows.data_ptr()),
            Int64(ids.data_ptr()),
            Int64(permutation.data_ptr()),
            Int64(counters.data_ptr()),
            Int64(counters[1].data_ptr()),
            Int32(tokens),
            Int32(offset),
            Int32(self.num_sms),
            Int64(queue),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )
        return rows, permutation
