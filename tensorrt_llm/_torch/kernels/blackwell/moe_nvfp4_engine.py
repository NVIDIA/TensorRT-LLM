# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode MoE engine for NVFP4 experts: the routed experts of one rank in one persistent launch, FC1 -> SwiGLU ->
NVFP4 -> FC2 on the decode front's pre-routed tables, bit for bit the trtllm-gen FP4 MoE runner's un-finalized gemm2
rows: every MMA is block-scaled tcgen05 M128 x N n_max x K64 over the whole K in order, FC1's epilogue is trtllm-gen's
SwiGLU E2m1 epilogue operation for operation and FC2's is ``moe_lowm_fc2``'s (:func:`moe_nvfp4_engine`). Scheduling:
``moe_persistent_engine``.

``route_top_k`` / ``route_lists`` (compile time): the engine routes the call itself after its dependency wait, from
each token's top ``route_top_k`` keys of each of its ``route_lists`` 128-expert tiles (``moe_router_gemm``'s
``route_top_k`` epilogue), and writes the top-k ids, the BF16 weights and the pre-routed tables bit for bit as the
route front (``moe_route_front``) would.

`act_oai` (compile time): FC1's epilogue is trtllm-gen's clamped SwiGLU-OAI E2m1 epilogue (the runner's
`gemm1_alpha` / `gemm1_beta` / `gemm1_clamp_limit`, per expert), operation for operation as the tile-8 FC1 cubins
run it: on the FC1 accumulators, gate <= limit and up in [-limit, limit], then
`(up * a + beta * a) * gate * sigmoid(gate * a * alpha)` with `a` the expert's `output1_scale_gate_scalar`.
`fc2_zero_tail` (compile time): FC2's epilogue first adds the +0 of an FC2 cubin's zero-filled K tail (a -0
accumulator becomes +0), for a cubin whose tile K does not divide the intermediate size (`moe_lowm_fc2`'s).
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op as _dsl_op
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

from ...cute_dsl_utils import gmem_ptr
from .moe_bf16_engine import _butterfly_sum
from .moe_decode_front import (
    _bit,
    _div_bf16,
    _exp_tr,
    _key_val,
    _ld_shared,
    _ld_v4,
    _max_u32,
    _popc,
    _sel_eq,
    _sel_lt,
    _smem_addr,
    _st_b16,
    _st_shared,
    _sub,
)
from .moe_persistent_engine import (
    EPI_BAR,
    EPI_GROUPS,
    EPI_WARP0,
    LOG2E,
    NUM_ACC,
    QD,
    THREADS,
    TILE_M,
    PersistentMoeEngine,
    Release,
    launch,
    new_state,
    ring_smem_bytes,
)
from .ptx_helpers import (
    _add_rn,
    _bar_sync,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_commit,
    _ex2,
    _ld_nc_f32,
    _ld_s32,
    _mul_rn,
    _policy_evict_first,
    _policy_evict_last,
    _rcp,
    _scale_pack_bf16x2,
    _st_global_b32,
    _st_global_b32_hint,
    s2t_copy,
    sum_tree,
)


@_dsl_op
def _ld_u16(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _llvm.inline_asm(
            _T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 t; ld.global.u16 t, [$1]; cvt.u32.u16 $0, t; }",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@_dsl_op
def _st_u16(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@_dsl_op
def _red_or_shared(saddr: Int32, mask: Int32, *, loc=None, ip=None) -> None:
    _llvm.inline_asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), mask.ir_value(loc=loc, ip=ip)],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@_dsl_op
def _ctz_u32(v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _llvm.inline_asm(
            _T.i32(),
            [v.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@_dsl_op
def _ld_shared_i32(saddr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _llvm.inline_asm(
            _T.i32(),
            [saddr.ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@_dsl_op
def _st_shared_i32(saddr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _llvm.inline_asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


SF_VEC = 16
SEG_CAP = 512  # segments per call (experts x row chunks); >= 128 + m * top_k / n_max for every supported m
RCP6 = 0.16666667163372039795  # fp32(1 / 6)
N_MAX = (16, 24, 32, 64)  # MMA N (rows per segment) the engine compiles for
MAX_LOCAL_EXPERTS = (
    128  # per-expert scalars and segment tables are staged for this many local experts
)
# Tokens of a routing call: two token-mask words per expert.
ROUTE_MAX_ROWS = 64
_ROUTE_BAR = EPI_BAR + EPI_GROUPS  # named barrier: the epilogue warps release the activation loader


def _tmem_alloc_cols(n_max: int, tile_k: int) -> int:
    """Power-of-two TMEM columns one CTA claims for ``n_max`` rows/segment and ``tile_k`` K/stage."""
    total = NUM_ACC * n_max + 8 * (tile_k // 64)
    cols = 32
    while cols < total:
        cols *= 2
    return cols


def route_error(top_k: int, lists: int) -> Optional[str]:
    """Why the engine cannot route from ``lists`` candidate lists of ``top_k`` keys per token, or None."""
    if top_k < 1 or lists < 1:
        return "route_top_k and route_lists must be positive"
    if top_k > 32:
        return "the weights' sum runs over the lanes of one warp: route_top_k <= 32"
    if (lists * top_k) % 4:
        return "a token's candidates load as 16-byte vectors: route_lists x route_top_k must be a multiple of 4"
    if ROUTE_MAX_ROWS * lists * top_k > 8 * THREADS:
        return f"the candidates of {ROUTE_MAX_ROWS} tokens load in two 16-byte vectors per thread"
    return None


def _route_scratch(top_k: int, lists: int) -> tuple:
    """Byte offsets of the routing scratch at the start of the activation ring, after the candidates: per local
    expert its token mask (two words), its first tile, then a sink word for the mask ORs of other ranks' picks."""
    masks = ROUTE_MAX_ROWS * lists * top_k * 4
    starts = masks + MAX_LOCAL_EXPERTS * 8
    return masks, starts, starts + MAX_LOCAL_EXPERTS * 4


__all__ = [
    "MAX_LOCAL_EXPERTS",
    "N_MAX",
    "ROUTE_MAX_ROWS",
    "MoeNvfp4Engine",
    "moe_nvfp4_engine",
    "new_state",
    "route_error",
]


# ----------------------------------------------------------------------------------------------------------------
# PTX helpers
# ----------------------------------------------------------------------------------------------------------------
def _st_global_u8(addr: Int64, v) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u8 [{$r0}], t; }", read_only_args=[addr, v]
    )


def _st_global_v2_b32(addr: Int64, v0, v1) -> None:
    cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, v0, v1])


def _st_global_v2_b32_hint(addr: Int64, v0, v1, pol: Int64) -> None:
    cute.arch.inline_ptx(
        "st.global.L2::cache_hint.v2.b32 [{$r0}], {{$r1}, {$r2}}, {$r3};",
        read_only_args=[addr, v0, v1, pol],
    )


def _policy_evict_normal() -> Int64:
    return cute.arch.inline_ptx(
        "createpolicy.fractional.L2::evict_normal.b64 {$w0}, 1.0;", write_only_types=[Int64]
    )


def _sel_i64(p: Int32, a: Int64, b: Int64) -> Int64:
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; selp.b64 {$w0}, {$r1}, {$r2}, q; }",
        write_only_types=[Int64],
        read_only_args=[p, a, b],
    )


def _cp_async_4(dst: Int32, src: Int64) -> None:
    cute.arch.inline_ptx(
        "cp.async.ca.shared.global [{$r0}], [{$r1}], 4;", read_only_args=[dst, src]
    )


def _redux_max_abs_f32(x):
    """max over the warp of |x| (redux.sync.max.abs.f32, sm_100a+); NaN inputs are ignored like fmax."""
    return cute.arch.inline_ptx(
        "redux.sync.max.abs.f32 {$w0}, {$r0}, 0xffffffff;",
        write_only_types=[cutlass.Float32],
        read_only_args=[x],
    )


def _ballot(p):
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; vote.sync.ballot.b32 {$w0}, q, 0xffffffff; }",
        write_only_types=[Int32],
        read_only_args=[p],
    )


def _fma_rn(a, b, c):
    return cute.arch.inline_ptx(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[cutlass.Float32],
        read_only_args=[a, b, c],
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


def _min_sel_f32(x, lim):
    """x > lim ? lim : x (the clamped SwiGLU's upper select, as the FC1 cubins compare)."""
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.gt.ftz.f32 q, {$r0}, {$r1}; selp.f32 {$w0}, {$r1}, {$r0}, q; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[x, lim],
    )


def _max_sel_f32(x, lo):
    """x < lo ? lo : x (the clamped SwiGLU's lower select, as the FC1 cubins compare: NaN keeps x)."""
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.geu.ftz.f32 q, {$r0}, {$r1}; selp.f32 {$w0}, {$r0}, {$r1}, q; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[x, lo],
    )


def _neg_f32(x):
    return cute.arch.inline_ptx(
        "neg.f32 {$w0}, {$r0};", write_only_types=[cutlass.Float32], read_only_args=[x]
    )


def _scale_pack_bf16x2_tail(lo, hi, s):
    """`_scale_pack_bf16x2` after the +0 of an FC2 cubin's zero-filled K-tail MMAs (`moe_lowm_fc2`'s)."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 a, b; add.rn.f32 a, {$r0}, 0f00000000; add.rn.f32 b, {$r1}, 0f00000000;"
        " mul.rn.f32 a, a, {$r2}; mul.rn.f32 b, b, {$r2}; cvt.rn.satfinite.bf16x2.f32 {$w0}, b, a; }",
        write_only_types=[Int32],
        read_only_args=[lo, hi, s],
    )


def _sel_f32(p, a, b):
    """p != 0 ? a : b."""
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; selp.f32 {$w0}, {$r1}, {$r2}, q; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[p, a, b],
    )


def _cp_async_16_zero(dst: Int32, src: Int64) -> None:
    """16 zero bytes at dst through the cp.async path (src-size 0: nothing is read), so they complete on the stage's
    barrier like the stage's other copies."""
    cute.arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, 0;", read_only_args=[dst, src]
    )


def _cp_async_4_zero(dst: Int32, src: Int64) -> None:
    """4 zero bytes at dst through the cp.async path (src-size 0)."""
    cute.arch.inline_ptx(
        "cp.async.ca.shared.global [{$r0}], [{$r1}], 4, 0;", read_only_args=[dst, src]
    )


def _st_shared_v4(addr, a, b, c, d) -> None:
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d]
    )


def _bar_arrive(bar_id, n: int) -> None:
    """Arrive on named barrier bar_id (a register) over n threads without waiting."""
    cute.arch.inline_ptx(f"bar.arrive {{$r0}}, {n};", read_only_args=[bar_id])


def _fence_gpu() -> None:
    cute.arch.inline_ptx("fence.acq_rel.gpu;")


def _max_tree(keys: list):
    """The largest of ``keys`` (unsigned) as a pairwise tree: max(max(k0, k1), max(k2, k3)) for four."""
    if len(keys) == 1:
        return keys[0]
    half = (len(keys) + 1) // 2
    return _max_u32(_max_tree(keys[:half]), _max_tree(keys[half:]))


def _fence_cta_after(dep) -> None:
    """fence.acq_rel.cta, issued once dep is computed."""
    cute.arch.inline_ptx(
        "{ .reg .b32 d; mov.b32 d, {$r0}; fence.acq_rel.cta; }", read_only_args=[dep]
    )


def smem_views(storage):
    """Tensor views of the engine's shared-memory int32 arrays (dynamic indexing): nseg, wsum, exp_e, exp_y0,
    exp_lim, seg_e, seg_r0, seg_n, tok."""

    def view(mr, n):
        return mr.get_tensor(cute.make_layout(n))

    return (
        view(storage.nseg, 4),
        view(storage.wsum, 12),
        view(storage.exp_e, 128),
        view(storage.exp_y0, 129),
        view(storage.exp_lim, 128),
        view(storage.seg_e, SEG_CAP),
        view(storage.seg_r0, SEG_CAP),
        view(storage.seg_n, SEG_CAP),
        view(storage.tok, 128),
    )


# ----------------------------------------------------------------------------------------------------------------
class MoeNvfp4Engine(PersistentMoeEngine):
    """Compile-time configuration: ``n_max`` (MMA N, rows per segment), ``num_stages`` (ring depth), ``tile`` (the
    routing tables' token tile), and ``tile_k`` (K per ring stage).
    ``release_after_wait`` selects the PDL release point. True selects ``Release.AFTER_WAIT`` and False selects
    ``Release.POOL_SPENT``. Use -1 to disable early release.
    Set ``route_top_k`` and ``route_lists`` to zero for supplied tables. Otherwise the engine routes the call.
    ``act_oai`` and ``fc2_zero_tail`` select the FC1 and FC2 epilogue variants that the module doc describes.

    The scheduler queues an FC2 unit once its segment's FC1 counter is complete. Warps: 0 weight TMA, 1 activation
    loader, 2 MMA, 3 unit scheduler, 4-11 two epilogue groups taking alternate units.

    Routing: every CTA merges each token's candidate lists and derives the experts' rows and segments
    (:meth:`_route_prologue`); its epilogue warps then write their CTA's share of the routing outputs and the CTA's
    own permuted index -> token copy, which its activation loader waits for (:meth:`_route_deferred`)."""

    fc2_wait_in_scheduler = True
    # FC2 over an intermediate size that is a multiple of 128 but not of tile_k (Qwen3.8's 640 at tile_k 256): the
    # last stage's weights and scales past K are TMA zero fill, its activation chunks and scale words cp.async zero
    # fill, so its MMAs add zero products, as the trtllm-gen FC2 cubin's zero-filled K tile does.
    k2_tail_ok = True

    def __init__(
        self,
        hidden: int,
        inter: int,
        n_max: int,
        num_stages: int,
        tile: int,
        tile_k: int,
        release_after_wait: bool | int,
        route_top_k: int = 0,
        route_lists: int = 0,
        fc2_wait_in_scheduler: bool = True,
        vec_fc1_store: bool = False,
        vec_fc2_store: bool = False,
        fast_k2_tail: bool = False,
        weight_evict_first: bool = True,
        smart_evict: bool = False,
        fc2_chunk: int = 1,
        ctas_per_sm: int = 1,
        pf_ktiles: int = 0,
        pf_units: int = 1,
        ownk_rows: int = 0,
        ownk_top_k: int = 10,
        ownk_max_exp: int = 64,
        act_oai: bool = False,
        fc2_zero_tail: bool = False,
    ):
        assert tile_k in (256, 512) and n_max in N_MAX
        super().__init__(hidden, inter, n_max, num_stages, tile_k)
        self.act_oai = act_oai
        self.fc2_zero_tail = fc2_zero_tail
        self.fc2_wait_in_scheduler = fc2_wait_in_scheduler
        self.vec_fc1_store = vec_fc1_store
        self.vec_fc2_store = vec_fc2_store
        self.fast_k2_tail = fast_k2_tail
        self.weight_evict_first = weight_evict_first
        self.smart_evict = smart_evict
        self.fc2_chunk = fc2_chunk
        self.ctas_per_sm = ctas_per_sm
        if not 0 <= pf_ktiles <= self.k1_tiles:
            raise ValueError(f"pf_ktiles must be in [0, {self.k1_tiles}], got {pf_ktiles}")
        if pf_units < 0:
            raise ValueError(f"pf_units must be nonnegative, got {pf_units}")
        self.pf_ktiles = pf_ktiles
        self.pf_units = pf_units
        self.ownk_rows = ownk_rows
        self.ownk_top_k = ownk_top_k
        self.ownk_max_exp = ownk_max_exp
        self.ownk_mw = (ownk_rows + 31) // 32 if ownk_rows > 0 else 1
        self.release = (
            None
            if release_after_wait == -1
            else (Release.AFTER_WAIT if release_after_wait else Release.POOL_SPENT)
        )
        self.route = route_top_k > 0
        self.route_top_k = route_top_k
        self.route_lists = route_lists
        self.tile = tile
        self.groups = inter // 64  # 4-scale groups per intermediate row (8x4 layout)
        self.sfb_n = 128
        self.b_stage_bytes = n_max * tile_k // 2
        self.sfb_stage_bytes = self.sfb_n * (tile_k // SF_VEC)
        self.kchunks = tile_k // 32  # 16-byte chunks of one activation row per stage
        self.kgroups = tile_k // 64  # 4-scale groups per row per stage
        if self.route:
            err = route_error(route_top_k, route_lists)
            assert err is None, err
            self.route_masks, self.route_starts, self.route_sink = _route_scratch(
                route_top_k, route_lists
            )
            assert num_stages * self.b_stage_bytes >= self.route_sink + 4, "route scratch"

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
        p2t_addr: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        max_ctas: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        act_alpha_addr: Int64,
        act_beta_addr: Int64,
        act_limit_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        out_addr: Int64,
        state_addr: Int64,
        num_experts: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
        cand_addr: Optional[Int64] = None,
        ids_addr: Optional[Int64] = None,
        wts_addr: Optional[Int64] = None,
        e2p_addr: Optional[Int64] = None,
        npad_addr: Optional[Int64] = None,
        p2tp_addr: Optional[Int64] = None,
        m_rows: Optional[Int32] = None,
        local_start: Optional[Int32] = None,
    ):
        # route only: the candidates, the routing outputs (ids, weights, e2p, padded row count), the CTAs' permuted
        # index -> token copies [grid, p2t rows], the call's tokens and the rank's first expert
        e = num_experts
        self.a_dtype = w1_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        self.sf_dtype = w1sf_ptr.value_type
        w_probe = cute.make_tensor(
            w1_ptr, cute.make_ordered_layout((2 * self.inter, self.hidden, e), order=(1, 0, 2))
        )
        b_probe = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((self.n_max, self.tile_k, 1), order=(1, 0, 2))
        )
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(w_probe).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b_probe).mma_major_mode()
        self._setup()
        a1, t1, a1s, t1s = self._a_atoms(w1_ptr, w1sf_ptr, 2 * self.inter, self.hidden, e)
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
            p2t_addr,
            batch_addr,
            limit_addr,
            nctas_addr,
            max_ctas,
            scale_c_addr,
            alpha1_addr,
            alpha2_addr,
            act_alpha_addr,
            act_beta_addr,
            act_limit_addr,
            h_addr,
            hsf_addr,
            out_addr,
            state_addr,
            num_experts,
            cand_addr,
            ids_addr,
            wts_addr,
            e2p_addr,
            npad_addr,
            p2tp_addr,
            m_rows,
            local_start,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.ctas_per_sm,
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
        p2t_addr: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        max_ctas: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        act_alpha_addr: Int64,
        act_beta_addr: Int64,
        act_limit_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        out_addr: Int64,
        state_addr: Int64,
        n_exp: Int32,
        cand_addr: Optional[Int64] = None,
        ids_addr: Optional[Int64] = None,
        wts_addr: Optional[Int64] = None,
        e2p_addr: Optional[Int64] = None,
        npad_addr: Optional[Int64] = None,
        p2tp_addr: Optional[Int64] = None,
        m_rows: Optional[Int32] = None,
        local_start: Optional[Int32] = None,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages
        NT = THREADS

        # Alpha, beta and clamp limit per expert (act_oai).
        act_words = 3 * 128 if self.act_oai else 1

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NUM_ACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            nseg: cute.struct.MemRange[cutlass.Int32, 4]
            wsum: cute.struct.MemRange[cutlass.Int32, 12]
            wsplit: cute.struct.MemRange[cutlass.Int32, 12]
            exp_e: cute.struct.MemRange[cutlass.Int32, 128]
            exp_y0: cute.struct.MemRange[cutlass.Int32, 129]
            exp_lim: cute.struct.MemRange[cutlass.Int32, 128]
            seg_e: cute.struct.MemRange[cutlass.Int32, SEG_CAP]
            seg_r0: cute.struct.MemRange[cutlass.Int32, SEG_CAP]
            seg_n: cute.struct.MemRange[cutlass.Int32, SEG_CAP]
            tok: cute.struct.MemRange[cutlass.Int32, 128]
            uq: cute.struct.MemRange[cutlass.Int32, QD]
            q_bars: cute.struct.MemRange[cutlass.Int64, 3 * QD]
            ex_a1: cute.struct.MemRange[cutlass.Float32, 128]
            ex_c: cute.struct.MemRange[cutlass.Float32, 128]
            ex_a2: cute.struct.MemRange[cutlass.Float32, 128]
            ownk_mask: cute.struct.MemRange[
                cutlass.Int32, self.ownk_max_exp * self.ownk_mw if self.ownk_rows > 0 else 1
            ]
            ownk_r0: cute.struct.MemRange[cutlass.Int32, 128 if self.ownk_rows > 0 else 1]
            ex_act: cute.struct.MemRange[cutlass.Float32, act_words]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_nseg, s_wsum, s_exp_e, s_exp_y0, s_exp_lim, s_seg_e, s_seg_r0, s_seg_n, s_tok = (
            smem_views(storage)
        )
        s_wsplit = storage.wsplit.get_tensor(cute.make_layout(12))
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
        if cutlass.const_expr(self.route):
            # each token's merged keys, descending
            s_pick = smem.allocate_tensor(
                Int32, cute.make_layout(ROUTE_MAX_ROWS * self.route_top_k), byte_alignment=16
            )
        sb_base = sB.iterator.toint()
        sfb_base = sSFB.iterator.toint()
        route_done = None
        if cutlass.const_expr(self.route or self.ownk_rows > 0):
            # Completes once every epilogue thread wrote its routing outputs, which the MoE-output all-reduce reads
            # before (Lamport FC2) or without its dependency wait: the scheduler releases the dependents after it.
            route_done = smem.allocate_tensor(
                cutlass.Int64, cute.make_layout(1), byte_alignment=8
            ).iterator
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(route_done, 128 * EPI_GROUPS)
                cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)

        s_a1 = storage.ex_a1.get_tensor(cute.make_layout(128))
        s_c = storage.ex_c.get_tensor(cute.make_layout(128))
        s_a2 = storage.ex_a2.get_tensor(cute.make_layout(128))
        s_act = storage.ex_act.get_tensor(cute.make_layout(act_words))
        if tidx >= 128:
            if tidx < 256:
                ei = tidx - 128
                if ei < n_exp:
                    # weights' constants: not written by the previous kernel, so read before the dependency wait
                    s_a1[ei] = _ld_nc_f32(alpha1_addr + Int64(ei) * 4)
                    s_c[ei] = _ld_nc_f32(scale_c_addr + Int64(ei) * 4)
                    s_a2[ei] = _ld_nc_f32(alpha2_addr + Int64(ei) * 4)
                    if cutlass.const_expr(self.act_oai):
                        # SwiGLU-OAI alpha, beta and clamp limit per expert, constant like the scales.
                        s_act[ei] = _ld_nc_f32(act_alpha_addr + Int64(ei) * 4)
                        s_act[128 + ei] = _ld_nc_f32(act_beta_addr + Int64(ei) * 4)
                        s_act[256 + ei] = _ld_nc_f32(act_limit_addr + Int64(ei) * 4)
        s_ownk_mask_ptr = Int32(storage.ownk_mask.data_ptr().toint())
        s_ownk_r0 = storage.ownk_r0.get_tensor(cute.make_layout(128 if self.ownk_rows > 0 else 1))
        if cutlass.const_expr(self.ownk_rows > 0):
            mask_words: cutlass.Constexpr = self.ownk_max_exp * self.ownk_mw
            for _zi in cutlass.range_constexpr(-(-mask_words // NT)):
                _idx = tidx + _zi * NT
                if _idx < mask_words:
                    _st_shared_i32(s_ownk_mask_ptr + _idx * 4, Int32(0))
        if cutlass.const_expr(self.pf_ktiles > 0):
            if warp_idx == 0:
                _thr_p = tiled_mma.get_slice(0)
                _acl_p = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
                _g1_p = cute.local_tile(mA1, (TILE_M, self.tile_k), (None, None, None))
                _, _t1g_p = cpasync.tma_partition(
                    tma_a1,
                    0,
                    _acl_p,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(_thr_p.partition_A(_g1_p), 0, 3),
                )
                for _pu in cutlass.range_constexpr(self.pf_units):
                    _u = bidx + Int32(_pu) * gdx
                    _ex = _u // Int32(self.m1_tiles)
                    _mt = _u % Int32(self.m1_tiles)
                    if _ex < n_exp:
                        for _pkt in cutlass.range_constexpr(self.pf_ktiles):
                            cute.prefetch(tma_a1, _t1g_p[(None, _mt, _pkt, _ex)])
        # gen is loaded here and used after the table scan, so its latency overlaps the scan's loads
        gen = self.wait_dependency(state_addr, route_done)

        # tiles per n_max rows: an expert splits iff the tile RT after its first is still its own
        RT = (
            self.n_max // self.tile
            if self.n_max % self.tile == 0 and self.n_max >= self.tile
            else 0
        )
        if cutlass.const_expr(self.route):
            nexp, anysplit = self._route_prologue(
                cand_addr,
                m_rows,
                local_start,
                n_exp,
                s_exp_e,
                s_exp_y0,
                s_exp_lim,
                s_wsum,
                s_pick,
                tidx,
                lane,
                sb_base,
            )
        elif cutlass.const_expr(self.ownk_rows > 0):
            mw_c: cutlass.Constexpr = self.ownk_mw
            tk_c: cutlass.Constexpr = self.ownk_top_k
            tot_picks: cutlass.Constexpr = self.ownk_rows * tk_c
            cute.arch.barrier()
            for _pi in cutlass.range_constexpr(-(-tot_picks // NT)):
                _i = tidx + _pi * NT
                if _i < tot_picks:
                    _tok = _i // tk_c
                    _kk = _i - _tok * tk_c
                    _eid = _ld_u16(cand_addr + Int64(_tok * 24 + _kk) * 2)
                    _lid = _eid - local_start
                    if _lid >= Int32(0):
                        if _lid < n_exp:
                            _red_or_shared(
                                s_ownk_mask_ptr + (_lid * mw_c + (_tok >> 5)) * 4,
                                Int32(1) << (_tok & 31),
                            )
            cute.arch.barrier()
            if warp_idx == 0:
                ec_per_lane: cutlass.Constexpr = -(-self.ownk_max_exp // 32)
                e_cnt = cute.make_rmem_tensor((ec_per_lane,), Int32)
                e_nseg = cute.make_rmem_tensor((ec_per_lane,), Int32)
                my_seg = Int32(0)
                for _qi in cutlass.range_constexpr(ec_per_lane):
                    _e = lane * ec_per_lane + _qi
                    _c = Int32(0)
                    if _e < n_exp:
                        for _w in cutlass.range_constexpr(mw_c):
                            _c = _c + _popc(_ld_shared_i32(s_ownk_mask_ptr + (_e * mw_c + _w) * 4))
                    e_cnt[_qi] = _c
                    _ns = (_c + Int32(self.n_max - 1)) // Int32(self.n_max)
                    e_nseg[_qi] = _ns
                    my_seg = my_seg + _ns
                incl_s = my_seg
                for _off in (1, 2, 4, 8, 16):
                    _t = cute.arch.shuffle_sync_up(incl_s, _off)
                    if lane >= _off:
                        incl_s = incl_s + _t
                base_s = incl_s - my_seg
                for _qi in cutlass.range_constexpr(ec_per_lane):
                    _e = lane * ec_per_lane + _qi
                    _c = e_cnt[_qi]
                    _ns = e_nseg[_qi]
                    if _e < n_exp:
                        _r0_e = base_s * Int32(self.n_max)
                        s_ownk_r0[_e] = _r0_e
                        for _s in cutlass.range(_ns, unroll=1):
                            _seg = base_s + _s
                            _rem = _c - _s * Int32(self.n_max)
                            s_seg_e[_seg] = _e
                            s_seg_r0[_seg] = _r0_e + _s * Int32(self.n_max)
                            s_seg_n[_seg] = cutlass.min(Int32(self.n_max), _rem)
                    base_s = base_s + _ns
                if lane == 31:
                    s_nseg[0] = incl_s
            nexp = Int32(0)
            anysplit = Int32(0)
        else:
            # ---- expert segments from the tile tables (whole CTA). Per 256 tiles one round of independent loads: the
            # tile's expert, its neighbours' and its row limit; a tile starts an expert if its expert differs from the
            # previous tile's and ends one if it differs from the next tile's (the end tile's limit closes the expert).
            n_tiles = _ld_s32(nctas_addr)
            warp_in = tidx // 32
            lane_lt = (Int32(1) << lane) - Int32(1)
            nexp = Int32(0)
            base = Int32(0)
            more = Int32(1)
            anysplit = Int32(0)  # some expert has more than n_max rows
            while more != 0:
                y = base + tidx
                bc = Int32(-1)
                bp = Int32(-1)
                bn = Int32(-1)
                br = Int32(-2)
                lim = Int32(0)
                if y < max_ctas:
                    bc = _ld_s32(batch_addr + Int64(y) * 4)
                    lim = _ld_s32(limit_addr + Int64(y) * 4)
                    if y > 0:
                        bp = _ld_s32(batch_addr + Int64(y - 1) * 4)
                    if y + 1 < max_ctas:
                        bn = _ld_s32(batch_addr + Int64(y + 1) * 4)
                    if cutlass.const_expr(RT > 0):
                        if y + RT < max_ctas:
                            br = _ld_s32(batch_addr + Int64(y + RT) * 4)
                nt = cutlass.min(n_tiles, max_ctas)
                start = Int32(0)
                end = Int32(0)
                spl = Int32(0)
                if y < nt:
                    if bc != bp:
                        start = Int32(1)
                        if cutlass.const_expr(RT > 0):
                            if y + RT < nt:
                                if br == bc:
                                    spl = Int32(1)
                    if bn != bc:
                        end = Int32(1)
                    if y + 1 == nt:
                        end = Int32(1)
                bal = _ballot(start)
                sbal = Int32(0)
                if cutlass.const_expr(RT > 0):
                    sbal = _ballot(spl)
                pre = _popc(bal & lane_lt)
                if lane == 0:
                    s_wsum[warp_in] = _popc(bal)
                    if cutlass.const_expr(RT > 0):
                        s_wsplit[warp_in] = sbal
                cute.arch.barrier()
                off = Int32(0)
                tot = Int32(0)
                for w in cutlass.range_constexpr(NT // 32):
                    v = s_wsum[w]
                    if w < warp_in:
                        off = off + v
                    tot = tot + v
                    if cutlass.const_expr(RT > 0):
                        anysplit = anysplit | s_wsplit[w]
                incl = nexp + off + pre + start  # experts started at or before tile y
                if start != 0:
                    s_exp_e[incl - 1] = bc
                    s_exp_y0[incl - 1] = y
                if end != 0:
                    s_exp_lim[incl - 1] = lim
                nexp = nexp + tot
                base = base + NT
                more = Int32(0)
                if base < nt:
                    more = Int32(1)
                cute.arch.barrier()
        # split experts into segments of <= n_max rows: with no expert above n_max rows the segments are the experts,
        # written by every thread in one step; else warp 0 (4 experts per lane, warp prefix of the chunk counts)
        slow = Int32(1)
        if cutlass.const_expr(RT > 0 and self.ownk_rows == 0):
            if anysplit == 0:
                slow = Int32(0)
                for xi in cutlass.range(tidx, nexp, NT, unroll=1):
                    r0f = s_exp_y0[xi] * self.tile
                    s_seg_e[xi] = s_exp_e[xi]
                    s_seg_r0[xi] = r0f
                    s_seg_n[xi] = s_exp_lim[xi] - r0f
                if tidx == 0:
                    s_nseg[0] = nexp
        if cutlass.const_expr(self.ownk_rows == 0):
            if warp_idx + Int32(32) * (Int32(1) - slow) == 0:
                cnts = cute.make_rmem_tensor((4,), Int32)
                mysum = Int32(0)
                for qi in cutlass.range_constexpr(4):
                    xi = lane * 4 + qi
                    c = Int32(0)
                    if xi < nexp:
                        c = (
                            s_exp_lim[xi] - s_exp_y0[xi] * self.tile + (self.n_max - 1)
                        ) // self.n_max
                    cnts[qi] = c
                    mysum = mysum + c
                incl = mysum
                for off2 in (1, 2, 4, 8, 16):
                    t = cute.arch.shuffle_sync_up(incl, off2)
                    if lane >= off2:
                        incl = incl + t
                pos = incl - mysum
                for qi in cutlass.range_constexpr(4):
                    xi = lane * 4 + qi
                    if xi < nexp:
                        r0 = s_exp_y0[xi] * self.tile
                        rows = s_exp_lim[xi] - r0
                        for ch in cutlass.range(cnts[qi], unroll=1):
                            s_seg_e[pos] = s_exp_e[xi]
                            s_seg_r0[pos] = r0 + ch * self.n_max
                            s_seg_n[pos] = cutlass.min(rows - ch * self.n_max, self.n_max)
                            pos = pos + 1
                if lane == 31:
                    s_nseg[0] = incl
        cute.arch.barrier()
        nseg = s_nseg[0]
        cnt_base, pool_addr, u1, u2, n1 = self.begin_call(state_addr, gen, nseg, bidx, tidx, gdx)
        p2t_ld = p2t_addr
        if cutlass.const_expr(self.route):
            # the activation loader reads this CTA's own copy, which this CTA's epilogue warps write
            p2t_rows = (max_ctas + Int32(1)) * Int32(self.tile)
            p2t_ld = p2tp_addr + Int64(bidx) * Int64(p2t_rows) * Int64(4)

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
                nseg,
            )
        elif warp_idx == 1:
            if cutlass.const_expr(self.route):
                _bar_sync(Int32(_ROUTE_BAR), 32 + 128 * EPI_GROUPS)
            self.load_b(
                ab_full,
                ab_empty,
                s_seg_e,
                s_seg_r0,
                s_seg_n,
                s_tok,
                s_ownk_mask_ptr,
                s_ownk_r0,
                sb_base,
                sfb_base,
                xq_addr,
                xsf_addr,
                p2t_ld,
                h_addr,
                hsf_addr,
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
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                s_q,
                q_full,
                u1,
            )
        elif warp_idx == 3:
            if cutlass.const_expr(self.fc2_chunk > 1):
                self._scheduler_chunked(
                    s_q, q_full, n1, u1, u2, bidx, gdx, pool_addr, cnt_base, lane, route_done
                )
            else:
                self.scheduler(
                    s_q, q_full, n1, u1, u2, bidx, gdx, pool_addr, cnt_base, lane, route_done
                )
        elif warp_idx >= EPI_WARP0:
            if cutlass.const_expr(self.route):
                self._route_deferred(
                    s_pick,
                    s_wsum,
                    sb_base,
                    ids_addr,
                    wts_addr,
                    e2p_addr,
                    p2t_addr,
                    p2t_ld,
                    batch_addr,
                    limit_addr,
                    nctas_addr,
                    npad_addr,
                    m_rows,
                    local_start,
                    n_exp,
                    tidx - Int32(EPI_WARP0 * 32),
                    bidx,
                    gdx,
                )
                _fence_gpu()
                cute.arch.mbarrier_arrive(route_done)
            if cutlass.const_expr(self.ownk_rows > 0):
                self._write_ownk_e2p_wts(
                    cand_addr,
                    wts_addr,
                    e2p_addr,
                    local_start,
                    n_exp,
                    s_ownk_mask_ptr,
                    s_ownk_r0,
                    tidx,
                    bidx,
                )
                # Only CTA 0 publishes packed routing. Every CTA has its own
                # scheduler and must complete its local release barrier.
                if bidx == 0:
                    _fence_gpu()
                cute.arch.mbarrier_arrive(route_done)
            self.epilogue(
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                s_seg_e,
                s_seg_r0,
                s_seg_n,
                s_a1,
                s_c,
                s_a2,
                s_act,
                h_addr,
                hsf_addr,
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

    # ------------------------------------------------------------------------------------------------------------
    @cute.jit
    def _write_ownk_e2p_wts(
        self,
        cand_addr,
        wts_addr,
        e2p_addr,
        local_start,
        n_exp,
        s_ownk_mask_ptr,
        s_ownk_r0,
        tidx,
        bidx,
    ):
        if bidx == 0:
            mw_e: cutlass.Constexpr = self.ownk_mw
            tk_e: cutlass.Constexpr = self.ownk_top_k
            ep_t: cutlass.Constexpr = 128 * EPI_GROUPS
            tot_e: cutlass.Constexpr = self.ownk_rows * tk_e
            etid = tidx - 128
            for _ei in cutlass.range_constexpr(-(-tot_e // ep_t)):
                _idx = etid + _ei * ep_t
                if _idx < tot_e:
                    _tok = _idx // tk_e
                    _kk = _idx - _tok * tk_e
                    _eid = _ld_u16(cand_addr + Int64(_tok * 24 + _kk) * 2)
                    _w16 = _ld_u16(cand_addr + Int64(_tok * 24 + tk_e + _kk) * 2)
                    _st_u16(wts_addr + Int64(_idx) * 2, _w16)
                    _lid = _eid - local_start
                    _perm = Int32(-1)
                    if _lid >= Int32(0):
                        if _lid < n_exp:
                            _tw = _tok >> 5
                            _tb = _tok & 31
                            _rank = Int32(0)
                            for _w in cutlass.range_constexpr(mw_e):
                                if _w < _tw:
                                    _rank = _rank + _popc(
                                        _ld_shared_i32(s_ownk_mask_ptr + (_lid * mw_e + _w) * 4)
                                    )
                            _bm = _ld_shared_i32(s_ownk_mask_ptr + (_lid * mw_e + _tw) * 4)
                            _below = (Int32(1) << _tb) - Int32(1)
                            _rank = _rank + _popc(_bm & _below)
                            _perm = s_ownk_r0[_lid] + _rank
                    _st_global_b32(e2p_addr + Int64(_idx) * 4, _perm)

    @cute.jit
    def _route_prologue(
        self,
        cand_addr: Int64,
        m_rows: Int32,
        local_start: Int32,
        n_exp: Int32,
        s_exp_e,
        s_exp_y0,
        s_exp_lim,
        s_wsum,
        s_pick,
        tidx,
        lane,
        sb_base,
    ):
        """Routing, whole CTA, after the dependency wait: each token's top ``route_top_k`` keys merged from its
        ``route_lists`` descending lists (s_pick), every local expert's token mask and first tile (sB scratch), and the
        experts with rows in exp_e / exp_y0 / exp_lim as the tile-table scan leaves them. Returns (experts with rows,
        some expert above n_max rows); s_wsum[0] holds the call's tiles."""
        NT: cutlass.Constexpr = THREADS
        TK: cutlass.Constexpr = self.route_top_k
        NL: cutlass.Constexpr = self.route_lists
        tile: cutlass.Constexpr = self.tile
        cbase = Int32(sb_base)
        mask_base = cbase + Int32(self.route_masks)
        start_base = cbase + Int32(self.route_starts)
        sink = cbase + Int32(self.route_sink)
        key_base = _smem_addr(s_pick.iterator)
        warp_in = tidx // Int32(32)
        # one round of loads: the m x NL x TK keys as 16-byte vectors (at most two per thread), both issued before
        # the first store, so the copy pays one L2 round trip; the masks are zeroed meanwhile
        nv = m_rows * Int32(NL * TK // 4)
        i0 = tidx
        i1 = tidx + Int32(NT)
        a0 = Int32(0)
        b0 = Int32(0)
        c0 = Int32(0)
        d0 = Int32(0)
        a1 = Int32(0)
        b1 = Int32(0)
        c1 = Int32(0)
        d1 = Int32(0)
        if i0 < nv:
            a0, b0, c0, d0 = _ld_v4(cand_addr + Int64(i0) * Int64(16))
        if i1 < nv:
            a1, b1, c1, d1 = _ld_v4(cand_addr + Int64(i1) * Int64(16))
        for i in cutlass.range(tidx, 2 * MAX_LOCAL_EXPERTS, NT, unroll=1):
            _st_shared(mask_base + i * Int32(4), Int32(0))
        if i0 < nv:
            _st_shared_v4(cbase + i0 * Int32(16), a0, b0, c0, d0)
        if i1 < nv:
            _st_shared_v4(cbase + i1 * Int32(16), a1, b1, c1, d1)
        cute.arch.barrier()
        # one thread per token merges its NL lists: each keeps its head and next key in registers; the list whose
        # head is picked advances. A list whose keys are all used reads past its end, a value that could only become
        # a head after pick TK + 1. Picks stay in registers until their stores and mask ORs after the loop.
        t = tidx
        if t < m_rows:
            p = [cbase + t * Int32(NL * TK * 4)]
            for j in cutlass.range_constexpr(1, NL):
                p.append(p[0] + Int32(j * TK * 4))
            h = [_ld_shared(p[j]) for j in range(NL)]
            n = [_ld_shared(p[j] + Int32(4)) for j in range(NL)]
            gk = []
            for k in cutlass.range_constexpr(TK):
                g = _max_tree(h)
                gk.append(g)
                if cutlass.const_expr(k < TK - 1):
                    p = [_sel_eq(h[j], g, p[j] + Int32(4), p[j]) for j in range(NL)]
                    h = [_sel_eq(h[j], g, n[j], h[j]) for j in range(NL)]
                    n = [_ld_shared(p[j] + Int32(4)) for j in range(NL)]
            kb = key_base + t * Int32(TK * 4)
            mrow = mask_base + (t // Int32(32)) * Int32(4)
            mbit = _bit(t % Int32(32))
            for k in cutlass.range_constexpr(TK):
                _st_shared(kb + Int32(4 * k), gk[k])
            for k in cutlass.range_constexpr(TK):
                lid = Int32(65535) - (gk[k] & Int32(65535)) - local_start
                _red_or_shared(_sel_lt(lid, n_exp, mrow + lid * Int32(8), sink), mbit)
        cute.arch.barrier()
        # warp 0, local experts 4 lane .. 4 lane + 3: rows, tiles, first tile, and the experts with rows in order, from
        # one warp scan of (tiles << 16 | experts with rows)
        if warp_in == Int32(0):
            cn = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
            pk = Int32(0)
            bigl = Int32(0)
            for qi in cutlass.range_constexpr(4):
                e = lane * Int32(4) + Int32(qi)
                c = Int32(0)
                if e < n_exp:
                    c = _popc(_ld_shared(mask_base + e * Int32(8))) + _popc(
                        _ld_shared(mask_base + e * Int32(8) + Int32(4))
                    )
                cn[qi] = c
                pk = (
                    pk
                    + (((c + Int32(tile - 1)) // Int32(tile)) << Int32(16))
                    + _sel_lt(Int32(0), c, Int32(1), Int32(0))
                )
                bigl = bigl | _sel_lt(Int32(self.n_max), c, Int32(1), Int32(0))
            incl = pk
            for off2 in (1, 2, 4, 8, 16):
                u = cute.arch.shuffle_sync_up(incl, off2)
                if lane >= off2:
                    incl = incl + u
            exl = incl - pk
            toff = exl >> Int32(16)
            aoff = exl & Int32(65535)
            for qi in cutlass.range_constexpr(4):
                e = lane * Int32(4) + Int32(qi)
                c = cn[qi]
                if e < n_exp:
                    _st_shared(start_base + e * Int32(4), toff)
                if c > Int32(0):
                    s_exp_e[aoff] = e
                    s_exp_y0[aoff] = toff
                    s_exp_lim[aoff] = toff * Int32(tile) + c
                aoff = aoff + _sel_lt(Int32(0), c, Int32(1), Int32(0))
                toff = toff + (c + Int32(tile - 1)) // Int32(tile)
            bbal = _ballot(bigl)
            if lane == Int32(31):
                s_wsum[0] = incl >> Int32(16)  # tiles
                s_wsum[1] = incl & Int32(65535)  # experts with rows
                s_wsum[2] = bbal
        cute.arch.barrier()
        return s_wsum[1], s_wsum[2]

    @cute.jit
    def _route_deferred(
        self,
        s_pick,
        s_wsum,
        sb_base,
        ids_addr: Int64,
        wts_addr: Int64,
        e2p_addr: Int64,
        p2t_addr: Int64,
        p2t_cta: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        npad_addr: Int64,
        m_rows: Int32,
        local_start: Int32,
        n_exp: Int32,
        q,
        bidx,
        gdx,
    ):
        """Routing, epilogue thread q of 128 x EPI_GROUPS, before its first accumulator:
        1. each local pick (expanded index token * TK + k) into this CTA's p2t copy; the token's owner CTA (token %
           grid) also writes the call's p2t and e2p (-1: another rank's expert), one writer per word;
        2. release the activation loader (the copy's only reader) once the masks and first tiles are in registers;
        3. the tile tables (the expert's owner CTA) and their counts (CTA 0);
        4. ids and BF16 weights of the tokens this CTA owns, with the route front's arithmetic."""
        TK: cutlass.Constexpr = self.route_top_k
        NE: cutlass.Constexpr = 128 * EPI_GROUPS
        tile: cutlass.Constexpr = self.tile
        key_base = _smem_addr(s_pick.iterator)
        mask_base = Int32(sb_base) + Int32(self.route_masks)
        start_base = Int32(sb_base) + Int32(self.route_starts)
        for x in cutlass.range(q, m_rows * Int32(TK), NE, unroll=1):
            tt = x // Int32(TK)
            key = _ld_shared(key_base + x * Int32(4))
            lid = Int32(65535) - (key & Int32(65535)) - local_start
            own = Int32(0)
            if tt % gdx == bidx:
                own = Int32(1)
            row = Int32(-1)
            if _sel_lt(lid, n_exp, Int32(1), Int32(0)) != Int32(0):
                lo = _ld_shared(mask_base + lid * Int32(8))
                rank = Int32(0)
                if tt < Int32(32):
                    rank = _popc(lo & ((Int32(1) << tt) - Int32(1)))
                else:
                    hi = _ld_shared(mask_base + lid * Int32(8) + Int32(4))
                    rank = _popc(lo) + _popc(hi & ((Int32(1) << (tt - Int32(32))) - Int32(1)))
                row = _ld_shared(start_base + lid * Int32(4)) * Int32(tile) + rank
                _st_global_b32(p2t_cta + Int64(row) * Int64(4), tt)
                if own != Int32(0):
                    _st_global_b32(p2t_addr + Int64(row) * Int64(4), tt)
            if own != Int32(0):
                _st_global_b32(e2p_addr + Int64(x) * Int64(4), row)
        e = q
        cnt = Int32(0)
        st0 = Int32(0)
        if e < n_exp:
            cnt = _popc(_ld_shared(mask_base + e * Int32(8))) + _popc(
                _ld_shared(mask_base + e * Int32(8) + Int32(4))
            )
            st0 = _ld_shared(start_base + e * Int32(4))
        _fence_cta_after(cnt)
        _bar_arrive(Int32(_ROUTE_BAR), 32 + NE)
        if cnt > Int32(0):
            if e % gdx == bidx:
                for c in cutlass.range((cnt + Int32(tile - 1)) // Int32(tile), unroll=1):
                    _st_global_b32(batch_addr + Int64(st0 + c) * Int64(4), e)
                    lim1 = (st0 + c + Int32(1)) * Int32(tile)
                    lim2 = st0 * Int32(tile) + cnt
                    _st_global_b32(limit_addr + Int64(st0 + c) * Int64(4), cutlass.min(lim1, lim2))
        if bidx == Int32(0):
            if q == Int32(0):
                ntot = s_wsum[0]
                _st_global_b32(nctas_addr, ntot)
                _st_global_b32(npad_addr, ntot * Int32(tile))
        t = bidx + q * gdx
        if t < m_rows:
            kb = key_base + t * Int32(TK * 4)
            val = []
            for k in cutlass.range_constexpr(TK):
                g = _ld_shared(kb + Int32(4 * k))
                o = Int64(t) * Int64(TK) + Int64(k)
                _st_global_b32(ids_addr + o * Int64(4), Int32(65535) - (g & Int32(65535)))
                val.append(_key_val(g))
            ex = []
            for k in cutlass.range_constexpr(TK):
                ex.append(_exp_tr(_sub(val[k], val[0])))
            ssum = sum_tree(ex, _butterfly_sum(TK))
            for k in cutlass.range_constexpr(TK):
                o = Int64(t) * Int64(TK) + Int64(k)
                _st_b16(wts_addr + o * Int64(2), _div_bf16(ex[k], ssum))

    @cute.jit
    def _scheduler_chunked(
        self, s_q, q_full, n1, u1, u2, bidx, gdx, pool_addr, cnt_base, lane, release_bar=None
    ):
        from .ptx_helpers import _atom_add_relaxed

        C: cutlass.Constexpr = self.fc2_chunk
        if lane == 0:
            k = Int32(0)
            for j in cutlass.range(n1, unroll=1):
                self._push(s_q, q_full, k, bidx + j * gdx)
                k = k + 1
            if cutlass.const_expr(release_bar is not None and self.release == Release.AFTER_WAIT):
                cute.arch.mbarrier_wait(release_bar, 0)
                cute.arch.griddepcontrol_launch_dependents()
            t = u2
            if u2 > 0:
                t = _atom_add_relaxed(pool_addr, Int32(C))
            while t < u2:
                tn = _atom_add_relaxed(pool_addr, Int32(C))
                if cutlass.const_expr(self.release == Release.POOL_SPENT):
                    if tn >= u2:
                        if cutlass.const_expr(release_bar is not None):
                            cute.arch.mbarrier_wait(release_bar, 0)
                        cute.arch.griddepcontrol_launch_dependents()
                for c in cutlass.range_constexpr(C):
                    if t + c < u2:
                        # A chunk can cross an FC1 segment boundary.
                        if cutlass.const_expr(self.fc2_wait_in_scheduler):
                            if cutlass.const_expr(c == 0):
                                self.wait_fc1_done(cnt_base, t // self.m2_tiles)
                            elif (t + c) % self.m2_tiles == 0:
                                self.wait_fc1_done(cnt_base, (t + c) // self.m2_tiles)
                        self._push(s_q, q_full, k, u1 + t + c)
                        k = k + 1
                t = tn
            self._push(s_q, q_full, k, Int32(-1))
            self._push(s_q, q_full, k + 1, Int32(-1))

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
        nseg,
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
        wp_ef = _policy_evict_first()
        wp_en = _policy_evict_normal()
        wp_default = wp_ef if cutlass.const_expr(self.weight_evict_first) else wp_en
        k = Int32(0)
        g = self.first_unit(s_q, q_full, u1, bidx)
        self.take(q_full, 0)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            ex = s_seg_e[seg]
            wp = wp_default
            if cutlass.const_expr(self.smart_evict):
                keep = Int32(0)
                if seg + 1 < nseg:
                    if s_seg_e[seg + 1] == ex:
                        keep = Int32(1)
                wp = _sel_i64(keep, wp_en, wp_ef)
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
        """Issue one stage's activation rows (cp.async, 128-byte swizzle: row n at 128 n, chunk c at c ^ (n % 8))
        and their scale words into the stage's 128x4 SFB atom (word g of row n at 512 g + 16 (n % 32) + 4 (n / 32))."""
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
            # the segment's intermediate scales: final once its counter read 8 (lines of one 8-row tile belong to one
            # segment, so this SM has not cached them earlier in the call; L1 starts each kernel clean)
            # K tail (k2_tail): the last stage's chunks and scale words past the intermediate size are zero fill
            tail_c = self.k2_tail // 32
            tail_g = self.k2_tail // 64
            last = kt == self.k2_tiles - 1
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
                    dst = dbase + ((c >> 3) * rb) + (((c & 7) ^ n7) << 4)
                    if cutlass.const_expr(self.k2_tail > 0 and c >= tail_c):
                        if last:
                            if cutlass.const_expr(not self.fast_k2_tail):
                                _cp_async_16_zero(dst, src)
                        else:
                            _cp_async_16(dst, src + Int64(c * 16))
                    else:
                        _cp_async_16(dst, src + Int64(c * 16))
                sbase = sfb_stage + (n & 31) * 16 + (n >> 5) * 4
                for g in cutlass.range_constexpr(kg):
                    if cutlass.const_expr(self.k2_tail > 0 and g >= tail_g):
                        if last:
                            if cutlass.const_expr(not self.fast_k2_tail):
                                _cp_async_4_zero(sbase + g * 512, ssrc)
                        else:
                            _cp_async_4(sbase + g * 512, ssrc + Int64(g * 32))
                    else:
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
        s_tok,
        s_ownk_mask_ptr,
        s_ownk_r0,
        sb_base,
        sfb_base,
        xq_addr,
        xsf_addr,
        p2t_addr,
        h_addr,
        hsf_addr,
        s_q,
        q_full,
        u1,
        lane,
        bidx,
        cnt_base,
    ):
        """Activation rows of every unit: FC1 gathers x rows by permuted index -> token, FC2 reads the segment's
        intermediate rows (ready: the scheduler acquired its counter before queueing the unit). Every lane arms an
        asynchronous arrival on the stage's full barrier after issuing its copies (cp.async.mbarrier.arrive.noinc),
        so the loader never waits for L2 and keeps the whole ring in flight."""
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
                cute.arch.sync_warp()
                if cutlass.const_expr(self.ownk_rows > 0):
                    _ex_b = s_seg_e[seg]
                    _clo = r0 - s_ownk_r0[_ex_b]
                    _chi = _clo + rows
                    mw_b: cutlass.Constexpr = self.ownk_mw
                    _m = Int32(0)
                    if lane < mw_b:
                        _m = _ld_shared_i32(s_ownk_mask_ptr + (_ex_b * mw_b + lane) * 4)
                    _mc = _popc(_m)
                    _incl = _mc
                    for _off in (1, 2, 4, 8, 16):
                        _t = cute.arch.shuffle_sync_up(_incl, _off)
                        if lane >= _off:
                            _incl = _incl + _t
                    _pre = _incl - _mc
                    _cur = _pre
                    while _m != Int32(0):
                        _bit = _ctz_u32(_m)
                        if _cur >= _clo:
                            if _cur < _chi:
                                s_tok[_cur - _clo] = lane * Int32(32) + _bit
                        _cur = _cur + Int32(1)
                        _m = _m & (_m - Int32(1))
                else:
                    for n in cutlass.range(lane, rows, 32, unroll=1):
                        s_tok[n] = _ld_s32(p2t_addr + Int64(r0 + n) * 4)
                cute.arch.sync_warp()
            else:
                if cutlass.const_expr(not self.fc2_wait_in_scheduler):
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
                if cutlass.const_expr(self.fast_k2_tail and self.k2_tail > 0):
                    if (g >= u1) & (_kt == kts - 1):
                        for kp in cutlass.range(self.k2_tail // 64, unroll_full=True):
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
                    else:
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
                else:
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
        s_a1: cute.Tensor,
        s_c: cute.Tensor,
        s_a2: cute.Tensor,
        s_act: cute.Tensor,
        h_addr,
        hsf_addr,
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
        wq = row0 // 32  # epilogue warp = 32-row block of the weight tile
        q = row0 % 32
        hcol = (
            wq * 32 + (q % 8) * 4 + q // 8
        )  # FC2: hidden column of this TMEM lane (32-row block shuffle)
        lead = (
            q // 8
        ) % 2 == 0  # FC2: owns the even column of a pair (partner lane q + 8 has hcol + 1)
        is_up = Int32(0)
        if ((q >> 3) & 1) == 0:
            is_up = Int32(1)  # FC1: up lanes (gate partner at q ^ 8)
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
            cute.arch.mbarrier_wait(acc_full + buf, (k // NUM_ACC) & 1)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            nch = (rows + 7) // 8
            if is1 != 0:
                a = s_a1[ex]
                c = s_c[ex]
                c1 = _mul_rn(a, cutlass.Float32(LOG2E))  # a * (alpha * log2e), alpha = 1
                ab = _mul_rn(a, cutlass.Float32(0.0))  # a * beta, beta = 0 unless act_oai
                lim = cutlass.Float32(0.0)
                nlim = cutlass.Float32(0.0)
                if cutlass.const_expr(self.act_oai):
                    c1 = _mul_rn(a, _mul_rn(s_act[ex], cutlass.Float32(LOG2E)))
                    ab = _mul_rn(a, s_act[128 + ex])
                    lim = s_act[256 + ex]
                    nlim = _neg_f32(lim)
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        nrow = ch * 8 + t
                        xv = rAcc[t]
                        gate = cute.arch.shuffle_sync_bfly(xv, 8)
                        if cutlass.const_expr(self.act_oai):
                            # The clamped variant's selects: gate in [-FLT_MAX, limit], up in [-limit, limit].
                            gate = _max_sel_f32(
                                _min_sel_f32(gate, lim), cutlass.Float32(-3.4028234663852886e38)
                            )
                            xv = _max_sel_f32(_min_sel_f32(xv, lim), nlim)
                        # trtllm-gen swiGlu E2m1 epilogue (without act_oai the clamped selects are identities).
                        sgm = _rcp(_add_rn(_ex2(-_mul_rn(gate, c1)), cutlass.Float32(1.0)))
                        gs = _mul_rn(gate, sgm)
                        hv = _mul_rn(_fma_rn(xv, a, ab), gs)
                        hv = _sel_f32(is_up, hv, cutlass.Float32(0.0))
                        # |h c| = |h| c (c >= 0); gate lanes 0
                        amax = _redux_max_abs_f32(_mul_rn(hv, c))
                        sfb = _e4m3_bits(_mul_rn(amax, cutlass.Float32(RCP6)))
                        sff = _e4m3_to_f32(sfb)
                        osc = _sel_f32(
                            sfb, _rcp(sff), cutlass.Float32(0.0)
                        )  # sfb != 0 <=> scale != 0
                        qv = _mul_rn(_mul_rn(hv, osc), c)
                        byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 16), qv)
                        # lane j < 8 holds code byte j of the row's 8 (columns 16 wq + 2 j, + 1)
                        if cutlass.const_expr(self.vec_fc1_store):
                            b1 = cute.arch.shuffle_sync_down(byte, 1)
                            u16 = byte | (b1 << Int32(8))
                            u16_hi = cute.arch.shuffle_sync_down(u16, 2)
                            u32 = u16 | (u16_hi << Int32(16))
                            u32_hi = cute.arch.shuffle_sync_down(u32, 4)
                            if lane == 0:
                                if nrow < rows:
                                    r = r0 + nrow
                                    _st_global_v2_b32(
                                        h_addr
                                        + Int64(r) * Int64(self.inter // 2)
                                        + Int64(mt * 32 + wq * 8),
                                        u32,
                                        u32_hi,
                                    )
                                    saddr = (
                                        hsf_addr
                                        + (Int64(r >> 3) * Int64(self.groups) + Int64(mt)) * 32
                                        + Int64(r & 7) * 4
                                        + Int64(wq)
                                    )
                                    _st_global_u8(saddr, sfb)
                        else:
                            if lane < 8:
                                if nrow < rows:
                                    r = r0 + nrow
                                    _st_global_u8(
                                        h_addr
                                        + Int64(r) * Int64(self.inter // 2)
                                        + Int64(mt * 32 + wq * 8 + lane),
                                        byte,
                                    )
                                    if lane == 0:
                                        saddr = (
                                            hsf_addr
                                            + (Int64(r >> 3) * Int64(self.groups) + Int64(mt)) * 32
                                            + Int64(r & 7) * 4
                                            + Int64(wq)
                                        )
                                        _st_global_u8(saddr, sfb)
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, True)
            else:
                s = s_a2[ex]
                col = Int64(mt * TILE_M + hcol)
                op = _policy_evict_last()
                for ch in cutlass.range(nch, unroll=1):
                    self.load_acc(
                        tmem_ptr, tCtAcc_fake, tiled_copy_t2r, thr_copy_t2r, rAcc, buf, ch
                    )
                    for t in cutlass.range_constexpr(8):
                        partner = cute.arch.shuffle_sync_down(rAcc[t], 8)
                        nrow = ch * 8 + t
                        if cutlass.const_expr(self.vec_fc2_store):
                            if cutlass.const_expr(self.fc2_zero_tail):
                                p01 = _scale_pack_bf16x2_tail(rAcc[t], partner, s)
                            else:
                                p01 = _scale_pack_bf16x2(rAcc[t], partner, s)
                            p23 = cute.arch.shuffle_sync_down(p01, 16)
                            if q < 8:
                                if nrow < rows:
                                    r = r0 + nrow
                                    _st_global_v2_b32_hint(
                                        out_addr + (Int64(r) * Int64(self.hidden) + col) * 2,
                                        p01,
                                        p23,
                                        op,
                                    )
                        else:
                            if lead:
                                if nrow < rows:
                                    r = r0 + nrow
                                    if cutlass.const_expr(self.fc2_zero_tail):
                                        packed = _scale_pack_bf16x2_tail(rAcc[t], partner, s)
                                    else:
                                        packed = _scale_pack_bf16x2(rAcc[t], partner, s)
                                    _st_global_b32_hint(
                                        out_addr + (Int64(r) * Int64(self.hidden) + col) * 2,
                                        packed,
                                        op,
                                    )
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                cute.arch.mbarrier_arrive(acc_empty + buf)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, False)
            k = k + EPI_GROUPS
            g, slot = self.unit(s_q, q_full, k)


# ----------------------------------------------------------------------------------------------------------------
MoeNvfp4Engine.kernel.set_name_prefix(
    MoeNvfp4Engine.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _validate_ownk_args(
    ownk_lg: torch.Tensor,
    ownk_e2p: Optional[torch.Tensor],
    ownk_wts: Optional[torch.Tensor],
    xq: torch.Tensor,
    e: int,
    n_max: int,
    candidates: Optional[torch.Tensor],
    ownk_top_k: Optional[int],
    h: torch.Tensor,
    hsf: torch.Tensor,
    out: torch.Tensor,
    hidden: int,
    inter: int,
) -> tuple[int, int, int]:
    """Validate host layout, device, dtype, and capacity assumptions for owned-expert routing."""
    if candidates is not None:
        raise ValueError("ownk_lg and candidates routing modes are mutually exclusive")
    if ownk_e2p is None or ownk_wts is None:
        raise ValueError("ownk_lg requires non-None ownk_e2p and ownk_wts output tensors")
    if ownk_lg.device != xq.device:
        raise ValueError(f"ownk_lg must be on {xq.device}, got {ownk_lg.device}")
    if ownk_lg.dim() != 2 or ownk_lg.dtype != torch.int16 or ownk_lg.shape[1] != 24:
        raise ValueError(
            f"ownk_lg must be a 2D int16 tensor of shape [rows, 24], "
            f"got shape={tuple(ownk_lg.shape)} dtype={ownk_lg.dtype}"
        )
    if not ownk_lg.is_contiguous() or ownk_lg.stride() != (24, 1):
        raise ValueError(
            f"ownk_lg must be densely packed with stride (24, 1), got stride={ownk_lg.stride()}"
        )
    ownk_rows = int(ownk_lg.shape[0])
    if not (1 <= ownk_rows <= 1024):
        raise ValueError(f"ownk_rows must be in [1, 1024], got {ownk_rows}")
    if ownk_rows > int(xq.shape[0]):
        raise ValueError(f"ownk_rows={ownk_rows} exceeds xq rows ({int(xq.shape[0])})")

    if ownk_e2p.device != xq.device:
        raise ValueError(f"ownk_e2p must be on {xq.device}, got {ownk_e2p.device}")
    if ownk_e2p.dtype != torch.int32:
        raise ValueError(f"ownk_e2p must have dtype torch.int32, got {ownk_e2p.dtype}")
    if ownk_e2p.dim() not in (1, 2):
        raise ValueError(f"ownk_e2p must be 1D or 2D, got dim={ownk_e2p.dim()}")

    if ownk_wts.device != xq.device:
        raise ValueError(f"ownk_wts must be on {xq.device}, got {ownk_wts.device}")
    if ownk_wts.dtype != torch.bfloat16:
        raise ValueError(f"ownk_wts must have dtype torch.bfloat16, got {ownk_wts.dtype}")
    if ownk_wts.dim() not in (1, 2):
        raise ValueError(f"ownk_wts must be 1D or 2D, got dim={ownk_wts.dim()}")

    if ownk_top_k is None:
        if ownk_e2p.dim() == 2:
            ownk_top_k = int(ownk_e2p.shape[1])
        elif ownk_wts.dim() == 2:
            ownk_top_k = int(ownk_wts.shape[1])
        else:
            raise ValueError("Flat ownk_e2p and ownk_wts require an explicit ownk_top_k")
    if type(ownk_top_k) is not int:
        raise ValueError("ownk_top_k must be an integer")

    if not (1 <= ownk_top_k and 2 * ownk_top_k <= ownk_lg.shape[1]):
        raise ValueError(
            f"ownk_top_k={ownk_top_k} exceeds packed ownk_lg capacity "
            f"({ownk_lg.shape[1]} int16 slots for IDs + weights)"
        )

    ownk_picks = ownk_rows * ownk_top_k
    if ownk_e2p.dim() == 2:
        if ownk_e2p.shape[1] != ownk_top_k:
            raise ValueError("ownk_e2p width must match ownk_top_k")
        if ownk_e2p.shape[0] < ownk_rows:
            raise ValueError(f"ownk_e2p has {ownk_e2p.shape[0]} rows, need at least {ownk_rows}")
        if not ownk_e2p.is_contiguous() or ownk_e2p.stride() != (ownk_top_k, 1):
            raise ValueError(
                f"ownk_e2p must be densely packed with stride ({ownk_top_k}, 1), "
                f"got stride={ownk_e2p.stride()}"
            )
    else:
        if ownk_e2p.numel() < ownk_picks:
            raise ValueError(
                f"ownk_e2p has {ownk_e2p.numel()} elements, need at least {ownk_picks}"
            )
        if not ownk_e2p.is_contiguous() or ownk_e2p.stride() != (1,):
            raise ValueError(
                f"1D ownk_e2p must be contiguous with stride (1,), got stride={ownk_e2p.stride()}"
            )

    if ownk_wts.dim() == 2:
        if ownk_wts.shape[0] < ownk_rows or ownk_wts.shape[1] != ownk_top_k:
            raise ValueError(
                f"ownk_wts shape {tuple(ownk_wts.shape)} incompatible with "
                f"ownk_rows={ownk_rows}, ownk_top_k={ownk_top_k}"
            )
        if not ownk_wts.is_contiguous() or ownk_wts.stride() != (ownk_top_k, 1):
            raise ValueError(
                f"ownk_wts must be densely packed with stride ({ownk_top_k}, 1), "
                f"got stride={ownk_wts.stride()}"
            )
    else:
        if ownk_wts.numel() < ownk_picks:
            raise ValueError(
                f"ownk_wts has {ownk_wts.numel()} elements, need at least {ownk_picks}"
            )
        if not ownk_wts.is_contiguous() or ownk_wts.stride() != (1,):
            raise ValueError(
                f"1D ownk_wts must be contiguous with stride (1,), got stride={ownk_wts.stride()}"
            )

    ownk_max_exp = 64 if e <= 64 else 128
    ownk_active = min(e, ownk_picks)
    ownk_max_segs = ownk_active + (ownk_picks - ownk_active) // n_max
    if ownk_max_segs > SEG_CAP:
        raise ValueError(
            f"ownk batch ({ownk_rows} rows x top_k={ownk_top_k}, e={e}, n_max={n_max}) "
            f"can require up to {ownk_max_segs} segments > SEG_CAP={SEG_CAP}"
        )
    # Packed experts start at segment * n_max even when the host routing
    # table uses a smaller tile. Validate before passing raw addresses.
    padded_rows = ownk_max_segs * n_max
    for name, tensor, dtype, width in (
        ("h", h, torch.uint8, inter // 2),
        ("hsf", hsf, torch.uint8, inter // SF_VEC),
        ("out", out, torch.bfloat16, hidden),
    ):
        if (
            tensor.device != xq.device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.numel() < padded_rows * width
        ):
            raise ValueError(
                f"Packed routing requires contiguous {name} on {xq.device} "
                f"with at least {padded_rows * width} {dtype} elements ({padded_rows} padded rows)"
            )
    return ownk_rows, ownk_top_k, ownk_max_exp


# ----------------------------------------------------------------------------------------------------------------
def moe_nvfp4_engine(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    p2t: torch.Tensor,
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_ctas: torch.Tensor,
    w31: torch.Tensor,
    w31_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    scale_c: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    h: torch.Tensor,
    hsf: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    *,
    tile: int,
    n_max: int,
    tile_k: int,
    release_after_wait: bool | int = False,
    spare_sms: int = 0,
    fc2_wait_in_scheduler: bool = True,
    vec_fc1_store: bool = False,
    vec_fc2_store: bool = False,
    fast_k2_tail: bool = False,
    weight_evict_first: bool = True,
    smart_evict: bool = False,
    fc2_chunk: int = 1,
    ctas_per_sm: int = 1,
    num_stages_override: int = 0,
    pf_ktiles: int = 0,
    pf_units: int = 1,
    ownk_lg: Optional[torch.Tensor] = None,
    ownk_local_start: int = 0,
    ownk_top_k: Optional[int] = None,
    ownk_e2p: Optional[torch.Tensor] = None,
    ownk_wts: Optional[torch.Tensor] = None,
    candidates: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    e2p: Optional[torch.Tensor] = None,
    num_padded: Optional[torch.Tensor] = None,
    local_start: int = 0,
    act: Optional[tuple] = None,
    fc2_zero_tail: bool = False,
) -> torch.Tensor:
    """Run the engine. ``xq`` [m, H/2] u8, ``xsf`` [m, H/16] u8 (linear), tables int32 for token tile ``tile``,
    ``w31`` [E, 2I, H/2] u8, ``w31_sf`` [E, 2I, H/16] u8 (128x4), ``w2`` [E, H, I/2] u8, ``w2_sf`` [E, H, I/16] u8,
    ``scale_c`` / ``alpha1`` / ``alpha2`` [E] fp32 (output1_scale_scalar, output1_scale_gate_scalar,
    output2_scale_scalar), ``h`` [rows, I/2] u8 and ``hsf`` [rows * I/16] u8 (scratch), ``out`` [rows, H] bf16,
    ``state`` from :func:`new_state`. Rows above n_max per expert split into segments. One CTA per SM but
    ``spare_sms`` by default. Packed ``ownk_lg`` stores K IDs followed by K weights per row.
    Supply ``ownk_top_k`` when both outputs are flat. Scratch and FC2 outputs must cover
    the worst-case segment count times ``n_max`` rows.

    ``candidates`` [m, lists, top_k] int32 (m <= ROUTE_MAX_ROWS, ``moe_router_gemm``'s ``route_top_k`` epilogue over
    lists x 128 experts): the engine routes the call for the local experts from ``local_start`` and writes
    ``topk_ids`` [m, top_k] int32, ``topk_weights`` [m, top_k] bf16, ``e2p`` [m * top_k], ``p2t``, the tile tables
    and `num_ctas` / `num_padded` (`prerouted_table_views` of one buffer) before it reads them.

    `act` (alpha, beta, clamp limit), each [E] fp32 (the runner's `gemm1_alpha` / `gemm1_beta` /
    `gemm1_clamp_limit`): the SwiGLU-OAI FC1 epilogue (`act_oai`, module doc); None: SwiGLU. `fc2_zero_tail`: see the
    module doc."""
    e, two_i, half_h = w31.shape
    hidden, inter = 2 * half_h, two_i // 2
    assert e <= MAX_LOCAL_EXPERTS, "per-expert scalars are staged for <= 128 local experts"
    assert ctas_per_sm >= 1, f"ctas_per_sm must be >= 1, got {ctas_per_sm}"
    if n_max == 24 and ownk_lg is None:
        # Direct tables may be overallocated. Bound segments by their host-visible
        # capacity without synchronizing on the device's num_ctas during capture.
        if tile <= 0:
            raise ValueError("tile must be positive")
        rows = cta_batch.numel() * tile
        active = min(e, cta_batch.numel())
        if active + (rows - active) // n_max > SEG_CAP:
            raise ValueError("N=24 routing table can exceed SEG_CAP")
    ownk_rows, ownk_top_k, ownk_max_exp = (
        _validate_ownk_args(
            ownk_lg,
            ownk_e2p,
            ownk_wts,
            xq,
            e,
            n_max,
            candidates,
            ownk_top_k,
            h,
            hsf,
            out,
            hidden,
            inter,
        )
        if ownk_lg is not None
        else (0, 10, 64)
    )
    from ...cute_dsl_utils import smem_optin_bytes

    route_lists, route_top_k = 0, 0
    if candidates is not None:
        m = xq.shape[0]
        assert candidates.dim() == 3 and candidates.shape[0] == m <= ROUTE_MAX_ROWS
        _, route_lists, route_top_k = candidates.shape
        assert route_error(route_top_k, route_lists) is None, route_error(route_top_k, route_lists)
    per_stage = (128 + n_max) * tile_k // 2 + 2 * 128 * tile_k // SF_VEC
    ownk_smem = 4 * ownk_max_exp * ((ownk_rows + 31) // 32) + 512 if ownk_lg is not None else 0
    # s_pick lives outside the operand ring. The single-CTA automatic budget
    # already reserves routing scratch in NON_RING_SMEM.
    fixed_smem = 14336 + ownk_smem + ROUTE_MAX_ROWS * route_top_k * 4
    max_ctas_per_sm = 512 // _tmem_alloc_cols(n_max, tile_k)
    ctas_per_sm = min(ctas_per_sm, max_ctas_per_sm)
    if ctas_per_sm > 1 or num_stages_override > 0:
        smem_cap = smem_optin_bytes(xq.device)
        min_stages = num_stages_override if num_stages_override > 0 else 2
        required = fixed_smem + min_stages * per_stage
        if required > smem_cap:
            raise ValueError(
                f"MoE engine requires {required} bytes of shared memory per CTA for "
                f"{min_stages} stages, exceeding the device limit of {smem_cap}"
            )
        ctas_per_sm = min(ctas_per_sm, smem_cap // required)
    if num_stages_override > 0:
        num_stages = num_stages_override
    elif ctas_per_sm > 1:
        ring_budget = (smem_cap // ctas_per_sm) - fixed_smem
        num_stages = max(2, min(10, ring_budget // per_stage))
    else:
        num_stages = min(10, max(2, (ring_smem_bytes(xq.device) - ownk_smem) // per_stage))
    args = (
        gmem_ptr(w31, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w31_sf, cutlass.Float8E4M3FN, 16),
        gmem_ptr(w2, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w2_sf, cutlass.Float8E4M3FN, 16),
        gmem_ptr(w2, cutlass.Float4E2M1FN, 32),
        Int64(xq.data_ptr()),
        Int64(xsf.data_ptr()),
        Int64(p2t.data_ptr()),
        Int64(cta_batch.data_ptr()),
        Int64(cta_limit.data_ptr()),
        Int64(num_ctas.data_ptr()),
        Int32(cta_batch.numel()),
        Int64(scale_c.data_ptr()),
        Int64(alpha1.data_ptr()),
        Int64(alpha2.data_ptr()),
        *(Int64(t.data_ptr()) for t in (act if act is not None else (alpha2, alpha2, alpha2))),
        Int64(h.data_ptr()),
        Int64(hsf.data_ptr()),
        Int64(out.data_ptr()),
        Int64(state.data_ptr()),
        Int32(e),
    )
    route_args = ()
    if ownk_lg is not None:
        assert ownk_wts is not None and ownk_e2p is not None
        route_args = (
            Int64(ownk_lg.data_ptr()),
            Int64(0),
            Int64(ownk_wts.data_ptr()),
            Int64(ownk_e2p.data_ptr()),
            Int64(0),
            Int64(0),
            Int32(ownk_rows),
            Int32(ownk_local_start),
        )
    elif candidates is not None:
        assert candidates.dtype == torch.int32 and candidates.is_contiguous()
        assert topk_ids.shape == (m, route_top_k) and topk_ids.dtype == torch.int32
        assert topk_weights.shape == (m, route_top_k) and topk_weights.dtype == torch.bfloat16
        assert topk_ids.is_contiguous() and topk_weights.is_contiguous()
        assert e2p.numel() == m * route_top_k and num_padded.numel() == 1
        assert p2t.numel() == (cta_batch.numel() + 1) * tile
        sms = torch.cuda.get_device_properties(xq.device).multi_processor_count
        p2t_copies = torch.empty(
            (sms * ctas_per_sm, p2t.numel()), dtype=torch.int32, device=xq.device
        )
        route_args = (
            Int64(candidates.data_ptr()),
            Int64(topk_ids.data_ptr()),
            Int64(topk_weights.data_ptr()),
            Int64(e2p.data_ptr()),
            Int64(num_padded.data_ptr()),
            Int64(p2t_copies.data_ptr()),
            Int32(m),
            Int32(local_start),
        )
    config = (
        hidden,
        inter,
        n_max,
        num_stages,
        tile,
        tile_k,
        release_after_wait,
        route_top_k,
        route_lists,
        fc2_wait_in_scheduler,
        vec_fc1_store,
        vec_fc2_store,
        fast_k2_tail,
        weight_evict_first,
        smart_evict,
        fc2_chunk,
        ctas_per_sm,
        pf_ktiles,
        pf_units,
        ownk_rows,
        ownk_top_k,
        ownk_max_exp,
        act is not None,
        bool(fc2_zero_tail),
    )
    if act is not None:
        assert len(act) == 3 and all(
            t.dtype == torch.float32 and t.is_contiguous() and t.numel() == e for t in act
        ), "act: alpha, beta, clamp limit, each [E] fp32"
    launch(
        lambda: MoeNvfp4Engine(*config),
        (MoeNvfp4Engine, e, *config),
        args,
        xq.device,
        spare_sms,
        tail_args=route_args,
        ctas_per_sm=ctas_per_sm,
    )
    return out
