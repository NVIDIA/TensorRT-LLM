# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 FP8 sparse attention with inverse RoPE and grouped, block-scaled output."""

from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as prims
import cutlass.pipeline as pipeline
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

HEADS = 64
HEAD_DIM = 512
KV_TILE = 128
KV_HALF = 64
KV_STAGES = 4
Q_CHUNKS = 4
Q_CHUNK_DIM = 128
P_STAGES = 2
MMA_K = 64
THREADS = 384
SOFT_THREADS = 128
EPI_THREADS = 128
MMA_WARP = 8
LOAD_WARP = 9
Q_WARP = 11
TMEM_COLS = 576
TMEM_S = 512
O_BUF_COLS = 256
PV_K = 32
GROUPS = 8
HEADS_PER_GROUP = HEADS // GROUPS
# tcgen05 SMEM descriptor constant bits (version 1, 128B swizzle): K-major operands use LBO 16 B / SBO 1024 B; the
# MN-major V view uses LBO 16 KiB (next 128-byte d chunk of the KV tile) / SBO 1024 B (next 8 keys).
DESC_K_SW128 = 0x4000404000010000
DESC_MN_SW128 = 0x4000404004000000
# tcgen05.mma.ws instruction descriptors (kind::f8f6f4, E4M3 x E4M3 -> F32, M=64, K=32): QK N=128 (both operands
# K-major), PV N=256 (B MN-major).
IDESC_QK = (1 << 4) | ((128 >> 3) << 17) | ((64 >> 4) << 24)
IDESC_PV = (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((64 >> 4) << 24)
# Descriptor start-address steps (16-byte units).
Q_KBLK = HEADS * 128 // 16
KV_KBLK = KV_TILE * 128 // 16
KV_STAGE_DESC = KV_TILE * HEAD_DIM // 16
P_STAGE_DESC = HEADS * KV_TILE // 16
LOG2_E = 1.4426950408889634  # the engine kernel's kLog2e
LOG2_P_SCALE = 8.807354922057604  # log2(448), the engine kernel's kLog2PScale
P_SCALE = 448.0
INV_P_SCALE = 1.0 / 448.0
# TMA L2 cache hints (CUTLASS CacheHintSm90): keep the gathered KV bank resident, stream Q through.
L2_EVICT_LAST = 0x1000000000000000
L2_EVICT_FIRST = 0x12F0000000000000


def _asm(ret_ty, args, text, cons, loc, ip):
    return llvm.inline_asm(
        ret_ty, [a.ir_value(loc=loc, ip=ip) for a in args], text, cons,
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    """ex2.approx.ftz.f32, the engine kernel's exp2Approx."""
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Float32(x)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip)
    )


@dsl_user_op
def _min_nan(x, y, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x), cutlass.Float32(y)],
            "min.NaN.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
        )  # fmt: skip
    )


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sub(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _div_approx(a, b, *, loc=None, ip=None):
    """div.approx.f32, `__fdividef` without fast math."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "div.approx.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _max(a, b, *, loc=None, ip=None):
    """fmaxf: the non-NaN operand where one is NaN."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _abs(a, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [cutlass.Float32(a)], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Four floats to four E4M3 bytes a, b, c, d (low to high), RNE with saturation: two toE4m3x2."""
    return cutlass.Uint32(
        _asm(
            T.i32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c), cutlass.Float32(d)],
            "{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, $2, $1; cvt.rn.satfinite.e4m3x2.f32 h, $4, $3; "
            "mov.b32 $0, {l, h}; }",
            "=r,f,f,f,f",
            loc,
            ip,
        )  # fmt: skip
    )


@dsl_user_op
def _prefetch_l2_bulk(addr, size, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(size).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _st_f32(addr, v, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(v).ir_value(loc=loc, ip=ip),
         cutlass.Int64(L2_EVICT_FIRST).ir_value(loc=loc, ip=ip)],
        "st.global.L1::no_allocate.L2::cache_hint.f32 [$0], $1, $2;", "l,f,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _load_i32_no_allocate(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int64(addr)],
            "ld.global.L1::no_allocate.s32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _smem_desc(ptr, const_bits, *, loc=None, ip=None):
    """tcgen05 SMEM matrix descriptor for a 1024-byte aligned swizzled tile."""
    addr = cutlass.Int64(ptr.toint(loc=loc, ip=ip))
    return ((addr >> 4) & 0x7FFF) | cutlass.Int64(const_bits)


@dsl_user_op
def _tmem_acc(tmem_base, col, *, loc=None, ip=None):
    """Raw TMEM accumulator address (lane 0, column col) for tcgen05.mma.ws."""
    return cutlass.inttoptr(tmem_base + col, 6, cutlass.Float32)


@cute.jit
def _issue_qk_chunk(s_tmem, q_desc, k_desc, c: cutlass.Constexpr):
    for kk in cutlass.range_constexpr(4):
        step = c * Q_KBLK + kk * 2
        kstep = c * KV_KBLK + kk * 2
        prims.tcgen05_mma_ws(
            prims.Tcgen05MMAKind.F8F6F4,
            s_tmem,
            q_desc + step,
            k_desc + kstep,
            IDESC_QK,
            (c > 0) or (kk > 0),
        )


@cute.jit
def _gather_wave(atom, tensor, wave_tile, gather_indices, barrier):
    for qd in cutlass.range_constexpr(8):
        quad_tile = cute.local_tile(wave_tile, (4, HEAD_DIM), (qd, 0))
        quad_idx = cute.local_tile(gather_indices, (4, HEAD_DIM), (qd, 0))
        shared, global_, idx = cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(quad_tile, 0, 2),
            [
                cute.zipped_divide(tensor, (4, HEAD_DIM)),
                cute.zipped_divide(quad_idx, (4, HEAD_DIM)),
            ],
        )
        cute.copy(
            atom, [global_[None, (0, 0)], idx[None, (0, 0)]], shared, tma_bar_ptr=barrier,
            cache_policy=cutlass.Int64(L2_EVICT_LAST),
        )  # fmt: skip


@cute.jit
def _issue_pv(
    tmem_base,
    kv_desc0,
    p_desc,
    p_full,
    p_empty,
    kv_empty,
    o_full,
    o_empty,
    pg,
    pb,
    pfirst,
    plast,
    pit,
    half2_empty,
):
    """O[64 heads, 512] (+)= P[64, 128 keys] . V[128, 512] as two M=64 N=256 weight-stationary MMAs (K steps of 32 keys
    in key order); d 0..255 in columns 0..127 and d 256..511 in columns 128..255 of buffer pb."""
    ps = pg % P_STAGES
    cute.arch.mbarrier_wait(p_full + ps, (pg // P_STAGES) % 2)
    if pfirst:
        if pit >= 2:
            cute.arch.mbarrier_wait(o_empty + pb, ((pit // 2) % 2) ^ 1)
    v_desc = kv_desc0 + (pg % KV_STAGES) * KV_STAGE_DESC
    p_sdesc = p_desc + ps * P_STAGE_DESC
    accumulate = cutlass.Boolean(True)
    if pfirst:
        accumulate = cutlass.Boolean(False)
    with cute.arch.elect_one():
        for part in cutlass.range_constexpr(2):
            o_acc = _tmem_acc(tmem_base, pb * O_BUF_COLS + part * 128)
            prims.tcgen05_mma_ws(
                prims.Tcgen05MMAKind.F8F6F4, o_acc, p_sdesc,
                v_desc + (part * 2 * KV_KBLK), IDESC_PV, accumulate,
            )  # fmt: skip
            prims.tcgen05_mma_ws(
                prims.Tcgen05MMAKind.F8F6F4, o_acc, p_sdesc + 2,
                v_desc + (part * 2 * KV_KBLK + PV_K * 8), IDESC_PV, True,
            )  # fmt: skip
            if not half2_empty:
                prims.tcgen05_mma_ws(
                    prims.Tcgen05MMAKind.F8F6F4, o_acc, p_sdesc + 4,
                    v_desc + (part * 2 * KV_KBLK + 2 * PV_K * 8), IDESC_PV, True,
                )  # fmt: skip
                prims.tcgen05_mma_ws(
                    prims.Tcgen05MMAKind.F8F6F4, o_acc, p_sdesc + 6,
                    v_desc + (part * 2 * KV_KBLK + 3 * PV_K * 8), IDESC_PV, True,
                )  # fmt: skip
        tcgen05.commit(p_empty + ps)
        tcgen05.commit(kv_empty + pg % KV_STAGES)
        if plast:
            tcgen05.commit(o_full + pb)


@cute.jit
def _tiles(lens, token, max_keys):
    """The token's 128-key blocks (at least one, as the engine kernel's keyCount / blockCount)."""
    active = max(min(lens[token], max_keys), 1)
    return (active + KV_TILE - 1) // KV_TILE


@cute.kernel
def _attn_kernel(
    q: cute.Tensor,
    bank: cute.Tensor,
    indices: cute.Tensor,
    lens: cute.Tensor,
    bmm1: cute.Tensor,
    bmm2: cute.Tensor,
    sinks: cute.Tensor,
    positions: cute.Tensor,
    rope: cute.Tensor,
    out: cute.Tensor,
    out_scale: cute.Tensor,
    scale_group_stride: cutlass.Int64,
    scale_block_stride: cutlass.Int64,
    scale_token_stride: cutlass.Int64,
    view32_mma: cute.TiledMma,
    view64_mma: cute.TiledMma,
    q_layout: cute.ComposedLayout,
    kv_layout: cute.ComposedLayout,
    pt_layout: cute.ComposedLayout,
    q_tma_atom: cute.CopyAtom,
    q_tma_tensor: cute.Tensor,
    kv_tma_atom: cute.CopyAtom,
    kv_tma_tensor: cute.Tensor,
    run_tma_atom: cute.CopyAtom,
    run_tma_tensor: cute.Tensor,
    out_smem_layout: cute.ComposedLayout,
    out_tma_atom: cute.CopyAtom,
    out_tma_tensor: cute.Tensor,
):
    cta, _, _ = cute.arch.block_idx()
    nctas, _, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tid % 32

    num_tokens = q.shape[0]
    max_keys = indices.shape[1]
    bank_rows = bank.shape[0]
    tokens_per_cta = num_tokens // nctas
    extra_tokens = num_tokens - tokens_per_cta * nctas
    my_tokens = cutlass.select_(cta < extra_tokens, tokens_per_cta + 1, tokens_per_cta)

    fp8 = cutlass.Float8E4M3FN
    smem = cutlass.memory.SmemAllocator()
    q_staged = cute.append(q_layout.outer, cute.make_layout(Q_CHUNKS, stride=HEADS * Q_CHUNK_DIM))
    sq = smem.allocate_tensor(fp8, q_staged, 1024, q_layout.inner)
    kv_staged = cute.append(kv_layout.outer, cute.make_layout(KV_STAGES, stride=KV_TILE * HEAD_DIM))
    skv = smem.allocate_tensor(fp8, kv_staged, 1024, kv_layout.inner)
    spt_raw = smem.allocate_tensor(
        cutlass.Uint8, cute.make_layout(P_STAGES * HEADS * KV_TILE), 1024
    ).iterator
    s_out_raw = smem.allocate_tensor(
        cutlass.Uint8, cute.make_layout(GROUPS * HEADS_PER_GROUP * 256), 1024
    ).iterator
    s_scale = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((GROUPS, HEADS_PER_GROUP * 4)), 128
    )
    selected = smem.allocate_tensor(cutlass.Int32, cute.make_layout((KV_TILE, KV_STAGES)))
    # [head, key half, token parity] row sums; [head, token parity] the final running maximum.
    norm_sm = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2, 2)), 128)
    mfin_sm = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2)), 128)
    # [head, key half, tile parity] per-tile row maxima exchanged between the softmax warps of a head row's two halves.
    max_sm = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2, 2)), 128)
    q_full = smem.allocate_array(cutlass.Int64, Q_CHUNKS)
    q_empty = smem.allocate_array(cutlass.Int64, Q_CHUNKS)
    kv_full = smem.allocate_array(cutlass.Int64, 2 * KV_STAGES)
    kv_empty = smem.allocate_array(cutlass.Int64, KV_STAGES)
    s_full = smem.allocate_array(cutlass.Int64, 1)
    s_empty = smem.allocate_array(cutlass.Int64, 1)
    p_full = smem.allocate_array(cutlass.Int64, P_STAGES)
    p_empty = smem.allocate_array(cutlass.Int64, P_STAGES)
    o_full = smem.allocate_array(cutlass.Int64, 2)
    o_empty = smem.allocate_array(cutlass.Int64, 2)
    norm_full = smem.allocate_array(cutlass.Int64, 2)
    if tid == 0:
        for st in cutlass.range_constexpr(Q_CHUNKS):
            cute.arch.mbarrier_init(q_full + st, 1)
            cute.arch.mbarrier_init(q_empty + st, 1)
        for st in cutlass.range_constexpr(KV_STAGES):
            cute.arch.mbarrier_init(kv_full + 2 * st, 1)
            cute.arch.mbarrier_init(kv_full + 2 * st + 1, 1)
            cute.arch.mbarrier_init(kv_empty + st, 1)
        cute.arch.mbarrier_init(s_full, 1)
        cute.arch.mbarrier_init(s_empty, SOFT_THREADS)
        for st in cutlass.range_constexpr(P_STAGES):
            cute.arch.mbarrier_init(p_full + st, SOFT_THREADS)
            cute.arch.mbarrier_init(p_empty + st, 1)
        for st in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(o_full + st, 1)
            cute.arch.mbarrier_init(o_empty + st, EPI_THREADS)
            cute.arch.mbarrier_init(norm_full + st, SOFT_THREADS)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()

    tmem = cutlass.memory.TmemAllocator(
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=(MMA_WARP + 1) * 32), arch="sm_107",
    )  # fmt: skip
    tmem.allocate(TMEM_COLS)
    if warp <= MMA_WARP:
        tmem.wait_for_alloc()
    tmem.relinquish_alloc_permit()
    view32_layout = view32_mma.make_fragment_C(view32_mma.partition_shape_C((128, 32))).layout
    view64_layout = view64_mma.make_fragment_C(view64_mma.partition_shape_C((128, 64))).layout

    if warp < 4:
        # ------------------------------------------------------------------------------------------------ softmax
        # Thread = TMEM lane: head 32 * (warp % 2) + lane, key half warp // 2 (keys 64 kh .. 64 kh + 63 of the block,
        # s[i] = key 64 kh + i).
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        head = (warp % 2) * 32 + lane
        kh = warp // 2
        s_view = cute.make_tensor(tmem_ptr + TMEM_S, view64_layout)
        red_atom = cute.make_copy_atom(
            tcgen05.LdRed32x32bOp(
                tcgen05.Repetition.x64, redOp=tcgen05.TmemLoadRedOp.MAX, nan=True
            ),
            cutlass.Float32,
        )
        plain_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32
        )
        red_copy = tcgen05.make_tmem_copy(red_atom, s_view)
        red_thread = red_copy.get_slice(tid)
        plain_copy = tcgen05.make_tmem_copy(plain_atom, s_view)
        plain_thread = plain_copy.get_slice(tid)
        coords = red_thread.partition_D(
            view64_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 64)))
        )
        s = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        smax = cute.make_rmem_tensor(
            cute.make_layout((1, coords.shape[1], coords.shape[2])), cutlass.Float32
        )
        o_ld = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32),
            cute.make_tensor(tmem_ptr, view64_layout),
        )
        o_ld_thread = o_ld.get_slice(tid)
        o_st = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x64), cutlass.Float32),
            cute.make_tensor(tmem_ptr, view64_layout),
        )
        o_st_thread = o_st.get_slice(tid)
        ob = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        pw = cute.make_rmem_tensor(16, cutlass.Uint32)
        scale_log2 = bmm1[1]
        gt = cutlass.Int32(0)
        for it in cutlass.range(my_tokens, unroll=1):
            token = cta + it * nctas
            b = it % 2
            active = max(min(lens[token], max_keys), 1)
            ntiles = (active + KV_TILE - 1) // KV_TILE
            m_run = -cutlass.Float32.inf
            l_run = cutlass.Float32(0.0)
            for j in cutlass.range(ntiles, unroll=1):
                ps = gt % P_STAGES
                cute.arch.mbarrier_wait(s_full, gt % 2)
                valid = active - (j * KV_TILE + kh * 64)
                local = -cutlass.Float32.inf
                if valid >= 64:
                    cute.copy(red_copy, red_thread.partition_S(s_view), (s, smax))
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.mbarrier_arrive(s_empty)
                    local = _mul(smax[0], scale_log2)
                else:
                    cute.copy(plain_copy, plain_thread.partition_S(s_view), s)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.mbarrier_arrive(s_empty)
                    for i in cutlass.range_constexpr(64):
                        s[i] = cutlass.select_(i < valid, s[i], -cutlass.Float32.inf)
                    mx = -cutlass.Float32.inf
                    for i in cutlass.range_constexpr(32):
                        mx = _max(mx, _max(s[2 * i], s[2 * i + 1]))
                    local = _mul(mx, scale_log2)
                # The other key half of this head row lives in warp warp ^ 2.
                max_sm[head, kh, gt % 2] = local
                cute.arch.barrier(barrier_id=2, number_of_threads=SOFT_THREADS)
                m_new = _max(m_run, _max(local, max_sm[head, 1 - kh, gt % 2]))
                alpha = _ex2(_sub(m_run, m_new))
                neg_m = _sub(cutlass.Float32(LOG2_P_SCALE), m_new)
                sx = cutlass.Float32(0.0)
                sy = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    # fma.rn.f32x2 / add.rn.f32x2, as the engine kernel's fmaF32x2 / addF32x2 (each lane IEEE)
                    x0, x1 = cute.arch.fma_packed_f32x2(
                        (s[4 * i + 0], s[4 * i + 1]), (scale_log2, scale_log2), (neg_m, neg_m)
                    )
                    x2, x3 = cute.arch.fma_packed_f32x2(
                        (s[4 * i + 2], s[4 * i + 3]), (scale_log2, scale_log2), (neg_m, neg_m)
                    )
                    p0 = _ex2(_min_nan(x0, LOG2_P_SCALE))
                    p1 = _ex2(_min_nan(x1, LOG2_P_SCALE))
                    p2 = _ex2(_min_nan(x2, LOG2_P_SCALE))
                    p3 = _ex2(_min_nan(x3, LOG2_P_SCALE))
                    q01, q23 = cute.arch.add_packed_f32x2((p0, p2), (p1, p3))
                    sx, sy = cute.arch.add_packed_f32x2((sx, sy), (q01, q23))
                    pw[i] = _e4m3x4(p0, p1, p2, p3)
                l_run = _fma(l_run, alpha, _add(sx, sy))
                # Stage P(gt) to SMEM first (reusing stage ps from gt - P_STAGES), freeing pw before O-rescale.
                if gt >= P_STAGES:
                    cute.arch.mbarrier_wait(p_empty + ps, ((gt - P_STAGES) // P_STAGES) % 2)
                # P tile [64 heads x 128 keys] K-major, 128B swizzle: 16-byte chunk c of row r lives at
                # r * 128 + ((c ^ (r % 8)) * 16).
                p_row = spt_raw + ps * (HEADS * KV_TILE) + head * KV_TILE
                for k in cutlass.range_constexpr(4):
                    chunk = kh * 4 + k
                    dst = cute.make_tensor(
                        cute.recast_ptr(
                            (p_row + ((chunk ^ (head % 8)) * 16)).align(16), dtype=cutlass.Uint32
                        ),
                        cute.make_layout(4),
                    )
                    cute.autovec_copy(cute.local_tile(pw, (4,), (k,)), dst)
                cute.arch.fence_view_async_shared()
                # PV(gt - 1) must retire before O is rescaled, and O-rescale must retire before PV(gt) consumes p_full.
                if cute.arch.vote_any_sync(alpha != 1.0) & (j > 0):
                    cute.arch.mbarrier_wait(
                        p_empty + (gt - 1) % P_STAGES, ((gt - 1) // P_STAGES) % 2
                    )
                    for c in cutlass.range(O_BUF_COLS // 64, unroll=1):
                        o_view = cute.make_tensor(tmem_ptr + b * O_BUF_COLS + c * 64, view64_layout)
                        cute.copy(o_ld, o_ld_thread.partition_S(o_view), ob)
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(32):
                            ob[2 * i], ob[2 * i + 1] = cute.arch.mul_packed_f32x2(
                                (ob[2 * i], ob[2 * i + 1]), (alpha, alpha)
                            )
                        cute.copy(o_st, ob, o_st_thread.partition_D(o_view))
                    cute.arch.fence_view_async_tmem_store()
                cute.arch.mbarrier_arrive(p_full + ps)
                m_run = m_new
                gt += 1
            if it >= 2:
                cute.arch.mbarrier_wait(o_empty + b, ((it // 2) % 2) ^ 1)
            norm_sm[head, kh, b] = l_run
            if kh == 0:
                mfin_sm[head, b] = m_run
            cute.arch.mbarrier_arrive(norm_full + b)

    elif warp < 8:
        # ------------------------------------------------------------------------------------------------ epilogue
        # Thread = TMEM lane: head 32 * (quad % 2) + lane owns the 128-channel quarter dq = quad // 2 of both
        # 256-channel O parts, i.e. blocks dq (part 0) and 2 + dq (part 1); column part * 128 + i is channel
        # part * 256 + dq * 128 + i.
        cpasync.prefetch_descriptor(out_tma_atom)
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        quad = warp - 4
        etid = tid - 128
        head = (quad % 2) * 32 + lane
        dq = quad // 2
        group = head // HEADS_PER_GROUP
        head_in_group = head - group * HEADS_PER_GROUP
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)
        ld_copy = tcgen05.make_tmem_copy(ld_atom, cute.make_tensor(tmem_ptr, view32_layout))
        ld_thread = ld_copy.get_slice(etid)
        red_atom = cute.make_copy_atom(
            tcgen05.LdRed32x32bOp(
                tcgen05.Repetition.x32, redOp=tcgen05.TmemLoadRedOp.MAXABS, nan=True
            ),
            cutlass.Float32,
        )
        red_copy = tcgen05.make_tmem_copy(red_atom, cute.make_tensor(tmem_ptr, view32_layout))
        red_thread = red_copy.get_slice(etid)
        frag = ld_thread.partition_D(
            view32_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 32)))
        ).shape
        x0 = cute.make_rmem_tensor(frag, cutlass.Float32)
        x1 = cute.make_rmem_tensor(frag, cutlass.Float32)
        x2 = cute.make_rmem_tensor(frag, cutlass.Float32)
        x3 = cute.make_rmem_tensor(frag, cutlass.Float32)
        xs = (x0, x1, x2, x3)  # block-local channel i is xs[i // 32][i % 32]
        mxl = cute.make_layout((1, frag[1], frag[2]))
        m0 = cute.make_rmem_tensor(mxl, cutlass.Float32)
        m1 = cute.make_rmem_tensor(mxl, cutlass.Float32)
        m2 = cute.make_rmem_tensor(mxl, cutlass.Float32)
        m3 = cute.make_rmem_tensor(mxl, cutlass.Float32)
        ms = (m0, m1, m2, m3)
        w = cute.make_rmem_tensor(8, cutlass.Uint32)
        bmm2_scale = bmm2[0]
        sink_log2 = _mul(sinks[head], LOG2_E)
        # the next token's position is loaded one token ahead; each lane holds pair `lane`'s cos / sin (the RoPE block's
        # owners broadcast them by shuffles), loaded before the waits
        pos_next = positions[min(cta, num_tokens - 1)]
        for it in cutlass.range(my_tokens, unroll=1):
            token = cta + it * nctas
            b = it % 2
            ph = (it // 2) % 2
            pos = pos_next
            pos_next = positions[min(token + nctas, num_tokens - 1)]
            lane_cos = cutlass.Float32(0.0)
            lane_sin = cutlass.Float32(0.0)
            if dq == 1:
                lane_cos = rope[pos, lane]
                lane_sin = rope[pos, 32 + lane]
            cute.arch.mbarrier_wait(norm_full + b, ph)
            l_sum = _add(norm_sm[head, 0, b], norm_sm[head, 1, b])
            e_sink = _ex2(_sub(sink_log2, mfin_sm[head, b]))
            den = _fma(cutlass.Float32(P_SCALE), e_sink, l_sum)
            o_scale = _div_rn(bmm2_scale, den)
            cute.arch.mbarrier_wait(o_full + b, ph)
            for part in cutlass.range_constexpr(2):
                base = b * O_BUF_COLS + part * 128
                block = part * 2 + dq
                # the block's 128 channels with each 32-channel chunk's max |o| (TMEM load with reduction)
                for c in cutlass.range_constexpr(4):
                    src = red_thread.partition_S(
                        cute.make_tensor(tmem_ptr + base + c * 32, view32_layout)
                    )
                    cute.copy(red_copy, src, (xs[c], ms[c]))
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(part == 1):
                    cute.arch.mbarrier_arrive(o_empty + b)
                amax = _max(_max(cutlass.Float32(0.0), m0[0]), m1[0])
                rope_block = cutlass.Boolean(False)
                if cutlass.const_expr(part == 1):
                    rope_block = dq == 1
                if rope_block:
                    # the 64 RoPE channels (x2, x3): GPT-J pairs rotated back with the token's cos / sin row, on the
                    # unnormalized O, and their max |o| after the rotation
                    for i in cutlass.range_constexpr(32):
                        xr = xs[2 + i // 16]
                        k = 2 * (i % 16)
                        cs = cute.arch.shuffle_sync(lane_cos, i)
                        sn = cute.arch.shuffle_sync(lane_sin, i)
                        a = xr[k]
                        d = xr[k + 1]
                        xr[k] = _fma(a, cs, _mul(d, sn))
                        xr[k + 1] = _fma(d, cs, -_mul(a, sn))
                    for i in cutlass.range_constexpr(32):
                        amax = _max(amax, _max(_abs(x2[i]), _abs(x3[i])))
                else:
                    amax = _max(amax, _max(m2[0], m3[0]))
                block_max = _max(_mul(amax, o_scale), cutlass.Float32(1e-12))
                mult = _mul(o_scale, _div_approx(cutlass.Float32(P_SCALE), block_max))
                if (it > 0) | (cutlass.const_expr(part > 0)):
                    if quad == 0:
                        if lane == 0:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier(barrier_id=3, number_of_threads=EPI_THREADS)
                s_row = (
                    s_out_raw
                    + group * (HEADS_PER_GROUP * 256)
                    + dq * (HEADS_PER_GROUP * 128)
                    + head_in_group * 128
                )
                for c in cutlass.range_constexpr(4):
                    src = xs[c]
                    for i in cutlass.range_constexpr(8):
                        y0, y1 = cute.arch.mul_packed_f32x2(
                            (src[4 * i], src[4 * i + 1]), (mult, mult)
                        )
                        y2, y3 = cute.arch.mul_packed_f32x2(
                            (src[4 * i + 2], src[4 * i + 3]), (mult, mult)
                        )
                        w[i] = _e4m3x4(y0, y1, y2, y3)
                    c0 = (2 * c) ^ head_in_group
                    c1 = (2 * c + 1) ^ head_in_group
                    dst0 = cute.make_tensor(
                        cute.recast_ptr((s_row + c0 * 16).align(16), dtype=cutlass.Uint32),
                        cute.make_layout(4),
                    )
                    dst1 = cute.make_tensor(
                        cute.recast_ptr((s_row + c1 * 16).align(16), dtype=cutlass.Uint32),
                        cute.make_layout(4),
                    )
                    cute.autovec_copy(cute.local_tile(w, (4,), (0,)), dst0)
                    cute.autovec_copy(cute.local_tile(w, (4,), (1,)), dst1)
                sc_val = _mul(block_max, cutlass.Float32(INV_P_SCALE))
                if scale_block_stride == cutlass.Int64(1):
                    s_scale[group, head_in_group * 4 + block] = sc_val
                else:
                    soff = (
                        cutlass.Int64(group) * scale_group_stride
                        + cutlass.Int64(head_in_group * 4 + block) * scale_block_stride
                        + cutlass.Int64(token) * scale_token_stride
                    )
                    _st_f32((out_scale.iterator + soff).toint(), sc_val)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=3, number_of_threads=EPI_THREADS)
                if quad == 0:
                    if lane == 0:
                        for g in cutlass.range_constexpr(GROUPS):
                            s_g = cute.make_tensor(
                                cute.recast_ptr(
                                    (s_out_raw + g * (HEADS_PER_GROUP * 256)).align(1024), dtype=fp8
                                ),
                                out_smem_layout,
                            )
                            bSG_s, bSG_g = cpasync.tma_partition(
                                out_tma_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(s_g, 0, 2),
                                cute.zipped_divide(out_tma_tensor, (HEADS_PER_GROUP, 256)),
                            )
                            cute.copy(
                                out_tma_atom, bSG_s, bSG_g[None, (g * num_tokens + token, part)]
                            )
                        cute.arch.cp_async_bulk_commit_group()
                if cutlass.const_expr(part == 1):
                    if scale_block_stride == cutlass.Int64(1):
                        for gi in cutlass.range_constexpr(2):
                            gg = quad * 2 + gi
                            soff_c = (
                                cutlass.Int64(gg) * scale_group_stride
                                + cutlass.Int64(token) * scale_token_stride
                                + cutlass.Int64(lane)
                            )
                            _st_f32((out_scale.iterator + soff_c).toint(), s_scale[gg, lane])

        if quad == 0:
            if lane == 0:
                cute.arch.cp_async_bulk_wait_group(0)

    elif warp == MMA_WARP:
        # ------------------------------------------------------------------------------------------------------ MMA
        tmem_base = tmem.retrieve_ptr(cutlass.Float32).toint()
        q_desc = _smem_desc(sq.iterator, DESC_K_SW128)
        kv_desc0 = _smem_desc(skv.iterator, DESC_K_SW128)
        v_desc0 = _smem_desc(skv.iterator, DESC_MN_SW128)
        p_desc = _smem_desc(spt_raw, DESC_K_SW128)
        gt = cutlass.Int32(0)
        prev_ntiles = cutlass.Int32(1)
        prev_active = cutlass.Int32(1)
        for it in cutlass.range(my_tokens, unroll=1):
            q_ph = it % 2
            active = max(min(lens[cta + it * nctas], max_keys), 1)
            ntiles = (active + KV_TILE - 1) // KV_TILE
            for j in cutlass.range(ntiles, unroll=1):
                if gt >= 1:
                    cute.arch.mbarrier_wait(s_empty, (gt - 1) % 2)
                for h in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_wait(
                        kv_full + 2 * (gt % KV_STAGES) + h, (gt // KV_STAGES) % 2
                    )
                k_d = kv_desc0 + (gt % KV_STAGES) * KV_STAGE_DESC
                s_acc = _tmem_acc(tmem_base, TMEM_S)
                is_first_tile = j == 0
                is_last_tile = j == ntiles - 1
                for c in cutlass.range_constexpr(Q_CHUNKS):
                    if is_first_tile:
                        cute.arch.mbarrier_wait(q_full + c, q_ph)
                    with cute.arch.elect_one():
                        _issue_qk_chunk(s_acc, q_desc, k_d, c)
                        if is_last_tile:
                            tcgen05.commit(q_empty + c)
                        if cutlass.const_expr(c == Q_CHUNKS - 1):
                            tcgen05.commit(s_full)
                if gt >= 1:
                    # PV of the previous block: the previous token's last when this is a token's first block
                    pit = cutlass.select_(is_first_tile, it - 1, it)
                    pb = pit % 2
                    pfirst = cutlass.select_(is_first_tile, prev_ntiles == 1, j == 1)
                    p_half2_empty = is_first_tile & (
                        prev_active <= (prev_ntiles - 1) * KV_TILE + KV_HALF
                    )
                    _issue_pv(
                        tmem_base, v_desc0, p_desc, p_full, p_empty, kv_empty, o_full, o_empty, gt - 1, pb, pfirst,
                        is_first_tile, pit, p_half2_empty,
                    )  # fmt: skip
                gt += 1
            prev_ntiles = ntiles
            prev_active = active
        if my_tokens > 0:
            last_it = my_tokens - 1
            last_half2_empty = prev_active <= (prev_ntiles - 1) * KV_TILE + KV_HALF
            _issue_pv(
                tmem_base, v_desc0, p_desc, p_full, p_empty, kv_empty, o_full, o_empty, gt - 1, last_it % 2,
                prev_ntiles == 1, cutlass.Boolean(True), last_it, last_half2_empty,
            )  # fmt: skip

    elif warp < LOAD_WARP + 2:
        # ------------------------------------------------------------------------------------------------ KV loads
        # Flat loop over this CTA's blocks. The next block's row indices are loaded unconditionally (clamped address)
        # one block ahead and only validated at use, so their global-load latency stays hidden.
        cpasync.prefetch_descriptor(kv_tma_atom)
        loader = warp - LOAD_WARP
        it = cutlass.Int32(0)
        j = cutlass.Int32(0)
        gt = cutlass.Int32(0)
        token = cta
        active = cutlass.Int32(1)
        ntiles = cutlass.Int32(1)
        if my_tokens > 0:
            active = max(min(lens[token], max_keys), 1)
            ntiles = (active + KV_TILE - 1) // KV_TILE
        p_first = loader * KV_HALF + lane
        raw0_pos = token * max_keys + min(p_first, max_keys - 1)
        raw1_pos = token * max_keys + min(p_first + 32, max_keys - 1)
        raw0 = _load_i32_no_allocate((indices.iterator + raw0_pos).toint())
        raw1 = _load_i32_no_allocate((indices.iterator + raw1_pos).toint())
        ok0 = p_first < active
        ok1 = p_first + 32 < active
        while it < my_tokens:
            cj = j
            cactive = active
            # the engine kernel's rule: a key past the token's count, or an index outside the bank, reads bank row 0
            idx0 = cutlass.select_(ok0, raw0, cutlass.Int32(0))
            idx1 = cutlass.select_(ok1, raw1, cutlass.Int32(0))
            idx0 = cutlass.select_(idx0 >= bank_rows, cutlass.Int32(0), idx0)
            idx0 = cutlass.select_(idx0 < 0, cutlass.Int32(0), idx0)
            idx1 = cutlass.select_(idx1 >= bank_rows, cutlass.Int32(0), idx1)
            idx1 = cutlass.select_(idx1 < 0, cutlass.Int32(0), idx1)
            j += 1
            if j == ntiles:
                j = cutlass.Int32(0)
                it += 1
                if it < my_tokens:
                    token = cta + it * nctas
                    active = max(min(lens[token], max_keys), 1)
                    ntiles = (active + KV_TILE - 1) // KV_TILE
            np0 = j * KV_TILE + p_first
            raw0_pos = token * max_keys + min(np0, max_keys - 1)
            raw1_pos = token * max_keys + min(np0 + 32, max_keys - 1)
            raw0 = _load_i32_no_allocate((indices.iterator + raw0_pos).toint())
            raw1 = _load_i32_no_allocate((indices.iterator + raw1_pos).toint())
            ok0 = np0 < active
            ok1 = np0 + 32 < active
            stage = gt % KV_STAGES
            pos0 = cj * KV_TILE + p_first
            # 64 consecutive bank rows (e.g. the SWA window) load with one tiled TMA box per 128-byte column chunk
            # instead of gather4.
            first = cute.arch.shuffle_sync(idx0, 0)
            half_empty = (cj * KV_TILE + loader * KV_HALF) >= cactive
            # Only full contiguous halves can use tiled TMA. Partial halves must not read unused rows.
            contiguous = (~half_empty) & cute.arch.vote_all_sync(
                (pos0 + 32 < cactive) & (idx0 == first + lane) & (idx1 == first + 32 + lane)
            )
            if gt >= KV_STAGES:
                cute.arch.mbarrier_wait(kv_empty + stage, ((gt // KV_STAGES) % 2) ^ 1)
            kv_tile = cute.local_tile(skv[None, None, stage], (KV_HALF, HEAD_DIM), (loader, 0))
            tx_bytes = cutlass.select_(
                half_empty, cutlass.Int32(0), cutlass.Int32(KV_HALF * HEAD_DIM)
            )
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(kv_full + 2 * stage + loader, tx_bytes)
            if not half_empty:
                if contiguous:
                    run_shared, run_global = cpasync.tma_partition(
                        run_tma_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(kv_tile, 0, 2),
                        cute.zipped_divide(
                            cute.domain_offset((first, 0), run_tma_tensor), (KV_HALF, HEAD_DIM)
                        ),
                    )
                    cute.copy(
                        run_tma_atom, run_global[None, (0, 0)], run_shared, tma_bar_ptr=kv_full + 2 * stage + loader,
                        cache_policy=cutlass.Int64(L2_EVICT_LAST),
                    )  # fmt: skip
                else:
                    selected[loader * KV_HALF + lane, stage] = cutlass.select_(
                        pos0 < cactive, idx0, first
                    )
                    selected[loader * KV_HALF + lane + 32, stage] = cutlass.select_(
                        pos0 + 32 < cactive, idx1, first
                    )
                    cute.arch.sync_warp()
                    stage_indices = cute.local_tile(selected[None, stage], (KV_HALF,), (loader,))
                    for wave in cutlass.range_constexpr(2):
                        wave_tile = cute.local_tile(kv_tile, (32, HEAD_DIM), (wave, 0))
                        wave_indices = cute.local_tile(stage_indices, (32,), (wave,))
                        reg_idx = cute.make_rmem_tensor(32, cutlass.Int32)
                        cute.autovec_copy(wave_indices, reg_idx)
                        gather_indices = cute.make_tensor(
                            reg_idx.iterator, cute.make_layout((32, HEAD_DIM), stride=(1, 0))
                        )
                        _gather_wave(
                            kv_tma_atom,
                            kv_tma_tensor,
                            wave_tile,
                            gather_indices,
                            kv_full + 2 * stage + loader,
                        )
            gt += 1

    elif warp == Q_WARP:
        # ------------------------------------------------------------------------------------------------- Q loads
        # One Q buffer: refilled once the previous token's last QK retired; the following token's Q and indices are
        # warmed into L2 meanwhile.
        cpasync.prefetch_descriptor(q_tma_atom)
        q_addr = q.iterator.toint()
        idx_addr = indices.iterator.toint()
        for it in cutlass.range(my_tokens, unroll=1):
            token = cta + it * nctas
            for c in cutlass.range_constexpr(Q_CHUNKS):
                if it >= 1:
                    cute.arch.mbarrier_wait(q_empty + c, (it - 1) % 2)
                q_shared, q_global = cpasync.tma_partition(
                    q_tma_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sq[None, None, c], 0, 2),
                    cute.zipped_divide(q_tma_tensor, (HEADS, Q_CHUNK_DIM)),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_full + c, HEADS * Q_CHUNK_DIM)
                cute.copy(
                    q_tma_atom, q_global[None, (token, c)], q_shared, tma_bar_ptr=q_full + c,
                    cache_policy=cutlass.Int64(L2_EVICT_FIRST),
                )  # fmt: skip
            with cute.arch.elect_one():
                nt = cutlass.Int64(min(token + nctas, num_tokens - 1))
                _prefetch_l2_bulk(q_addr + nt * (HEADS * HEAD_DIM), HEADS * HEAD_DIM)
                _prefetch_l2_bulk(idx_addr + nt * (max_keys * 4), max_keys * 4)

    cute.arch.sync_threads()
    tmem.free(tmem.retrieve_ptr(cutlass.Float32))


@cute.jit
def _launch(
    q: cute.Tensor,
    bank: cute.Tensor,
    indices: cute.Tensor,
    lens: cute.Tensor,
    bmm1: cute.Tensor,
    bmm2: cute.Tensor,
    sinks: cute.Tensor,
    positions: cute.Tensor,
    rope: cute.Tensor,
    out: cute.Tensor,
    out_scale: cute.Tensor,
    scale_group_stride: cutlass.Int64,
    scale_block_stride: cutlass.Int64,
    scale_token_stride: cutlass.Int64,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
):
    fp8 = cutlass.Float8E4M3FN
    k_major = OperandMajorMode.K
    # Layout-only atoms: 128-lane fp32 TMEM views with 32 / 64 columns.
    view32_mma = cute.make_tiled_mma(
        tcgen05.SM107MmaFP8Op(
            fp8, fp8, cutlass.Float32, (128, 32, MMA_K), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, k_major,
            k_major,
        )
    )  # fmt: skip
    view64_mma = cute.make_tiled_mma(
        tcgen05.SM107MmaFP8Op(
            fp8, fp8, cutlass.Float32, (128, 64, MMA_K), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, k_major,
            k_major,
        )
    )  # fmt: skip
    k_sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, fp8)
    q_layout = cute.tile_to_shape(k_sw128, (HEADS, Q_CHUNK_DIM), order=(0, 1))
    kv_layout = cute.tile_to_shape(k_sw128, (KV_TILE, HEAD_DIM), order=(0, 1))
    pt_layout = cute.tile_to_shape(k_sw128, (HEADS, KV_TILE), order=(0, 1))
    num_tokens = q.shape[0]
    flat_q = cute.make_tensor(
        q.iterator, cute.make_layout((num_tokens * HEADS, HEAD_DIM), stride=(HEAD_DIM, 1))
    )
    q_tma_atom, q_tma_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), flat_q, q_layout, (HEADS, Q_CHUNK_DIM)
    )
    flat_kv = cute.make_tensor(
        bank.iterator, cute.make_layout((bank.shape[0], HEAD_DIM), stride=(HEAD_DIM, 1))
    )
    index_layout = cute.make_layout((KV_HALF, HEAD_DIM), stride=(1, 0))
    gather_layout = cute.tile_to_shape(k_sw128, (KV_HALF, HEAD_DIM), order=(0, 1))
    kv_tma_atom, kv_tma_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensor2DGather4G2SOp(),
        flat_kv,
        gather_layout,
        (KV_HALF, HEAD_DIM),
        gmem_coord_tensor=cute.make_tensor(indices.iterator, index_layout),
    )
    run_tma_atom, run_tma_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), flat_kv, gather_layout, (KV_HALF, HEAD_DIM)
    )
    out_smem_layout = cute.tile_to_shape(k_sw128, (HEADS_PER_GROUP, 256), order=(0, 1))
    flat_out = cute.make_tensor(
        out.iterator,
        cute.make_layout((GROUPS * num_tokens * HEADS_PER_GROUP, HEAD_DIM), stride=(HEAD_DIM, 1)),
    )
    out_tma_atom, out_tma_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), flat_out, out_smem_layout, (HEADS_PER_GROUP, 256)
    )
    _attn_kernel(
        q, bank, indices, lens, bmm1, bmm2, sinks, positions, rope, out, out_scale, scale_group_stride,
        scale_block_stride, scale_token_stride, view32_mma, view64_mma, q_layout, kv_layout, pt_layout, q_tma_atom,
        q_tma_tensor, kv_tma_atom, kv_tma_tensor, run_tma_atom, run_tma_tensor,
        out_smem_layout, out_tma_atom, out_tma_tensor,
    ).launch(grid=(num_ctas, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip


@cache
def _compile(device_index: int):
    """Reuse the symbolic kernel across row counts on one device."""
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare sparse prefill before graph capture")
    m = cute.sym_int32(symbol="M")
    rows = cute.sym_int32(symbol="bank_rows")
    keys = cute.sym_int32(symbol="max_keys")
    tab = cute.sym_int32(symbol="pos_table_len")
    nsc = cute.sym_int32(symbol="scale_elems")

    def fake(dtype, shape):
        return make_fake_compact_tensor(
            dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=16
        )

    fp8 = cutlass.Float8E4M3FN
    args = [
        fake(fp8, (m, HEADS, HEAD_DIM)),
        fake(fp8, (rows, HEAD_DIM)),
        fake(cutlass.Int32, (m, keys)),
        fake(cutlass.Int32, (m,)),
        fake(cutlass.Float32, (2,)),
        fake(cutlass.Float32, (1,)),
        fake(cutlass.Float32, (HEADS,)),
        fake(cutlass.Int32, (m,)),
        fake(cutlass.Float32, (tab, 64)),
        fake(fp8, (GROUPS, m, HEADS_PER_GROUP * HEAD_DIM)),
        fake(cutlass.Float32, (nsc,)),
    ]
    return cute.compile(
        _launch, *args, cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi",
    )  # fmt: skip


def prepare_sparse_context(device: torch.device) -> None:
    """Compile the symbolic kernel before a context graph can capture it."""
    with torch.cuda.device(device):
        _compile(torch.cuda.current_device())


def sparse_context_sm107(
    q: torch.Tensor,
    bank: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    bmm1: torch.Tensor,
    bmm2: torch.Tensor,
    sink: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
) -> None:
    """Write the grouped E4M3 output and one FP32 scale for each 128 channels."""
    n = q.shape[0]
    if scale.shape[2] > n:
        scale[:, :, n:].zero_()
    if n == 0:
        return
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    fn = _compile(q.get_device())
    gs, bs, ts = scale.stride()
    base = scale.transpose(1, 2).view(-1)
    fn(
        q,
        bank,
        indices[:n],
        lens[:n],
        bmm1,
        bmm2,
        sink,
        positions[:n],
        cos_sin,
        data,
        base,
        gs,
        bs,
        ts,
        min(n, sms),
    )
