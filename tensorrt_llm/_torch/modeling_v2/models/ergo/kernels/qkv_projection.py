# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Project nine verification rows and normalize four query heads and one key head on SM103.

Each cluster computes one head. Each CTA computes one K slice and owns one token
column of the padded result. CTAs exchange FP32 partials in distributed shared
memory. Each owner adds the partials in K order and rounds to BF16 before RMSNorm.
Local layers rotate adjacent pairs. Global layers append unit-scale E4M3 keys and values.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as ptx
from .paged_attention_ptx import _asm, _ir
from .qkv_projection_plan import HEAD_DIM, HIDDEN, OUTPUT, PAGE, Q_HEADS, ROWS
from .small_projection_ptx import mma_ss_f16, tma_load_2d, tmem_dealloc_at

SPLIT = 16  # One cluster spans the 16 columns of one MMA tile.
BK = 64
STAGES = HIDDEN // (SPLIT * BK)
WEIGHT_BYTES = HEAD_DIM * BK * 2
INPUT_BYTES = SPLIT * BK * 2
STAGE_BYTES = WEIGHT_BYTES + INPUT_BYTES
MAILBOX_BYTES = SPLIT * HEAD_DIM * 4
# Reserve the cross-warp sums, alignment padding, TMEM address and barriers.
SMEM_BYTES = STAGES * STAGE_BYTES + MAILBOX_BYTES + 256 + 2 * 1024 + 256 + 8 * (2 * STAGES + 2) + 64
TMEM_COLS = 32
WAIT_TRAP_NS = 2_000_000_000


@dsl_user_op
def cluster_ctarank(*, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [], "mov.u32 $0, %cluster_ctarank;", "=r", side_effects=False, loc=loc, ip=ip)
    )


@dsl_user_op
def cluster_id_x(*, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [], "mov.u32 $0, %clusterid.x;", "=r", side_effects=False, loc=loc, ip=ip)
    )


@dsl_user_op
def cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
    """Publish initialized mailboxes to the cluster."""
    _asm(None, [], "barrier.cluster.arrive.relaxed;", "", loc=loc, ip=ip)


@dsl_user_op
def cluster_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    """Map a local address into another CTA in this cluster."""
    return Int32(
        _asm(
            T.i32(),
            _ir((Int32(addr), Int32(rank)), loc, ip),
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mbar_try_wait_cluster(bar: Int32, phase: Int32, *, loc=None, ip=None) -> Int32:
    """Acquire the writes from all other CTAs when the barrier completes."""
    return Int32(
        _asm(
            T.i32(),
            _ir((Int32(bar), Int32(phase)), loc, ip),
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.s32 $0, 1, 0, p;\n\t}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _send_partial(
    addr: Int32, value: Float32, barrier: Int32, local: Int32, *, loc=None, ip=None
) -> None:
    """Send one FP32 partial. Each remote store completes four bytes on the owner's barrier."""
    _asm(
        None,
        _ir((Int32(addr), Float32(value), Int32(barrier), Int32(local)), loc, ip),
        "{\n\t.reg .pred p;\n\tsetp.eq.s32 p, $3, 0;\n\t"
        "@p st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];\n\t}",
        "r,f,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_local(addr: Int32, value: Float32, local: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(addr), Float32(value), Int32(local)), loc, ip),
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.shared.f32 [$0], $1;\n\t}",
        "r,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def shfl_xor_f32(x: Float32, d: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x),), loc, ip),
            f"shfl.sync.bfly.b32 $0, $1, {int(d)}, 31, -1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


def _un(op):
    @dsl_user_op
    def f(x, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                _ir((Float32(x),), loc, ip),
                f"{op} $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    return f


# Match the non-FTZ approximations in the standalone QK kernel.
lg2_approx = _un("lg2.approx.f32")
ex2_approx = _un("ex2.approx.f32")
sin_approx = _un("sin.approx.f32")
cos_approx = _un("cos.approx.f32")
rsqrt_approx = _un("rsqrt.approx.f32")


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b)), loc, ip),
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b)), loc, ip),
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b), Float32(c)), loc, ip),
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def neg_f32(a, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a),), loc, ip),
            "neg.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def round_bf16(x, *, loc=None, ip=None) -> Float32:
    """Round to nearest BF16 and widen back to FP32."""
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x),), loc, ip),
            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tmov.b32 $0, {0, h};\n\t}",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32_s32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Int32(x),), loc, ip),
            "cvt.rn.f32.s32 $0, $1;",
            "=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_g_bf16_p(addr: Int64, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Store one BF16 value for each active row."""
    _asm(
        None,
        _ir((Int64(addr), Float32(v), Int32(pred)), loc, ip),
        "{\n\t.reg .pred p;\n\t.reg .b16 h;\n\tsetp.ne.s32 p, $2, 0;\n\tcvt.rn.bf16.f32 h, $1;\n\t"
        "@p st.global.b16 [$0], h;\n\t}",
        "l,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_g_e4m3_p(addr: Int64, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Clamp to the finite E4M3 range and store the low byte of the packed pair."""
    _asm(
        None,
        _ir((Int64(addr), Float32(v), Int32(pred)), loc, ip),
        "{\n\t.reg .pred p;\n\t.reg .f32 a, z;\n\t.reg .b16 h;\n\tsetp.ne.s32 p, $2, 0;\n\t"
        "max.f32 a, $1, 0fC3E00000;\n\tmin.f32 a, a, 0f43E00000;\n\tmov.f32 z, 0f00000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h, z, a;\n\t@p st.global.b8 [$0], h;\n\t}",
        "l,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_g_s32_p(addr: Int64, pred: Int32, *, loc=None, ip=None) -> Int32:
    """Read one int32 from an active row or return zero."""
    return Int32(
        _asm(
            T.i32(),
            _ir((Int64(addr), Int32(pred)), loc, ip),
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, 0;\n\t"
            "@p ld.global.nc.s32 $0, [$1];\n\t}",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))


@dsl_user_op
def trap(*, loc=None, ip=None) -> None:
    _asm(None, [], "trap;", "", loc=loc, ip=ip)


class ErgoQkvProjectionKernel:
    """Use one TMA producer warp, one MMA warp and four output warps in each CTA."""

    def __init__(self, rotate: bool, eps: float, theta: float, enable_pdl: bool) -> None:
        self.rotate = rotate
        self.eps = eps
        self.theta = theta
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(
        self,
        x: Int64,
        weight: Int64,
        out: Int64,
        qkw: Int64,
        positions: Int64,
        pool: Int64,
        table: Int64,
        plane_stride: Int32,
        lengths: Int64,
        stream: cuda.CUstream,
    ) -> None:
        tmx = create_tensor_map_tiled(
            x,
            BFloat16,
            [HIDDEN, ROWS],
            [2 * HIDDEN // 16],
            [BK, SPLIT],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        tmw = create_tensor_map_tiled(
            weight,
            BFloat16,
            [HIDDEN, OUTPUT],
            [2 * HIDDEN // 16],
            [BK, HEAD_DIM],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(tmx, tmw, out, qkw, positions, pool, table, plane_stride, lengths).launch(
            grid=((Q_HEADS + 2) * SPLIT, 1, 1),
            block=(192, 1, 1),
            cluster=(SPLIT, 1, 1),
            smem=SMEM_BYTES,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tmx: cutlass.GridConstant[TensorMap],
        tmw: cutlass.GridConstant[TensorMap],
        out: Int64,
        qkw: Int64,
        positions: Int64,
        pool: Int64,
        table: Int64,
        plane_stride: Int32,
        lengths: Int64,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cluster_ctarank()
        head = cluster_id_x()
        k_start = rank * Int32(STAGES)
        n_start = head * Int32(HEAD_DIM)
        alloc = cutlass.memory.SmemAllocator()
        weights = alloc.allocate_tensor(
            BFloat16, cute.make_layout((HEAD_DIM * BK, STAGES)), byte_alignment=1024
        )
        inputs = alloc.allocate_tensor(
            BFloat16, cute.make_layout((SPLIT * BK, STAGES)), byte_alignment=1024
        )
        mailbox = alloc.allocate_tensor(
            Float32, cute.make_layout(SPLIT * HEAD_DIM), byte_alignment=16
        )
        sums = alloc.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
        tmem = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        full = alloc.allocate_array(Int64, 2 * STAGES + 2, byte_alignment=8)
        empty = full + STAGES
        accumulated = full + 2 * STAGES
        received = full + 2 * STAGES + 1

        if warp == Int32(0):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                cute.arch.mbarrier_init(accumulated, 1)
                cute.arch.mbarrier_init(received, 1)
                cute.arch.mbarrier_init_fence()
                # Each peer sends one column. The local store uses a separate CTA barrier.
                cute.arch.mbarrier_arrive_and_expect_tx(received, (SPLIT - 1) * HEAD_DIM * 4)
        if warp == Int32(1):
            ptx.tmem_alloc(tmem.iterator, TMEM_COLS)
            cute.arch.relinquish_tmem_alloc_permit()
        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        ptx.fence_after_thread_sync()
        cluster_arrive_relaxed()
        tbase = tmem[0]
        wb = Int32(weights.iterator.toint())
        xb = Int32(inputs.iterator.toint())
        mbase = Int32(mailbox.iterator.toint())
        sbase = Int32(sums.iterator.toint())
        receive_bar = Int32(received.toint())

        if warp == Int32(0):
            tw = tmw.get_ptr().toint()
            tx = tmx.get_ptr().toint()
            with cute.arch.elect_one():
                ptx.tma_prefetch_desc(tw)
                ptx.tma_prefetch_desc(tx)
            # Weights are immutable. Issue their transfers before waiting for the activation producer.
            for s in cutlass.range_constexpr(STAGES):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, STAGE_BYTES)
                    ptx.tma_load_2d_hint(
                        wb + Int32(s * WEIGHT_BYTES),
                        tw,
                        (k_start + Int32(s)) * Int32(BK),
                        n_start,
                        (full + s).toint(),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            for s in cutlass.range_constexpr(STAGES):
                with cute.arch.elect_one():
                    tma_load_2d(
                        xb + Int32(s * INPUT_BYTES),
                        tx,
                        (k_start + Int32(s)) * Int32(BK),
                        Int32(0),
                        (full + s).toint(),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            for j in range(STAGES):
                cute.arch.mbarrier_wait(empty + j, 0)

        if warp == Int32(1):
            idesc = ptx.make_bf16_idesc(HEAD_DIM, SPLIT)
            for j in range(STAGES):
                cute.arch.mbarrier_wait(full + j, 0)
                ptx.fence_after_thread_sync()
                wd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                    ((wb + j * Int32(WEIGHT_BYTES)) >> 4) & 0x3FFF
                )
                xd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                    ((xb + j * Int32(INPUT_BYTES)) >> 4) & 0x3FFF
                )
                first = cutlass.select_(j > Int32(0), Int32(1), Int32(0))
                for kk in cutlass.range_constexpr(4):
                    if const_expr(kk == 0):
                        acc = first
                    else:
                        acc = Int32(1)
                    mma_ss_f16(tbase, wd + Uint64(2 * kk), xd + Uint64(2 * kk), idesc, acc)
                ptx.commit(empty + j)
            ptx.commit(accumulated)

        if warp >= Int32(2):
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            cute.arch.mbarrier_wait(accumulated, 0)
            ptx.fence_after_thread_sync()
        cluster_wait()
        if warp >= Int32(2):
            # TMEM quadrants follow the warp index modulo four. The reduction uses linear head indices.
            lane0 = (warp % Int32(4)) * Int32(32)
            partials = ptx.tmem_ld(lane0, tbase, "32x32b", SPLIT)
            ptx.wait_ld()
            addr = mbase + Int32(4) * (rank * Int32(HEAD_DIM) + lane0 + lane)
            for dest in cutlass.range_constexpr(SPLIT):
                local = cutlass.select_(rank == Int32(dest), Int32(1), Int32(0))
                _store_local(addr, partials[dest], local)
                _send_partial(
                    mapa(addr, Int32(dest)), partials[dest], mapa(receive_bar, Int32(dest)), local
                )
            ptx.bar_sync(1, 128)
            # A failed exchange must not leave the next collective waiting indefinitely.
            start = globaltimer()
            while mbar_try_wait_cluster(receive_bar, Int32(0)) == Int32(0):
                if globaltimer() - start > Int64(WAIT_TRAP_NS):
                    trap()
            self._finish(
                out,
                qkw,
                positions,
                pool,
                table,
                plane_stride,
                lengths,
                rank,
                head,
                tid - Int32(64),
                mbase,
                sbase,
            )

        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        if warp == Int32(1):
            ptx.fence_after_thread_sync()
            tmem_dealloc_at(tbase, TMEM_COLS)

    @cute.jit
    def _finish(
        self, out, qkw, positions, pool, table, plane_stride, lengths, row, head, dim, mbase, sbase
    ) -> None:
        """Reduce each column in K order. Match the standalone QK reduction and BF16 rounding points."""
        is_q = head < Int32(Q_HEADS)
        is_v = head == Int32(Q_HEADS + 1)
        qk_index = cutlass.select_(is_q, Int32(0), Int32(HEAD_DIM)) + dim
        scale = ptx.ld_g_f32_cg(qkw + Int64(4) * Int64(qk_index))
        acc = ptx.ld_s_f32(mbase + Int32(4) * dim)
        for src in cutlass.range_constexpr(1, SPLIT):
            part = ptx.ld_s_f32(mbase + Int32(4) * (Int32(src * HEAD_DIM) + dim))
            acc = add_rn(acc, part)
        value = round_bf16(acc)
        sq = mul_rn(value, value)
        for i in cutlass.range_constexpr(5):
            sq = add_rn(sq, shfl_xor_f32(sq, 16 >> i))
        if dim % Int32(32) == Int32(0):
            ptx.st_s_f32(sbase + (dim // Int32(32)) * Int32(4), sq)
        ptx.bar_sync(1, 128)
        total = add_rn(
            add_rn(ptx.ld_s_f32(sbase), ptx.ld_s_f32(sbase + Int32(8))),
            add_rn(ptx.ld_s_f32(sbase + Int32(4)), ptx.ld_s_f32(sbase + Int32(12))),
        )
        rs = rsqrt_approx(add_rn(mul_rn(total, Float32(1.0 / HEAD_DIM)), Float32(self.eps)))
        norm = round_bf16(mul_rn(mul_rn(value, rs), scale))
        active = cutlass.select_(row < Int32(ROWS), Int32(1), Int32(0))
        if const_expr(self.rotate):
            neg = mul_rn(lg2_approx(Float32(self.theta)), Float32(-2.0 / HEAD_DIM))
            freq = ex2_approx(mul_rn(cvt_f32_s32(dim // Int32(2)), neg))
            pos = ld_g_s32_p(positions + Int64(4) * Int64(row), active)
            angle = mul_rn(cvt_f32_s32(pos), freq)
            partner = shfl_xor_f32(norm, 1)
            ps = mul_rn(partner, sin_approx(angle))
            odd = (dim & Int32(1)) != Int32(0)
            norm = round_bf16(
                fma_rn(norm, cos_approx(angle), cutlass.select_(odd, ps, neg_f32(ps)))
            )
        result = cutlass.select_(is_v, value, norm)
        index = row * Int32(OUTPUT) + head * Int32(HEAD_DIM) + dim
        st_g_bf16_p(out + Int64(2) * Int64(index), result, active)
        if const_expr(not self.rotate):
            # An inactive request has no writable page, even if the table contains stale indices.
            write = cutlass.select_(is_q, Int32(0), active)
            length = ld_g_s32_p(lengths, write)
            write = cutlass.select_(length >= Int32(ROWS), write, Int32(0))
            token = cutlass.select_(write != Int32(0), length - Int32(ROWS) + row, Int32(0))
            plane = cutlass.select_(is_v, plane_stride, Int32(0))
            page = token // Int32(PAGE)
            block = ld_g_s32_p(table + Int64(4) * Int64(plane + page), write)
            offset = Int64(block) * Int64(PAGE * HEAD_DIM) + Int64(
                (token % Int32(PAGE)) * Int32(HEAD_DIM) + dim
            )
            st_g_e4m3_p(pool + offset, result, write)


ErgoQkvProjectionKernel.kernel.set_name_prefix(
    ErgoQkvProjectionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
