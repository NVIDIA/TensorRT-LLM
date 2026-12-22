# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compute FP32 router logits for a nine-row verification block on SM103.

An eight-CTA cluster computes sixteen experts. Each CTA stages its own
1024-column weight slice before waiting for the previous grid. Eight warps
accumulate BF16 products in FP32. After the local reduction, each nonleader
sends its rows to the leader, which sums in CTA rank order.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

WARPS = 8
THREADS = WARPS * 32
PAD = 16  # bytes of padding a shared row: ldmatrix's 8 row addresses then fall in 8 distinct 16 B bank groups


def _asm(result, operands, text, constraints, *, side_effects=True, loc=None, ip=None):
    if side_effects:
        constraints = constraints + ",~{memory}" if constraints else "~{memory}"
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _ir(values, loc, ip):
    return [v.ir_value(loc=loc, ip=ip) for v in values]


@dsl_user_op
def cp_async_16(dst_smem: Int32, src: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(dst_smem), Int64(src)), loc, ip),
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.commit_group;", "", loc=loc, ip=ip)


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.wait_group 0;", "", loc=loc, ip=ip)


@dsl_user_op
def st_s_zero16(addr: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(addr),), loc, ip),
        "st.shared.v4.b32 [$0], {0, 0, 0, 0};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldmatrix_x4(addr: Int32, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([T.i32()] * 4)
    v = _asm(
        st,
        _ir((Int32(addr),), loc, ip),
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def mma_bf16_16816(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    st = llvm.StructType.get_literal([T.f32()] * 4)
    v = _asm(
        st,
        _ir(
            (
                Uint32(a0),
                Uint32(a1),
                Uint32(a2),
                Uint32(a3),
                Uint32(b0),
                Uint32(b1),
                Float32(c0),
                Float32(c1),
                Float32(c2),
                Float32(c3),
            ),
            loc,
            ip,
        ),
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
        "{$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_s_v2f32(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(addr), Float32(a), Float32(b)), loc, ip),
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_s_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(), _ir((Int32(addr),), loc, ip), "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def cluster_ctarank(*, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [], "mov.u32 $0, %cluster_ctarank;", "=r", side_effects=False, loc=loc, ip=ip)
    )


@dsl_user_op
def mapa_shared(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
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
def cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def cluster_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.wait.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_init(bar: Int32, count: int, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(bar),), loc, ip),
        f"mbarrier.init.shared::cta.b64 [$0], {int(count)};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_mbarrier_init_cluster(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_expect_tx(bar: Int32, nbytes: Int32, *, loc=None, ip=None) -> None:
    """arrive + expect_tx on a local mbarrier (shared::cta offset)."""
    _asm(
        None,
        _ir((Int32(bar), Int32(nbytes)), loc, ip),
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait_cl(bar: Int32, parity: Int32, *, loc=None, ip=None) -> None:
    """Wait for phase `parity` of the local mbarrier with acquire.cluster (completed by other CTAs' st.async)."""
    _asm(
        None,
        _ir((Int32(bar), Int32(parity)), loc, ip),
        "{\n\t.reg .pred p, q;\n\t.reg .u64 t0, t1;\n\t"
        "mov.u64 t0, %globaltimer;\n"
        "RGVW:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1, 100000;\n\t"
        "@p bra RGVD;\n\t"
        "mov.u64 t1, %globaltimer;\n\t"
        "sub.u64 t1, t1, t0;\n\t"
        "setp.lt.u64 q, t1, 50000000;\n\t"
        "@q bra RGVW;\n\ttrap;\n"
        "RGVD:\n\t}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_async_v4(
    dst_cl: Int32,
    a: Float32,
    b: Float32,
    c: Float32,
    d: Float32,
    bar_cl: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16 B into another cluster CTA's shared memory, crediting 16 tx bytes to its mbarrier `bar_cl`."""
    _asm(
        None,
        _ir(
            (Int32(dst_cl), Float32(a), Float32(b), Float32(c), Float32(d), Int32(bar_cl)), loc, ip
        ),
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$0], {$1, $2, $3, $4}, [$5];",
        "r,f,f,f,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_s_v4f32(
    addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        _ir((Int32(addr), Float32(a), Float32(b), Float32(c), Float32(d)), loc, ip),
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_s_v4f32(addr: Int32, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([T.f32()] * 4)
    v = _asm(
        st,
        _ir((Int32(addr),), loc, ip),
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def bar_sync0(*, loc=None, ip=None) -> None:
    _asm(None, [], f"bar.sync 0, {THREADS};", "", loc=loc, ip=ip)


@dsl_user_op
def st_g_f32(addr: Int64, a: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int64(addr), Float32(a)), loc, ip),
        "st.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


class _RouterProjection:
    def __init__(self, pdl: bool):
        e, h, rows, ks, mt = 256, 8192, 16, 8, 1
        self.e, self.h, self.rows, self.ks, self.mt, self.pdl = e, h, rows, ks, mt, pdl
        self.ksl = h // ks  # K columns a CTA
        self.kw = self.ksl // WARPS  # K columns a warp
        self.ksteps = self.kw // 16
        self.stride = self.ksl * 2 + PAD  # bytes a shared row (W and x)
        self.grid = (e // rows) * ks
        self.toks = 16 * mt
        self.w_bytes = rows * self.stride
        self.x_bytes = self.toks * self.stride
        self.red_bytes = WARPS * self.toks * rows * 4
        self.slot_bytes = ks * self.toks * rows * 4
        self.smem = self.w_bytes + self.x_bytes + self.red_bytes + self.slot_bytes + 64 + 1024
        assert self.smem <= 226 * 1024, self.smem
        self.wchunks = rows * self.ksl * 2 // 16  # 16 B cp.async a CTA's W slice
        assert self.wchunks % THREADS == 0
        self.xrow_chunks = self.ksl * 2 // 16  # 16 B chunks a token row of the slice

    @cute.jit
    def __call__(self, x: Int64, w: Int64, out: Int64, t_rt: Int32, stream: cuda.CUstream):
        self.kernel(x, w, out, t_rt).launch(
            grid=(self.grid, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.ks, 1, 1),
            smem=self.smem,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, x: Int64, w: Int64, out: Int64, t_rt: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        tid = Int32(tid)
        lane = Int32(lane)
        rank = cluster_ctarank()
        cl = Int32(bid) // Int32(self.ks)
        row0 = cl * Int32(self.rows)
        k0 = rank * Int32(self.ksl)

        alloc = cutlass.memory.SmemAllocator()
        sm = alloc.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem - 1024), byte_alignment=1024
        )
        sw = Int32(sm.iterator.toint())
        sx = sw + Int32(self.w_bytes)
        sred = sx + Int32(self.x_bytes)
        sslot = sred + Int32(self.red_bytes)
        mbar = sslot + Int32(self.slot_bytes)  # 8 B aligned (all sizes above are multiples of 16)
        S = Int32(self.stride)
        vals = self.toks * self.rows
        if tid == Int32(0):
            mbar_init(mbar, 1)
            fence_mbarrier_init_cluster()
            if rank == Int32(0):  # the leader expects the other ranks' T x ROWS fp32 partials
                mbar_expect_tx(mbar, t_rt * Int32(self.rows * 4 * (self.ks - 1)))

        # before the PDL wait: W slice -> smem, zero the padded token rows, arm the cluster start barrier
        for i in cutlass.range_constexpr(self.wchunks // THREADS):
            c = tid + Int32(i * THREADS)
            r = c // Int32(self.xrow_chunks)
            cc = c - r * Int32(self.xrow_chunks)
            src = w + (Int64(row0 + r) * Int64(self.h) + Int64(k0 + cc * Int32(8))) * Int64(2)
            cp_async_16(sw + r * S + cc * Int32(16), src)
        cp_async_commit()
        zero_chunks = self.toks * self.xrow_chunks
        for i in cutlass.range_constexpr((zero_chunks + THREADS - 1) // THREADS):
            c = tid + Int32(i * THREADS)
            r = c // Int32(self.xrow_chunks)
            cc = c - r * Int32(self.xrow_chunks)
            if c < Int32(zero_chunks):
                if r >= t_rt:
                    st_s_zero16(sx + r * S + cc * Int32(16))
        cluster_arrive_relaxed()

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # after the wait: x slice -> smem
        for i in cutlass.range_constexpr((zero_chunks + THREADS - 1) // THREADS):
            c = tid + Int32(i * THREADS)
            r = c // Int32(self.xrow_chunks)
            cc = c - r * Int32(self.xrow_chunks)
            if c < Int32(zero_chunks):
                if r < t_rt:
                    src = x + (Int64(r) * Int64(self.h) + Int64(k0 + cc * Int32(8))) * Int64(2)
                    cp_async_16(sx + r * S + cc * Int32(16), src)
        cp_async_commit()
        cp_async_wait_all()
        bar_sync0()

        # MMA: warp w takes K columns [w kw, (w + 1) kw) of the slice
        j = lane // Int32(8)
        i8 = lane - j * Int32(8)
        # B (router rows as N): matrices (rows 0-7, k), (rows 0-7, k + 8), (rows 8-15, k), (rows 8-15, k + 8)
        b_row = i8 + Int32(8) * (j // Int32(2))
        b_kof = Int32(8) * (j - (j // Int32(2)) * Int32(2))
        # A (tokens as M): matrices (m 0-7, k), (m 8-15, k), (m 0-7, k + 8), (m 8-15, k + 8)
        a_row = i8 + Int32(8) * (j - (j // Int32(2)) * Int32(2))
        a_kof = Int32(8) * (j // Int32(2))
        kbase = Int32(warp) * Int32(self.kw)
        acc = [[[Float32(0.0) for _ in range(4)] for _ in range(2)] for _ in range(self.mt)]
        for ks_ in cutlass.range_constexpr(self.ksteps):
            kk = kbase + Int32(ks_ * 16)
            b0, b1, b2, b3 = ldmatrix_x4(sw + b_row * S + (kk + b_kof) * Int32(2))
            for m in cutlass.range_constexpr(self.mt):
                a0, a1, a2, a3 = ldmatrix_x4(
                    sx + (Int32(m * 16) + a_row) * S + (kk + a_kof) * Int32(2)
                )
                d = acc[m][0]
                acc[m][0] = list(mma_bf16_16816(a0, a1, a2, a3, b0, b1, d[0], d[1], d[2], d[3]))
                d = acc[m][1]
                acc[m][1] = list(mma_bf16_16816(a0, a1, a2, a3, b2, b3, d[0], d[1], d[2], d[3]))

        # warps 0..7 summed in order: D (m = lane / 4 (+ 8), n = 2 (lane % 4) + {0, 1}) -> sred[w][m][n]
        g = lane // Int32(4)
        q = lane - g * Int32(4)
        R = Int32(self.rows)
        for m in cutlass.range_constexpr(self.mt):
            for nt in cutlass.range_constexpr(2):
                n = Int32(nt * 8) + q * Int32(2)
                tok = Int32(m * 16) + g
                base = sred + ((Int32(warp) * Int32(self.toks) + tok) * R + n) * Int32(4)
                d = acc[m][nt]
                st_s_v2f32(base, d[0], d[1])
                st_s_v2f32(base + Int32(8 * self.rows * 4), d[2], d[3])
        bar_sync0()
        cluster_wait()  # every CTA of the cluster runs (and, async: the leader's mbarrier is initialized)
        # 4 consecutive router rows a thread: warps summed in order, then one 16 B st.async to the leader's slot
        # `rank` (the leader stores its own partial locally), crediting the leader's mbarrier
        lead_slot = mapa_shared(sslot, Int32(0))
        lead_bar = mapa_shared(mbar, Int32(0))
        q4s = vals // 4
        for i in cutlass.range_constexpr((q4s + THREADS - 1) // THREADS):
            q4 = tid + Int32(i * THREADS)
            v = q4 * Int32(4)
            tok = v // R
            if q4 < Int32(q4s):
                if tok < t_rt:
                    r0, r1, r2, r3 = ld_s_v4f32(sred + v * Int32(4))
                    for ww in cutlass.range_constexpr(1, WARPS):
                        u0, u1, u2, u3 = ld_s_v4f32(
                            sred + (Int32(ww * self.toks * self.rows) + v) * Int32(4)
                        )
                        r0 = r0 + u0
                        r1 = r1 + u1
                        r2 = r2 + u2
                        r3 = r3 + u3
                    if rank == Int32(0):
                        st_s_v4f32(sslot + v * Int32(4), r0, r1, r2, r3)
                    else:
                        st_async_v4(
                            lead_slot + (rank * Int32(vals) + v) * Int32(4),
                            r0,
                            r1,
                            r2,
                            r3,
                            lead_bar,
                        )
        if rank == Int32(0):
            mbar_wait_cl(mbar, Int32(0))
            bar_sync0()  # the leader's own slot-0 stores visible to every leader thread

        # the leader sums cluster ranks 0..KS-1 in order and stores the fp32 logits
        if rank == Int32(0):
            for i in cutlass.range_constexpr((vals + THREADS - 1) // THREADS):
                v = tid + Int32(i * THREADS)
                tok = v // R
                n = v - tok * R
                if v < Int32(vals):
                    if tok < t_rt:
                        s = Float32(0.0)
                        for rr in cutlass.range_constexpr(self.ks):
                            s = s + ld_s_f32(sslot + (Int32(rr * vals) + v) * Int32(4))
                        st_g_f32(out + (Int64(tok) * Int64(self.e) + Int64(row0 + n)) * Int64(4), s)


def compile_projection(pdl: bool, stream: cuda.CUstream) -> Callable:
    z = Int64(0)
    return cute.compile(_RouterProjection(pdl), z, z, z, Int32(9), stream)


class RouterProjectionPlan:
    """Prepare once on the model device, outside graph capture."""

    def __init__(self, device: torch.device, pdl: bool):
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability() != (
                10,
                3,
            ):
                raise ValueError("Prepare the router on SM103 before capture")
            self.fn = compile_projection(
                pdl, cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            )

    def run(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = torch.empty((9, 256), dtype=torch.float32, device=x.device)
        self.fn(
            Int64(x.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(out.data_ptr()),
            Int32(9),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        return out
