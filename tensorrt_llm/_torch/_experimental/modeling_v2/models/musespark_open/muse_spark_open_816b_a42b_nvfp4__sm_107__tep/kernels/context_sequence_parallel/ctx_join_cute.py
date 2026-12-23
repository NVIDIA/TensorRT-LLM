# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""``ctx_join_cute``: the context residual joins as one persistent CuTe DSL kernel, bit-identical to the Triton ones.

The kernel: TMA bulk row loads, dynamic row claiming, a two-row
software pipeline (one CTA barrier per row), the served Triton arithmetic pinned as PTX.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

HIDDEN = 8192
THREADS = 512
WARPS = THREADS // 32
PIECE = THREADS * 16  # bytes of one piece-row (16 B per thread)
ROW_PIECES = 6  # residual 4 x 16 B + branch 2 x 16 B per thread
STAGE_BYTES = ROW_PIECES * PIECE  # 48 KiB
SLOT_BUFS = 4


def _iv(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(ret, args, ptx, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        [_iv(a, loc, ip) for a in args],
        ptx,
        cons,
        has_side_effects=side,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n, ty, cls, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


# ---------------------------------------------------------------- memory
@dsl_user_op
def ldg_v4f(addr, *, loc=None, ip=None):
    r = _asm(
        _struct(4, T.f32()),
        [Int64(addr)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
    )
    return _unpack(r, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def ldg_v4u(addr, *, loc=None, ip=None):
    r = _asm(
        _struct(4, T.i32()),
        [Int64(addr)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(r, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def lds_v4f(addr, *, loc=None, ip=None):
    r = _asm(
        _struct(4, T.f32()),
        [Int32(addr)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(r, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def lds_v4u(addr, *, loc=None, ip=None):
    r = _asm(
        _struct(4, T.i32()),
        [Int32(addr)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(r, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def lds_f(addr, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Int32(addr)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip, side=True)
    )


@dsl_user_op
def sts_f(addr, v, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Float32(v)], "st.shared.f32 [$0], $1;", "r,f", loc, ip, side=True)


@dsl_user_op
def stg_v4f(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Float32(a), Float32(b), Float32(c), Float32(d)],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def stg_v8f(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr)] + [Float32(x) for x in v],
        "st.global.v8.f32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,f,f,f,f,f,f,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def stg_v4u(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
        side=True,
    )


# ---------------------------------------------------------------- arithmetic (exact PTX forms)
@dsl_user_op
def fmul(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Float32(a), Float32(b)], "mul.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def fadd(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Float32(a), Float32(b)], "add.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def ffma(a, b, c, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [Float32(a), Float32(b), Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def rsq(a, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [Float32(a)], "rsqrt.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def var_eps(s, eps, *, loc=None, ip=None):
    # ptxas' form of ``div.full.f32 s, 8192`` + ``add.f32 eps``: one FFMA with 2^-13 (exact scaling).
    return Float32(
        _asm(
            T.f32(),
            [Float32(s), Float32(eps)],
            "fma.rn.f32 $0, $1, 0f39000000, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def bfly(v, off, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [Float32(v)],
            "shfl.sync.bfly.b32 $0, $1, %d, 31, -1;" % off,
            "=f,f",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def pack_bf16(lo, hi, *, loc=None, ip=None):
    """lo, hi rounded RN to BF16 into the low / high halves of a word."""
    return Uint32(
        _asm(
            T.i32(), [Float32(hi), Float32(lo)], "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f", loc, ip
        )
    )


@dsl_user_op
def bf_lo(w, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [Uint32(w)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip))


@dsl_user_op
def bf_hi(w, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [Uint32(w)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip))


@dsl_user_op
def mul_bf16x2(a, b, *, loc=None, ip=None):
    return Uint32(
        _asm(T.i32(), [Uint32(a), Uint32(b)], "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", loc, ip)
    )


def _sumsq(x):
    """The served per-thread tree over x0..x15 (see module doc)."""
    halves = []
    for p in (0, 1):
        a = ffma(x[0 + p], x[0 + p], fmul(x[2 + p], x[2 + p]))
        b = ffma(x[4 + p], x[4 + p], fmul(x[6 + p], x[6 + p]))
        c = ffma(x[8 + p], x[8 + p], fmul(x[10 + p], x[10 + p]))
        d = ffma(x[12 + p], x[12 + p], fmul(x[14 + p], x[14 + p]))
        halves.append(fadd(fadd(a, b), fadd(c, d)))
    return fadd(halves[0], halves[1])


@dsl_user_op
def bulk_g2s(saddr, gaddr, nbytes, mbar, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(saddr), Int64(gaddr), Int32(nbytes), Int32(mbar)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc,
        ip,
        side=True,
    )


def _words_f32(w):
    out = []
    for k in range(len(w)):
        out.append(bf_lo(w[k]))
        out.append(bf_hi(w[k]))
    return out


@cute.jit
def _block_sum2(s_a, s_b, slots, buf, lane, warp):
    """Two independent served reductions (thread tree done) sharing one CTA barrier: warp butterflies, slots, butterflies."""
    for off in (16, 8, 4, 2, 1):
        s_a = fadd(s_a, bfly(s_a, off))
        s_b = fadd(s_b, bfly(s_b, off))
    if lane == 0:
        sts_f(slots + (buf * 2 * WARPS + warp) * 4, s_a)
        sts_f(slots + ((buf * 2 + 1) * WARPS + warp) * 4, s_b)
    cute.arch.barrier()
    v_a = lds_f(slots + (buf * 2 * WARPS + lane % 16) * 4)
    v_b = lds_f(slots + ((buf * 2 + 1) * WARPS + lane % 16) * 4)
    for off in (8, 4, 2, 1):
        v_a = fadd(v_a, bfly(v_a, off))
        v_b = fadd(v_b, bfly(v_b, off))
    return v_a, v_b


@dsl_user_op
def stv4u_s(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _atom_add1(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [Int64(addr)], "atom.global.add.u32 $0, [$1], 1;", "=r,l", loc, ip, side=True)
    )


@dsl_user_op
def _fence_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "fence.acq_rel.gpu;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip
    )


@dsl_user_op
def _stg_u32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Int32(v)],
        "st.global.relaxed.gpu.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts_i(addr, v, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Int32(v)], "st.shared.u32 [$0], $1;", "r,r", loc, ip, side=True)


@dsl_user_op
def _lds_i(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [Int32(addr)], "ld.shared.u32 $0, [$1];", "=r,r", loc, ip, side=True)
    )


@cute.jit
def _claim_issue(stage, rows, cnt_a, rid0, st0, bar0, bar_ptr, res_a, br_a):
    """Elected thread: claim the next row (global counter), publish it in the stage's row slot, start its TMA loads (or a plain
    arrive when the rows are exhausted, so the stage's phase still completes)."""
    r = _atom_add1(cnt_a)
    _sts_i(rid0 + stage * 4, r)
    if r < rows:
        cute.arch.mbarrier_arrive_and_expect_tx(bar_ptr, STAGE_BYTES)
        bulk_g2s(
            st0 + stage * STAGE_BYTES, res_a + Int64(r) * (HIDDEN * 4), HIDDEN * 4, bar0 + stage * 8
        )
        bulk_g2s(
            st0 + stage * STAGE_BYTES + HIDDEN * 4,
            br_a + Int64(r) * (HIDDEN * 2),
            HIDDEN * 2,
            bar0 + stage * 8,
        )
    else:
        cute.arch.mbarrier_arrive(bar_ptr)


class CtxJoin3:
    """v3 = v2 (TMA bulk row loads, two-row software pipeline, one barrier per row) with DYNAMIC row claiming: an elected thread
    claims each row from a global counter when it starts the row's loads, so fast SMs take more rows (a static grid-stride
    leaves the CTA end times widely spread). The counter self-resets (the
    last CTA to finish zeroes it), so every launch starts from 0 with no extra kernel. Arithmetic = v1 = served (bitwise)."""

    def __init__(self, gated: bool, eps: float, next_eps: float, stages: int = 3):
        self.gated = gated
        self.router = not gated
        self.eps = float(eps)
        self.next_eps = float(next_eps)
        self.stages = stages
        self.smem = (
            stages * STAGE_BYTES + 2 * PIECE + 2 * 2 * WARPS * 4 + stages * 8 + stages * 4 + 512
        )

    @cute.jit
    def __call__(
        self,
        out: cute.Pointer,
        residual: cute.Pointer,
        branch: cute.Pointer,
        gain: cute.Pointer,
        alpha: cute.Pointer,
        beta: cute.Pointer,
        next_out: cute.Pointer,
        next_w: cute.Pointer,
        router: cute.Pointer,
        work: cute.Pointer,
        rows: Int32,
        grid: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            out, residual, branch, gain, alpha, beta, next_out, next_w, router, work, rows
        ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], smem=self.smem, stream=stream)

    @cute.kernel
    def kernel(
        self,
        out: cute.Pointer,
        residual: cute.Pointer,
        branch: cute.Pointer,
        gain: cute.Pointer,
        alpha: cute.Pointer,
        beta: cute.Pointer,
        next_out: cute.Pointer,
        next_w: cute.Pointer,
        router: cute.Pointer,
        work: cute.Pointer,
        rows: Int32,
    ):
        S = self.stages
        tid = cute.arch.thread_idx()[0]
        nblk = cute.arch.grid_dim()[0]
        lane = tid % 32
        warp = tid // 32
        smem = utils.SmemAllocator()
        stage_t = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout((S * STAGE_BYTES,)), byte_alignment=128
        )
        nin_t = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout((2 * PIECE,)), byte_alignment=128
        )
        slot_t = smem.allocate_tensor(
            Float32, cute.make_layout((2 * 2 * WARPS,)), byte_alignment=16
        )
        bars = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((S,)), byte_alignment=8)
        rid_t = smem.allocate_tensor(Int32, cute.make_layout((S,)), byte_alignment=16)
        st0 = Int32(stage_t.iterator.toint())
        ninb = Int32(nin_t.iterator.toint()) + tid * 16
        slots = Int32(slot_t.iterator.toint())
        bar0 = Int32(bars.iterator.toint())
        rid0 = Int32(rid_t.iterator.toint())
        cnt_a = work.toint()

        res_a = residual.toint()
        br_a = branch.toint()
        out_a = out.toint()
        nxt_a = next_out.toint()
        rt_a = router.toint()
        c0 = Int64(tid * 8)

        al = []
        be = []
        wp = []
        gw = []
        for ch in cutlass.range_constexpr(2):
            col = c0 + ch * 4096
            for h in cutlass.range_constexpr(2):
                al += list(ldg_v4f(alpha.toint() + (col + h * 4) * 4))
                be += list(ldg_v4f(beta.toint() + (col + h * 4) * 4))
            nw = ldg_v4u(next_w.toint() + col * 2)
            for k in cutlass.range_constexpr(4):
                wp.append(fadd(bf_lo(nw[k]), Float32(1.0)))
                wp.append(fadd(bf_hi(nw[k]), Float32(1.0)))
            if cutlass.const_expr(self.gated):
                gw += list(ldg_v4u(gain.toint() + col * 2))

        if tid == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(bars.iterator + s, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if tid == 0:
            for s in cutlass.range_constexpr(S - 1):
                _claim_issue(s, rows, cnt_a, rid0, st0, bar0, bars.iterator + s, res_a, br_a)

        j = Int32(0)
        prow = Int32(rows)
        live = cutlass.Boolean(True)
        while live:
            stg = j % S
            sb = st0 + stg * STAGE_BYTES
            cute.arch.mbarrier_wait(bars.iterator + stg, (j // S) % 2)
            row = _lds_i(rid0 + stg * 4)
            cur = row < rows
            bw = list(lds_v4u(sb + HIDDEN * 4 + tid * 16)) + list(
                lds_v4u(sb + HIDDEN * 4 + 8192 + tid * 16)
            )
            if cutlass.const_expr(self.gated):
                bw = [mul_bf16x2(bw[k], gw[k]) for k in range(8)]
            x = _words_f32(bw)
            pw = list(lds_v4u(ninb)) + list(lds_v4u(ninb + PIECE))
            nin = _words_f32(pw)  # codespell:ignore
            v1, v2 = _block_sum2(
                _sumsq(x),
                _sumsq(nin),  # codespell:ignore
                slots,
                j % 2,
                lane,
                warp,
            )
            # every thread has read stage (j-1) % S and its row slot: refill it (only while rows remain)
            if tid == 0:
                if cur:
                    ps = (j + S - 1) % S
                    _claim_issue(ps, rows, cnt_a, rid0, st0, bar0, bars.iterator + ps, res_a, br_a)
            if prow < rows:
                rs2 = rsq(var_eps(v2, Float32(self.next_eps)))
                words = []
                for k in cutlass.range_constexpr(8):
                    o0 = fmul(wp[2 * k], fmul(rs2, nin[2 * k]))  # codespell:ignore
                    o1 = fmul(wp[2 * k + 1], fmul(rs2, nin[2 * k + 1]))  # codespell:ignore
                    words.append(pack_bf16(o0, o1))
                nb = nxt_a + Int64(prow) * (HIDDEN * 2) + c0 * 2
                stg_v4u(nb, words[0], words[1], words[2], words[3])
                stg_v4u(nb + 8192, words[4], words[5], words[6], words[7])
                if cutlass.const_expr(self.router):
                    rf = _words_f32(words)
                    rb = rt_a + Int64(prow) * (HIDDEN * 4) + c0 * 4
                    stg_v8f(rb, rf[0:8])
                    stg_v8f(rb + 16384, rf[8:16])
            if cur:
                rs = rsq(var_eps(v1, Float32(self.eps)))
                r = (
                    list(lds_v4f(sb + tid * 32))
                    + list(lds_v4f(sb + tid * 32 + 16))
                    + list(lds_v4f(sb + 16384 + tid * 32))
                    + list(lds_v4f(sb + 16384 + tid * 32 + 16))
                )
                upd = []
                qw = []
                for k in cutlass.range_constexpr(8):
                    pk = pack_bf16(fmul(rs, x[2 * k]), fmul(rs, x[2 * k + 1]))
                    u0 = ffma(r[2 * k], al[2 * k], fmul(bf_lo(pk), be[2 * k]))
                    u1 = ffma(r[2 * k + 1], al[2 * k + 1], fmul(bf_hi(pk), be[2 * k + 1]))
                    upd.append(u0)
                    upd.append(u1)
                    qw.append(pack_bf16(u0, u1))
                ob = out_a + Int64(row) * (HIDDEN * 4) + c0 * 4
                stg_v8f(ob, upd[0:8])
                stg_v8f(ob + 16384, upd[8:16])
                stv4u_s(ninb, qw[0], qw[1], qw[2], qw[3])
                stv4u_s(ninb + PIECE, qw[4], qw[5], qw[6], qw[7])
            prow = row
            j = j + 1
            live = cur
        # self-reset: the last CTA out zeroes the claim counter (every CTA has made its last claim before it arrives here)
        if tid == 0:
            _fence_gpu()
            old = _atom_add1(cnt_a + 4)
            if old == nblk - 1:
                _stg_u32(cnt_a, Int32(0))
                _stg_u32(cnt_a + 4, Int32(0))


_DT3 = (Float32, Float32, BFloat16, BFloat16, Float32, Float32, BFloat16, BFloat16, Float32, Int32)


@functools.lru_cache(maxsize=32)
def compiled3(device_index: int, gated: bool, eps: float, next_eps: float, stages: int = 3):
    k = CtxJoin3(gated, eps, next_eps, stages)
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            k,
            *[make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16) for dt in _DT3],
            Int32(1),
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )


_WORK = {}
_SMS = {}


def work_buffer(dev: int, stream: int) -> torch.Tensor:
    """Claim counter per (device, stream): int32 [counter, done], zero between launches (each launch's last CTA resets it), so
    launches that share it are stream-ordered. Allocate it outside graph capture (``prepare``)."""
    key = (dev, stream)
    if key not in _WORK:
        _WORK[key] = torch.zeros(4, dtype=torch.int32, device=torch.device("cuda", dev))
    return _WORK[key]


def prepare(eps_pairs, device_index=None):
    """Compile both flavours for every (eps, next_eps) pair and allocate the current stream's counter (call before capture)."""
    dev = torch.cuda.current_device() if device_index is None else device_index
    n = 0
    for e1, e2 in eps_pairs:
        for gated in (False, True):
            compiled3(dev, gated, float(e1), float(e2))
            n += 1
    work_buffer(dev, torch.cuda.current_stream(dev).cuda_stream)
    return n


def launch3(
    residual,
    branch,
    alpha,
    beta,
    next_weight,
    eps,
    next_eps,
    gain=None,
    out=None,
    stages=3,
    grid=None,
):
    """v3 launch: (updated, next_input, router_fp32 or None). ``gain`` given = FFN side (no router store)."""
    dev = (
        residual.device.index if residual.device.index is not None else torch.cuda.current_device()
    )
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    rows = residual.shape[0]
    gated = gain is not None
    if out is None:
        updated = torch.empty_like(residual)
        nxt = torch.empty_like(branch)
        router = None if gated else torch.empty_like(residual)
    else:
        updated, nxt, router = out
    fn = compiled3(dev, gated, float(eps), float(next_eps), stages)
    g = grid or max(1, min(rows, _SMS[dev]))
    if rows > 0:
        sp = torch.cuda.current_stream().cuda_stream
        fn(
            updated.data_ptr(),
            residual.data_ptr(),
            branch.data_ptr(),
            (gain if gated else branch).data_ptr(),
            alpha.data_ptr(),
            beta.data_ptr(),
            nxt.data_ptr(),
            next_weight.data_ptr(),
            (router if router is not None else updated).data_ptr(),
            work_buffer(dev, sp).data_ptr(),
            rows,
            g,
            cuda.CUstream(sp),
        )
    return updated, nxt, router
