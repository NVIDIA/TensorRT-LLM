# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused KDA prefill short convolution + SiLU + indexed state update + Q/K/V layout.

One CuTe DSL kernel. The packed QKV source is token-major and the requested
outputs are token-major [T, H*128] with the same channel order as each source
section, so no transpose is needed: each thread owns 8 consecutive channels
(one 16-byte vector) and walks a run of tokens, carrying the 3-token causal
history in registers.

Alignment: vector source loads require a 16-byte-aligned base and a row
stride divisible by 8 BF16 elements. Misaligned sources use elementwise
loads of channels [cc, cc+8), including history and final-state loads.
Rounding a misaligned pointer down can read uninitialized storage before
the tensor view or in row padding, even when it stays inside the allocation.

SiLU: the accumulator is h = x/2 (pre-halved weights, exact). The fast form
silu(x) = h + h*tanh.approx(h) has relative error <= 2^-11 * |tanh(h)| / (1 + tanh(h)),
which is <= 1.3% for h >= -2 but grows without bound as h -> -inf (cancellation).
Each lane keeps the minimum h of the current 8-token group; one warp vote per group
flags groups where some h < -2, and flagged groups use x*e/(1+e), e = exp(-|x|) (ex2/rcp,
subnormal-preserving) instead. Lanes keep either the packed inputs or the FP32 convolution
accumulators until the vote. The packed-input path reconstructs the accumulators. Both paths
apply the selected formula to the entire group and store each output once.

cp.async ring (aligned sources): per lane, the prologue packs ASYNC_GROUP adjacent
tokens into each commit group (empty copies are omitted). Each token pack waits until
at most D/ASYNC_GROUP-1 groups remain, consumes its distinct slots, refills those slots
for tokens i+D..., then commits the refills as one group. Thus pack p retires group p,
including every token it consumes. A lane refills a slot only after its own lds_v4 of
that slot in program order; partial tails still commit one final group.

Launch: one-warp CTAs on grid (channel blocks, runs, sequences). Every CTA
grid-strides over the runs of its sequence with the run count taken from the
device-side length (starts), so max_seqlen only sizes grid.y (parallelism), never
which tokens are processed: an understated or overstated bound still covers every
token. grid.y is also capped at 65535. Only when B > 65535 does a shape-selected
specialization grid-stride over sequences as well. A max_seqlen that is a CUDA tensor
is never read on the host (T is used as the bound).

State pool: run 0 of each sequence (one warp per 256 channels) owns the slot's rows for
its channels: it reads the old history, then writes the final three raw inputs after
its own loop (same thread, program order). With a dense [C, 3] slot layout, 16-byte
aligned base and slot stride % 8 == 0, each lane moves its 8 channels x 3 taps as
3 x 16-byte loads/stores; otherwise elementwise.

Slots: -1 skips the state pool (raw copy); -pool <= slot < -1 index the pool from the
end, as in the reference's Python indexing.

Caller contract (not checked on device): slots other than -1 are unique after wrapping and
lie in [-pool, pool). Duplicate slots are outside that contract: the reference's sequential
semantics would need a cross-sequence ordering of state reads and writes that one
launch does not provide.
"""

from collections.abc import Callable
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

VEC = 8  # channels per lane
WARP_CH = 32 * VEC  # channels per warp
WIDTH = 4
ASYNC_GROUP = 4  # adjacent token copies per cp.async commit/wait group
SLOT = 32 * 16  # bytes per ring slot: one 16-byte granule per lane
# Fast SiLU only while every accumulator h = x/2 of the warp step is >= this.
FAST_MIN_H = -2.0
H_INIT = 3.0e38  # running-min start value
NEG_2LOG2E = -2.8853900817779268  # -2*log2(e)


def _asm(res, args, text, cons, side=False, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_v4(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_v4_first(addr, *, loc=None, ip=None):
    """ld.global.nc.v4 kept in program order with the cp.async issue (volatile asm), so the
    halo rows are requested before the ring prologue."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        side=True,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def st_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
            cutlass.Int32(c).ir_value(loc=loc, ip=ip),
            cutlass.Int32(d).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$1], {$2, $3, $4, $5};\n\tmov.b32 $0, 0;",
        "=r,l,r,r,r,r",
        side=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_v4_rw(addr, *, loc=None, ip=None):
    """Coherent 16-byte load (for the state pool, which this kernel also writes)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        side=True,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def prmt(a, b, sel: int, *, loc=None, ip=None):
    """Byte permute of the pair (a: bytes 0-3, b: bytes 4-7) with an immediate selector."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
            f"prmt.b32 $0, $1, $2, {sel:#x};",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_bf16x2(w, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 t;\n\tshl.b32 t, $2, 16;\n\tmov.b32 $0, t;\n\t"
        "and.b32 t, $2, 0xFFFF0000;\n\tmov.b32 $1, t;\n\t}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def tanh_approx(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cp_async16(saddr, gaddr, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$1], [$2], 16;\n\tmov.b32 $0, 0;",
        "=r,r,l",
        side=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_v4(saddr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        side=True,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def bf_lo(w, *, loc=None, ip=None):
    """FP32 value of the low BF16 half of a packed word."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "shl.b32 $0, $1, 16;",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf_hi(w, *, loc=None, ip=None):
    """FP32 value of the high BF16 half of a packed word."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "and.b32 $0, $1, 0xFFFF0000;",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


def _pair_op(text, n_in, loc, ip, args):
    regs = ", ".join(f"p{i}" for i in range(n_in))
    body = "{\n\t.reg .b64 " + regs + ", d;\n\t"
    for i in range(n_in):
        body += f"mov.b64 p{i}, {{${2 + 2 * i}, ${3 + 2 * i}}};\n\t"
    body += text.format(*(f"p{i}" for i in range(n_in))) + "\n\tmov.b64 {$0, $1}, d;\n\t}"
    out = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip) for a in args],
        body,
        "=f,=f," + ",".join(["f"] * (2 * n_in)),
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def mul2(a0, a1, b0, b1, *, loc=None, ip=None):
    return _pair_op("mul.rn.f32x2 d, {0}, {1};", 2, loc, ip, [a0, a1, b0, b1])


@dsl_user_op
def fma2(a0, a1, b0, b1, c0, c1, *, loc=None, ip=None):
    return _pair_op("fma.rn.f32x2 d, {0}, {1}, {2};", 3, loc, ip, [a0, a1, b0, b1, c0, c1])


@dsl_user_op
def fmin3(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c)],
            "min.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def silu2_exact(h0, h1, *, loc=None, ip=None):
    """For h = x/2, silu(x) on a pair: e = exp(-|x|) in (0, 1], so 1 + e in (1, 2].

    x >= 0: x / (1 + e); x < 0: (x * e) / (1 + e). The reciprocal never sees a
    large or subnormal argument and e keeps subnormals (no FTZ on ex2), so deep
    negative outputs keep their relative accuracy.
    """
    out = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip) for a in (h0, h1, NEG_2LOG2E)],
        "{\n\t.reg .f32 a<2>, e<2>, r<2>, x<2>, n<2>;\n\t.reg .pred p<2>;\n\t"
        "abs.f32 a0, $2;\n\tabs.f32 a1, $3;\n\t"
        "mul.rn.f32 a0, a0, $4;\n\tmul.rn.f32 a1, a1, $4;\n\t"
        "ex2.approx.f32 e0, a0;\n\tex2.approx.f32 e1, a1;\n\t"
        "add.rn.f32 r0, e0, 0f3F800000;\n\tadd.rn.f32 r1, e1, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r0, r0;\n\trcp.approx.ftz.f32 r1, r1;\n\t"
        "add.rn.f32 x0, $2, $2;\n\tadd.rn.f32 x1, $3, $3;\n\t"
        "mul.rn.f32 n0, x0, e0;\n\tmul.rn.f32 n1, x1, e1;\n\t"
        "setp.lt.f32 p0, $2, 0f00000000;\n\tsetp.lt.f32 p1, $3, 0f00000000;\n\t"
        "selp.f32 n0, n0, x0, p0;\n\tselp.f32 n1, n1, x1, p1;\n\t"
        "mul.rn.f32 $0, n0, r0;\n\tmul.rn.f32 $1, n1, r1;\n\t}",
        "=f,=f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


class KdaConv:
    def __init__(
        self,
        heads,
        tokens_per_warp,
        unroll,
        src_vec,
        w_vec,
        out_vec,
        row_stride,
        state_stride,
        seq_loop,
        depth=8,
        warps=4,
        st_vec=False,
        retain_accumulators=False,
    ):
        self.W = warps
        self.MB = FORCE_MB
        self.heads = heads
        self.P = heads * 128
        self.C = 3 * heads * 128
        self.L = tokens_per_warp
        self.U = unroll
        self.src_vec = src_vec
        self.w_vec = w_vec
        self.out_vec = out_vec
        self.SR = row_stride
        self.SS = state_stride
        self.seq_loop = seq_loop
        self.st_vec = st_vec
        self.retain_accumulators = retain_accumulators
        self.D = depth
        self.U = 8
        self.RUN = warps * tokens_per_warp  # tokens per CTA (power of two)
        self.RUN_LOG2 = self.RUN.bit_length() - 1
        assert self.RUN == 1 << self.RUN_LOG2
        assert self.D % ASYNC_GROUP == 0 and self.U % ASYNC_GROUP == 0

    @cute.jit
    def loadw(self, src, src_base, row, cc, xw: cute.Tensor, off: cutlass.Constexpr):
        """Load source channels [cc, cc+8) of `row` as 4 packed BF16x2 words into xw[off:off+4]."""
        if cutlass.const_expr(self.src_vec):
            w = ld_v4(src_base + (cutlass.Int64(row) * self.SR + cc) * 2)
            for j in cutlass.range_constexpr(4):
                xw[off + j] = w[j]
        else:
            for j in cutlass.range_constexpr(4):
                xw[off + j] = pack_bf16x2(
                    cutlass.Float32(src[cutlass.Int64(row), cc + 2 * j]),
                    cutlass.Float32(src[cutlass.Int64(row), cc + 2 * j + 1]),
                )

    @cute.jit
    def load8(self, src, src_base, row, cc, xs: cute.Tensor, off: cutlass.Constexpr):
        """Load source channels [cc, cc+8) of `row` as FP32 into xs[off:off+8]."""
        xw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
        self.loadw(src, src_base, row, cc, xw, 0)
        for j in cutlass.range_constexpr(4):
            xlo, xhi = unpack_bf16x2(xw[j])
            xs[off + 2 * j] = xlo
            xs[off + 2 * j + 1] = xhi

    @cute.jit
    def issue(self, src_base, row, cc, sl):
        """cp.async the 16-byte granule holding channels [cc, cc+8) of `row` into sl."""
        cp_async16(sl, src_base + (cutlass.Int64(row) * self.SR + cc) * 2)

    @cute.jit
    def storew(self, q, k, v, sec, row, inner, yw: cute.Tensor):
        """Elementwise store of 8 channels for non-contiguous or misaligned q/k/v."""
        h = inner // 128
        d = inner - h * 128
        row64 = cutlass.Int64(row)
        for j in cutlass.range_constexpr(4):
            olo, ohi = unpack_bf16x2(yw[j])
            for e in cutlass.range_constexpr(2):
                val = cutlass.BFloat16(olo)
                if cutlass.const_expr(e == 1):
                    val = cutlass.BFloat16(ohi)
                if sec == 0:
                    q[0, row64, h, d + 2 * j + e] = val
                elif sec == 1:
                    k[0, row64, h, d + 2 * j + e] = val
                else:
                    v[0, row64, h, d + 2 * j + e] = val

    @cute.kernel
    def kernel(self, src, weight, state, starts, slots, has_init, q, k, v):
        tid, _, _ = cute.arch.thread_idx()
        b0, b1, b2 = cute.arch.block_idx()
        _, gdy, gdz = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_tensor(cutlass.Int8, cute.make_layout(self.W * self.D * SLOT), 16)
        ring_warp = cutlass.Int32(ring.iterator.toint()) + (tid // 32) * (self.D * SLOT)
        if cutlass.const_expr(self.seq_loop):
            # B > 65535 (grid.z limit): grid-stride over sequences too.
            for seq in cutlass.range(b2, slots.shape[0], gdz, unroll=1):
                self.runs(
                    seq,
                    b0,
                    b1,
                    gdy,
                    tid,
                    ring_warp,
                    src,
                    weight,
                    state,
                    starts,
                    slots,
                    has_init,
                    q,
                    k,
                    v,
                )
        else:
            self.runs(
                b2,
                b0,
                b1,
                gdy,
                tid,
                ring_warp,
                src,
                weight,
                state,
                starts,
                slots,
                has_init,
                q,
                k,
                v,
            )

    @cute.jit
    def runs(
        self, seq, b0, b1, gdy, tid, ring_warp, src, weight, state, starts, slots, has_init, q, k, v
    ):
        """All runs b1, b1 + gdy, ... of sequence `seq` for channel block b0.

        Run b1 is straight-line (tile() skips it when it starts past the sequence end,
        except run 0, which owns the state update, also for empty sequences). The cold
        loop covers runs past grid.y, using the run count from the device-side length:
        it is empty whenever max_seqlen bounds every length, and otherwise (understated
        bound, or the 65535 cap) it still processes every token. Each tile drains its
        ring before returning.
        """
        begin, length, slot, init = self.meta(seq, state, starts, slots, has_init)
        # Only this bit stays live across the hot tile; the cold path reloads the metadata.
        more = b1 + gdy < ((length + (self.RUN - 1)) >> self.RUN_LOG2)
        self.tile(b1, b0, tid, ring_warp, begin, length, slot, init, src, weight, state, q, k, v)
        if more:
            begin, length, slot, init = self.meta(seq, state, starts, slots, has_init)
            nrun = (length + (self.RUN - 1)) >> self.RUN_LOG2
            for bx in cutlass.range(b1 + gdy, nrun, gdy, unroll=1):
                self.tile(
                    bx, b0, tid, ring_warp, begin, length, slot, init, src, weight, state, q, k, v
                )

    @cute.jit
    def meta(self, seq, state, starts, slots, has_init):
        begin = starts[seq]
        length = starts[seq + 1] - begin
        slot = slots[seq]
        # Issued with starts/slots so the old-state load is one round trip from launch.
        init = has_init[seq]
        # Python indexing, as in the reference: -pool <= slot < -1 counts from the end.
        if slot < -1:
            slot = slot + state.shape[0]
        return begin, length, slot, init

    @cute.jit
    def load_weights(self, weight, cc, wt):
        # Weights: weight[cc + i, w] -> wt[w * 8 + i]
        if cutlass.const_expr(self.w_vec):
            wbase = weight.iterator.toint() + cutlass.Int64(cc) * (WIDTH * 2)
            for j in cutlass.range_constexpr(4):
                ww = ld_v4(wbase + 16 * j)
                for jj in cutlass.range_constexpr(4):
                    ch = 2 * j + jj // 2
                    tap = 2 * (jj % 2)
                    wlo, whi = unpack_bf16x2(ww[jj])
                    wt[tap * VEC + ch] = wlo * 0.5
                    wt[(tap + 1) * VEC + ch] = whi * 0.5
        else:
            for i in cutlass.range_constexpr(VEC):
                for w in cutlass.range_constexpr(WIDTH):
                    wt[w * VEC + i] = cutlass.Float32(weight[cc + i, w]) * 0.5

    @cute.jit
    def tile(self, bx, by, tid, ring_warp, begin, length, slot, init, src, weight, state, q, k, v):
        """One warp: run t0 = (bx * W + warp) * L of one sequence, channel block `by`."""
        C, P, L, U = self.C, self.P, self.L, self.U
        lane = tid % 32
        warp = tid // 32
        state_slot = cute.make_tensor(
            state.iterator + cutlass.Int64(slot) * state.stride[0],
            cute.make_layout((C, WIDTH - 1), stride=(self.SS[1], self.SS[2])),
        )
        t0 = (bx * self.W + warp) * L
        c = by * WARP_CH + lane * VEC
        if cutlass.const_expr(C % WARP_CH == 0):
            cvalid = True
            cc = c
        else:
            cvalid = c < C
            cc = cutlass.min(c, C - VEC)
        sec = cc // P
        inner = cc - sec * P
        src_base = src.iterator.toint()
        ob = q.iterator.toint()
        if sec == 1:
            ob = k.iterator.toint()
        if sec == 2:
            ob = v.iterator.toint()

        D = self.D

        if t0 < length or t0 == 0:
            count = cutlass.max(cutlass.min(length - t0, L), 0)
            row0 = begin + t0
            ring_lane = ring_warp + lane * 16
            # Halo rows t0-3..t0-1 (needed by token 0) are requested before the ring prologue.
            hw = cute.make_rmem_tensor(cute.make_layout(4 * (WIDTH - 1)), cutlass.Int32)
            if cutlass.const_expr(self.src_vec):
                if t0 != 0:
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        w = ld_v4_first(
                            src_base + (cutlass.Int64(row0 - (WIDTH - 1) + j) * self.SR + cc) * 2
                        )
                        for e in cutlass.range_constexpr(4):
                            hw[4 * j + e] = w[e]
            if cutlass.const_expr(self.src_vec):
                for pg in cutlass.range_constexpr(D // ASYNC_GROUP):
                    for pe in cutlass.range_constexpr(ASYNC_GROUP):
                        d = ASYNC_GROUP * pg + pe
                        if d < count:
                            self.issue(src_base, row0 + d, cc, ring_lane + d * SLOT)
                    cute.arch.cp_async_commit_group()
            wt = cute.make_rmem_tensor(cute.make_layout(WIDTH * VEC), cutlass.Float32)
            hist = cute.make_rmem_tensor(cute.make_layout((WIDTH - 1) * VEC), cutlass.Float32)
            xs = cute.make_rmem_tensor(cute.make_layout(VEC), cutlass.Float32)
            fin = cute.make_rmem_tensor(cute.make_layout(4 * (WIDTH - 1)), cutlass.Int32)
            self.load_weights(weight, cc, wt)

            # Causal history for token t0: tokens t0-3 .. t0-1.
            if t0 == 0:
                for j in cutlass.range_constexpr((WIDTH - 1) * VEC):
                    hist[j] = cutlass.Float32(0)
                if slot >= 0:
                    if init:
                        if cutlass.const_expr(self.st_vec):
                            # The lane's 8 channels x 3 taps are 48 contiguous, 16-byte-aligned
                            # bytes: element e = 3 * i + j is half e % 2 of word e // 2.
                            sw = []
                            for m in cutlass.range_constexpr(3):
                                sw.extend(ld_v4_rw(self.state_addr(state, slot, cc) + 16 * m))
                            for i in cutlass.range_constexpr(VEC):
                                for j in cutlass.range_constexpr(WIDTH - 1):
                                    e = 3 * i + j
                                    if cutlass.const_expr(e % 2 == 0):
                                        hist[j * VEC + i] = bf_lo(sw[e // 2])
                                    else:
                                        hist[j * VEC + i] = bf_hi(sw[e // 2])
                        else:
                            for i in cutlass.range_constexpr(VEC):
                                for j in cutlass.range_constexpr(WIDTH - 1):
                                    hist[j * VEC + i] = cutlass.Float32(state_slot[cc + i, j])
                    # New state = last three raw inputs, older ones from the
                    # initial history. Gathered (packed BF16x2) now so the loads
                    # overlap the main loop; written after the loop.
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        rel = length - (WIDTH - 1) + j
                        if rel >= 0:
                            self.loadw(src, src_base, begin + rel, cc, fin, 4 * j)
                        else:
                            hidx = rel + (WIDTH - 1)
                            for i in cutlass.range_constexpr(VEC):
                                val = hist[i]
                                if hidx == 1:
                                    val = hist[VEC + i]
                                if hidx == 2:
                                    val = hist[2 * VEC + i]
                                xs[i] = val
                            for w in cutlass.range_constexpr(4):
                                fin[4 * j + w] = pack_bf16x2(xs[2 * w], xs[2 * w + 1])
            else:
                if cutlass.const_expr(self.src_vec):
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        for e in cutlass.range_constexpr(4):
                            xlo, xhi = unpack_bf16x2(hw[4 * j + e])
                            hist[j * VEC + 2 * e] = xlo
                            hist[j * VEC + 2 * e + 1] = xhi
                else:
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        self.load8(src, src_base, begin + t0 - (WIDTH - 1) + j, cc, hist, j * VEC)

            yw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            gbase = src_base + (cutlass.Int64(row0) * self.SR + cc) * 2
            sbase = ob + (cutlass.Int64(row0) * P + inner) * 2
            if slot >= 0:
                ngroup = count // U
                for g in cutlass.range(ngroup, unroll=1):
                    self.group(
                        g * U,
                        U,
                        True,
                        src,
                        src_base,
                        row0,
                        cc,
                        ring_lane,
                        count,
                        wt,
                        hist,
                        cvalid,
                        q,
                        k,
                        v,
                        sec,
                        inner,
                        gbase,
                        sbase,
                    )
                if ngroup * U < count:
                    self.group(
                        ngroup * U,
                        count - ngroup * U,
                        False,
                        src,
                        src_base,
                        row0,
                        cc,
                        ring_lane,
                        count,
                        wt,
                        hist,
                        cvalid,
                        q,
                        k,
                        v,
                        sec,
                        inner,
                        gbase,
                        sbase,
                    )
            else:
                npack = (count + (ASYNC_GROUP - 1)) // ASYNC_GROUP
                for p in cutlass.range(npack, unroll=1):
                    i = ASYNC_GROUP * p
                    if cutlass.const_expr(self.src_vec):
                        cute.arch.cp_async_wait_group(D // ASYNC_GROUP - 1)
                    gg = gbase + cutlass.Int64(i) * (self.SR * 2)
                    sg = sbase + cutlass.Int64(i) * (P * 2)
                    self.step(
                        i,
                        0,
                        src,
                        src_base,
                        row0,
                        cc,
                        ring_lane,
                        count,
                        yw,
                        cvalid,
                        q,
                        k,
                        v,
                        sec,
                        inner,
                        gg,
                        sg,
                    )
                    for pe in cutlass.range_constexpr(1, ASYNC_GROUP):
                        if i + pe < count:
                            self.step(
                                i + pe,
                                pe,
                                src,
                                src_base,
                                row0,
                                cc,
                                ring_lane,
                                count,
                                yw,
                                cvalid,
                                q,
                                k,
                                v,
                                sec,
                                inner,
                                gg,
                                sg,
                            )
                    if cutlass.const_expr(self.src_vec):
                        cute.arch.cp_async_commit_group()
            if cutlass.const_expr(self.src_vec):
                cute.arch.cp_async_wait_group(0)
            if t0 == 0:
                if slot >= 0:
                    if cvalid:
                        if cutlass.const_expr(self.st_vec):
                            # Element e = 3 * i + j (channel i, tap j) is half i % 2 of
                            # fin[4 * j + i // 2]; pack element pairs, then 3 x 16-byte stores.
                            ow = []
                            for mw in cutlass.range_constexpr(12):
                                srcw = []
                                sel = 0
                                for hh in cutlass.range_constexpr(2):
                                    e = 2 * mw + hh
                                    i, j = e // 3, e % 3
                                    srcw.append(fin[4 * j + i // 2])
                                    b = 2 * (i % 2) + 4 * hh
                                    sel |= (b | ((b + 1) << 4)) << (8 * hh)
                                ow.append(prmt(srcw[0], srcw[1], sel))
                            sa = self.state_addr(state, slot, cc)
                            for m in cutlass.range_constexpr(3):
                                st_v4(
                                    sa + 16 * m,
                                    ow[4 * m],
                                    ow[4 * m + 1],
                                    ow[4 * m + 2],
                                    ow[4 * m + 3],
                                )
                        else:
                            for j in cutlass.range_constexpr(WIDTH - 1):
                                for w in cutlass.range_constexpr(4):
                                    slo, shi = unpack_bf16x2(fin[4 * j + w])
                                    state_slot[cc + 2 * w, j] = cutlass.BFloat16(slo)
                                    state_slot[cc + 2 * w + 1, j] = cutlass.BFloat16(shi)

    @cute.jit
    def state_addr(self, state, slot, cc):
        """Byte address of state[slot, cc, 0] (vector path: 16-byte aligned by the host check)."""
        return (
            state.iterator.toint() + (cutlass.Int64(slot) * state.stride[0] + cc * self.SS[1]) * 2
        )

    @cute.jit
    def conv8(
        self,
        xt: cute.Tensor,
        off: cutlass.Constexpr,
        wt: cute.Tensor,
        hist: cute.Tensor,
        hs: cute.Tensor,
    ):
        """Convolution of one token's 8 channels (xt[off:off+4], packed BF16x2) into hs[0:8] (h = x/2, same
        operation order as step), then roll the causal history."""
        xs = cute.make_rmem_tensor(cute.make_layout(VEC), cutlass.Float32)
        for e2 in cutlass.range_constexpr(4):
            xs[2 * e2] = bf_lo(xt[off + e2])
            xs[2 * e2 + 1] = bf_hi(xt[off + e2])
        for j in cutlass.range_constexpr(4):
            a, b = 2 * j, 2 * j + 1
            acc0, acc1 = mul2(wt[a], wt[b], hist[a], hist[b])
            acc0, acc1 = fma2(wt[VEC + a], wt[VEC + b], hist[VEC + a], hist[VEC + b], acc0, acc1)
            acc0, acc1 = fma2(
                wt[2 * VEC + a], wt[2 * VEC + b], hist[2 * VEC + a], hist[2 * VEC + b], acc0, acc1
            )
            acc0, acc1 = fma2(wt[3 * VEC + a], wt[3 * VEC + b], xs[a], xs[b], acc0, acc1)
            hs[a] = acc0
            hs[b] = acc1
            for e3 in cutlass.range_constexpr(2):
                ch = a + e3
                hist[ch] = hist[VEC + ch]
                hist[VEC + ch] = hist[2 * VEC + ch]
                hist[2 * VEC + ch] = xs[ch]

    @cute.jit
    def group_token(
        self,
        u: cutlass.Constexpr,
        first,
        src,
        src_base,
        row0,
        cc,
        ring_lane,
        count,
        wt: cute.Tensor,
        hist: cute.Tensor,
        hs: cute.Tensor,
        hm: cute.Tensor,
        grp: cute.Tensor,
        gg,
    ):
        """Convolve one token, retain its inputs or accumulators, update the minimum and refill the ring."""
        D = self.D
        i = first + u
        sl = ring_lane + (i % D) * SLOT
        if cutlass.const_expr(self.retain_accumulators):
            raw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            offset = 0
        else:
            raw = grp
            offset = 4 * u
        if cutlass.const_expr(self.src_vec):
            w4 = lds_v4(sl)
            for j in cutlass.range_constexpr(4):
                raw[offset + j] = w4[j]
        else:
            self.loadw(src, src_base, row0 + i, cc, raw, offset)
        self.conv8(raw, offset, wt, hist, hs)
        if cutlass.const_expr(self.retain_accumulators):
            for j in cutlass.range_constexpr(VEC):
                grp[u * VEC + j] = hs[j]
        hm[0] = fmin3(
            fmin3(hs[0], hs[1], hs[2]), fmin3(hs[3], hs[4], hs[5]), fmin3(hs[6], hs[7], hm[0])
        )
        if cutlass.const_expr(self.src_vec):
            if i + D < count:
                cp_async16(sl, gg + (u + D) * (self.SR * 2))

    @cute.jit
    def group(
        self,
        first,
        n,
        full: cutlass.Constexpr,
        src,
        src_base,
        row0,
        cc,
        ring_lane,
        count,
        wt: cute.Tensor,
        hist: cute.Tensor,
        cvalid,
        q,
        k,
        v,
        sec,
        inner,
        gbase,
        sbase,
    ):
        """Tokens [first, first + n) of this run (n == U when `full`): convolution and warp vote over the group,
        then apply the selected SiLU to the retained accumulators or recompute them from the saved inputs."""
        U, D = self.U, self.D
        if cutlass.const_expr(self.retain_accumulators):
            grp = cute.make_rmem_tensor(cute.make_layout(VEC * U), cutlass.Float32)
        else:
            grp = cute.make_rmem_tensor(cute.make_layout(4 * U), cutlass.Int32)
        hsave = cute.make_rmem_tensor(cute.make_layout(4 * (WIDTH - 1)), cutlass.Int32)
        hs = cute.make_rmem_tensor(cute.make_layout(VEC), cutlass.Float32)
        hm = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Float32)
        yw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
        if cutlass.const_expr(not self.retain_accumulators):
            # The history values are BF16 inputs (or zeros), so the packed copy is exact.
            for j in cutlass.range_constexpr(WIDTH - 1):
                for w in cutlass.range_constexpr(4):
                    hsave[4 * j + w] = pack_bf16x2(hist[j * VEC + 2 * w], hist[j * VEC + 2 * w + 1])
        hm[0] = cutlass.Float32(H_INIT)
        gg = gbase + cutlass.Int64(first) * (self.SR * 2)
        sg = sbase + cutlass.Int64(first) * (self.P * 2)
        for p in cutlass.range_constexpr(U // ASYNC_GROUP):
            if cutlass.const_expr(full):
                if cutlass.const_expr(self.src_vec):
                    cute.arch.cp_async_wait_group(D // ASYNC_GROUP - 1)
                for pe in cutlass.range_constexpr(ASYNC_GROUP):
                    self.group_token(
                        ASYNC_GROUP * p + pe,
                        first,
                        src,
                        src_base,
                        row0,
                        cc,
                        ring_lane,
                        count,
                        wt,
                        hist,
                        hs,
                        hm,
                        grp,
                        gg,
                    )
                if cutlass.const_expr(self.src_vec):
                    cute.arch.cp_async_commit_group()
            else:
                if ASYNC_GROUP * p < n:
                    if cutlass.const_expr(self.src_vec):
                        cute.arch.cp_async_wait_group(D // ASYNC_GROUP - 1)
                    for pe in cutlass.range_constexpr(ASYNC_GROUP):
                        if ASYNC_GROUP * p + pe < n:
                            self.group_token(
                                ASYNC_GROUP * p + pe,
                                first,
                                src,
                                src_base,
                                row0,
                                cc,
                                ring_lane,
                                count,
                                wt,
                                hist,
                                hs,
                                hm,
                                grp,
                                gg,
                            )
                    if cutlass.const_expr(self.src_vec):
                        cute.arch.cp_async_commit_group()
        deep = cute.arch.vote_any_sync(hm[0] < FAST_MIN_H)
        if cutlass.const_expr(not self.retain_accumulators):
            # Pass 2 from the group-start history; it ends at the same history as pass 1.
            for j in cutlass.range_constexpr(WIDTH - 1):
                for w in cutlass.range_constexpr(4):
                    xlo, xhi = unpack_bf16x2(hsave[4 * j + w])
                    hist[j * VEC + 2 * w] = xlo
                    hist[j * VEC + 2 * w + 1] = xhi
        for u in cutlass.range_constexpr(U):
            if cutlass.const_expr(full):
                self.group_out(
                    u, first, deep, wt, hist, hs, grp, yw, cvalid, q, k, v, sec, row0, inner, sg
                )
            else:
                if u < n:
                    self.group_out(
                        u, first, deep, wt, hist, hs, grp, yw, cvalid, q, k, v, sec, row0, inner, sg
                    )

    @cute.jit
    def group_out(
        self,
        u: cutlass.Constexpr,
        first,
        deep,
        wt: cute.Tensor,
        hist: cute.Tensor,
        hs: cute.Tensor,
        grp: cute.Tensor,
        yw: cute.Tensor,
        cvalid,
        q,
        k,
        v,
        sec,
        row0,
        inner,
        sg,
    ):
        """Apply the group-selected SiLU to this token and store its channels."""
        if cutlass.const_expr(self.retain_accumulators):
            for j in cutlass.range_constexpr(VEC):
                hs[j] = grp[u * VEC + j]
        else:
            self.conv8(grp, 4 * u, wt, hist, hs)
        if deep:
            for j in cutlass.range_constexpr(4):
                y0, y1 = silu2_exact(hs[2 * j], hs[2 * j + 1])
                yw[j] = pack_bf16x2(y0, y1)
        else:
            for j in cutlass.range_constexpr(4):
                h0, h1 = hs[2 * j], hs[2 * j + 1]
                y0, y1 = fma2(h0, h1, tanh_approx(h0), tanh_approx(h1), h0, h1)
                yw[j] = pack_bf16x2(y0, y1)
        if cvalid:
            if cutlass.const_expr(self.out_vec):
                st_v4(sg + u * (self.P * 2), yw[0], yw[1], yw[2], yw[3])
            else:
                self.storew(q, k, v, sec, row0 + first + u, inner, yw)

    @cute.jit
    def step(
        self,
        i,
        u: cutlass.Constexpr,
        src,
        src_base,
        row0,
        cc,
        ring_lane,
        count,
        yw: cute.Tensor,
        cvalid,
        q,
        k,
        v,
        sec,
        inner,
        gb,
        sb,
    ):
        """Copy token i of this warp's run raw (slot -1): ring slot -> store.

        gb/sb are the source/output addresses of token i - u (u is a compile-time offset)."""
        D = self.D
        sl = ring_lane + (i % D) * SLOT
        xt = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
        if cutlass.const_expr(self.src_vec):
            w4 = lds_v4(sl)
            for j in cutlass.range_constexpr(4):
                xt[j] = w4[j]
        else:
            self.loadw(src, src_base, row0 + i, cc, xt, 0)
        for j in cutlass.range_constexpr(4):
            yw[j] = xt[j]
        # Refill this slot in program order after its same-thread lds_v4. The
        # caller commits one adjacent-token pack of refills as one cp.async group.
        if cutlass.const_expr(self.src_vec):
            if i + D < count:
                cp_async16(sl, gb + (u + D) * (self.SR * 2))
        if cvalid:
            if cutlass.const_expr(self.out_vec):
                st_v4(sb + u * (self.P * 2), yw[0], yw[1], yw[2], yw[3])
            else:
                self.storew(q, k, v, sec, row0 + i, inner, yw)

    @cute.jit
    def __call__(
        self,
        src,
        weight,
        state,
        starts,
        slots,
        has_init,
        q,
        k,
        v,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        channel_blocks = (self.C + WARP_CH - 1) // WARP_CH
        grid = (channel_blocks, grid_y, min(slots.shape[0], MAX_GRID_YZ))
        self.kernel(src, weight, state, starts, slots, has_init, q, k, v).launch(
            grid=grid, block=(self.W * 32, 1, 1), min_blocks_per_mp=self.MB, stream=stream
        )


class KdaBoundaryConv(KdaConv):
    """Compute the initial run with its indexed history and the partial trailing run."""

    @cute.kernel
    def kernel(self, src, weight, state, starts, slots, has_init, q, k, v):
        tid, _, _ = cute.arch.thread_idx()
        channel, edge, seq = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_tensor(cutlass.Int8, cute.make_layout(self.D * SLOT), 16)
        begin, length, slot, init = self.meta(seq, state, starts, slots, has_init)
        if edge == 0 or (length > self.L and length % self.L != 0):
            run = cutlass.Int32(0) if edge == 0 else length // self.L
            self.tile(
                run,
                channel,
                tid,
                cutlass.Int32(ring.iterator.toint()),
                begin,
                length,
                slot,
                init,
                src,
                weight,
                state,
                q,
                k,
                v,
            )


KdaBoundaryConv.kernel.set_name_prefix(
    KdaBoundaryConv.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class KdaInteriorConv(KdaConv):
    """Process a full run whose three halo tokens are already in the packed projection."""

    @cute.kernel
    def kernel(self, src, weight, state, starts, slots, has_init, q, k, v):
        tid, _, _ = cute.arch.thread_idx()
        channel, block, seq = cute.arch.block_idx()
        lane = tid % 32
        run_start = (block + 1) * self.L
        begin = starts[seq]
        if run_start + self.L <= starts[seq + 1] - begin:
            smem = cutlass.utils.SmemAllocator()
            ring = smem.allocate_tensor(cutlass.Int8, cute.make_layout(self.D * SLOT), 16)
            cc = channel * WARP_CH + lane * VEC
            section = channel // (self.P // WARP_CH)
            inner = cc % self.P
            row = begin + run_start
            source = src.iterator.toint()
            src_addr = source + (cutlass.Int64(row) * self.SR + cc) * 2
            output = q.iterator.toint()
            if section == 1:
                output = k.iterator.toint()
            if section == 2:
                output = v.iterator.toint()
            dst_addr = output + (cutlass.Int64(row) * self.P + inner) * 2
            if slots[seq] != -1:
                ring_lane = cutlass.Int32(ring.iterator.toint()) + lane * 16
                hist = cute.make_rmem_tensor(cute.make_layout((WIDTH - 1) * VEC), cutlass.Float32)
                wt = cute.make_rmem_tensor(cute.make_layout(WIDTH * VEC), cutlass.Float32)
                for j in cutlass.range_constexpr(WIDTH - 1):
                    packed = ld_v4_first(src_addr + cutlass.Int64(j - (WIDTH - 1)) * (self.SR * 2))
                    for word in cutlass.range_constexpr(VEC // 2):
                        lo, hi = unpack_bf16x2(packed[word])
                        hist[j * VEC + 2 * word] = lo
                        hist[j * VEC + 2 * word + 1] = hi
                for group in cutlass.range_constexpr(self.D // ASYNC_GROUP):
                    for token in cutlass.range_constexpr(ASYNC_GROUP):
                        pos = group * ASYNC_GROUP + token
                        cp_async16(ring_lane + pos * SLOT, src_addr + pos * (self.SR * 2))
                    cute.arch.cp_async_commit_group()
                self.load_weights(weight, cc, wt)
                for group in cutlass.range(self.L // self.U, unroll=1):
                    self.group(
                        group * self.U,
                        self.U,
                        True,
                        src,
                        source,
                        row,
                        cc,
                        ring_lane,
                        self.L,
                        wt,
                        hist,
                        True,
                        q,
                        k,
                        v,
                        section,
                        inner,
                        src_addr,
                        dst_addr,
                    )
                cute.arch.cp_async_wait_group(0)
            else:
                for token in cutlass.range(self.L, unroll=1):
                    packed = ld_v4(src_addr + token * (self.SR * 2))
                    st_v4(
                        dst_addr + token * (self.P * 2), packed[0], packed[1], packed[2], packed[3]
                    )


KdaInteriorConv.kernel.set_name_prefix(
    KdaInteriorConv.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


MAX_GRID_YZ = 65535  # grid.y/z launch limit; the kernel grid-strides past it
KdaConv.kernel.set_name_prefix(
    KdaConv.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


FORCE_L = 32
FORCE_D = 8
FORCE_W = 1
FORCE_MB = 16
# The two-pass groups keep 8 tokens of inputs per lane: an occupancy bound below FORCE_MB leaves them
# the registers without spills.
FORCE_MB_INLINE = 12
# The retained FP32 tile uses more registers than the packed BF16 inputs.
RETAINED_MIN_BLOCKS = 8


def _align(t):
    return t.data_ptr() % 16


def _layout_key(t, *, dynamic_dim=None, dynamic_stride=None):
    """Keep only layout properties that specialize the convolution."""
    shape = tuple(None if i == dynamic_dim else n for i, n in enumerate(t.shape))
    stride = tuple(None if i == dynamic_stride else s for i, s in enumerate(t.stride()))
    return (shape, stride, t.dtype)


@cache
def compile_prefill_conv(
    device: torch.device,
    layouts: tuple[tuple[tuple[int | None, ...], tuple[int | None, ...], torch.dtype], ...],
    tokens_per_warp: int,
    unroll: int,
    depth: int,
    warps: int,
    min_blocks_per_mp: int,
    src_vec: bool,
    w_vec: bool,
    out_vec: bool,
    st_vec: bool,
    seq_loop: bool,
    retain_accumulators: bool = False,
    implementation: type[KdaConv] = KdaConv,
) -> Callable:
    """Compile and cache a convolution layout without retaining caller-owned tensors."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm KDA convolution layout before CUDA graph capture")
        dtypes = {
            torch.bfloat16: (cutlass.BFloat16, 2),
            torch.int32: (cutlass.Int32, 4),
            torch.bool: (cutlass.Boolean, 1),
        }
        tokens, batch, pool, offsets = (cute.sym_int() for _ in range(4))
        # starts has B + 1 entries; its length is validated by the caller.
        extents = (tokens, None, pool, offsets, batch, batch, tokens, tokens, tokens)
        args = [
            make_fake_tensor(
                dtypes[dtype][0],
                tuple(extent if n is None else n for n in shape),
                stride=tuple(cute.sym_int() if s is None else s for s in stride),
                assumed_align=16
                if implementation is not KdaConv and dtype == torch.bfloat16
                else dtypes[dtype][1],
            )
            for (shape, stride, dtype), extent in zip(layouts, extents)
        ]
        op = implementation(
            layouts[1][0][0] // 384,
            tokens_per_warp,
            unroll,
            src_vec,
            w_vec,
            out_vec,
            layouts[0][1][0],
            layouts[2][1],
            seq_loop,
            depth,
            warps,
            st_vec,
            retain_accumulators,
        )
        op.MB = min_blocks_per_mp
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        # Grid size and stream remain runtime arguments, not cache-key inputs.
        return cute.compile(op, *args, cutlass.Int32(1), stream, options="--enable-tvm-ffi")


def fused_prefill_conv(
    src,
    weight,
    conv_state,
    starts,
    slots,
    has_init,
    max_seqlen,
    q,
    k,
    v,
    *,
    retain_accumulators=False,
):
    """Convolve raw packed QKV into contiguous, unnormalized BF16 Q/K/V.

    Starts must be monotone, with unique nonnegative slots in the pool. The
    scheduler prepares both arrays once per batch, before layer execution.
    Outputs and the state pool must not alias the immutable inputs.
    """
    tensors = (src, weight, conv_state, starts, slots, has_init, q, k, v)
    if any(t.device != src.device for t in tensors) or src.device.type != "cuda":
        raise ValueError("KDA convolution requires tensors on one CUDA device")
    if any(t.dtype != torch.bfloat16 for t in (src, weight, conv_state, q, k, v)):
        raise ValueError("KDA convolution requires BF16 inputs, outputs and state")
    channels = weight.shape[0]
    if (
        weight.shape != (channels, 4)
        or channels % 384
        or src.ndim != 2
        or src.shape[1] < channels
        or conv_state.ndim != 3
        or conv_state.shape[1:] != (channels, 3)
    ):
        raise ValueError(
            "KDA convolution requires width 4, head dimension 128 and three state taps"
        )
    shape = (1, src.shape[0], channels // 384, 128)
    if any(t.shape != shape or not t.is_contiguous() for t in (q, k, v)):
        raise ValueError("KDA convolution outputs must be contiguous [1, T, H, 128]")
    if (
        starts.dtype != torch.int32
        or starts.shape != (slots.numel() + 1,)
        or slots.dtype != torch.int32
        or slots.ndim != 1
        or has_init.dtype != torch.bool
        or has_init.shape != slots.shape
        or any(not t.is_contiguous() for t in (starts, slots, has_init))
    ):
        raise ValueError("Prepare contiguous int32 starts/slots and bool initial-state flags")
    writable = (conv_state, q, k, v)
    for i, output in enumerate(writable):
        for other in (src, weight, starts, slots, has_init, *writable[:i]):
            if output.untyped_storage().data_ptr() == other.untyped_storage().data_ptr():
                raise ValueError("KDA convolution outputs/state must use disjoint storage")
    heads = weight.shape[0] // 384
    batch = slots.shape[0]
    if batch == 0 or heads == 0:
        return
    if isinstance(max_seqlen, torch.Tensor) and max_seqlen.device.type != "cpu":
        # Reading a device bound would sync (and break graph capture); T bounds every length.
        max_seqlen = src.shape[0]
    max_seqlen = int(max_seqlen)
    L = FORCE_L
    D = FORCE_D
    W = FORCE_W
    U = min(8, L)
    sr = src.stride(0)
    # Vector (cp.async) source path only for a 16-byte-aligned base and row stride.
    src_vec = src.stride(1) == 1 and sr % 8 == 0 and _align(src) == 0
    w_vec = _align(weight) == 0 and weight.is_contiguous()
    out_vec = all(_align(t) == 0 and t.is_contiguous() for t in (q, k, v))
    # 16-byte state rows per lane (8 channels x 3 taps) need a dense [C, 3] slot layout,
    # a 16-byte-aligned base and a slot stride divisible by 8 elements.
    ss = conv_state.stride()
    st_vec = ss[1] == 3 and ss[2] == 1 and ss[0] % 8 == 0 and _align(conv_state) == 0
    for tensor, vector_path in (
        (src, src_vec),
        (weight, w_vec),
        (conv_state, st_vec),
        (q, out_vec),
        (k, out_vec),
        (v, out_vec),
    ):
        if (
            not vector_path
            and sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride())) >= 2**31
        ):
            raise ValueError("Scalar KDA convolution tensor offsets must fit int32")
    stream = cuda.CUstream(torch.cuda.current_stream(src.device).cuda_stream)
    # grid.y only sets parallelism (CTAs loop over the device-side run count): no
    # sequence is longer than T, so a looser bound only adds idle CTAs and an
    # understated one only makes CTAs loop.
    seqlen_bound = max(1, min(max_seqlen, src.shape[0]))
    run_tokens = L * W
    grid_y = min((seqlen_bound + run_tokens - 1) // run_tokens, MAX_GRID_YZ)
    seq_loop = batch > MAX_GRID_YZ  # shape-only choice
    # Token count, batch size and pool capacity are runtime extents. The
    # singleton leading output stride also varies with the token count.
    layouts = (
        _layout_key(src, dynamic_dim=0),
        _layout_key(weight),
        _layout_key(conv_state, dynamic_dim=0, dynamic_stride=0 if retain_accumulators else None),
        _layout_key(starts, dynamic_dim=0),
        _layout_key(slots, dynamic_dim=0),
        _layout_key(has_init, dynamic_dim=0),
        *(_layout_key(t, dynamic_dim=1, dynamic_stride=0) for t in (q, k, v)),
    )
    programs = ((KdaConv, grid_y),)
    if (
        retain_accumulators
        and heads == 96
        and 8128 <= src.shape[0] <= 16384
        and 1 <= batch <= 2
        and src_vec
        and w_vec
        and out_vec
        and st_vec
        and W == 1
    ):
        # Each request gets its first run and, if present, a partial last run. Size the full-run
        # grid from the packed extent so a shorter scheduling hint cannot omit any outputs.
        programs = ((KdaBoundaryConv, 2), (KdaInteriorConv, src.shape[0] // L - 1))
    for implementation, blocks in programs:
        fn = compile_prefill_conv(
            src.device,
            layouts,
            L,
            U,
            D,
            W,
            RETAINED_MIN_BLOCKS if retain_accumulators else FORCE_MB_INLINE,
            src_vec,
            w_vec,
            out_vec,
            st_vec,
            seq_loop,
            retain_accumulators,
            implementation,
        )
        fn(src, weight, conv_state, starts, slots, has_init, q, k, v, blocks, stream)
