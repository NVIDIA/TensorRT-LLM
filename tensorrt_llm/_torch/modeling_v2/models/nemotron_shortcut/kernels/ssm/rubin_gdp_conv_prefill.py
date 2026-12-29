# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 CuTe DSL fused prefill causal conv1d (width=4) + SiLU + in-warp Q/K L2-norm + state update.

Architecture:
- Each warp owns ``WARP_CH = 256`` consecutive channels (``VEC = 8`` BF16 elements per lane = one
  16-byte ``v4.b32`` vector load/store).
- Since ``DK = 128`` divides ``WARP_CH = 256`` (2 heads per warp), lanes ``0..15`` own head 0 and
  lanes ``16..31`` own head 1. For Q/K channels (``c >= qk_start``), each lane sums the squares of
  its 8 FP32 post-SiLU outputs via packed ``mul.rn.f32x2`` / ``fma.rn.f32x2``, reduces across its
  16-lane half-warp with 4 butterfly ``shfl.sync.bfly.b32`` (``xor = 1, 2, 4, 8``, mask
  ``0xffffffff``), scales by ``rsqrt.approx.f32(sum_sq + l2_eps)``, packs to BF16, and writes 16B
  vectorized (``st.global.v4.b32``). Zero shared memory for norm and zero extra HBM round-trips.
- Handles both ``qk_start % 256 == 0`` (warp-uniform) and ``qk_start % 128 == 0`` (half-warp
  predicated after the converged butterfly reduction, so V channels remain unnormalized bit-exact).
- Aligned token-major BF16 sources use a per-warp ``cp.async.cg.shared.global`` ring buffer
  (``SLOT = 512B``, ``ASYNC_GROUP = 4`` tokens per commit/wait group) overlapping global loads with
  register-carried 3-tap convolution, warp-voted fast ``tanh.approx`` SiLU (with exact ``ex2/rcp``
  fallback whenever any lane accumulator ``h = x/2 < -2.0``), optional L2-norm, and 16B stores.
- Run 0 (``t0 == 0``) of each sequence owns both the initial state read (if ``resumed`` and
  ``slot >= 0``) and the final 3-tap write to ``conv_state [pool, C, 3]`` (and optional
  ``conv_ring [pool, R_c, C]``) in the same thread after its token loop, guaranteeing race-free
  read-before-write without keeping final-state registers live across the main loop.
"""

from collections.abc import Callable
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

VEC = 8  # BF16 channels per lane (16 bytes)
WARP_CH = 32 * VEC  # 256 channels per warp (2 heads of DK=128)
WIDTH = 4  # causal conv1d kernel width
ASYNC_GROUP = 4  # adjacent tokens per cp.async commit/wait group
SLOT = 32 * 16  # 512 bytes per ring slot (16B per lane)
FAST_MIN_H = -2.0  # fast tanh.approx SiLU threshold on h = x / 2
H_INIT = 3.0e38
NEG_2LOG2E = -2.8853900817779268  # -2 * log2(e)
MAX_GRID_YZ = 65535

DEFAULT_L_SHORT = 32
DEFAULT_L_LONG = 32
DEFAULT_U = 4
DEFAULT_D = 16
DEFAULT_W = 1
DEFAULT_MB = 12
DEFAULT_MB_RETAIN_U8 = 8

_COMPILED_CONV_KERNELS: dict[tuple, Callable] = {}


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
    """Volatile ld.global.nc.v4 kept in program order before the cp.async prologue."""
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
def ld_v4_rw(addr, *, loc=None, ip=None):
    """Coherent 16-byte global load for the mutable conv_state pool."""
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
def ld_v4_f32(addr, *, loc=None, ip=None):
    """16-byte vectorized FP32 weight load (4 taps per channel)."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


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
def prmt(a, b, sel: int, *, loc=None, ip=None):
    """Byte permute of (a: bytes 0-3, b: bytes 4-7) with immediate selector."""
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
def rsqrt_approx(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly_f32(val, offset: int, *, loc=None, ip=None):
    """Full-warp butterfly shuffle on FP32 with explicit mask 0xffffffff."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(offset)}, 0x1f, 0xffffffff;",
            "=f,f",
            side=True,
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
    """Exact subnormal-preserving SiLU on a pair of pre-halved accumulators h = x / 2.

    Uses e = exp(-|x|) in (0, 1] so 1 + e in (1, 2]:
      x >= 0: x / (1 + e)
      x <  0: (x * e) / (1 + e)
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


class RubinGdpPrefillConvKernel:
    """Fused SM107 prefill causal conv1d (width=4) + SiLU + optional in-warp Q/K L2-norm + state update."""

    def __init__(
        self,
        channels: int,
        tokens_per_warp: int,
        unroll: int,
        depth: int,
        warps: int,
        min_blocks_per_mp: int,
        src_stride: int,
        out_stride: int,
        src_vec: bool,
        w_vec: bool,
        weight_is_fp32: bool,
        out_vec: bool,
        st_vec: bool,
        write_ring: bool,
        ring_vec: bool,
        fuse_l2: bool,
        dk: int,
        seq_loop: bool,
        retain_accumulators: bool = True,
    ):
        self.C = channels
        self.L = tokens_per_warp
        self.U = unroll
        self.D = depth
        self.W = warps
        self.MB = min_blocks_per_mp
        self.SR = src_stride
        self.OS = out_stride
        self.src_vec = src_vec
        self.w_vec = w_vec
        self.weight_is_fp32 = weight_is_fp32
        self.out_vec = out_vec
        self.st_vec = st_vec
        self.write_ring = write_ring
        self.ring_vec = ring_vec
        self.fuse_l2 = fuse_l2
        self.dk = dk
        self.lanes_per_head = dk // VEC
        self.bfly_stages = self.lanes_per_head.bit_length() - 1
        self.seq_loop = seq_loop
        self.retain_accumulators = retain_accumulators

        self.RUN = warps * tokens_per_warp
        self.RUN_LOG2 = self.RUN.bit_length() - 1
        assert self.C > 0 and self.C % VEC == 0
        assert self.RUN == (1 << self.RUN_LOG2) and self.L >= WIDTH
        assert self.D >= ASYNC_GROUP and (self.D & (self.D - 1)) == 0
        assert self.U % ASYNC_GROUP == 0 and self.L % self.U == 0
        assert not self.fuse_l2 or (
            VEC <= self.dk <= WARP_CH and (self.dk & (self.dk - 1)) == 0 and self.C % self.dk == 0
        )

    @cute.jit
    def loadw(self, src, src_base, row, cc, xw: cute.Tensor, off: cutlass.Constexpr):
        """Load source channels [cc, cc+8) of `row` as 4 packed BF16x2 words into xw[off:off+4]."""
        if cutlass.const_expr(self.src_vec):
            w = ld_v4(src_base + (cutlass.Int64(row) * self.SR + cc) * 2)
            for j in cutlass.range_constexpr(4):
                xw[off + j] = w[j]
        else:
            row64 = cutlass.Int64(row)
            for j in cutlass.range_constexpr(4):
                xw[off + j] = pack_bf16x2(
                    cutlass.Float32(src[row64, cc + 2 * j]),
                    cutlass.Float32(src[row64, cc + 2 * j + 1]),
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
        """cp.async the 16-byte granule holding channels [cc, cc+8) of `row` into ring slot `sl`."""
        cp_async16(sl, src_base + (cutlass.Int64(row) * self.SR + cc) * 2)

    @cute.jit
    def storew(self, out, row, cc, yw: cute.Tensor):
        """Elementwise store of 8 channels for misaligned output buffers."""
        row64 = cutlass.Int64(row)
        for j in cutlass.range_constexpr(4):
            olo, ohi = unpack_bf16x2(yw[j])
            out[row64, cc + 2 * j] = cutlass.BFloat16(olo)
            out[row64, cc + 2 * j + 1] = cutlass.BFloat16(ohi)

    @cute.jit
    def state_addr(self, state, slot, cc):
        """Byte address of conv_state[slot, cc, 0] for dense [pool, C, 3] vector access."""
        return (
            state.iterator.toint()
            + (cutlass.Int64(slot) * cutlass.Int64(state.stride[0]) + cutlass.Int64(cc) * 3) * 2
        )

    @cute.jit
    def ring_addr(self, ring, slot, cc):
        """Byte address of conv_ring[slot, 0, cc] for [pool, R_c, C] vector access."""
        return (
            ring.iterator.toint()
            + (cutlass.Int64(slot) * cutlass.Int64(ring.stride[0]) + cutlass.Int64(cc)) * 2
        )

    @cute.jit
    def load_weights(self, weight, cc, wt: cute.Tensor):
        """Load pre-halved conv weights weight[cc + i, tap] * 0.5 into wt[tap * 8 + i]."""
        if cutlass.const_expr(self.w_vec):
            if cutlass.const_expr(self.weight_is_fp32):
                wbase = weight.iterator.toint() + cutlass.Int64(cc) * (WIDTH * 4)
                for ch in cutlass.range_constexpr(VEC):
                    ww = ld_v4_f32(wbase + 16 * ch)
                    for tap in cutlass.range_constexpr(WIDTH):
                        wt[tap * VEC + ch] = ww[tap] * 0.5
            else:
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
                for tap in cutlass.range_constexpr(WIDTH):
                    wt[tap * VEC + i] = cutlass.Float32(weight[cc + i, tap]) * 0.5

    @cute.jit
    def conv8(
        self,
        xt: cute.Tensor,
        off: cutlass.Constexpr,
        wt: cute.Tensor,
        hist: cute.Tensor,
        hs: cute.Tensor,
    ):
        """Convolve 1 token (8 channels in xt[off:off+4]) into hs[0:8] (h = x/2) and roll hist."""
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
        """Consume ring slot for token first + u, convolve, update group min, and refill slot."""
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
    def group_out_single(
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
        do_l2_warp,
        do_l2_lane,
        l2_eps: cutlass.Float32,
        out,
        row0,
        cc,
        sg,
    ):
        """Apply SiLU, optional in-warp Q/K L2-norm, pack, and store for one token."""
        if cutlass.const_expr(self.retain_accumulators):
            for j in cutlass.range_constexpr(VEC):
                hs[j] = grp[u * VEC + j]
        else:
            self.conv8(grp, 4 * u, wt, hist, hs)

        if deep:
            for j in cutlass.range_constexpr(4):
                y0, y1 = silu2_exact(hs[2 * j], hs[2 * j + 1])
                hs[2 * j] = y0
                hs[2 * j + 1] = y1
        else:
            for j in cutlass.range_constexpr(4):
                h0, h1 = hs[2 * j], hs[2 * j + 1]
                y0, y1 = fma2(h0, h1, tanh_approx(h0), tanh_approx(h1), h0, h1)
                hs[2 * j] = y0
                hs[2 * j + 1] = y1

        if cutlass.const_expr(self.fuse_l2):
            if do_l2_warp:
                p0, p1 = mul2(hs[0], hs[1], hs[0], hs[1])
                for j in cutlass.range_constexpr(1, 4):
                    p0, p1 = fma2(hs[2 * j], hs[2 * j + 1], hs[2 * j], hs[2 * j + 1], p0, p1)
                sum_sq = p0 + p1
                for s in cutlass.range_constexpr(self.bfly_stages):
                    sum_sq = sum_sq + shfl_bfly_f32(sum_sq, 1 << s)
                inv = rsqrt_approx(sum_sq + l2_eps)
                if do_l2_lane:
                    for j in cutlass.range_constexpr(4):
                        s0, s1 = mul2(hs[2 * j], hs[2 * j + 1], inv, inv)
                        hs[2 * j] = s0
                        hs[2 * j + 1] = s1

        for j in cutlass.range_constexpr(4):
            yw[j] = pack_bf16x2(hs[2 * j], hs[2 * j + 1])
        if cvalid:
            if cutlass.const_expr(self.out_vec):
                st_v4(sg + u * (self.OS * 2), yw[0], yw[1], yw[2], yw[3])
            else:
                self.storew(out, row0 + first + u, cc, yw)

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
        do_l2_warp,
        do_l2_lane,
        l2_eps: cutlass.Float32,
        out,
        gbase,
        sbase,
    ):
        """Process tokens [first, first + n): pipelined conv + warp vote + SiLU + optional L2-norm."""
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
            for j in cutlass.range_constexpr(WIDTH - 1):
                for w in cutlass.range_constexpr(4):
                    hsave[4 * j + w] = pack_bf16x2(hist[j * VEC + 2 * w], hist[j * VEC + 2 * w + 1])

        hm[0] = cutlass.Float32(H_INIT)
        gg = gbase + cutlass.Int64(first) * (self.SR * 2)
        sg = sbase + cutlass.Int64(first) * (self.OS * 2)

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

        if cutlass.const_expr(full and self.retain_accumulators):
            # Interleaved U-token fast path: 1 warp branch for SiLU, U-way interleaved butterfly
            # shuffles and pipelined rsqrt/stores across all U tokens in grp.
            if deep:
                for u in cutlass.range_constexpr(U):
                    for j in cutlass.range_constexpr(4):
                        y0, y1 = silu2_exact(grp[u * VEC + 2 * j], grp[u * VEC + 2 * j + 1])
                        grp[u * VEC + 2 * j] = y0
                        grp[u * VEC + 2 * j + 1] = y1
            else:
                for u in cutlass.range_constexpr(U):
                    for j in cutlass.range_constexpr(4):
                        h0 = grp[u * VEC + 2 * j]
                        h1 = grp[u * VEC + 2 * j + 1]
                        y0, y1 = fma2(h0, h1, tanh_approx(h0), tanh_approx(h1), h0, h1)
                        grp[u * VEC + 2 * j] = y0
                        grp[u * VEC + 2 * j + 1] = y1

            if cutlass.const_expr(self.fuse_l2):
                if do_l2_warp:
                    sq = cute.make_rmem_tensor(cute.make_layout(U), cutlass.Float32)
                    for u in cutlass.range_constexpr(U):
                        b = u * VEC
                        p0, p1 = mul2(grp[b], grp[b + 1], grp[b], grp[b + 1])
                        for j in cutlass.range_constexpr(1, 4):
                            p0, p1 = fma2(
                                grp[b + 2 * j],
                                grp[b + 2 * j + 1],
                                grp[b + 2 * j],
                                grp[b + 2 * j + 1],
                                p0,
                                p1,
                            )
                        sq[u] = p0 + p1
                    for s in cutlass.range_constexpr(self.bfly_stages):
                        xor_mask = 1 << s
                        for u in cutlass.range_constexpr(U):
                            sq[u] = sq[u] + shfl_bfly_f32(sq[u], xor_mask)
                    for u in cutlass.range_constexpr(U):
                        sq[u] = rsqrt_approx(sq[u] + l2_eps)
                    if do_l2_lane:
                        for u in cutlass.range_constexpr(U):
                            inv = sq[u]
                            b = u * VEC
                            for j in cutlass.range_constexpr(4):
                                s0, s1 = mul2(grp[b + 2 * j], grp[b + 2 * j + 1], inv, inv)
                                grp[b + 2 * j] = s0
                                grp[b + 2 * j + 1] = s1

            for u in cutlass.range_constexpr(U):
                b = u * VEC
                for j in cutlass.range_constexpr(4):
                    yw[j] = pack_bf16x2(grp[b + 2 * j], grp[b + 2 * j + 1])
                if cvalid:
                    if cutlass.const_expr(self.out_vec):
                        st_v4(sg + u * (self.OS * 2), yw[0], yw[1], yw[2], yw[3])
                    else:
                        self.storew(out, row0 + first + u, cc, yw)
        else:
            if cutlass.const_expr(not self.retain_accumulators):
                for j in cutlass.range_constexpr(WIDTH - 1):
                    for w in cutlass.range_constexpr(4):
                        xlo, xhi = unpack_bf16x2(hsave[4 * j + w])
                        hist[j * VEC + 2 * w] = xlo
                        hist[j * VEC + 2 * w + 1] = xhi
            for u in cutlass.range_constexpr(U):
                if cutlass.const_expr(full):
                    self.group_out_single(
                        u,
                        first,
                        deep,
                        wt,
                        hist,
                        hs,
                        grp,
                        yw,
                        cvalid,
                        do_l2_warp,
                        do_l2_lane,
                        l2_eps,
                        out,
                        row0,
                        cc,
                        sg,
                    )
                else:
                    if u < n:
                        self.group_out_single(
                            u,
                            first,
                            deep,
                            wt,
                            hist,
                            hs,
                            grp,
                            yw,
                            cvalid,
                            do_l2_warp,
                            do_l2_lane,
                            l2_eps,
                            out,
                            row0,
                            cc,
                            sg,
                        )

    @cute.jit
    def store_state(
        self,
        src,
        src_base,
        state,
        ring,
        begin,
        length,
        slot,
        cc,
        hist: cute.Tensor,
    ):
        """Write final 3 causal taps into conv_state[slot, cc:cc+8, 0:3] and optional conv_ring."""
        fin = cute.make_rmem_tensor(cute.make_layout(4 * (WIDTH - 1)), cutlass.Int32)
        if length <= self.L:
            # For length <= L, hist rolled through all `length` tokens and already holds the exact
            # final 3 taps (including preserved old-state taps when length < 3).
            for j in cutlass.range_constexpr(WIDTH - 1):
                for w in cutlass.range_constexpr(4):
                    fin[4 * j + w] = pack_bf16x2(hist[j * VEC + 2 * w], hist[j * VEC + 2 * w + 1])
        else:
            # length > L >= 4 > 3: final 3 taps come directly from raw[begin + length - 3..].
            for j in cutlass.range_constexpr(WIDTH - 1):
                self.loadw(src, src_base, begin + length - (WIDTH - 1) + j, cc, fin, 4 * j)

        if cutlass.const_expr(self.st_vec):
            # Transpose 3 taps x 8 channels (fin) -> 8 channels x 3 taps (12 words = 3 x 16B).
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
            slot64 = cutlass.Int64(slot)
            for j in cutlass.range_constexpr(WIDTH - 1):
                for w in cutlass.range_constexpr(4):
                    slo, shi = unpack_bf16x2(fin[4 * j + w])
                    state[slot64, cc + 2 * w, j] = cutlass.BFloat16(slo)
                    state[slot64, cc + 2 * w + 1, j] = cutlass.BFloat16(shi)

        if cutlass.const_expr(self.write_ring):
            if cutlass.const_expr(self.ring_vec):
                ra = self.ring_addr(ring, slot, cc)
                ring_row_bytes = cutlass.Int64(ring.stride[1]) * 2
                for j in cutlass.range_constexpr(WIDTH - 1):
                    st_v4(
                        ra + cutlass.Int64(j) * ring_row_bytes,
                        fin[4 * j],
                        fin[4 * j + 1],
                        fin[4 * j + 2],
                        fin[4 * j + 3],
                    )
            else:
                slot64 = cutlass.Int64(slot)
                for j in cutlass.range_constexpr(WIDTH - 1):
                    for w in cutlass.range_constexpr(4):
                        slo, shi = unpack_bf16x2(fin[4 * j + w])
                        ring[slot64, j, cc + 2 * w] = cutlass.BFloat16(slo)
                        ring[slot64, j, cc + 2 * w + 1] = cutlass.BFloat16(shi)

    @cute.jit
    def tile_at(
        self,
        t0_base,
        by,
        tid,
        ring_warp,
        begin,
        length,
        slot,
        init,
        src,
        weight,
        state,
        ring,
        out,
        qk_start: cutlass.Int32,
        l2_eps: cutlass.Float32,
    ):
        """Process one warp's run [t0, min(t0 + L, length)) for channel block `by`."""
        C, L, U, D = self.C, self.L, self.U, self.D
        if cutlass.const_expr(self.W == 1):
            lane = tid
            warp = cutlass.Int32(0)
        else:
            lane = tid % 32
            warp = tid // 32
        t0 = t0_base + warp * L
        if t0 < length:
            c = by * WARP_CH + lane * VEC
            if cutlass.const_expr(C % WARP_CH == 0):
                cvalid = True
                cc = c
            else:
                cvalid = c < C
                cc = cutlass.min(c, C - VEC)

            do_l2_warp = cutlass.Boolean(False)
            do_l2_lane = cutlass.Boolean(False)
            if cutlass.const_expr(self.fuse_l2):
                do_l2_warp = (by * WARP_CH + WARP_CH) > qk_start
                do_l2_lane = c >= qk_start

            src_base = src.iterator.toint()
            out_base = out.iterator.toint()
            count = cutlass.min(length - t0, L)
            row0 = begin + t0
            ring_lane = ring_warp + lane * 16

            # Request interior halo rows (t0-3..t0-1) before issuing the cp.async ring prologue.
            hw = cute.make_rmem_tensor(cute.make_layout(4 * (WIDTH - 1)), cutlass.Int32)
            if cutlass.const_expr(self.src_vec):
                if t0 != 0:
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        w = ld_v4_first(
                            src_base + (cutlass.Int64(row0 - (WIDTH - 1) + j) * self.SR + cc) * 2
                        )
                        for e in cutlass.range_constexpr(4):
                            hw[4 * j + e] = w[e]
                for pg in cutlass.range_constexpr(D // ASYNC_GROUP):
                    for pe in cutlass.range_constexpr(ASYNC_GROUP):
                        d = ASYNC_GROUP * pg + pe
                        if d < count:
                            self.issue(src_base, row0 + d, cc, ring_lane + d * SLOT)
                    cute.arch.cp_async_commit_group()

            wt = cute.make_rmem_tensor(cute.make_layout(WIDTH * VEC), cutlass.Float32)
            hist = cute.make_rmem_tensor(cute.make_layout((WIDTH - 1) * VEC), cutlass.Float32)
            self.load_weights(weight, cc, wt)

            if t0 == 0:
                for j in cutlass.range_constexpr((WIDTH - 1) * VEC):
                    hist[j] = cutlass.Float32(0.0)
                if slot >= 0:
                    if init:
                        if cutlass.const_expr(self.st_vec):
                            sw = []
                            sa = self.state_addr(state, slot, cc)
                            for m in cutlass.range_constexpr(3):
                                sw.extend(ld_v4_rw(sa + 16 * m))
                            for i in cutlass.range_constexpr(VEC):
                                for j in cutlass.range_constexpr(WIDTH - 1):
                                    e = 3 * i + j
                                    if cutlass.const_expr(e % 2 == 0):
                                        hist[j * VEC + i] = bf_lo(sw[e // 2])
                                    else:
                                        hist[j * VEC + i] = bf_hi(sw[e // 2])
                        else:
                            slot64 = cutlass.Int64(slot)
                            for i in cutlass.range_constexpr(VEC):
                                for j in cutlass.range_constexpr(WIDTH - 1):
                                    hist[j * VEC + i] = cutlass.Float32(state[slot64, cc + i, j])
            else:
                if cutlass.const_expr(self.src_vec):
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        for e in cutlass.range_constexpr(4):
                            xlo, xhi = unpack_bf16x2(hw[4 * j + e])
                            hist[j * VEC + 2 * e] = xlo
                            hist[j * VEC + 2 * e + 1] = xhi
                else:
                    for j in cutlass.range_constexpr(WIDTH - 1):
                        self.load8(src, src_base, row0 - (WIDTH - 1) + j, cc, hist, j * VEC)

            gbase = src_base + (cutlass.Int64(row0) * self.SR + cc) * 2
            sbase = out_base + (cutlass.Int64(row0) * self.OS + cc) * 2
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
                    do_l2_warp,
                    do_l2_lane,
                    l2_eps,
                    out,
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
                    do_l2_warp,
                    do_l2_lane,
                    l2_eps,
                    out,
                    gbase,
                    sbase,
                )

            if cutlass.const_expr(self.src_vec):
                cute.arch.cp_async_wait_group(0)

            if t0 == 0:
                if slot >= 0:
                    if cvalid:
                        self.store_state(src, src_base, state, ring, begin, length, slot, cc, hist)

    @cute.jit
    def runs(
        self,
        seq,
        b0,
        b1,
        gdy,
        tid,
        ring_warp,
        src,
        weight,
        state,
        ring,
        offsets,
        slots,
        resumed,
        out,
        qk_start: cutlass.Int32,
        l2_eps: cutlass.Float32,
    ):
        """Process run b1 and grid-stride any remaining runs of sequence `seq`."""
        begin = offsets[seq]
        length = offsets[seq + 1] - begin
        nrun = (length + (self.RUN - 1)) >> self.RUN_LOG2
        more = b1 + gdy < nrun
        if b1 * self.RUN < length:
            slot = slots[seq]
            init = cutlass.Int32(resumed[seq]) != cutlass.Int32(0)
            self.tile_at(
                b1 * self.RUN,
                b0,
                tid,
                ring_warp,
                begin,
                length,
                slot,
                init,
                src,
                weight,
                state,
                ring,
                out,
                qk_start,
                l2_eps,
            )
        if more:
            begin = offsets[seq]
            length = offsets[seq + 1] - begin
            slot = slots[seq]
            init = cutlass.Int32(resumed[seq]) != cutlass.Int32(0)
            nrun = (length + (self.RUN - 1)) >> self.RUN_LOG2
            for bx in cutlass.range(b1 + gdy, nrun, gdy, unroll=1):
                self.tile_at(
                    bx * self.RUN,
                    b0,
                    tid,
                    ring_warp,
                    begin,
                    length,
                    slot,
                    init,
                    src,
                    weight,
                    state,
                    ring,
                    out,
                    qk_start,
                    l2_eps,
                )

    @cute.kernel
    def kernel(
        self,
        src: cute.Tensor,
        weight: cute.Tensor,
        state: cute.Tensor,
        ring: Optional[cute.Tensor],
        offsets: cute.Tensor,
        slots: cute.Tensor,
        resumed: cute.Tensor,
        out: cute.Tensor,
        qk_start: cutlass.Int32,
        l2_eps: cutlass.Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b0, b1, b2 = cute.arch.block_idx()
        _, gdy, gdz = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        ring_buf = smem.allocate_tensor(cutlass.Int8, cute.make_layout(self.W * self.D * SLOT), 16)
        if cutlass.const_expr(self.W == 1):
            ring_warp = cutlass.Int32(ring_buf.iterator.toint())
        else:
            ring_warp = cutlass.Int32(ring_buf.iterator.toint()) + (tid // 32) * (self.D * SLOT)
        if cutlass.const_expr(self.seq_loop):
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
                    ring,
                    offsets,
                    slots,
                    resumed,
                    out,
                    qk_start,
                    l2_eps,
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
                ring,
                offsets,
                slots,
                resumed,
                out,
                qk_start,
                l2_eps,
            )

    @cute.jit
    def __call__(
        self,
        src: cute.Tensor,
        weight: cute.Tensor,
        state: cute.Tensor,
        ring: Optional[cute.Tensor],
        offsets: cute.Tensor,
        slots: cute.Tensor,
        resumed: cute.Tensor,
        out: cute.Tensor,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        qk_start: cutlass.Int32,
        l2_eps: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        channel_blocks = (self.C + WARP_CH - 1) // WARP_CH
        self.kernel(
            src, weight, state, ring, offsets, slots, resumed, out, qk_start, l2_eps
        ).launch(
            grid=(channel_blocks, grid_y, grid_z),
            block=(self.W * 32, 1, 1),
            min_blocks_per_mp=self.MB,
            stream=stream,
        )


RubinGdpPrefillConvKernel.kernel.set_name_prefix(
    RubinGdpPrefillConvKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class RubinGdpPrefillConvCompactKernel(RubinGdpPrefillConvKernel):
    """Compact worklist variant eliminating idle CTAs on heavily skewed multi-sequence batches."""

    @cute.kernel
    def kernel(
        self,
        src: cute.Tensor,
        weight: cute.Tensor,
        state: cute.Tensor,
        ring: Optional[cute.Tensor],
        offsets: cute.Tensor,
        slots: cute.Tensor,
        resumed: cute.Tensor,
        out: cute.Tensor,
        chunk_req: cute.Tensor,
        chunk_off: cute.Tensor,
        qk_start: cutlass.Int32,
        l2_eps: cutlass.Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b0, b1, b2 = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        ring_buf = smem.allocate_tensor(cutlass.Int8, cute.make_layout(self.W * self.D * SLOT), 16)
        if cutlass.const_expr(self.W == 1):
            ring_warp = cutlass.Int32(ring_buf.iterator.toint())
        else:
            ring_warp = cutlass.Int32(ring_buf.iterator.toint()) + (tid // 32) * (self.D * SLOT)
        seq = chunk_req[b1]
        t0_base = chunk_off[b1] + b2 * self.RUN
        begin = offsets[seq]
        length = offsets[seq + 1] - begin
        if t0_base < length:
            slot = slots[seq]
            init = cutlass.Int32(resumed[seq]) != cutlass.Int32(0)
            self.tile_at(
                t0_base,
                b0,
                tid,
                ring_warp,
                begin,
                length,
                slot,
                init,
                src,
                weight,
                state,
                ring,
                out,
                qk_start,
                l2_eps,
            )

    @cute.jit
    def __call__(
        self,
        src: cute.Tensor,
        weight: cute.Tensor,
        state: cute.Tensor,
        ring: Optional[cute.Tensor],
        offsets: cute.Tensor,
        slots: cute.Tensor,
        resumed: cute.Tensor,
        out: cute.Tensor,
        chunk_req: cute.Tensor,
        chunk_off: cute.Tensor,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        qk_start: cutlass.Int32,
        l2_eps: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        channel_blocks = (self.C + WARP_CH - 1) // WARP_CH
        self.kernel(
            src,
            weight,
            state,
            ring,
            offsets,
            slots,
            resumed,
            out,
            chunk_req,
            chunk_off,
            qk_start,
            l2_eps,
        ).launch(
            grid=(channel_blocks, grid_y, grid_z),
            block=(self.W * 32, 1, 1),
            min_blocks_per_mp=self.MB,
            stream=stream,
        )


RubinGdpPrefillConvCompactKernel.kernel.set_name_prefix(
    RubinGdpPrefillConvCompactKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _is_aligned16(t: torch.Tensor) -> bool:
    return (t.data_ptr() & 15) == 0


def _compile_gdp_prefill_conv(
    device_index: int,
    channels: int,
    src_stride: int,
    out_stride: int,
    w_stride: tuple[int, int],
    w_is_fp32: bool,
    st_inner_strides: tuple[int, int],
    write_ring: bool,
    ring_stride2: int,
    tokens_per_warp: int,
    unroll: int,
    depth: int,
    warps: int,
    min_blocks_per_mp: int,
    src_vec: bool,
    w_vec: bool,
    out_vec: bool,
    st_vec: bool,
    ring_vec: bool,
    fuse_l2: bool,
    dk: int,
    seq_loop: bool,
    retain_accumulators: bool,
    compact: bool,
) -> Callable | None:
    """Compile and cache one specialized SM107 prefill conv kernel without retaining tensors."""
    key = (
        device_index,
        channels,
        src_stride,
        out_stride,
        w_stride,
        w_is_fp32,
        st_inner_strides,
        write_ring,
        ring_stride2,
        tokens_per_warp,
        unroll,
        depth,
        warps,
        min_blocks_per_mp,
        src_vec,
        w_vec,
        out_vec,
        st_vec,
        ring_vec,
        fuse_l2,
        dk,
        seq_loop,
        retain_accumulators,
        compact,
    )
    cached = _COMPILED_CONV_KERNELS.get(key)
    if cached is not None:
        return cached
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        tokens = cute.sym_int()
        batch = cute.sym_int()
        offsets_len = cute.sym_int()
        pool = cute.sym_int()

        src_fake = make_fake_tensor(
            cutlass.BFloat16,
            (tokens, channels),
            stride=(src_stride, 1),
            assumed_align=16 if src_vec else 2,
        )
        w_cute_dt = cutlass.Float32 if w_is_fp32 else cutlass.BFloat16
        w_fake = make_fake_tensor(
            w_cute_dt,
            (channels, WIDTH),
            stride=w_stride,
            assumed_align=16 if w_vec else (4 if w_is_fp32 else 2),
        )
        st_s0 = cute.sym_int64(divisibility=8) if st_vec else cute.sym_int64()
        state_fake = make_fake_tensor(
            cutlass.BFloat16,
            (pool, channels, WIDTH - 1),
            stride=(st_s0, st_inner_strides[0], st_inner_strides[1]),
            assumed_align=16 if st_vec else 2,
        )
        if write_ring:
            ring_pool = cute.sym_int()
            ring_rows = cute.sym_int()
            r_s0 = cute.sym_int64(divisibility=8) if ring_vec else cute.sym_int64()
            r_s1 = cute.sym_int64(divisibility=8) if ring_vec else cute.sym_int64()
            ring_fake = make_fake_tensor(
                cutlass.BFloat16,
                (ring_pool, ring_rows, channels),
                stride=(r_s0, r_s1, ring_stride2),
                assumed_align=16 if ring_vec else 2,
            )
        else:
            ring_fake = None
        offsets_fake = make_fake_tensor(cutlass.Int32, (offsets_len,), stride=(1,), assumed_align=4)
        slots_fake = make_fake_tensor(cutlass.Int32, (batch,), stride=(1,), assumed_align=4)
        resumed_fake = make_fake_tensor(cutlass.Uint8, (batch,), stride=(1,), assumed_align=1)
        out_fake = make_fake_tensor(
            cutlass.BFloat16,
            (tokens, channels),
            stride=(out_stride, 1),
            assumed_align=16 if out_vec else 2,
        )

        cls = RubinGdpPrefillConvCompactKernel if compact else RubinGdpPrefillConvKernel
        op = cls(
            channels=channels,
            tokens_per_warp=tokens_per_warp,
            unroll=unroll,
            depth=depth,
            warps=warps,
            min_blocks_per_mp=min_blocks_per_mp,
            src_stride=src_stride,
            out_stride=out_stride,
            src_vec=src_vec,
            w_vec=w_vec,
            weight_is_fp32=w_is_fp32,
            out_vec=out_vec,
            st_vec=st_vec,
            write_ring=write_ring,
            ring_vec=ring_vec,
            fuse_l2=fuse_l2,
            dk=dk,
            seq_loop=seq_loop,
            retain_accumulators=retain_accumulators,
        )
        stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
        if compact:
            n_chunks = cute.sym_int()
            creq_fake = make_fake_tensor(cutlass.Int32, (n_chunks,), stride=(1,), assumed_align=4)
            coff_fake = make_fake_tensor(cutlass.Int32, (n_chunks,), stride=(1,), assumed_align=4)
            compiled = cute.compile(
                op,
                src_fake,
                w_fake,
                state_fake,
                ring_fake,
                offsets_fake,
                slots_fake,
                resumed_fake,
                out_fake,
                creq_fake,
                coff_fake,
                cutlass.Int32(1),
                cutlass.Int32(1),
                cutlass.Int32(0),
                cutlass.Float32(1e-6),
                stream_fake,
                options="--opt-level 2 --enable-tvm-ffi",
            )
            _COMPILED_CONV_KERNELS[key] = compiled
            return compiled
        compiled = cute.compile(
            op,
            src_fake,
            w_fake,
            state_fake,
            ring_fake,
            offsets_fake,
            slots_fake,
            resumed_fake,
            out_fake,
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(0),
            cutlass.Float32(1e-6),
            stream_fake,
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED_CONV_KERNELS[key] = compiled
        return compiled


def rubin_gdp_conv1d_prefill(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    out: torch.Tensor,
    longest: int,
    *,
    conv_ring: torch.Tensor | None = None,
    compact_chunks: tuple[int, torch.Tensor, torch.Tensor] | None = None,
    qk_start: int = -1,
    dk: int = 128,
    l2_eps: float = 1e-6,
    tokens_per_warp: int | None = None,
    unroll: int = DEFAULT_U,
    depth: int = DEFAULT_D,
    warps: int = DEFAULT_W,
    min_blocks_per_mp: int | None = None,
    retain_accumulators: bool = True,
) -> bool:
    """SM107 CuTe DSL causal conv1d (w=4) + SiLU + optional Q/K L2-norm + fused state update.

    Matches the exact functional contract of ``nemotron_shortcut`` ``fast_causal_conv1d_fwd``:
    - ``raw``: ``[T, C]`` BF16 (may be a non-contiguous column slice with ``stride(1) == 1``)
    - ``weight``: ``[C, 4]`` BF16 or FP32
    - ``conv_state``: ``[pool, C, 3]`` BF16 (read if ``resumed[r] != 0`` and ``slots[r] >= 0``,
      updated in place with final 3 raw taps if ``slots[r] >= 0`` and ``seq_len > 0``)
    - ``offsets``: ``[N + 1]`` int32 cumulative token boundaries
    - ``slots``: ``[N]`` int32 state pool slots (``< 0`` skips state read/write while still
      running conv + SiLU + optional L2-norm with zero initial history)
    - ``resumed``: ``[N]`` bool or uint8
    - ``out``: ``[T, C]`` BF16 (must not alias ``raw``)
    - ``conv_ring``: optional ``[pool, R_c, C]`` BF16 (``R_c >= 3``); writes final 3 raw taps into
      rows ``0..2`` of ``conv_ring[slot]``
    - ``qk_start``, ``dk``, ``l2_eps``: when ``qk_start >= 0``, applies per-head L2-norm across
      channels ``[qk_start, C)`` in FP32 before BF16 rounding

    Returns ``True`` when executed, ``False`` if tensor dtypes/shapes/strides are outside support.
    """
    if (
        not raw.is_cuda
        or raw.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or offsets.dtype != torch.int32
        or slots.dtype != torch.int32
        or resumed.dtype not in (torch.bool, torch.uint8)
        or raw.ndim != 2
        or out.ndim != 2
        or raw.shape != out.shape
        or weight.ndim != 2
        or weight.shape[1] != WIDTH
        or raw.stride(1) != 1
        or out.stride(1) != 1
        or conv_state.ndim != 3
        or conv_state.shape[2] != WIDTH - 1
        or offsets.ndim != 1
        or slots.ndim != 1
        or resumed.ndim != 1
        or not offsets.is_contiguous()
        or not slots.is_contiguous()
        or not resumed.is_contiguous()
    ):
        return False

    dev = raw.device
    if (
        weight.device != dev
        or conv_state.device != dev
        or offsets.device != dev
        or slots.device != dev
        or resumed.device != dev
        or out.device != dev
    ):
        return False

    batch = int(slots.numel())
    c = int(raw.shape[1])
    if (
        weight.shape[0] != c
        or conv_state.shape[1] != c
        or offsets.numel() != batch + 1
        or resumed.numel() != batch
    ):
        return False
    if batch == 0 or c == 0 or raw.shape[0] == 0:
        return True
    if c % VEC != 0:
        return False

    if qk_start >= 0:
        if qk_start >= c:
            fuse_l2 = False
            dk_const = 128
            qk_start_i = c
        else:
            if (
                dk < VEC
                or dk > WARP_CH
                or (dk & (dk - 1)) != 0
                or c % dk != 0
                or qk_start % dk != 0
            ):
                return False
            fuse_l2 = True
            dk_const = int(dk)
            qk_start_i = int(qk_start)
    else:
        fuse_l2 = False
        dk_const = 128
        qk_start_i = c

    write_ring = (
        conv_ring is not None
        and conv_ring.is_cuda
        and conv_ring.device == dev
        and conv_ring.dtype == torch.bfloat16
        and conv_ring.ndim == 3
        and conv_ring.shape[1] >= WIDTH - 1
        and conv_ring.shape[2] == c
    )

    if isinstance(longest, torch.Tensor) and longest.device.type != "cpu":
        longest_i = int(raw.shape[0])
    else:
        longest_i = max(1, min(int(longest), int(raw.shape[0])))

    if tokens_per_warp is None:
        l_val = DEFAULT_L_LONG if (longest_i > 4096 and c >= 4096) else DEFAULT_L_SHORT
    else:
        l_val = int(tokens_per_warp)

    use_compact = (
        compact_chunks is not None
        and compact_chunks[1].ndim == 1
        and compact_chunks[2].ndim == 1
        and 0 < compact_chunks[1].numel() <= MAX_GRID_YZ
        and compact_chunks[1].device == dev
        and compact_chunks[2].device == dev
        and compact_chunks[1].dtype == torch.int32
        and compact_chunks[2].dtype == torch.int32
        and compact_chunks[1].is_contiguous()
        and compact_chunks[2].is_contiguous()
        and compact_chunks[1].numel() == compact_chunks[2].numel()
        and int(compact_chunks[0]) > 0
        and int(compact_chunks[0]) <= MAX_GRID_YZ * warps * l_val
    )
    if use_compact:
        t_chunk = int(compact_chunks[0])
        if (
            t_chunk < warps * l_val
            and t_chunk >= WIDTH
            and (t_chunk & (t_chunk - 1)) == 0
            and t_chunk % (warps * unroll) == 0
        ):
            l_val = t_chunk // warps
        if t_chunk % (warps * l_val) != 0:
            use_compact = False

    if min_blocks_per_mp is None:
        mb_val = DEFAULT_MB_RETAIN_U8 if (retain_accumulators and unroll >= 8) else DEFAULT_MB
    else:
        mb_val = int(min_blocks_per_mp)

    sr = int(raw.stride(0))
    os_ = int(out.stride(0))
    w_is_fp32 = weight.dtype == torch.float32
    src_vec = (sr % VEC == 0) and _is_aligned16(raw)
    w_vec = weight.is_contiguous() and _is_aligned16(weight)
    out_vec = (os_ % VEC == 0) and _is_aligned16(out)
    st_s = conv_state.stride()
    st_vec = (
        (st_s[1] == WIDTH - 1)
        and (st_s[2] == 1)
        and (st_s[0] % VEC == 0)
        and _is_aligned16(conv_state)
    )
    if write_ring:
        assert conv_ring is not None
        r_s = conv_ring.stride()
        ring_vec = (
            (r_s[2] == 1)
            and (r_s[1] % VEC == 0)
            and (r_s[0] % VEC == 0)
            and _is_aligned16(conv_ring)
        )
        ring_stride2 = int(r_s[2])
        ring_arg = conv_ring
    else:
        ring_vec = False
        ring_stride2 = 1
        ring_arg = None

    resumed_u8 = resumed.view(torch.uint8) if resumed.dtype == torch.bool else resumed
    run_tokens = warps * l_val
    seq_loop = (not use_compact) and (batch > MAX_GRID_YZ)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    fn = _compile_gdp_prefill_conv(
        dev_idx,
        c,
        sr,
        os_,
        (int(weight.stride(0)), int(weight.stride(1))),
        w_is_fp32,
        (int(st_s[1]), int(st_s[2])),
        write_ring,
        ring_stride2,
        l_val,
        int(unroll),
        int(depth),
        int(warps),
        mb_val,
        src_vec,
        w_vec,
        out_vec,
        st_vec,
        ring_vec,
        fuse_l2,
        dk_const,
        seq_loop,
        bool(retain_accumulators),
        use_compact,
    )
    if fn is None:
        return False

    if use_compact:
        assert compact_chunks is not None
        t_chunk, chunk_req, chunk_off = compact_chunks
        grid_y = int(chunk_req.numel())
        grid_z = int(t_chunk) // run_tokens
        fn(
            raw,
            weight,
            conv_state,
            ring_arg,
            offsets,
            slots,
            resumed_u8,
            out,
            chunk_req,
            chunk_off,
            grid_y,
            grid_z,
            qk_start_i,
            float(l2_eps),
        )
    else:
        grid_y = min((longest_i + run_tokens - 1) // run_tokens, MAX_GRID_YZ)
        grid_z = min(batch, MAX_GRID_YZ)
        fn(
            raw,
            weight,
            conv_state,
            ring_arg,
            offsets,
            slots,
            resumed_u8,
            out,
            grid_y,
            grid_z,
            qk_start_i,
            float(l2_eps),
        )
    return True
