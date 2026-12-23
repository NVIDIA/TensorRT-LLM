# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Single-pass CuTe DSL sparse-slot post-expert-norm finalize.

Same function as the served Triton ``_post_expert_norm_combine_sparse_kernel`` (modeling_musespark_open):
for each token, for each slot in slot order whose permuted index is in [0, num_rows):
    scaled = row(BF16 -> FP32) * (norm_weight + 1)
    r      = rsqrt(sum(scaled^2) / H + eps)
    acc    = fma(scaled * r, w_slot, acc)
then one RN store of acc (BF16).

Structure: persistent CTAs (grid <= ctas_per_sm x SMs), 160 threads.
  warp 4 lane 0 (producer): walks the CTA's tokens (tok = cta, cta + grid, ...) and the valid slots in order, and
    streams each 8 KB row into an S-stage shared ring with cp.async.bulk (full / empty mbarriers).
  warps 0-3 (consumers, 128 threads): the served Triton thread map (thread t holds elements
    rep * 1024 + t * 8 + j, rep < 4, j < 8), the served per-element arithmetic with explicit .rn PTX (no contraction
    other than the one chosen), the in-thread / warp / cross-warp reduction order selected by ORDER / XWARP so that
    it can be matched to the served kernel's SASS.
The row loads are many in flight per SM (S x 8 KB per CTA, several CTAs per SM) instead of one 8 KB row per 4-warp
program.

A consumer warp releases a stage (empty-barrier arrival by lane 0 after bar.warp.sync) only after its LAST use of the
row (late_release, default): releasing right after the warp reduction let a register-capped build (min_blocks 5, 72
regs) read a stage the producer had already refilled (deterministic wrong tokens).
With tri38 / bfly / div "full" / rsqrt_ftz and packed FP32x2 ops the output is bit-identical to the served Triton 3.8
kernel (its SASS: FP32x2 tree over register pairs, xor 16..1 butterfly, 4-warp smem combine, div.full, rsqrt.approx.ftz).
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

HIDDEN = 4096
TOP_K = 8
ROW_BYTES = HIDDEN * 2
CONSUMERS = 128
THREADS = CONSUMERS + 32

_W4 = "!llvm.struct<(i32,i32,i32,i32)>"
_F2 = "!llvm.struct<(f32,f32)>"


def _asm(rt, ops, text, cons, loc, ip, se):
    return llvm.inline_asm(rt, ops, text, cons, has_side_effects=se, asm_dialect=0, loc=loc, ip=ip)


def _f(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


def _r(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _l(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f2(op, args, loc, ip):
    """One packed FP32x2 PTX op on (lo, hi) pairs; returns (lo, hi). Per lane identical to the scalar .rn op."""
    n = len(args)
    regs = ", ".join(f"x{i}" for i in range(n))
    text = "{\n.reg .b64 " + regs + ", z;\n"
    for i in range(n):
        text += f"mov.b64 x{i}, {{${2 + 2 * i}, ${3 + 2 * i}}};\n"
    text += f"{op}.rn.f32x2 z, " + regs + ";\nmov.b64 {$0, $1}, z;\n}"
    ops = []
    for lo, hi in args:
        ops += [_f(lo, loc, ip), _f(hi, loc, ip)]
    res = _asm(ir.Type.parse(_F2), ops, text, "=f,=f," + ",".join(["f"] * (2 * n)), loc, ip, False)
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def f2_mul(a, b, *, loc=None, ip=None):
    return _f2("mul", [a, b], loc, ip)


@dsl_user_op
def f2_add(a, b, *, loc=None, ip=None):
    return _f2("add", [a, b], loc, ip)


@dsl_user_op
def f2_fma(a, b, c, *, loc=None, ip=None):
    return _f2("fma", [a, b, c], loc, ip)


@dsl_user_op
def f_mul(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def f_add(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def f_fma(a, b, c, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip), _f(c, loc, ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def f_div(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def f_div_full(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "div.full.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def f_rsqrt(a, ftz: cutlass.Constexpr = False, *, loc=None, ip=None):
    op = "rsqrt.approx.ftz.f32" if ftz else "rsqrt.approx.f32"
    return Float32(_asm(T.f32(), [_f(a, loc, ip)], op + " $0, $1;", "=f,f", loc, ip, False))


@dsl_user_op
def f_shfl_bfly(a, m: cutlass.Constexpr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(m)}, 0x1f, 0xffffffff;",
            "=f,f",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def bf16x2_unpack(w, *, loc=None, ip=None):
    """(low, high) halves of a BF16x2 word as FP32 (exact)."""
    res = _asm(
        ir.Type.parse(_F2),
        [Uint32(w).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 t0, t1;\nshl.b32 t0, $2, 16;\nand.b32 t1, $2, 0xFFFF0000;\nmov.b32 $0, t0;\nmov.b32 $1, t1;\n}",
        "=f,=f,r",
        loc,
        ip,
        False,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def bf16x2_pack(lo, hi, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(),
            [_f(hi, loc, ip), _f(lo, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
            False,
        )
    )


def _split4(res, loc, ip):
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ldg_v4(addr, *, loc=None, ip=None):
    res = _asm(
        ir.Type.parse(_W4),
        [_l(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        True,
    )
    return _split4(res, loc, ip)


@dsl_user_op
def stg_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_l(addr, loc, ip)] + [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def lds_v4(addr, volatile: cutlass.Constexpr = False, *, loc=None, ip=None):
    op = "ld.volatile.shared.v4.b32" if volatile else "ld.shared.v4.b32"
    res = _asm(
        ir.Type.parse(_W4),
        [_r(addr, loc, ip)],
        op + " {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        True,
    )
    return _split4(res, loc, ip)


@dsl_user_op
def syncwarp(*, loc=None, ip=None):
    _asm(None, [], "bar.warp.sync 0xffffffff;", "", loc, ip, True)


@dsl_user_op
def lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_r(addr, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip, True)
    )


@dsl_user_op
def sts_f32(addr, v, *, loc=None, ip=None):
    _asm(None, [_r(addr, loc, ip), _f(v, loc, ip)], "st.shared.f32 [$0], $1;", "r,f", loc, ip, True)


@dsl_user_op
def bar_named(bid: cutlass.Constexpr, n: cutlass.Constexpr, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {int(bid)}, {int(n)};", "", loc, ip, True)


@dsl_user_op
def mbar_init(addr, count: cutlass.Constexpr, *, loc=None, ip=None):
    _asm(
        None,
        [_r(addr, loc, ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {int(count)};",
        "r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def mbar_fence_init(*, loc=None, ip=None):
    _asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;",
        "",
        loc,
        ip,
        True,
    )


@dsl_user_op
def mbar_wait(addr, parity, *, loc=None, ip=None):
    _asm(
        None,
        [_r(addr, loc, ip), _r(parity, loc, ip)],
        "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1;\n@!P1 bra LAB_WAIT;\n}",
        "r,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def mbar_arrive(addr, *, loc=None, ip=None):
    _asm(None, [_r(addr, loc, ip)], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r", loc, ip, True)


@dsl_user_op
def mbar_expect_tx(addr, nbytes: cutlass.Constexpr, *, loc=None, ip=None):
    _asm(
        None,
        [_r(addr, loc, ip)],
        f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {int(nbytes)};",
        "r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def bulk_g2s(dst, src, nbytes: cutlass.Constexpr, mbar, *, loc=None, ip=None):
    _asm(
        None,
        [_r(dst, loc, ip), _l(src, loc, ip), _r(mbar, loc, ip)],
        f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], {int(nbytes)}, [$2];",
        "r,l,r",
        loc,
        ip,
        True,
    )


@dsl_user_op
def i_min(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_r(a, loc, ip), _r(b, loc, ip)],
            "min.s32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def valid_index(idx, n, *, loc=None, ip=None):
    """1 when 0 <= idx < n (n >= 0), else 0: one unsigned compare."""
    return Int32(
        _asm(
            T.i32(),
            [_r(idx, loc, ip), _r(n, loc, ip)],
            "{\n.reg .pred p;\nsetp.lt.u32 p, $1, $2;\nselp.b32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc,
            ip,
            False,
        )
    )


@dsl_user_op
def smem_addr(ptr, *, loc=None, ip=None):
    return Int32(ptr.toint(loc=loc, ip=ip))


class MoeFinalize:
    """See the module docstring. ORDER: in-thread sum of squares, 'seq_fma' (p = s0*s0; p = fma(si, si, p)) or
    'seq_mul' (p = s0*s0; p = p + si*si, products rounded); register order i = rep * 8 + j.
    XWARP: cross-warp combine, 'bfly' ((w0 + w2) + (w1 + w3)) or 'seq' (((w0 + w1) + w2) + w3).
    WARP_ORDER: shuffle xor offsets of the warp butterfly."""

    def __init__(
        self,
        stages: int = 8,
        order: str = "seq_fma",
        xwarp: str = "bfly",
        warp_order=(16, 8, 4, 2, 1),
        gain_bf16: bool = True,
        weight_bf16: bool = False,
        rsqrt_ftz: bool = False,
        div_mode: str = "div",
        out_f32: bool = False,
        packed: bool = False,
        min_blocks: int = 0,
        prefetch: bool = False,
        gain_words: bool = False,
        vol_lds: bool = True,
        late_release: bool = True,
    ):
        assert stages & (stages - 1) == 0, "stages must be a power of two"
        self.stages = stages
        self.order = order
        self.xwarp = xwarp
        self.warp_order = tuple(warp_order)
        self.gain_bf16 = gain_bf16
        self.weight_bf16 = weight_bf16
        self.rsqrt_ftz = rsqrt_ftz
        self.div_mode = div_mode
        self.out_f32 = out_f32
        self.packed = packed
        self.min_blocks = min_blocks
        self.prefetch = prefetch
        self.vol_lds = vol_lds
        self.late_release = late_release
        self.gain_words = gain_words and gain_bf16 and packed
        self.smem_bytes = stages * ROW_BYTES + 2 * stages * 8 + 2 * 4 * 4 + 512

    @cute.jit
    def __call__(
        self,
        out: Int64,
        rows: Int64,
        index: Int64,
        weights: Int64,
        gain: Int64,
        num_tokens: Int32,
        num_rows: Int32,
        row_stride_bytes: Int64,
        eps: Float32,
        grid: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.min_blocks > 0):
            self.kernel(
                out, rows, index, weights, gain, num_tokens, num_rows, row_stride_bytes, eps, grid
            ).launch(
                grid=[grid, 1, 1],
                block=[THREADS, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                min_blocks_per_mp=self.min_blocks,
            )
        else:
            self.kernel(
                out, rows, index, weights, gain, num_tokens, num_rows, row_stride_bytes, eps, grid
            ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], smem=self.smem_bytes, stream=stream)

    @cute.jit
    def load_words(self, buf: cute.Tensor, addr: Int64, n16: cutlass.Constexpr):
        for h in cutlass.range_constexpr(n16):
            w = ldg_v4(addr + h * 16)
            for q in cutlass.range_constexpr(4):
                buf[4 * h + q] = w[q]

    @cute.kernel
    def kernel(
        self,
        out: Int64,
        rows: Int64,
        index: Int64,
        weights: Int64,
        gain: Int64,
        num_tokens: Int32,
        num_rows: Int32,
        row_stride_bytes: Int64,
        eps: Float32,
        grid: Int32,
    ):
        S = self.stages
        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = tid % 32
        cta = cute.arch.block_idx()[0]
        smem = utils.SmemAllocator()
        ring = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout((S * ROW_BYTES,)), byte_alignment=128
        )
        bars = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((2 * S,)), byte_alignment=8)
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        ring_a = smem_addr(ring.iterator)
        bar_a = smem_addr(bars.iterator)
        red_a = smem_addr(red.iterator)
        if tid < S:
            mbar_init(
                bar_a + tid * 8, 1
            )  # full[tid]: the producer's expect_tx arrival + the bulk bytes
            mbar_init(bar_a + (S + tid) * 8, 4)  # empty[tid]: one arrival per consumer warp
        mbar_fence_init()
        cute.arch.barrier()

        cnt = cute.make_rmem_tensor(cute.make_layout((2,)), Int32)
        cnt[0] = Int32(0)  # rows consumed / produced so far (stage = k % S, parity = (k / S) & 1)
        cnt[1] = Int32(0)  # cross-warp partial buffer parity
        if warp == 4:
            if lane == 0:
                pidx = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Uint32)
                if cutlass.const_expr(self.prefetch):
                    self.load_words(pidx, index + Int64(cta) * (TOP_K * 4), 2)
                for tok in range(cta, num_tokens, grid):
                    if cutlass.const_expr(not self.prefetch):
                        self.load_words(pidx, index + Int64(tok) * (TOP_K * 4), 2)
                    iv = tuple(pidx[i] for i in range(TOP_K))
                    if cutlass.const_expr(self.prefetch):
                        # the next token's indices load while this token's rows are issued
                        self.load_words(
                            pidx, index + Int64(i_min(tok + grid, num_tokens - 1)) * (TOP_K * 4), 2
                        )
                    for s in cutlass.range_constexpr(TOP_K):
                        idx = Int32(iv[s])
                        if valid_index(idx, num_rows) != 0:
                            k = cnt[0]
                            stage = k & (S - 1)
                            par = (k // S) & 1
                            mbar_wait(bar_a + (S + stage) * 8, par ^ 1)
                            mbar_expect_tx(bar_a + stage * 8, ROW_BYTES)
                            bulk_g2s(
                                ring_a + stage * ROW_BYTES,
                                rows + Int64(idx) * row_stride_bytes,
                                ROW_BYTES,
                                bar_a + stage * 8,
                            )
                            cnt[0] = k + 1
        else:
            g = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
            gwd = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
            acc = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
            for rep in cutlass.range_constexpr(4):
                e0 = rep * 1024 + tid * 8
                if cutlass.const_expr(self.gain_words):
                    gw = ldg_v4(gain + Int64(e0) * 2)
                    for q in cutlass.range_constexpr(4):
                        gwd[rep * 4 + q] = gw[q]
                elif cutlass.const_expr(self.gain_bf16):
                    gw = ldg_v4(gain + Int64(e0) * 2)
                    for q in cutlass.range_constexpr(4):
                        glo0, ghi0 = bf16x2_unpack(gw[q])
                        g[rep * 8 + 2 * q] = f_add(glo0, 1.0)
                        g[rep * 8 + 2 * q + 1] = f_add(ghi0, 1.0)
                else:
                    for h in cutlass.range_constexpr(2):
                        gw = ldg_v4(gain + Int64(e0) * 4 + h * 16)
                        for q in cutlass.range_constexpr(4):
                            g[rep * 8 + 4 * h + q] = f_add(_bits_to_f32(gw[q]), 1.0)
            cidx = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Uint32)
            wq = 1 if self.weight_bf16 else 2
            wsz = 2 if self.weight_bf16 else 4
            cw = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Uint32)
            if cutlass.const_expr(self.prefetch):
                self.load_words(cidx, index + Int64(cta) * (TOP_K * 4), 2)
                self.load_words(cw, weights + Int64(cta) * (TOP_K * wsz), wq)
            for tok in range(cta, num_tokens, grid):
                if cutlass.const_expr(not self.prefetch):
                    self.load_words(cidx, index + Int64(tok) * (TOP_K * 4), 2)
                    self.load_words(cw, weights + Int64(tok) * (TOP_K * wsz), wq)
                iv = tuple(cidx[i] for i in range(TOP_K))
                wwords = tuple(cw[i] for i in range(4 * wq))
                if cutlass.const_expr(self.prefetch):
                    nt = Int64(i_min(tok + grid, num_tokens - 1))
                    self.load_words(cidx, index + nt * (TOP_K * 4), 2)
                    self.load_words(cw, weights + nt * (TOP_K * wsz), wq)
                if cutlass.const_expr(self.weight_bf16):
                    wv = []
                    for q in cutlass.range_constexpr(4):
                        wlo, whi = bf16x2_unpack(wwords[q])
                        wv += [wlo, whi]
                else:
                    wv = [_bits_to_f32(x) for x in wwords]
                for i in cutlass.range_constexpr(32):
                    acc[i] = Float32(0.0)
                for s in cutlass.range_constexpr(TOP_K):
                    idx = Int32(iv[s])
                    if valid_index(idx, num_rows) != 0:
                        k = cnt[0]
                        stage = k & (S - 1)
                        par = (k // S) & 1
                        mbar_wait(bar_a + stage * 8, par)
                        base = ring_a + stage * ROW_BYTES + tid * 16
                        sc = []
                        for rep in cutlass.range_constexpr(4):
                            words = lds_v4(base + rep * 2048, self.vol_lds)
                            for q in cutlass.range_constexpr(4):
                                xlo, xhi = bf16x2_unpack(words[q])
                                if cutlass.const_expr(self.gain_words):
                                    glo, ghi = bf16x2_unpack(gwd[rep * 4 + q])
                                    gp = f2_add((glo, ghi), (1.0, 1.0))
                                    slo, shi = f2_mul((xlo, xhi), gp)
                                    sc.append(slo)
                                    sc.append(shi)
                                elif cutlass.const_expr(self.packed):
                                    slo, shi = f2_mul(
                                        (xlo, xhi), (g[rep * 8 + 2 * q], g[rep * 8 + 2 * q + 1])
                                    )
                                    sc.append(slo)
                                    sc.append(shi)
                                else:
                                    sc.append(f_mul(xlo, g[rep * 8 + 2 * q]))
                                    sc.append(f_mul(xhi, g[rep * 8 + 2 * q + 1]))
                        # in-thread sum of squares
                        p = Float32(0.0)
                        if cutlass.const_expr(self.order == "tri38" and self.packed):
                            a = []
                            for kk in cutlass.range_constexpr(8):
                                xa = (sc[4 * kk], sc[4 * kk + 1])
                                xb = (sc[4 * kk + 2], sc[4 * kk + 3])
                                a.append(f2_fma(xa, xa, f2_mul(xb, xb)))
                            b = [
                                f2_add(a[0], a[1]),
                                f2_add(a[2], a[3]),
                                f2_add(a[4], a[5]),
                                f2_add(a[6], a[7]),
                            ]
                            d = f2_add(f2_add(b[0], b[1]), f2_add(b[2], b[3]))
                            p = f_add(d[0], d[1])
                        elif cutlass.const_expr(self.order == "tri38"):
                            # Triton 3.8 (served SASS): per FP32x2 half (even / odd elements), over register pairs
                            # q = rep * 4 + k: a_k = fma(x_2k, x_2k, x_2k+1^2); then a balanced pairwise tree
                            # ((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7)); partial = even + odd.
                            halves = []
                            for h in cutlass.range_constexpr(2):
                                a = []
                                for kk in cutlass.range_constexpr(8):
                                    x0 = sc[2 * (2 * kk) + h]
                                    x1 = sc[2 * (2 * kk + 1) + h]
                                    a.append(f_fma(x0, x0, f_mul(x1, x1)))
                                b = [
                                    f_add(a[0], a[1]),
                                    f_add(a[2], a[3]),
                                    f_add(a[4], a[5]),
                                    f_add(a[6], a[7]),
                                ]
                                halves.append(f_add(f_add(b[0], b[1]), f_add(b[2], b[3])))
                            p = f_add(halves[0], halves[1])
                        else:
                            p = f_mul(sc[0], sc[0])
                            for i in cutlass.range_constexpr(1, 32):
                                if cutlass.const_expr(self.order == "seq_fma"):
                                    p = f_fma(sc[i], sc[i], p)
                                else:
                                    p = f_add(p, f_mul(sc[i], sc[i]))
                        for m in cutlass.range_constexpr(len(self.warp_order)):
                            p = f_add(p, f_shfl_bfly(p, self.warp_order[m]))
                        if cutlass.const_expr(not self.late_release):
                            if lane == 0:
                                mbar_arrive(
                                    bar_a + (S + stage) * 8
                                )  # the warp's rows are in registers
                        pb = cnt[1]
                        if lane == 0:
                            sts_f32(red_a + (pb * 4 + warp) * 4, p)
                        bar_named(1, CONSUMERS)
                        w0 = lds_f32(red_a + pb * 16)
                        w1 = lds_f32(red_a + pb * 16 + 4)
                        w2 = lds_f32(red_a + pb * 16 + 8)
                        w3 = lds_f32(red_a + pb * 16 + 12)
                        tot = Float32(0.0)
                        if cutlass.const_expr(self.xwarp == "bfly"):
                            tot = f_add(f_add(w0, w2), f_add(w1, w3))
                        else:
                            tot = f_add(f_add(f_add(w0, w1), w2), w3)
                        var = Float32(0.0)
                        if cutlass.const_expr(self.div_mode == "div"):
                            var = f_div(tot, float(HIDDEN))
                        elif cutlass.const_expr(self.div_mode == "full"):
                            var = f_div_full(tot, float(HIDDEN))
                        else:
                            var = f_mul(tot, 1.0 / HIDDEN)
                        rs = f_rsqrt(f_add(var, eps), self.rsqrt_ftz)
                        wt = wv[s]
                        if cutlass.const_expr(self.packed):
                            for q in cutlass.range_constexpr(16):
                                nlo, nhi = f2_mul((sc[2 * q], sc[2 * q + 1]), (rs, rs))
                                alo, ahi = f2_fma(
                                    (nlo, nhi), (wt, wt), (acc[2 * q], acc[2 * q + 1])
                                )
                                acc[2 * q] = alo
                                acc[2 * q + 1] = ahi
                        else:
                            for i in cutlass.range_constexpr(32):
                                acc[i] = f_fma(f_mul(sc[i], rs), wt, acc[i])
                        if cutlass.const_expr(self.late_release):
                            # release the stage only after every lane of the warp has used the row
                            syncwarp()
                            if lane == 0:
                                mbar_arrive(bar_a + (S + stage) * 8)
                        cnt[0] = k + 1
                        cnt[1] = pb ^ 1
                if cutlass.const_expr(self.out_f32):
                    ob = out + Int64(tok) * (HIDDEN * 4)
                    for rep in cutlass.range_constexpr(4):
                        o = rep * 8
                        for h in cutlass.range_constexpr(2):
                            stg_v4(
                                ob + Int64(rep * 1024 + tid * 8) * 4 + h * 16,
                                _f32_bits(acc[o + 4 * h]),
                                _f32_bits(acc[o + 4 * h + 1]),
                                _f32_bits(acc[o + 4 * h + 2]),
                                _f32_bits(acc[o + 4 * h + 3]),
                            )
                else:
                    ob = out + Int64(tok) * ROW_BYTES
                    for rep in cutlass.range_constexpr(4):
                        o = rep * 8
                        stg_v4(
                            ob + Int64(rep * 1024 + tid * 8) * 2,
                            bf16x2_pack(acc[o], acc[o + 1]),
                            bf16x2_pack(acc[o + 2], acc[o + 3]),
                            bf16x2_pack(acc[o + 4], acc[o + 5]),
                            bf16x2_pack(acc[o + 6], acc[o + 7]),
                        )


@dsl_user_op
def _bits_to_f32(w, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(), [Uint32(w).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc, ip, False
        )
    )


@dsl_user_op
def _f32_bits(v, *, loc=None, ip=None):
    return Uint32(_asm(T.i32(), [_f(v, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip, False))


@functools.lru_cache(maxsize=None)
def compiled(
    stages=8,
    order="seq_fma",
    xwarp="bfly",
    warp_order=(16, 8, 4, 2, 1),
    gain_bf16=True,
    weight_bf16=False,
    rsqrt_ftz=False,
    div_mode="div",
    out_f32=False,
    packed=False,
    min_blocks=0,
    prefetch=False,
    gain_words=False,
    vol_lds=True,
    late_release=True,
):
    k = MoeFinalize(
        stages,
        order,
        xwarp,
        warp_order,
        gain_bf16,
        weight_bf16,
        rsqrt_ftz,
        div_mode,
        out_f32,
        packed,
        min_blocks,
        prefetch,
        gain_words,
        vol_lds,
        late_release,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        k,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(1),
        Int64(ROW_BYTES),
        Float32(1e-6),
        Int32(1),
        stream,
    ), k


@functools.lru_cache(maxsize=None)
def num_sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def check(gemm2, e2p, weights, norm_weight, num_tokens, top_k, hidden):
    """None when the operands fit this kernel, else the reason."""
    if hidden != HIDDEN or top_k != TOP_K:
        return f"hidden {hidden} / top_k {top_k}"
    if (
        gemm2.dtype != torch.bfloat16
        or gemm2.stride(-1) != 1
        or (gemm2.stride(0) * 2) % 16
        or gemm2.data_ptr() % 16
    ):
        return "gemm2 layout"
    if e2p.dtype != torch.int32 or not e2p.is_contiguous() or e2p.data_ptr() % 16:
        return "index dtype / layout"
    if (
        weights.dtype not in (torch.float32, torch.bfloat16)
        or not weights.is_contiguous()
        or weights.data_ptr() % 16
    ):
        return "weights dtype / layout"
    if (
        norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or not norm_weight.is_contiguous()
        or norm_weight.data_ptr() % 16
    ):
        return "norm weight"
    if e2p.numel() != num_tokens * top_k or weights.numel() != num_tokens * top_k:
        return "slot count"
    return None


def finalize(
    gemm2,
    e2p,
    weights,
    norm_weight,
    eps,
    num_tokens,
    out=None,
    stages=8,
    ctas_per_sm=3,
    order="seq_fma",
    xwarp="bfly",
    warp_order=(16, 8, 4, 2, 1),
    rsqrt_ftz=False,
    div_mode="div",
    out_dtype=torch.bfloat16,
    packed=False,
    min_blocks=0,
    prefetch=False,
    gain_words=False,
    vol_lds=True,
    late_release=True,
):
    """[num_tokens, 4096] BF16 (one RN store) or FP32 = the served sparse-slot finalize."""
    why = check(gemm2, e2p, weights, norm_weight, num_tokens, TOP_K, HIDDEN)
    if why:
        raise ValueError(why)
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out dtype {out_dtype}")
    if out is None:
        out = torch.empty((num_tokens, HIDDEN), dtype=out_dtype, device=gemm2.device)
    fn, _ = compiled(
        stages,
        order,
        xwarp,
        tuple(warp_order),
        norm_weight.dtype == torch.bfloat16,
        weights.dtype == torch.bfloat16,
        rsqrt_ftz,
        div_mode,
        out.dtype == torch.float32,
        packed,
        min_blocks,
        prefetch,
        gain_words,
        vol_lds,
        late_release,
    )
    grid = max(1, min(num_tokens, ctas_per_sm * num_sms()))
    fn(
        Int64(out.data_ptr()),
        Int64(gemm2.data_ptr()),
        Int64(e2p.data_ptr()),
        Int64(weights.data_ptr()),
        Int64(norm_weight.data_ptr()),
        Int32(num_tokens),
        Int32(gemm2.shape[0]),
        Int64(gemm2.stride(0) * 2),
        Float32(eps),
        Int32(grid),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return out


# ---- dispatch (MUSESPARK_OPEN_CTX_FINALIZE_CUTE, default off) ------------------------------------------------------------------------------
import os as _mf_os  # noqa: E402

ENABLED = _mf_os.environ.get("MUSESPARK_OPEN_CTX_FINALIZE_CUTE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MIN_TOKENS = 4096
#: The served-bits settings (Triton 3.8 SASS) and the per-launch-site configs.
_EXACT = dict(
    order="tri38",
    xwarp="bfly",
    div_mode="full",
    rsqrt_ftz=True,
    packed=True,
    vol_lds=True,
    late_release=True,
)
CONFIGS = {
    "dense": dict(stages=4, ctas_per_sm=3, min_blocks=0, gain_words=False),
    "sparse": dict(stages=4, ctas_per_sm=4, min_blocks=4, gain_words=True),
}
_READY = set()
_NOTED = set()
if ENABLED:
    print(
        f"[musespark_open] CTX_FINALIZE_CUTE: CuTe ctx MoE finalize on (num_tokens >= {MIN_TOKENS})",
        flush=True,
    )


def _note(msg):
    if msg not in _NOTED:
        _NOTED.add(msg)
        print(f"[musespark_open] CTX_FINALIZE_CUTE: {msg}", flush=True)


def try_finalize(
    gemm2_output,
    expanded_idx_to_permuted_idx,
    routing_weights,
    norm_weight,
    eps,
    *,
    num_tokens,
    top_k,
    hidden_size,
    out_dtype,
    kind,
):
    """The served sparse-slot finalize's output from the CuTe kernel, or None (caller runs the Triton launch)."""
    if not ENABLED or num_tokens < MIN_TOKENS or out_dtype not in (torch.bfloat16, torch.float32):
        return None
    index = expanded_idx_to_permuted_idx.reshape(-1)
    weights = routing_weights.reshape(-1)
    why = check(gemm2_output, index, weights, norm_weight, num_tokens, top_k, hidden_size)
    if why:
        _note(f"fallback to Triton ({kind}: {why})")
        return None
    cfg = CONFIGS[kind]
    gain_words = cfg["gain_words"] and norm_weight.dtype == torch.bfloat16
    key = (kind, norm_weight.dtype, weights.dtype, out_dtype, gain_words)
    if key not in _READY:
        if torch.cuda.is_current_stream_capturing():
            _note(f"fallback to Triton ({kind}: first call inside graph capture)")
            return None
        _READY.add(key)
    return finalize(
        gemm2_output,
        index,
        weights,
        norm_weight,
        eps,
        num_tokens,
        stages=cfg["stages"],
        ctas_per_sm=cfg["ctas_per_sm"],
        min_blocks=cfg["min_blocks"],
        gain_words=gain_words,
        out_dtype=out_dtype,
        **_EXACT,
    )
