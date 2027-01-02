# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MMA and cluster operations for BF16 sliding verification.

The memory operations carry explicit memory clobbers around the cluster exchange.
"""

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import paged_attention_ptx


def _asm(ret, args, text, cons, side, loc, ip):
    return paged_attention_ptx._asm(ret, args, text, cons, side_effects=side, loc=loc, ip=ip)


def _i(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _l(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def cta_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.sync 0;", "~{memory}", True, loc, ip)


@dsl_user_op
def cluster_sync(*, loc=None, ip=None) -> None:
    _asm(
        None,
        [],
        "barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;",
        "~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def cluster_ctarank(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %cluster_ctarank;", "=r", False, loc, ip))


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None) -> None:
    """This CTA's generic-proxy shared accesses ordered before later async-proxy writes of the same bytes."""
    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", True, loc, ip)


@dsl_user_op
def ld_g_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [_l(addr, loc, ip)], "ld.global.s32 $0, [$1];", "=r,l,~{memory}", True, loc, ip
        )
    )


@dsl_user_op
def ld_g_v4b32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_g_v4b32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(a, loc, ip), _i(b, loc, ip), _i(c, loc, ip), _i(d, loc, ip)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_s_v2f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_i(addr, loc, ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def st_s_v4b32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(a, loc, ip), _i(b, loc, ip), _i(c, loc, ip), _i(d, loc, ip)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_init(addr, count, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(count, loc, ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_init_fence(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", True, loc, ip)


@dsl_user_op
def mbar_arrive_expect_tx(addr, nbytes, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(nbytes, loc, ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_wait(addr, parity, *, loc=None, ip=None) -> None:
    """Block on an mbarrier phase (try_wait loop)."""
    _asm(
        None,
        [_i(addr, loc, ip), _i(parity, loc, ip)],
        "{\n\t.reg .pred p;\n"
        "SWAD_MBW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n\t"
        "@!p bra SWAD_MBW;\n\t}",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_wait_cluster(addr: Int32, parity: Int32, *, loc=None, ip=None) -> None:
    """Acquire peer writes to shared memory once the cluster has completed the phase."""
    _asm(
        None,
        [_i(addr, loc, ip), _i(parity, loc, ip)],
        "{\n\t.reg .pred p;\n"
        "ERGO_CLUSTER_WAIT:\n\t"
        "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [$0], $1;\n\t"
        "@!p bra ERGO_CLUSTER_WAIT;\n\t"
        "fence.acquire.sync_restrict::shared::cluster.cluster;\n\t}",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def tma_load_2d(dst, tensor_map, c0, c1, mbar, *, loc=None, ip=None) -> None:
    """Box of `tensor_map` at (c0 inner, c1) into this CTA's shared `dst`, completing on mbarrier `mbar`."""
    _asm(
        None,
        [
            _i(dst, loc, ip),
            _l(tensor_map, loc, ip),
            _i(c0, loc, ip),
            _i(c1, loc, ip),
            _i(mbar, loc, ip),
        ],
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];",
        "r,l,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mma_bf16_16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """D = A (16x16 bf16, row) x B (16x8 bf16, col) + C, FP32 accumulate (warp-level mma.sync)."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            _i(a0, loc, ip),
            _i(a1, loc, ip),
            _i(a2, loc, ip),
            _i(a3, loc, ip),
            _i(b0, loc, ip),
            _i(b1, loc, ip),
            _f(c0, loc, ip),
            _f(c1, loc, ip),
            _f(c2, loc, ip),
            _f(c3, loc, ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
        "{$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc,
        ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ldmatrix_x4(addr, *, loc=None, ip=None):
    """ldmatrix .m8n8.x4 (no transpose): lanes 8i..8i+7 give the 8 row addresses of matrix i."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i(addr, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ldmatrix_x4_trans(addr, *, loc=None, ip=None):
    """ldmatrix .m8n8.x4.trans: lanes 8i..8i+7 give the 8 row addresses of matrix i (two m16n8k16 B fragments)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i(addr, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fmax_f32(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_xor_f32(x, d, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(x, loc, ip), _i(d, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def sel_f32(p, a, b, *, loc=None, ip=None) -> Float32:
    """p != 0 ? a : b."""
    return Float32(
        _asm(
            T.f32(),
            [_i(p, loc, ip), _f(a, loc, ip), _f(b, loc, ip)],
            "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, $3, q;\n\t}",
            "=f,r,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def sel_i32(p, a, b, *, loc=None, ip=None) -> Int32:
    """p != 0 ? a : b."""
    return Int32(
        _asm(
            T.i32(),
            [_i(p, loc, ip), _i(a, loc, ip), _i(b, loc, ip)],
            "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}",
            "=r,r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def lt_i32(a, b, *, loc=None, ip=None) -> Int32:
    """1 if a < b else 0 (signed)."""
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, $1, $2;\n\tselp.s32 $0, 1, 0, p;\n\t}",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def window_ok(kp, p, w, *, loc=None, ip=None) -> Int32:
    """1 iff p - w < kp <= p (signed): the newest `w` keys of a query at position p."""
    return Int32(
        _asm(
            T.i32(),
            [_i(kp, loc, ip), _i(p, loc, ip), _i(w, loc, ip)],
            "{\n\t.reg .pred a, b;\n\t.reg .s32 lo;\n\tsub.s32 lo, $2, $3;\n\t"
            "setp.gt.s32 a, $1, lo;\n\tsetp.le.s32 b, $1, $2;\n\t"
            "and.pred a, a, b;\n\tselp.s32 $0, 1, 0, a;\n\t}",
            "=r,r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def is_neg_inf(x, *, loc=None, ip=None) -> Int32:
    """1 iff x == -inf (bit pattern 0xff800000)."""
    return Int32(
        _asm(
            T.i32(),
            [_f(x, loc, ip)],
            "{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tmov.b32 b, $1;\n\tsetp.eq.b32 p, b, 0xff800000;\n\t"
            "selp.s32 $0, 1, 0, p;\n\t}",
            "=r,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def gt0_f32(x, *, loc=None, ip=None) -> Int32:
    """1 iff x > 0.0 (false for NaN)."""
    return Int32(
        _asm(
            T.i32(),
            [_f(x, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.gt.f32 p, $1, 0f00000000;\n\tselp.s32 $0, 1, 0, p;\n\t}",
            "=r,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def mapa(addr, rank, *, loc=None, ip=None) -> Int32:
    """This CTA's shared address `addr` mapped to the same offset in cluster CTA `rank` (shared::cluster window)."""
    return Int32(
        _asm(
            T.i32(),
            [_i(addr, loc, ip), _i(rank, loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def st_s_v2f32(addr, a, b, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _f(a, loc, ip), _f(b, loc, ip)],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ballot(pred, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(pred, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $1, 0;\n\tvote.sync.ballot.b32 $0, p, -1;\n\t}",
            "=r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def popc(x, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i(x, loc, ip)], "popc.b32 $0, $1;", "=r,r", False, loc, ip))


@dsl_user_op
def syncwarp(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.warp.sync -1;", "~{memory}", True, loc, ip)


@dsl_user_op
def cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
    """barrier.cluster.arrive.relaxed, the non-blocking half of the cluster barrier: it orders no
    memory accesses, so it needs no GPU-scope fence."""
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", True, loc, ip)


@dsl_user_op
def cluster_arrive_release_shared(*, loc=None, ip=None) -> None:
    """Cluster barrier arrive that releases only this CTA's earlier shared-memory accesses, so peers
    can then write those bytes. Unlike a release arrive, it does not wait for global memory."""
    _asm(
        None,
        [],
        "fence.release.sync_restrict::shared::cta.cluster;\n\tbarrier.cluster.arrive.relaxed.aligned;",
        "~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def cluster_wait(*, loc=None, ip=None) -> None:
    """barrier.cluster.wait.acquire (the blocking half)."""
    _asm(None, [], "barrier.cluster.wait.acquire.aligned;", "~{memory}", True, loc, ip)


@dsl_user_op
def bulk_s2dsmem(dst, src, nbytes, mbar, *, loc=None, ip=None) -> None:
    """cp.async.bulk shared::cta -> shared::cluster: `nbytes` (16-B multiple) from this CTA's `src` to the mapped
    `dst`, completing `nbytes` tx on the mapped mbarrier `mbar` (both mapped with mapa)."""
    _asm(
        None,
        [_i(dst, loc, ip), _i(src, loc, ip), _i(nbytes, loc, ip), _i(mbar, loc, ip)],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_s_v4f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_i(addr, loc, ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_s_v4b32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_async_v2f32(addr, a, b, mbar, *, loc=None, ip=None) -> None:
    """Two FP32 into a peer CTA's shared memory, counted as 8 bytes on its mbarrier (mapa addresses)."""
    _asm(
        None,
        [_i(addr, loc, ip), _f(a, loc, ip), _f(b, loc, ip), _i(mbar, loc, ip)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$1, $2}, [$3];",
        "r,f,f,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_g_v4f32_nc(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))


def _f1(text):
    @dsl_user_op
    def op(x, *, loc=None, ip=None) -> Float32:
        return Float32(_asm(T.f32(), [_f(x, loc, ip)], text, "=f,f", False, loc, ip))

    return op


def _f2(text):
    @dsl_user_op
    def op(x, y, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(T.f32(), [_f(x, loc, ip), _f(y, loc, ip)], text, "=f,f,f", False, loc, ip)
        )

    return op


# The q/k norm + RoPE program's exact operations (ergo_qk_norm._qk_norm_kernel as compiled).
add_rn = _f2("add.rn.f32 $0, $1, $2;")
div_full = _f2("div.full.f32 $0, $1, $2;")
rsqrt_approx_ftz = _f1("rsqrt.approx.ftz.f32 $0, $1;")
lg2_approx = _f1("lg2.approx.f32 $0, $1;")
ex2_approx_noftz = _f1("ex2.approx.f32 $0, $1;")
cos_approx = _f1("cos.approx.f32 $0, $1;")
sin_approx = _f1("sin.approx.f32 $0, $1;")
neg_f32 = _f1("neg.f32 $0, $1;")


@dsl_user_op
def round_bf16x2(a, b, *, loc=None, ip=None):
    """`a` and `b` rounded to BF16 (nearest even) and widened back. The paired cvt runs on the ALU
    pipe; the single-value cvt.rn.bf16.f32 does not."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_f(a, loc, ip), _f(b, loc, ip)],
        "{\n\t.reg .b32 t, lo, hi;\n\tcvt.rn.bf16x2.f32 t, $3, $2;\n\tshl.b32 lo, t, 16;\n\t"
        "and.b32 hi, t, 0xffff0000;\n\tmov.b32 $0, lo;\n\tmov.b32 $1, hi;\n\t}",
        "=f,=f,f,f",
        False,
        loc,
        ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(2))


def _x2(op, args, loc, ip):
    """One packed FP32x2 instruction over (lane 0, lane 1) operand pairs; each lane rounds like the
    scalar instruction."""
    n = len(args) // 2
    pairs = ", ".join(f"p{k}" for k in range(n))
    text = "{\n\t.reg .b64 " + pairs + ", r;\n"
    for k in range(n):
        text += f"\tmov.b64 p{k}, {{${2 + 2 * k}, ${3 + 2 * k}}};\n"
    text += f"\t{op} r, {pairs};\n\tmov.b64 {{$0, $1}}, r;\n\t}}"
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_f(x, loc, ip) for x in args],
        text,
        "=f,=f," + ",".join(["f"] * (2 * n)),
        False,
        loc,
        ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def mul2_rn(a0, a1, b0, b1, *, loc=None, ip=None):
    """(a0 * b0, a1 * b1)."""
    return _x2("mul.rn.f32x2", (a0, a1, b0, b1), loc, ip)


@dsl_user_op
def add2_rn(a0, a1, b0, b1, *, loc=None, ip=None):
    """(a0 + b0, a1 + b1)."""
    return _x2("add.rn.f32x2", (a0, a1, b0, b1), loc, ip)


@dsl_user_op
def fma2_rn(a0, a1, b0, b1, c0, c1, *, loc=None, ip=None):
    """(a0 * b0 + c0, a1 * b1 + c1), each fused."""
    return _x2("fma.rn.f32x2", (a0, a1, b0, b1, c0, c1), loc, ip)


def _unpack(text):
    @dsl_user_op
    def op(word, *, loc=None, ip=None) -> Float32:
        return Float32(_asm(T.f32(), [_i(word, loc, ip)], text, "=f,r", False, loc, ip))

    return op


# The low and high BF16 of a packed pair, widened to FP32.
bf16_lo = _unpack("{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tmov.b32 $0, t;\n\t}")
bf16_hi = _unpack("{\n\t.reg .b32 t;\n\tand.b32 t, $1, 0xffff0000;\n\tmov.b32 $0, t;\n\t}")


@dsl_user_op
def i32_to_f32(x, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_i(x, loc, ip)], "cvt.rn.f32.s32 $0, $1;", "=f,r", False, loc, ip)
    )
