# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""SHARDED_DRAW_CLUSTER: one chain position of the sharded Markov draw (``dspark_sharded_draw._step_kernel`` at one
request with SPLIT4) as a CuTe kernel with one 16-CTA cluster per owned 2048-column chunk.

``_step_kernel`` hands each chunk from its 16 bias tiles to its quarter drawers and on to the chunk combine through
global arrival counters and L2 reloads of the bias and the biased logits. Here CTA ``c`` of a chunk's cluster owns
columns [128 c, 128 c + 128) for the whole position: it keeps its bias, logits and scaled values on chip, sends its
(key, index, max of the scaled logits) to every CTA of the cluster (one st.async each), sums its exponentials and sends
the sum to cluster rank 0, which posts the chunk's entry to every rank. Two DSMEM hops per position instead of two
counter hand-offs plus reloads; the CTA's markov_w2 rows are staged in shared memory before the grid dependency wait,
and the Philox draw, the Gumbel noise and the window logits are computed while the previous token is polled.

The same bits as ``_step_kernel``:

* bias: ``bf16(w2_rows . w1[token])``; the dot is a tensor-core MMA over K = 256 in order (16 steps of K = 16) from a
  zero accumulator, as ``tl.dot`` issues it; ``ShardedMarkovDraw.self_check`` checks the bias against ``F.linear``.
* the per-column arithmetic is ``_draw_lane``'s PTX, instruction for instruction (``div.full`` for 1 / T,
  ``mul.rn.ftz`` for the scaled logits, the libdevice ``log1pf`` / ``logf`` sequences of the Gumbel key, ``ex2.approx``
  exponentials);
* the quarter sums follow ``_combine_quarters``' reduction tree (4 columns per thread (e0 + e2) + (e1 + e3), a warp
  butterfly 16, 8, 4, 2, 1, then the quarter's 4 warp sums (w0 + w2) + (w1 + w3)): CTA ``c``'s 128 columns are warp
  ``c % 4`` of quarter ``c // 4``; the quarters chain as ``fma(exp(m_prev - m), run_sum, S)``;
* max and first-index argmax reductions do not depend on the order.

Launch: one CTA cluster per owned chunk, then (when the rank has prefix columns) one cluster whose CTAs only write the
prefix columns' bias and biased logits. No CTA waits on another cluster. Under PDL every position waits for its
predecessor at entry (after staging its markov_w2 tile), then releases its dependent, as ``_step_kernel`` does.

EARLY_POLL (``ClusterDraw(early_poll=True)``): positions after the first do not wait for their predecessor at entry.
The previous position's entries are tagged with the call's sequence number and polled anyway, and every other input
was written before position 0 passed its own grid wait (so before this grid could launch); those inputs are read
through L2 (``.cg``). Such a position releases its dependent only once its token is known (so at most the next position
is resident and polling), and waits for its predecessor before it exits (so its completion still implies the
predecessor's, for the side-stream pushes and the last pick). The same bits; launch timing only.
"""

import threading
from typing import Dict

import torch

BLOCK = 2048  # markov_sampling._BLOCK
CL = 16  # CTAs per chunk (one cluster)
COLS = BLOCK // CL  # columns per CTA
THREADS = 128
RANK_DIM = 256  # markov_w1 / markov_w2 row (bf16)
KW = RANK_DIM // 2  # int32 words per row
PHILOX_TAG = 0x9E3779B9  # markov_sampling._PHILOX_TAG

# Bounded spins (trap past the limit), as the Triton draw's SPIN_LIMIT.
SPIN_LIMIT = int(str(1 << 27))
# Bench only: an int64 [positions, CTAs, 8] tensor of %globaltimer stamps (compiled in only while set).
STAMPS = [None]

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}


def _ptx_philox(rounds: int = 10) -> str:
    """``tl.philox`` (triton/language/random.py ``philox_impl``): $4..$7 = c0..c3, $8 / $9 = seed lo / hi."""
    body = [
        "{",
        ".reg .b32 c0, c1, c2, c3, k0, k1, h0, h2, l0, l2;",
        "mov.b32 c0, $4;",
        "mov.b32 c1, $5;",
        "mov.b32 c2, $6;",
        "mov.b32 c3, $7;",
        "mov.b32 k0, $8;",
        "mov.b32 k1, $9;",
    ]
    for _ in range(rounds):
        body += [
            "mul.hi.u32 h0, c2, -845247145;",  # umulhi(ROUND_B, c2)
            "mul.hi.u32 h2, c0, -766435501;",  # umulhi(ROUND_A, c0)
            "mul.lo.s32 l0, c2, -845247145;",
            "mul.lo.s32 l2, c0, -766435501;",
            "xor.b32 c0, h0, c1;",
            "xor.b32 c0, c0, k0;",
            "xor.b32 c2, h2, c3;",
            "xor.b32 c2, c2, k1;",
            "mov.b32 c1, l0;",
            "mov.b32 c3, l2;",
            "add.s32 k0, k0, -1640531527;",  # KEY_A 0x9E3779B9
            "add.s32 k1, k1, -1150833019;",  # KEY_B 0xBB67AE85
        ]
    body += ["mov.b32 $0, c0;", "mov.b32 $1, c1;", "mov.b32 $2, c2;", "mov.b32 $3, c3;", "}"]
    return "\n\t".join(body)


# log(-log1p(-u)) of the uniform u = min((bits + 0.5) * 2^-32, 0.99999994): _draw_lane's Gumbel term (the key is
# scaled - this), as the Triton draw compiles it (libdevice __nv_log1pf / __nv_logf, flush-to-zero).
_PTX_GUMBEL_LOG = "\n\t".join(
    [
        "{",
        ".reg .f32 u, nu, a, ef, ex, sf, t, mf, x, p, q, l1, ny, sc, y, bs, e2f, ex2, m2f, x2, r, c, d, inf;",
        ".reg .b32 ab, b1, e, s, nub, mm, yb, b7, e2, m2;",
        ".reg .pred pp, pz, pd, py, pz2;",
        "cvt.rn.f32.u32 u, $1;",
        "add.f32 u, u, 0f3F000000;",
        "mul.f32 u, u, 0f2F800000;",
        "min.f32 u, u, 0f3F7FFFFF;",
        "neg.f32 nu, u;",
        "mov.b32 c, 0f3F800000;",
        "add.rz.ftz.f32 a, nu, c;",
        "mov.b32 ab, a;",
        "add.s32 b1, ab, -1061158912;",
        "and.b32 e, b1, -8388608;",
        "cvt.rn.f32.s32 ef, e;",
        "mul.f32 ex, ef, 0f34000000;",
        "sub.s32 s, 1082130432, e;",
        "mov.b32 sf, s;",
        "mov.b32 c, 0f3E800000;",
        "mov.b32 d, 0fBF800000;",
        "fma.rn.ftz.f32 t, c, sf, d;",
        "mov.b32 nub, nu;",
        "sub.s32 mm, nub, e;",
        "mov.b32 mf, mm;",
        "add.f32 x, t, mf;",
        "mov.b32 c, 0fBD39BF78;",
        "mov.b32 d, 0f3DD80012;",
        "fma.rn.ftz.f32 p, c, x, d;",
        "mov.b32 d, 0fBE0778E0;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mov.b32 d, 0f3E146475;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mov.b32 d, 0fBE2A68DD;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mov.b32 d, 0f3E4CAF9E;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mov.b32 d, 0fBE800042;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mov.b32 d, 0f3EAAAAE6;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mov.b32 d, 0fBF000000;",
        "fma.rn.ftz.f32 p, p, x, d;",
        "mul.f32 q, x, p;",
        "fma.rn.ftz.f32 q, q, x, x;",
        "mov.b32 c, 0f3F317218;",
        "fma.rn.ftz.f32 l1, ex, c, q;",
        "mov.b32 inf, 0f7F800000;",
        "setp.lt.u32 pp, nub, -1082130431;",
        "@!pp fma.rn.ftz.f32 l1, nu, inf, inf;",
        "setp.eq.f32 pz, u, 0f00000000;",
        "selp.f32 l1, 0f80000000, l1, pz;",
        "neg.f32 ny, l1;",
        "setp.gt.f32 pd, l1, 0f80800000;",
        "mul.f32 sc, l1, 0fCB000000;",
        "selp.f32 y, sc, ny, pd;",
        "selp.f32 bs, 0fC1B80000, 0f00000000, pd;",
        "mov.b32 yb, y;",
        "add.s32 b7, yb, -1059760811;",
        "and.b32 e2, b7, -8388608;",
        "sub.s32 m2, yb, e2;",
        "cvt.rn.f32.s32 e2f, e2;",
        "mov.b32 c, 0f34000000;",
        "fma.rn.ftz.f32 ex2, e2f, c, bs;",
        "mov.b32 m2f, m2;",
        "add.f32 x2, m2f, 0fBF800000;",
        "mov.b32 c, 0fBE055027;",
        "mov.b32 d, 0f3E1039F6;",
        "fma.rn.ftz.f32 p, c, x2, d;",
        "mov.b32 d, 0fBDF8CDCC;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mov.b32 d, 0f3E0F2955;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mov.b32 d, 0fBE2AD8B9;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mov.b32 d, 0f3E4CED0B;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mov.b32 d, 0fBE7FFF22;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mov.b32 d, 0f3EAAAA78;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mov.b32 d, 0fBF000000;",
        "fma.rn.ftz.f32 p, p, x2, d;",
        "mul.f32 q, x2, p;",
        "fma.rn.ftz.f32 q, q, x2, x2;",
        "mov.b32 c, 0f3F317218;",
        "fma.rn.ftz.f32 r, ex2, c, q;",
        "setp.lt.u32 py, yb, 2139095040;",
        "@!py fma.rn.ftz.f32 r, y, inf, inf;",
        "setp.eq.f32 pz2, y, 0f00000000;",
        "selp.f32 $0, 0fFF800000, r, pz2;",
        "}",
    ]
)


def _kernel_module():
    """The CuTe kernel and its helpers, built on first use (cutlass is imported only when the switch is on)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass import dsl_user_op
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T
    from cutlass.experimental import primitives as prims

    from .ops.mx_gemv.m3_mx_gemv_kernel import (
        _f32_asm,
        _ld_shared_v4_f32,
        _mapa_u32,
        _st_async_v4,
        _test_wait_cluster,
        read_globaltimer,
    )

    def _asm(ret, args, text, cons, side=False, loc=None, ip=None):
        return _llvm.inline_asm(
            ret, [a.ir_value(loc=loc, ip=ip) for a in args], text, cons, has_side_effects=side,
            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )  # fmt: skip

    @dsl_user_op
    def ld_b32(addr, *, loc=None, ip=None):
        return cutlass.Int32(
            _asm(_T.i32(), [cutlass.Int64(addr)], "ld.global.b32 $0, [$1];", "=r,l", True, loc, ip)
        )

    @dsl_user_op
    def ld_nc_b32(addr, *, loc=None, ip=None):
        return cutlass.Int32(
            _asm(
                _T.i32(),
                [cutlass.Int64(addr)],
                "ld.global.nc.b32 $0, [$1];",
                "=r,l",
                False,
                loc,
                ip,
            )
        )

    @dsl_user_op
    def ld_cg_b32(addr, *, loc=None, ip=None):
        return cutlass.Int32(
            _asm(
                _T.i32(), [cutlass.Int64(addr)], "ld.global.cg.b32 $0, [$1];", "=r,l", True, loc, ip
            )
        )

    @dsl_user_op
    def ld_cg_b64(addr, *, loc=None, ip=None):
        return cutlass.Int64(
            _asm(
                _T.i64(), [cutlass.Int64(addr)], "ld.global.cg.b64 $0, [$1];", "=l,l", True, loc, ip
            )
        )

    @dsl_user_op
    def ld_cg_u16(addr, *, loc=None, ip=None):
        return cutlass.Int32(
            _asm(_T.i32(), [cutlass.Int64(addr)],
                 "{\n\t.reg .b16 h;\n\tld.global.cg.b16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}", "=r,l", True, loc, ip)
        )  # fmt: skip

    @dsl_user_op
    def ld_b64(addr, *, loc=None, ip=None):
        return cutlass.Int64(
            _asm(_T.i64(), [cutlass.Int64(addr)], "ld.global.b64 $0, [$1];", "=l,l", True, loc, ip)
        )

    @dsl_user_op
    def ld_u16(addr, *, loc=None, ip=None):
        return cutlass.Int32(
            _asm(_T.i32(), [cutlass.Int64(addr)], "{\n\t.reg .b16 h;\n\tld.global.b16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}",
                 "=r,l", True, loc, ip)
        )  # fmt: skip

    @dsl_user_op
    def ld_entry_tags(addr, seq, *, loc=None, ip=None):
        """A chunk entry (volatile): its four low words, and 1 when all four high words equal ``seq``."""
        out = _asm(
            _llvm.StructType.get_literal([_T.i32()] * 5), [cutlass.Int64(addr), cutlass.Int32(seq)],
            "{\n\t.reg .b64 w0, w1, w2, w3;\n\t.reg .b32 h0, h1, h2, h3;\n\t.reg .pred q0, q1, q2, q3;\n\t"
            "ld.volatile.global.v2.b64 {w0, w1}, [$5];\n\tld.volatile.global.v2.b64 {w2, w3}, [$5+16];\n\t"
            "mov.b64 {$0, h0}, w0;\n\tmov.b64 {$1, h1}, w1;\n\tmov.b64 {$2, h2}, w2;\n\tmov.b64 {$3, h3}, w3;\n\t"
            "setp.eq.b32 q0, h0, $6;\n\tsetp.eq.and.b32 q1, h1, $6, q0;\n\tsetp.eq.and.b32 q2, h2, $6, q1;\n\t"
            "setp.eq.and.b32 q3, h3, $6, q2;\n\tselp.u32 $4, 1, 0, q3;\n\t}",
            "=r,=r,=r,=r,=r,l,r", True, loc, ip,
        )  # fmt: skip
        return [
            cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(5)
        ]

    @dsl_user_op
    def st_f32(addr, v, *, loc=None, ip=None):
        _asm(
            None,
            [cutlass.Int64(addr), cutlass.Float32(v)],
            "st.global.f32 [$0], $1;",
            "l,f",
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def st_b32(addr, v, *, loc=None, ip=None):
        _asm(
            None,
            [cutlass.Int64(addr), cutlass.Int32(v)],
            "st.global.b32 [$0], $1;",
            "l,r",
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def st_b16(addr, v, *, loc=None, ip=None):
        _asm(
            None,
            [cutlass.Int64(addr), cutlass.Int32(v)],
            "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
            "l,r",
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def st_entry(addr, seq, w0, w1, w2, w3, *, loc=None, ip=None):
        """The chunk entry's four words {seq, bits} (two 16-byte stores)."""
        _asm(
            None, [cutlass.Int64(addr), cutlass.Int32(seq), cutlass.Int32(w0), cutlass.Int32(w1), cutlass.Int32(w2),
                   cutlass.Int32(w3)],
            "{\n\t.reg .b64 a, b, c, d;\n\tmov.b64 a, {$2, $1};\n\tmov.b64 b, {$3, $1};\n\tmov.b64 c, {$4, $1};\n\t"
            "mov.b64 d, {$5, $1};\n\tst.global.v2.b64 [$0], {a, b};\n\tst.global.v2.b64 [$0+16], {c, d};\n\t}",
            "l,r,r,r,r,r", True, loc, ip,
        )  # fmt: skip

    @dsl_user_op
    def cp_async16(dst, src, *, loc=None, ip=None):
        _asm(None, [cutlass.Int32(dst), cutlass.Int64(src)], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", True,
             loc, ip)  # fmt: skip

    @dsl_user_op
    def cp_async_wait_all(*, loc=None, ip=None):
        _llvm.inline_asm(None, [], "cp.async.commit_group;\n\tcp.async.wait_all;", "", has_side_effects=True,
                         is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)  # fmt: skip

    @dsl_user_op
    def ldmatrix_x4(addr, *, loc=None, ip=None):
        out = _asm(
            _llvm.StructType.get_literal([_T.i32()] * 4),
            [cutlass.Int32(addr)],
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            True,
            loc,
            ip,
        )
        return [
            cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
        ]

    @dsl_user_op
    def st_b64(addr, v, *, loc=None, ip=None):
        _asm(
            None,
            [cutlass.Int64(addr), cutlass.Int64(v)],
            "st.global.b64 [$0], $1;",
            "l,l",
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def vote_all(v, *, loc=None, ip=None):
        return cutlass.Int32(
            _asm(_T.i32(), [cutlass.Int32(v)],
                 "{\n\t.reg .pred p, q;\n\tsetp.ne.u32 p, $1, 0;\n\tvote.sync.all.pred q, p, -1;\n\tselp.u32 $0, 1, 0, q;\n\t}",
                 "=r,r", True, loc, ip)
        )  # fmt: skip

    @dsl_user_op
    def trap_if(v, *, loc=None, ip=None):
        _asm(
            None,
            [cutlass.Int32(v)],
            "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $0, 0;\n\t@p trap;\n\t}",
            "r",
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def philox(c0, c1, c2, c3, k0, k1, *, loc=None, ip=None):
        out = _asm(
            _llvm.StructType.get_literal([_T.i32()] * 4),
            [cutlass.Int32(v) for v in (c0, c1, c2, c3, k0, k1)], _ptx_philox(), "=r,=r,=r,=r,r,r,r,r,r,r", False, loc,
            ip,
        )  # fmt: skip
        return [
            cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
        ]

    @dsl_user_op
    def gumbel_log(bits, *, loc=None, ip=None):
        return cutlass.Float32(
            _asm(_T.f32(), [cutlass.Int32(bits)], _PTX_GUMBEL_LOG, "=f,r", False, loc, ip)
        )

    @dsl_user_op
    def exp_sub(x, m, *, loc=None, ip=None):
        """tl.exp(x - m): sub, multiply by log2(e), ex2.approx."""
        return cutlass.Float32(
            _asm(_T.f32(), [cutlass.Float32(x), cutlass.Float32(m)],
                 "{\n\t.reg .f32 d;\n\tsub.f32 d, $1, $2;\n\tmul.f32 d, d, 0f3FB8AA3B;\n\tex2.approx.f32 $0, d;\n\t}",
                 "=f,f,f", False, loc, ip)
        )  # fmt: skip

    @dsl_user_op
    def bf16_rn_bits(x, *, loc=None, ip=None):
        """The bf16 (RN) of x as its 16 bits in an int32."""
        return cutlass.Int32(
            _asm(_T.i32(), [cutlass.Float32(x)],
                 "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 $0, h;\n\t}", "=r,f", False, loc, ip)
        )  # fmt: skip

    @dsl_user_op
    def mma_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
        out = _asm(
            _llvm.StructType.get_literal([_T.f32()] * 4),
            [cutlass.Int32(v) for v in (a0, a1, a2, a3, b0, b1)] + [cutlass.Float32(v) for v in (c0, c1, c2, c3)],
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
            "{$10, $11, $12, $13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", False, loc, ip,
        )  # fmt: skip
        return [
            cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [i], loc=loc, ip=ip))
            for i in range(4)
        ]

    NEG_INF = float("-inf")

    def better(k_o, i_o, k, i):
        """(key, index) order: larger key, then smaller index (the first maximum)."""
        return (k_o > k) | ((k_o == k) & (i_o < i))

    def stamp(stamps, timed, bx, i):
        if cutlass.const_expr(timed):
            st_b64(
                stamps
                + (cutlass.Int64(bx) * cutlass.Int64(8) + cutlass.Int64(i)) * cutlass.Int64(8),
                read_globaltimer(),
            )

    def poll_chunk(ebase, c, seq, nc):
        """Chunk c's posted entry (clamped to the last chunk past NC, which then counts as arrived)."""
        valid = c < cutlass.Int32(nc)
        cl = cutlass.Int32(cutlass.select_(valid, c, cutlass.Int32(nc - 1)))
        e = ld_entry_tags(ebase + cutlass.Int64(cl) * cutlass.Int64(32), seq)
        arrived = cutlass.Int32(cutlass.select_(valid, e[4], cutlass.Int32(1)))
        return [e[0], e[1], e[2], e[3], arrived]

    @cute.kernel
    def draw_kernel(
        anchor: cutlass.Int64, ent: cutlass.Int64, ctr: cutlass.Int64, tokp: cutlass.Int64, maxp: cutlass.Int64,
        sump: cutlass.Int64, w1: cutlass.Int64, w2: cutlass.Int64, biasp: cutlass.Int64, win: cutlass.Int64,
        outp: cutlass.Int64, tempp: cutlass.Int64, seedp: cutlass.Int64, offp: cutlass.Int64, slotp: cutlass.Int64,
        peers: cutlass.Int64, pos: cutlass.Int32, num_pos: cutlass.Int32, offset_step: cutlass.Int32,
        padding_slot: cutlass.Int32, store_bias: cutlass.Int32, stamps: cutlass.Int64,
        WIN_LO: cutlass.Constexpr[int], WPAD: cutlass.Constexpr[int], PREFIX: cutlass.Constexpr[int],
        C0: cutlass.Constexpr[int], N_OWNED: cutlass.Constexpr[int], NC: cutlass.Constexpr[int],
        VOCAB: cutlass.Constexpr[int], WORLD: cutlass.Constexpr[int], NUM_ROWS: cutlass.Constexpr[int],
        CHUNKS: cutlass.Constexpr[int], WIN_F32: cutlass.Constexpr[int], USE_PDL: cutlass.Constexpr[int],
        SPIN: cutlass.Constexpr[int], TIMED: cutlass.Constexpr[int], SLOT64: cutlass.Constexpr[int],
        EARLY: cutlass.Constexpr[int],
    ):  # fmt: skip
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = tx % 32
        warp = tx // 32
        g = lane // 4
        t4 = lane % 4
        cr = bx % cutlass.Int32(CL)
        j = bx // cutlass.Int32(CL)
        is_prefix = j >= cutlass.Int32(N_OWNED)
        is_chunk = j < cutlass.Int32(N_OWNED)
        chunk = cutlass.Int32(C0) + j
        # This CTA's first local column (window index) and how many of its 128 columns are real.
        lrow0 = cutlass.Int32(cutlass.select_(is_prefix, cr * cutlass.Int32(COLS),
                                              cutlass.Int32(PREFIX) + j * cutlass.Int32(BLOCK) + cr * cutlass.Int32(COLS)))  # fmt: skip
        lim = cutlass.Int32(
            cutlass.select_(is_prefix, cutlass.Int32(PREFIX), cutlass.Int32(VOCAB - WIN_LO))
        )
        nvalid = cutlass.Int32(cutlass.select_(lim - lrow0 > cutlass.Int32(COLS), cutlass.Int32(COLS),
                                               cutlass.select_(lim - lrow0 < cutlass.Int32(0), cutlass.Int32(0), lim - lrow0)))  # fmt: skip

        bias_s = cutlass.Array(cutlass.Float32, COLS, space=cutlass.AddressSpace.smem, alignment=16)
        sc_s = cutlass.Array(cutlass.Float32, COLS, space=cutlass.AddressSpace.smem, alignment=16)
        red_s = cutlass.Array(cutlass.Float32, 16, space=cutlass.AddressSpace.smem, alignment=16)
        tok_s = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
        box1 = cutlass.Array(cutlass.Float32, 4 * CL, space=cutlass.AddressSpace.smem, alignment=16)
        box3 = cutlass.Array(cutlass.Float32, 4 * CL, space=cutlass.AddressSpace.smem, alignment=16)
        bar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
        # The CTA's markov_w2 rows [128][256] bf16, 16-byte chunks XOR-swizzled by row % 8 (conflict-free ldmatrix).
        w2_s = cutlass.Array(
            cutlass.Int32, COLS * KW, space=cutlass.AddressSpace.smem, alignment=128
        )
        w2_base = cutlass.Int32(w2_s.data_ptr().toint())

        if is_chunk:
            if tx == 0:
                prims.mbarrier_init(bar.subview(0), 1)
                prims.mbarrier_init(bar.subview(1), 1)
                prims.mbarrier_arrive_expect_tx(bar.subview(0), 16 * CL)
                if cr == cutlass.Int32(0):
                    prims.mbarrier_arrive_expect_tx(bar.subview(1), 16 * CL)
            prims.fence_mbarrier_init()
            prims.barrier_cluster_arrive_relaxed()

        if tx == 0:
            stamp(stamps, TIMED, bx, 0)
        # markov_w2 rows of this CTA into shared memory (constant weights: before the grid dependency wait).
        for i in cutlass.range_constexpr(COLS * KW // 4 // THREADS):
            row = cutlass.Int32(i * (THREADS // 32)) + warp
            r_g = lrow0 + row
            g_row = cutlass.Int64(
                cutlass.select_(r_g < lim, r_g, cutlass.Int32(0)) + cutlass.Int32(WIN_LO)
            )
            cp_async16(w2_base + row * cutlass.Int32(RANK_DIM * 2) + ((lane ^ (row % cutlass.Int32(8))) * cutlass.Int32(16)),
                       w2 + g_row * cutlass.Int64(RANK_DIM * 2) + cutlass.Int64(lane * cutlass.Int32(16)))  # fmt: skip
        peer_base = cutlass.Int64(0)
        if lane < cutlass.Int32(WORLD):
            peer_base = ld_b64(peers + cutlass.Int64(lane * 8))

        if cutlass.const_expr(USE_PDL):
            if cutlass.const_expr(EARLY):
                # EARLY_POLL: only position 0 waits here (see the module docstring).
                if pos == cutlass.Int32(0):
                    prims.griddepcontrol(prims.GridDepAction.WAIT)
                    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
            else:
                prims.griddepcontrol(prims.GridDepAction.WAIT)
                prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)

        # Everything that does not need the previous token.
        if cutlass.const_expr(EARLY):
            seq = ld_cg_b32(ctr)
            tbits = ld_cg_b32(tempp)
            if cutlass.const_expr(SLOT64):
                is_pad = ld_cg_b64(slotp) == cutlass.Int64(padding_slot)
            else:
                is_pad = ld_cg_b32(slotp) == padding_slot
            seed = ld_cg_b64(seedp)
            offset = ld_cg_b64(offp) + cutlass.Int64(pos * offset_step)
        else:
            seq = ld_b32(ctr)
            tbits = ld_b32(tempp)
            # The row's slot id (int32 or int64, as the caller's slot_ids) against the padding slot, as _draw_lane's
            # caller.
            if cutlass.const_expr(SLOT64):
                is_pad = ld_b64(slotp) == cutlass.Int64(padding_slot)
            else:
                is_pad = ld_b32(slotp) == padding_slot
            seed = ld_b64(seedp)
            offset = ld_b64(offp) + cutlass.Int64(pos * offset_step)
        par = cutlass.Int64(seq & cutlass.Int32(1))
        inv_t = _f32_asm("div.full", cutlass.Float32(1.0), tbits.bitcast(cutlass.Float32))
        col_ok = tx < nvalid
        lcol = lrow0 + tx
        rp = cutlass.Int64(pos)  # row 0
        base = cutlass.Float32(0.0)
        if col_ok:
            wa = win + (rp * cutlass.Int64(WPAD) + cutlass.Int64(lcol)) * cutlass.Int64(
                4 if WIN_F32 else 2
            )
            if cutlass.const_expr(WIN_F32):
                if cutlass.const_expr(EARLY):
                    base = ld_cg_b32(wa).bitcast(cutlass.Float32)
                else:
                    base = ld_b32(wa).bitcast(cutlass.Float32)
            else:
                if cutlass.const_expr(EARLY):
                    base = (ld_cg_u16(wa) << cutlass.Int32(16)).bitcast(cutlass.Float32)
                else:
                    base = (ld_u16(wa) << cutlass.Int32(16)).bitcast(cutlass.Float32)
        base = cutlass.Float32(cutlass.select_(is_pad, cutlass.Float32(0.0), base))
        quarter = cr // cutlass.Int32(4)
        qlane = (cr % cutlass.Int32(4)) * cutlass.Int32(COLS) + tx
        rnd = philox(chunk * cutlass.Int32(BLOCK // 4) + qlane, cutlass.Int32(PHILOX_TAG - (1 << 32)),
                     cutlass.Int32(offset & cutlass.Int64(0xFFFFFFFF)),
                     cutlass.Int32((offset >> cutlass.Int64(32)) & cutlass.Int64(0xFFFFFFFF)),
                     cutlass.Int32(seed & cutlass.Int64(0xFFFFFFFF)),
                     cutlass.Int32((seed >> cutlass.Int64(32)) & cutlass.Int64(0xFFFFFFFF)))  # fmt: skip
        bits = cutlass.Int32(cutlass.select_(quarter == cutlass.Int32(0), rnd[0],
                             cutlass.select_(quarter == cutlass.Int32(1), rnd[1],
                                             cutlass.select_(quarter == cutlass.Int32(2), rnd[2], rnd[3]))))  # fmt: skip
        glog = gumbel_log(bits)
        if tx == 0:
            stamp(stamps, TIMED, bx, 1)

        # The previous token: the anchor at position 0, else the first maximum key over every chunk's posted entry.
        if warp == cutlass.Int32(0):
            tok = cutlass.Int32(0)
            tok_ok = cutlass.Int32(0)
            if pos == cutlass.Int32(0):
                a = ld_b64(anchor)
                okv = (a >= cutlass.Int64(0)) & (a < cutlass.Int64(VOCAB))
                tok = cutlass.Int32(
                    cutlass.select_(
                        okv, cutlass.Int32(a & cutlass.Int64(0x7FFFFFFF)), cutlass.Int32(0)
                    )
                )
                tok_ok = cutlass.Int32(cutlass.select_(okv, cutlass.Int32(1), cutlass.Int32(0)))
            else:
                ebase = ent + cutlass.Int64(8 * CHUNKS * 4) * (
                    (par * cutlass.Int64(8) + cutlass.Int64(pos - cutlass.Int32(1)))
                    * cutlass.Int64(NUM_ROWS)
                )
                k0 = cutlass.Int32(0)
                k1 = cutlass.Int32(0)
                k2 = cutlass.Int32(0)
                k3 = cutlass.Int32(0)
                i0 = cutlass.Int32(0)
                i1 = cutlass.Int32(0)
                i2 = cutlass.Int32(0)
                i3 = cutlass.Int32(0)
                m0 = cutlass.Int32(0)
                m1 = cutlass.Int32(0)
                m2 = cutlass.Int32(0)
                m3 = cutlass.Int32(0)
                s0 = cutlass.Int32(0)
                s1 = cutlass.Int32(0)
                s2 = cutlass.Int32(0)
                s3 = cutlass.Int32(0)
                done = cutlass.Int32(0)
                spins = cutlass.Int32(0)
                while done == cutlass.Int32(0):
                    e0 = poll_chunk(ebase, lane, seq, NC)
                    e1 = poll_chunk(ebase, lane + cutlass.Int32(32), seq, NC)
                    e2 = poll_chunk(ebase, lane + cutlass.Int32(64), seq, NC)
                    e3 = poll_chunk(ebase, lane + cutlass.Int32(96), seq, NC)
                    k0, i0, m0, s0 = e0[0], e0[1], e0[2], e0[3]
                    k1, i1, m1, s1 = e1[0], e1[1], e1[2], e1[3]
                    k2, i2, m2, s2 = e2[0], e2[1], e2[2], e2[3]
                    k3, i3, m3, s3 = e3[0], e3[1], e3[2], e3[3]
                    done = vote_all(e0[4] & e1[4] & e2[4] & e3[4])
                    spins = spins + cutlass.Int32(1)
                    trap_if(
                        cutlass.Int32(
                            cutlass.select_(
                                spins > cutlass.Int32(SPIN), cutlass.Int32(1), cutlass.Int32(0)
                            )
                        )
                    )
                kb = [k0, k1, k2, k3]
                ib = [i0, i1, i2, i3]
                mb = [m0, m1, m2, m3]
                sb = [s0, s1, s2, s3]
                # First maximum over chunks in chunk order: this lane's chunks lane + 32 i, then the butterfly.
                bk = cutlass.Int32(kb[0]).bitcast(cutlass.Float32)
                bc = lane
                bi = cutlass.Int32(ib[0])
                for i in cutlass.range_constexpr(1, 4):
                    c = lane + cutlass.Int32(32 * i)
                    kv = cutlass.Float32(cutlass.select_(c < cutlass.Int32(NC), cutlass.Int32(kb[i]).bitcast(cutlass.Float32),
                                                         cutlass.Float32(NEG_INF)))  # fmt: skip
                    take = kv > bk
                    bk = cutlass.Float32(cutlass.select_(take, kv, bk))
                    bc = cutlass.Int32(cutlass.select_(take, c, bc))
                    bi = cutlass.Int32(cutlass.select_(take, ib[i], bi))
                for off in (16, 8, 4, 2, 1):
                    ok_ = cute.arch.shuffle_sync_bfly(bk, offset=off)
                    oc = cute.arch.shuffle_sync_bfly(bc, offset=off)
                    oi = cute.arch.shuffle_sync_bfly(bi, offset=off)
                    take = better(ok_, oc, bk, bc)
                    bk = cutlass.Float32(cutlass.select_(take, ok_, bk))
                    bc = cutlass.Int32(cutlass.select_(take, oc, bc))
                    bi = cutlass.Int32(cutlass.select_(take, oi, bi))
                tok = bi
                tok_ok = cutlass.Int32(
                    cutlass.select_(bi >= cutlass.Int32(0), cutlass.Int32(1), cutlass.Int32(0))
                )
                if bx == cutlass.Int32(0):
                    # The token and the chunk statistics of position pos - 1, where sample_markov_block keeps them.
                    srow = cutlass.Int64(pos - cutlass.Int32(1))
                    if lane == cutlass.Int32(0):
                        st_b32(tokp + srow * cutlass.Int64(4), bi)
                    for i in cutlass.range_constexpr(4):
                        c = lane + cutlass.Int32(32 * i)
                        if c < cutlass.Int32(NC):
                            st_b32(
                                maxp
                                + (srow * cutlass.Int64(NC) + cutlass.Int64(c)) * cutlass.Int64(4),
                                mb[i],
                            )
                            st_b32(
                                sump
                                + (srow * cutlass.Int64(NC) + cutlass.Int64(c)) * cutlass.Int64(4),
                                sb[i],
                            )
            if lane == cutlass.Int32(0):
                tok_s.store(tok, idx=0)
                tok_s.store(tok_ok, idx=1)
        cp_async_wait_all()
        prims.barrier_cta_sync(0)
        if tx == 0:
            stamp(stamps, TIMED, bx, 2)
        tok = cutlass.Int32(tok_s.load(idx=0))
        tok_ok = cutlass.Int32(tok_s.load(idx=1))
        if cutlass.const_expr(USE_PDL and EARLY):
            # EARLY_POLL: the next position launches once every CTA of this one knows its token.
            if pos != cutlass.Int32(0):
                prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)

        # B fragments: the token's markov_w1 row in column 0 (lanes 0..3), zero elsewhere.
        bfr = []
        brow = w1 + cutlass.Int64(tok) * cutlass.Int64(RANK_DIM * 2) + cutlass.Int64(t4 * 4)
        use_b = (g == cutlass.Int32(0)) & (tok_ok != cutlass.Int32(0))
        for ks in cutlass.range_constexpr(16):
            b0 = cutlass.Int32(0)
            b1 = cutlass.Int32(0)
            if use_b:
                b0 = ld_b32(brow + cutlass.Int64(ks * 32))
                b1 = ld_b32(brow + cutlass.Int64(ks * 32 + 16))
            bfr.append(b0)
            bfr.append(b1)
        # ldmatrix.x4 lane roles: matrix lane // 8 (rows 0-7 / 8-15 x k 0-7 / 8-15), row lane % 8.
        lm_row = (
            warp * cutlass.Int32(32)
            + (lane % cutlass.Int32(8))
            + cutlass.Int32(8) * ((lane // cutlass.Int32(8)) % cutlass.Int32(2))
        )
        lm_k = lane // cutlass.Int32(16)
        lm_sw = lane % cutlass.Int32(8)
        accs = []
        for mt in cutlass.range_constexpr(2):
            accs.append([cutlass.Float32(0.0)] * 4)
        for ks in cutlass.range_constexpr(16):
            for mt in cutlass.range_constexpr(2):
                a = ldmatrix_x4(w2_base + (lm_row + cutlass.Int32(16 * mt)) * cutlass.Int32(RANK_DIM * 2)
                                + (((cutlass.Int32(2 * ks) + lm_k) ^ lm_sw) * cutlass.Int32(16)))  # fmt: skip
                acc = accs[mt]
                accs[mt] = mma_bf16(
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    bfr[2 * ks],
                    bfr[2 * ks + 1],
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                )
        for mt in cutlass.range_constexpr(2):
            acc = accs[mt]
            if t4 == cutlass.Int32(0):
                for h in cutlass.range_constexpr(2):
                    row = warp * cutlass.Int32(32) + cutlass.Int32(16 * mt + 8 * h) + g
                    hb = bf16_rn_bits(acc[2 * h])
                    bias_s.store((hb << cutlass.Int32(16)).bitcast(cutlass.Float32), idx=row)
                    if store_bias != cutlass.Int32(0):
                        if row < nvalid:
                            st_b16(biasp + cutlass.Int64(lrow0 + row) * cutlass.Int64(2), hb)
        prims.barrier_cta_sync(0)

        if tx == 0:
            stamp(stamps, TIMED, bx, 3)
        logits = _f32_asm("add.rn", base, cutlass.Float32(bias_s.load(idx=tx)))
        if col_ok:
            st_f32(
                outp + (rp * cutlass.Int64(WPAD) + cutlass.Int64(lcol)) * cutlass.Int64(4), logits
            )
        if is_chunk:
            scaled = cutlass.Float32(cutlass.select_(col_ok, _f32_asm("mul.rn.ftz", logits, inv_t),
                                                     cutlass.Float32(NEG_INF)))  # fmt: skip
            key = _f32_asm("sub.rn", scaled, glog)
            gcol = cutlass.Int32(WIN_LO) + lcol
            sc_s.store(scaled, idx=tx)
            bk = key
            bi = gcol
            bm = scaled
            for off in (16, 8, 4, 2, 1):
                ok_ = cute.arch.shuffle_sync_bfly(bk, offset=off)
                oi = cute.arch.shuffle_sync_bfly(bi, offset=off)
                take = better(ok_, oi, bk, bi)
                bk = cutlass.Float32(cutlass.select_(take, ok_, bk))
                bi = cutlass.Int32(cutlass.select_(take, oi, bi))
                bm = _f32_asm("max", bm, cute.arch.shuffle_sync_bfly(bm, offset=off))
            if lane == cutlass.Int32(0):
                red_s.store(bk, idx=warp * cutlass.Int32(4))
                red_s.store(
                    bi.bitcast(cutlass.Float32), idx=warp * cutlass.Int32(4) + cutlass.Int32(1)
                )
                red_s.store(bm, idx=warp * cutlass.Int32(4) + cutlass.Int32(2))
            prims.barrier_cluster_wait()
            prims.barrier_cta_sync(0)
            if warp == cutlass.Int32(0):
                ck = cutlass.Float32(red_s.load(idx=0))
                ci = cutlass.Float32(red_s.load(idx=1)).bitcast(cutlass.Int32)
                cm = cutlass.Float32(red_s.load(idx=2))
                for w in cutlass.range_constexpr(1, 4):
                    k2 = cutlass.Float32(red_s.load(idx=4 * w))
                    take = k2 > ck
                    ck = cutlass.Float32(cutlass.select_(take, k2, ck))
                    ci = cutlass.Int32(
                        cutlass.select_(
                            take,
                            cutlass.Float32(red_s.load(idx=4 * w + 1)).bitcast(cutlass.Int32),
                            ci,
                        )
                    )
                    cm = _f32_asm("max", cm, cutlass.Float32(red_s.load(idx=4 * w + 2)))
                # Hop 1: (key, index, max) to every CTA of the chunk.
                if lane < cutlass.Int32(CL):
                    _st_async_v4(_mapa_u32(box1.subview(cr * cutlass.Int32(4)).data_ptr(), lane), ck.bitcast(cutlass.Int32),
                                 ci, cm.bitcast(cutlass.Int32), cutlass.Int32(0), _mapa_u32(bar.subview(0).data_ptr(), lane))  # fmt: skip
                if lane == cutlass.Int32(0):
                    stamp(stamps, TIMED, bx, 4)
                while not _test_wait_cluster(bar.subview(0).data_ptr(), 0):
                    pass
                if lane == cutlass.Int32(0):
                    stamp(stamps, TIMED, bx, 5)
                # Running maxima of the scaled logits after each quarter (every CTA computes all four).
                rm = []
                run = cutlass.Float32(NEG_INF)
                for q in cutlass.range_constexpr(4):
                    mq = cutlass.Float32(box1.load(idx=(4 * q) * 4 + 2))
                    for c in cutlass.range_constexpr(1, 4):
                        mq = _f32_asm(
                            "max", mq, cutlass.Float32(box1.load(idx=(4 * q + c) * 4 + 2))
                        )
                    run = _f32_asm("max", run, mq)
                    rm.append(run)
                my_m = cutlass.Float32(cutlass.select_(quarter == cutlass.Int32(0), rm[0],
                                       cutlass.select_(quarter == cutlass.Int32(1), rm[1],
                                                       cutlass.select_(quarter == cutlass.Int32(2), rm[2], rm[3]))))  # fmt: skip
                x = _ld_shared_v4_f32(sc_s.subview(lane * cutlass.Int32(4)).data_ptr())
                e = [exp_sub(x[i], my_m) for i in range(4)]
                s = _f32_asm(
                    "add.rn", _f32_asm("add.rn", e[0], e[2]), _f32_asm("add.rn", e[1], e[3])
                )
                for off in (16, 8, 4, 2, 1):
                    s = _f32_asm("add.rn", s, cute.arch.shuffle_sync_bfly(s, offset=off))
                # Hop 3: the CTA's sum to cluster rank 0.
                if lane == cutlass.Int32(0):
                    _st_async_v4(_mapa_u32(box3.subview(cr * cutlass.Int32(4)).data_ptr(), 0), s.bitcast(cutlass.Int32),
                                 cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0),
                                 _mapa_u32(bar.subview(1).data_ptr(), 0))  # fmt: skip
                    stamp(stamps, TIMED, bx, 6)
                if cr == cutlass.Int32(0):
                    # The chunk's first maximum key over the 16 CTAs in column order (rank 0 posts it).
                    pk = cutlass.Float32(NEG_INF)
                    pi = cutlass.Int32(0)
                    for c in cutlass.range_constexpr(CL):
                        k2 = cutlass.Float32(box1.load(idx=c * 4))
                        take = k2 > pk
                        pk = cutlass.Float32(cutlass.select_(take, k2, pk))
                        pi = cutlass.Int32(
                            cutlass.select_(
                                take,
                                cutlass.Float32(box1.load(idx=c * 4 + 1)).bitcast(cutlass.Int32),
                                pi,
                            )
                        )
                    while not _test_wait_cluster(bar.subview(1).data_ptr(), 0):
                        pass
                    rs = cutlass.Float32(0.0)
                    prev = cutlass.Float32(NEG_INF)
                    for q in cutlass.range_constexpr(4):
                        sq = _f32_asm("add.rn",
                                      _f32_asm("add.rn", cutlass.Float32(box3.load(idx=(4 * q) * 4)), cutlass.Float32(box3.load(idx=(4 * q + 2) * 4))),
                                      _f32_asm("add.rn", cutlass.Float32(box3.load(idx=(4 * q + 1) * 4)), cutlass.Float32(box3.load(idx=(4 * q + 3) * 4))))  # fmt: skip
                        rs = _f32_asm("fma.rn", exp_sub(prev, rm[q]), rs, sq)
                        prev = rm[q]
                    if lane < cutlass.Int32(WORLD):
                        slot = (
                            (par * cutlass.Int64(8) + cutlass.Int64(pos)) * cutlass.Int64(NUM_ROWS)
                        ) * cutlass.Int64(CHUNKS * 4) + cutlass.Int64(chunk * cutlass.Int32(4))
                        st_entry(peer_base + slot * cutlass.Int64(8), seq, pk.bitcast(cutlass.Int32), pi,
                                 prev.bitcast(cutlass.Int32), rs.bitcast(cutlass.Int32))  # fmt: skip
                    if lane == cutlass.Int32(0):
                        stamp(stamps, TIMED, bx, 7)
        if cutlass.const_expr(USE_PDL and EARLY):
            # EARLY_POLL: complete only after the predecessor did (its writes are visible to whatever follows this
            # grid: the side-stream push of its row, the last pick).
            if pos != cutlass.Int32(0):
                prims.griddepcontrol(prims.GridDepAction.WAIT)

    @cute.jit
    def draw_launch(
        anchor: cutlass.Int64, ent: cutlass.Int64, ctr: cutlass.Int64, tokp: cutlass.Int64, maxp: cutlass.Int64,
        sump: cutlass.Int64, w1: cutlass.Int64, w2: cutlass.Int64, biasp: cutlass.Int64, win: cutlass.Int64,
        outp: cutlass.Int64, tempp: cutlass.Int64, seedp: cutlass.Int64, offp: cutlass.Int64, slotp: cutlass.Int64,
        peers: cutlass.Int64, pos: cutlass.Int32, num_pos: cutlass.Int32, offset_step: cutlass.Int32,
        padding_slot: cutlass.Int32, store_bias: cutlass.Int32, stamps: cutlass.Int64,
        WIN_LO: cutlass.Constexpr[int], WPAD: cutlass.Constexpr[int], PREFIX: cutlass.Constexpr[int],
        C0: cutlass.Constexpr[int], N_OWNED: cutlass.Constexpr[int], NC: cutlass.Constexpr[int],
        VOCAB: cutlass.Constexpr[int], WORLD: cutlass.Constexpr[int], NUM_ROWS: cutlass.Constexpr[int],
        CHUNKS: cutlass.Constexpr[int], WIN_F32: cutlass.Constexpr[int], USE_PDL: cutlass.Constexpr[int],
        SPIN: cutlass.Constexpr[int], TIMED: cutlass.Constexpr[int], SLOT64: cutlass.Constexpr[int],
        EARLY: cutlass.Constexpr[int], stream: cuda_driver.CUstream,
    ):  # fmt: skip
        nclusters = N_OWNED + (1 if PREFIX > 0 else 0)
        draw_kernel(
            anchor, ent, ctr, tokp, maxp, sump, w1, w2, biasp, win, outp, tempp, seedp, offp, slotp, peers, pos,
            num_pos, offset_step, padding_slot, store_bias, stamps, WIN_LO, WPAD, PREFIX, C0, N_OWNED, NC, VOCAB, WORLD,
            NUM_ROWS, CHUNKS, WIN_F32, USE_PDL, SPIN, TIMED, SLOT64, EARLY,
        ).launch(grid=(nclusters * CL, 1, 1), block=(THREADS, 1, 1), cluster=(CL, 1, 1), stream=stream,
                 use_pdl=bool(USE_PDL))  # fmt: skip

    return draw_launch


_MODULE = [None]


def _launcher():
    if _MODULE[0] is None:
        _MODULE[0] = _kernel_module()
    return _MODULE[0]


class ClusterDraw:
    """One rank's compiled cluster draw step (the geometry of ``dspark_sharded_draw.geometry``)."""

    def __init__(
        self, geo: dict, vocab: int, world: int, chunks: int, num_rows: int, rank_dim: int
    ):
        if rank_dim != RANK_DIM:
            raise ValueError(f"markov rank {rank_dim} != {RANK_DIM}")
        if geo["NC"] < 32 or chunks > 128 or chunks < geo["NC"]:
            raise ValueError(f"{geo['NC']} chunks outside 32..128")
        if world > 32:
            raise ValueError(f"world {world} > 32")
        self.geo = geo
        self.vocab = vocab
        self.world = world
        self.chunks = chunks
        self.num_rows = num_rows
        # EARLY_POLL (module docstring); set before the first call (it is part of the compile key).
        self.early_poll = False

    def supports(self, anchors, temps, seeds, offsets, slots, logits, use_pdl: bool) -> bool:
        """The dtypes the kernel reads (the Triton step's), and compiled already when capturing (no compile inside a
        CUDA-graph capture: the Triton step runs instead)."""
        key = (logits.device.index,) + self.consts(
            logits.dtype == torch.float32, use_pdl, slots.dtype == torch.int64
        )
        return (
            (key in _compiled or not torch.cuda.is_current_stream_capturing())
            and anchors.dtype == torch.int64
            and temps.dtype == torch.float32
            and seeds.dtype == torch.int64
            and offsets.dtype == torch.int64
            and slots.dtype in (torch.int32, torch.int64)
            and logits.dtype in (torch.bfloat16, torch.float32)
        )

    def consts(self, win_f32: bool, use_pdl: bool, slot64: bool) -> tuple:
        g = self.geo
        return (g["WIN_LO"], g["WPAD"], g["PREFIX"], g["C0"], g["N_OWNED"], g["NC"], self.vocab, self.world,
                self.num_rows, self.chunks, int(win_f32), int(use_pdl), SPIN_LIMIT,
                int(STAMPS[0] is not None), int(slot64), int(self.early_poll))  # fmt: skip

    def __call__(self, anchors, ent, ctr, tokens, run_max, run_sum, w1, w2, bias, win, out, temps, seeds, offsets,
                 slots, peer_table, pos: int, num_pos: int, offset_step: int, padding_slot: int, store_bias: bool,
                 use_pdl: bool) -> None:  # fmt: skip
        import cuda.bindings.driver as cuda_driver
        import cutlass
        import cutlass.cute as cute

        consts = self.consts(win.dtype == torch.float32, use_pdl, slots.dtype == torch.int64)
        stream = cuda_driver.CUstream(torch.cuda.current_stream(win.device).cuda_stream)
        ptrs = [cutlass.Int64(t.data_ptr()) for t in (anchors, ent, ctr, tokens, run_max, run_sum, w1, w2, bias, win,
                                                      out, temps, seeds, offsets, slots, peer_table)]  # fmt: skip
        st = STAMPS[0]
        st_addr = 0 if st is None else st.data_ptr() + pos * st.shape[1] * st.shape[2] * 8
        scal = [cutlass.Int32(pos), cutlass.Int32(num_pos), cutlass.Int32(offset_step), cutlass.Int32(padding_slot),
                cutlass.Int32(int(store_bias)), cutlass.Int64(st_addr)]  # fmt: skip
        key = (win.device.index,) + consts
        fn = _compiled.get(key)
        if fn is None:
            with _lock:
                fn = _compiled.get(key)
                if fn is None:
                    fn = _compiled[key] = cute.compile(_launcher(), *ptrs, *scal, *consts, stream)
        fn(*ptrs, *scal, stream)
