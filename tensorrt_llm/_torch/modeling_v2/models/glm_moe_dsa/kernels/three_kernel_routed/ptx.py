# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inline-PTX helpers of the GLM-5.2 small-batch NVFP4 routed-MoE kernel."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op


def _asm(res, ops, s, c, loc, ip):
    return llvm.inline_asm(res, ops, s, c, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


# ---------------------------------------------------------------------------------------- loads
@dsl_user_op
def ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b64 $0, [$1];",
            "=l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_x4(addr: Int64, *, loc=None, ip=None):
    """32 bytes as four 8-byte words in one load served by the L2 (``addr`` 32-byte aligned)."""
    res = _asm(
        llvm.StructType.get_literal([T.i64()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.gpu.global.v4.b64 {$0, $1, $2, $3}, [$4];",
        "=l,=l,=l,=l,l",
        loc,
        ip,
    )
    return [Int64(llvm.extractvalue(T.i64(), res, [i], loc=loc, ip=ip)) for i in range(4)]


def _gap_asm(ns: int, t0: str, t1: str, k: str, p: str, label: str) -> str:
    """PTX of a pause of at least ``ns`` nanoseconds without a memory access: the thread sleeps
    (``nanosleep``, which may return early: the manual allows any duration up to twice the
    request) for what is left until ``%globaltimer`` says ``ns`` have passed. The registers
    (``t0``, ``t1`` 64-bit, ``k`` 32-bit, ``p`` a predicate) and the label are the caller's."""
    return (
        f" mov.u64 {t0}, %globaltimer;\n mov.u32 {k}, {ns};\n{label}:\n nanosleep.u32 {k};\n"
        f" mov.u64 {t1}, %globaltimer;\n sub.u64 {t1}, {t1}, {t0};\n"
        f" setp.lt.u64 {p}, {t1}, {ns};\n cvt.u32.u64 {k}, {t1};\n sub.u32 {k}, {ns}, {k};\n"
        f" @{p} bra {label};\n"
    )


def make_poll_gap(ns: int):
    """``gap(again)``: where ``again`` is not zero (a round of a poll found a word missing and
    another round follows) the thread issues no memory access for at least ``ns`` nanoseconds
    (see ``_gap_asm``; to the timer's step, 32 ns on sm_100). A warp that sleeps takes no
    instruction slots from the other warps of its SM, which a loop on the timer alone does."""

    @dsl_user_op
    def gap(again: Int32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int32(again).ir_value(loc=loc, ip=ip)],
            "{\n .reg .u64 t0, t1;\n .reg .u32 k;\n .reg .pred p;\n setp.eq.s32 p, $0, 0;\n"
            " @p bra Lgapend${:uid};\n"
            + _gap_asm(ns, "t0", "t1", "k", "p", "Lgap${:uid}")
            + "Lgapend${:uid}:\n}",
            "r",
            loc,
            ip,
        )

    return gap


def make_poll_tag_x2(n: int, gap_ns: int = 0):
    """Polls ``n`` 16-byte pairs of 8-byte words (``addrs``, 16-byte aligned) until bits 40-63 of
    every one of the 2 n words hold ``tag`` in every lane of the warp, and returns the words
    (pair i as words 2 i and 2 i + 1). Every lane of the warp calls it. Every pair is loaded
    before any word is checked, and a round loads them all again; the lanes leave together.
    The loop is in the PTX: the words a loop of the DSL carries would go through local memory,
    and its loads would follow each other. ``gap_ns``: the pause between two rounds (see
    ``make_poll_gap``)."""

    @dsl_user_op
    def poll(addrs, tag: Int32, *, loc=None, ip=None):
        assert len(addrs) == n
        regs = "".join(f" .reg .b64 a{i}, b{i};\n" for i in range(n))
        loads = "".join(
            f" ld.relaxed.gpu.global.v2.b64 {{a{i}, b{i}}}, [${2 * n + i}];\n" for i in range(n)
        )
        checks = "".join(
            f" shr.u64 t, {w}{i}, 40;\n cvt.u32.u64 h, t;\n setp.ne.u32 q, h, ${3 * n};\n"
            " or.pred p, p, q;\n"
            for i in range(n)
            for w in ("a", "b")
        )
        outs = "".join(
            f" mov.b64 ${2 * i}, a{i};\n mov.b64 ${2 * i + 1}, b{i};\n" for i in range(n)
        )
        res = _asm(
            llvm.StructType.get_literal([T.i64()] * (2 * n)),
            [Int64(a).ir_value(loc=loc, ip=ip) for a in addrs]
            + [Int32(tag).ir_value(loc=loc, ip=ip)],
            "{\n"
            + regs
            + " .reg .b64 t;\n .reg .b32 h;\n .reg .pred p, q;\n"
            + (" .reg .u64 g0, g1;\n .reg .u32 gk;\n" if gap_ns else "")
            + "Lpolltag${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + (
                " @!p bra Lpolldone${:uid};\n"
                + _gap_asm(gap_ns, "g0", "g1", "gk", "q", "Lpollgap${:uid}")
                + " bra Lpolltag${:uid};\nLpolldone${:uid}:\n"
                if gap_ns
                else " @p bra Lpolltag${:uid};\n"
            )
            + outs
            + "}",
            ",".join(["=l"] * (2 * n) + ["l"] * n + ["r"]),
            loc,
            ip,
        )
        return [Int64(llvm.extractvalue(T.i64(), res, [i], loc=loc, ip=ip)) for i in range(2 * n)]

    return poll


def make_try_tag_x2(n: int, gap_ns: int = 0):
    """As ``make_poll_tag_x2`` (``n`` pairs, their words returned), but it can give up, and
    between two rounds it waits on one pair. A round loads the ``n`` pairs; where a word of a
    lane does not hold ``tag`` the warp reads the 32-bit word at the shared address ``stop``
    (not zero: the poll ends), pauses, and rounds on the pair at ``hint`` alone, in the same
    way, until both of its words hold the tag; then the ``n`` pairs again. ``skip`` not zero:
    no load at all, the poll has given up. Returns the 2 n words and one more word: 0 where
    every word held the tag, 1 where the poll gave up (the words are then not to be used).
    The lanes leave together, with the same last word.
    ``gap_ns``: the pause behind a round that found a word missing (see ``make_poll_gap``)."""

    @dsl_user_op
    def poll(addrs, hint: Int64, tag: Int32, stop: Int32, skip: Int32, *, loc=None, ip=None):
        assert len(addrs) == n
        regs = "".join(f" .reg .b64 a{i}, b{i};\n" for i in range(n))
        zeros = "".join(f" mov.b64 a{i}, 0;\n mov.b64 b{i}, 0;\n" for i in range(n))
        loads = "".join(
            f" ld.relaxed.gpu.global.v2.b64 {{a{i}, b{i}}}, [${2 * n + 1 + i}];\n" for i in range(n)
        )
        tag_op = f"${3 * n + 2}"
        checks = "".join(
            f" shr.u64 t, {w}{i}, 40;\n cvt.u32.u64 h, t;\n setp.ne.u32 q, h, {tag_op};\n"
            " or.pred p, p, q;\n"
            for i in range(n)
            for w in ("a", "b")
        )
        outs = "".join(
            f" mov.b64 ${2 * i}, a{i};\n mov.b64 ${2 * i + 1}, b{i};\n" for i in range(n)
        )
        res = _asm(
            llvm.StructType.get_literal([T.i64()] * (2 * n) + [T.i32()]),
            [Int64(a).ir_value(loc=loc, ip=ip) for a in addrs]
            + [
                Int64(hint).ir_value(loc=loc, ip=ip),
                Int32(tag).ir_value(loc=loc, ip=ip),
                Int32(stop).ir_value(loc=loc, ip=ip),
                Int32(skip).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            + regs
            + " .reg .b64 t, ha, hb;\n .reg .b32 h, g;\n .reg .pred p, q;\n"
            + (" .reg .u64 g0, g1;\n .reg .u32 gk;\n" if gap_ns else "")
            + zeros
            + f" setp.ne.b32 q, ${3 * n + 4}, 0;\n vote.sync.any.pred q, q, 0xffffffff;\n"
            + " @q bra Ltrymiss${:uid};\n"
            + "Ltryfull${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @!p bra Ltryok${:uid};\n"
            + "Ltryhint${:uid}:\n"
            + f" ld.shared.b32 g, [${3 * n + 3}];\n setp.ne.b32 q, g, 0;\n"
            + " vote.sync.any.pred q, q, 0xffffffff;\n @q bra Ltrymiss${:uid};\n"
            + (_gap_asm(gap_ns, "g0", "g1", "gk", "q", "Ltrygap${:uid}") if gap_ns else "")
            + f" ld.relaxed.gpu.global.v2.b64 {{ha, hb}}, [${3 * n + 1}];\n"
            + f" shr.u64 t, ha, 40;\n cvt.u32.u64 h, t;\n setp.ne.u32 p, h, {tag_op};\n"
            + f" shr.u64 t, hb, 40;\n cvt.u32.u64 h, t;\n setp.ne.u32 q, h, {tag_op};\n"
            + " or.pred p, p, q;\n vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @p bra Ltryhint${:uid};\n"
            + " bra Ltryfull${:uid};\n"
            + "Ltrymiss${:uid}:\n"
            + f" mov.b32 ${2 * n}, 1;\n bra Ltryout${{:uid}};\n"
            + "Ltryok${:uid}:\n"
            + f" mov.b32 ${2 * n}, 0;\n"
            + "Ltryout${:uid}:\n"
            + outs
            + "}",
            ",".join(["=l"] * (2 * n) + ["=r"] + ["l"] * n + ["l", "r", "r", "r"]),
            loc,
            ip,
        )
        words = [Int64(llvm.extractvalue(T.i64(), res, [i], loc=loc, ip=ip)) for i in range(2 * n)]
        return words + [Int32(llvm.extractvalue(T.i32(), res, [2 * n], loc=loc, ip=ip))]

    return poll


@dsl_user_op
def ld_relaxed_gpu_bf16_as_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n .reg .b16 h;\n ld.relaxed.gpu.global.b16 h, [$1];\n cvt.f32.bf16 $0, h;\n}",
            "=f,l",
            loc,
            ip,
        )
    )


# --------------------------------------------------------------------------------------- stores
@dsl_user_op
def st_global_u8(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "{\n .reg .b16 h;\n cvt.u16.u32 h, $1;\n st.global.b8 [$0], h;\n}",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_u32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_relaxed_gpu_u32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v).ir_value(loc=loc, ip=ip)],
        "st.global.b64 [$0], $1;",
        "l,l",
        loc,
        ip,
    )


@dsl_user_op
def st_global_x2(addr: Int64, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 bytes as two 8-byte words in one store (``addr`` 16-byte aligned)."""
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int64(a).ir_value(loc=loc, ip=ip),
            Int64(b).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def st_global_x4(addr: Int64, a: Int64, b: Int64, c: Int64, d: Int64, *, loc=None, ip=None) -> None:
    """32 bytes as four 8-byte words in one store (``addr`` 32-byte aligned)."""
    _asm(
        None,
        [Int64(v).ir_value(loc=loc, ip=ip) for v in (addr, a, b, c, d)],
        "st.global.v4.b64 [$0], {$1, $2, $3, $4};",
        "l,l,l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def red_global_add_f32(addr: Int64, v: Float32, *, loc=None, ip=None) -> None:
    """``*addr += v`` in the L2 (relaxed, GPU scope), without a result."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "red.global.add.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
    )


@dsl_user_op
def st_global_f32(addr: Int64, v: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
    )


@dsl_user_op
def st_shared_u64(addr: Int32, v: Int64, *, loc=None, ip=None) -> None:
    """8 bytes to this CTA's shared memory at a raw shared address (a swizzled operand's bytes:
    at their swizzled address)."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int64(v).ir_value(loc=loc, ip=ip)],
        "st.shared.b64 [$0], $1;",
        "r,l",
        loc,
        ip,
    )


@dsl_user_op
def st_shared_x2(addr: Int32, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 bytes as two 8-byte words in one store to this CTA's shared memory at a raw shared
    address (16-byte aligned)."""
    _asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Int64(a).ir_value(loc=loc, ip=ip),
            Int64(b).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.b64 [$0], {$1, $2};",
        "r,l,l",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_x2(addr: Int32, *, loc=None, ip=None):
    """16 bytes as two 8-byte words in one load from this CTA's shared memory at a raw shared
    address (16-byte aligned)."""
    res = _asm(
        llvm.StructType.get_literal([T.i64()] * 2),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.b64 {$0, $1}, [$2];",
        "=l,=l,r",
        loc,
        ip,
    )
    return [Int64(llvm.extractvalue(T.i64(), res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def st_relaxed_gpu_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b64 [$0], $1;",
        "l,l",
        loc,
        ip,
    )


# ------------------------------------------------------------------------------ bits and formats
@dsl_user_op
def f32_as_i32(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [Float32(x).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f", loc, ip)
    )


@dsl_user_op
def i32_as_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [Int32(x).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc, ip)
    )


@dsl_user_op
def f32_to_bf16_bits(v: Float32, *, loc=None, ip=None) -> Int32:
    """Round-to-nearest-even BF16 of v, as its 16 bits in the low half of an Int32."""
    return Int32(
        _asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n .reg .b16 h;\n cvt.rn.bf16.f32 h, $1;\n cvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def cvt_e2m1x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """Two f32 to E2M1 (round to nearest even, saturating), one byte: ``lo`` in bits 0-3 and
    ``hi`` in bits 4-7, the order of two consecutive NVFP4 elements in a packed byte."""
    return Int32(
        _asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "{\n .reg .b8 h;\n cvt.rn.satfinite.e2m1x2.f32 h, $2, $1;\n cvt.u32.u8 $0, h;\n}",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def cvt_e4m3(v: Float32, *, loc=None, ip=None) -> Int32:
    """One f32 to its E4M3 byte (round to nearest even, saturating), in bits 0-7."""
    return Int32(
        _asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n .reg .b16 h;\n .reg .b32 w;\n cvt.rn.satfinite.e4m3x2.f32 h, $1, $1;\n"
            " cvt.u32.u16 w, h;\n and.b32 $0, w, 255;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def e4m3_to_f32(b: Int32, *, loc=None, ip=None) -> Float32:
    """The value of the E4M3 byte in bits 0-7 of ``b`` (exact)."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(b).ir_value(loc=loc, ip=ip)],
            "{\n .reg .b16 h;\n .reg .b16 l;\n .reg .b32 w;\n cvt.u16.u32 h, $1;\n"
            " cvt.rn.f16x2.e4m3x2 w, h;\n cvt.u16.u32 l, w;\n cvt.f32.f16 $0, l;\n}",
            "=f,r",
            loc,
            ip,
        )
    )


# ------------------------------------------------------------------------------------ arithmetic
@dsl_user_op
def tanh_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def rcp_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """The smaller of a and b; the other operand when one of them is NaN."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "min.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


# ------------------------------------------------------------------------------------- cluster
@dsl_user_op
def cp_bulk_to_peer(
    dst: Int32, src: Int32, nbytes: Int32, bar: Int32, peer: Int32, *, loc=None, ip=None
) -> None:
    """One bulk copy of ``nbytes`` (a multiple of 16) from this CTA's shared memory at ``src`` to
    CTA ``peer`` of the cluster, at that CTA's shared-memory address ``dst`` (both 16-byte
    aligned); the bytes complete as transactions of that CTA's mbarrier at ``bar``. What the
    copy reads must have been made visible to it (fence.proxy.async.shared::cta)."""
    _asm(
        None,
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            Int32(src).ir_value(loc=loc, ip=ip),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            Int32(bar).ir_value(loc=loc, ip=ip),
            Int32(peer).ir_value(loc=loc, ip=ip),
        ],
        "{\n .reg .b32 d;\n .reg .b32 b;\n mapa.shared::cluster.u32 d, $0, $4;\n"
        " mapa.shared::cluster.u32 b, $3, $4;\n"
        " cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
        " [d], [$1], $2, [b];\n}",
        "r,r,r,r,r",
        loc,
        ip,
    )


# ----------------------------------------------------------------------------------------- other
@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))


@dsl_user_op
def smid(*, loc=None, ip=None) -> Int32:
    """The id of the SM this thread runs on."""
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc, ip))


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def prefetch_l2(addr: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)], "prefetch.global.L2 [$0];", "l", loc, ip)


@dsl_user_op
def prefetch_l2_bulk(addr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    """Bulk L2 prefetch of ``nbytes`` (multiple of 16) contiguous bytes."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc,
        ip,
    )
