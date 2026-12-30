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
"""Inline-PTX helpers of the GLM-5.2 three-kernel MoE head (from the Kimi K3 MoE head kernel's)."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op


def _asm(res, ops, s, c, loc, ip):
    return llvm.inline_asm(res, ops, s, c, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _asm_multi(types, ops, s, c, loc, ip):
    """Inline PTX with several results."""
    r = _asm(llvm.StructType.get_literal(types), ops, s, c, loc, ip)
    return [llvm.extractvalue(t, r, [i], loc=loc, ip=ip) for i, t in enumerate(types)]


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


# ------------------------------------------------------------------------------------------- global memory


@dsl_user_op
def ld_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """A load that an SM's L1 may serve: only for data no kernel writes while this one runs."""
    return Int64(_asm(T.i64(), [_i64(addr, loc, ip)], "ld.global.b64 $0, [$1];", "=l,l", loc, ip))


@dsl_user_op
def ld_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i64(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def ld_x2(addr: Int64, *, loc=None, ip=None):
    """16 bytes as two 8-byte words, by a load that an SM's L1 may serve."""
    r = _asm_multi(
        [T.i64(), T.i64()],
        [_i64(addr, loc, ip)],
        "ld.global.v2.b64 {$0, $1}, [$2];",
        "=l,=l,l",
        loc,
        ip,
    )
    return Int64(r[0]), Int64(r[1])


@dsl_user_op
def ld_x4_evict_first(addr: Int64, *, loc=None, ip=None):
    """32 bytes as four 8-byte words, by a load that an SM's L1 may serve and whose lines leave the L2 first
    (the assembler takes the eviction priority on 32-byte loads only)."""
    r = _asm_multi(
        [T.i64()] * 4,
        [_i64(addr, loc, ip)],
        "ld.global.L2::evict_first.v4.b64 {$0, $1, $2, $3}, [$4];",
        "=l,=l,=l,=l,l",
        loc,
        ip,
    )
    return Int64(r[0]), Int64(r[1]), Int64(r[2]), Int64(r[3])


@dsl_user_op
def ld_vol_x2(addr: Int64, *, loc=None, ip=None):
    """16 bytes as two 8-byte words, by a volatile load: served by L2, and it stays where it is written (a plain
    or cache-global load may be moved ahead of a grid dependency wait or out of a loop)."""
    r = _asm_multi(
        [T.i64(), T.i64()],
        [_i64(addr, loc, ip)],
        "ld.volatile.global.v2.b64 {$0, $1}, [$2];",
        "=l,=l,l",
        loc,
        ip,
    )
    return Int64(r[0]), Int64(r[1])


def _gap_asm(ns, t0: str, t1: str, k: str, e: str, p: str, label: str) -> str:
    """PTX of a pause of at least ``ns`` nanoseconds (an immediate or a 32-bit register) in which the thread
    issues nothing: it sleeps (``nanosleep``, which may return early: the manual allows any duration up to twice
    the request) for what is left until ``%globaltimer`` says ``ns`` have passed. The registers (``t0``, ``t1``
    64-bit, ``k``, ``e`` 32-bit, ``p`` a predicate) and the label are the caller's."""
    return (
        f" mov.u64 {t0}, %globaltimer;\n mov.u32 {k}, {ns};\n{label}:\n nanosleep.u32 {k};\n"
        f" mov.u64 {t1}, %globaltimer;\n sub.u64 {t1}, {t1}, {t0};\n cvt.u32.u64 {e}, {t1};\n"
        f" setp.lt.u32 {p}, {e}, {ns};\n sub.u32 {k}, {ns}, {e};\n @{p} bra {label};\n"
    )


@dsl_user_op
def sleep_ns(ns: Int32, *, loc=None, ip=None) -> None:
    """The thread issues nothing for at least ``ns`` nanoseconds (up to a millisecond; 0: it goes on at once). A
    sleeping warp takes no instruction slots from the other warps of its SM, which a loop on the timer does."""
    _asm(
        None,
        [_i32(ns, loc, ip)],
        "{\n .reg .u64 t0, t1;\n .reg .u32 k, e;\n .reg .pred p;\n setp.eq.s32 p, $0, 0;\n"
        " @p bra Lslpend${:uid};\n"
        + _gap_asm("$0", "t0", "t1", "k", "e", "p", "Lslp${:uid}")
        + "Lslpend${:uid}:\n}",
        "r",
        loc,
        ip,
    )


def make_poll_x2(n: int, upper: bool, vote: bool = False, gap_ns: int = 0):
    """Polls ``n`` 16-byte pairs of 8-byte words with volatile loads (served by L2; a plain or cache-global load
    in a loop is taken for loop-invariant and the loop removed) until none of the 2 n words holds the empty pattern
    0x80000000 in its upper (``upper``) or lower half, and returns the words. Every pair is loaded before any is
    checked, and a round loads them all again; the loop is in the PTX because a loop of the DSL cannot carry the
    two results of a load.

    With ``vote`` the lanes of ``mask`` (the lanes of the warp that call it, all of them and no others) loop
    until none of them has an empty word: a lane that left the loop rounds before the others would run on as a
    group of its own, and every warp-wide instruction behind the loop would cost a switch between the groups.

    ``gap_ns``: behind a round that found a word empty, no load for at least that many nanoseconds (see
    ``sleep_ns``) before the next round."""

    @dsl_user_op
    def poll(addrs, mask=None, *, loc=None, ip=None):
        regs = "".join(f" .reg .b64 a{i}, b{i};\n" for i in range(n))
        loads = "".join(
            f" ld.volatile.global.v2.b64 {{a{i}, b{i}}}, [${2 * n + i}];\n" for i in range(n)
        )
        checks = ""
        for i in range(n):
            for w in ("a", "b"):
                if upper:
                    checks += f" shr.u64 t, {w}{i}, 32;\n cvt.u32.u64 h, t;\n"
                else:
                    checks += f" cvt.u32.u64 h, {w}{i};\n"
                checks += " setp.eq.s32 q, h, -2147483648;\n or.pred p, p, q;\n"
        outs = "".join(
            f" mov.b64 ${2 * i}, a{i};\n mov.b64 ${2 * i + 1}, b{i};\n" for i in range(n)
        )
        s = (
            "{\n"
            + regs
            + " .reg .b64 t;\n .reg .b32 h;\n .reg .pred p, q;\n"
            + (" .reg .u64 g0, g1;\n .reg .u32 gk, ge;\n" if gap_ns else "")
            + "Lpoll${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + (f" vote.sync.any.pred p, p, ${3 * n};\n" if vote else "")
            + (
                " @!p bra Lpolldone${:uid};\n"
                + _gap_asm(gap_ns, "g0", "g1", "gk", "ge", "q", "Lpollgap${:uid}")
                + " bra Lpoll${:uid};\nLpolldone${:uid}:\n"
                if gap_ns
                else " @p bra Lpoll${:uid};\n"
            )
            + outs
            + "}"
        )
        cons = ",".join(["=l"] * (2 * n) + ["l"] * n + (["r"] if vote else []))
        ops = [_i64(a, loc, ip) for a in addrs] + ([_i32(mask, loc, ip)] if vote else [])
        r = _asm_multi([T.i64()] * (2 * n), ops, s, cons, loc, ip)
        return [Int64(v) for v in r]

    return poll


@dsl_user_op
def st_x2(addr: Int64, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 bytes to global memory."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
        "st.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def st_x4(addr: Int64, a: Int64, b: Int64, c: Int64, d: Int64, *, loc=None, ip=None) -> None:
    """32 bytes to global memory."""
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i64(a, loc, ip),
            _i64(b, loc, ip),
            _i64(c, loc, ip),
            _i64(d, loc, ip),
        ],
        "st.global.v4.b64 [$0], {$1, $2, $3, $4};",
        "l,l,l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def prefetch_l2(addr: Int64, *, loc=None, ip=None) -> None:
    """The line of ``addr`` starts its way from memory into the L2."""
    _asm(None, [_i64(addr, loc, ip)], "prefetch.global.L2 [$0];", "l", loc, ip)


@dsl_user_op
def ld_sh_x4(addr: Int32, *, loc=None, ip=None):
    """32 bytes of shared memory that other lanes stored, as four 8-byte words."""
    r = _asm_multi(
        [T.i64()] * 4,
        [_i32(addr, loc, ip)],
        "{\n .reg .b32 q;\n add.s32 q, $4, 16;\n ld.volatile.shared.v2.b64 {$0, $1}, [$4];\n"
        " ld.volatile.shared.v2.b64 {$2, $3}, [q];\n}",
        "=l,=l,=l,=l,r",
        loc,
        ip,
    )
    return [Int64(v) for v in r]


@dsl_user_op
def bar_arrive(bar: int, threads: int, *, loc=None, ip=None) -> None:
    """The warp is counted at barrier ``bar`` (of ``threads`` threads) and continues."""
    _asm(None, [], f"bar.arrive {bar}, {threads};", "", loc, ip)


@dsl_user_op
def bar_wait(bar: int, threads: int, *, loc=None, ip=None) -> None:
    """The warp waits at barrier ``bar`` until ``threads`` threads have arrived, itself included."""
    _asm(None, [], f"bar.sync {bar}, {threads};", "", loc, ip)


def make_poll_x4(n: int):
    """Polls ``n`` 32-byte groups of four 8-byte words with volatile loads (served by L2, as the 16-byte polls
    above) until none of the 4 n words of any lane of the warp holds the empty pattern 0x80000000 in its upper
    half, and returns the words. Every group is loaded before any is checked; a round loads them all again.

    Every lane of the warp must call it. The lanes loop together (a vote): a lane that left the loop rounds
    before the others would run on as a group of its own, and every warp-wide instruction behind the loop (the
    butterflies of a sum) would then cost a switch between the groups, 0.1 us each."""

    @dsl_user_op
    def poll(addrs, *, loc=None, ip=None):
        names = [f"w{i}_{j}" for i in range(n) for j in range(4)]
        regs = " .reg .b64 " + ", ".join(names) + ";\n"
        loads = "".join(
            f" ld.volatile.global.v4.b64 {{w{i}_0, w{i}_1, w{i}_2, w{i}_3}}, [${4 * n + i}];\n"
            for i in range(n)
        )
        checks = "".join(
            f" shr.u64 t, {w}, 32;\n cvt.u32.u64 h, t;\n setp.eq.s32 q, h, -2147483648;\n or.pred p, p, q;\n"
            for w in names
        )
        outs = "".join(f" mov.b64 ${k}, {w};\n" for k, w in enumerate(names))
        s = (
            "{\n" + regs + " .reg .b64 t;\n .reg .b32 h;\n .reg .pred p, q;\n"
            "Lpoll4${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @p bra Lpoll4${:uid};\n"
            + outs
            + "}"
        )
        cons = ",".join(["=l"] * (4 * n) + ["l"] * n)
        r = _asm_multi([T.i64()] * (4 * n), [_i64(a, loc, ip) for a in addrs], s, cons, loc, ip)
        return [Int64(v) for v in r]

    return poll


def make_poll_slots(n: int):
    """Polls ``n`` 32-byte groups of four 8-byte words with system-scope loads (words that other GPUs store
    through a multicast mapping) until no 32-bit half of the 4 n words of any lane of the warp holds the empty
    pattern 0x80000000, and returns the words. Every group is loaded before any is checked; a round loads them all
    again. Every lane of the warp must call it; the lanes loop together (a vote), as in ``make_poll_x4``."""

    @dsl_user_op
    def poll(addrs, *, loc=None, ip=None):
        names = [f"w{i}_{j}" for i in range(n) for j in range(4)]
        regs = " .reg .b64 " + ", ".join(names) + ";\n"
        loads = "".join(
            f" ld.relaxed.sys.global.v4.b64 {{w{i}_0, w{i}_1, w{i}_2, w{i}_3}}, [${4 * n + i}];\n"
            for i in range(n)
        )
        checks = "".join(
            f" cvt.u32.u64 h, {w};\n setp.eq.s32 q, h, -2147483648;\n or.pred p, p, q;\n"
            f" shr.u64 t, {w}, 32;\n cvt.u32.u64 h, t;\n setp.eq.s32 q, h, -2147483648;\n or.pred p, p, q;\n"
            for w in names
        )
        outs = "".join(f" mov.b64 ${k}, {w};\n" for k, w in enumerate(names))
        s = (
            "{\n" + regs + " .reg .b64 t;\n .reg .b32 h;\n .reg .pred p, q;\n"
            "Lpolls${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @p bra Lpolls${:uid};\n"
            + outs
            + "}"
        )
        cons = ",".join(["=l"] * (4 * n) + ["l"] * n)
        r = _asm_multi([T.i64()] * (4 * n), [_i64(a, loc, ip) for a in addrs], s, cons, loc, ip)
        return [Int64(v) for v in r]

    return poll


def make_poll_u32(n: int):
    """Polls ``n`` 32-bit words with system-scope loads (words that other GPUs store through a multicast mapping)
    until none of the n words of any lane of the warp is the empty pattern 0x80000000, and returns them. Every word
    is loaded before any is checked; a round loads them all again. Every lane of the warp must call it; the lanes
    loop together (a vote)."""

    @dsl_user_op
    def poll(addrs, *, loc=None, ip=None):
        regs = " .reg .b32 " + ", ".join(f"v{i}" for i in range(n)) + ";\n"
        loads = "".join(f" ld.relaxed.sys.global.b32 v{i}, [${n + i}];\n" for i in range(n))
        checks = "".join(
            f" setp.eq.s32 q, v{i}, -2147483648;\n or.pred p, p, q;\n" for i in range(n)
        )
        outs = "".join(f" mov.b32 ${i}, v{i};\n" for i in range(n))
        s = (
            "{\n" + regs + " .reg .b32 h;\n .reg .pred p, q;\n"
            "Lpollw${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @p bra Lpollw${:uid};\n"
            + outs
            + "}"
        )
        cons = ",".join(["=r"] * n + ["l"] * n)
        r = _asm_multi([T.i32()] * n, [_i64(a, loc, ip) for a in addrs], s, cons, loc, ip)
        return [Int32(v) for v in r]

    return poll


def make_poll_tag(n: int):
    """Polls ``n`` 8-byte words with volatile loads until the upper half of each of the n words of every lane of
    the warp equals ``tag``, and returns the words. Every lane of the warp must call it; the lanes loop together."""

    @dsl_user_op
    def poll(addrs, tag, *, loc=None, ip=None):
        regs = " .reg .b64 " + ", ".join(f"v{i}" for i in range(n)) + ";\n"
        loads = "".join(f" ld.volatile.global.b64 v{i}, [${n + i}];\n" for i in range(n))
        checks = "".join(
            f" shr.u64 t, v{i}, 32;\n cvt.u32.u64 h, t;\n setp.ne.s32 q, h, ${2 * n};\n or.pred p, p, q;\n"
            for i in range(n)
        )
        outs = "".join(f" mov.b64 ${i}, v{i};\n" for i in range(n))
        s = (
            "{\n" + regs + " .reg .b64 t;\n .reg .b32 h;\n .reg .pred p, q;\n"
            "Lpollt${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @p bra Lpollt${:uid};\n"
            + outs
            + "}"
        )
        cons = ",".join(["=l"] * n + ["l"] * n + ["r"])
        ops = [_i64(a, loc, ip) for a in addrs] + [_i32(tag, loc, ip)]
        r = _asm_multi([T.i64()] * n, ops, s, cons, loc, ip)
        return [Int64(v) for v in r]

    return poll


@dsl_user_op
def st_sh_x2(addr: Int32, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 bytes to shared memory."""
    _asm(
        None,
        [_i32(addr, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
        "st.shared.v2.b64 [$0], {$1, $2};",
        "r,l,l",
        loc,
        ip,
    )


@dsl_user_op
def ld_sys_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.relaxed.sys.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def st_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_i64(addr, loc, ip), _i64(v, loc, ip)], "st.global.b64 [$0], $1;", "l,l", loc, ip)


@dsl_user_op
def st_release_gpu_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(v, loc, ip)],
        "st.release.gpu.global.b64 [$0], $1;",
        "l,l",
        loc,
        ip,
    )


@dsl_user_op
def st_u32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)], "st.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_relaxed_gpu_u32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_release_gpu_u32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.release.gpu.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_u16(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "{\n .reg .b16 h;\n cvt.u16.u32 h, $1;\n st.global.b16 [$0], h;\n}",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_u8(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "{\n .reg .b16 h;\n cvt.u16.u32 h, $1;\n st.global.b8 [$0], h;\n}",
        "l,r",
        loc,
        ip,
    )


# ------------------------------------------------------------------------------------------- shared memory


# ------------------------------------------------------------------------------------------- tensor cores


@dsl_user_op
def tmem_alloc(smem_addr: Int32, cols: Int32, *, loc=None, ip=None) -> None:
    """Allocate ``cols`` tensor-memory columns; the address lands in shared memory. One whole warp executes it."""
    _asm(
        None,
        [_i32(smem_addr, loc, ip), _i32(cols, loc, ip)],
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], $1;\n"
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def tmem_dealloc(taddr: Int32, cols: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(taddr, loc, ip), _i32(cols, loc, ip)],
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def mma_bf16(
    taddr: Int32,
    a_desc: Int64,
    b_desc: Int64,
    idesc: Int32,
    accumulate: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """D[taddr] (+)= A * B with BF16 operands in shared memory; one thread issues it."""
    _asm(
        None,
        [
            _i32(taddr, loc, ip),
            _i64(a_desc, loc, ip),
            _i64(b_desc, loc, ip),
            _i32(idesc, loc, ip),
            _i32(accumulate, loc, ip),
        ],
        "{\n .reg .pred p;\n setp.ne.b32 p, $4, 0;\n"
        " tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, p;\n}",
        "r,l,l,r,r",
        loc,
        ip,
    )


def make_tmem_ld(n: int):
    """A warp-wide tensor-memory load: lane ``i`` gets ``n`` consecutive columns of row ``i`` of the warp's quarter."""

    @dsl_user_op
    def ld(taddr: Int32, *, loc=None, ip=None):
        outs = ", ".join(f"${i}" for i in range(n))
        s = f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{outs}}}, [${n}];\ntcgen05.wait::ld.sync.aligned;"
        cons = ",".join(["=r"] * n + ["r"])
        if n == 1:
            return [Int32(_asm(T.i32(), [_i32(taddr, loc, ip)], s, cons, loc, ip))]
        return [
            Int32(v) for v in _asm_multi([T.i32()] * n, [_i32(taddr, loc, ip)], s, cons, loc, ip)
        ]

    return ld


@dsl_user_op
def tc_fence_before(*, loc=None, ip=None) -> None:
    """Orders this thread's tensor-memory accesses before a thread synchronization that follows."""
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "", loc, ip)


@dsl_user_op
def tc_fence_after(*, loc=None, ip=None) -> None:
    """Orders this thread's tensor-memory accesses after a thread synchronization that precedes."""
    _asm(None, [], "tcgen05.fence::after_thread_sync;", "", loc, ip)


def smem_desc(addr: Int32, lbo: int, sbo: int) -> Int64:
    """Shared-memory operand descriptor of an unswizzled K-major matrix: core matrices of 8 rows by 16 bytes,
    ``lbo`` bytes apart along K and ``sbo`` bytes apart along M or N."""
    return (Int64(addr >> 4) & Int64(0x3FFF)) | Int64(
        ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46)
    )


def instr_desc(m: int, n: int) -> int:
    """Instruction descriptor: BF16 x BF16 -> FP32, both operands K-major, ``m`` by ``n`` outputs."""
    return (1 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


# ------------------------------------------------------------------------------------------- scalar helpers


@dsl_user_op
def bf16_bits(v: Float32, *, loc=None, ip=None) -> Int32:
    """``v`` rounded to nearest even BF16, as its 16 bits."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(v, loc, ip)],
            "{\n .reg .b16 h;\n cvt.rn.bf16.f32 h, $1;\n cvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip))


@dsl_user_op
def bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    """Returns once this thread's earlier stores are visible to every thread of the GPU."""
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def atom_sh_add_u32(addr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
    """Atomic add to a word of the CTA's shared memory; returns the old value."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(v, loc, ip)],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def topk_weight_bits(s: Float32, total: Float32, scale_bits: Int64, *, loc=None, ip=None) -> Int32:
    """BF16 bits of ``double(s) * scale / (double(total) + 1e-20)``, rounded once from FP64, which is how the
    top-k kernel this one replaces computes an expert's weight. ``scale_bits`` are the bits of the FP64 scale;
    0d3BC79CA10C924223 is 1e-20."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(s, loc, ip), _f32(total, loc, ip), _i64(scale_bits, loc, ip)],
            "{\n .reg .f64 a, b, c;\n .reg .b16 h;\n cvt.f64.f32 a, $1;\n mov.b64 c, $3;\n"
            " mul.rn.f64 a, a, c;\n cvt.f64.f32 b, $2;\n add.rn.f64 b, b, 0d3BC79CA10C924223;\n"
            " div.rn.f64 a, a, b;\n cvt.rn.bf16.f64 h, a;\n cvt.u32.u16 $0, h;\n}",
            "=r,f,f,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def topk_weight_bits32(s: Float32, total: Float32, scale: Float32, *, loc=None, ip=None) -> Int32:
    """The BF16 bits that ``topk_weight_bits`` returns for ``s``, ``total`` and an FP64 scale of which ``scale``
    is the nearest FP32, computed in FP32; -1 where FP32 cannot tell them. For ``total`` of at least 2^-13 (1e-20
    then does not change the FP64 sum; the caller checks it) the FP64 quotient is within 2^-51 of the exact
    ``s * scale / total``. The FP32 quotient of the FP32 product with the FP32 scale is within 3 * 2^-24 of it
    (three roundings), less than 3.01 of its last places, so both round to the same BF16 unless the FP32 quotient
    is within five last places of the middle between two BF16 (bits 0-15 of it within 5 of 0x8000): -1 then, and
    where the product or the quotient is not a normal number (zero, subnormal, infinite, NaN). ``s`` = 0 gives
    the zero of the product's sign in either arithmetic."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(s, loc, ip), _f32(total, loc, ip), _f32(scale, loc, ip)],
            "{\n .reg .f32 p, q;\n .reg .b32 u, d, e, r, k;\n .reg .pred z, bad, t;\n"
            " mul.rn.f32 p, $1, $3;\n div.rn.f32 q, p, $2;\n mov.b32 u, q;\n"
            " and.b32 d, u, 65535;\n sub.s32 d, d, 32768;\n abs.s32 d, d;\n setp.le.s32 bad, d, 5;\n"
            " shr.u32 e, u, 23;\n and.b32 e, e, 255;\n setp.eq.s32 t, e, 0;\n or.pred bad, bad, t;\n"
            " setp.eq.s32 t, e, 255;\n or.pred bad, bad, t;\n"
            " mov.b32 e, p;\n shr.u32 e, e, 23;\n and.b32 e, e, 255;\n setp.eq.s32 t, e, 0;\n"
            " or.pred bad, bad, t;\n setp.eq.s32 t, e, 255;\n or.pred bad, bad, t;\n"
            " add.u32 r, u, 32768;\n shr.u32 r, r, 16;\n shr.u32 k, u, 16;\n"
            " setp.eq.f32 z, $1, 0f00000000;\n selp.b32 r, k, r, z;\n"
            " not.pred t, z;\n and.pred bad, bad, t;\n selp.b32 $0, -1, r, bad;\n}",
            "=r,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def weight_bits_f32(s: Float32, total: Float32, scale: Float32, *, loc=None, ip=None) -> Int32:
    """BF16 bits of ``(s * scale) / total`` in FP32, each operation rounded to nearest: an expert's routing
    weight as the staircase's fused router computes it (``sigmoidScore * routeScale / sum``)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(s, loc, ip), _f32(total, loc, ip), _f32(scale, loc, ip)],
            "{\n .reg .f32 p;\n .reg .b16 h;\n mul.rn.f32 p, $1, $3;\n div.rn.f32 p, p, $2;\n"
            " cvt.rn.bf16.f32 h, p;\n cvt.u32.u16 $0, h;\n}",
            "=r,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def swiglu_bf16(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    """BF16 bits of ``a * sigmoid(a) * (b + 0)`` in the FP32 operations of the staircase's Triton
    ``silu_and_mul`` kernel: ``sigmoid(a) = 1 / (1 + exp(-a))`` with ``exp(v) = ex2.approx(v * log2(e))`` and the
    quotient by ``div.full``, then ``(a * sigmoid) * (b + 0)``, each product and sum rounded to nearest."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "{\n .reg .f32 m, e, s, q, r, u;\n .reg .b16 h;\n"
            " neg.f32 m, $1;\n mul.rn.f32 m, m, 0f3FB8AA3B;\n ex2.approx.f32 e, m;\n"
            " add.rn.f32 s, e, 0f3F800000;\n div.full.f32 q, 0f3F800000, s;\n mul.rn.f32 r, $1, q;\n"
            " add.rn.f32 u, $2, 0f00000000;\n mul.rn.f32 r, r, u;\n"
            " cvt.rn.bf16.f32 h, r;\n cvt.u32.u16 $0, h;\n}",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def rcp_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def e8m0_up(x: Float32, *, loc=None, ip=None) -> Int32:
    """The UE8M0 byte of the smallest power of two that is not below ``x`` (saturating)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(x, loc, ip)],
            "{\n .reg .b16 h;\n .reg .f32 z;\n mov.f32 z, 0f00000000;\n"
            " cvt.rp.satfinite.ue8m0x2.f32 h, z, $1;\n cvt.u32.u16 $0, h;\n and.b32 $0, $0, 255;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def e4m3x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """Two FP32 as E4M3 (round to nearest, saturating), ``lo`` in the low byte."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(lo, loc, ip), _f32(hi, loc, ip)],
            "{\n .reg .b16 h;\n cvt.rn.satfinite.e4m3x2.f32 h, $2, $1;\n cvt.u32.u16 $0, h;\n}",
            "=r,f,f",
            loc,
            ip,
        )
    )


# NVFP4, in the FP32 operations of ``fp4_quantize`` (``cvt_warp_fp16_to_fp4``): a group of 16 elements has the
# E4M3 scale ``sf = e4m3(gsf * (amax * rcp(6)))`` and the E2M1 codes ``e2m1(x * rcp(f32(sf) * rcp(gsf)))``, with
# ``rcp`` the approximate reciprocal (``rcp_approx``) and every product rounded to nearest.


@dsl_user_op
def max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(), [_f32(a, loc, ip), _f32(b, loc, ip)], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip
        )
    )


@dsl_user_op
def abs_max_f32(vals, *, loc=None, ip=None) -> Float32:
    """The largest magnitude of ``vals`` (a power of two of them). A NaN is passed over, as ``max.f32`` does, so
    the order of the comparisons does not show in the result."""
    n = len(vals)
    assert n > 1 and n & (n - 1) == 0
    body = "".join(f" abs.f32 t{i}, ${i + 1};\n" for i in range(n))
    step = n // 2
    while step:
        body += "".join(f" max.f32 t{i}, t{i}, t{i + step};\n" for i in range(step))
        step //= 2
    return Float32(
        _asm(
            T.f32(),
            [_f32(v, loc, ip) for v in vals],
            "{\n .reg .f32 "
            + ", ".join(f"t{i}" for i in range(n))
            + ";\n"
            + body
            + " mov.f32 $0, t0;\n}",
            "=f," + ",".join(["f"] * n),
            loc,
            ip,
        )
    )


@dsl_user_op
def nvfp4_scale(amax: Float32, gsf: Float32, rgsf: Float32, rcp6: Float32, *, loc=None, ip=None):
    """The E4M3 scale byte of a group whose largest magnitude is ``amax`` and the factor that takes its elements
    to their E2M1 values: ``sf = e4m3(gsf * (amax * rcp6))`` (round to nearest, saturating) and
    ``rcp(f32(sf) * rgsf)``, 0 for a group of zeros. ``rgsf`` = rcp(gsf), ``rcp6`` = rcp(6.0)."""
    r = _asm_multi(
        [T.i32(), T.f32()],
        [_f32(amax, loc, ip), _f32(gsf, loc, ip), _f32(rgsf, loc, ip), _f32(rcp6, loc, ip)],
        "{\n .reg .f32 s, f, z;\n .reg .b16 h, l16, h16;\n .reg .b32 hw;\n .reg .pred p;\n"
        " mul.rn.f32 s, $2, $5;\n mul.rn.f32 s, $3, s;\n mov.f32 z, 0f00000000;\n"
        " cvt.rn.satfinite.e4m3x2.f32 h, z, s;\n cvt.rn.f16x2.e4m3x2 hw, h;\n mov.b32 {l16, h16}, hw;\n"
        " cvt.f32.f16 f, l16;\n mul.rn.f32 f, f, $4;\n rcp.approx.ftz.f32 f, f;\n"
        " setp.eq.f32 p, $2, 0f00000000;\n selp.f32 $1, 0f00000000, f, p;\n"
        " cvt.u32.u16 $0, h;\n and.b32 $0, $0, 255;\n}",
        "=r,=f,f,f,f,f",
        loc,
        ip,
    )
    return Int32(r[0]), Float32(r[1])


@dsl_user_op
def e2m1x8(vals, scale: Float32, *, loc=None, ip=None) -> Int32:
    """Eight FP32 times ``scale`` as E2M1 (round to nearest, saturating), four bits each, the first lowest."""
    assert len(vals) == 8
    body = "".join(f" mul.rn.f32 t{i}, ${i + 1}, $9;\n" for i in range(8))
    body += "".join(
        f" cvt.rn.satfinite.e2m1x2.f32 b{j}, t{2 * j + 1}, t{2 * j};\n" for j in range(4)
    )
    return Int32(
        _asm(
            T.i32(),
            [_f32(v, loc, ip) for v in vals] + [_f32(scale, loc, ip)],
            "{\n .reg .f32 t0, t1, t2, t3, t4, t5, t6, t7;\n .reg .b8 b0, b1, b2, b3;\n"
            + body
            + " mov.b32 $0, {b0, b1, b2, b3};\n}",
            "=r," + ",".join(["f"] * 9),
            loc,
            ip,
        )
    )


# ------------------------------------------------------------------------------------------- warp-wide


@dsl_user_op
def bfly_i32(v: Int32, off: int, *, loc=None, ip=None) -> Int32:
    """The value of lane ``lane ^ off``. As an instruction with side effects the compiler neither moves it into a
    lane-dependent branch nor copies it into the arms of one: a shuffle that only part of a warp executes waits
    for the other lanes forever."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip)],
            f"shfl.sync.bfly.b32 $0, $1, {off}, 31, -1;",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def bfly_f32(v: Float32, off: int, *, loc=None, ip=None) -> Float32:
    s = (
        "{\n .reg .b32 a, b;\n mov.b32 a, $1;\n"
        + f" shfl.sync.bfly.b32 b, a, {off}, 31, -1;\n"
        + " mov.b32 $0, b;\n}"
    )
    return Float32(_asm(T.f32(), [_f32(v, loc, ip)], s, "=f,f", loc, ip))


@dsl_user_op
def warp_sync(*, loc=None, ip=None) -> None:
    """The warp continues together. A barrier (bar.sync) counts whole warps, so behind a section that only some
    lanes execute and that loops or waits, the other lanes can pass a barrier without them; this holds them."""
    _asm(None, [], "bar.warp.sync -1;", "", loc, ip)


# (from the tail package, for the post-attention hop in the host CTAs)
@dsl_user_op
def ld_sys_v4u64(addr: Int64, *, loc=None, ip=None):
    """32 bytes (aligned) as four 64-bit words, by one load served by L2."""
    vals = _asm_multi(
        [T.i64()] * 4,
        [_i64(addr, loc, ip)],
        "ld.relaxed.sys.global.v4.b64 {$0, $1, $2, $3}, [$4];",
        "=l,=l,=l,=l,l",
        loc,
        ip,
    )
    return [Int64(v) for v in vals]


@dsl_user_op
def st_v2u64(addr: Int64, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 aligned bytes of global memory (or of a multicast mapping) in one store."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
        "st.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def bf16x2_bits(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """``lo`` and ``hi`` rounded to nearest even BF16, packed as (hi << 16) | lo."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(lo, loc, ip), _f32(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def add_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """a + b rounded once, never contracted with a product into an FMA."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """a * b rounded once, never contracted with an addition into an FMA."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    """1 / sqrt(x) in one instruction (as rsqrtf: within two FP32 steps)."""
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))
