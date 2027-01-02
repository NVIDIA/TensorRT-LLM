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
"""Inline-PTX helpers of the hop-routing head (``hop_route.py``): Lamport transport polling and
protocol state, cluster hand-overs through distributed shared memory, warp-level BF16 router MMA,
and NVFP4 activation quantization."""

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


# ------------------------------------------------------------------------------------------- transport & global memory


@dsl_user_op
def ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i64(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def ld_vol_v4(addr: Int64, *, loc=None, ip=None):
    """16 bytes as four 32-bit words, by a volatile load (served by L2)."""
    r = _asm_multi(
        [T.i32()] * 4,
        [_i64(addr, loc, ip)],
        "ld.volatile.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return [Int32(v) for v in r]


def make_poll_ranks(n: int):
    """Polls ``n`` 16-byte words with volatile loads until none of their 32-bit words holds
    0x80000000 (the transport's sentinel), and returns the 4 n words. Every word is loaded before
    any is checked; a round loads them all again. The lanes of the warp loop together (a vote),
    so the warp leaves the loop as one group. Every lane of the warp must call it."""

    @dsl_user_op
    def poll(addrs, *, loc=None, ip=None):
        names = [f"w{i}_{j}" for i in range(n) for j in range(4)]
        regs = " .reg .b32 " + ", ".join(names) + ";\n"
        loads = "".join(
            f" ld.volatile.global.v4.u32 {{w{i}_0, w{i}_1, w{i}_2, w{i}_3}}, [${4 * n + i}];\n"
            for i in range(n)
        )
        checks = "".join(f" setp.eq.s32 q, {w}, -2147483648;\n or.pred p, p, q;\n" for w in names)
        outs = "".join(f" mov.b32 ${k}, {w};\n" for k, w in enumerate(names))
        s = (
            "{\n"
            + regs
            + " .reg .b32 h;\n .reg .pred p, q;\n"
            + "Lpollr${:uid}:\n"
            + loads
            + " mov.b32 h, 0;\n setp.ne.b32 p, h, h;\n"
            + checks
            + " vote.sync.any.pred p, p, 0xffffffff;\n"
            + " @p bra Lpollr${:uid};\n"
            + outs
            + "}"
        )
        cons = ",".join(["=r"] * (4 * n) + ["l"] * n)
        r = _asm_multi([T.i32()] * (4 * n), [_i64(a, loc, ip) for a in addrs], s, cons, loc, ip)
        return [Int32(v) for v in r]

    return poll


@dsl_user_op
def poll_lo_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """An 8-byte word, polled with volatile loads until its lower half is not 0x80000000; the
    lanes of the warp loop together (see ``make_poll_ranks``). Every lane of the warp must call
    it."""
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip)],
            "{\n .reg .b32 lo;\n .reg .pred p;\nLpolll${:uid}:\n"
            " ld.volatile.global.u64 $0, [$1];\n"
            " cvt.u32.u64 lo, $0;\n setp.eq.s32 p, lo, -2147483648;\n"
            " vote.sync.any.pred p, p, 0xffffffff;\n"
            " @p bra Lpolll${:uid};\n}",
            "=&l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_i64(addr, loc, ip), _i64(v, loc, ip)], "st.global.b64 [$0], $1;", "l,l", loc, ip)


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
def st_u8(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "{\n .reg .b16 h;\n cvt.u16.u32 h, $1;\n st.global.b8 [$0], h;\n}",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def red_release_add(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def wait_acquire_ge(addr: Int64, n: Int32, *, loc=None, ip=None) -> None:
    """Spin until the 32-bit word at ``addr`` (acquire loads, GPU scope) is at least ``n``."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(n, loc, ip)],
        "{\n .reg .b32 v;\n .reg .pred p;\nLacq${:uid}:\n ld.acquire.gpu.global.u32 v, [$0];\n"
        " setp.lt.u32 p, v, $1;\n @p bra Lacq${:uid};\n}",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_relaxed_v4(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    """Return once this thread's earlier stores are visible to every thread of the GPU."""
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


# ------------------------------------------------------------------------------------------- cluster barriers & DSMEM


@dsl_user_op
def mbar_init(addr: Int32, count: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(count, loc, ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def fence_mbar_init_cluster(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc, ip)


@dsl_user_op
def mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None) -> None:
    """Arrive once on the barrier and expect ``nbytes`` of asynchronous transactions."""
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(nbytes, loc, ip)],
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def mbar_wait_cta(addr: Int32, phase: Int32, *, loc=None, ip=None) -> None:
    """Wait (CTA-scope acquire) for a barrier completed by this CTA's own async bulk copy."""
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(phase, loc, ip)],
        "{\n .reg .pred p;\nLmbwc${:uid}:\n"
        " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n"
        " @!p bra Lmbwc${:uid};\n}",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def mbar_wait_cluster(addr: Int32, phase: Int32, *, loc=None, ip=None) -> None:
    """Wait for a peer-completed barrier with a relaxed cluster-scope spin followed by a
    shared::cluster acquire fence, avoiding per-poll L1 invalidation."""
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(phase, loc, ip)],
        "{\n .reg .pred p;\nLmbw${:uid}:\n"
        " mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [$0], $1;\n"
        " @!p bra Lmbw${:uid};\n"
        " fence.acquire.sync_restrict::shared::cluster.cluster;\n}",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def mapa(addr: Int32, cta: Int32, *, loc=None, ip=None) -> Int32:
    """The address of the same shared-memory object in CTA ``cta`` of the cluster."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(cta, loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_async_f32(raddr: Int32, v: Float32, rbar: Int32, *, loc=None, ip=None) -> None:
    """Store 4 bytes into the shared memory of a CTA of the cluster, completing 4 bytes of its
    barrier."""
    _asm(
        None,
        [_i32(raddr, loc, ip), _f32(v, loc, ip), _i32(rbar, loc, ip)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];",
        "r,f,r",
        loc,
        ip,
    )


@dsl_user_op
def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, bar: Int32, *, loc=None, ip=None) -> None:
    """Bulk copy of ``nbytes`` (a multiple of 16) from global to this CTA's shared memory,
    completing on ``bar``."""
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip), _i32(nbytes, loc, ip), _i32(bar, loc, ip)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc,
        ip,
    )


# ------------------------------------------------------------------------------------------- warp MMA


@dsl_user_op
def ldmatrix_x4(addr: Int32, *, loc=None, ip=None):
    r = _asm_multi(
        [T.i32()] * 4,
        [_i32(addr, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
    )
    return [Int32(v) for v in r]


@dsl_user_op
def ldmatrix_x2(addr: Int32, *, loc=None, ip=None):
    r = _asm_multi(
        [T.i32()] * 2,
        [_i32(addr, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        loc,
        ip,
    )
    return [Int32(v) for v in r]


@dsl_user_op
def mma_16816(a, b, c, *, loc=None, ip=None):
    """D = A B + C for m16n8k16, BF16 operands, FP32 accumulators (row.col)."""
    ops = (
        [_i32(v, loc, ip) for v in a]
        + [_i32(v, loc, ip) for v in b]
        + [_f32(v, loc, ip) for v in c]
    )
    r = _asm_multi(
        [T.f32()] * 4,
        ops,
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3},"
        " {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return [Float32(v) for v in r]


# ------------------------------------------------------------------------------------------- scalar, quant & warp


@dsl_user_op
def bf16_lo(w: Int32, *, loc=None, ip=None) -> Float32:
    """The BF16 in bits 0-15 of ``w`` as FP32."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(w, loc, ip)],
            "{\n .reg .b32 t;\n shl.b32 t, $1, 16;\n mov.b32 $0, t;\n}",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def bf16_hi(w: Int32, *, loc=None, ip=None) -> Float32:
    """The BF16 in bits 16-31 of ``w`` as FP32."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(w, loc, ip)],
            "{\n .reg .b32 t;\n and.b32 t, $1, -65536;\n mov.b32 $0, t;\n}",
            "=f,r",
            loc,
            ip,
        )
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
def f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip))


@dsl_user_op
def bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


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
def rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def rcp_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def abs_max_f32(vals, *, loc=None, ip=None) -> Float32:
    """The largest magnitude of ``vals`` (a power of two of them)."""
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
    """The E4M3 scale byte of a 16-element group whose largest magnitude is ``amax`` and the
    factor that takes its elements to E2M1 values."""
    r = _asm_multi(
        [T.i32(), T.f32()],
        [_f32(amax, loc, ip), _f32(gsf, loc, ip), _f32(rgsf, loc, ip), _f32(rcp6, loc, ip)],
        "{\n .reg .f32 s, f, z;\n .reg .b16 h, l16, h16;\n .reg .b32 hw;\n .reg .pred p;\n"
        " mul.rn.f32 s, $2, $5;\n mul.rn.f32 s, $3, s;\n mov.f32 z, 0f00000000;\n"
        " cvt.rn.satfinite.e4m3x2.f32 h, z, s;\n cvt.rn.f16x2.e4m3x2 hw, h;\n"
        " mov.b32 {l16, h16}, hw;\n cvt.f32.f16 f, l16;\n mul.rn.f32 f, f, $4;\n"
        " rcp.approx.ftz.f32 f, f;\n setp.eq.f32 p, $2, 0f00000000;\n"
        " selp.f32 $1, 0f00000000, f, p;\n cvt.u32.u16 $0, h;\n and.b32 $0, $0, 255;\n}",
        "=r,=f,f,f,f,f",
        loc,
        ip,
    )
    return Int32(r[0]), Float32(r[1])


@dsl_user_op
def e2m1x8(vals, scale: Float32, *, loc=None, ip=None) -> Int32:
    """Eight FP32 times ``scale`` as E2M1 (round to nearest, saturating), four bits each."""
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


@dsl_user_op
def weight_bits_f32(s: Float32, total: Float32, scale: Float32, *, loc=None, ip=None) -> Int32:
    """BF16 bits of ``(s * scale) / total`` in FP32, each operation rounded to nearest."""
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
def bfly_i32(v: Int32, off: int, *, loc=None, ip=None) -> Int32:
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
    _asm(None, [], "bar.warp.sync -1;", "", loc, ip)
