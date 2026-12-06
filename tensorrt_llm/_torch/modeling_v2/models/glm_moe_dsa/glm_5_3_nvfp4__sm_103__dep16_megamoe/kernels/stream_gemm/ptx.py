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
"""Inline-PTX primitives of the stream_gemm kernel (raw addresses, explicit memory ops)."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_ld_32x32b(taddr: Int32, ncols: int, *, loc=None, ip=None):
    """``tcgen05.ld.32x32b`` of ``ncols`` (a multiple of 8) consecutive columns of this
    thread's TMEM lane, as ``x8`` pieces followed by one ``tcgen05.wait::ld`` in the same
    asm block (no use of a result can be scheduled before the wait)."""
    assert ncols % 8 == 0 and 8 <= ncols <= 128
    pieces = ncols // 8
    lines = []
    for p in range(pieces):
        regs = ", ".join(f"${8 * p + i}" for i in range(8))
        lines.append(f"tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{regs}}}, [${ncols + p}];")
    lines.append("tcgen05.wait::ld.sync.aligned;")
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * ncols),
        [Int32(taddr + Int32(8 * p)).ir_value(loc=loc, ip=ip) for p in range(pieces)],
        "\n".join(lines),
        ",".join(["=f"] * ncols + ["r"] * pieces),
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(ncols)]


@dsl_user_op
def sts_f32(smem_addr: Int32, value: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mapa_u32(smem_addr: Int32, cta_rank: Int32, *, loc=None, ip=None) -> Int32:
    """Shared::cluster address of ``smem_addr`` in CTA ``cta_rank`` of this cluster."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(cta_rank).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_cluster_v4_f32(cluster_addr: Int32, *, loc=None, ip=None):
    """Four FP32 values from a (possibly remote) shared::cluster address."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(cluster_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cluster.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE FP32 add, round to nearest even (never contracted into an FMA)."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """``{bf16(hi), bf16(lo)}`` (round to nearest even), ``lo`` in the low half."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_v2_u32(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u16(addr: Int64, value: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bf16_bits(x: Float32, *, loc=None, ip=None) -> Uint32:
    """BF16 bits of ``x`` (round to nearest even) in the low half of a 32-bit word."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 $0, h;\n\t}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_e4m3_of_bf16(addr: Int64, x: Float32, *, loc=None, ip=None):
    """Store e4m3(bf16(x)) (one byte) at ``addr``: ``x`` rounded to BF16 (nearest even), widened back to FP32
    exactly, then ``cvt.rn.satfinite.e4m3x2.f32`` -- what ``quantCopy`` (mlaKernels.cu) does to the stored BF16 value
    with a unit scale (``__nv_fp8x2_e4m3(float2)``)."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h, q;\n\t.reg .f32 f, z;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 f, h;\n\t"
        "mov.f32 z, 0f00000000;\n\tcvt.rn.satfinite.e4m3x2.f32 q, z, f;\n\tst.global.u8 [$0], q;\n\t}",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_before(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_after(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.fence::after_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def cluster_arrive_release(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.arrive.release.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def cluster_wait_acquire(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.wait.acquire.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def globaltimer_u64(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))


@dsl_user_op
def st_global_u64(addr: Int64, value: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(value).ir_value(loc=loc, ip=ip)],
        "st.global.u64 [$0], $1;",
        "l,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def prefetch_l2_bulk(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def sts_v4_u32(smem_addr: Int32, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Uint32(c).ir_value(loc=loc, ip=ip),
            Uint32(d).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_cluster_v4_f32_multi(cluster_addrs, *, loc=None, ip=None):
    """``ld.shared::cluster.v4.f32`` from each address, all issued in one asm block (the
    loads overlap; the first use waits)."""
    n = len(cluster_addrs)
    lines = [
        f"ld.shared::cluster.v4.f32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, [${4 * n + i}];"
        for i in range(n)
    ]
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * (4 * n)),
        [Int32(a).ir_value(loc=loc, ip=ip) for a in cluster_addrs],
        "\n".join(lines),
        ",".join(["=f"] * (4 * n) + ["r"] * n),
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4 * n)]


@dsl_user_op
def cp_async_cg_16(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    """16-byte ``cp.async.cg`` global -> shared (``src_bytes`` < 16 zero-fills the rest)."""
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.wait_all;", "", loc=loc, ip=ip)


@dsl_user_op
def st_async_cluster_f32(
    cluster_addr: Int32, value: Float32, mbar_cluster: Int32, *, loc=None, ip=None
):
    """``st.async`` of one FP32 value into a (possibly remote) CTA's shared memory, completing
    4 transaction bytes on that CTA's mbarrier."""
    _asm(
        None,
        [
            Int32(cluster_addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
            Int32(mbar_cluster).ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];",
        "r,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cluster_arrive_relaxed(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def cluster_wait(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.wait.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def lds_f32(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cp_async_commit_group(*, loc=None, ip=None):
    _asm(None, [], "cp.async.commit_group;", "", loc=loc, ip=ip)


def cp_async_wait_group(n: int):
    """``cp.async.wait_group n`` (n is a compile-time immediate)."""

    @dsl_user_op
    def _wait(*, loc=None, ip=None):
        _asm(None, [], f"cp.async.wait_group {int(n)};", "", loc=loc, ip=ip)

    _wait()


@dsl_user_op
def st_global_f32(addr: Int64, value: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )
