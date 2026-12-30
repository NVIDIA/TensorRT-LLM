# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Clean-room low-level PTX and CuTe DSL primitives for SM100 GVR V2 prefill."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import dsl_user_op

# Count words preceding a query row’s candidate payload, including alignment padding.
BANK_HEADER = 32


class FixedStage:
    """Static stage descriptor for 2-stage ring buffers."""

    __slots__ = ("index", "phase")

    def __init__(self, index: int, phase) -> None:
        self.index = cutlass.Int32(index)
        self.phase = phase


@dsl_user_op
def subset_barrier(*, barrier_id, number_of_threads, loc=None, ip=None):
    """Named CTA barrier for warp-specialized producer/consumer groups."""
    bid = cutlass.Int32(barrier_id).ir_value(loc=loc, ip=ip)
    count = cutlass.Int32(number_of_threads).ir_value(loc=loc, ip=ip)
    nvvm.barrier_cta_sync(bid, thread_count=count, aligned=False, loc=loc, ip=ip)


@dsl_user_op
def get_lt_mask(*, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc32(x: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def clz32(x: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "clz.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_u32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_to_f32(x: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_ord32_exact(x: cutlass.Float32, *, loc=None, ip=None):
    """Order-preserving IEEE-754 float32 -> uint32 mapping matching CUDA top-k semantics.

    Canonicalizes -0.0 to +0.0 and maps NaN to 0xFFFFFFFF (top-most, consistent with
    exact CUDA comparator), +Inf to 0xFF800000, -Inf to 0x007FFFFF.
    """
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b32 b, abs_b, mask, ord;\n"
            "  .reg .pred is_nan, is_neg, is_nz;\n"
            "  mov.b32 b, $1;\n"
            "  and.b32 abs_b, b, 0x7fffffff;\n"
            "  setp.gt.u32 is_nan, abs_b, 0x7f800000;\n"
            "  setp.eq.u32 is_nz, b, 0x80000000;\n"
            "  selp.b32 b, 0, b, is_nz;\n"
            "  setp.lt.s32 is_neg, b, 0;\n"
            "  selp.b32 mask, 0xffffffff, 0x80000000, is_neg;\n"
            "  xor.b32 ord, b, mask;\n"
            "  selp.b32 $0, 0xffffffff, ord, is_nan;\n"
            "}",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sqrt_approx_f32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_gt(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Boolean(
        llvm.inline_asm(
            ir.IntegerType.get_signless(1),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "setp.gt.u32 $0, $1, $2;",
            "=b,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_lt(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Boolean(
        llvm.inline_asm(
            ir.IntegerType.get_signless(1),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "setp.lt.u32 $0, $1, $2;",
            "=b,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_ord32_nan_low(x: cutlass.Float32, *, loc=None, ip=None):
    """Order-preserving IEEE-754 float32 -> uint32 with NaN ordered lowest (0x00000000)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b32 b, abs_b, mask, ord;\n"
            "  .reg .pred is_nan, is_neg, is_nz;\n"
            "  mov.b32 b, $1;\n"
            "  and.b32 abs_b, b, 0x7fffffff;\n"
            "  setp.gt.u32 is_nan, abs_b, 0x7f800000;\n"
            "  setp.eq.u32 is_nz, b, 0x80000000;\n"
            "  selp.b32 b, 0, b, is_nz;\n"
            "  setp.lt.s32 is_neg, b, 0;\n"
            "  selp.b32 mask, 0xffffffff, 0x80000000, is_neg;\n"
            "  xor.b32 ord, b, mask;\n"
            "  selp.b32 $0, 0, ord, is_nan;\n"
            "}",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def relu_f32_keep_nan(x: cutlass.Float32, *, loc=None, ip=None):
    """IEEE ReLU(x) that preserves NaN (maps x < 0 -> 0.0, NaN -> NaN)."""
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .pred is_lt;\n"
            "  setp.lt.f32 is_lt, $1, 0f00000000;\n"
            "  selp.f32 $0, 0f00000000, $1, is_lt;\n"
            "}",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_rp_f16_bits(x: cutlass.Float32, *, loc=None, ip=None):
    """Round-up (+inf) float32 -> IEEE FP16 raw 16-bit pattern in low bits of Uint32."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rp.f16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_rm_f16_bits(x: cutlass.Float32, *, loc=None, ip=None):
    """Round-down (-inf) float32 -> IEEE FP16 raw 16-bit pattern in low bits of Uint32."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rm.f16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def relu_f32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, 0f00000000;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_i32_floor(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rmi.s32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_b32(smem_ptr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_b32(smem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.b32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_atomic_add_i32(smem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.add.s32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_atomic_add_ret_i32(smem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.s32 $0, [$1], $2;",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_v4_i32(ptr, *, loc=None, ip=None):
    """Read a candidate vector written by the preceding streaming grid."""
    i32 = ir.IntegerType.get_signless(32)
    st_ty = llvm.StructType.get_literal([i32, i32, i32, i32])
    st = llvm.inline_asm(
        st_ty,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.s32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(i32, st, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [1], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [2], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def cp_async_cg_16b(g_ptr, s_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            s_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            g_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_ca_16b(g_ptr, s_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            s_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            g_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_ca_4b(g_ptr, s_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            s_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            g_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "cp.async.commit_group;", "~{memory}", has_side_effects=True, loc=loc, ip=ip
    )


@dsl_user_op
def cp_async_wait_0(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "cp.async.wait_group 0;", "~{memory}", has_side_effects=True, loc=loc, ip=ip
    )


@dsl_user_op
def mbar_init(mbar_ptr, count: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait(mbar_ptr, phase: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p;\n"
        "  L_WAIT:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n"
        "  @!p bra L_WAIT;\n"
        "}",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_alloc_cols(smem_ptr, cols: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {cols};",
        "r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_relinquish_alloc(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_dealloc_cols(tmem_addr: cutlass.Uint32, cols: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Uint32(tmem_addr).ir_value(loc=loc, ip=ip)],
        f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {cols};",
        "r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_mbar_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_release(mbar_ptr, is_lane0, *, loc=None, ip=None):
    """Release a TMEM slot after the warp has completed or skipped its loads."""
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(is_lane0).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p0;\n"
        "  .reg .b64 dummy;\n"
        "  tcgen05.fence::before_thread_sync;\n"
        "  bar.warp.sync 0xffffffff;\n"
        "  setp.ne.s32 p0, $1, 0;\n"
        "  @p0 mbarrier.arrive.shared::cta.b64 dummy, [$0];\n"
        "}",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_fence_before(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::before_thread_sync;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_fence_after(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::after_thread_sync;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


def _ldtm(addresses, pack_size: int, *, loc, ip):
    """Expose the result registers to scoring only after the entire load group completes."""
    count = pack_size * len(addresses)
    f32 = ir.F32Type.get()
    instructions = []
    for i in range(len(addresses)):
        regs = ",".join(f"${i * pack_size + j}" for j in range(pack_size))
        instructions.append(
            f"tcgen05.ld.sync.aligned.32x32b.x{pack_size}.b32 {{{regs}}}, [${count + i}];"
        )
    instructions.append("tcgen05.wait::ld.sync.aligned;")
    st = llvm.inline_asm(
        llvm.StructType.get_literal([f32] * count),
        [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip) for addr in addresses],
        "\n".join(instructions),
        ",".join(["=f"] * count + ["r"] * len(addresses) + ["~{memory}"]),
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(f32, st, [i], loc=loc, ip=ip)) for i in range(count)]


@dsl_user_op
def ldtm_x32(tmem_addr: cutlass.Uint32, *, loc=None, ip=None):
    return _ldtm((tmem_addr,), 32, loc=loc, ip=ip)


@dsl_user_op
def ldtm_x16(tmem_addr: cutlass.Uint32, *, loc=None, ip=None):
    return _ldtm((tmem_addr,), 16, loc=loc, ip=ip)


@dsl_user_op
def ldtm_x16_pair(tmem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """The sampler consumes both 16-head halves after one wait."""
    values = _ldtm((tmem_addr, tmem_addr + cutlass.Uint32(16)), 16, loc=loc, ip=ip)
    return values[:16], values[16:]


@dsl_user_op
def large_scale_word(word: cutlass.Int32, *, loc=None, ip=None):
    """True if any of the 4 UE8M0 bytes in word exceeds 159 (fp16-safe ceiling)."""
    return cutlass.Boolean(
        llvm.inline_asm(
            ir.IntegerType.get_signless(1),
            [cutlass.Int32(word).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 b0, b1, b2, b3, m01, m23, m;\n"
            "  and.b32 b0, $1, 255;\n"
            "  bfe.u32 b1, $1, 8, 8;\n"
            "  bfe.u32 b2, $1, 16, 8;\n"
            "  shr.u32 b3, $1, 24;\n"
            "  max.u32 m01, b0, b1;\n"
            "  max.u32 m23, b2, b3;\n"
            "  max.u32 m, m01, m23;\n"
            "  setp.gt.u32 $0, m, 159;\n"
            "}",
            "=b,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def utccp_smem_warp_transpose(smem_ptr) -> None:
    """Warp-cooperative bank-conflict-free transpose of a 512B (128xInt32) UTCCP scale tile."""
    lane_idx = cute.arch.lane_idx()
    vals = cute.make_rmem_tensor((4,), cutlass.Int32)
    for i in cutlass.range_constexpr(4):
        off = (i ^ (lane_idx >> 3)) * 32 + lane_idx
        vals[i] = ld_shared_b32(smem_ptr + off)
    cute.arch.sync_warp(-1)
    for i in cutlass.range_constexpr(4):
        off = lane_idx * 4 + (i ^ (lane_idx >> 3))
        st_shared_b32(smem_ptr + off, vals[i])
