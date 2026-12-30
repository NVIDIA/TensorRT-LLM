# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed experts on Marlin NVFP4 banks for steps with few tokens, on Hopper (SM90).

The kernels read the Marlin MoE banks of ``ops/gemm/nvfp4_marlin.py`` as they are: int64
``[E, K/16, N]`` E2M1 words, int32 ``[E, K/16, N/4]`` S0E5M3 scale bytes and BF16 ``[E]``
global scales. They decode each weight to BF16 in registers, multiply on BF16 tensor cores
with ``mma.sync.m16n8k16`` and accumulate in FP32.

`run` launches three kernels and one torch sum:

1. One Triton CTA sorts the token-slot pairs by local expert and divides the pairs of each
   expert into groups of at most 8. A pair routed to another EP rank is in no group.
2. FC1 runs one CTA for each 64-column tile of ``inter`` and each group. Each CTA stores
   ``bf16(clamped_relu2(h) * score)`` of the pairs of its group in the workspace. The CTAs
   of the first group row also write zeros to the FP32 pair buffer ``[M * topk, latent]``.
3. FC2 runs one CTA for each 64-column tile of ``latent`` and each group. Each CTA stores
   the FP32 result of each pair of its group in the row of the pair buffer at the pair
   index ``token * topk + slot``. One thread writes each element, so FC2 has no atomics.
4. ``torch.sum`` adds the pair buffer over the slots of each token, as the Marlin branch
   of ``ops/gemm/nvfp4_marlin.py`` adds its per-pair output. The rows of remote pairs keep
   the zeros of FC1, so a token without a local slot gets zeros. The order of the sum
   depends only on the shape, so each run gives the same bits.

FC1 and FC2 divide the K tiles of a CTA into 8 classes, the tile index modulo 8. Each class
adds its tiles in K order in FP32, and the CTA adds the 8 class sums in class order. With
8 warps per CTA each warp runs one class; with 4, each warp runs two classes one after the
other, in one pipeline that loads the first tile of the second class while it multiplies
the last tile of the first. So the width that `run` picks from the grid, and through it
from M, does not change any bit. Each pair of a group has its own column of the MMA
operand, so the other pairs of the group do not change its result. A token row thus gets
the same bits at every M. The torch sum over the slots keeps this: with at most 1024
pairs, its order for each output element depends only on topk.

The caller gives all buffers except the pair buffer and the output in a workspace; `run`
allocates those two on each call. Call `precompile` at load, before CUDA graph capture.
`run` raises RuntimeError for a kernel that `precompile` did not compile.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:  # Earlier CuTe DSL releases have the allocator in cutlass.utils.
    from cutlass.utils import SmemAllocator

__all__ = ["precompile", "run"]

#: Warps per CTA of the FC1 and FC2 variants that `precompile` compiles. Each divides
#: `_K_CLASSES`.
_NUM_WARPS = (4, 8)
#: A grid with fewer CTAs than this runs 8 warps per CTA; a grid with this many CTAs or
#: more runs 4. Both widths give the same bits.
_WIDE_CTA_MAX_GRID = 792
#: Classes of the K tiles of FC1 and FC2: class c holds the tiles c, c + 8, c + 16, ...
#: Each class is summed in K order and the class sums in class order, for every width.
_K_CLASSES = 8
#: 2^-112, exact in FP32. The decoded weight holds a factor 2^-7 and the Marlin global
#: scale a factor 2^119; this factor cancels the two.
_GLOBAL_SCALE_SHIFT = 1.9259299443872359e-34
#: Pairs in one group: the N of one m16n8k16 MMA, whose B operand holds the activations.
_GROUP_PAIRS = 8
#: Output columns of one CTA: the M of four m16n8k16 MMAs, whose A operand holds the weights.
_TILE_N = 64
#: Smallest pair block of the grouping kernel.
_MIN_SORT_BLOCK = 16
#: All pair block sizes of the grouping kernel, up to the 10-bit pair-index limit.
_SORT_BLOCKS = (16, 32, 64, 128, 256, 512, 1024)
#: Compile options of the FC1 and FC2 kernels.
_COMPILE_OPTIONS = "--opt-level 3 --gpu-arch sm_90a"
#: Compiled FC1 and FC2 launchers, keyed by ("fc1" or "fc2", warps per CTA).
_COMPILED: dict[tuple[str, int], Any] = {}


@dsl_user_op
def _ld_u32(addr: Uint64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_v2_u32(addr: Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type]),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_v4_u32(addr: Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_i32(addr: Uint64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_f32(addr: Uint64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_bf16_to_f32(addr: Uint64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tld.global.nc.u16 h, [$1];\n\tcvt.f32.bf16 $0, h;\n\t}",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u32(addr: Uint64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_zero_v4_u32(addr: Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .u32 z;\n\tmov.u32 z, 0;\n\tst.global.v4.u32 [$0], {z, z, z, z};\n\t}",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_f32(addr: Uint64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_m16n8k16_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _unpack_marlin_s4_to_bf16x2_pair(s_u32: Uint32, *, loc=None, ip=None):
    """Decode four S0E5M3 scale bytes to two BF16 pairs, each scale times 2^119.

    The bytes are (w0_lo, w1_lo, w0_hi, w1_hi); the result is ({w0_lo, w0_hi},
    {w1_lo, w1_hi}). The decode is exact for zero and for every subnormal and normal E4M3
    block scale.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type]),
        [Uint32(s_u32).ir_value(loc=loc, ip=ip)],
        """{
        .reg .u32 q, nz, base, mant;
        shl.b32 q, $2, 1;
        or.b32 nz, $2, q;
        and.b32 nz, nz, 0x80008000;
        shr.u32 base, nz, 3;
        sub.u32 base, nz, base;
        and.b32 mant, $2, 0xff00ff00;
        shr.u32 mant, mant, 4;
        add.u32 $1, base, mant;
        shl.b32 q, $2, 8;
        shl.b32 nz, q, 1;
        or.b32 nz, q, nz;
        and.b32 nz, nz, 0x80008000;
        shr.u32 base, nz, 3;
        sub.u32 base, nz, base;
        and.b32 mant, q, 0xff00ff00;
        shr.u32 mant, mant, 4;
        add.u32 $0, base, mant;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_marlin_w32_to_mma_bf16x2(w: Uint32, s_lohi_bf16x2: Uint32, *, loc=None, ip=None):
    """Decode one Marlin word of eight E2M1 values to the four BF16x2 registers of an A fragment.

    The bit operations place each E2M1 value in a BF16 with the value times 2^-126. The
    multiplication by the scale pair {s_lo, s_hi}, which holds 2^119, gives w * s * 2^-7
    exactly.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [
            Uint32(w).ir_value(loc=loc, ip=ip),
            Uint32(s_lohi_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
        .reg .b32 s_lo2, s_hi2, m_sgn, m_exp;
        .reg .b32 q0, q1, q2, t0, t1, t2, t3, r0, r1, r2, r3;
        mov.b32 m_sgn, 0x80008000;
        mov.b32 m_exp, 0x01c001c0;
        prmt.b32 s_lo2, $5, $5, 0x1010;
        prmt.b32 s_hi2, $5, $5, 0x3232;
        shr.b32 t3, $4, 6;
        and.b32 t3, t3, m_exp;
        lop3.b32 r3, $4, m_sgn, t3, 0xea;
        mul.rn.bf16x2 $3, r3, s_hi2;
        shl.b32 q1, $4, 4;
        shr.b32 t1, $4, 2;
        and.b32 t1, t1, m_exp;
        lop3.b32 r1, q1, m_sgn, t1, 0xea;
        mul.rn.bf16x2 $1, r1, s_hi2;
        shl.b32 q2, $4, 8;
        shl.b32 t2, $4, 2;
        and.b32 t2, t2, m_exp;
        lop3.b32 r2, q2, m_sgn, t2, 0xea;
        mul.rn.bf16x2 $2, r2, s_lo2;
        shl.b32 q0, $4, 12;
        shl.b32 t0, $4, 6;
        and.b32 t0, t0, m_exp;
        lop3.b32 r0, q0, m_sgn, t0, 0xea;
        mul.rn.bf16x2 $0, r0, s_lo2;
        }""",
        "=r,=r,=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _clamped_relu2_scaled_pair_bf16x2(
    v0: Float32,
    v1: Float32,
    score: Float32,
    clamp: Float32,
    inv_clamp: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Return ``bf16(bf16(c * c) * score)`` as BF16x2 for two FP32 values ``v``.

    Here ``a = bf16(relu(v))``, ``z = a * inv_clamp`` and ``c = bf16(clamp * tanh(z))``,
    with ``tanh.approx.f32``. For ``z < 1/16`` the kernel uses ``c = a``.
    """
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(score).ir_value(loc=loc, ip=ip),
                Float32(clamp).ir_value(loc=loc, ip=ip),
                Float32(inv_clamp).ir_value(loc=loc, ip=ip),
            ],
            """{
            .reg .b32 a_p, c_p, sq_p, ba0, ba1, bs0, bs1;
            .reg .f32 a0, a1, z0, z1, c0, c1, s0, s1;
            .reg .pred p0, p1;
            cvt.rn.relu.bf16x2.f32 a_p, $2, $1;
            shl.b32 ba0, a_p, 16;
            and.b32 ba1, a_p, 0xffff0000;
            mov.b32 a0, ba0;
            mov.b32 a1, ba1;
            mul.f32 z0, a0, $5;
            mul.f32 z1, a1, $5;
            setp.lt.f32 p0, z0, 0f3d800000;
            setp.lt.f32 p1, z1, 0f3d800000;
            mov.f32 c0, a0;
            mov.f32 c1, a1;
            @!p0 tanh.approx.f32 c0, z0;
            @!p1 tanh.approx.f32 c1, z1;
            @!p0 mul.f32 c0, c0, $4;
            @!p1 mul.f32 c1, c1, $4;
            cvt.rn.bf16x2.f32 c_p, c1, c0;
            mul.rn.bf16x2 sq_p, c_p, c_p;
            shl.b32 bs0, sq_p, 16;
            and.b32 bs1, sq_p, 0xffff0000;
            mov.b32 s0, bs0;
            mov.b32 s1, bs1;
            mul.f32 s0, s0, $3;
            mul.f32 s1, s1, $3;
            cvt.rn.bf16x2.f32 $0, s1, s0;
            }""",
            "=r,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1):
    """Multiply one K tile into the accumulators of the four 16-column blocks of a warp.

    ``w0..w3`` are the Marlin words of the blocks, ``s01`` and ``s23`` their scale bytes
    and ``b0, b1`` the B fragment. Block i adds to its own accumulators ``c0[i]..c3[i]``.
    Returns the new accumulator lists.
    """
    c0, c1, c2, c3 = list(c0), list(c1), list(c2), list(c3)
    sw0, sw1 = _unpack_marlin_s4_to_bf16x2_pair(s01)
    a0, a1, a2, a3 = _unpack_marlin_w32_to_mma_bf16x2(w0, sw0)
    c0[0], c1[0], c2[0], c3[0] = _mma_m16n8k16_bf16(
        a0, a1, a2, a3, b0, b1, c0[0], c1[0], c2[0], c3[0]
    )
    a0, a1, a2, a3 = _unpack_marlin_w32_to_mma_bf16x2(w1, sw1)
    c0[1], c1[1], c2[1], c3[1] = _mma_m16n8k16_bf16(
        a0, a1, a2, a3, b0, b1, c0[1], c1[1], c2[1], c3[1]
    )
    sw2, sw3 = _unpack_marlin_s4_to_bf16x2_pair(s23)
    a0, a1, a2, a3 = _unpack_marlin_w32_to_mma_bf16x2(w2, sw2)
    c0[2], c1[2], c2[2], c3[2] = _mma_m16n8k16_bf16(
        a0, a1, a2, a3, b0, b1, c0[2], c1[2], c2[2], c3[2]
    )
    a0, a1, a2, a3 = _unpack_marlin_w32_to_mma_bf16x2(w3, sw3)
    c0[3], c1[3], c2[3], c3[3] = _mma_m16n8k16_bf16(
        a0, a1, a2, a3, b0, b1, c0[3], c1[3], c2[3], c3[3]
    )
    return c0, c1, c2, c3


@triton.jit
def _max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit(
    do_not_specialize=["n_slots", "topk", "num_local", "ep_offset"],
    do_not_specialize_on_alignment=[
        "expert_ids_ptr",
        "scores_ptr",
        "tmp_exp_ptr",
        "tmp_flag_ptr",
        "grp_exp_ptr",
        "grp_cnt_ptr",
        "grp_tok_ptr",
        "grp_slot_ptr",
        "grp_scr_ptr",
        "num_grps_ptr",
    ],
)
def _group_pairs_kernel(
    expert_ids_ptr,
    scores_ptr,
    tmp_exp_ptr,
    tmp_flag_ptr,
    grp_exp_ptr,
    grp_cnt_ptr,
    grp_tok_ptr,
    grp_slot_ptr,
    grp_scr_ptr,
    num_grps_ptr,
    n_slots,
    topk,
    num_local,
    ep_offset,
    BS: tl.constexpr,
):
    """Sort the pairs by local expert in one CTA and write groups of at most 8 pairs.

    A group holds pairs of one expert. ``grp_exp`` and ``grp_cnt`` give its expert and pair
    count; ``grp_tok``, ``grp_slot`` and ``grp_scr`` give token, pair index and score at
    ``8 * group + position``. The sort key keeps the pair index in its low 10 bits, so
    ``n_slots`` is at most 1024. ``tmp_exp`` and ``tmp_flag`` hold ``BS`` entries.
    """
    idx = tl.arange(0, BS)
    in_b = idx < n_slots
    raw_id = tl.load(expert_ids_ptr + idx, mask=in_b, other=-1).to(tl.int32)
    loc_id = raw_id - ep_offset
    valid = in_b & (loc_id >= 0) & (loc_id < num_local)

    # Remote pairs and the padding of the block take expert num_local and sort last.
    key = tl.where(valid, (loc_id << 10) | idx, (num_local << 10) | idx)
    skey = tl.sort(key)
    s_exp = skey >> 10
    s_slot = skey & 1023
    s_val = s_exp < num_local

    tl.store(tmp_exp_ptr + idx, s_exp)
    tl.debug_barrier()
    prev_exp = tl.load(tmp_exp_ptr + tl.maximum(idx - 1, 0))
    is_new_exp = s_val & ((idx == 0) | (s_exp != prev_exp))

    run_start = tl.associative_scan(tl.where(is_new_exp, idx, -1), axis=0, combine_fn=_max_i32)
    pos_in_exp = idx - run_start
    is_new_grp = s_val & (is_new_exp | ((pos_in_exp & 7) == 0))
    grp_id = tl.cumsum(is_new_grp.to(tl.int32), axis=0) - 1
    local_pos = pos_in_exp & 7

    tl.store(tmp_flag_ptr + idx, is_new_grp.to(tl.int32))
    tl.debug_barrier()
    next_new = tl.load(tmp_flag_ptr + tl.minimum(idx + 1, BS - 1))
    next_exp = tl.load(tmp_exp_ptr + tl.minimum(idx + 1, BS - 1))
    is_grp_end = s_val & ((idx == BS - 1) | (next_new != 0) | (next_exp >= num_local))

    s_tok = s_slot // topk
    s_scr = tl.load(scores_ptr + s_slot, mask=s_val, other=0.0).to(tl.float32)

    tl.store(grp_exp_ptr + grp_id, s_exp, mask=is_new_grp)
    tl.store(grp_cnt_ptr + grp_id, local_pos + 1, mask=is_grp_end)
    tl.store(grp_tok_ptr + grp_id * 8 + local_pos, s_tok, mask=s_val)
    tl.store(grp_slot_ptr + grp_id * 8 + local_pos, s_slot, mask=s_val)
    tl.store(grp_scr_ptr + grp_id * 8 + local_pos, s_scr, mask=s_val)

    total_grps = tl.sum(is_new_grp.to(tl.int32), axis=0)
    tl.store(num_grps_ptr, total_grps)


class Nvfp4MarlinTcFc1Kernel:
    """FC1 with the activation; one CTA for each (64-column tile of N, group).

    The warps of a CTA divide the 8 K classes. Shared memory adds their FP32 class sums in
    class order. The CTAs with group index 0 also write zeros to the FP32 pair buffer of
    FC2.
    """

    def __init__(self, num_warps: int) -> None:
        assert _K_CLASSES % num_warps == 0
        self.num_warps = num_warps

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        gs_ptr: Uint64,
        grp_exp_ptr: Uint64,
        grp_cnt_ptr: Uint64,
        grp_tok_ptr: Uint64,
        grp_slot_ptr: Uint64,
        grp_scr_ptr: Uint64,
        num_grps_ptr: Uint64,
        act_ptr: Uint64,
        pair_ptr: Uint64,
        n_slots: Int32,
        n_dim: Int32,
        k_dim: Int32,
        clamp_val: Float32,
        inv_clamp_val: Float32,
        grid_x: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        smem = SmemAllocator()
        # Class sums [_K_CLASSES, 8, 68]. The row stride 68 prevents shared-memory bank
        # conflicts in the MMA stores and in the epilogue loads.
        part = smem.allocate_tensor(
            Float32, cute.make_layout((_K_CLASSES * 8 * 68,)), byte_alignment=16
        )

        # Write zeros to the FP32 pair buffer [n_slots, k_dim]. FC2 overwrites the rows of
        # the local pairs; the rows of the remote pairs stay zero for the sum over the slots.
        # The CTAs with group index 0 divide its rows.
        n_threads = Int32(self.num_warps * 32)
        if bidy == Int32(0):
            k_v4 = k_dim // Int32(4)
            slot_z = bidx
            while slot_z < n_slots:
                row_z = pair_ptr + Uint64(slot_z) * Uint64(k_dim) * Uint64(4)
                c_z = tid
                while c_z < k_v4:
                    _st_zero_v4_u32(row_z + Uint64(c_z) * Uint64(16))
                    c_z = c_z + n_threads
                slot_z = slot_z + grid_x

        warp = tid // Int32(32)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        k_tiles = k_dim // Int32(16)
        exp_sf_stride = Uint64(k_tiles) * Uint64(n_dim)
        exp_w_stride = exp_sf_stride * Uint64(8)
        w_k_stride = Uint64(n_dim) * Uint64(8)
        sf_k_stride = Uint64(n_dim)
        w_step = Uint64(_K_CLASSES) * w_k_stride
        sf_step = Uint64(_K_CLASSES) * sf_k_stride
        x_step = Uint64(_K_CLASSES * 32)
        w_lane_off = Uint64(lane * Int32(16)) + Uint64(warp) * w_k_stride
        sf_lane_off = Uint64(gid * Int32(8)) + Uint64(warp) * sf_k_stride
        x_lane_off = Uint64(warp * Int32(16) + tid4 * Int32(2))
        m0 = tid4 * Int32(2)
        m1 = m0 + Int32(1)
        rl0_ep = lane * Int32(2)
        rl1_ep = rl0_ep + Int32(1)

        n_act = _ld_i32(num_grps_ptr)
        if bidy < n_act:
            exp_id = _ld_i32(grp_exp_ptr + Uint64(bidy) * Uint64(4))
            cnt = _ld_i32(grp_cnt_ptr + Uint64(bidy) * Uint64(4))

            tok_id = Int32(-1)
            if gid < cnt:
                tok_id = _ld_i32(grp_tok_ptr + Uint64(bidy * Int32(8) + gid) * Uint64(4))

            # The pointers start at tile `warp`, the first tile of class `warp`.
            w_cur_p = (
                w_ptr + Uint64(exp_id) * exp_w_stride + Uint64(bidx) * Uint64(512) + w_lane_off
            )
            sf_cur_p = (
                sf_ptr + Uint64(exp_id) * exp_sf_stride + Uint64(bidx * Int32(64)) + sf_lane_off
            )
            x_cur_p = Uint64(0)
            if tok_id >= Int32(0):
                x_cur_p = x_ptr + (Uint64(tok_id) * Uint64(k_dim) + x_lane_off) * Uint64(2)

            # Warp w runs the K classes w, w + num_warps, ... one after another, and each
            # class adds its tiles in K order from zero, so the width of the CTA changes no
            # bit. One pipeline runs all the tiles of the warp: it loads the operands of the
            # next tile while it multiplies the current one, and the tile after the last
            # tile of a class is the first tile of the next class. The pointers are at the
            # tile whose operands the registers hold.
            kt = warp
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            s01, s23 = Uint32(0), Uint32(0)
            b0, b1 = Uint32(0), Uint32(0)
            if kt < k_tiles:
                w0, w1, w2, w3 = _ld_v4_u32(w_cur_p)
                s01, s23 = _ld_v2_u32(sf_cur_p)
                if tok_id >= Int32(0):
                    b0 = _ld_u32(x_cur_p)
                    b1 = _ld_u32(x_cur_p + Uint64(16))

            for k_rep in cutlass.range(_K_CLASSES // self.num_warps, unroll=1):
                # kt is the first tile of class k_class, of n_tiles tiles; k_next is the first
                # tile of the next class of the warp.
                k_class = warp + k_rep * Int32(self.num_warps)
                k_next = k_class + Int32(self.num_warps)
                n_tiles = (k_tiles - k_class + Int32(_K_CLASSES - 1)) // Int32(_K_CLASSES)
                c0 = [Float32(0.0) for _ in range(4)]
                c1 = [Float32(0.0) for _ in range(4)]
                c2 = [Float32(0.0) for _ in range(4)]
                c3 = [Float32(0.0) for _ in range(4)]

                # Two tiles per iteration; the iterations leave the last one or two tiles of
                # the class, so each load of the loop is a tile of the class.
                n_pairs = Int32(0)
                if n_tiles > Int32(1):
                    n_pairs = (n_tiles - Int32(1)) // Int32(2)
                for _ in cutlass.range(n_pairs, unroll=1):
                    w_cur_p = w_cur_p + w_step
                    sf_cur_p = sf_cur_p + sf_step
                    x_cur_p = x_cur_p + x_step
                    nb0, nb1 = Uint32(0), Uint32(0)
                    nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                    ns01, ns23 = _ld_v2_u32(sf_cur_p)
                    if tok_id >= Int32(0):
                        nb0 = _ld_u32(x_cur_p)
                        nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1
                    kt = kt + Int32(_K_CLASSES)
                    w_cur_p = w_cur_p + w_step
                    sf_cur_p = sf_cur_p + sf_step
                    x_cur_p = x_cur_p + x_step
                    nb0, nb1 = Uint32(0), Uint32(0)
                    nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                    ns01, ns23 = _ld_v2_u32(sf_cur_p)
                    if tok_id >= Int32(0):
                        nb0 = _ld_u32(x_cur_p)
                        nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1
                    kt = kt + Int32(_K_CLASSES)

                # With an even number of tiles, two are left: the next load is still in the class.
                if n_tiles - n_pairs * Int32(2) == Int32(2):
                    w_cur_p = w_cur_p + w_step
                    sf_cur_p = sf_cur_p + sf_step
                    x_cur_p = x_cur_p + x_step
                    nb0, nb1 = Uint32(0), Uint32(0)
                    nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                    ns01, ns23 = _ld_v2_u32(sf_cur_p)
                    if tok_id >= Int32(0):
                        nb0 = _ld_u32(x_cur_p)
                        nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1
                    kt = kt + Int32(_K_CLASSES)

                # The last tile of the class. It loads the first tile of the next class of the
                # warp; k_next < 8 when the warp has one.
                if kt < k_tiles:
                    nw0, nw1, nw2, nw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    ns01, ns23 = Uint32(0), Uint32(0)
                    nb0, nb1 = Uint32(0), Uint32(0)
                    if k_next < Int32(_K_CLASSES):
                        if k_next < k_tiles:
                            w_cur_p = (
                                w_cur_p - Uint64(kt) * w_k_stride + Uint64(k_next) * w_k_stride
                            )
                            sf_cur_p = (
                                sf_cur_p - Uint64(kt) * sf_k_stride + Uint64(k_next) * sf_k_stride
                            )
                            x_cur_p = x_cur_p - Uint64(kt * Int32(32)) + Uint64(k_next * Int32(32))
                            nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                            ns01, ns23 = _ld_v2_u32(sf_cur_p)
                            if tok_id >= Int32(0):
                                nb0 = _ld_u32(x_cur_p)
                                nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1

                class_off = k_class * Int32(544)
                if m0 < cnt:
                    m0_off = class_off + m0 * Int32(68) + gid
                    for wi in cutlass.range_constexpr(4):
                        part[m0_off + Int32(wi * 16)] = c0[wi]
                        part[m0_off + Int32(wi * 16 + 8)] = c2[wi]
                if m1 < cnt:
                    m1_off = class_off + m1 * Int32(68) + gid
                    for wi in cutlass.range_constexpr(4):
                        part[m1_off + Int32(wi * 16)] = c1[wi]
                        part[m1_off + Int32(wi * 16 + 8)] = c3[wi]
                # The registers hold tile k_next if it exists, and the pointers are at it.
                kt = k_next

            cute.arch.sync_threads()

            # Each warp adds the class sums in class order, so FC1 gives the same result on
            # each run and for each width.
            g_scale = _ld_bf16_to_f32(gs_ptr + Uint64(exp_id) * Uint64(2))
            g_scale = g_scale * Float32(_GLOBAL_SCALE_SHIFT)
            row0_cta = bidx * Int32(64)
            ml = warp
            while ml < cnt:
                base_smem = ml * Int32(68)
                s0 = Float32(0.0)
                s1 = Float32(0.0)
                for c_i in cutlass.range_constexpr(_K_CLASSES):
                    off = Int32(c_i * 544) + base_smem
                    s0 = s0 + part[off + rl0_ep]
                    s1 = s1 + part[off + rl1_ep]
                g_idx = Uint64(bidy * Int32(8) + ml)
                slot = _ld_i32(grp_slot_ptr + g_idx * Uint64(4))
                scr = _ld_f32(grp_scr_ptr + g_idx * Uint64(4))
                packed = _clamped_relu2_scaled_pair_bf16x2(
                    s0 * g_scale, s1 * g_scale, scr, clamp_val, inv_clamp_val
                )
                _st_u32(
                    act_ptr
                    + (Uint64(slot) * Uint64(n_dim) + Uint64(row0_cta + rl0_ep)) * Uint64(2),
                    packed,
                )
                ml = ml + Int32(self.num_warps)

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        gs_ptr: Uint64,
        grp_exp_ptr: Uint64,
        grp_cnt_ptr: Uint64,
        grp_tok_ptr: Uint64,
        grp_slot_ptr: Uint64,
        grp_scr_ptr: Uint64,
        num_grps_ptr: Uint64,
        act_ptr: Uint64,
        pair_ptr: Uint64,
        n_slots: Int32,
        n_dim: Int32,
        k_dim: Int32,
        clamp_val: Float32,
        inv_clamp_val: Float32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda_driver.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            w_ptr,
            sf_ptr,
            gs_ptr,
            grp_exp_ptr,
            grp_cnt_ptr,
            grp_tok_ptr,
            grp_slot_ptr,
            grp_scr_ptr,
            num_grps_ptr,
            act_ptr,
            pair_ptr,
            n_slots,
            n_dim,
            k_dim,
            clamp_val,
            inv_clamp_val,
            grid_x,
        ).launch(grid=(grid_x, grid_y, 1), block=(self.num_warps * 32, 1, 1), stream=stream)


Nvfp4MarlinTcFc1Kernel.kernel.set_name_prefix(
    Nvfp4MarlinTcFc1Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class Nvfp4MarlinTcFc2Kernel:
    """FC2; one CTA for each (64-column tile of N, group) stores to the FP32 pair buffer.

    The warps of a CTA divide the 8 K classes. Shared memory adds their FP32 class sums in
    class order. The CTA stores the sum of each pair in the row of the pair buffer at its
    pair index. A pair is in one group and a column in one tile, so each element of a local
    row has one writer and the kernel needs no atomics. `run` sums the slots afterwards.
    """

    def __init__(self, num_warps: int) -> None:
        assert _K_CLASSES % num_warps == 0
        self.num_warps = num_warps

    @cute.kernel
    def kernel(
        self,
        act_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        gs_ptr: Uint64,
        grp_exp_ptr: Uint64,
        grp_cnt_ptr: Uint64,
        grp_slot_ptr: Uint64,
        num_grps_ptr: Uint64,
        pair_ptr: Uint64,
        n_dim: Int32,
        k_dim: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        smem = SmemAllocator()
        part = smem.allocate_tensor(
            Float32, cute.make_layout((_K_CLASSES * 8 * 68,)), byte_alignment=16
        )

        warp = tid // Int32(32)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        k_tiles = k_dim // Int32(16)
        exp_sf_stride = Uint64(k_tiles) * Uint64(n_dim)
        exp_w_stride = exp_sf_stride * Uint64(8)
        w_k_stride = Uint64(n_dim) * Uint64(8)
        sf_k_stride = Uint64(n_dim)
        w_step = Uint64(_K_CLASSES) * w_k_stride
        sf_step = Uint64(_K_CLASSES) * sf_k_stride
        x_step = Uint64(_K_CLASSES * 32)
        w_lane_off = Uint64(lane * Int32(16)) + Uint64(warp) * w_k_stride
        sf_lane_off = Uint64(gid * Int32(8)) + Uint64(warp) * sf_k_stride
        x_lane_off = Uint64(warp * Int32(16) + tid4 * Int32(2))
        m0 = tid4 * Int32(2)
        m1 = m0 + Int32(1)

        n_act = _ld_i32(num_grps_ptr)
        if bidy < n_act:
            exp_id = _ld_i32(grp_exp_ptr + Uint64(bidy) * Uint64(4))
            cnt = _ld_i32(grp_cnt_ptr + Uint64(bidy) * Uint64(4))

            slot_id = Int32(-1)
            if gid < cnt:
                slot_id = _ld_i32(grp_slot_ptr + Uint64(bidy * Int32(8) + gid) * Uint64(4))

            # The pointers start at tile `warp`, the first tile of class `warp`.
            w_cur_p = (
                w_ptr + Uint64(exp_id) * exp_w_stride + Uint64(bidx) * Uint64(512) + w_lane_off
            )
            sf_cur_p = (
                sf_ptr + Uint64(exp_id) * exp_sf_stride + Uint64(bidx * Int32(64)) + sf_lane_off
            )
            x_cur_p = Uint64(0)
            if slot_id >= Int32(0):
                x_cur_p = act_ptr + (Uint64(slot_id) * Uint64(k_dim) + x_lane_off) * Uint64(2)

            # Warp w runs the K classes w, w + num_warps, ... one after another, as in FC1.
            kt = warp
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            s01, s23 = Uint32(0), Uint32(0)
            b0, b1 = Uint32(0), Uint32(0)
            if kt < k_tiles:
                w0, w1, w2, w3 = _ld_v4_u32(w_cur_p)
                s01, s23 = _ld_v2_u32(sf_cur_p)
                if slot_id >= Int32(0):
                    b0 = _ld_u32(x_cur_p)
                    b1 = _ld_u32(x_cur_p + Uint64(16))

            for k_rep in cutlass.range(_K_CLASSES // self.num_warps, unroll=1):
                # kt is the first tile of class k_class, of n_tiles tiles; k_next is the first
                # tile of the next class of the warp.
                k_class = warp + k_rep * Int32(self.num_warps)
                k_next = k_class + Int32(self.num_warps)
                n_tiles = (k_tiles - k_class + Int32(_K_CLASSES - 1)) // Int32(_K_CLASSES)
                c0 = [Float32(0.0) for _ in range(4)]
                c1 = [Float32(0.0) for _ in range(4)]
                c2 = [Float32(0.0) for _ in range(4)]
                c3 = [Float32(0.0) for _ in range(4)]

                # Two tiles per iteration; the iterations leave the last one or two tiles of
                # the class, so each load of the loop is a tile of the class.
                n_pairs = Int32(0)
                if n_tiles > Int32(1):
                    n_pairs = (n_tiles - Int32(1)) // Int32(2)
                for _ in cutlass.range(n_pairs, unroll=1):
                    w_cur_p = w_cur_p + w_step
                    sf_cur_p = sf_cur_p + sf_step
                    x_cur_p = x_cur_p + x_step
                    nb0, nb1 = Uint32(0), Uint32(0)
                    nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                    ns01, ns23 = _ld_v2_u32(sf_cur_p)
                    if slot_id >= Int32(0):
                        nb0 = _ld_u32(x_cur_p)
                        nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1
                    kt = kt + Int32(_K_CLASSES)
                    w_cur_p = w_cur_p + w_step
                    sf_cur_p = sf_cur_p + sf_step
                    x_cur_p = x_cur_p + x_step
                    nb0, nb1 = Uint32(0), Uint32(0)
                    nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                    ns01, ns23 = _ld_v2_u32(sf_cur_p)
                    if slot_id >= Int32(0):
                        nb0 = _ld_u32(x_cur_p)
                        nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1
                    kt = kt + Int32(_K_CLASSES)

                # With an even number of tiles, two are left: the next load is still in the class.
                if n_tiles - n_pairs * Int32(2) == Int32(2):
                    w_cur_p = w_cur_p + w_step
                    sf_cur_p = sf_cur_p + sf_step
                    x_cur_p = x_cur_p + x_step
                    nb0, nb1 = Uint32(0), Uint32(0)
                    nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                    ns01, ns23 = _ld_v2_u32(sf_cur_p)
                    if slot_id >= Int32(0):
                        nb0 = _ld_u32(x_cur_p)
                        nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1
                    kt = kt + Int32(_K_CLASSES)

                # The last tile of the class. It loads the first tile of the next class of the
                # warp; k_next < 8 when the warp has one.
                if kt < k_tiles:
                    nw0, nw1, nw2, nw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    ns01, ns23 = Uint32(0), Uint32(0)
                    nb0, nb1 = Uint32(0), Uint32(0)
                    if k_next < Int32(_K_CLASSES):
                        if k_next < k_tiles:
                            w_cur_p = (
                                w_cur_p - Uint64(kt) * w_k_stride + Uint64(k_next) * w_k_stride
                            )
                            sf_cur_p = (
                                sf_cur_p - Uint64(kt) * sf_k_stride + Uint64(k_next) * sf_k_stride
                            )
                            x_cur_p = x_cur_p - Uint64(kt * Int32(32)) + Uint64(k_next * Int32(32))
                            nw0, nw1, nw2, nw3 = _ld_v4_u32(w_cur_p)
                            ns01, ns23 = _ld_v2_u32(sf_cur_p)
                            if slot_id >= Int32(0):
                                nb0 = _ld_u32(x_cur_p)
                                nb1 = _ld_u32(x_cur_p + Uint64(16))
                    c0, c1, c2, c3 = _mma_tile(c0, c1, c2, c3, w0, w1, w2, w3, s01, s23, b0, b1)
                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                    s01, s23 = ns01, ns23
                    b0, b1 = nb0, nb1

                class_off = k_class * Int32(544)
                if m0 < cnt:
                    m0_off = class_off + m0 * Int32(68) + gid
                    for wi in cutlass.range_constexpr(4):
                        part[m0_off + Int32(wi * 16)] = c0[wi]
                        part[m0_off + Int32(wi * 16 + 8)] = c2[wi]
                if m1 < cnt:
                    m1_off = class_off + m1 * Int32(68) + gid
                    for wi in cutlass.range_constexpr(4):
                        part[m1_off + Int32(wi * 16)] = c1[wi]
                        part[m1_off + Int32(wi * 16 + 8)] = c3[wi]
                # The registers hold tile k_next if it exists, and the pointers are at it.
                kt = k_next

            cute.arch.sync_threads()

            g_scale = _ld_bf16_to_f32(gs_ptr + Uint64(exp_id) * Uint64(2))
            g_scale = g_scale * Float32(_GLOBAL_SCALE_SHIFT)
            row0_cta = bidx * Int32(64)
            ml = warp
            while ml < cnt:
                base_smem = ml * Int32(68)
                g_idx = Uint64(bidy * Int32(8) + ml)
                slot = _ld_i32(grp_slot_ptr + g_idx * Uint64(4))
                pair_row = pair_ptr + (Uint64(slot) * Uint64(n_dim) + Uint64(row0_cta)) * Uint64(4)
                s0 = Float32(0.0)
                s1 = Float32(0.0)
                for c_i in cutlass.range_constexpr(_K_CLASSES):
                    off = Int32(c_i * 544) + base_smem
                    s0 = s0 + part[off + lane]
                    s1 = s1 + part[off + lane + Int32(32)]
                _st_f32(pair_row + Uint64(lane) * Uint64(4), s0 * g_scale)
                _st_f32(pair_row + Uint64(lane + Int32(32)) * Uint64(4), s1 * g_scale)
                ml = ml + Int32(self.num_warps)

    @cute.jit
    def __call__(
        self,
        act_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        gs_ptr: Uint64,
        grp_exp_ptr: Uint64,
        grp_cnt_ptr: Uint64,
        grp_slot_ptr: Uint64,
        num_grps_ptr: Uint64,
        pair_ptr: Uint64,
        n_dim: Int32,
        k_dim: Int32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda_driver.CUstream,
    ) -> None:
        self.kernel(
            act_ptr,
            w_ptr,
            sf_ptr,
            gs_ptr,
            grp_exp_ptr,
            grp_cnt_ptr,
            grp_slot_ptr,
            num_grps_ptr,
            pair_ptr,
            n_dim,
            k_dim,
        ).launch(grid=(grid_x, grid_y, 1), block=(self.num_warps * 32, 1, 1), stream=stream)


Nvfp4MarlinTcFc2Kernel.kernel.set_name_prefix(
    Nvfp4MarlinTcFc2Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def precompile(device: torch.device) -> None:
    """Compile FC1, FC2 and the pair-grouping kernel on ``device``.

    Call this at load, before CUDA graph capture. A variant that is already compiled is not
    compiled again.
    """
    with torch.cuda.device(device):
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        for num_warps in _NUM_WARPS:
            if ("fc1", num_warps) not in _COMPILED:
                _COMPILED["fc1", num_warps] = cute.compile(
                    Nvfp4MarlinTcFc1Kernel(num_warps),
                    *(Uint64(0),) * 12,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    Float32(1.0),
                    Float32(1.0),
                    Int32(1),
                    Int32(1),
                    stream,
                    options=_COMPILE_OPTIONS,
                )
            if ("fc2", num_warps) not in _COMPILED:
                _COMPILED["fc2", num_warps] = cute.compile(
                    Nvfp4MarlinTcFc2Kernel(num_warps),
                    *(Uint64(0),) * 9,
                    Int32(0),
                    Int32(0),
                    Int32(1),
                    Int32(1),
                    stream,
                    options=_COMPILE_OPTIONS,
                )
        expert_ids = torch.zeros(1, dtype=torch.int32, device=device)
        scores = torch.zeros(1, dtype=torch.float32, device=device)
        tmp_exp = torch.empty(_SORT_BLOCKS[-1], dtype=torch.int32, device=device)
        tmp_flag = torch.empty(_SORT_BLOCKS[-1], dtype=torch.int32, device=device)
        grp_exp = torch.empty(1, dtype=torch.int32, device=device)
        grp_cnt = torch.empty(1, dtype=torch.int32, device=device)
        grp_tok = torch.empty(_GROUP_PAIRS, dtype=torch.int32, device=device)
        grp_slot = torch.empty(_GROUP_PAIRS, dtype=torch.int32, device=device)
        grp_scr = torch.empty(_GROUP_PAIRS, dtype=torch.float32, device=device)
        num_grps = torch.empty(1, dtype=torch.int32, device=device)
        for block in _SORT_BLOCKS:
            _group_pairs_kernel[(1,)](
                expert_ids,
                scores,
                tmp_exp,
                tmp_flag,
                grp_exp,
                grp_cnt,
                grp_tok,
                grp_slot,
                grp_scr,
                num_grps,
                1,
                topk=1,
                num_local=1,
                ep_offset=0,
                BS=block,
                num_warps=4 if block <= 256 else 8,
            )


def _compiled(kind: str, grid_ctas: int) -> Any:
    """Return the compiled ``kind`` launcher for a grid of ``grid_ctas`` CTAs.

    The width of a CTA follows the size of the grid. A small grid runs 8 warps per CTA, so
    more warps divide the K classes of each CTA. A large grid runs 4 warps per CTA, so more
    CTAs fit on each SM. Both widths sum the same K classes in the same order, so the width
    changes no bit.
    """
    num_warps = 8 if grid_ctas < _WIDE_CTA_MAX_GRID else 4
    launcher = _COMPILED.get((kind, num_warps))
    if launcher is None:
        raise RuntimeError(
            f"the {kind} TC expert kernel with {num_warps} warps is not compiled; "
            "call precompile() at load"
        )
    return launcher


def run(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    up_global_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
    ep_rank: int,
    clamp: float,
    workspace: Any,
) -> torch.Tensor:
    """Return the FP32 ``[M, latent]`` sum of the routed experts over the top-k slots.

    ``workspace`` is an ``Nvfp4MarlinTcMoeWorkspace`` of ``ops/gemm/nvfp4_marlin.py``. The
    kernels write each workspace entry before they read it, so the workspace needs no start
    value. FC1 writes zeros to the pair buffer before FC2 stores the local pairs in it.
    The sum over the slots of each token is ``torch.sum`` over that buffer, so its order
    depends only on the shape and is the order of the Marlin branch. A token row gets the
    same bits at every M and with any other rows in the step.
    """
    num_tokens, latent = x.shape
    topk = expert_ids.shape[1]
    num_slots = num_tokens * topk
    num_local, _, inter = up_weight.shape
    # An upper bound of the group count: each expert has at most one group that is not
    # full. At least one group row, so that FC1 always writes the zeros of the pair buffer.
    max_groups = max(1, min(num_slots, num_local + num_slots // _GROUP_PAIRS))
    fc1_tiles, fc2_tiles = inter // _TILE_N, latent // _TILE_N
    fc1 = _compiled("fc1", fc1_tiles * max_groups)
    fc2 = _compiled("fc2", fc2_tiles * max_groups)

    ws = workspace
    block = max(_MIN_SORT_BLOCK, triton.next_power_of_2(num_slots))
    _group_pairs_kernel[(1,)](
        expert_ids.contiguous().view(-1),
        scores.contiguous().view(-1),
        ws.tmp_exp,
        ws.tmp_flag,
        ws.grp_exp,
        ws.grp_cnt,
        ws.grp_tok,
        ws.grp_slot,
        ws.grp_scr,
        ws.num_grps,
        num_slots,
        topk=topk,
        num_local=num_local,
        ep_offset=ep_rank * num_local,
        BS=block,
        num_warps=4 if block <= 256 else 8,
    )

    x = x.contiguous()
    # FP32 result of each token-slot pair, with the pair index token * topk + slot as row,
    # the index that the grouping kernel stores in grp_slot.
    pair = torch.empty((num_slots, latent), dtype=torch.float32, device=x.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    grp_exp, grp_cnt = Uint64(ws.grp_exp.data_ptr()), Uint64(ws.grp_cnt.data_ptr())
    grp_slot, num_grps = Uint64(ws.grp_slot.data_ptr()), Uint64(ws.num_grps.data_ptr())
    activation, pair_ptr = Uint64(ws.activation.data_ptr()), Uint64(pair.data_ptr())
    fc1(
        Uint64(x.data_ptr()),
        Uint64(up_weight.data_ptr()),
        Uint64(up_scale.data_ptr()),
        Uint64(up_global_scale.data_ptr()),
        grp_exp,
        grp_cnt,
        Uint64(ws.grp_tok.data_ptr()),
        grp_slot,
        Uint64(ws.grp_scr.data_ptr()),
        num_grps,
        activation,
        pair_ptr,
        Int32(num_slots),
        Int32(inter),
        Int32(latent),
        Float32(clamp),
        Float32(1.0 / clamp),
        Int32(fc1_tiles),
        Int32(max_groups),
        stream,
    )
    fc2(
        activation,
        Uint64(down_weight.data_ptr()),
        Uint64(down_scale.data_ptr()),
        Uint64(down_global_scale.data_ptr()),
        grp_exp,
        grp_cnt,
        grp_slot,
        num_grps,
        pair_ptr,
        Int32(latent),
        Int32(inter),
        Int32(fc2_tiles),
        Int32(max_groups),
        stream,
    )
    # The same sum over the slots as the Marlin branch of Nvfp4MarlinExperts. It runs on the
    # current stream and reads no value on the host, so a CUDA graph captures it.
    return pair.view(num_tokens, topk, latent).sum(1, dtype=torch.float32)
