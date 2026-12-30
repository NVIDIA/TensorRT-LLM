# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed experts on Marlin NVFP4 banks for steps with many tokens, on Hopper (SM90).

The kernels read the Marlin MoE banks of ``ops/gemm/nvfp4_marlin.py`` as they are: int64
``[E, K/16, N]`` E2M1 words, int32 ``[E, K/16, N/4]`` S0E5M3 scale bytes and BF16 ``[E]``
global scales. They decode each weight to BF16 in registers, exactly for every E4M3 block
scale, and multiply on BF16 tensor cores with ``wgmma.mma_async`` in its register-A form: the
decoded weights are the A operand, and the activations of a block of token-slot pairs are
the B operand in shared memory. The sums are in FP32.

The kernels take the routing of ``_marlin_route_align`` in ``ops/gemm/nvfp4_marlin.py``: the
pairs of each local expert in blocks of ``block_m`` positions, in ascending pair index, with
the pair count at the padding positions. `run` launches three kernels:

1. FC1, a persistent kernel over the tiles (block of pairs, 128 columns of ``inter``). It
   stores ``bf16(clamped_relu2(h) * score)`` of each pair in the activation buffer, at the
   position of the pair in the routing, and zeros at the padding positions. The activation
   rounds at the same points as the one of the TC expert kernels in ``tc_moe.py``.
2. FC2, the same kernel over the tiles (block of pairs, 64 or 128 columns of ``latent``),
   on the activation buffer. It stores the FP32 result of each pair in the row of the pair
   buffer at the pair index ``token * topk + slot``. A pair is in one block, a column is in
   one tile, and the kernel does not split K, so each element has one writer and FC2 has no
   atomics.
3. A Triton kernel adds the rows of the local slots of each token in FP32, in the slot order
   0 to ``topk - 1``. A slot routed to another EP rank adds nothing.

The order of each sum depends only on the shape, so each run gives the same bits, with or
without a CUDA graph. `run` allocates its buffers on the current stream on each call. Call
`precompile` at load, before CUDA graph capture. `run` raises RuntimeError for a kernel that
`precompile` did not compile.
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

__all__ = ["BLOCK_MS", "precompile", "run"]

#: Pairs per block of the routing, and for each the (warpgroups, K step, pipeline stages) of
#: FC1 and of FC2. One warpgroup computes 64 output columns of a tile. A small block keeps the
#: weight tiles in flight, a large one applies each decoded weight to more pairs.
_CONFIGS: dict[int, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    16: ((2, 128, 4), (1, 128, 4)),
    32: ((2, 128, 4), (1, 128, 4)),
    48: ((2, 64, 6), (1, 128, 4)),
    64: ((2, 64, 5), (2, 64, 5)),
    96: ((2, 64, 6), (2, 64, 6)),
    128: ((2, 64, 5), (2, 64, 5)),
}
#: The pairs per block that `precompile` compiles kernels for.
BLOCK_MS = tuple(_CONFIGS)
#: 2^-112, exact in FP32. The decoded weight holds a factor 2^-7 and the Marlin global scale a
#: factor 2^119; this factor cancels the two.
_GLOBAL_SCALE_SHIFT = 1.9259299443872359e-34
#: Descriptor bits of a K-major SWIZZLE_128B shared-memory B operand: base offset 0, stride
#: byte offset 1024 (encoded 0x40) and layout type 1.
_WGMMA_DESC_SW128 = 0x4000004000000000
#: Row strides in bytes of the epilogue buffer: 16-byte aligned, and 4 banks more than a
#: multiple of 32 banks, so the stores of the accumulators have no bank conflicts.
_EPI_STRIDE_BF16 = {1: 144, 2: 272}
_EPI_STRIDE_F32 = {1: 272, 2: 528}
#: Bytes of the scale slab of one pipeline stage, so each stage stride is a multiple of 1 KiB.
_SSF_STAGE_BYTES = 1024
#: Shared memory that one SM90 SM can give its CTAs.
_SM90_SMEM_PER_SM = 232448
#: Columns of one program of the slot sum, and its warps.
_SUM_BLOCK = 512
_SUM_WARPS = 4
#: Compile options of FC1 and FC2.
_COMPILE_OPTIONS = "--opt-level 3 --gpu-arch sm_90a"
#: Compiled FC1 and FC2 launchers, keyed by (FC1 or not, pairs per block).
_COMPILED: dict[tuple[bool, int], Any] = {}


def _smem_bytes(block_m: int, num_wg: int, bk: int, num_stages: int, is_fc1: bool) -> int:
    """Return the 16-byte rounded shared memory of one CTA of a configuration."""
    stage_bytes = block_m * bk * 2 + (bk // 16) * num_wg * 512 + _SSF_STAGE_BYTES
    epi_bytes = block_m * (_EPI_STRIDE_BF16 if is_fc1 else _EPI_STRIDE_F32)[num_wg]
    meta_off = (max(num_stages * stage_bytes, epi_bytes) + 15) // 16 * 16
    meta_bytes = (2 if is_fc1 else 1) * block_m * 4
    return (meta_off + meta_bytes + 15) // 16 * 16


def _ctas_per_sm(block_m: int, num_wg: int, bk: int, num_stages: int, is_fc1: bool) -> int:
    """Return the CTAs per SM that the register and shared-memory budgets of a config allow."""
    by_smem = max(1, _SM90_SMEM_PER_SM // _smem_bytes(block_m, num_wg, bk, num_stages, is_fc1))
    if num_wg == 1:
        by_reg = 8 if block_m <= 16 else 6 if block_m <= 32 else 4 if block_m <= 64 else 2
        return min(by_smem, by_reg)
    by_reg = 4 if block_m <= 32 else 3 if block_m <= 64 else 2
    return min(by_smem, by_reg)


def _smem_carveout(block_m: int, num_wg: int, bk: int, num_stages: int, is_fc1: bool) -> int:
    """Return the shared-memory carveout in percent that fits the resident CTAs of a config."""
    per_sm = _smem_bytes(block_m, num_wg, bk, num_stages, is_fc1) * _ctas_per_sm(
        block_m, num_wg, bk, num_stages, is_fc1
    )
    for limit, carveout in ((128, 60), (160, 75), (192, 85)):
        if per_sm <= limit * 1024:
            return carveout
    return 100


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
def _st_v2_u32(addr: Uint64, v0: Uint32, v1: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Uint64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4_f32(
    addr: Uint64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_smem_u32(addr: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_smem_i32(addr: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.s32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_smem_v2_u32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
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
def _ld_smem_v2_f32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(Float32.mlir_type, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_smem_v4_f32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_smem_i32(addr: Uint32, v: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.s32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_smem_u16(addr: Uint32, v: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.shared.u16 [$0], h;\n\t}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_smem_f32(addr: Uint32, v: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16(smem_addr: Uint32, gmem_addr: Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip), Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_l2_256b(smem_addr: Uint32, gmem_addr: Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip), Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_zfill(
    smem_addr: Uint32, gmem_addr: Uint64, src_size: Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit_group(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_group(n: cutlass.Constexpr, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"cp.async.wait_group {int(n)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wgmma_fence(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "wgmma.fence.sync.aligned;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wgmma_commit_group(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "wgmma.commit_group.sync.aligned;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wgmma_wait_group(n: cutlass.Constexpr, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"wgmma.wait_group.sync.aligned {int(n)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wgmma_m64nxk16_f32_bf16_rs(
    desc_b: Uint64,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    d_list,
    *,
    loc=None,
    ip=None,
):
    """Issue ``wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16`` with A in registers.

    N is twice the number of accumulators, B is K-major in shared memory, and the result adds
    to the accumulators.
    """
    n_d = len(d_list)
    outs = ",".join(["=f"] * n_d)
    tied = ",".join(str(i) for i in range(n_d))
    d_regs = ", ".join(f"${i}" for i in range(n_d))
    asm = (
        f"wgmma.mma_async.sync.aligned.m64n{n_d * 2}k16.f32.bf16.bf16 "
        f"{{{d_regs}}}, {{${n_d}, ${n_d + 1}, ${n_d + 2}, ${n_d + 3}}}, ${n_d + 4}, 1, 1, 1, 0;"
    )
    args = (
        [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3)]
        + [Uint64(desc_b).ir_value(loc=loc, ip=ip)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in d_list]
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * n_d),
        args,
        asm,
        f"{outs},r,r,r,r,l,{tied}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(n_d)
    ]


@dsl_user_op
def _unpack_marlin_sf_to_bf16x2(s_u32: Uint32, prmt_sel: Uint32, *, loc=None, ip=None) -> Uint32:
    """Decode two S0E5M3 scale bytes of a Marlin scale word to a BF16 pair, each times 2^119.

    ``prmt_sel`` picks the two bytes. Each byte, shifted left by 4, is a BF16 with the value of
    the scale times 2^-105, or zero. Two exact power-of-two multiplications by 2^127 and 2^97
    give the scale times 2^119. The decode is exact for zero and for every subnormal and
    normal E4M3 block scale.
    """
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(s_u32).ir_value(loc=loc, ip=ip), Uint32(prmt_sel).ir_value(loc=loc, ip=ip)],
            """{
            .reg .b32 q, m, t, c1, c2;
            mov.b32 c1, 0x7F007F00;
            mov.b32 c2, 0x70007000;
            prmt.b32 q, $1, 0, $2;
            shr.u32 m, q, 4;
            mul.rn.bf16x2 t, m, c1;
            mul.rn.bf16x2 $0, t, c2;
            }""",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_marlin_w32_to_bf16x2(w: Uint32, s_lohi_bf16x2: Uint32, *, loc=None, ip=None):
    """Decode one Marlin word of eight E2M1 values to the four BF16x2 registers of an A fragment.

    The bit operations place each E2M1 value in a BF16 with the value times 2^-126. The
    multiplication by the scale pair {s_lo, s_hi}, which holds 2^119, gives w * s * 2^-7
    exactly. The shifts use the FMA and ALU pipes, as the TC expert kernels do.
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
def _unpack_marlin_w32_to_bf16x2_alu(w: Uint32, s_lohi_bf16x2: Uint32, *, loc=None, ip=None):
    """The decode of `_unpack_marlin_w32_to_bf16x2` with all left shifts on the ALU pipe.

    ``shf.l.clamp`` with a zero low word shifts as ``shl`` for shifts below 32. With 64 or
    more pairs per block, the tensor cores keep the FMA pipe busy with address arithmetic.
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
        shf.l.clamp.b32 q1, 0, $4, 4;
        shr.b32 t1, $4, 2;
        and.b32 t1, t1, m_exp;
        lop3.b32 r1, q1, m_sgn, t1, 0xea;
        mul.rn.bf16x2 $1, r1, s_hi2;
        shf.l.clamp.b32 q2, 0, $4, 8;
        shf.l.clamp.b32 t2, 0, $4, 2;
        and.b32 t2, t2, m_exp;
        lop3.b32 r2, q2, m_sgn, t2, 0xea;
        mul.rn.bf16x2 $2, r2, s_lo2;
        shf.l.clamp.b32 q0, 0, $4, 12;
        shf.l.clamp.b32 t0, 0, $4, 6;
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
def _clamped_relu2_scaled_bf16(
    val: Float32, score: Float32, clamp: Float32, inv_clamp: Float32, *, loc=None, ip=None
) -> Uint32:
    """Return ``bf16(bf16(c * c) * score)`` in the low 16 bits, for one FP32 value ``val``.

    Here ``a = bf16(relu(val))``, ``z = a * inv_clamp`` and ``c = bf16(clamp * tanh(z))``, with
    ``tanh.approx.f32``; for ``z < 1/16`` the kernel uses ``c = a``. This is the activation of
    the TC expert kernels, element by element.
    """
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Float32(score).ir_value(loc=loc, ip=ip),
                Float32(clamp).ir_value(loc=loc, ip=ip),
                Float32(inv_clamp).ir_value(loc=loc, ip=ip),
            ],
            """{
            .reg .b16 h;
            .reg .f32 a, z, c, sq, o;
            .reg .pred p;
            cvt.rn.relu.bf16.f32 h, $1;
            cvt.f32.bf16 a, h;
            mul.f32 z, a, $4;
            setp.lt.f32 p, z, 0f3d800000;
            mov.f32 c, a;
            @!p tanh.approx.f32 c, z;
            @!p mul.f32 c, c, $3;
            cvt.rn.bf16.f32 h, c;
            cvt.f32.bf16 c, h;
            mul.rn.f32 sq, c, c;
            cvt.rn.bf16.f32 h, sq;
            cvt.f32.bf16 sq, h;
            mul.f32 o, sq, $2;
            cvt.rn.bf16.f32 h, o;
            cvt.u32.u16 $0, h;
            }""",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class Nvfp4MarlinWgmmaMoeKernel:
    """FC1 or FC2 of the routed experts; a persistent CTA loops over (block of pairs, N tile).

    A CTA of ``num_wg`` warpgroups computes ``64 * num_wg`` output columns for the
    ``block_m`` pairs of one block. Each K step of ``bk`` loads the Marlin weight and scale
    tiles and the activation rows of the block into one stage of a ring of ``num_stages``
    shared-memory stages with ``cp.async``. The warpgroups decode the weights into the A
    registers of ``wgmma.m64n{block_m}k16`` and multiply them with the activation tile. All K
    steps of a tile add to the same FP32 accumulators in K order. The epilogue goes through
    shared memory so that each warp stores whole rows:

    * FC1 stores the BF16 activation of each pair at its position in the routing, and zeros
      at the padding positions.
    * FC2 stores the FP32 result of each pair in the row of the pair buffer at its pair index,
      and nothing at the padding positions.
    """

    def __init__(self, block_m: int, num_wg: int, bk: int, num_stages: int, is_fc1: bool) -> None:
        self.block_m = block_m
        self.num_wg = num_wg
        self.bn = num_wg * 64
        self.num_threads = num_wg * 128
        self.bk = bk
        self.k_locs = bk // 16  # Marlin K tiles of 16 per K step: 4 or 8
        self.k_halves = bk // 64  # 128-byte activation slabs per row and K step: 1 or 2
        self.num_stages = num_stages
        self.is_fc1 = is_fc1
        # With one warpgroup, wgmma.wait_group 1 after the first MMA of a stage frees the
        # previous stage for the whole CTA, so the CTA prefetches S - 1 stages. With two, the
        # stage two back is free when a stage starts, so the CTA prefetches S - 2.
        self.late_prefetch = num_wg == 1
        self.prefetch_stages = num_stages - 1 if self.late_prefetch else num_stages - 2
        self.use_alu_shift = block_m >= 64

        # One stage: [activation slab(s), weight tiles, scales], 1 KiB aligned.
        self.sb_half_bytes = block_m * 128
        self.sb_stage_bytes = self.k_halves * self.sb_half_bytes
        self.sw_rd_step = num_wg * 512  # bytes of one Marlin K tile of the CTA's columns
        self.sw_half_bytes = 4 * self.sw_rd_step
        self.sw_stage_bytes = self.k_halves * self.sw_half_bytes
        self.off_sw = self.sb_stage_bytes
        self.off_ssf = self.off_sw + self.sw_stage_bytes
        self.stage_stride = self.off_ssf + _SSF_STAGE_BYTES
        self.stage_total = num_stages * self.stage_stride

        self.epi_stride = (_EPI_STRIDE_BF16 if is_fc1 else _EPI_STRIDE_F32)[num_wg]
        epi_bytes = block_m * self.epi_stride
        # Per-block metadata after the stages: the activation row (FC1) or the pair index
        # (FC2) of each position, -1 for padding, and the score of each position (FC1).
        self.off_meta = (max(self.stage_total, epi_bytes) + 15) // 16 * 16
        self.off_scr = self.off_meta + block_m * 4
        self.total_smem_bytes = _smem_bytes(block_m, num_wg, bk, num_stages, is_fc1)
        self.total_smem_u32 = self.total_smem_bytes // 4
        self.min_blocks_per_mp = _ctas_per_sm(block_m, num_wg, bk, num_stages, is_fc1)
        self.preferred_smem_carveout = _smem_carveout(block_m, num_wg, bk, num_stages, is_fc1)
        self.rows_per_iter = self.num_threads // 8  # activation rows that one pass loads
        self.iters_b = (block_m + self.rows_per_iter - 1) // self.rows_per_iter

    @cute.jit
    def _issue_stage_cp_async(
        self,
        wr_base: Uint32,
        sw_wr_off: Uint32,
        ssf_wr_off: Uint32,
        sb_wr_off0: Uint32,
        is_sf_loader,
        tid: Int32,
        w_ld_ptr: Uint64,
        w_half_stride: Uint64,
        sf_ld_ptr: Uint64,
        act_base_ptr: Uint64,
        act_row_offs,
        act_valid_mask: Uint32,
        h_row_stride_u64: Uint64,
    ) -> None:
        """Issue the 16-byte ``cp.async`` loads of one K step into the stage at ``wr_base``."""
        # Weights: one or two coalesced 16-byte loads per thread.
        _cp_async_cg_16_l2_256b(wr_base + sw_wr_off, w_ld_ptr)
        if cutlass.const_expr(self.k_halves == 2):
            _cp_async_cg_16_l2_256b(
                wr_base + sw_wr_off + Uint32(self.sw_half_bytes), w_ld_ptr + w_half_stride
            )
        # Scales: 16, 32 or 64 threads load the scale bytes of the CTA's columns.
        if is_sf_loader:
            _cp_async_cg_16(wr_base + ssf_wr_off, sf_ld_ptr)
        # Activations: SWIZZLE_128B BF16 rows; FC2 reads consecutive positions of the
        # activation buffer, FC1 the token rows of the block, zero-filled for padding.
        if cutlass.const_expr(not self.is_fc1):
            h_p = act_base_ptr
            for it in cutlass.range_constexpr(self.iters_b):
                need_guard = (it + 1) * self.rows_per_iter > self.block_m
                guard_thr = (self.block_m - it * self.rows_per_iter) * 8
                dst0 = wr_base + sb_wr_off0 + Uint32(it * self.rows_per_iter * 128)
                if cutlass.const_expr(not need_guard) or (tid < Int32(guard_thr)):
                    _cp_async_cg_16(dst0, h_p)
                    if cutlass.const_expr(self.k_halves == 2):
                        _cp_async_cg_16(dst0 + Uint32(self.sb_half_bytes), h_p + Uint64(128))
                if cutlass.const_expr(it + 1 < self.iters_b):
                    h_p = h_p + h_row_stride_u64
        else:
            for it in cutlass.range_constexpr(self.iters_b):
                need_guard = (it + 1) * self.rows_per_iter > self.block_m
                guard_thr = (self.block_m - it * self.rows_per_iter) * 8
                dst0 = wr_base + sb_wr_off0 + Uint32(it * self.rows_per_iter * 128)
                if cutlass.const_expr(not need_guard) or (tid < Int32(guard_thr)):
                    g_p = act_base_ptr + Uint64(act_row_offs[it])
                    v_bit = (act_valid_mask >> Uint32(it)) & Uint32(1)
                    sz = Int32(v_bit << Uint32(4))  # 16 bytes for a pair, 0 for padding
                    _cp_async_cg_16_zfill(dst0, g_p, sz)
                    if cutlass.const_expr(self.k_halves == 2):
                        _cp_async_cg_16_zfill(
                            dst0 + Uint32(self.sb_half_bytes), g_p + Uint64(128), sz
                        )

    @cute.jit
    def _unpack_and_wgmma_step(
        self,
        k_loc: cutlass.Constexpr,
        st_base: Uint32,
        sw_rd_off: Uint32,
        ssf_rd_off: Uint32,
        sf_prmt_sel: Uint32,
        desc_b_cur: Uint64,
        acc,
        skip_wait: cutlass.Constexpr = False,
    ):
        """Decode one Marlin K tile of 16 into A fragments and issue ``wgmma.m64n{BM}k16``."""
        w_u32 = _ld_smem_u32(st_base + sw_rd_off + Uint32(k_loc * self.sw_rd_step))
        s_u32 = _ld_smem_u32(st_base + ssf_rd_off + Uint32(k_loc * self.bn))
        sf_bf16 = _unpack_marlin_sf_to_bf16x2(s_u32, sf_prmt_sel)
        if cutlass.const_expr(not skip_wait):
            _wgmma_wait_group(1)
        if cutlass.const_expr(self.use_alu_shift):
            a0, a1, a2, a3 = _unpack_marlin_w32_to_bf16x2_alu(w_u32, sf_bf16)
        else:
            a0, a1, a2, a3 = _unpack_marlin_w32_to_bf16x2(w_u32, sf_bf16)
        _wgmma_fence()
        desc_off = (k_loc * 2) if k_loc < 4 else ((self.sb_half_bytes >> 4) + (k_loc - 4) * 2)
        acc = _wgmma_m64nxk16_f32_bf16_rs(desc_b_cur + Uint64(desc_off), a0, a1, a2, a3, acc)
        _wgmma_commit_group()
        return acc

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        gs_ptr: Uint64,
        scores_ptr: Uint64,
        sorted_ids_ptr: Uint64,
        block_exp_ptr: Uint64,
        num_padded_ptr: Uint64,
        out_ptr: Uint64,
        num_pairs: Int32,
        num_local_experts: Int32,
        topk: Int32,
        n_dim: Int32,
        k_dim: Int32,
        clamp_val: Float32,
        inv_clamp_val: Float32,
        grid_n: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        grid_size, _, _ = cute.arch.grid_dim()

        # One 1 KiB aligned slab, so that the SWIZZLE_128B base offset of each stage is 0.
        smem = SmemAllocator()
        smem_slab = smem.allocate_tensor(
            Uint32, cute.make_layout((self.total_smem_u32,)), byte_alignment=1024
        )
        smem_base = Uint32(smem_slab.iterator.toint())
        smem_stage_end = smem_base + Uint32(self.stage_total)

        bm = self.block_m
        # The positions of the local blocks; the blocks of the remote pairs come after them.
        n_pad = _ld_i32(num_padded_ptr)
        total_tiles = (n_pad // Int32(bm)) * grid_n

        wg_i = (tid >> Int32(7)) if cutlass.const_expr(self.num_wg == 2) else Int32(0)
        warp = (tid >> Int32(5)) & Int32(3)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        tid4 = lane & Int32(3)

        # Per-thread weight write and read offsets inside a stage.
        if cutlass.const_expr(self.num_wg == 2):
            w_kloc = tid >> Int32(6)
            w_wg_ld = (tid >> Int32(5)) & Int32(1)
            w_chk = tid & Int32(31)
            sw_wr_off = Uint32(self.off_sw) + Uint32(
                w_kloc * Int32(1024) + w_wg_ld * Int32(512) + w_chk * Int32(16)
            )
            sw_rd_off = Uint32(self.off_sw) + Uint32(
                wg_i * Int32(512) + lane * Int32(16) + warp * Int32(4)
            )
        else:
            w_kloc = tid >> Int32(5)
            w_wg_ld = Int32(0)
            w_chk = tid & Int32(31)
            sw_wr_off = Uint32(self.off_sw) + Uint32(w_kloc * Int32(512) + w_chk * Int32(16))
            sw_rd_off = Uint32(self.off_sw) + Uint32(lane * Int32(16) + warp * Int32(4))

        # Per-thread scale write and read offsets inside a stage.
        sf_chunks_per_kloc = self.bn // 16
        sf_shift = 2 if cutlass.const_expr(self.num_wg == 1) else 3
        sf_num_thr = self.k_locs * sf_chunks_per_kloc
        # With two warpgroups, 16 pairs and K step 64, warps 0-3 load the activations, so
        # warp 4 loads the scales.
        sf_warp_lo = (
            128 if cutlass.const_expr(self.num_wg == 2 and bm == 16 and self.bk == 64) else 0
        )
        is_sf_loader = (tid >= Int32(sf_warp_lo)) and (tid < Int32(sf_warp_lo + sf_num_thr))
        sf_t = tid - Int32(sf_warp_lo)
        sf_kloc = sf_t >> Int32(sf_shift)
        sf_c16 = sf_t & Int32(sf_chunks_per_kloc - 1)
        ssf_wr_off = Uint32(self.off_ssf) + Uint32(sf_kloc * Int32(self.bn) + sf_c16 * Int32(16))
        sf_prmt_sel = Uint32(0x2404) + Uint32((warp & Int32(1)) * Int32(0x1010))
        ssf_rd_off = Uint32(self.off_ssf) + Uint32(
            wg_i * Int32(64) + gid * Int32(8) + (warp >> Int32(1)) * Int32(4)
        )

        # Per-thread activation write offset inside a stage (SWIZZLE_128B).
        m_row0 = tid >> Int32(3)
        c8_b = tid & Int32(7)
        sw_c8_b = c8_b ^ (m_row0 & Int32(7))
        sb_wr_off0 = Uint32(m_row0 * Int32(128) + sw_c8_b * Int32(16))

        k_tiles = k_dim // Int32(16)
        num_kb = k_dim // Int32(self.bk)
        k_bytes = k_dim * Int32(2)
        w_kt_stride = n_dim * Int32(8)
        w_half_stride = Uint64(n_dim * Int32(32))
        w_stage_stride = Uint64(n_dim * Int32(self.k_locs * 8))
        sf_stage_stride = Uint64(n_dim * Int32(self.k_locs))
        act_stage_step = Uint64(self.bk * 2)
        h_row_stride_u64 = Uint64(Int32(self.rows_per_iter) * k_bytes)
        n_acc = bm // 2
        n_grp = bm // 8
        meta = smem_base + Uint32(self.off_meta)
        scr_meta = smem_base + Uint32(self.off_scr)

        tile_id = bid
        while tile_id < total_tiles:
            # Consecutive tiles share a block, so the CTAs that run at the same time read the
            # same activation rows from L2.
            m_blk = tile_id // grid_n
            cta_n = tile_id - m_blk * grid_n
            exp_id = _ld_i32(block_exp_ptr + Uint64(m_blk) * Uint64(4))
            if exp_id >= Int32(0) and exp_id < num_local_experts:
                if tid < Int32(bm):
                    pair = _ld_i32(sorted_ids_ptr + Uint64(m_blk * Int32(bm) + tid) * Uint64(4))
                    if pair < num_pairs:
                        if cutlass.const_expr(self.is_fc1):
                            _st_smem_i32(meta + Uint32(tid * Int32(4)), pair // topk)
                            scr = _ld_f32(scores_ptr + Uint64(pair) * Uint64(4))
                            _st_smem_f32(scr_meta + Uint32(tid * Int32(4)), scr)
                        else:
                            _st_smem_i32(meta + Uint32(tid * Int32(4)), pair)
                    else:
                        _st_smem_i32(meta + Uint32(tid * Int32(4)), Int32(-1))
                        if cutlass.const_expr(self.is_fc1):
                            _st_smem_f32(scr_meta + Uint32(tid * Int32(4)), Float32(0.0))
                cute.arch.sync_threads()

                w_exp = w_ptr + Uint64(exp_id) * Uint64(k_tiles) * Uint64(w_kt_stride)
                sf_exp = sf_ptr + Uint64(exp_id) * Uint64(k_tiles) * Uint64(n_dim)
                w_ld_ptr = (
                    w_exp
                    + Uint64(w_kloc) * Uint64(w_kt_stride)
                    + Uint64(cta_n) * Uint64(self.sw_rd_step)
                    + Uint64(w_wg_ld * Int32(512) + w_chk * Int32(16))
                )
                sf_ld_ptr = (
                    sf_exp
                    + Uint64(sf_kloc) * Uint64(n_dim)
                    + Uint64(cta_n * Int32(self.bn) + sf_c16 * Int32(16))
                )

                # Activation addresses of the block, computed once before the K loop.
                act_row_offs = []
                act_valid_mask = Uint32(0)
                if cutlass.const_expr(not self.is_fc1):
                    act_base_ptr = (
                        x_ptr
                        + Uint64(m_blk * Int32(bm) + m_row0) * Uint64(k_bytes)
                        + Uint64(c8_b * Int32(16))
                    )
                else:
                    act_base_ptr = x_ptr + Uint64(c8_b * Int32(16))
                    for it in cutlass.range_constexpr(self.iters_b):
                        m_r = Int32(it * self.rows_per_iter) + m_row0
                        need_guard = (it + 1) * self.rows_per_iter > bm
                        in_b = m_r < Int32(bm)
                        m_r_safe = m_r if (cutlass.const_expr(not need_guard) or in_b) else Int32(0)
                        tr = _ld_smem_i32(meta + Uint32(m_r_safe * Int32(4)))
                        vr = (tr >= Int32(0)) and (cutlass.const_expr(not need_guard) or in_b)
                        sr = tr if vr else Int32(0)
                        act_row_offs.append(Uint32(sr * k_bytes))
                        if vr:
                            act_valid_mask = act_valid_mask | Uint32(1 << it)

                # Prologue: load the first P stages.
                wr_base = smem_base
                for p in cutlass.range_constexpr(self.prefetch_stages):
                    if Int32(p) < num_kb:
                        self._issue_stage_cp_async(
                            wr_base,
                            sw_wr_off,
                            ssf_wr_off,
                            sb_wr_off0,
                            is_sf_loader,
                            tid,
                            w_ld_ptr,
                            w_half_stride,
                            sf_ld_ptr,
                            act_base_ptr,
                            act_row_offs,
                            act_valid_mask,
                            h_row_stride_u64,
                        )
                        w_ld_ptr = w_ld_ptr + w_stage_stride
                        if is_sf_loader:
                            sf_ld_ptr = sf_ld_ptr + sf_stage_stride
                        act_base_ptr = act_base_ptr + act_stage_step
                    _cp_async_commit_group()
                    wr_base = wr_base + Uint32(self.stage_stride)

                acc = [Float32(0.0) for _ in range(n_acc)]
                desc_b_0 = Uint64((smem_base >> Uint32(4)) & Uint32(0x3FFF)) | Uint64(
                    _WGMMA_DESC_SW128
                )
                desc_b_step = Uint64(self.stage_stride >> 4)
                desc_b_cur = desc_b_0
                st_base = smem_base
                kb_i = Int32(0)

                while kb_i < num_kb:
                    # Wait for the oldest stage and keep P - 1 stages in flight.
                    _cp_async_wait_group(self.prefetch_stages - 1)
                    cute.arch.sync_threads()

                    if cutlass.const_expr(not self.late_prefetch):
                        if kb_i + Int32(self.prefetch_stages) < num_kb:
                            self._issue_stage_cp_async(
                                wr_base,
                                sw_wr_off,
                                ssf_wr_off,
                                sb_wr_off0,
                                is_sf_loader,
                                tid,
                                w_ld_ptr,
                                w_half_stride,
                                sf_ld_ptr,
                                act_base_ptr,
                                act_row_offs,
                                act_valid_mask,
                                h_row_stride_u64,
                            )
                            w_ld_ptr = w_ld_ptr + w_stage_stride
                            if is_sf_loader:
                                sf_ld_ptr = sf_ld_ptr + sf_stage_stride
                            act_base_ptr = act_base_ptr + act_stage_step
                        _cp_async_commit_group()

                    for k_loc in cutlass.range_constexpr(self.k_locs):
                        if cutlass.const_expr(self.late_prefetch and k_loc == 1):
                            # The wait frees the previous stage for all threads of the CTA.
                            _wgmma_wait_group(1)
                            if kb_i + Int32(self.prefetch_stages) < num_kb:
                                self._issue_stage_cp_async(
                                    wr_base,
                                    sw_wr_off,
                                    ssf_wr_off,
                                    sb_wr_off0,
                                    is_sf_loader,
                                    tid,
                                    w_ld_ptr,
                                    w_half_stride,
                                    sf_ld_ptr,
                                    act_base_ptr,
                                    act_row_offs,
                                    act_valid_mask,
                                    h_row_stride_u64,
                                )
                                w_ld_ptr = w_ld_ptr + w_stage_stride
                                if is_sf_loader:
                                    sf_ld_ptr = sf_ld_ptr + sf_stage_stride
                                act_base_ptr = act_base_ptr + act_stage_step
                            _cp_async_commit_group()
                            acc = self._unpack_and_wgmma_step(
                                k_loc,
                                st_base,
                                sw_rd_off,
                                ssf_rd_off,
                                sf_prmt_sel,
                                desc_b_cur,
                                acc,
                                skip_wait=True,
                            )
                        else:
                            acc = self._unpack_and_wgmma_step(
                                k_loc,
                                st_base,
                                sw_rd_off,
                                ssf_rd_off,
                                sf_prmt_sel,
                                desc_b_cur,
                                acc,
                                skip_wait=False,
                            )

                    st_base = st_base + Uint32(self.stage_stride)
                    desc_b_cur = desc_b_cur + desc_b_step
                    if st_base == smem_stage_end:
                        st_base = smem_base
                        desc_b_cur = desc_b_0
                    wr_base = wr_base + Uint32(self.stage_stride)
                    if wr_base == smem_stage_end:
                        wr_base = smem_base
                    kb_i = kb_i + Int32(1)

                # Drain the MMAs and the loads before the epilogue reuses the stages.
                _wgmma_wait_group(0)
                _cp_async_wait_group(0)
                cute.arch.sync_threads()

                g_scale = _ld_bf16_to_f32(gs_ptr + Uint64(exp_id) * Uint64(2)) * Float32(
                    _GLOBAL_SCALE_SHIFT
                )

                # Accumulator g of a thread: column r_lo or r_hi of the tile, position m0 or m1.
                r_lo = wg_i * Int32(64) + warp * Int32(16) + gid
                r_hi = r_lo + Int32(8)
                for g in cutlass.range_constexpr(n_grp):
                    m0 = Int32(g * 8) + tid4 * Int32(2)
                    m1 = m0 + Int32(1)
                    v0 = acc[4 * g + 0] * g_scale
                    v1 = acc[4 * g + 1] * g_scale
                    v2 = acc[4 * g + 2] * g_scale
                    v3 = acc[4 * g + 3] * g_scale
                    row0_off = Uint32(m0 * Int32(self.epi_stride))
                    row1_off = Uint32(m1 * Int32(self.epi_stride))
                    if cutlass.const_expr(self.is_fc1):
                        scr0, scr1 = _ld_smem_v2_f32(scr_meta + Uint32(m0 * Int32(4)))
                        h0 = _clamped_relu2_scaled_bf16(v0, scr0, clamp_val, inv_clamp_val)
                        h1 = _clamped_relu2_scaled_bf16(v1, scr1, clamp_val, inv_clamp_val)
                        h2 = _clamped_relu2_scaled_bf16(v2, scr0, clamp_val, inv_clamp_val)
                        h3 = _clamped_relu2_scaled_bf16(v3, scr1, clamp_val, inv_clamp_val)
                        _st_smem_u16(smem_base + row0_off + Uint32(r_lo * Int32(2)), h0)
                        _st_smem_u16(smem_base + row1_off + Uint32(r_lo * Int32(2)), h1)
                        _st_smem_u16(smem_base + row0_off + Uint32(r_hi * Int32(2)), h2)
                        _st_smem_u16(smem_base + row1_off + Uint32(r_hi * Int32(2)), h3)
                    else:
                        _st_smem_f32(smem_base + row0_off + Uint32(r_lo * Int32(4)), v0)
                        _st_smem_f32(smem_base + row1_off + Uint32(r_lo * Int32(4)), v1)
                        _st_smem_f32(smem_base + row0_off + Uint32(r_hi * Int32(4)), v2)
                        _st_smem_f32(smem_base + row1_off + Uint32(r_hi * Int32(4)), v3)

                cute.arch.sync_threads()

                # Row stores: 8 groups of threads, each group stores whole rows, 8 bytes (FC1)
                # or 16 bytes (FC2) per thread.
                if cutlass.const_expr(self.num_wg == 2):
                    row_grp = tid >> Int32(5)
                    col_lane = lane
                else:
                    row_grp = tid >> Int32(4)
                    col_lane = tid & Int32(15)

                m_local = row_grp
                while m_local < Int32(bm):
                    row = _ld_smem_i32(meta + Uint32(m_local * Int32(4)))
                    if cutlass.const_expr(self.is_fc1):
                        dst_addr = (
                            out_ptr
                            + Uint64(m_blk * Int32(bm) + m_local) * Uint64(n_dim * Int32(2))
                            + Uint64(cta_n * Int32(self.bn * 2) + col_lane * Int32(8))
                        )
                        if row >= Int32(0):
                            epi_row = smem_base + Uint32(
                                m_local * Int32(self.epi_stride) + col_lane * Int32(8)
                            )
                            b0, b1 = _ld_smem_v2_u32(epi_row)
                            _st_v2_u32(dst_addr, b0, b1)
                        else:
                            _st_v2_u32(dst_addr, Uint32(0), Uint32(0))
                    else:
                        if row >= Int32(0):
                            epi_row = smem_base + Uint32(
                                m_local * Int32(self.epi_stride) + col_lane * Int32(16)
                            )
                            v0, v1, v2, v3 = _ld_smem_v4_f32(epi_row)
                            # The row of the pair in the pair buffer; only this thread writes
                            # these four elements.
                            pair_addr = out_ptr + (
                                Uint64(row) * Uint64(n_dim)
                                + Uint64(cta_n * Int32(self.bn) + col_lane * Int32(4))
                            ) * Uint64(4)
                            _st_v4_f32(pair_addr, v0, v1, v2, v3)
                    m_local = m_local + Int32(8)

            tile_id = tile_id + grid_size
            if tile_id < total_tiles:
                cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        sf_ptr: Uint64,
        gs_ptr: Uint64,
        scores_ptr: Uint64,
        sorted_ids_ptr: Uint64,
        block_exp_ptr: Uint64,
        num_padded_ptr: Uint64,
        out_ptr: Uint64,
        num_pairs: Int32,
        num_local_experts: Int32,
        topk: Int32,
        n_dim: Int32,
        k_dim: Int32,
        clamp_val: Float32,
        inv_clamp_val: Float32,
        grid_n: Int32,
        num_ctas: Int32,
        stream: cuda_driver.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            w_ptr,
            sf_ptr,
            gs_ptr,
            scores_ptr,
            sorted_ids_ptr,
            block_exp_ptr,
            num_padded_ptr,
            out_ptr,
            num_pairs,
            num_local_experts,
            topk,
            n_dim,
            k_dim,
            clamp_val,
            inv_clamp_val,
            grid_n,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
            preferred_smem_carveout=self.preferred_smem_carveout,
        )


Nvfp4MarlinWgmmaMoeKernel.kernel.set_name_prefix(
    Nvfp4MarlinWgmmaMoeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@triton.jit(
    do_not_specialize=["topk", "first_local", "num_local", "cols"],
    do_not_specialize_on_alignment=["expert_ids_ptr", "pair_ptr", "out_ptr"],
)
def _sum_local_slots_kernel(
    expert_ids_ptr,
    pair_ptr,
    out_ptr,
    topk,
    first_local,
    num_local,
    cols,
    BLOCK: tl.constexpr,
):
    """Add the FP32 pair rows of the local slots of one token, in slot order.

    Program (token, j) sums ``BLOCK`` columns starting at ``j * BLOCK``. A slot whose expert
    is not local reads nothing and adds zero, so its row of the pair buffer, which FC2 does not
    write, is never read.
    """
    token = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = offs < cols
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for slot in range(topk):
        pair = token * topk + slot
        expert = tl.load(expert_ids_ptr + pair).to(tl.int32) - first_local
        local = (expert >= 0) & (expert < num_local)
        acc += tl.load(pair_ptr + pair * cols + offs, mask=in_row & local, other=0.0)
    tl.store(out_ptr + token * cols + offs, acc, mask=in_row)


def precompile(device: torch.device) -> None:
    """Compile FC1 and FC2 for each block size of `BLOCK_MS`, and the slot sum, on ``device``.

    Call this at load, before CUDA graph capture. A variant that is already compiled is not
    compiled again. The slot sum compiles at a launch on a one-token input.
    """
    with torch.cuda.device(device):
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        for block_m, configs in _CONFIGS.items():
            for is_fc1, (num_wg, bk, num_stages) in zip((True, False), configs):
                if (is_fc1, block_m) in _COMPILED:
                    continue
                _COMPILED[is_fc1, block_m] = cute.compile(
                    Nvfp4MarlinWgmmaMoeKernel(block_m, num_wg, bk, num_stages, is_fc1),
                    *(Uint64(0),) * 9,
                    Int32(1),
                    Int32(1),
                    Int32(1),
                    Int32(128),
                    Int32(128),
                    Float32(1.0),
                    Float32(1.0),
                    Int32(1),
                    Int32(1),
                    stream,
                    options=_COMPILE_OPTIONS,
                )
        expert_ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
        pair = torch.zeros((1, _SUM_BLOCK), dtype=torch.float32, device=device)
        out = torch.empty((1, _SUM_BLOCK), dtype=torch.float32, device=device)
        _sum_local_slots_kernel[(1, 1)](
            expert_ids, pair, out, 1, 0, 1, _SUM_BLOCK, BLOCK=_SUM_BLOCK, num_warps=_SUM_WARPS
        )


def _compiled(is_fc1: bool, block_m: int) -> Any:
    launcher = _COMPILED.get((is_fc1, block_m))
    if launcher is None:
        kind = "FC1" if is_fc1 else "FC2"
        raise RuntimeError(
            f"the {kind} WGMMA expert kernel for {block_m} pairs per block is not compiled; "
            "call precompile() at load"
        )
    return launcher


def run(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    local_scores: torch.Tensor,
    sorted_ids: torch.Tensor,
    block_experts: torch.Tensor,
    num_padded: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    up_global_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
    ep_rank: int,
    clamp: float,
    block_m: int,
    num_sms: int,
) -> torch.Tensor:
    """Return the FP32 ``[M, latent]`` sum of the routed experts over the top-k slots.

    ``local_scores``, ``sorted_ids``, ``block_experts`` and ``num_padded`` are the routing of
    ``_marlin_route_align`` with blocks of ``block_m`` pairs; ``local_scores`` is FP32
    ``[M, topk]``. The persistent kernels launch at most as many CTAs as fit on ``num_sms``
    SMs at once.
    """
    num_tokens, latent = x.shape
    topk = expert_ids.shape[1]
    num_pairs = num_tokens * topk
    num_local, _, inter = up_weight.shape
    fc1, fc2 = _compiled(True, block_m), _compiled(False, block_m)
    fc1_cfg, fc2_cfg = _CONFIGS[block_m]
    # The routing holds the local blocks first; its length bounds their positions.
    positions = sorted_ids.numel()
    blocks = triton.cdiv(positions, block_m)
    grid_n1, grid_n2 = inter // (64 * fc1_cfg[0]), latent // (64 * fc2_cfg[0])
    ctas1 = min(blocks * grid_n1, num_sms * _ctas_per_sm(block_m, *fc1_cfg, True))
    ctas2 = min(blocks * grid_n2, num_sms * _ctas_per_sm(block_m, *fc2_cfg, False))

    x = x.contiguous()
    expert_ids = expert_ids.contiguous()
    activation = torch.empty((positions, inter), dtype=torch.bfloat16, device=x.device)
    pair = torch.empty((num_pairs, latent), dtype=torch.float32, device=x.device)
    out = torch.empty((num_tokens, latent), dtype=torch.float32, device=x.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    sorted_ptr, blocks_ptr = Uint64(sorted_ids.data_ptr()), Uint64(block_experts.data_ptr())
    padded_ptr, act_ptr = Uint64(num_padded.data_ptr()), Uint64(activation.data_ptr())
    fc1(
        Uint64(x.data_ptr()),
        Uint64(up_weight.data_ptr()),
        Uint64(up_scale.data_ptr()),
        Uint64(up_global_scale.data_ptr()),
        Uint64(local_scores.data_ptr()),
        sorted_ptr,
        blocks_ptr,
        padded_ptr,
        act_ptr,
        Int32(num_pairs),
        Int32(num_local),
        Int32(topk),
        Int32(inter),
        Int32(latent),
        Float32(clamp),
        Float32(1.0 / clamp),
        Int32(grid_n1),
        Int32(max(1, ctas1)),
        stream,
    )
    fc2(
        act_ptr,
        Uint64(down_weight.data_ptr()),
        Uint64(down_scale.data_ptr()),
        Uint64(down_global_scale.data_ptr()),
        Uint64(0),
        sorted_ptr,
        blocks_ptr,
        padded_ptr,
        Uint64(pair.data_ptr()),
        Int32(num_pairs),
        Int32(num_local),
        Int32(topk),
        Int32(latent),
        Int32(inter),
        Float32(0.0),
        Float32(0.0),
        Int32(grid_n2),
        Int32(max(1, ctas2)),
        stream,
    )
    _sum_local_slots_kernel[(num_tokens, triton.cdiv(latent, _SUM_BLOCK))](
        expert_ids,
        pair,
        out,
        topk,
        ep_rank * num_local,
        num_local,
        latent,
        BLOCK=_SUM_BLOCK,
        num_warps=_SUM_WARPS,
    )
    return out
