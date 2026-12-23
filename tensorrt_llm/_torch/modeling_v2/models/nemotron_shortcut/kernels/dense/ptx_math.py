# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 instructions with a fixed rounding for CuTe DSL kernels that reproduce ATen bit for bit.

An explicit ``.rn`` modifier keeps the assembler from contracting a multiply and an add into
one FMA, so each operation rounds exactly where the PyTorch reference rounds.
"""

import os

from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# Enables Hopper/Blackwell programmatic dependent launch (PDL) overlap across dense ops.
# Defaults to on ("1"). Set TRTLLM_ENABLE_PDL=0 to disable PDL for profiling or debugging.
ENABLE_PDL = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"


def _f32(op: str, *args, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip) for a in args],
            op,
            ",".join(["=f"] + ["f"] * len(args)),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return _f32("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return _f32("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return _f32("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def rsqrt_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    """CUDA's ``rsqrtf``, which ``torch.rsqrt`` calls for FP32."""
    return _f32("rsqrt.approx.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def tanh_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return _f32("tanh.approx.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def cluster_address(smem_ptr, rank, *, loc=None, ip=None) -> Int32:
    """The address of this CTA's shared-memory ``smem_ptr`` in cluster CTA ``rank``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value(), Int32(rank).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def store_cluster_f32(address, value: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[
            Int32(address).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.shared::cluster.f32 [$0], $1;",
        constraints="r,f",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
