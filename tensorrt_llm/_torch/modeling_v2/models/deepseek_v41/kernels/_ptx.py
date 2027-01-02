# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX helpers shared by the DSpark SM107 CuTe DSL kernels (W2 argmax, persistent Markov chain, small-M GEMM)."""

from cutlass import Float32, Int32, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.kernel import _asm


@dsl_user_op
def mbar_wait(mbar_addr: Int32, phase: Int32, *, loc=None, ip=None):
    _asm(
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip), Int32(phase).ir_value(loc=loc, ip=ip)],
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [$0], $1, 10000000;\n"
        "@!P1 bra.uni LAB_WAIT;\n"
        "}",
        "r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def not_le_f32(cmax: Float32, best: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [Float32(cmax).ir_value(loc=loc, ip=ip), Float32(best).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.gtu.f32 p, $1, $2;\nselp.s32 $0, 1, 0, p;\n}",
            "=r, f, f",
            result=T.i32(),
            loc=loc,
            ip=ip,
            pure=True,
        )
    )


@dsl_user_op
def tmem_ld_x16_issue(taddr: Int32, *, loc=None, ip=None):
    f32 = T.f32()
    regs = ", ".join(f"${k}" for k in range(16))
    text = f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [$16];"
    res = _asm(
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        text,
        ",".join(["=f"] * 16 + ["r"]),
        result=llvm.StructType.get_literal([f32] * 16),
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(f32, res, [k], loc=loc, ip=ip)) for k in range(16)]


@dsl_user_op
def tmem_wait_ld(*, loc=None, ip=None):
    _asm([], "tcgen05.wait::ld.sync.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None):
    _asm([], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm([], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _sts_v4(addr: Int32, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None):
    _asm(
        [Int32(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r, r, r, r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_smem(*, loc=None, ip=None):
    _asm([], "fence.proxy.async.shared::cta;", "", loc=loc, ip=ip)
