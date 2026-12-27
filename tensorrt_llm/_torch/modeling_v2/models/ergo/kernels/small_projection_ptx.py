# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
"""PTX primitives for the SM103 projection kernels.

The tcgen05 MMA wrapper follows vLLM's Apache-2.0 vllm/cute_utils/_tcgen05.py (commit bded28aa).
"""

from __future__ import annotations

from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64, cute
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .paged_attention_ptx import NVVM_CTA_GROUP_MAP, _asm, _ir, _tmem_ptr


@dsl_user_op
def tma_load_2d(
    dst: Int32, tensor_map: Int64, c0: Int32, c1: Int32, bar: Int32, *, loc=None, ip=None
) -> None:
    """Load a tile into shared memory with the default L2 policy."""
    _asm(
        None,
        _ir((Int32(dst), Int64(tensor_map), Int32(c0), Int32(c1), Int32(bar)), loc, ip),
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [$0], [$1, {$2, $3}], [$4];",
        "r,l,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mma_ss_f16(
    d_tmem: Int32,
    a_desc: Uint64,
    b_desc: Uint64,
    idesc: Uint32,
    enable_input_d: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Issue one BF16 MMA with both operands in shared memory."""
    with cute.arch.elect_one():
        nvvm.tcgen05_mma(
            nvvm.Tcgen05MMAKind.F16,
            NVVM_CTA_GROUP_MAP[1],
            _tmem_ptr(d_tmem, loc=loc, ip=ip),
            Uint64(a_desc).ir_value(loc=loc, ip=ip),
            Uint64(b_desc).ir_value(loc=loc, ip=ip),
            Int32(idesc).ir_value(loc=loc, ip=ip),
            Boolean(enable_input_d).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def tmem_dealloc_at(taddr: Int32, ncols: int, *, loc=None, ip=None) -> None:
    """Release the tensor memory allocation that starts at `taddr`."""
    _asm(
        None,
        _ir((Int32(taddr), Int32(ncols)), loc, ip),
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_g_bf16(addr: Int64, v: Float32, *, loc=None, ip=None) -> None:
    """Round one FP32 accumulator to BF16 and store it in global memory."""
    _asm(
        None,
        _ir((Int64(addr), Float32(v)), loc, ip),
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_for_splits(addr: Int64, splits: Uint32, *, loc=None, ip=None) -> None:
    """Acquire all partials for one output tile. Trap if they do not arrive within 30 s."""
    _asm(
        None,
        _ir((Int64(addr), Uint32(splits)), loc, ip),
        """{
        .reg .pred ready;
        .reg .u32 count;
        .reg .u64 start, elapsed;
        mov.u64 start, %globaltimer;
        SPLIT_WAIT:
        ld.acquire.gpu.global.u32 count, [$0];
        setp.ge.u32 ready, count, $1;
        @ready bra SPLIT_DONE;
        mov.u64 elapsed, %globaltimer;
        sub.u64 elapsed, elapsed, start;
        setp.lt.u64 ready, elapsed, 30000000000;
        @ready bra SPLIT_WAIT;
        trap;
        SPLIT_DONE:
        }""",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def relu2_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """`relu(x)^2` of two FP32 accumulators after their BF16 rounding, squared in FP32, as a BF16 pair."""
    return Uint32(
        _asm(
            T.i32(),
            _ir((Float32(hi), Float32(lo)), loc, ip),
            "{\n\t.reg .b32 b;\n\t.reg .b16 l, h;\n\t.reg .f32 fl, fh;\n\t"
            "cvt.rn.bf16x2.f32 b, $1, $2;\n\tmov.b32 {l, h}, b;\n\t"
            "cvt.f32.bf16 fl, l;\n\tcvt.f32.bf16 fh, h;\n\t"
            "max.NaN.f32 fl, fl, 0f00000000;\n\tmax.NaN.f32 fh, fh, 0f00000000;\n\t"
            "mul.rn.f32 fl, fl, fl;\n\tmul.rn.f32 fh, fh, fh;\n\t"
            "cvt.rn.bf16x2.f32 $0, fh, fl;\n\t}",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )
