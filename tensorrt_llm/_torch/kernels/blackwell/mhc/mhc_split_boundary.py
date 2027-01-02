# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-sized (small M) mHC boundary kernels for DeepSeek-V4.1's lagged hyper-connections.

A V4.1 boundary does two independent things for every token:

* the *critical* half -- the previous sublayer's post update
  ``res[j, h] = post[j] * x[h] + sum_k comb[k, j] * res_prev[k, h]`` (rounded to BF16), the
  collapse with the previous sublayer's ``pre`` (``li[h] = sum_j pre[j] * res[j, h]``, BF16) and
  the next RMSNorm of ``li``. The sublayer that follows only needs this.
* the *coefficients* for the next boundary -- the 24-wide mixer GEMM over the 4 x hidden residual,
  its RMS scale, sigmoid gates and the Sinkhorn-normalized 4x4 ``comb``. Nothing reads them
  until the next boundary, one attention or MoE sublayer later.

:class:`MhcPostCollapseNormKernel` is the critical half as one launch, one CTA per token and one or
more 8-wide column vectors per thread. Its constant inputs are loaded before
``griddepcontrol.wait``, and so is the residual of a post update without ``residual_after_wait``
(an earlier split boundary's output, read by that boundary's coefficient kernel, which releases this
launch no earlier than its own dependency wait); everything else after it. The arithmetic and its
rounding points are those of ``fused_pmap_gemm_fma_ksplit`` (post update, BF16 residual) followed
by ``mhcBigFuseKernel`` phase 2 (lagged collapse of the BF16 residual, BF16 ``li``, sum of squares
of the BF16 values, ``bf16(li * rsqrt * w)``).
"""

from __future__ import annotations

from typing import Literal

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from ..mxfp8_streamk_gemm import StreamKLayout, streamk_column_masks
from ..utils import griddepcontrol_launch_dependents, griddepcontrol_wait
from .mhc_boundary import (
    bf16x2_absmax4,
    bf16x2_hi,
    bf16x2_lo,
    l2_policy,
    ldg_f32,
    ldg_v4_f32,
    ldg_v4_u32,
    ldg_v4_u32_l2,
    ldg_v4_u32_ordered,
    lds_v4_u32,
    mbar_expect_tx,
    mbar_fence_init,
    mbar_init,
    mbar_wait,
    mxfp8_block,
    nvfp4_block,
    pack_bf16x2,
    shfl_xor_u32,
    stg_u8,
    stg_v2_u32,
    stg_v4_u32,
    stg_v4_u32_l2,
)

VEC = 8  # BF16 elements per thread (one 16-byte vector)
HC = 4  # hyper-connection multiplicity
FoldMode = Literal["shared_add", "bf16", "bf16_two"]


@dsl_user_op
def _fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """``fma.rn.f32`` (no reliance on contraction of a separate mul/add)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """``mul.rn.f32`` (kept separate from a following add)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """``add.rn.f32`` (a zero operand is not folded: ``+0.0 + -0.0`` stays ``+0.0``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_f32(pred: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``a if pred != 0 else b`` (preserves ``-0.0`` without control-flow overhead)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int32(pred).ir_value(loc=loc, ip=ip),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $1, 0;\n\tselp.f32 $0, $2, $3, p;\n\t}",
            "=f,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _asm(res, operands, text: str, constraints: str, *, loc=None, ip=None):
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
def _ldg_v4_u32_ordered(addr: Int64, *, loc=None, ip=None) -> tuple[Int32, ...]:
    """Coherent ordered 16-byte global load kept after a preceding PDL dependency wait."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_v4_f32_ordered(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    return tuple(
        Float32(llvm.bitcast(T.f32(), word.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))
        for word in _ldg_v4_u32_ordered(addr, loc=loc, ip=ip)
    )


@dsl_user_op
def _ldg_v4_u32_pred(addr: Int64, pred: Int32, *, loc=None, ip=None) -> tuple[Int32, ...]:
    """Predicated coherent ordered 16-byte global load returning zeros when ``pred == 0``."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\t"
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0;\n\t"
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}",
        "=&r,=&r,=&r,=&r,l,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_u32_ordered(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Ordered 32-bit global load kept after a preceding PDL dependency wait."""
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_f32_ordered(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Ordered FP32 global load."""
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_f32_pred(addr: Int64, pred: Int32, *, loc=None, ip=None) -> Float32:
    """Predicated ordered FP32 global load returning 0.0 when ``pred == 0``."""
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.f32 $0, 0f00000000;\n\t"
            "@p ld.global.f32 $0, [$1];\n\t}",
            "=&f,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_s64_ordered(addr: Int64, *, loc=None, ip=None) -> Int64:
    """Ordered 64-bit signed integer global load."""
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_volatile_v4(addr: Int64, *, loc=None, ip=None):
    """Four 32-bit words at a 16-byte aligned global address, re-read from memory every time."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_volatile_v4_or(
    addr: Int64, use_words: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
):
    """``_ld_volatile_v4`` of ``addr``, or ``w0..w3`` without a load where ``use_words`` != 0."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(use_words).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\t"
        "@!p ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];\n\t"
        "@p mov.b32 $0, $6;\n\t@p mov.b32 $1, $7;\n\t@p mov.b32 $2, $8;\n\t@p mov.b32 $3, $9;\n\t}",
        "=&r,=&r,=&r,=&r,l,r,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_relaxed_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A gpu-scope relaxed load: the L2 value, never an L1 copy."""
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_bf16_as_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """The BF16 at ``addr`` (gpu-scope relaxed load) as FP32, exactly."""
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h, z;\n\t.reg .b32 w;\n\tld.relaxed.gpu.global.b16 h, [$1];\n\t"
            "mov.b16 z, 0;\n\tmov.b32 w, {z, h};\n\tmov.b32 $0, w;\n\t}",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2_bulk(addr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_g2s_hint(
    dst: Int32, src: Int64, size: Int32, bar: Int32, policy: Int64, *, loc=None, ip=None
):
    """``cp.async.bulk`` of ``size`` bytes into this CTA's shared memory with an L2 cache policy."""
    _asm(
        None,
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            Int64(src).ir_value(loc=loc, ip=ip),
            Int32(size).ir_value(loc=loc, ip=ip),
            Int32(bar).ir_value(loc=loc, ip=ip),
            Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_volatile_s64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.b64 $0, [$1];",
            "=l,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_s32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_s64(addr: Int64, value: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(value).ir_value(loc=loc, ip=ip)],
        "st.global.b64 [$0], $1;",
        "l,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_s32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.s32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_async_release_add_u32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """Release add that does not stall the issuing warp (TensorRT-LLM's ``LamportFlags`` arrival)."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.async.release.global.gpu.add.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_release_add_if_u32(addr: Int64, value: Int32, pred: Int32, *, loc=None, ip=None) -> Int32:
    """``atom.release.gpu`` add returning the previous value where ``pred`` != 0 (-1 elsewhere), in
    one predicated asm statement so that no branch merge waits for its return."""
    return Int32(
        _asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(value).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.u32 $0, 0xFFFFFFFF;\n\t"
            "@p atom.release.gpu.global.add.u32 $0, [$1], $2;\n\t}",
            "=&r,l,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _arrive_barrier_1(threads: Int32, *, wait: bool, loc=None, ip=None) -> None:
    """Named barrier 1 over ``threads`` threads: wait for every arrival, or only arrive."""
    _asm(
        None,
        [Int32(threads).ir_value(loc=loc, ip=ip)],
        "barrier.cta.sync 1, $0;" if wait else "barrier.cta.arrive 1, $0;",
        "r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bf16x2_neg_zero_to_zero(word: Int32, *, loc=None, ip=None) -> Int32:
    """The two BF16 values of a 32-bit word with each -0.0 replaced by +0.0."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(word).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 t, r;\n\t.reg .pred p;\n\tmov.b32 r, $1;\n\t"
            "and.b32 t, r, 0xffff0000;\n\tsetp.eq.b32 p, t, 0x80000000;\n\t@p and.b32 r, r, 0x0000ffff;\n\t"
            "and.b32 t, r, 0x0000ffff;\n\tsetp.eq.b32 p, t, 0x00008000;\n\t@p and.b32 r, r, 0xffff0000;\n\t"
            "mov.b32 $0, r;\n\t}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_dsmem_f32(smem_addr: Int32, cta_rank: Int32, value: Float32, *, loc=None, ip=None) -> None:
    """Store FP32 ``value`` at this CTA's shared-memory address ``smem_addr`` in cluster CTA ``cta_rank``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int32(cta_rank).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 ra;\n\tmapa.shared::cluster.u32 ra, $0, $1;\n\t"
        "st.shared::cluster.f32 [ra], $2;\n\t}",
        "r,r,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_init(addr: Int32, count: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(count).ir_value(loc=loc, ip=ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_mbar_init_cluster(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _cluster_arrive_relaxed_wait(*, loc=None, ip=None) -> None:
    _asm(
        None,
        [],
        "barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;",
        "~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_try_wait(addr: Int32, parity: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
            # Cluster-scope acquire: the completions come from peer CTAs' st.async.
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.b32 $0, 1, 0, p;\n\t}",
            "=r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_async_dsmem_f32(
    slot: Int32, mbar: Int32, cta_rank: Int32, value: Float32, *, loc=None, ip=None
) -> None:
    """``st.async`` of FP32 ``value`` to shared address ``slot`` of cluster CTA ``cta_rank``,
    completing 4 bytes on that CTA's mbarrier at shared address ``mbar``."""
    _asm(
        None,
        [
            Int32(slot).ir_value(loc=loc, ip=ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
            Int32(cta_rank).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 ra, rb, rv;\n\tmapa.shared::cluster.u32 ra, $0, $2;\n\t"
        "mapa.shared::cluster.u32 rb, $1, $2;\n\tmov.b32 rv, $3;\n\t"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], rv, [rb];\n\t}",
        "r,r,r,f,~{memory}",
        loc=loc,
        ip=ip,
    )


# A 32-bit Lamport slot holding -0.0 has not been written yet.
_NEG_ZERO = -2147483648  # 0x80000000 as int32


class MhcPostCollapseNormKernel:
    """Post update + lagged collapse + RMSNorm for ``M`` tokens (one CTA per token).

    Tensors (all contiguous):
      x       [M, H]      bf16  output of the previous sublayer (after its all-reduce)
      res     [M, 4H]     bf16  previous residual stream (4 copies of H)
      post    [M, 4]      fp32  previous post gates
      comb    [M, 16]     fp32  previous comb, row-major [k][j]
      pre     [M, 4]      fp32  previous sublayer's pre (lagged collapse)
      weight  [1, H]      bf16  RMSNorm weight
      res_out [M, 4H]     bf16  new residual stream (written only with ``post_update``)
      out     [M, H]      bf16  RMSNorm(collapse) -- the next sublayer's input

    ``post_update=False``: ``res`` already is the boundary's residual (a resolved state);
    only the collapse and the norm run and ``x`` / ``post`` / ``comb`` / ``res_out`` are unused.
    ``collapse=False``: only the post update runs (``mHC.post_mapping``); ``pre`` / ``weight`` /
    ``out`` are unused and the residual is read after the dependency wait.
    ``residual_after_wait``: read the residual after the dependency wait even with a post update.
    ``moe_rows``: ``x`` (the shared expert's output) plus the expert rows ``[M, moe_rows, H]`` at
    ``rows_addr``, summed in FP32 from +0 in row order and rounded to BF16 once.
    ``fold_mode``: folds either a second BF16 tensor (``"shared_add"``, 16B-aligned ``[M, H]`` at
    ``rows_addr``) or an unreduced top-k BF16 MoE combine plane (``"bf16"`` / ``"bf16_two"``)
    into ``x``. ``"bf16"`` adds ``x`` in FP32 before rounding to BF16 once; ``"bf16_two"`` rounds
    the routed sum to BF16 first before adding ``x``.
    ``fold_topk`` (1..32): top-k count of the combine plane.
    ``fold_scores``: multiply each expert term by contiguous FP32 ``[M, fold_topk]`` weights at
    ``scores_addr`` (4B aligned, fixed row stride ``fold_topk``).
    ``fold_num_experts`` (> 0): mask out slots whose expert index in ``idx_addr`` (stride
    ``idx_row_elems`` elements, 4B/8B aligned according to ``fold_idx_i32``) lies outside
    ``[0, fold_num_experts)``.
    ``fold_idx_i32``: ``True`` for int32 indices at ``idx_addr``, ``False`` for int64.
    ``staged_ctas``: 0 (residual in registers), or 4/5 CTAs per SM with the residual staged in shared memory; same bits.

    Launch fold operands:
      rows_addr        bf16 base address of combine plane (16B aligned) or shared_add routed
                       tensor (16B aligned); row/k strides ``plane_row_bytes`` /
                       ``plane_k_bytes`` in bytes (16B multiples).
      scores_addr      contiguous fp32 ``[M, fold_topk]`` routing scores (4B aligned).
      idx_addr         int32/int64 expert indices (4B/8B aligned); row stride ``idx_row_elems``
                       in elements.
    """

    def __init__(
        self,
        *,
        hidden: int,
        norm_eps: float,
        use_pdl: bool,
        post_update: bool = True,
        quant: str | None = None,
        l2_residual: bool = False,
        collapse: bool = True,
        vectors: int = 1,
        residual_after_wait: bool = False,
        moe_rows: int = 0,
        fold_mode: FoldMode | None = None,
        fold_topk: int = 0,
        fold_scores: bool = False,
        fold_num_experts: int = 0,
        fold_idx_i32: bool = False,
        fold_shared_live_rows: bool = False,
        streamk_layout: StreamKLayout | None = None,
        staged_ctas: int = 0,
    ):
        if not (post_update or collapse):
            raise ValueError("the kernel needs a post update or a collapse")
        if hidden % (32 * VEC * vectors) or hidden // VEC > 1024:
            raise ValueError(f"unsupported hidden size {hidden}")
        if quant not in (None, "mxfp8", "nvfp4"):
            raise ValueError(f"unsupported output quantization {quant}")
        if fold_mode not in (None, "shared_add", "bf16", "bf16_two"):
            raise ValueError(f"unsupported fold_mode {fold_mode}")
        effective_fold_mode = fold_mode if post_update else None
        is_combine_fold = effective_fold_mode in ("bf16", "bf16_two")
        if is_combine_fold and not (0 < fold_topk <= 32):
            raise ValueError(f"unsupported fold_topk {fold_topk}; expected 1..32")
        if effective_fold_mode is not None and moe_rows > 0:
            raise ValueError("fold_mode and moe_rows are mutually exclusive")
        if streamk_layout and (not post_update or moe_rows or fold_mode):
            raise ValueError("Stream-K requires a plain mHC post update")
        self.streamk_layout = streamk_layout
        self.streamk_masks = (
            streamk_column_masks(streamk_layout, hidden, 64) if streamk_layout else ()
        )
        if streamk_layout and not self.streamk_masks:
            raise ValueError("Stream-K mHC requires a one-row Swap-AB grid")
        self.hidden = hidden
        # Also write ``out`` quantized for its consumer, byte for byte what the native quantizer
        # returns for the M rows:
        # "mxfp8": torch.ops.trtllm.mxfp8_quantize(out, True), E4M3 [M, H] at ``q_addr`` and UE8M0
        #     scales in the 128x4 swizzled layout at ``sf_addr`` (padding rows zeroed in-kernel);
        # "nvfp4": fp4_quantize(out, global scale at ``scale_addr``, 16, False, False), E2M1
        #     [M, H / 2] at ``q_addr`` and row-major E4M3 scales [M, H / 16] at ``sf_addr``.
        self.quant = quant
        # 8-wide vectors per thread: more than one leaves registers for several tokens per SM.
        self.vectors = vectors
        self.threads = hidden // VEC // vectors
        self.num_warps = self.threads // 32
        self.norm_eps = float(norm_eps)
        self.use_pdl = use_pdl
        self.post_update = post_update
        self.store_residual = True
        # Keep the new residual in L2 for its readers (the coefficient half, the next boundary) and
        # read the previous one, whose last reader this kernel is, as first to evict.
        self.l2_residual = l2_residual
        self.collapse = collapse
        self.residual_after_wait = residual_after_wait
        self.moe_rows = moe_rows
        self.fold_mode = effective_fold_mode
        self.fold_topk = int(fold_topk) if is_combine_fold else 0
        self.fold_scores = bool(fold_scores) and self.fold_topk > 0
        self.fold_num_experts = int(fold_num_experts) if self.fold_topk > 0 else 0
        self.fold_idx_i32 = bool(fold_idx_i32)
        self.fold_shared_live_rows = bool(fold_shared_live_rows) and is_combine_fold
        # Cluster boundaries exchange the RMSNorm partials with st.async on an mbarrier per CTA.
        self.mbar_exchange = False
        if staged_ctas not in (0, 4, 5):
            raise ValueError(f"unsupported staged_ctas {staged_ctas}")
        self.staged = staged_ctas > 0
        self.staged_ctas = staged_ctas
        if self.staged and (
            vectors != 4
            or not post_update
            or not collapse
            or moe_rows
            or effective_fold_mode not in (None, "shared_add")
            or streamk_layout
            or HC * hidden * 2 > 46 * 1024
        ):
            raise ValueError(
                "the staged critical half takes 4 vectors of a collapse with a plain or (routed, shared) input"
            )

    @cute.jit
    def __call__(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        rows_addr: Int64,
        scores_addr: Int64,
        idx_addr: Int64,
        plane_row_bytes: Int64,
        plane_k_bytes: Int64,
        idx_row_elems: Int64,
        shared_live_word_addr: Int64,
        shared_live_rows: Int32,
        stream,
    ) -> None:
        m = cute.size(gRes, mode=[0])
        copy_bf16 = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_f32 = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            Float32,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        store_bf16 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
        )
        self.kernel(
            gX,
            gRes,
            gPost,
            gComb,
            gPre,
            gW,
            gResOut,
            gOut,
            q_addr,
            sf_addr,
            scale_addr,
            rows_addr,
            scores_addr,
            idx_addr,
            plane_row_bytes,
            plane_k_bytes,
            idx_row_elems,
            shared_live_word_addr,
            shared_live_rows,
            copy_bf16,
            copy_f32,
            store_bf16,
        ).launch(
            grid=[m, 1, 1],
            block=[self.threads, 1, 1],
            smem=self._smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
            **self._launch_bounds(),
        )

    def _smem_bytes(self) -> int:
        """Dynamic shared memory: the RMSNorm partials, and when staged the token's residual and its mbarrier, with the
        alignment padding of both allocations."""
        if not self.staged:
            return self.num_warps * 4
        return (HC * self.hidden * 2 + 16 + 128) + (self.num_warps * 4 + 16)

    def _launch_bounds(self) -> dict:
        """The staged kernel caps its registers so that ``staged_ctas`` CTAs share an SM."""
        if not self.staged:
            return {}
        return {"max_number_threads": [self.threads, 1, 1], "min_blocks_per_mp": self.staged_ctas}

    @cute.kernel
    def kernel(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        rows_addr: Int64,
        scores_addr: Int64,
        idx_addr: Int64,
        plane_row_bytes: Int64,
        plane_k_bytes: Int64,
        idx_row_elems: Int64,
        shared_live_word_addr: Int64,
        shared_live_rows: Int32,
        copy_bf16: cute.CopyAtom,
        copy_f32: cute.CopyAtom,
        store_bf16: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        if const_expr(self.vectors > 1 or self.staged):
            self._kernel_vectors(
                tok,
                tidx,
                gX,
                gRes,
                gPost,
                gComb,
                gPre,
                gW,
                gResOut,
                gOut,
                q_addr,
                sf_addr,
                scale_addr,
                rows_addr,
                scores_addr,
                idx_addr,
                plane_row_bytes,
                plane_k_bytes,
                idx_row_elems,
                shared_live_word_addr,
                shared_live_rows,
            )
        else:
            self._kernel_single(
                tok,
                tidx,
                gX,
                gRes,
                gPost,
                gComb,
                gPre,
                gW,
                gResOut,
                gOut,
                q_addr,
                sf_addr,
                scale_addr,
                rows_addr,
                scores_addr,
                idx_addr,
                plane_row_bytes,
                plane_k_bytes,
                idx_row_elems,
                shared_live_word_addr,
                shared_live_rows,
                copy_bf16,
                copy_f32,
                store_bf16,
            )

    @cute.jit
    def _kernel_single(
        self,
        tok,
        tidx,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        rows_addr: Int64,
        scores_addr: Int64,
        idx_addr: Int64,
        plane_row_bytes: Int64,
        plane_k_bytes: Int64,
        idx_row_elems: Int64,
        shared_live_word_addr: Int64,
        shared_live_rows: Int32,
        copy_bf16: cute.CopyAtom,
        copy_f32: cute.CopyAtom,
        store_bf16: cute.CopyAtom,
    ) -> None:
        vecs: cutlass.Constexpr = self.hidden // VEC

        gRes_v = cute.logical_divide(gRes, (None, VEC))
        gX_v = cute.logical_divide(gX, (None, VEC))
        gResOut_v = cute.logical_divide(gResOut, (None, VEC))
        gOut_v = cute.logical_divide(gOut, (None, VEC))
        gW_v = cute.logical_divide(gW, (None, VEC))
        gPost_v = cute.logical_divide(gPost, (None, 4))
        gComb_v = cute.logical_divide(gComb, (None, 4))
        gPre_v = cute.logical_divide(gPre, (None, 4))

        # ---- inputs not produced by the kernel this one depends on ----
        # With the post update and without residual_after_wait the residual is an earlier split
        # boundary's output, complete when this launch starts (see mHC.split_hc_lagged). Otherwise
        # the launch just before may have written it (Engram gate, post mapping, mega_mhc): it is
        # read after the dependency wait.
        r_bf = cute.make_rmem_tensor(cute.make_layout((HC, VEC), stride=(VEC, 1)), BFloat16)
        res_early: cutlass.Constexpr = (
            self.post_update and self.collapse and not self.residual_after_wait
        )
        if const_expr(res_early and self.l2_residual):
            first = l2_policy("evict_first")
            row = gRes.iterator.toint() + (Int64(tok) * (HC * self.hidden) + Int64(tidx) * VEC) * 2
            for j in cutlass.range_constexpr(HC):
                words = ldg_v4_u32_l2(row + j * self.hidden * 2, first)
                r_words = cute.recast_tensor(r_bf[j, None], Int32)
                for i in cutlass.range_constexpr(VEC // 2):
                    r_words[i] = Int32(words[i])
        elif const_expr(res_early):
            for j in cutlass.range_constexpr(HC):
                cute.copy(copy_bf16, gRes_v[tok, (None, j * vecs + tidx)], r_bf[j, None])
        w_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        if const_expr(self.collapse):
            cute.copy(copy_bf16, gW_v[0, (None, tidx)], w_bf)
        gscale = Float32(0.0)
        if const_expr(self.quant == "nvfp4"):
            gscale = ldg_f32(scale_addr)

        if const_expr(self.use_pdl):
            griddepcontrol_wait()
        if const_expr(not res_early):
            for j in cutlass.range_constexpr(HC):
                cute.copy(copy_bf16, gRes_v[tok, (None, j * vecs + tidx)], r_bf[j, None])

        x_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        if const_expr(self.post_update and self.fold_mode is not None):
            valid_mask = self._load_fold_valid_mask(tok, tidx % 32, idx_addr, idx_row_elems)
            shared_live = self._load_shared_live(tok, shared_live_word_addr, shared_live_rows)
            x_words = cute.recast_tensor(x_bf, Int32)
            words = self._fold_x_words(
                tok,
                tidx,
                gX,
                rows_addr,
                scores_addr,
                plane_row_bytes,
                plane_k_bytes,
                valid_mask,
                shared_live,
            )
            for i in cutlass.range_constexpr(VEC // 2):
                x_words[i] = Int32(words[i])
        elif const_expr(self.post_update and self.moe_rows > 0):
            x_words = cute.recast_tensor(x_bf, Int32)
            words = self._moe_x_words(tok, tidx, gX, rows_addr)
            for i in cutlass.range_constexpr(VEC // 2):
                x_words[i] = Int32(words[i])
        elif const_expr(self.streamk_layout is not None):
            x_words = cute.recast_tensor(x_bf, Int32)
            words = self._streamk_x_words(tok, tidx, gX)
            for i in cutlass.range_constexpr(VEC // 2):
                x_words[i] = Int32(words[i])
        elif const_expr(self.post_update):
            cute.copy(copy_bf16, gX_v[tok, (None, tidx)], x_bf)
        pre, post, comb = self._load_coefficients(tok, gPost_v, gComb_v, gPre_v, copy_f32)
        self._boundary(
            tok,
            tidx,
            tidx,
            1,
            x_bf,
            r_bf,
            w_bf,
            pre,
            post,
            comb,
            gResOut_v,
            gOut_v,
            store_bf16,
            self.use_pdl,
            q_addr,
            sf_addr,
            gscale,
        )

    @cute.jit
    def _kernel_vectors(
        self,
        tok,
        tidx,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        rows_addr: Int64,
        scores_addr: Int64,
        idx_addr: Int64,
        plane_row_bytes: Int64,
        plane_k_bytes: Int64,
        idx_row_elems: Int64,
        shared_live_word_addr: Int64,
        shared_live_rows: Int32,
    ) -> None:
        """``kernel`` with ``vectors`` 8-wide vectors per thread, ``tidx + i * threads``.

        The update, collapse and norm run stream by stream with the same rounding points; only the
        partition of the sum of squares (each thread's vectors in order first) differs.
        """
        H = self.hidden
        V = self.vectors
        T = self.threads
        warp = tidx // 32
        lane = tidx % 32
        res_early: cutlass.Constexpr = (
            self.post_update and self.collapse and not self.residual_after_wait
        )
        row = Int64(tok) * (HC * H)
        policy = Int64(0)
        if const_expr(self.l2_residual):
            policy = l2_policy("evict_first")

        def load_residual(i):
            base = gRes.iterator.toint() + (row + Int64(tidx + i * T) * VEC) * 2
            if const_expr(self.l2_residual and res_early):
                return [ldg_v4_u32_l2(base + j * H * 2, policy) for j in range(HC)]
            return [ldg_v4_u32(base + j * H * 2) for j in range(HC)]

        smem = SmemAllocator()
        s_res = Int32(0)
        bar = Int32(0)
        if const_expr(self.staged):
            # Thread 0 bulk-copies the token's residual, one stream per copy, completing on ``bar``.
            s_res = smem.allocate(HC * H * 2 + 16, 128).toint()
            bar = s_res + HC * H * 2
            if tidx == 0:
                mbar_init(bar, 1)
                mbar_fence_init()
            cute.arch.sync_threads()

        r = []
        if const_expr(res_early and self.staged):
            if tidx == 0:
                self._stage_residual(gRes.iterator.toint() + row * 2, s_res, bar)
        elif const_expr(res_early):
            r = [load_residual(i) for i in range(V)]
        w = []
        if const_expr(self.collapse and not self.staged):
            w = [ldg_v4_u32(gW.iterator.toint() + Int64(tidx + i * T) * VEC * 2) for i in range(V)]
        gscale = Float32(0.0)
        if const_expr(self.quant == "nvfp4"):
            gscale = ldg_f32(scale_addr)

        if const_expr(self.use_pdl):
            griddepcontrol_wait()
        if const_expr(not res_early and self.staged):
            if tidx == 0:
                self._stage_residual(gRes.iterator.toint() + row * 2, s_res, bar)
        elif const_expr(not res_early):
            r = [load_residual(i) for i in range(V)]
        x = []
        if const_expr(self.post_update and self.fold_mode is not None):
            valid_mask = self._load_fold_valid_mask(tok, lane, idx_addr, idx_row_elems)
            shared_live = self._load_shared_live(tok, shared_live_word_addr, shared_live_rows)
            x = [
                self._fold_x_words(
                    tok,
                    tidx + i * T,
                    gX,
                    rows_addr,
                    scores_addr,
                    plane_row_bytes,
                    plane_k_bytes,
                    valid_mask,
                    shared_live,
                )
                for i in range(V)
            ]
        elif const_expr(self.post_update and self.moe_rows > 0):
            x = [self._moe_x_words(tok, tidx + i * T, gX, rows_addr) for i in range(V)]
        elif const_expr(self.streamk_layout is not None):
            x = [self._streamk_x_words(tok, tidx + i * T, gX) for i in range(V)]
        elif const_expr(self.post_update):
            x = [
                ldg_v4_u32(gX.iterator.toint() + (Int64(tok) * H + Int64(tidx + i * T) * VEC) * 2)
                for i in range(V)
            ]
        pre = ldg_v4_f32(gPre.iterator.toint() + Int64(tok) * 16)
        post = (Float32(0.0),) * 4
        comb = [(Float32(0.0),) * 4] * HC
        if const_expr(self.post_update):
            post = ldg_v4_f32(gPost.iterator.toint() + Int64(tok) * 16)
            comb = [
                ldg_v4_f32(gComb.iterator.toint() + Int64(tok) * 64 + k * 16) for k in range(HC)
            ]

        if const_expr(self.staged):
            mbar_wait(bar, 0)

        # Per vector: new_r[j] = post[j] * x + sum_k comb[k][j] * r[k] (FP32, then BF16), stored
        # stream by stream; li = sum_j pre[j] * new_r[j] in the same order (FP32, then BF16).
        last = Int64(0)
        if const_expr(self.l2_residual):
            last = l2_policy("evict_last")
        li = []
        for i in cutlass.range_constexpr(V):
            if const_expr(self.staged):
                # one vector's residual at a time from shared memory keeps the register count down
                r.append(
                    [lds_v4_u32(s_res + (k * H + (tidx + i * T) * VEC) * 2) for k in range(HC)]
                )
            rf = [[bf16x2_lo(r[i][k][p]) for p in range(VEC // 2)] for k in range(HC)]
            rh = [[bf16x2_hi(r[i][k][p]) for p in range(VEC // 2)] for k in range(HC)]
            acc = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                if const_expr(self.post_update):
                    words = []
                    for p in cutlass.range_constexpr(VEC // 2):
                        lo_x = bf16x2_lo(x[i][p])
                        hi_x = bf16x2_hi(x[i][p])
                        a_lo = _mul(post[j], lo_x)
                        a_hi = _mul(post[j], hi_x)
                        for k in cutlass.range_constexpr(HC):
                            a_lo = _fma(comb[k][j], rf[k][p], a_lo)
                            a_hi = _fma(comb[k][j], rh[k][p], a_hi)
                        words.append(pack_bf16x2(a_lo, a_hi))
                    dst = gResOut.iterator.toint() + (row + j * H + Int64(tidx + i * T) * VEC) * 2
                    if const_expr(self.l2_residual):
                        stg_v4_u32_l2(dst, words, last)
                    else:
                        stg_v4_u32(dst, words)
                else:
                    words = [r[i][j][p] for p in range(VEC // 2)]
                if const_expr(self.collapse):
                    for p in cutlass.range_constexpr(VEC // 2):
                        for h in cutlass.range_constexpr(2):
                            vf = bf16x2_lo(words[p]) if h == 0 else bf16x2_hi(words[p])
                            if const_expr(j == 0):
                                acc[2 * p + h] = _mul(pre[0], vf)
                            else:
                                acc[2 * p + h] = _fma(pre[j], vf, acc[2 * p + h])
            if const_expr(self.collapse):
                li.append([pack_bf16x2(acc[2 * p], acc[2 * p + 1]) for p in range(VEC // 2)])

        if const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()
        if const_expr(self.collapse):
            sum_sq = Float32(0.0)
            for i in cutlass.range_constexpr(V):
                for p in cutlass.range_constexpr(VEC // 2):
                    for h in cutlass.range_constexpr(2):
                        lf = bf16x2_lo(li[i][p]) if h == 0 else bf16x2_hi(li[i][p])
                        sum_sq = _fma(lf, lf, sum_sq)
            sum_sq = cute.arch.warp_reduction_sum(sum_sq)
            red = smem.allocate_tensor(
                Float32, cute.make_layout((self.num_warps,)), byte_alignment=16
            )
            if lane == 0:
                red[warp] = sum_sq
            cute.arch.sync_threads()
            total = Float32(0.0)
            for wi in cutlass.range_constexpr(self.num_warps):
                total = total + red[wi]
            rstd = cute.math.rsqrt(total / Float32(H) + Float32(self.norm_eps))
            if const_expr(self.staged):
                w = [
                    ldg_v4_u32(gW.iterator.toint() + Int64(tidx + i * T) * VEC * 2)
                    for i in range(V)
                ]
            for i in cutlass.range_constexpr(V):
                vi = tidx + i * T
                out_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
                for p in cutlass.range_constexpr(VEC // 2):
                    for h in cutlass.range_constexpr(2):
                        lf = bf16x2_lo(li[i][p]) if h == 0 else bf16x2_hi(li[i][p])
                        wf = bf16x2_lo(w[i][p]) if h == 0 else bf16x2_hi(w[i][p])
                        out_bf[2 * p + h] = _mul(_mul(lf, rstd), wf).to(BFloat16)
                o_words = cute.recast_tensor(out_bf, Int32)
                stg_v4_u32(
                    gOut.iterator.toint() + (Int64(tok) * H + Int64(vi) * VEC) * 2,
                    [o_words[p] for p in range(VEC // 2)],
                )
                if const_expr(self.quant == "mxfp8"):
                    self._store_mxfp8(
                        Int32(cute.size(gOut, mode=[0])), tok, vi, out_bf, q_addr, sf_addr
                    )
                elif const_expr(self.quant == "nvfp4"):
                    self._store_nvfp4(tok, vi, out_bf, q_addr, sf_addr, gscale)

    @cute.jit
    def _stage_residual(self, src: Int64, s_res: Int32, bar: Int32) -> None:
        """Bulk-copy the token's residual at ``src`` (one stream per copy) into ``s_res``, completing on ``bar``."""
        hint = l2_policy("evict_first" if const_expr(self.l2_residual) else "evict_normal")
        mbar_expect_tx(bar, HC * self.hidden * 2)
        for j in cutlass.range_constexpr(HC):
            _bulk_g2s_hint(
                s_res + j * (self.hidden * 2), src + j * self.hidden * 2, self.hidden * 2, bar, hint
            )

    @cute.jit
    def _load_fold_valid_mask(self, tok, lane, idx_addr: Int64, idx_row_elems: Int64) -> Int32:
        """Load the per-token top-k validity bitmask once per warp via ``vote_ballot_sync``."""
        if const_expr(self.fold_num_experts <= 0 or self.fold_topk <= 0):
            return Int32(-1)
        lane_valid = cutlass.Boolean(False)
        if lane < Int32(self.fold_topk):
            if const_expr(self.fold_idx_i32):
                ex = _ldg_u32_ordered(idx_addr + (Int64(tok) * idx_row_elems + Int64(lane)) * 4)
                lane_valid = (ex >= Int32(0)) & (ex < Int32(self.fold_num_experts))
            else:
                ex = _ldg_s64_ordered(idx_addr + (Int64(tok) * idx_row_elems + Int64(lane)) * 8)
                lane_valid = (ex >= Int64(0)) & (ex < Int64(self.fold_num_experts))
        return Int32(cute.arch.vote_ballot_sync(lane_valid))

    @cute.jit
    def _load_shared_live(
        self, tok, shared_live_word_addr: Int64, shared_live_rows: Int32
    ) -> Int32:
        """Return 1 when ``tok`` is below the live-row bound at ``shared_live_word_addr``, else 0."""
        if const_expr(not self.fold_shared_live_rows):
            return Int32(1)
        word = _ldg_u32_ordered(shared_live_word_addr)
        real = word & Int32(0xFFFF)
        requests = (word >> Int32(16)) & Int32(0xFFFF)
        live = shared_live_rows
        if requests == Int32(0):
            live = Int32(0)
        elif real < requests:
            if shared_live_rows % requests == Int32(0):
                live = shared_live_rows // requests * real
        return Int32(1) if Int32(tok) < live else Int32(0)

    @cute.jit
    def _streamk_x_words(self, tok: Int32, vi: Int32, gX: cute.Tensor):
        # CSA2 O-B uses 64 K blocks of 128 elements. Preserve its BF16 cast.
        layout = self.streamk_layout
        col = vi * VEC
        tile = col // layout.cluster_m
        stride = layout.rows * self.hidden * 4
        base = gX.iterator.toint() + (Int64(tok) * self.hidden + col) * 4
        values = cute.make_rmem_tensor((8,), Float32)
        for rep in cutlass.range_constexpr(2):
            words = _ldg_v4_f32_ordered(base + 16 * rep)
            for i in cutlass.range_constexpr(4):
                values[4 * rep + i] = words[i]
        for plane in cutlass.range_constexpr(1, len(self.streamk_masks) + 1):
            if ((cutlass.Uint64(self.streamk_masks[plane - 1]) >> tile) & 1) != 0:
                for rep in cutlass.range_constexpr(2):
                    fragment = _ldg_v4_f32_ordered(base + 16 * rep + plane * stride)
                    for i in cutlass.range_constexpr(4):
                        values[4 * rep + i] = values[4 * rep + i] + fragment[i]
        return [pack_bf16x2(values[2 * i], values[2 * i + 1]) for i in range(4)]

    @cute.jit
    def _fold_x_words(
        self,
        tok,
        vi,
        gX: cute.Tensor,
        rows_addr: Int64,
        scores_addr: Int64,
        plane_row_bytes: Int64,
        plane_k_bytes: Int64,
        valid_mask: Int32 = Int32(-1),
        shared_live: Int32 = Int32(1),
    ) -> list[cutlass.Uint32]:
        """Reduce ``shared`` plus folded BF16 MoE input into 4 packed BF16x2 words for vector ``vi``."""
        H = self.hidden
        shared_addr = gX.iterator.toint() + (Int64(tok) * H + Int64(vi) * VEC) * 2
        if const_expr(self.fold_mode == "shared_add"):
            shared = _ldg_v4_u32_ordered(shared_addr)
            x2 = _ldg_v4_u32_ordered(rows_addr + (Int64(tok) * H + Int64(vi) * VEC) * 2)
            words = []
            for p in cutlass.range_constexpr(VEC // 2):
                lo = _add(bf16x2_lo(shared[p]), bf16x2_lo(x2[p]))
                hi = _add(bf16x2_hi(shared[p]), bf16x2_hi(x2[p]))
                words.append(pack_bf16x2(lo, hi))
            return words

        topk: cutlass.Constexpr = self.fold_topk
        acc = cute.make_rmem_tensor(cute.make_layout((VEC,)), Float32)
        for i in cutlass.range_constexpr(VEC):
            acc[i] = Float32(0.0)

        base = rows_addr + Int64(tok) * plane_row_bytes + Int64(vi) * (VEC * 2)
        for k in cutlass.range_constexpr(topk):
            if const_expr(self.fold_num_experts > 0):
                pred = (valid_mask >> Int32(k)) & Int32(1)
                loaded = _ldg_v4_u32_pred(base + Int64(k) * plane_k_bytes, pred)
                sc = (
                    _ldg_f32_pred(scores_addr + (Int64(tok) * Int64(topk) + Int64(k)) * 4, pred)
                    if const_expr(self.fold_scores)
                    else Float32(0.0)
                )
            else:
                loaded = _ldg_v4_u32_ordered(base + Int64(k) * plane_k_bytes)
                sc = (
                    _ldg_f32_ordered(scores_addr + (Int64(tok) * Int64(topk) + Int64(k)) * 4)
                    if const_expr(self.fold_scores)
                    else Float32(0.0)
                )
            for p in cutlass.range_constexpr(VEC // 2):
                v_lo = bf16x2_lo(loaded[p])
                v_hi = bf16x2_hi(loaded[p])
                if const_expr(self.fold_scores):
                    acc[2 * p] = _fma(v_lo, sc, acc[2 * p])
                    acc[2 * p + 1] = _fma(v_hi, sc, acc[2 * p + 1])
                else:
                    acc[2 * p] = _add(acc[2 * p], v_lo)
                    acc[2 * p + 1] = _add(acc[2 * p + 1], v_hi)

        if const_expr(self.fold_shared_live_rows):
            shared = _ldg_v4_u32_pred(shared_addr, shared_live)
        else:
            shared = _ldg_v4_u32_ordered(shared_addr)
        words = []
        if const_expr(self.fold_mode == "bf16_two"):
            for p in cutlass.range_constexpr(VEC // 2):
                rw = pack_bf16x2(acc[2 * p], acc[2 * p + 1])
                rw_lo = bf16x2_lo(rw)
                rw_hi = bf16x2_hi(rw)
                if const_expr(self.fold_shared_live_rows):
                    lo = _selp_f32(shared_live, _add(bf16x2_lo(shared[p]), rw_lo), rw_lo)
                    hi = _selp_f32(shared_live, _add(bf16x2_hi(shared[p]), rw_hi), rw_hi)
                else:
                    lo = _add(bf16x2_lo(shared[p]), rw_lo)
                    hi = _add(bf16x2_hi(shared[p]), rw_hi)
                words.append(pack_bf16x2(lo, hi))
        else:
            for p in cutlass.range_constexpr(VEC // 2):
                if const_expr(self.fold_shared_live_rows):
                    lo = _selp_f32(shared_live, _add(acc[2 * p], bf16x2_lo(shared[p])), acc[2 * p])
                    hi = _selp_f32(
                        shared_live, _add(acc[2 * p + 1], bf16x2_hi(shared[p])), acc[2 * p + 1]
                    )
                else:
                    lo = _add(acc[2 * p], bf16x2_lo(shared[p]))
                    hi = _add(acc[2 * p + 1], bf16x2_hi(shared[p]))
                words.append(pack_bf16x2(lo, hi))
        return words

    @cute.jit
    def _moe_x_words(self, tok, vi, gX: cute.Tensor, rows_addr: Int64):
        """BF16 pairs of ``x`` for vector ``vi`` of the token: its MoE rows summed in FP32 from +0
        in row order, then the shared-expert output in ``gX``, rounded to BF16 once."""
        H = self.hidden
        # Ordered: the preceding MoE kernels wrote these, so no load may rise above the wait.
        base = rows_addr + (Int64(tok) * (self.moe_rows * H) + Int64(vi) * VEC) * 2
        rows = [ldg_v4_u32_ordered(base + k * H * 2) for k in range(self.moe_rows)]
        shared = ldg_v4_u32_ordered(gX.iterator.toint() + (Int64(tok) * H + Int64(vi) * VEC) * 2)
        words = []
        for p in cutlass.range_constexpr(VEC // 2):
            lo = Float32(0.0)
            hi = Float32(0.0)
            for k in cutlass.range_constexpr(self.moe_rows):
                lo = _add(lo, bf16x2_lo(rows[k][p]))
                hi = _add(hi, bf16x2_hi(rows[k][p]))
            lo = _add(lo, bf16x2_lo(shared[p]))
            hi = _add(hi, bf16x2_hi(shared[p]))
            words.append(pack_bf16x2(lo, hi))
        return words

    @cute.jit
    def _load_coefficients(
        self,
        tok,
        gPost_v: cute.Tensor,
        gComb_v: cute.Tensor,
        gPre_v: cute.Tensor,
        copy_f32: cute.CopyAtom,
    ):
        """The token's lagged ``pre`` [4] and, with ``post_update``, ``post`` [4] / ``comb`` [4, 4] (FP32)."""
        pre = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        cute.copy(copy_f32, gPre_v[tok, (None, 0)], pre)
        post = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        comb = cute.make_rmem_tensor(cute.make_layout((HC, 4), stride=(4, 1)), Float32)
        if const_expr(self.post_update):
            cute.copy(copy_f32, gPost_v[tok, (None, 0)], post)
            for k in cutlass.range_constexpr(HC):
                cute.copy(copy_f32, gComb_v[tok, (None, k)], comb[k, None])
        return pre, post, comb

    @cute.jit
    def _boundary(
        self,
        tok,
        tidx,
        vi,
        ctas: cutlass.Constexpr,
        x_bf: cute.Tensor,
        r_bf: cute.Tensor,
        w_bf: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        gResOut_v: cute.Tensor,
        gOut_v: cute.Tensor,
        store_bf16: cute.CopyAtom,
        trigger_dependents: cutlass.Constexpr,
        q_addr: Int64,
        sf_addr: Int64,
        gscale: Float32,
        mbar_addr=None,
    ) -> None:
        """Everything after ``x`` is known: post update, residual store, collapse, RMSNorm.

        ``vi`` is the thread's vector within the token; with ``ctas`` > 1 a cluster of that many
        CTAs shares the token and the sum of squares is reduced through distributed shared
        memory, in the same warp order as one CTA.
        """
        vecs: cutlass.Constexpr = self.hidden // VEC

        res_bf = cute.make_rmem_tensor(cute.make_layout((HC, VEC), stride=(VEC, 1)), BFloat16)
        if const_expr(self.post_update):
            # new_r[j] = post[j] * x + sum_k comb[k][j] * r[k]   (FP32, then BF16)
            for v in cutlass.range_constexpr(VEC):
                xf = x_bf[v].to(Float32)
                acc0 = _mul(post[0], xf)
                acc1 = _mul(post[1], xf)
                acc2 = _mul(post[2], xf)
                acc3 = _mul(post[3], xf)
                for k in cutlass.range_constexpr(HC):
                    rf = r_bf[k, v].to(Float32)
                    acc0 = _fma(comb[k, 0], rf, acc0)
                    acc1 = _fma(comb[k, 1], rf, acc1)
                    acc2 = _fma(comb[k, 2], rf, acc2)
                    acc3 = _fma(comb[k, 3], rf, acc3)
                res_bf[0, v] = acc0.to(BFloat16)
                res_bf[1, v] = acc1.to(BFloat16)
                res_bf[2, v] = acc2.to(BFloat16)
                res_bf[3, v] = acc3.to(BFloat16)
            if const_expr(self.store_residual):
                if const_expr(self.l2_residual):
                    last = l2_policy("evict_last")
                    row = (
                        gResOut_v.iterator.toint()
                        + (Int64(tok) * (HC * self.hidden) + Int64(vi) * VEC) * 2
                    )
                    for j in cutlass.range_constexpr(HC):
                        r_words = cute.recast_tensor(res_bf[j, None], Int32)
                        stg_v4_u32_l2(
                            row + j * self.hidden * 2, [r_words[i] for i in range(VEC // 2)], last
                        )
                else:
                    for j in cutlass.range_constexpr(HC):
                        cute.copy(
                            store_bf16, res_bf[j, None], gResOut_v[tok, (None, j * vecs + vi)]
                        )
        else:
            for j in cutlass.range_constexpr(HC):
                for v in cutlass.range_constexpr(VEC):
                    res_bf[j, v] = r_bf[j, v]

        if const_expr(trigger_dependents):
            griddepcontrol_launch_dependents()
        if const_expr(self.collapse):
            self._collapse_norm(
                tok,
                tidx,
                vi,
                ctas,
                res_bf,
                w_bf,
                pre,
                gOut_v,
                store_bf16,
                q_addr,
                sf_addr,
                gscale,
                mbar_addr,
            )

    @cute.jit
    def _collapse_norm(
        self,
        tok,
        tidx,
        vi,
        ctas: cutlass.Constexpr,
        res_bf: cute.Tensor,
        w_bf: cute.Tensor,
        pre: cute.Tensor,
        gOut_v: cute.Tensor,
        store_bf16: cute.CopyAtom,
        q_addr: Int64,
        sf_addr: Int64,
        gscale: Float32,
        mbar_addr=None,
    ) -> None:
        warp = tidx // 32
        lane = tidx % 32
        num_warps: cutlass.Constexpr = self.num_warps // ctas

        # ---- lagged collapse: li = sum_j pre[j] * res[j] (BF16), sum of squares of BF16 li ----
        li_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        sum_sq = Float32(0.0)
        for v in cutlass.range_constexpr(VEC):
            acc = _mul(pre[0], res_bf[0, v].to(Float32))
            for j in cutlass.range_constexpr(1, HC):
                acc = _fma(pre[j], res_bf[j, v].to(Float32), acc)
            li_bf[v] = acc.to(BFloat16)
            lf = li_bf[v].to(Float32)
            sum_sq = _fma(lf, lf, sum_sq)

        sum_sq = cute.arch.warp_reduction_sum(sum_sq)
        smem = SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((num_warps,)), byte_alignment=16)
        if lane == 0:
            red[warp] = sum_sq
        total = Float32(0.0)
        if const_expr(ctas == 1):
            cute.arch.sync_threads()
            for w in cutlass.range_constexpr(num_warps):
                total = total + red[w]
        else:
            # Every CTA holds all ctas x num_warps partials: lane 0 of each warp pushes its partial
            # into slot (this CTA, warp) of every CTA, and the sum runs over local shared memory in
            # the same order.
            all_red = smem.allocate_tensor(
                Float32, cute.make_layout((ctas * num_warps,)), byte_alignment=16
            )
            me = (vi - tidx) // (num_warps * 32)
            slot_addr = Int32(all_red.iterator.toint()) + Int32(4) * (me * num_warps + warp)
            if const_expr(self.mbar_exchange):
                # The partials complete on this CTA's mbarrier at ``mbar_addr`` (from _mbar_setup,
                # before the dependency wait), so no cluster barrier waits for the residual stores.
                if tidx == 0:
                    _mbar_expect_tx(mbar_addr, Int32(4 * ctas * num_warps))
                if lane == 0:
                    for p in cutlass.range_constexpr(ctas):
                        _st_async_dsmem_f32(slot_addr, mbar_addr, Int32(p), sum_sq)
                done = _mbar_try_wait(mbar_addr, Int32(0))
                while done == 0:
                    done = _mbar_try_wait(mbar_addr, Int32(0))
            else:
                # One cluster barrier publishes the partials.
                if lane == 0:
                    for p in cutlass.range_constexpr(ctas):
                        _st_dsmem_f32(slot_addr, Int32(p), sum_sq)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            for p in cutlass.range_constexpr(ctas):
                for w in cutlass.range_constexpr(num_warps):
                    total = total + all_red[p * num_warps + w]
        rstd = cute.math.rsqrt(total / Float32(self.hidden) + Float32(self.norm_eps))

        out_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        for v in cutlass.range_constexpr(VEC):
            o = _mul(_mul(li_bf[v].to(Float32), rstd), w_bf[v].to(Float32))
            out_bf[v] = o.to(BFloat16)
        cute.copy(store_bf16, out_bf, gOut_v[tok, (None, vi)])
        if const_expr(self.quant == "mxfp8"):
            self._store_mxfp8(Int32(cute.size(gOut_v, mode=[0])), tok, vi, out_bf, q_addr, sf_addr)
        elif const_expr(self.quant == "nvfp4"):
            self._store_nvfp4(tok, vi, out_bf, q_addr, sf_addr, gscale)

    @cute.jit
    def _store_mxfp8(
        self, m: Int32, tok, vi, out_bf: cute.Tensor, q_addr: Int64, sf_addr: Int64
    ) -> None:
        """MXFP8 of the token's 8 output values: the 4 threads of a 32-element block share its
        absolute maximum, its first thread stores the scale. Active token CTAs also zero trailing
        128-row padding scales ``[m, pad_up(m, 128))`` with coalesced 32-bit stores so the scale
        buffer matches ``torch.ops.trtllm.mxfp8_quantize(out, True)`` byte for byte and SM103
        TMA-padded GEMMs reading padded rows ``[m, target_m)`` never see uninitialized UE8M0 bytes."""
        vals = [out_bf[v].to(Float32) for v in range(VEC)]
        amax = Float32(0.0)
        for v in cutlass.range_constexpr(VEC):
            amax = cute.arch.fmax(amax, cute.arch.fmax(vals[v], -vals[v]))
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        w0, w1, sf = mxfp8_block(amax, vals)
        stg_v2_u32(q_addr + Int64(tok) * Int64(self.hidden) + Int64(vi) * Int64(VEC), w0, w1)
        k_tiles: cutlass.Constexpr = self.hidden // 128
        if vi % 4 == 0:
            k = vi // 4
            off = (
                (tok // 128) * (k_tiles * 512)
                + (k // 4) * 512
                + (tok % 32) * 16
                + ((tok % 128) // 32) * 4
                + k % 4
            )
            stg_u8(sf_addr + Int64(off), sf)
        m_rem = m % Int32(128)
        if m_rem != Int32(0):
            # Coalesced 32-bit zeroing of padding rows [m, pad_up(m, 128)) in the final 128x4 tile.
            total_words: cutlass.Constexpr = k_tiles * 128
            vecs: cutlass.Constexpr = self.hidden // VEC
            tile_base = sf_addr + Int64(m // Int32(128)) * Int64(k_tiles * 512)
            g_stride = m * Int32(vecs)
            idx = Int32(tok) * Int32(vecs) + Int32(vi)
            while idx < Int32(total_words):
                w = idx & Int32(127)
                r = (w & Int32(3)) * Int32(32) + (w >> Int32(2))
                if r >= m_rem:
                    _st_s32(tile_base + Int64(idx) * Int64(4), Int32(0))
                idx = idx + g_stride

    @cute.jit
    def _store_nvfp4(
        self, tok, vi, out_bf: cute.Tensor, q_addr: Int64, sf_addr: Int64, gscale: Float32
    ) -> None:
        """NVFP4 of the token's 8 output values: the 2 threads of a 16-element block share its
        absolute maximum, the first stores the scale."""
        vals = [out_bf[v].to(Float32) for v in range(VEC)]
        words = cute.recast_tensor(out_bf, Int32)
        amax = bf16x2_absmax4([words[p] for p in range(VEC // 2)])
        word, sf = nvfp4_block(amax, shfl_xor_u32(amax, 1), gscale, vals)
        _st_s32(q_addr + Int64(tok) * Int64(self.hidden // 2) + Int64(vi) * Int64(VEC // 2), word)
        if vi % 2 == 0:
            stg_u8(sf_addr + Int64(tok) * Int64(self.hidden // 16) + Int64(vi // 2), sf)


MhcPostCollapseNormKernel.kernel.set_name_prefix(
    MhcPostCollapseNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class MhcAllReduceBoundaryKernel(MhcPostCollapseNormKernel):
    """One-shot all-reduce of the sublayer's TP partial output fused with the boundary's critical half.

    The all-reduce is TensorRT-LLM's one-shot Lamport protocol on the IPC workspace of
    ``get_allreduce_workspace`` (``allreduce_fusion_kernel_oneshot_lamport``, FP32 accumulation in
    rank order), so launches of this kernel and of the library's all-reduce kernels share and
    advance the same triple buffer. ``gWs`` is the workspace slice ``[2N, 3N + 2)``: the Lamport
    buffer of every rank, the flag words and the layout words.

    Each CTA (one token) pushes its 16-byte slices to every rank, clears the slot the previous
    launch used, polls its own buffer until the ``N`` slices of the token have arrived, sums them
    and continues as :class:`MhcPostCollapseNormKernel` with that ``x``.

    With ``mnnvl`` the group spans trays and the all-reduce is TensorRT-LLM's MNNVL one-shot
    Lamport protocol on the fabric-memory workspace of ``MNNVLAllReduce``
    (``oneshotAllreduceFusionKernel``), sharing its triple buffer and control flags. ``gWs`` is then
    ``[local buffer, multicast buffer, flags]``: one store to the multicast buffer reaches every
    rank, the dirty buffer is cleared as the flags describe, BF16 ``-0.0`` inputs are pushed as
    ``+0.0`` and the sum is the FP32 sum in rank order rounded to BF16 once -- the library
    kernel's -- so the attention boundary equals the MNNVL all-reduce followed by
    :class:`MhcPostCollapseNormKernel` bit for bit.

    With ``store_residual=False`` the kernel keeps the BF16 rounding before normalization and skips the residual write.

    With ``moe_topk`` the partial is not read from ``gX`` but finalized from an un-finalized MoE
    output (as TensorRT-LLM's MoE-finalize all-reduce): ``sum_k scale[t, k] * fc2[perm[t, k]]`` plus
    the shared-expert output, accumulated in FP32 and rounded to BF16 once (``perm < 0`` rows are
    skipped). ``gX`` is then unused; without it ``gFc2`` / ``gScale`` / ``gPerm`` / ``gShared`` are.

    Same sums in the same order with ``mbar_exchange`` (cluster CTAs exchange RMSNorm partials by
    ``st.async`` on a per-CTA mbarrier) and ``early_moe_rows`` (MoE rows load before the flags).
    ``early_clear`` (MNNVL, MoE-finalize input): the Lamport state and the routing are read and the
    previous buffer cleared before the dependency wait; the caller guarantees the previous launch has
    completed and the routing is final. ``own_slot``: this rank's slot is taken from the words the
    thread pushed instead of being polled. ``handover_warp`` (with ``mbar_exchange``): an extra warp
    per CTA counts the CTA once its threads have read the Lamport state, and the CTA counted last
    hands the state over, so no thread waits for the others' arrivals. ``l2_prefetch``: the hand-over
    warp, or else warp 0 once it has counted the CTA, also reads up to two given regions into L2 after
    the dependency wait, the CTAs splitting them.
    """

    def __init__(
        self,
        *,
        hidden: int,
        norm_eps: float,
        nranks: int,
        use_pdl: bool,
        moe_topk: int = 0,
        ctas_per_token: int = 1,
        mnnvl: bool = False,
        quant: str | None = None,
        mbar_exchange: bool = False,
        early_moe_rows: bool = False,
        early_clear: bool = False,
        own_slot: bool = False,
        handover_warp: bool = False,
        l2_prefetch: bool = False,
        store_residual: bool = True,
    ):
        super().__init__(
            hidden=hidden, norm_eps=norm_eps, use_pdl=use_pdl, post_update=True, quant=quant
        )
        self.mnnvl = mnnvl
        if nranks not in (2, 4, 8, 16):
            raise ValueError(f"unsupported all-reduce group size {nranks}")
        if nranks == 16 and not mnnvl:
            # 16 ranks span 4 trays: only the MNNVL workspace serves them (no 16-peer IPC table)
            raise ValueError("a 16-rank all-reduce boundary needs the MNNVL workspace")
        if ctas_per_token not in (1, 2, 4) or self.threads % (32 * ctas_per_token):
            raise ValueError(f"unsupported CTAs per token {ctas_per_token}")
        self.nranks = nranks
        self.moe_topk = moe_topk
        # A cluster of CTAs per token spreads the token's pushes, polls and math over SMs.
        self.ctas = ctas_per_token
        self.threads_cta = self.threads // ctas_per_token
        self.mbar_exchange = mbar_exchange and ctas_per_token > 1
        self.early_moe_rows = early_moe_rows and moe_topk > 0
        self.early_clear = early_clear and mnnvl and moe_topk > 0
        self.own_slot = own_slot
        self.handover_warp = handover_warp and self.mbar_exchange
        self.l2_prefetch = l2_prefetch
        self.store_residual = store_residual

    @cute.jit
    def __call__(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        gWs: cute.Tensor,
        rank: Int32,
        gFc2: cute.Tensor,
        gScale: cute.Tensor,
        gPerm: cute.Tensor,
        gShared: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        pf0_addr: Int64,
        pf0_bytes: Int64,
        pf1_addr: Int64,
        pf1_bytes: Int64,
        stream,
    ) -> None:
        m = cute.size(gRes, mode=[0])
        copy_bf16 = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_f32 = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            Float32,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        store_bf16 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
        )
        self.ar_kernel(
            gX,
            gRes,
            gPost,
            gComb,
            gPre,
            gW,
            gResOut,
            gOut,
            gWs,
            rank,
            gFc2,
            gScale,
            gPerm,
            gShared,
            q_addr,
            sf_addr,
            scale_addr,
            pf0_addr,
            pf0_bytes,
            pf1_addr,
            pf1_bytes,
            copy_bf16,
            copy_f32,
            store_bf16,
        ).launch(
            grid=[m * self.ctas, 1, 1],
            block=[self.threads_cta + (32 if self.handover_warp else 0), 1, 1],
            cluster=[self.ctas, 1, 1],
            smem=self.num_warps * 4 * (2 if self.ctas > 1 else 1)
            + (64 if self.mbar_exchange else 0),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _mbar_setup(self, tidx):
        """This CTA's RMSNorm-partials mbarrier, initialized and cluster-visible before any peer's
        ``st.async``; returns its shared address. Reads no producer data: runs before the wait."""
        smem = SmemAllocator()
        mbar = smem.allocate_tensor(Int64, cute.make_layout((1,)), byte_alignment=16)
        addr = Int32(mbar.iterator.toint())
        if tidx == 0:
            _mbar_init(addr, Int32(1))
            _fence_mbar_init_cluster()
        _cluster_arrive_relaxed_wait()
        return addr

    @cute.jit
    def _mnnvl_state(self, flags: Int64):
        cur = _ld_volatile_s32(flags)
        dirty = _ld_volatile_s32(flags + Int64(4))
        buf_bytes = Int64(_ld_volatile_s32(flags + Int64(8)))
        dirty_stages = _ld_volatile_s32(flags + Int64(12))
        stage_sizes = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
        for s in cutlass.range_constexpr(4):
            stage_sizes[s] = _ld_volatile_s32(flags + Int64(16 + 4 * s))
        return cur, dirty, buf_bytes, dirty_stages, stage_sizes

    @cute.jit
    def _advance_state(self, state, m, flag_addr: Int64, layout_addr: Int64) -> None:
        """Hand the triple buffer to the next launch once every CTA has read the state (``state``:
        MNNVL the current buffer index, IPC the flag value)."""
        nranks: cutlass.Constexpr = self.nranks
        if const_expr(self.mnnvl):
            # This launch's buffer becomes the dirty one (one stage, all ranks' slices).
            _st_s32(flag_addr, (state + 1) % 3)
            _st_s32(flag_addr + Int64(4), state)
            _st_s32(flag_addr + Int64(12), Int32(1))
            _st_s32(flag_addr + Int64(16), Int32(m) * Int32(self.hidden * nranks * 2))
            _st_s32(flag_addr + Int64(20), Int32(0))
            _st_s32(flag_addr + Int64(24), Int32(0))
            _st_s32(flag_addr + Int64(28), Int32(0))
            _st_s32(flag_addr + Int64(32), Int32(0))
        else:
            _st_s32(flag_addr + Int64(8), (state + 1) % 3)
            _st_s64(layout_addr, Int64(m) * Int64(self.hidden * nranks * 2))
            _st_s32(flag_addr, Int32(0))

    @cute.jit
    def _clear_mnnvl_dirty(
        self,
        own: Int64,
        dirty: Int32,
        buf_bytes: Int64,
        dirty_stages: Int32,
        stage_sizes: cute.Tensor,
        idx: Int64,
        tot: Int64,
    ) -> None:
        """This thread's share of the clear of the previous launch's (dirty) buffer."""
        neg0 = Int32(_NEG_ZERO)
        for s in cutlass.range_constexpr(4):
            if Int32(s) < dirty_stages:
                stage_bytes = buf_bytes // Int64(dirty_stages)
                stage = own + (Int64(dirty) * Int64(dirty_stages) + Int64(s)) * stage_bytes
                clear_vecs = Int64(stage_sizes[s]) // Int64(16)
                c = idx
                while c < clear_vecs:
                    _st_v4(stage + c * Int64(16), neg0, neg0, neg0, neg0)
                    c = c + tot

    @cute.jit
    def _load_routing(
        self,
        tok,
        gPerm: cute.Tensor,
        gScale: cute.Tensor,
        perm: cute.Tensor,
        weight: cute.Tensor,
        before_wait: cutlass.Constexpr,
    ) -> None:
        """The token's expert rows ``perm`` and routing weights ``weight`` (FP32); ``before_wait``
        reads them from L2, as no L1 line is known to be fresh before the dependency wait."""
        for k in cutlass.range_constexpr(self.moe_topk):
            if const_expr(before_wait):
                perm[k] = _ld_relaxed_s32(
                    gPerm.iterator.toint() + (Int64(tok) * self.moe_topk + k) * 4
                )
                weight[k] = _ld_relaxed_bf16_as_f32(
                    gScale.iterator.toint() + (Int64(tok) * self.moe_topk + k) * 2
                )
            else:
                perm[k] = Int32(gPerm[tok, k])
                weight[k] = gScale[tok, k].to(Float32)

    @cute.jit
    def _load_moe_rows(
        self,
        tok,
        vi,
        perm: cute.Tensor,
        gFc2_v: cute.Tensor,
        gShared_v: cute.Tensor,
        rows: cute.Tensor,
        shared: cute.Tensor,
        copy_bf16: cute.CopyAtom,
    ) -> None:
        """The token's routed FC2 rows and shared-expert row for vector ``vi``; all rows are loaded
        before the sum (a skipped row, ``perm < 0``, reads row 0 unused)."""
        for k in cutlass.range_constexpr(self.moe_topk):
            p = perm[k]
            if p < 0:
                p = Int32(0)
            cute.copy(copy_bf16, gFc2_v[p, (None, vi)], rows[k, None])
        cute.copy(copy_bf16, gShared_v[tok, (None, vi)], shared)

    @cute.kernel
    def ar_kernel(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        gWs: cute.Tensor,
        rank: Int32,
        gFc2: cute.Tensor,
        gScale: cute.Tensor,
        gPerm: cute.Tensor,
        gShared: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        pf0_addr: Int64,
        pf0_bytes: Int64,
        pf1_addr: Int64,
        pf1_bytes: Int64,
        copy_bf16: cute.CopyAtom,
        copy_f32: cute.CopyAtom,
        store_bf16: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        token = True
        if const_expr(self.handover_warp):
            token = tidx < self.threads_cta
        if token:
            self._ar_token(
                gX,
                gRes,
                gPost,
                gComb,
                gPre,
                gW,
                gResOut,
                gOut,
                gWs,
                rank,
                gFc2,
                gScale,
                gPerm,
                gShared,
                q_addr,
                sf_addr,
                scale_addr,
                pf0_addr,
                pf0_bytes,
                pf1_addr,
                pf1_bytes,
                copy_bf16,
                copy_f32,
                store_bf16,
            )
        else:
            self._handover_warp(tidx, gWs, pf0_addr, pf0_bytes, pf1_addr, pf1_bytes)

    @cute.jit
    def _prefetch_l2_slice(self, lane, addr: Int64, nbytes: Int64) -> None:
        """This CTA's share of ``nbytes`` (a multiple of 16) at ``addr``: 16 KB per lane at a time."""
        grid, _, _ = cute.arch.grid_dim()
        bid, _, _ = cute.arch.block_idx()
        share = (nbytes // Int64(16) + Int64(grid) - Int64(1)) // Int64(grid) * Int64(16)
        start = Int64(bid) * share
        end = start + share
        if end > nbytes:
            end = nbytes
        off = start + Int64(lane) * Int64(16384)
        while off < end:
            n = end - off
            if n > Int64(16384):
                n = Int64(16384)
            _prefetch_l2_bulk(addr + off, Int32(n))
            off = off + Int64(32 * 16384)

    @cute.jit
    def _handover_warp(
        self,
        tidx,
        gWs: cute.Tensor,
        pf0_addr: Int64,
        pf0_bytes: Int64,
        pf1_addr: Int64,
        pf1_bytes: Int64,
    ) -> None:
        """Count the CTA once its token threads have read the Lamport state; the CTA counted last
        advances the state. With ``l2_prefetch`` it first issues the CTA's prefetches."""
        grid, _, _ = cute.arch.grid_dim()
        nranks: cutlass.Constexpr = self.nranks
        # Every thread of the cluster takes part in the barrier of the token threads' _mbar_setup.
        _cluster_arrive_relaxed_wait()
        if const_expr(self.l2_prefetch):
            # After the wait: the producer's own weight reads are done by then.
            if const_expr(self.use_pdl):
                griddepcontrol_wait()
            self._prefetch_l2_slice(tidx - self.threads_cta, pf0_addr, pf0_bytes)
            self._prefetch_l2_slice(tidx - self.threads_cta, pf1_addr, pf1_bytes)
        flag_addr = Int64(0)
        layout_addr = Int64(0)
        counter = Int64(0)
        if const_expr(self.mnnvl):
            flag_addr = Int64(gWs[2])
            layout_addr = flag_addr
            counter = flag_addr + Int64(32)
        else:
            flag_addr = Int64(gWs[nranks])
            layout_addr = Int64(gWs[nranks + 1])
            counter = flag_addr
        _arrive_barrier_1(Int32(self.threads_cta + 32), wait=True)
        # The state the token threads read (no launch advances it before every CTA is counted).
        state = Int32(0)
        if const_expr(self.mnnvl):
            state = _ld_volatile_s32(flag_addr)
        else:
            state = _ld_volatile_s32(flag_addr + Int64(8))
        prior = _atom_release_add_if_u32(counter, Int32(1), Int32(tidx == self.threads_cta))
        if tidx == self.threads_cta:
            if prior == grid - 1:
                _fence_acq_rel_gpu()
                self._advance_state(state, grid // self.ctas, flag_addr, layout_addr)

    @cute.jit
    def _ar_token(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        gWs: cute.Tensor,
        rank: Int32,
        gFc2: cute.Tensor,
        gScale: cute.Tensor,
        gPerm: cute.Tensor,
        gShared: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        scale_addr: Int64,
        pf0_addr: Int64,
        pf0_bytes: Int64,
        pf1_addr: Int64,
        pf1_bytes: Int64,
        copy_bf16: cute.CopyAtom,
        copy_f32: cute.CopyAtom,
        store_bf16: cute.CopyAtom,
    ) -> None:
        """The boundary of token ``block // ctas``, one 8-wide vector per thread."""
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        ctas: cutlass.Constexpr = self.ctas
        tok = bid // ctas
        m = grid // ctas
        # The thread's 8-wide vector within the token.
        vi = (bid % ctas) * self.threads_cta + tidx
        vecs: cutlass.Constexpr = self.hidden // VEC
        nranks: cutlass.Constexpr = self.nranks
        neg0 = Int32(_NEG_ZERO)

        gRes_v = cute.logical_divide(gRes, (None, VEC))
        gX_v = cute.logical_divide(gX, (None, VEC))
        gResOut_v = cute.logical_divide(gResOut, (None, VEC))
        gOut_v = cute.logical_divide(gOut, (None, VEC))
        gW_v = cute.logical_divide(gW, (None, VEC))
        gPost_v = cute.logical_divide(gPost, (None, 4))
        gComb_v = cute.logical_divide(gComb, (None, 4))
        gPre_v = cute.logical_divide(gPre, (None, 4))

        # ---- inputs not produced by the kernel this one depends on ----
        r_bf = cute.make_rmem_tensor(cute.make_layout((HC, VEC), stride=(VEC, 1)), BFloat16)
        for j in cutlass.range_constexpr(HC):
            cute.copy(copy_bf16, gRes_v[tok, (None, j * vecs + vi)], r_bf[j, None])
        w_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        cute.copy(copy_bf16, gW_v[0, (None, vi)], w_bf)
        gscale = Float32(0.0)
        if const_expr(self.quant == "nvfp4"):
            gscale = ldg_f32(scale_addr)
        # The workspace table holds addresses only, and only the host writes it: when the IPC
        # workspace is created, or by MnnvlLamportAllReduce.prepare's copy on the launching stream
        # (never during a capture). No kernel after a copy starts before the copy completes, so the
        # table is final when this launch starts and the flag words remain the only round trip
        # after the wait.
        peers = cute.make_rmem_tensor(cute.make_layout((nranks,)), Int64)
        if const_expr(self.mnnvl):
            own = Int64(gWs[0])
            mcast = Int64(gWs[1])
            flags = Int64(gWs[2])
        else:
            flag_addr = Int64(gWs[nranks])
            layout_addr = Int64(gWs[nranks + 1])
            own = Int64(gWs[rank])
            for r in cutlass.range_constexpr(nranks):
                peers[r] = Int64(gWs[r])
        mbar_addr = Int32(0)
        if const_expr(self.mbar_exchange):
            mbar_addr = self._mbar_setup(tidx)
        tot = Int64(m) * Int64(vecs)
        idx = Int64(tok) * Int64(vecs) + Int64(vi)
        perm = cute.make_rmem_tensor(cute.make_layout((max(self.moe_topk, 1),)), Int32)
        weight = cute.make_rmem_tensor(cute.make_layout((max(self.moe_topk, 1),)), Float32)
        routing_early: cutlass.Constexpr = self.early_clear and gScale.element_type == BFloat16
        if const_expr(routing_early):
            self._load_routing(tok, gPerm, gScale, perm, weight, before_wait=True)
        if const_expr(self.early_clear):
            cur, dirty, buf_bytes, dirty_stages, stage_sizes = self._mnnvl_state(flags)
            self._clear_mnnvl_dirty(own, dirty, buf_bytes, dirty_stages, stage_sizes, idx, tot)

        if const_expr(self.use_pdl):
            griddepcontrol_wait()
        # The coefficients come from the coefficient stream, which this launch may depend on
        # programmatically: only the wait makes their values visible.
        pre, post, comb = self._load_coefficients(tok, gPost_v, gComb_v, gPre_v, copy_f32)

        # ---- this rank's slice of the token, or the routing of its MoE rows: loaded with the
        # Lamport state below, in one round trip ----
        x_in = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        if const_expr(self.moe_topk > 0):
            gFc2_v = cute.logical_divide(gFc2, (None, VEC))
            gShared_v = cute.logical_divide(gShared, (None, VEC))
            rows = cute.make_rmem_tensor(
                cute.make_layout((self.moe_topk, VEC), stride=(VEC, 1)), BFloat16
            )
            shared = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
            if const_expr(not routing_early):
                self._load_routing(tok, gPerm, gScale, perm, weight, before_wait=False)
            if const_expr(self.early_moe_rows):
                self._load_moe_rows(tok, vi, perm, gFc2_v, gShared_v, rows, shared, copy_bf16)
        else:
            cute.copy(copy_bf16, gX_v[tok, (None, vi)], x_in)

        # ---- Lamport state of this launch (read before any CTA bumps the arrival counter) ----
        if const_expr(self.mnnvl):
            # Flags (uint32): current, dirty, bytes per buffer, dirty stages, 4 x dirty bytes per
            # stage, arrival counter. All of them are read before this CTA arrives: the CTA counted
            # last (CTA 0 without the hand-over warp) rewrites them for the next launch.
            if const_expr(not self.early_clear):
                cur, dirty, buf_bytes, dirty_stages, stage_sizes = self._mnnvl_state(flags)
            data_off = Int64(cur) * buf_bytes
            # Warp 0, or the hand-over warp, counts the CTA once all its threads have read the flags;
            # the other warps go on.
            if const_expr(self.handover_warp):
                _arrive_barrier_1(Int32(self.threads_cta + 32), wait=False)
            elif tidx < 32:
                _arrive_barrier_1(Int32(self.threads_cta), wait=True)
                if tidx == 0:
                    _red_async_release_add_u32(flags + Int64(32), Int32(1))
            else:
                _arrive_barrier_1(Int32(self.threads_cta), wait=False)
        else:
            flag = _ld_volatile_s32(flag_addr + Int64(8))
            clear_size = _ld_volatile_s64(layout_addr)
            comm_size = _ld_volatile_s64(layout_addr + Int64(8))
            data_off = Int64(flag % 3) * comm_size
            clear_off = Int64((flag + 2) % 3) * comm_size
            if const_expr(self.handover_warp):
                _arrive_barrier_1(Int32(self.threads_cta + 32), wait=False)
            elif tidx < 32:
                _arrive_barrier_1(Int32(self.threads_cta), wait=True)
                if tidx == 0:
                    _atomic_add_s32(flag_addr, Int32(1))
            else:
                _arrive_barrier_1(Int32(self.threads_cta), wait=False)
        if const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

        # ---- push this rank's slice of the token to every rank ----
        if const_expr(self.moe_topk > 0):
            # MoE finalize: FP32 sum of the routed expert rows and the shared-expert output.
            if const_expr(not self.early_moe_rows):
                self._load_moe_rows(tok, vi, perm, gFc2_v, gShared_v, rows, shared, copy_bf16)
            acc = cute.make_rmem_tensor(cute.make_layout((VEC,)), Float32)
            for v in cutlass.range_constexpr(VEC):
                acc[v] = Float32(0.0)
            for k in cutlass.range_constexpr(self.moe_topk):
                if perm[k] >= 0:
                    for v in cutlass.range_constexpr(VEC):
                        acc[v] = _fma(rows[k, v].to(Float32), weight[k], acc[v])
            for v in cutlass.range_constexpr(VEC):
                x_in[v] = (acc[v] + shared[v].to(Float32)).to(BFloat16)
        x_words = cute.recast_tensor(x_in, Int32)
        w0 = x_words[0]
        w1 = x_words[1]
        w2 = x_words[2]
        w3 = x_words[3]
        if const_expr(self.mnnvl):
            # Every BF16 -0.0 becomes +0.0 (the library kernel's sanitizing), then one multicast
            # store reaches every rank.
            w0 = _bf16x2_neg_zero_to_zero(w0)
            w1 = _bf16x2_neg_zero_to_zero(w1)
            w2 = _bf16x2_neg_zero_to_zero(w2)
            w3 = _bf16x2_neg_zero_to_zero(w3)
            slot = (Int64(rank) * tot + idx) * Int64(16)
            _st_v4(mcast + data_off + slot, w0, w1, w2, w3)
        else:
            if w0 == neg0:
                w0 = Int32(0)
            if w1 == neg0:
                w1 = Int32(0)
            if w2 == neg0:
                w2 = Int32(0)
            if w3 == neg0:
                w3 = Int32(0)
            slot = (Int64(rank) * tot + idx) * Int64(16)
            for r in cutlass.range_constexpr(nranks):
                _st_v4(peers[r] + data_off + slot, w0, w1, w2, w3)

        # ---- clear the slot the previous launch used (``early_clear``: before the wait) ----
        if const_expr(self.mnnvl):
            if const_expr(not self.early_clear):
                self._clear_mnnvl_dirty(own, dirty, buf_bytes, dirty_stages, stage_sizes, idx, tot)
        else:
            # Its size in bytes (every Lamport kernel on the workspace), as whole 16-byte stores.
            clear_vecs = (clear_size + Int64(15)) // Int64(16)
            c = idx
            while c < clear_vecs:
                _st_v4(own + clear_off + c * Int64(16), neg0, neg0, neg0, neg0)
                c = c + tot

        # ---- wait for the token's slice of every rank ----
        got = cute.make_rmem_tensor(cute.make_layout((nranks, 4), stride=(4, 1)), Int32)
        pending = Int32(1)
        while pending != 0:
            pending = Int32(0)
            for r in cutlass.range_constexpr(nranks):
                at = own + data_off + (Int64(r) * tot + idx) * Int64(16)
                if const_expr(self.own_slot):
                    # This rank's slot holds the words just pushed: no wait for their copy.
                    a, b, cc, d = _ld_volatile_v4_or(at, Int32(rank == r), w0, w1, w2, w3)
                else:
                    a, b, cc, d = _ld_volatile_v4(at)
                got[r, 0] = a
                got[r, 1] = b
                got[r, 2] = cc
                got[r, 3] = d
                if a == neg0:
                    pending = Int32(1)
                if b == neg0:
                    pending = Int32(1)
                if cc == neg0:
                    pending = Int32(1)
                if d == neg0:
                    pending = Int32(1)

        # ---- x = BF16(FP32 sum in rank order), as the library kernel's FP32 accumulation ----
        x_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        for i in cutlass.range_constexpr(4):
            lo = bf16x2_lo(got[0, i])
            hi = bf16x2_hi(got[0, i])
            for r in cutlass.range_constexpr(1, nranks):
                lo = lo + bf16x2_lo(got[r, i])
                hi = hi + bf16x2_hi(got[r, i])
            x_bf[2 * i] = lo.to(BFloat16)
            x_bf[2 * i + 1] = hi.to(BFloat16)

        self._boundary(
            tok,
            tidx,
            vi,
            ctas,
            x_bf,
            r_bf,
            w_bf,
            pre,
            post,
            comb,
            gResOut_v,
            gOut_v,
            store_bf16,
            False,
            q_addr,
            sf_addr,
            gscale,
            mbar_addr,
        )

        # ---- without the hand-over warp, warp 0 reads the CTA's share of the regions into L2 ----
        if const_expr(self.l2_prefetch and not self.handover_warp):
            if tidx < 32:
                self._prefetch_l2_slice(tidx, pf0_addr, pf0_bytes)
                self._prefetch_l2_slice(tidx, pf1_addr, pf1_bytes)

        # ---- hand the triple buffer to the next launch once every CTA has read the flag ----
        if const_expr(not self.handover_warp):
            if bid == 0:
                if tidx == 0:
                    if const_expr(self.mnnvl):
                        arrived = _ld_acquire_s32(flags + Int64(32))
                        while arrived != grid:
                            arrived = _ld_acquire_s32(flags + Int64(32))
                        self._advance_state(cur, m, flags, flags)
                    else:
                        arrived = _ld_volatile_s32(flag_addr)
                        while arrived != grid:
                            arrived = _ld_volatile_s32(flag_addr)
                        self._advance_state(flag, m, flag_addr, layout_addr)


MhcAllReduceBoundaryKernel.ar_kernel.set_name_prefix(
    MhcAllReduceBoundaryKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
