# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's Q/K preparation of a GLM-5.3 generation step in one kernel (SM103, FP8 indexer keys).

After the indexer's GEMMs (``wq_b``, the fused ``wk | weights_proj``) and its key LayerNorm, the built-in
``Indexer.pre_indexer_proj`` runs FlashInfer's RoPE on the 64 rotary columns of every query head and of the key
(in place, one kernel), TRT-LLM's ``fused_cat_fp8`` on the 32 query heads (main stream) and on the key (aux stream,
joined by an event), an inductor kernel scaling the head weights by the query scales, and
(``Indexer._update_k_cache``) the key's scatter into the indexer K cache. ``IndexerQKQuantKernel`` does all of it in
one launch, per token row ``t`` and head ``h`` (the 32 query heads and the key):

    x[0:64]  = bf16(rope_interleaved(x[0:64], cos_sin[pos[t]]))     (FlashInfer: y0 = fma(x0, c, -x1 * s),
                                                                      y1 = fma(x1, c, x0 * s), FP32, one rounding)
    amax     = max(max_i |x_i|, 1e-12)
    scale    = ue8m0 ? 2^ceil(log2(amax * fp32(1/448))) : amax * fp32(1/448)      (fused_cat_fp8's bit rounding)
    fp8      = e4m3_satfinite_rn(x_i * rcp.approx.ftz(scale))
    weights[t, h] = (fp32(w[t, h]) * scale_h) * fp32(weight_scale_factor)         (the inductor kernel's order)
    K cache[slot(t)] = key fp8 row, K cache[scale slot(t)] = key scale           (the scatter kernel's addressing)

with the replaced kernels' arithmetic (explicit ``fma.rn`` / ``mul.rn`` so no contraction differs), so every output is
bit for bit theirs. The rotated BF16 columns are not written back: nothing reads them after the quantization.

Grid (rows, 4), 9 warps per CTA: warps 0-7 take query heads ``8 * blockIdx.y + warp``, warp 8 of ``blockIdx.y == 0``
takes the key. A lane holds four consecutive columns (``fused_cat_fp8``'s mapping). With PDL the kernel loads the
position, its cos / sin and the cache slots (host-written step inputs) before its ``griddepcontrol.wait`` and
releases its dependents right after it.

Key LayerNorm fold (``ln_tree``): the key warp can also take the key *before* the indexer's ``k_norm``
(``LayerNorm(128, eps 1e-6)`` under ``maybe_compile(dynamic=True)``: an inductor persistent reduction) and normalize
it in-kernel, bit for bit the inductor kernel the process runs, which removes that launch. The inductor kernel's
arithmetic depends on the config its autotuner kept, so the fold carries both reduction trees inductor can emit
(PTX of ``triton_per_fused__to_copy_native_layer_norm_0``, torch 2.14 / Triton on SM103):

* ``LN_TREE_16`` (XBLOCK 8 or 32, 2 warps: 16 threads per row, 8 columns each): per thread
  ``((e0 + e2) + (e4 + e6)) + ((e1 + e3) + (e5 + e7))`` (its packed ``add.f32x2`` pairs), then a butterfly over the 16
  threads (xor 8, 4, 2, 1); squares ``mul`` then the same tree (no contraction: a select sits between).
* ``LN_TREE_64`` (XBLOCK 1, 2 warps: 64 threads per row, 2 columns each; also the static one-row graph's): per thread
  ``x0 + x1``, a butterfly (xor 16 .. 1) per warp, then the two warps' sums; squares ``fma(d0, d0, d1 * d1)``.

Both then: ``mean = div.full(sum, 128)``, ``d = x - mean``, ``var = div.full(sum_sq, 128)``,
``rstd = rsqrt.approx.ftz(var + 1e-6)``, ``y = bf16(fma(d * rstd, weight, bias))``; every operation is emitted as
the same PTX instruction (explicit ``.rn``, so nothing contracts differently). A thread of the 16-thread tree is two
lanes here (xor 1), one of the 64-thread tree half a lane.
"""

import functools

import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.norm.utils import cvt_and_store_4xf32_to_fp8_hw, get_ptr_as_int64, rcp_approx_ftz

HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
_HEADS_PER_CTA = 8
_WARP = 32
_ELEMS = 4  # columns per lane
_INV_FP8_E4M3_MAX = float(np.float32(1.0) / np.float32(448.0))
_MIN_AMAX = float(np.float32(1.0e-12))
#: Key LayerNorm fold: 0 = the key arrives normalized; else the inductor reduction tree to reproduce.
LN_TREE_NONE = 0
LN_TREE_16 = 16  # XBLOCK 8 / 32, 2 warps: 16 threads x 8 columns per row
LN_TREE_64 = 64  # XBLOCK 1, 2 warps: 64 threads x 2 columns per row
_LN_EPS = float(np.float32(1.0e-6))
_LN_N = float(np.float32(HEAD_DIM))


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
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
        )
    )


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _f32_op2(opcode: str):
    @dsl_user_op
    def op(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                f"{opcode} $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    return op


_add_rn = _f32_op2("add.rn.f32")
_sub_rn = _f32_op2("sub.rn.f32")
_div_full = _f32_op2("div.full.f32")


@dsl_user_op
def _rsqrt_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    """libdevice ``__nv_rsqrtf`` as Triton links it: ``rsqrt.approx.ftz.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ue8m0(ratio: Float32, *, loc=None, ip=None) -> Float32:
    """``fused_cat_fp8``'s UE8M0 scale: the exponent of ``ratio``, one up when its mantissa is not zero."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(ratio).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 b, m, e;\n.reg .pred p;\nmov.b32 b, $1;\nand.b32 m, b, 0x007FFFFF;\n"
            "and.b32 e, b, 0x7F800000;\nsetp.ne.u32 p, m, 0;\n@p add.u32 e, e, 0x00800000;\nmov.b32 $0, e;\n}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """``fmaxf`` (PTX ``max.f32``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _fabs(a: Float32, *, loc=None, ip=None) -> Float32:
    """``fabsf`` (PTX ``abs.f32``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _bf16_round(a: Float32, *, loc=None, ip=None) -> Float32:
    """FP32 -> BF16 (round to nearest even) -> FP32: a ``cast_store`` to BF16 read back."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\ncvt.f32.bf16 $0, h;\n}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _ln_tree16(e0: Float32, e1: Float32, e2: Float32, e3: Float32) -> Float32:
    """Row sum in the 16-thread tree: a lane holds columns 4l..4l+3 = half of inductor thread l // 2's eight; that
    thread sums ((c0 + c2) + (c4 + c6)) + ((c1 + c3) + (c5 + c7)), then a butterfly xor 8, 4, 2, 1 over threads
    (xor 16, 8, 4, 2 over lanes). Every lane ends with the row sum."""
    a = _add_rn(e0, e2)  # lane 2k: c0 + c2, lane 2k + 1: c4 + c6
    b = _add_rn(e1, e3)  # c1 + c3 / c5 + c7
    p = _add_rn(a, cute.arch.shuffle_sync_bfly(a, offset=1))
    q = _add_rn(b, cute.arch.shuffle_sync_bfly(b, offset=1))
    s = _add_rn(p, q)
    for i in range(4):  # unrolled at trace time (helpers are not preprocessed)
        s = _add_rn(s, cute.arch.shuffle_sync_bfly(s, offset=16 >> i))
    return s


def _ln_tree64(sa: Float32, sb: Float32) -> Float32:
    """Row sum in the 64-thread tree from the per-thread partials of inductor threads 2l (``sa``) and 2l + 1 (``sb``):
    a per-warp butterfly xor 16, 8, 4, 2 over its lanes (xor 8, 4, 2, 1 here), xor 1 (``sa + sb``), then the two
    warps' sums (lanes 0-15 and 16-31 here)."""
    for i in range(4):  # unrolled at trace time (helpers are not preprocessed)
        sa = _add_rn(sa, cute.arch.shuffle_sync_bfly(sa, offset=8 >> i))
        sb = _add_rn(sb, cute.arch.shuffle_sync_bfly(sb, offset=8 >> i))
    s = _add_rn(sa, sb)
    return _add_rn(s, cute.arch.shuffle_sync_bfly(s, offset=16))


def _ln_sum(e0: Float32, e1: Float32, e2: Float32, e3: Float32, ln_tree: int) -> Float32:
    if ln_tree == LN_TREE_64:
        return _ln_tree64(_add_rn(e0, e1), _add_rn(e2, e3))
    return _ln_tree16(e0, e1, e2, e3)


class IndexerQKQuantKernel:
    """RoPE + FP8 quantization of the indexer query heads and key, head-weight scaling and the K-cache write."""

    def __init__(self, ue8m0: bool, ln_tree: int = LN_TREE_NONE, write_key: bool = False):
        self.ue8m0 = ue8m0
        self.ln_tree = ln_tree
        self.write_key = write_key

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # [M, HEADS * HEAD_DIM] bf16, wq_b output
        mK: cute.Tensor,  # [M, HEAD_DIM] bf16: the key LayerNorm's output, or (ln_tree) its input (row-strided view)
        mLnW: cute.Tensor,  # [HEAD_DIM] fp32 key LayerNorm weight (ln_tree only)
        mLnB: cute.Tensor,  # [HEAD_DIM] fp32 key LayerNorm bias (ln_tree only)
        mKout: cute.Tensor,  # [M, HEAD_DIM] bf16 normalized key (write_key only: the eager check's copy)
        mW: cute.Tensor,  # [M, HEADS] bf16 (strided view), head weights
        mPos: cute.Tensor,  # [M] int32 / int64 positions
        mCosSin: cute.Tensor,  # [max_positions, ROPE_DIM] fp32: cos (32) | sin (32)
        mQfp8: cute.Tensor,  # [M, HEADS * HEAD_DIM] uint8 (e4m3 bits)
        mQscale: cute.Tensor,  # [M, HEADS] fp32
        mWout: cute.Tensor,  # [M, HEADS] fp32
        mKfp8: cute.Tensor,  # [M, HEAD_DIM] uint8
        mKscale: cute.Tensor,  # [M] fp32
        mSlotFp8: cute.Tensor,  # [>= M] int64
        mSlotScale: cute.Tensor,  # [>= M] int64
        cache_base: Int64,
        d1: Int64,
        d2: Int64,
        d3: Int64,
        s0: Int64,
        s1: Int64,
        s2: Int64,
        s3: Int64,
        cache_rows: Int32,
        weight_factor: Float32,
        M: Int32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mQ,
            mK,
            mLnW,
            mLnB,
            mKout,
            mW,
            mPos,
            mCosSin,
            mQfp8,
            mQscale,
            mWout,
            mKfp8,
            mKscale,
            mSlotFp8,
            mSlotScale,
            cache_base,
            d1,
            d2,
            d3,
            s0,
            s1,
            s2,
            s3,
            cache_rows,
            weight_factor,
            enable_pdl,
        ).launch(
            grid=[M, HEADS // _HEADS_PER_CTA, 1],
            block=[(_HEADS_PER_CTA + 1) * _WARP, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mLnW: cute.Tensor,
        mLnB: cute.Tensor,
        mKout: cute.Tensor,
        mW: cute.Tensor,
        mPos: cute.Tensor,
        mCosSin: cute.Tensor,
        mQfp8: cute.Tensor,
        mQscale: cute.Tensor,
        mWout: cute.Tensor,
        mKfp8: cute.Tensor,
        mKscale: cute.Tensor,
        mSlotFp8: cute.Tensor,
        mSlotScale: cute.Tensor,
        cache_base: Int64,
        d1: Int64,
        d2: Int64,
        d3: Int64,
        s0: Int64,
        s1: Int64,
        s2: Int64,
        s3: Int64,
        cache_rows: Int32,
        weight_factor: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, group, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = tidx % _WARP
        ue8m0: cutlass.Constexpr[bool] = self.ue8m0
        ln_tree: cutlass.Constexpr[int] = self.ln_tree
        write_key: cutlass.Constexpr[bool] = self.write_key
        half: cutlass.Constexpr[int] = ROPE_DIM // 2
        is_key = warp == _HEADS_PER_CTA
        head = group * _HEADS_PER_CTA + warp
        col = lane * _ELEMS

        # Host-written step inputs (positions, cache slots) and the constant cos / sin table: before the wait.
        pos = Int64(mPos[row])
        cs = cute.make_rmem_tensor((4,), Float32)
        cs.fill(0.0)
        if col < ROPE_DIM:
            # pairs j = 2 * lane, 2 * lane + 1: cos at j, sin at half + j
            for p in cutlass.range_constexpr(2):
                cs[p] = mCosSin[pos, lane * 2 + p]
                cs[2 + p] = mCosSin[pos, half + lane * 2 + p]
        slots = cute.make_rmem_tensor((2,), cutlass.Int64)
        slots.fill(-1)
        # Key LayerNorm weight / bias (constant parameters; ln_tree only): before the wait.
        lnw = cute.make_rmem_tensor((_ELEMS,), Float32)
        lnb = cute.make_rmem_tensor((_ELEMS,), Float32)
        lnw.fill(0.0)
        lnb.fill(0.0)
        if is_key:
            if row < cache_rows:
                slots[0] = Int64(mSlotFp8[row])
                slots[1] = Int64(mSlotScale[row])
            if cutlass.const_expr(ln_tree != LN_TREE_NONE):
                for e in cutlass.range_constexpr(_ELEMS):
                    lnw[e] = mLnW[col + e]
                    lnb[e] = mLnB[col + e]

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if warp < _HEADS_PER_CTA or group == 0:
            v = cute.make_rmem_tensor((_ELEMS,), Float32)
            if is_key:
                for e in cutlass.range_constexpr(_ELEMS):
                    v[e] = Float32(mK[row, col + e])
                if cutlass.const_expr(ln_tree != LN_TREE_NONE):
                    # The key LayerNorm in the inductor kernel's order (module docstring), on the pre-norm key.
                    mean = _div_full(_ln_sum(v[0], v[1], v[2], v[3], ln_tree), Float32(_LN_N))
                    d = cute.make_rmem_tensor((_ELEMS,), Float32)
                    for e in cutlass.range_constexpr(_ELEMS):
                        d[e] = _sub_rn(v[e], mean)
                    if cutlass.const_expr(ln_tree == LN_TREE_64):
                        # per 64-thread-tree thread (two columns): fma(d0, d0, d1 * d1)
                        ssq = _ln_tree64(
                            _fma_rn(d[0], d[0], _mul_rn(d[1], d[1])),
                            _fma_rn(d[2], d[2], _mul_rn(d[3], d[3])),
                        )
                    else:
                        ssq = _ln_tree16(
                            _mul_rn(d[0], d[0]),
                            _mul_rn(d[1], d[1]),
                            _mul_rn(d[2], d[2]),
                            _mul_rn(d[3], d[3]),
                        )
                    var = _div_full(ssq, Float32(_LN_N))
                    rstd = _rsqrt_ftz(_add_rn(var, Float32(_LN_EPS)))
                    for e in cutlass.range_constexpr(_ELEMS):
                        v[e] = _bf16_round(_fma_rn(_mul_rn(d[e], rstd), lnw[e], lnb[e]))
                    if cutlass.const_expr(write_key):
                        for e in cutlass.range_constexpr(_ELEMS):
                            mKout[row, col + e] = v[e].to(cutlass.BFloat16)
            else:
                for e in cutlass.range_constexpr(_ELEMS):
                    v[e] = Float32(mQ[row, head * HEAD_DIM + col + e])
            if col < ROPE_DIM:
                # FlashInfer's interleaved RoPE: y[2j] = x[2j] c_j - x[2j+1] s_j, y[2j+1] = x[2j+1] c_j + x[2j] s_j,
                # stored to BF16 and read back by fused_cat_fp8.
                for p in cutlass.range_constexpr(2):
                    x0 = v[2 * p]
                    x1 = v[2 * p + 1]
                    v[2 * p] = _bf16_round(_fma_rn(x0, cs[p], _mul_rn(-x1, cs[2 + p])))
                    v[2 * p + 1] = _bf16_round(_fma_rn(x1, cs[p], _mul_rn(x0, cs[2 + p])))
            local = _fmax(_fmax(_fabs(v[0]), _fabs(v[1])), _fmax(_fabs(v[2]), _fabs(v[3])))
            for i in cutlass.range_constexpr(5):
                local = _fmax(local, cute.arch.shuffle_sync_bfly(local, offset=16 >> i))
            amax = _fmax(local, Float32(_MIN_AMAX))
            scale = _mul_rn(amax, Float32(_INV_FP8_E4M3_MAX))
            if cutlass.const_expr(ue8m0):
                scale = _ue8m0(scale)
            inv = rcp_approx_ftz(scale)
            q0 = _mul_rn(v[0], inv)
            q1 = _mul_rn(v[1], inv)
            q2 = _mul_rn(v[2], inv)
            q3 = _mul_rn(v[3], inv)
            if is_key:
                kaddr = get_ptr_as_int64(mKfp8, Int64(row) * HEAD_DIM + col)
                cvt_and_store_4xf32_to_fp8_hw(q0, q1, q2, q3, kaddr, cutlass.Float8E4M3FN)
                if lane == 0:
                    mKscale[row] = scale
                if row < cache_rows:
                    if slots[0] >= 0:
                        if slots[1] >= 0:
                            # flatIndexToMemoryOffset over the pool's [d0, d1, d2, d3] and byte strides.
                            f = slots[0] + col
                            i3 = f % d3
                            f = f // d3
                            i2 = f % d2
                            f = f // d2
                            i1 = f % d1
                            i0 = f // d1
                            dst = cache_base + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3
                            cvt_and_store_4xf32_to_fp8_hw(q0, q1, q2, q3, dst, cutlass.Float8E4M3FN)
                            if lane == 0:
                                g = slots[1]
                                j3 = g % d3
                                g = g // d3
                                j2 = g % d2
                                g = g // d2
                                j1 = g % d1
                                j0 = g // d1
                                _st_global_f32(
                                    cache_base + j0 * s0 + j1 * s1 + j2 * s2 + j3 * s3, scale
                                )
            else:
                qaddr = get_ptr_as_int64(
                    mQfp8, Int64(row) * (HEADS * HEAD_DIM) + head * HEAD_DIM + col
                )
                cvt_and_store_4xf32_to_fp8_hw(q0, q1, q2, q3, qaddr, cutlass.Float8E4M3FN)
                if lane == 0:
                    mQscale[row, head] = scale
                    w = Float32(mW[row, head])
                    mWout[row, head] = _mul_rn(_mul_rn(w, scale), weight_factor)


@functools.cache
def _compile(
    ue8m0: bool,
    pos_dtype: torch.dtype,
    enable_pdl: bool,
    ln_tree: int = LN_TREE_NONE,
    write_key: bool = False,
):
    kernel_obj = IndexerQKQuantKernel(ue8m0, ln_tree, write_key)
    m = cute.sym_int()
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (m, HEADS * HEAD_DIM), stride_order=(1, 0), assumed_align=16
    )
    if ln_tree == LN_TREE_NONE:
        k_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (m, HEAD_DIM), stride_order=(1, 0), assumed_align=16
        )
    else:
        # the wk | weights_proj output's first HEAD_DIM columns (row stride 160 in the engine)
        k_fake = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (m, HEAD_DIM), (cute.sym_int64(divisibility=4), 1), assumed_align=8
        )
    lnw_fake = cute.runtime.make_fake_compact_tensor(Float32, (HEAD_DIM,), assumed_align=16)
    lnb_fake = cute.runtime.make_fake_compact_tensor(Float32, (HEAD_DIM,), assumed_align=16)
    kout_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), HEAD_DIM), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (m, HEADS), (cute.sym_int64(), 1), assumed_align=2
    )
    pos_fake = cute.runtime.make_fake_compact_tensor(
        {torch.int32: cutlass.Int32, torch.int64: cutlass.Int64}[pos_dtype], (m,), assumed_align=4
    )
    cs_fake = cute.runtime.make_fake_compact_tensor(
        Float32, (cute.sym_int(), ROPE_DIM), stride_order=(1, 0), assumed_align=16
    )
    qfp8_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (m, HEADS * HEAD_DIM), stride_order=(1, 0), assumed_align=16
    )
    qs_fake = cute.runtime.make_fake_compact_tensor(
        Float32, (m, HEADS), stride_order=(1, 0), assumed_align=4
    )
    wo_fake = cute.runtime.make_fake_compact_tensor(
        Float32, (m, HEADS), stride_order=(1, 0), assumed_align=4
    )
    kfp8_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (m, HEAD_DIM), stride_order=(1, 0), assumed_align=16
    )
    ks_fake = cute.runtime.make_fake_compact_tensor(Float32, (m,), assumed_align=4)
    sf_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (cute.sym_int(),), assumed_align=8
    )
    ss_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (cute.sym_int(),), assumed_align=8
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        q_fake,
        k_fake,
        lnw_fake,
        lnb_fake,
        kout_fake,
        w_fake,
        pos_fake,
        cs_fake,
        qfp8_fake,
        qs_fake,
        wo_fake,
        kfp8_fake,
        ks_fake,
        sf_fake,
        ss_fake,
        Int64(0),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int32(0),
        Float32(1.0),
        Int32(1),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def indexer_qk_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weight_scale_factor: float,
    ue8m0: bool,
    *,
    k_cache: torch.Tensor = None,
    slot_mapping_fp8: torch.Tensor = None,
    slot_mapping_scale: torch.Tensor = None,
    cache_rows: int = 0,
    enable_pdl: bool,
    ln_tree: int = LN_TREE_NONE,
    k_norm_weight: torch.Tensor = None,
    k_norm_bias: torch.Tensor = None,
    key_out: torch.Tensor = None,
):
    """RoPE + FP8-quantize the indexer query heads and key, scale the head weights, write the key into the K cache.

    Same bits as FlashInfer's ``apply_rope_with_cos_sin_cache_inplace`` (interleaved) on ``q[..., :64]`` per head
    and ``k[:, :64]``, ``fused_cat_fp8`` on each, ``weights * q_scale * weight_scale_factor`` and
    ``indexer_k_cache_scatter_op``.

    Args:
        q: wq_b output [M, 32 * 128], BF16, contiguous.
        k: Key LayerNorm output [M, 128], BF16, contiguous; with ``ln_tree`` its input instead (unit column stride,
            row stride a multiple of 4, 8-byte aligned: the wk | weights_proj output's first 128 columns).
        weights: Head weights [M, 32], BF16, unit column stride.
        positions: [M] int32 / int64.
        cos_sin: [max_positions, 64] FP32 (cos | sin), contiguous.
        k_cache: The layer's indexer K pool [d0, d1, d2, d3] uint8 (any strides), or None (no cache write).
        slot_mapping_fp8 / slot_mapping_scale: [>= cache_rows] int64 flat byte indices (``-1``: no write).
        cache_rows: Rows written into the cache (the first ``cache_rows``; the batch's token count).
        ln_tree: ``LN_TREE_16`` / ``LN_TREE_64``: normalize ``k`` in-kernel as the inductor LayerNorm with that
            reduction tree (``k_norm_weight`` / ``k_norm_bias``: [128] FP32, contiguous); ``LN_TREE_NONE``: ``k`` is
            normalized already.
        key_out: With ``ln_tree``, also store the normalized BF16 key here ([M, 128], contiguous; eager checks).

    Returns:
        ``(q_fp8 [M, 32, 128], q_scale [M, 32, 1], weights [M, 32] fp32, k_fp8 [M, 128], k_scale [M, 1])``.
    """
    num_rows = q.shape[0]
    q_fp8 = torch.empty((num_rows, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=q.device)
    q_scale = torch.empty((num_rows, HEADS, 1), dtype=torch.float32, device=q.device)
    w_out = torch.empty((num_rows, HEADS), dtype=torch.float32, device=q.device)
    k_fp8 = torch.empty((num_rows, HEAD_DIM), dtype=torch.float8_e4m3fn, device=q.device)
    k_scale = torch.empty((num_rows, 1), dtype=torch.float32, device=q.device)
    if num_rows == 0:
        return q_fp8, q_scale, w_out, k_fp8, k_scale
    if k_cache is not None and cache_rows > 0:
        if k_cache.dim() != 4 or k_cache.element_size() != 1:
            raise ValueError(
                f"indexer K pool must be 4-D bytes, got {k_cache.dtype} {tuple(k_cache.shape)}"
            )
        d = k_cache.shape
        st = k_cache.stride()
        cache_args = (
            k_cache.data_ptr(),
            d[1],
            d[2],
            d[3],
            st[0],
            st[1],
            st[2],
            st[3],
            min(int(cache_rows), num_rows),
        )
        slots, slots_scale = slot_mapping_fp8, slot_mapping_scale
    else:
        cache_args = (0, 1, 1, 1, 1, 1, 1, 1, 0)
        slots = slots_scale = torch.zeros(1, dtype=torch.int64, device=q.device)
    if ln_tree == LN_TREE_NONE:
        lnw = lnb = _dummy(q.device, torch.float32)
        kout = _dummy(q.device, torch.bfloat16)
        key_out = None
    else:
        if ln_tree not in (LN_TREE_16, LN_TREE_64):
            raise ValueError(f"unknown key LayerNorm tree {ln_tree}")
        if (
            k.dim() != 2
            or k.shape[1] != HEAD_DIM
            or k.stride(1) != 1
            or k.stride(0) % 4 != 0
            or k.data_ptr() % 8 != 0
            or k.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"pre-norm key must be BF16 rows of {HEAD_DIM}: {tuple(k.shape)} {k.stride()}"
            )
        lnw, lnb = k_norm_weight, k_norm_bias
        for t in (lnw, lnb):
            if t.dtype != torch.float32 or not t.is_contiguous() or t.numel() != HEAD_DIM:
                raise ValueError("key LayerNorm weight / bias must be contiguous FP32 [128]")
        if key_out is not None and (
            key_out.shape != (num_rows, HEAD_DIM)
            or not key_out.is_contiguous()
            or key_out.dtype != torch.bfloat16
        ):
            raise ValueError("key_out must be contiguous BF16 [M, 128]")
        kout = key_out if key_out is not None else _dummy(q.device, torch.bfloat16)
    kernel = _compile(
        bool(ue8m0), positions.dtype, bool(enable_pdl), int(ln_tree), key_out is not None
    )
    kernel(
        q,
        k,
        lnw,
        lnb,
        kout,
        weights,
        positions,
        cos_sin,
        q_fp8.view(torch.uint8).view(num_rows, HEADS * HEAD_DIM),
        q_scale.view(num_rows, HEADS),
        w_out,
        k_fp8.view(torch.uint8),
        k_scale.view(num_rows),
        slots,
        slots_scale,
        *cache_args,
        float(np.float32(weight_scale_factor)),
        num_rows,
    )
    return q_fp8, q_scale, w_out, k_fp8, k_scale


_DUMMIES = {}


def _dummy(device, dtype):
    """Unread placeholders for the fold's operands when it is off: FP32 [128] (weight / bias), BF16 [1, 128] (key).
    Both are made at the first (eager) call, so no capture allocates one."""
    if (device, dtype) not in _DUMMIES:
        _DUMMIES[(device, torch.float32)] = torch.zeros(
            (HEAD_DIM,), dtype=torch.float32, device=device
        )
        _DUMMIES[(device, torch.bfloat16)] = torch.zeros(
            (1, HEAD_DIM), dtype=torch.bfloat16, device=device
        )
    return _DUMMIES[(device, dtype)]


__all__ = [
    "IndexerQKQuantKernel",
    "indexer_qk_quant",
    "LN_TREE_NONE",
    "LN_TREE_16",
    "LN_TREE_64",
]
