# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM107 CuTe DSL split-K merge for NVFP4 sparse GQA with inline NVFP4 / FP8 quantization."""

from __future__ import annotations

import functools
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..dense import act_quant
from ..dense.act_quant import (
    FP8,
    NONE,
    NVFP4,
    QuantConstants,
    abs_max4,
    e2m1x4,
    e4m3x4,
    max_f32,
    nvfp4_block_scale,
    rcp_rn,
    store_scale,
)
from ._sm107_mma import is_sm107

_VEC_F32 = 4  # 128-bit float4 loads (two per lane -> 8 elements/lane x 32 lanes = 256 head_dim)
_VEC_BF16 = 8  # 128-bit bf16x8 store per lane


@dsl_user_op
def _st_global_u32_zsp(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def zero_scale_pad(
    scales: cute.Tensor, rows, padded_cols: cutlass.Constexpr[int], global_tid, total_threads
):
    rem = Int32(rows) & Int32(127)
    if rem != Int32(0):
        base = Int64(scales.iterator.toint()) + Int64(Int32(rows) >> Int32(7)) * Int64(
            128 * padded_cols
        )
        tile_words = Int32(32 * padded_cols)
        for w in cutlass.range(Int32(global_tid), tile_words, Int32(total_threads), unroll=1):
            r_in_tile = ((w & Int32(3)) << Int32(5)) | ((w >> Int32(2)) & Int32(31))
            if r_in_tile >= rem:
                _st_global_u32_zsp(base + Int64(w) * Int64(4), Int32(0))


@dsl_user_op
def _is_finite_f32(val, *, loc=None, ip=None) -> Int32:
    """Return 1 if ``val`` is finite, else 0."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\ttestp.finite.f32 p, $1;\n\tselp.u32 $0, 1, 0, p;\n\t}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_f64_to_bf16_bits(num64, den64, *, loc=None, ip=None) -> Int16:
    """Single-step IEEE-754 RNE ``bf16(num64 / den64)`` without narrowing through FP32."""
    return Int16(
        llvm.inline_asm(
            T.i16(),
            [Float64(num64).ir_value(loc=loc, ip=ip), Float64(den64).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f64 q;
                .reg .b16 bh;
                div.rn.f64 q, $1, $2;
                cvt.rn.bf16.f64 bh, q;
                mov.b16 $0, bh;
            }""",
            "=h,d,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16_from_bits(bits: Int16, *, loc=None, ip=None) -> BFloat16:
    return BFloat16(
        llvm.inline_asm(
            BFloat16.mlir_type,
            [Int16(bits).ir_value(loc=loc, ip=ip)],
            "mov.b16 $0, $1;",
            "=h,h",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class SparseGqaMergeKernel:
    """Warp-per-head split-K log-sum-exp merge with optional bit-exact inline NVFP4/FP8 quant."""

    def __init__(
        self,
        num_q_heads: int,
        head_dim: int,
        num_splits: int,
        heads_per_cta: int,
        quant: int = NONE,
        use_pdl: bool = False,
    ):
        assert head_dim == 256
        assert num_q_heads % heads_per_cta == 0
        assert num_splits >= 2
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim
        self.num_splits = num_splits
        self.heads_per_cta = heads_per_cta
        self.head_groups = num_q_heads // heads_per_cta
        self.num_threads = heads_per_cta * 32
        self.quant = quant
        self.cols = num_q_heads * head_dim
        self.padded_cols = act_quant.padded_scale_cols(self.cols) if quant == NVFP4 else 0
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        q_scale: Optional[cute.Tensor],
        q_data: Optional[cute.Tensor],
        q_sf: Optional[cute.Tensor],
        rows: Int32,
        stream,
    ):
        self.kernel(partial_output, partial_lse, output, q_scale, q_data, q_sf, rows).launch(
            grid=[rows, self.head_groups, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        q_scale: Optional[cute.Tensor],
        q_data: Optional[cute.Tensor],
        q_sf: Optional[cute.Tensor],
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, head_grp, _ = cute.arch.block_idx()
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        h = head_grp * Int32(self.heads_per_cta) + warp_id
        rh = row * Int32(self.num_q_heads) + h

        qc = None
        if cutlass.const_expr(self.quant != NONE):
            qc = QuantConstants(self.quant, q_scale)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        neg_inf = Float32(-float("inf"))
        weights = cute.make_rmem_tensor((self.num_splits,), Float32)
        denom = Float32(0.0)
        if cutlass.const_expr(self.num_splits <= 32):
            lv_lane = neg_inf
            if lane < Int32(self.num_splits):
                lv_lane = Float32(partial_lse[lane, rh])
            max_lse = lv_lane
            for off in (16, 8, 4, 2, 1):
                max_lse = max_f32(max_lse, cute.arch.shuffle_sync_bfly(max_lse, offset=off))
            has_val = max_lse > neg_inf
            w_lane = Float32(0.0)
            if lane < Int32(self.num_splits):
                if has_val:
                    if lv_lane > neg_inf:
                        w_lane = cute.math.exp2(lv_lane - max_lse, fastmath=False)
            for sp in cutlass.range_constexpr(self.num_splits):
                w_sp = cute.arch.shuffle_sync(w_lane, sp)
                weights[sp] = w_sp
                denom = denom + w_sp
        else:
            lse_vals = cute.make_rmem_tensor((self.num_splits,), Float32)
            max_lse = neg_inf
            for sp in cutlass.range_constexpr(self.num_splits):
                lv = Float32(partial_lse[sp, rh])
                lse_vals[sp] = lv
                max_lse = max_f32(lv, max_lse)
            has_val = max_lse > neg_inf
            for sp in cutlass.range_constexpr(self.num_splits):
                lv = lse_vals[sp]
                w_sp = Float32(0.0)
                if has_val:
                    if lv > neg_inf:
                        w_sp = cute.math.exp2(lv - max_lse, fastmath=False)
                weights[sp] = w_sp
                denom = denom + w_sp

        acc = cute.make_rmem_tensor((_VEC_BF16,), Float32)
        acc.fill(Float32(0.0))
        f0 = cute.make_rmem_tensor((_VEC_F32,), Float32)
        f1 = cute.make_rmem_tensor((_VEC_F32,), Float32)
        v_idx0 = lane * Int32(2)
        v_idx1 = v_idx0 + Int32(1)
        for sp in cutlass.range_constexpr(self.num_splits):
            w_sp = weights[sp]
            p_vecs = cute.zipped_divide(partial_output[sp, rh, None], (_VEC_F32,))
            if w_sp > Float32(0.0):
                cute.autovec_copy(p_vecs[(None, v_idx0)], f0)
                cute.autovec_copy(p_vecs[(None, v_idx1)], f1)
                for e in cutlass.range_constexpr(_VEC_F32):
                    acc[e] = acc[e] + f0[e] * w_sp
                    acc[e + _VEC_F32] = acc[e + _VEC_F32] + f1[e] * w_sp

        res = cute.make_rmem_tensor((_VEC_BF16,), BFloat16)
        if denom > Float32(0.0):
            inv_denom = rcp_rn(denom)
            any_nonfin = Int32(0)
            for e in cutlass.range_constexpr(_VEC_BF16):
                res[e] = (acc[e] * inv_denom).to(BFloat16)
                if _is_finite_f32(acc[e]) == Int32(0):
                    any_nonfin = Int32(1)
            if any_nonfin != Int32(0):
                acc64 = cute.make_rmem_tensor((_VEC_BF16,), Float64)
                acc64.fill(Float64(0.0))
                denom64 = Float64(0.0)
                for sp in cutlass.range_constexpr(self.num_splits):
                    w_sp = weights[sp]
                    p_vecs = cute.zipped_divide(partial_output[sp, rh, None], (_VEC_F32,))
                    if w_sp > Float32(0.0):
                        w64 = Float64(w_sp)
                        denom64 = denom64 + w64
                        cute.autovec_copy(p_vecs[(None, v_idx0)], f0)
                        cute.autovec_copy(p_vecs[(None, v_idx1)], f1)
                        for e in cutlass.range_constexpr(_VEC_F32):
                            acc64[e] = acc64[e] + Float64(f0[e]) * w64
                            acc64[e + _VEC_F32] = acc64[e + _VEC_F32] + Float64(f1[e]) * w64
                for e in cutlass.range_constexpr(_VEC_BF16):
                    if _is_finite_f32(acc[e]) == Int32(0):
                        res[e] = _bf16_from_bits(_div_f64_to_bf16_bits(acc64[e], denom64))
        else:
            res.fill(BFloat16(0.0))

        out_vecs = cute.zipped_divide(output[rh, None], (_VEC_BF16,))
        cute.autovec_copy(res, out_vecs[(None, lane)])

        if cutlass.const_expr(self.quant != NONE):
            v = cute.make_rmem_tensor((_VEC_BF16,), Float32)
            v.store(res.load().to(Float32))
            flat_vec = h * Int32(self.head_dim // _VEC_BF16) + lane
            if cutlass.const_expr(self.quant == FP8):
                q_data[row, Int32(2) * flat_vec] = e4m3x4(v[0], v[1], v[2], v[3], qc.factor)
                q_data[row, Int32(2) * flat_vec + Int32(1)] = e4m3x4(
                    v[4], v[5], v[6], v[7], qc.factor
                )
            else:
                vmax = max_f32(abs_max4(v[0], v[1], v[2], v[3]), abs_max4(v[4], v[5], v[6], v[7]))
                vmax = max_f32(vmax, cute.arch.shuffle_sync_bfly(vmax, offset=1))
                byte, out_scale = nvfp4_block_scale(vmax, qc.sf_scale, qc.rcp_sf_scale, qc.rcp_six)
                lo = e2m1x4(v[0], v[1], v[2], v[3], out_scale)
                hi = e2m1x4(v[4], v[5], v[6], v[7], out_scale)
                q_data[row, flat_vec] = lo | (hi << Int32(16))
                if (lane & Int32(1)) == Int32(0):
                    store_scale(q_sf, row, Int32(2) * flat_vec, self.padded_cols, byte)

        if cutlass.const_expr(self.quant == NVFP4):
            zero_scale_pad(
                q_sf,
                rows,
                self.padded_cols,
                (row * Int32(self.head_groups) + head_grp) * Int32(self.num_threads) + tidx,
                rows * Int32(self.head_groups * self.num_threads),
            )


SparseGqaMergeKernel.kernel.set_name_prefix(
    SparseGqaMergeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _pick_heads_per_cta(rows: int, num_q_heads: int) -> int:
    total = rows * num_q_heads
    if total <= 64:
        return 1
    if total <= 768 and num_q_heads % 2 == 0:
        return 2
    if num_q_heads % 4 == 0:
        return 4
    if num_q_heads % 2 == 0:
        return 2
    return 1


@functools.cache
def _compile_merge(
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    heads_per_cta: int,
    quant: int,
    use_pdl: bool,
):
    rh = cute.sym_int()
    rows = cute.sym_int()
    po_fake = cute.runtime.make_fake_tensor(
        Float32,
        (num_splits, rh, head_dim),
        stride=(cute.sym_int64(divisibility=_VEC_F32), head_dim, 1),
        assumed_align=16,
    )
    lse_fake = cute.runtime.make_fake_tensor(
        Float32,
        (num_splits, rh),
        stride=(cute.sym_int64(), 1),
        assumed_align=4,
    )
    out_fake = cute.runtime.make_fake_tensor(
        BFloat16,
        (rh, head_dim),
        stride=(head_dim, 1),
        assumed_align=16,
    )
    quantized = (None, None, None)
    if quant != NONE:
        q_cols = (num_q_heads * head_dim) // (4 if quant == FP8 else 8)
        quantized = (
            cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
            cute.runtime.make_fake_tensor(
                Int32, (rows, q_cols), stride=(q_cols, 1), assumed_align=4
            ),
            cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4)
            if quant == NVFP4
            else None,
        )
    return cute.compile(
        SparseGqaMergeKernel(num_q_heads, head_dim, num_splits, heads_per_cta, quant, use_pdl),
        po_fake,
        lse_fake,
        out_fake,
        *quantized,
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def supports_cute_merge(
    output: torch.Tensor,
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
) -> bool:
    return (
        is_sm107(output.device)
        and torch.cuda.get_device_capability(0) == (10, 7)
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
        and head_dim == 256
        and num_splits >= 2
        and (num_q_heads * head_dim) % 64 == 0
    )


def sparse_gqa_merge_cute(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    output: torch.Tensor,
    *,
    quant: int = NONE,
    q_scale: Optional[torch.Tensor] = None,
    q_data: Optional[torch.Tensor] = None,
    q_sf: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Fused SM107 CuTe DSL split-K merge with optional inline NVFP4/FP8 quantization."""
    num_splits, rows, num_q_heads, head_dim = partial_output.shape
    if rows == 0:
        return output
    heads_per_cta = _pick_heads_per_cta(rows, num_q_heads)
    po_3d = partial_output.view(num_splits, rows * num_q_heads, head_dim)
    lse_2d = partial_lse.view(num_splits, rows * num_q_heads)
    out_2d = output.view(rows * num_q_heads, head_dim)
    with torch.cuda.device(output.device):
        fn = _compile_merge(num_q_heads, head_dim, num_splits, heads_per_cta, quant, use_pdl)
        if quant == NONE:
            fn(po_3d, lse_2d, out_2d, None, None, None, rows)
        else:
            q_data_i32 = q_data.reshape(rows, -1).view(torch.int32)
            q_sf_i8 = None if q_sf is None else q_sf.view(torch.int8)
            fn(po_3d, lse_2d, out_2d, q_scale.reshape(1), q_data_i32, q_sf_i8, rows)
    return output
