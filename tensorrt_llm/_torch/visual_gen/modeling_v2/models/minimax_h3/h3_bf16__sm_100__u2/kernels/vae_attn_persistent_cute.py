# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM100+ persistent 1-CTA CuTe-DSL D=64 Video VAE attention kernel.

Verified in ``group_d_vae_attn_003.json`` (252-call weighted video VAE decode):
  - ``pers_v2_deg2_fma3_prescaled``: 100.69 ms vs 121.30 ms incumbent (-20.61 ms,
    1.2047x speedup, 50.5 dB SNR vs FP32 SDPA, max_abs <= 0.00143).
  - ``pers_v2_deg2_fma3`` (non-prescaled fallback): 103.57 ms (-17.73 ms, 1.1712x,
    52.08 dB SNR).
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version

logger = logging.getLogger(__name__)

VAE_HEAD_DIM = 64
VAE_SCALE = 1.0 / math.sqrt(VAE_HEAD_DIM)
VAE_SCALE_LOG2 = VAE_SCALE * math.log2(math.e)
GB200_SMS = 152

_ATTN_M = 128
_ATTN_N = 128
_ATTN_D = 64
_ATTN_KV_STAGES = 4
_ATTN_ROW_THREADS = 128
_ATTN_BLOCK_THREADS = 384
_ATTN_WEIGHT_CHUNK = 16
_ATTN_EVICT_FIRST = 0x12F0000000000000
_ATTN_EVICT_LAST = 0x14F0000000000000

_pers_attn_failed = False

_dispatch_counts: dict[str, int] = {
    "persistent_v2_deg2_prescaled": 0,
    "persistent_v2_deg2": 0,
    "persistent_v2_deg3_prescaled": 0,
    "persistent_v2_deg3": 0,
    "other_cute": 0,
    "fallback_cudnn": 0,
}


def get_dispatch_counts() -> dict[str, int]:
    """Return copy of persistent D=64 VAE attention dispatch telemetry counters."""
    return dict(_dispatch_counts)


def reset_dispatch_counts() -> None:
    """Reset persistent D=64 VAE attention dispatch telemetry counters."""
    for key in _dispatch_counts:
        _dispatch_counts[key] = 0


def _vae_fma_pair_mask(fma_pairs: int) -> tuple[bool, ...]:
    """Spread ``fma_pairs`` (0..8) evenly across the 8 pairs of a 16-elem chunk, SFU-first."""
    k = max(0, min(8, int(fma_pairs)))
    masks: tuple[tuple[bool, ...], ...] = (
        (False, False, False, False, False, False, False, False),
        (False, False, False, False, True, False, False, False),
        (False, False, True, False, False, False, True, False),
        (False, True, False, False, True, False, False, True),
        (False, True, False, True, False, True, False, True),
        (False, True, True, False, True, True, False, True),
        (False, True, True, True, False, True, True, True),
        (False, True, True, True, True, True, True, True),
        (True, True, True, True, True, True, True, True),
    )
    return masks[k]


_CUTE_DSL_AVAILABLE = False
try:
    import cuda.bindings.driver as cuda_drv
    import cutlass
    import cutlass.cute as cute
    import tvm_ffi  # noqa: F401
    from cutlass import BFloat16, Float16, Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.pipeline import NamedBarrier
    from cutlass.utils import SmemAllocator, TmemAllocator
    from cutlass.utils import blackwell_helpers as bw

    _CUTE_DSL_AVAILABLE = True
except ImportError:
    _CUTE_DSL_AVAILABLE = False


def vae_attn_persistent_cute_available() -> bool:
    """Return True when the SM100/SM103 persistent 1-CTA CuTe-DSL D=64 VAE attention kernel can run."""
    return (
        not _pers_attn_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


if _CUTE_DSL_AVAILABLE:

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _tmem_after_wait(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::after_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _tmem_before_arrive(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::before_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _vae_exp2_pair_v1_deg3(
        val_lo: Float32, val_hi: Float32, scale_log2: Float32, *, loc=None, ip=None
    ):
        """Incumbent v1 degree-3 PTX poly (7 f32x2 + 4 INT32) for apples-to-apples ablation."""
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
                Float32(scale_log2).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, scaled, sc, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 sc, {$4, $4};
                mul.rn.f32x2 scaled, input, sc;
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, scaled, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, scaled, fraction;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _vae_exp2_pair_v2_deg3(
        val_lo: Float32, val_hi: Float32, scale_log2: Float32, *, loc=None, ip=None
    ):
        """Trimmed v2 degree-3 PTX poly (6 f32x2 + 2 INT32, -27.3% ops, bit-exact mad.lo)."""
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
                Float32(scale_log2).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, sc, bias, rounded, neg_int, fraction, poly, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 sc, {$4, $4};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                fma.rn.f32x2 rounded, input, sc, bias;
                sub.rn.f32x2 neg_int, bias, rounded;
                fma.rn.f32x2 fraction, input, sc, neg_int;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                mad.lo.u32 bits_lo, exp_lo, 0x00800000, bits_lo;
                mad.lo.u32 bits_hi, exp_hi, 0x00800000, bits_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _vae_exp2_pair_v2_deg3_prescaled(val_lo: Float32, val_hi: Float32, *, loc=None, ip=None):
        """Prescaled-Q v2 degree-3 PTX poly (6 f32x2 + 2 INT32, zero scale register)."""
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, bias, rounded, neg_int, fraction, poly, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 neg_int, bias, rounded;
                add.rn.f32x2 fraction, input, neg_int;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                mad.lo.u32 bits_lo, exp_lo, 0x00800000, bits_lo;
                mad.lo.u32 bits_hi, exp_hi, 0x00800000, bits_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _vae_exp2_pair_v2_deg2(
        val_lo: Float32, val_hi: Float32, scale_log2: Float32, *, loc=None, ip=None
    ):
        """Remez minimax degree-2 PTX poly (5 f32x2 + 2 INT32, -36.4% ops vs v1)."""
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
                Float32(scale_log2).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, sc, bias, rounded, neg_int, fraction, poly, c0, c1, c2;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 sc, {$4, $4};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c2, 0x3e7426b73e7426b7;
                mov.b64 c1, 0x3f34152b3f34152b;
                mov.b64 c0, 0x3f800e853f800e85;
                fma.rn.f32x2 rounded, input, sc, bias;
                sub.rn.f32x2 neg_int, bias, rounded;
                fma.rn.f32x2 fraction, input, sc, neg_int;
                fma.rn.f32x2 poly, c2, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                mad.lo.u32 bits_lo, exp_lo, 0x00800000, bits_lo;
                mad.lo.u32 bits_hi, exp_hi, 0x00800000, bits_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _vae_exp2_pair_v2_deg2_prescaled(val_lo: Float32, val_hi: Float32, *, loc=None, ip=None):
        """Prescaled-Q Remez degree-2 PTX poly (5 f32x2 + 2 INT32, zero scale register)."""
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, bias, rounded, neg_int, fraction, poly, c0, c1, c2;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c2, 0x3e7426b73e7426b7;
                mov.b64 c1, 0x3f34152b3f34152b;
                mov.b64 c0, 0x3f800e853f800e85;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 neg_int, bias, rounded;
                add.rn.f32x2 fraction, input, neg_int;
                fma.rn.f32x2 poly, c2, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                mad.lo.u32 bits_lo, exp_lo, 0x00800000, bits_lo;
                mad.lo.u32 bits_hi, exp_hi, 0x00800000, bits_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @cute.jit
    def _attn_upload_1cta(
        atom,
        src,
        dst,
        ready,
        byte_count: cutlass.Constexpr,
        cache_policy: cutlass.Constexpr,
    ):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
        cute.copy(atom, src, dst, tma_bar_ptr=ready, cache_policy=Int64(cache_policy))

    @cute.jit
    def _attn_commit_mma_1cta(event):
        with cute.arch.elect_one():
            tcgen05.commit(event)

    @cute.jit
    def _attn_arrive_warp_1cta(event):
        _tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event)

    @cute.jit
    def _attn_arrive_epi_1cta(event):
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event)

    @cute.jit
    def _attn_drain_ring_1cta(empty, count):
        for offset in cutlass.range_constexpr(_ATTN_KV_STAGES):
            next_tile = count + offset
            if next_tile >= _ATTN_KV_STAGES:
                slot = next_tile % _ATTN_KV_STAGES
                phase = ((next_tile // _ATTN_KV_STAGES) & 1) ^ 1
                cute.arch.mbarrier_wait(empty + slot, phase)

    @cute.jit
    def _attn_multiply_1cta(mma, lhs, rhs, out, accumulate):
        mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
        for depth in cutlass.range_constexpr(cute.size(lhs, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, accumulate if depth == 0 else True)
            cute.gemm(mma, out, lhs[None, None, depth], rhs[None, None, depth], out)

    class _VaeAttnPersistent1CtaRunner:
        """SM100 1-CTA persistent (or non-persistent ablation) CuTe-DSL D=64 VAE attention."""

        def __init__(
            self,
            is_bf16: bool,
            *,
            persistent: bool = True,
            poly_mode: str = "v2_deg3",
            fma_pairs: int = 3,
            prescaled_q: bool = False,
            skip_oob_warps: bool = True,
            num_sms: int = GB200_SMS,
        ) -> None:
            if poly_mode not in ("v1_deg3", "v2_deg3", "v2_deg2"):
                raise ValueError(f"Unsupported poly_mode={poly_mode!r}")
            self.is_bf16 = bool(is_bf16)
            self.elem_ty = BFloat16 if is_bf16 else Float16
            self.persistent = bool(persistent)
            self.poly_mode = poly_mode
            self.fma_pairs = max(0, min(8, int(fma_pairs)))
            self.fma_mask = _vae_fma_pair_mask(self.fma_pairs)
            self.prescaled_q = bool(prescaled_q)
            self.skip_oob_warps = bool(skip_oob_warps)
            self.num_sms = max(1, int(num_sms))

        @cute.jit
        def _compute_chunk_weights(
            self, vals, scale_log2: Float32, sum_lo: Float32, sum_hi: Float32
        ):
            w_chunk = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
            scale_pair = (scale_log2, scale_log2)
            for pair in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK // 2):
                col = pair * 2
                if cutlass.const_expr(self.fma_mask[pair]):
                    if cutlass.const_expr(self.prescaled_q):
                        if cutlass.const_expr(self.poly_mode == "v2_deg2"):
                            lo, hi = _vae_exp2_pair_v2_deg2_prescaled(vals[col], vals[col + 1])
                        else:
                            lo, hi = _vae_exp2_pair_v2_deg3_prescaled(vals[col], vals[col + 1])
                    else:
                        if cutlass.const_expr(self.poly_mode == "v1_deg3"):
                            lo, hi = _vae_exp2_pair_v1_deg3(vals[col], vals[col + 1], scale_log2)
                        elif cutlass.const_expr(self.poly_mode == "v2_deg2"):
                            lo, hi = _vae_exp2_pair_v2_deg2(vals[col], vals[col + 1], scale_log2)
                        else:
                            lo, hi = _vae_exp2_pair_v2_deg3(vals[col], vals[col + 1], scale_log2)
                else:
                    if cutlass.const_expr(self.prescaled_q):
                        lo = cute.math.exp2(vals[col], fastmath=True)
                        hi = cute.math.exp2(vals[col + 1], fastmath=True)
                    else:
                        sx, sy = cute.arch.mul_packed_f32x2((vals[col], vals[col + 1]), scale_pair)
                        lo = cute.math.exp2(sx, fastmath=True)
                        hi = cute.math.exp2(sy, fastmath=True)
                w_chunk[col] = lo
                w_chunk[col + 1] = hi
                sum_lo, sum_hi = cute.arch.add_packed_f32x2((sum_lo, sum_hi), (lo, hi))
            return w_chunk.load(), sum_lo, sum_hi

        @cute.jit
        def _update_rows(
            self,
            wg_tid,
            q_tile,
            s,
            g_base,
            epi_iter,
            parts: cutlass.Constexpr,
            last_cols_const: cutlass.Constexpr,
            scale_log2: Float32,
            load_score,
            store_prob,
            load_out,
            scores,
            probs,
            out,
            epilogue,
            score_ready,
            score_free,
            prob_ready,
            out_ready,
            epi_ready,
            epi_free,
        ):
            if cutlass.const_expr(self.skip_oob_warps):
                row_oob = cute.arch.make_warp_uniform((q_tile * _ATTN_M + (wg_tid // 32) * 32) >= s)
                if row_oob:
                    for tile in cutlass.range(parts, unroll=1):
                        gs = g_base + tile
                        phase = gs & 1
                        cute.arch.mbarrier_wait(score_ready, phase)
                        _attn_arrive_warp_1cta(score_free)
                        if tile > 0:
                            cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                        _attn_arrive_warp_1cta(prob_ready)
                    cute.arch.mbarrier_wait(out_ready, (g_base + parts - 1) & 1)
                    if cutlass.const_expr(self.persistent):
                        if epi_iter > 0:
                            cute.arch.mbarrier_wait(epi_free, (epi_iter - 1) & 1)
                        _attn_arrive_epi_1cta(epi_ready)
                else:
                    self._update_rows_active(
                        wg_tid,
                        g_base,
                        epi_iter,
                        parts,
                        last_cols_const,
                        scale_log2,
                        load_score,
                        store_prob,
                        load_out,
                        scores,
                        probs,
                        out,
                        epilogue,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        epi_ready,
                        epi_free,
                    )
            else:
                self._update_rows_active(
                    wg_tid,
                    g_base,
                    epi_iter,
                    parts,
                    last_cols_const,
                    scale_log2,
                    load_score,
                    store_prob,
                    load_out,
                    scores,
                    probs,
                    out,
                    epilogue,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    epi_ready,
                    epi_free,
                )

        @cute.jit
        def _update_rows_active(
            self,
            wg_tid,
            g_base,
            epi_iter,
            parts: cutlass.Constexpr,
            last_cols_const: cutlass.Constexpr,
            scale_log2: Float32,
            load_score,
            store_prob,
            load_out,
            scores,
            probs,
            out,
            epilogue,
            score_ready,
            score_free,
            prob_ready,
            out_ready,
            epi_ready,
            epi_free,
        ):
            elem_ty = self.elem_ty
            score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(wg_tid)
            prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(wg_tid)
            out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(wg_tid)
            src_scores = score_copy.partition_S(scores)
            dst_probs = prob_copy.partition_D(probs)
            src_out = out_copy.partition_S(out)
            score_shape = score_copy.partition_D(scores).shape
            prob_shape = prob_copy.partition_S(probs).shape
            out_shape = out_copy.partition_D(out).shape
            chunk_layout = cute.make_layout((_ATTN_WEIGHT_CHUNK, _ATTN_N // _ATTN_WEIGHT_CHUNK))

            total = Float32(0.0)
            full_tiles = parts - 1

            if cutlass.const_expr(full_tiles > 0):
                for tile in cutlass.range(full_tiles, unroll=1):
                    gs = g_base + tile
                    phase = gs & 1
                    cute.arch.mbarrier_wait(score_ready, phase)
                    _tmem_after_wait()
                    r_score = cute.make_rmem_tensor(score_shape, Float32)
                    cute.copy(load_score, src_scores, r_score)
                    cute.arch.fence_view_async_tmem_load()
                    _attn_arrive_warp_1cta(score_free)

                    score_row = cute.composition(r_score, cute.make_layout((_ATTN_N,)))
                    score_chunks = cute.composition(score_row, chunk_layout)
                    r_weights = cute.make_rmem_tensor(prob_shape, elem_ty)
                    prob_row = cute.composition(r_weights, cute.make_layout((_ATTN_N,)))
                    prob_chunks = cute.composition(prob_row, chunk_layout)

                    sum_lo = Float32(0.0)
                    sum_hi = Float32(0.0)
                    for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                        vals = score_chunks[None, chunk].load()
                        w_vec, sum_lo, sum_hi = self._compute_chunk_weights(
                            vals, scale_log2, sum_lo, sum_hi
                        )
                        prob_chunks[None, chunk].store(w_vec.to(elem_ty))
                    tile_sum = sum_lo + sum_hi

                    if tile > 0:
                        cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                        _tmem_after_wait()
                    cute.copy(store_prob, r_weights, dst_probs)
                    cute.arch.fence_view_async_tmem_store()
                    _attn_arrive_warp_1cta(prob_ready)
                    total = total + tile_sum

            # Peeled final key tile with compile-time OOB chunk skip.
            last_gs = g_base + full_tiles
            last_phase = last_gs & 1
            cute.arch.mbarrier_wait(score_ready, last_phase)
            _tmem_after_wait()
            r_score_last = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score_last)
            cute.arch.fence_view_async_tmem_load()
            _attn_arrive_warp_1cta(score_free)

            score_row_last = cute.composition(r_score_last, cute.make_layout((_ATTN_N,)))
            score_chunks_last = cute.composition(score_row_last, chunk_layout)
            r_weights_last = cute.make_rmem_tensor(prob_shape, elem_ty)
            prob_row_last = cute.composition(r_weights_last, cute.make_layout((_ATTN_N,)))
            prob_chunks_last = cute.composition(prob_row_last, chunk_layout)

            sum_lo_last = Float32(0.0)
            sum_hi_last = Float32(0.0)
            for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                chunk_start = chunk * _ATTN_WEIGHT_CHUNK
                if cutlass.const_expr(chunk_start >= last_cols_const):
                    zeros = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                    for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                        zeros[col_i] = Float32(0.0)
                    prob_chunks_last[None, chunk].store(zeros.load().to(elem_ty))
                elif cutlass.const_expr(chunk_start + _ATTN_WEIGHT_CHUNK <= last_cols_const):
                    vals = score_chunks_last[None, chunk].load()
                    w_vec, sum_lo_last, sum_hi_last = self._compute_chunk_weights(
                        vals, scale_log2, sum_lo_last, sum_hi_last
                    )
                    prob_chunks_last[None, chunk].store(w_vec.to(elem_ty))
                else:
                    vals = score_chunks_last[None, chunk].load()
                    w_part = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                    for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                        if cutlass.const_expr(chunk_start + col_i < last_cols_const):
                            if cutlass.const_expr(self.prescaled_q):
                                w_val = cute.math.exp2(vals[col_i], fastmath=True)
                            else:
                                w_val = cute.math.exp2(vals[col_i] * scale_log2, fastmath=True)
                            w_part[col_i] = w_val
                            sum_lo_last = sum_lo_last + w_val
                        else:
                            w_part[col_i] = Float32(0.0)
                    prob_chunks_last[None, chunk].store(w_part.load().to(elem_ty))
            tile_sum_last = sum_lo_last + sum_hi_last

            if cutlass.const_expr(full_tiles > 0):
                cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
                _tmem_after_wait()
            cute.copy(store_prob, r_weights_last, dst_probs)
            cute.arch.fence_view_async_tmem_store()
            _attn_arrive_warp_1cta(prob_ready)
            total = total + tile_sum_last

            cute.arch.mbarrier_wait(out_ready, last_phase)
            _tmem_after_wait()
            final = cute.make_rmem_tensor(out_shape, Float32)
            cute.copy(load_out, src_out, final)
            cute.arch.fence_view_async_tmem_load()

            inv_total = cute.arch.rcp_approx(total)
            inv_pair = (inv_total, inv_total)
            values = cute.composition(final, cute.make_layout((_ATTN_D,))).load()
            norm_f32 = cute.make_rmem_tensor((_ATTN_D,), Float32)
            for pair in cutlass.range_constexpr(_ATTN_D // 2):
                col = pair * 2
                lo, hi = cute.arch.mul_packed_f32x2((values[col], values[col + 1]), inv_pair)
                norm_f32[col] = lo
                norm_f32[col + 1] = hi
            out_vec = cute.make_rmem_tensor((_ATTN_D,), elem_ty)
            out_vec.store(norm_f32.load().to(elem_ty))

            if cutlass.const_expr(self.persistent):
                if epi_iter > 0:
                    cute.arch.mbarrier_wait(epi_free, (epi_iter - 1) & 1)
                cute.autovec_copy(out_vec, epilogue[wg_tid, None])
                _attn_arrive_epi_1cta(epi_ready)
            else:
                cute.autovec_copy(out_vec, epilogue[wg_tid, None])
                cute.arch.fence_proxy("async.shared", space="cta")

        @cute.kernel
        def vae_attn_d64_proto_kernel(
            self,
            qk: cute.TiledMma,
            pv: cute.TiledMma,
            tq,
            tk,
            tv,
            to,
            heads: cutlass.Constexpr,
            seq_len: cutlass.Constexpr,
            group_tiles: cutlass.Constexpr,
            total_work: Int32,
            num_ctas: Int32,
            scale_log2: Float32,
        ):
            elem_ty = self.elem_ty
            q_bytes = _ATTN_M * _ATTN_D * 2
            kv_bytes = _ATTN_N * _ATTN_D * 2
            warp_arrivals = 4

            bx, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(tid // 32)

            s = Int32(seq_len)
            n_tiles = (seq_len + (_ATTN_N - 1)) // _ATTN_N
            last_cols_const = seq_len - (n_tiles - 1) * _ATTN_N
            flush_tile = (_ATTN_KV_STAGES if n_tiles >= _ATTN_KV_STAGES else n_tiles) - 1

            if cutlass.const_expr(self.persistent):
                work_start = (Int32(bx) * total_work) // num_ctas
                work_end = ((Int32(bx) + Int32(1)) * total_work) // num_ctas
            else:
                work_start = Int32(bx)
                work_end = Int32(bx) + Int32(1)

            if warp == 10:
                cpasync.prefetch_descriptor(tq.atom)
                cpasync.prefetch_descriptor(tk.atom)
            elif warp == 11:
                cpasync.prefetch_descriptor(tv.atom)
                cpasync.prefetch_descriptor(to.atom)

            arena = SmemAllocator()
            base = arena.allocate_array(Int32, 1)
            q_ready = arena.allocate_array(Int64, 2)
            q_empty = arena.allocate_array(Int64, 2)
            k_ready = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            k_empty = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            v_ready = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            v_empty = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            score_ready = arena.allocate_array(Int64, 2)
            score_free = arena.allocate_array(Int64, 2)
            prob_ready = arena.allocate_array(Int64, 2)
            out_ready = arena.allocate_array(Int64, 2)
            epi_ready = arena.allocate_array(Int64, 2)
            epi_free = arena.allocate_array(Int64, 2)

            if warp == 0:
                with cute.arch.elect_one():
                    for idx in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(q_ready + idx, 1)
                        cute.arch.mbarrier_init(q_empty + idx, 1)
                        cute.arch.mbarrier_init(score_ready + idx, 1)
                        cute.arch.mbarrier_init(score_free + idx, warp_arrivals)
                        cute.arch.mbarrier_init(prob_ready + idx, warp_arrivals)
                        cute.arch.mbarrier_init(out_ready + idx, 1)
                        cute.arch.mbarrier_init(epi_ready + idx, warp_arrivals)
                        cute.arch.mbarrier_init(epi_free + idx, 1)
                    for idx in cutlass.range_constexpr(_ATTN_KV_STAGES):
                        cute.arch.mbarrier_init(k_ready + idx, 1)
                        cute.arch.mbarrier_init(k_empty + idx, 1)
                        cute.arch.mbarrier_init(v_ready + idx, 1)
                        cute.arch.mbarrier_init(v_empty + idx, 1)

            allocator = TmemAllocator(
                base,
                barrier_for_retrieve=NamedBarrier(2, _ATTN_BLOCK_THREADS),
                allocator_warp_id=8,
                is_two_cta=False,
            )

            sq = arena.allocate_tensor(elem_ty, tq.smem_layout.outer, 1024, tq.smem_layout.inner)
            sk = arena.allocate_tensor(elem_ty, tk.smem_layout.outer, 1024, tk.smem_layout.inner)
            sv = arena.allocate_tensor(elem_ty, tv.smem_layout.outer, 1024, tv.smem_layout.inner)
            if cutlass.const_expr(self.persistent):
                so0 = arena.allocate_tensor(
                    elem_ty, to.smem_layout.outer, 1024, to.smem_layout.inner
                )
                so1 = arena.allocate_tensor(
                    elem_ty, to.smem_layout.outer, 1024, to.smem_layout.inner
                )
            else:
                so0 = cute.make_tensor(
                    cute.recast_ptr(sq.iterator, to.smem_layout.inner, elem_ty),
                    to.smem_layout.outer,
                )
                so1 = cute.make_tensor(
                    cute.recast_ptr(
                        sq[None, None, None, 1].iterator, to.smem_layout.inner, elem_ty
                    ),
                    to.smem_layout.outer,
                )

            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            allocator.allocate(512)
            allocator.wait_for_alloc()
            tmem = allocator.retrieve_ptr(Float32)

            qk_thr = qk.get_slice(0)
            pv_thr = pv.get_slice(0)
            c_layout = qk.make_fragment_C(qk.partition_shape_C((_ATTN_M, _ATTN_N))).layout
            p_layout = pv.make_fragment_A(pv.partition_shape_A((_ATTN_M, _ATTN_N))).layout
            o_layout = pv.make_fragment_C(pv.partition_shape_C((_ATTN_M, _ATTN_D))).layout

            score0 = cute.make_tensor(tmem, c_layout)
            score1 = cute.make_tensor(tmem + _ATTN_N, c_layout)
            prob0 = cute.make_tensor(cute.recast_ptr(tmem + 2 * _ATTN_N, dtype=elem_ty), p_layout)
            prob1 = cute.make_tensor(
                cute.recast_ptr(tmem + 2 * _ATTN_N + _ATTN_N // 2, dtype=elem_ty), p_layout
            )
            out0 = cute.make_tensor(tmem + 3 * _ATTN_N, o_layout)
            out1 = cute.make_tensor(tmem + 3 * _ATTN_N + _ATTN_D, o_layout)

            total_steps = (work_end - work_start) * Int32(n_tiles)

            if warp >= 8:
                cute.arch.setmaxregister_decrease(40)
                if warp == 10:
                    single = cute.make_layout(1)
                    q1_iter = Int32(0)
                    for work_id in cutlass.range(work_start, work_end, unroll=1):
                        q0_iter = work_id - work_start
                        k_base = q0_iter * Int32(n_tiles)
                        pair_idx = work_id % Int32(group_tiles)
                        bh = work_id // Int32(group_tiles)
                        b = bh // Int32(heads)
                        h = bh % Int32(heads)
                        q_tile0 = pair_idx * Int32(2)
                        q_tile1 = q_tile0 + Int32(1)
                        has_q1 = q_tile1 * Int32(_ATTN_M) < s

                        gq0 = cute.local_tile(tq.tma_tensor, (_ATTN_M, _ATTN_D), (q_tile0, 0, h, b))
                        gk = cute.local_tile(tk.tma_tensor, (_ATTN_N, _ATTN_D), (None, 0, h, b))
                        sq_tma, gq0_tma = cpasync.tma_partition(
                            tq.atom,
                            0,
                            single,
                            cute.group_modes(sq, 0, 3),
                            cute.group_modes(qk_thr.partition_A(gq0), 0, 3),
                        )
                        sk_tma, gk_tma = cpasync.tma_partition(
                            tk.atom,
                            0,
                            single,
                            cute.group_modes(sk, 0, 3),
                            cute.group_modes(qk_thr.partition_B(gk), 0, 3),
                        )
                        if cutlass.const_expr(self.persistent):
                            if q0_iter > 0:
                                cute.arch.mbarrier_wait(q_empty, (q0_iter - Int32(1)) & Int32(1))
                        _attn_upload_1cta(
                            tq.atom, gq0_tma, sq_tma[None, 0], q_ready, q_bytes, _ATTN_EVICT_FIRST
                        )

                        slot0 = k_base & Int32(_ATTN_KV_STAGES - 1)
                        ph0 = (k_base >> Int32(2)) & Int32(1)
                        if cutlass.const_expr(self.persistent):
                            if k_base >= Int32(_ATTN_KV_STAGES):
                                cute.arch.mbarrier_wait(k_empty + slot0, ph0 ^ Int32(1))
                        _attn_upload_1cta(
                            tk.atom,
                            gk_tma[None, 0],
                            sk_tma[None, slot0],
                            k_ready + slot0,
                            kv_bytes,
                            _ATTN_EVICT_LAST,
                        )
                        if has_q1:
                            gq1 = cute.local_tile(
                                tq.tma_tensor, (_ATTN_M, _ATTN_D), (q_tile1, 0, h, b)
                            )
                            _, gq1_tma = cpasync.tma_partition(
                                tq.atom,
                                0,
                                single,
                                cute.group_modes(sq, 0, 3),
                                cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                            )
                            if cutlass.const_expr(self.persistent):
                                if q1_iter > 0:
                                    cute.arch.mbarrier_wait(
                                        q_empty + 1, (q1_iter - Int32(1)) & Int32(1)
                                    )
                            _attn_upload_1cta(
                                tq.atom,
                                gq1_tma,
                                sq_tma[None, 1],
                                q_ready + 1,
                                q_bytes,
                                _ATTN_EVICT_FIRST,
                            )
                            q1_iter = q1_iter + Int32(1)

                        for tile in cutlass.range(1, n_tiles, unroll=1):
                            ks = k_base + Int32(tile)
                            slot = ks & Int32(_ATTN_KV_STAGES - 1)
                            ph = (ks >> Int32(2)) & Int32(1)
                            if ks >= Int32(_ATTN_KV_STAGES):
                                cute.arch.mbarrier_wait(k_empty + slot, ph ^ Int32(1))
                            _attn_upload_1cta(
                                tk.atom,
                                gk_tma[None, tile],
                                sk_tma[None, slot],
                                k_ready + slot,
                                kv_bytes,
                                _ATTN_EVICT_LAST,
                            )
                    _attn_drain_ring_1cta(k_empty, total_steps)

                elif warp == 11:
                    single = cute.make_layout(1)
                    q1_iter = Int32(0)
                    for work_id in cutlass.range(work_start, work_end, unroll=1):
                        q0_iter = work_id - work_start
                        v_base = q0_iter * Int32(n_tiles)
                        pair_idx = work_id % Int32(group_tiles)
                        bh = work_id // Int32(group_tiles)
                        b = bh // Int32(heads)
                        h = bh % Int32(heads)
                        q_tile0 = pair_idx * Int32(2)
                        q_tile1 = q_tile0 + Int32(1)
                        has_q1 = q_tile1 * Int32(_ATTN_M) < s

                        gv = cute.local_tile(tv.tma_tensor, (_ATTN_D, _ATTN_N), (0, None, h, b))
                        sv_tma, gv_tma = cpasync.tma_partition(
                            tv.atom,
                            0,
                            single,
                            cute.group_modes(sv, 0, 3),
                            cute.group_modes(pv_thr.partition_B(gv), 0, 3),
                        )
                        for tile in cutlass.range(n_tiles, unroll=1):
                            vs = v_base + Int32(tile)
                            slot = vs & Int32(_ATTN_KV_STAGES - 1)
                            ph = (vs >> Int32(2)) & Int32(1)
                            if vs >= Int32(_ATTN_KV_STAGES):
                                cute.arch.mbarrier_wait(v_empty + slot, ph ^ Int32(1))
                            _attn_upload_1cta(
                                tv.atom,
                                gv_tma[None, tile],
                                sv_tma[None, slot],
                                v_ready + slot,
                                kv_bytes,
                                _ATTN_EVICT_LAST,
                            )
                            if cutlass.const_expr(self.persistent):
                                if tile == flush_tile and work_id > work_start:
                                    prev_id = work_id - Int32(1)
                                    prev_pair = prev_id % Int32(group_tiles)
                                    prev_bh = prev_id // Int32(group_tiles)
                                    prev_b = prev_bh // Int32(heads)
                                    prev_h = prev_bh % Int32(heads)
                                    prev_q0 = prev_pair * Int32(2)
                                    prev_q1 = prev_q0 + Int32(1)
                                    prev_hq1 = prev_q1 * Int32(_ATTN_M) < s
                                    prev_e0 = prev_id - work_start
                                    cute.arch.mbarrier_wait(epi_ready, prev_e0 & Int32(1))
                                    go0 = cute.local_tile(
                                        to.tma_tensor,
                                        (_ATTN_M, _ATTN_D),
                                        (prev_q0, 0, prev_h, prev_b),
                                    )
                                    so0_tma, go0_tma = cpasync.tma_partition(
                                        to.atom,
                                        0,
                                        single,
                                        cute.group_modes(so0, 0, 2),
                                        cute.group_modes(go0, 0, 2),
                                    )
                                    cute.copy(
                                        to.atom,
                                        so0_tma,
                                        go0_tma,
                                        cache_policy=Int64(_ATTN_EVICT_FIRST),
                                    )
                                    if prev_hq1:
                                        cute.arch.mbarrier_wait(
                                            epi_ready + 1, (q1_iter - Int32(1)) & Int32(1)
                                        )
                                        go1 = cute.local_tile(
                                            to.tma_tensor,
                                            (_ATTN_M, _ATTN_D),
                                            (prev_q1, 0, prev_h, prev_b),
                                        )
                                        so1_tma, go1_tma = cpasync.tma_partition(
                                            to.atom,
                                            0,
                                            single,
                                            cute.group_modes(so1, 0, 2),
                                            cute.group_modes(go1, 0, 2),
                                        )
                                        cute.copy(
                                            to.atom,
                                            so1_tma,
                                            go1_tma,
                                            cache_policy=Int64(_ATTN_EVICT_FIRST),
                                        )
                                    cute.arch.cp_async_bulk_commit_group()
                                    cute.arch.cp_async_bulk_wait_group(0)
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive(epi_free)
                                        if prev_hq1:
                                            cute.arch.mbarrier_arrive(epi_free + 1)
                        if has_q1:
                            q1_iter = q1_iter + Int32(1)

                    if cutlass.const_expr(self.persistent):
                        if work_end > work_start:
                            last_id = work_end - Int32(1)
                            last_pair = last_id % Int32(group_tiles)
                            last_bh = last_id // Int32(group_tiles)
                            last_b = last_bh // Int32(heads)
                            last_h = last_bh % Int32(heads)
                            last_q0 = last_pair * Int32(2)
                            last_q1 = last_q0 + Int32(1)
                            last_hq1 = last_q1 * Int32(_ATTN_M) < s
                            last_e0 = last_id - work_start
                            cute.arch.mbarrier_wait(epi_ready, last_e0 & Int32(1))
                            go0 = cute.local_tile(
                                to.tma_tensor, (_ATTN_M, _ATTN_D), (last_q0, 0, last_h, last_b)
                            )
                            so0_tma, go0_tma = cpasync.tma_partition(
                                to.atom,
                                0,
                                single,
                                cute.group_modes(so0, 0, 2),
                                cute.group_modes(go0, 0, 2),
                            )
                            cute.copy(
                                to.atom, so0_tma, go0_tma, cache_policy=Int64(_ATTN_EVICT_FIRST)
                            )
                            if last_hq1:
                                cute.arch.mbarrier_wait(
                                    epi_ready + 1, (q1_iter - Int32(1)) & Int32(1)
                                )
                                go1 = cute.local_tile(
                                    to.tma_tensor, (_ATTN_M, _ATTN_D), (last_q1, 0, last_h, last_b)
                                )
                                so1_tma, go1_tma = cpasync.tma_partition(
                                    to.atom,
                                    0,
                                    single,
                                    cute.group_modes(so1, 0, 2),
                                    cute.group_modes(go1, 0, 2),
                                )
                                cute.copy(
                                    to.atom, so1_tma, go1_tma, cache_policy=Int64(_ATTN_EVICT_FIRST)
                                )
                            cute.arch.cp_async_bulk_commit_group()
                            cute.arch.cp_async_bulk_wait_group(0)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(epi_free)
                                if last_hq1:
                                    cute.arch.mbarrier_arrive(epi_free + 1)
                        _attn_drain_ring_1cta(v_empty, total_steps)
                    else:
                        _attn_drain_ring_1cta(v_empty, total_steps)
                        NamedBarrier(1, 288).arrive_and_wait()
                        pair0 = work_start % Int32(group_tiles)
                        bh0 = work_start // Int32(group_tiles)
                        b0 = bh0 // Int32(heads)
                        h0 = bh0 % Int32(heads)
                        ot0 = pair0 * Int32(2)
                        ot1 = ot0 + Int32(1)
                        if ot0 * Int32(_ATTN_M) < s:
                            go0 = cute.local_tile(
                                to.tma_tensor, (_ATTN_M, _ATTN_D), (ot0, 0, h0, b0)
                            )
                            so0_tma, go0_tma = cpasync.tma_partition(
                                to.atom,
                                0,
                                single,
                                cute.group_modes(so0, 0, 2),
                                cute.group_modes(go0, 0, 2),
                            )
                            cute.copy(
                                to.atom, so0_tma, go0_tma, cache_policy=Int64(_ATTN_EVICT_FIRST)
                            )
                        if ot1 * Int32(_ATTN_M) < s:
                            go1 = cute.local_tile(
                                to.tma_tensor, (_ATTN_M, _ATTN_D), (ot1, 0, h0, b0)
                            )
                            so1_tma, go1_tma = cpasync.tma_partition(
                                to.atom,
                                0,
                                single,
                                cute.group_modes(so1, 0, 2),
                                cute.group_modes(go1, 0, 2),
                            )
                            cute.copy(
                                to.atom, so1_tma, go1_tma, cache_policy=Int64(_ATTN_EVICT_FIRST)
                            )
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0)

                elif warp == 8:
                    aq = qk_thr.make_fragment_A(sq)
                    bk = qk_thr.make_fragment_B(sk)
                    q0 = aq[None, None, None, 0]
                    q1 = aq[None, None, None, 1]
                    q1_iter = Int32(0)
                    for work_id in cutlass.range(work_start, work_end, unroll=1):
                        q0_iter = work_id - work_start
                        k_base = q0_iter * Int32(n_tiles)
                        g1_base = q1_iter * Int32(n_tiles)
                        pair_idx = work_id % Int32(group_tiles)
                        has_q1 = (pair_idx * Int32(2) + Int32(1)) * Int32(_ATTN_M) < s

                        cute.arch.mbarrier_wait(q_ready, q0_iter & Int32(1))
                        for tile in cutlass.range(n_tiles, unroll=1):
                            ks = k_base + Int32(tile)
                            slot = ks & Int32(_ATTN_KV_STAGES - 1)
                            kv_ph = (ks >> Int32(2)) & Int32(1)
                            cute.arch.mbarrier_wait(k_ready + slot, kv_ph)
                            ki = bk[None, None, None, slot]
                            if ks > 0:
                                cute.arch.mbarrier_wait(score_free, (ks - Int32(1)) & Int32(1))
                                _tmem_after_wait()
                            _attn_multiply_1cta(qk, q0, ki, score0, False)
                            _attn_commit_mma_1cta(score_ready)
                            if cutlass.const_expr(self.persistent):
                                if tile == n_tiles - 1:
                                    _attn_commit_mma_1cta(q_empty)
                            if has_q1:
                                g1 = g1_base + Int32(tile)
                                if tile == 0:
                                    cute.arch.mbarrier_wait(q_ready + 1, q1_iter & Int32(1))
                                if g1 > 0:
                                    cute.arch.mbarrier_wait(
                                        score_free + 1, (g1 - Int32(1)) & Int32(1)
                                    )
                                    _tmem_after_wait()
                                _attn_multiply_1cta(qk, q1, ki, score1, False)
                                _attn_commit_mma_1cta(score_ready + 1)
                                if cutlass.const_expr(self.persistent):
                                    if tile == n_tiles - 1:
                                        _attn_commit_mma_1cta(q_empty + 1)
                            _attn_commit_mma_1cta(k_empty + slot)
                        if has_q1:
                            q1_iter = q1_iter + Int32(1)
                    if total_steps > 0:
                        cute.arch.mbarrier_wait(score_free, (total_steps - Int32(1)) & Int32(1))
                    if q1_iter > 0:
                        cute.arch.mbarrier_wait(
                            score_free + 1, (q1_iter * Int32(n_tiles) - Int32(1)) & Int32(1)
                        )

                elif warp == 9:
                    bv = pv_thr.make_fragment_B(sv)
                    q1_iter = Int32(0)
                    for work_id in cutlass.range(work_start, work_end, unroll=1):
                        q0_iter = work_id - work_start
                        v_base = q0_iter * Int32(n_tiles)
                        g1_base = q1_iter * Int32(n_tiles)
                        pair_idx = work_id % Int32(group_tiles)
                        has_q1 = (pair_idx * Int32(2) + Int32(1)) * Int32(_ATTN_M) < s

                        for tile in cutlass.range(n_tiles, unroll=1):
                            vs = v_base + Int32(tile)
                            slot = vs & Int32(_ATTN_KV_STAGES - 1)
                            kv_ph = (vs >> Int32(2)) & Int32(1)
                            cute.arch.mbarrier_wait(v_ready + slot, kv_ph)
                            vi = bv[None, None, None, slot]
                            cute.arch.mbarrier_wait(prob_ready, vs & Int32(1))
                            _tmem_after_wait()
                            _attn_multiply_1cta(pv, prob0, vi, out0, tile > 0)
                            _attn_commit_mma_1cta(out_ready)
                            if has_q1:
                                g1 = g1_base + Int32(tile)
                                cute.arch.mbarrier_wait(prob_ready + 1, g1 & Int32(1))
                                _tmem_after_wait()
                                _attn_multiply_1cta(pv, prob1, vi, out1, tile > 0)
                                _attn_commit_mma_1cta(out_ready + 1)
                            _attn_commit_mma_1cta(v_empty + slot)
                        if has_q1:
                            q1_iter = q1_iter + Int32(1)
            else:
                cute.arch.setmaxregister_increase(232)
                load_score = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(_ATTN_N)), Float32
                )
                store_prob = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(_ATTN_N // 2)), elem_ty
                )
                load_out = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(_ATTN_D)), Float32
                )
                q1_iter = Int32(0)
                for work_id in cutlass.range(work_start, work_end, unroll=1):
                    q0_iter = work_id - work_start
                    pair_idx = work_id % Int32(group_tiles)
                    q_tile0 = pair_idx * Int32(2)
                    q_tile1 = q_tile0 + Int32(1)
                    has_q1 = q_tile1 * Int32(_ATTN_M) < s
                    if warp < 4:
                        self._update_rows(
                            tid,
                            q_tile0,
                            s,
                            q0_iter * Int32(n_tiles),
                            q0_iter,
                            n_tiles,
                            last_cols_const,
                            scale_log2,
                            load_score,
                            store_prob,
                            load_out,
                            score0,
                            prob0,
                            out0,
                            so0,
                            score_ready,
                            score_free,
                            prob_ready,
                            out_ready,
                            epi_ready,
                            epi_free,
                        )
                    elif has_q1:
                        self._update_rows(
                            tid - _ATTN_ROW_THREADS,
                            q_tile1,
                            s,
                            q1_iter * Int32(n_tiles),
                            q1_iter,
                            n_tiles,
                            last_cols_const,
                            scale_log2,
                            load_score,
                            store_prob,
                            load_out,
                            score1,
                            prob1,
                            out1,
                            so1,
                            score_ready + 1,
                            score_free + 1,
                            prob_ready + 1,
                            out_ready + 1,
                            epi_ready + 1,
                            epi_free + 1,
                        )
                        q1_iter = q1_iter + Int32(1)
                if cutlass.const_expr(not self.persistent):
                    NamedBarrier(1, 288).arrive()

            cute.arch.sync_threads()
            allocator.relinquish_alloc_permit()
            allocator.free(tmem)

        @cute.jit
        def __call__(
            self,
            q: cute.Tensor,
            k: cute.Tensor,
            v: cute.Tensor,
            out: cute.Tensor,
            scale_log2: Float32,
            stream: cuda_drv.CUstream,
            seq_len: cutlass.Constexpr,
            heads: cutlass.Constexpr,
        ):
            elem_ty = self.elem_ty
            cta_group = tcgen05.CtaGroup.ONE
            cluster_shape = (1, 1, 1)

            qk = bw.make_trivial_tiled_mma(
                elem_ty,
                elem_ty,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                cta_group,
                (_ATTN_M, _ATTN_N),
                tcgen05.OperandSource.SMEM,
            )
            pv = bw.make_trivial_tiled_mma(
                elem_ty,
                elem_ty,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                Float32,
                cta_group,
                (_ATTN_M, _ATTN_D),
                tcgen05.OperandSource.TMEM,
            )
            cluster_layout = cute.tiled_divide(cute.make_layout(cluster_shape), (qk.thr_id,))
            qsk = bw.make_smem_layout_a(qk, (_ATTN_M, _ATTN_N, _ATTN_D), elem_ty, 2)
            ksk = bw.make_smem_layout_b(qk, (_ATTN_M, _ATTN_N, _ATTN_D), elem_ty, _ATTN_KV_STAGES)
            vsk = bw.make_smem_layout_b(pv, (_ATTN_M, _ATTN_D, _ATTN_N), elem_ty, _ATTN_KV_STAGES)
            osk = cute.tile_to_shape(
                bw.make_smem_layout_atom(
                    bw.get_smem_layout_atom_ab(OperandMajorMode.K, elem_ty, (_ATTN_M, _ATTN_D)),
                    elem_ty,
                ),
                (_ATTN_M, _ATTN_D),
                order=(0, 1),
            )
            mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[1, 3, 2, 0]))
            mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[1, 3, 2, 0]))
            mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[3, 1, 2, 0]))
            mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[1, 3, 2, 0]))
            load = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            tq = cute.nvgpu.make_tiled_tma_atom_A(
                load, mq, qsk, (_ATTN_M, _ATTN_N, _ATTN_D), qk, cluster_layout.shape
            )
            tk = cute.nvgpu.make_tiled_tma_atom_B(
                load, mk, ksk, (_ATTN_M, _ATTN_N, _ATTN_D), qk, cluster_layout.shape
            )
            tv = cute.nvgpu.make_tiled_tma_atom_B(
                load, mv, vsk, (_ATTN_M, _ATTN_D, _ATTN_N), pv, cluster_layout.shape
            )
            to = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (_ATTN_M, _ATTN_D)
            )

            batch = q.shape[0]
            group_tiles = (seq_len + (2 * _ATTN_M - 1)) // (2 * _ATTN_M)
            total_work = Int32(batch) * Int32(heads * group_tiles)
            if cutlass.const_expr(self.persistent):
                sms_i32 = Int32(self.num_sms)
                num_ctas = total_work if total_work < sms_i32 else sms_i32
            else:
                num_ctas = total_work

            self.vae_attn_d64_proto_kernel(
                qk,
                pv,
                tq,
                tk,
                tv,
                to,
                heads,
                seq_len,
                group_tiles,
                total_work,
                num_ctas,
                scale_log2,
            ).launch(
                grid=(num_ctas, 1, 1),
                block=(_ATTN_BLOCK_THREADS, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

    _COMPILED_PROTO_ATTN: dict[tuple, object] = {}

    def _get_compiled_proto_attn(
        device: "torch.device",
        *,
        is_bf16: bool,
        seq_len: int,
        heads: int,
        persistent: bool,
        poly_mode: str,
        fma_pairs: int,
        prescaled_q: bool,
        skip_oob_warps: bool,
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        key = (
            dev_idx,
            num_sms,
            bool(is_bf16),
            int(seq_len),
            int(heads),
            bool(persistent),
            str(poly_mode),
            max(0, min(8, int(fma_pairs))),
            bool(prescaled_q),
            bool(skip_oob_warps),
        )
        fn = _COMPILED_PROTO_ATTN.get(key)
        if fn is None:
            with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
                b_sym = cute.sym_int()
                elem_ty = BFloat16 if is_bf16 else Float16
                strides = (seq_len * heads * _ATTN_D, heads * _ATTN_D, _ATTN_D, 1)
                q_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                k_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                v_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                o_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                runner = _VaeAttnPersistent1CtaRunner(
                    is_bf16=is_bf16,
                    persistent=persistent,
                    poly_mode=poly_mode,
                    fma_pairs=fma_pairs,
                    prescaled_q=prescaled_q,
                    skip_oob_warps=skip_oob_warps,
                    num_sms=num_sms,
                )
                fn = cute.compile(
                    runner,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    Float32(VAE_SCALE_LOG2),
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    seq_len,
                    heads,
                    options="--enable-tvm-ffi",
                )
                _COMPILED_PROTO_ATTN[key] = fn
        return fn


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure contiguous 32-byte-aligned BSHD tensor for SM100 TMA descriptors."""
    if not tensor.is_contiguous() or (tensor.data_ptr() % 32) != 0:
        return tensor.contiguous().clone()
    return tensor


def _vae_cudnn_sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    prescaled_q: bool,
) -> torch.Tensor:
    # When q was prescaled upstream by softmax_scale * log2(e), multiplying by ln(2)
    # restores the exact unscaled softmax_scale dot-product magnitude for SDPA fallback.
    eff_scale = math.log(2.0) if prescaled_q else float(softmax_scale)
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=eff_scale
        )
    return out.transpose(1, 2).contiguous()


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_attn_persistent_cute_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_attn_persistent_cute_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    persistent: bool,
    poly_mode: str,
    fma_pairs: int,
    prescaled_q: bool,
    skip_oob_warps: bool,
) -> torch.Tensor:
    global _pers_attn_failed
    if (
        not q.is_cuda
        or q.ndim != 4
        or q.shape != k.shape
        or q.shape != v.shape
        or q.shape[-1] != _ATTN_D
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
    ):
        raise ValueError(
            "vae_attn_persistent_cute requires matching CUDA BSHD [B, S, H, 64] fp16/bf16 Q/K/V"
        )
    _, seq_len, heads, _ = q.shape
    if seq_len <= 0 or not vae_attn_persistent_cute_available():
        _dispatch_counts["fallback_cudnn"] += 1
        return _vae_cudnn_sdpa_fallback(q, k, v, softmax_scale, prescaled_q)

    q_c = _ensure_aligned_32(q)
    k_c = _ensure_aligned_32(k)
    v_c = _ensure_aligned_32(v)
    out = torch.empty_like(q_c)
    if (out.data_ptr() % 32) != 0:
        out = torch.empty_like(q_c).clone()
    try:
        fn = _get_compiled_proto_attn(
            q_c.device,
            is_bf16=(q_c.dtype == torch.bfloat16),
            seq_len=seq_len,
            heads=heads,
            persistent=bool(persistent),
            poly_mode=str(poly_mode),
            fma_pairs=max(0, min(8, int(fma_pairs))),
            prescaled_q=bool(prescaled_q),
            skip_oob_warps=bool(skip_oob_warps),
        )
        scale_log2 = float(softmax_scale) * math.log2(math.e)
        fn(q_c, k_c, v_c, out, scale_log2)
        if persistent and poly_mode == "v2_deg2":
            key = "persistent_v2_deg2_prescaled" if prescaled_q else "persistent_v2_deg2"
        elif persistent and poly_mode == "v2_deg3":
            key = "persistent_v2_deg3_prescaled" if prescaled_q else "persistent_v2_deg3"
        else:
            key = "other_cute"
        _dispatch_counts[key] += 1
        return out
    except Exception as exc:  # noqa: BLE001
        _pers_attn_failed = True
        _dispatch_counts["fallback_cudnn"] += 1
        logger.warning(
            f"MiniMax-H3 SM100 persistent CuTe-DSL D=64 VAE attention failed "
            f"(persistent={persistent}, poly_mode={poly_mode}, fma_pairs={fma_pairs}, "
            f"prescaled_q={prescaled_q}: {exc}); falling back to cuDNN SDPA."
        )
        return _vae_cudnn_sdpa_fallback(q_c, k_c, v_c, softmax_scale, prescaled_q)


@_vae_attn_persistent_cute_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    persistent: bool,
    poly_mode: str,
    fma_pairs: int,
    prescaled_q: bool,
    skip_oob_warps: bool,
) -> torch.Tensor:
    del k, v, softmax_scale, persistent, poly_mode, fma_pairs, prescaled_q, skip_oob_warps
    return torch.empty_like(q)


def apply_vae_attn_persistent_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    persistent: bool = True,
    poly_mode: str = "v2_deg2",
    fma_pairs: int = 3,
    prescaled_q: bool = False,
    skip_oob_warps: bool = True,
) -> torch.Tensor:
    """Persistent 1-CTA SM100 CuTe-DSL D=64 Video VAE attention (v2_deg2/v2_deg3, prescaled Q)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("MiniMax-H3 persistent CuTe-DSL VAE attention does not support autograd")
    scale = VAE_SCALE if softmax_scale is None else float(softmax_scale)
    clamped_fma = max(0, min(8, int(fma_pairs)))
    return torch.ops.trtllm.minimax_h3_v2_vae_attn_persistent_cute_u2(
        q,
        k,
        v,
        scale,
        bool(persistent),
        str(poly_mode),
        clamped_fma,
        bool(prescaled_q),
        bool(skip_oob_warps),
    )


__all__ = [
    "VAE_HEAD_DIM",
    "VAE_SCALE",
    "VAE_SCALE_LOG2",
    "apply_vae_attn_persistent_cute",
    "get_dispatch_counts",
    "reset_dispatch_counts",
    "vae_attn_persistent_cute_available",
]
