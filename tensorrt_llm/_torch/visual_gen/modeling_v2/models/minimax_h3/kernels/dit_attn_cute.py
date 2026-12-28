# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell SM100/SM103 CuTe-DSL 2-CTA BF16 dense self-attention kernel for MiniMax-H3.

Implements non-causal BF16 ``head_dim=128`` attention using 2-CTA ``tcgen05`` cluster MMA
with FP32 score and output accumulation. When polynomial ``exp2`` is enabled (SM100
default), Pass 1 certifies head norms and splits two of eight chunks onto cubic ``exp2``.
When disabled (SM103 default), Pass 1 skips norm scans and runs native ``exp2`` after a
single-warp flag reset. Whenever a valid row denominator leaves ``[1e-20, 1e20]`` or is
non-finite, Pass 2 reruns that CTA pair with exact online softmax.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Any, Protocol

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, cute_dsl_target_matches

M = 128
N = 128
D = 128
KV_STAGES = 4
ROW_THREADS = 128
CLUSTER = (2, 1, 1)
PAIR_M = M * 2
CLUSTER_M = PAIR_M * 2
BLOCK_THREADS = 384
SCALE = 1.0 / math.sqrt(D)
SCALE_LOG2 = 0.12751743082459868  # (1 / sqrt(128)) * log2(e)
NORM_ROWS = 256
NORM_THREADS = 256
NORM_LANES = 8  # 8 lanes x 32 B (v8.u32 = 16 BF16) = 256 B = 1 full D=128 head vector
WEIGHT_CHUNK = 16

_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
_CERT_EXP_BOUND = 120
_NORMAL_EXP2_MIN = -125
_NORMAL_EXP2_MAX = 126
if not (_NORMAL_EXP2_MIN <= -_CERT_EXP_BOUND and _CERT_EXP_BOUND <= _NORMAL_EXP2_MAX):
    raise ValueError("_CERT_EXP_BOUND must stay inside normal_exp2_pair valid range [-125, 126].")
_CERT_MARGIN = 1.125

_CUTE_DSL_AVAILABLE = False
cutlass = None
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import (
            make_fake_compact_tensor,
            make_fake_stream,
            make_fake_tensor,
        )
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.experimental import primitives as prims
        from cutlass.pipeline import NamedBarrier
        from cutlass.utils import SmemAllocator, TmemAllocator
        from cutlass.utils import blackwell_helpers as bw

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


class DitAttnWorkspaceProvider(Protocol):
    """Caller-owned workspace provider for per-call flags, norm partials, and certification."""

    def get_workspace(
        self, device: torch.device, total_clusters: int, heads: int, norm_tiles: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


if _CUTE_DSL_AVAILABLE and cutlass is not None and cute is not None and dsl_user_op is not None:

    @dsl_user_op
    def tmem_after_wait(*, loc=None, ip=None):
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
    def tmem_before_arrive(*, loc=None, ip=None):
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
    def mbarrier_inval(ptr, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [ptr.toint(loc=loc, ip=ip).ir_value()],
            "mbarrier.inval.shared::cta.b64 [$0];",
            "r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def normal_exp2_pair(x, y, *, loc=None, ip=None):
        # Certified heads stay within [-_CERT_EXP_BOUND, _CERT_EXP_BOUND] inside [-125, 126].
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b64 input, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, input, fraction;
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
            "=f,=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    def _asm(
        ret: Any,
        args: list[Any],
        s: str,
        cons: str,
        side: bool = False,
        loc: Any = None,
        ip: Any = None,
    ) -> Any:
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

    def _ext(res: Any, ty: Any, n: int, cls: Any, loc: Any = None, ip: Any = None) -> list[Any]:
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def ld_stream_v8(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def sumsq_bf16x2(v: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(v).ir_value(loc=loc, ip=ip),
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 l, h;\nmov.b32 {l, h}, $2;\n"
            "fma.rn.f32.bf16 $0, l, l, $3;\nfma.rn.f32.bf16 $1, h, h, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def atomic_or_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.or.b32 $0, [$1], $2;",
            "=r,l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @cute.kernel
    def h3_dit_attn_norm_partials_cute(
        q: cute.Tensor,
        k: cute.Tensor,
        partials: cute.Tensor,
        q_row_stride: Int32,
        k_row_stride: Int32,
    ):
        head, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % NORM_LANES
        row_slot = tid // NORM_LANES
        rows_at_once = NORM_THREADS // NORM_LANES
        q_row_bytes = Int64(q_row_stride) * Int64(2)
        k_row_bytes = Int64(k_row_stride) * Int64(2)
        head_lane_off = Int64(head * (D * 2) + lane * 32)
        q_base = q.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
        k_base = k.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
        q_max = Float32(0)
        k_max = Float32(0)
        for step in cutlass.range(NORM_ROWS // rows_at_once, unroll=2):
            row = tile * NORM_ROWS + step * rows_at_once + row_slot
            q_norm = Float32(0)
            k_norm = Float32(0)
            if row < q.shape[0]:
                q_off = Int64(row) * q_row_bytes
                qv = ld_stream_v8(q_base + q_off)
                qa0 = Float32(0)
                qa1 = Float32(0)
                for j in cutlass.range_constexpr(8):
                    qa0, qa1 = sumsq_bf16x2(qv[j], qa0, qa1)
                q_norm = qa0 + qa1
            if row < k.shape[0]:
                k_off = Int64(row) * k_row_bytes
                kv = ld_stream_v8(k_base + k_off)
                ka0 = Float32(0)
                ka1 = Float32(0)
                for j in cutlass.range_constexpr(8):
                    ka0, ka1 = sumsq_bf16x2(kv[j], ka0, ka1)
                k_norm = ka0 + ka1
            q_norm = cute.arch.warp_reduction(q_norm, operator.add, threads_in_group=NORM_LANES)
            k_norm = cute.arch.warp_reduction(k_norm, operator.add, threads_in_group=NORM_LANES)
            # A nonfinite input excludes this head from the polynomial arm.
            if not q_norm < Float32.inf:
                q_norm = Float32.inf
            if not k_norm < Float32.inf:
                k_norm = Float32.inf
            q_max = cute.arch.fmax(q_max, q_norm)
            k_max = cute.arch.fmax(k_max, k_norm)

        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        arena = SmemAllocator()
        warp_max = cute.make_tensor(arena.allocate_array(Float32, 16), cute.make_layout((8, 2)))
        warp = tid // 32
        if tid % 32 == 0:
            warp_max[warp, 0] = q_max
            warp_max[warp, 1] = k_max
        cute.arch.sync_threads()
        if warp == 0:
            q_max = Float32(0)
            k_max = Float32(0)
            if tid < 8:
                q_max = warp_max[tid, 0]
                k_max = warp_max[tid, 1]
            q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
            k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
            if tid == 0:
                partials[head, 0, tile] = q_max
                partials[head, 1, tile] = k_max

    @cute.kernel
    def h3_dit_attn_certify_heads_cute(
        partials: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq: Float32,
    ):
        head, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        q_max = Float32(0)
        k_max = Float32(0)
        for i in cutlass.range(tid, partials.shape[2], 32, unroll=1):
            q_max = cute.arch.fmax(q_max, partials[head, 0, i])
            k_max = cute.arch.fmax(k_max, partials[head, 1, i])
        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        if tid == 0:
            # Adding one bounds losses from underflow. The host also reserves
            # a relative margin for the FP32 reductions and score calculation.
            norm_product = (q_max + Float32(1)) * (k_max + Float32(1))
            certified[head] = Int32(norm_product <= limit_sq)
            # Zero the trailing any_retry flag and Pass-2 launch counter once before Pass 1.
            if head == 0:
                flags[flags.shape[0] - 2] = Int32(0)
                flags[flags.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_reset_flags_cute(
        certified: cute.Tensor,
        flags: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        for h in cutlass.range(tid, certified.shape[0], 32, unroll=1):
            certified[h] = Int32(0)
        if tid == 0:
            flags[flags.shape[0] - 2] = Int32(0)
            flags[flags.shape[0] - 1] = Int32(0)

    @cute.jit
    def normal_exp2_chunk(values):
        weights = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
        for pair in cutlass.range_constexpr(WEIGHT_CHUNK // 2):
            col = pair * 2
            lo, hi = normal_exp2_pair(values[col], values[col + 1])
            weights[col] = lo
            weights[col + 1] = hi
        return weights.load()

    @cute.jit
    def fixed_weights(scores, probs, use_polynomial: cutlass.Constexpr, weight_shift: Float32):
        layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
        score_chunks = cute.composition(scores, layout)
        prob_chunks = cute.composition(probs, layout)
        total = Float32(0)
        for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
            shifted = score_chunks[None, chunk].load() * SCALE_LOG2 - weight_shift
            if cutlass.const_expr(use_polynomial and chunk in (1, 5)):
                weights = normal_exp2_chunk(shifted)
            else:
                weights = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    shifted, fastmath=True
                )
            prob_chunks[None, chunk].store(weights.to(BFloat16))
            total += weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
        return total

    @cute.jit
    def smem_tensor(arena, layout):
        return arena.allocate_tensor(BFloat16, layout.outer, 1024, layout.inner)

    @cute.jit
    def upload(atom, src, dst, ready, leader, byte_count: cutlass.Constexpr):
        # In a CTA-group-2 TMA copy, both transfers complete on the leader barrier.
        if leader:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
        cute.copy(atom, src, dst, tma_bar_ptr=ready)

    @cute.jit
    def commit_mma(event):
        with cute.arch.elect_one():
            tcgen05.commit(event, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def arrive_warp(event):
        tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event, 0)

    @cute.jit
    def drain_ring(empty, count):
        for offset in cutlass.range_constexpr(KV_STAGES):
            next_tile = count + offset
            if next_tile >= KV_STAGES:
                slot = next_tile % KV_STAGES
                phase = ((next_tile // KV_STAGES) & 1) ^ 1
                cute.arch.mbarrier_wait(empty + slot, phase)

    @cute.jit
    def multiply(mma, lhs, rhs, out, accumulate):
        mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
        for depth in cutlass.range_constexpr(cute.size(lhs, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, accumulate if depth == 0 else True)
            cute.gemm(mma, out, lhs[None, None, depth], rhs[None, None, depth], out)

    @cute.jit
    def _update_rows_step(
        tile,
        is_partial_last: cutlass.Constexpr,
        use_poly: cutlass.Constexpr,
        last_cols,
        load_score,
        store_prob,
        load_out,
        store_out,
        src_scores,
        dst_probs,
        src_out,
        score_shape,
        prob_shape,
        out_shape,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        fixed_anchor: cutlass.Constexpr,
        weight_shift: Float32,
        anchor,
        total,
    ):
        phase = tile & 1
        cute.arch.mbarrier_wait(score_ready, phase)
        tmem_after_wait()
        r_score = cute.make_rmem_tensor(score_shape, Float32)
        cute.copy(load_score, src_scores, r_score)
        cute.arch.fence_view_async_tmem_load()
        arrive_warp(score_free)

        score_row = cute.composition(r_score, cute.make_layout((N,)))
        if cutlass.const_expr(is_partial_last):
            valid = cutlass.vector.create_mask((N,), [last_cols])
            keep = cute.TensorSSA(valid.ir_value(), (N,), cutlass.Boolean)
            score_row.store(cute.where(keep, score_row.load(), -Float32.inf))
        r_weights = cute.make_rmem_tensor(prob_shape, BFloat16)
        tile_sum = Float32(0)
        new_anchor = anchor
        if cutlass.const_expr(fixed_anchor):
            tile_sum = fixed_weights(score_row, r_weights, use_poly, weight_shift)
        else:
            scores_flat = score_row.load()
            tile_max = scores_flat.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
            if tile == 0 or (tile_max - anchor) * SCALE_LOG2 > 8.0:
                new_anchor = tile_max
            shifted = (scores_flat - new_anchor) * SCALE_LOG2
            weights = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                shifted, fastmath=True
            )
            cute.composition(r_weights, cute.make_layout((N,))).store(weights.to(BFloat16))
            tile_sum = weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
        if tile > 0:
            cute.arch.mbarrier_wait(out_ready, phase ^ 1)
            tmem_after_wait()
        cute.copy(store_prob, r_weights, dst_probs)

        alpha = Float32(1.0)
        if cutlass.const_expr(not fixed_anchor):
            if tile > 0 and new_anchor > anchor:
                alpha = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    (anchor - new_anchor) * SCALE_LOG2, fastmath=True
                )
            if cute.arch.vote_any_sync(alpha != 1.0):
                r_out = cute.make_rmem_tensor(out_shape, Float32)
                cute.copy(load_out, src_out, r_out)
                cute.arch.fence_view_async_tmem_load()
                r_out.store(r_out.load() * alpha)
                cute.copy(store_out, r_out, src_out)
        cute.arch.fence_view_async_tmem_store()
        arrive_warp(prob_ready)

        if cutlass.const_expr(fixed_anchor):
            total = total + tile_sum
        else:
            total = tile_sum + total * alpha
            anchor = new_anchor
        return anchor, total

    @cute.jit
    def update_rows(
        tid,
        parts,
        last_cols,
        load_score,
        store_prob,
        load_out,
        store_out,
        scores,
        probs,
        out,
        epilogue,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        head_in_range,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        weight_shift: Float32,
    ):
        score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(tid)
        prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(tid)
        out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(tid)
        src_scores = score_copy.partition_S(scores)
        dst_probs = prob_copy.partition_D(probs)
        src_out = out_copy.partition_S(out)
        score_shape = score_copy.partition_D(scores).shape
        prob_shape = prob_copy.partition_S(probs).shape
        out_shape = out_copy.partition_D(out).shape
        anchor = -Float32.inf
        total = Float32(0)

        has_partial_last = last_cols < Int32(N)
        main_parts = parts - Int32(1) if has_partial_last else parts

        if cutlass.const_expr(fixed_anchor):
            if cutlass.const_expr(use_polynomial):
                if head_in_range:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            True,
                            last_cols,
                            load_score,
                            store_prob,
                            load_out,
                            store_out,
                            src_scores,
                            dst_probs,
                            src_out,
                            score_shape,
                            prob_shape,
                            out_shape,
                            score_ready,
                            score_free,
                            prob_ready,
                            out_ready,
                            fixed_anchor,
                            weight_shift,
                            anchor,
                            total,
                        )
                else:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            False,
                            last_cols,
                            load_score,
                            store_prob,
                            load_out,
                            store_out,
                            src_scores,
                            dst_probs,
                            src_out,
                            score_shape,
                            prob_shape,
                            out_shape,
                            score_ready,
                            score_free,
                            prob_ready,
                            out_ready,
                            fixed_anchor,
                            weight_shift,
                            anchor,
                            total,
                        )
            else:
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        False,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        src_scores,
                        dst_probs,
                        src_out,
                        score_shape,
                        prob_shape,
                        out_shape,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        fixed_anchor,
                        weight_shift,
                        anchor,
                        total,
                    )
        else:
            for tile in cutlass.range(main_parts, unroll=1):
                anchor, total = _update_rows_step(
                    tile,
                    False,
                    False,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    src_scores,
                    dst_probs,
                    src_out,
                    score_shape,
                    prob_shape,
                    out_shape,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    fixed_anchor,
                    weight_shift,
                    anchor,
                    total,
                )

        if has_partial_last:
            anchor, total = _update_rows_step(
                parts - Int32(1),
                True,
                False,
                last_cols,
                load_score,
                store_prob,
                load_out,
                store_out,
                src_scores,
                dst_probs,
                src_out,
                score_shape,
                prob_shape,
                out_shape,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                fixed_anchor,
                weight_shift,
                anchor,
                total,
            )

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        bf = cute.make_rmem_tensor((D,), BFloat16)
        values = cute.composition(final, cute.make_layout((D,))).load()
        row_bad = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor):
            numerator_probe = values.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
            checked_sum = (total >= Float32(1e-20)) & (total <= Float32(1e20))
            finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
            row_bad = ~(checked_sum & finite_output)
        bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
        cute.autovec_copy(bf, epilogue[tid, None])
        cute.arch.fence_proxy("async.shared", space="cta")
        return row_bad

    @cute.jit
    def _producer_tile_work(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        qk_thr,
        pv_thr,
        tq,
        tk,
        tv,
        to,
        sq,
        sk,
        sv,
        so0,
        so1,
        score,
        prob0,
        prob1,
        out0,
        out1,
        q_ready,
        k_ready,
        k_empty,
        v_ready,
        v_empty,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp_flags,
        flags,
        any_retry_addr: Int64,
        warp,
        peer,
        leader,
        s,
        n_tiles,
        pair_idx,
        h,
        fixed_anchor: cutlass.Constexpr,
        group_tiles,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp == 10:
            gq0 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile0, 0, h))
            gk = cute.local_tile(tk.tma_tensor, (N, D), (None, 0, h))
            single = cute.make_layout(1)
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
            upload(tq.atom, gq0_tma, sq_tma[None, 0], q_ready, leader, PAIR_M * D * 2)
            if has_q1:
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, h))
                _, gq1_tma = cpasync.tma_partition(
                    tq.atom,
                    0,
                    single,
                    cute.group_modes(sq, 0, 3),
                    cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                )
                upload(tq.atom, gq1_tma, sq_tma[None, 1], q_ready + 1, leader, PAIR_M * D * 2)

            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                upload(
                    tk.atom,
                    gk_tma[None, tile],
                    sk_tma[None, slot],
                    k_ready + slot,
                    leader,
                    N * D * 2,
                )
            drain_ring(k_empty, n_tiles)

        elif warp == 11:
            single = cute.make_layout(1)
            gv = cute.local_tile(tv.tma_tensor, (D, N), (0, None, h))
            sv_tma, gv_tma = cpasync.tma_partition(
                tv.atom,
                0,
                single,
                cute.group_modes(sv, 0, 3),
                cute.group_modes(pv_thr.partition_B(gv), 0, 3),
            )
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(v_empty + slot, phase ^ 1)
                upload(
                    tv.atom,
                    gv_tma[None, tile],
                    sv_tma[None, slot],
                    v_ready + slot,
                    leader,
                    N * D * 2,
                )
            drain_ring(v_empty, n_tiles)

            prims.barrier_cta_sync(1, thread_count=288)
            if cutlass.const_expr(fixed_anchor):
                with cute.arch.elect_one():
                    retry = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        retry |= warp_flags[w]
                    cta_slot = (h * group_tiles + pair_idx) * 2 + peer
                    flags[cta_slot] = retry
                    if retry != 0:
                        atomic_or_global_i32(any_retry_addr, Int32(1))
            if out_tile0 * M < s:
                go0 = cute.local_tile(to.tma_tensor, (M, D), (out_tile0, 0, h))
                so0_tma, go0_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so0, 0, 2),
                    cute.group_modes(go0, 0, 2),
                )
                cute.copy(to.atom, so0_tma, go0_tma)
            if out_tile1 * M < s:
                go1 = cute.local_tile(to.tma_tensor, (M, D), (out_tile1, 0, h))
                so1_tma, go1_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so1, 0, 2),
                    cute.group_modes(go1, 0, 2),
                )
                cute.copy(to.atom, so1_tma, go1_tma)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)

        elif warp == 8 and leader:
            aq = qk_thr.make_fragment_A(sq)
            bk = qk_thr.make_fragment_B(sk)
            q0 = aq[None, None, None, 0]
            q1 = aq[None, None, None, 1]
            cute.arch.mbarrier_wait(q_ready, 0)
            if has_q1:
                cute.arch.mbarrier_wait(q_ready + 1, 0)
            final_reader = score_free
            if has_q1:
                final_reader = score_free + 1
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                kv_phase = (tile // KV_STAGES) & 1
                phase = tile & 1
                cute.arch.mbarrier_wait(k_ready + slot, kv_phase)
                ki = bk[None, None, None, slot]
                if tile > 0:
                    cute.arch.mbarrier_wait(final_reader, phase ^ 1)
                    tmem_after_wait()
                multiply(qk, q0, ki, score, False)
                commit_mma(score_ready)
                if has_q1:
                    cute.arch.mbarrier_wait(score_free, phase)
                    tmem_after_wait()
                    multiply(qk, q1, ki, score, False)
                    commit_mma(score_ready + 1)
                commit_mma(k_empty + slot)
            cute.arch.mbarrier_wait(final_reader, (n_tiles - 1) & 1)

        elif warp == 9 and leader:
            bv = pv_thr.make_fragment_B(sv)
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                kv_phase = (tile // KV_STAGES) & 1
                phase = tile & 1
                cute.arch.mbarrier_wait(v_ready + slot, kv_phase)
                vi = bv[None, None, None, slot]
                cute.arch.mbarrier_wait(prob_ready, phase)
                tmem_after_wait()
                multiply(pv, prob0, vi, out0, tile > 0)
                commit_mma(out_ready)
                if has_q1:
                    cute.arch.mbarrier_wait(prob_ready + 1, phase)
                    tmem_after_wait()
                    multiply(pv, prob1, vi, out1, tile > 0)
                    commit_mma(out_ready + 1)
                commit_mma(v_empty + slot)

    @cute.jit
    def _consumer_tile_work(
        load_score,
        store_prob,
        load_out,
        store_out,
        score,
        prob0,
        prob1,
        out0,
        out1,
        so0,
        so1,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp_flags,
        certified,
        tid,
        warp,
        peer,
        s,
        n_tiles,
        last_cols,
        pair_idx,
        h,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        weight_shift: Float32,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and use_polynomial):
            head_in_range = certified[h] != 0
        if warp < 4:
            bad = update_rows(
                tid,
                n_tiles,
                last_cols,
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob0,
                out0,
                so0,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (out_tile0 * M + tid < s)
        elif has_q1:
            row = tid - ROW_THREADS
            bad = update_rows(
                row,
                n_tiles,
                last_cols,
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob1,
                out1,
                so1,
                score_ready + 1,
                score_free + 1,
                prob_ready + 1,
                out_ready + 1,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (out_tile1 * M + row < s)
        if cutlass.const_expr(fixed_anchor):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        prims.barrier_cta_arrive(1, 288)

    @cute.jit
    def pass1_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles,
    ):
        x, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = x // 2
        peer = x % 2
        leader = peer == 0
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        # Compute any_retry global address once at entry so it dominates all regions.
        any_retry_addr = (
            flags.iterator.toint()  # pyrefly: ignore[missing-attribute]
            + Int64(flags.shape[0] - 2) * 4
        )

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)
        warp_flags = cute.make_tensor(arena.allocate_array(Int32, 8), cute.make_layout(8))
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_ready + i, 1)
                    cute.arch.mbarrier_init(score_ready + i, 1)
                    cute.arch.mbarrier_init(score_free + i, 8)
                    cute.arch.mbarrier_init(prob_ready + i, 8)
                    cute.arch.mbarrier_init(out_ready + i, 1)
                for i in cutlass.range_constexpr(KV_STAGES):
                    cute.arch.mbarrier_init(k_ready + i, 1)
                    cute.arch.mbarrier_init(k_empty + i, 1)
                    cute.arch.mbarrier_init(v_ready + i, 1)
                    cute.arch.mbarrier_init(v_empty + i, 1)

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq = smem_tensor(arena, tq.smem_layout)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
        so0 = cute.make_tensor(
            cute.recast_ptr(sq.iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        so1 = cute.make_tensor(
            cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        allocator.allocate(512)
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)

        qk_thr = qk.get_slice(peer)
        pv_thr = pv.get_slice(peer)
        c_layout = qk.make_fragment_C(qk.partition_shape_C((PAIR_M, N))).layout
        p_layout = pv.make_fragment_A(pv.partition_shape_A((PAIR_M, N))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((PAIR_M, D))).layout
        score = cute.make_tensor(tmem, c_layout)
        prob0 = cute.make_tensor(cute.recast_ptr(tmem + N, dtype=BFloat16), p_layout)
        prob1 = cute.make_tensor(cute.recast_ptr(tmem + N + N // 2, dtype=BFloat16), p_layout)
        out0 = cute.make_tensor(tmem + 2 * N, o_layout)
        out1 = cute.make_tensor(tmem + 2 * N + D, o_layout)

        if warp >= 8:
            cute.arch.setmaxregister_decrease(40)
            _producer_tile_work(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                to,
                sq,
                sk,
                sv,
                so0,
                so1,
                score,
                prob0,
                prob1,
                out0,
                out1,
                q_ready,
                k_ready,
                k_empty,
                v_ready,
                v_empty,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp_flags,
                flags,
                any_retry_addr,
                warp,
                peer,
                leader,
                s_q,
                n_tiles,
                pair_idx,
                h,
                True,
                group_tiles,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            _consumer_tile_work(
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob0,
                prob1,
                out0,
                out1,
                so0,
                so1,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp_flags,
                certified,
                tid,
                warp,
                peer,
                s_q,
                n_tiles,
                last_cols,
                pair_idx,
                h,
                True,
                use_polynomial,
                weight_shift,
            )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def pass2_persistent_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        cluster_id,
        peer,
        weight_shift: Float32,
        group_tiles,
        total_clusters,
        num_clusters,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq = smem_tensor(arena, tq.smem_layout)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
        so0 = cute.make_tensor(
            cute.recast_ptr(sq.iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        so1 = cute.make_tensor(
            cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        allocator.allocate(512)
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)

        qk_thr = qk.get_slice(peer)
        pv_thr = pv.get_slice(peer)
        c_layout = qk.make_fragment_C(qk.partition_shape_C((PAIR_M, N))).layout
        p_layout = pv.make_fragment_A(pv.partition_shape_A((PAIR_M, N))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((PAIR_M, D))).layout
        score = cute.make_tensor(tmem, c_layout)
        prob0 = cute.make_tensor(cute.recast_ptr(tmem + N, dtype=BFloat16), p_layout)
        prob1 = cute.make_tensor(cute.recast_ptr(tmem + N + N // 2, dtype=BFloat16), p_layout)
        out0 = cute.make_tensor(tmem + 2 * N, o_layout)
        out1 = cute.make_tensor(tmem + 2 * N + D, o_layout)

        # Keep producer (warp >= 8, 40 regs) and consumer (warp < 8, 232 regs) loops strictly
        # separated so ptxas never merges their live register ranges across persistent iterations.
        if warp >= 8:
            cute.arch.setmaxregister_decrease(40)
            for tile_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = tile_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    pair_idx = tile_idx % group_tiles
                    h = tile_idx // group_tiles
                    if warp == 8:
                        with cute.arch.elect_one():
                            for i in cutlass.range_constexpr(2):
                                cute.arch.mbarrier_init(q_ready + i, 1)
                                cute.arch.mbarrier_init(score_ready + i, 1)
                                cute.arch.mbarrier_init(score_free + i, 8)
                                cute.arch.mbarrier_init(prob_ready + i, 8)
                                cute.arch.mbarrier_init(out_ready + i, 1)
                            for i in cutlass.range_constexpr(KV_STAGES):
                                cute.arch.mbarrier_init(k_ready + i, 1)
                                cute.arch.mbarrier_init(k_empty + i, 1)
                                cute.arch.mbarrier_init(v_ready + i, 1)
                                cute.arch.mbarrier_init(v_empty + i, 1)
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                    _producer_tile_work(
                        qk,
                        pv,
                        qk_thr,
                        pv_thr,
                        tq,
                        tk,
                        tv,
                        to,
                        sq,
                        sk,
                        sv,
                        so0,
                        so1,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        q_ready,
                        k_ready,
                        k_empty,
                        v_ready,
                        v_empty,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        flags,
                        flags,
                        Int64(0),
                        warp,
                        peer,
                        leader,
                        s_q,
                        n_tiles,
                        pair_idx,
                        h,
                        False,
                        group_tiles,
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
                    if warp == 8:
                        with cute.arch.elect_one():
                            for i in cutlass.range_constexpr(2):
                                mbarrier_inval(q_ready + i)
                                mbarrier_inval(score_ready + i)
                                mbarrier_inval(score_free + i)
                                mbarrier_inval(prob_ready + i)
                                mbarrier_inval(out_ready + i)
                            for i in cutlass.range_constexpr(KV_STAGES):
                                mbarrier_inval(k_ready + i)
                                mbarrier_inval(k_empty + i)
                                mbarrier_inval(v_ready + i)
                                mbarrier_inval(v_empty + i)
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            for tile_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = tile_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    pair_idx = tile_idx % group_tiles
                    h = tile_idx // group_tiles
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                    _consumer_tile_work(
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        so0,
                        so1,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        flags,
                        certified,
                        tid,
                        warp,
                        peer,
                        s_q,
                        n_tiles,
                        last_cols,
                        pair_idx,
                        h,
                        False,
                        False,
                        weight_shift,
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        pass1_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            use_polynomial,
            group_tiles,
        )

    @cute.kernel
    def h3_dit_attn_cute_pass2_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift: Float32,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        any_retry_idx = 2 * total_clusters
        # Both CTAs read the identical scalar any_retry flag before entering any collective path.
        if flags[any_retry_idx] != 0:
            tid, _, _ = cute.arch.thread_idx()
            if bx == 0 and tid == 0:
                flags[any_retry_idx + 1] = flags[any_retry_idx + 1] + Int32(1)
            has_work = Int32(0)
            for scan in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = scan * 2
                has_work |= flags[base_slot] | flags[base_slot + 1]
            if has_work != 0:
                pass2_persistent_body(
                    qk,
                    pv,
                    cluster_layout,
                    tq,
                    tk,
                    tv,
                    to,
                    flags,
                    certified,
                    cluster_id,
                    peer,
                    weight_shift,
                    group_tiles,
                    total_clusters,
                    num_clusters,
                )

    @cute.jit
    def _launch_dit_attn(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        stream,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        q_row_stride: Int32,
        k_row_stride: Int32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        qk = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, N),
            tcgen05.OperandSource.SMEM,
        )
        pv = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, D),
            tcgen05.OperandSource.TMEM,
        )
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (qk.thr_id,))
        qsk = bw.make_smem_layout_a(qk, (PAIR_M, N, D), BFloat16, 2)
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, KV_STAGES)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, KV_STAGES)
        osk = cute.tile_to_shape(
            bw.make_smem_layout_atom(
                bw.get_smem_layout_atom_ab(OperandMajorMode.K, BFloat16, (M, D)),
                BFloat16,
            ),
            (M, D),
            order=(0, 1),
        )
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
        mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[0, 2, 1]))
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tq = cute.nvgpu.make_tiled_tma_atom_A(
            load, mq, qsk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tk = cute.nvgpu.make_tiled_tma_atom_B(
            load, mk, ksk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tv = cute.nvgpu.make_tiled_tma_atom_B(
            load, mv, vsk, (PAIR_M, D, N), pv, cluster_layout.shape
        )
        to = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (M, D))
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        if cutlass.const_expr(use_polynomial):
            h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
                grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
            )
            h3_dit_attn_certify_heads_cute(partials, certified, flags, norm_limit_sq).launch(
                grid=(heads, 1, 1), block=(32, 1, 1), stream=stream
            )
        else:
            h3_dit_attn_reset_flags_cute(certified, flags).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )
        pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            use_polynomial,
            group_tiles,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        pass2_grid = (2 * pass2_clusters, 1, 1)
        h3_dit_attn_cute_pass2_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=pass2_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )


_compiled: dict[tuple[object, ...], object] = {}


def _is_supported_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return torch.cuda.get_device_capability() in _SUPPORTED_CAPABILITIES
    return device.type == "cuda" and torch.cuda.get_device_capability(device) in (
        _SUPPORTED_CAPABILITIES
    )


def dit_attn_cute_available(
    device: torch.device | None = None,
    *,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True when the Blackwell SM100/SM103 CuTe-DSL 2-CTA attention kernel can run."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if capability is None:
        if not _is_supported_device(device):
            return False
        capability = (
            torch.cuda.get_device_capability()
            if device is None
            else torch.cuda.get_device_capability(device)
        )
    else:
        if device is not None and device.type != "cuda":
            return False
        if capability not in _SUPPORTED_CAPABILITIES:
            return False
    return cute_dsl_target_matches(capability)


def _device_pass2_clusters(device: torch.device) -> int:
    """Return the active 2-CTA cluster budget for one Pass-2 wave on ``device``."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, num_sms // 2)


def _compute_weight_shift(kv_len: int) -> int:
    """Return the fixed-anchor softmax exponent shift for ``kv_len`` keys."""
    return (kv_len - 1).bit_length() + 3


def _compute_norm_limit_sq(weight_shift: int) -> float:
    """Return the squared Cauchy-Schwarz norm limit bounding shifted scores to [-120, 120]."""
    headroom = _CERT_EXP_BOUND - weight_shift
    if headroom <= 0:
        return 0.0
    limit_sq = (headroom / (_CERT_MARGIN * SCALE_LOG2)) ** 2
    assert math.isfinite(limit_sq) and limit_sq > 0.0
    return limit_sq


def _use_polynomial_for_capability(capability: tuple[int, int]) -> bool:
    """Return whether Pass-1 fixed-anchor softmax splits 2 of 8 chunks onto cubic FMA."""
    return capability == (10, 0)


def _normalize_shd_view(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 32-byte-aligned ``[S, H, 128]`` view of ``[1, S, H, 128]`` and its row stride.

    Preserves contiguous ``[1, S, H, 128]`` tensors and head-sliced views whose
    ``stride(1)`` is a multiple of ``D`` with ``stride(2) == D`` and ``stride(3) == 1``.
    """
    if t.ndim != 4 or t.shape[0] != 1 or t.shape[3] != D:
        raise ValueError(f"Expected [1, S, H, {D}] tensor, got {tuple(t.shape)}.")
    s, h = t.shape[1], t.shape[2]
    if (
        t.stride(3) == 1
        and t.stride(2) == D
        and (t.stride(1) % D) == 0
        and t.stride(1) >= h * D
        and (t.data_ptr() & 31) == 0
    ):
        row_stride = t.stride(1)
        return torch.as_strided(t, (s, h, D), (row_stride, D, 1)), row_stride
    tc = t.contiguous()
    if (tc.data_ptr() & 31) != 0:
        tc = tc.clone()
    row_stride = h * D
    return tc.squeeze(0), row_stride


def _get_compiled(
    device: torch.device,
    *,
    use_polynomial: bool | None = None,
) -> Callable[..., None]:
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = (
        _use_polynomial_for_capability(capability) if use_polynomial is None else use_polynomial
    )
    key = (
        device_idx,
        capability,
        pass2_budget,
        use_poly,
    )
    code = _compiled.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            heads_sym = cute.sym_int()
            q_rs_sym = cute.sym_int(divisibility=D)
            k_rs_sym = cute.sym_int(divisibility=D)
            v_rs_sym = cute.sym_int(divisibility=D)
            o_rs_sym = cute.sym_int(divisibility=D)
            flags_len = cute.sym_int()
            norm_tiles = cute.sym_int()
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(q_rs_sym, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(k_rs_sym, D, 1), assumed_align=32
            )
            v_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(v_rs_sym, D, 1), assumed_align=32
            )
            o_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(o_rs_sym, D, 1), assumed_align=32
            )
            flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
            partials_f = make_fake_compact_tensor(
                Float32, (heads_sym, 2, norm_tiles), stride_order=(2, 1, 0), assumed_align=32
            )
            certified_f = make_fake_tensor(Int32, (heads_sym,), stride=(1,), assumed_align=32)
            code = cute.compile(
                _launch_dit_attn,
                q_f,
                k_f,
                v_f,
                o_f,
                flags_f,
                partials_f,
                certified_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                Float32(19.0),
                Float32(495677.1),
                Int32(1792),
                Int32(1792),
                pass2_budget,
                use_poly,
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
    return code


def allocate_workspace(
    device: torch.device, total_clusters: int, heads: int, norm_tiles: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate per-call flags, norm partials, and head-certification scratch buffers."""
    flags = torch.zeros((2 * total_clusters + 2,), dtype=torch.int32, device=device)
    partials = torch.empty((heads, 2, norm_tiles), dtype=torch.float32, device=device)
    certified = torch.empty((heads,), dtype=torch.int32, device=device)
    return flags, partials, certified


@torch.no_grad()
def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace_provider: DitAttnWorkspaceProvider | None = None,
    return_flags: bool = False,
    use_polynomial: bool | None = None,
) -> torch.Tensor | None:
    """Run the SM100/SM103 2-CTA CuTe-DSL BF16 attention kernel into ``out``.

    Args:
        q: BF16 query tensor with shape ``[1, Sq, H, 128]`` on CUDA.
        k: BF16 key tensor with shape ``[1, Sk, H, 128]`` on CUDA.
        v: BF16 value tensor with shape ``[1, Sk, H, 128]`` on CUDA.
        out: Preallocated BF16 output tensor with shape ``[1, Sq, H, 128]``.
            Must not overlap ``q``, ``k``, or ``v``. Non-contiguous or
            unaligned tensors (under 32-byte alignment) copy through a
            contiguous view.
        workspace_provider: Optional cache supplying reusable scratch buffers.
        return_flags: Whether to return the per-CTA Pass-2 retry flag tensor.
        use_polynomial: Optional override for Pass-1 cubic ``exp2`` splitting.
            Defaults to SM100 only.

    Returns:
        The int32 retry flag tensor when ``return_flags=True``, otherwise ``None``.
        The last element records whether any CTA required Pass 2.
    """
    q_v, q_rs = _normalize_shd_view(q)
    k_v, k_rs = _normalize_shd_view(k)
    v_v, _v_rs = _normalize_shd_view(v)
    o_v, _o_rs = _normalize_shd_view(out)
    q_len, heads = q_v.shape[0], q_v.shape[1]
    kv_len = k_v.shape[0]
    if q_len < 1 or kv_len < 1 or heads < 1:
        raise ValueError(
            f"CuTe-DSL attention requires q_len, kv_len, heads >= 1, got {(q_len, kv_len, heads)}."
        )
    if k_v.shape[1] != heads or v_v.shape[0] != kv_len or v_v.shape[1] != heads:
        raise ValueError(
            f"Mismatched K/V shapes {tuple(k_v.shape)}, {tuple(v_v.shape)} for Q {tuple(q_v.shape)}."
        )
    if o_v.shape[0] != q_len or o_v.shape[1] != heads:
        raise ValueError(f"Mismatched out shape {tuple(o_v.shape)} for Q {tuple(q_v.shape)}.")
    group_tiles = (q_len + CLUSTER_M - 1) // CLUSTER_M
    total_clusters = group_tiles * heads
    norm_tiles = (max(q_len, kv_len) + NORM_ROWS - 1) // NORM_ROWS
    weight_shift = _compute_weight_shift(kv_len)
    norm_limit_sq = _compute_norm_limit_sq(weight_shift)
    if workspace_provider is not None:
        flags, partials, certified = workspace_provider.get_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )
    else:
        flags, partials, certified = allocate_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )
    code = _get_compiled(
        q_v.device,
        use_polynomial=use_polynomial,
    )
    with torch.cuda.device(q_v.device):
        code(
            q_v,
            k_v,
            v_v,
            o_v,
            flags,
            partials,
            certified,
            float(weight_shift),
            float(norm_limit_sq),
            int(q_rs),
            int(k_rs),
        )
    if o_v.data_ptr() != out.data_ptr():
        out.copy_(o_v.unsqueeze(0))
    if return_flags:
        return flags
    return None
