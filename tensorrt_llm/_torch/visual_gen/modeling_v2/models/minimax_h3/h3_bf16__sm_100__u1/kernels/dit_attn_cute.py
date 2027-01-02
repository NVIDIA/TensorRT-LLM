# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""Blackwell SM100/SM103 CuTe-DSL 2-CTA BF16 dense self-attention kernel for MiniMax-H3.

Supports:
  - Optional precomputed ``(2, H)`` float32 max squared Q/K head norms with a 1-CTA
    ``h3_dit_attn_certify_precomp_rt_cute`` head certifier and configurable cubic-FMA
    polynomial softmax chunks (``poly_chunks in {0, 1, 2, 3, 4}``) plus packed f32x2
    ``chunk16`` native exp2.
  - Per-head 64-bit online-softmax bitmask dispatch via single-launch
    ``h3_dit_attn_cute_head_mask_rt_kernel`` and fixed-anchor Pass-1 via
    ``h3_dit_attn_cute_rt_kernel``.
  - Guarded persistent 2-CTA online-softmax Pass-2 recovery via
    ``h3_dit_attn_cute_pass2_kernel``.
  - Reusable grow-only workspace caching via ``H3DitAttnCuteCache`` and
    ``h3_dit_attn_cute_cleanup()``.
"""

import math
from typing import Protocol

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _no_grad():
    if torch is not None:
        return torch.no_grad()
    return lambda fn: fn


_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))

try:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
except ImportError:
    try:
        import cutlass.cute  # noqa: F401

        IS_CUTLASS_DSL_AVAILABLE = True
    except ImportError:
        IS_CUTLASS_DSL_AVAILABLE = False


def cute_dsl_target_matches(capability: tuple[int, int]) -> bool:
    return IS_CUTLASS_DSL_AVAILABLE and capability in _SUPPORTED_CAPABILITIES


M = 128
N = 128
D = 128
KV_STAGES = 4
# Wide exact-safe denominator bounds [1e-27, 1e28] for fixed-anchor Pass-1.
_SAFE_TOTAL_MIN = 1e-27
_SAFE_TOTAL_MAX = 1e28
DEFAULT_ONLINE_RESCALE_THRESHOLD = 48.0
ROW_THREADS = 128
CLUSTER = (2, 1, 1)
PAIR_M = M * 2
CLUSTER_M = PAIR_M * 2
BLOCK_THREADS = 384
SCALE = 1.0 / math.sqrt(D)
SCALE_LOG2 = 0.12751743082459868  # (1 / sqrt(128)) * log2(e)
WEIGHT_CHUNK = 16

_CERT_EXP_BOUND = 120
_CERT_MARGIN = 1.125

# Interleaved 16-element chunk schedules out of N // WEIGHT_CHUNK = 8 chunks.
# Key 2 -> (1, 5) matches reference bit-for-bit.
_POLY_CHUNK_MAP: dict[int, tuple[int, ...]] = {
    0: (),
    1: (3,),
    2: (1, 5),
    3: (1, 4, 6),
    4: (1, 3, 5, 7),
}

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
        from cutlass import BFloat16, Float32, Int32, Int64
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import NamedBarrier
        from cutlass.utils import SmemAllocator, TmemAllocator
        from cutlass.utils import blackwell_helpers as bw

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


class DitAttnWorkspaceProvider(Protocol):
    """Caller-owned workspace provider for per-call flags and head certification."""

    last_flags: torch.Tensor | None

    def get_workspace(
        self, device: torch.device, total_clusters: int, heads: int
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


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
        # Head norm certification bounds exponents to [-120, 120].
        # Clamping to [-125, 126] keeps the integer exponent addition in normal FP32 range.
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 cx, cy;
                .reg .b64 input, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                max.f32 cx, $2, 0fC2FA0000;
                min.f32 cx, cx, 0f42FC0000;
                max.f32 cy, $3, 0fC2FA0000;
                min.f32 cy, cy, 0f42FC0000;
                mov.b64 input, {cx, cy};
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

    @dsl_user_op
    def atomic_add_global_acq_rel_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
        res = _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.acq_rel.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return Int32(res)

    @dsl_user_op
    def test_head_mask_bit(
        mask_lo: Int32, mask_hi: Int32, head: Int32, *, loc=None, ip=None
    ) -> Int32:
        """Return 1 iff bit ``head`` (0 <= head < 64) of ``(mask_hi << 32) | uint32(mask_lo)`` is set."""
        res = _asm(
            T.i32(),
            [
                Int32(mask_lo).ir_value(loc=loc, ip=ip),
                Int32(mask_hi).ir_value(loc=loc, ip=ip),
                Int32(head).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b64 m64;\n"
            ".reg .b32 lo, hi;\n"
            "mov.b64 m64, {$1, $2};\n"
            "shr.b64 m64, m64, $3;\n"
            "mov.b64 {lo, hi}, m64;\n"
            "and.b32 $0, lo, 1;\n"
            "}\n",
            "=r,r,r,r",
            side=False,
            loc=loc,
            ip=ip,
        )
        return Int32(res)

    @cute.kernel
    def h3_dit_attn_certify_precomp_rt_cute(
        precomp_norm: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq: Float32,
    ):
        """1-CTA (64-thread, ~2.5 us) zero-HBM head certification from precomputed (2, H) Q/K max norms.

        Replaces both ``h3_dit_attn_norm_partials_cute`` (1,087 MB/call HBM read) and
        ``h3_dit_attn_certify_heads_rt_cute`` while zeroing ``flags[-2..-1]`` in the same launch.
        Ordered IEEE-754 FP32 comparisons guarantee ``certified[head] = 0`` for NaN, +/-inf,
        negative norms, or ``(q_max + 1) * (k_max + 1) > limit_sq``.
        """
        tid, _, _ = cute.arch.thread_idx()
        heads = certified.shape[0]
        for head in cutlass.range(tid, heads, 64, unroll=1):
            q_max = precomp_norm[0, head]
            k_max = precomp_norm[1, head]
            q_ok = (q_max >= Float32(0)) & (q_max < Float32.inf)
            k_ok = (k_max >= Float32(0)) & (k_max < Float32.inf)
            norm_product = (q_max + Float32(1)) * (k_max + Float32(1))
            prod_ok = norm_product <= limit_sq
            certified[head] = Int32(q_ok & k_ok & prod_ok)
        if tid == 0:
            flags[flags.shape[0] - 2] = Int32(0)
            flags[flags.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_reset_flags_cute(
        certified: cute.Tensor,
        flags: cute.Tensor,
    ):
        """Lightweight 1-warp reset used when poly_chunks==0 and skip_norm_when_no_poly=True."""
        tid, _, _ = cute.arch.thread_idx()
        for h in cutlass.range(tid, certified.shape[0], 32, unroll=1):
            certified[h] = Int32(0)
        if tid == 0:
            flags[flags.shape[0] - 2] = Int32(0)
            flags[flags.shape[0] - 1] = Int32(0)

    @cute.jit
    def fixed_weights(
        scores,
        probs,
        poly_chunks: cutlass.Constexpr,
        weight_shift,
    ):
        """Decoupled 16-element chunk-pipelined FFMA2 + exp2/cubic-poly + FADD2 + BF16 pack."""
        scale_pair = (Float32(SCALE_LOG2), Float32(SCALE_LOG2))
        neg_ws = -Float32(weight_shift)
        neg_ws_pair = (neg_ws, neg_ws)
        acc = (Float32(0), Float32(0))
        s_vec = cute.composition(scores, cute.make_layout((4, N // 4)))
        p_vec = cute.composition(probs, cute.make_layout((4, N // 4)))
        for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
            scores[j], scores[j + 1] = cute.arch.fma_packed_f32x2(
                (scores[j], scores[j + 1]), scale_pair, neg_ws_pair
            )
        if cutlass.const_expr(0 in _POLY_CHUNK_MAP[poly_chunks]):
            for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                scores[j], scores[j + 1] = normal_exp2_pair(scores[j], scores[j + 1])
        else:
            for j in cutlass.range_constexpr(WEIGHT_CHUNK):
                scores[j] = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    scores[j], fastmath=True
                )
        for c in cutlass.range_constexpr(1, N // WEIGHT_CHUNK):
            cur = c * WEIGHT_CHUNK
            prev = (c - 1) * WEIGHT_CHUNK
            for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                scores[cur + j], scores[cur + j + 1] = cute.arch.fma_packed_f32x2(
                    (scores[cur + j], scores[cur + j + 1]), scale_pair, neg_ws_pair
                )
            for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                acc = cute.arch.add_packed_f32x2(acc, (scores[prev + j], scores[prev + j + 1]))
            prev_vec = (c - 1) * (WEIGHT_CHUNK // 4)
            for k in cutlass.range_constexpr(WEIGHT_CHUNK // 4):
                p_vec[None, prev_vec + k].store(s_vec[None, prev_vec + k].load().to(BFloat16))
            if cutlass.const_expr(c in _POLY_CHUNK_MAP[poly_chunks]):
                for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                    scores[cur + j], scores[cur + j + 1] = normal_exp2_pair(
                        scores[cur + j], scores[cur + j + 1]
                    )
            else:
                for j in cutlass.range_constexpr(WEIGHT_CHUNK):
                    scores[cur + j] = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                        scores[cur + j], fastmath=True
                    )
        last = N - WEIGHT_CHUNK
        for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
            acc = cute.arch.add_packed_f32x2(acc, (scores[last + j], scores[last + j + 1]))
        last_vec = (N // WEIGHT_CHUNK - 1) * (WEIGHT_CHUNK // 4)
        for k in cutlass.range_constexpr(WEIGHT_CHUNK // 4):
            p_vec[None, last_vec + k].store(s_vec[None, last_vec + k].load().to(BFloat16))
        return acc[0] + acc[1]

    @cute.jit
    def smem_tensor(arena, layout):
        return arena.allocate_tensor(BFloat16, layout.outer, 1024, layout.inner)

    @cute.jit
    def upload(
        atom,
        src,
        dst,
        ready,
        leader,
        byte_count: cutlass.Constexpr,
    ):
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
        step_poly_chunks: cutlass.Constexpr,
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
        weight_shift,
        anchor,
        total,
        use_packed_chunk16: cutlass.Constexpr = True,
        online_rescale_threshold: cutlass.Constexpr = 8.0,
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
            tile_sum = fixed_weights(score_row, r_weights, step_poly_chunks, weight_shift)
        else:
            scores_flat = score_row.load()
            tile_max = scores_flat.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
            if tile == 0:
                new_anchor = tile_max
            elif (tile_max - anchor) * Float32(SCALE_LOG2) > Float32(online_rescale_threshold):
                new_anchor = tile_max
            if cutlass.const_expr(use_packed_chunk16):
                tile_sum = fixed_weights(
                    score_row,
                    r_weights,
                    0,
                    new_anchor * Float32(SCALE_LOG2),
                )
            else:
                shifted = (scores_flat - new_anchor) * Float32(SCALE_LOG2)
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
                    (anchor - new_anchor) * Float32(SCALE_LOG2), fastmath=True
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
        poly_chunks: cutlass.Constexpr,
        weight_shift,
        use_packed_chunk16: cutlass.Constexpr = True,
        online_rescale_threshold: cutlass.Constexpr = 8.0,
        head_selective_online: cutlass.Constexpr = False,
        head_is_online=None,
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

        if cutlass.const_expr(head_selective_online):
            if head_is_online:
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        0,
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
                        False,
                        weight_shift,
                        anchor,
                        total,
                        use_packed_chunk16,
                        online_rescale_threshold,
                    )
                if has_partial_last:
                    anchor, total = _update_rows_step(
                        parts - Int32(1),
                        True,
                        0,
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
                        False,
                        weight_shift,
                        anchor,
                        total,
                        use_packed_chunk16,
                        online_rescale_threshold,
                    )
            else:
                if cutlass.const_expr(poly_chunks > 0):
                    if head_in_range:
                        for tile in cutlass.range(main_parts, unroll=1):
                            anchor, total = _update_rows_step(
                                tile,
                                False,
                                poly_chunks,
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
                                True,
                                weight_shift,
                                anchor,
                                total,
                                use_packed_chunk16,
                                online_rescale_threshold,
                            )
                    else:
                        for tile in cutlass.range(main_parts, unroll=1):
                            anchor, total = _update_rows_step(
                                tile,
                                False,
                                0,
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
                                True,
                                weight_shift,
                                anchor,
                                total,
                                use_packed_chunk16,
                                online_rescale_threshold,
                            )
                else:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            poly_chunks,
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
                            True,
                            weight_shift,
                            anchor,
                            total,
                            use_packed_chunk16,
                            online_rescale_threshold,
                        )
                if has_partial_last:
                    anchor, total = _update_rows_step(
                        parts - Int32(1),
                        True,
                        0,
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
                        True,
                        weight_shift,
                        anchor,
                        total,
                        use_packed_chunk16,
                        online_rescale_threshold,
                    )
        elif cutlass.const_expr(fixed_anchor):
            if cutlass.const_expr(poly_chunks > 0):
                if head_in_range:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            poly_chunks,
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
                            use_packed_chunk16,
                            online_rescale_threshold,
                        )
                else:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            0,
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
                            use_packed_chunk16,
                            online_rescale_threshold,
                        )
            else:
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        0,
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
                        use_packed_chunk16,
                        online_rescale_threshold,
                    )
        else:
            for tile in cutlass.range(main_parts, unroll=1):
                anchor, total = _update_rows_step(
                    tile,
                    False,
                    0,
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
                    use_packed_chunk16,
                    online_rescale_threshold,
                )

        if cutlass.const_expr(not head_selective_online):
            if has_partial_last:
                anchor, total = _update_rows_step(
                    parts - Int32(1),
                    True,
                    0,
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
                    use_packed_chunk16,
                    online_rescale_threshold,
                )

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        bf = cute.make_rmem_tensor((D,), BFloat16)
        values = cute.composition(final, cute.make_layout((D,))).load()
        row_bad = cutlass.Boolean(False)
        if cutlass.const_expr(head_selective_online):
            if not head_is_online:
                numerator_probe = values.reduce(
                    cute.ReductionOp.ADD, Float32(0), reduction_profile=0
                )
                checked_sum = (total >= Float32(_SAFE_TOTAL_MIN)) & (
                    total <= Float32(_SAFE_TOTAL_MAX)
                )
                finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
                row_bad = ~(checked_sum & finite_output)
            else:
                row_bad = cutlass.Boolean(False)
        elif cutlass.const_expr(fixed_anchor):
            numerator_probe = values.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
            checked_sum = (total >= Float32(_SAFE_TOTAL_MIN)) & (total <= Float32(_SAFE_TOTAL_MAX))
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
                upload(
                    tq.atom,
                    gq1_tma,
                    sq_tma[None, 1],
                    q_ready + 1,
                    leader,
                    PAIR_M * D * 2,
                )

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

            NamedBarrier(1, 288).arrive_and_wait()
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
        poly_chunks: cutlass.Constexpr,
        weight_shift,
        use_packed_chunk16: cutlass.Constexpr = True,
        online_rescale_threshold: cutlass.Constexpr = 8.0,
        head_selective_online: cutlass.Constexpr = False,
        online_mask_lo=None,
        online_mask_hi=None,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and poly_chunks > 0):
            head_in_range = certified[h] != 0
        head_is_online = None
        if cutlass.const_expr(head_selective_online):
            head_is_online = test_head_mask_bit(online_mask_lo, online_mask_hi, h) != Int32(0)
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
                poly_chunks,
                weight_shift,
                use_packed_chunk16,
                online_rescale_threshold,
                head_selective_online,
                head_is_online,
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
                poly_chunks,
                weight_shift,
                use_packed_chunk16,
                online_rescale_threshold,
                head_selective_online,
                head_is_online,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (out_tile1 * M + row < s)
        if cutlass.const_expr(fixed_anchor):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        NamedBarrier(1, 288).arrive()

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
        weight_shift,
        poly_chunks: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        group_tiles: Int32,
        head_selective_online: cutlass.Constexpr = False,
        online_mask_lo=None,
        online_mask_hi=None,
    ):
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        x, h, _ = cute.arch.block_idx()
        pair_idx = x // 2
        peer = x % 2

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        n_tiles = cute.ceil_div(s_k, N)
        # Compute any_retry global address once at entry so it dominates all regions.
        # In self_reset_pass2 mode, certified holds the dedicated 0-initialized reset_state
        # buffer ([internal_any_retry, pass2_done_ctas, ...]), so no pre-Pass-1 reset kernel
        # launch is needed.
        if cutlass.const_expr(self_reset_pass2):
            any_retry_addr = certified.iterator.toint()  # pyrefly: ignore[missing-attribute]
        else:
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
                poly_chunks,
                weight_shift,
                True,
                online_rescale_threshold,
                head_selective_online,
                online_mask_lo,
                online_mask_hi,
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
                        0,
                        0,
                        False,
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_rt_kernel(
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
        poly_chunks: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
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
            poly_chunks,
            self_reset_pass2,
            8.0,
            group_tiles,
            False,
            None,
            None,
        )

    @cute.kernel
    def h3_dit_attn_cute_head_mask_rt_kernel(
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
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        poly_chunks: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Single-launch 2-CTA Pass-1 routing heads selected by 64-bit bitmask to online softmax."""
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
            poly_chunks,
            self_reset_pass2,
            DEFAULT_ONLINE_RESCALE_THRESHOLD,
            group_tiles,
            True,
            online_mask_lo,
            online_mask_hi,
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
        self_reset_pass2: cutlass.Constexpr,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        any_retry_idx = 2 * total_clusters
        if cutlass.const_expr(self_reset_pass2):
            any_retry = certified[0]
            if any_retry != 0:
                tid, _, _ = cute.arch.thread_idx()
                if bx == 0 and tid == 0:
                    flags[any_retry_idx] = Int32(1)
                    flags[any_retry_idx + 1] = Int32(1)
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
                        group_tiles,
                        total_clusters,
                        num_clusters,
                    )
                cute.arch.sync_threads()
                if tid == 0:
                    done_addr = (
                        certified.iterator.toint() + Int64(4)  # pyrefly: ignore[missing-attribute]
                    )
                    prev = atomic_add_global_acq_rel_i32(done_addr, Int32(1))
                    if prev == Int32(2) * num_clusters - Int32(1):
                        certified[0] = Int32(0)
                        certified[1] = Int32(0)
            else:
                tid, _, _ = cute.arch.thread_idx()
                if bx == 0 and tid == 0:
                    flags[any_retry_idx] = Int32(0)
                    flags[any_retry_idx + 1] = Int32(0)
        else:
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
                        group_tiles,
                        total_clusters,
                        num_clusters,
                    )

    @cute.jit
    def _build_mma_and_tma(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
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
        return qk, pv, cluster_layout, tq, tk, tv, to

    @cute.jit
    def _launch_dit_attn_rt_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        stream,
        pass2_budget: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
    ):
        """Launch fixed-anchor native-exp2 Pass-1 + Pass-2 without norm partials."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        if cutlass.const_expr(not self_reset_pass2):
            h3_dit_attn_reset_flags_cute(certified, flags).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )
        h3_dit_attn_cute_rt_kernel(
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
            0,
            self_reset_pass2,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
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
            self_reset_pass2,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=(2 * pass2_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_head_mask_rt_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
    ):
        """Launch head-selective Pass-1 (online on masked heads, native-exp2 on rest) + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        if cutlass.const_expr(not self_reset_pass2):
            h3_dit_attn_reset_flags_cute(certified, flags).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )
        h3_dit_attn_cute_head_mask_rt_kernel(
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
            online_mask_lo,
            online_mask_hi,
            0,
            self_reset_pass2,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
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
            self_reset_pass2,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=(2 * pass2_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_rt_precomp_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        precomp_norm: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        stream,
        pass2_budget: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
    ):
        """Zero-HBM precomputed-norm Pass-1 (normal_exp2_pair + chunk16) + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_certify_precomp_rt_cute(precomp_norm, certified, flags, norm_limit_sq).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )
        h3_dit_attn_cute_rt_kernel(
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
            poly_chunks,
            False,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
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
            False,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=(2 * pass2_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_head_mask_rt_precomp_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        precomp_norm: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
    ):
        """Zero-HBM precomputed-norm head-selective Pass-1 + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_certify_precomp_rt_cute(precomp_norm, certified, flags, norm_limit_sq).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )
        h3_dit_attn_cute_head_mask_rt_kernel(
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
            online_mask_lo,
            online_mask_hi,
            poly_chunks,
            False,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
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
            False,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=(2 * pass2_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )


_compiled: dict[tuple[object, ...], object] = {}


def _split_mask_i32(mask: int) -> tuple[int, int]:
    """Split a 64-bit unsigned head bitmask into two signed 32-bit ints ``(lo, hi)``."""
    masked = int(mask) & 0xFFFFFFFFFFFFFFFF
    lo = masked & 0xFFFFFFFF
    hi = (masked >> 32) & 0xFFFFFFFF
    if lo >= 0x80000000:
        lo -= 0x100000000
    if hi >= 0x80000000:
        hi -= 0x100000000
    return lo, hi


def dit_attn_cute_available(
    device: torch.device | None = None,
    *,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True when the Blackwell SM100/SM103 CuTe-DSL 2-CTA attention kernel can run."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    if capability is None:
        capability = (
            torch.cuda.get_device_capability()
            if device is None
            else torch.cuda.get_device_capability(device)
        )
    return capability in _SUPPORTED_CAPABILITIES and cute_dsl_target_matches(capability)


def _device_pass2_clusters(device: torch.device) -> int:
    """Return the active 2-CTA cluster budget for one Pass-2 wave on ``device``."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, num_sms // 2)


def _compute_weight_shift(kv_len: int) -> int:
    """Return the fixed-anchor softmax exponent shift for ``kv_len`` keys."""
    return (kv_len - 1).bit_length() + 3


def _compute_norm_limit_sq(weight_shift: int | float) -> float:
    """Return the squared Cauchy-Schwarz norm limit bounding shifted scores to [-120, 120]."""
    headroom = _CERT_EXP_BOUND - abs(float(weight_shift))
    if headroom <= 0.0:
        return 0.0
    limit_sq = (headroom / (_CERT_MARGIN * SCALE_LOG2)) ** 2
    assert math.isfinite(limit_sq) and limit_sq > 0.0
    return limit_sq


def _normalize_shd_view(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 32-byte-aligned ``[S, H, 128]`` view of ``[1, S, H, 128]`` and its row stride."""
    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[3] != D:
        raise ValueError(f"Expected [1, S, H, {D}] tensor, got {tuple(tensor.shape)}.")
    seq_len, heads = tensor.shape[1], tensor.shape[2]
    if (
        tensor.stride(3) == 1
        and tensor.stride(2) == D
        and (tensor.stride(1) % D) == 0
        and tensor.stride(1) >= heads * D
        and (tensor.data_ptr() & 31) == 0
    ):
        row_stride = tensor.stride(1)
        return torch.as_strided(tensor, (seq_len, heads, D), (row_stride, D, 1)), row_stride
    contig = tensor.contiguous()
    if (contig.data_ptr() & 31) != 0:
        contig = contig.clone()
    row_stride = heads * D
    return contig.squeeze(0), row_stride


def allocate_workspace(
    device: torch.device, total_clusters: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate per-call flags and head-certification scratch buffers."""
    flags = torch.zeros((2 * total_clusters + 2,), dtype=torch.int32, device=device)
    certified = torch.zeros((heads,), dtype=torch.int32, device=device)
    return flags, certified


class H3DitAttnCuteCache:
    """Reusable grow-only workspace cache for ``dit_attn_cute``."""

    def __init__(self) -> None:
        self.workspaces: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.last_flags: torch.Tensor | None = None
        self.last_certified: torch.Tensor | None = None
        self._self_reset_state: dict[tuple[int, int, int], torch.Tensor] = {}

    def get_workspace(
        self, device: torch.device, total_clusters: int, heads: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stream-isolated scratch views for ``(device, stream, total_clusters, heads)``."""
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        flags_len = 2 * total_clusters + 2
        key = (dev_idx, stream_ptr, heads)
        ws = self.workspaces.get(key)
        if ws is None:
            flags_buf, certified_buf = allocate_workspace(device, total_clusters, heads)
            ws = (flags_buf, certified_buf)
            self.workspaces[key] = ws
        else:
            flags_buf, certified_buf = ws
            if flags_buf.numel() < flags_len:
                flags_buf = torch.zeros((flags_len,), dtype=torch.int32, device=device)
                ws = (flags_buf, certified_buf)
                self.workspaces[key] = ws
        flags = flags_buf[:flags_len]
        self.last_flags = flags
        self.last_certified = certified_buf
        return flags, certified_buf

    def cleanup(self) -> None:
        """Release all cached GPU workspaces and diagnostic views."""
        self.workspaces.clear()
        self.last_flags = None
        self.last_certified = None
        self._self_reset_state.clear()


def h3_dit_attn_cute_cleanup() -> None:
    """Release GPU scratch buffers held by the active ``U1RuntimeState``."""
    from ..runtime_state import get_u1_runtime_state

    state = get_u1_runtime_state()
    if state is not None:
        for cache in list(state.dit_attn_caches.values()):
            cache.cleanup()
        state.dit_attn_caches.clear()


def _get_self_reset_state(
    device: torch.device,
    heads: int,
    workspace_provider: DitAttnWorkspaceProvider | None,
) -> torch.Tensor:
    """Return a dedicated zero-initialized int32[heads] self-reset state buffer."""
    if workspace_provider is None:
        return torch.zeros((heads,), dtype=torch.int32, device=device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    store: dict[tuple[int, int, int], torch.Tensor] | None = getattr(
        workspace_provider, "_self_reset_state", None
    )
    if store is None:
        store = {}
        setattr(workspace_provider, "_self_reset_state", store)
    key = (dev_idx, stream_ptr, heads)
    buf = store.get(key)
    if buf is None:
        buf = torch.zeros((heads,), dtype=torch.int32, device=device)
        store[key] = buf
    return buf


def _get_compiled(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    o_row_stride: int,
    *,
    poly_chunks: int,
    head_selective_online: bool,
):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_precomp = poly_chunks > 0
    self_reset_pass2 = (not use_precomp) and int(heads) >= 2
    key = (
        device_idx,
        capability,
        pass2_budget,
        heads,
        q_row_stride,
        k_row_stride,
        v_row_stride,
        o_row_stride,
        poly_chunks,
        head_selective_online,
        self_reset_pass2,
    )
    code = _compiled.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            flags_len = cute.sym_int()
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=32
            )
            v_f = make_fake_tensor(
                BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=32
            )
            o_f = make_fake_tensor(
                BFloat16, (s_q, heads, D), stride=(o_row_stride, D, 1), assumed_align=32
            )
            flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
            precomp_f = make_fake_tensor(Float32, (2, heads), stride=(heads, 1), assumed_align=4)
            certified_f = make_fake_tensor(Int32, (heads,), stride=(1,), assumed_align=32)
            fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            norm_limit_sq = _compute_norm_limit_sq(19.0)
            if head_selective_online:
                if use_precomp:
                    code = cute.compile(
                        _launch_dit_attn_head_mask_rt_precomp_ws,
                        q_f,
                        k_f,
                        v_f,
                        o_f,
                        flags_f,
                        precomp_f,
                        certified_f,
                        Float32(19.0),
                        Float32(norm_limit_sq),
                        Int32(0),
                        Int32(0),
                        fake_stream,
                        pass2_budget,
                        poly_chunks,
                        options="--enable-tvm-ffi",
                    )
                else:
                    code = cute.compile(
                        _launch_dit_attn_head_mask_rt_ws,
                        q_f,
                        k_f,
                        v_f,
                        o_f,
                        flags_f,
                        certified_f,
                        Float32(19.0),
                        Int32(0),
                        Int32(0),
                        fake_stream,
                        pass2_budget,
                        self_reset_pass2,
                        options="--enable-tvm-ffi",
                    )
            elif use_precomp:
                code = cute.compile(
                    _launch_dit_attn_rt_precomp_ws,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    precomp_f,
                    certified_f,
                    Float32(19.0),
                    Float32(norm_limit_sq),
                    fake_stream,
                    pass2_budget,
                    poly_chunks,
                    options="--enable-tvm-ffi",
                )
            else:
                code = cute.compile(
                    _launch_dit_attn_rt_ws,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    certified_f,
                    Float32(19.0),
                    fake_stream,
                    pass2_budget,
                    self_reset_pass2,
                    options="--enable-tvm-ffi",
                )
            _compiled[key] = code
    return code


@_no_grad()
def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace_provider: DitAttnWorkspaceProvider | None = None,
    poly_chunks: int = 0,
    online_head_mask: int = 0,
    precomputed_head_norm_max: torch.Tensor | None = None,
) -> None:
    """Execute the SM100/SM103 2-CTA CuTe-DSL BF16 attention kernel into ``out``."""
    q_v, q_rs = _normalize_shd_view(q)
    k_v, k_rs = _normalize_shd_view(k)
    v_v, v_rs = _normalize_shd_view(v)
    o_v, o_rs = _normalize_shd_view(out)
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

    n_chunks = int(poly_chunks)
    if n_chunks not in _POLY_CHUNK_MAP:
        raise ValueError(
            f"poly_chunks must be one of {sorted(_POLY_CHUNK_MAP)}, got {poly_chunks!r}."
        )

    precomp_v: torch.Tensor | None = None
    if precomputed_head_norm_max is not None and n_chunks > 0:
        if precomputed_head_norm_max.ndim != 2 or tuple(precomputed_head_norm_max.shape) != (
            2,
            heads,
        ):
            raise ValueError(
                f"precomputed_head_norm_max must have shape (2, {heads}), "
                f"got {tuple(precomputed_head_norm_max.shape)}."
            )
        if precomputed_head_norm_max.dtype != torch.float32:
            raise ValueError(
                f"precomputed_head_norm_max must be float32, got {precomputed_head_norm_max.dtype}."
            )
        if precomputed_head_norm_max.device != q_v.device:
            raise ValueError(
                f"precomputed_head_norm_max must be on {q_v.device}, "
                f"got {precomputed_head_norm_max.device}."
            )
        precomp_v = precomputed_head_norm_max.contiguous()
    else:
        n_chunks = 0

    full_head_mask = (1 << heads) - 1
    eff_mask = int(online_head_mask) & full_head_mask
    head_selective = eff_mask != 0

    group_tiles = (q_len + CLUSTER_M - 1) // CLUSTER_M
    total_clusters = group_tiles * heads
    eff_ws_float = float(_compute_weight_shift(kv_len))
    if workspace_provider is not None:
        flags, certified = workspace_provider.get_workspace(q_v.device, total_clusters, heads)
    else:
        flags, certified = allocate_workspace(q_v.device, total_clusters, heads)

    use_precomp = precomp_v is not None
    self_reset = (not use_precomp) and heads >= 2
    cert_arg = (
        _get_self_reset_state(q_v.device, heads, workspace_provider) if self_reset else certified
    )
    code = _get_compiled(
        q_v.device,
        heads,
        q_rs,
        k_rs,
        v_rs,
        o_rs,
        poly_chunks=n_chunks,
        head_selective_online=head_selective,
    )
    with torch.cuda.device(q_v.device):
        norm_limit_sq = _compute_norm_limit_sq(eff_ws_float)
        if head_selective:
            mask_lo, mask_hi = _split_mask_i32(eff_mask)
            if use_precomp:
                assert precomp_v is not None
                code(
                    q_v,
                    k_v,
                    v_v,
                    o_v,
                    flags,
                    precomp_v,
                    cert_arg,
                    eff_ws_float,
                    float(norm_limit_sq),
                    mask_lo,
                    mask_hi,
                )
            else:
                code(
                    q_v,
                    k_v,
                    v_v,
                    o_v,
                    flags,
                    cert_arg,
                    eff_ws_float,
                    mask_lo,
                    mask_hi,
                )
        elif use_precomp:
            assert precomp_v is not None
            code(
                q_v,
                k_v,
                v_v,
                o_v,
                flags,
                precomp_v,
                cert_arg,
                eff_ws_float,
                float(norm_limit_sq),
            )
        else:
            code(
                q_v,
                k_v,
                v_v,
                o_v,
                flags,
                cert_arg,
                eff_ws_float,
            )
    if o_v.data_ptr() != out.data_ptr():
        out.copy_(o_v.unsqueeze(0))


__all__ = [
    "CLUSTER_M",
    "D",
    "DEFAULT_ONLINE_RESCALE_THRESHOLD",
    "DitAttnWorkspaceProvider",
    "H3DitAttnCuteCache",
    "KV_STAGES",
    "M",
    "N",
    "PAIR_M",
    "SCALE",
    "allocate_workspace",
    "cute_dsl_target_matches",
    "dit_attn_cute_available",
    "h3_dit_attn_cute_cleanup",
    "run",
]
