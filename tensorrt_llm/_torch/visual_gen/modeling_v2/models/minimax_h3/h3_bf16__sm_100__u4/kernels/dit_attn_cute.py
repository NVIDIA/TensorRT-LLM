# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 2-CTA online-SFU attention + direct P2P scatter.

"""SM100 Blackwell single-pass 2-CTA CuTe-DSL online-SFU BF16 DiT attention for MiniMax-H3 U4.

All 50 DiT layers execute one unified exact online-softmax 2-CTA CuTe-DSL engine with zero
per-layer FlashInfer switching and zero Pass-2 retries:
  - ``run_dit_attn_cute``: standard TMA store to ``[1, S_q, H, 128]`` (Chunk 0 and standalone).
  - ``run_dit_attn_cute_static_p2p_scatter``: fused destination-aware 4-peer symmetric-memory P2P
    epilogue scatter (Chunk 1 overlapped with Chunk 0 Copy-Engine DMA).

Both entry points accept independent ``S_q`` and ``S_kv`` (``S_kv >= 256``) so 148-SM/152-SM
split-KV tail paths work across all 50 layers with symbolic sequence lengths.
"""

import math
from typing import Any, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

from ..runtime_state import ensure_u4_runtime_state

M = 128
N = 128
D = 128
KV_STAGES = 4
CLUSTER = (2, 1, 1)
PAIR_M = M * 2
CLUSTER_M = PAIR_M * 2
BLOCK_THREADS = 384
ROW_THREADS = 128
MIN_KV_SEQ_LEN = 256
MAX_SUPPORTED_HEADS = 64
SCALE = 1.0 / math.sqrt(D)
SCALE_LOG2 = SCALE * 1.4426950408889634
WEIGHT_CHUNK = 16
LAZY_RESCALE_LOG2 = 8.0
LAZY_RESCALE_RAW = LAZY_RESCALE_LOG2 / SCALE_LOG2

EVICT_FIRST = 0x12F0000000000000
EVICT_LAST = 0x14F0000000000000

_CUTE_DSL_AVAILABLE = False
cutlass: Any = None
cute: Any = None
dsl_user_op: Any = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float32, Int32, Int64, Uint32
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


_compiled: dict[tuple[Any, ...], Any] = {}
_compiled_p2p: dict[tuple[Any, ...], Any] = {}
_compiled_hybrid: dict[tuple[Any, ...], Any] = {}
_compiled_hybrid_p2p: dict[tuple[Any, ...], Any] = {}
_compiled_certify_prod: dict[int, Any] = {}


def dit_attn_cute_available(device: torch.device | None = None) -> bool:
    """Return True when SM100/SM103 Blackwell CuTe-DSL execution is available."""
    if not (_CUTE_DSL_AVAILABLE and torch.cuda.is_available()):
        return False
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    cap = tuple(torch.cuda.get_device_capability(dev))
    return cap in ((10, 0), (10, 3)) or get_sm_version() in (100, 103)


def _device_index(device: torch.device) -> int:
    return int(device.index) if device.index is not None else int(torch.cuda.current_device())


def _can_use_strided_zero_copy(tensor: torch.Tensor) -> bool:
    return (
        tensor.ndim == 3
        and tensor.shape[2] == D
        and tensor.stride(2) == 1
        and tensor.stride(1) == D
        and tensor.stride(0) >= tensor.shape[1] * D
        and (tensor.stride(0) % 16) == 0
        and (tensor.data_ptr() & 31) == 0
    )


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone()
    return tensor


if _CUTE_DSL_AVAILABLE and cutlass is not None and cute is not None and dsl_user_op is not None:

    def _asm(ret_ty, args, code: str, constraints: str, *, side: bool = False, loc=None, ip=None):
        return llvm.inline_asm(
            ret_ty,
            args,
            code,
            constraints,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, elem_ty, n: int, wrap, *, loc=None, ip=None):
        return [wrap(llvm.extractvalue(elem_ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def _sfu_tmem_after_wait(*, loc=None, ip=None):
        _asm(None, [], "tcgen05.fence::after_thread_sync;", "", side=True, loc=loc, ip=ip)

    @dsl_user_op
    def _sfu_tmem_before_arrive(*, loc=None, ip=None):
        _asm(None, [], "tcgen05.fence::before_thread_sync;", "", side=True, loc=loc, ip=ip)

    @dsl_user_op
    def _sfu_mask_oob_score(val: Float32, col: Int32, limit: Int32, *, loc=None, ip=None):
        f32 = Float32.mlir_type
        out = _asm(
            f32,
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(col).ir_value(loc=loc, ip=ip),
                Int32(limit).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.lt.s32 p, $2, $3;\nselp.f32 $0, $1, 0fFF800000, p;\n}",
            "=f,f,r,r",
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def _sfu_sqrt_f32(val: Float32, *, loc=None, ip=None) -> Float32:
        f32 = Float32.mlir_type
        out = _asm(
            f32,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_shared_v4(addr: Int32, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_global_v4_l2ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_v4_wb(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _sfu_smem_tensor(arena, layout):
        return arena.allocate_tensor(BFloat16, layout.outer, 1024, layout.inner)

    @cute.jit
    def _sfu_upload(
        atom,
        src,
        dst,
        ready,
        leader,
        byte_count: cutlass.Constexpr,
        cache_policy: cutlass.Constexpr,
    ):
        if leader:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
        cute.copy(atom, src, dst, tma_bar_ptr=ready, cache_policy=Int64(cache_policy))

    @cute.jit
    def _sfu_commit_mma(event):
        with cute.arch.elect_one():
            tcgen05.commit(event, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def _sfu_arrive_warp(event):
        _sfu_tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event, 0)

    @cute.jit
    def _sfu_drain_ring(empty, count):
        for offset in cutlass.range_constexpr(KV_STAGES):
            next_tile = count + offset
            if next_tile >= KV_STAGES:
                slot = next_tile % KV_STAGES
                phase = ((next_tile // KV_STAGES) & 1) ^ 1
                cute.arch.mbarrier_wait(empty + slot, phase)

    @cute.jit
    def _sfu_multiply(mma, lhs, rhs, out, accumulate):
        mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
        for depth in cutlass.range_constexpr(cute.size(lhs, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, accumulate if depth == 0 else True)
            cute.gemm(mma, out, lhs[None, None, depth], rhs[None, None, depth], out)

    @cute.jit
    def _drain_smem_to_peers_v4(
        so_base: Int32,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        h: Int32,
        out_tile: Int32,
        s_q: Int32,
        local_tid: Int32,
    ):
        lane_c = local_tid % 16
        row_base = local_tid // 16
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = so_base + row_base * 256 + swiz_c * 16
        row0 = out_tile * M + row_base
        dst_row_bytes = Int64(full_heads) * Int64(D * 2)
        dst_head_off_bytes = Int64(dst_head_offset + h) * Int64(D * 2) + Int64(lane_c * 16)
        p0 = Int64(peer_ptrs[0])
        p1 = Int64(peer_ptrs[1])
        p2 = Int64(peer_ptrs[2])
        p3 = Int64(peer_ptrs[3])
        z = Uint32(0)
        for step in cutlass.range_constexpr(16):
            g_row = row0 + Int32(step * 8)
            if g_row < r4:
                dst_peer = Int32(0)
                dst_base = p0
                peer_start = Int32(0)
                if g_row >= r1:
                    dst_peer = Int32(1)
                    dst_base = p1
                    peer_start = r1
                if g_row >= r2:
                    dst_peer = Int32(2)
                    dst_base = p2
                    peer_start = r2
                if g_row >= r3:
                    dst_peer = Int32(3)
                    dst_base = p3
                    peer_start = r3
                dst_r = g_row - peer_start
                dst_ptr = dst_base + Int64(dst_r) * dst_row_bytes + dst_head_off_bytes
                if g_row < s_q:
                    v4 = ld_shared_v4(smem_ptr + Int32(step * 2048))
                    if dst_peer == me_rank:
                        st_global_v4_wb(dst_ptr, v4)
                    else:
                        st_global_v4_l2ef(dst_ptr, v4)
                else:
                    if dst_peer == me_rank:
                        st_global_v4_wb(dst_ptr, [z, z, z, z])
                    else:
                        st_global_v4_l2ef(dst_ptr, [z, z, z, z])

    @cute.jit
    def _zero_peer_rows_v4(
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        h: Int32,
        out_tile: Int32,
        local_tid: Int32,
    ):
        lane_c = local_tid % 16
        row_base = local_tid // 16
        row0 = out_tile * M + row_base
        dst_row_bytes = Int64(full_heads) * Int64(D * 2)
        dst_head_off_bytes = Int64(dst_head_offset + h) * Int64(D * 2) + Int64(lane_c * 16)
        p0 = Int64(peer_ptrs[0])
        p1 = Int64(peer_ptrs[1])
        p2 = Int64(peer_ptrs[2])
        p3 = Int64(peer_ptrs[3])
        z = Uint32(0)
        for step in cutlass.range_constexpr(16):
            g_row = row0 + Int32(step * 8)
            if g_row < r4:
                dst_peer = Int32(0)
                dst_base = p0
                peer_start = Int32(0)
                if g_row >= r1:
                    dst_peer = Int32(1)
                    dst_base = p1
                    peer_start = r1
                if g_row >= r2:
                    dst_peer = Int32(2)
                    dst_base = p2
                    peer_start = r2
                if g_row >= r3:
                    dst_peer = Int32(3)
                    dst_base = p3
                    peer_start = r3
                dst_r = g_row - peer_start
                dst_ptr = dst_base + Int64(dst_r) * dst_row_bytes + dst_head_off_bytes
                if dst_peer == me_rank:
                    st_global_v4_wb(dst_ptr, [z, z, z, z])
                else:
                    st_global_v4_l2ef(dst_ptr, [z, z, z, z])

    @cute.jit
    def _sfu_update_rows(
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
        stage_cyclic_smem: cutlass.Constexpr,
        so_base,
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

        full_tiles = parts - 1
        for tile in cutlass.range(full_tiles, unroll=1):
            phase = tile & 1
            cute.arch.mbarrier_wait(score_ready, phase)
            _sfu_tmem_after_wait()
            r_score = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score)
            cute.arch.fence_view_async_tmem_load()
            _sfu_arrive_warp(score_free)

            score_row = cute.composition(r_score, cute.make_layout((N,)))
            r_weights = cute.make_rmem_tensor(prob_shape, BFloat16)
            scores_flat = score_row.load()
            tile_max = scores_flat.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
            new_anchor = anchor
            if tile == 0:
                new_anchor = tile_max
            elif (tile_max - anchor) > Float32(LAZY_RESCALE_RAW):
                new_anchor = tile_max
            neg_anchor_scaled = -new_anchor * Float32(SCALE_LOG2)
            weights = cute.math.exp2(
                scores_flat * Float32(SCALE_LOG2) + neg_anchor_scaled, fastmath=True
            )
            cute.composition(r_weights, cute.make_layout((N,))).store(weights.to(BFloat16))
            tile_sum = weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)

            if tile > 0:
                cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                _sfu_tmem_after_wait()
            cute.copy(store_prob, r_weights, dst_probs)

            alpha = Float32(1.0)
            if tile > 0 and new_anchor > anchor:
                alpha = cute.math.exp2((anchor - new_anchor) * Float32(SCALE_LOG2), fastmath=True)
            if cute.arch.vote_any_sync(alpha != 1.0):
                r_out = cute.make_rmem_tensor(out_shape, Float32)
                cute.copy(load_out, src_out, r_out)
                cute.arch.fence_view_async_tmem_load()
                r_out.store(r_out.load() * alpha)
                cute.copy(store_out, r_out, src_out)
            cute.arch.fence_view_async_tmem_store()
            _sfu_arrive_warp(prob_ready)

            total = tile_sum + total * alpha
            anchor = new_anchor

        last_phase = full_tiles & 1
        cute.arch.mbarrier_wait(score_ready, last_phase)
        _sfu_tmem_after_wait()
        r_score_last = cute.make_rmem_tensor(score_shape, Float32)
        cute.copy(load_score, src_scores, r_score_last)
        cute.arch.fence_view_async_tmem_load()
        _sfu_arrive_warp(score_free)

        score_row_last = cute.composition(r_score_last, cute.make_layout((N,)))
        if last_cols < N:
            chunk_layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
            score_chunks_last = cute.composition(score_row_last, chunk_layout)
            for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
                vals = score_chunks_last[None, chunk].load()
                masked = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
                for c in cutlass.range_constexpr(WEIGHT_CHUNK):
                    masked[c] = _sfu_mask_oob_score(
                        vals[c], Int32(chunk * WEIGHT_CHUNK + c), last_cols
                    )
                score_chunks_last[None, chunk].store(masked.load())

        r_weights_last = cute.make_rmem_tensor(prob_shape, BFloat16)
        scores_last = score_row_last.load()
        tile_max_last = scores_last.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
        new_anchor_last = anchor
        if (tile_max_last - anchor) > Float32(LAZY_RESCALE_RAW):
            new_anchor_last = tile_max_last
        neg_anchor_last = -new_anchor_last * Float32(SCALE_LOG2)
        weights_last = cute.math.exp2(
            scores_last * Float32(SCALE_LOG2) + neg_anchor_last, fastmath=True
        )
        cute.composition(r_weights_last, cute.make_layout((N,))).store(weights_last.to(BFloat16))
        tile_sum_last = weights_last.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)

        cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
        _sfu_tmem_after_wait()
        cute.copy(store_prob, r_weights_last, dst_probs)

        alpha_last = Float32(1.0)
        if new_anchor_last > anchor:
            alpha_last = cute.math.exp2(
                (anchor - new_anchor_last) * Float32(SCALE_LOG2), fastmath=True
            )
        if cute.arch.vote_any_sync(alpha_last != 1.0):
            r_out_last = cute.make_rmem_tensor(out_shape, Float32)
            cute.copy(load_out, src_out, r_out_last)
            cute.arch.fence_view_async_tmem_load()
            r_out_last.store(r_out_last.load() * alpha_last)
            cute.copy(store_out, r_out_last, src_out)
        cute.arch.fence_view_async_tmem_store()
        _sfu_arrive_warp(prob_ready)

        total = tile_sum_last + total * alpha_last

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        _sfu_tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        values = cute.composition(final, cute.make_layout((D,))).load()
        if cutlass.const_expr(stage_cyclic_smem):
            scaled = cute.make_rmem_tensor((D,), Float32)
            scaled.store(values * cute.arch.rcp_approx(total))
            row_swiz = tid % 8
            row_smem = so_base + tid * 256
            for chunk16 in cutlass.range_constexpr(16):
                swiz_c = (chunk16 + row_swiz) % 16
                v4 = [
                    pack_bf16x2(scaled[8 * chunk16 + 2 * k], scaled[8 * chunk16 + 2 * k + 1])
                    for k in range(4)
                ]
                st_shared_v4(row_smem + swiz_c * 16, v4)
        else:
            bf = cute.make_rmem_tensor((D,), BFloat16)
            bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
            cute.autovec_copy(bf, epilogue[tid, None])
            cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def _fixed_update_rows(
        tid,
        parts,
        last_cols,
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
        head_shift: Float32,
        stage_cyclic_smem: cutlass.Constexpr,
        so_base,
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
        total = Float32(0)
        neg_shift = -head_shift

        full_tiles = parts - 1
        for tile in cutlass.range(full_tiles, unroll=1):
            phase = tile & 1
            cute.arch.mbarrier_wait(score_ready, phase)
            _sfu_tmem_after_wait()
            r_score = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score)
            cute.arch.fence_view_async_tmem_load()
            _sfu_arrive_warp(score_free)

            score_row = cute.composition(r_score, cute.make_layout((N,)))
            r_weights = cute.make_rmem_tensor(prob_shape, BFloat16)
            weights = cute.math.exp2(
                score_row.load() * Float32(SCALE_LOG2) + neg_shift, fastmath=True
            )
            cute.composition(r_weights, cute.make_layout((N,))).store(weights.to(BFloat16))
            tile_sum = weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)

            if tile > 0:
                cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                _sfu_tmem_after_wait()
            cute.copy(store_prob, r_weights, dst_probs)
            cute.arch.fence_view_async_tmem_store()
            _sfu_arrive_warp(prob_ready)
            total += tile_sum

        last_phase = full_tiles & 1
        cute.arch.mbarrier_wait(score_ready, last_phase)
        _sfu_tmem_after_wait()
        r_score_last = cute.make_rmem_tensor(score_shape, Float32)
        cute.copy(load_score, src_scores, r_score_last)
        cute.arch.fence_view_async_tmem_load()
        _sfu_arrive_warp(score_free)

        score_row_last = cute.composition(r_score_last, cute.make_layout((N,)))
        if last_cols < N:
            chunk_layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
            score_chunks_last = cute.composition(score_row_last, chunk_layout)
            for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
                vals = score_chunks_last[None, chunk].load()
                masked = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
                for c in cutlass.range_constexpr(WEIGHT_CHUNK):
                    masked[c] = _sfu_mask_oob_score(
                        vals[c], Int32(chunk * WEIGHT_CHUNK + c), last_cols
                    )
                score_chunks_last[None, chunk].store(masked.load())

        r_weights_last = cute.make_rmem_tensor(prob_shape, BFloat16)
        weights_last = cute.math.exp2(
            score_row_last.load() * Float32(SCALE_LOG2) + neg_shift, fastmath=True
        )
        cute.composition(r_weights_last, cute.make_layout((N,))).store(weights_last.to(BFloat16))
        tile_sum_last = weights_last.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)

        cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
        _sfu_tmem_after_wait()
        cute.copy(store_prob, r_weights_last, dst_probs)
        cute.arch.fence_view_async_tmem_store()
        _sfu_arrive_warp(prob_ready)
        total += tile_sum_last

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        _sfu_tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        values = cute.composition(final, cute.make_layout((D,))).load()
        if cutlass.const_expr(stage_cyclic_smem):
            scaled = cute.make_rmem_tensor((D,), Float32)
            scaled.store(values * cute.arch.rcp_approx(total))
            row_swiz = tid % 8
            row_smem = so_base + tid * 256
            for chunk16 in cutlass.range_constexpr(16):
                swiz_c = (chunk16 + row_swiz) % 16
                v4 = [
                    pack_bf16x2(scaled[8 * chunk16 + 2 * k], scaled[8 * chunk16 + 2 * k + 1])
                    for k in range(4)
                ]
                st_shared_v4(row_smem + swiz_c * 16, v4)
        else:
            bf = cute.make_rmem_tensor((D,), BFloat16)
            bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
            cute.autovec_copy(bf, epilogue[tid, None])
            cute.arch.fence_proxy("async.shared", space="cta")

    @cute.kernel
    def h3_dit_attn_certify_heads_producer_cute(
        prod_partials: cute.Tensor,
        cert0: cute.Tensor,
        shift0: cute.Tensor,
        cert1: cute.Tensor,
        shift1: cute.Tensor,
        kv_len: Int32,
        m_tiles0: Int32,
        m_tiles1: Int32,
        m_tiles2: Int32,
        m_tiles3: Int32,
    ):
        head, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h0 = Int32(cert0.shape[0])
        q_max = Float32(0.0)
        k_max = Float32(0.0)
        for i in cutlass.range(tid, m_tiles0, 32, unroll=1):
            vq = prod_partials[head, 0, 0, i]
            vk = prod_partials[head, 1, 0, i]
            if not (vq < Float32.inf) or vq < Float32(0.0):
                vq = Float32.inf
            if not (vk < Float32.inf) or vk < Float32(0.0):
                vk = Float32.inf
            q_max = cute.arch.fmax(q_max, vq)
            k_max = cute.arch.fmax(k_max, vk)
        for i in cutlass.range(tid, m_tiles1, 32, unroll=1):
            vq = prod_partials[head, 0, 1, i]
            vk = prod_partials[head, 1, 1, i]
            if not (vq < Float32.inf) or vq < Float32(0.0):
                vq = Float32.inf
            if not (vk < Float32.inf) or vk < Float32(0.0):
                vk = Float32.inf
            q_max = cute.arch.fmax(q_max, vq)
            k_max = cute.arch.fmax(k_max, vk)
        for i in cutlass.range(tid, m_tiles2, 32, unroll=1):
            vq = prod_partials[head, 0, 2, i]
            vk = prod_partials[head, 1, 2, i]
            if not (vq < Float32.inf) or vq < Float32(0.0):
                vq = Float32.inf
            if not (vk < Float32.inf) or vk < Float32(0.0):
                vk = Float32.inf
            q_max = cute.arch.fmax(q_max, vq)
            k_max = cute.arch.fmax(k_max, vk)
        for i in cutlass.range(tid, m_tiles3, 32, unroll=1):
            vq = prod_partials[head, 0, 3, i]
            vk = prod_partials[head, 1, 3, i]
            if not (vq < Float32.inf) or vq < Float32(0.0):
                vq = Float32.inf
            if not (vk < Float32.inf) or vk < Float32(0.0):
                vk = Float32.inf
            q_max = cute.arch.fmax(q_max, vq)
            k_max = cute.arch.fmax(k_max, vk)
        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        if tid == 0:
            x = kv_len - Int32(1)
            base_f = Float32(3.0)
            for bit in cutlass.range_constexpr(31):
                if x >= Int32(1 << bit):
                    base_f = Float32(float(bit + 4))
            b_h = _sfu_sqrt_f32(q_max + Float32(1.0)) * _sfu_sqrt_f32(k_max + Float32(1.0))
            e_max = b_h * Float32(SCALE_LOG2)
            max_f = base_f + Float32(42.0)
            desired = e_max - Float32(46.0)
            shift = cute.arch.fmax(base_f, desired)
            shift = cute.arch.fmin(shift, max_f)
            if not (b_h < Float32.inf):
                shift = base_f
            is_cert = Int32(
                (b_h < Float32.inf) & (Float32(1.125) * e_max + shift <= Float32(120.0))
            )
            if head < h0:
                cert0[head] = is_cert
                shift0[head] = shift
            else:
                cert1[head - h0] = is_cert
                shift1[head - h0] = shift

    @cute.jit
    def _producer_warps(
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
        warp,
        leader,
        s_q,
        n_tiles,
        q_tile0,
        q_tile1,
        has_q1,
        out_tile0,
        out_tile1,
        h,
        p2p_scatter: cutlass.Constexpr,
    ):
        cute.arch.setmaxregister_decrease(40)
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
            _sfu_upload(
                tq.atom, gq0_tma, sq_tma[None, 0], q_ready, leader, PAIR_M * D * 2, EVICT_FIRST
            )
            _sfu_upload(
                tk.atom, gk_tma[None, 0], sk_tma[None, 0], k_ready, leader, N * D * 2, EVICT_LAST
            )
            if has_q1:
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, h))
                _, gq1_tma = cpasync.tma_partition(
                    tq.atom,
                    0,
                    single,
                    cute.group_modes(sq, 0, 3),
                    cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                )
                _sfu_upload(
                    tq.atom,
                    gq1_tma,
                    sq_tma[None, 1],
                    q_ready + 1,
                    leader,
                    PAIR_M * D * 2,
                    EVICT_FIRST,
                )
            for tile in cutlass.range(1, n_tiles, unroll=1):
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                _sfu_upload(
                    tk.atom,
                    gk_tma[None, tile],
                    sk_tma[None, slot],
                    k_ready + slot,
                    leader,
                    N * D * 2,
                    EVICT_LAST,
                )
            _sfu_drain_ring(k_empty, n_tiles)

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
                _sfu_upload(
                    tv.atom,
                    gv_tma[None, tile],
                    sv_tma[None, slot],
                    v_ready + slot,
                    leader,
                    N * D * 2,
                    EVICT_LAST,
                )
            _sfu_drain_ring(v_empty, n_tiles)

            if cutlass.const_expr(not p2p_scatter):
                NamedBarrier(1, 288).arrive_and_wait()
                if out_tile0 * M < s_q:
                    go0 = cute.local_tile(to.tma_tensor, (M, D), (out_tile0, 0, h))
                    so0_tma, go0_tma = cpasync.tma_partition(
                        to.atom,
                        0,
                        single,
                        cute.group_modes(so0, 0, 2),
                        cute.group_modes(go0, 0, 2),
                    )
                    cute.copy(to.atom, so0_tma, go0_tma, cache_policy=Int64(EVICT_FIRST))
                if out_tile1 * M < s_q:
                    go1 = cute.local_tile(to.tma_tensor, (M, D), (out_tile1, 0, h))
                    so1_tma, go1_tma = cpasync.tma_partition(
                        to.atom,
                        0,
                        single,
                        cute.group_modes(so1, 0, 2),
                        cute.group_modes(go1, 0, 2),
                    )
                    cute.copy(to.atom, so1_tma, go1_tma, cache_policy=Int64(EVICT_FIRST))
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)

        elif warp == 8 and leader:
            aq = qk_thr.make_fragment_A(sq)
            bk = qk_thr.make_fragment_B(sk)
            q0 = aq[None, None, None, 0]
            q1 = aq[None, None, None, 1]
            cute.arch.mbarrier_wait(q_ready, 0)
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
                    _sfu_tmem_after_wait()
                _sfu_multiply(qk, q0, ki, score, False)
                _sfu_commit_mma(score_ready)
                if has_q1:
                    if tile == 0:
                        cute.arch.mbarrier_wait(q_ready + 1, 0)
                    cute.arch.mbarrier_wait(score_free, phase)
                    _sfu_tmem_after_wait()
                    _sfu_multiply(qk, q1, ki, score, False)
                    _sfu_commit_mma(score_ready + 1)
                _sfu_commit_mma(k_empty + slot)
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
                _sfu_tmem_after_wait()
                _sfu_multiply(pv, prob0, vi, out0, tile > 0)
                _sfu_commit_mma(out_ready)
                if has_q1:
                    cute.arch.mbarrier_wait(prob_ready + 1, phase)
                    _sfu_tmem_after_wait()
                    _sfu_multiply(pv, prob1, vi, out1, tile > 0)
                    _sfu_commit_mma(out_ready + 1)
                _sfu_commit_mma(v_empty + slot)

    @cute.kernel
    def h3_dit_attn_online_sfu_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        q_len: Int32,
        kv_len: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = bx // 2
        peer = bx % 2
        leader = peer == 0
        h = by
        n_tiles = (kv_len + (N - 1)) // N

        if warp == 10:
            cpasync.prefetch_descriptor(tq.atom)
            cpasync.prefetch_descriptor(tk.atom)
        elif warp == 11:
            cpasync.prefetch_descriptor(tv.atom)
            cpasync.prefetch_descriptor(to.atom)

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

        sq = _sfu_smem_tensor(arena, tq.smem_layout)
        sk = _sfu_smem_tensor(arena, tk.smem_layout)
        sv = _sfu_smem_tensor(arena, tv.smem_layout)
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

        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < q_len
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp >= 8:
            _producer_warps(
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
                warp,
                leader,
                q_len,
                n_tiles,
                q_tile0,
                q_tile1,
                has_q1,
                out_tile0,
                out_tile1,
                h,
                False,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = kv_len - (n_tiles - 1) * N
            if warp < 4:
                _sfu_update_rows(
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
                    False,
                    Int32(0),
                )
            elif has_q1:
                _sfu_update_rows(
                    tid - ROW_THREADS,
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
                    False,
                    Int32(0),
                )
            NamedBarrier(1, 288).arrive()

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_online_sfu_p2p_scatter_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        q_len: Int32,
        kv_len: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = bx // 2
        peer = bx % 2
        leader = peer == 0
        h = by
        n_tiles = (kv_len + (N - 1)) // N

        if warp == 10:
            cpasync.prefetch_descriptor(tq.atom)
            cpasync.prefetch_descriptor(tk.atom)
        elif warp == 11:
            cpasync.prefetch_descriptor(tv.atom)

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

        sq = _sfu_smem_tensor(arena, tq.smem_layout)
        sk = _sfu_smem_tensor(arena, tk.smem_layout)
        sv = _sfu_smem_tensor(arena, tv.smem_layout)
        so0_base = Int32(sq.iterator.toint())  # pyrefly: ignore[missing-attribute]
        so1_base = Int32(
            sq[None, None, None, 1].iterator.toint()  # pyrefly: ignore[missing-attribute]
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

        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < q_len
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp >= 8:
            _producer_warps(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                None,
                sq,
                sk,
                sv,
                None,
                None,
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
                warp,
                leader,
                q_len,
                n_tiles,
                q_tile0,
                q_tile1,
                has_q1,
                out_tile0,
                out_tile1,
                h,
                True,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = kv_len - (n_tiles - 1) * N
            if warp < 4:
                _sfu_update_rows(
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
                    None,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    True,
                    so0_base,
                )
                NamedBarrier(4, 128).arrive_and_wait()
                if out_tile0 * M < r4:
                    _drain_smem_to_peers_v4(
                        so0_base,
                        peer_ptrs,
                        r1,
                        r2,
                        r3,
                        r4,
                        me_rank,
                        dst_head_offset,
                        full_heads,
                        h,
                        out_tile0,
                        q_len,
                        tid,
                    )
            elif has_q1:
                local_tid = tid - ROW_THREADS
                _sfu_update_rows(
                    local_tid,
                    n_tiles,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob1,
                    out1,
                    None,
                    score_ready + 1,
                    score_free + 1,
                    prob_ready + 1,
                    out_ready + 1,
                    True,
                    so1_base,
                )
                NamedBarrier(5, 128).arrive_and_wait()
                if out_tile1 * M < r4:
                    _drain_smem_to_peers_v4(
                        so1_base,
                        peer_ptrs,
                        r1,
                        r2,
                        r3,
                        r4,
                        me_rank,
                        dst_head_offset,
                        full_heads,
                        h,
                        out_tile1,
                        q_len,
                        local_tid,
                    )
            elif out_tile1 * M < r4:
                _zero_peer_rows_v4(
                    peer_ptrs,
                    r1,
                    r2,
                    r3,
                    r4,
                    me_rank,
                    dst_head_offset,
                    full_heads,
                    h,
                    out_tile1,
                    tid - ROW_THREADS,
                )
            cute.arch.fence_proxy("async.shared", space="cta")

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def _launch_online_sfu(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        stream,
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

        q_len = q.shape[0]
        kv_len = k.shape[0]
        heads = q.shape[1]
        group_tiles = (q_len + (CLUSTER_M - 1)) // CLUSTER_M
        grid = (2 * group_tiles, heads, 1)

        h3_dit_attn_online_sfu_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            q_len,
            kv_len,
        ).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_online_sfu_p2p_scatter(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        stream,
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
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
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

        q_len = q.shape[0]
        kv_len = k.shape[0]
        heads = q.shape[1]
        group_tiles = (q_len + (CLUSTER_M - 1)) // CLUSTER_M
        grid = (2 * group_tiles, heads, 1)

        h3_dit_attn_online_sfu_p2p_scatter_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            q_len,
            kv_len,
        ).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def h3_dit_attn_hybrid_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        q_len: Int32,
        kv_len: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = bx // 2
        peer = bx % 2
        leader = peer == 0
        h = by
        n_tiles = (kv_len + (N - 1)) // N

        if warp == 10:
            cpasync.prefetch_descriptor(tq.atom)
            cpasync.prefetch_descriptor(tk.atom)
        elif warp == 11:
            cpasync.prefetch_descriptor(tv.atom)
            cpasync.prefetch_descriptor(to.atom)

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

        sq = _sfu_smem_tensor(arena, tq.smem_layout)
        sk = _sfu_smem_tensor(arena, tk.smem_layout)
        sv = _sfu_smem_tensor(arena, tv.smem_layout)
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

        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < q_len
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp >= 8:
            _producer_warps(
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
                warp,
                leader,
                q_len,
                n_tiles,
                q_tile0,
                q_tile1,
                has_q1,
                out_tile0,
                out_tile1,
                h,
                False,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = kv_len - (n_tiles - 1) * N
            is_cert = certified[h] != Int32(0)
            head_shift = head_shifts[h]
            if warp < 4:
                if is_cert:
                    _fixed_update_rows(
                        tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        score,
                        prob0,
                        out0,
                        so0,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        head_shift,
                        False,
                        Int32(0),
                    )
                else:
                    _sfu_update_rows(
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
                        False,
                        Int32(0),
                    )
            elif has_q1:
                if is_cert:
                    _fixed_update_rows(
                        tid - ROW_THREADS,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        score,
                        prob1,
                        out1,
                        so1,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                        head_shift,
                        False,
                        Int32(0),
                    )
                else:
                    _sfu_update_rows(
                        tid - ROW_THREADS,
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
                        False,
                        Int32(0),
                    )
            NamedBarrier(1, 288).arrive()

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_hybrid_p2p_scatter_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        q_len: Int32,
        kv_len: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = bx // 2
        peer = bx % 2
        leader = peer == 0
        h = by
        n_tiles = (kv_len + (N - 1)) // N

        if warp == 10:
            cpasync.prefetch_descriptor(tq.atom)
            cpasync.prefetch_descriptor(tk.atom)
        elif warp == 11:
            cpasync.prefetch_descriptor(tv.atom)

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

        sq = _sfu_smem_tensor(arena, tq.smem_layout)
        sk = _sfu_smem_tensor(arena, tk.smem_layout)
        sv = _sfu_smem_tensor(arena, tv.smem_layout)
        so0_base = Int32(sq.iterator.toint())
        so1_base = Int32(sq[None, None, None, 1].iterator.toint())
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

        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < q_len
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp >= 8:
            _producer_warps(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                None,
                sq,
                sk,
                sv,
                None,
                None,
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
                warp,
                leader,
                q_len,
                n_tiles,
                q_tile0,
                q_tile1,
                has_q1,
                out_tile0,
                out_tile1,
                h,
                True,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = kv_len - (n_tiles - 1) * N
            is_cert = certified[h] != Int32(0)
            head_shift = head_shifts[h]
            if warp < 4:
                if is_cert:
                    _fixed_update_rows(
                        tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        score,
                        prob0,
                        out0,
                        None,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        head_shift,
                        True,
                        so0_base,
                    )
                else:
                    _sfu_update_rows(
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
                        None,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        True,
                        so0_base,
                    )
                NamedBarrier(4, 128).arrive_and_wait()
                if out_tile0 * M < r4:
                    _drain_smem_to_peers_v4(
                        so0_base,
                        peer_ptrs,
                        r1,
                        r2,
                        r3,
                        r4,
                        me_rank,
                        dst_head_offset,
                        full_heads,
                        h,
                        out_tile0,
                        q_len,
                        tid,
                    )
            elif has_q1:
                local_tid = tid - ROW_THREADS
                if is_cert:
                    _fixed_update_rows(
                        local_tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        score,
                        prob1,
                        out1,
                        None,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                        head_shift,
                        True,
                        so1_base,
                    )
                else:
                    _sfu_update_rows(
                        local_tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob1,
                        out1,
                        None,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                        True,
                        so1_base,
                    )
                NamedBarrier(5, 128).arrive_and_wait()
                if out_tile1 * M < r4:
                    _drain_smem_to_peers_v4(
                        so1_base,
                        peer_ptrs,
                        r1,
                        r2,
                        r3,
                        r4,
                        me_rank,
                        dst_head_offset,
                        full_heads,
                        h,
                        out_tile1,
                        q_len,
                        local_tid,
                    )
            elif out_tile1 * M < r4:
                _zero_peer_rows_v4(
                    peer_ptrs,
                    r1,
                    r2,
                    r3,
                    r4,
                    me_rank,
                    dst_head_offset,
                    full_heads,
                    h,
                    out_tile1,
                    tid - ROW_THREADS,
                )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def _launch_certify_producer(
        prod_partials: cute.Tensor,
        cert0: cute.Tensor,
        shift0: cute.Tensor,
        cert1: cute.Tensor,
        shift1: cute.Tensor,
        kv_len: Int32,
        m_tiles0: Int32,
        m_tiles1: Int32,
        m_tiles2: Int32,
        m_tiles3: Int32,
        stream,
    ):
        total_heads = cert0.shape[0] + cert1.shape[0]
        h3_dit_attn_certify_heads_producer_cute(
            prod_partials,
            cert0,
            shift0,
            cert1,
            shift1,
            kv_len,
            m_tiles0,
            m_tiles1,
            m_tiles2,
            m_tiles3,
        ).launch(grid=(total_heads, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _launch_hybrid(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        stream,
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

        q_len = q.shape[0]
        kv_len = k.shape[0]
        heads = q.shape[1]
        group_tiles = (q_len + (CLUSTER_M - 1)) // CLUSTER_M
        grid = (2 * group_tiles, heads, 1)

        h3_dit_attn_hybrid_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            certified,
            head_shifts,
            q_len,
            kv_len,
        ).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_hybrid_p2p_scatter(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        stream,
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
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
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

        q_len = q.shape[0]
        kv_len = k.shape[0]
        heads = q.shape[1]
        group_tiles = (q_len + (CLUSTER_M - 1)) // CLUSTER_M
        grid = (2 * group_tiles, heads, 1)

        h3_dit_attn_hybrid_p2p_scatter_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            certified,
            head_shifts,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            q_len,
            kv_len,
        ).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )


def _get_compiled(
    device: torch.device,
    heads: int,
    qkv_row_stride: Optional[int] = None,
    out_row_stride: Optional[int] = None,
):
    device_idx = _device_index(device)
    h = int(heads)
    rs_in = int(qkv_row_stride) if qkv_row_stride is not None else h * D
    rs_out = int(out_row_stride) if out_row_stride is not None else rs_in
    key = (device_idx, h, rs_in, rs_out)
    code = _compiled.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            q_sym = cute.sym_int()
            kv_sym = cute.sym_int()
            q_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            k_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            v_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            o_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_out, D, 1), assumed_align=32)
            code = cute.compile(
                _launch_online_sfu,
                q_f,
                k_f,
                v_f,
                o_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
    return code


def _get_compiled_p2p(
    device: torch.device,
    heads: int,
    qkv_row_stride: Optional[int] = None,
):
    device_idx = _device_index(device)
    h = int(heads)
    rs_in = int(qkv_row_stride) if qkv_row_stride is not None else h * D
    key = (device_idx, h, rs_in)
    code = _compiled_p2p.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            q_sym = cute.sym_int()
            kv_sym = cute.sym_int()
            q_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            k_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            v_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            ptrs_f = make_fake_tensor(Int64, (4,), stride=(1,), assumed_align=16)
            code = cute.compile(
                _launch_online_sfu_p2p_scatter,
                q_f,
                k_f,
                v_f,
                ptrs_f,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(56),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_p2p[key] = code
    return code


def _get_compiled_certify_prod(device: torch.device):
    device_idx = _device_index(device)
    code = _compiled_certify_prod.get(device_idx)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            h_tot = cute.sym_int()
            h0_sym = cute.sym_int()
            h1_sym = cute.sym_int()
            mt_sym = cute.sym_int()
            s0 = cute.sym_int()
            s1 = cute.sym_int()
            s2 = cute.sym_int()
            p_f = make_fake_tensor(
                Float32, (h_tot, 2, 4, mt_sym), stride=(s0, s1, s2, 1), assumed_align=4
            )
            c0_f = make_fake_tensor(Int32, (h0_sym,), stride=(1,), assumed_align=4)
            sh0_f = make_fake_tensor(Float32, (h0_sym,), stride=(1,), assumed_align=4)
            c1_f = make_fake_tensor(Int32, (h1_sym,), stride=(1,), assumed_align=4)
            sh1_f = make_fake_tensor(Float32, (h1_sym,), stride=(1,), assumed_align=4)
            code = cute.compile(
                _launch_certify_producer,
                p_f,
                c0_f,
                sh0_f,
                c1_f,
                sh1_f,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_certify_prod[device_idx] = code
    return code


def _get_compiled_hybrid(
    device: torch.device,
    heads: int,
    qkv_row_stride: Optional[int] = None,
    out_row_stride: Optional[int] = None,
):
    device_idx = _device_index(device)
    h = int(heads)
    rs_in = int(qkv_row_stride) if qkv_row_stride is not None else h * D
    rs_out = int(out_row_stride) if out_row_stride is not None else rs_in
    key = (device_idx, h, rs_in, rs_out)
    code = _compiled_hybrid.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            q_sym = cute.sym_int()
            kv_sym = cute.sym_int()
            q_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            k_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            v_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            o_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_out, D, 1), assumed_align=32)
            c_f = make_fake_tensor(Int32, (h,), stride=(1,), assumed_align=4)
            s_f = make_fake_tensor(Float32, (h,), stride=(1,), assumed_align=4)
            code = cute.compile(
                _launch_hybrid,
                q_f,
                k_f,
                v_f,
                o_f,
                c_f,
                s_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_hybrid[key] = code
    return code


def _get_compiled_hybrid_p2p(
    device: torch.device,
    heads: int,
    qkv_row_stride: Optional[int] = None,
):
    device_idx = _device_index(device)
    h = int(heads)
    rs_in = int(qkv_row_stride) if qkv_row_stride is not None else h * D
    key = (device_idx, h, rs_in)
    code = _compiled_hybrid_p2p.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            q_sym = cute.sym_int()
            kv_sym = cute.sym_int()
            q_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            k_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            v_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            c_f = make_fake_tensor(Int32, (h,), stride=(1,), assumed_align=4)
            s_f = make_fake_tensor(Float32, (h,), stride=(1,), assumed_align=4)
            ptrs_f = make_fake_tensor(Int64, (4,), stride=(1,), assumed_align=16)
            code = cute.compile(
                _launch_hybrid_p2p_scatter,
                q_f,
                k_f,
                v_f,
                c_f,
                s_f,
                ptrs_f,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(56),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_hybrid_p2p[key] = code
    return code


def _get_cert_meta_buffers(
    device: torch.device, h0: int, h1: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    state = ensure_u4_runtime_state()
    key = f"dit_attn_cert_meta:{_device_index(device)}:{h0}:{h1}"
    bufs = state.workspaces.get(key)
    if bufs is None:
        bufs = (
            torch.empty((h0,), dtype=torch.int32, device=device),
            torch.empty((h0,), dtype=torch.float32, device=device),
            torch.empty((h1,), dtype=torch.int32, device=device),
            torch.empty((h1,), dtype=torch.float32, device=device),
        )
        state.workspaces[key] = bufs
    return bufs


@torch.no_grad()
def certify_dit_attn_split_chunks_from_producer(
    prod_partials: torch.Tensor,
    kv_len: int,
    h0: int,
    h1: int,
    rank_m_tiles: tuple[int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Certify Chunk-0 and Chunk-1 heads from producer-emitted per-rank M-tile norm maxima."""
    cert0, shift0, cert1, shift1 = _get_cert_meta_buffers(prod_partials.device, int(h0), int(h1))
    code = _get_compiled_certify_prod(prod_partials.device)
    with torch.cuda.device(prod_partials.device):
        code(
            prod_partials,
            cert0,
            shift0,
            cert1,
            shift1,
            int(kv_len),
            int(rank_m_tiles[0]),
            int(rank_m_tiles[1]),
            int(rank_m_tiles[2]),
            int(rank_m_tiles[3]),
        )
    return cert0, shift0, cert1, shift1


def can_use_dit_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
) -> bool:
    """Return True when SM100/SM103 2-CTA CuTe-DSL online-SFU attention is eligible."""
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        return False
    if q.shape[3] != D or k.shape[3] != D or v.shape[3] != D:
        return False
    if k.shape[1] != v.shape[1] or k.shape[2] != q.shape[2] or v.shape[2] != q.shape[2]:
        return False
    if q.shape[1] < 1 or k.shape[1] < MIN_KV_SEQ_LEN:
        return False
    if not (1 <= int(q.shape[2]) <= MAX_SUPPORTED_HEADS):
        return False
    if abs(float(scale) - SCALE) > 1e-6:
        return False
    return dit_attn_cute_available(q.device)


def can_use_dit_attn_direct_p2p_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
    *,
    layer_idx: int = -1,
    head_offset: int = 0,
    world_size: int = 4,
    force_static: bool = False,
) -> bool:
    """Return True when single-pass online-SFU 2-CTA attention can scatter directly to 4 peers."""
    del layer_idx, head_offset, force_static
    return int(world_size) == 4 and can_use_dit_attn_cute(q, k, v, scale)


@torch.no_grad()
def run_dit_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
    *,
    out: torch.Tensor | None = None,
    layer_idx: int = -1,
    head_offset: int = 0,
    certified: torch.Tensor | None = None,
    head_shifts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run unified single-pass SM100 2-CTA CuTe-DSL BF16 attention on ``[1, S, H, 128]``."""
    del scale, layer_idx, head_offset
    if out is None:
        out = q.new_empty(q.shape)
    q0, k0, v0, o0 = q[0], k[0], v[0], out[0]
    heads = int(q0.shape[1])
    use_hybrid = certified is not None and head_shifts is not None
    if (
        _can_use_strided_zero_copy(q0)
        and _can_use_strided_zero_copy(k0)
        and _can_use_strided_zero_copy(v0)
        and _can_use_strided_zero_copy(o0)
        and q0.stride(0) == k0.stride(0) == v0.stride(0)
    ):
        if use_hybrid:
            code = _get_compiled_hybrid(
                q.device, heads, qkv_row_stride=int(q0.stride(0)), out_row_stride=int(o0.stride(0))
            )
            with torch.cuda.device(q.device):
                code(q0, k0, v0, o0, certified, head_shifts)
        else:
            code = _get_compiled(
                q.device, heads, qkv_row_stride=int(q0.stride(0)), out_row_stride=int(o0.stride(0))
            )
            with torch.cuda.device(q.device):
                code(q0, k0, v0, o0)
        return out

    q_c = _ensure_aligned_32(q0)
    k_c = _ensure_aligned_32(k0)
    v_c = _ensure_aligned_32(v0)
    need_copy_back = (not o0.is_contiguous()) or ((o0.data_ptr() & 31) != 0)
    o_c = torch.empty_like(q_c) if need_copy_back else o0
    if use_hybrid:
        code = _get_compiled_hybrid(q.device, heads)
        with torch.cuda.device(q.device):
            code(q_c, k_c, v_c, o_c, certified, head_shifts)
    else:
        code = _get_compiled(q.device, heads)
        with torch.cuda.device(q.device):
            code(q_c, k_c, v_c, o_c)
    if need_copy_back:
        o0.copy_(o_c)
    return out


@torch.no_grad()
def run_dit_attn_cute_static_p2p_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    peer_ptrs: torch.Tensor,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    me_rank: int,
    dst_head_offset: int,
    full_heads: int,
    scale: float = SCALE,
    *,
    layer_idx: int = -1,
    certified: torch.Tensor | None = None,
    head_shifts: torch.Tensor | None = None,
) -> None:
    """Run single-pass 2-CTA attention scattering BF16 outputs directly to 4 peers."""
    del scale, layer_idx
    if peer_ptrs.dtype != torch.int64 or peer_ptrs.ndim != 1 or peer_ptrs.shape[0] != 4:
        raise ValueError(
            f"peer_ptrs must be int64[4] on CUDA, got {peer_ptrs.dtype}{tuple(peer_ptrs.shape)}."
        )
    if not peer_ptrs.is_cuda:
        raise ValueError("peer_ptrs must be a CUDA tensor.")
    q0, k0, v0 = q[0], k[0], v[0]
    heads = int(q0.shape[1])
    use_hybrid = certified is not None and head_shifts is not None
    if (
        _can_use_strided_zero_copy(q0)
        and _can_use_strided_zero_copy(k0)
        and _can_use_strided_zero_copy(v0)
        and q0.stride(0) == k0.stride(0) == v0.stride(0)
    ):
        if use_hybrid:
            code = _get_compiled_hybrid_p2p(q.device, heads, qkv_row_stride=int(q0.stride(0)))
            with torch.cuda.device(q.device):
                code(
                    q0,
                    k0,
                    v0,
                    certified,
                    head_shifts,
                    peer_ptrs,
                    int(r1),
                    int(r2),
                    int(r3),
                    int(r4),
                    int(me_rank),
                    int(dst_head_offset),
                    int(full_heads),
                )
        else:
            code = _get_compiled_p2p(q.device, heads, qkv_row_stride=int(q0.stride(0)))
            with torch.cuda.device(q.device):
                code(
                    q0,
                    k0,
                    v0,
                    peer_ptrs,
                    int(r1),
                    int(r2),
                    int(r3),
                    int(r4),
                    int(me_rank),
                    int(dst_head_offset),
                    int(full_heads),
                )
        return

    q_c = _ensure_aligned_32(q0)
    k_c = _ensure_aligned_32(k0)
    v_c = _ensure_aligned_32(v0)
    if use_hybrid:
        code = _get_compiled_hybrid_p2p(q.device, heads)
        with torch.cuda.device(q.device):
            code(
                q_c,
                k_c,
                v_c,
                certified,
                head_shifts,
                peer_ptrs,
                int(r1),
                int(r2),
                int(r3),
                int(r4),
                int(me_rank),
                int(dst_head_offset),
                int(full_heads),
            )
    else:
        code = _get_compiled_p2p(q.device, heads)
        with torch.cuda.device(q.device):
            code(
                q_c,
                k_c,
                v_c,
                peer_ptrs,
                int(r1),
                int(r2),
                int(r3),
                int(r4),
                int(me_rank),
                int(dst_head_offset),
                int(full_heads),
            )


dit_attn_cute_forward = run_dit_attn_cute
run_dit_attn_cute_p2p_scatter = run_dit_attn_cute_static_p2p_scatter


def prewarm_dit_attn_cute(
    device: torch.device,
    heads_range: tuple[int, ...] = (2, 10, 11, 12, 13, 14),
) -> bool:
    """Precompile symbolic-length kernels for U4 Chunk-0, Chunk-1, and producer certification."""
    if not dit_attn_cute_available(device):
        return False
    _get_compiled_certify_prod(device)
    for h in heads_range:
        if 1 <= int(h) <= MAX_SUPPORTED_HEADS:
            _get_compiled(device, int(h))
            _get_compiled_hybrid(device, int(h))
            if int(h) >= 8:
                _get_compiled_p2p(device, int(h))
                _get_compiled_hybrid_p2p(device, int(h))
    return True


__all__ = [
    "CLUSTER_M",
    "D",
    "M",
    "MIN_KV_SEQ_LEN",
    "N",
    "PAIR_M",
    "SCALE",
    "can_use_dit_attn_cute",
    "can_use_dit_attn_direct_p2p_scatter",
    "certify_dit_attn_split_chunks_from_producer",
    "dit_attn_cute_available",
    "dit_attn_cute_forward",
    "prewarm_dit_attn_cute",
    "run_dit_attn_cute",
    "run_dit_attn_cute_p2p_scatter",
    "run_dit_attn_cute_static_p2p_scatter",
]
