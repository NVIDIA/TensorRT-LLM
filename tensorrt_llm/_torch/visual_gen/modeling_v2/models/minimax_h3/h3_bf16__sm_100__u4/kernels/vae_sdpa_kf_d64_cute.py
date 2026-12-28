# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 hetero-FMHA / P2P-overlap path.

"""SM100 CuTe-DSL guarded lossless FP16 Video VAE D=64 self-attention kernel.

Implements paired 2-CTA Blackwell SM100 NHD ``[B, S, 32, 64]`` FP16 attention using a
four-stage TMA/UMMA pipeline, fixed-tail transposed path for ``1 <= S % 256 <= 8``,
inline value-range and denominator guard flags, and precise FP32-residual repair dispatch,
exposed as ``trtllm::minimax_h3_v2_kf_vae_sdpa_d64_cute_u4``.

CUDA-graph capture invariants:
  - Zero host synchronizations, zero ``.item()``, and zero host branches on GPU tensors.
  - Compiles with ``make_fake_stream(use_tvm_ffi_env_stream=True)`` + ``--enable-tvm-ffi`` so
    launches bind to PyTorch's active CUDA stream (including CUDA-graph capture streams).
  - ``flags`` (``[B, 32, 2 * query_tiles]`` int32) is unconditionally overwritten on every replay
    before ``_kf_vae_sdpa_d64_precise_dispatch`` reads it on the same stream.
  - Call ``warmup_vae_sdpa_kf_d64(device, batch, seq)`` before ``torch.cuda.graph(...)`` so
    CuTe JIT compilation happens outside capture.
  - Intentionally omits ``from __future__ import annotations`` so CuTe-DSL ``Constexpr``
    annotations evaluate natively at runtime.
"""

import os
from math import e, log2
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

KF_VAE_SDPA_HEADS = 32
KF_VAE_SDPA_HEAD_DIM = 64
# head_repair_flags packs 2 CTA bits per 256-row query tile into a 32-lane warp ballot (<= 16 tiles).
KF_VAE_SDPA_MAX_SEQ_LEN = 16 * 256

_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import cutlass.utils.blackwell_helpers as sm100
        import tvm_ffi  # noqa: F401
        from cuda.bindings.driver import CUstream
        from cutlass import Float16, Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.arch.smem import map_dsmem_ptr
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.experimental import primitives as prims

        _CUTE_DSL_AVAILABLE = True
    except ImportError:  # pragma: no cover - CPU/login environments without CuTe-DSL
        _CUTE_DSL_AVAILABLE = False

if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:
    # --- shared constants (kf-O-VAE4-SDPA R1) ---
    QUERY_TILE = 256
    LOCAL_ROWS = 128
    KEY_TILE = 32
    HEAD_DIM = 64
    VALUE_SHARD = HEAD_DIM // 2
    PADDING_COLS = 8
    PV_COLS = HEAD_DIM + 2 * PADDING_COLS
    HEADS = 32
    KV_STAGES = 4
    OUT_SUBTILE = 16
    TMEM_COLS = 128
    SIGNAL_COLS = 48
    LOG2_SCALE = log2(e) / 8.0
    FIXED_EXPONENT_BIAS = 2.0

    # --- range_scan (kf-O-VAE4-SDPA R1) ---
    V_RANGE_BIT = 1
    BAD_DENOM_BIT = 2

    @dsl_user_op
    def _max_magnitude_pair(a, b, *, loc=None, ip=None):
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                "max.NaN.xorsign.abs.f16x2 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def scan_value_panel(values, lane, channels: cutlass.Constexpr, rows: cutlass.Constexpr):
        groups = channels // 8
        rows_per_warp = 32 // groups
        channel_group = lane % groups
        row_in_group = lane // groups
        maxima = cute.make_rmem_tensor(4, Uint32)
        maxima.fill(Uint32(0))
        words = cute.make_rmem_tensor(4, Uint32)
        halves = cute.make_tensor(
            cute.recast_ptr(words.iterator, dtype=values.element_type),
            cute.make_layout(8),
        )
        for group in cutlass.range_constexpr(rows // rows_per_warp):
            row = group * rows_per_warp + row_in_group
            v = cute.local_tile(values, (8, 1), (channel_group, row))[None, 0]
            cute.autovec_copy(v, halves)
            for j in cutlass.range_constexpr(4):
                maxima[j] = _max_magnitude_pair(maxima[j], words[j])
        pair_01 = _max_magnitude_pair(maxima[0], maxima[1])
        pair_23 = _max_magnitude_pair(maxima[2], maxima[3])
        largest = _max_magnitude_pair(pair_01, pair_23)
        # Test both packed FP16 magnitudes against the encoding of 8.
        # The packed maximum propagates NaNs and its sign bits are immaterial.
        biased = largest | Uint32(0x80008000)
        flag = (biased - Uint32(0x48004800)) & Uint32(0x80008000)
        return Int32(cute.arch.warp_redux_sync(flag, "or") != Uint32(0)) * V_RANGE_BIT

    @cute.jit
    def head_repair_flags(flags, batch, head):
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & 31
        flag = Int32(0)
        if lane < flags.shape[2]:
            flag = flags[batch, head, lane]
        large_value = cute.arch.warp_redux_sync(flag & V_RANGE_BIT, "or") != 0
        bad_ranks = cute.arch.vote_ballot_sync((flag & BAD_DENOM_BIT) != 0)
        return large_value, bad_ranks

    # --- tail_fused (kf-O-VAE4-SDPA R1) ---
    DIM = 64
    KEY_BLOCK = 256
    KEYS_PER_RANK = 128
    QUERY_COLUMNS = 16
    QUERIES_PER_RANK = 8
    _TAIL_LOG2_SCALE = log2(e) / 8.0
    EXPONENT_BIAS = 2.0

    @cute.jit
    def _allocate_tile(smem, layout):
        return smem.allocate_tensor(Float16, layout.outer, 128, layout.inner)

    @cute.jit
    def _tma_pipe(smem, vmnk, single, byte_count: cutlass.Constexpr, stages: cutlass.Constexpr):
        return pipeline.PipelineTmaUmma.create(
            num_stages=stages,
            producer_group=single,
            consumer_group=single,
            tx_count=byte_count,
            cta_layout_vmnk=vmnk,
            barrier_storage=smem.allocate_array(Int64, 2 * stages),
            defer_sync=True,
        )

    @cute.jit
    def _mma_result_pipe(smem, vmnk, single, math_warps):
        return pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=single,
            consumer_group=math_warps,
            cta_layout_vmnk=vmnk,
            barrier_storage=smem.allocate_array(Int64, 2),
            defer_sync=True,
        ).make_participants()

    @cute.jit
    def _mma(mma, accumulator, a, b, accumulate):
        mma = mma.with_()
        mma.set(tcgen05.Field.ACCUMULATE, accumulate)
        for phase in cutlass.range_constexpr(cute.size(a, mode=[2])):
            cute.gemm(mma, accumulator, a[None, None, phase], b[None, None, phase], accumulator)
            if cutlass.const_expr(phase == 0):
                mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _fill_tile(atom, smem_view, gmem_view, full):
        modes = cute.rank(smem_view.shape)
        target, source = cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(smem_view, 0, modes),
            cute.group_modes(gmem_view, 0, modes),
        )
        cute.copy(atom, source, target, tma_bar_ptr=full)

    @cute.jit
    def _block_probabilities(scores, probs, lane_sums, key_valid, queries: cutlass.Constexpr):
        probs.fill(Float16(0))
        for column in cutlass.range_constexpr(queries):
            prob = Float16(0.0)
            if key_valid:
                exponent = scores[column] * _TAIL_LOG2_SCALE + EXPONENT_BIAS
                prob = Float16(cute.math.exp2(exponent, fastmath=True))
            probs[column] = prob
            lane_sums[column] += Float32(prob)

    @cute.jit
    def _qk_step(qk, scores, key_desc, query_desc, key_slot, score_slot):
        _mma(qk, scores, key_desc, query_desc, False)
        key_slot.release()
        score_slot.commit()

    @cute.jit
    def _pv_step(pv, output, value_desc, prob_desc, value_slot, prob_slot, accumulate):
        _mma(pv, output, value_desc, prob_desc, accumulate)
        prob_slot.release()
        value_slot.release()

    @cute.jit
    def _merge_pair(
        packet,
        out,
        batch,
        head,
        rank,
        tid,
        query_start: cutlass.Constexpr,
        queries: cutlass.Constexpr,
    ):
        peer_packet = map_dsmem_ptr(packet.iterator, rank ^ 1)
        lane = tid & 31
        warp = cute.arch.make_warp_uniform(tid >> 5)
        channel = rank * 32 + lane
        bad = cutlass.Boolean(False)
        for group in cutlass.range_constexpr(cute.ceil_div(queries, 4)):
            column = group * 4 + warp
            if column < queries:
                offset = column * (DIM + 1)
                inverse = Float32(0.0)
                if lane == 0:
                    denominator = packet[DIM, column] + (peer_packet + offset + DIM).load()
                    if denominator >= 64.0 and denominator < Float32.inf:
                        inverse = cute.arch.rcp_approx(denominator)
                    else:
                        bad = cutlass.Boolean(True)
                inverse = cute.arch.shuffle_sync(inverse, offset=0)
                numerator = packet[channel, column] + (peer_packet + offset + channel).load()
                out[batch, query_start + column, head, channel] = Float16(numerator * inverse)
        return bad

    @cute.jit
    def transposed_tail_body(
        qk,
        pv,
        key_tma,
        query_tma,
        value_tma,
        gk,
        gq,
        gv,
        key_layout,
        query_layout,
        value_layout,
        prob_layout,
        vmnk,
        out,
        flags,
        sequence: cutlass.Constexpr,
        queries: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
    ):
        _, head, batch = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid >> 5)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        group = (head, batch)
        trips = cute.ceil_div(sequence, KEY_BLOCK)
        operands = (None, None, None)

        smem = utils.SmemAllocator()
        single = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        math_warps = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)
        q_load, q_read = _tma_pipe(
            smem, vmnk, single, QUERY_COLUMNS * DIM * 2, 1
        ).make_participants()
        k_load, k_read = _tma_pipe(
            smem, vmnk, single, KEY_BLOCK * DIM * 2, kv_stages
        ).make_participants()
        v_pipe = _tma_pipe(smem, vmnk, single, KEY_BLOCK * DIM * 2, kv_stages)
        v_load, v_read = v_pipe.make_participants()
        s_publish, s_read = _mma_result_pipe(smem, vmnk, single, math_warps)
        p_publish, p_read = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=math_warps,
            consumer_group=single,
            barrier_storage=smem.allocate_array(Int64, 2),
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            smem.allocate_array(Int32, 1),
            barrier_for_retrieve=pipeline.NamedBarrier(1, 160),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=smem.allocate_array(Int64, 1),
        )
        stats_barrier = pipeline.NamedBarrier(2, KEYS_PER_RANK)
        retire_barrier = pipeline.NamedBarrier(3, KEYS_PER_RANK)
        sk = _allocate_tile(smem, key_layout)
        sq = _allocate_tile(smem, query_layout)
        sv = _allocate_tile(smem, value_layout)
        sp = _allocate_tile(smem, prob_layout)
        sums = smem.allocate_tensor(Float32, cute.make_layout((QUERIES_PER_RANK, 4)), 16)
        packet = smem.allocate_tensor(Float32, cute.make_layout((DIM + 1, QUERIES_PER_RANK)), 16)
        bad_warps = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
        qk_rank = qk.get_slice(rank)
        pv_rank = pv.get_slice(rank)
        pipeline.pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)
        pipeline.pipeline_init_wait(cluster_shape_mn=vmnk)
        tmem.allocate(32)

        if warp == 5:
            cpasync.prefetch_descriptor(key_tma)
            cpasync.prefetch_descriptor(query_tma)
            cpasync.prefetch_descriptor(value_tma)
            queries_gmem = cute.local_tile(gq, (QUERY_COLUMNS, DIM), (0, 0, group))
            q_slot = q_load.acquire_and_advance()
            _fill_tile(
                query_tma, sq[operands + (0,)], qk_rank.partition_B(queries_gmem), q_slot.barrier
            )
            for tile in cutlass.range(trips, unroll=1):
                keys = cute.local_tile(gk, (KEY_BLOCK, DIM), (tile, 0, group))
                k_slot = k_load.acquire_and_advance()
                _fill_tile(
                    key_tma,
                    sk[operands + (k_slot.index,)],
                    qk_rank.partition_A(keys),
                    k_slot.barrier,
                )

                values = cute.local_tile(gv, (DIM, KEYS_PER_RANK), (0, 2 * tile + rank, group))
                v_slot = v_load.acquire_and_advance()
                value_matrix = cute.composition(
                    sv[operands + (v_slot.index,)],
                    cute.make_layout((DIM, KEYS_PER_RANK)),
                )
                _fill_tile(value_tma, value_matrix, values, v_slot.barrier)
            k_load.tail()
        else:
            tmem.wait_for_alloc()
            pool = utils.TmemBufferPool(tmem.retrieve_ptr(), 32)
            tmem.relinquish_alloc_permit()
            score_shape = qk.partition_shape_C((KEY_BLOCK, QUERY_COLUMNS))
            out_shape = pv.partition_shape_C((2 * DIM, QUERY_COLUMNS))
            ts = pool.allocate_tensor(qk.make_fragment_C(score_shape).layout, Float32)
            to = pool.allocate_tensor(pv.make_fragment_C(out_shape).layout, Float32)

            if warp == 4:
                if rank == 0:
                    keys = qk_rank.make_fragment_A(sk)
                    query = qk_rank.make_fragment_B(sq)[operands + (0,)]
                    values = pv_rank.make_fragment_A(sv)
                    probs = pv_rank.make_fragment_B(sp)[operands + (0,)]
                    q_read.wait_and_advance()
                    k_first = k_read.wait_and_advance()
                    _qk_step(
                        qk,
                        ts,
                        keys[operands + (k_first.index,)],
                        query,
                        k_first,
                        s_publish.acquire_and_advance(),
                    )

                    for tile in cutlass.range(trips - 1, unroll=1):
                        k_slot = k_read.wait_and_advance()
                        # S-empty proves both CTAs have drained the score to
                        # registers. QK can run while they finish writing P.
                        _qk_step(
                            qk,
                            ts,
                            keys[operands + (k_slot.index,)],
                            query,
                            k_slot,
                            s_publish.acquire_and_advance(),
                        )
                        p_slot = p_read.wait_and_advance()
                        v_slot = v_read.wait_and_advance()
                        _pv_step(
                            pv,
                            to,
                            values[operands + (v_slot.index,)],
                            probs,
                            v_slot,
                            p_slot,
                            tile != 0,
                        )

                    p_last = p_read.wait_and_advance()
                    v_last = v_read.wait_and_advance()
                    _pv_step(
                        pv, to, values[operands + (v_last.index,)], probs, v_last, p_last, trips > 1
                    )
                    s_publish.tail()
            else:
                s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(8)), Float32)
                o_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(8)), Float32
                )
                score_tile = cute.composition(
                    ts, cute.make_layout((KEYS_PER_RANK, QUERIES_PER_RANK))
                )
                out_tile = to[(None, None), 0, 0]
                s_copy = tcgen05.make_tmem_copy(s_atom, score_tile).get_slice(tid)
                o_load = tcgen05.make_tmem_copy(o_load_atom, out_tile).get_slice(tid)
                scores = cute.make_rmem_tensor(s_copy.partition_D(score_tile).shape, Float32)
                output = cute.make_rmem_tensor(o_load.partition_D(out_tile).shape, Float32)
                weights = cute.make_rmem_tensor((QUERIES_PER_RANK,), Float16)
                lane_sums = cute.make_rmem_tensor((QUERIES_PER_RANK,), Float32)
                lane_sums.fill(Float32(0.0))
                probabilities = cute.composition(
                    sp[operands + (0,)],
                    cute.make_layout((QUERIES_PER_RANK, KEYS_PER_RANK)),
                )
                half = cute.arch.make_warp_uniform(tid // DIM)

                for tile in cutlass.range(trips, unroll=1):
                    s_slot = s_read.wait_and_advance()
                    cute.copy(s_copy, s_copy.partition_S(score_tile), scores)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        s_slot.release()

                    key_valid = tile * KEY_BLOCK + rank * KEYS_PER_RANK + tid < sequence
                    _block_probabilities(scores, weights, lane_sums, key_valid, queries)

                    # P-empty follows PV completion and guards reuse of SMEM P.
                    p_slot = p_publish.acquire_and_advance()
                    cute.autovec_copy(weights, probabilities[None, tid])
                    cute.arch.fence_proxy("async.shared", space="cta")

                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_slot.commit()

                # The final P-empty epoch proves that PV consumed the final V stage.
                p_publish.tail()
                last = trips - 1
                v_done = v_pipe.sync_object_empty.get_barrier(last % kv_stages)
                cute.arch.mbarrier_wait(v_done, (last // kv_stages) % 2)
                for column in cutlass.range_constexpr(queries):
                    warp_sum = cute.arch.warp_reduction_sum(Float32(lane_sums[column]))
                    sum_ptr = sums.iterator + column + warp * QUERIES_PER_RANK
                    if tid % 32 == 0:
                        sum_ptr.store(warp_sum)
                stats_barrier.wait_unaligned()
                if tid < queries:
                    packet[DIM, tid] = (sums[tid, 0] + sums[tid, 1]) + (sums[tid, 2] + sums[tid, 3])
                if half == rank:
                    # Cross terms use values and P from different halves.
                    # Only each rank's diagonal block contributes to the merge.
                    cute.copy(o_load, o_load.partition_S(out_tile), output)
                    cute.arch.fence_view_async_tmem_load()
                    channel = tid % DIM
                    for column in cutlass.range_constexpr(queries):
                        packet[channel, column] = output[column]
                retire_barrier.wait_unaligned()
                tmem.free(pool.base_ptr)

        # Publish both local packets before either rank maps and reads its peer.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp < 4:
            bad = _merge_pair(packet, out, batch, head, rank, tid, sequence - queries, queries)
            if tid % 32 == 0:
                bad_warps[warp] = Int32(bad)
        # Keep both packets live for peer reads and publish the warp flags.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if tid == 0:
            bad = bad_warps[0] | bad_warps[1] | bad_warps[2] | bad_warps[3]
            flags[batch, head, flags.shape[2] - 2 + rank] = bad * BAD_DENOM_BIT

    @cute.jit
    def make_tail_arguments(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        queries: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
    ):
        batch, seq, heads, _ = q.shape
        key_layout = cute.make_layout(
            (seq, DIM, (heads, batch)), stride=(heads * DIM, 1, (DIM, seq * heads * DIM))
        )
        query_layout = cute.make_layout(
            (queries, DIM, (heads, batch)), stride=(heads * DIM, 1, (DIM, seq * heads * DIM))
        )
        query_tail = cute.make_tensor(q.iterator + (seq - queries) * heads * DIM, query_layout)
        key = cute.make_tensor(k.iterator, key_layout)
        value = cute.make_tensor(v.iterator, cute.select(key_layout, mode=[1, 0, 2]))

        qk_tile = (KEY_BLOCK, QUERY_COLUMNS, DIM)
        pv_tile = (2 * DIM, QUERY_COLUMNS, KEYS_PER_RANK)
        pair = tcgen05.CtaGroup.TWO
        major_k = tcgen05.OperandMajorMode.K
        major_mn = tcgen05.OperandMajorMode.MN
        qk = sm100.make_trivial_tiled_mma(
            Float16, Float16, major_k, major_k, Float32, pair, qk_tile[:2]
        )
        pv = sm100.make_trivial_tiled_mma(
            Float16, Float16, major_mn, major_mn, Float32, pair, pv_tile[:2]
        )
        vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (qk.thr_id.shape,))
        sk = sm100.make_smem_layout_a(qk, qk_tile, Float16, kv_stages)
        sq = sm100.make_smem_layout_b(qk, qk_tile, Float16, 1)
        sv = sm100.make_smem_layout_a(pv, pv_tile, Float16, kv_stages)
        sp = sm100.make_smem_layout_b(pv, pv_tile, Float16, 1)
        copy = cpasync.CopyBulkTensorTileG2SOp(pair)
        ak, gk = cute.nvgpu.make_tiled_tma_atom_A(
            copy,
            key,
            cute.select(sk, mode=[0, 1, 2]),
            qk_tile,
            qk,
            vmnk.shape,
        )
        aq, gq = cute.nvgpu.make_tiled_tma_atom_B(
            copy,
            query_tail,
            cute.select(sq, mode=[0, 1, 2]),
            qk_tile,
            qk,
            vmnk.shape,
        )
        val_layout = cute.composition(
            cute.select(sv, mode=[0, 1, 2]),
            cute.make_layout((DIM, KEYS_PER_RANK)),
        )
        av, gv = cpasync.make_tiled_tma_atom(copy, value, val_layout, (DIM, KEYS_PER_RANK))
        return qk, pv, ak, aq, av, gk, gq, gv, sk, sq, sv, sp, vmnk

    # --- precise_value (kf-O-VAE4-SDPA R1) ---
    _PREC_TMEM_COLS = 256
    WEIGHT_SCALE = 1024.0
    RESIDUAL_SCALE = 4096.0

    @cute.jit
    def _prec_load_pair(barriers, vmnk, tile, stages: cutlass.Constexpr, single):
        local_bytes = cute.size_in_bytes(Float16, cute.select(tile, mode=[0, 1, 2]))
        return pipeline.PipelineTmaUmma.create(
            num_stages=stages,
            producer_group=single,
            consumer_group=single,
            tx_count=2 * local_bytes,
            barrier_storage=barriers,
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        )

    @cute.jit
    def _prec_mma_to_threads(barriers, vmnk, stages: cutlass.Constexpr, single, paired_rows):
        return pipeline.PipelineUmmaAsync.create(
            num_stages=stages,
            producer_group=single,
            consumer_group=paired_rows,
            barrier_storage=barriers,
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        ).make_participants()

    @cute.jit
    def _prec_pair_tma_partition(atom, smem_tile, gmem_tile):
        return cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(smem_tile, 0, 3),
            cute.group_modes(gmem_tile, 0, 3),
        )

    @cute.jit
    def _prec_allocate_operand(smem, layout):
        return smem.allocate_tensor(Float16, layout.outer, 128, layout.inner)

    @cute.jit
    def _prec_multiply(mma, acc, a, b, accumulate):
        mma = mma.with_()
        mma.set(tcgen05.Field.ACCUMULATE, accumulate)
        for phase in cutlass.range_constexpr(cute.size(b, mode=[2])):
            cute.gemm(mma, acc, a[None, None, phase], b[None, None, phase], acc)
            if cutlass.const_expr(phase == 0):
                mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _prec_release_warp(slot):
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            slot.release()

    @cute.jit
    def _prec_softmax_tile(
        s_src, s_load, s_slot, p_high, p_low, p_store, p_shape, valid, anchor, first
    ):
        scores = cute.make_rmem_tensor(s_load.partition_D(s_src).shape, Float32)
        cute.copy(s_load, s_load.partition_S(s_src), scores)
        cute.arch.fence_view_async_tmem_load()
        _prec_release_warp(s_slot)

        score_v = cute.composition(scores, cute.make_layout(p_shape)).load()
        if valid < KEY_TILE:
            mask = cutlass.vector.create_mask((KEY_TILE,), [valid])
            keep = cute.TensorSSA(mask.ir_value(), score_v.shape)
            score_v = cute.where(keep, score_v, -Float32.inf)

        tile_max = score_v.reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        new_anchor = anchor
        if first or (tile_max - anchor) * LOG2_SCALE > 4.0:
            new_anchor = tile_max

        # Scale after exp2 so adding a large log-space constant does not erase
        # small differences between close logits before the exponential.
        shift = new_anchor
        if new_anchor == -Float32.inf:
            shift = Float32(0.0)
        weights = cute.math.exp2((score_v - shift) * LOG2_SCALE, fastmath=True)
        weights = weights * WEIGHT_SCALE
        tile_sum = weights.reduce(cute.ReductionOp.ADD, Float32(0.0), 0)

        # Keep the FP16 rounding residue as a second tensor-core input.
        high = weights.to(Float16)
        low = ((weights - high.to(Float32)) * RESIDUAL_SCALE).to(Float16)
        high_regs = cute.make_rmem_tensor(p_shape, Float16)
        low_regs = cute.make_rmem_tensor(p_shape, Float16)
        high_regs.store(high)
        low_regs.store(low)
        cute.copy(p_store, high_regs, p_store.partition_D(p_high))
        cute.copy(p_store, low_regs, p_store.partition_D(p_low))
        cute.arch.fence_view_async_tmem_store()
        return new_anchor, tile_sum

    @cute.jit
    def _prec_wait_for_pv(v_pipe, tile):
        completed = v_pipe.sync_object_empty.get_barrier(tile % KV_STAGES)
        cute.arch.mbarrier_wait(completed, (tile // KV_STAGES) % 2)

    @cute.jit
    def _prec_rescale_output(tile, tload, tstore, correction):
        load_layout = tload.partition_D(tile).shape
        for column in cutlass.range_constexpr(HEAD_DIM // OUT_SUBTILE):
            part = cute.make_tensor(tile.iterator + column * OUT_SUBTILE, tile.layout)
            result = cute.make_rmem_tensor(load_layout, Float32)
            cute.copy(tload, tload.partition_S(part), result)
            cute.arch.fence_view_async_tmem_load()
            result.store(result.load() * correction)
            cute.copy(tstore, result, tstore.partition_D(part))

    @cute.jit
    def _prec_write_output(high, low, so, tload, row_sum):
        load_layout = tload.partition_D(high).shape
        denominator_scale = Float32(0.0)
        if row_sum != 0.0:
            denominator_scale = cute.arch.rcp_approx(row_sum)
        for column in cutlass.range_constexpr(HEAD_DIM // OUT_SUBTILE):
            offset = column * OUT_SUBTILE
            high_part = cute.make_tensor(high.iterator + offset, high.layout)
            low_part = cute.make_tensor(low.iterator + offset, low.layout)
            high_regs = cute.make_rmem_tensor(load_layout, Float32)
            low_regs = cute.make_rmem_tensor(load_layout, Float32)
            cute.copy(tload, tload.partition_S(high_part), high_regs)
            cute.copy(tload, tload.partition_S(low_part), low_regs)
            cute.arch.fence_view_async_tmem_load()
            numerator = high_regs.load() + low_regs.load() * (1.0 / RESIDUAL_SCALE)
            packed = cute.make_rmem_tensor(load_layout, Float16)
            packed.store((numerator * denominator_scale).to(Float16))
            smem_part = cute.local_tile(so, (LOCAL_ROWS, OUT_SUBTILE), (0, column))
            cute.autovec_copy(packed, tload.partition_D(smem_part))
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def precise_attention_body(
        qk,
        pv,
        atom_q,
        atom_k,
        atom_v,
        atom_o,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        o_layout,
        vmnk,
        seq: cutlass.Constexpr,
        query_tile,
        head,
        batch,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        group = (head, batch)
        qtile = query_tile
        block_x = 2 * qtile + rank
        trips = cute.ceil_div(seq, KEY_TILE)

        if warp == 5:
            cpasync.prefetch_descriptor(atom_q)
            cpasync.prefetch_descriptor(atom_k)
            cpasync.prefetch_descriptor(atom_v)
            cpasync.prefetch_descriptor(atom_o)

        smem = utils.SmemAllocator()
        single = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        paired_warps = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * LOCAL_ROWS // 32)

        barrier_count = 7 + 4 * KV_STAGES
        barriers = smem.allocate_array(Int64, barrier_count)
        q_put, q_get = _prec_load_pair(barriers, vmnk, q_layout, 1, single).make_participants()
        k_put, k_get = _prec_load_pair(
            barriers + 2, vmnk, k_layout, KV_STAGES, single
        ).make_participants()
        v_pipe = _prec_load_pair(barriers + 2 + 2 * KV_STAGES, vmnk, v_layout, KV_STAGES, single)
        v_put, v_get = v_pipe.make_participants()
        s_put, s_get = _prec_mma_to_threads(
            barriers + 2 + 4 * KV_STAGES, vmnk, 1, single, paired_warps
        )
        p_put, p_get = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=paired_warps,
            consumer_group=single,
            barrier_storage=barriers + 4 + 4 * KV_STAGES,
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        ).make_participants()

        tmem = utils.TmemAllocator(
            smem.allocate_array(Int32, 1),
            barrier_for_retrieve=pipeline.NamedBarrier(1, 5 * 32),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=barriers + 6 + 4 * KV_STAGES,
        )
        store_ready = pipeline.NamedBarrier(2, LOCAL_ROWS + 32)
        release_tmem = pipeline.NamedBarrier(3, LOCAL_ROWS)
        pipeline.pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)

        sq = _prec_allocate_operand(smem, q_layout)
        sk = _prec_allocate_operand(smem, k_layout)
        sv = _prec_allocate_operand(smem, v_layout)
        so = cute.make_tensor(cute.recast_ptr(sq.iterator, o_layout.inner), o_layout.outer)
        qk_cta = qk.get_slice(rank)
        pv_cta = pv.get_slice(rank)
        pipeline.pipeline_init_wait(cluster_shape_mn=vmnk)
        tmem.allocate(_PREC_TMEM_COLS)

        if warp == 5:
            q_g = cute.local_tile(gq, (QUERY_TILE, HEAD_DIM), (qtile, 0, group))
            k_g = cute.local_tile(gk, (KEY_TILE, HEAD_DIM), (None, 0, group))
            v_g = cute.local_tile(gv, (HEAD_DIM, KEY_TILE), (0, None, group))
            qs_tma, qg_tma = _prec_pair_tma_partition(atom_q, sq, qk_cta.partition_A(q_g))
            ks_tma, kg_tma = _prec_pair_tma_partition(atom_k, sk, qk_cta.partition_B(k_g))
            vs_tma, vg_tma = _prec_pair_tma_partition(atom_v, sv, pv_cta.partition_B(v_g))
            q_slot = q_put.acquire_and_advance()
            cute.copy(atom_q, qg_tma, qs_tma[None, q_slot.index], tma_bar_ptr=q_slot.barrier)
            for tile_id in cutlass.range(trips, unroll=1):
                k_slot = k_put.acquire_and_advance()
                cute.copy(
                    atom_k,
                    kg_tma[None, tile_id],
                    ks_tma[None, k_slot.index],
                    tma_bar_ptr=k_slot.barrier,
                )
                v_slot = v_put.acquire_and_advance()
                cute.copy(
                    atom_v,
                    vg_tma[None, tile_id],
                    vs_tma[None, v_slot.index],
                    tma_bar_ptr=v_slot.barrier,
                )

            o_g = cute.local_tile(go, (LOCAL_ROWS, HEAD_DIM), (block_x, 0, group))
            os_tma, og_tma = cpasync.tma_partition(
                atom_o,
                0,
                cute.make_layout(1),
                cute.group_modes(so, 0, 2),
                cute.group_modes(o_g, 0, 2),
            )
            store_ready.wait_unaligned()
            if block_x * LOCAL_ROWS < seq:
                cute.copy(atom_o, os_tma, og_tma)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)
            q_put.tail()
            k_put.tail()
            v_put.tail()
        else:
            tmem.wait_for_alloc()
            pool = utils.TmemBufferPool(tmem.retrieve_ptr(), _PREC_TMEM_COLS)
            tmem.relinquish_alloc_permit()
            s_shape = qk.partition_shape_C((QUERY_TILE, KEY_TILE))
            p_shape = pv.partition_shape_A((QUERY_TILE, KEY_TILE))
            o_shape = pv.partition_shape_C((QUERY_TILE, HEAD_DIM))
            ts = pool.allocate_tensor(qk.make_fragment_C(s_shape).layout, Float32)
            probability_layout = pv.make_fragment_A(p_shape).layout
            output_layout = pv.make_fragment_C(o_shape).layout
            p_high = pool.allocate_tensor(probability_layout, Float16)
            p_low = pool.allocate_tensor(probability_layout, Float16)
            o_high = pool.allocate_tensor(output_layout, Float32)
            o_low = pool.allocate_tensor(output_layout, Float32)
            stage = (None, None, None)

            if warp == 4:
                if rank == 0:
                    q_desc = qk_cta.make_fragment_A(sq)[stage + (0,)]
                    k_desc = qk_cta.make_fragment_B(sk)
                    v_desc = pv_cta.make_fragment_B(sv)
                    q_slot = q_get.wait_and_advance()
                    for tile_id in cutlass.range(trips, unroll=1):
                        k_slot = k_get.wait_and_advance()
                        if tile_id != 0:
                            # Pace the single-slot pipeline on completion of both prior PV products.
                            _prec_wait_for_pv(v_pipe, tile_id - 1)
                        s_slot = s_put.acquire_and_advance()
                        _prec_multiply(qk, ts, q_desc, k_desc[stage + (k_slot.index,)], False)
                        k_slot.release()
                        s_slot.commit()

                        p_slot = p_get.wait_and_advance()
                        v_slot = v_get.wait_and_advance()
                        values = v_desc[stage + (v_slot.index,)]
                        _prec_multiply(pv, o_high, p_high, values, tile_id != 0)
                        _prec_multiply(pv, o_low, p_low, values, tile_id != 0)
                        p_slot.release()
                        v_slot.release()
                    q_slot.release()
                    s_put.tail()
            else:
                s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), Float32)
                p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(8)), Float16)
                o_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(OUT_SUBTILE)), Float32
                )
                o_store_atom = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(OUT_SUBTILE)), Float32
                )
                part_layout = cute.make_layout((LOCAL_ROWS, OUT_SUBTILE))
                o_high_part = cute.composition(o_high, part_layout)
                o_low_part = cute.composition(o_low, part_layout)
                s_load = tcgen05.make_tmem_copy(s_atom, ts).get_slice(tid)
                p_store = tcgen05.make_tmem_copy(p_atom, p_high).get_slice(tid)
                o_load = tcgen05.make_tmem_copy(o_load_atom, o_high_part).get_slice(tid)
                o_store = tcgen05.make_tmem_copy(o_store_atom, o_high_part).get_slice(tid)

                anchor = -Float32.inf
                row_sum = Float32(0.0)
                for tile_id in cutlass.range(trips, unroll=1):
                    s_slot = s_get.wait_and_advance()
                    p_slot = p_put.acquire_and_advance()
                    new_anchor, tile_sum = _prec_softmax_tile(
                        ts,
                        s_load,
                        s_slot,
                        p_high,
                        p_low,
                        p_store,
                        p_store.partition_S(p_high).shape,
                        seq - tile_id * KEY_TILE,
                        anchor,
                        tile_id == 0,
                    )
                    if tile_id != 0 and cute.arch.vote_any_sync(new_anchor != anchor):
                        correction = Float32(1.0)
                        if new_anchor != anchor:
                            correction = cute.math.exp2(
                                (anchor - new_anchor) * LOG2_SCALE,
                                fastmath=True,
                            )
                        _prec_rescale_output(o_high_part, o_load, o_store, correction)
                        _prec_rescale_output(o_low_part, o_load, o_store, correction)
                        cute.arch.fence_view_async_tmem_store()
                        row_sum *= correction

                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_slot.commit()
                    row_sum += tile_sum
                    anchor = new_anchor

                p_put.tail()
                _prec_wait_for_pv(v_pipe, trips - 1)
                _prec_write_output(o_high_part, o_low_part, so, o_load, row_sum)
                store_ready.arrive_unaligned()
                release_tmem.wait_unaligned()
                tmem.free(pool.base_ptr)

        # The loop can reuse these addresses for a different query tile. Both
        # CTAs have to retire their remote arrivals before invalidating them.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if tid == 0:
            for i in cutlass.range_constexpr(barrier_count):
                prims.mbarrier_inval(barriers + i)
        cute.arch.sync_threads()

    @dsl_user_op
    def _ld_v4_i32_nc(addr: Int64, *, loc=None, ip=None):
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _shfl_bfly_i32(val: Int32, delta: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [Int32(val).ir_value(loc=loc, ip=ip), Int32(delta).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
                "=r,r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _popc_i32(val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [Int32(val).ir_value(loc=loc, ip=ip)],
                "popc.b32 $0, $1;",
                "=r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _atomic_add_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "atom.global.add.u32 $0, [$1], $2;",
                "=r,l,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def precise_attention_body_pipelined(
        qk,
        pv,
        atom_q,
        atom_k,
        atom_v,
        atom_o,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        o_layout,
        vmnk,
        seq: cutlass.Constexpr,
        query_tile,
        head,
        batch,
    ):
        """2-stage overlapped precise FP32-residual repair body using all 256 TMEM cols.

        Uses the 64 previously idle TMEM columns inside ``_PREC_TMEM_COLS = 256`` to
        double-buffer ``ts`` (2 x 32 cols), ``p_high`` (2 x 16 cols), and ``p_low``
        (2 x 16 cols) while keeping ``o_high`` (64) and ``o_low`` (64) unchanged (total
        256 cols = identical 2 CTAs/SM occupancy). Overlaps QK(t+1) with Softmax(t) and
        PV(t) with Softmax(t+1); on rare rescaling tiles waits on ``v_pipe`` for PV(t-1)
        before touching ``o_high/o_low``.

        All ``PipelineProducer``/``PipelineConsumer`` ``acquire_and_advance`` /
        ``wait_and_advance`` calls live directly inside this function's lexical loops so
        CuTe-DSL's AST tracer threads every pipeline state through ``scf.for`` ``iter_args``.
        """
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        group = (head, batch)
        qtile = query_tile
        block_x = 2 * qtile + rank
        trips = cute.ceil_div(seq, KEY_TILE)

        if warp == 5:
            cpasync.prefetch_descriptor(atom_q)
            cpasync.prefetch_descriptor(atom_k)
            cpasync.prefetch_descriptor(atom_v)
            cpasync.prefetch_descriptor(atom_o)

        smem = utils.SmemAllocator()
        single = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        paired_warps = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * LOCAL_ROWS // 32)

        barrier_count = 11 + 4 * KV_STAGES
        barriers = smem.allocate_array(Int64, barrier_count)
        q_put, q_get = _prec_load_pair(barriers, vmnk, q_layout, 1, single).make_participants()
        k_put, k_get = _prec_load_pair(
            barriers + 2, vmnk, k_layout, KV_STAGES, single
        ).make_participants()
        v_pipe = _prec_load_pair(barriers + 2 + 2 * KV_STAGES, vmnk, v_layout, KV_STAGES, single)
        v_put, v_get = v_pipe.make_participants()
        s_put, s_get = _prec_mma_to_threads(
            barriers + 2 + 4 * KV_STAGES, vmnk, 2, single, paired_warps
        )
        p_put, p_get = pipeline.PipelineAsyncUmma.create(
            num_stages=2,
            producer_group=paired_warps,
            consumer_group=single,
            barrier_storage=barriers + 6 + 4 * KV_STAGES,
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        ).make_participants()

        tmem = utils.TmemAllocator(
            smem.allocate_array(Int32, 1),
            barrier_for_retrieve=pipeline.NamedBarrier(1, 5 * 32),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=barriers + 10 + 4 * KV_STAGES,
        )
        store_ready = pipeline.NamedBarrier(2, LOCAL_ROWS + 32)
        release_tmem = pipeline.NamedBarrier(3, LOCAL_ROWS)
        pipeline.pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)

        sq = _prec_allocate_operand(smem, q_layout)
        sk = _prec_allocate_operand(smem, k_layout)
        sv = _prec_allocate_operand(smem, v_layout)
        so = cute.make_tensor(cute.recast_ptr(sq.iterator, o_layout.inner), o_layout.outer)
        qk_cta = qk.get_slice(rank)
        pv_cta = pv.get_slice(rank)
        pipeline.pipeline_init_wait(cluster_shape_mn=vmnk)
        tmem.allocate(_PREC_TMEM_COLS)

        if warp == 5:
            q_g = cute.local_tile(gq, (QUERY_TILE, HEAD_DIM), (qtile, 0, group))
            k_g = cute.local_tile(gk, (KEY_TILE, HEAD_DIM), (None, 0, group))
            v_g = cute.local_tile(gv, (HEAD_DIM, KEY_TILE), (0, None, group))
            qs_tma, qg_tma = _prec_pair_tma_partition(atom_q, sq, qk_cta.partition_A(q_g))
            ks_tma, kg_tma = _prec_pair_tma_partition(atom_k, sk, qk_cta.partition_B(k_g))
            vs_tma, vg_tma = _prec_pair_tma_partition(atom_v, sv, pv_cta.partition_B(v_g))
            q_slot = q_put.acquire_and_advance()
            cute.copy(atom_q, qg_tma, qs_tma[None, q_slot.index], tma_bar_ptr=q_slot.barrier)
            for tile_id in cutlass.range(trips, unroll=1):
                k_slot = k_put.acquire_and_advance()
                cute.copy(
                    atom_k,
                    kg_tma[None, tile_id],
                    ks_tma[None, k_slot.index],
                    tma_bar_ptr=k_slot.barrier,
                )
                v_slot = v_put.acquire_and_advance()
                cute.copy(
                    atom_v,
                    vg_tma[None, tile_id],
                    vs_tma[None, v_slot.index],
                    tma_bar_ptr=v_slot.barrier,
                )

            o_g = cute.local_tile(go, (LOCAL_ROWS, HEAD_DIM), (block_x, 0, group))
            os_tma, og_tma = cpasync.tma_partition(
                atom_o,
                0,
                cute.make_layout(1),
                cute.group_modes(so, 0, 2),
                cute.group_modes(o_g, 0, 2),
            )
            store_ready.wait_unaligned()
            if block_x * LOCAL_ROWS < seq:
                cute.copy(atom_o, os_tma, og_tma)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)
            q_put.tail()
            k_put.tail()
            v_put.tail()
        else:
            tmem.wait_for_alloc()
            pool = utils.TmemBufferPool(tmem.retrieve_ptr(), _PREC_TMEM_COLS)
            tmem.relinquish_alloc_permit()
            s_shape = qk.partition_shape_C((QUERY_TILE, KEY_TILE))
            p_shape = pv.partition_shape_A((QUERY_TILE, KEY_TILE))
            o_shape = pv.partition_shape_C((QUERY_TILE, HEAD_DIM))
            score_layout = qk.make_fragment_C(s_shape).layout
            probability_layout = pv.make_fragment_A(p_shape).layout
            output_layout = pv.make_fragment_C(o_shape).layout
            ts_0 = pool.allocate_tensor(score_layout, Float32)
            ts_1 = pool.allocate_tensor(score_layout, Float32)
            p_high_0 = pool.allocate_tensor(probability_layout, Float16)
            p_high_1 = pool.allocate_tensor(probability_layout, Float16)
            p_low_0 = pool.allocate_tensor(probability_layout, Float16)
            p_low_1 = pool.allocate_tensor(probability_layout, Float16)
            o_high = pool.allocate_tensor(output_layout, Float32)
            o_low = pool.allocate_tensor(output_layout, Float32)
            stage = (None, None, None)

            if warp == 4:
                if rank == 0:
                    q_desc = qk_cta.make_fragment_A(sq)[stage + (0,)]
                    k_desc = qk_cta.make_fragment_B(sk)
                    v_desc = pv_cta.make_fragment_B(sv)
                    q_slot = q_get.wait_and_advance()

                    # Prologue: QK(0) -> ts_0.
                    k_first = k_get.wait_and_advance()
                    s_first = s_put.acquire_and_advance()
                    _prec_multiply(qk, ts_0, q_desc, k_desc[stage + (k_first.index,)], False)
                    k_first.release()
                    s_first.commit()

                    pairs = (trips - 1) // 2
                    for pair in cutlass.range(pairs, unroll=1):
                        t0 = pair * 2
                        # Even step: QK(t0+1) -> ts_1, PV(t0) from p_high_0/p_low_0.
                        k_next = k_get.wait_and_advance()
                        s_next = s_put.acquire_and_advance()
                        _prec_multiply(qk, ts_1, q_desc, k_desc[stage + (k_next.index,)], False)
                        k_next.release()
                        s_next.commit()

                        p_cur = p_get.wait_and_advance()
                        v_cur = v_get.wait_and_advance()
                        values = v_desc[stage + (v_cur.index,)]
                        _prec_multiply(pv, o_high, p_high_0, values, t0 != 0)
                        _prec_multiply(pv, o_low, p_low_0, values, t0 != 0)
                        p_cur.release()
                        v_cur.release()

                        # Odd step: QK(t0+2) -> ts_0, PV(t0+1) from p_high_1/p_low_1.
                        k_next = k_get.wait_and_advance()
                        s_next = s_put.acquire_and_advance()
                        _prec_multiply(qk, ts_0, q_desc, k_desc[stage + (k_next.index,)], False)
                        k_next.release()
                        s_next.commit()

                        p_cur = p_get.wait_and_advance()
                        v_cur = v_get.wait_and_advance()
                        values = v_desc[stage + (v_cur.index,)]
                        _prec_multiply(pv, o_high, p_high_1, values, True)
                        _prec_multiply(pv, o_low, p_low_1, values, True)
                        p_cur.release()
                        v_cur.release()

                    if cutlass.const_expr((trips - 1) % 2 != 0):
                        k_rem = k_get.wait_and_advance()
                        s_rem = s_put.acquire_and_advance()
                        _prec_multiply(qk, ts_1, q_desc, k_desc[stage + (k_rem.index,)], False)
                        k_rem.release()
                        s_rem.commit()

                        p_rem = p_get.wait_and_advance()
                        v_rem = v_get.wait_and_advance()
                        rem_values = v_desc[stage + (v_rem.index,)]
                        _prec_multiply(pv, o_high, p_high_0, rem_values, pairs != 0)
                        _prec_multiply(pv, o_low, p_low_0, rem_values, pairs != 0)
                        p_rem.release()
                        v_rem.release()

                    # Epilogue: PV(trips - 1).
                    p_last = p_get.wait_and_advance()
                    v_last = v_get.wait_and_advance()
                    last_values = v_desc[stage + (v_last.index,)]
                    if cutlass.const_expr((trips - 1) % 2 == 0):
                        _prec_multiply(pv, o_high, p_high_0, last_values, trips > 1)
                        _prec_multiply(pv, o_low, p_low_0, last_values, trips > 1)
                    else:
                        _prec_multiply(pv, o_high, p_high_1, last_values, trips > 1)
                        _prec_multiply(pv, o_low, p_low_1, last_values, trips > 1)
                    p_last.release()
                    v_last.release()
                    q_slot.release()
                    s_put.tail()
            else:
                s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), Float32)
                p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(8)), Float16)
                o_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(OUT_SUBTILE)), Float32
                )
                o_store_atom = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(OUT_SUBTILE)), Float32
                )
                part_layout = cute.make_layout((LOCAL_ROWS, OUT_SUBTILE))
                o_high_part = cute.composition(o_high, part_layout)
                o_low_part = cute.composition(o_low, part_layout)
                s_load = tcgen05.make_tmem_copy(s_atom, ts_0).get_slice(tid)
                p_store = tcgen05.make_tmem_copy(p_atom, p_high_0).get_slice(tid)
                o_load = tcgen05.make_tmem_copy(o_load_atom, o_high_part).get_slice(tid)
                o_store = tcgen05.make_tmem_copy(o_store_atom, o_high_part).get_slice(tid)
                p_shape_reg = p_store.partition_S(p_high_0).shape

                anchor = -Float32.inf
                row_sum = Float32(0.0)
                for pair in cutlass.range(trips // 2, unroll=1):
                    t0 = pair * 2
                    # Even step (slot 0: ts_0 -> p_high_0, p_low_0).
                    s_slot = s_get.wait_and_advance()
                    p_slot = p_put.acquire_and_advance()
                    new_anchor, tile_sum = _prec_softmax_tile(
                        ts_0,
                        s_load,
                        s_slot,
                        p_high_0,
                        p_low_0,
                        p_store,
                        p_shape_reg,
                        seq - t0 * KEY_TILE,
                        anchor,
                        t0 == 0,
                    )
                    if t0 != 0 and cute.arch.vote_any_sync(new_anchor != anchor):
                        _prec_wait_for_pv(v_pipe, t0 - 1)
                        correction = Float32(1.0)
                        if new_anchor != anchor:
                            correction = cute.math.exp2(
                                (anchor - new_anchor) * LOG2_SCALE,
                                fastmath=True,
                            )
                        _prec_rescale_output(o_high_part, o_load, o_store, correction)
                        _prec_rescale_output(o_low_part, o_load, o_store, correction)
                        cute.arch.fence_view_async_tmem_store()
                        row_sum *= correction
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_slot.commit()
                    row_sum += tile_sum
                    anchor = new_anchor

                    # Odd step (slot 1: ts_1 -> p_high_1, p_low_1).
                    t1 = t0 + 1
                    s_slot = s_get.wait_and_advance()
                    p_slot = p_put.acquire_and_advance()
                    new_anchor, tile_sum = _prec_softmax_tile(
                        ts_1,
                        s_load,
                        s_slot,
                        p_high_1,
                        p_low_1,
                        p_store,
                        p_shape_reg,
                        seq - t1 * KEY_TILE,
                        anchor,
                        False,
                    )
                    if cute.arch.vote_any_sync(new_anchor != anchor):
                        _prec_wait_for_pv(v_pipe, t0)
                        correction = Float32(1.0)
                        if new_anchor != anchor:
                            correction = cute.math.exp2(
                                (anchor - new_anchor) * LOG2_SCALE,
                                fastmath=True,
                            )
                        _prec_rescale_output(o_high_part, o_load, o_store, correction)
                        _prec_rescale_output(o_low_part, o_load, o_store, correction)
                        cute.arch.fence_view_async_tmem_store()
                        row_sum *= correction
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_slot.commit()
                    row_sum += tile_sum
                    anchor = new_anchor

                if cutlass.const_expr(trips % 2 != 0):
                    s_last_slot = s_get.wait_and_advance()
                    p_last_slot = p_put.acquire_and_advance()
                    last_anchor, last_sum = _prec_softmax_tile(
                        ts_0,
                        s_load,
                        s_last_slot,
                        p_high_0,
                        p_low_0,
                        p_store,
                        p_shape_reg,
                        seq - (trips - 1) * KEY_TILE,
                        anchor,
                        cutlass.const_expr(trips == 1),
                    )
                    if cutlass.const_expr(trips > 1):
                        if cute.arch.vote_any_sync(last_anchor != anchor):
                            _prec_wait_for_pv(v_pipe, trips - 2)
                            last_corr = Float32(1.0)
                            if last_anchor != anchor:
                                last_corr = cute.math.exp2(
                                    (anchor - last_anchor) * LOG2_SCALE,
                                    fastmath=True,
                                )
                            _prec_rescale_output(o_high_part, o_load, o_store, last_corr)
                            _prec_rescale_output(o_low_part, o_load, o_store, last_corr)
                            cute.arch.fence_view_async_tmem_store()
                            row_sum *= last_corr
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_last_slot.commit()
                    row_sum += last_sum
                    anchor = last_anchor

                p_put.tail()
                _prec_wait_for_pv(v_pipe, trips - 1)
                _prec_write_output(o_high_part, o_low_part, so, o_load, row_sum)
                store_ready.arrive_unaligned()
                release_tmem.wait_unaligned()
                tmem.free(pool.base_ptr)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if tid == 0:
            for i in cutlass.range_constexpr(barrier_count):
                prims.mbarrier_inval(barriers + i)
        cute.arch.sync_threads()

    # --- main kernel & dispatch (kf-O-VAE4-SDPA R1) ---
    @cute.jit
    def _load_pair(smem, vmnk, local_bytes: cutlass.Constexpr, stages: cutlass.Constexpr, single):
        return pipeline.PipelineTmaUmma.create(
            num_stages=stages,
            producer_group=single,
            consumer_group=single,
            tx_count=2 * local_bytes,
            barrier_storage=smem.allocate_array(Int64, 2 * stages),
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        )

    @cute.jit
    def _pair_tma_partition(atom, smem_tile, gmem_tile):
        return cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(smem_tile, 0, 3),
            cute.group_modes(gmem_tile, 0, 3),
        )

    @cute.jit
    def _allocate_operand(smem, layout):
        return smem.allocate_tensor(Float16, layout.outer, 128, layout.inner)

    @cute.jit
    def _multiply(mma, acc, a, b, accumulate):
        mma = mma.with_()
        mma.set(tcgen05.Field.ACCUMULATE, accumulate)
        for phase in cutlass.range_constexpr(cute.size(b, mode=[2])):
            cute.gemm(mma, acc, a[None, None, phase], b[None, None, phase], acc)
            if cutlass.const_expr(phase == 0):
                mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _multiply_value(mma, acc, prob, values, accumulate):
        mma = mma.with_()
        mma.set(tcgen05.Field.ACCUMULATE, accumulate)
        result = acc[None, 0, 0]
        desc_layout = cute.make_layout(1, stride=0)
        for phase in cutlass.range_constexpr(cute.size(values, mode=[2])):
            # Describe two full 32-channel SW64 panels. The N80 MMA reads only
            # 40 channels per CTA, including the first eight of the second panel.
            value = values[None, 0, phase]
            b_desc = tcgen05.make_umma_smem_desc(value.iterator, value.layout, "mn")
            b = cute.make_tensor(b_desc, desc_layout)
            cute.mma_atom_call(mma, result, prob[None, 0, phase], b, result)
            if cutlass.const_expr(phase == 0):
                mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _initialize_value_padding(values, tid, rank):
        # The V TMA fills just the first 32-channel panel of each stage.
        # Initialize the disjoint second panel once, before issuing any V TMA.
        pad = cute.make_tensor(
            values.iterator + VALUE_SHARD * KEY_TILE,
            cute.make_layout(
                (VALUE_SHARD, KEY_TILE, KV_STAGES), stride=(1, VALUE_SHARD, HEAD_DIM * KEY_TILE)
            ),
        )
        vectors_per_key = VALUE_SHARD // 8
        chunk = cute.make_rmem_tensor((8, 1), Float16)
        chunk.fill(Float16(0))
        if rank == 0 and tid % vectors_per_key == 0:
            chunk[0] = Float16(1)
        if tid < KEY_TILE * vectors_per_key:
            for stage in cutlass.range_constexpr(KV_STAGES):
                dst = cute.local_tile(
                    pad[None, None, stage], (8, 1), (tid % vectors_per_key, tid // vectors_per_key)
                )
                cute.autovec_copy(chunk, dst)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

    @cute.jit
    def _exp2_quadratic(x, y):
        # The low clamp is below the rounding threshold for an FP16 probability.
        z = (cute.arch.fmax(x, -32.0, nan=True), cute.arch.fmax(y, -32.0, nan=True))
        # Keep bit reconstruction in range. Inputs clamped at the
        # upper bound produce an infinite FP16 weight and fail the guard.
        z = (cute.arch.fmin(z[0], 17.0, nan=True), cute.arch.fmin(z[1], 17.0, nan=True))
        bias = (12582912.0, 12582912.0)
        biased_integer = cute.arch.add_packed_f32x2(z, bias, rnd="rn")
        integer = cute.arch.sub_packed_f32x2(biased_integer, bias, rnd="rn")
        fraction = cute.arch.sub_packed_f32x2(z, integer, rnd="rn")
        # Relative-error minimax fit for 2**fraction on [-0.5, 0.5].
        linear = cute.arch.fma_packed_f32x2(
            fraction,
            (0.238428936, 0.238428936),
            (0.703448006, 0.703448006),
            rnd="rn",
        )
        poly = cute.arch.fma_packed_f32x2(
            linear,
            fraction,
            (1.000443142, 1.000443142),
            rnd="rn",
        )
        # For these bounded normal FP32 values the integer scale is an
        # exact adjustment of the exponent field.
        x_result = poly[0].bitcast(Uint32) + (biased_integer[0].bitcast(Uint32) << 23)
        y_result = poly[1].bitcast(Uint32) + (biased_integer[1].bitcast(Uint32) << 23)
        return x_result.bitcast(Float32), y_result.bitcast(Float32)

    @cute.jit
    def _softmax_tile(
        base_score, load, s_pipe, s_state, p_shape, valid: cutlass.Constexpr, odd: cutlass.Constexpr
    ):
        half_layout = cute.make_layout((LOCAL_ROWS, KEY_TILE // 2))
        center = cute.composition(
            cute.make_tensor(base_score.iterator + 16, base_score.layout),
            half_layout,
        )
        outer = cute.composition(
            cute.make_tensor(base_score.iterator + (32 if odd else 0), base_score.layout),
            half_layout,
        )
        reg_shape = load.partition_D(center).shape
        middle_regs = cute.make_rmem_tensor(reg_shape, Float32)
        cute.copy(load, load.partition_S(center), middle_regs)
        cute.arch.fence_view_async_tmem_load()
        # QK can now replace the center; it never touches this tile's outer columns.
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            s_pipe.consumer_release(s_state)

        outer_regs = cute.make_rmem_tensor(reg_shape, Float32)
        cute.copy(load, load.partition_S(outer), outer_regs)
        cute.arch.fence_view_async_tmem_load()
        middle = cute.composition(middle_regs, cute.make_layout((KEY_TILE // 2,))).load()
        outside = cute.composition(outer_regs, cute.make_layout((KEY_TILE // 2,))).load()
        scores = cute.make_rmem_tensor((KEY_TILE,), Float32)
        for column in cutlass.range_constexpr(KEY_TILE // 2):
            if cutlass.const_expr(odd):
                scores[column] = middle[column]
                scores[column + KEY_TILE // 2] = outside[column]
            else:
                scores[column] = outside[column]
                scores[column + KEY_TILE // 2] = middle[column]
        score_v = scores.load()
        probs = cute.make_rmem_tensor(p_shape, Float16)
        if cutlass.const_expr(valid == KEY_TILE):
            exponent = score_v * LOG2_SCALE + FIXED_EXPONENT_BIAS
            exponentials = cute.make_rmem_tensor(p_shape, Float32)
            for column in cutlass.range_constexpr(0, KEY_TILE, 2):
                x, y = exponent[column], exponent[column + 1]
                if cutlass.const_expr(column % 16 in (2, 8, 14)):
                    exponentials[column], exponentials[column + 1] = _exp2_quadratic(x, y)
                else:
                    exponentials[column] = cute.math.exp2(x, fastmath=True)
                    exponentials[column + 1] = cute.math.exp2(y, fastmath=True)
            probs.store(exponentials.load().to(Float16))
        else:
            probs.fill(Float16(0))
            for column in cutlass.range_constexpr(valid):
                exponent = score_v[column] * LOG2_SCALE + FIXED_EXPONENT_BIAS
                probs[column] = Float16(cute.math.exp2(exponent, fastmath=True))
        return probs

    @cute.jit
    def _wait_retired(pipe, tile):
        completed = pipe.sync_object_empty.get_barrier(tile & (KV_STAGES - 1))
        cute.arch.mbarrier_wait(completed, (tile >> 2) & 1)

    @cute.jit
    def _write_output(tile, so, tload, warp_flags, warp, valid_row):
        load_layout = tload.partition_D(tile).shape
        # Column 32 accumulated P dot ones. Value channels resume at column 40.
        denom_layout = cute.composition(tile, cute.make_layout((LOCAL_ROWS, 1))).layout
        denom = cute.make_tensor(tile.iterator + VALUE_SHARD, denom_layout)
        denom_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(1)), Float32)
        tid, _, _ = cute.arch.thread_idx()
        denom_load = tcgen05.make_tmem_copy(denom_atom, denom).get_slice(tid)
        denom_regs = cute.make_rmem_tensor(denom_load.partition_D(denom).shape, Float32)
        cute.copy(denom_load, denom_load.partition_S(denom), denom_regs)
        cute.arch.fence_view_async_tmem_load()
        denominator = denom_regs[0]
        bad_row = valid_row and not (denominator >= 64.0 and denominator < Float32.inf)
        bad_warp = cute.arch.vote_any_sync(bad_row)
        with cute.arch.elect_one():
            warp_flags[warp] = Int32(bad_warp) * BAD_DENOM_BIT
        denominator_scale = cute.arch.rcp_approx(denominator)
        for column in cutlass.range_constexpr(HEAD_DIM // OUT_SUBTILE):
            offset = column * OUT_SUBTILE
            if cutlass.const_expr(offset >= VALUE_SHARD):
                offset += PADDING_COLS
            part = cute.make_tensor(tile.iterator + offset, tile.layout)
            result = cute.make_rmem_tensor(load_layout, Float32)
            cute.copy(tload, tload.partition_S(part), result)
            cute.arch.fence_view_async_tmem_load()
            packed = cute.make_rmem_tensor(load_layout, Float16)
            packed.store((result.load() * denominator_scale).to(Float16))
            smem_part = cute.local_tile(so, (LOCAL_ROWS, OUT_SUBTILE), (0, column))
            cute.autovec_copy(packed, tload.partition_D(smem_part))
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def _score_view(score, tile):
        return cute.make_tensor(score.iterator + (Int32(tile) & 1) * 16, score.layout)

    @cute.jit
    def _probability_view(prob, tile):
        pointer = cute.recast_ptr(prob.iterator, dtype=Float32)
        pointer += (Int32(tile) & 1) * 32
        return cute.make_tensor(cute.recast_ptr(pointer, dtype=Float16), prob.layout)

    @cute.jit
    def _probability_state(tile):
        tile = Int32(tile)
        return pipeline.PipelineState(2, tile, tile & 1, (tile >> 1) & 1)

    @cute.jit
    def _softmax_step(
        score,
        prob,
        load_score,
        store_prob,
        s_pipe,
        p_pipe,
        tile,
        valid: cutlass.Constexpr,
        odd: cutlass.Constexpr,
    ):
        score_read = _single_read(tile)
        s_pipe.consumer_wait(score_read)
        prob = _probability_view(prob, tile)
        probs = _softmax_tile(
            score,
            load_score,
            s_pipe,
            score_read,
            store_prob.partition_S(prob).shape,
            valid,
            odd,
        )
        cute.copy(store_prob, probs, store_prob.partition_D(prob))
        cute.arch.fence_view_async_tmem_store()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            p_pipe.producer_commit(_probability_state(tile))

    @cute.jit
    def _kv_state(tile, producer: cutlass.Constexpr):
        tile = Int32(tile)
        phase = (tile >> 2) & 1
        if cutlass.const_expr(producer):
            phase ^= 1
        return pipeline.PipelineState(KV_STAGES, tile, tile & (KV_STAGES - 1), phase)

    @cute.jit
    def _single_read(tile):
        tile = Int32(tile)
        return pipeline.PipelineState(1, tile, Int32(0), tile & 1)

    @cute.jit
    def _wait_score_read(s_pipe, tile):
        complete = s_pipe.sync_object_empty.get_barrier(0)
        cute.arch.mbarrier_wait(complete, Int32(tile) & 1)

    @cute.jit
    def _issue_scores(qk, score, query, keys, kv_pipe, s_pipe, tile):
        read = _kv_state(tile, False)
        kv_pipe.consumer_wait(read)
        if tile >= 2:
            # This score view overlaps the probabilities from two tiles earlier.
            _wait_retired(kv_pipe, tile - 2)
        _multiply(qk, _score_view(score, tile), query, keys[None, None, None, read.index], False)
        s_pipe.producer_commit(_single_read(tile))

    @cute.jit
    def _issue_values(pv, out, prob, values, kv_pipe, p_pipe, tile, accumulate):
        # QK waits for both operands before the score and probability handoffs.
        p_pipe.consumer_wait(_probability_state(tile))
        read = _kv_state(tile, False)
        _multiply_value(
            pv,
            out,
            _probability_view(prob, tile),
            values[None, None, None, read.index],
            accumulate,
        )
        kv_pipe.consumer_release(read)

    @cute.jit
    def _scan_retired_value(value_stages, stage, lane):
        operand_tile = (None, None, None)
        panel = cute.composition(
            value_stages[operand_tile + (stage,)],
            cute.make_layout((VALUE_SHARD, KEY_TILE)),
        )
        # V-empty follows the TMA-full wait and the paired PV completion.
        # Bridge the async and generic proxies before reading the retired tile.
        cute.arch.fence_proxy("async.shared", space="cta")
        flag = scan_value_panel(panel, lane, VALUE_SHARD, KEY_TILE)
        # The TMA warp may overwrite this exact stage after the scan converges.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        return flag

    @cute.jit
    def _main_pass(
        transfer,
        multiply,
        softmax,
        pipes,
        scan,
        warp,
        rank,
        seq: cutlass.Constexpr,
        scan_query_tiles: cutlass.Constexpr,
    ):
        kv_pipe, s_pipe, p_pipe = pipes
        trips = cute.ceil_div(seq, KEY_TILE)
        large = Int32(0)

        if warp == 5:
            atom_k, atom_v, kg_tma, ks_tma, vg_tma, vs_tma = transfer
            value_stages, qtile, lane = scan
            group_size = cute.ceil_div(trips, scan_query_tiles)
            scan_first = qtile * group_size
            scan_limit = scan_first + group_size
            for tile in cutlass.range(trips, unroll=1):
                write = _kv_state(tile, True)
                kv_pipe.producer_acquire(write)
                full = kv_pipe.producer_get_barrier(write)
                cute.copy(atom_k, kg_tma[None, tile], ks_tma[None, write.index], tma_bar_ptr=full)
                retired = tile - KV_STAGES
                if retired >= scan_first and retired < scan_limit and large == 0:
                    # The old stage is still live here, before the TMA overwrite.
                    large = _scan_retired_value(value_stages, write.index, lane)
                cute.copy(atom_v, vg_tma[None, tile], vs_tma[None, write.index], tma_bar_ptr=full)

            for pending in cutlass.range_constexpr(min(trips, KV_STAGES)):
                retired = trips - min(trips, KV_STAGES) + pending
                if retired >= scan_first and retired < scan_limit and large == 0:
                    _wait_retired(kv_pipe, retired)
                    large = _scan_retired_value(value_stages, retired & (KV_STAGES - 1), lane)
        elif warp == 4:
            if rank == 0:
                qk, pv, q_desc, k_desc, values, ts, tp, to = multiply
                _issue_scores(qk, ts, q_desc, k_desc, kv_pipe, s_pipe, Int32(0))
                groups = (trips - 1) // KV_STAGES
                for cycle in cutlass.range(groups, unroll=1):
                    for stage in cutlass.range_constexpr(KV_STAGES):
                        tile = cycle * KV_STAGES + stage
                        _wait_score_read(s_pipe, tile)
                        _issue_scores(qk, ts, q_desc, k_desc, kv_pipe, s_pipe, tile + 1)
                        _issue_values(pv, to, tp, values, kv_pipe, p_pipe, tile, tile != 0)
                for stage in cutlass.range_constexpr((trips - 1) % KV_STAGES):
                    tile = Int32(groups * KV_STAGES + stage)
                    _wait_score_read(s_pipe, tile)
                    _issue_scores(qk, ts, q_desc, k_desc, kv_pipe, s_pipe, tile + 1)
                    _issue_values(pv, to, tp, values, kv_pipe, p_pipe, tile, tile != 0)
                last_tile = trips - 1
                _wait_score_read(s_pipe, last_tile)
                _issue_values(pv, to, tp, values, kv_pipe, p_pipe, last_tile, trips > 1)
        else:
            ts, tp, s_load, p_store = softmax
            full_tiles = seq // KEY_TILE
            for pair in cutlass.range(full_tiles // 2, unroll=1):
                tile = pair * 2
                _softmax_step(
                    ts,
                    tp,
                    s_load,
                    p_store,
                    s_pipe,
                    p_pipe,
                    tile,
                    KEY_TILE,
                    False,
                )
                _softmax_step(
                    ts,
                    tp,
                    s_load,
                    p_store,
                    s_pipe,
                    p_pipe,
                    tile + 1,
                    KEY_TILE,
                    True,
                )
            if cutlass.const_expr(full_tiles % 2 != 0):
                _softmax_step(
                    ts,
                    tp,
                    s_load,
                    p_store,
                    s_pipe,
                    p_pipe,
                    Int32(full_tiles - 1),
                    KEY_TILE,
                    False,
                )
            if cutlass.const_expr(seq % KEY_TILE != 0):
                _softmax_step(
                    ts,
                    tp,
                    s_load,
                    p_store,
                    s_pipe,
                    p_pipe,
                    Int32(full_tiles),
                    seq % KEY_TILE,
                    full_tiles % 2 == 1,
                )
            _wait_retired(kv_pipe, trips - 1)
        return large

    @cute.jit
    def _main_body(
        qk,
        pv,
        v_tma_mma,
        atom_q,
        atom_k,
        atom_v,
        atom_o,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        padded_v_layout,
        o_layout,
        vmnk,
        flags: cute.Tensor,
        task_count: cute.Tensor,
        seq: cutlass.Constexpr,
        scan_query_tiles: cutlass.Constexpr,
        reset_task_count: cutlass.Constexpr,
    ):
        block_x, head, batch = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        group = (head, batch)
        qtile = block_x // 2

        if cutlass.const_expr(reset_task_count):
            if block_x == 0 and head == 0 and batch == 0 and tid == 0:
                task_count[0] = Int32(0)

        if warp == 5:
            cpasync.prefetch_descriptor(atom_q)
            cpasync.prefetch_descriptor(atom_k)
            cpasync.prefetch_descriptor(atom_v)
            cpasync.prefetch_descriptor(atom_o)

        smem = utils.SmemAllocator()
        single = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        paired_warps = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * LOCAL_ROWS // 32)

        q_bytes = cute.size_in_bytes(Float16, cute.select(q_layout, mode=[0, 1, 2]))
        k_bytes = cute.size_in_bytes(Float16, cute.select(k_layout, mode=[0, 1, 2]))
        v_bytes = cute.size_in_bytes(Float16, cute.select(v_layout, mode=[0, 1, 2]))
        q_pipe = _load_pair(smem, vmnk, q_bytes, 1, single)
        q_put = q_pipe.make_producer()
        kv_pipe = _load_pair(smem, vmnk, k_bytes + v_bytes, KV_STAGES, single)
        # The score barrier carries both QK completion and the completed TMEM loads.
        s_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=single,
            consumer_group=paired_warps,
            barrier_storage=smem.allocate_array(Int64, 2),
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        )
        p_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=2,
            producer_group=paired_warps,
            consumer_group=single,
            barrier_storage=smem.allocate_array(Int64, 4),
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        )

        tmem = utils.TmemAllocator(
            smem.allocate_array(Int32, 1),
            barrier_for_retrieve=pipeline.NamedBarrier(1, 6 * 32),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=smem.allocate_array(Int64, 1),
        )
        store_ready = pipeline.NamedBarrier(2, LOCAL_ROWS + 32)
        release_tmem = pipeline.NamedBarrier(3, LOCAL_ROWS)
        pipeline.pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)

        sq = _allocate_operand(smem, q_layout)
        sk = _allocate_operand(smem, k_layout)
        sv = _allocate_operand(smem, padded_v_layout)
        warp_flags = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
        v_tma_outer = cute.make_layout(
            v_layout.outer.shape,
            stride=(*v_layout.outer.stride[:3], HEAD_DIM * KEY_TILE),
        )
        sv_tma = cute.make_tensor(sv.iterator, v_tma_outer)
        so = cute.make_tensor(cute.recast_ptr(sq.iterator, o_layout.inner), o_layout.outer)
        qk_cta = qk.get_slice(rank)
        v_tma_cta = v_tma_mma.get_slice(rank)
        pipeline.pipeline_init_wait(cluster_shape_mn=vmnk)
        _initialize_value_padding(sv, tid, rank)
        tmem.allocate(TMEM_COLS)

        if warp == 5:
            q_g = cute.local_tile(gq, (QUERY_TILE, HEAD_DIM), (qtile, 0, group))
            qs_tma, qg_tma = _pair_tma_partition(atom_q, sq, qk_cta.partition_A(q_g))
            q_slot = q_put.acquire_and_advance()
            cute.copy(atom_q, qg_tma, qs_tma[None, q_slot.index], tma_bar_ptr=q_slot.barrier)

        tmem.wait_for_alloc()
        base = tmem.retrieve_ptr()
        tmem.relinquish_alloc_permit()
        s_shape = qk.partition_shape_C((QUERY_TILE, KEY_TILE))
        p_shape = pv.partition_shape_A((QUERY_TILE, KEY_TILE))
        o_shape = pv.partition_shape_C((QUERY_TILE, PV_COLS))
        # Two score views share the center 16 of 48 signal columns. Each
        # probability occupies its own outer 16 columns. O80 follows.
        ts = cute.make_tensor(base, qk.make_fragment_C(s_shape).layout)
        tp = cute.make_tensor(
            cute.recast_ptr(base, dtype=Float16), pv.make_fragment_A(p_shape).layout
        )
        to = cute.make_tensor(base + SIGNAL_COLS, pv.make_fragment_C(o_shape).layout)

        k_g = cute.local_tile(gk, (KEY_TILE, HEAD_DIM), (None, 0, group))
        v_g = cute.local_tile(gv, (HEAD_DIM, KEY_TILE), (0, None, group))
        ks_tma, kg_tma = _pair_tma_partition(atom_k, sk, qk_cta.partition_B(k_g))
        vs_tma, vg_tma = _pair_tma_partition(atom_v, sv_tma, v_tma_cta.partition_B(v_g))
        stage = (None, None, None)
        q_desc = qk_cta.make_fragment_A(sq)[stage + (0,)]
        k_desc = qk_cta.make_fragment_B(sk)
        q_read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        if warp == 4 and rank == 0:
            q_pipe.consumer_wait(q_read)

        s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), Float32)
        p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(8)), Float16)
        o_load_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(OUT_SUBTILE)), Float32
        )
        to_part = cute.composition(to, cute.make_layout((LOCAL_ROWS, OUT_SUBTILE)))
        s_part = cute.composition(ts, cute.make_layout((LOCAL_ROWS, KEY_TILE // 2)))
        s_load = tcgen05.make_tmem_copy(s_atom, s_part).get_slice(tid % LOCAL_ROWS)
        p_store = tcgen05.make_tmem_copy(p_atom, tp).get_slice(tid % LOCAL_ROWS)
        o_load = tcgen05.make_tmem_copy(o_load_atom, to_part).get_slice(tid % LOCAL_ROWS)
        transfer = (atom_k, atom_v, kg_tma, ks_tma, vg_tma, vs_tma)
        multiply = (qk, pv, q_desc, k_desc, sv, ts, tp, to)
        softmax = (ts, tp, s_load, p_store)
        pipes = (kv_pipe, s_pipe, p_pipe)
        scan = (sv_tma, qtile, tid & 31)
        range_flag = _main_pass(
            transfer, multiply, softmax, pipes, scan, warp, rank, seq, scan_query_tiles
        )

        if warp == 5:
            o_g = cute.local_tile(go, (LOCAL_ROWS, HEAD_DIM), (block_x, 0, group))
            os_tma, og_tma = cpasync.tma_partition(
                atom_o,
                0,
                cute.make_layout(1),
                cute.group_modes(so, 0, 2),
                cute.group_modes(o_g, 0, 2),
            )
            store_ready.wait_unaligned()
            if tid % 32 == 0:
                for w in cutlass.range_constexpr(4):
                    range_flag |= warp_flags[w]
                flags[batch, head, qtile * 2 + rank] = range_flag
            if block_x * LOCAL_ROWS < seq:
                cute.copy(atom_o, os_tma, og_tma)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)
            # Drain all multicast KV arrivals before this CTA releases SMEM.
            kv_pipe.producer_tail(_kv_state(cute.ceil_div(seq, KEY_TILE), True))
        elif warp < 4:
            valid_row = block_x * LOCAL_ROWS + tid < seq
            _write_output(to_part, so, o_load, warp_flags, warp, valid_row)
            store_ready.arrive_unaligned()
            release_tmem.wait_unaligned()
            tmem.free(base)

    @cute.jit
    def _make_main_arguments(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor):
        batch, seq, _, _ = q.shape
        sd = cute.make_layout(
            (seq, HEAD_DIM, (HEADS, batch)),
            stride=(HEADS * HEAD_DIM, 1, (HEAD_DIM, seq * HEADS * HEAD_DIM)),
        )
        ds = cute.select(sd, mode=[1, 0, 2])
        q = cute.make_tensor(q.iterator, sd)
        k = cute.make_tensor(k.iterator, sd)
        v = cute.make_tensor(v.iterator, ds)
        out = cute.make_tensor(out.iterator, sd)

        qk_tile = (QUERY_TILE, KEY_TILE, HEAD_DIM)
        pv_tile = (QUERY_TILE, PV_COLS, KEY_TILE)
        v_tma_tile = (QUERY_TILE, HEAD_DIM, KEY_TILE)
        pair = tcgen05.CtaGroup.TWO
        major_k = tcgen05.OperandMajorMode.K
        qk = sm100.make_trivial_tiled_mma(
            Float16,
            Float16,
            major_k,
            major_k,
            Float32,
            pair,
            qk_tile[:2],
        )
        pv = sm100.make_trivial_tiled_mma(
            Float16,
            Float16,
            major_k,
            tcgen05.OperandMajorMode.MN,
            Float32,
            pair,
            pv_tile[:2],
            tcgen05.OperandSource.TMEM,
        )
        v_tma_mma = sm100.make_trivial_tiled_mma(
            Float16,
            Float16,
            major_k,
            tcgen05.OperandMajorMode.MN,
            Float32,
            pair,
            v_tma_tile[:2],
            tcgen05.OperandSource.TMEM,
        )
        vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (qk.thr_id.shape,))
        q_layout = sm100.make_smem_layout_a(qk, qk_tile, Float16, 1)
        k_layout = sm100.make_smem_layout_b(qk, qk_tile, Float16, KV_STAGES)
        v_layout = sm100.make_smem_layout_b(v_tma_mma, v_tma_tile, Float16, KV_STAGES)
        value_atom = sm100.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.MN_SW64, Float16)
        padded_v_layout = tcgen05.tile_to_mma_shape(
            value_atom,
            ((HEAD_DIM, 16), 1, KEY_TILE // 16, KV_STAGES),
            order=(2, 1, 3),
        )
        o_tile = (LOCAL_ROWS, HEAD_DIM)
        o_atom = sm100.make_smem_layout_atom(
            sm100.get_smem_layout_atom_ab(major_k, Float16, o_tile),
            Float16,
        )
        o_layout = cute.tile_to_shape(o_atom, o_tile, order=(0, 1))
        op = cpasync.CopyBulkTensorTileG2SOp(pair)
        aq, gq = cute.nvgpu.make_tiled_tma_atom_A(
            op,
            q,
            cute.select(q_layout, mode=[0, 1, 2]),
            qk_tile,
            qk,
            vmnk.shape,
        )
        ak, gk = cute.nvgpu.make_tiled_tma_atom_B(
            op,
            k,
            cute.select(k_layout, mode=[0, 1, 2]),
            qk_tile,
            qk,
            vmnk.shape,
        )
        av, gv = cute.nvgpu.make_tiled_tma_atom_B(
            op,
            v,
            cute.select(v_layout, mode=[0, 1, 2]),
            v_tma_tile,
            v_tma_mma,
            vmnk.shape,
        )
        ao, go = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out, o_layout, o_tile
        )
        return (
            qk,
            pv,
            v_tma_mma,
            aq,
            ak,
            av,
            ao,
            gq,
            gk,
            gv,
            go,
            q_layout,
            k_layout,
            v_layout,
            padded_v_layout,
            o_layout,
            vmnk,
        )

    @cute.kernel
    def _kf_vae_sdpa_d64_attention(
        qk,
        pv,
        v_tma_mma,
        atom_q,
        atom_k,
        atom_v,
        atom_o,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        padded_v_layout,
        o_layout,
        vmnk,
        flags: cute.Tensor,
        task_count: cute.Tensor,
        seq: cutlass.Constexpr,
        reset_task_count: cutlass.Constexpr,
    ):
        _main_body(
            qk,
            pv,
            v_tma_mma,
            atom_q,
            atom_k,
            atom_v,
            atom_o,
            gq,
            gk,
            gv,
            go,
            q_layout,
            k_layout,
            v_layout,
            padded_v_layout,
            o_layout,
            vmnk,
            flags,
            task_count,
            seq,
            cute.ceil_div(seq, QUERY_TILE),
            reset_task_count,
        )

    @cute.kernel
    def _kf_vae_sdpa_d64_mixed_attention(
        qk,
        pv,
        v_tma_mma,
        atom_q,
        atom_k,
        atom_v,
        atom_o,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        padded_v_layout,
        o_layout,
        vmnk,
        tail_qk,
        tail_pv,
        tail_atom_k,
        tail_atom_q,
        tail_atom_v,
        tail_gk,
        tail_gq,
        tail_gv,
        tail_k_layout,
        tail_q_layout,
        tail_v_layout,
        tail_p_layout,
        tail_vmnk,
        out: cute.Tensor,
        flags: cute.Tensor,
        task_count: cute.Tensor,
        seq: cutlass.Constexpr,
        tail_rows: cutlass.Constexpr,
        reset_task_count: cutlass.Constexpr,
    ):
        block_x, _, _ = cute.arch.block_idx()
        query_tile = cute.arch.make_warp_uniform(block_x // 2)
        if query_tile < seq // QUERY_TILE:
            _main_body(
                qk,
                pv,
                v_tma_mma,
                atom_q,
                atom_k,
                atom_v,
                atom_o,
                gq,
                gk,
                gv,
                go,
                q_layout,
                k_layout,
                v_layout,
                padded_v_layout,
                o_layout,
                vmnk,
                flags,
                task_count,
                seq,
                seq // QUERY_TILE,
                reset_task_count,
            )
        else:
            transposed_tail_body(
                tail_qk,
                tail_pv,
                tail_atom_k,
                tail_atom_q,
                tail_atom_v,
                tail_gk,
                tail_gq,
                tail_gv,
                tail_k_layout,
                tail_q_layout,
                tail_v_layout,
                tail_p_layout,
                tail_vmnk,
                out,
                flags,
                seq,
                tail_rows,
                1,
            )

    @cute.kernel
    def _kf_vae_sdpa_d64_compact_flags_q8(
        flags: cute.Tensor,
        task_count: cute.Tensor,
        task_queue: cute.Tensor,
    ):
        """Compact `(batch, 32, 16)` repair flags into a flat queue of packed `(head_task << 4) | qt`.

        1 CTA per batch item (`block = 128`, 4 threads per head). Each thread issues ONE
        128-bit `ld.global.nc.v4.u32` (covering 4 rank flags = 2 query tiles), combines across
        its 4-lane head group via register-only `shfl.sync.bfly`, and early-exits the warp
        with ZERO atomics when all 8 heads in the warp are clean.
        """
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h = tid >> 2  # 0..31
        q = tid & 3  # 0..3 -> columns 4*q .. 4*q+3 -> query tiles 2*q, 2*q+1

        base_addr = flags.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
            ((b * HEADS + h) * 16 + q * 4) * 4
        )  # pyrefly: ignore[missing-attribute]
        f0, f1, f2, f3 = _ld_v4_i32_nc(base_addr)

        local_v = (f0 | f1 | f2 | f3) & Int32(V_RANGE_BIT)
        bad_a = Int32(((f0 | f1) & Int32(BAD_DENOM_BIT)) != Int32(0))
        bad_b = Int32(((f2 | f3) & Int32(BAD_DENOM_BIT)) != Int32(0))
        local_bad = (bad_a << (q * Int32(2))) | (bad_b << (q * Int32(2) + Int32(1)))

        # Butterfly reduction within each 4-lane head group (all 32 lanes execute uniformly).
        v_all = local_v | _shfl_bfly_i32(local_v, Int32(1))
        v_all = v_all | _shfl_bfly_i32(v_all, Int32(2))
        bad_all = local_bad | _shfl_bfly_i32(local_bad, Int32(1))
        bad_all = bad_all | _shfl_bfly_i32(bad_all, Int32(2))

        mask = bad_all
        if v_all != Int32(0):
            mask = Int32(0xFF)
        if cute.arch.vote_any_sync(mask != Int32(0)):
            if q == Int32(0) and mask != Int32(0):
                n_head = _popc_i32(mask)
                pos = _atomic_add_u32(
                    task_count.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                    n_head,
                )
                head_code = (Int32(b) * Int32(HEADS) + Int32(h)) << Int32(4)
                for qt in cutlass.range_constexpr(8):
                    if ((mask >> Int32(qt)) & Int32(1)) != Int32(0):
                        task_queue[pos] = head_code | Int32(qt)
                        pos = pos + Int32(1)

    @cute.kernel
    def _kf_vae_sdpa_d64_compact_flags_generic(
        flags: cute.Tensor,
        task_count: cute.Tensor,
        task_queue: cute.Tensor,
        query_tiles: cutlass.Constexpr,
    ):
        """Generic flag compaction for `query_tiles != 8` (1 <= query_tiles <= 16)."""
        b, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        large_value, bad_ranks = head_repair_flags(flags, b, h)
        if tid == 0 and (large_value or bad_ranks != Int32(0)):
            mask = Int32(0)
            for qt in cutlass.range_constexpr(query_tiles):
                bad_tile = ((bad_ranks >> (qt * 2)) & 3) != 0
                if large_value or bad_tile:
                    mask = mask | (Int32(1) << Int32(qt))
            if mask != Int32(0):
                n_head = _popc_i32(mask)
                pos = _atomic_add_u32(
                    task_count.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                    n_head,
                )
                head_code = (Int32(b) * Int32(HEADS) + Int32(h)) << Int32(4)
                for qt in cutlass.range_constexpr(query_tiles):
                    if ((mask >> Int32(qt)) & Int32(1)) != Int32(0):
                        task_queue[pos] = head_code | Int32(qt)
                        pos = pos + Int32(1)

    @cute.kernel
    def _kf_vae_sdpa_d64_precise_dispatch_compact(
        qk,
        pv,
        tq,
        tk,
        tv,
        to,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        o_layout,
        vmnk,
        task_count: cute.Tensor,
        task_queue: cute.Tensor,
        seq: cutlass.Constexpr,
        worker_count: cutlass.Constexpr,
        use_pipelined: cutlass.Constexpr,
    ):
        """O(1)-clean-layer compact-queue persistent cluster dispatcher for Pass-2 repair.

        Reads a single cached scalar `n_tasks = task_count[0]`:
          - When `n_tasks == 0` (the ~72% clean VAE attention layers), every cluster exits
            immediately without scanning the flag tensor at all.
          - When `n_tasks > 0`, clusters stride `cluster_id, cluster_id + worker_count, ...`
            across `task_queue[0..n_tasks-1]` with zero scanning overhead and exact
            2-CTA cluster lockstep.
        """
        block_x, _, _ = cute.arch.block_idx()
        cluster_id = cute.arch.make_warp_uniform(Int32(block_x // 2))
        n_tasks = cute.arch.make_warp_uniform(task_count[0])
        for idx in cutlass.range(cluster_id, n_tasks, worker_count, unroll=1):
            packed = cute.arch.make_warp_uniform(task_queue[idx])
            head_task = packed >> Int32(4)
            query_tile = packed & Int32(0xF)
            batch = head_task // HEADS
            head = head_task % HEADS
            if cutlass.const_expr(use_pipelined):
                precise_attention_body_pipelined(
                    qk,
                    pv,
                    tq,
                    tk,
                    tv,
                    to,
                    gq,
                    gk,
                    gv,
                    go,
                    q_layout,
                    k_layout,
                    v_layout,
                    o_layout,
                    vmnk,
                    seq,
                    query_tile,
                    head,
                    batch,
                )
            else:
                precise_attention_body(
                    qk,
                    pv,
                    tq,
                    tk,
                    tv,
                    to,
                    gq,
                    gk,
                    gv,
                    go,
                    q_layout,
                    k_layout,
                    v_layout,
                    o_layout,
                    vmnk,
                    seq,
                    query_tile,
                    head,
                    batch,
                )

    @cute.jit
    def _chunk8_has_any_flag(flags, head_base, head_count, lane):
        """Scan 8 consecutive heads (8 x 16 int32 = 512 B) across 32 warp lanes."""
        sub_head = lane >> 2  # 0..7
        col_base = (lane & 3) * 4  # 0, 4, 8, 12
        ht = head_base + sub_head
        acc = Int32(0)
        if ht < head_count:
            b = ht // HEADS
            h = ht % HEADS
            acc = (
                flags[b, h, col_base]
                | flags[b, h, col_base + 1]
                | flags[b, h, col_base + 2]
                | flags[b, h, col_base + 3]
            )
        return cute.arch.warp_redux_sync(acc, "or") != 0

    @cute.kernel
    def _kf_vae_sdpa_d64_precise_dispatch(
        qk,
        pv,
        tq,
        tk,
        tv,
        to,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        o_layout,
        vmnk,
        flags: cute.Tensor,
        seq: cutlass.Constexpr,
        head_count: cutlass.Constexpr,
        worker_count: cutlass.Constexpr,
    ):
        block_x, _, _ = cute.arch.block_idx()
        query_tiles = cute.ceil_div(seq, QUERY_TILE)
        for head_task in cutlass.range(block_x // 2, head_count, worker_count, unroll=1):
            batch = head_task // HEADS
            head = head_task % HEADS
            large_value, bad_ranks = head_repair_flags(flags, batch, head)
            if large_value or bad_ranks != 0:
                for query_tile in cutlass.range(query_tiles, unroll=1):
                    # The two bits represent the two CTAs in this query pair.
                    bad_tile = ((bad_ranks >> (query_tile * 2)) & 3) != 0
                    if large_value or bad_tile:
                        precise_attention_body(
                            qk,
                            pv,
                            tq,
                            tk,
                            tv,
                            to,
                            gq,
                            gk,
                            gv,
                            go,
                            q_layout,
                            k_layout,
                            v_layout,
                            o_layout,
                            vmnk,
                            seq,
                            query_tile,
                            head,
                            batch,
                        )

    @cute.kernel
    def _kf_vae_sdpa_d64_precise_dispatch_tile_parallel(
        qk,
        pv,
        tq,
        tk,
        tv,
        to,
        gq,
        gk,
        gv,
        go,
        q_layout,
        k_layout,
        v_layout,
        o_layout,
        vmnk,
        flags: cute.Tensor,
        seq: cutlass.Constexpr,
        head_count: cutlass.Constexpr,
        worker_count: cutlass.Constexpr,
    ):
        """Zero-atomic deterministic (head, query_tile)-parallel persistent cluster dispatcher."""
        block_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & 31
        cluster_id = cute.arch.make_warp_uniform(Int32(block_x // 2))
        query_tiles = cute.ceil_div(seq, QUERY_TILE)
        task_slot = Int32(0)

        if cutlass.const_expr(query_tiles == 8):
            chunk_count = (head_count + 7) // 8
            for chunk_idx in cutlass.range(chunk_count, unroll=1):
                head_base = chunk_idx * 8
                if _chunk8_has_any_flag(flags, head_base, head_count, lane):
                    for sub in cutlass.range(8, unroll=1):
                        head_task = head_base + sub
                        if head_task < head_count:
                            batch = head_task // HEADS
                            head = head_task % HEADS
                            large_value, bad_ranks = head_repair_flags(flags, batch, head)
                            if large_value or bad_ranks != 0:
                                for query_tile in cutlass.range(query_tiles, unroll=1):
                                    bad_tile = ((bad_ranks >> (query_tile * 2)) & 3) != 0
                                    if large_value or bad_tile:
                                        if task_slot == cluster_id:
                                            precise_attention_body(
                                                qk,
                                                pv,
                                                tq,
                                                tk,
                                                tv,
                                                to,
                                                gq,
                                                gk,
                                                gv,
                                                go,
                                                q_layout,
                                                k_layout,
                                                v_layout,
                                                o_layout,
                                                vmnk,
                                                seq,
                                                query_tile,
                                                head,
                                                batch,
                                            )
                                        task_slot = task_slot + Int32(1)
                                        if task_slot == Int32(worker_count):
                                            task_slot = Int32(0)
        else:
            for head_task in cutlass.range(head_count, unroll=1):
                batch = head_task // HEADS
                head = head_task % HEADS
                large_value, bad_ranks = head_repair_flags(flags, batch, head)
                if large_value or bad_ranks != 0:
                    for query_tile in cutlass.range(query_tiles, unroll=1):
                        bad_tile = ((bad_ranks >> (query_tile * 2)) & 3) != 0
                        if large_value or bad_tile:
                            if task_slot == cluster_id:
                                precise_attention_body(
                                    qk,
                                    pv,
                                    tq,
                                    tk,
                                    tv,
                                    to,
                                    gq,
                                    gk,
                                    gv,
                                    go,
                                    q_layout,
                                    k_layout,
                                    v_layout,
                                    o_layout,
                                    vmnk,
                                    seq,
                                    query_tile,
                                    head,
                                    batch,
                                )
                            task_slot = task_slot + Int32(1)
                            if task_slot == Int32(worker_count):
                                task_slot = Int32(0)

    class _KfVaeSdpaLauncher:
        def __init__(self, precise_mode: str = "compact_pipelined", max_clusters: int = 152):
            self.precise_mode = str(precise_mode)
            self.max_clusters = max(1, int(max_clusters))

        @cute.jit
        def __call__(
            self,
            q: cute.Tensor,
            k: cute.Tensor,
            v: cute.Tensor,
            out: cute.Tensor,
            flags: cute.Tensor,
            task_count: cute.Tensor,
            task_queue: cute.Tensor,
            stream: CUstream,
        ):
            batch, seq, _, _ = q.shape
            tail = seq % QUERY_TILE
            query_tiles = cute.ceil_div(seq, QUERY_TILE)
            use_compact = (
                self.precise_mode in ("compact_pipelined", "compact") and query_tiles <= 16
            )
            use_pipelined = self.precise_mode == "compact_pipelined"
            main_arguments = _make_main_arguments(q, k, v, out)
            if cutlass.const_expr(seq >= QUERY_TILE and 0 < tail <= 8):
                tail_arguments = make_tail_arguments(q, k, v, tail, 1)
                _kf_vae_sdpa_d64_mixed_attention(
                    *main_arguments,
                    *tail_arguments,
                    out,
                    flags,
                    task_count,
                    seq,
                    tail,
                    use_compact,
                ).launch(
                    grid=(2 * query_tiles, HEADS, batch),
                    block=(192, 1, 1),
                    cluster=(2, 1, 1),
                    preferred_smem_carveout=100,
                    smem_merge_branch_allocs=True,
                    stream=stream,
                )
            else:
                _kf_vae_sdpa_d64_attention(
                    *main_arguments,
                    flags,
                    task_count,
                    seq,
                    use_compact,
                ).launch(
                    grid=(2 * query_tiles, HEADS, batch),
                    block=(192, 1, 1),
                    cluster=(2, 1, 1),
                    preferred_smem_carveout=100,
                    smem_merge_branch_allocs=True,
                    stream=stream,
                )

            (
                qk,
                _,
                pv_value,
                tq,
                tk,
                tv,
                to,
                gq,
                gk,
                gv,
                go,
                q_layout,
                k_layout,
                v_layout,
                _,
                o_layout,
                vmnk,
            ) = main_arguments
            head_count = batch * HEADS
            if cutlass.const_expr(use_compact):
                if cutlass.const_expr(query_tiles == 8):
                    _kf_vae_sdpa_d64_compact_flags_q8(
                        flags,
                        task_count,
                        task_queue,
                    ).launch(
                        grid=(batch, 1, 1),
                        block=(128, 1, 1),
                        stream=stream,
                    )
                else:
                    _kf_vae_sdpa_d64_compact_flags_generic(
                        flags,
                        task_count,
                        task_queue,
                        query_tiles,
                    ).launch(
                        grid=(batch, HEADS, 1),
                        block=(32, 1, 1),
                        stream=stream,
                    )
                worker_count = min(head_count * query_tiles, self.max_clusters)
                _kf_vae_sdpa_d64_precise_dispatch_compact(
                    qk,
                    pv_value,
                    tq,
                    tk,
                    tv,
                    to,
                    gq,
                    gk,
                    gv,
                    go,
                    q_layout,
                    k_layout,
                    v_layout,
                    o_layout,
                    vmnk,
                    task_count,
                    task_queue,
                    seq,
                    worker_count,
                    use_pipelined,
                ).launch(
                    grid=(2 * worker_count, 1, 1),
                    block=(192, 1, 1),
                    cluster=(2, 1, 1),
                    stream=stream,
                )
            elif cutlass.const_expr(self.precise_mode != "stock"):
                worker_count = min(head_count * query_tiles, self.max_clusters)
                _kf_vae_sdpa_d64_precise_dispatch_tile_parallel(
                    qk,
                    pv_value,
                    tq,
                    tk,
                    tv,
                    to,
                    gq,
                    gk,
                    gv,
                    go,
                    q_layout,
                    k_layout,
                    v_layout,
                    o_layout,
                    vmnk,
                    flags,
                    seq,
                    head_count,
                    worker_count,
                ).launch(
                    grid=(2 * worker_count, 1, 1),
                    block=(192, 1, 1),
                    cluster=(2, 1, 1),
                    stream=stream,
                )
            else:
                worker_count = min(head_count, 296)
                _kf_vae_sdpa_d64_precise_dispatch(
                    qk,
                    pv_value,
                    tq,
                    tk,
                    tv,
                    to,
                    gq,
                    gk,
                    gv,
                    go,
                    q_layout,
                    k_layout,
                    v_layout,
                    o_layout,
                    vmnk,
                    flags,
                    seq,
                    head_count,
                    worker_count,
                ).launch(
                    grid=(2 * worker_count, 1, 1),
                    block=(192, 1, 1),
                    cluster=(2, 1, 1),
                    stream=stream,
                )

    _launch = _KfVaeSdpaLauncher(precise_mode="compact_pipelined", max_clusters=152)

_KF_VAE_SDPA_COMPILED: dict[tuple[int, int, int, str, int], Any] = {}
_PRECISE_MODE_ENV = "TRTLLM_H3_VAE_SDPA_PRECISE_MODE"
_PRECISE_CLUSTERS_ENV = "TRTLLM_H3_VAE_SDPA_PRECISE_CLUSTERS"


def _resolve_precise_mode(precise_mode: str | None = None) -> str:
    raw = (
        precise_mode
        if precise_mode is not None
        else os.environ.get(
            _PRECISE_MODE_ENV,
            "compact_pipelined",
        )
    )
    normalized = str(raw).strip().lower()
    if normalized in ("stock", "head_serial", "serial"):
        return "stock"
    if normalized in ("tile_parallel", "tile-parallel", "r2"):
        return "tile_parallel"
    if normalized in ("compact", "compact_unpipelined"):
        return "compact"
    return "compact_pipelined"


def _resolve_precise_max_clusters(device: torch.device, max_clusters: int | None = None) -> int:
    if max_clusters is not None and int(max_clusters) > 0:
        return int(max_clusters)
    raw = os.environ.get(_PRECISE_CLUSTERS_ENV, "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    try:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        if sm_count > 0:
            return sm_count
    except Exception:  # noqa: BLE001
        pass
    return 152


def vae_sdpa_kf_available() -> bool:
    """Return whether the SM100+ CuTe-DSL Video VAE D=64 attention kernel is available."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() >= 100


def cleanup_vae_sdpa_kf_caches() -> None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        devs = {k[0] for k in _KF_VAE_SDPA_COMPILED}
        for dev_idx in devs:
            torch.cuda.current_stream(dev_idx).synchronize()
    _KF_VAE_SDPA_COMPILED.clear()


def _ensure_aligned_16(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous() and (t.data_ptr() % 16) == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _get_compiled(
    device: torch.device,
    batch: int,
    seq: int,
    *,
    precise_mode: str | None = None,
    max_clusters: int | None = None,
):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    mode = _resolve_precise_mode(precise_mode)
    clusters = 296 if mode == "stock" else _resolve_precise_max_clusters(device, max_clusters)
    key = (dev_idx, int(batch), int(seq), mode, int(clusters))
    fn = _KF_VAE_SDPA_COMPILED.get(key)
    if fn is None:
        with torch.cuda.device(device):
            query_tiles = (seq + QUERY_TILE - 1) // QUERY_TILE
            example = make_fake_compact_tensor(
                Float16,
                (batch, seq, HEADS, HEAD_DIM),
                stride_order=(3, 2, 1, 0),
                assumed_align=16,
            )
            example_flags = make_fake_compact_tensor(
                Int32,
                (batch, HEADS, 2 * query_tiles),
                stride_order=(2, 1, 0),
                assumed_align=16,
            )
            example_task_count = make_fake_compact_tensor(
                Int32,
                (1,),
                stride_order=(0,),
                assumed_align=16,
            )
            example_task_queue = make_fake_compact_tensor(
                Int32,
                (max(1, batch * HEADS * query_tiles),),
                stride_order=(0,),
                assumed_align=16,
            )
            launcher = _KfVaeSdpaLauncher(
                precise_mode=mode,
                max_clusters=clusters,
            )
            fn = cute.compile(
                launcher,
                example,
                example,
                example,
                example,
                example_flags,
                example_task_count,
                example_task_queue,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _KF_VAE_SDPA_COMPILED[key] = fn
            logger.info(
                f"H3KfVaeSdpaD64[dev={dev_idx}]: compiled kf-O-VAE4-SDPA R3 "
                f"(batch={batch}, seq={seq}, heads={HEADS}, dim={HEAD_DIM}, "
                f"precise_mode={mode}, max_clusters={clusters})."
            )
    return fn


def warmup_vae_sdpa_kf_d64(
    device: torch.device,
    batch: int,
    seq: int,
    *,
    precise_mode: str | None = None,
    max_clusters: int | None = None,
) -> None:
    """Pre-compile the CuTe executable outside CUDA graph capture."""
    if vae_sdpa_kf_available():
        _get_compiled(
            device,
            batch,
            seq,
            precise_mode=precise_mode,
            max_clusters=max_clusters,
        )


def vae_sdpa_kf_d64_cute_with_mode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    precise_mode: str | None = None,
    max_clusters: int | None = None,
) -> torch.Tensor:
    """Direct helper for A/B benchmarking compact_pipelined / compact / tile_parallel / stock modes."""
    batch, seq, _, _ = q.shape
    if batch == 0 or seq == 0:
        return q.new_empty(q.shape)
    q_c = _ensure_aligned_16(q)
    k_c = _ensure_aligned_16(k)
    v_c = _ensure_aligned_16(v)
    out = torch.empty_like(q_c)
    query_tiles = (seq + QUERY_TILE - 1) // QUERY_TILE
    flags = torch.empty((batch, HEADS, 2 * query_tiles), dtype=torch.int32, device=q_c.device)
    task_count = torch.empty((1,), dtype=torch.int32, device=q_c.device)
    task_queue = torch.empty(
        (max(1, batch * HEADS * query_tiles),), dtype=torch.int32, device=q_c.device
    )
    fn = _get_compiled(
        q_c.device,
        batch,
        seq,
        precise_mode=precise_mode,
        max_clusters=max_clusters,
    )
    with torch.cuda.device(q_c.device):
        fn(q_c, k_c, v_c, out, flags, task_count, task_queue)
    return out


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_kf_vae_sdpa_d64_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_sdpa_kf_d64_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Harvested SM100 CuTe-DSL FP16 Video VAE D=64 NHD attention (CUDA-graph capture safe)."""
    batch, seq, num_heads, head_dim = q.shape
    if batch == 0 or seq == 0:
        return q.new_empty(q.shape)

    if (
        _CUTE_DSL_AVAILABLE
        and q.is_cuda
        and k.device == q.device
        and v.device == q.device
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and v.dtype == torch.float16
        and num_heads == KF_VAE_SDPA_HEADS
        and head_dim == KF_VAE_SDPA_HEAD_DIM
        and seq <= KF_VAE_SDPA_MAX_SEQ_LEN
        and get_sm_version() >= 100
    ):
        q_c = _ensure_aligned_16(q)
        k_c = _ensure_aligned_16(k)
        v_c = _ensure_aligned_16(v)
        out = torch.empty_like(q_c)
        query_tiles = (seq + QUERY_TILE - 1) // QUERY_TILE
        flags = torch.empty((batch, HEADS, 2 * query_tiles), dtype=torch.int32, device=q_c.device)
        task_count = torch.empty((1,), dtype=torch.int32, device=q_c.device)
        task_queue = torch.empty(
            (max(1, batch * HEADS * query_tiles),),
            dtype=torch.int32,
            device=q_c.device,
        )
        fn = _get_compiled(q_c.device, batch, seq)
        with torch.cuda.device(q_c.device):
            fn(q_c, k_c, v_c, out, flags, task_count, task_queue)
        return out

    out_bhsd = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
    )
    return out_bhsd.transpose(1, 2).contiguous()


@vae_sdpa_kf_d64_cute.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(q)
