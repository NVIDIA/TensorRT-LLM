# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 BF16-query attention over E4M3 pages with FP32 split outputs and log-normalizers."""

from collections.abc import Callable
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda_exp
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from . import paged_attention_ptx as P
from .paged_verify_launch import (
    HEAD_DIM,
    HEADS,
    MAX_UNITS,
    PAGE,
    PARTIAL_WORDS,
    QUERY_ROWS,
    compile_paged_read,
    compile_single_tep16,
    paged_read_args,
    workspace_shape,
)
from .small_projection_ptx import tma_load_2d

PAGES_PER_TILE = 4
TILE = PAGE * PAGES_PER_TILE  # 128
MAX_QT = 10
CONTEXT_TILE_ROWS = 16
MAX_REQUESTS = 32  # One lane per request in the partition scan.
K_STAGES = 2
V_STAGES = 2
SOFTMAX_WARPS = 4
DEQUANT_WARPS = 4
IDLE_WARP = 12
TMA_K_WARP = 13
TMA_V_WARP = 14
MMA_WARP = 15
WARPS = 16
THREADS = 32 * WARPS
REG_SOFTMAX = 224
REG_DEQUANT = 120
REG_TMA_MMA = 48

RESCALE = 16.0
BAR_TMEM = 1
NEG_BIG = -1e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
SW128_ROW = 128
HALF_BYTES = TILE * SW128_ROW

# The FP32 output and LSE share a 16-byte-aligned slot for vector copies.
SLOT_F = PARTIAL_WORDS
SLOT_BYTES = 4 * SLOT_F
LSE_F = HEAD_DIM  # 128
MERGE_WARPS = 16

TMEM_Q = 0
TMEM_S = HEAD_DIM // 2
TMEM_O = TMEM_S + 2 * TILE


class _Geometry:
    def __init__(
        self,
        num_ctas: int,
        hkv: int,
        q_tokens: int,
        multi_reqs: bool,
        heads_per_kv: int,
    ):
        assert num_ctas >= 1 and hkv >= 1 and 1 <= q_tokens <= MAX_QT
        self.num_ctas = num_ctas
        self.hkv = hkv
        self.q_tokens = q_tokens
        self.multi_reqs = multi_reqs
        # Adjacent CTAs read adjacent heads of each physical page during attention-DP verification.
        self.interleave_heads = hkv == 8 and q_tokens == QUERY_ROWS
        self.partial_grid = (hkv, num_ctas, 1) if self.interleave_heads else (num_ctas, hkv, 1)
        # A third E4M3 stage overlaps page transfers with conversion and attention.
        self.fp8_stages = 3 if self.interleave_heads else 2
        self.heads_per_kv = heads_per_kv
        self.q_rows = q_tokens * HEADS
        self.softmax_warps = (self.q_rows + 31) // 32

    @cute.jit
    def _meta(self, workspace):
        return cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Int32)
            + self.hkv * HEADS * self.num_ctas * MAX_QT * SLOT_F,
            cute.make_layout((2, MAX_REQUESTS), stride=(MAX_REQUESTS, 1)),
        )


class PagedVerifyPartials(_Geometry):
    @cute.kernel
    def kernel(
        self,
        kv_tmap: cutlass.GridConstant[cuda_exp.TensorMap],
        q,
        block_table,
        seq_lens,
        workspace,
        scale_log2: Float32,
    ):
        thread_idx, _, _ = cute.arch.thread_idx()
        if const_expr(self.interleave_heads):
            kv_head, cta_idx, _ = cute.arch.block_idx()
        else:
            cta_idx, kv_head, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        MULTI_REQS = self.multi_reqs
        if const_expr(MULTI_REQS):
            req, first_cta, num_ctas, seq_len = self._split(seq_lens, cta_idx)
        else:
            req, first_cta, num_ctas = Int32(0), Int32(0), Int32(self.num_ctas)
            seq_len = seq_lens[0]
        total_tiles = (seq_len + TILE - 1) // TILE
        cta = cta_idx - first_cta
        active = total_tiles
        if const_expr(MULTI_REQS):
            active = cutlass.min(num_ctas, total_tiles)
        if cta >= active:
            nvvm.exit()

        alloc = cutlass.memory.SmemAllocator()
        tile_elems = TILE * HEAD_DIM
        ring = alloc.allocate_tensor(
            Float8E4M3FN,
            cute.make_layout((tile_elems, 2, self.fp8_stages)),
            byte_alignment=1024,
        )
        k_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, K_STAGES)), byte_alignment=1024
        )
        v_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, V_STAGES)), byte_alignment=1024
        )
        s_tmem_base = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        fp8_k_full_mbar = alloc.allocate_array(Int64, self.fp8_stages, byte_alignment=8)
        fp8_k_empty_mbar = alloc.allocate_array(Int64, self.fp8_stages, byte_alignment=8)
        fp8_v_full_mbar = alloc.allocate_array(Int64, self.fp8_stages, byte_alignment=8)
        fp8_v_empty_mbar = alloc.allocate_array(Int64, self.fp8_stages, byte_alignment=8)
        k_full_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        k_empty_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        v_full_mbar = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
        v_empty_mbar = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
        s_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_lo_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_hi_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_done_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        q_full_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)
        o_read_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)

        softmax_threads = self.softmax_warps * 32
        base_t = total_tiles // num_ctas
        rem_t = total_tiles % num_ctas
        first_tile = Int32(0)
        num_tiles = Int32(0)
        if cta < rem_t:
            first_tile = cta * (base_t + Int32(1))
            num_tiles = base_t + Int32(1)
        else:
            first_tile = rem_t * (base_t + Int32(1)) + (cta - rem_t) * base_t
            num_tiles = base_t

        if warp == Int32(TMA_V_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.fp8_stages):
                    cute.arch.mbarrier_init(fp8_k_full_mbar + s, 1)
                    cute.arch.mbarrier_init(fp8_k_empty_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(fp8_v_full_mbar + s, 1)
                    cute.arch.mbarrier_init(fp8_v_empty_mbar + s, DEQUANT_WARPS * 32)
                for s in cutlass.range_constexpr(K_STAGES):
                    cute.arch.mbarrier_init(k_full_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(k_empty_mbar + s, 1)
                for s in cutlass.range_constexpr(V_STAGES):
                    cute.arch.mbarrier_init(v_full_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(v_empty_mbar + s, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full_mbar + b, 1)
                    cute.arch.mbarrier_init(p_lo_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(p_hi_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(o_done_mbar + b, 1)
                cute.arch.mbarrier_init(q_full_mbar, softmax_threads)
                cute.arch.mbarrier_init(o_read_mbar, softmax_threads)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        new_from = seq_len - self.q_tokens
        tmem_bar_threads = 32 * (self.softmax_warps + 1)
        stage = cute.make_tensor(
            cute.recast_ptr(ring.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows)),
        )
        k_mbars = (fp8_k_full_mbar, fp8_k_empty_mbar, k_full_mbar, k_empty_mbar)
        v_mbars = (fp8_v_full_mbar, fp8_v_empty_mbar, v_full_mbar, v_empty_mbar)
        tma_args = (ring, kv_tmap, block_table, req, kv_head, seq_len, num_tiles, first_tile)
        dequant_args = (ring, lane, num_tiles, first_tile, seq_len)

        if warp == Int32(TMA_K_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(*tma_args, k_mbars, 0)
        elif warp == Int32(TMA_V_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(*tma_args, v_mbars, 1)
        elif warp == Int32(MMA_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            P.tmem_alloc(s_tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            P.fence_before_thread_sync()
            cute.arch.barrier_arrive(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            tbase = s_tmem_base[0]
            cute.arch.mbarrier_wait(q_full_mbar, 0)
            P.fence_after_thread_sync()
            qk_mbars = (k_full_mbar, k_empty_mbar, s_full_mbar)
            pv_mbars = (v_full_mbar, v_empty_mbar, p_lo_full_mbar, p_hi_full_mbar, o_done_mbar)
            self._issue_qk(k_smem, tbase, Int32(0), *qk_mbars)
            for i in range(num_tiles - 1):
                self._issue_qk(k_smem, tbase, i + 1, *qk_mbars)
                self._issue_pv(v_smem, tbase, i, *pv_mbars)
            self._issue_pv(v_smem, tbase, num_tiles - 1, *pv_mbars)
            cute.arch.mbarrier_wait(o_read_mbar, 0)
            P.fence_after_thread_sync()
            P.tmem_dealloc()
        elif warp == Int32(IDLE_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
        elif warp >= Int32(SOFTMAX_WARPS + DEQUANT_WARPS):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            dw = warp - Int32(SOFTMAX_WARPS + DEQUANT_WARPS)
            self._dequant_loop(*dequant_args, v_smem, dw, v_mbars, 1)
        elif warp >= Int32(SOFTMAX_WARPS):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            dw = warp - Int32(SOFTMAX_WARPS)
            self._dequant_loop(*dequant_args, k_smem, dw, k_mbars, 0)
        else:
            # All four warps must acquire registers, including those with no query rows.
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            if warp < Int32(self.softmax_warps):
                if const_expr(MULTI_REQS):
                    if (kv_head == Int32(0)) & (cta == Int32(0)) & (thread_idx == Int32(0)):
                        meta = self._meta(workspace)
                        meta[0, req] = first_cta
                        meta[1, req] = active
                cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
                P.fence_after_thread_sync()
                softmax_mbars = (
                    q_full_mbar,
                    s_full_mbar,
                    p_lo_full_mbar,
                    p_hi_full_mbar,
                    o_done_mbar,
                )
                self._softmax(
                    stage,
                    s_tmem_base[0],
                    q,
                    req,
                    kv_head,
                    warp,
                    lane,
                    num_tiles,
                    first_tile,
                    new_from,
                    scale_log2,
                    softmax_mbars,
                )
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(o_read_mbar)
                cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=softmax_threads)
                words = SLOT_F * self.q_rows
                src = cute.make_tensor(
                    cute.recast_ptr(ring.iterator, dtype=Float32), cute.make_layout(words)
                )
                cta_global = kv_head * Int32(self.num_ctas) + cta_idx
                dst = cute.make_tensor(
                    cute.recast_ptr(workspace.iterator, dtype=Float32)
                    + cute.assume(cta_global * words, divby=4),
                    cute.make_layout(words),
                )
                copy = cute.make_copy_atom(CopyUniversalOp(), Float32, num_bits_per_copy=128)
                for i in cutlass.range_constexpr(
                    (words // 4 + softmax_threads - 1) // softmax_threads
                ):
                    idx = thread_idx + i * softmax_threads
                    if idx < words // 4:
                        tmp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cute.copy(copy, cute.local_tile(src, (4,), (idx,)), tmp)
                        cute.copy(copy, tmp, cute.local_tile(dst, (4,), (idx,)))

    @cute.jit
    def _split(self, seq_lens, cta):
        lane = cute.arch.lane_idx()
        reqs = seq_lens.shape[0]
        seq_len = Int32(0)
        if lane < reqs:
            seq_len = seq_lens[lane]
        tiles = (seq_len + TILE - 1) // TILE
        total = cutlass.max(cute.arch.warp_reduction_sum(tiles), Int32(1))
        slots = Int32(self.num_ctas) - reqs + Int32(1)
        n = cutlass.min(tiles, (tiles * slots + total - 1) // total)
        end = n
        for k in cutlass.range_constexpr(5):
            v = cute.arch.shuffle_sync_up(end, 1 << k)
            end += cutlass.select_(lane >= Int32(1 << k), v, Int32(0))
        first = end - n
        hit = cute.arch.vote_ballot_sync((cta >= first) & (cta < end))
        req = cutlass.max(Int32(31) - Int32(cute.arch.clz(hit)), Int32(0))
        n = cutlass.select_(hit != Int32(0), n, Int32(0))
        uniform = cute.arch.make_warp_uniform
        n = uniform(cute.arch.shuffle_sync(n, req))
        first = uniform(cute.arch.shuffle_sync(first, req))
        seq_len = uniform(cute.arch.shuffle_sync(seq_len, req))
        return uniform(req), first, n, seq_len

    @cute.jit
    def _tma_loop(
        self,
        ring,
        kv_tmap,
        block_table,
        req,
        kv_head,
        seq_len,
        num_tiles,
        first_tile,
        mbars,
        kv,
    ) -> None:
        full_mbar, empty_mbar = mbars[0], mbars[1]
        tmap_addr = kv_tmap.get_ptr().toint()
        last_page = (seq_len - Int32(1)) // Int32(PAGE)
        for i in range(num_tiles):
            s = i % self.fp8_stages
            tile = first_tile + i
            mbar = full_mbar + s
            if i >= self.fp8_stages:
                cute.arch.mbarrier_wait(empty_mbar + s, ((i // self.fp8_stages) - 1) & 1)
            dst_base = ring[None, kv, s].iterator.toint()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, TILE * HEAD_DIM)
                for p in cutlass.range_constexpr(PAGES_PER_TILE):
                    page_idx = cutlass.min(tile * Int32(PAGES_PER_TILE) + Int32(p), last_page)
                    blk = block_table[req, kv, page_idx]
                    row = (blk * Int32(self.hkv) + kv_head) * Int32(PAGE)
                    tma_load_2d(
                        dst_base + Int32(p * PAGE * HEAD_DIM),
                        tmap_addr,
                        Int32(0),
                        row,
                        mbar.toint(),
                    )

    @cute.jit
    def _dequant_loop(
        self, ring, lane, num_tiles, first_tile, seq_len, dst_smem, dw, mbars, kv
    ) -> None:
        fp8_full_mbar, fp8_empty_mbar, full_mbar, empty_mbar = mbars
        stages = K_STAGES if const_expr(kv == 0) else V_STAGES

        def chunks(ptr, n):
            return cute.make_tensor(
                cute.recast_ptr(ptr, dtype=Uint32),
                cute.make_layout((4, 8, TILE, 2, n), stride=(1, 4, 32, 32 * TILE, 64 * TILE)),
            )

        src = chunks(ring.iterator, self.fp8_stages)[None, None, None, kv, None]
        dst = chunks(dst_smem.iterator, stages)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)

        c8 = lane & 7
        half = c8 >> 2
        rk = (lane >> 3) ^ half
        c2 = (c8 & 3) << 1
        key0 = 32 * dw + rk
        fp8 = cute.make_rmem_tensor(cute.make_layout((4, 8)), Uint32)
        bf16 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)

        for i in range(num_tiles):
            fs = i % self.fp8_stages
            s = i % stages
            tile = first_tile + i
            cute.arch.mbarrier_wait(fp8_full_mbar + fs, (i // self.fp8_stages) & 1)
            for j in cutlass.range_constexpr(8):
                key = key0 + 4 * j
                ch = c8 ^ rk ^ (4 * (j & 1))
                cute.copy(cp16, src[None, ch, key, fs], fp8[None, j])
            cute.arch.mbarrier_arrive(fp8_empty_mbar + fs)

            if i >= stages:
                cute.arch.mbarrier_wait(empty_mbar + s, ((i // stages) - 1) & 1)
            store = (cp16, fp8, bf16, dst[None, None, None, half, s], key0, rk, c2)
            if (tile + 1) * TILE <= seq_len:
                self._store_bf16(store, tile, seq_len, False)
            else:
                self._store_bf16(store, tile, seq_len, True)
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(full_mbar + s)

    def _store_bf16(self, store, tile, seq_len, zero_tail: bool) -> None:
        cp16, fp8, bf16, dst, key0, rk, c2 = store
        for j in range(8):
            key = key0 + 4 * j
            rx = rk ^ (4 * (j & 1))
            valid = tile * TILE + key < seq_len
            for h in range(2):
                for k in range(2):
                    w = fp8[2 * h + k, j]
                    if zero_tail:
                        w = Uint32(cutlass.select_(valid, w, Uint32(0)))
                    bf16[2 * k], bf16[2 * k + 1] = P.e4m3x4_to_bf16x4(w)
                cute.copy(cp16, bf16, dst[None, (c2 + h) ^ rx, key])

    @cute.jit
    def _issue_qk(self, k_smem, tbase, i, k_full_mbar, k_empty_mbar, s_full_mbar) -> None:
        ks = i % K_STAGES
        b = i % 2
        cute.arch.mbarrier_wait(k_full_mbar + ks, (i // K_STAGES) & 1)
        P.fence_after_thread_sync()
        idesc = P.make_bf16_idesc(TILE, TILE, transpose_a=False, transpose_b=False)
        k_stage = Int32(k_smem[None, ks].iterator.toint())
        s_tmem = tbase + TMEM_S + b * TILE
        for h in cutlass.range_constexpr(2):
            k_desc = P.make_sdesc_128b_swizzle(0) | Uint64(
                ((k_stage + h * HALF_BYTES) >> 4) & 0x3FFF
            )
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(h > 0 or k > 0) else Int32(0)
                P.mma_ts_f16(s_tmem, tbase + TMEM_Q + 32 * h + 8 * k, k_desc + 2 * k, idesc, acc)
        P.commit(k_empty_mbar + ks)
        P.commit(s_full_mbar + b)

    @cute.jit
    def _issue_pv(
        self,
        v_smem,
        tbase,
        i,
        v_full_mbar,
        v_empty_mbar,
        p_lo_full_mbar,
        p_hi_full_mbar,
        o_done_mbar,
    ) -> None:
        vs = i % V_STAGES
        b = i % 2
        phase_p = (i // 2) & 1
        cute.arch.mbarrier_wait(p_lo_full_mbar + b, phase_p)
        cute.arch.mbarrier_wait(v_full_mbar + vs, (i // V_STAGES) & 1)
        P.fence_after_thread_sync()
        idesc = P.make_bf16_idesc(TILE, TILE, transpose_a=False, transpose_b=True)
        v_stage = Int32(v_smem[None, vs].iterator.toint())
        v_desc = P.make_sdesc_128b_swizzle(HALF_BYTES) | Uint64((v_stage >> 4) & 0x3FFF)
        p_tmem = tbase + TMEM_S + b * TILE
        for k in cutlass.range_constexpr(4):
            acc = Int32(1) if const_expr(k > 0) else Int32(i > 0)
            P.mma_ts_f16(tbase + TMEM_O, p_tmem + 8 * k, v_desc + 128 * k, idesc, acc)
        cute.arch.mbarrier_wait(p_hi_full_mbar + b, phase_p)
        P.fence_after_thread_sync()
        for k in cutlass.range_constexpr(4, 8):
            P.mma_ts_f16(tbase + TMEM_O, p_tmem + 8 * k, v_desc + 128 * k, idesc, Int32(1))
        P.commit(v_empty_mbar + vs)
        P.commit(o_done_mbar + b)

    @cute.jit
    def _update_max(self, tmax, tmem_lane0, tbase, i, valid_row, neg_max, row_sum, o_done_mbar):
        delta = Float32(0.0)
        need = (tmax > Float32(RESCALE)) if i > 0 else Boolean(True)
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if i == 0:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                delta = -m_new
                neg_max = delta
            else:
                m_cur = -neg_max
                m_new = cute.arch.fmax(m_cur + tmax, m_cur)
                delta = m_cur - m_new
                c_scale = cute.math.exp2(delta, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                prev = i - 1
                cute.arch.mbarrier_wait(o_done_mbar + prev % 2, (prev // 2) & 1)
                P.fence_after_thread_sync()
                for c in cutlass.range_constexpr(4):
                    o_col = tbase + TMEM_O + 32 * c
                    o_vals = P.tmem_ld(tmem_lane0, o_col, "32x32b", 32)
                    P.wait_ld()
                    P.tmem_st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                P.wait_st()
        return delta, neg_max, row_sum

    def _exp_store_p(self, scores, tmem_lane0, s_col, row_sum, p_lo_full_mbar):
        p = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        p_bf16 = cute.make_rmem_tensor(cute.make_layout((32,)), BFloat16)
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(4):
            for g in range(4):
                for e in range(0, 8, 2):
                    x0, x1 = scores(32 * c + 8 * g + e)
                    p[e] = cute.math.exp2(x0, fastmath=True)
                    p[e + 1] = cute.math.exp2(x1, fastmath=True)
                    sum0, sum1 = cute.arch.add_packed_f32x2((sum0, sum1), (p[e], p[e + 1]))
                cute.local_tile(p_bf16, (8,), (g,)).store(p.load().to(BFloat16))
            P.tmem_st(tmem_lane0, s_col + 16 * c, "32x32b", 16, p_bf16)
            if c == 1:
                P.wait_st()
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(p_lo_full_mbar)
        return row_sum + (sum0 + sum1)

    @cute.jit
    def _softmax(
        self,
        parts,
        tbase,
        q,
        req,
        kv_head,
        warp,
        lane,
        num_tiles,
        first_tile,
        new_from,
        scale_log2,
        mbars,
    ) -> None:
        q_full_mbar, s_full_mbar, p_lo_full_mbar, p_hi_full_mbar, o_done_mbar = mbars
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        r_clamped = cutlass.min(r, Int32(self.q_rows - 1))
        token = r // HEADS
        tok_clamped = r_clamped // HEADS
        head_clamped = r_clamped % HEADS
        if const_expr(self.heads_per_kv < HEADS):
            # A replicated KV head leaves the upper query rows of each MMA tile unused.
            valid_row = valid_row & (head_clamped < Int32(self.heads_per_kv))
            head_clamped = cutlass.min(head_clamped, Int32(self.heads_per_kv - 1))
        quad = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)

        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )
        frag = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), BFloat16)
        q_row_stride = q.stride[0]
        q_off = (req * Int32(self.q_tokens) + tok_clamped) * q_row_stride + (
            kv_head * Int32(self.heads_per_kv) + head_clamped
        ) * Int32(HEAD_DIM)
        src = cute.make_tensor(
            q.iterator + cute.assume(q_off, divby=HEAD_DIM),
            cute.make_layout((HEAD_DIM,), stride=(1,)),
        )
        cute.copy(g2r, cute.flat_divide(src, (16,)), cute.flat_divide(frag, (16,)))
        words = cute.recast_tensor(frag, Float32)
        buf = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for c in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(16):
                buf[k] = cutlass.select_(valid_row, words[16 * c + k], Float32(0.0))
            P.tmem_st(tmem_lane0, tbase + TMEM_Q + 16 * c, "32x32b", 16, buf)
        P.wait_st()
        P.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(q_full_mbar)

        neg_max = Float32(0.0)
        row_sum = Float32(0.0)
        s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)
        row_lim = new_from + token

        for i in range(num_tiles):
            b = i % 2
            s_col = tbase + TMEM_S + b * TILE
            cute.arch.mbarrier_wait(s_full_mbar + b, (i // 2) & 1)
            P.fence_after_thread_sync()
            tile_start = (first_tile + i) * TILE

            v0, m0 = P.tmem_ld_red_max(tmem_lane0, s_col, 64)
            v1, m1 = P.tmem_ld_red_max(tmem_lane0, s_col + 64, 64)
            P.wait_ld()
            raw_max = cute.arch.fmax(m0, m1)
            vs = [v0, v1]

            if tile_start + TILE > new_from:
                last_visible = row_lim - tile_start
                tmax = Float32(NEG_INF)
                for c in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(0, 32, 2):
                        k = 32 * c + e
                        x0, x1 = cute.arch.fma_packed_f32x2(
                            (vs[k // 64][k % 64], vs[k // 64][k % 64 + 1]),
                            (scale_log2, scale_log2),
                            (neg_max, neg_max),
                        )
                        x0 = cutlass.select_(last_visible >= k, x0, Float32(NEG_INF))
                        x1 = cutlass.select_(last_visible >= k + 1, x1, Float32(NEG_INF))
                        s[k] = x0
                        s[k + 1] = x1
                        tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                delta, neg_max, row_sum = self._update_max(
                    tmax, tmem_lane0, tbase, i, valid_row, neg_max, row_sum, o_done_mbar
                )
                for k in cutlass.range_constexpr(0, TILE, 2):
                    s[k], s[k + 1] = cute.arch.add_packed_f32x2((s[k], s[k + 1]), (delta, delta))
                row_sum = self._exp_store_p(
                    lambda k: (s[k], s[k + 1]),
                    tmem_lane0,
                    s_col,
                    row_sum,
                    p_lo_full_mbar + b,
                )
            else:
                _, neg_max, row_sum = self._update_max(
                    raw_max * scale_log2 + neg_max,
                    tmem_lane0,
                    tbase,
                    i,
                    valid_row,
                    neg_max,
                    row_sum,
                    o_done_mbar,
                )

                def scaled(k, vs=vs, neg_max=neg_max):
                    v = vs[k // 64]
                    return cute.arch.fma_packed_f32x2(
                        (v[k % 64], v[k % 64 + 1]),
                        (scale_log2, scale_log2),
                        (neg_max, neg_max),
                    )

                row_sum = self._exp_store_p(scaled, tmem_lane0, s_col, row_sum, p_lo_full_mbar + b)
            P.wait_st()
            P.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(p_hi_full_mbar + b)

        slot = parts[None, r_clamped]
        last = num_tiles - 1
        cute.arch.mbarrier_wait(o_done_mbar + last % 2, (last // 2) & 1)
        P.fence_after_thread_sync()
        inv_sum = cutlass.select_(
            row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
        )
        ovs = [P.tmem_ld(tmem_lane0, tbase + TMEM_O + 64 * c, "32x32b", 64) for c in range(2)]
        P.wait_ld()
        vals = cute.make_tensor(slot.iterator, cute.make_layout(HEAD_DIM))
        for c in cutlass.range_constexpr(2):
            o_vals = ovs[c]
            if valid_row:
                for e in cutlass.range_constexpr(16):
                    quad[0], quad[1] = cute.arch.mul_packed_f32x2(
                        (o_vals[4 * e], o_vals[4 * e + 1]), (inv_sum, inv_sum)
                    )
                    quad[2], quad[3] = cute.arch.mul_packed_f32x2(
                        (o_vals[4 * e + 2], o_vals[4 * e + 3]), (inv_sum, inv_sum)
                    )
                    cute.local_tile(vals, (4,), (16 * c + e,)).store(quad.load())
        if valid_row:
            slot[LSE_F] = cutlass.select_(
                row_sum > Float32(0.0),
                cute.math.log2(row_sum, fastmath=True) - neg_max,
                Float32(NEG_BIG),
            )


class PagedVerifyReduce(_Geometry):
    @cute.kernel
    def kernel(self, seq_lens, out, workspace):
        thread_idx, _, _ = cute.arch.thread_idx()
        row, req, kv_head = cute.arch.block_idx()
        warp = thread_idx >> 5
        lane = thread_idx & 31
        MULTI_REQS = self.multi_reqs
        if const_expr(MULTI_REQS):
            meta = self._meta(workspace)
            first_cta = meta[0, req]
            n = cutlass.select_(seq_lens[req] > Int32(0), meta[1, req], Int32(0))
        else:
            first_cta = Int32(0)
            n = cutlass.min(Int32(self.num_ctas), (seq_lens[0] + TILE - 1) // TILE)
        parts = cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows, self.num_ctas, self.hkv)),
        )
        token = row // self.heads_per_kv
        head = row % self.heads_per_kv
        rows = parts[None, token * HEADS + head, None, kv_head]
        per_warp = (self.num_ctas + MERGE_WARPS - 1) // MERGE_WARPS
        vbuf = cute.make_rmem_tensor(cute.make_layout((4, per_warp)), Float32)
        vbuf.fill(0.0)
        lses = cute.make_rmem_tensor(cute.make_layout(per_warp), Float32)
        lses.fill(NEG_BIG)
        for k in cutlass.range_constexpr(per_warp):
            c = warp + Int32(MERGE_WARPS * k)
            if c < n:
                col = rows[None, first_cta + c].iterator
                lses[k] = Float32(cute.arch.load(col + LSE_F, Float32, cop="cg"))
                v = cute.arch.load(
                    col + 4 * lane, ir.VectorType.get([4], Float32.mlir_type), cop="cg"
                )
                vbuf[None, k].store(cute.TensorSSA(v, (4,), Float32))
        mx = lses.load().reduce(cute.ReductionOp.MAX, Float32(NEG_BIG), 0)
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acc.fill(0.0)
        weight_sum = Float32(0.0)
        for k in cutlass.range_constexpr(per_warp):
            w = cute.math.exp2(lses[k] - mx, fastmath=True)
            w = cutlass.select_(warp + Int32(MERGE_WARPS * k) < n, w, Float32(0.0))
            weight_sum = weight_sum + w
            acc.store(acc.load() + vbuf[None, k].load() * w)
        alloc = cutlass.memory.SmemAllocator()
        red = alloc.allocate_tensor(
            Float32, cute.make_layout((HEAD_DIM + 4, MERGE_WARPS)), byte_alignment=16
        )
        cute.local_tile(red[None, warp], (4,), (lane,)).store(acc.load())
        if lane == Int32(0):
            red[HEAD_DIM, warp] = mx
            red[HEAD_DIM + 1, warp] = weight_sum
        cute.arch.barrier()
        if warp == Int32(0):
            m = red[HEAD_DIM, lane % MERGE_WARPS]
            s = red[HEAD_DIM + 1, lane % MERGE_WARPS]
            m_all = cute.arch.warp_reduction_max(m)
            f = cutlass.select_(
                lane < MERGE_WARPS, cute.math.exp2(m - m_all, fastmath=True), Float32(0)
            )
            tot = cute.arch.warp_reduction_sum(f * s)
            res = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            res.fill(0.0)
            for wi in cutlass.range_constexpr(MERGE_WARPS):
                part = cute.local_tile(red[None, wi], (4,), (lane,)).load()
                res.store(res.load() + part * cute.arch.shuffle_sync(f, wi))
            inv = cutlass.select_(tot > Float32(0.0), cute.arch.rcp_approx(tot), Float32(0.0))
            if const_expr(MULTI_REQS):
                token += req * Int32(self.q_tokens)
            dst = cute.local_tile(
                out[token, kv_head * Int32(self.heads_per_kv) + head, None], (4,), (lane,)
            )
            dst.store((res.load() * inv).to(BFloat16))


PagedVerifyPartials.kernel.set_name_prefix(
    PagedVerifyPartials.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
PagedVerifyReduce.kernel.set_name_prefix(
    PagedVerifyReduce.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class _PagedVerify(_Geometry):
    def __init__(self, num_ctas: int, hkv: int, rows: int, multi: bool, heads_per_kv: int) -> None:
        super().__init__(num_ctas, hkv, rows, multi, heads_per_kv)
        self.partials = PagedVerifyPartials(num_ctas, hkv, rows, multi, heads_per_kv)
        self.merge = PagedVerifyReduce(num_ctas, hkv, rows, multi, heads_per_kv)

    @cute.jit
    def __call__(
        self,
        q,
        kv,
        block_table,
        seq_lens,
        out,
        workspace,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ):
        kv_tmap = cuda_exp.create_tensor_map_tiled(
            global_address=kv.iterator.toint(),
            dtype=Uint8,
            global_dims=[HEAD_DIM, kv.shape[0] * self.hkv * PAGE],
            global_strides=[HEAD_DIM // 16],
            box_dims=[HEAD_DIM, PAGE],
            swizzle=cuda_exp.TensorMapSwizzle.s128b,
        )
        self.partials.kernel(kv_tmap, q, block_table, seq_lens, workspace, scale_log2).launch(
            grid=self.partial_grid,
            block=(THREADS, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )
        self.merge.kernel(seq_lens, out, workspace).launch(
            grid=(self.q_tokens * self.heads_per_kv, seq_lens.shape[0], self.hkv),
            block=(32 * MERGE_WARPS, 1, 1),
            stream=stream,
        )


def _compile(
    q_tokens: int, multi_reqs: bool, hkv: int, num_ctas: int, heads_per_kv: int
) -> Callable[..., None]:
    hq = hkv * heads_per_kv
    reqs_dim = cute.sym_int32() if multi_reqs else 1
    tok_dim = cute.sym_int32() if multi_reqs else q_tokens
    q_fake = make_fake_tensor(
        BFloat16,
        (tok_dim, hq, HEAD_DIM),
        (cute.sym_int64(), HEAD_DIM, 1),
        assumed_align=32,
    )
    out_fake = make_fake_tensor(
        BFloat16,
        (tok_dim, hq, HEAD_DIM),
        (hq * HEAD_DIM, HEAD_DIM, 1),
        assumed_align=32,
    )
    kv_fake = make_fake_tensor(
        Uint8,
        (cute.sym_int32(), hkv, PAGE, HEAD_DIM),
        (hkv * PAGE * HEAD_DIM, PAGE * HEAD_DIM, HEAD_DIM, 1),
        assumed_align=32,
    )
    bt_fake = make_fake_tensor(
        Int32,
        (reqs_dim, 2, cute.sym_int32()),
        (cute.sym_int64(), cute.sym_int64(), 1),
    )
    sl_fake = make_fake_tensor(Int32, (reqs_dim,), (cute.sym_int64(),))
    ws_fake = make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16)
    return cute.compile(
        _PagedVerify(num_ctas, hkv, q_tokens, multi_reqs, heads_per_kv),
        q_fake,
        kv_fake,
        bt_fake,
        sl_fake,
        out_fake,
        ws_fake,
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


@dataclass(frozen=True)
class PagedVerifyPlan:
    """Fixed programs and private scratch for one serialized attention stream at one query width."""

    rows: int
    kv_heads: int
    heads_per_kv: int
    workspace: torch.Tensor
    single: Callable[..., None]
    batched: Callable[..., None]

    @classmethod
    def for_dp_generation(cls, device: torch.device, *, enable_pdl: bool) -> "PagedVerifyPlan":
        """Share one fixed-width program and its partials across all generation batch sizes."""
        return cls._for_dp(device, QUERY_ROWS, 8, enable_pdl=enable_pdl)

    @classmethod
    def for_context_tiles(cls, values: torch.Tensor) -> "PagedVerifyPlan | None":
        """Reuse the idle BF16 value scratch for one head and 128 causal tiles."""
        if (
            not values.is_cuda
            or values.dtype != torch.bfloat16
            or not values.is_contiguous()
            or values.data_ptr() % 16
        ):
            raise ValueError("Shared context attention needs contiguous CUDA BF16 scratch")
        ctas = torch.cuda.get_device_properties(values.device).multi_processor_count
        rows = CONTEXT_TILE_ROWS
        words = (ctas + MAX_UNITS - 1) * rows * HEADS * PARTIAL_WORDS
        if values.nbytes < 4 * words:
            return None
        partials = values.view(-1)[: 2 * words].view(torch.float32)
        return cls._for_dp(values.device, rows, 1, enable_pdl=False, partials=partials)

    @classmethod
    def _for_dp(
        cls,
        device: torch.device,
        rows: int,
        kv_heads: int,
        *,
        enable_pdl: bool,
        partials: torch.Tensor | None = None,
    ) -> "PagedVerifyPlan":
        if device.type != "cuda":
            raise ValueError("Attention DP requires a CUDA device")
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare paged attention on SM103 before capture")
            ctas = torch.cuda.get_device_properties(device).multi_processor_count
            stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
            read = compile_paged_read(rows, ctas, stream, kv_heads=kv_heads, pdl=enable_pdl)
            if partials is None:
                partials = torch.empty(
                    workspace_shape(ctas, MAX_UNITS), dtype=torch.float32, device=device
                )
            counters = torch.zeros(2 * MAX_UNITS, dtype=torch.int32, device=device)

        def launch(
            q: torch.Tensor,
            pages: torch.Tensor,
            table: torch.Tensor,
            lengths: torch.Tensor,
            out: torch.Tensor,
            workspace: torch.Tensor,
            scale_log2: float,
        ) -> None:
            if not 0 < lengths.numel() * kv_heads <= MAX_UNITS or pages.size(1) != kv_heads:
                raise ValueError("Invalid number of paged verification units")
            if (
                max(pages.size(0) * kv_heads * PAGE, q.stride(0), out.stride(0), *table.stride())
                >= 2**31
            ):
                raise ValueError("Paged verification requires int32 extents and strides")
            # The scheduler indexes consecutive int32 lengths. Serving already supplies this layout.
            lengths = lengths.contiguous()
            args = paged_read_args(q, pages, out, table, lengths, workspace, counters, scale_log2)
            read(*args, cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream))

        return cls(rows, kv_heads, HEADS, partials, launch, launch)

    @classmethod
    def build(
        cls,
        device: torch.device,
        rows: int,
        kv_heads: int,
        heads_per_kv: int = HEADS,
        *,
        single_tep16: bool = False,
    ) -> "PagedVerifyPlan":
        if heads_per_kv != HEADS and (kv_heads, heads_per_kv) != (1, 4):
            raise ValueError("Four queries per KV head require one local KV head")
        if rows not in (1, QUERY_ROWS) or kv_heads not in (1, 2, 8) or device.type != "cuda":
            raise ValueError(
                "paged verification requires one or nine rows and one, two or eight KV heads"
            )
        with torch.cuda.device(device):
            if (
                torch.cuda.get_device_capability() != (10, 3)
                or torch.cuda.is_current_stream_capturing()
            ):
                raise ValueError("prepare paged verification on SM103 before graph capture")
            num_ctas = torch.cuda.get_device_properties(device).multi_processor_count // kv_heads
            # An attention-DP worker has all eight KV heads. Issue two waves on SM103
            # so every head can serve all 32 requests in the partition scan.
            if kv_heads == 8:
                num_ctas *= 2
            if num_ctas < MAX_REQUESTS:
                raise ValueError(
                    "paged verification needs at least one CTA per request per KV head"
                )
            if single_tep16:
                if (rows, kv_heads, heads_per_kv) != (QUERY_ROWS, 1, 4):
                    raise ValueError("TP16 verification requires nine rows and four query heads")
                single = compile_single_tep16(num_ctas)
            else:
                single = _compile(rows, False, kv_heads, num_ctas, heads_per_kv)
            nbytes = kv_heads * HEADS * num_ctas * MAX_QT * SLOT_BYTES + 2 * MAX_REQUESTS * 4
            return cls(
                rows,
                kv_heads,
                heads_per_kv,
                torch.empty(nbytes, device=device, dtype=torch.uint8),
                single,
                _compile(rows, True, kv_heads, num_ctas, heads_per_kv),
            )

    def run(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        # Warp-scan programs take 32 requests. A shared context chunk uses all 128
        # units in a single launch, with each unit reading one 16-row tile.
        chunk = MAX_UNITS if self.rows == CONTEXT_TILE_ROWS else MAX_REQUESTS
        raw = kv.view(torch.uint8)
        for i in range(0, lengths.numel(), chunk):
            end = min(i + chunk, lengths.numel())
            tokens = slice(i * self.rows, end * self.rows)
            launch = self.single if end == i + 1 else self.batched
            launch(
                q[tokens],
                raw,
                table[i:end],
                lengths[i:end],
                out[tokens],
                self.workspace,
                HEAD_DIM**-0.5 * LOG2E,
            )
        return out
