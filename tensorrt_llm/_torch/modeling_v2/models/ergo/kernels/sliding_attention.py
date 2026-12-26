# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 sliding-window verification and KV append on SM103.

One cluster per request and KV head partitions the union of the nine causal windows. Each CTA stages its
old pages with TMA. It overlays current K/V directly from the query block and writes
only the new rows it owns to the pool. A warp computes 16 query rows with BF16 MMA
and FP32 accumulation. The cluster merges FP32 partials before one BF16 rounding.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as A
from . import sliding_attention_ptx as P
from .paged_verify_launch import HEAD_DIM as D
from .paged_verify_launch import PAGE, QUERY_ROWS

WINDOW = 512
RS = 272  # Q row stride in bytes. The padding avoids ldmatrix bank conflicts.
PWB = 4 * (D + 4)  # FP32 output, maximum, sum and padding to a 16-byte bulk copy.
NEG_INF = float("-inf")


class ErgoSlidingAttentionKernel:
    """One cluster covers all nine queries sharing a KV head in one request."""

    def __init__(
        self, enable_pdl: bool, kv_heads: int, splits: int, heads_per_kv: int | None = None
    ) -> None:
        if heads_per_kv is None:
            heads_per_kv = 4 if kv_heads == 1 else 8
        if (kv_heads, heads_per_kv, splits) not in (
            (1, 4, 7),
            (1, 8, 7),
            (8, 8, 6),
            (8, 8, 5),
            (8, 8, 2),
        ):
            raise ValueError("Unsupported sliding-window geometry")
        self.pdl = enable_pdl
        self.scale = math.log2(math.e) / math.sqrt(D)
        self.kv_heads = kv_heads
        self.heads_per_kv = heads_per_kv
        self.splits = splits
        # Round each split to the PV MMA's K dimension.
        self.chunk = 16 * math.ceil((WINDOW + QUERY_ROWS - 1) / (16 * splits))
        self.block_keys = 16 if splits == 2 else self.chunk
        self.rows = self.heads_per_kv * QUERY_ROWS
        self.warps = math.ceil(self.rows / 16)
        self.merge_rows = math.ceil(self.rows / splits)
        self.pages = math.ceil((PAGE - 1 + self.chunk) / PAGE)
        # TMA swizzle atoms start on 1024-byte boundaries.
        self.o_k = math.ceil(16 * self.warps * RS / 1024) * 1024
        tile_bytes = self.pages * PAGE * 2 * D
        self.o_v = self.o_k + tile_bytes
        # The last CTA owns the fewest rows and stages the most peer partials.
        stage_bytes = (splits - 1) * self.merge_rows * PWB
        self.o_bar = self.o_v + max(tile_bytes, stage_bytes)
        self.smem = self.o_bar + 16 + 1024
        # The Q and K region holds incoming partials. V only stages rows sent to peers.
        assert splits * self.merge_rows * PWB <= self.o_v

    @cute.jit
    def __call__(
        self,
        qkv: Int64,
        qkv_s: Int32,
        out: Int64,
        out_s: Int32,
        pool: Int64,
        pool_rows: Int32,
        tab: Int64,
        tab_s_req: Int32,
        tab_s_kv: Int32,
        seq: Int64,
        units: Int32,
        stream: cuda.CUstream,
    ) -> None:
        tmap = create_tensor_map_tiled(
            pool,
            BFloat16,
            [D, pool_rows],
            [2 * D // 16],
            [64, PAGE],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(tmap, qkv, qkv_s, out, out_s, pool, tab, tab_s_req, tab_s_kv, seq).launch(
            grid=[self.splits, units, 1],
            block=[self.warps * 32, 1, 1],
            cluster=[self.splits, 1, 1],
            smem=self.smem,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        qkv: Int64,
        qkv_s: Int32,
        out: Int64,
        out_s: Int32,
        pool: Int64,
        tab: Int64,
        tab_s_req: Int32,
        tab_s_kv: Int32,
        seq: Int64,
    ) -> None:
        HEADS = self.heads_per_kv
        SPLITS = self.splits
        CHUNK = self.chunk
        ROWS = self.rows
        WARPS = self.warps
        THREADS = 32 * WARPS
        MERGE_ROWS = self.merge_rows
        PAGES = self.pages
        TILE_ROWS = PAGE * PAGES
        KV = self.kv_heads
        if const_expr(HEADS == 4):
            req, kv = Int32(0), Int32(0)
        else:
            _, unit, _ = cute.arch.block_idx()
            req = Int32(unit) // KV
            kv = Int32(unit) % KV
        tid, _, _ = cute.arch.thread_idx()
        tid = Int32(tid)
        s = P.cluster_ctarank()
        w = tid // 32
        lane = tid % 32
        g = lane // 4
        t4 = lane % 4
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate(self.smem - 1024, 1024)
        base = Int32(buf.toint())
        qs_ = base
        ks_ = base + self.o_k
        vs_ = base + self.o_v
        bar = base + self.o_bar
        mbar = bar + 8
        inbox = base
        # The page table and old keys are independent of the preceding QKV projection.
        length = P.ld_g_s32(seq + Int64(4) * Int64(req))
        tab = tab + Int64(4) * Int64(req) * Int64(tab_s_req)
        qkv = qkv + Int64(2 * QUERY_ROWS) * Int64(req) * Int64(qkv_s)
        out = out + Int64(2 * QUERY_ROWS) * Int64(req) * Int64(out_s)
        first_head = kv * HEADS
        key_head = HEADS * KV + kv
        newlo = length - QUERY_ROWS  # first new token (this step's rows)
        k0 = cutlass.max(Int32(0), length - (WINDOW + QUERY_ROWS - 1))
        a = k0 + s * CHUNK  # this CTA's first key
        old_end = cutlass.min(
            cutlass.min(a + CHUNK, length), newlo
        )  # old keys [a, old_end) come from the pool
        pg0 = a // PAGE
        rows_mine = cutlass.max(
            Int32(0), cutlass.min(Int32(MERGE_ROWS), Int32(ROWS) - s * MERGE_ROWS)
        )
        if tid == 0:
            P.mbar_init(bar, 1)
            P.mbar_init(mbar, 1)
            P.mbar_init_fence()
        P.cluster_sync()
        if w == 0:
            # Lane j stages page pg0 + j. Lane zero also arms the merge inbox.
            okp = P.lt_i32(lane, Int32(PAGES)) & P.lt_i32((pg0 + lane) * PAGE, old_end)
            npg = P.popc(P.ballot(okp))
            if lane == 0:
                P.mbar_arrive_expect_tx(bar, npg * (4 * 64 * PAGE * 2))
                if rows_mine > 0:
                    P.mbar_arrive_expect_tx(mbar, rows_mine * ((SPLITS - 1) * PWB))
            P.syncwarp()
            if okp != 0:
                tmap_addr = kv_tmap.get_ptr().toint()
                bk = P.ld_g_s32(tab + Int64(4) * Int64(pg0 + lane))
                bv = P.ld_g_s32(tab + Int64(4) * (Int64(tab_s_kv) + Int64(pg0 + lane)))
                rk = (bk * KV + kv) * PAGE
                rv = (bv * KV + kv) * PAGE
                for hh in cutlass.range_constexpr(2):
                    P.tma_load_2d(
                        ks_ + hh * (TILE_ROWS * 128) + lane * (PAGE * 128),
                        tmap_addr,
                        Int32(64 * hh),
                        rk,
                        bar,
                    )
                    P.tma_load_2d(
                        vs_ + hh * (TILE_ROWS * 128) + lane * (PAGE * 128),
                        tmap_addr,
                        Int32(64 * hh),
                        rv,
                        bar,
                    )
        # This CTA's new keys [newlo, length) are 16 staging elements each, at most QUERY_ROWS of
        # them. Thread t owns the ones congruent to t modulo THREADS, NEW_SLOTS at most, from the
        # smallest one >= lo. Their pages do not depend on the preceding kernel either.
        NEW_SLOTS = -(-(16 * QUERY_ROWS) // THREADS)
        lo = cutlass.max(Int32(0), (newlo - a) * 16)
        hi = cutlass.min(Int32(CHUNK * 16), (length - a) * 16)
        d_new = tid - lo % THREADS
        e_first = lo + P.sel_i32(P.lt_i32(d_new, Int32(0)), d_new + THREADS, d_new)
        new_slots = []
        for j in cutlass.range_constexpr(NEW_SLOTS):
            ok = P.lt_i32(e_first + j * THREADS, hi)
            e_j = P.sel_i32(ok, e_first + j * THREADS, Int32(0))
            kp_j = P.sel_i32(ok, a + e_j // 16, cutlass.max(newlo, Int32(0)))
            bv_j = P.ld_g_s32(tab + Int64(4) * (Int64(tab_s_kv) + Int64(kp_j // PAGE)))
            bk_j = P.ld_g_s32(tab + Int64(4) * Int64(kp_j // PAGE))
            new_slots.append([ok, e_j % 16, kp_j, bv_j, bk_j])
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        # Issue all query loads and this thread's new K/V row loads before any shared store.
        query_loads = -(-(16 * WARPS * 16) // THREADS)
        qv = []
        for it in cutlass.range_constexpr(query_loads):
            e = tid + THREADS * it
            r = e // 16
            ch = e % 16
            okq = P.lt_i32(e, Int32(16 * WARPS * 16)) & P.lt_i32(r, Int32(ROWS))
            rq = P.sel_i32(okq, r, Int32(0))
            t = rq // HEADS
            hh = rq % HEADS
            src = qkv + Int64(2) * (Int64(t) * Int64(qkv_s) + Int64((first_head + hh) * D + ch * 8))
            qv.append(P.ld_g_v4b32(src))
        for j in cutlass.range_constexpr(NEW_SLOTS):
            _, fch_j, kp_j, _, _ = new_slots[j]
            tr_j = cutlass.min(cutlass.max(kp_j - newlo, Int32(0)), Int32(QUERY_ROWS - 1))
            row_j = qkv + Int64(2) * (Int64(tr_j) * Int64(qkv_s))
            new_slots[j].append(
                P.ld_g_v4b32(row_j + Int64(2) * Int64((key_head + KV) * D + fch_j * 8))
            )
            new_slots[j].append(P.ld_g_v4b32(row_j + Int64(2) * Int64(key_head * D + fch_j * 8)))
        for it in cutlass.range_constexpr(query_loads):
            e = tid + THREADS * it
            r = e // 16
            ch = e % 16
            okq = P.lt_i32(r, Int32(ROWS))
            wr = P.lt_i32(e, Int32(16 * WARPS * 16))
            a0, a1, a2, a3 = qv[it]
            if wr != 0:
                P.st_s_v4b32(
                    qs_ + r * RS + ch * 16,
                    P.sel_i32(okq, a0, Int32(0)),
                    P.sel_i32(okq, a1, Int32(0)),
                    P.sel_i32(okq, a2, Int32(0)),
                    P.sel_i32(okq, a3, Int32(0)),
                )
        P.mbar_wait(bar, 0)
        # For a short prefix the append can straddle two splits on the same page.
        # Finish the full-page reads before either CTA overwrites those slots.
        if length < WINDOW + QUERY_ROWS - 1:
            P.cluster_sync()
        z = Int32(0)
        for it in cutlass.range_constexpr(-(-(CHUNK * 16) // THREADS)):
            e = tid + THREADS * it
            if e < CHUNK * 16:
                fi = e // 16
                fch = e % 16
                kp = a + fi
                sr = kp - pg0 * PAGE
                soff = (fch // 8) * (TILE_ROWS * 128) + sr * 128 + (((fch % 8) ^ (sr % 8)) * 16)
                if kp >= length:
                    P.st_s_v4b32(vs_ + soff, z, z, z, z)
        for j in cutlass.range_constexpr(NEW_SLOTS):
            ok_j, fch_j, kp_j, bv_j, bk_j, v_j, k_j = new_slots[j]
            if ok_j != 0:
                # Overlay the new key and value on the staged page and append them to the pool.
                sr_j = kp_j - pg0 * PAGE
                so_j = (
                    (fch_j // 8) * (TILE_ROWS * 128)
                    + sr_j * 128
                    + (((fch_j % 8) ^ (sr_j % 8)) * 16)
                )
                slot_j = kp_j % PAGE
                P.st_s_v4b32(vs_ + so_j, v_j[0], v_j[1], v_j[2], v_j[3])
                dv_j = pool + Int64(2) * (
                    (Int64(bv_j * KV + kv) * PAGE + Int64(slot_j)) * D + Int64(fch_j * 8)
                )
                P.st_g_v4b32(dv_j, v_j[0], v_j[1], v_j[2], v_j[3])
                P.st_s_v4b32(ks_ + so_j, k_j[0], k_j[1], k_j[2], k_j[3])
                dk_j = pool + Int64(2) * (
                    (Int64(bk_j * KV + kv) * PAGE + Int64(slot_j)) * D + Int64(fch_j * 8)
                )
                P.st_g_v4b32(dk_j, k_j[0], k_j[1], k_j[2], k_j[3])
        P.cta_sync()

        # Each warp owns an m16 tile. The QK and PV accumulators stay in FP32.
        ninf = Float32(NEG_INF)
        scale = Float32(self.scale)
        r_lo = w * 16 + g
        r_hi = r_lo + 8
        ok_lo = P.lt_i32(r_lo, Int32(ROWS))
        ok_hi = P.lt_i32(r_hi, Int32(ROWS))
        p_lo = newlo + r_lo // HEADS
        p_hi = newlo + r_hi // HEADS
        # A fragments of this warp's m16 tile: ldmatrix.x4, lane l -> row (l % 8) + 8 ((l // 8) % 2), k half l // 16
        qrow = w * 16 + lane % 8 + 8 * ((lane // 8) % 2)
        qa = []
        for ksx in cutlass.range_constexpr(8):
            qa.append(P.ldmatrix_x4(qs_ + qrow * RS + (16 * ksx + 8 * (lane // 16)) * 2))
        roff = a - pg0 * PAGE  # staged row of this CTA's first key
        mi = lane // 8
        rk8 = (roff + lane % 8) % 8  # (staged row % 8) of every row this lane addresses in ldmatrix
        accum = [[Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)] for _ in range(D // 8)]
        # A two-CTA split spans 272 keys per CTA. Stream it in MMA-sized blocks
        # to bound the number of live scores. Shorter splits use one softmax pass.
        block_keys = self.block_keys
        score_tiles = block_keys // 8
        max_lo, max_hi = ninf, ninf
        s_lo, s_hi = Float32(0.0), Float32(0.0)
        for block in cutlass.range_constexpr(CHUNK // block_keys):
            offset = block * block_keys
            scores = []
            for nt in cutlass.range_constexpr(score_tiles):
                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                kr = roff + offset + 8 * nt + lane % 8
                for jp in cutlass.range_constexpr(4):
                    c = 4 * jp + mi  # 8-dim chunk 0..15 (matrix mi of the x4)
                    kad = ks_ + (c // 8) * (TILE_ROWS * 128) + kr * 128 + (((c % 8) ^ rk8) * 16)
                    b00, b01, b10, b11 = P.ldmatrix_x4(kad)
                    q0, q1, q2, q3 = qa[2 * jp]
                    d0, d1, d2, d3 = P.mma_bf16_16816(q0, q1, q2, q3, b00, b01, d0, d1, d2, d3)
                    q0, q1, q2, q3 = qa[2 * jp + 1]
                    d0, d1, d2, d3 = P.mma_bf16_16816(q0, q1, q2, q3, b10, b11, d0, d1, d2, d3)
                kp0 = a + offset + 8 * nt + 2 * t4
                m00 = P.window_ok(kp0, p_lo, Int32(WINDOW)) & ok_lo
                m01 = P.window_ok(kp0 + 1, p_lo, Int32(WINDOW)) & ok_lo
                m10 = P.window_ok(kp0, p_hi, Int32(WINDOW)) & ok_hi
                m11 = P.window_ok(kp0 + 1, p_hi, Int32(WINDOW)) & ok_hi
                scores.append(
                    [
                        P.sel_f32(m00, d0 * scale, ninf),
                        P.sel_f32(m01, d1 * scale, ninf),
                        P.sel_f32(m10, d2 * scale, ninf),
                        P.sel_f32(m11, d3 * scale, ninf),
                    ]
                )
            if const_expr(offset + block_keys == CHUNK):
                # No warp in this CTA needs the staged Q and K rows after its final QK.
                P.cluster_arrive()
            old_lo, old_hi = max_lo, max_hi
            for nt in cutlass.range_constexpr(score_tiles):
                max_lo = P.fmax_f32(max_lo, P.fmax_f32(scores[nt][0], scores[nt][1]))
                max_hi = P.fmax_f32(max_hi, P.fmax_f32(scores[nt][2], scores[nt][3]))
            for dd in cutlass.range_constexpr(2):
                max_lo = P.fmax_f32(max_lo, P.shfl_xor_f32(max_lo, 1 << dd))
                max_hi = P.fmax_f32(max_hi, P.shfl_xor_f32(max_hi, 1 << dd))
            b_lo = P.sel_f32(P.is_neg_inf(max_lo), Float32(0.0), max_lo)
            b_hi = P.sel_f32(P.is_neg_inf(max_hi), Float32(0.0), max_hi)
            probabilities = []
            sum_lo = Float32(0.0)
            sum_hi = Float32(0.0)
            for nt in cutlass.range_constexpr(score_tiles):
                e0 = A.ex2_approx(scores[nt][0] - b_lo)
                e1 = A.ex2_approx(scores[nt][1] - b_lo)
                e2 = A.ex2_approx(scores[nt][2] - b_hi)
                e3 = A.ex2_approx(scores[nt][3] - b_hi)
                sum_lo = sum_lo + e0 + e1
                sum_hi = sum_hi + e2 + e3
                probabilities.append([e0, e1, e2, e3])
            if const_expr(offset > 0):
                # Keep both the running sum and the PV numerator relative to the new row maximum.
                scale_lo = A.ex2_approx(old_lo - b_lo)
                scale_hi = A.ex2_approx(old_hi - b_hi)
                s_lo = s_lo * scale_lo + sum_lo
                s_hi = s_hi * scale_hi + sum_hi
                for dn in cutlass.range_constexpr(D // 8):
                    v0, v1, v2, v3 = accum[dn]
                    accum[dn] = [v0 * scale_lo, v1 * scale_lo, v2 * scale_hi, v3 * scale_hi]
            else:
                s_lo, s_hi = sum_lo, sum_hi
            for s2 in cutlass.range_constexpr(block_keys // 16):
                x0 = probabilities[2 * s2]
                x1 = probabilities[2 * s2 + 1]
                pa0 = A.pack_bf16x2(x0[0], x0[1])
                pa1 = A.pack_bf16x2(x0[2], x0[3])
                pa2 = A.pack_bf16x2(x1[0], x1[1])
                pa3 = A.pack_bf16x2(x1[2], x1[3])
                # V: matrix mi = (keys 8 (mi % 2) .. +7, dim chunk 2 dp + mi // 2)
                vr = roff + offset + 16 * s2 + lane % 8 + 8 * (mi % 2)
                for dp in cutlass.range_constexpr(D // 16):
                    c = 2 * dp + mi // 2
                    vad = vs_ + (c // 8) * (TILE_ROWS * 128) + vr * 128 + (((c % 8) ^ rk8) * 16)
                    b0a, b1a, b0b, b1b = P.ldmatrix_x4_trans(vad)
                    c0, c1, c2, c3 = accum[2 * dp]
                    accum[2 * dp] = list(
                        P.mma_bf16_16816(pa0, pa1, pa2, pa3, b0a, b1a, c0, c1, c2, c3)
                    )
                    c0, c1, c2, c3 = accum[2 * dp + 1]
                    accum[2 * dp + 1] = list(
                        P.mma_bf16_16816(pa0, pa1, pa2, pa3, b0b, b1b, c0, c1, c2, c3)
                    )
        for dd in cutlass.range_constexpr(2):
            s_lo = s_lo + P.shfl_xor_f32(s_lo, 1 << dd)
            s_hi = s_hi + P.shfl_xor_f32(s_hi, 1 << dd)
        # Exchange partials between the CTAs and merge each row in split order.
        P.cta_sync()  # every warp is past its PV: the V region (staging) is free
        stg = vs_
        for rr, okr, half, mx, ll in (
            (r_lo, ok_lo, 0, max_lo, s_lo),
            (r_hi, ok_hi, 1, max_hi, s_hi),
        ):
            if okr != 0:
                j = rr // MERGE_ROWS
                own = P.lt_i32(j, s + 1) & P.lt_i32(s - 1, j)  # j == s
                # own rows straight into slot s of the own inbox; the others into the staging, own block skipped
                si = P.sel_i32(P.lt_i32(rr, s * MERGE_ROWS), rr, rr - rows_mine)
                rowb = P.sel_i32(
                    own, inbox + (s * MERGE_ROWS + (rr - j * MERGE_ROWS)) * PWB, stg + si * PWB
                )
                for dn in cutlass.range_constexpr(D // 8):
                    P.st_s_v2f32(
                        rowb + 4 * (8 * dn + 2 * t4), accum[dn][2 * half], accum[dn][2 * half + 1]
                    )
                if t4 == 0:
                    P.st_s_v2f32(rowb + 4 * D, mx, ll)
        P.fence_proxy_async_shared()  # the staging rows are read by the bulk copies (async proxy)
        P.cta_sync()
        P.cluster_wait()  # every CTA of the cluster is past its last QK: their inboxes are free
        if tid == 0:
            for jj in cutlass.range_constexpr(SPLITS):
                rows_j = cutlass.max(
                    Int32(0), cutlass.min(Int32(MERGE_ROWS), Int32(ROWS) - Int32(jj * MERGE_ROWS))
                )
                if Int32(jj) != s:
                    if rows_j > 0:
                        # rows [jj MERGE_ROWS, jj MERGE_ROWS + rows_j) of the staging (own block skipped below them)
                        first = P.sel_i32(
                            P.lt_i32(Int32(jj), s),
                            Int32(jj * MERGE_ROWS),
                            Int32(jj * MERGE_ROWS) - rows_mine,
                        )
                        P.bulk_s2dsmem(
                            P.mapa(inbox + (s * MERGE_ROWS) * PWB, Int32(jj)),
                            stg + first * PWB,
                            rows_j * PWB,
                            P.mapa(mbar, Int32(jj)),
                        )
        if rows_mine > 0:
            P.mbar_wait_cluster(mbar, Int32(0))
        P.cluster_arrive()  # this CTA's inbox has landed: every copy out of a peer's staging into it is done
        if rows_mine > 0:
            for it in cutlass.range_constexpr(-(-(MERGE_ROWS * (D // 8)) // THREADS)):
                e = tid + THREADS * it
                if e < rows_mine * (D // 8):
                    i = e // (D // 8)
                    q8 = e % (D // 8)
                    rr = s * MERGE_ROWS + i
                    ms = []
                    ls = []
                    for ss in cutlass.range_constexpr(SPLITS):
                        mv, lv = P.ld_s_v2f32(inbox + (ss * MERGE_ROWS + i) * PWB + 4 * D)
                        ms.append(mv)
                        ls.append(lv)
                    M = ms[0]
                    for ss in cutlass.range_constexpr(1, SPLITS):
                        M = P.fmax_f32(M, ms[ss])
                    Mb = P.sel_f32(P.is_neg_inf(M), Float32(0.0), M)
                    acc = [Float32(0.0) for _ in range(8)]
                    den = Float32(0.0)
                    for ss in cutlass.range_constexpr(SPLITS):
                        wgt = A.ex2_approx(ms[ss] - Mb)
                        rowb = inbox + (ss * MERGE_ROWS + i) * PWB + 32 * q8
                        o0, o1, o2, o3 = P.ld_s_v4f32(rowb)
                        o4, o5, o6, o7 = P.ld_s_v4f32(rowb + 16)
                        ov = [o0, o1, o2, o3, o4, o5, o6, o7]
                        acc = [acc[k] + wgt * ov[k] for k in range(8)]
                        den = den + wgt * ls[ss]
                    # a row with no visible key (only a padding request with length < q_len) writes 0, never 0 / 0
                    okd = P.gt0_f32(den)
                    rinv = P.sel_f32(okd, A.div_rn(Float32(1.0), den), Float32(0.0))
                    y = [P.mul_rn(acc[k], rinv) for k in range(8)]
                    out_token = rr // HEADS
                    out_head = first_head + rr % HEADS
                    dsto = out + Int64(2) * (
                        Int64(out_token) * Int64(out_s) + Int64(out_head * D + 8 * q8)
                    )
                    P.st_g_v4b32(
                        dsto,
                        A.pack_bf16x2(y[0], y[1]),
                        A.pack_bf16x2(y[2], y[3]),
                        A.pack_bf16x2(y[4], y[5]),
                        A.pack_bf16x2(y[6], y[7]),
                    )
        P.cluster_wait()  # every inbox of the cluster has landed: no staging buffer is read any more


ErgoSlidingAttentionKernel.kernel.set_name_prefix(
    ErgoSlidingAttentionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
