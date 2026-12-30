# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wide-tile SM103 BF16 SWA-512 decode kernel (128 or 256 tokens per tile).

Each CTA computes attention on up to four groups of eight warps.
- Cooperative `Q` load into 6.25 KB SMEM (`s_q`) + `ldmatrix.x4` -> 12x fewer Q loads, -48 regs/thread
  (zero register spills even at 1024 threads / 32 warps!).
- 1-instruction `shfl.sync.idx` page-table lookup across up to 9 consecutive pages (`tpb=32`).
- Multi-warp-group PV MMA (`WG = 2` or `4` warp-groups of 8 warps each) followed by local-SMEM sum.
- Supports `splits = 1` (ZERO cluster!), `splits = 2` (`cluster=(2,1,1)`, 1-barrier DSMEM push, 1 peer),
  and `splits = 4` (`cluster=(4,1,1)`, 1-barrier DSMEM push, 1 single tile/CTA at `TILE=128`!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from .step5_decode_cute import (
    K_LD_BF16,
    LOG2E,
    SV_LD,
    _bf2_pack,
    _bits_f32,
    _cp16z,
    _ex2,
    _f32_bits,
    _ldg4,
    _ldg_bf16_f32,
    _lds4,
    _ldsm2t,
    _ldsm4,
    _ldsm4t,
    _mma_bf16,
    _sigmoid,
    _stg1,
    _sts1,
    _sts4,
)
from .step5_swa512_decode_cute import WINDOW, D, _dev_anchor, _ldg_i32, _ldg_i64


@dsl_user_op
def _dsmem_st4(saddr, rank, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [
            Int32(saddr).ir_value(loc=loc, ip=ip),
            Int32(rank).ir_value(loc=loc, ip=ip),
            Int32(a).ir_value(loc=loc, ip=ip),
            Int32(b).ir_value(loc=loc, ip=ip),
            Int32(c).ir_value(loc=loc, ip=ip),
            Int32(d).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 p; mapa.shared::cluster.u32 p, $1, $2; "
        "st.shared::cluster.v4.b32 [p], {$3, $4, $5, $6}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


SQ_LD = 400  # 192 * 2 + 16 = 400 B (400 % 128 == 16 -> conflict-free ldmatrix.x4 & sts4!)


class Step5Swa512WideDecodeCute:
    """Wide-tile SM103 BF16 SWA-512 decode."""

    def __init__(
        self,
        *,
        group: int,
        tpb: int,
        qs: tuple[int, int],
        kvs: tuple[int, int, int],
        scale: float,
        window: int,
        req64: bool,
        pos64: bool,
        gated: bool,
        tile: int = 128,
        splits: int = 2,
    ):
        assert tile in (128, 256)
        assert 1 <= group <= 16 and tpb >= 4 and (tpb & (tpb - 1)) == 0
        assert splits in (1, 2, 4)
        self.group = group
        self.tpb = tpb
        self.qs = qs
        self.kvs = kvs
        self.scale = scale * LOG2E
        self.window = window
        self.req64 = req64
        self.pos64 = pos64
        self.gated = gated
        self.tile = tile
        self.wg = tile // 64  # 2 or 4 warp-groups of 8 warps
        self.warps = 8 * self.wg  # 16 or 32 warps
        self.threads = 32 * self.warps  # 512 or 1024 threads
        self.max_pg = tile // tpb + 1  # <= 9 pages for tile=256, tpb=32
        assert self.max_pg <= 32
        self.sp_ld = tile * 2 + 16  # 272 B or 528 B (both mod 128 == 16!)

        self.splits = splits
        self.max_tiles = (window + tile - 1) // tile
        self.tps = (self.max_tiles + splits - 1) // splits

        self.raw_k = tile * K_LD_BF16
        self.raw_v = tile * SV_LD
        self.raw_buf = self.raw_k + self.raw_v

        # Ensure s_raw can hold intra-CTA wg reduction scratch: (wg - 1) * 12288 B
        self.wg_scratch_bytes = (self.wg - 1) * 256 * 48
        raw_region = max(self.raw_buf, self.wg_scratch_bytes)
        self.raw_region = ((raw_region + 127) // 128) * 128

        self.sq_bytes = 16 * SQ_LD  # 6,400 B
        self.p_bytes = 16 * self.sp_ld
        self.red_bytes = 16 * self.warps * 4
        self.red_sum_bytes = 16 * self.warps * 4

        core = self.raw_region + self.sq_bytes + self.p_bytes + self.red_bytes + self.red_sum_bytes
        self.o_peer = ((core + 127) // 128) * 128
        self.peer_acc_bytes = 256 * 48  # 12,288 B
        self.peer_ml_bytes = 8 * 16  # 128 B
        self.peer_slot_bytes = self.peer_acc_bytes + self.peer_ml_bytes  # 12,416 B
        total = self.o_peer + (splits - 1) * self.peer_slot_bytes if splits > 1 else self.o_peer
        self.smem_bytes = ((total + 127) // 128) * 128
        assert self.smem_bytes <= 228 * 1024, f"SMEM {self.smem_bytes} > 228 KB!"

    @cute.jit
    def __call__(
        self,
        _dev_anchor: cute.Tensor,
        q_base: Int64,
        gate_base: Int64,
        out_base: Int64,
        k_base: Int64,
        v_base: Int64,
        bt_base: Int64,
        req_base: Int64,
        pos_base: Int64,
        rows: Int32,
        kv_heads: Int32,
        num_requests: Int32,
        num_pages: Int32,
        bt_width: Int32,
        bt_stride_req: Int64,
        gate_stride_row: Int32,
        gate_stride_head: Int32,
        out_stride: Int32,
        stream: cuda_drv.CUstream,
    ):
        kern = self.kernel(
            q_base,
            gate_base,
            out_base,
            k_base,
            v_base,
            bt_base,
            req_base,
            pos_base,
            num_requests,
            num_pages,
            bt_width,
            bt_stride_req,
            gate_stride_row,
            gate_stride_head,
            out_stride,
        )
        if const_expr(self.splits > 1):
            kern.launch(
                grid=[self.splits, rows, kv_heads],
                block=[self.threads, 1, 1],
                cluster=(self.splits, 1, 1),
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=True,
            )
        else:
            kern.launch(
                grid=[rows, kv_heads, 1],
                block=[self.threads, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=True,
            )

    @cute.jit
    def _issue(
        self,
        j,
        tidx,
        lane,
        kvh,
        win_start,
        win_len,
        req_ok,
        safe_req,
        num_pages,
        bt_width,
        bt_base,
        bt_stride_req,
        s_raw,
        k_base,
        v_base,
    ):
        TILE_W: cutlass.Constexpr = self.tile
        MAX_PG: cutlass.Constexpr = self.max_pg
        tpb: cutlass.Constexpr = self.tpb
        lt: cutlass.Constexpr = tpb.bit_length() - 1
        ks0, ks1, ks2 = self.kvs
        tt = tidx // 4
        q4 = tidx % 4

        tok0 = win_start + j * TILE_W
        lp0 = tok0 >> lt
        bt_row = bt_base + Int64(safe_req) * bt_stride_req * 4
        p_val = Int32(-1)
        if lane < MAX_PG:
            lp_l = lp0 + lane
            if req_ok & (lp_l < bt_width):
                p_raw = _ldg_i32(bt_row + Int64(lp_l) * 4)
                if (p_raw >= 0) & (p_raw < num_pages):
                    p_val = p_raw

        col = j * TILE_W + tt
        tok = tok0 + tt
        dp = (tok >> lt) - lp0
        page = cute.arch.shuffle_sync(p_val, dp)
        ok = req_ok & (col < win_len) & (page >= 0)
        safe_pg = Int64(cutlass.max(page, Int32(0)))
        sl = tok & (tpb - 1)
        n16 = Int32(cutlass.select_(ok, Int32(16), Int32(0)))

        rk = s_raw
        rv = s_raw + self.raw_k

        off = (safe_pg * ks0 + Int64(kvh * ks1 + sl * ks2)) * 2
        for i in cutlass.range_constexpr(6):
            b = 64 * i + 16 * q4
            _cp16z(rk + tt * K_LD_BF16 + b, k_base + off + b, n16)
            _cp16z(rv + tt * SV_LD + b, v_base + off + b, n16)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        q_base: Int64,
        gate_base: Int64,
        out_base: Int64,
        k_base: Int64,
        v_base: Int64,
        bt_base: Int64,
        req_base: Int64,
        pos_base: Int64,
        num_requests: Int32,
        num_pages: Int32,
        bt_width: Int32,
        bt_stride_req: Int64,
        gate_stride_row: Int32,
        gate_stride_head: Int32,
        out_stride: Int32,
    ):
        TILE_W: cutlass.Constexpr = self.tile
        TILE_SHIFT: cutlass.Constexpr = TILE_W.bit_length() - 1
        WG: cutlass.Constexpr = self.wg
        WARPS_W: cutlass.Constexpr = self.warps
        SP_LD_W: cutlass.Constexpr = self.sp_ld
        group: cutlass.Constexpr = self.group
        SPLITS: cutlass.Constexpr = self.splits
        TPS: cutlass.Constexpr = self.tps
        qs0, qs1 = self.qs

        if const_expr(SPLITS > 1):
            split_id, row, kvh = cute.arch.block_idx()
        else:
            row, kvh, _ = cute.arch.block_idx()
            split_id = Int32(0)

        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        wg = warp // 8
        lw = warp % 8
        local_tidx = lw * 32 + lane
        g = lane // 4
        c = lane % 4
        hb = g + 8

        griddepcontrol_wait()

        smem = SmemAllocator()
        s_raw = smem.allocate(self.smem_bytes, byte_alignment=128).toint()
        s_q = s_raw + self.raw_region
        s_p = s_q + self.sq_bytes
        s_red = s_p + self.p_bytes
        s_red_sum = s_red + self.red_bytes

        # ------------------------------------------------------------------
        # PHASE 1: Resolve req/pos & immediately fire KV cp.async tile 0!
        # ------------------------------------------------------------------
        if const_expr(self.req64):
            rq = _ldg_i64(req_base + Int64(row) * 8)
        else:
            rq = Int64(_ldg_i32(req_base + Int64(row) * 4))
        req_ok = (rq >= 0) & (rq < num_requests)
        safe_req = Int32(cutlass.min(cutlass.max(rq, Int64(0)), Int64(num_requests - 1)))

        if const_expr(self.pos64):
            seq_pos = Int32(_ldg_i64(pos_base + Int64(row) * 8))
        else:
            seq_pos = _ldg_i32(pos_base + Int64(row) * 4)

        win_start = cutlass.max(seq_pos - Int32(self.window - 1), Int32(0))
        win_len = cutlass.max(seq_pos - win_start + Int32(1), Int32(0))
        n_t = (win_len + Int32(TILE_W - 1)) >> TILE_SHIFT
        if const_expr(SPLITS > 1):
            j_start = split_id * Int32(TPS)
            j_end = cutlass.min(n_t, j_start + Int32(TPS))
        else:
            j_start = Int32(0)
            j_end = n_t

        has_work = req_ok & (j_start < j_end)

        if has_work:
            self._issue(
                j_start,
                tidx,
                lane,
                kvh,
                win_start,
                win_len,
                req_ok,
                safe_req,
                num_pages,
                bt_width,
                bt_base,
                bt_stride_req,
                s_raw,
                k_base,
                v_base,
            )

        # ------------------------------------------------------------------
        # PHASE 2: Cooperative Q load into 6.25 KB SMEM (384 threads x 1 _ldg4!)
        #          and fused gate computation overlap the KV loads.
        # ------------------------------------------------------------------
        if has_work:
            if tidx < 384:
                qh = tidx // 24  # 0..15
                qb_idx = tidx % 24  # 0..23 -> m = qb_idx // 4, qc = qb_idx % 4
                qm = qb_idx // 4
                qc = qb_idx % 4
                sq_dst = s_q + qh * SQ_LD + 64 * qm + 4 * qc
                if qh < group:
                    q_addr = (
                        q_base
                        + (Int64(row) * qs0 + Int64(kvh * group + qh) * qs1) * 2
                        + Int64(qb_idx * 16)
                    )
                    qw = _ldg4(q_addr)
                    q0, q1, q2, q3 = qw[0], qw[1], qw[2], qw[3]
                    _sts1(sq_dst + 0, q0)
                    _sts1(sq_dst + 16, q1)
                    _sts1(sq_dst + 32, q2)
                    _sts1(sq_dst + 48, q3)
                else:
                    _sts1(sq_dst + 0, Int32(0))
                    _sts1(sq_dst + 16, Int32(0))
                    _sts1(sq_dst + 32, Int32(0))
                    _sts1(sq_dst + 48, Int32(0))

        score_scale = Float32(self.scale)

        sig_g = Float32(1.0)
        sig_h = Float32(1.0)
        if const_expr(self.gated):
            if (split_id == 0) & (wg == 0):
                gate_row = (
                    gate_base
                    + (
                        Int64(row) * Int64(gate_stride_row)
                        + Int64(kvh * group) * Int64(gate_stride_head)
                    )
                    * 2
                )
                if g < group:
                    sig_g = _sigmoid(
                        _ldg_bf16_f32(gate_row + Int64(g) * Int64(gate_stride_head) * 2)
                    )
                if hb < group:
                    sig_h = _sigmoid(
                        _ldg_bf16_f32(gate_row + Int64(hb) * Int64(gate_stride_head) * 2)
                    )

        neg_inf = Float32(-math.inf)
        st = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        st[0] = neg_inf
        st[1] = neg_inf
        st[2] = Float32(0.0)
        st[3] = Float32(0.0)
        acc = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        acc.fill(0.0)

        ktok = warp * 8 + g
        k_src = ktok * K_LD_BF16 + 16 * c

        ta = warp * 8 + 2 * c
        p_st_g = s_p + g * SP_LD_W + ta * 2
        p_st_h = p_st_g + 8 * SP_LD_W
        q_ld_base = s_q + ((lane % 8) + 8 * ((lane // 8) % 2)) * SQ_LD + 16 * (lane // 16)
        p_ld = s_p + ((lane % 8) + 8 * ((lane // 8) % 2)) * SP_LD_W + wg * 128 + 16 * (lane // 16)
        v_ld_row = (wg * 64 + (lane % 8) + 8 * ((lane // 8) % 2)) * SV_LD
        v_ld01 = v_ld_row + 16 * (3 * lw + (lane // 16))
        v_ld2 = v_ld_row + 16 * (3 * lw + 2)
        red_g = s_red + g * WARPS_W * 4
        red_h = s_red + (g + 8) * WARPS_W * 4
        red_sum_g = s_red_sum + g * WARPS_W * 4
        red_sum_h = s_red_sum + (g + 8) * WARPS_W * 4

        tsg = Float32(0.0)
        tsh = Float32(0.0)

        # ------------------------------------------------------------------
        # PHASE 3: Mainloop (specialized 1-tile fast path when TPS == 1!)
        # ------------------------------------------------------------------
        if has_work:
            if const_expr(TPS == 1):
                j = j_start
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()  # [B1] KV + s_q ready!

                rk = s_raw
                rv = s_raw + self.raw_k
                sa = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                sb = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))

                for m in cutlass.range_constexpr(6):
                    a_lo = _ldsm4(q_ld_base + 64 * m)
                    a_hi = _ldsm4(q_ld_base + 64 * m + 32)
                    b = _lds4(rk + k_src + 64 * m)
                    if const_expr(m % 2 == 0):
                        sa = _mma_bf16(a_lo, (b[0], b[1]), sa)
                        sa = _mma_bf16(a_hi, (b[2], b[3]), sa)
                    else:
                        sb = _mma_bf16(a_lo, (b[0], b[1]), sb)
                        sb = _mma_bf16(a_hi, (b[2], b[3]), sb)

                col_a = j * TILE_W + ta
                ok_a = col_a < win_len
                ok_b = (col_a + 1) < win_len
                s0 = Float32(cutlass.select_(ok_a, (sa[0] + sb[0]) * score_scale, neg_inf))
                s1 = Float32(cutlass.select_(ok_b, (sa[1] + sb[1]) * score_scale, neg_inf))
                s2 = Float32(cutlass.select_(ok_a, (sa[2] + sb[2]) * score_scale, neg_inf))
                s3 = Float32(cutlass.select_(ok_b, (sa[3] + sb[3]) * score_scale, neg_inf))
                mg = cute.arch.fmax(s0, s1)
                mh = cute.arch.fmax(s2, s3)
                mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=1))
                mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=1))
                mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=2))
                mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=2))
                if c == 0:
                    _sts1(red_g + warp * 4, _f32_bits(mg))
                    _sts1(red_h + warp * 4, _f32_bits(mh))
                cute.arch.sync_threads()  # [B2] Per-warp maxima are ready.

                tmg = neg_inf
                tmh = neg_inf
                for k4 in cutlass.range_constexpr(WARPS_W // 4):
                    rg = _lds4(red_g + 16 * k4)
                    rh = _lds4(red_h + 16 * k4)
                    for e in cutlass.range_constexpr(4):
                        tmg = cute.arch.fmax(tmg, _bits_f32(rg[e]))
                        tmh = cute.arch.fmax(tmh, _bits_f32(rh[e]))

                safe_g = Float32(cutlass.select_(tmg == neg_inf, Float32(0.0), tmg))
                safe_h = Float32(cutlass.select_(tmh == neg_inf, Float32(0.0), tmh))
                p0 = _ex2(s0 - safe_g)
                p1 = _ex2(s1 - safe_g)
                p2 = _ex2(s2 - safe_h)
                p3 = _ex2(s3 - safe_h)
                _sts1(p_st_g, _bf2_pack(p0, p1))
                _sts1(p_st_h, _bf2_pack(p2, p3))
                st[0] = tmg
                st[1] = tmh

                lsg = p0 + p1
                lsh = p2 + p3
                lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=1)
                lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=1)
                lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=2)
                lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=2)
                if c == 0:
                    _sts1(red_sum_g + warp * 4, _f32_bits(lsg))
                    _sts1(red_sum_h + warp * 4, _f32_bits(lsh))

                cute.arch.sync_threads()  # [B3] P + red_sum ready!

                sv = rv
                for kk in cutlass.range_constexpr(4):
                    a = _ldsm4(p_ld + 32 * kk)
                    b01 = _ldsm4t(sv + v_ld01 + 16 * kk * SV_LD)
                    b2 = _ldsm2t(sv + v_ld2 + 16 * kk * SV_LD)
                    r0 = _mma_bf16(
                        a, (b01[0], b01[1]), (acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3])
                    )
                    r1 = _mma_bf16(
                        a, (b01[2], b01[3]), (acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3])
                    )
                    r2 = _mma_bf16(a, (b2[0], b2[1]), (acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3]))
                    for e in cutlass.range_constexpr(4):
                        acc[0, e] = r0[e]
                        acc[1, e] = r1[e]
                        acc[2, e] = r2[e]

                # Intra-CTA warp-group reduction into wg == 0 (reuse s_raw!)
                if wg > 0:
                    w_off = s_raw + (wg - 1) * (256 * 48) + local_tidx * 48
                    for nt in cutlass.range_constexpr(3):
                        _sts4(
                            w_off + nt * 16,
                            _f32_bits(acc[nt, 0]),
                            _f32_bits(acc[nt, 1]),
                            _f32_bits(acc[nt, 2]),
                            _f32_bits(acc[nt, 3]),
                        )
                cute.arch.sync_threads()  # [B4] wg partials ready

                if wg == 0:
                    for k4 in cutlass.range_constexpr(WARPS_W // 4):
                        ug = _lds4(red_sum_g + 16 * k4)
                        uh = _lds4(red_sum_h + 16 * k4)
                        for e in cutlass.range_constexpr(4):
                            tsg = tsg + _bits_f32(ug[e])
                            tsh = tsh + _bits_f32(uh[e])
                    for w_i in cutlass.range_constexpr(1, WG):
                        w_off = s_raw + (w_i - 1) * (256 * 48) + local_tidx * 48
                        for nt in cutlass.range_constexpr(3):
                            wa = _lds4(w_off + nt * 16)
                            acc[nt, 0] = acc[nt, 0] + _bits_f32(wa[0])
                            acc[nt, 1] = acc[nt, 1] + _bits_f32(wa[1])
                            acc[nt, 2] = acc[nt, 2] + _bits_f32(wa[2])
                            acc[nt, 3] = acc[nt, 3] + _bits_f32(wa[3])

            else:
                # MULTI-TILE PATH (`TPS > 1`, e.g. W128_s1, W128_s2, W256_s1)
                for j in cutlass.range(j_start, j_end):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    rk = s_raw
                    rv = s_raw + self.raw_k
                    sa = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                    sb = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))

                    for m in cutlass.range_constexpr(6):
                        a_lo = _ldsm4(q_ld_base + 64 * m)
                        a_hi = _ldsm4(q_ld_base + 64 * m + 32)
                        b = _lds4(rk + k_src + 64 * m)
                        if const_expr(m % 2 == 0):
                            sa = _mma_bf16(a_lo, (b[0], b[1]), sa)
                            sa = _mma_bf16(a_hi, (b[2], b[3]), sa)
                        else:
                            sb = _mma_bf16(a_lo, (b[0], b[1]), sb)
                            sb = _mma_bf16(a_hi, (b[2], b[3]), sb)

                    col_a = j * TILE_W + ta
                    ok_a = col_a < win_len
                    ok_b = (col_a + 1) < win_len
                    s0 = Float32(cutlass.select_(ok_a, (sa[0] + sb[0]) * score_scale, neg_inf))
                    s1 = Float32(cutlass.select_(ok_b, (sa[1] + sb[1]) * score_scale, neg_inf))
                    s2 = Float32(cutlass.select_(ok_a, (sa[2] + sb[2]) * score_scale, neg_inf))
                    s3 = Float32(cutlass.select_(ok_b, (sa[3] + sb[3]) * score_scale, neg_inf))
                    mg = cute.arch.fmax(s0, s1)
                    mh = cute.arch.fmax(s2, s3)
                    mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=1))
                    mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=1))
                    mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=2))
                    mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=2))
                    if c == 0:
                        _sts1(red_g + warp * 4, _f32_bits(mg))
                        _sts1(red_h + warp * 4, _f32_bits(mh))
                    cute.arch.sync_threads()

                    tmg = st[0]
                    tmh = st[1]
                    for k4 in cutlass.range_constexpr(WARPS_W // 4):
                        rg = _lds4(red_g + 16 * k4)
                        rh = _lds4(red_h + 16 * k4)
                        for e in cutlass.range_constexpr(4):
                            tmg = cute.arch.fmax(tmg, _bits_f32(rg[e]))
                            tmh = cute.arch.fmax(tmh, _bits_f32(rh[e]))
                    safe_g = Float32(cutlass.select_(tmg == neg_inf, Float32(0.0), tmg))
                    safe_h = Float32(cutlass.select_(tmh == neg_inf, Float32(0.0), tmh))
                    corr_g = _ex2(st[0] - safe_g)
                    corr_h = _ex2(st[1] - safe_h)
                    p0 = _ex2(s0 - safe_g)
                    p1 = _ex2(s1 - safe_g)
                    p2 = _ex2(s2 - safe_h)
                    p3 = _ex2(s3 - safe_h)
                    _sts1(p_st_g, _bf2_pack(p0, p1))
                    _sts1(p_st_h, _bf2_pack(p2, p3))
                    st[0] = tmg
                    st[1] = tmh
                    st[2] = st[2] * corr_g + (p0 + p1)
                    st[3] = st[3] * corr_h + (p2 + p3)

                    cute.arch.sync_threads()

                    sv = rv
                    if cute.arch.vote_any_sync((corr_g != 1.0) | (corr_h != 1.0)):
                        for nt in cutlass.range_constexpr(3):
                            acc[nt, 0] = acc[nt, 0] * corr_g
                            acc[nt, 1] = acc[nt, 1] * corr_g
                            acc[nt, 2] = acc[nt, 2] * corr_h
                            acc[nt, 3] = acc[nt, 3] * corr_h
                    for kk in cutlass.range_constexpr(4):
                        a = _ldsm4(p_ld + 32 * kk)
                        b01 = _ldsm4t(sv + v_ld01 + 16 * kk * SV_LD)
                        b2 = _ldsm2t(sv + v_ld2 + 16 * kk * SV_LD)
                        r0 = _mma_bf16(
                            a, (b01[0], b01[1]), (acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3])
                        )
                        r1 = _mma_bf16(
                            a, (b01[2], b01[3]), (acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3])
                        )
                        r2 = _mma_bf16(
                            a, (b2[0], b2[1]), (acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3])
                        )
                        for e in cutlass.range_constexpr(4):
                            acc[0, e] = r0[e]
                            acc[1, e] = r1[e]
                            acc[2, e] = r2[e]

                    if j + 1 < j_end:
                        cute.arch.sync_threads()
                        self._issue(
                            j + 1,
                            tidx,
                            lane,
                            kvh,
                            win_start,
                            win_len,
                            req_ok,
                            safe_req,
                            num_pages,
                            bt_width,
                            bt_base,
                            bt_stride_req,
                            s_raw,
                            k_base,
                            v_base,
                        )

                # Fuse warp-sum store AND wg acc store before ONE single sync_threads()!
                lsg = st[2]
                lsh = st[3]
                lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=1)
                lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=1)
                lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=2)
                lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=2)
                if c == 0:
                    _sts1(red_sum_g + warp * 4, _f32_bits(lsg))
                    _sts1(red_sum_h + warp * 4, _f32_bits(lsh))
                if wg > 0:
                    w_off = s_raw + (wg - 1) * (256 * 48) + local_tidx * 48
                    for nt in cutlass.range_constexpr(3):
                        _sts4(
                            w_off + nt * 16,
                            _f32_bits(acc[nt, 0]),
                            _f32_bits(acc[nt, 1]),
                            _f32_bits(acc[nt, 2]),
                            _f32_bits(acc[nt, 3]),
                        )
                cute.arch.sync_threads()

                if wg == 0:
                    for k4 in cutlass.range_constexpr(WARPS_W // 4):
                        ug = _lds4(red_sum_g + 16 * k4)
                        uh = _lds4(red_sum_h + 16 * k4)
                        for e in cutlass.range_constexpr(4):
                            tsg = tsg + _bits_f32(ug[e])
                            tsh = tsh + _bits_f32(uh[e])
                    for w_i in cutlass.range_constexpr(1, WG):
                        w_off = s_raw + (w_i - 1) * (256 * 48) + local_tidx * 48
                        for nt in cutlass.range_constexpr(3):
                            wa = _lds4(w_off + nt * 16)
                            acc[nt, 0] = acc[nt, 0] + _bits_f32(wa[0])
                            acc[nt, 1] = acc[nt, 1] + _bits_f32(wa[1])
                            acc[nt, 2] = acc[nt, 2] + _bits_f32(wa[2])
                            acc[nt, 3] = acc[nt, 3] + _bits_f32(wa[3])

        # ------------------------------------------------------------------
        # PHASE 4: Optional 1-barrier DSMEM push across SPLITS > 1 (wg == 0 only!)
        # ------------------------------------------------------------------
        if const_expr(SPLITS > 1):
            if (split_id > 0) & (wg == 0):
                slot_base = s_raw + self.o_peer + (split_id - 1) * self.peer_slot_bytes
                if has_work:
                    for nt in cutlass.range_constexpr(3):
                        _dsmem_st4(
                            slot_base + local_tidx * 48 + nt * 16,
                            Int32(0),
                            _f32_bits(acc[nt, 0]),
                            _f32_bits(acc[nt, 1]),
                            _f32_bits(acc[nt, 2]),
                            _f32_bits(acc[nt, 3]),
                        )
                if (lw == 0) & (c == 0):
                    _dsmem_st4(
                        slot_base + self.peer_acc_bytes + g * 16,
                        Int32(0),
                        _f32_bits(st[0]),
                        _f32_bits(tsg),
                        _f32_bits(st[1]),
                        _f32_bits(tsh),
                    )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            if (split_id == 0) & (wg == 0):
                mg_all = st[0]
                mh_all = st[1]
                pmg = cute.make_rmem_tensor(cute.make_layout((SPLITS,), stride=(1,)), Float32)
                plg = cute.make_rmem_tensor(cute.make_layout((SPLITS,), stride=(1,)), Float32)
                pmh = cute.make_rmem_tensor(cute.make_layout((SPLITS,), stride=(1,)), Float32)
                plh = cute.make_rmem_tensor(cute.make_layout((SPLITS,), stride=(1,)), Float32)
                pmg[0] = st[0]
                plg[0] = tsg
                pmh[0] = st[1]
                plh[0] = tsh
                for k in cutlass.range_constexpr(1, SPLITS):
                    slot_base = s_raw + self.o_peer + (k - 1) * self.peer_slot_bytes
                    mlk = _lds4(slot_base + self.peer_acc_bytes + g * 16)
                    mkg = _bits_f32(mlk[0])
                    lkg = _bits_f32(mlk[1])
                    mkh = _bits_f32(mlk[2])
                    lkh = _bits_f32(mlk[3])
                    pmg[k] = mkg
                    plg[k] = lkg
                    pmh[k] = mkh
                    plh[k] = lkh
                    mg_all = cute.arch.fmax(mg_all, mkg)
                    mh_all = cute.arch.fmax(mh_all, mkh)

                sg_safe = Float32(cutlass.select_(mg_all == neg_inf, Float32(0.0), mg_all))
                sh_safe = Float32(cutlass.select_(mh_all == neg_inf, Float32(0.0), mh_all))
                w0g = _ex2(pmg[0] - sg_safe)
                w0h = _ex2(pmh[0] - sh_safe)
                tsg = plg[0] * w0g
                tsh = plh[0] * w0h
                for nt in cutlass.range_constexpr(3):
                    acc[nt, 0] = acc[nt, 0] * w0g
                    acc[nt, 1] = acc[nt, 1] * w0g
                    acc[nt, 2] = acc[nt, 2] * w0h
                    acc[nt, 3] = acc[nt, 3] * w0h

                for k in cutlass.range_constexpr(1, SPLITS):
                    if (plg[k] > Float32(0.0)) | (plh[k] > Float32(0.0)):
                        wkg = _ex2(pmg[k] - sg_safe)
                        wkh = _ex2(pmh[k] - sh_safe)
                        tsg = tsg + plg[k] * wkg
                        tsh = tsh + plh[k] * wkh
                        slot_acc = (
                            s_raw + self.o_peer + (k - 1) * self.peer_slot_bytes + local_tidx * 48
                        )
                        a0 = _lds4(slot_acc)
                        a1 = _lds4(slot_acc + 16)
                        a2 = _lds4(slot_acc + 32)
                        acc[0, 0] = acc[0, 0] + _bits_f32(a0[0]) * wkg
                        acc[0, 1] = acc[0, 1] + _bits_f32(a0[1]) * wkg
                        acc[0, 2] = acc[0, 2] + _bits_f32(a0[2]) * wkh
                        acc[0, 3] = acc[0, 3] + _bits_f32(a0[3]) * wkh
                        acc[1, 0] = acc[1, 0] + _bits_f32(a1[0]) * wkg
                        acc[1, 1] = acc[1, 1] + _bits_f32(a1[1]) * wkg
                        acc[1, 2] = acc[1, 2] + _bits_f32(a1[2]) * wkh
                        acc[1, 3] = acc[1, 3] + _bits_f32(a1[3]) * wkh
                        acc[2, 0] = acc[2, 0] + _bits_f32(a2[0]) * wkg
                        acc[2, 1] = acc[2, 1] + _bits_f32(a2[1]) * wkg
                        acc[2, 2] = acc[2, 2] + _bits_f32(a2[2]) * wkh
                        acc[2, 3] = acc[2, 3] + _bits_f32(a2[3]) * wkh

        # ------------------------------------------------------------------
        # PHASE 5: Epilogue (`split_id == 0 & wg == 0`, 256 threads write BF16!)
        # ------------------------------------------------------------------
        if (split_id == 0) & (wg == 0):
            ig = Float32(0.0)
            ih = Float32(0.0)
            if (g < group) & (tsg > Float32(0.0)):
                ig = sig_g / tsg
            if (hb < group) & (tsh > Float32(0.0)):
                ih = sig_h / tsh

            out_row = out_base + (Int64(row) * Int64(out_stride) + Int64(kvh * group * D)) * 2
            for nt in cutlass.range_constexpr(3):
                d0 = lw * 24 + nt * 8 + 2 * c
                if g < group:
                    _stg1(
                        out_row + (Int64(g) * D + d0) * 2,
                        _bf2_pack(acc[nt, 0] * ig, acc[nt, 1] * ig),
                    )
                if hb < group:
                    _stg1(
                        out_row + (Int64(hb) * D + d0) * 2,
                        _bf2_pack(acc[nt, 2] * ih, acc[nt, 3] * ih),
                    )

        griddepcontrol_launch_dependents()


Step5Swa512WideDecodeCute.kernel.set_name_prefix(
    Step5Swa512WideDecodeCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_SWA_WIDE_CACHE: Dict[tuple, object] = {}


def warmup_step5_swa512_wide_decode_cute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    *,
    gate: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    window: int = WINDOW,
    tile: int = 128,
    splits: int = 4,
) -> None:
    _, num_q_heads, _ = q.shape
    _, kv_heads, tpb, _ = k_cache.shape
    group = num_q_heads // kv_heads
    if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        raise ValueError("SWA requires BF16 key and value caches")
    scale = float(D**-0.5) if softmax_scale is None else float(softmax_scale)
    req64 = request_indices.dtype == torch.int64
    pos64 = positions.dtype == torch.int64
    gated = gate is not None
    qs = (q.stride(0), q.stride(1))
    kvs = (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2))
    key = (
        group,
        tpb,
        qs,
        kvs,
        round(scale, 8),
        window,
        req64,
        pos64,
        gated,
        tile,
        splits,
    )
    if key in _SWA_WIDE_CACHE:
        return
    anchor = _dev_anchor(q.device)
    kern = Step5Swa512WideDecodeCute(
        group=group,
        tpb=tpb,
        qs=qs,
        kvs=kvs,
        scale=scale,
        window=window,
        req64=req64,
        pos64=pos64,
        gated=gated,
        tile=tile,
        splits=splits,
    )
    _SWA_WIDE_CACHE[key] = cute.compile(
        kern,
        from_dlpack(anchor, assumed_align=4),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int64(1),
        Int32(1),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def step5_swa512_wide_decode_cute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    *,
    gate: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    window: int = WINDOW,
    out: Optional[torch.Tensor] = None,
    tile: int = 128,
    splits: int = 2,
) -> torch.Tensor:
    rows, num_q_heads, _ = q.shape
    num_pages, kv_heads, tpb, _ = k_cache.shape
    group = num_q_heads // kv_heads
    if out is None:
        out = torch.empty((rows, num_q_heads * D), dtype=torch.bfloat16, device=q.device)
    if rows == 0:
        return out

    if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        raise ValueError("SWA requires BF16 key and value caches")

    scale = float(D**-0.5) if softmax_scale is None else float(softmax_scale)
    req64 = request_indices.dtype == torch.int64
    pos64 = positions.dtype == torch.int64
    gated = gate is not None
    qs = (q.stride(0), q.stride(1))
    kvs = (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2))

    key = (
        group,
        tpb,
        qs,
        kvs,
        round(scale, 8),
        window,
        req64,
        pos64,
        gated,
        tile,
        splits,
    )
    anchor = _dev_anchor(q.device)
    fn = _SWA_WIDE_CACHE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Swa512WideDecodeCute{key} before CUDA graph capture")
        kern = Step5Swa512WideDecodeCute(
            group=group,
            tpb=tpb,
            qs=qs,
            kvs=kvs,
            scale=scale,
            window=window,
            req64=req64,
            pos64=pos64,
            gated=gated,
            tile=tile,
            splits=splits,
        )
        fn = cute.compile(
            kern,
            from_dlpack(anchor, assumed_align=4),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int64(1),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _SWA_WIDE_CACHE[key] = fn

    fn(
        anchor,
        q.data_ptr(),
        gate.data_ptr() if gated else 0,
        out.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        block_table.data_ptr(),
        request_indices.data_ptr(),
        positions.data_ptr(),
        rows,
        kv_heads,
        block_table.shape[0],
        num_pages,
        block_table.shape[1],
        block_table.stride(0),
        gate.stride(0) if gated else 0,
        gate.stride(1) if gated else 0,
        out.stride(0),
    )
    return out
