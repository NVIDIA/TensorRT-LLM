# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native D=192 SM103 CuTe DSL (`--enable-tvm-ffi`) SWA-512 Decode Attention + Fused Gate.

Each of the 69 sliding-window layers reads a paged BF16 KV cache.

Each CTA (8 warps = 256 threads) computes one `(row, kv_head)` over the entire causal window
`[max(0, pos - window + 1), pos]` (`<= 512` tokens = `<= 8` tiles of 64) in a single launch with
zero split-K merge overhead and fused head-wise `sigmoid(gate)` epilogue.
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
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from .step5_decode_cute import HEAD_DIM as D
from .step5_decode_cute import (
    K_LD_BF16,
    SP_LD,
    SV_LD,
    TILE,
    WARPS,
    _bf2_pack,
    _bits_f32,
    _cp16z,
    _ex2,
    _f32_bits,
    _ldg4,
    _ldg_bf16_f32,
    _lds1,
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
from .step5_elementwise_cute import _dev_anchor

LOG2E = 1.4426950408889634
WINDOW = 512


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [_ir(addr, Int64, loc, ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [_ir(addr, Int64, loc, ip)],
            "ld.global.nc.b64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dsmem_ld4(smem_off: Int32, cta_rank: Int32, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([T.i32()] * 4)
    res = llvm.inline_asm(
        st,
        [_ir(smem_off, Int32, loc, ip), _ir(cta_rank, Int32, loc, ip)],
        "{ .reg .u32 %r; mapa.shared::cluster.u32 %r, $4, $5; "
        "ld.shared::cluster.v4.b32 {$0, $1, $2, $3}, [%r]; }",
        "=r,=r,=r,=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


class Step5Swa512DecodeCute:
    """Single-launch D=192 BF16 SWA-512 decode with an optional fused sigmoid gate."""

    def __init__(
        self,
        *,
        group: int,
        tpb: int,
        qs: tuple[int, int],
        kvs: tuple[int, int, int],
        scale: float,
        window: int = WINDOW,
        req64: bool = False,
        pos64: bool = False,
        gated: bool = True,
        splits: int = 1,
    ):
        assert 1 <= group <= 16 and tpb & (tpb - 1) == 0 and tpb >= 4
        assert splits in (1, 2, 4, 8)
        self.group = group
        self.tpb = tpb
        self.qs = qs
        self.kvs = kvs
        self.scale = scale * LOG2E
        self.window = window
        self.req64 = req64
        self.pos64 = pos64
        self.gated = gated
        self.splits = int(splits)
        self.tps = ((window + TILE - 1) // TILE + self.splits - 1) // self.splits
        self.stages = 1 if (self.splits > 1 and self.tps == 1) else 2

        self.register_pages = tpb == 32 and window == 512 and splits == 1 and group in (8, 16)

        self.raw_k = TILE * K_LD_BF16  # 28,672 B
        self.raw_v = TILE * SV_LD  # 25,600 B
        self.raw_buf = self.raw_k + self.raw_v

        self.p_bytes = 16 * SP_LD
        self.red_bytes = 16 * WARPS * 4
        self.tok_stage_bytes = 0 if self.register_pages else TILE * 4
        self.any_bytes = 0 if self.register_pages else self.stages * WARPS * 4
        self.smem_bytes = (
            self.stages * self.raw_buf
            + self.p_bytes
            + self.red_bytes
            + self.stages * self.tok_stage_bytes
            + self.any_bytes
            + 128
        )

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
                block=[256, 1, 1],
                cluster=(self.splits, 1, 1),
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=True,
            )
        else:
            kern.launch(
                grid=[rows, kv_heads, 1],
                block=[256, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=True,
            )

    @cute.jit
    def _issue(
        self,
        j,
        buf,
        tidx,
        warp,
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
        pages,
        s_tok,
        s_any,
        s_raw,
        k_base,
        v_base,
    ):
        tpb: cutlass.Constexpr = self.tpb
        lt: cutlass.Constexpr = tpb.bit_length() - 1
        ks0, ks1, ks2 = self.kvs
        tt = tidx // 4
        q4 = tidx % 4

        col = j * TILE + tt
        if const_expr(self.register_pages):
            tok = win_start + col
            page = cute.arch.shuffle_sync(pages, (tok >> lt) - (win_start >> lt))
            ok = (page >= 0) & (col < win_len)
            pg = Int64(cutlass.max(page, Int32(0)))
            sl = tok & (tpb - 1)
        else:
            ent = Int32(-1)
            if q4 == 0:
                if req_ok & (col < win_len):
                    tok = win_start + col
                    lp = tok >> lt
                    if lp < bt_width:
                        page = _ldg_i32(bt_base + (Int64(safe_req) * bt_stride_req + Int64(lp)) * 4)
                        if (page >= 0) & (page < num_pages):
                            ent = page * tpb + (tok & (tpb - 1))
                _sts1(s_tok + buf * self.tok_stage_bytes + tt * 4, ent)
            ent = cute.arch.shuffle_sync(ent, (lane >> 2) * 4)

            ok = ent >= 0
            w_any = Int32(cutlass.select_(cute.arch.vote_any_sync(ok), Int32(1), Int32(0)))
            if lane == 0:
                _sts1(s_any + (buf * WARPS + warp) * 4, w_any)

            e = cutlass.max(ent, 0)
            pg = Int64(e >> lt)
            sl = e & (tpb - 1)
        n16 = Int32(cutlass.select_(ok, Int32(16), Int32(0)))

        rb = s_raw + buf * self.raw_buf
        rk = rb
        rv = rb + self.raw_k

        off = (pg * ks0 + Int64(kvh * ks1 + sl * ks2)) * 2
        for i in cutlass.range_constexpr(6):
            b = 64 * i + 16 * q4
            _cp16z(rk + tt * K_LD_BF16 + b, k_base + off + b, n16)
            _cp16z(rv + tt * SV_LD + b, v_base + off + b, n16)
        cute.arch.cp_async_commit_group()
        mask = Int32(0)
        if const_expr(self.register_pages):
            mask = Int32(cute.arch.vote_ballot_sync(ok))
        return mask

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
        group: cutlass.Constexpr = self.group
        SPLITS: cutlass.Constexpr = self.splits
        TPS: cutlass.Constexpr = self.tps
        STAGES: cutlass.Constexpr = self.stages
        qs0, qs1 = self.qs

        if const_expr(SPLITS > 1):
            split_id, row, kvh = cute.arch.block_idx()
        else:
            row, kvh, _ = cute.arch.block_idx()
            split_id = Int32(0)
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        c = lane % 4

        griddepcontrol_wait()

        smem = SmemAllocator()
        s_raw = smem.allocate(self.smem_bytes, byte_alignment=128).toint()
        s_p = s_raw + STAGES * self.raw_buf
        s_red = s_p + self.p_bytes
        s_tok = s_red + self.red_bytes
        s_any = s_tok + STAGES * self.tok_stage_bytes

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
        n_t = (win_len + Int32(TILE - 1)) >> 6
        if const_expr(SPLITS > 1):
            j_start = split_id * Int32(TPS)
            j_end = cutlass.min(n_t, j_start + Int32(TPS))
        else:
            j_start = Int32(0)
            j_end = n_t

        # A 512-token window spans at most 17 pages, including a partial first page.
        pages = Int32(-1)
        if const_expr(self.register_pages):
            lp = (win_start >> 5) + lane
            if req_ok & (lane < 17) & (lp < bt_width):
                page = _ldg_i32(bt_base + (Int64(safe_req) * bt_stride_req + Int64(lp)) * 4)
                if (page >= 0) & (page < num_pages):
                    pages = page

        valid = Int32(0)
        if j_start < j_end:
            valid = self._issue(
                j_start,
                Int32(0),
                tidx,
                warp,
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
                pages,
                s_tok,
                s_any,
                s_raw,
                k_base,
                v_base,
            )

        # Load Q (6 x 32 = 192 dims exact!)
        qa = cute.make_rmem_tensor(cute.make_layout((6, 4), stride=(4, 1)), Int32)
        qb = cute.make_rmem_tensor(cute.make_layout((6, 4), stride=(4, 1)), Int32)
        q_row = q_base + (Int64(row) * qs0 + Int64(kvh * group) * qs1) * 2
        hac = cutlass.min(g, group - 1)
        hb = g + 8
        hbc = cutlass.min(hb, group - 1)
        q_ptr_a = q_row + Int64(hac) * (qs1 * 2)
        q_ptr_b = q_row + Int64(hbc) * (qs1 * 2)
        for m in cutlass.range_constexpr(6):
            off = Int64((32 * m + 8 * c) * 2)
            w4 = _ldg4(q_ptr_a + off)
            w4b = _ldg4(q_ptr_b + off)
            for e in cutlass.range_constexpr(4):
                wa = w4[e]
                wb = w4b[e]
                qa[m, e] = Int32(cutlass.select_(g < group, wa, Int32(0)))
                qb[m, e] = Int32(cutlass.select_(hb < group, wb, Int32(0)))

        neg_inf = Float32(-math.inf)
        st = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        st[0] = neg_inf
        st[1] = neg_inf
        st[2] = Float32(0.0)
        st[3] = Float32(0.0)
        acc = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        acc.fill(0.0)

        score_scale = Float32(self.scale)

        ktok = warp * 8 + g
        k_src = ktok * K_LD_BF16 + 16 * c

        ta = warp * 8 + 2 * c
        p_st_g = s_p + g * SP_LD + ta * 2
        p_st_h = p_st_g + 8 * SP_LD
        p_ld = s_p + ((lane % 8) + 8 * ((lane // 8) % 2)) * SP_LD + 16 * (lane // 16)
        v_ld_row = ((lane % 8) + 8 * ((lane // 8) % 2)) * SV_LD
        v_ld01 = v_ld_row + 16 * (3 * warp + (lane // 16))
        v_ld2 = v_ld_row + 16 * (3 * warp + 2)
        red_g = s_red + g * WARPS * 4
        red_h = s_red + (g + 8) * WARPS * 4

        for j in cutlass.range(j_start, j_end):
            buf = (j - j_start) & (STAGES - 1) if const_expr(STAGES > 1) else Int32(0)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Each token is copied by four lanes. A score pair spans eight ballot bits.
            live = valid >> (c * 8)
            if const_expr(STAGES > 1):
                if j + 1 < j_end:
                    valid = self._issue(
                        j + 1,
                        (j + 1 - j_start) & (STAGES - 1),
                        tidx,
                        warp,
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
                        pages,
                        s_tok,
                        s_any,
                        s_raw,
                        k_base,
                        v_base,
                    )

            any_v = Int32(1)
            if const_expr(not self.register_pages):
                av0 = _lds4(s_any + buf * WARPS * 4)
                av1 = _lds4(s_any + buf * WARPS * 4 + 16)
                any_v = av0[0] | av0[1] | av0[2] | av0[3] | av1[0] | av1[1] | av1[2] | av1[3]
            if any_v != 0:
                rb = s_raw + buf * self.raw_buf
                rk = rb
                rv = rb + self.raw_k
                s_tok_b = s_tok + buf * self.tok_stage_bytes

                sa = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                sb = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                kb = []
                for m in cutlass.range_constexpr(6):
                    kb.append(_lds4(rk + k_src + 64 * m))
                for m in cutlass.range_constexpr(6):
                    b = kb[m]
                    a_lo = (qa[m, 0], qb[m, 0], qa[m, 1], qb[m, 1])
                    a_hi = (qa[m, 2], qb[m, 2], qa[m, 3], qb[m, 3])
                    if const_expr(m % 2 == 0):
                        sa = _mma_bf16(a_lo, (b[0], b[1]), sa)
                        sa = _mma_bf16(a_hi, (b[2], b[3]), sa)
                    else:
                        sb = _mma_bf16(a_lo, (b[0], b[1]), sb)
                        sb = _mma_bf16(a_hi, (b[2], b[3]), sb)

                if const_expr(self.register_pages):
                    ok_a = (live & 1) != 0
                    ok_b = (live & 16) != 0
                else:
                    ok_a = _lds1(s_tok_b + ta * 4) >= 0
                    ok_b = _lds1(s_tok_b + (ta + 1) * 4) >= 0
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

                rg0 = _lds4(red_g)
                rg1 = _lds4(red_g + 16)
                rh0 = _lds4(red_h)
                rh1 = _lds4(red_h + 16)
                tmg = st[0]
                tmh = st[1]
                for e in cutlass.range_constexpr(4):
                    tmg = cute.arch.fmax(tmg, cute.arch.fmax(_bits_f32(rg0[e]), _bits_f32(rg1[e])))
                    tmh = cute.arch.fmax(tmh, cute.arch.fmax(_bits_f32(rh0[e]), _bits_f32(rh1[e])))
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
                    r2 = _mma_bf16(a, (b2[0], b2[1]), (acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3]))
                    for e in cutlass.range_constexpr(4):
                        acc[0, e] = r0[e]
                        acc[1, e] = r1[e]
                        acc[2, e] = r2[e]
                # The next iteration waits at a CTA barrier before reusing this buffer.
                if const_expr(not self.register_pages):
                    cute.arch.sync_threads()

        # Reduce sums across quad & warps
        lsg = st[2]
        lsh = st[3]
        lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=1)
        lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=1)
        lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=2)
        lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=2)
        if c == 0:
            _sts1(red_g + warp * 4, _f32_bits(lsg))
            _sts1(red_h + warp * 4, _f32_bits(lsh))
        cute.arch.sync_threads()
        ug0 = _lds4(red_g)
        ug1 = _lds4(red_g + 16)
        uh0 = _lds4(red_h)
        uh1 = _lds4(red_h + 16)
        tsg = Float32(0.0)
        tsh = Float32(0.0)
        for e in cutlass.range_constexpr(4):
            tsg = tsg + _bits_f32(ug0[e]) + _bits_f32(ug1[e])
            tsh = tsh + _bits_f32(uh0[e]) + _bits_f32(uh1[e])

        if const_expr(SPLITS > 1):
            acc_off = s_raw + tidx * 48
            ml_off = s_raw + 256 * 48 + g * 16
            for nt in cutlass.range_constexpr(3):
                _sts4(
                    acc_off + nt * 16,
                    _f32_bits(acc[nt, 0]),
                    _f32_bits(acc[nt, 1]),
                    _f32_bits(acc[nt, 2]),
                    _f32_bits(acc[nt, 3]),
                )
            if (warp == 0) & (c == 0):
                _sts4(ml_off, _f32_bits(st[0]), _f32_bits(tsg), _f32_bits(st[1]), _f32_bits(tsh))
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            if split_id == 0:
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
                    mlk = _dsmem_ld4(ml_off, Int32(k))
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
                    wkg = _ex2(pmg[k] - sg_safe)
                    wkh = _ex2(pmh[k] - sh_safe)
                    tsg = tsg + plg[k] * wkg
                    tsh = tsh + plh[k] * wkh
                    if (plg[k] > Float32(0.0)) | (plh[k] > Float32(0.0)):
                        for nt in cutlass.range_constexpr(3):
                            ak = _dsmem_ld4(acc_off + nt * 16, Int32(k))
                            acc[nt, 0] = acc[nt, 0] + _bits_f32(ak[0]) * wkg
                            acc[nt, 1] = acc[nt, 1] + _bits_f32(ak[1]) * wkg
                            acc[nt, 2] = acc[nt, 2] + _bits_f32(ak[2]) * wkh
                            acc[nt, 3] = acc[nt, 3] + _bits_f32(ak[3]) * wkh

        if split_id == 0:
            ig = Float32(0.0)
            ih = Float32(0.0)
            if const_expr(self.gated):
                gate_row = (
                    gate_base
                    + (
                        Int64(row) * Int64(gate_stride_row)
                        + Int64(kvh * group) * Int64(gate_stride_head)
                    )
                    * 2
                )
                if (g < group) & (tsg > Float32(0.0)):
                    ig = (
                        _sigmoid(_ldg_bf16_f32(gate_row + Int64(g) * Int64(gate_stride_head) * 2))
                        / tsg
                    )
                if (hb < group) & (tsh > Float32(0.0)):
                    ih = (
                        _sigmoid(_ldg_bf16_f32(gate_row + Int64(hb) * Int64(gate_stride_head) * 2))
                        / tsh
                    )
            else:
                if (g < group) & (tsg > Float32(0.0)):
                    ig = Float32(1.0) / tsg
                if (hb < group) & (tsh > Float32(0.0)):
                    ih = Float32(1.0) / tsh

            out_row = out_base + (Int64(row) * Int64(out_stride) + Int64(kvh * group * D)) * 2
            for nt in cutlass.range_constexpr(3):
                d0 = warp * 24 + nt * 8 + 2 * c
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

        if const_expr(SPLITS > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        griddepcontrol_launch_dependents()


Step5Swa512DecodeCute.kernel.set_name_prefix(
    Step5Swa512DecodeCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_SWA_DEC_CACHE: Dict[tuple, object] = {}


def step5_swa512_decode_cute(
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
) -> torch.Tensor:
    """Native D=192 SWA-512 decode attention (`[rows, H_q, >=192]` -> `[rows, H_q * 192]` BF16)."""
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

    use_wide = rows * kv_heads <= 64 and window >= 256 and tpb == 32
    use_cluster = tpb != 32 and window >= 256
    splits = 4 if use_cluster and rows * kv_heads <= 64 else 1
    base_key = (
        group,
        tpb,
        qs,
        kvs,
        round(scale, 8),
        window,
        req64,
        pos64,
        gated,
    )
    key = (*base_key, splits)
    anchor = _dev_anchor(q.device)
    fn = _SWA_DEC_CACHE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Swa512DecodeCute{key} before CUDA graph capture")
        for sp in (1, 4) if use_cluster else (1,):
            sp_key = (*base_key, sp)
            if sp_key in _SWA_DEC_CACHE:
                continue
            kern = Step5Swa512DecodeCute(
                group=group,
                tpb=tpb,
                qs=qs,
                kvs=kvs,
                scale=scale,
                window=window,
                req64=req64,
                pos64=pos64,
                gated=gated,
                splits=sp,
            )
            _SWA_DEC_CACHE[sp_key] = cute.compile(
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
        if window >= 256 and tpb == 32:
            from .step5_swa512_wide_decode_cute import warmup_step5_swa512_wide_decode_cute

            warmup_step5_swa512_wide_decode_cute(
                q,
                k_cache,
                v_cache,
                request_indices,
                positions,
                gate=gate,
                softmax_scale=scale,
                window=window,
                tile=128,
                splits=4,
            )
        fn = _SWA_DEC_CACHE[key]

    if use_wide:
        from .step5_swa512_wide_decode_cute import step5_swa512_wide_decode_cute

        return step5_swa512_wide_decode_cute(
            q,
            k_cache,
            v_cache,
            block_table,
            request_indices,
            positions,
            gate=gate,
            softmax_scale=scale,
            window=window,
            out=out,
            tile=128,
            splits=4,
        )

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
