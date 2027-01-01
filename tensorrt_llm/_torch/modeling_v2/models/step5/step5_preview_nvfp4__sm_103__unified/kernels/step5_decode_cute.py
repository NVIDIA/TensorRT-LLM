# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 sparse GQA on SM100/SM103 with BF16 paged K/V and D=192.

Each CTA processes one row, KV head and split. It reads only the 192 live
dimensions of either native or padded pages and skips empty selection tiles.
The two-stage K/V ring fits two CTAs per SM. Eight warps each own 24 output
dimensions. Both the single-split epilogue and the merge can fuse a per-head
sigmoid gate and write contiguous output.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

_PDL = bool(get_env_enable_pdl())

TILE = 64
WARPS = 8
THREADS = WARPS * 32  # 256
HEAD_DIM = 192
LOG2E = 1.4426950408889634

# Shared-memory strides for native D=192 (all bank-conflict-free on 32-bank SMEM):
#   BF16 K: 384 + 64 = 448 B (448 mod 128 = 64 -> g=0,1 hit disjoint 64B halves)
#   MMA  V: 384 + 16 = 400 B (400 mod 128 = 16 -> conflict-free writes & ldmatrix.trans!)
#   MMA  P: 64*2 + 16 = 144 B (conflict-free ldmatrix)
K_LD_BF16 = 448
SV_LD = 400
SP_LD = 144

# Merge chunk: 64 dims -> 3 chunks per head (3 * 64 = 192), coalesced 8B/lane loads
MERGE_CHUNK = 64
MAX_SPLITS = 65  # allows 1 tile/CTA for full Step-5 4104 width (65 tiles)!


# ---------------------------------------------------------------------------------------
# Inline PTX helpers
# ---------------------------------------------------------------------------------------


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(res, n, ty, loc, ip):
    return [
        ty(llvm.extractvalue(T.i32() if ty is cutlass.Int32 else T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n)
    ]


@dsl_user_op
def _cp16z(saddr, gaddr, nbytes, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(nbytes, cutlass.Int32, loc, ip),
        ],
        "{ cp.async.cg.shared.global [$1], [$2], 16, $3; mov.u32 $0, 0; }",
        "=r,r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts4(saddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip)]
        + [_ir(v, cutlass.Int32, loc, ip) for v in (a, b, c, d)],
        "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts1(saddr, a, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _lds1(saddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(saddr, cutlass.Int32, loc, ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _lds4(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg1(gaddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(gaddr, cutlass.Int64, loc, ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldg2(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg4(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg_bf16_f32(gaddr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(gaddr, cutlass.Int64, loc, ip)],
            "{ .reg .b16 h; ld.global.b16 h, [$1]; cvt.f32.bf16 $0, h; }",
            "=f,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldsm4(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldsm4t(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldsm2t(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, cutlass.Int32, loc, ip)


@dsl_user_op
def _mma_bf16(a, b, c, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_ir(v, cutlass.Int32, loc, ip) for v in a]
        + [_ir(v, cutlass.Int32, loc, ip) for v in b]
        + [_ir(v, cutlass.Float32, loc, ip) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(x, cutlass.Float32, loc, ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf2_pack(lo, hi, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(lo, cutlass.Float32, loc, ip), _ir(hi, cutlass.Float32, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _round_bf16(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(x, cutlass.Float32, loc, ip)],
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _f32_bits(x, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(T.i32(), [_ir(x, cutlass.Float32, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip)
    )


@dsl_user_op
def _bits_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(T.f32(), [_ir(x, cutlass.Int32, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip)
    )


@dsl_user_op
def _stg1(gaddr, a, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg2f(gaddr, a, b, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(a, cutlass.Float32, loc, ip),
            _ir(b, cutlass.Float32, loc, ip),
        ],
        "{ st.global.v2.f32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,l,f,f",
        loc,
        ip,
        side=True,
    )


def _sigmoid(x):
    return 1.0 / (1.0 + cute.math.exp(-cutlass.Float32(x)))


class Step5DecodeSplitKernel:
    """One CTA (8 warps = 256 threads) serves one (row, kv_head, split) over D=192."""

    def __init__(
        self,
        *,
        group: int,
        kv_heads: int,
        width: int,
        tpb: int,
        splits: int,
        tps: int,
        scale: float,
        kv_strides: tuple[int, int, int],
        q_strides: tuple[int, int],
        req64: bool,
        gated: bool,
        pdl: bool,
        region_runs: bool = False,
    ):
        assert 1 <= group <= 16 and tpb & (tpb - 1) == 0 and tpb >= 4
        self.group = group
        self.kvh = kv_heads
        self.heads = group * kv_heads
        self.width = width
        self.tpb = tpb
        self.splits = splits
        self.tps = tps
        self.n_tiles = -(-width // TILE)
        self.scale = scale * LOG2E
        self.kvs = kv_strides
        self.qs = q_strides
        self.req64 = req64
        self.gated = gated
        self.pdl = pdl
        self.region_runs = region_runs
        self.min_blocks = 2  # 2 CTAs/SM = 304 concurrent CTAs on 152-SM GB300!

        self.stages = max(1, min(2, tps))

        # Shared memory layout (128-byte aligned):
        #   s_tok: stages * 64 * 4 B (streaming token-table ring)
        #   s_any: stages * 8 * 4 B  (per-warp valid bit per stage, padded to 128B)
        #   s_raw: stages * raw_buf
        #   s_p  : 16 * SP_LD
        #   s_red: 2 * WARPS * 16 * 4
        self.o_tok = 0
        self.tok_stage_bytes = TILE * 4  # 256 B
        tok_total = -(-(self.stages * self.tok_stage_bytes) // 128) * 128
        self.o_any = tok_total
        any_total = -(-(self.stages * WARPS * 4) // 128) * 128
        self.o_raw = self.o_any + any_total

        self.raw_k = TILE * K_LD_BF16  # 28,672 B
        self.raw_v = TILE * SV_LD  # 25,600 B
        self.raw_buf = self.raw_k + self.raw_v  # 54,272 B
        after_raw = self.o_raw + self.stages * self.raw_buf

        self.o_sp = -(-after_raw // 128) * 128
        self.o_red = self.o_sp + 16 * SP_LD
        self.smem = self.o_red + 2 * WARPS * 16 * 4 + 128

    @cute.jit
    def __call__(
        self,
        sel_t: cute.Tensor,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        bt_ptr: cute.Pointer,
        req_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        rows: cutlass.Int32,
        num_pages: cutlass.Int32,
        bt_width: cutlass.Int32,
        num_requests: cutlass.Int32,
        sel_stride_g: cutlass.Int32,
        sel_stride_row: cutlass.Int32,
        gate_stride_row: cutlass.Int32,
        gate_stride_head: cutlass.Int32,
        stream,
    ):
        bt = cute.make_tensor(
            bt_ptr, cute.make_layout((num_requests, bt_width), stride=(bt_width, 1))
        )
        req = cute.make_tensor(req_ptr, cute.make_layout((rows,), stride=(1,)))
        self.kernel(
            sel_t.iterator.toint(),
            q_ptr.toint(),
            k_ptr.toint(),
            v_ptr.toint(),
            bt,
            req,
            out_ptr.toint(),
            lse_ptr.toint(),
            gate_ptr.toint(),
            rows,
            num_pages,
            bt_width,
            num_requests,
            sel_stride_g,
            sel_stride_row,
            gate_stride_row,
            gate_stride_head,
        ).launch(
            grid=[rows * self.kvh * self.splits, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.smem,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=self.min_blocks,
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
        t0,
        req_ok,
        safe_req,
        num_pages,
        bt_width,
        sel_row_base,
        mBT,
        s_tok,
        s_any,
        s_raw,
        k_base,
        v_base,
    ):
        """Resolve tile `j`'s 64 selected tokens into `s_tok[buf]` and issue cp.async of K/V."""
        tpb: cutlass.Constexpr = self.tpb
        lt: cutlass.Constexpr = tpb.bit_length() - 1
        width: cutlass.Constexpr = self.width
        ks0, ks1, ks2 = self.kvs
        tt = tidx // 4
        q4 = tidx % 4

        # Resolve token entry on q4 == 0 (64 threads -> 1 load/token) and shuffle to q4 = 0..3.
        col = (t0 + j) * TILE + tt
        ent = cutlass.Int32(-1)
        if q4 == 0:
            if req_ok & (col < width):
                tok = _ldg1(sel_row_base + cutlass.Int64(col) * 4)
                if tok >= 0:
                    lp = tok >> lt
                    if lp < bt_width:
                        page = mBT[safe_req, lp]
                        if (page >= 0) & (page < num_pages):
                            ent = page * tpb + (tok & (tpb - 1))
            _sts1(s_tok + buf * self.tok_stage_bytes + tt * 4, ent)
        ent = cute.arch.shuffle_sync(ent, (lane >> 2) * 4)

        ok = ent >= 0
        w_any = cutlass.Int32(
            cutlass.select_(cute.arch.vote_any_sync(ok), cutlass.Int32(1), cutlass.Int32(0))
        )
        if lane == 0:
            _sts1(s_any + (buf * WARPS + warp) * 4, w_any)

        e = cutlass.max(ent, 0)
        pg = cutlass.Int64(e >> lt)
        sl = e & (tpb - 1)
        n16 = cutlass.Int32(cutlass.select_(ok, cutlass.Int32(16), cutlass.Int32(0)))

        rb = s_raw + buf * self.raw_buf
        rk = rb
        rv = rb + self.raw_k

        # 192 bf16 = 384 B = 24 x 16B -> 6 x 16B per thread (q4 = 0..3)
        off = (pg * ks0 + cutlass.Int64(kvh * ks1 + sl * ks2)) * 2
        for i in cutlass.range_constexpr(6):
            b = 64 * i + 16 * q4
            _cp16z(rk + tt * K_LD_BF16 + b, k_base + off + b, n16)
            _cp16z(rv + tt * SV_LD + b, v_base + off + b, n16)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _issue_region(self, j, buf, warp, lane, kvh, leaders, s_tok, s_any, s_raw, k_base, v_base):
        """A warp copies one aligned eight-token region or zeros for a missing page."""
        first = cute.arch.shuffle_sync(leaders, j - 1)
        valid = first >= 0
        if lane < 8:
            slot = cutlass.Int32(cutlass.select_(valid, first + lane, cutlass.Int32(-1)))
            _sts1(s_tok + buf * self.tok_stage_bytes + (warp * 8 + lane) * 4, slot)
        if lane == 0:
            any_valid = cutlass.Int32(cutlass.select_(valid, cutlass.Int32(1), cutlass.Int32(0)))
            _sts1(s_any + (buf * WARPS + warp) * 4, any_valid)

        # Each group of eight lanes copies an aligned 128-byte segment per instruction.
        ks0, ks1, ks2 = self.kvs
        safe = cutlass.max(first, 0)
        row = warp * 8 + (lane >> 3)
        part = 16 * (lane & 7)
        pos = (safe & 31) + (lane >> 3)
        off = (cutlass.Int64(safe >> 5) * ks0 + cutlass.Int64(kvh * ks1 + pos * ks2)) * 2
        n16 = cutlass.Int32(cutlass.select_(valid, cutlass.Int32(16), cutlass.Int32(0)))
        rk = s_raw + buf * self.raw_buf
        rv = rk + self.raw_k
        for half in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(3):
                b = 128 * i + part
                src = off + half * 4 * ks2 * 2 + b
                r = row + half * 4
                _cp16z(rk + r * K_LD_BF16 + b, k_base + src, n16)
                _cp16z(rv + r * SV_LD + b, v_base + src, n16)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        sel_base: cutlass.Int64,
        q_base: cutlass.Int64,
        k_base: cutlass.Int64,
        v_base: cutlass.Int64,
        mBT: cute.Tensor,
        mReq: cute.Tensor,
        out_base: cutlass.Int64,
        lse_base: cutlass.Int64,
        gate_base: cutlass.Int64,
        rows: cutlass.Int32,
        num_pages: cutlass.Int32,
        bt_width: cutlass.Int32,
        num_requests: cutlass.Int32,
        sel_stride_g: cutlass.Int32,
        sel_stride_row: cutlass.Int32,
        gate_stride_row: cutlass.Int32,
        gate_stride_head: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        g = lane // 4
        c = lane % 4

        group: cutlass.Constexpr = self.group
        kvh_n: cutlass.Constexpr = self.kvh
        splits: cutlass.Constexpr = self.splits
        tps: cutlass.Constexpr = self.tps
        n_tiles_all: cutlass.Constexpr = self.n_tiles
        stages: cutlass.Constexpr = self.stages

        row = bidx // (kvh_n * splits)
        kvh = (bidx // splits) % kvh_n
        split = bidx % splits
        t0 = split * tps
        n_t = cutlass.min(tps, n_tiles_all - t0)

        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((self.smem - 128,), stride=(1,)), byte_alignment=128
        )
        sbase = cutlass.Int32(base_t.iterator.toint())
        s_tok = sbase + self.o_tok
        s_any = sbase + self.o_any
        s_raw = sbase + self.o_raw
        s_p = sbase + self.o_sp
        s_red = sbase + self.o_red

        # ---- Load Q (6 iterations x 32 dims = 192 dims exact!) BEFORE PDL wait ----
        qa = cute.make_rmem_tensor(cute.make_layout((6, 4), stride=(4, 1)), cutlass.Int32)
        qb = cute.make_rmem_tensor(cute.make_layout((6, 4), stride=(4, 1)), cutlass.Int32)
        qs0, qs1 = self.qs
        q_row = q_base + (cutlass.Int64(row) * qs0 + cutlass.Int64(kvh * group) * qs1) * 2
        hac = cutlass.min(g, group - 1)
        hb = g + 8
        hbc = cutlass.min(hb, group - 1)
        q_ptr_a = q_row + cutlass.Int64(hac) * (qs1 * 2)
        q_ptr_b = q_row + cutlass.Int64(hbc) * (qs1 * 2)
        for m in cutlass.range_constexpr(6):
            off = cutlass.Int64((32 * m + 8 * c) * 2)
            w4 = _ldg4(q_ptr_a + off)
            w4b = _ldg4(q_ptr_b + off)
            for e in cutlass.range_constexpr(4):
                wa = w4[e]
                wb = w4b[e]
                qa[m, e] = cutlass.Int32(cutlass.select_(g < group, wa, cutlass.Int32(0)))
                qb[m, e] = cutlass.Int32(cutlass.select_(hb < group, wb, cutlass.Int32(0)))

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        rq = cutlass.Int64(mReq[row])
        req_ok = (rq >= 0) & (rq < num_requests)
        safe_req = cutlass.Int32(
            cutlass.min(cutlass.max(rq, cutlass.Int64(0)), cutlass.Int64(num_requests - 1))
        )
        sel_row_base = (
            sel_base + (cutlass.Int64(kvh) * sel_stride_g + cutlass.Int64(row) * sel_stride_row) * 4
        )

        # Pre-issue first (stages - 1) tiles (at least tile 0 when n_t > 0)
        for s in cutlass.range_constexpr(max(stages - 1, 1)):
            if s < n_t:
                self._issue(
                    s,
                    s,
                    tidx,
                    warp,
                    lane,
                    kvh,
                    t0,
                    req_ok,
                    safe_req,
                    num_pages,
                    bt_width,
                    sel_row_base,
                    mBT,
                    s_tok,
                    s_any,
                    s_raw,
                    k_base,
                    v_base,
                )

        # The first tile may contain a partial tail. In the remaining tiles, each
        # warp reads a full aligned 8-token region or eight padding entries. Lane k
        # looks up this warp's first physical slot for tile k+1 in parallel.
        leaders = cutlass.Int32(-1)
        if const_expr(self.region_runs):
            col = (t0 + lane + 1) * TILE + warp * 8
            if req_ok & (lane + 1 < n_t) & (col < self.width):
                tok = _ldg1(sel_row_base + cutlass.Int64(col) * 4)
                if tok >= 0:
                    lp = tok >> 5
                    if lp < bt_width:
                        page = mBT[safe_req, lp]
                        if (page >= 0) & (page < num_pages):
                            leaders = page * 32 + (tok & 31)

        neg_inf = cutlass.Float32(-math.inf)
        st = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        st[0] = neg_inf
        st[1] = neg_inf
        st[2] = cutlass.Float32(0.0)
        st[3] = cutlass.Float32(0.0)
        # 3 n-tiles of 8 per warp -> 24 dims/warp * 8 warps = 192 dims!
        acc = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)

        score_scale = cutlass.Float32(self.scale)

        # Loop-invariant per-thread offsets
        ktok = warp * 8 + g
        k_src = ktok * K_LD_BF16 + 16 * c

        ta = warp * 8 + 2 * c
        p_st_g = s_p + g * SP_LD + ta * 2
        p_st_h = p_st_g + 8 * SP_LD
        p_ld = s_p + ((lane % 8) + 8 * ((lane // 8) % 2)) * SP_LD + 16 * (lane // 16)

        # Unswizzled conflict-free V ldmatrix offsets (SV_LD = 400 B -> 400 mod 128 = 16!):
        # Warp w owns 3 chunks: 3*w, 3*w + 1 (via ldsm4t), and 3*w + 2 (via ldsm2t).
        v_ld_row = ((lane % 8) + 8 * ((lane // 8) % 2)) * SV_LD
        v_ld01 = v_ld_row + 16 * (3 * warp + (lane // 16))
        v_ld2 = v_ld_row + 16 * (3 * warp + 2)

        red_g = s_red + g * WARPS * 4
        red_h = s_red + (g + 8) * WARPS * 4

        for j in cutlass.range(n_t):
            buf = j % stages
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()  # [A] tile j landed; slot (j + stages - 1) % stages is free

            if const_expr(stages > 1):
                if j + stages - 1 < n_t:
                    if const_expr(self.region_runs):
                        self._issue_region(
                            j + 1,
                            (j + 1) % stages,
                            warp,
                            lane,
                            kvh,
                            leaders,
                            s_tok,
                            s_any,
                            s_raw,
                            k_base,
                            v_base,
                        )
                    else:
                        self._issue(
                            j + stages - 1,
                            (j + stages - 1) % stages,
                            tidx,
                            warp,
                            lane,
                            kvh,
                            t0,
                            req_ok,
                            safe_req,
                            num_pages,
                            bt_width,
                            sel_row_base,
                            mBT,
                            s_tok,
                            s_any,
                            s_raw,
                            k_base,
                            v_base,
                        )

            # CTA-uniform early exit for all-`-1` tiles (zero extra barriers!)
            av0 = _lds4(s_any + buf * WARPS * 4)
            av1 = _lds4(s_any + buf * WARPS * 4 + 16)
            tile_valid = av0[0] | av0[1] | av0[2] | av0[3] | av1[0] | av1[1] | av1[2] | av1[3]

            if tile_valid != 0:
                rb = s_raw + buf * self.raw_buf
                rk = rb
                rv = rb + self.raw_k
                s_tok_b = s_tok + buf * self.tok_stage_bytes

                # -- S = q K^T over 6 chunks (6 x 32 = 192 dims)
                zero = cutlass.Float32(0.0)
                sa = [zero, zero, zero, zero]
                sb = [zero, zero, zero, zero]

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

                # Mask + scale; tokens ta = 8w + 2c, ta + 1
                ea = _lds1(s_tok_b + ta * 4)
                eb = _lds1(s_tok_b + (ta + 1) * 4)
                s0 = cutlass.Float32(
                    cutlass.select_(ea >= 0, (sa[0] + sb[0]) * score_scale, neg_inf)
                )
                s1 = cutlass.Float32(
                    cutlass.select_(eb >= 0, (sa[1] + sb[1]) * score_scale, neg_inf)
                )
                s2 = cutlass.Float32(
                    cutlass.select_(ea >= 0, (sa[2] + sb[2]) * score_scale, neg_inf)
                )
                s3 = cutlass.Float32(
                    cutlass.select_(eb >= 0, (sa[3] + sb[3]) * score_scale, neg_inf)
                )
                mg = cute.arch.fmax(s0, s1)
                mh = cute.arch.fmax(s2, s3)
                mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=1))
                mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=1))
                mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=2))
                mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=2))
                if c == 0:
                    _sts1(red_g + warp * 4, _f32_bits(mg))
                    _sts1(red_h + warp * 4, _f32_bits(mh))
                cute.arch.sync_threads()  # Warp maxima are ready.
                rg0 = _lds4(red_g)
                rg1 = _lds4(red_g + 16)
                rh0 = _lds4(red_h)
                rh1 = _lds4(red_h + 16)
                tmg = st[0]
                tmh = st[1]
                for e in cutlass.range_constexpr(4):
                    tmg = cute.arch.fmax(tmg, cute.arch.fmax(_bits_f32(rg0[e]), _bits_f32(rg1[e])))
                    tmh = cute.arch.fmax(tmh, cute.arch.fmax(_bits_f32(rh0[e]), _bits_f32(rh1[e])))
                safe_g = cutlass.Float32(cutlass.select_(tmg == neg_inf, cutlass.Float32(0.0), tmg))
                safe_h = cutlass.Float32(cutlass.select_(tmh == neg_inf, cutlass.Float32(0.0), tmh))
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
                cute.arch.sync_threads()  # All warps can read the probability tile.
                # -- O += P V: this warp's dims 24w .. 24w + 23 (3 n-tiles of 8!)
                if cute.arch.vote_any_sync((corr_g != 1.0) | (corr_h != 1.0)):
                    for nt in cutlass.range_constexpr(3):
                        acc[nt, 0] = acc[nt, 0] * corr_g
                        acc[nt, 1] = acc[nt, 1] * corr_g
                        acc[nt, 2] = acc[nt, 2] * corr_h
                        acc[nt, 3] = acc[nt, 3] * corr_h
                for kk in cutlass.range_constexpr(4):
                    a = _ldsm4(p_ld + 32 * kk)
                    b01 = _ldsm4t(rv + v_ld01 + 16 * kk * SV_LD)
                    b2 = _ldsm2t(rv + v_ld2 + 16 * kk * SV_LD)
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

        # ---- Reduce running sums across quad & warps ----
        lsg = st[2]
        lsh = st[3]
        lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=1)
        lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=1)
        lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=2)
        lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=2)
        cute.arch.sync_threads()
        if c == 0:
            _sts1(red_g + warp * 4, _f32_bits(lsg))
            _sts1(red_h + warp * 4, _f32_bits(lsh))
        cute.arch.sync_threads()
        ug0 = _lds4(red_g)
        ug1 = _lds4(red_g + 16)
        uh0 = _lds4(red_h)
        uh1 = _lds4(red_h + 16)
        tsg = cutlass.Float32(0.0)
        tsh = cutlass.Float32(0.0)
        for e in cutlass.range_constexpr(4):
            tsg = tsg + _bits_f32(ug0[e]) + _bits_f32(ug1[e])
            tsh = tsh + _bits_f32(uh0[e]) + _bits_f32(uh1[e])

        # ---- Epilogue ----
        ig = cutlass.Float32(0.0)
        ih = cutlass.Float32(0.0)
        if tsg > 0.0:
            ig = cutlass.Float32(1.0) / tsg
        if tsh > 0.0:
            ih = cutlass.Float32(1.0) / tsh

        heads: cutlass.Constexpr = self.heads
        hg = kvh * group + g
        hh = kvh * group + g + 8
        okg = g < group
        okh = (g + 8) < group

        sig_g = cutlass.Float32(1.0)
        sig_h = cutlass.Float32(1.0)
        if const_expr(splits == 1 and self.gated):
            if okg:
                sig_g = _sigmoid(
                    _ldg_bf16_f32(
                        gate_base
                        + (cutlass.Int64(row) * gate_stride_row + hg * gate_stride_head) * 2
                    )
                )
            if okh:
                sig_h = _sigmoid(
                    _ldg_bf16_f32(
                        gate_base
                        + (cutlass.Int64(row) * gate_stride_row + hh * gate_stride_head) * 2
                    )
                )

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        for nt in cutlass.range_constexpr(3):
            d = 24 * warp + 8 * nt + 2 * c
            og0 = acc[nt, 0] * ig
            og1 = acc[nt, 1] * ig
            oh0 = acc[nt, 2] * ih
            oh1 = acc[nt, 3] * ih
            if const_expr(splits == 1):
                ag = out_base + (cutlass.Int64(row) * heads + hg) * (HEAD_DIM * 2) + d * 2
                ah = out_base + (cutlass.Int64(row) * heads + hh) * (HEAD_DIM * 2) + d * 2
                if okg:
                    if const_expr(self.gated):
                        og0 = _round_bf16(og0) * sig_g
                        og1 = _round_bf16(og1) * sig_g
                    _stg1(ag, _bf2_pack(og0, og1))
                if okh:
                    if const_expr(self.gated):
                        oh0 = _round_bf16(oh0) * sig_h
                        oh1 = _round_bf16(oh1) * sig_h
                    _stg1(ah, _bf2_pack(oh0, oh1))
            else:
                pg_ = (
                    out_base
                    + ((cutlass.Int64(split) * rows + row) * heads + hg) * (HEAD_DIM * 4)
                    + d * 4
                )
                ph_ = (
                    out_base
                    + ((cutlass.Int64(split) * rows + row) * heads + hh) * (HEAD_DIM * 4)
                    + d * 4
                )
                if okg:
                    _stg2f(pg_, og0, og1)
                if okh:
                    _stg2f(ph_, oh0, oh1)

        if const_expr(splits > 1):
            if warp == 0:
                if c == 0:
                    if okg:
                        lse_g = neg_inf
                        if tsg > 0.0:
                            lse_g = st[0] + cute.math.log2(tsg)
                        _stg1(
                            lse_base + ((cutlass.Int64(split) * rows + row) * heads + hg) * 4,
                            _f32_bits(lse_g),
                        )
                    if okh:
                        lse_h = neg_inf
                        if tsh > 0.0:
                            lse_h = st[1] + cute.math.log2(tsh)
                        _stg1(
                            lse_base + ((cutlass.Int64(split) * rows + row) * heads + hh) * 4,
                            _f32_bits(lse_h),
                        )


Step5DecodeSplitKernel.kernel.set_name_prefix(
    Step5DecodeSplitKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------------------
# Native D=192 Merge Kernel (CHUNK = 64, up to 65 splits, fused head-wise sigmoid gate)
# ---------------------------------------------------------------------------------------


class Step5DecodeMergeKernel:
    """Merge `splits` FP32 partials [splits, rows, heads, 192] -> BF16 [rows, heads, 192]."""

    def __init__(self, *, heads: int, splits: int, gated: bool, pdl: bool):
        assert HEAD_DIM % MERGE_CHUNK == 0 and 1 < splits <= MAX_SPLITS
        self.heads = heads
        self.splits = splits
        self.gated = gated
        self.pdl = pdl
        self.chunks = HEAD_DIM // MERGE_CHUNK  # 3
        self.warps = max(2, min(8, splits))
        self.spw = -(-splits // self.warps)

    @cute.jit
    def __call__(
        self,
        out_t: cute.Tensor,
        part_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        rows: cutlass.Int32,
        gate_stride_row: cutlass.Int32,
        gate_stride_head: cutlass.Int32,
        stream,
    ):
        lse = cute.make_tensor(
            lse_ptr,
            cute.make_layout(
                (self.splits, rows, self.heads), stride=(rows * self.heads, self.heads, 1)
            ),
        )
        self.kernel(
            part_ptr.toint(),
            lse,
            out_t.iterator.toint(),
            gate_ptr.toint(),
            rows,
            gate_stride_row,
            gate_stride_head,
        ).launch(
            grid=[rows * self.heads * self.chunks, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=self.warps * MERGE_CHUNK * 4 + 64,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        part_base: cutlass.Int64,
        mLse: cute.Tensor,
        out_base: cutlass.Int64,
        gate_base: cutlass.Int64,
        rows: cutlass.Int32,
        gate_stride_row: cutlass.Int32,
        gate_stride_head: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        per_row: cutlass.Constexpr = self.heads * self.chunks
        spw: cutlass.Constexpr = self.spw
        row = bidx // per_row
        head = (bidx % per_row) // self.chunks
        c0 = (bidx % self.chunks) * MERGE_CHUNK

        red = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32,
            cute.make_layout((self.warps, MERGE_CHUNK), stride=(MERGE_CHUNK, 1)),
            byte_alignment=16,
        )

        # Prefetch head-wise scalar gate BEFORE PDL wait!
        sig_g = cutlass.Float32(1.0)
        if const_expr(self.gated):
            if tidx < 32:
                gval = _ldg_bf16_f32(
                    gate_base + (cutlass.Int64(row) * gate_stride_row + head * gate_stride_head) * 2
                )
                sig_g = _sigmoid(gval)

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        neg_inf = cutlass.Float32(-math.inf)
        l0 = neg_inf
        l1 = neg_inf
        l2 = neg_inf
        if lane < self.splits:
            l0 = mLse[lane, row, head]
        if const_expr(self.splits > 32):
            if lane + 32 < self.splits:
                l1 = mLse[lane + 32, row, head]
        if const_expr(self.splits > 64):
            if lane + 64 < self.splits:
                l2 = mLse[lane + 64, row, head]

        # Each lane loads 2 floats (64 floats/warp = MERGE_CHUNK) via coalesced ld.global.v2.b32
        p0 = cute.make_rmem_tensor(cute.make_layout((spw,), stride=(1,)), cutlass.Float32)
        p1 = cute.make_rmem_tensor(cute.make_layout((spw,), stride=(1,)), cutlass.Float32)
        for jj in cutlass.range_constexpr(spw):
            sidx = cutlass.min(warp_i * spw + jj, self.splits - 1)
            w2 = _ldg2(
                part_base
                + ((cutlass.Int64(sidx) * rows + row) * self.heads + head) * (HEAD_DIM * 4)
                + (c0 + 2 * lane) * 4
            )
            p0[jj] = _bits_f32(w2[0])
            p1[jj] = _bits_f32(w2[1])

        mx = cute.arch.warp_reduction_max(cute.arch.fmax(cute.arch.fmax(l0, l1), l2))
        w0 = cutlass.Float32(0.0)
        w1 = cutlass.Float32(0.0)
        w2_s = cutlass.Float32(0.0)
        if mx > neg_inf:
            w0 = _ex2(l0 - mx)
            if const_expr(self.splits > 32):
                w1 = _ex2(l1 - mx)
            if const_expr(self.splits > 64):
                w2_s = _ex2(l2 - mx)
        den = cute.arch.warp_reduction_sum(w0 + w1 + w2_s)

        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        for jj in cutlass.range_constexpr(spw):
            sidx = warp_i * spw + jj
            wa = cute.arch.shuffle_sync(w0, sidx % 32)
            w = wa
            if const_expr(self.splits > 32):
                wb = cute.arch.shuffle_sync(w1, sidx % 32)
                w = cutlass.Float32(cutlass.select_(sidx < 32, wa, wb))
            if const_expr(self.splits > 64):
                wc = cute.arch.shuffle_sync(w2_s, sidx % 32)
                w = cutlass.Float32(cutlass.select_(sidx < 64, w, wc))
            w = cutlass.Float32(cutlass.select_(sidx < self.splits, w, cutlass.Float32(0.0)))
            acc0 = w * p0[jj] + acc0
            acc1 = w * p1[jj] + acc1

        red[warp_i, 2 * lane] = acc0
        red[warp_i, 2 * lane + 1] = acc1
        cute.arch.sync_threads()

        # First warp (32 lanes) reduces 64 dims -> 32 packed bf16x2 stores (128B coalesced!)
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if tidx < 32:
            t0 = cutlass.Float32(0.0)
            t1 = cutlass.Float32(0.0)
            for w_ in cutlass.range_constexpr(self.warps):
                t0 = t0 + red[w_, 2 * tidx]
                t1 = t1 + red[w_, 2 * tidx + 1]
            inv_den = cutlass.Float32(0.0)
            if den > 0.0:
                inv_den = 1.0 / den
            m0 = t0 * inv_den
            m1 = t1 * inv_den
            if const_expr(self.gated):
                m0 = _round_bf16(m0) * sig_g
                m1 = _round_bf16(m1) * sig_g
            dst = (
                out_base
                + (cutlass.Int64(row) * self.heads + head) * (HEAD_DIM * 2)
                + (c0 + 2 * tidx) * 2
            )
            _stg1(dst, _bf2_pack(m0, m1))


Step5DecodeMergeKernel.kernel.set_name_prefix(
    Step5DecodeMergeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------------------
# GB300 (152 SMs, 304 CTAs/wave) Split-K Policy & Cached Launch Wrapper
# ---------------------------------------------------------------------------------------

_COMPILED: dict = {}

# GB300 supports 304 concurrent CTAs at two CTAs per SM.
_SPLIT_TABLE = ((1, 65), (8, 33), (16, 17), (32, 9), (64, 4), (128, 2))


def plan_splits(
    rows: int,
    kv_heads: int,
    width: int,
    splits_override: int | None = None,
) -> tuple[int, int]:
    """Return `(splits, tiles_per_split)` filling GB300 waves cleanly."""
    n_tiles = max(1, -(-width // TILE))
    if splits_override is not None:
        want = max(1, min(n_tiles, int(splits_override), MAX_SPLITS))
    else:
        pairs = rows * kv_heads
        want = 1
        for bound, sp in _SPLIT_TABLE:
            if pairs <= bound:
                want = sp
                break
        want = max(1, min(n_tiles, want, MAX_SPLITS))
    tps = -(-n_tiles // want)
    return -(-n_tiles // tps), tps


def _ptr(t: torch.Tensor, dtype, align: int = 16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def step5_decode_sparse_gqa_cute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    tokens_per_block: int = 32,
    softmax_scale: float | None = None,
    return_flat: bool = False,
    splits_override: int | None = None,
    use_pdl: bool | None = None,
    out: torch.Tensor | None = None,
    region_runs: bool = False,
) -> torch.Tensor:
    """Native Step-5 D=192 multi-group SM100/SM103 CuTe DSL decode sparse GQA.

    Args:
        q: `[T, H, D_q]` bf16 (`D_q >= 192`, unit inner stride; reads ONLY dims `0..191`).
        k_cache: [pages, G, tpb, D_k] BF16 with D_k >= 192.
        v_cache: same shape, dtype, and strides as `k_cache`.
        block_table: `[num_requests, bt_width]` int32, row-contiguous.
        selected_tokens: `[G, T, K]` int32 (or `[T, K]` when `G == 1`), unit inner stride.
        request_indices: `[T]` contiguous int32 or int64.
        gate: optional `[T, H]` bf16 scalar-per-head gate logits -> fuses `bf16(out) * sigmoid(gate)`.
        tokens_per_block: KV cache page size (default 32, power of 2).
        softmax_scale: attention scale (default `192 ** -0.5`).
        out: Optional contiguous BF16 output with shape [T, H * 192] or [T, H, 192].
        return_flat: if True, returns contiguous `[T, H * 192]`; else `[T, H, 192]`.
        splits_override: optional explicit split-K count for tuning/ablation.
        use_pdl: enable programmatic dependent launch, or use the process default.
        region_runs: after the first eight entries, each group of eight selected tokens
            is an aligned contiguous region or entirely padding.

    Returns:
        Contiguous BF16 tensor `[T, H * 192]` if `return_flat` else `[T, H, 192]`.
    """
    rows, num_q_heads, q_dim = q.shape
    num_pages, kv_heads, tpb, kv_dim = k_cache.shape
    assert q.dtype == torch.bfloat16 and q.stride(2) == 1 and q_dim >= HEAD_DIM
    assert tpb == tokens_per_block and v_cache.shape == k_cache.shape
    assert k_cache.stride() == v_cache.stride()
    assert k_cache.stride(3) == 1
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert block_table.stride(0) == block_table.shape[1], "row-contiguous block_table required"
    assert request_indices.is_contiguous() and request_indices.dtype in (torch.int32, torch.int64)
    assert num_q_heads % kv_heads == 0
    group = num_q_heads // kv_heads
    assert 1 <= group <= 16

    if selected_tokens.ndim == 2:
        assert kv_heads == 1, "2D selected_tokens only allowed when kv_heads == 1"
        sel_3d = selected_tokens.unsqueeze(0)
    else:
        assert selected_tokens.ndim == 3 and selected_tokens.shape[0] == kv_heads
        sel_3d = selected_tokens
    assert sel_3d.dtype == torch.int32 and sel_3d.stride(2) == 1
    width = sel_3d.shape[2]

    if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        raise ValueError("Step-5 sparse decode requires BF16 K and V pages")
    assert kv_dim >= HEAD_DIM

    scale = float(HEAD_DIM**-0.5) if softmax_scale is None else float(softmax_scale)
    if out is None:
        out = torch.empty((rows, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    else:
        assert out.dtype == q.dtype and out.device == q.device and out.is_contiguous()
        out = out.view(rows, num_q_heads, HEAD_DIM)
    if rows == 0:
        return out.view(rows, num_q_heads * HEAD_DIM) if return_flat else out

    gated = gate is not None
    if gated:
        assert gate.dtype == torch.bfloat16 and gate.shape == (rows, num_q_heads)
        gate_t = gate
        gate_stride_row = gate.stride(0)
        gate_stride_head = gate.stride(1)
    else:
        gate_t = q
        gate_stride_row = 0
        gate_stride_head = 0

    n_splits, tps = plan_splits(rows, kv_heads, width, splits_override=splits_override)
    pdl_flag = _PDL if use_pdl is None else bool(use_pdl)
    req64 = request_indices.dtype == torch.int64

    if n_splits > 1:
        part = torch.empty(
            (n_splits, rows, num_q_heads, HEAD_DIM), dtype=torch.float32, device=q.device
        )
        lse = torch.empty((n_splits, rows, num_q_heads), dtype=torch.float32, device=q.device)
        o_t, l_t = part, lse
    else:
        o_t, l_t = out, out

    # The initial tile is resolved individually. One warp can cache another 32 regions.
    region_runs = region_runs and tpb == 32 and width == 4104 and 2 <= tps <= 33
    split_key = (
        "s5_split",
        group,
        kv_heads,
        width,
        tpb,
        n_splits,
        tps,
        scale,
        tuple(k_cache.stride()[:3]),
        tuple(q.stride()[:2]),
        req64,
        gated and n_splits == 1,
        pdl_flag,
        region_runs,
    )
    fn = _COMPILED.get(split_key)
    if fn is None:
        kern = Step5DecodeSplitKernel(
            group=group,
            kv_heads=kv_heads,
            width=width,
            tpb=tpb,
            splits=n_splits,
            tps=tps,
            scale=scale,
            kv_strides=tuple(k_cache.stride()[:3]),
            q_strides=tuple(q.stride()[:2]),
            req64=req64,
            gated=gated and n_splits == 1,
            pdl=pdl_flag,
            region_runs=region_runs,
        )
        fn = cute.compile(
            kern,
            from_dlpack(sel_3d, assumed_align=4).mark_layout_dynamic(leading_dim=2),
            _ptr(q, cutlass.BFloat16),
            _ptr(k_cache, cutlass.BFloat16),
            _ptr(v_cache, cutlass.BFloat16),
            _ptr(block_table, cutlass.Int32, 4),
            _ptr(request_indices, cutlass.Int64 if req64 else cutlass.Int32, 8 if req64 else 4),
            _ptr(o_t, cutlass.Float32),
            _ptr(l_t, cutlass.Float32),
            _ptr(gate_t, cutlass.BFloat16, 2),
            cutlass.Int32(rows),
            cutlass.Int32(num_pages),
            cutlass.Int32(block_table.shape[1]),
            cutlass.Int32(block_table.shape[0]),
            cutlass.Int32(sel_3d.stride(0)),
            cutlass.Int32(sel_3d.stride(1)),
            cutlass.Int32(gate_stride_row),
            cutlass.Int32(gate_stride_head),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[split_key] = fn

    fn(
        sel_3d,
        q.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        block_table.data_ptr(),
        request_indices.data_ptr(),
        o_t.data_ptr(),
        l_t.data_ptr(),
        gate_t.data_ptr(),
        rows,
        num_pages,
        block_table.shape[1],
        block_table.shape[0],
        sel_3d.stride(0),
        sel_3d.stride(1),
        gate_stride_row,
        gate_stride_head,
    )

    if n_splits > 1:
        merge_key = ("s5_merge", num_q_heads, n_splits, gated, pdl_flag)
        mfn = _COMPILED.get(merge_key)
        if mfn is None:
            mkern = Step5DecodeMergeKernel(
                heads=num_q_heads,
                splits=n_splits,
                gated=gated,
                pdl=pdl_flag,
            )
            mfn = cute.compile(
                mkern,
                from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=2),
                _ptr(part, cutlass.Float32),
                _ptr(lse, cutlass.Float32, 4),
                _ptr(gate_t, cutlass.BFloat16, 2),
                cutlass.Int32(rows),
                cutlass.Int32(gate_stride_row),
                cutlass.Int32(gate_stride_head),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
            _COMPILED[merge_key] = mfn
        mfn(
            out,
            part.data_ptr(),
            lse.data_ptr(),
            gate_t.data_ptr(),
            rows,
            gate_stride_row,
            gate_stride_head,
        )

    return out.view(rows, num_q_heads * HEAD_DIM) if return_flat else out
