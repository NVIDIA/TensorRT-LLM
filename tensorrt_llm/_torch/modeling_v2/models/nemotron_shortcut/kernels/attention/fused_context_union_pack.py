# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SMEM-resident context union + tile packer (CuTe DSL) for Rubin SM107.

Replaces the 3 global-bitmap O(L) kernels (_index_bits_kernel + _index_union_kernel + _pack_kernel)
with one SMEM-resident CuTe DSL kernel that reads `indices[N, TOPK]` and writes `(k_rows, v_rows,
mask, tiles)` directly without allocating or touching global `bits`, `scratch`, or `union` buffers.
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_PAD_ROW = 0x7FFFFFFF
_BN = 128

# Diagnostic A/B switch (defaults on; set "0" to fall back to separate index_union + pack launches in ablations).
_SM107_FUSED_CTX_UNION_PACK = os.environ.get("TLLM_SHORTCUT_SM107_FUSED_CTX_UNION_PACK", "1") != "0"


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(v, *, loc=None, ip=None):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _uv(v, *, loc=None, ip=None):
    return Uint32(v).ir_value(loc=loc, ip=ip)


def _lv(v, *, loc=None, ip=None):
    return Int64(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _ldg_i32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(), [_lv(addr, loc=loc, ip=ip)], "ld.global.s32 $0, [$1];", "=r,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ldg_v4_i32(addr, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v4.s32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stg_i32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_zero(saddr, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(saddr, loc=loc, ip=ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_u32(saddr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(saddr, loc=loc, ip=ip), _uv(val, loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_u32(saddr, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(), [_iv(saddr, loc=loc, ip=ip)], "ld.shared.u32 $0, [$1];", "=r,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _lds_v2_u32(saddr, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [_iv(saddr, loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _lds_v4_u32(saddr, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [_iv(saddr, loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atom_shared_or_u32(saddr, mask, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(saddr, loc=loc, ip=ip), _uv(mask, loc=loc, ip=ip)],
        "atom.shared.or.b32 _, [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_up_i32(val, delta, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(val, loc=loc, ip=ip), _iv(delta, loc=loc, ip=ip)],
            "{\n"
            ".reg .pred p;\n"
            "shfl.sync.up.b32 $0|p, $1, $2, 0, 0xffffffff;\n"
            "@!p mov.s32 $0, 0;\n"
            "}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_sync(pred_i32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(),
            [_iv(pred_i32, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nvote.sync.ballot.b32 $0, p, 0xffffffff;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


class FusedContextUnionPackKernel:
    """Single-launch SMEM union + tile packer for SparseContextAttention (ROWS in {8, 16, 32}, BN=128).

    For ROWS=32, each position uses 1 uint32 word in SMEM holding all 32 row membership bits.
    For ROWS=16, 2 adjacent positions share 1 uint32 word (2 x uint16 masks).
    For ROWS=8, 4 adjacent positions share 1 uint32 word (4 x uint8 masks).
    512 threads (16 warps) zero the SMEM chunk via st.shared.v4, scatter indices via ld.global.v4 +
    atom.shared.or, compact 2048-position slabs via ld.shared.v4/v2/v1 + warp prefix sums, and emit
    up to 4 full 128-key tiles in parallel per barrier.
    """

    def __init__(self, topk: int = 2048, chunk_pos: int = 49152, rows: int = 32):
        assert chunk_pos % 2048 == 0
        assert rows in (8, 16, 32)
        assert topk >= 4 and (topk & (topk - 1)) == 0
        self.topk = topk
        self.topk_shift = topk.bit_length() - 1
        self.topk_mask = topk - 1
        self.topk_v4_shift = (topk // 4).bit_length() - 1
        self.topk_v4_mask = (topk // 4) - 1
        self.chunk_pos = chunk_pos
        self.rows = rows
        self.chunk_words = (
            chunk_pos if rows == 32 else (chunk_pos // 2 if rows == 16 else chunk_pos // 4)
        )
        self.threads = 512
        self.warps = 16
        self.slab_words = (
            2048 if rows == 32 else (1024 if rows == 16 else 512)
        )  # 2048 positions per slab
        self.buf_cap = _BN + 2048  # max tail (127) + max slab (2048)
        self.tile_mask_words = rows * 4  # 128 for ROWS=32, 64 for ROWS=16, 32 for ROWS=8

    @cute.jit
    def __call__(
        self,
        indices_addr: Int64,
        indices_stride: Int32,
        row_len_addr: Int64,
        item_row0_addr: Int64,
        item_rows_addr: Int64,
        item_kv_base_addr: Int64,
        k_rows_addr: Int64,
        v_rows_addr: Int64,
        list_stride: Int32,
        mask_addr: Int64,
        mask_stride: Int32,
        tiles_addr: Int64,
        kv_heads: Int32,
        v_offset: Int32,
        num_items: Int32,
        stream: cuda.CUstream,
    ):
        cw = self.chunk_words
        bc = self.buf_cap
        nw = self.warps
        tmw = 4 * self.tile_mask_words

        @cute.struct
        class SharedStorage:
            bitmap: cute.struct.Align[cute.struct.MemRange[Uint32, cw], 16]
            buf_pos: cute.struct.Align[cute.struct.MemRange[Uint32, bc], 16]
            buf_msk: cute.struct.Align[cute.struct.MemRange[Uint32, bc], 16]
            warp_cnt: cute.struct.Align[cute.struct.MemRange[Uint32, nw + 1], 16]
            tile_msk: cute.struct.Align[cute.struct.MemRange[Uint32, tmw], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            indices_addr,
            indices_stride,
            row_len_addr,
            item_row0_addr,
            item_rows_addr,
            item_kv_base_addr,
            k_rows_addr,
            v_rows_addr,
            list_stride,
            mask_addr,
            mask_stride,
            tiles_addr,
            kv_heads,
            v_offset,
        ).launch(
            grid=(num_items, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        indices_addr: Int64,
        indices_stride: Int32,
        row_len_addr: Int64,
        item_row0_addr: Int64,
        item_rows_addr: Int64,
        item_kv_base_addr: Int64,
        k_rows_addr: Int64,
        v_rows_addr: Int64,
        list_stride: Int32,
        mask_addr: Int64,
        mask_stride: Int32,
        tiles_addr: Int64,
        kv_heads: Int32,
        v_offset: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        t_grp = tid >> 7
        t_lane = tid & 127
        t_wid = t_lane >> 5

        storage = cutlass.memory.SmemAllocator().allocate(self.shared_storage)
        bmp_base = storage.bitmap.data_ptr().toint()
        pos_base = storage.buf_pos.data_ptr().toint()
        msk_base = storage.buf_msk.data_ptr().toint()
        wcnt_base = storage.warp_cnt.data_ptr().toint()
        tmsk_base = storage.tile_msk.data_ptr().toint()

        first = _ldg_i32(item_row0_addr + Int64(item) * 4)
        nrows = _ldg_i32(item_rows_addr + Int64(item) * 4)
        if nrows > Int32(self.rows):
            nrows = Int32(self.rows)
        kv_row0 = _ldg_i32(item_kv_base_addr + Int64(item) * 4)
        max_len = (
            _ldg_i32(row_len_addr + Int64(first + nrows - Int32(1)) * 4)
            if nrows > Int32(0)
            else Int32(0)
        )

        entries = nrows * Int32(self.topk)
        entries_v4 = entries >> 2
        can_v4 = ((indices_stride & Int32(3)) == Int32(0)) and (
            (Int32(indices_addr & Int64(15))) == Int32(0)
        )
        item_k_base = k_rows_addr + Int64(item) * Int64(list_stride) * 4
        item_v_base = v_rows_addr + Int64(item) * Int64(list_stride) * 4
        item_m_base = mask_addr + Int64(item) * Int64(mask_stride) * 4

        tail_len = Int32(0)
        out_tile = Int32(0)
        c0 = Int32(0)
        while c0 < max_len:
            rem_pos = max_len - c0
            cur_pos = Int32(self.chunk_pos) if rem_pos > Int32(self.chunk_pos) else rem_pos
            if cutlass.const_expr(self.rows == 32):
                cur_words = cur_pos
            elif cutlass.const_expr(self.rows == 16):
                cur_words = (cur_pos + Int32(1)) >> 1
            else:
                cur_words = (cur_pos + Int32(3)) >> 2
            c1 = c0 + cur_pos

            # 1. Zero active chunk words in SMEM (16-byte vectorized stores; pads up to multiple of 4).
            zero_v4 = (cur_words + Int32(3)) >> 2
            zi = tid
            while zi < zero_v4:
                _sts_v4_zero(bmp_base + (zi << 4))
                zi = zi + Int32(self.threads)
            cute.arch.barrier()

            # 2. Scatter indices in [c0, c1) into SMEM bitmap via shared atomic OR.
            if can_v4:
                ei4 = tid
                while ei4 < entries_v4:
                    r = ei4 >> Int32(self.topk_v4_shift)
                    k4 = (ei4 & Int32(self.topk_v4_mask)) << 2
                    p0, p1, p2, p3 = _ldg_v4_i32(
                        indices_addr + (Int64(first + r) * Int64(indices_stride) + Int64(k4)) * 4
                    )
                    if cutlass.const_expr(self.rows == 32):
                        rbit = Uint32(1) << Uint32(r)
                        if p0 >= c0 and p0 < c1:
                            _atom_shared_or_u32(bmp_base + ((p0 - c0) << 2), rbit)
                        if p1 >= c0 and p1 < c1:
                            _atom_shared_or_u32(bmp_base + ((p1 - c0) << 2), rbit)
                        if p2 >= c0 and p2 < c1:
                            _atom_shared_or_u32(bmp_base + ((p2 - c0) << 2), rbit)
                        if p3 >= c0 and p3 < c1:
                            _atom_shared_or_u32(bmp_base + ((p3 - c0) << 2), rbit)
                    elif cutlass.const_expr(self.rows == 16):
                        if p0 >= c0 and p0 < c1:
                            rel = p0 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 1) << 2),
                                Uint32(1) << Uint32(((rel & 1) << 4) + r),
                            )
                        if p1 >= c0 and p1 < c1:
                            rel = p1 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 1) << 2),
                                Uint32(1) << Uint32(((rel & 1) << 4) + r),
                            )
                        if p2 >= c0 and p2 < c1:
                            rel = p2 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 1) << 2),
                                Uint32(1) << Uint32(((rel & 1) << 4) + r),
                            )
                        if p3 >= c0 and p3 < c1:
                            rel = p3 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 1) << 2),
                                Uint32(1) << Uint32(((rel & 1) << 4) + r),
                            )
                    else:
                        if p0 >= c0 and p0 < c1:
                            rel = p0 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 2) << 2),
                                Uint32(1) << Uint32(((rel & 3) << 3) + r),
                            )
                        if p1 >= c0 and p1 < c1:
                            rel = p1 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 2) << 2),
                                Uint32(1) << Uint32(((rel & 3) << 3) + r),
                            )
                        if p2 >= c0 and p2 < c1:
                            rel = p2 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 2) << 2),
                                Uint32(1) << Uint32(((rel & 3) << 3) + r),
                            )
                        if p3 >= c0 and p3 < c1:
                            rel = p3 - c0
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 2) << 2),
                                Uint32(1) << Uint32(((rel & 3) << 3) + r),
                            )
                    ei4 = ei4 + Int32(self.threads)
            else:
                ei = tid
                while ei < entries:
                    r = ei >> Int32(self.topk_shift)
                    k = ei & Int32(self.topk_mask)
                    p = _ldg_i32(
                        indices_addr + (Int64(first + r) * Int64(indices_stride) + Int64(k)) * 4
                    )
                    if p >= c0 and p < c1:
                        rel = p - c0
                        if cutlass.const_expr(self.rows == 32):
                            _atom_shared_or_u32(bmp_base + (rel << 2), Uint32(1) << Uint32(r))
                        elif cutlass.const_expr(self.rows == 16):
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 1) << 2),
                                Uint32(1) << Uint32(((rel & 1) << 4) + r),
                            )
                        else:
                            _atom_shared_or_u32(
                                bmp_base + ((rel >> 2) << 2),
                                Uint32(1) << Uint32(((rel & 3) << 3) + r),
                            )
                    ei = ei + Int32(self.threads)
            cute.arch.barrier()

            # 3. Scan SMEM bitmap in 2048-position slabs, compacting & emitting 128-key tiles.
            cur_words_v4 = zero_v4 << 2
            s0 = Int32(0)
            while s0 < cur_words:
                m0 = Uint32(0)
                m1 = Uint32(0)
                m2 = Uint32(0)
                m3 = Uint32(0)
                p_base = Int32(0)
                if cutlass.const_expr(self.rows == 32):
                    widx0 = s0 + (tid << 2)
                    if widx0 < cur_words_v4:
                        m0, m1, m2, m3 = _lds_v4_u32(bmp_base + (widx0 << 2))
                    p_base = c0 + widx0
                elif cutlass.const_expr(self.rows == 16):
                    widx0 = s0 + (tid << 1)
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    if widx0 < cur_words_v4:
                        w0, w1 = _lds_v2_u32(bmp_base + (widx0 << 2))
                    m0 = w0 & Uint32(0xFFFF)
                    m1 = w0 >> Uint32(16)
                    m2 = w1 & Uint32(0xFFFF)
                    m3 = w1 >> Uint32(16)
                    p_base = c0 + (widx0 << 1)
                else:
                    widx0 = s0 + tid
                    w0 = Uint32(0)
                    if widx0 < cur_words_v4:
                        w0 = _lds_u32(bmp_base + (widx0 << 2))
                    m0 = w0 & Uint32(0xFF)
                    m1 = (w0 >> Uint32(8)) & Uint32(0xFF)
                    m2 = (w0 >> Uint32(16)) & Uint32(0xFF)
                    m3 = w0 >> Uint32(24)
                    p_base = c0 + (widx0 << 2)

                c_0 = Int32(1) if m0 != Uint32(0) else Int32(0)
                c_1 = Int32(1) if m1 != Uint32(0) else Int32(0)
                c_2 = Int32(1) if m2 != Uint32(0) else Int32(0)
                c_3 = Int32(1) if m3 != Uint32(0) else Int32(0)
                my_cnt = c_0 + c_1 + c_2 + c_3

                # Warp inclusive prefix sum
                v = my_cnt
                for s in cutlass.range_constexpr(5):
                    delta = 1 << s
                    v = v + _shfl_up_i32(v, Int32(delta))
                if lane == 31:
                    _sts_u32(wcnt_base + (warp << 2), Uint32(v))
                cute.arch.barrier()

                # Warp 0 computes exclusive prefix sum of the 16 warp totals + grand slab total
                if warp == 0:
                    wv = Int32(_lds_u32(wcnt_base + (lane << 2))) if lane < 16 else Int32(0)
                    ws = wv
                    for s in cutlass.range_constexpr(4):
                        delta = 1 << s
                        ws = ws + _shfl_up_i32(ws, Int32(delta))
                    if lane < 16:
                        _sts_u32(wcnt_base + (lane << 2), Uint32(ws - wv))
                    if lane == 15:
                        _sts_u32(wcnt_base + (16 << 2), Uint32(ws))
                cute.arch.barrier()

                slab_total = Int32(_lds_u32(wcnt_base + (16 << 2)))
                if slab_total > Int32(0):
                    warp_off = Int32(_lds_u32(wcnt_base + (warp << 2)))
                    base_out = tail_len + warp_off + (v - my_cnt)
                    if c_0 != Int32(0):
                        _sts_u32(pos_base + (base_out << 2), Uint32(p_base))
                        _sts_u32(msk_base + (base_out << 2), m0)
                        base_out = base_out + Int32(1)
                    if c_1 != Int32(0):
                        _sts_u32(pos_base + (base_out << 2), Uint32(p_base + Int32(1)))
                        _sts_u32(msk_base + (base_out << 2), m1)
                        base_out = base_out + Int32(1)
                    if c_2 != Int32(0):
                        _sts_u32(pos_base + (base_out << 2), Uint32(p_base + Int32(2)))
                        _sts_u32(msk_base + (base_out << 2), m2)
                        base_out = base_out + Int32(1)
                    if c_3 != Int32(0):
                        _sts_u32(pos_base + (base_out << 2), Uint32(p_base + Int32(3)))
                        _sts_u32(msk_base + (base_out << 2), m3)
                    cute.arch.barrier()

                    avail = tail_len + slab_total
                    full_tiles = avail >> 7
                    ft = Int32(0)
                    while ft < full_tiles:
                        rem_t = full_tiles - ft
                        batch_t = Int32(4) if rem_t > Int32(4) else rem_t
                        # Up to 4 groups of 128 threads emit 4 full tiles in parallel
                        if t_grp < batch_t:
                            cur_t = ft + t_grp
                            src_i = (cur_t << 7) + t_lane
                            p_val = Int32(_lds_u32(pos_base + (src_i << 2)))
                            m_val = _lds_u32(msk_base + (src_i << 2))
                            k_row = (kv_row0 + p_val) * kv_heads
                            dst_e = Int64(((out_tile + cur_t) << 7) + t_lane)
                            _stg_i32(item_k_base + dst_e * 4, k_row)
                            _stg_i32(item_v_base + dst_e * 4, k_row + v_offset)
                            grp_m_off = t_grp * Int32(self.tile_mask_words)
                            for r in cutlass.range_constexpr(self.rows):
                                bw = _ballot_sync(Int32((m_val >> Uint32(r)) & Uint32(1)))
                                if lane == 0:
                                    _sts_u32(tmsk_base + ((grp_m_off + r * 4 + t_wid) << 2), bw)
                        cute.arch.barrier()
                        if cutlass.const_expr(self.rows == 32):
                            if t_grp < batch_t:
                                dst_m = Int64(((out_tile + ft + t_grp) << 7) + t_lane)
                                _stg_i32(
                                    item_m_base + dst_m * 4,
                                    Int32(_lds_u32(tmsk_base + (tid << 2))),
                                )
                        elif cutlass.const_expr(self.rows == 16):
                            if t_grp < batch_t and t_lane < Int32(64):
                                dst_m = Int64(((out_tile + ft + t_grp) << 6) + t_lane)
                                _stg_i32(
                                    item_m_base + dst_m * 4,
                                    Int32(_lds_u32(tmsk_base + (((t_grp << 6) + t_lane) << 2))),
                                )
                        else:
                            if t_grp < batch_t and t_lane < Int32(32):
                                dst_m = Int64(((out_tile + ft + t_grp) << 5) + t_lane)
                                _stg_i32(
                                    item_m_base + dst_m * 4,
                                    Int32(_lds_u32(tmsk_base + (((t_grp << 5) + t_lane) << 2))),
                                )
                        cute.arch.barrier()
                        ft = ft + batch_t

                    out_tile = out_tile + full_tiles
                    new_tail = avail & Int32(127)
                    if full_tiles > Int32(0):
                        my_tp = Uint32(0)
                        my_tm = Uint32(0)
                        if tid < new_tail:
                            src_t = (full_tiles << 7) + tid
                            my_tp = _lds_u32(pos_base + (src_t << 2))
                            my_tm = _lds_u32(msk_base + (src_t << 2))
                        cute.arch.barrier()
                        if tid < new_tail:
                            _sts_u32(pos_base + (tid << 2), my_tp)
                            _sts_u32(msk_base + (tid << 2), my_tm)
                        cute.arch.barrier()
                    tail_len = new_tail
                s0 = s0 + Int32(self.slab_words)
            c0 = c1

        # 4. Emit final padded tile if tail_len > 0 or total count == 0
        if tail_len > Int32(0) or out_tile == Int32(0):
            if tid < Int32(128):
                ok = tid < tail_len
                p_val = Int32(_lds_u32(pos_base + (tid << 2))) if ok else Int32(0)
                m_val = _lds_u32(msk_base + (tid << 2)) if ok else Uint32(0)
                k_row = ((kv_row0 + p_val) * kv_heads) if ok else Int32(_PAD_ROW)
                v_row = (k_row + v_offset) if ok else Int32(_PAD_ROW)
                dst_e = Int64((out_tile << 7) + tid)
                _stg_i32(item_k_base + dst_e * 4, k_row)
                _stg_i32(item_v_base + dst_e * 4, v_row)
                for r in cutlass.range_constexpr(self.rows):
                    bw = _ballot_sync(Int32((m_val >> Uint32(r)) & Uint32(1)))
                    if lane == 0:
                        _sts_u32(tmsk_base + ((r * 4 + t_wid) << 2), bw)
            cute.arch.barrier()
            if tid < Int32(self.tile_mask_words):
                dst_m = Int64(out_tile * Int32(self.tile_mask_words) + tid)
                _stg_i32(item_m_base + dst_m * 4, Int32(_lds_u32(tmsk_base + (tid << 2))))
            out_tile = out_tile + Int32(1)

        if tid == Int32(0):
            _stg_i32(tiles_addr + Int64(item) * 4, out_tile)


FusedContextUnionPackKernel.kernel.set_name_prefix(
    FusedContextUnionPackKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def supports_fused_union_pack(rows: int, topk: int) -> bool:
    return (
        _SM107_FUSED_CTX_UNION_PACK
        and rows in (8, 16, 32)
        and topk >= 4
        and (topk & (topk - 1)) == 0
    )


def _chunk_choices(rows: int) -> tuple[int, int]:
    """Return (small_2cta_chunk_pos, large_1cta_chunk_pos) for SM107 228 KiB opt-in SMEM."""
    if rows == 32:
        return (22528, 49152)
    if rows == 16:
        return (45056, 98304)
    return (90112, 196608)


@functools.cache
def _compile_fused_union_pack(topk: int, chunk_pos: int, rows: int):
    kern = FusedContextUnionPackKernel(topk=topk, chunk_pos=chunk_pos, rows=rows)
    stream = cuda.CUstream(0)
    return cute.compile(
        kern,
        Int64(0),
        Int32(topk),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int64(0),
        Int32(0),
        Int64(0),
        Int32(1),
        Int32(0),
        Int32(1),
        stream,
        options="--opt-level 2",
    )


def warm_fused_union_pack(rows: int, topk: int = 2048) -> None:
    if not supports_fused_union_pack(rows, topk):
        return
    small_cp, large_cp = _chunk_choices(rows)
    _compile_fused_union_pack(topk, small_cp, rows)
    _compile_fused_union_pack(topk, large_cp, rows)


def fused_context_union_pack(
    indices: torch.Tensor,
    row_len: torch.Tensor,
    item_row0: torch.Tensor,
    item_rows: torch.Tensor,
    item_kv_base: torch.Tensor,
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    mask: torch.Tensor,
    tiles: torch.Tensor,
    kv_heads: int,
    v_offset: int,
    rows: int,
    max_width: int = 0,
    chunk_pos: int | None = None,
) -> None:
    """Fused SMEM context union + tile packer producing `(k_rows, v_rows, mask, tiles)`."""
    num_items = item_row0.numel()
    if num_items == 0:
        return
    topk = indices.shape[1]
    if chunk_pos is None:
        small_cp, large_cp = _chunk_choices(rows)
        if 0 < max_width <= small_cp:
            chunk_pos = small_cp
        else:
            chunk_pos = large_cp
    fn = _compile_fused_union_pack(topk, chunk_pos, rows)
    stream = cuda.CUstream(torch.cuda.current_stream(indices.device).cuda_stream)
    fn(
        Int64(indices.data_ptr()),
        Int32(indices.stride(0)),
        Int64(row_len.data_ptr()),
        Int64(item_row0.data_ptr()),
        Int64(item_rows.data_ptr()),
        Int64(item_kv_base.data_ptr()),
        Int64(k_rows.data_ptr()),
        Int64(v_rows.data_ptr()),
        Int32(k_rows.stride(0)),
        Int64(mask.data_ptr()),
        Int32(mask.stride(0)),
        Int64(tiles.data_ptr()),
        Int32(kv_heads),
        Int32(v_offset),
        Int32(num_items),
        stream,
    )
