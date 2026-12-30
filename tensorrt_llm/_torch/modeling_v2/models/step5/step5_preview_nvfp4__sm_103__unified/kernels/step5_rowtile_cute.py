# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 Preview native head_dim=192 SM103 tcgen05 Row-Tile Sparse GQA (CuTe DSL).

Key upgrades over qwen4_exp's qsa_rowtile_attention_cute for Step-5 Preview:
1. Per-KV-head plan/slots/bits indexing: processes ALL G KV groups (G=1 TP4, G=4 DEP4)
   in a SINGLE persistent SM103 tcgen05 kernel launch with zero Python loops and zero copies.
2. Native head_dim=192 (and 256 for ablation):
   - Reads only 192 real dims from Q, K, V (25% less HBM bandwidth via cp.async).
   - Issues 25% fewer QK and PV tcgen05 MMAs ((128, 64, 16) x 12 and (128, 192, 16) x 4).
   - Uses 24 KB sKV ring slots -> 6 stages in SMEM (vs 5 at D=256).
   - Supports direct unpadded [rows, H, 192] output OR padded [rows, H, 256] output.
3. Step-5 Region-8 per-KV-head CuTe DSL planner:
   - Reads only 512 region leaders + 8 tail tokens per row (8x less planner traffic).
   - Deduplicates regions across BLOCK_M=8 consecutive query rows per KV group.
   - Emits aligned 8-token region slot runs + exact per-row token bitmaps.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
import triton
import triton.language as tl
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.runtime import from_dlpack, make_fake_stream, make_ptr
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from .step5_elementwise_cute import _dev_anchor

BF16 = cutlass.BFloat16
_LOG2_E = 1.4426950408889634
BLOCK_M = 128
BLOCK_N = 64
ROW_ATOM = 8
SCHED_SLOTS = 8


@dsl_user_op
def _ldg_bf16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    r = llvm.inline_asm(
        T.f32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; .reg .b32 b; ld.global.b16 h, [$1]; mov.b32 b, {0, h}; mov.b32 $0, b; }",
        "=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


@dsl_user_op
def _sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    r = llvm.inline_asm(
        T.f32(),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 negx, scaled, e, d; "
        "neg.f32 negx, $1; "
        "mul.rn.f32 scaled, negx, 0f3FB8AA3B; "
        "ex2.approx.ftz.f32 e, scaled; "
        "add.rn.f32 d, e, 0f3F800000; "
        "rcp.rn.f32 $0, d; }",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


Q_LEAD = 3


@dsl_user_op
def tcgen05_fence_before(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_after(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _cu_popc32(x, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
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
def _cu_ctz32(x, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 t; brev.b32 t, $1; clz.b32 $0, t; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_or_shared32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{ red.shared.or.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_or_global32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{ red.global.or.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_b32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_b32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_i32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_i32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v4_i32(addr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_global_u32(addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dynamic_smem_base(*, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %dynamic_smem_size;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# --------------------------------------------------------------------------------------
# Step-5 Region-8 Per-KV-Head Row-Tile Planner (CuTe DSL)
# --------------------------------------------------------------------------------------
_PLAN_THREADS = 256  # 8 warps


class Step5RegionPlanKernel:
    """Builds per-(group, kv_head) union region slot lists and exact per-row token bitmaps.

    Assumes Step-5 selection layout: `sel[kv_head, row, 0:W]` with `region_size=8`.
    - `tail_first=True`: cols `0..7` are current-region tail, cols `8..W-1` are `region_topk`
      complete 8-token regions (`tok = reg * 8 + 0..7` or `-1`).
    - `tail_first=False`: cols `0..W-9` are complete 8-token regions, cols `W-8..W-1` are tail.
    """

    def __init__(
        self,
        region_topk: int,
        tokens_per_block: int,
        rows_per_tile: int,
        num_reg_words: int,
        tail_first: bool = True,
        region_ids: bool = False,
    ):
        assert tokens_per_block == 32, tokens_per_block
        self.region_topk = region_topk
        self.tpb = tokens_per_block
        self.rpt = rows_per_tile
        self.num_reg_words = num_reg_words
        self.tail_first = tail_first
        self.region_ids = region_ids
        self.region_stride = 1 if region_ids else 8
        self.reg_col0 = 8 if tail_first else 0
        self.tail_col0 = 0 if tail_first else region_topk * 8

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        sel_ptr: cute.Pointer,
        req_ptr: cute.Pointer,
        bt_ptr: cute.Pointer,
        slots_ptr: cute.Pointer,
        bits_u32_ptr: cute.Pointer,
        plan_ptr: cute.Pointer,
        lone_ptr: cute.Pointer,
        lone_count_ptr: cute.Pointer,
        rows: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        table_width: Int32,
        sel_stride_g: Int64,
        sel_stride_r: Int64,
        bt_stride: Int32,
        slots_stride_item: Int32,
        bits_u32_stride_row: Int32,
        num_requests: Int32,
        num_cache_pages: Int32,
        max_listed_regions: Int32,
        stream,
    ):
        @cute.struct
        class SharedPlan:
            reg_mask: cute.struct.MemRange[Int32, self.num_reg_words]
            word_pref: cute.struct.MemRange[Int32, self.num_reg_words]
            warp_tot: cute.struct.MemRange[Int32, 8]
            misc: cute.struct.MemRange[Int32, 16]

        self.shared_storage = SharedPlan
        self.kernel(
            sel_ptr.toint(),
            req_ptr.toint(),
            bt_ptr.toint(),
            slots_ptr.toint(),
            bits_u32_ptr.toint(),
            plan_ptr.toint(),
            lone_ptr.toint(),
            lone_count_ptr.toint(),
            rows,
            num_groups,
            num_kv_heads,
            table_width,
            sel_stride_g,
            sel_stride_r,
            bt_stride,
            slots_stride_item,
            bits_u32_stride_row,
            num_requests,
            num_cache_pages,
            max_listed_regions,
        ).launch(
            grid=[num_groups, num_kv_heads, 1],
            block=[_PLAN_THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=2,
        )

    @cute.kernel
    def kernel(
        self,
        sel_base: Int64,
        req_base: Int64,
        bt_base: Int64,
        slots_base: Int64,
        bits_u32_base: Int64,
        plan_base: Int64,
        lone_base: Int64,
        lone_count_base: Int64,
        rows: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        table_width: Int32,
        sel_stride_g: Int64,
        sel_stride_r: Int64,
        bt_stride: Int32,
        slots_stride_item: Int32,
        bits_u32_stride_row: Int32,
        num_requests: Int32,
        num_cache_pages: Int32,
        max_listed_regions: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        group, kv_head, _ = cute.arch.block_idx()
        lane = tidx & 31
        warp = tidx >> 5

        smem = SmemAllocator()
        st = smem.allocate(self.shared_storage)
        s_mask_ptr = st.reg_mask.data_ptr()
        s_pref_ptr = st.word_pref.data_ptr()
        s_warp_ptr = st.warp_tot.data_ptr()
        s_misc_ptr = st.misc.data_ptr()

        s_mask = cute.make_tensor(s_mask_ptr, cute.make_layout((self.num_reg_words,)))
        s_pref = cute.make_tensor(s_pref_ptr, cute.make_layout((self.num_reg_words,)))
        s_warp = cute.make_tensor(s_warp_ptr, cute.make_layout((8,)))
        s_misc = cute.make_tensor(s_misc_ptr, cute.make_layout((16,)))

        r0 = group * self.rpt
        nlive = cutlass.min(self.rpt, rows - r0)
        item = group * num_kv_heads + kv_head

        # Check all live rows belong to the same valid request
        if tidx == 0:
            req0 = _ldg_i32(req_base + Int64(r0) * 4)
            same = Int32(1)
            if req0 < 0 or req0 >= num_requests:
                same = Int32(0)
            for k in range(1, self.rpt):
                if k < nlive:
                    rk = _ldg_i32(req_base + Int64(r0 + k) * 4)
                    if rk != req0:
                        same = Int32(0)
            s_misc[0] = req0
            s_misc[1] = same
        # Zero s_mask
        idx = tidx
        while idx < self.num_reg_words:
            s_mask[idx] = Int32(0)
            idx = idx + _PLAN_THREADS
        cute.arch.sync_threads()

        req0 = s_misc[0]
        same = s_misc[1]
        if same == 0:
            if tidx == 0:
                _stg_i32(plan_base + Int64(item * 2) * 4, Int32(-1))
                _stg_i32(plan_base + Int64(item * 2 + 1) * 4, Int32(0))
                if kv_head == 0:
                    pos = _atom_add_global_u32(lone_count_base, nlive)
                    for k in cutlass.range_constexpr(self.rpt):
                        if k < nlive:
                            _stg_i32(lone_base + Int64(pos + k) * 4, r0 + k)
        else:
            max_tokens = table_width * self.tpb
            sel_g_base = sel_base + Int64(kv_head) * sel_stride_g * 4
            s_mask_addr = Int32(s_mask.iterator.toint())

            # Phase 1: OR all live rows' region leaders + tail tokens into s_mask
            total_reg_items = nlive * self.region_topk
            i = tidx
            while i < total_reg_items:
                rl = i // self.region_topk
                k = i - rl * self.region_topk
                col = self.reg_col0 + k * self.region_stride
                tok = _ldg_i32(sel_g_base + (Int64(r0 + rl) * sel_stride_r + Int64(col)) * 4)
                if cutlass.const_expr(self.region_ids):
                    tok = tok * 8
                if tok >= 0 and tok < max_tokens:
                    reg = tok >> 3
                    word = reg >> 5
                    bit = Int32(1) << (reg & 31)
                    _red_or_shared32(s_mask_addr + word * 4, bit)
                i = i + _PLAN_THREADS

            total_tail = nlive * 8
            if tidx < total_tail:
                rl = tidx >> 3
                c = tidx & 7
                col = self.tail_col0 + c
                tok = _ldg_i32(sel_g_base + (Int64(r0 + rl) * sel_stride_r + Int64(col)) * 4)
                if tok >= 0 and tok < max_tokens:
                    reg = tok >> 3
                    word = reg >> 5
                    bit = Int32(1) << (reg & 31)
                    _red_or_shared32(s_mask_addr + word * 4, bit)

            cute.arch.sync_threads()

            # Phase 2: Mask each 32-region word (8 pages x 4 regions) against resident physical pages
            # and compute block-wide prefix sum of popcounts.
            bt_row = bt_base + Int64(req0) * Int64(bt_stride) * 4
            active_words = (table_width * 4 + 31) // 32
            if active_words > self.num_reg_words:
                active_words = self.num_reg_words

            w = tidx
            while w < self.num_reg_words:
                m = s_mask[w]
                if m != 0 and w < active_words:
                    valid_mask = Int32(0)
                    lp0 = w * 8
                    for p in cutlass.range_constexpr(8):
                        lp = lp0 + p
                        if lp < table_width:
                            phys = _ldg_i32(bt_row + Int64(lp) * 4)
                            if phys >= 0 and phys < num_cache_pages:
                                valid_mask = valid_mask | (Int32(0xF) << (p * 4))
                    m = m & valid_mask
                    s_mask[w] = m
                    s_pref[w] = _cu_popc32(m)
                else:
                    s_mask[w] = Int32(0)
                    s_pref[w] = Int32(0)
                w = w + _PLAN_THREADS
            cute.arch.sync_threads()

            # Exclusive prefix sum over s_pref[0..num_reg_words-1] in chunks of 256
            running_total = Int32(0)
            base = Int32(0)
            while base < self.num_reg_words:
                val = Int32(0)
                if base + tidx < self.num_reg_words:
                    val = s_pref[base + tidx]
                x = val
                for o in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(x, offset=o)
                    if lane >= o:
                        x = x + up
                if lane == 31:
                    s_warp[warp] = x
                cute.arch.sync_threads()
                if warp == 0:
                    wt = Int32(0)
                    if lane < 8:
                        wt = s_warp[lane]
                    for o in (1, 2, 4):
                        up = cute.arch.shuffle_sync_up(wt, offset=o)
                        if lane >= o:
                            wt = wt + up
                    if lane < 8:
                        s_warp[lane] = wt
                cute.arch.sync_threads()
                warp_off = Int32(0)
                if warp > 0:
                    warp_off = s_warp[warp - 1]
                excl = running_total + warp_off + x - val
                if base + tidx < self.num_reg_words:
                    s_pref[base + tidx] = excl
                running_total = running_total + s_warp[7]
                cute.arch.sync_threads()
                base = base + _PLAN_THREADS

            num_regions = running_total
            if num_regions > max_listed_regions:
                if tidx == 0:
                    _stg_i32(plan_base + Int64(item * 2) * 4, Int32(-1))
                    _stg_i32(plan_base + Int64(item * 2 + 1) * 4, Int32(0))
                    if kv_head == 0:
                        pos = _atom_add_global_u32(lone_count_base, nlive)
                        for k in cutlass.range_constexpr(self.rpt):
                            if k < nlive:
                                _stg_i32(lone_base + Int64(pos + k) * 4, r0 + k)
            else:
                listed = num_regions * 8
                tiles = (listed + 63) // 64
                if tidx == 0:
                    _stg_i32(plan_base + Int64(item * 2) * 4, tiles)
                    _stg_i32(plan_base + Int64(item * 2 + 1) * 4, listed)

                if num_regions > 0:
                    # Phase 3: Emit slots[item, rank*8 .. rank*8+7] for every listed region
                    slots_item = slots_base + Int64(item) * Int64(slots_stride_item) * 4
                    w = tidx
                    while w < active_words:
                        m = s_mask[w]
                        if m != 0:
                            rank = s_pref[w]
                            while m != 0:
                                b = _cu_ctz32(m)
                                m = m & (m - Int32(1))
                                reg = w * 32 + b
                                lp = reg >> 2
                                phys = _ldg_i32(bt_row + Int64(lp) * 4)
                                s0 = phys * self.tpb + (reg & 3) * 8
                                dst = slots_item + Int64(rank * 8) * 4
                                _stg_v4_i32(dst, s0, s0 + 1, s0 + 2, s0 + 3)
                                _stg_v4_i32(dst + 16, s0 + 4, s0 + 5, s0 + 6, s0 + 7)
                                rank = rank + Int32(1)
                        w = w + _PLAN_THREADS

                    # Zero packed_bits[kv_head, r0..r0+nlive-1, 0..2*tiles-1] (u32 words)
                    u32_words = tiles * 2
                    total_zero = nlive * u32_words
                    z = tidx
                    while z < total_zero:
                        rl = z // u32_words
                        wu = z - rl * u32_words
                        bit_row = kv_head * rows + r0 + rl
                        _stg_i32(
                            bits_u32_base
                            + (Int64(bit_row) * Int64(bits_u32_stride_row) + Int64(wu)) * 4,
                            Int32(0),
                        )
                        z = z + _PLAN_THREADS
                    cute.arch.sync_threads()

                    # Phase 4: Populate per-row packed_bits via red.global.or.b32
                    i = tidx
                    while i < total_reg_items:
                        rl = i // self.region_topk
                        k = i - rl * self.region_topk
                        col = self.reg_col0 + k * self.region_stride
                        tok = _ldg_i32(
                            sel_g_base + (Int64(r0 + rl) * sel_stride_r + Int64(col)) * 4
                        )
                        if cutlass.const_expr(self.region_ids):
                            tok = tok * 8
                        if tok >= 0 and tok < max_tokens:
                            reg = tok >> 3
                            word = reg >> 5
                            b = reg & 31
                            m = s_mask[word]
                            if (m & (Int32(1) << b)) != 0:
                                below = m & ((Int32(1) << b) - Int32(1))
                                rank = s_pref[word] + _cu_popc32(below)
                                wu = rank >> 2
                                byte_shift = (rank & 3) * 8
                                bit_row = kv_head * rows + r0 + rl
                                addr = (
                                    bits_u32_base
                                    + (Int64(bit_row) * Int64(bits_u32_stride_row) + Int64(wu)) * 4
                                )
                                _red_or_global32(addr, Int32(0xFF) << byte_shift)
                        i = i + _PLAN_THREADS

                    if tidx < total_tail:
                        rl = tidx >> 3
                        c = tidx & 7
                        col = self.tail_col0 + c
                        tok = _ldg_i32(
                            sel_g_base + (Int64(r0 + rl) * sel_stride_r + Int64(col)) * 4
                        )
                        if tok >= 0 and tok < max_tokens:
                            reg = tok >> 3
                            word = reg >> 5
                            b = reg & 31
                            m = s_mask[word]
                            if (m & (Int32(1) << b)) != 0:
                                below = m & ((Int32(1) << b) - Int32(1))
                                rank = s_pref[word] + _cu_popc32(below)
                                wu = rank >> 2
                                bit_shift = (rank & 3) * 8 + (tok & 7)
                                bit_row = kv_head * rows + r0 + rl
                                addr = (
                                    bits_u32_base
                                    + (Int64(bit_row) * Int64(bits_u32_stride_row) + Int64(wu)) * 4
                                )
                                _red_or_global32(addr, Int32(1) << bit_shift)


Step5RegionPlanKernel.kernel.set_name_prefix(
    Step5RegionPlanKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.lru_cache(maxsize=None)
def _compiled_plan(
    region_topk: int,
    tokens_per_block: int,
    rows_per_tile: int,
    num_reg_words: int,
    tail_first: bool,
    dev_idx: int = 0,
    region_ids: bool = False,
):
    kern = Step5RegionPlanKernel(
        region_topk, tokens_per_block, rows_per_tile, num_reg_words, tail_first, region_ids
    )
    gmem = cute.AddressSpace.gmem

    def fake(dtype, align=4):
        return make_ptr(dtype, 16 * 1024, gmem, assumed_align=align)

    anchor = _dev_anchor(torch.device("cuda", dev_idx))
    return cute.compile(
        kern,
        from_dlpack(anchor, assumed_align=4),
        fake(Int32, 4),
        fake(Int32, 4),
        fake(Int32, 4),
        fake(Int32, 16),
        fake(Int32, 8),
        fake(Int32, 8),
        fake(Int32, 4),
        fake(Int32, 4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int64(1),
        Int64(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def plan_step5_regions(
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    rows_per_tile: int,
    num_cache_pages: int,
    tail_first: bool = True,
    region_ids: bool = False,
):
    """Run the Step-5 region-8 per-KV-head planner.

    selected_tokens: `[G, rows, W]` int32 (`W = region_topk * 8 + 8`), or
    `[1, rows, 520]` containing 8 tail tokens and 512 region IDs when `region_ids=True`.
    """
    num_kv_heads, rows, width = selected_tokens.shape
    region_topk = width - 8 if region_ids else (width - 8) // 8
    device = selected_tokens.device
    table_width = block_table.shape[1]
    num_groups = (rows + rows_per_tile - 1) // rows_per_tile
    num_items = num_groups * num_kv_heads
    # Bucket num_reg_words to powers of 2 (min 64) for compile-cache reuse
    raw_reg_words = (table_width * 4 + 31) // 32
    num_reg_words = 64
    while num_reg_words < raw_reg_words:
        num_reg_words *= 2
    max_listed_regions = min(table_width * 4, rows_per_tile * (region_topk + 1))
    listed_cap = ((max_listed_regions * 8 + 63) // 64) * 64
    packed_words = listed_cap // 64

    slots = torch.empty((num_items, listed_cap), dtype=torch.int32, device=device)
    packed_bits = torch.empty((num_kv_heads * rows, packed_words), dtype=torch.int64, device=device)
    group_plan = torch.empty((num_items, 2), dtype=torch.int32, device=device)
    lone_rows = torch.empty((rows,), dtype=torch.int32, device=device)
    counters = torch.zeros((2,), dtype=torch.int32, device=device)

    dev_idx = device.index if device.index is not None else 0
    fn = _compiled_plan(
        region_topk,
        tokens_per_block,
        rows_per_tile,
        num_reg_words,
        bool(tail_first),
        dev_idx,
        region_ids,
    )
    fn(
        _dev_anchor(device),
        selected_tokens.data_ptr(),
        request_indices.data_ptr(),
        block_table.data_ptr(),
        slots.data_ptr(),
        packed_bits.data_ptr(),
        group_plan.data_ptr(),
        lone_rows.data_ptr(),
        counters.data_ptr(),
        rows,
        num_groups,
        num_kv_heads,
        table_width,
        selected_tokens.stride(0),
        selected_tokens.stride(1),
        block_table.stride(0),
        slots.stride(0),
        2 * packed_bits.stride(0),
        block_table.shape[0],
        num_cache_pages,
        max_listed_regions,
    )
    return slots, packed_bits, group_plan, lone_rows, counters


# --------------------------------------------------------------------------------------
# Native D=192 (or 256) Per-KV-Head SM103 tcgen05 Row-Tile Attention Kernel
# --------------------------------------------------------------------------------------


class Step5RowtileAttentionKernel:
    """SM103 tcgen05 persistent row-tile attention with native head_dim=192/256 and per-KV-head plans."""

    def __init__(
        self,
        group_size: int,
        rows_per_tile: int,
        head_dim: int = 192,
        tokens_per_block: int = 32,
        kv_slots: int = 6,
        rescale_threshold: float = 8.0,
        use_pdl: bool = True,
        has_gate: bool = False,
    ):
        assert head_dim in (192, 256), head_dim
        assert group_size * rows_per_tile <= 128
        assert group_size * rows_per_tile % ROW_ATOM == 0
        self.group_size = group_size
        self.rows_per_tile = rows_per_tile
        self.d = head_dim
        self.tpb = tokens_per_block
        self.bm = BLOCK_M
        self.bn = BLOCK_N
        self.kv_slots = kv_slots
        self.sched_slots = SCHED_SLOTS
        self.q_lead = Q_LEAD
        self.tau = rescale_threshold
        self.use_pdl = use_pdl
        self.has_gate = bool(has_gate)
        self.mma_warp = 4
        self.load_warp0 = 5
        self.threads = 32 * 9
        self.tmem_o = 0
        self.tmem_s0 = head_dim
        self.tmem_q = head_dim + 128
        self.tmem_cols = 512
        self.chunk_cols = 32

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        bits: cute.Pointer,
        plan: cute.Pointer,
        out: cute.Pointer,
        work: cute.Pointer,
        rows: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        num_ctas: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        k_stride_page: Int32,
        k_stride_head: Int32,
        k_stride_token: Int32,
        v_stride_page: Int32,
        v_stride_head: Int32,
        v_stride_token: Int32,
        slots_stride_item: Int32,
        bits_stride_row: Int32,
        out_stride_row: Int32,
        out_stride_head: Int32,
        scale_log2: Float32,
        gate_base: Int64,
        gate_stride_row: Int32,
        gate_stride_head: Int32,
        stream,
    ):
        def qk():
            return sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (self.bm, self.bn),
                tcgen05.OperandSource.TMEM,
            )

        def pv():
            return sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (self.bm, self.d),
                tcgen05.OperandSource.TMEM,
            )

        qk_mma, qk_mma_acc, pv_mma, pv_mma_acc = qk(), qk(), pv(), pv()
        q_layout = sm100_utils.make_smem_layout_a(qk_mma, (self.bm, self.bn, self.d), BF16, 1)
        k_layout = sm100_utils.make_smem_layout_b(
            qk_mma, (self.bm, self.bn, self.d), BF16, self.kv_slots
        )
        v_layout = sm100_utils.make_smem_layout_b(
            pv_mma, (self.bm, self.d, self.bn), BF16, self.kv_slots
        )
        p_layout = sm100_utils.make_smem_layout_a(pv_mma, (self.bm, self.d, self.bn), BF16, 1)

        @cute.struct
        class SharedStorage:
            q_full: cute.struct.MemRange[Int64, 1]
            kv_full: cute.struct.MemRange[Int64, self.kv_slots]
            kv_empty: cute.struct.MemRange[Int64, self.kv_slots]
            s_full: cute.struct.MemRange[Int64, 2]
            p_full: cute.struct.MemRange[Int64, 2]
            o_full: cute.struct.MemRange[Int64, 1]
            o_final: cute.struct.MemRange[Int64, 1]
            qs_full: cute.struct.MemRange[Int64, 1]
            qs_empty: cute.struct.MemRange[Int64, 1]
            sch_full: cute.struct.MemRange[Int64, self.sched_slots]
            sch_empty: cute.struct.MemRange[Int64, self.sched_slots]
            sch_val: cute.struct.MemRange[Int32, self.sched_slots]
            tmem_holding: Int32
            sKV: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(k_layout)], 1024]
            sQ: cute.struct.Align[
                cute.struct.MemRange[BF16, self.group_size * self.rows_per_tile * self.d], 1024
            ]

        self.shared_storage = SharedStorage

        G = self.group_size
        R = self.rows_per_tile
        o_box = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, G, R), stride=(1, 64, 64 * G))
        )
        mO = cute.make_tensor(
            out,
            cute.make_layout(
                (self.d, num_kv_heads * G, rows), stride=(1, out_stride_head, out_stride_row)
            ),
        )
        tma_atom_o, tma_tensor_o = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mO, o_box, (64, G, R)
        )

        self.kernel(
            qk_mma,
            qk_mma_acc,
            pv_mma,
            pv_mma_acc,
            q_layout,
            k_layout,
            v_layout,
            p_layout,
            tma_atom_o,
            tma_tensor_o,
            q,
            k,
            v,
            slots,
            bits,
            plan,
            out,
            work,
            rows,
            num_groups,
            num_kv_heads,
            q_stride_row,
            q_stride_head,
            k_stride_page,
            k_stride_head,
            k_stride_token,
            v_stride_page,
            v_stride_head,
            v_stride_token,
            slots_stride_item,
            bits_stride_row,
            out_stride_row,
            out_stride_head,
            scale_log2,
            gate_base,
            gate_stride_row,
            gate_stride_head,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        qk_mma: cute.TiledMma,
        qk_mma_acc: cute.TiledMma,
        pv_mma: cute.TiledMma,
        pv_mma_acc: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        bits: cute.Pointer,
        plan: cute.Pointer,
        out: cute.Pointer,
        work: cute.Pointer,
        rows: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        k_stride_page: Int32,
        k_stride_head: Int32,
        k_stride_token: Int32,
        v_stride_page: Int32,
        v_stride_head: Int32,
        v_stride_token: Int32,
        slots_stride_item: Int32,
        bits_stride_row: Int32,
        out_stride_row: Int32,
        out_stride_head: Int32,
        scale_log2: Float32,
        gate_base: Int64,
        gate_stride_row: Int32,
        gate_stride_head: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        qk_mma.set(tcgen05.Field.ACCUMULATE, False)
        qk_mma_acc.set(tcgen05.Field.ACCUMULATE, True)
        pv_mma.set(tcgen05.Field.ACCUMULATE, False)
        pv_mma_acc.set(tcgen05.Field.ACCUMULATE, True)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        q_full = storage.q_full.data_ptr()
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        p_full = storage.p_full.data_ptr()
        o_full = storage.o_full.data_ptr()
        o_final = storage.o_final.data_ptr()
        qs_full = storage.qs_full.data_ptr()
        qs_empty = storage.qs_empty.data_ptr()
        sch_full = storage.sch_full.data_ptr()
        sch_empty = storage.sch_empty.data_ptr()
        sch_val = storage.sch_val.data_ptr()
        if tidx == 0:
            cute.arch.mbarrier_init(q_full, 128)
            for i in cutlass.range_constexpr(self.kv_slots):
                cute.arch.mbarrier_init(kv_full + i, 128)
                cute.arch.mbarrier_init(kv_empty + i, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(p_full + i, 128)
            cute.arch.mbarrier_init(o_full, 1)
            cute.arch.mbarrier_init(o_final, 1)
            cute.arch.mbarrier_init(qs_full, 128)
            cute.arch.mbarrier_init(qs_empty, 1)
            for i in cutlass.range_constexpr(self.sched_slots):
                cute.arch.mbarrier_init(sch_full + i, 1)
                cute.arch.mbarrier_init(sch_empty + i, 9)
        cute.arch.mbarrier_init_fence()

        tmem_users = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        if warp_idx == self.mma_warp:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        qk_thr = qk_mma.get_slice(0)
        pv_thr = pv_mma.get_slice(0)
        sK = storage.sKV.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = cute.make_tensor(cute.recast_ptr(sK.iterator, v_layout.inner), v_layout.outer)
        sQ = storage.sQ.data_ptr()
        sO = storage.sQ.get_tensor(
            cute.make_layout(
                (64, self.group_size, self.rows_per_tile, self.d // 64),
                stride=(1, 64, 64 * self.group_size, 64 * self.group_size * self.rows_per_tile),
            ),
            swizzle=cute.make_swizzle(3, 4, 3),
        )

        if warp_idx >= self.load_warp0:
            self.load_role(
                tidx - 32 * self.load_warp0,
                sK,
                sQ,
                q,
                k,
                v,
                slots,
                plan,
                work,
                rows,
                num_groups,
                num_kv_heads,
                q_stride_row,
                q_stride_head,
                k_stride_page,
                k_stride_head,
                k_stride_token,
                v_stride_page,
                v_stride_head,
                v_stride_token,
                slots_stride_item,
                kv_full,
                kv_empty,
                qs_full,
                qs_empty,
                sch_full,
                sch_empty,
                sch_val,
            )
        else:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding.ptr
            )
            if warp_idx == self.mma_warp:
                self.mma_role(
                    qk_mma,
                    qk_mma_acc,
                    pv_mma,
                    pv_mma_acc,
                    qk_thr,
                    pv_thr,
                    q_layout,
                    p_layout,
                    sK,
                    sV,
                    tmem_ptr,
                    plan,
                    num_kv_heads,
                    q_full,
                    kv_full,
                    kv_empty,
                    s_full,
                    p_full,
                    o_full,
                    o_final,
                    sch_full,
                    sch_empty,
                    sch_val,
                )
            else:
                self.softmax_role(
                    qk_thr,
                    pv_thr,
                    tmem_ptr,
                    tidx,
                    plan,
                    num_kv_heads,
                    rows,
                    bits,
                    bits_stride_row,
                    out,
                    out_stride_row,
                    out_stride_head,
                    scale_log2,
                    gate_base,
                    gate_stride_row,
                    gate_stride_head,
                    q_full,
                    s_full,
                    p_full,
                    o_full,
                    o_final,
                    qs_full,
                    qs_empty,
                    sch_full,
                    sch_empty,
                    sch_val,
                    sQ,
                    sO,
                    tma_atom_o,
                    tma_tensor_o,
                )
            tmem_users.arrive_and_wait()
            if warp_idx == self.mma_warp:
                cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def read_item(self, n: Int32, sch_full, sch_val):
        slot = n % self.sched_slots
        cute.arch.mbarrier_wait(sch_full + slot, (n // self.sched_slots) % 2)
        return cute.make_tensor(sch_val, cute.make_layout((self.sched_slots,)))[slot]

    @cute.jit
    def release_item(self, n: Int32, sch_empty):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(sch_empty + n % self.sched_slots)

    @cute.jit
    def item_info(self, item: Int32, plan: cute.Pointer, num_kv_heads: Int32):
        group = Int32(0)
        head = Int32(0)
        tiles = Int32(-1)
        listed = Int32(0)
        if item >= 0:
            group = item // num_kv_heads
            head = item - group * num_kv_heads
            mPlan = cute.make_tensor(plan, cute.make_layout((1 << 30,)))
            tiles = mPlan[item * 2]
            listed = mPlan[item * 2 + 1]
        return group, head, tiles, listed

    @cute.jit
    def publish(
        self,
        n: Int32,
        ticket: Int32,
        num_items: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        sch_full,
        sch_empty,
        sch_val,
    ):
        item = Int32(-1)
        if ticket < num_items:
            back = ticket // num_kv_heads
            item = (num_groups - 1 - back) * num_kv_heads + (ticket - back * num_kv_heads)
        slot = n % self.sched_slots
        cute.arch.mbarrier_wait(sch_empty + slot, ((n // self.sched_slots) % 2) ^ 1)
        cute.make_tensor(sch_val, cute.make_layout((self.sched_slots,)))[slot] = item
        cute.arch.mbarrier_arrive(sch_full + slot)

    @cute.jit
    def load_role(
        self,
        lt: Int32,
        sK,
        sQ: cute.Pointer,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        plan: cute.Pointer,
        work: cute.Pointer,
        rows: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        k_stride_page: Int32,
        k_stride_head: Int32,
        k_stride_token: Int32,
        v_stride_page: Int32,
        v_stride_head: Int32,
        v_stride_token: Int32,
        slots_stride_item: Int32,
        kv_full,
        kv_empty,
        qs_full,
        qs_empty,
        sch_full,
        sch_empty,
        sch_val,
    ):
        D = self.d
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        chunk = lt % 8
        sKV_c = cute.make_tensor(
            sK.iterator,
            cute.make_layout(
                (8, (8, D // 64), self.bn, self.kv_slots),
                stride=(1, (8, self.bn * 64), 64, self.bn * D),
            ),
        )
        num_items = num_groups * num_kv_heads
        first_token = 16 * (lt // 32) + (lt % 32) // 8
        ticket = Int32(0)
        if lt == 0:
            ticket = cute.arch.atomic_add(work, Int32(1))
            self.publish(
                Int32(0), ticket, num_items, num_groups, num_kv_heads, sch_full, sch_empty, sch_val
            )
            ticket = cute.arch.atomic_add(work, Int32(1))
        n = Int32(0)
        ring = Int32(0)
        ring_phase = Int32(1)
        qs_phase = Int32(1)
        q_ready = Int32(0)
        item = self.read_item(n, sch_full, sch_val)
        while item >= 0:
            if lt == 0:
                self.publish(
                    n + 1, ticket, num_items, num_groups, num_kv_heads, sch_full, sch_empty, sch_val
                )
                ticket = cute.arch.atomic_add(work, Int32(1))
            group, kv_head, tiles, listed = self.item_info(item, plan, num_kv_heads)
            nitem = self.read_item(n + 1, sch_full, sch_val)
            ngroup, nhead, ntiles, _ = self.item_info(nitem, plan, num_kv_heads)
            if tiles > 0:
                if q_ready == 0:
                    cute.arch.mbarrier_wait(qs_empty, qs_phase)
                    qs_phase = qs_phase ^ 1
                    self.issue_q(lt, group, kv_head, rows, q, q_stride_row, q_stride_head, sQ)
                    cute.arch.cp_async_mbarrier_arrive_noinc(qs_full)
                q_ready = Int32(0)
                q_at = cutlass.max(tiles - self.q_lead, Int32(0))
                mSlots = cute.make_tensor(
                    slots + Int64(item) * slots_stride_item, cute.make_layout((1 << 30,))
                )
                slot_next = cute.make_rmem_tensor((4,), Int32)
                k_cur = cute.make_rmem_tensor((4,), Int64)
                v_cur = cute.make_rmem_tensor((4,), Int64)
                v_prev = cute.make_rmem_tensor((4,), Int64)
                for t in cutlass.range_constexpr(4):
                    slot_next[t] = mSlots[cutlass.min(first_token + 4 * t, listed - 1)]
                for j in cutlass.range(0, tiles, 1, unroll=1):
                    for t in cutlass.range_constexpr(4):
                        slot = slot_next[t]
                        page = slot // self.tpb
                        tok = slot % self.tpb
                        k_cur[t] = (
                            Int64(page) * k_stride_page
                            + Int64(kv_head) * k_stride_head
                            + Int64(tok) * k_stride_token
                        )
                        v_cur[t] = (
                            Int64(page) * v_stride_page
                            + Int64(kv_head) * v_stride_head
                            + Int64(tok) * v_stride_token
                        )
                    if j + 1 < tiles:
                        for t in cutlass.range_constexpr(4):
                            slot_next[t] = mSlots[
                                cutlass.min((j + 1) * self.bn + first_token + 4 * t, listed - 1)
                            ]
                    # K(j)
                    cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
                    self.issue_tile(atom, k, k_cur, sKV_c, ring, chunk, first_token)
                    cute.arch.cp_async_mbarrier_arrive_noinc(kv_full + ring)
                    ring, ring_phase = self.advance(ring, ring_phase)
                    if j > 0:
                        cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
                        self.issue_tile(atom, v, v_prev, sKV_c, ring, chunk, first_token)
                        cute.arch.cp_async_mbarrier_arrive_noinc(kv_full + ring)
                        ring, ring_phase = self.advance(ring, ring_phase)
                    for t in cutlass.range_constexpr(4):
                        v_prev[t] = v_cur[t]
                    if j == q_at and ntiles > 0:
                        cute.arch.mbarrier_wait(qs_empty, qs_phase)
                        qs_phase = qs_phase ^ 1
                        self.issue_q(lt, ngroup, nhead, rows, q, q_stride_row, q_stride_head, sQ)
                        cute.arch.cp_async_mbarrier_arrive_noinc(qs_full)
                        q_ready = Int32(1)
                cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
                self.issue_tile(atom, v, v_prev, sKV_c, ring, chunk, first_token)
                cute.arch.cp_async_mbarrier_arrive_noinc(kv_full + ring)
                ring, ring_phase = self.advance(ring, ring_phase)
            self.release_item(n, sch_empty)
            n = n + 1
            item = nitem
        for i in cutlass.range_constexpr(self.kv_slots):
            cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
            ring, ring_phase = self.advance(ring, ring_phase)

    @cute.jit
    def issue_q(
        self,
        lt: Int32,
        group: Int32,
        kv_head: Int32,
        rows: Int32,
        q: cute.Pointer,
        q_stride_row: Int32,
        q_stride_head: Int32,
        sQ: cute.Pointer,
    ):
        G = self.group_size
        R = self.rows_per_tile
        D = self.d
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        per_row = G * (D // 8)
        total = R * per_row
        for it in cutlass.range_constexpr((total + 127) // 128):
            x = lt + 128 * it
            local_row = x // per_row
            rem = x - local_row * per_row
            head = rem // (D // 8)
            c = rem - head * (D // 8)
            row = group * R + local_row
            if x < total and row < rows:
                m = local_row * G + head
                src = cute.make_tensor(
                    q
                    + cute.assume(
                        Int64(row) * q_stride_row
                        + Int64(kv_head * G + head) * q_stride_head
                        + c * 8,
                        divby=8,
                    ),
                    cute.make_layout((8,)),
                )
                dst = cute.make_tensor(
                    sQ + cute.assume(self.box_offset(m, c), divby=8), cute.make_layout((8,))
                )
                cute.copy(atom, src, dst)

    @cute.jit
    def box_offset(self, m, c):
        return (
            (c // 8) * (64 * self.group_size * self.rows_per_tile)
            + m * 64
            + (((c % 8) ^ (m % 8)) * 8)
        )

    @cute.jit
    def issue_tile(
        self,
        atom,
        src_base: cute.Pointer,
        bases,
        sKV_c,
        ring: Int32,
        chunk: Int32,
        first_token: Int32,
    ):
        for t in cutlass.range_constexpr(4):
            n = first_token + 4 * t
            for b in cutlass.range_constexpr(self.d // 64):
                offset = cute.assume(bases[t] + b * 64 + chunk * 8, divby=8)
                src = cute.make_tensor(src_base + offset, cute.make_layout((8,)))
                dst = sKV_c[(None, (chunk, b), n, ring)]
                cute.copy(atom, src, dst)

    @cute.jit
    def mma_role(
        self,
        qk_mma: cute.TiledMma,
        qk_mma_acc: cute.TiledMma,
        pv_mma: cute.TiledMma,
        pv_mma_acc: cute.TiledMma,
        qk_thr,
        pv_thr,
        q_layout,
        p_layout,
        sK,
        sV,
        tmem_ptr,
        plan: cute.Pointer,
        num_kv_heads: Int32,
        q_full,
        kv_full,
        kv_empty,
        s_full,
        p_full,
        o_full,
        o_final,
        sch_full,
        sch_empty,
        sch_val,
    ):
        tQ = cute.make_tensor(tmem_ptr + self.tmem_q, q_layout.outer)
        tSrQ = qk_thr.make_fragment_A(tQ)[None, None, None, 0]
        tSrQ = cute.make_tensor(cute.recast_ptr(tmem_ptr + self.tmem_q, dtype=BF16), tSrQ.layout)
        tSrK = qk_thr.make_fragment_B(sK)
        tOrV = pv_thr.make_fragment_B(sV)
        tStS = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
        tOtO_f = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.d)))
        tOtO = cute.make_tensor(tmem_ptr + self.tmem_o, tOtO_f.layout)
        tP = cute.make_tensor(tmem_ptr + self.tmem_s0, p_layout.outer)
        tOrP = pv_thr.make_fragment_A(tP)[None, None, None, 0]
        n = Int32(0)
        g = Int32(0)
        nq = Int32(0)
        ring = Int32(0)
        ring_phase = Int32(0)
        item = self.read_item(n, sch_full, sch_val)
        while item >= 0:
            group, kv_head, tiles, listed = self.item_info(item, plan, num_kv_heads)
            if tiles > 0:
                cute.arch.mbarrier_wait(q_full, nq % 2)
                tcgen05_fence_after()
                buf0 = g % 2
                cute.arch.mbarrier_wait(kv_full + ring, ring_phase)
                self.gemm_qk(
                    qk_mma,
                    qk_mma_acc,
                    tSrQ,
                    tSrK[None, None, None, ring],
                    cute.make_tensor(tmem_ptr + (self.tmem_s0 + buf0 * self.bn), tStS.layout),
                )
                with cute.arch.elect_one():
                    tcgen05.commit(s_full + buf0)
                    tcgen05.commit(kv_empty + ring)
                ring, ring_phase = self.advance(ring, ring_phase)
                for j in cutlass.range(1, tiles + 1, 1, unroll=1):
                    t = g + j
                    if j < tiles:
                        buf = t % 2
                        cute.arch.mbarrier_wait(kv_full + ring, ring_phase)
                        self.gemm_qk(
                            qk_mma,
                            qk_mma_acc,
                            tSrQ,
                            tSrK[None, None, None, ring],
                            cute.make_tensor(
                                tmem_ptr + (self.tmem_s0 + buf * self.bn), tStS.layout
                            ),
                        )
                        with cute.arch.elect_one():
                            tcgen05.commit(s_full + buf)
                            tcgen05.commit(kv_empty + ring)
                        ring, ring_phase = self.advance(ring, ring_phase)
                    prev = t - 1
                    pbuf = prev % 2
                    cute.arch.mbarrier_wait(kv_full + ring, ring_phase)
                    cute.arch.mbarrier_wait(p_full + pbuf, (prev // 2) % 2)
                    tcgen05_fence_after()
                    tOrP_b = cute.make_tensor(
                        cute.recast_ptr(
                            tmem_ptr + (self.tmem_s0 + pbuf * self.bn), dtype=tOrP.element_type
                        ),
                        tOrP.layout,
                    )
                    if j == 1:
                        self.gemm_pv(pv_mma, pv_mma_acc, tOrP_b, tOrV[None, None, None, ring], tOtO)
                    else:
                        self.gemm_pv(
                            pv_mma_acc, pv_mma_acc, tOrP_b, tOrV[None, None, None, ring], tOtO
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(kv_empty + ring)
                        tcgen05.commit(o_full)
                    ring, ring_phase = self.advance(ring, ring_phase)
                with cute.arch.elect_one():
                    tcgen05.commit(o_final)
                g = g + tiles
                nq = nq + 1
            self.release_item(n, sch_empty)
            n = n + 1
            item = self.read_item(n, sch_full, sch_val)

    @cute.jit
    def advance(self, ring: Int32, ring_phase: Int32):
        ring = ring + 1
        if ring == self.kv_slots:
            ring = Int32(0)
            ring_phase = ring_phase ^ 1
        return ring, ring_phase

    @cute.jit
    def gemm_qk(self, first: cute.TiledMma, rest: cute.TiledMma, tSrQ, tSrK, tStS):
        for kb in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            if cutlass.const_expr(kb == 0):
                cute.gemm(first, tStS, tSrQ[None, None, kb], tSrK[None, None, kb], tStS)
            else:
                cute.gemm(rest, tStS, tSrQ[None, None, kb], tSrK[None, None, kb], tStS)

    @cute.jit
    def gemm_pv(self, first: cute.TiledMma, rest: cute.TiledMma, tOrP, tOrV, tOtO):
        for kb in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
            if cutlass.const_expr(kb == 0):
                cute.gemm(first, tOtO, tOrP[None, None, kb], tOrV[None, None, kb], tOtO)
            else:
                cute.gemm(rest, tOtO, tOrP[None, None, kb], tOrV[None, None, kb], tOtO)

    @cute.jit
    def copy_q(self, m: Int32, live, sQ: cute.Pointer, store_p, tPtP0, tPcP, p_cols: int, q_full):
        D = self.d
        for c in cutlass.range_constexpr(D // (2 * p_cols)):
            rQ = cute.make_rmem_tensor(tPcP.shape, Float32)
            rQ16 = cute.make_tensor(
                cute.recast_ptr(rQ.iterator, dtype=BF16), cute.make_layout((2 * p_cols,))
            )
            if live:
                for i in cutlass.range_constexpr(2 * p_cols // 8):
                    cidx = c * (2 * p_cols // 8) + i
                    off = cute.assume(self.box_offset(m, cidx), divby=8)
                    cute.autovec_copy(
                        cute.make_tensor(sQ + off, cute.make_layout((8,))),
                        cute.make_tensor(rQ16.iterator + i * 8, cute.make_layout((8,))),
                    )
            else:
                rQ.fill(0.0)
            cute.copy(
                store_p,
                rQ,
                cute.make_tensor(
                    tPtP0.iterator + (self.tmem_q - self.tmem_s0 + c * p_cols), tPtP0.layout
                ),
            )
        cute.arch.fence_view_async_tmem_store()
        tcgen05_fence_before()
        cute.arch.mbarrier_arrive(q_full)

    @cute.jit
    def softmax_role(
        self,
        qk_thr,
        pv_thr,
        tmem_ptr,
        st: Int32,
        plan: cute.Pointer,
        num_kv_heads: Int32,
        rows: Int32,
        bits: cute.Pointer,
        bits_stride_row: Int32,
        out: cute.Pointer,
        out_stride_row: Int32,
        out_stride_head: Int32,
        scale_log2: Float32,
        gate_base: Int64,
        gate_stride_row: Int32,
        gate_stride_head: Int32,
        q_full,
        s_full,
        p_full,
        o_full,
        o_final,
        qs_full,
        qs_empty,
        sch_full,
        sch_empty,
        sch_val,
        sQ: cute.Pointer,
        sO,
        tma_atom_o,
        tma_tensor_o,
    ):
        G = self.group_size
        R = self.rows_per_tile
        D = self.d
        tStS = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
        tStS0 = cute.make_tensor(tmem_ptr + self.tmem_s0, tStS.layout)
        tOtO_f = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.d)))
        tOtO = cute.make_tensor(tmem_ptr + self.tmem_o, tOtO_f.layout)
        softmax_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)

        cS = cute.make_identity_tensor((self.bm, self.bn))
        tScS = qk_thr.partition_C(cS)
        load_s = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(32), redOp=tcgen05.TmemLoadRedOp.MAX
                ),
                Float32,
            ),
            tStS0,
        )
        thr_load_s = load_s.get_slice(st)
        tLtS0 = thr_load_s.partition_S(tStS0)
        tLcS = thr_load_s.partition_D(tScS)
        p_cols = self.bn // 2
        tStP_layout = cute.composition(tStS0.layout, cute.make_layout((self.bm, p_cols)))
        tStP0 = cute.make_tensor(tStS0.iterator, tStP_layout)
        tScP = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((self.bm, p_cols)))
        )
        store_p = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_cols)), Float32),
            tStP0,
        )
        thr_store_p = store_p.get_slice(st)
        tPtP0 = thr_store_p.partition_D(tStP0)
        tPcP = thr_store_p.partition_S(tScP)

        cO = cute.make_identity_tensor((self.bm, self.d))
        tOcO = pv_thr.partition_C(cO)
        tOtO_c = cute.make_tensor(
            tOtO.iterator,
            cute.composition(tOtO.layout, cute.make_layout((self.bm, self.chunk_cols))),
        )
        tOcO_c = cute.make_tensor(
            tOcO.iterator,
            cute.composition(tOcO.layout, cute.make_layout((self.bm, self.chunk_cols))),
        )
        load_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.chunk_cols)), Float32
            ),
            tOtO_c,
        )
        store_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.chunk_cols)), Float32
            ),
            tOtO_c,
        )
        thr_load_o = load_o.get_slice(st)
        thr_store_o = store_o.get_slice(st)
        tLtO = thr_load_o.partition_S(tOtO_c)
        tLcO = thr_load_o.partition_D(tOcO_c)
        tStO = thr_store_o.partition_D(tOtO_c)
        n_chunks = self.d // self.chunk_cols

        gO = cute.flat_divide(tma_tensor_o, (64, G, R))
        tOsO, tOgO = cpasync.tma_partition(
            tma_atom_o,
            0,
            cute.make_layout(1),
            cute.group_modes(sO, 0, 3),
            cute.group_modes(gO, 0, 3),
        )

        m = st
        local_row = m // G
        head = m % G
        tau = Float32(self.tau)
        n = Int32(0)
        g = Int32(0)
        nq = Int32(0)
        qs_phase = Int32(0)
        q_ready = Int32(0)
        store_pending = Int32(0)
        item = self.read_item(n, sch_full, sch_val)
        while item >= 0:
            group, kv_head, tiles, listed = self.item_info(item, plan, num_kv_heads)
            row = group * R + local_row
            live = (local_row < R) and (row < rows)
            if tiles > 0:
                if q_ready == 0:
                    cute.arch.mbarrier_wait(qs_full, qs_phase)
                    qs_phase = qs_phase ^ 1
                    self.copy_q(m, live, sQ, store_p, tPtP0, tPcP, p_cols, q_full)
                    if st < 32:
                        softmax_bar.arrive_and_wait()
                        if st == 0:
                            cute.arch.mbarrier_arrive(qs_empty)
                    else:
                        softmax_bar.arrive()
                q_ready = Int32(0)
                safe_row = group * R
                if live:
                    safe_row = row
                bit_row = kv_head * rows + safe_row
                mBits = cute.make_tensor(
                    bits + Int64(bit_row) * bits_stride_row, cute.make_layout((1 << 30,))
                )
                row_max = -Float32.inf
                row_sum = Float32(0.0)
                lo_next = Int32(0)
                hi_next = Int32(0)
                if live:
                    lo_next = mBits[0]
                    hi_next = mBits[1]
                for j in cutlass.range(0, tiles, 1, unroll=1):
                    t = g + j
                    lo = lo_next
                    hi = hi_next
                    if live and j + 1 < tiles:
                        lo_next = mBits[2 * j + 2]
                        hi_next = mBits[2 * j + 3]
                    buf = t % 2
                    cute.arch.mbarrier_wait(s_full + buf, (t // 2) % 2)
                    tcgen05_fence_after()
                    rS = cute.make_rmem_tensor(tLcS.shape, Float32)
                    n_ld = cute.size(rS, mode=[1])
                    rMax = cute.make_rmem_tensor(cute.make_layout((1, n_ld)), Float32)
                    tLtS_b = cute.make_tensor(tLtS0.iterator + buf * self.bn, tLtS0.layout)
                    for c in cutlass.range_constexpr(n_ld):
                        cute.copy_atom_call(
                            load_s, tLtS_b[None, c, 0, 0], (rS[None, c, 0, 0], rMax[None, c])
                        )
                    cute.arch.fence_view_async_tmem_load()
                    tile_max = rMax[0]
                    for c in cutlass.range_constexpr(1, n_ld):
                        tile_max = cute.arch.fmax(tile_max, rMax[c])
                    new_max = cute.arch.fmax(row_max, tile_max)
                    use_max = row_max
                    factor = Float32(1.0)
                    if row_max == -Float32.inf:
                        use_max = new_max
                    elif (new_max - row_max) * scale_log2 > tau:
                        use_max = new_max
                        factor = cute.math.exp2((row_max - new_max) * scale_log2, fastmath=True)
                    need = factor != Float32(1.0)
                    if cute.arch.vote_any_sync(need):
                        cute.arch.mbarrier_wait(o_full, (t - 1) % 2)
                        tcgen05_fence_after()
                        for c in cutlass.range_constexpr(n_chunks):
                            rO = cute.make_rmem_tensor(tLcO.shape, Float32)
                            cute.copy(
                                load_o,
                                cute.make_tensor(tLtO.iterator + c * self.chunk_cols, tLtO.layout),
                                rO,
                            )
                            for i in cutlass.range_constexpr(cute.size(rO)):
                                rO[i] = rO[i] * factor
                            cute.copy(
                                store_o,
                                rO,
                                cute.make_tensor(tStO.iterator + c * self.chunk_cols, tStO.layout),
                            )
                        cute.arch.fence_view_async_tmem_store()
                    row_max = use_max
                    neg = -use_max * scale_log2
                    rP = cute.make_rmem_tensor(tPcP.shape, Float32)
                    rP16 = cute.make_tensor(cute.recast_ptr(rP.iterator, dtype=BF16), rS.layout)
                    acc0 = (Float32(0.0), Float32(0.0))
                    acc1 = (Float32(0.0), Float32(0.0))
                    for i in cutlass.range_constexpr(0, self.bn, 4):
                        word = lo if i < 32 else hi
                        e = cute.make_rmem_tensor((4,), Float32)
                        e[0], e[1] = cute.arch.fma_packed_f32x2(
                            (rS[i], rS[i + 1]), (scale_log2, scale_log2), (neg, neg)
                        )
                        e[2], e[3] = cute.arch.fma_packed_f32x2(
                            (rS[i + 2], rS[i + 3]), (scale_log2, scale_log2), (neg, neg)
                        )
                        for u in cutlass.range_constexpr(4):
                            x = cute.math.exp2(e[u], fastmath=True)
                            rS[i + u] = x if (word & (1 << ((i + u) % 32))) != 0 else Float32(0.0)
                        acc0 = cute.arch.add_packed_f32x2(acc0, (rS[i], rS[i + 1]))
                        acc1 = cute.arch.add_packed_f32x2(acc1, (rS[i + 2], rS[i + 3]))
                    row_sum = row_sum * factor + ((acc0[0] + acc0[1]) + (acc1[0] + acc1[1]))
                    rP16.store(rS.load().to(BF16))
                    cute.copy(
                        store_p, rP, cute.make_tensor(tPtP0.iterator + buf * self.bn, tPtP0.layout)
                    )
                    cute.arch.fence_view_async_tmem_store()
                    tcgen05_fence_before()
                    cute.arch.mbarrier_arrive(p_full + buf)
                    if j == 0 and store_pending != 0:
                        if st == 0:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                            cute.arch.mbarrier_arrive(qs_empty)
                        store_pending = Int32(0)

                nitem = self.read_item(n + 1, sch_full, sch_val)
                ngroup, nhead, ntiles, _ = self.item_info(nitem, plan, num_kv_heads)
                next_q = ntiles > 0
                if next_q:
                    nrow = ngroup * R + local_row
                    nlive = (local_row < R) and (nrow < rows)
                    cute.arch.mbarrier_wait(qs_full, qs_phase)
                    qs_phase = qs_phase ^ 1
                    self.copy_q(m, nlive, sQ, store_p, tPtP0, tPcP, p_cols, q_full)
                    q_ready = Int32(1)
                staged = next_q or nitem < 0

                cute.arch.mbarrier_wait(o_final, nq % 2)
                tcgen05_fence_after()
                inv = Float32(0.0)
                if row_sum > Float32(0.0):
                    inv = Float32(1.0) / row_sum
                if cutlass.const_expr(self.has_gate):
                    if live:
                        g_addr = (
                            gate_base
                            + (
                                Int64(row) * Int64(gate_stride_row)
                                + Int64(kv_head * G + head) * Int64(gate_stride_head)
                            )
                            * 2
                        )
                        inv = inv * _sigmoid_f32(_ldg_bf16_to_f32(g_addr))
                if staged:
                    if nitem < 0:
                        softmax_bar.arrive_and_wait()
                    for c in cutlass.range_constexpr(n_chunks):
                        rO = cute.make_rmem_tensor(tLcO.shape, Float32)
                        cute.copy(
                            load_o,
                            cute.make_tensor(tLtO.iterator + c * self.chunk_cols, tLtO.layout),
                            rO,
                        )
                        for i in cutlass.range_constexpr(cute.size(rO)):
                            rO[i] = rO[i] * inv
                        rB = cute.make_rmem_tensor((self.chunk_cols,), BF16)
                        rB.store(rO.load().to(BF16))
                        if m < G * R:
                            for i in cutlass.range_constexpr(self.chunk_cols // 8):
                                offset = cute.assume(
                                    self.box_offset(m, c * (self.chunk_cols // 8) + i), divby=8
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(rB.iterator + i * 8, cute.make_layout((8,))),
                                    cute.make_tensor(sQ + offset, cute.make_layout((8,))),
                                )
                    cute.arch.fence_view_async_shared()
                    if st < 32:
                        softmax_bar.arrive_and_wait()
                        if st == 0:
                            for b in cutlass.range_constexpr(self.d // 64):
                                cute.copy(tma_atom_o, tOsO[None, b], tOgO[None, b, kv_head, group])
                            cute.arch.cp_async_bulk_commit_group()
                    else:
                        softmax_bar.arrive()
                    store_pending = Int32(1)
                    if nitem < 0:
                        if st == 0:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        store_pending = Int32(0)
                else:
                    for c in cutlass.range_constexpr(n_chunks):
                        rO = cute.make_rmem_tensor(tLcO.shape, Float32)
                        cute.copy(
                            load_o,
                            cute.make_tensor(tLtO.iterator + c * self.chunk_cols, tLtO.layout),
                            rO,
                        )
                        for i in cutlass.range_constexpr(cute.size(rO)):
                            rO[i] = rO[i] * inv
                        rB = cute.make_rmem_tensor((self.chunk_cols,), BF16)
                        rB.store(rO.load().to(BF16))
                        if live:
                            for i in cutlass.range_constexpr(self.chunk_cols // 8):
                                dst_off = cute.assume(
                                    Int64(row) * out_stride_row
                                    + Int64(kv_head * G + head) * out_stride_head
                                    + c * self.chunk_cols
                                    + i * 8,
                                    divby=8,
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(rB.iterator + i * 8, cute.make_layout((8,))),
                                    cute.make_tensor(out + dst_off, cute.make_layout((8,))),
                                )
                g = g + tiles
                nq = nq + 1
            elif tiles == 0:
                if live:
                    rZ = cute.make_rmem_tensor((8,), BF16)
                    rZ.fill(0.0)
                    for i in cutlass.range_constexpr(D // 8):
                        dst_off = cute.assume(
                            Int64(row) * out_stride_row
                            + Int64(kv_head * G + head) * out_stride_head
                            + i * 8,
                            divby=8,
                        )
                        cute.autovec_copy(
                            rZ, cute.make_tensor(out + dst_off, cute.make_layout((8,)))
                        )
            self.release_item(n, sch_empty)
            n = n + 1
            item = self.read_item(n, sch_full, sch_val)


Step5RowtileAttentionKernel.kernel.set_name_prefix(
    Step5RowtileAttentionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.lru_cache(maxsize=None)
def _compiled_attn(
    group_size: int,
    rows_per_tile: int,
    head_dim: int,
    tokens_per_block: int,
    use_pdl: bool,
    has_gate: bool = False,
    dev_idx: int = 0,
):
    kv_slots = 6 if head_dim == 192 else 5
    kernel = Step5RowtileAttentionKernel(
        group_size,
        rows_per_tile,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        kv_slots=kv_slots,
        use_pdl=use_pdl,
        has_gate=has_gate,
    )
    gmem = cute.AddressSpace.gmem

    def fake(dtype, align):
        return make_ptr(dtype, 16 * 1024, gmem, assumed_align=align)

    anchor = _dev_anchor(torch.device("cuda", dev_idx))
    args = (
        from_dlpack(anchor, assumed_align=4),
        fake(BF16, 16),
        fake(BF16, 16),
        fake(BF16, 16),
        fake(Int32, 16),
        fake(Int32, 8),
        fake(Int32, 8),
        fake(BF16, 16),
        fake(Int32, 4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(8),
        Int32(8),
        Int32(8),
        Int32(8),
        Int32(8),
        Int32(8),
        Int32(8),
        Int32(8),
        Int32(1),
        Int32(1),
        Int32(8),
        Int32(8),
        Float32(1.0),
        Int64(0),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return cute.compile(kernel, *args, options="--enable-tvm-ffi")


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def launch_step5_rowtile_cute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    packed_bits: torch.Tensor,
    group_plan: torch.Tensor,
    output: torch.Tensor,
    work_counter: torch.Tensor,
    softmax_scale: float,
    *,
    gate: torch.Tensor | None = None,
    group_size: int = 16,
    rows_per_tile: int = 8,
    head_dim: int = 192,
    tokens_per_block: int = 32,
    use_pdl: bool = True,
) -> None:
    rows = q.shape[0]
    num_kv_heads = k_cache.shape[1]
    num_groups = (rows + rows_per_tile - 1) // rows_per_tile
    num_items = num_groups * num_kv_heads
    dev_idx = q.device.index if q.device.index is not None else 0
    num_ctas = max(1, min(num_items, _sm_count(dev_idx)))
    has_gate = gate is not None
    fn = _compiled_attn(
        group_size, rows_per_tile, head_dim, tokens_per_block, bool(use_pdl), has_gate, dev_idx
    )
    fn(
        _dev_anchor(q.device),
        q.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        slots.data_ptr(),
        packed_bits.data_ptr(),
        group_plan.data_ptr(),
        output.data_ptr(),
        work_counter.data_ptr(),
        rows,
        num_groups,
        num_kv_heads,
        num_ctas,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        slots.stride(0),
        2 * packed_bits.stride(0),
        output.stride(0),
        output.stride(1),
        float(softmax_scale * _LOG2_E),
        gate.data_ptr() if has_gate else 0,
        gate.stride(0) if has_gate else 0,
        gate.stride(1) if has_gate else 0,
    )


@triton.jit
def _apply_head_gate_192_kernel(
    x_ptr,
    gate_ptr,
    x_sr,
    x_sh,
    g_sr,
    g_sh,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    g = tl.sigmoid(tl.load(gate_ptr + row * g_sr + head * g_sh).to(tl.float32))
    base = x_ptr + row * x_sr + head * x_sh
    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 64)
    tl.store(base + d0, (tl.load(base + d0).to(tl.float32) * g).to(x_ptr.dtype.element_ty))
    tl.store(base + d1, (tl.load(base + d1).to(tl.float32) * g).to(x_ptr.dtype.element_ty))


def step5_prefill_rowtile_sparse_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    tokens_per_block: int = 32,
    softmax_scale: float = 192**-0.5,
    tail_first: bool = True,
    region_ids: bool = False,
    use_pdl: bool = True,
    return_flat: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM103 tcgen05 sparse prefill for D=192 and BF16 paged K/V.

    Queries have shape [T, H, D] and K/V pages have shape [pages, G, tpb, D].
    Both may have padding after the first 192 dimensions. The block table maps
    request indices and logical token positions to pages for each selection
    in [G, T, K]. Single-group rowtile inputs can instead use 8 tail tokens and 512
    unsorted region IDs per row. Optional gate logits have shape [T, H].

    The optional contiguous BF16 output has shape [T, H * 192] or [T, H, 192].
    """
    from .step5_decode_cute import step5_decode_sparse_gqa_cute

    if (
        q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
    ):
        raise ValueError("Step-5 sparse prefill requires BF16 queries and K/V pages")
    rows, num_q_heads, _ = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    rows_per_tile = 128 // group_size if group_size in (4, 8, 16) else 8
    if out is None:
        out = torch.empty((rows, num_q_heads, 192), dtype=q.dtype, device=q.device)
    else:
        assert out.dtype == q.dtype and out.device == q.device and out.is_contiguous()
        out = out.view(rows, num_q_heads, 192)
    if rows == 0:
        return out.view(rows, num_q_heads * 192) if return_flat else out

    if region_ids and (
        not tail_first
        or block_table.shape[0] != 1
        or selected_tokens.shape != (1, rows, 520)
        or rows < 64
        or group_size not in (8, 16)
        or num_kv_heads != 1
    ):
        raise ValueError("Compact Step-5 regions require a single-request G1 rowtile prefill")

    if rows < 64 or group_size not in (4, 8, 16):
        return step5_decode_sparse_gqa_cute(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            selected_tokens=selected_tokens,
            request_indices=request_indices,
            gate=gate,
            tokens_per_block=tokens_per_block,
            softmax_scale=softmax_scale,
            return_flat=return_flat,
            out=out,
        )

    slots, packed_bits, group_plan, lone_rows, counters = plan_step5_regions(
        block_table,
        selected_tokens,
        request_indices,
        tokens_per_block,
        rows_per_tile,
        k_cache.shape[0],
        tail_first=tail_first,
        region_ids=region_ids,
    )
    fuse_gate = gate is not None and gate.dtype == torch.bfloat16
    launch_step5_rowtile_cute(
        q,
        k_cache,
        v_cache,
        slots,
        packed_bits,
        group_plan,
        out,
        counters[1:],
        softmax_scale,
        gate=gate if fuse_gate else None,
        group_size=group_size,
        rows_per_tile=rows_per_tile,
        head_dim=192,
        tokens_per_block=tokens_per_block,
        use_pdl=use_pdl,
    )
    if block_table.shape[0] > 1:
        n_lone = int(counters[0].item())
        if n_lone > 0:
            lr = lone_rows[:n_lone].long()
            out[lr] = step5_decode_sparse_gqa_cute(
                q=q[lr],
                k_cache=k_cache,
                v_cache=v_cache,
                block_table=block_table,
                selected_tokens=selected_tokens[:, lr, :].contiguous(),
                request_indices=request_indices[lr].contiguous(),
                gate=gate[lr] if fuse_gate else None,
                tokens_per_block=tokens_per_block,
                softmax_scale=softmax_scale,
                return_flat=False,
            )

    if gate is not None and not fuse_gate:
        _apply_head_gate_192_kernel[(rows, num_q_heads)](
            out,
            gate,
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            num_warps=4,
        )
    return out.view(rows, num_q_heads * 192) if return_flat else out
