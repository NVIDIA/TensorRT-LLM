# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 CuTe DSL Fused Top-K (k=512, tie_break=SMALL) + 8x Region Expansion + Tail for Step-5.

The selected complete regions expand to eight slots each beside the current region.
  - Input `scores` has shape `[G * T, C]` in FP32, in group-major order.
    Only columns below the visible region count need to be initialized.
  - Input `positions`: `[T]` int32 or int64. Visible complete regions for token `t` is
    `n_vis = min(positions[t] // 8, C)`.
  - Handles full IEEE-754 float32 range including negative scores (signed indexer weights),
    canonicalizing `-0.0` == `+0.0`, and sorting NaN below `-inf`.
  - Exact `TopKTieBreak.SMALL`: ties at the k-th cutoff select lower region IDs.
  - When `sort_topk=True` (`deterministic=True`), sorts selected region IDs ascending via an
    in-register and shared-memory bitonic sort (10 CTA barriers) before expansion.
  - Output `out_sel`: `[G, T, (K + 1) * 8]` int32:
      * cols `0..7`: current-region tail `[base .. pos]` padded with `-1`
      * cols `8..4103`: expanded top-512 regions (`reg * 8 + 0..7`, or `-1` when `n_vis < 512`).
  - Single-group rowtile prefill can instead write `[1, T, 520]` with the same tail and
    512 unordered region IDs. The planner enumerates the selected regions in ascending order.
  - Optional `out_ids`: `[G * T, K]` int32 (when requested for verification / standalone Top-K).
  - 100% CUDA-Graph safe (static grid, zero host syncs, zero dynamic allocations).

Algorithm (1 CTA = 256 threads = 8 warps per row, ~26.5 KiB SMEM -> 8 CTAs/SM on SM103):
  - Tier 0 (`n_vis <= 512`): ZERO score reads; direct vectorized fill of `0..n_vis-1` & `-1`s.
  - Tier 1 (`512 < n_vis <= 2048`, covers all `kv <= 16k` decode & prefill):
      1 single coalesced global read into registers (8 keys/thread), 11-bit `[31:21]` radix pass
      (2048 bins, 8-warp parallel scan), in-SMEM finish on the single cutoff bucket (zero extra
      HBM reads!), exact ascending index tie-break, bitonic sort, coalesced `st.global.v4.u32` write.
  - Tier 2 (`n_vis > 2048`, covers `kv = 32k..1M`):
      Pass 1 streams `ld.global.v4.f32` (2x unrolled) for 11-bit `[31:21]` histogram.
      Pass 2 streams once more: if cutoff bucket `<= 2048` elements (99.99% of rows), collects
      strictly-above directly into `sSel` and cutoff bucket into SMEM candidates, finishing purely
      in SMEM (only 2 global passes total!). If cutoff bucket `> 2048` (e.g., all-zeros `zero_cut`),
      falls back seamlessly to remaining 11-bit + 10-bit global radix passes + ascending chunk
      ballot/popc tie-break (zero overflow, exact for arbitrary `n_vis`).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

K_TOPK = 512
REGION_SIZE = 8
SEL_WIDTH = (K_TOPK + 1) * REGION_SIZE  # 4104
HIST_BINS = 2048  # 11-bit top radix pass
SMEM_CAND_CAP = 2048  # 2048 x 8B = 16 KB (26 KB total SMEM -> 8 CTAs/SM on SM103)


# ==============================================================================
# Inline PTX Primitives (Order-Preserving FP32 Key, Unsigned Ops, Vector I/O)
# ==============================================================================


@dsl_user_op
def _f32_to_ukey(v: Float32, *, loc=None, ip=None) -> Int32:
    """Convert IEEE-754 float32 -> unsigned 32-bit order-preserving key (stored in i32).

    Canonicalizes -0.0 -> +0.0 (0x80000000) and maps NaN -> 0 (below -inf = 0x007fffff).
    """
    r = _llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(v).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 b, m, pos_k, neg_k, res; "
        ".reg .pred p_neg, p_nz, p_nan; "
        "mov.b32 b, $1; "
        "setp.eq.b32 p_nz, b, 0x80000000; "
        "selp.b32 b, 0, b, p_nz; "
        "shr.s32 m, b, 31; "
        "xor.b32 pos_k, b, 0x80000000; "
        "not.b32 neg_k, b; "
        "setp.ne.b32 p_neg, m, 0; "
        "selp.b32 res, neg_k, pos_k, p_neg; "
        "setp.neu.f32 p_nan, $1, $1; "
        "selp.b32 $0, 0, res, p_nan; }",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(r)


@dsl_user_op
def _shr_u32(x: Int32, shift: Int32, *, loc=None, ip=None) -> Int32:
    r = _llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip), cutlass.Int32(shift).ir_value(loc=loc, ip=ip)],
        "shr.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(r)


@dsl_user_op
def _ugt_u32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    r = _llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.gt.u32 p, $1, $2; selp.s32 $0, 1, 0, p; }",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(r)


@dsl_user_op
def _ctz_u32(x: Int32, *, loc=None, ip=None) -> Int32:
    r = _llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(r)


@dsl_user_op
def _warp_match_count(val: Int32, *, loc=None, ip=None):
    """Warp-aggregated collision coalescing via SM70+/SM103 `match.any.sync.b32`.

    Returns `(is_leader, count)` among all currently active lanes sharing `val`.
    Eliminates up to 32x SMEM atomic bank contention on dense bins (e.g. exact +0.0).
    """
    res = _llvm.inline_asm(
        _llvm.StructType.get_literal([T.i32(), T.i32()]),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 active, peers, rev; "
        ".reg .u32 first, lid; "
        ".reg .pred p_lead; "
        "activemask.b32 active; "
        "match.any.sync.b32 peers, $2, active; "
        "and.b32 peers, peers, active; "
        "popc.b32 $1, peers; "
        "brev.b32 rev, peers; "
        "clz.b32 first, rev; "
        "mov.u32 lid, %laneid; "
        "setp.eq.u32 p_lead, lid, first; "
        "selp.s32 $0, 1, 0, p_lead; }",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lead = Int32(_llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
    cnt = Int32(_llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))
    return lead, cnt


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    r = _llvm.inline_asm(
        T.f32(),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.f32 $0, [$1];",
        "=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _llvm.inline_asm(
        _llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(_llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v4_i32(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.s32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ==============================================================================
# SM103 CuTe DSL Kernel: Step5TopkExpandKernel
# ==============================================================================


class Step5TopkExpandKernel:
    """Fused Top-512 (tie_break=SMALL) + optional sort + 8x region expand + tail."""

    def __init__(
        self,
        *,
        sort_topk: bool = True,
        write_sel: bool = True,
        write_tail: bool = True,
        write_ids: bool = False,
        cand_cap: int = SMEM_CAND_CAP,
        num_threads: int = 256,
    ):
        assert num_threads in (256, 512, 1024)
        self.sort_topk = bool(sort_topk)
        self.write_sel = bool(write_sel)
        self.write_tail = bool(write_tail)
        self.write_ids = bool(write_ids)
        self.cand_cap = int(cand_cap)
        self.num_threads = int(num_threads)

    @cute.jit
    def __call__(
        self,
        scores_t: cute.Tensor,
        pos_ptr: cute.Pointer,
        out_sel_ptr: cute.Pointer,
        out_ids_ptr: cute.Pointer,
        num_rows: Int32,
        num_tokens: Int32,
        num_columns: Int32,
        scores_stride: Int32,
        sel_stride_g: Int32,
        sel_stride_t: Int32,
        ids_stride: Int32,
        stream,
    ):
        cap: cutlass.Constexpr = self.cand_cap
        nt: cutlass.Constexpr = self.num_threads
        nw: cutlass.Constexpr = nt // 32

        @cute.struct
        class SharedStorage:
            cand_key: cute.struct.Align[cute.struct.MemRange[Int32, cap], 16]
            cand_idx: cute.struct.Align[cute.struct.MemRange[Int32, cap], 16]
            sel: cute.struct.Align[cute.struct.MemRange[Int32, K_TOPK], 16]
            hist: cute.struct.Align[cute.struct.MemRange[Int32, HIST_BINS], 16]
            wsums: cute.struct.Align[cute.struct.MemRange[Int32, nw], 16]
            cnts: cute.struct.Align[cute.struct.MemRange[Int32, 16], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            scores_t.iterator.toint(),
            pos_ptr,
            out_sel_ptr.toint(),
            out_ids_ptr.toint(),
            num_rows,
            num_tokens,
            num_columns,
            scores_stride,
            sel_stride_g,
            sel_stride_t,
            ids_stride,
        ).launch(
            grid=[num_rows, 1, 1],
            block=[nt, 1, 1],
            stream=stream,
        )

    @cute.jit
    def _hist_add(self, sH_ptr, bin_id):
        cute.arch.atomic_add(sH_ptr + bin_id, Int32(1), scope="cta")

    @cute.jit
    def _scan_desc_256_w0(self, sH, base_bin, lane, init_cum, need):
        """Scan 256 bins [base_bin + 255 .. base_bin] descending inside warp 0."""
        cum = init_cum
        found = Int32(0)
        chosen = Int32(0)
        above_chosen = Int32(0)
        for c in (7, 6, 5, 4, 3, 2, 1, 0):
            bin_id = base_bin + c * 32 + (31 - lane)
            cnt = sH[bin_id]
            incl = cnt
            for off in (1, 2, 4, 8, 16):
                up = cute.arch.shuffle_sync_up(incl, offset=off)
                if lane >= off:
                    incl = incl + up
            ctot = cute.arch.shuffle_sync(incl, offset=31)
            if found == Int32(0):
                bal = cute.arch.vote_ballot_sync((cum + incl) >= need)
                if bal != Int32(0):
                    hit = _ctz_u32(bal)
                    chosen = base_bin + Int32(c * 32 + 31) - hit
                    above_chosen = cum + cute.arch.shuffle_sync(incl - cnt, offset=hit)
                    found = Int32(1)
                cum = cum + ctot
        return chosen, above_chosen

    @cute.jit
    def _scan_asc_256_w0(self, sH, lane, need):
        """Scan 256 bins [0 .. 255] ascending inside warp 0 (for TopKTieBreak.SMALL)."""
        cum = Int32(0)
        found = Int32(0)
        chosen = Int32(0)
        below_chosen = Int32(0)
        for c in (0, 1, 2, 3, 4, 5, 6, 7):
            bin_id = c * 32 + lane
            cnt = sH[bin_id]
            incl = cnt
            for off in (1, 2, 4, 8, 16):
                up = cute.arch.shuffle_sync_up(incl, offset=off)
                if lane >= off:
                    incl = incl + up
            ctot = cute.arch.shuffle_sync(incl, offset=31)
            if found == Int32(0):
                bal = cute.arch.vote_ballot_sync((cum + incl) >= need)
                if bal != Int32(0):
                    hit = _ctz_u32(bal)
                    chosen = Int32(c * 32) + hit
                    below_chosen = cum + cute.arch.shuffle_sync(incl - cnt, offset=hit)
                    found = Int32(1)
                cum = cum + ctot
        return chosen, below_chosen

    @cute.jit
    def _scan_desc_2048(self, sH, sWS, sCnt, tidx, w, lane, need):
        """8-warp parallel descending scan of sH[0..2047] -> writes (chosen, above) into sCnt[2..3]."""
        if w < Int32(8):
            chunk_base = (Int32(7) - w) * Int32(256)
            wsum = Int32(0)
            for j in cutlass.range_constexpr(8):
                wsum = wsum + sH[chunk_base + j * 32 + lane]
            for off in (16, 8, 4, 2, 1):
                wsum = wsum + cute.arch.shuffle_sync_bfly(wsum, offset=off)
            if lane == Int32(0):
                sWS[w] = wsum
        cute.arch.sync_threads()
        if w == Int32(0):
            ws = sWS[lane] if lane < Int32(8) else Int32(0)
            incl = ws
            for off in (1, 2, 4):
                up = cute.arch.shuffle_sync_up(incl, offset=off)
                if lane >= off:
                    incl = incl + up
            bal = cute.arch.vote_ballot_sync((lane < Int32(8)) & (incl >= need))
            tw = _ctz_u32(bal)
            base_above = cute.arch.shuffle_sync(incl - ws, offset=tw)
            tbase = (Int32(7) - tw) * Int32(256)
            chosen, above_chosen = self._scan_desc_256_w0(sH, tbase, lane, base_above, need)
            if lane == Int32(0):
                sCnt[2] = chosen
                sCnt[3] = above_chosen
        cute.arch.sync_threads()

    @cute.jit
    def _scan_desc_1024(self, sH, sWS, sCnt, tidx, w, lane, need):
        """4-warp parallel descending scan of sH[0..1023] -> writes (chosen, above) into sCnt[2..3]."""
        if w < Int32(4):
            chunk_base = (Int32(3) - w) * Int32(256)
            wsum = Int32(0)
            for j in cutlass.range_constexpr(8):
                wsum = wsum + sH[chunk_base + j * 32 + lane]
            for off in (16, 8, 4, 2, 1):
                wsum = wsum + cute.arch.shuffle_sync_bfly(wsum, offset=off)
            if lane == Int32(0):
                sWS[w] = wsum
        cute.arch.sync_threads()
        if w == Int32(0):
            ws = sWS[lane] if lane < Int32(4) else Int32(0)
            incl = ws
            for off in (1, 2):
                up = cute.arch.shuffle_sync_up(incl, offset=off)
                if lane >= off:
                    incl = incl + up
            bal = cute.arch.vote_ballot_sync((lane < Int32(4)) & (incl >= need))
            tw = _ctz_u32(bal)
            base_above = cute.arch.shuffle_sync(incl - ws, offset=tw)
            tbase = (Int32(3) - tw) * Int32(256)
            chosen, above_chosen = self._scan_desc_256_w0(sH, tbase, lane, base_above, need)
            if lane == Int32(0):
                sCnt[2] = chosen
                sCnt[3] = above_chosen
        cute.arch.sync_threads()

    @cute.jit
    def _finish_smem_cands(
        self, sCK, sCI, sSel, sH, sH_ptr, sWS, sCnt, sCnt_ptr, tidx, w, lane, ac, rem1, b1
    ):
        """Select `rem1` items from SMEM candidates `(sCK, sCI)[0..ac-1]` (all sharing top11 == b1)
        and append into `sSel` using `sCnt[4]` as the output write cursor."""
        nt: cutlass.Constexpr = self.num_threads
        # Pass 2: 11-bit mid11 = (ukey >> 10) & 2047
        for j in cutlass.range_constexpr(2048 // nt):
            sH[tidx + nt * j] = Int32(0)
        cute.arch.sync_threads()
        idx = tidx
        while idx < ac:
            mid11 = _shr_u32(sCK[idx], Int32(10)) & Int32(2047)
            self._hist_add(sH_ptr, mid11)
            idx = idx + Int32(nt)
        cute.arch.sync_threads()
        self._scan_desc_2048(sH, sWS, sCnt, tidx, w, lane, rem1)
        b2 = sCnt[2]
        above2 = sCnt[3]
        cnt2 = sH[b2]
        rem2 = rem1 - above2

        # Collect mid11 > b2 (and mid11 == b2 if exact fit!)
        if cnt2 == rem2:
            idx = tidx
            while idx < ac:
                mid11 = _shr_u32(sCK[idx], Int32(10)) & Int32(2047)
                if mid11 >= b2:
                    ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                    if ps < K_TOPK:
                        sSel[ps] = sCI[idx]
                idx = idx + Int32(nt)
            cute.arch.sync_threads()
        else:
            idx = tidx
            while idx < ac:
                mid11 = _shr_u32(sCK[idx], Int32(10)) & Int32(2047)
                if mid11 > b2:
                    ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                    if ps < K_TOPK:
                        sSel[ps] = sCI[idx]
                idx = idx + Int32(nt)
            cute.arch.sync_threads()

            # Pass 3: 10-bit low10 = ukey & 1023 (only for mid11 == b2)
            for j in cutlass.range_constexpr(1024 // nt):
                sH[tidx + nt * j] = Int32(0)
            cute.arch.sync_threads()
            idx = tidx
            while idx < ac:
                kv = sCK[idx]
                if (_shr_u32(kv, Int32(10)) & Int32(2047)) == b2:
                    self._hist_add(sH_ptr, kv & Int32(1023))
                idx = idx + Int32(nt)
            cute.arch.sync_threads()
            self._scan_desc_1024(sH, sWS, sCnt, tidx, w, lane, rem2)
            b3 = sCnt[2]
            above3 = sCnt[3]
            cnt3 = sH[b3]
            rem3 = rem2 - above3
            k_star = (b1 << Int32(21)) | (b2 << Int32(10)) | b3

            if cnt3 == rem3:
                idx = tidx
                while idx < ac:
                    kv = sCK[idx]
                    if ((_shr_u32(kv, Int32(10)) & Int32(2047)) == b2) & ((kv & Int32(1023)) >= b3):
                        ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                        if ps < K_TOPK:
                            sSel[ps] = sCI[idx]
                    idx = idx + Int32(nt)
                cute.arch.sync_threads()
            else:
                # Append strictly-above low10 > b3 inside mid11 == b2
                idx = tidx
                while idx < ac:
                    kv = sCK[idx]
                    if ((_shr_u32(kv, Int32(10)) & Int32(2047)) == b2) & ((kv & Int32(1023)) > b3):
                        ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                        if ps < K_TOPK:
                            sSel[ps] = sCI[idx]
                    idx = idx + Int32(nt)
                cute.arch.sync_threads()

                # Exact TopKTieBreak.SMALL: pick `rem3` SMALLEST indices with sCK[idx] == k_star
                # 3-pass ascending 8-bit radix on sCI (covers indices up to 16,777,215 = 134M tokens)
                b_pref = Int32(0)
                b_need = rem3
                for p in cutlass.range_constexpr(3):
                    shift: cutlass.Constexpr = 16 - 8 * p
                    pmask: cutlass.Constexpr = 0 if p == 0 else (-65536 if p == 1 else -256)
                    if tidx < Int32(256):
                        sH[tidx] = Int32(0)
                    cute.arch.sync_threads()
                    idx = tidx
                    while idx < ac:
                        if sCK[idx] == k_star:
                            ci = sCI[idx]
                            if (ci & Int32(pmask)) == b_pref:
                                cute.arch.atomic_add(
                                    sH_ptr + ((ci >> Int32(shift)) & Int32(255)),
                                    Int32(1),
                                    scope="cta",
                                )
                        idx = idx + Int32(nt)
                    cute.arch.sync_threads()
                    if w == Int32(0):
                        chosen, below_chosen = self._scan_asc_256_w0(sH, lane, b_need)
                        if lane == Int32(0):
                            sCnt[2] = chosen
                            sCnt[3] = below_chosen
                    cute.arch.sync_threads()
                    b_pref = b_pref | (sCnt[2] << Int32(shift))
                    b_need = b_need - sCnt[3]
                b_star = b_pref
                idx = tidx
                while idx < ac:
                    if (sCK[idx] == k_star) & (sCI[idx] <= b_star):
                        ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                        if ps < K_TOPK:
                            sSel[ps] = sCI[idx]
                    idx = idx + Int32(nt)
                cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        scores_base: Int64,
        pos_ptr: cute.Pointer,
        out_sel_base: Int64,
        out_ids_base: Int64,
        num_rows: Int32,
        num_tokens: Int32,
        num_columns: Int32,
        scores_stride: Int32,
        sel_stride_g: Int32,
        sel_stride_t: Int32,
        ids_stride: Int32,
    ):
        cap: cutlass.Constexpr = self.cand_cap
        nt: cutlass.Constexpr = self.num_threads
        nw: cutlass.Constexpr = nt // 32
        chunk_elems: cutlass.Constexpr = nt * 4
        chunk_shift: cutlass.Constexpr = 10 if nt == 256 else (11 if nt == 512 else 12)
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        w = tidx >> 5
        lane = tidx & 31
        mask_below = (Int32(1) << lane) - Int32(1)

        g = row // num_tokens
        t = row - g * num_tokens

        mPos = cute.make_tensor(pos_ptr, cute.make_layout((1 << 30,)))
        pos = Int32(mPos[t])
        n_vis = pos // Int32(REGION_SIZE)
        if n_vis > num_columns:
            n_vis = num_columns
        if n_vis < Int32(0):
            n_vis = Int32(0)

        row_sel_bytes = out_sel_base + (
            Int64(g) * Int64(sel_stride_g) + Int64(t) * Int64(sel_stride_t)
        ) * Int64(4)
        row_ids_bytes = out_ids_base + Int64(row) * Int64(ids_stride) * Int64(4)

        # Write current-region tail (columns 0..7) immediately in thread 0 if enabled
        if cutlass.const_expr(self.write_tail):
            if tidx == Int32(0):
                base_tok = (pos // Int32(REGION_SIZE)) * Int32(REGION_SIZE)
                t0 = base_tok if base_tok <= pos else Int32(-1)
                t1 = base_tok + Int32(1) if (base_tok + Int32(1)) <= pos else Int32(-1)
                t2 = base_tok + Int32(2) if (base_tok + Int32(2)) <= pos else Int32(-1)
                t3 = base_tok + Int32(3) if (base_tok + Int32(3)) <= pos else Int32(-1)
                t4 = base_tok + Int32(4) if (base_tok + Int32(4)) <= pos else Int32(-1)
                t5 = base_tok + Int32(5) if (base_tok + Int32(5)) <= pos else Int32(-1)
                t6 = base_tok + Int32(6) if (base_tok + Int32(6)) <= pos else Int32(-1)
                t7 = base_tok + Int32(7) if (base_tok + Int32(7)) <= pos else Int32(-1)
                if (row_sel_bytes & Int64(15)) == Int64(0):
                    _stg_v4_i32(row_sel_bytes, t0, t1, t2, t3)
                    _stg_v4_i32(row_sel_bytes + Int64(16), t4, t5, t6, t7)
                else:
                    _stg_i32(row_sel_bytes, t0)
                    _stg_i32(row_sel_bytes + Int64(4), t1)
                    _stg_i32(row_sel_bytes + Int64(8), t2)
                    _stg_i32(row_sel_bytes + Int64(12), t3)
                    _stg_i32(row_sel_bytes + Int64(16), t4)
                    _stg_i32(row_sel_bytes + Int64(20), t5)
                    _stg_i32(row_sel_bytes + Int64(24), t6)
                    _stg_i32(row_sel_bytes + Int64(28), t7)

        # Allocate shared storage once at kernel entry (CuTe DSL SMEM requirement)
        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sCK = cute.make_tensor(storage.cand_key.data_ptr(), cute.make_layout((cap,)))
        sCI = cute.make_tensor(storage.cand_idx.data_ptr(), cute.make_layout((cap,)))
        sSel = cute.make_tensor(storage.sel.data_ptr(), cute.make_layout((K_TOPK,)))
        sH_ptr = storage.hist.data_ptr()
        sH = cute.make_tensor(sH_ptr, cute.make_layout((HIST_BINS,)))
        sWS = cute.make_tensor(storage.wsums.data_ptr(), cute.make_layout((nw,)))
        sCnt_ptr = storage.cnts.data_ptr()
        sCnt = cute.make_tensor(sCnt_ptr, cute.make_layout((16,)))

        # ----------------------------------------------------------------------
        # Tier 0: n_vis <= 512 -> ZERO score reads, trivial ascending 0..n_vis-1
        # ----------------------------------------------------------------------
        if n_vis <= Int32(K_TOPK):
            if cutlass.const_expr(self.write_ids):
                if cutlass.const_expr(nt <= K_TOPK):
                    for j in cutlass.range_constexpr(K_TOPK // nt):
                        c = tidx + nt * j
                        v = c if c < n_vis else Int32(-1)
                        _stg_i32(row_ids_bytes + Int64(c) * Int64(4), v)
                else:
                    if tidx < Int32(K_TOPK):
                        v = tidx if tidx < n_vis else Int32(-1)
                        _stg_i32(row_ids_bytes + Int64(tidx) * Int64(4), v)
            if cutlass.const_expr(self.write_sel):
                sel_aligned = (row_sel_bytes & Int64(15)) == Int64(0)
                for j in cutlass.range_constexpr(1024 // nt):
                    vec_id = tidx + nt * j  # 0..1023
                    reg = vec_id >> 1
                    half = (vec_id & 1) << 2
                    b = reg * Int32(REGION_SIZE) + half
                    v0 = b if reg < n_vis else Int32(-1)
                    v1 = b + Int32(1) if reg < n_vis else Int32(-1)
                    v2 = b + Int32(2) if reg < n_vis else Int32(-1)
                    v3 = b + Int32(3) if reg < n_vis else Int32(-1)
                    dst = row_sel_bytes + Int64(REGION_SIZE + vec_id * 4) * Int64(4)
                    if sel_aligned:
                        _stg_v4_i32(dst, v0, v1, v2, v3)
                    else:
                        _stg_i32(dst, v0)
                        _stg_i32(dst + Int64(4), v1)
                        _stg_i32(dst + Int64(8), v2)
                        _stg_i32(dst + Int64(12), v3)
        else:
            if tidx < Int32(16):
                sCnt[tidx] = Int32(0)
            for j in cutlass.range_constexpr(HIST_BINS // nt):
                sH[tidx + nt * j] = Int32(0)
            cute.arch.sync_threads()

            row_sc_bytes = scores_base + Int64(row) * Int64(scores_stride) * Int64(4)
            sc_aligned = (row_sc_bytes & Int64(15)) == Int64(0)

            # ------------------------------------------------------------------
            # Tier 1: 512 < n_vis <= 2048 (NT==256) -> SINGLE global read into 8 regs/thr!
            # ------------------------------------------------------------------
            if cutlass.const_expr(nt == 256) and n_vis <= Int32(2048):
                i0 = tidx * Int32(4)
                i1 = Int32(1024) + tidx * Int32(4)
                k0 = Int32(0)
                k1 = Int32(0)
                k2 = Int32(0)
                k3 = Int32(0)
                k4 = Int32(0)
                k5 = Int32(0)
                k6 = Int32(0)
                k7 = Int32(0)

                if sc_aligned & (i0 + Int32(3) < n_vis):
                    v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(i0) * Int64(4))
                    k0 = _f32_to_ukey(v0)
                    k1 = _f32_to_ukey(v1)
                    k2 = _f32_to_ukey(v2)
                    k3 = _f32_to_ukey(v3)
                    self._hist_add(sH_ptr, _shr_u32(k0, Int32(21)))
                    self._hist_add(sH_ptr, _shr_u32(k1, Int32(21)))
                    self._hist_add(sH_ptr, _shr_u32(k2, Int32(21)))
                    self._hist_add(sH_ptr, _shr_u32(k3, Int32(21)))
                else:
                    if i0 < n_vis:
                        k0 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i0) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k0, Int32(21)))
                    if i0 + Int32(1) < n_vis:
                        k1 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i0 + Int32(1)) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k1, Int32(21)))
                    if i0 + Int32(2) < n_vis:
                        k2 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i0 + Int32(2)) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k2, Int32(21)))
                    if i0 + Int32(3) < n_vis:
                        k3 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i0 + Int32(3)) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k3, Int32(21)))

                if sc_aligned & (i1 + Int32(3) < n_vis):
                    v4, v5, v6, v7 = _ldg_v4_f32(row_sc_bytes + Int64(i1) * Int64(4))
                    k4 = _f32_to_ukey(v4)
                    k5 = _f32_to_ukey(v5)
                    k6 = _f32_to_ukey(v6)
                    k7 = _f32_to_ukey(v7)
                    self._hist_add(sH_ptr, _shr_u32(k4, Int32(21)))
                    self._hist_add(sH_ptr, _shr_u32(k5, Int32(21)))
                    self._hist_add(sH_ptr, _shr_u32(k6, Int32(21)))
                    self._hist_add(sH_ptr, _shr_u32(k7, Int32(21)))
                else:
                    if i1 < n_vis:
                        k4 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i1) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k4, Int32(21)))
                    if i1 + Int32(1) < n_vis:
                        k5 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i1 + Int32(1)) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k5, Int32(21)))
                    if i1 + Int32(2) < n_vis:
                        k6 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i1 + Int32(2)) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k6, Int32(21)))
                    if i1 + Int32(3) < n_vis:
                        k7 = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(i1 + Int32(3)) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(k7, Int32(21)))

                cute.arch.sync_threads()
                self._scan_desc_2048(sH, sWS, sCnt, tidx, w, lane, Int32(K_TOPK))
                b1 = sCnt[2]
                above1 = sCnt[3]
                cnt1 = sH[b1]
                rem1 = Int32(K_TOPK) - above1
                b1_sel = b1 - Int32(1) if cnt1 == rem1 else b1

                for rk, ridx in (
                    (k0, i0),
                    (k1, i0 + Int32(1)),
                    (k2, i0 + Int32(2)),
                    (k3, i0 + Int32(3)),
                    (k4, i1),
                    (k5, i1 + Int32(1)),
                    (k6, i1 + Int32(2)),
                    (k7, i1 + Int32(3)),
                ):
                    if ridx < n_vis:
                        t11 = _shr_u32(rk, Int32(21))
                        if t11 > b1_sel:
                            ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                            if ps < K_TOPK:
                                sSel[ps] = ridx
                        elif t11 == b1:
                            cs = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if cs < cap:
                                sCK[cs] = rk
                                sCI[cs] = ridx
                cute.arch.sync_threads()
                if cnt1 != rem1:
                    ac = sCnt[0]
                    self._finish_smem_cands(
                        sCK, sCI, sSel, sH, sH_ptr, sWS, sCnt, sCnt_ptr, tidx, w, lane, ac, rem1, b1
                    )

            # ------------------------------------------------------------------
            # Tier 2: n_vis > 2048 (or NT > 256) -> 2-pass streaming (with exact overflow)
            # ------------------------------------------------------------------
            else:
                n_vis4 = n_vis & ~Int32(3)
                if sc_aligned:
                    if tidx < (n_vis - n_vis4):
                        b = n_vis4 + tidx
                        kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(b) * Int64(4)))
                        cute.arch.atomic_add(
                            sH_ptr + _shr_u32(kv, Int32(21)), Int32(1), scope="cta"
                        )
                    n_chunks = (n_vis4 + Int32(chunk_elems - 1)) >> Int32(chunk_shift)
                    ch = Int32(0)
                    while ch + Int32(1) < n_chunks:
                        b0 = ch * Int32(chunk_elems) + tidx * Int32(4)
                        b1_i = b0 + Int32(chunk_elems)
                        v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                        has1 = b1_i < n_vis4
                        u0 = Float32(0.0)
                        u1 = Float32(0.0)
                        u2 = Float32(0.0)
                        u3 = Float32(0.0)
                        if has1:
                            u0, u1, u2, u3 = _ldg_v4_f32(row_sc_bytes + Int64(b1_i) * Int64(4))
                        self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v0), Int32(21)))
                        self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v1), Int32(21)))
                        self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v2), Int32(21)))
                        self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v3), Int32(21)))
                        if has1:
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(u0), Int32(21)))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(u1), Int32(21)))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(u2), Int32(21)))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(u3), Int32(21)))
                        ch = ch + Int32(2)
                    if ch < n_chunks:
                        b0 = ch * Int32(chunk_elems) + tidx * Int32(4)
                        if b0 < n_vis4:
                            v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v0), Int32(21)))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v1), Int32(21)))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v2), Int32(21)))
                            self._hist_add(sH_ptr, _shr_u32(_f32_to_ukey(v3), Int32(21)))
                else:
                    idx = tidx
                    while idx < n_vis:
                        kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                        self._hist_add(sH_ptr, _shr_u32(kv, Int32(21)))
                        idx = idx + Int32(nt)

                cute.arch.sync_threads()
                self._scan_desc_2048(sH, sWS, sCnt, tidx, w, lane, Int32(K_TOPK))
                b1 = sCnt[2]
                above1 = sCnt[3]
                cnt1 = sH[b1]
                rem1 = Int32(K_TOPK) - above1
                # All warps must read sH[b1] before the overflow branch clears sH.
                cute.arch.sync_threads()

                if cnt1 <= Int32(cap):
                    b1_sel = b1 - Int32(1) if cnt1 == rem1 else b1
                    if sc_aligned:
                        if tidx < (n_vis - n_vis4):
                            b = n_vis4 + tidx
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(b) * Int64(4)))
                            t11 = _shr_u32(kv, Int32(21))
                            if t11 > b1_sel:
                                ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                                if ps < K_TOPK:
                                    sSel[ps] = b
                            elif t11 == b1:
                                cs = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                                if cs < cap:
                                    sCK[cs] = kv
                                    sCI[cs] = b
                        n_chunks = (n_vis4 + Int32(chunk_elems - 1)) >> Int32(chunk_shift)
                        ch = Int32(0)
                        while ch < n_chunks:
                            b0 = ch * Int32(chunk_elems) + tidx * Int32(4)
                            if b0 < n_vis4:
                                v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                                for fv, off in ((v0, 0), (v1, 1), (v2, 2), (v3, 3)):
                                    kv = _f32_to_ukey(fv)
                                    t11 = _shr_u32(kv, Int32(21))
                                    if t11 > b1_sel:
                                        ps = cute.arch.atomic_add(
                                            sCnt_ptr + 4, Int32(1), scope="cta"
                                        )
                                        if ps < K_TOPK:
                                            sSel[ps] = b0 + Int32(off)
                                    elif t11 == b1:
                                        cs = cute.arch.atomic_add(
                                            sCnt_ptr + 0, Int32(1), scope="cta"
                                        )
                                        if cs < cap:
                                            sCK[cs] = kv
                                            sCI[cs] = b0 + Int32(off)
                            ch = ch + Int32(1)
                    else:
                        idx = tidx
                        while idx < n_vis:
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                            t11 = _shr_u32(kv, Int32(21))
                            if t11 > b1_sel:
                                ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                                if ps < K_TOPK:
                                    sSel[ps] = idx
                            elif t11 == b1:
                                cs = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                                if cs < cap:
                                    sCK[cs] = kv
                                    sCI[cs] = idx
                            idx = idx + Int32(nt)
                    cute.arch.sync_threads()
                    if cnt1 != rem1:
                        ac = sCnt[0]
                        self._finish_smem_cands(
                            sCK,
                            sCI,
                            sSel,
                            sH,
                            sH_ptr,
                            sWS,
                            sCnt,
                            sCnt_ptr,
                            tidx,
                            w,
                            lane,
                            ac,
                            rem1,
                            b1,
                        )
                else:
                    # Overflow fallback (cnt1 > cap, e.g., massive exact-zero plateau)
                    for j in cutlass.range_constexpr(HIST_BINS // nt):
                        sH[tidx + nt * j] = Int32(0)
                    cute.arch.sync_threads()
                    if sc_aligned:
                        if tidx < (n_vis - n_vis4):
                            kv = _f32_to_ukey(
                                _ldg_f32(row_sc_bytes + Int64(n_vis4 + tidx) * Int64(4))
                            )
                            if _shr_u32(kv, Int32(21)) == b1:
                                self._hist_add(sH_ptr, _shr_u32(kv, Int32(10)) & Int32(2047))
                        n_chunks = (n_vis4 + Int32(chunk_elems - 1)) >> Int32(chunk_shift)
                        ch = Int32(0)
                        while ch < n_chunks:
                            b0 = ch * Int32(chunk_elems) + tidx * Int32(4)
                            if b0 < n_vis4:
                                v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                                for fv in (v0, v1, v2, v3):
                                    kv = _f32_to_ukey(fv)
                                    if _shr_u32(kv, Int32(21)) == b1:
                                        self._hist_add(
                                            sH_ptr, _shr_u32(kv, Int32(10)) & Int32(2047)
                                        )
                            ch = ch + Int32(1)
                    else:
                        idx = tidx
                        while idx < n_vis:
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                            if _shr_u32(kv, Int32(21)) == b1:
                                self._hist_add(sH_ptr, _shr_u32(kv, Int32(10)) & Int32(2047))
                            idx = idx + Int32(nt)
                    cute.arch.sync_threads()
                    self._scan_desc_2048(sH, sWS, sCnt, tidx, w, lane, rem1)
                    b2 = sCnt[2]
                    above2 = sCnt[3]
                    rem2 = rem1 - above2

                    for j in cutlass.range_constexpr(1024 // nt):
                        sH[tidx + nt * j] = Int32(0)
                    cute.arch.sync_threads()
                    top22 = (b1 << Int32(11)) | b2
                    if sc_aligned:
                        if tidx < (n_vis - n_vis4):
                            kv = _f32_to_ukey(
                                _ldg_f32(row_sc_bytes + Int64(n_vis4 + tidx) * Int64(4))
                            )
                            if _shr_u32(kv, Int32(10)) == top22:
                                self._hist_add(sH_ptr, kv & Int32(1023))
                        n_chunks = (n_vis4 + Int32(chunk_elems - 1)) >> Int32(chunk_shift)
                        ch = Int32(0)
                        while ch < n_chunks:
                            b0 = ch * Int32(chunk_elems) + tidx * Int32(4)
                            if b0 < n_vis4:
                                v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                                for fv in (v0, v1, v2, v3):
                                    kv = _f32_to_ukey(fv)
                                    if _shr_u32(kv, Int32(10)) == top22:
                                        self._hist_add(sH_ptr, kv & Int32(1023))
                            ch = ch + Int32(1)
                    else:
                        idx = tidx
                        while idx < n_vis:
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                            if _shr_u32(kv, Int32(10)) == top22:
                                self._hist_add(sH_ptr, kv & Int32(1023))
                            idx = idx + Int32(nt)
                    cute.arch.sync_threads()
                    self._scan_desc_1024(sH, sWS, sCnt, tidx, w, lane, rem2)
                    b3 = sCnt[2]
                    k_star = (b1 << Int32(21)) | (b2 << Int32(10)) | b3

                    if sc_aligned:
                        if tidx < (n_vis - n_vis4):
                            b = n_vis4 + tidx
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(b) * Int64(4)))
                            if _ugt_u32(kv, k_star) != Int32(0):
                                ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                                if ps < K_TOPK:
                                    sSel[ps] = b
                        n_chunks = (n_vis4 + Int32(chunk_elems - 1)) >> Int32(chunk_shift)
                        ch = Int32(0)
                        while ch < n_chunks:
                            b0 = ch * Int32(chunk_elems) + tidx * Int32(4)
                            if b0 < n_vis4:
                                v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                                for fv, off in ((v0, 0), (v1, 1), (v2, 2), (v3, 3)):
                                    kv = _f32_to_ukey(fv)
                                    if _ugt_u32(kv, k_star) != Int32(0):
                                        ps = cute.arch.atomic_add(
                                            sCnt_ptr + 4, Int32(1), scope="cta"
                                        )
                                        if ps < K_TOPK:
                                            sSel[ps] = b0 + Int32(off)
                            ch = ch + Int32(1)
                    else:
                        idx = tidx
                        while idx < n_vis:
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                            if _ugt_u32(kv, k_star) != Int32(0):
                                ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                                if ps < K_TOPK:
                                    sSel[ps] = idx
                            idx = idx + Int32(nt)
                    cute.arch.sync_threads()

                    out_pos = sCnt[4]
                    ch_base = Int32(0)
                    while (out_pos < Int32(K_TOPK)) & (ch_base < n_vis):
                        idx = ch_base + tidx
                        ok = cutlass.Boolean(False)
                        if idx < n_vis:
                            kv = _f32_to_ukey(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                            ok = cutlass.Boolean(kv == k_star)
                        bal = cute.arch.vote_ballot_sync(ok)
                        if lane == Int32(0):
                            sWS[w] = cute.arch.popc(bal)
                        cute.arch.sync_threads()
                        woff = Int32(0)
                        tot = Int32(0)
                        for ww in cutlass.range_constexpr(nw):
                            if ww < w:
                                woff = woff + sWS[ww]
                            tot = tot + sWS[ww]
                        if ok:
                            ps = out_pos + woff + cute.arch.popc(bal & mask_below)
                            if ps < Int32(K_TOPK):
                                sSel[ps] = idx
                        out_pos = out_pos + tot
                        ch_base = ch_base + Int32(nt)
                        cute.arch.sync_threads()

            # ------------------------------------------------------------------
            # Optional 512-element ascending bitonic sort
            # ------------------------------------------------------------------
            if cutlass.const_expr(self.sort_topk):
                for stage in cutlass.range_constexpr(9):
                    k_len: cutlass.Constexpr = 1 << (stage + 1)
                    for sub in cutlass.range_constexpr(max(0, stage - 5)):
                        j_step: cutlass.Constexpr = 1 << (stage - sub)
                        if tidx < Int32(256):
                            lo_i = ((tidx // j_step) * (2 * j_step)) + (tidx % j_step)
                            hi_i = lo_i + j_step
                            asc = (lo_i & k_len) == Int32(0)
                            a = sSel[lo_i]
                            b = sSel[hi_i]
                            swap = (a > b) if asc else (a < b)
                            if swap:
                                sSel[lo_i] = b
                                sSel[hi_i] = a
                        cute.arch.sync_threads()

                    # The remaining partners all fit in one warp. Each lane owns
                    # two IDs separated by 32 entries and exchanges smaller strides
                    # with the lane at the corresponding XOR distance.
                    if tidx < Int32(256):
                        i = (tidx >> 5) * 64 + lane
                        a = sSel[i]
                        b = sSel[i + 32]
                        asc = (i & k_len) == Int32(0)
                        if cutlass.const_expr(stage >= 5):
                            lo = cutlass.min(a, b)
                            hi = cutlass.max(a, b)
                            a = Int32(cutlass.select_(asc, lo, hi))
                            b = Int32(cutlass.select_(asc, hi, lo))
                        for inner in cutlass.range_constexpr(min(stage, 4) + 1):
                            dist: cutlass.Constexpr = 1 << (min(stage, 4) - inner)
                            x = cute.arch.shuffle_sync_bfly(a, dist)
                            y = cute.arch.shuffle_sync_bfly(b, dist)
                            lower = (lane & dist) == Int32(0)
                            take_min = lower == asc
                            other_min = lower == (((i + 32) & k_len) == Int32(0))
                            a = Int32(
                                cutlass.select_(take_min, cutlass.min(a, x), cutlass.max(a, x))
                            )
                            b = Int32(
                                cutlass.select_(other_min, cutlass.min(b, y), cutlass.max(b, y))
                            )
                        sSel[i] = a
                        sSel[i + 32] = b
                    if cutlass.const_expr(stage >= 5):
                        cute.arch.sync_threads()
                    else:
                        cute.arch.sync_warp()

            # ------------------------------------------------------------------
            # Write Output IDs and/or Coalesced 8x Expanded Token Positions
            # ------------------------------------------------------------------
            if cutlass.const_expr(self.write_ids):
                if cutlass.const_expr(nt <= K_TOPK):
                    for j in cutlass.range_constexpr(K_TOPK // nt):
                        c = tidx + nt * j
                        _stg_i32(row_ids_bytes + Int64(c) * Int64(4), sSel[c])
                else:
                    if tidx < Int32(K_TOPK):
                        _stg_i32(row_ids_bytes + Int64(tidx) * Int64(4), sSel[tidx])

            if cutlass.const_expr(self.write_sel):
                sel_aligned = (row_sel_bytes & Int64(15)) == Int64(0)
                for j in cutlass.range_constexpr(1024 // nt):
                    vec_id = tidx + nt * j
                    reg = sSel[vec_id >> 1]
                    half = (vec_id & 1) << 2
                    b = reg * Int32(REGION_SIZE) + half
                    dst = row_sel_bytes + Int64(REGION_SIZE + vec_id * 4) * Int64(4)
                    if sel_aligned:
                        _stg_v4_i32(dst, b, b + Int32(1), b + Int32(2), b + Int32(3))
                    else:
                        _stg_i32(dst, b)
                        _stg_i32(dst + Int64(4), b + Int32(1))
                        _stg_i32(dst + Int64(8), b + Int32(2))
                        _stg_i32(dst + Int64(12), b + Int32(3))


Step5TopkExpandKernel.kernel.set_name_prefix(
    Step5TopkExpandKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ==============================================================================
# Compilation Cache & Public Python Wrappers
# ==============================================================================

_COMPILED_TOPK: dict = {}
_POS_TYPES = {torch.int32: Int32, torch.int64: Int64}
_DUMMY_I32: dict[int, torch.Tensor] = {}


def _get_dummy(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    t = _DUMMY_I32.get(idx)
    if t is None:
        t = torch.empty(4, dtype=torch.int32, device=device)
        _DUMMY_I32[idx] = t
    return t


def _compile_topk(
    scores_sample: torch.Tensor,
    pos_dtype,
    sort_topk: bool,
    write_sel: bool,
    write_tail: bool,
    write_ids: bool,
    num_threads: int = 256,
    cand_cap: int = SMEM_CAND_CAP,
):
    key = (
        pos_dtype,
        bool(sort_topk),
        bool(write_sel),
        bool(write_tail),
        bool(write_ids),
        int(num_threads),
        int(cand_cap),
    )
    fn = _COMPILED_TOPK.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        fn = _COMPILED_TOPK[key] = cute.compile(
            Step5TopkExpandKernel(
                sort_topk=sort_topk,
                write_sel=write_sel,
                write_tail=write_tail,
                write_ids=write_ids,
                cand_cap=cand_cap,
                num_threads=num_threads,
            ),
            from_dlpack(scores_sample, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            make_ptr(_POS_TYPES[pos_dtype], 16 * 1024, gm, assumed_align=4),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return fn


def _select_cta_config(num_rows: int, num_columns: int) -> tuple[int, int]:
    """Static shape-only CTA config (100% CUDA Graph safe):
    - Low-batch long-context decode (`num_rows <= 256, num_columns >= 8192`): 1024 thr, cap=4096.
    - High-occupancy prefill & standard decode: 256 thr, cap=2048 (26 KB SMEM -> 8 CTAs/SM).
    """
    if num_rows <= 256 and num_columns >= 8192:
        return 1024, 4096
    return 256, SMEM_CAND_CAP


def step5_topk_expand_cute(
    scores: torch.Tensor,
    positions: torch.Tensor,
    out_sel: torch.Tensor,
    num_groups: int,
    *,
    deterministic: bool = True,
    write_tail: bool = True,
    out_ids: torch.Tensor | None = None,
    region_ids: bool = False,
) -> torch.Tensor:
    """Fused SM103 Top-512 (tie_break=SMALL) + 8x Region Expand + Tail -> `out_sel [G, T, 4104]`.

    With `region_ids=True`, columns 8..519 hold unordered region IDs for the rowtile planner.
    Columns `>= positions[t] // 8` in `scores` are NEVER read (compatible with `fill_oob=False`).
    """
    assert scores.ndim == 2 and scores.dtype == torch.float32 and scores.stride(1) == 1
    assert (
        positions.ndim == 1
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
    )
    num_rows, num_columns = scores.shape
    num_tokens = positions.shape[0]
    assert num_rows == num_groups * num_tokens
    if num_rows == 0:
        return out_sel
    if region_ids:
        # The rowtile planner ORs IDs into a bitmap and enumerates the union in
        # ascending order. Preserve the cutoff and tie break, omit sorting and expansion.
        assert num_groups == 1 and write_tail and out_ids is None
        out_ids = out_sel[0, :, REGION_SIZE:]
    width = REGION_SIZE + K_TOPK if region_ids else SEL_WIDTH
    assert out_sel.shape == (num_groups, num_tokens, width) and out_sel.dtype == torch.int32
    assert out_sel.stride(2) == 1

    write_ids = out_ids is not None
    if write_ids:
        assert (
            out_ids.shape == (num_rows, K_TOPK)
            and out_ids.dtype == torch.int32
            and out_ids.stride(1) == 1
        )
        ids_tensor = out_ids
        ids_stride = out_ids.stride(0)
    else:
        ids_tensor = _get_dummy(scores.device)
        ids_stride = K_TOPK

    nt, cap = _select_cta_config(num_rows, num_columns)
    # A 256K-token context exposes 32K regions including its current tail.
    # Use more lanes to stream long rows without changing the low-batch CTA.
    if region_ids and num_rows > 256 and num_columns >= 32768 - 1:
        nt = 512
    fn = _compile_topk(
        scores,
        positions.dtype,
        sort_topk=deterministic and not region_ids,
        write_sel=not region_ids,
        write_tail=write_tail,
        write_ids=write_ids,
        num_threads=nt,
        cand_cap=cap,
    )
    fn(
        scores,
        positions.data_ptr(),
        out_sel.data_ptr(),
        ids_tensor.data_ptr(),
        num_rows,
        num_tokens,
        num_columns,
        scores.stride(0),
        out_sel.stride(0),
        out_sel.stride(1),
        ids_stride,
    )
    return out_sel


def step5_topk_ids_only_cute(
    scores: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    *,
    deterministic: bool = True,
    out_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Standalone Top-512 IDs `[G * T, 512]` int32 (direct drop-in comparison vs FlashInfer)."""
    num_rows, num_columns = scores.shape
    num_tokens = positions.shape[0]
    assert num_rows == num_groups * num_tokens
    if out_ids is None:
        out_ids = torch.empty((num_rows, K_TOPK), dtype=torch.int32, device=scores.device)
    if num_rows == 0:
        return out_ids
    dummy = _get_dummy(scores.device)
    nt, cap = _select_cta_config(num_rows, num_columns)
    fn = _compile_topk(scores, positions.dtype, deterministic, False, False, True, nt, cap)
    fn(
        scores,
        positions.data_ptr(),
        dummy.data_ptr(),
        out_ids.data_ptr(),
        num_rows,
        num_tokens,
        num_columns,
        scores.stride(0),
        SEL_WIDTH,
        SEL_WIDTH,
        out_ids.stride(0),
    )
    return out_ids


# ==============================================================================
# End-to-End L2-Tiled CSA Score + Top-K + Region Expand Pipeline (Decode & Prefill)
# ==============================================================================


def step5_csa_score_topk_expand_decode(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    num_columns: int,
    *,
    scores_buf: torch.Tensor,
    out_sel: torch.Tensor,
    deterministic: bool = True,
    write_tail: bool = True,
    group_verify: bool = False,
) -> torch.Tensor:
    """Decode pipeline: hybrid CuTe/Triton CSA index scores (`fill_oob=False`) -> `step5_topk_expand_cute`.

    2 GPU kernels total, zero dynamic allocations, 100% CUDA-Graph safe, O(actual_kv_len) work!
    """
    from .csa_index_scores_fused import triton_csa_index_scores
    from .step5_csa_index_scores_cute import cute_csa_index_scores, should_use_cute_csa_index_scores

    if should_use_cute_csa_index_scores(
        q,
        weights,
        summary_cache,
        block_table,
        request_indices,
        positions,
        num_groups,
        num_columns,
        is_prefill=False,
    ):
        cute_csa_index_scores(
            q,
            weights,
            summary_cache,
            block_table,
            request_indices,
            positions,
            num_groups=num_groups,
            region_size=REGION_SIZE,
            num_columns=num_columns,
            out=scores_buf,
            fill_oob=False,
            force_mode="decode",
            group_verify=group_verify,
        )
    else:
        triton_csa_index_scores(
            q,
            weights,
            summary_cache,
            block_table,
            request_indices,
            positions,
            num_groups=num_groups,
            region_size=REGION_SIZE,
            num_columns=num_columns,
            out=scores_buf,
            fill_oob=False,
        )
    return step5_topk_expand_cute(
        scores_buf,
        positions,
        out_sel,
        num_groups=num_groups,
        deterministic=deterministic,
        write_tail=write_tail,
    )


def _pick_sm_snapped_tile_t(
    num_rows: int, num_groups: int, stride_cols: int, budget_mb: float, sm_count: int
) -> int:
    max_b = int(budget_mb * 1024 * 1024)
    bytes_per_tok = max(1, num_groups * stride_cols * 4)
    max_tt = min(num_rows, max(64, ((max_b // bytes_per_tok) // 64) * 64))
    if max_tt >= num_rows:
        return num_rows
    best_tt = max(64, (max_tt // 128) * 128)
    max_nrt = max_tt // 64
    cands: set[int] = set()
    for d in (1, 2, 4, 8):
        if sm_count % d == 0:
            unit = sm_count // d
            for k in range(1, 32):
                if (k * unit) % num_groups == 0:
                    nrt = (k * unit) // num_groups
                    if 1 <= nrt <= max_nrt:
                        cands.add(nrt)
    for nrt in sorted(cands, reverse=True):
        if nrt >= 0.55 * max_nrt:
            return nrt * 64
    return best_tt


def step5_csa_score_topk_expand_prefill(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    num_columns: int,
    *,
    out_sel: torch.Tensor,
    deterministic: bool = True,
    write_tail: bool = True,
    tile_l2_mb: float = 512.0,
    use_tiling: bool = True,
    region_ids: bool = False,
    keys_buf: torch.Tensor | None = None,
    scores_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prefill pipeline (shared 1-row table): 1x BF16 summary gather -> L2-row-tiled Score + TopK-Expand.

    Query-row tiles limit score scratch to a budget in MiB. For single-group rowtile
    prefill, `region_ids=True` skips the final sort and expansion of selected regions.
    """
    import triton

    from .csa_index_scores_fused import (
        _GATHER_LAUNCH,
        _PREFILL_LAUNCH,
        _csa_index_scores_prefill_contig_kernel,
        _gather_summaries_kernel,
    )
    from .step5_csa_index_scores_cute import cute_csa_index_scores, should_use_cute_csa_index_scores

    num_rows = q.shape[0]
    heads_per_group = q.shape[1] // num_groups
    dim = q.shape[2]
    regions_per_page = summary_cache.shape[1]
    assert q.dtype == summary_cache.dtype == torch.bfloat16

    if num_rows == 0 or num_columns == 0:
        if write_tail and num_rows > 0:
            base = (positions // REGION_SIZE) * REGION_SIZE
            offs = torch.arange(REGION_SIZE, device=positions.device, dtype=positions.dtype)
            tail = torch.where(
                base[:, None] + offs[None, :] <= positions[:, None],
                base[:, None] + offs[None, :],
                -1,
            )
            out_sel[:, :, :REGION_SIZE].copy_(tail.to(torch.int32).unsqueeze(0))
        out_sel[:, :, REGION_SIZE:].fill_(-1)
        return out_sel

    if region_ids and num_columns <= K_TOPK:
        # All visible regions fit. Tier 0 needs only the score layout and never loads a value.
        scores = torch.empty((num_rows, num_columns), dtype=torch.float32, device=q.device)
        return step5_topk_expand_cute(
            scores,
            positions,
            out_sel,
            num_groups,
            deterministic=deterministic,
            write_tail=write_tail,
            region_ids=True,
        )

    use_cute_prefill = should_use_cute_csa_index_scores(
        q,
        weights,
        summary_cache,
        block_table,
        request_indices,
        positions,
        num_groups,
        num_columns,
        is_prefill=True,
    )

    # PAD32 row stride guarantees 16B alignment for CSA TMA stores and Top-K 128-bit LDG even for odd num_columns
    stride_cols = ((num_columns + 31) // 32) * 32
    tile_gran = 128 if use_cute_prefill else 64
    if use_tiling and tile_l2_mb > 0:
        if use_cute_prefill:
            sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
            tile_t = _pick_sm_snapped_tile_t(
                num_rows, num_groups, stride_cols, tile_l2_mb, sm_count
            )
        else:
            max_bytes = int(tile_l2_mb * 1024 * 1024)
            bytes_per_tok = max(1, num_groups * stride_cols * 4)
            tile_t = max(256, ((max_bytes // bytes_per_tok) // tile_gran) * tile_gran)
            tile_t = min(num_rows, tile_t)
    else:
        tile_t = num_rows

    if (
        scores_buf is None
        or scores_buf.shape[0] < num_groups * tile_t
        or scores_buf.shape[1] < stride_cols
        or (scores_buf.stride(0) % 4 != 0)
    ):
        scores_tile = torch.empty(
            (num_groups * tile_t, stride_cols), dtype=torch.float32, device=q.device
        )[:, :num_columns]
    else:
        scores_tile = scores_buf[: num_groups * tile_t, :num_columns]

    if use_cute_prefill:
        # Blackwell BF16 tcgen05 reads paged summary_cache directly (no gather kernel!)
        for t0 in range(0, num_rows, tile_t):
            t1 = min(num_rows, t0 + tile_t)
            cur_t = t1 - t0
            cur_scores = scores_tile[: num_groups * cur_t]
            ac_hint = min(num_columns, max(128, num_columns - (num_rows - t1) // REGION_SIZE))
            cute_csa_index_scores(
                q[t0:t1],
                weights[t0:t1],
                summary_cache,
                block_table,
                request_indices[t0:t1],
                positions[t0:t1],
                num_groups=num_groups,
                region_size=REGION_SIZE,
                num_columns=num_columns,
                fill_oob=False,
                out=cur_scores,
                force_mode="prefill",
                active_cols_hint=ac_hint,
            )
            step5_topk_expand_cute(
                cur_scores,
                positions[t0:t1],
                out_sel[:, t0:t1, :],
                num_groups=num_groups,
                deterministic=deterministic,
                write_tail=write_tail,
                region_ids=region_ids,
            )
        return out_sel

    # Gather shared-table summaries ONCE into contiguous [num_columns, 256] BF16
    if keys_buf is None or keys_buf.shape[0] < num_columns or keys_buf.dtype != torch.bfloat16:
        keys = torch.empty((num_columns, dim), dtype=torch.bfloat16, device=q.device)
    else:
        keys = keys_buf[:num_columns]
    _gather_summaries_kernel[(triton.cdiv(num_columns, 64),)](
        summary_cache,
        block_table,
        keys,
        num_columns,
        block_table.shape[1],
        summary_cache.stride(0),
        summary_cache.stride(1),
        REGIONS_PER_PAGE=regions_per_page,
        DIM=dim,
        BLOCK_C=64,
        **_GATHER_LAUNCH,
    )

    block_m, block_n = 32, 64
    for t0 in range(0, num_rows, tile_t):
        t1 = min(num_rows, t0 + tile_t)
        cur_t = t1 - t0
        cur_scores = scores_tile[: num_groups * cur_t]

        m_tiles = triton.cdiv(cur_t, block_m)
        n_tiles = triton.cdiv(num_columns, block_n)
        base_ctas = m_tiles * num_groups
        n_splits = 2 if n_tiles >= 4 else 1
        while base_ctas * n_splits < 304 and n_splits * 2 <= n_tiles:
            n_splits *= 2
        n_splits = min(n_splits, max(1, n_tiles))

        _csa_index_scores_prefill_contig_kernel[(m_tiles, n_splits, num_groups)](
            q[t0:t1],
            weights[t0:t1],
            keys,
            positions[t0:t1],
            cur_scores,
            cur_t,
            num_columns,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            weights.stride(1),
            cur_scores.stride(0),
            NUM_GROUPS=num_groups,
            HEADS_PER_GROUP=heads_per_group,
            DIM=dim,
            REGION_SIZE=REGION_SIZE,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            N_SPLITS=n_splits,
            FILL_OOB=False,
            **_PREFILL_LAUNCH,
        )
        step5_topk_expand_cute(
            cur_scores,
            positions[t0:t1],
            out_sel[:, t0:t1, :],
            num_groups=num_groups,
            deterministic=deterministic,
            write_tail=write_tail,
            region_ids=region_ids,
        )
    return out_sel
