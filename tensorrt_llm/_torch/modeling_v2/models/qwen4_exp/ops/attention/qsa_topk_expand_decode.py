# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA's block top-k and its expansion to token indices, one launch per batch of rows.

A CuTe DSL kernel, an in-tree callable. One CTA per row holds four consecutive scores a
thread and narrows to the k-th largest by radix passes over the scores' bit patterns
(shared-memory histograms of 11 bits), starting below the bits every visible score
shares. It stops as soon as the bin holding the threshold has at most `CAP` keys and
ranks those exactly by pairwise comparison (ties to the higher block, the canonical
selection's rule). Every selected block is then placed in block order by one block-wide
scan, and expanded to token indices with the causal tail, as the expansion entry does.

Scores are a sum of ReLUs times a positive scale, so non-negative: their fp32 bit
patterns, read as int32, order like their values (a negative zero is taken as zero, a
NaN ranks above everything).

A call of at least `WARP_MIN_ROWS` rows over a table of at most `WARP_MAX_WIDTH` columns
takes `_TopkExpandWarpKernel`, one warp a row: the row's keys stay in registers, the
threshold is found by a bitwise search with warp sums, and no CTA-wide barrier is needed.
The selection is the same, bit for bit.

A table wider than one CTA's four keys a thread (`MAX_WIDTH`, e.g. the 65536 columns of a
262144-token `max_seq_len`) takes `_TopkExpandWideKernel`, still one CTA a row and one
launch: the row's window is staged in shared memory, a bound every top-k key clears is
read off the lanes' maxima, the keys above it are compacted in block order, and the same
selection runs over that short list (or over the window, slab by slab, when the list
cannot hold them). A context chunk's rows (`context=True`, past `CONTEXT_MIN_ROWS`) run
that kernel as smaller CTAs without the window cache and with the bound read off all lanes at
once (`CONTEXT_THREADS`, `CONTEXT_CTAS`): thousands of one-CTA rows are bound by how many CTAs
an SM runs, not by one row's latency.
"""

from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_expand_block_indices import (
    qsa_expand_block_indices as _expand,
)

#: Consecutive scores a thread holds (one 16-byte load).
KPT = 4
#: Score columns a row may have: `KPT` a thread, at most 1024 threads a CTA.
MAX_WIDTH = KPT * 1024
#: CTAs an SM the register allocation is held to. At the 2592-wide score table a row is 672
#: threads, which the per-subpartition register file holds once an SM at the compiler's own
#: 48 registers a thread; at three (32 a thread) rows overlap each other's barriers and
#: shared-memory round trips.
MIN_BLOCKS = 3
#: Radix passes at most (11 bits each; 31 magnitude bits).
_PASSES = 3
_HIST = 2048
_I32_MAX = 0x7FFFFFFF
#: At most this many keys in the threshold's bin are ranked pairwise instead of
#: narrowed by another pass.
CAP = 128
#: Threads that own the 2048 bins of a scan, four each.
_SCAN_THREADS = _HIST // 4
#: Consecutive threads that rank one candidate of the threshold's bin, each over every
#: `_RANK_LANES`-th candidate (`_SCAN_THREADS` threads cover `CAP` candidates).
_RANK_LANES = _SCAN_THREADS // CAP

#: Tables wider than `MAX_WIDTH` take the wide kernel: one CTA a row (1024 threads by
#: default) walks its visible window in slabs of `KPT` columns a thread.
_WIDE_THREADS = 1024
#: The widest table the wide kernel serves (the row count times the row stride stays an
#: Int32 product for 8192 rows).
MAX_WIDE_WIDTH = 1 << 17
#: Shared memory of an SM on sm_100/sm_103 (228 KiB), the most one CTA may hold (227 KiB),
#: and what the driver reserves a CTA (1 KiB).
_SMEM_SM = 233472
_SMEM_LIMIT = 232448
_SMEM_RESERVED = 1024
#: The wide kernel's fixed shared state in 4-byte words: the histogram, the candidates,
#: three sets of warp totals, the scan's double-buffered warp totals and the state words;
#: and the alignment padding of its allocations.
_WIDE_FIXED_WORDS = _HIST + 2 * CAP + 3 * 32 + 64 + 16
_WIDE_PAD = 10 * 128
#: The wide kernel for a context chunk's rows (`context=True` with more than `CONTEXT_MIN_ROWS`
#: rows): `CONTEXT_THREADS`-thread CTAs, `CONTEXT_CTAS` an SM, no window cache, the prefilter's
#: bound from all lanes (`_TopkExpandWideKernel(lane_bound=True)`). The same selection as the
#: decode launch, bit for bit. GB300, 16384 context rows over 65568 columns: 22.6 -> 19.3 ms
#: for a 12-layer step's scoring and selection, about 0.2 us a row; on real score tables 11.1
#: -> 8.1 ms for the selection alone. At or below `CONTEXT_MIN_ROWS` rows the decode launch.
CONTEXT_THREADS = 640
CONTEXT_CTAS = 3
CONTEXT_MIN_ROWS = 256

#: Rows at and above which a call over a table of at most `WARP_MAX_WIDTH` columns takes the
#: warp kernel (`_TopkExpandWarpKernel`); below it the CTA-a-row kernel's shorter per-row
#: latency wins. Set for index scores, which rarely tie at the threshold: on tie-heavy
#: scores the warp kernel can be slower.
WARP_MIN_ROWS = 1536
#: Rows (warps) a CTA of the warp kernel.
WARP_ROWS_PER_CTA = 8
#: The widest table the warp kernel takes (a lane holds four keys of each 128-column chunk
#: in registers); on wider tables it can lose to the CTA-a-row kernel.
WARP_MAX_WIDTH = 3168
#: The largest block budget k the warp kernel takes: each warp keeps its k selected blocks in
#: shared memory, and 8 warps at this k stay within the 48 KiB launch default.
WARP_MAX_BLOCK_TOPK = 1024


def _threads(width: int) -> int:
    return max(_SCAN_THREADS, -(-width // (KPT * 32)) * 32)


class _TopkExpandKernel:
    def __init__(self, *, width, key_stride, block_topk, compress, token_topk, pdl):
        self.width, self.key_stride, self.k, self.cr, self.token_topk, self.pdl = (
            width,
            key_stride,
            block_topk,
            compress,
            token_topk,
            pdl,
        )
        self.final = token_topk + compress - 1
        self.threads = _threads(width)
        self.warps = self.threads // 32
        self.flag_words = -(-width // 32)

    @cute.jit
    def __call__(
        self,
        keys_t: cute.Tensor,
        end_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        len_ptr: cute.Pointer,
        topk_ptr: cute.Pointer,
        sel_ptr: cute.Pointer,
        order_ptr: cute.Pointer,
        rows: cutlass.Int32,
        stream,
    ):
        # The keys arrive as a tensor, as the TVM-FFI entry takes its stream from a GPU
        # tensor; their layout is rebuilt with the static width and row stride the 16-byte
        # loads need. The row count is the call's. `order_ptr` is the wide kernel's (unread).
        mKeys = cute.make_tensor(
            keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1))
        )
        per_row = cute.make_layout((rows,), stride=(1,))
        mEnd = cute.make_tensor(end_ptr, per_row)
        mPos = cute.make_tensor(pos_ptr, per_row)
        mLen = cute.make_tensor(len_ptr, per_row)
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        mSel = cute.make_tensor(
            sel_ptr, cute.make_layout((rows, self.final), stride=(self.final, 1))
        )
        ld_keys = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT
        )
        self.kernel(mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys).launch(
            grid=[rows, 1, 1],
            block=[self.threads, 1, 1],
            smem=(_HIST + self.flag_words + 2 * CAP + 64 + 16) * 4 + 128,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=MIN_BLOCKS,
        )

    @cute.kernel
    def kernel(self, mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        k: cutlass.Constexpr = self.k
        cr: cutlass.Constexpr = self.cr
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((_HIST,), stride=(1,)), byte_alignment=16
        )
        flags = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((self.flag_words,), stride=(1,)), byte_alignment=16
        )
        cand_key = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=16
        )
        cand_idx = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=16
        )
        wa = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=16
        )
        wb = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=16
        )
        state = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((16,), stride=(1,)), byte_alignment=16
        )

        # 0. Shared state, before the wait (nothing global is read here).
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                hist[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-self.flag_words // nt)):
            if tidx + b * nt < self.flag_words:
                flags[tidx + b * nt] = cutlass.Int32(0)
        if tidx == 0:
            state[5] = cutlass.Int32(0)  # candidates compacted
        # The row's metadata, host-filled: read before the wait too.
        n = mEnd[row]
        seqlen = mLen[row]
        visible = cutlass.Int32(mPos[row]) + 1
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # 1. Four consecutive keys a thread (a column past the window is no candidate:
        # -1); the largest and smallest key in the window.
        e0 = tidx * KPT
        keys = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        keys.fill(-1)
        if e0 < self.width:
            cute.copy(ld_keys, cute.logical_divide(mKeys, (None, KPT))[row, (None, tidx)], keys)
        kmax = cutlass.Int32(-1)
        kmin = cutlass.Int32(_I32_MAX)
        for c in cutlass.range_constexpr(KPT):
            b = keys[c]
            if b < 0:  # -0.0 (or a negative): rank as zero
                b = cutlass.Int32(0)
            if e0 + c >= n:
                b = cutlass.Int32(-1)
            keys[c] = b
            kmax = cutlass.max(kmax, b)
            if b >= 0:
                kmin = cutlass.min(kmin, b)
        kmax = cute.arch.warp_reduction_max(kmax)
        kmin = cute.arch.warp_reduction(kmin, lambda x, y: cutlass.min(x, y))
        if lane == 0:
            wa[warp] = kmax
            wb[warp] = kmin
        cute.arch.sync_threads()
        gmax = cutlass.Int32(-1)
        gmin = cutlass.Int32(_I32_MAX)
        if lane < nw:
            gmax = wa[lane]
            gmin = wb[lane]
        gmax = cute.arch.warp_reduction_max(gmax)
        gmin = cute.arch.warp_reduction(gmin, lambda x, y: cutlass.min(x, y))

        # 2. Every key in the window shares the bits above the highest bit where the
        # largest and the smallest differ (`hb`); radix passes walk down from there, 11 bits
        # at a time, until the threshold's bin holds at most CAP keys or no bits are left.
        diff = gmax ^ gmin
        hb = cutlass.Int32(-1)
        if diff != 0:
            hb = 31 - cutlass.Int32(cute.arch.clz(diff))
        low = (cutlass.Int64(1) << cutlass.Int64(hb + 1)) - 1
        mask0 = cutlass.Int32(cutlass.Int64(_I32_MAX) & (cutlass.Int64(-1) ^ low))
        if tidx == 0:
            state[0] = gmax & mask0  # threshold prefix
            state[1] = mask0  # its mask
            state[2] = cutlass.Int32(k)  # still needed at the threshold
            state[3] = n  # keys in the threshold's bin
            state[4] = cutlass.Int32(1)  # narrowing done
            state[6] = cutlass.max(hb - 10, 0)  # the next pass's shift
            if n > k:
                if hb >= 0:
                    state[4] = cutlass.Int32(0)
        cute.arch.sync_threads()
        for _p in cutlass.range_constexpr(_PASSES):
            if state[4] == 0:
                prefix = state[0]
                mask = state[1]
                need = state[2]
                shift = state[6]
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        if (keys[c] & mask) == prefix:
                            digit = (keys[c] >> shift) & (_HIST - 1)
                            cute.arch.atomic_add(
                                hist.iterator + digit, cutlass.Int32(1), scope="cta"
                            )
                cute.arch.sync_threads()
                # Thread t < 512 owns bins 2047-4t .. 2044-4t, counted from the top; each is
                # cleared for the next pass once read.
                h = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Int32)
                h.fill(0)
                own = cutlass.Int32(0)
                if tidx < _SCAN_THREADS:
                    for j in cutlass.range_constexpr(4):
                        h[j] = hist[_HIST - 1 - 4 * tidx - j]
                        hist[_HIST - 1 - 4 * tidx - j] = cutlass.Int32(0)
                        own = own + h[j]
                incl = own
                for off in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(incl, offset=off)
                    if lane >= off:
                        incl = incl + up
                if lane == 31:
                    wa[warp] = incl
                cute.arch.sync_threads()
                above = cutlass.Int32(0)
                if lane < warp:
                    above = wa[lane]
                before = cute.arch.warp_reduction_sum(above) + incl - own  # keys in the bins above
                if tidx < _SCAN_THREADS:
                    if before < need:
                        if need <= before + own:
                            run = before
                            for j in cutlass.range_constexpr(4):
                                if run < need:
                                    if need <= run + h[j]:
                                        state[0] = prefix | ((_HIST - 1 - 4 * tidx - j) << shift)
                                        state[1] = mask | ((_HIST - 1) << shift)
                                        state[2] = need - run
                                        state[3] = h[j]
                                        state[4] = cutlass.Int32(
                                            cutlass.select_((h[j] <= CAP) | (shift == 0), 1, 0)
                                        )
                                        state[6] = cutlass.max(shift - 11, 0)
                                run = run + h[j]
                cute.arch.sync_threads()

        prefix = state[0]
        mask = state[1]
        need = state[2]
        at_thr = state[3]
        # 3. At most CAP keys in the threshold's bin: rank them exactly, ties to the
        # higher block, and flag the `need` best.
        if n > k:
            if at_thr <= CAP:
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        if (keys[c] & mask) == prefix:
                            slot = cute.arch.atomic_add(
                                state.iterator + 5, cutlass.Int32(1), scope="cta"
                            )
                            cand_key[slot] = keys[c]
                            cand_idx[slot] = e0 + c
                cute.arch.sync_threads()
                # Candidate `ci` is ranked by `_RANK_LANES` consecutive lanes, lane `sub`
                # counting the better ones among candidates sub, sub + _RANK_LANES, ...;
                # butterfly shuffles add the counts up.
                ci = tidx // _RANK_LANES
                sub = tidx % _RANK_LANES
                rank = cutlass.Int32(0)
                it = cutlass.Int32(0)
                if ci < at_thr:
                    kt = cand_key[ci]
                    it = cand_idx[ci]
                    for j in cutlass.range(sub, at_thr, _RANK_LANES, unroll=4):
                        kj = cand_key[j]
                        ij = cand_idx[j]
                        better = (kj > kt) | ((kj == kt) & (ij > it))
                        rank = rank + cutlass.Int32(cutlass.select_(better, 1, 0))
                for off in cutlass.range_constexpr(_RANK_LANES.bit_length() - 1):
                    rank = rank + cute.arch.shuffle_sync_bfly(rank, offset=1 << off)
                if ci < at_thr:
                    if sub == 0:
                        if rank < need:
                            cute.arch.atomic_or(
                                flags.iterator + (it >> 5),
                                cutlass.Int32(1) << (it & 31),
                                scope="cta",
                            )
                cute.arch.sync_threads()

        # 4. Block order: one scan of (selected, tied at the threshold) counts. A tied key
        # is left only when the passes ran out of bits with more than CAP keys tied; the
        # last `need` of those in block order are taken.
        take = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        tied = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        own = cutlass.Int32(0)
        for c in cutlass.range_constexpr(KPT):
            t_c = cutlass.Int32(0)
            q_c = cutlass.Int32(0)
            if keys[c] >= 0:
                if n <= k:
                    t_c = cutlass.Int32(1)
                else:
                    mk = keys[c] & mask
                    if mk > prefix:
                        t_c = cutlass.Int32(1)
                    if mk == prefix:
                        if at_thr > CAP:
                            q_c = cutlass.Int32(1)
                        else:
                            e = e0 + c
                            t_c = (flags[e >> 5] >> (e & 31)) & 1
            take[c] = t_c
            tied[c] = q_c
            own = own + t_c + (q_c << 16)
        incl = own
        for off in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync_up(incl, offset=off)
            if lane >= off:
                incl = incl + up
        if lane == 31:
            wb[warp] = incl
        cute.arch.sync_threads()
        above = cutlass.Int32(0)
        if lane < warp:
            above = wb[lane]
        pre = cute.arch.warp_reduction_sum(above) + incl - own
        taken_before = pre & 0xFFFF
        tied_before = pre >> 16
        # The tied keys left out, the lowest-index ones (none unless the threshold's bin
        # holds more keys than are still needed).
        skip = cutlass.max(at_thr - need, 0)
        for c in cutlass.range_constexpr(KPT):
            e = e0 + c
            sel = cutlass.Int32(0)
            pos = cutlass.Int32(0)
            if tied[c] == 1:
                if tied_before >= skip:
                    sel = cutlass.Int32(1)
                    pos = taken_before + tied_before - skip
                tied_before = tied_before + 1
            if take[c] == 1:
                sel = cutlass.Int32(1)
                pos = taken_before + cutlass.max(tied_before - skip, 0)
                taken_before = taken_before + 1
            if sel == 1:
                mTopk[row, pos] = e
                for j in cutlass.range_constexpr(cr):
                    tok = e * cr + j
                    val = cutlass.Int32(-1)
                    if tok < seqlen:
                        val = tok
                    mSel[row, pos * cr + j] = val

        # 5. Padding of the block list; the causal tail after the selected tokens, then -1.
        total = n
        if n > k:
            total = cutlass.Int32(k)
        for c in cutlass.range_constexpr(-(-k // nt)):
            s = tidx + c * nt
            if s < k:
                if s >= total:
                    mTopk[row, s] = cutlass.Int32(-1)
        tail_start = (visible // cr) * cr
        tail_count = visible - tail_start
        body = total * cr
        if body > self.token_topk:
            body = cutlass.Int32(self.token_topk)
        for c in cutlass.range_constexpr(-(-self.final // nt)):
            col = tidx + c * nt
            if col < self.final:
                if col >= body:
                    off = col - body
                    val = cutlass.Int32(-1)
                    if off < cr - 1:
                        if off < tail_count:
                            if tail_start + off < seqlen:
                                val = tail_start + off
                    mSel[row, col] = val


class _TopkExpandWarpKernel:
    """`_TopkExpandKernel`'s selection and expansion, one warp a row: the row's keys in
    registers (four consecutive a lane per 128-column chunk), the threshold by a bitwise
    binary search with warp sums (stopping once exactly k keys clear it), ties at the
    threshold to the higher block by a second search over block indices, the selected
    blocks compacted in block order into shared memory by per-chunk warp scans, and both
    outputs written by consecutive lanes on consecutive columns."""

    def __init__(self, *, width, key_stride, block_topk, compress, token_topk, pdl):
        self.width, self.key_stride, self.k, self.cr, self.token_topk, self.pdl = (
            width,
            key_stride,
            block_topk,
            compress,
            token_topk,
            pdl,
        )
        self.final = token_topk + compress - 1
        self.warps = WARP_ROWS_PER_CTA
        self.chunks = -(-width // (KPT * 32))
        self.kpl = self.chunks * KPT
        self.idx_bits = max(1, (width - 1).bit_length())

    @cute.jit
    def __call__(
        self,
        keys_t: cute.Tensor,
        end_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        len_ptr: cute.Pointer,
        topk_ptr: cute.Pointer,
        sel_ptr: cute.Pointer,
        order_ptr: cute.Pointer,
        rows: cutlass.Int32,
        stream,
    ):
        # As `_TopkExpandKernel.__call__`; `order_ptr` is the wide kernel's (unread).
        mKeys = cute.make_tensor(
            keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1))
        )
        per_row = cute.make_layout((rows,), stride=(1,))
        mEnd = cute.make_tensor(end_ptr, per_row)
        mPos = cute.make_tensor(pos_ptr, per_row)
        mLen = cute.make_tensor(len_ptr, per_row)
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        mSel = cute.make_tensor(
            sel_ptr, cute.make_layout((rows, self.final), stride=(self.final, 1))
        )
        ld_keys = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT
        )
        self.kernel(mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys, rows).launch(
            grid=[(rows + self.warps - 1) // self.warps, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=self.warps * self.k * 4 + 128,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _wsum(self, x):
        return cute.arch.warp_redux_sync(x, "add")

    @cute.kernel
    def kernel(
        self, mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys: cute.CopyAtom, rows: cutlass.Int32
    ):
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        k: cutlass.Constexpr = self.k
        cr: cutlass.Constexpr = self.cr
        nch: cutlass.Constexpr = self.chunks
        kpl: cutlass.Constexpr = self.kpl
        smem = cutlass.utils.SmemAllocator()
        # Each warp's selected blocks, in block order.
        order = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((self.warps, k), stride=(k, 1)), byte_alignment=16
        )

        row = bidx * self.warps + warp
        live = row < rows
        r = cutlass.select_(live, row, 0)
        # The row's metadata, host-filled: read before the wait.
        n = mEnd[r]
        seqlen = mLen[r]
        visible = cutlass.Int32(mPos[r]) + 1
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if live:
            # 1. Four consecutive keys a lane per chunk; a column past the window is no
            # candidate (-1), a negative key (-0.0) ranks as zero.
            keys = cute.make_rmem_tensor(cute.make_layout((kpl,), stride=(1,)), cutlass.Int32)
            keys.fill(-1)
            tmp = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
            kv = cute.logical_divide(mKeys, (None, KPT))
            for i in cutlass.range_constexpr(nch):
                if (i * 32 + lane) * KPT < self.width:
                    cute.copy(ld_keys, kv[r, (None, i * 32 + lane)], tmp)
                    for c in cutlass.range_constexpr(KPT):
                        keys[i * KPT + c] = tmp[c]
            for i in cutlass.range_constexpr(nch):
                for c in cutlass.range_constexpr(KPT):
                    b = keys[i * KPT + c]
                    if b < 0:
                        b = cutlass.Int32(0)
                    if (i * 32 + lane) * KPT + c >= n:
                        b = cutlass.Int32(-1)
                    keys[i * KPT + c] = b

            total = n
            if n > k:
                total = cutlass.Int32(k)
            # 2. The threshold: the largest `thr` with at least k keys at or above it, bit by
            # bit from the top. Exactly k keys at or above a candidate end the search with no
            # ties to break (`exact`).
            thr = cutlass.Int32(0)
            exact = cutlass.Int32(0)
            cut = cutlass.Int32(0)
            if n > k:
                for t in cutlass.range(31):
                    if exact == 0:
                        cand = thr | (cutlass.Int32(1) << (30 - t))
                        cnt = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(kpl):
                            cnt = cnt + cutlass.select_(keys[j] >= cand, 1, 0)
                        cnt = self._wsum(cnt)
                        if cnt >= k:
                            thr = cand
                            if cnt == k:
                                exact = cutlass.Int32(1)
                if exact == 0:
                    # `thr` is the k-th largest key: the keys above it all go in, then `need`
                    # of those equal to it, the highest blocks first (the largest `cut` with
                    # at least `need` ties at or above it).
                    gt = cutlass.Int32(0)
                    for j in cutlass.range_constexpr(kpl):
                        gt = gt + cutlass.select_(keys[j] > thr, 1, 0)
                    need = k - self._wsum(gt)
                    for t in cutlass.range(self.idx_bits):
                        cand = cut | (cutlass.Int32(1) << (self.idx_bits - 1 - t))
                        cnt = cutlass.Int32(0)
                        for i in cutlass.range_constexpr(nch):
                            for c in cutlass.range_constexpr(KPT):
                                col = (i * 32 + lane) * KPT + c
                                cnt = cnt + cutlass.select_(
                                    (keys[i * KPT + c] == thr) & (col >= cand), 1, 0
                                )
                        cnt = self._wsum(cnt)
                        if cnt >= need:
                            cut = cand

            # 3. Block order: per chunk, a warp scan of the lanes' selected counts places
            # each selected block.
            run = cutlass.Int32(0)
            pick = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
            for i in cutlass.range_constexpr(nch):
                own = cutlass.Int32(0)
                for c in cutlass.range_constexpr(KPT):
                    key = keys[i * KPT + c]
                    col = (i * 32 + lane) * KPT + c
                    s = cutlass.Int32(0)
                    if n <= k:
                        s = cutlass.select_(key >= 0, 1, 0)
                    else:
                        if exact == 1:
                            s = cutlass.select_(key >= thr, 1, 0)
                        else:
                            s = cutlass.select_((key > thr) | ((key == thr) & (col >= cut)), 1, 0)
                    pick[c] = s
                    own = own + s
                incl = own
                for off in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(incl, offset=off)
                    if lane >= off:
                        incl = incl + up
                p = run + incl - own
                for c in cutlass.range_constexpr(KPT):
                    if pick[c] == 1:
                        order[warp, p] = (i * 32 + lane) * KPT + c
                        p = p + 1
                run = run + cute.arch.shuffle_sync(incl, 31)
            cute.arch.sync_warp()

            # 4. The block list, then -1; its expansion, the causal tail after the selected
            # tokens, then -1.
            for c in cutlass.range_constexpr(-(-k // 32)):
                s = c * 32 + lane
                if s < k:
                    blk = cutlass.Int32(-1)
                    if s < total:
                        blk = order[warp, s]
                    mTopk[row, s] = blk
            tail_start = (visible // cr) * cr
            tail_count = visible - tail_start
            body = total * cr
            if body > self.token_topk:
                body = cutlass.Int32(self.token_topk)
            for c in cutlass.range_constexpr(-(-self.final // 32)):
                col = c * 32 + lane
                if col < self.final:
                    val = cutlass.Int32(-1)
                    if col < body:
                        tok = order[warp, col // cr] * cr + col % cr
                        if tok < seqlen:
                            val = tok
                    else:
                        off = col - body
                        if off < cr - 1:
                            if off < tail_count:
                                if tail_start + off < seqlen:
                                    val = tail_start + off
                    mSel[row, col] = val


_TopkExpandWarpKernel.kernel.set_name_prefix(
    _TopkExpandWarpKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _cache_slabs(width: int, threads: int, ctas: int) -> int:
    """Slabs of the wide kernel's window cache: as many of the table's as the shared memory
    left after the fixed state and the candidate list hold with `ctas` CTAs an SM (11 of
    4096 columns at one CTA of 1024 threads: a window of up to 45056 blocks, 180224 tokens,
    is read from global once)."""
    slab = KPT * threads
    per_cta = min(_SMEM_LIMIT, _SMEM_SM // ctas - _SMEM_RESERVED)
    room = per_cta - (_WIDE_FIXED_WORDS + 2 * slab) * 4 - _WIDE_PAD
    return max(0, min(-(-width // slab), room // (slab * 4)))


class _TopkExpandWideKernel:
    """`_TopkExpandKernel`'s selection over a table wider than one CTA's registers. The row's
    visible window (`row_ends`, not the table width) is walked in slabs, `KPT` consecutive
    keys a thread a slab; its first `cache_slabs` slabs are read from global once (cp.async
    into shared memory) and every walk reads them from there, a later slab from global (L2).

    Prefilter: every lane's largest key is a distinct key of the window, so with `per_warp`
    the `k / warps` rounded up, the smallest over the warps of the `per_warp`-th largest lane
    maximum of each warp (`lo`) has at least `k` keys at or above it. The `k`-th largest key,
    every key tied with it and everything above are among those, so the keys below `lo` are
    no candidates and the selection is unchanged. With `lane_bound` the bound is the radix bin
    of the `k`-th largest of all `threads >= k` lane maxima instead (two radix passes over one
    lane maximum a thread, `_bound_passes`): at least `k` keys reach that bin's prefix, so it is
    as valid, and on clustered real score tables it keeps far fewer candidates than the per-warp
    bound at fewer than 1024 threads, whose list would overflow into the whole-window walk.
    `window_cache=False` reads every slab from global (L2); the cache is sized for one decode
    row's latency.

    Two walks of the window: the lane maxima, then the candidates (keys at or above `lo`)
    compacted in block order into a shared list of up to `KPT` a thread (a window of ~21k
    relu-sum scores keeps about a thousand). The narrow kernel's radix passes, pairwise rank
    of the threshold's bin and block-order scan then run once over that list, `KPT`
    consecutive entries a thread. A window with more candidates than the list holds (a
    flat or degenerate row) takes the same steps over the whole window instead, slab by
    slab, the threshold bin's `need` best kept as a cut (the worst of them, key and block)
    and the block-order scan's counts carried from slab to slab."""

    def __init__(
        self,
        *,
        width,
        key_stride,
        block_topk,
        compress,
        token_topk,
        pdl,
        threads=_WIDE_THREADS,
        ctas=1,
        prefilter=True,
        order=False,
        window_cache=True,
        lane_bound=False,
        packed_quads=False,
        top4_bound=False,
    ):
        self.width, self.key_stride, self.k, self.cr, self.token_topk, self.pdl = (
            width,
            key_stride,
            block_topk,
            compress,
            token_topk,
            pdl,
        )
        assert threads % 32 == 0 and _SCAN_THREADS <= threads <= 1024, threads
        self.packed_quads = bool(packed_quads)
        self.final = (block_topk + 1) if self.packed_quads else (token_topk + compress - 1)
        self.threads = threads
        self.warps = threads // 32
        self.slab = KPT * threads
        self.ctas = ctas
        # `order`: CTA b takes row `row_order[b]` (longest window first), so the CTAs launched
        # last get the shortest windows. Every row's selection is the same.
        self.order = bool(order)
        self.cache_slabs = _cache_slabs(width, threads, ctas) if window_cache else 0
        self.per_warp = -(-block_topk // self.warps)
        self.prefilter = bool(prefilter) and self.per_warp <= 32
        # The bound from all lanes needs a lane maximum for each of the k keys it ranks.
        self.lane_bound = bool(lane_bound)
        self.top4_bound = bool(top4_bound) and self.lane_bound
        assert not self.lane_bound or (self.prefilter and threads >= block_topk), (
            threads,
            block_topk,
        )

    def smem_bytes(self) -> int:
        return (self.cache_slabs * self.slab + 2 * self.slab + _WIDE_FIXED_WORDS) * 4 + _WIDE_PAD

    @cute.jit
    def __call__(
        self,
        keys_t: cute.Tensor,
        end_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        len_ptr: cute.Pointer,
        topk_ptr: cute.Pointer,
        sel_ptr: cute.Pointer,
        order_ptr: cute.Pointer,
        rows: cutlass.Int32,
        stream,
    ):
        mKeys = cute.make_tensor(
            keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1))
        )
        per_row = cute.make_layout((rows,), stride=(1,))
        mEnd = cute.make_tensor(end_ptr, per_row)
        mPos = cute.make_tensor(pos_ptr, per_row)
        mLen = cute.make_tensor(len_ptr, per_row)
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        mSel = cute.make_tensor(
            sel_ptr, cute.make_layout((rows, self.final), stride=(self.final, 1))
        )
        mOrder = cute.make_tensor(order_ptr, per_row)
        ld_keys = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT
        )
        g2s = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Int32, num_bits_per_copy=32 * KPT)
        self.kernel(mKeys, mEnd, mPos, mLen, mTopk, mSel, mOrder, ld_keys, g2s).launch(
            grid=[rows, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=self.ctas,
        )

    @cute.jit
    def _slab(self, keys, gK, sK, row, s, tidx, n, lo, ld_keys: cute.CopyAtom):
        """Slab `s`'s `KPT` keys of thread `tidx` into `keys`: a negative (-0.0) as zero, -1
        past the window and below `lo`."""
        col4 = s * self.threads + tidx
        e0 = col4 * KPT
        if const_expr(self.cache_slabs > 0):
            if s < self.cache_slabs:
                cute.autovec_copy(sK[(None, col4)], keys)
            else:
                keys.fill(-1)
                if e0 < n:
                    cute.copy(ld_keys, gK[row, (None, col4)], keys)
        else:
            keys.fill(-1)
            if e0 < n:
                cute.copy(ld_keys, gK[row, (None, col4)], keys)
        for c in cutlass.range_constexpr(KPT):
            b = cutlass.max(keys[c], cutlass.Int32(0))
            if (b < lo) | (e0 + c >= n):
                b = cutlass.Int32(-1)
            keys[c] = b

    @cute.jit
    def _passes(self, keys, tidx, warp, lane, hist, wsum, state):
        """The narrow kernel's radix passes over `keys` (this thread's share; -1 is none):
        from the state's prefix, mask and shift, 11 bits a pass, until the threshold's bin
        holds at most CAP keys or no bits are left."""
        for _p in cutlass.range_constexpr(_PASSES):
            if state[4] == 0:
                prefix = state[0]
                mask = state[1]
                need = state[2]
                shift = state[6]
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        if (keys[c] & mask) == prefix:
                            digit = (keys[c] >> shift) & (_HIST - 1)
                            cute.arch.atomic_add(
                                hist.iterator + digit, cutlass.Int32(1), scope="cta"
                            )
                cute.arch.sync_threads()
                self._narrow(tidx, warp, lane, hist, wsum, state, prefix, mask, need, shift)

    @cute.jit
    def _narrow(self, tidx, warp, lane, hist, wsum, state, prefix, mask, need, shift):
        """One pass's histogram read (and cleared) from the top bin down: the bin holding
        the `need`-th key becomes the threshold's."""
        h = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Int32)
        h.fill(0)
        own = cutlass.Int32(0)
        if tidx < _SCAN_THREADS:
            for j in cutlass.range_constexpr(4):
                h[j] = hist[_HIST - 1 - 4 * tidx - j]
                hist[_HIST - 1 - 4 * tidx - j] = cutlass.Int32(0)
                own = own + h[j]
        incl = own
        for off in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync_up(incl, offset=off)
            if lane >= off:
                incl = incl + up
        if lane == 31:
            wsum[warp] = incl
        cute.arch.sync_threads()
        above = cutlass.Int32(0)
        if lane < warp:
            above = wsum[lane]
        before = cute.arch.warp_reduction_sum(above) + incl - own
        if tidx < _SCAN_THREADS:
            if before < need:
                if need <= before + own:
                    run = before
                    for j in cutlass.range_constexpr(4):
                        if run < need:
                            if need <= run + h[j]:
                                state[0] = prefix | ((_HIST - 1 - 4 * tidx - j) << shift)
                                state[1] = mask | ((_HIST - 1) << shift)
                                state[2] = need - run
                                state[3] = h[j]
                                state[4] = cutlass.Int32(
                                    cutlass.select_((h[j] <= CAP) | (shift == 0), 1, 0)
                                )
                                state[6] = cutlass.max(shift - 11, 0)
                        run = run + h[j]
        cute.arch.sync_threads()

    @cute.jit
    def _bound_passes(self, keys, tidx, warp, lane, hist, wsum, state):
        """`_passes` for the lane bound: two radix passes (22 bits below the largest key's
        highest bit) whatever the first pass's bin holds (`_bound_narrow`). `_passes` stops
        once the threshold's bin has at most CAP keys, which is right for ranking that bin
        pairwise but leaves a bound at the edge of an 11-bit bin: up to an eighth of an octave
        below the k-th lane maximum, which on real score tables lets several times more keys
        through."""
        for _p in cutlass.range_constexpr(2):
            if state[4] == 0:
                prefix = state[0]
                mask = state[1]
                need = state[2]
                shift = state[6]
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        if (keys[c] & mask) == prefix:
                            digit = (keys[c] >> shift) & (_HIST - 1)
                            cute.arch.atomic_add(
                                hist.iterator + digit, cutlass.Int32(1), scope="cta"
                            )
                cute.arch.sync_threads()
                self._bound_narrow(tidx, warp, lane, hist, wsum, state, prefix, mask, need, shift)

    @cute.jit
    def _bound_narrow(self, tidx, warp, lane, hist, wsum, state, prefix, mask, need, shift):
        """`_narrow` for the lane bound: the same histogram read (and cleared) from the top bin
        down, done only when no bits are left (not when the bin is small)."""
        h = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Int32)
        h.fill(0)
        own = cutlass.Int32(0)
        if tidx < _SCAN_THREADS:
            for j in cutlass.range_constexpr(4):
                h[j] = hist[_HIST - 1 - 4 * tidx - j]
                hist[_HIST - 1 - 4 * tidx - j] = cutlass.Int32(0)
                own = own + h[j]
        incl = own
        for off in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync_up(incl, offset=off)
            if lane >= off:
                incl = incl + up
        if lane == 31:
            wsum[warp] = incl
        cute.arch.sync_threads()
        above = cutlass.Int32(0)
        if lane < warp:
            above = wsum[lane]
        before = cute.arch.warp_reduction_sum(above) + incl - own
        if tidx < _SCAN_THREADS:
            if before < need:
                if need <= before + own:
                    run = before
                    for j in cutlass.range_constexpr(4):
                        if run < need:
                            if need <= run + h[j]:
                                state[0] = prefix | ((_HIST - 1 - 4 * tidx - j) << shift)
                                state[1] = mask | ((_HIST - 1) << shift)
                                state[2] = need - run
                                state[3] = h[j]
                                state[4] = cutlass.Int32(cutlass.select_(shift == 0, 1, 0))
                                state[6] = cutlass.max(shift - 11, 0)
                        run = run + h[j]
        cute.arch.sync_threads()

    @cute.jit
    def _cut(self, tidx, state, cand_key, cand_idx, at_thr, need):
        """The threshold bin's `at_thr` <= CAP keys (gathered into `cand_key`/`cand_idx`)
        ranked pairwise, ties to the higher block: the `need`-th best is the cut, kept in
        `state[7]` (key) and `state[8]` (block)."""
        ci = tidx // _RANK_LANES
        sub = tidx % _RANK_LANES
        rank = cutlass.Int32(0)
        kt = cutlass.Int32(0)
        it = cutlass.Int32(0)
        if ci < at_thr:
            kt = cand_key[ci]
            it = cand_idx[ci]
            for j in cutlass.range(sub, at_thr, _RANK_LANES, unroll=4):
                kj = cand_key[j]
                ij = cand_idx[j]
                better = (kj > kt) | ((kj == kt) & (ij > it))
                rank = rank + cutlass.Int32(cutlass.select_(better, 1, 0))
        for off in cutlass.range_constexpr(_RANK_LANES.bit_length() - 1):
            rank = rank + cute.arch.shuffle_sync_bfly(rank, offset=1 << off)
        if ci < at_thr:
            if sub == 0:
                if rank == need - 1:
                    state[7] = kt
                    state[8] = it
        cute.arch.sync_threads()

    @cute.jit
    def _mark(self, keys, idx, take, tied, everything, prefix, mask, at_thr, cut_key, cut_idx):
        """Each of this thread's keys taken (above the threshold's bin, or in it at or above
        the cut) or tied (in it, when the passes ran out of bits with more than CAP keys);
        `everything` takes every key. Returns the packed counts, taken + (tied << 16)."""
        own = cutlass.Int32(0)
        for c in cutlass.range_constexpr(KPT):
            t_c = cutlass.Int32(0)
            q_c = cutlass.Int32(0)
            if keys[c] >= 0:
                if everything:
                    t_c = cutlass.Int32(1)
                else:
                    mk = keys[c] & mask
                    if mk > prefix:
                        t_c = cutlass.Int32(1)
                    if mk == prefix:
                        if at_thr > CAP:
                            q_c = cutlass.Int32(1)
                        elif (keys[c] > cut_key) | ((keys[c] == cut_key) & (idx[c] >= cut_idx)):
                            t_c = cutlass.Int32(1)
            take[c] = t_c
            tied[c] = q_c
            own = own + t_c + (q_c << 16)
        return own

    @cute.jit
    def _emit(self, row, idx, take, tied, taken_before, tied_before, skip, seqlen, mTopk, mSel):
        """This thread's selected blocks at their block-order positions, and their tokens
        below the sequence length (-1 past it). `tied_before - skip` of the tied keys before
        these are taken (the lowest-index `skip` of the tie class are left)."""
        for c in cutlass.range_constexpr(KPT):
            e = idx[c]
            sel = cutlass.Int32(0)
            pos = cutlass.Int32(0)
            if tied[c] == 1:
                if tied_before >= skip:
                    sel = cutlass.Int32(1)
                    pos = taken_before + tied_before - skip
                tied_before = tied_before + 1
            if take[c] == 1:
                sel = cutlass.Int32(1)
                pos = taken_before + cutlass.max(tied_before - skip, 0)
                taken_before = taken_before + 1
            if sel == 1:
                mTopk[row, pos] = e
                if const_expr(self.packed_quads):
                    cnt = cutlass.min(cutlass.max(seqlen - e * 4, 0), 4)
                    mSel[row, pos] = (e << 4) | ((cutlass.Int32(1) << cnt) - 1)
                else:
                    for j in cutlass.range_constexpr(self.cr):
                        tok = e * self.cr + j
                        val = cutlass.Int32(-1)
                        if tok < seqlen:
                            val = tok
                        mSel[row, pos * self.cr + j] = val

    @cute.jit
    def _select_listed(
        self,
        ckey,
        cidx,
        keys,
        row,
        tidx,
        warp,
        lane,
        m,
        seqlen,
        hist,
        cand_key,
        cand_idx,
        wsum,
        state,
        mTopk,
        mSel,
    ):
        """The narrow kernel's selection over the candidate list: `KPT` consecutive entries
        a thread, so one block-wide scan puts them in block order."""
        idx = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        take = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        tied = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        cute.autovec_copy(ckey[(None, tidx)], keys)
        cute.autovec_copy(cidx[(None, tidx)], idx)
        for c in cutlass.range_constexpr(KPT):
            if tidx * KPT + c >= m:
                keys[c] = cutlass.Int32(-1)
        self._passes(keys, tidx, warp, lane, hist, wsum, state)
        prefix = state[0]
        mask = state[1]
        need = state[2]
        at_thr = state[3]
        if m > self.k:
            if at_thr <= CAP:
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        if (keys[c] & mask) == prefix:
                            slot = cute.arch.atomic_add(
                                state.iterator + 5, cutlass.Int32(1), scope="cta"
                            )
                            cand_key[slot] = keys[c]
                            cand_idx[slot] = idx[c]
                cute.arch.sync_threads()
                self._cut(tidx, state, cand_key, cand_idx, at_thr, need)
        skip = cutlass.max(at_thr - need, 0)
        own = self._mark(
            keys, idx, take, tied, m <= self.k, prefix, mask, at_thr, state[7], state[8]
        )
        incl = own
        for off in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync_up(incl, offset=off)
            if lane >= off:
                incl = incl + up
        if lane == 31:
            wsum[warp] = incl
        cute.arch.sync_threads()
        above = cutlass.Int32(0)
        if lane < warp:
            above = wsum[lane]
        pre = cute.arch.warp_reduction_sum(above) + incl - own
        self._emit(row, idx, take, tied, pre & 0xFFFF, pre >> 16, skip, seqlen, mTopk, mSel)

    @cute.jit
    def _select_window(
        self,
        keys,
        gK,
        sK,
        row,
        tidx,
        warp,
        lane,
        n,
        nslabs,
        lo,
        m,
        seqlen,
        hist,
        cand_key,
        cand_idx,
        wsum,
        wsc,
        state,
        mTopk,
        mSel,
        ld_keys: cute.CopyAtom,
    ):
        """The same selection when the list cannot hold every candidate: each step walks
        the window slab by slab, the block-order scan's counts carried from slab to slab (a
        slab's fit 16 bits each; the warp totals alternate between two halves of `wsc`)."""
        nt = self.threads
        nw = self.warps
        for _p in cutlass.range_constexpr(_PASSES):
            if state[4] == 0:
                prefix = state[0]
                mask = state[1]
                need = state[2]
                shift = state[6]
                for s in cutlass.range(nslabs):
                    self._slab(keys, gK, sK, row, s, tidx, n, lo, ld_keys)
                    for c in cutlass.range_constexpr(KPT):
                        if keys[c] >= 0:
                            if (keys[c] & mask) == prefix:
                                digit = (keys[c] >> shift) & (_HIST - 1)
                                cute.arch.atomic_add(
                                    hist.iterator + digit, cutlass.Int32(1), scope="cta"
                                )
                cute.arch.sync_threads()
                self._narrow(tidx, warp, lane, hist, wsum, state, prefix, mask, need, shift)
        prefix = state[0]
        mask = state[1]
        need = state[2]
        at_thr = state[3]
        if m > self.k:
            if at_thr <= CAP:
                for s in cutlass.range(nslabs):
                    self._slab(keys, gK, sK, row, s, tidx, n, lo, ld_keys)
                    e0 = (s * nt + tidx) * KPT
                    for c in cutlass.range_constexpr(KPT):
                        if keys[c] >= 0:
                            if (keys[c] & mask) == prefix:
                                slot = cute.arch.atomic_add(
                                    state.iterator + 5, cutlass.Int32(1), scope="cta"
                                )
                                cand_key[slot] = keys[c]
                                cand_idx[slot] = e0 + c
                cute.arch.sync_threads()
                self._cut(tidx, state, cand_key, cand_idx, at_thr, need)
        skip = cutlass.max(at_thr - need, 0)
        cut_key = state[7]
        cut_idx = state[8]
        idx = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        take = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        tied = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        carry_taken = cutlass.Int32(0)
        carry_tied = cutlass.Int32(0)
        for s in cutlass.range(nslabs):
            self._slab(keys, gK, sK, row, s, tidx, n, lo, ld_keys)
            e0 = (s * nt + tidx) * KPT
            for c in cutlass.range_constexpr(KPT):
                idx[c] = e0 + c
            own = self._mark(
                keys, idx, take, tied, m <= self.k, prefix, mask, at_thr, cut_key, cut_idx
            )
            incl = own
            for off in (1, 2, 4, 8, 16):
                up = cute.arch.shuffle_sync_up(incl, offset=off)
                if lane >= off:
                    incl = incl + up
            half = (s & 1) * 32
            if lane == 31:
                wsc[half + warp] = incl
            cute.arch.sync_threads()
            above = cutlass.Int32(0)
            if lane < warp:
                above = wsc[half + lane]
            pre = cute.arch.warp_reduction_sum(above) + incl - own
            slab_total = cutlass.Int32(0)
            if lane < nw:
                slab_total = wsc[half + lane]
            slab_total = cute.arch.warp_reduction_sum(slab_total)
            self._emit(
                row,
                idx,
                take,
                tied,
                carry_taken + (pre & 0xFFFF),
                carry_tied + (pre >> 16),
                skip,
                seqlen,
                mTopk,
                mSel,
            )
            carry_taken = carry_taken + (slab_total & 0xFFFF)
            carry_tied = carry_tied + (slab_total >> 16)

    @cute.kernel
    def kernel(
        self,
        mKeys,
        mEnd,
        mPos,
        mLen,
        mTopk,
        mSel,
        mOrder,
        ld_keys: cute.CopyAtom,
        g2s: cute.CopyAtom,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        slab: cutlass.Constexpr = self.slab
        k: cutlass.Constexpr = self.k
        cr: cutlass.Constexpr = self.cr
        smem = cutlass.utils.SmemAllocator()
        sK = None
        if const_expr(self.cache_slabs > 0):
            # `KPT` consecutive keys (mode 0) of each thread-slab column (mode 1).
            sK = smem.allocate_tensor(
                cutlass.Int32,
                cute.make_layout((KPT, self.cache_slabs * slab // KPT), stride=(1, KPT)),
                byte_alignment=128,
            )
        hist = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((_HIST,), stride=(1,)), byte_alignment=128
        )
        cand_key = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=128
        )
        cand_idx = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=128
        )
        wa = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128
        )
        wb = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128
        )
        wc = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128
        )
        wsc = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((64,), stride=(1,)), byte_alignment=128
        )
        state = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((16,), stride=(1,)), byte_alignment=128
        )
        # The candidates in block order: keys and blocks, `KPT` consecutive a thread.
        ckey = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((KPT, nt), stride=(1, KPT)), byte_alignment=128
        )
        cidx = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((KPT, nt), stride=(1, KPT)), byte_alignment=128
        )

        # 0. Shared state and the row's host-filled metadata, before the wait. Under `order`
        # the row is `row_order`'s, a device sort earlier in the step: read after the wait.
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                hist[tidx + b * nt] = cutlass.Int32(0)
        if tidx == 0:
            state[5] = cutlass.Int32(0)  # candidates compacted
        if const_expr(self.order):
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            row = mOrder[row]
        n = mEnd[row]
        seqlen = mLen[row]
        visible = cutlass.Int32(mPos[row]) + 1
        if const_expr(self.pdl and not self.order):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # 1. The window's first slabs into shared memory, every load in flight at once.
        gK = cute.logical_divide(mKeys, (None, KPT))
        nslabs = (n + (slab - 1)) // slab
        if const_expr(self.cache_slabs > 0):
            ncached = cutlass.min(nslabs, cutlass.Int32(self.cache_slabs))
            for s in cutlass.range(ncached):
                col4 = s * nt + tidx
                if col4 * KPT < n:
                    cute.copy(g2s, gK[row, (None, col4)], sK[(None, col4)])
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # 2. The window's largest key, and the prefilter's bound `lo`: each warp's
        # `per_warp`-th largest lane maximum (ranked by every lane against all 32, ties to
        # the lower lane, so exactly one lane holds each rank), then their minimum.
        keys = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        tmax = cutlass.Int32(-1)
        pos_cnt = cutlass.Int32(0)
        for s in cutlass.range(nslabs):
            self._slab(keys, gK, sK, row, s, tidx, n, cutlass.Int32(0), ld_keys)
            for c in cutlass.range_constexpr(KPT):
                v = keys[c]
                tmax = cutlass.max(tmax, v)
                if const_expr(self.top4_bound):
                    if v > 0:
                        pos_cnt = pos_cnt + 1
        kmax = cute.arch.warp_reduction_max(tmax)
        if lane == 0:
            wa[warp] = kmax
        if const_expr(self.top4_bound):
            wpos = cute.arch.warp_reduction_sum(pos_cnt)
            if lane == 0:
                wc[warp] = wpos
        if const_expr(self.prefilter and not self.lane_bound):
            ahead = cutlass.Int32(0)
            for i in cutlass.range_constexpr(32):
                v = cute.arch.shuffle_sync(tmax, offset=i)
                if (v > tmax) | ((v == tmax) & (lane > i)):
                    ahead = ahead + 1
            if ahead == self.per_warp - 1:
                wc[warp] = tmax
        cute.arch.sync_threads()
        gmax = cutlass.Int32(-1)
        if lane < nw:
            gmax = wa[lane]
        gmax = cute.arch.warp_reduction_max(gmax)
        total_pos = cutlass.Int32(k)
        if const_expr(self.top4_bound):
            tp_lane = cutlass.Int32(0)
            if lane < nw:
                tp_lane = wc[lane]
            total_pos = cute.arch.warp_reduction_sum(tp_lane)
        # Keys below `lo` are no candidates; all are when the window holds at most k.
        lo = cutlass.Int32(0)
        fast_done = cutlass.Int32(0)
        if const_expr(self.top4_bound):
            if n > k and total_pos < k:
                # Zero-radix exact fast path: take every positive key (> 0) and the last
                # `k - total_pos` zero keys (highest indices win ties), in block order!
                skip_z = n - k
                carry_p = cutlass.Int32(0)
                carry_z = cutlass.Int32(0)
                for s in cutlass.range(nslabs):
                    self._slab(keys, gK, sK, row, s, tidx, n, cutlass.Int32(0), ld_keys)
                    e0 = (s * nt + tidx) * KPT
                    cp = cutlass.Int32(0)
                    cz = cutlass.Int32(0)
                    for c in cutlass.range_constexpr(KPT):
                        if keys[c] > 0:
                            cp = cp + 1
                        elif keys[c] == 0:
                            cz = cz + 1
                    packed = cp + (cz << 16)
                    incl = packed
                    for off in (1, 2, 4, 8, 16):
                        up = cute.arch.shuffle_sync_up(incl, offset=off)
                        if lane >= off:
                            incl = incl + up
                    half = (s & 1) * 32
                    if lane == 31:
                        wsc[half + warp] = incl
                    cute.arch.sync_threads()
                    above = cutlass.Int32(0)
                    if lane < warp:
                        above = wsc[half + lane]
                    ab_sum = cute.arch.warp_reduction_sum(above)
                    before = ab_sum + incl - packed
                    slab_tot = cutlass.Int32(0)
                    if lane < nw:
                        slab_tot = wsc[half + lane]
                    slab_tot = cute.arch.warp_reduction_sum(slab_tot)
                    pb = carry_p + (before & 0xFFFF)
                    zb = carry_z + (before >> 16)
                    for c in cutlass.range_constexpr(KPT):
                        e = e0 + c
                        if keys[c] > 0:
                            out_p = pb + cutlass.max(zb - skip_z, 0)
                            mTopk[row, out_p] = e
                            if const_expr(self.packed_quads):
                                cnt_q = cutlass.min(cutlass.max(seqlen - e * 4, 0), 4)
                                mSel[row, out_p] = (e << 4) | ((cutlass.Int32(1) << cnt_q) - 1)
                            else:
                                for j in cutlass.range_constexpr(self.cr):
                                    tok = e * self.cr + j
                                    mSel[row, out_p * self.cr + j] = cutlass.Int32(
                                        cutlass.select_(tok < seqlen, tok, -1)
                                    )
                            pb = pb + 1
                        elif keys[c] == 0:
                            if zb >= skip_z:
                                out_p = pb + (zb - skip_z)
                                mTopk[row, out_p] = e
                                if const_expr(self.packed_quads):
                                    cnt_q = cutlass.min(cutlass.max(seqlen - e * 4, 0), 4)
                                    mSel[row, out_p] = (e << 4) | ((cutlass.Int32(1) << cnt_q) - 1)
                                else:
                                    for j in cutlass.range_constexpr(self.cr):
                                        tok = e * self.cr + j
                                        mSel[row, out_p * self.cr + j] = cutlass.Int32(
                                            cutlass.select_(tok < seqlen, tok, -1)
                                        )
                            zb = zb + 1
                    carry_p = carry_p + (slab_tot & 0xFFFF)
                    carry_z = carry_z + (slab_tot >> 16)
                fast_done = cutlass.Int32(1)
        if fast_done == 0:
            if const_expr(self.lane_bound):
                # The bound from ALL lanes. Every lane's largest key is a distinct key of the
                # window, and a window of more than one slab gives every lane a key, so the radix
                # bin of the k-th largest of the `nt >= k` lane maxima starts at a value (`lo`, the
                # bin's prefix) that at least k keys reach: the k-th largest key, every key tied
                # with it and everything above are at or above `lo`. A window of at most one slab
                # keeps `lo` 0: its keys all fit the list.
                k2 = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
                k2.fill(-1)
                k2[0] = tmax
                hb2 = cutlass.Int32(-1)
                if gmax > 0:
                    hb2 = 31 - cutlass.Int32(cute.arch.clz(gmax))
                low2 = (cutlass.Int64(1) << cutlass.Int64(hb2 + 1)) - 1
                mask2 = cutlass.Int32(cutlass.Int64(_I32_MAX) & (cutlass.Int64(-1) ^ low2))
                if tidx == 0:
                    state[0] = cutlass.Int32(0)  # the bound's prefix
                    state[1] = mask2  # its mask
                    state[2] = cutlass.Int32(k)  # the k-th largest lane maximum
                    state[3] = cutlass.Int32(nt)
                    state[4] = cutlass.Int32(1)  # narrowing done
                    state[6] = cutlass.max(hb2 - 10, 0)
                    if n > slab:
                        if hb2 >= 0:
                            state[4] = cutlass.Int32(0)
                cute.arch.sync_threads()
                self._bound_passes(k2, tidx, warp, lane, hist, wb, state)
                if n > slab:
                    lo = state[0]
                    if const_expr(self.top4_bound):
                        if total_pos >= k:
                            lo = cutlass.max(lo, cutlass.Int32(1))
            if const_expr(self.prefilter and not self.lane_bound):
                if n > k:
                    bound = cutlass.Int32(_I32_MAX)
                    if lane < nw:
                        bound = wc[lane]
                    bound = cute.arch.warp_reduction(bound, lambda x, y: cutlass.min(x, y))
                    lo = cutlass.max(bound, cutlass.Int32(0))

            # 3. The candidates, compacted in block order: a scan of each slab's counts (warp
            # totals alternating between two halves of `wsc`, one barrier a slab), carried
            # from slab to slab. `m` counts them all, kept or not.
            cflat_key = cute.make_tensor(ckey.iterator, cute.make_layout((KPT * nt,), stride=(1,)))
            cflat_idx = cute.make_tensor(cidx.iterator, cute.make_layout((KPT * nt,), stride=(1,)))
            carry = cutlass.Int32(0)
            for s in cutlass.range(nslabs):
                self._slab(keys, gK, sK, row, s, tidx, n, lo, ld_keys)
                e0 = (s * nt + tidx) * KPT
                cnt = cutlass.Int32(0)
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        cnt = cnt + 1
                incl = cnt
                for off in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(incl, offset=off)
                    if lane >= off:
                        incl = incl + up
                half = (s & 1) * 32
                if lane == 31:
                    wsc[half + warp] = incl
                cute.arch.sync_threads()
                above = cutlass.Int32(0)
                if lane < warp:
                    above = wsc[half + lane]
                pos = carry + cute.arch.warp_reduction_sum(above) + incl - cnt
                slab_total = cutlass.Int32(0)
                if lane < nw:
                    slab_total = wsc[half + lane]
                slab_total = cute.arch.warp_reduction_sum(slab_total)
                for c in cutlass.range_constexpr(KPT):
                    if keys[c] >= 0:
                        if pos < KPT * nt:
                            cflat_key[pos] = keys[c]
                            cflat_idx[pos] = e0 + c
                        pos = pos + 1
                carry = carry + slab_total
            m = carry
            cute.arch.sync_threads()

            # 4. The narrow kernel's selection over the list, or over the window when the list
            # cannot hold every candidate.
            diff = gmax ^ lo
            hb = cutlass.Int32(-1)
            if diff != 0:
                hb = 31 - cutlass.Int32(cute.arch.clz(diff))
            low = (cutlass.Int64(1) << cutlass.Int64(hb + 1)) - 1
            mask0 = cutlass.Int32(cutlass.Int64(_I32_MAX) & (cutlass.Int64(-1) ^ low))
            if tidx == 0:
                state[0] = gmax & mask0  # threshold prefix
                state[1] = mask0  # its mask
                state[2] = cutlass.Int32(k)  # still needed at the threshold
                state[3] = m  # keys in the threshold's bin
                state[4] = cutlass.Int32(1)  # narrowing done
                state[6] = cutlass.max(hb - 10, 0)  # the next pass's shift
                if m > k:
                    if hb >= 0:
                        state[4] = cutlass.Int32(0)
            cute.arch.sync_threads()
            if m <= KPT * nt:
                self._select_listed(
                    ckey,
                    cidx,
                    keys,
                    row,
                    tidx,
                    warp,
                    lane,
                    m,
                    seqlen,
                    hist,
                    cand_key,
                    cand_idx,
                    wb,
                    state,
                    mTopk,
                    mSel,
                )
            else:
                self._select_window(
                    keys,
                    gK,
                    sK,
                    row,
                    tidx,
                    warp,
                    lane,
                    n,
                    nslabs,
                    lo,
                    m,
                    seqlen,
                    hist,
                    cand_key,
                    cand_idx,
                    wa,
                    wsc,
                    state,
                    mTopk,
                    mSel,
                    ld_keys,
                )

        # 5. Padding of the block list; the causal tail after the selected tokens, then -1.
        total = n
        if n > k:
            total = cutlass.Int32(k)
        for c in cutlass.range_constexpr(-(-k // nt)):
            slot = tidx + c * nt
            if slot < k:
                if slot >= total:
                    mTopk[row, slot] = cutlass.Int32(-1)
        if const_expr(self.packed_quads):
            tail_gid = visible // 4
            tail_cnt = cutlass.max(cutlass.min(visible, seqlen) - tail_gid * 4, 0)
            for c in cutlass.range_constexpr(-(-self.final // nt)):
                slot = tidx + c * nt
                if slot < self.final:
                    if slot >= total:
                        desc = cutlass.Int32(0)
                        if slot == total:
                            if tail_cnt > 0:
                                desc = (tail_gid << 4) | ((cutlass.Int32(1) << tail_cnt) - 1)
                        mSel[row, slot] = desc
        else:
            tail_start = (visible // cr) * cr
            tail_count = visible - tail_start
            body = total * cr
            if body > self.token_topk:
                body = cutlass.Int32(self.token_topk)
            for c in cutlass.range_constexpr(-(-self.final // nt)):
                col = tidx + c * nt
                if col < self.final:
                    if col >= body:
                        off = col - body
                        val = cutlass.Int32(-1)
                        if off < cr - 1:
                            if off < tail_count:
                                if tail_start + off < seqlen:
                                    val = tail_start + off
                        mSel[row, col] = val


#: One compiled launch per score-table geometry, k, compress ratio, token budget, index
#: dtypes, PDL, warp or CTA-a-row kernel and wide-kernel configuration; the row count is a
#: runtime argument.
_COMPILED: dict = {}


#: SMs of each device, read once.
_SMS: dict = {}


def _sms(device) -> int:
    sms = _SMS.get(device.index)
    if sms is None:
        sms = _SMS[device.index] = torch.cuda.get_device_properties(device).multi_processor_count
    return sms


#: Row threshold for wide 768-thread top-k (default 192; set TRTLLM_QWEN4_EXP_TOPK_WIDE_256_CACHE=1 for 305).
_TOPK_WIDE768_MIN_ROWS = (
    305 if os.environ.get("TRTLLM_QWEN4_EXP_TOPK_WIDE_256_CACHE", "0") != "0" else 192
)
#: Opt-in top-4 bound refinement in decode top-k (default off; set =1 to enable).
_TOPK_TOP4_BOUND = os.environ.get("TRTLLM_QWEN4_EXP_TOPK_TOP4_BOUND", "0") != "0"


def _wide_config(
    rows: int, device, ordered: bool = False, context: bool = False, block_topk: int = 512
) -> tuple:
    """The wide kernel's `(threads, CTAs an SM, prefilter, order, context)` for a call of `rows`
    rows: one 1024-thread CTA an SM (the largest window cache) while the rows fit one wave, two
    once they do not, so one CTA's walks overlap the other's loads. With `ordered` (a
    `row_order` given), past one wave the CTAs take the rows in that order, so the last wave
    takes the shortest windows: one CTA an SM up to two waves, two past them. A `context` call
    (`takes_context`) runs `CONTEXT_CTAS` CTAs of `CONTEXT_THREADS` an SM without the window
    cache, the bound from all lanes. The same selection every way."""
    if context:
        return (CONTEXT_THREADS, CONTEXT_CTAS, True, False, True)
    _w768_min = _TOPK_WIDE768_MIN_ROWS
    if (
        os.environ.get("TRTLLM_QWEN4_EXP_TOPK_WIDE_768", "1") != "0"
        and rows >= _w768_min
        and 768 >= block_topk
    ):
        return (768, 2, True, ordered, True)
    sms = _sms(device)
    if ordered and rows > sms:
        return (_WIDE_THREADS, 1 if rows <= 2 * sms else 2, True, True, False)
    return (_WIDE_THREADS, 1 if rows <= sms else 2, True, False, False)


def takes_context(scores, block_topk: int) -> bool:
    """Whether a `context=True` call over `scores` takes the context launch: a wide table, more
    than `CONTEXT_MIN_ROWS` rows, and a lane for each of the k keys the bound ranks."""
    return (
        scores.shape[1] > MAX_WIDTH
        and scores.shape[0] > CONTEXT_MIN_ROWS
        and CONTEXT_THREADS >= block_topk
    )


def orders_rows(scores) -> bool:
    """Whether a call over `scores` reads `row_order`: the wide kernel past one wave of rows."""
    return scores.shape[1] > MAX_WIDTH and scores.shape[0] > _sms(scores.device)


_INDEX_TYPES = {torch.int32: cutlass.Int32, torch.int64: cutlass.Int64}


def launch(
    scores,
    row_ends,
    query_positions,
    sequence_lengths,
    topk_indices,
    compress_ratio,
    token_topk,
    pdl=True,
    out=None,
    row_order=None,
    context=False,
    packed_quads=False,
):
    """The launch behind `QsaTopkExpandDecode.__call__`: writes `topk_indices` and returns the
    token selection (`[rows, block_topk + 1]` packed quad descriptors when `packed_quads=True`,
    else `[rows, token_topk + compress_ratio - 1]` token indices)."""
    rows, width = scores.shape
    block_topk = topk_indices.shape[1]
    pq = bool(
        packed_quads and width > MAX_WIDTH and compress_ratio == 4 and token_topk == 4 * block_topk
    )
    out_cols = (block_topk + 1) if pq else (token_topk + compress_ratio - 1)
    sel = out
    if sel is None:
        sel = torch.empty((rows, out_cols), dtype=torch.int32, device=scores.device)
    if rows == 0:
        return sel
    pdl = bool(pdl and get_env_enable_pdl())
    keys = scores.view(torch.int32)
    context = bool(context) and takes_context(scores, block_topk)
    if context:
        row_order = None
    t4b = _TOPK_TOP4_BOUND
    warp = rows >= WARP_MIN_ROWS and width <= WARP_MAX_WIDTH and block_topk <= WARP_MAX_BLOCK_TOPK
    key = (
        width,
        scores.stride(0),
        block_topk,
        compress_ratio,
        token_topk,
        query_positions.dtype,
        sequence_lengths.dtype,
        pdl,
        pq,
        t4b,
        warp,
        None
        if width <= MAX_WIDTH
        else _wide_config(rows, scores.device, row_order is not None, context, block_topk),
    )
    ptrs = (
        row_ends.data_ptr(),
        query_positions.data_ptr(),
        sequence_lengths.data_ptr(),
        topk_indices.data_ptr(),
        sel.data_ptr(),
        (row_ends if row_order is None else row_order).data_ptr(),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        geometry = dict(
            width=width,
            key_stride=scores.stride(0),
            block_topk=block_topk,
            compress=compress_ratio,
            token_topk=token_topk,
            pdl=pdl,
        )
        if width <= MAX_WIDTH:
            kernel = (_TopkExpandWarpKernel if warp else _TopkExpandKernel)(**geometry)
        else:
            threads, ctas, prefilter, order, ctx = key[-1]
            kernel = _TopkExpandWideKernel(
                **geometry,
                threads=threads,
                ctas=ctas,
                prefilter=prefilter,
                order=order,
                window_cache=not ctx,
                lane_bound=ctx,
                packed_quads=pq,
                top4_bound=t4b,
            )
        fn = _COMPILED[key] = cute.compile(
            kernel,
            from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, ptrs[0], gm, assumed_align=4),
            make_ptr(
                _INDEX_TYPES[query_positions.dtype],
                ptrs[1],
                gm,
                assumed_align=query_positions.element_size(),
            ),
            make_ptr(
                _INDEX_TYPES[sequence_lengths.dtype],
                ptrs[2],
                gm,
                assumed_align=sequence_lengths.element_size(),
            ),
            make_ptr(cutlass.Int32, ptrs[3], gm, assumed_align=4),
            make_ptr(cutlass.Int32, ptrs[4], gm, assumed_align=4),
            make_ptr(cutlass.Int32, ptrs[5], gm, assumed_align=4),
            cutlass.Int32(rows),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    fn(keys, *ptrs, rows)
    return sel


def supports(scores) -> bool:
    """Whether a score table this wide is one this entry serves (see `is_valid`)."""
    return scores.shape[1] % KPT == 0 and scores.shape[1] <= MAX_WIDE_WIDTH


#: The default target's score-table widths, `block_table.shape[1] * 32 // 4`: core's `max_seq_len`
#: 9216 (288 pages) and MTP's 16384 (512 pages, `MAX_WIDTH` itself), served by the narrow
#: kernel; the tune's `max_seq_len` 262144 with MTP's extra pages (8196 pages, 65568 columns)
#: and without (65536), served by the wide one.
_CORE_WIDTH = 2304
_MTP_WIDTH = 4096
_TUNE_WIDTH = 65568
_TUNE_WIDTH_NO_MTP = 65536
#: `max_seq_len` 12288 with MTP's extra pages (388 pages): one warp a row from `WARP_MIN_ROWS`
#: rows.
_WIDTH_12K = 3104


def _spread(edges: tuple, count: int, first: int, last: int) -> tuple:
    """`edges`, then `count - len(edges)` values spread evenly over `[first, last]`."""
    fill = count - len(edges)
    return tuple(edges) + tuple(first + (r * (last - first)) // (fill - 1) for r in range(fill))


def _mtp3_verify_12k(requests: int) -> tuple:
    """MTP3 verify at `_WIDTH_12K`: `requests` x 4 consecutive rows, windows from 0 blocks
    through k - 1, k and k + 1 to the full 3104-block window."""
    return tuple((start, 4) for start in _spread((1, 2045, 2049, 12412), requests, 5, 12411))


#: 128 one-row decode requests at core's width. The edges are windows of 0 and 1 blocks,
#: k - 1, k and k + 1 blocks (512, the `n <= k` copy-through and the first narrowing),
#: and the full 2304-block window.
_CORE_DECODE_128 = _spread(
    (1, 2, 3, 6, 7, 2046, 2047, 2048, 2051, 2052, 9212, 9214, 9215), 128, 8, 9215
)
#: MTP7 verify at MTP's width: 128 requests x 8 consecutive rows, one starting where its
#: rows cross k blocks and one ending at the full 4096-block window.
_MTP7_VERIFY_1024 = tuple((start, 8) for start in _spread((1, 2041, 2044, 16376), 128, 9, 16375))
#: 2048 decode rows at `_WIDTH_12K`: windows of 0, 1, k - 1, k, k + 1 and 3104 blocks among
#: them.
_DECODE_2048 = _spread(
    (1, 2, 3, 6, 7, 2046, 2047, 2048, 2051, 2052, 12412, 12414, 12415), 2048, 8, 12415
)
#: Decode rows at the tune's 65536-wide table, by window: 0 and 1 blocks, k - 1, k and k + 1,
#: one slab (4096 columns) - 1, itself and + 1, the 1024-thread CTA's window cache (11 slabs,
#: 45056 blocks) - 1, itself and + 1, the whole table, and four between.
_WIDE_EDGES_16 = (
    2,
    3,
    2043,
    2047,
    2051,
    16380,
    16384,
    16388,
    180220,
    180224,
    180228,
    262143,
    50000,
    99999,
    150001,
    220000,
)


class QsaTopkExpandDecode(OpWrapper):
    """`qsa_topk_select` (zero row starts, `row_ends` the visible block counts),
    `qsa_canonical_selection` and `qsa_expand_block_indices`, in one launch: one CTA a row, for
    decode rows and a context chunk's rows alike.

    Per row: the `block_topk` largest of `scores[row, :row_ends[row]]` (non-negative fp32),
    ties at the threshold to the higher block, written to `topk_indices[row]` in block order
    and padded with -1 -- the composition's selection after `qsa_canonical_selection`; the
    returned token selection is the expansion entry's: each selected group's members below
    `sequence_lengths[row]`, packed at the front, then the incomplete group at the causal
    frontier (`query_positions[row] + 1` visible tokens), then -1. `topk_indices` is written
    in place, and the selection into `out` when given (a contiguous int32
    `[rows, token_topk + compress_ratio - 1]`, e.g. a row range of the step's whole
    selection); nothing else is written.

    Fusion boundary: the selection and the expansion. Scoring is the caller's.
    """

    ARCHS = SERVED_ARCHS

    # `width` is the score table's column count (and row stride): a compile key, and the
    # thread count (`_threads`: 640 at 2560, 576 at 2304, 1024 at 4096).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode, 4 rows across the budget, one below it",
            spec=dict(rows=4, pos=(8700, 4095, 1500, 9900), width=2560),
        ),
        # The target writes a context chunk's rows through `out` into its rows of the
        # step's selection; relu-sparse scores put the zero class (negative zeros among it)
        # across the budget, the ties the canonical rule decides.
        Cell(
            why="context chunk: 2048 rows of one request (positions 6144..8191), relu-sparse "
            "scores, written through `out` into rows of a step-sized selection",
            spec=dict(rows=2048, chunk=(6144, 2048), relu_sparse=True, out_margin=64, width=2560),
        ),
        Cell(
            why="decode, 1 row of scores within 5% of each other",
            spec=dict(rows=1, pos=(8700,), narrow=True, width=2560),
        ),
        # Serving's decode rows at 8K: positive, log-normally spread over ~2 octaves, a
        # zero or two; the first pass leaves tens to ~CAP candidates at the threshold.
        Cell(
            why="decode, 16 rows of log-normal scores with a few zeros: threshold bins of "
            "up to CAP candidates ranked pairwise, ties included",
            spec=dict(
                rows=16, pos=tuple(8192 + 37 * r for r in range(16)), lognormal=True, width=2560
            ),
        ),
        # The default target's call sites, at its own widths (`_CORE_WIDTH`, `_MTP_WIDTH`).
        Cell(
            why="core decode, 1 row at the 2304-wide table, its full window, relu-sparse",
            spec=dict(rows=1, pos=(9215,), relu_sparse=True, width=_CORE_WIDTH),
        ),
        Cell(
            why="core decode batch, 128 rows at the 2304-wide table (max_batch_size): windows "
            "of 0, 1, k-1, k, k+1 and 2304 blocks and 115 spread between, relu-sparse",
            spec=dict(rows=128, pos=_CORE_DECODE_128, relu_sparse=True, width=_CORE_WIDTH),
        ),
        Cell(
            why="MTP7 verify, 1024 rows (128 requests x 8) at the 4096-wide table, up to its "
            "full window, relu-sparse",
            spec=dict(rows=1024, requests=_MTP7_VERIFY_1024, relu_sparse=True, width=_MTP_WIDTH),
        ),
        Cell(
            why="core context chunk, 2048 rows (positions 6144..8191) at the 2304-wide table, "
            "relu-sparse, written through `out`",
            spec=dict(
                rows=2048, chunk=(6144, 2048), relu_sparse=True, out_margin=64, width=_CORE_WIDTH
            ),
        ),
        Cell(
            why="envelope's largest row: an 8192-row chunk (max_num_tokens, positions "
            "8192..16383) at the 4096-wide table, relu-sparse, written through `out`",
            spec=dict(
                rows=8192, chunk=(8192, 8192), relu_sparse=True, out_margin=64, width=_MTP_WIDTH
            ),
        ),
        # One warp a row: `WARP_MIN_ROWS` rows and more over at most `WARP_MAX_WIDTH` columns
        # (the 2048-row chunks at 2560 and 2304 above take it too); one CTA a row below it.
        Cell(
            why="MTP3 verify at max_batch_size 512: 2048 rows (512 requests x 4) at the "
            "3104-wide table, windows from 0 blocks to the full table, relu-sparse",
            spec=dict(
                rows=2048, requests=_mtp3_verify_12k(512), relu_sparse=True, width=_WIDTH_12K
            ),
        ),
        Cell(
            why="2048 decode rows at the 3104-wide table, windows of 0, 1, k-1, k, k+1 and 3104 "
            "blocks, relu-sum scores: the threshold search ending on exactly k keys",
            spec=dict(rows=2048, pos=_DECODE_2048, relu_sum=True, width=_WIDTH_12K),
        ),
        Cell(
            why="MTP3 verify at 384 requests: 1536 rows at the 3104-wide table, log-normal "
            "scores at bf16 resolution: ties at a nonzero threshold, one warp a row",
            spec=dict(rows=1536, requests=_mtp3_verify_12k(384), lognormal=True, width=_WIDTH_12K),
        ),
        Cell(
            why="context chunk, 1541 rows (positions 10875..12415) at the 3104-wide table, "
            "relu-sum, written through `out`: the warp kernel's last CTA 3 warps short",
            spec=dict(
                rows=1541, chunk=(10875, 1541), relu_sum=True, out_margin=64, width=_WIDTH_12K
            ),
        ),
        Cell(
            why="MTP3 verify at 384 requests, 1536 rows at the 3104-wide table with k = 2048 "
            "blocks, past `WARP_MAX_BLOCK_TOPK`: one CTA a row, relu-sum",
            spec=dict(
                rows=1536, requests=_mtp3_verify_12k(384), relu_sum=True, k=2048, width=_WIDTH_12K
            ),
        ),
        Cell(
            why="MTP3 verify at 256 requests: 1024 rows at the 3104-wide table, log-normal "
            "scores at bf16 resolution, one CTA a row (its last warp partial)",
            spec=dict(rows=1024, requests=_mtp3_verify_12k(256), lognormal=True, width=_WIDTH_12K),
        ),
        # The tune's tables (`max_seq_len` 262144): 65568 columns with MTP's extra pages,
        # 65536 without, past `MAX_WIDTH`, so the wide kernel's. Relu-sum scores are the
        # indexer's form (four heads' ReLUs summed): the prefilter keeps ~5% of a window.
        Cell(
            why="wide: MTP3 verify, 4 rows (positions 84000..84003) at the 65568-wide table, "
            "relu-sum scores",
            spec=dict(rows=4, requests=((84000, 4),), relu_sum=True, width=_TUNE_WIDTH, graph=True),
        ),
        Cell(
            why="wide: 16 decode rows at the 65536-wide table, windows at the edges of k, a "
            "slab, the window cache and the table, relu-sum scores",
            spec=dict(
                rows=16, pos=_WIDE_EDGES_16, relu_sum=True, width=_TUNE_WIDTH_NO_MTP, graph=True
            ),
        ),
        Cell(
            why="wide: 4 rows of log-normal scores at 65568: threshold bins ranked pairwise, "
            "ties included",
            spec=dict(rows=4, pos=(100000, 30000, 4095, 2047), lognormal=True, width=_TUNE_WIDTH),
        ),
        Cell(
            why="wide: 2 rows of relu-sparse scores at 65536 (~1.4% positive): the prefilter "
            "keeps the zeros, more candidates than the list holds, the whole-window path; at "
            "30000 blocks the zero class (negative zeros among it) straddles the budget",
            spec=dict(rows=2, pos=(262143, 120000), relu_sparse=True, width=_TUNE_WIDTH_NO_MTP),
        ),
        Cell(
            why="wide: 3 rows of equal scores at 65568 (windows 25000, 513 and 512 blocks): "
            "the tie class is the window, the highest blocks taken",
            spec=dict(rows=3, pos=(100000, 2051, 2047), equal=True, width=_TUNE_WIDTH),
        ),
        Cell(
            why="wide: ht_dep4's context chunk, 8160 rows (positions 57000..65159) at the "
            "65536-wide table, relu-sum, written through `out`",
            spec=dict(
                rows=8160,
                chunk=(57000, 8160),
                relu_sum=True,
                out_margin=64,
                width=_TUNE_WIDTH_NO_MTP,
            ),
        ),
        Cell(
            why="wide: a CTX's context chunk on the context launch, 4096 rows (positions "
            "90000..94095) at 65568, relu-sum, through `out`",
            spec=dict(
                rows=4096,
                chunk=(90000, 4096),
                relu_sum=True,
                out_margin=64,
                width=_TUNE_WIDTH,
                context=True,
            ),
        ),
    )

    note = """
    Metadata consumed: `qsa_visible_blocks` (`row_ends`), the rows' logical positions
    and sequence lengths. Preconditions: zero row starts; `scores` fp32 `[rows, W]`, unit
    column stride, 16-byte aligned rows, `W % 4 == 0` and `W <= 131072` (up to 4096 the
    narrow kernel, four keys a thread and at most 1024 threads, or from `WARP_MIN_ROWS`
    rows up to `WARP_MAX_WIDTH` columns and `WARP_MAX_BLOCK_TOPK` blocks of k
    `_TopkExpandWarpKernel`, one warp a row; wider
    tables the wide kernel, `_TopkExpandWideKernel`); `topk_indices` int32 `[rows, K]`
    contiguous; `row_ends` int32, the positions and lengths int32 or int64, each a
    contiguous `[rows]`. Ties: the higher block at the threshold, as
    `qsa_canonical_selection` rewrites the CUDA top-k's pick.
    `row_order` (optional): int32 `[rows]`, a permutation of the rows, longest window first,
    read by the wide kernel past one wave of rows (`orders_rows`), after the wait; a caller
    sorts once a step for every layer. `context=True`: the rows are a context chunk's; past
    `CONTEXT_MIN_ROWS` rows over a wide table (`takes_context`) the wide kernel runs as
    `CONTEXT_CTAS` CTAs of `CONTEXT_THREADS` an SM without its window cache, the prefilter's
    bound from all lanes, and `row_order` is not read. The selection is the same either way.

    Compiled once per score-table width and row stride (the block table's, fixed for an
    engine), k, compress ratio, token budget, index dtypes and PDL, and up to
    `WARP_MAX_WIDTH` columns once on each side of `WARP_MIN_ROWS`: the row count is
    otherwise a runtime argument, so an eager step's context rows, any count, reuse those
    kernels (read from the launch, not pinned by a test).

    JIT-compiled: `cute.compile` (`--enable-tvm-ffi`) on a key's first call, for the device
    that makes it. The cells ran that path on sm_103 and sm_107 at widths 2560, 2304 and 4096
    one CTA a row; the warp kernel's cells and the 3104-wide ones on sm_90 and sm_103.

    Certified, every cell bitwise against `reference` (block list and token selection):
    - tp1's cells at 2560 columns: decode 1 row of near-equal scores, 4 rows, 16 rows of
      log-normal scores (threshold bins ranked pairwise), and a 2048-row context chunk.
    - The default target's cells at its own widths (`_CORE_WIDTH` 2304, `_MTP_WIDTH` 4096), with
      relu-sparse scores: the zero class, negative zeros among it, straddles the 512-block
      budget and is resolved by the tie rule. They are:
      - decode, 1 and 128 rows at 2304, with windows of 0, 1, 511, 512, 513 and 2304 blocks among them;
      - MTP7 verify, 1024 rows (128 requests x 8) at 4096;
      - a 2048-row context chunk at 2304, through `out`;
      - an 8192-row chunk (`max_num_tokens`) at 4096, through `out`.
    - At `_WIDTH_12K` 3104 (its last 128-column chunk partial), with windows of 0, 1, 511,
      512, 513 and 3104 blocks among each cell's rows: MTP3 verify steps of 512 requests
      (2048 rows, relu-sparse), 384 (1536 rows) and 256 (1024 rows), the last two with
      log-normal scores at bf16 resolution (ties at a nonzero threshold), and 2048 decode
      rows of relu-sum scores (the search ending on exactly k keys).
    - One warp a row (`WARP_MIN_ROWS` rows and more, up to `WARP_MAX_WIDTH` columns): the
      3104-wide cells but the 1024-row step, among them a 1541-row context chunk through
      `out` whose last CTA is 3 warps short, and the 2048-row context chunks at 2560 and
      2304 above. A 1536-row step at 3104 columns with k = 2048 blocks, past
      `WARP_MAX_BLOCK_TOPK`, takes one CTA a row.
    - The tune's tables (`max_seq_len` 262144: 65568 columns with MTP's pages, 65536
      without), the wide kernel: a 4-row MTP3 verify at ~84k tokens and 16 decode rows at
      the edges of k, a 4096-column slab, the 45056-block window cache and the whole table
      (relu-sum scores); 4 rows of log-normal scores (threshold bins ranked pairwise); 2
      relu-sparse rows (more candidates than the list holds: the whole-window path, the
      zero class straddling the budget); 3 rows of equal scores; and ht_dep4's 8160-row
      context chunk through `out` (two CTAs an SM past one wave of rows); and a 4096-row
      context chunk on the context launch (`context=True`).
    - A CUDA-graph replay at 1x2560, 1x2304, 128x2304, 1024x4096, 2048x3104, 4x65568,
      16x65536 and 2x65536. The scores are refilled before each replay, and the selection,
      read after the wait, must equal the reference.
    The widths are derived from `max_seq_len` (288, 384 (+4), 512 and 8192 (+4) pages of 32
    tokens), not read off an engine. 4096 is `MAX_WIDTH`: 1024 threads, the largest CTA; wider
    tables take the wide kernel, compiled per row-count class (one CTA an SM up to the
    SM count, two past it; with a `row_order`, one up to twice the SM count, two past it).

    `is_valid` refuses `token_topk != k * compress_ratio`. It sizes the selection's rows
    while `k * compress_ratio` places the tokens, so a smaller budget writes past each row.

    Not certified:
    - threshold bins ranked pairwise at 2304 and 4096 columns (the CTA-a-row log-normal cells
      are at 2560 and 3104);
    - decode batches other than 1, 4, 16, 128 and 2048 rows;
    - a NaN inside a window (it ranks above every finite score: the caller keeps the window finite);
    - index dtypes other than int64 positions and int32 lengths;
    - the context launch on a window past ~82k tokens of a real prompt: a row whose candidates
      pass its 2560-entry list takes the whole-window walk (still exact, slower).

    Index limits, read from the source, not probed. The row count is an Int32 argument and
    the row layouts are built from it, so these products must stay below 2^31:
    - rows x row stride: 524288 rows at 4096 columns, 16383 at 131072 (`MAX_WIDE_WIDTH`);
    - rows x (token_topk + compress_ratio - 1): about 1.05 M rows at 2051.
    Positions are read as Int32. The envelope's largest call is 8192 rows.
    """

    def __call__(
        self,
        scores,
        row_ends,
        query_positions,
        sequence_lengths,
        topk_indices,
        compress_ratio,
        token_topk,
        out=None,
        row_order=None,
        context=False,
        packed_quads=False,
    ):
        return launch(
            scores,
            row_ends,
            query_positions,
            sequence_lengths,
            topk_indices,
            compress_ratio,
            token_topk,
            out=out,
            row_order=row_order,
            context=context,
            packed_quads=packed_quads,
        )

    def reference(
        self,
        scores,
        row_ends,
        query_positions,
        sequence_lengths,
        topk_indices,
        compress_ratio,
        token_topk,
        out=None,
        row_order=None,
        context=False,
        packed_quads=False,
    ):
        """`(topk_indices_after, selection)`: a stable descending sort per row (ties to the
        higher block), the k first in block order, then the expansion entry's reference.
        `row_order` and `context` pick a launch, not a result."""
        rows, _ = scores.shape
        k = topk_indices.shape[1]
        out = torch.full_like(topk_indices, -1)
        for r in range(rows):
            n = int(row_ends[r])
            s = scores[r, :n].float().clamp(min=0.0)
            # A stable sort of the reversed row puts the higher block first among equals.
            order = (n - 1) - torch.sort(torch.flip(s, [0]), descending=True, stable=True).indices[
                :k
            ]
            chosen = torch.sort(order).values
            out[r, : chosen.numel()] = chosen.to(torch.int32)
        sel = _expand.reference(
            out,
            query_positions,
            sequence_lengths,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
        )
        return out, sel

    def is_valid(
        self,
        scores,
        row_ends,
        query_positions,
        sequence_lengths,
        topk_indices,
        compress_ratio,
        token_topk,
        out=None,
        row_order=None,
        context=False,
        packed_quads=False,
    ):
        assert scores.dtype == torch.float32 and scores.stride(1) == 1, (
            "fp32 scores, unit column stride"
        )
        assert scores.shape[1] % KPT == 0 and scores.shape[1] <= MAX_WIDE_WIDTH, (
            "W % 4 == 0, W <= 131072"
        )
        assert scores.stride(0) % KPT == 0 and scores.data_ptr() % 16 == 0, "16-byte aligned rows"
        assert topk_indices.dtype == torch.int32 and topk_indices.is_contiguous(), (
            "int32 topk_indices"
        )
        rows = scores.shape[0]
        assert row_ends.dtype == torch.int32 and row_ends.shape == (rows,), "int32 row_ends [rows]"
        for t in (query_positions, sequence_lengths):
            assert t.dtype in _INDEX_TYPES and t.shape == (rows,), "int32/int64 [rows]"
        assert all(t.is_contiguous() for t in (row_ends, query_positions, sequence_lengths)), (
            "contiguous row_ends, positions and lengths"
        )
        assert token_topk == topk_indices.shape[1] * compress_ratio, (
            "token_topk = k * compress_ratio"
        )
        expected_out_cols = (
            topk_indices.shape[1] + 1 if packed_quads else token_topk + compress_ratio - 1
        )
        assert out is None or (
            out.dtype == torch.int32
            and out.is_contiguous()
            and out.shape == (scores.shape[0], expected_out_cols)
        ), f"out: contiguous int32 [rows, {expected_out_cols}]"
        assert row_order is None or (
            row_order.dtype == torch.int32
            and row_order.is_contiguous()
            and row_order.shape == (rows,)
            and torch.equal(
                torch.sort(row_order).values,
                torch.arange(rows, dtype=torch.int32, device=row_order.device),
            )
        ), "row_order: a contiguous int32 permutation of the rows"


qsa_topk_expand_decode = QsaTopkExpandDecode()
