# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CuTe DSL kernel behind `cluster_radix_topk_decode`: one thread-block cluster per decode row.

It selects what `PartitionedRadixTopkDecodeBase`'s partition and merge helpers select (see
`_radix_topk_decode`): the `top_k` best of the row's columns and of the pads the op's ten blocks
add (`pad` entries at `key(-FLT_MAX)`, ranked after the columns of that key), ties at the k-th key
taken in no particular order. The selected columns come first and every selected pad as a -1 after
them.

The row's `C` CTAs (power of two in `2..32`) dynamically select `active_C` CTAs based on the
runtime causal window `end` (`8` when `end <= 65536` on `C >= 16`, `16` when `end <= 262144` on
`C == 32`, otherwise `C`; never below `min(C, 8)`), so a single captured CUDA graph avoids wide
cluster overhead on short contexts while scaling to full cluster width on medium/long contexts.
Each active CTA owns a contiguous slice of `[0, end)`, read in 16-byte vectors. An exact radix
select over the full 32-bit key runs digit by digit (bits 31..20, 19..10, 9..0):

1. Each active CTA counts its slice's digit (rank 0 adds the row's pads) into a shared-memory
   histogram (`4096` bins at level 0, `1024` at levels 1/2) and pushes each peer's owned slice of
   `nbins / active_C` bins via `st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32`.
2. After waiting on its single histogram mbarrier, each CTA reduces its owned bins in place into
   its uncontested self-slot in `s_slots`, exchanges its scalar chunk total (and level-0
   negative-NaN count) across the active cluster, and only the unique CTA owning the threshold
   bin scans its `nbins / active_C` bins and pushes `(t, before, count)` to the remaining active
   CTAs.
3. While the threshold bin holds more columns than rank 0's gather list, the next digit is counted
   over the slice among the keys sharing the prefix.
4. One pass over the slice writes each column above the prefix to the output, at a base each CTA
   claims with one atomic on rank 0's counter; a thread whose scores all fall below the prefix's
   floor (`_score_floor`) skips its batch, and a warp of such threads skips the claims. A column
   sharing the prefix goes to rank 0's gather list, which rank 0 resolves over the remaining
   digits after all active CTAs arrive on rank 0's completion mbarrier; with all 32 bits resolved,
   each CTA instead claims its share of the tie group from a counter on rank 0. Rank 0 then writes
   the -1s.

A row of at most `top_k` columns takes every column whose key is at most key(-FLT_MAX), in column
order, in rank 0 alone; the other CTAs of its cluster exit at once. The clusters take the rows
longest request first.

A row holding a negative NaN (counted in the first pass, which the op's fp16 first pass ranks
differently from its key) runs the partition and merge launches' code instead: the active CTAs
take the ten partitions round-robin into the aux buffers, and rank 0 merges them after completion.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling import (
    _ld_g_nc_v4_f32,
)

from ._radix_topk_decode import (
    _N_OUT,
    _N_TIE,
    D1_BINS,
    LIST_CAPACITY,
    NEG_INF_KEY,
    PAD_KEY,
    TOP_K,
    PartitionedRadixTopkDecodeBase,
    _digit,
    _key,
)

#: The op's blocks per row on the long-row split this kernel replaces.
PARTITIONS = 10
#: The radix digits, most significant first: (shift, mask, bins) = 12 + 10 + 10 = 32 bits.
LEVELS = ((20, 0xFFF, 4096), (10, 0x3FF, 1024), (0, 0x3FF, 1024))
L0_BINS = LEVELS[0][2]
L1_BINS = LEVELS[1][2]
L2_BINS = LEVELS[2][2]
#: Runtime causal-length cutoffs for dynamic active-CTA gating within a single captured graph.
_ACTIVE_C8_MAX_END = 65536
_ACTIVE_C16_MAX_END = 262144
#: Columns rank 0 gathers for the remaining digits once the threshold bin holds at most this many.
GATHER_CAPACITY = LIST_CAPACITY
#: The most requests a call holds (its rows, at most 64, over next_n).
MAX_REQUESTS = 64

# How the row is being resolved.
_NARROW = 0  # counting the next digit over the slice
_GATHER = 1  # the threshold bin's columns go to rank 0's list
_DIRECT = 2  # the threshold key is known: ties are claimed from rank 0's counter
_FALLBACK = 3  # a negative NaN: the partition and merge code

# Rank 0's counters, claimed by every active CTA of the cluster.
_C_ABOVE = 0  # output positions of the columns above the prefix
_C_LIST = 1  # gather list slots
_C_TIE = 2  # tie group slots
_COUNTERS = 4

# Local scalars.
_S_OUT = _N_OUT  # rank 0: list winners written (the base class's slot)
_S_TIE = _N_TIE  # rank 0: list tie slots claimed (the base class's slot)
_S_NEG = 6  # local negative-NaN count (level 0)
_S_RNEG = 7  # cluster negative-NaN count
_S_ABOVE = 8  # local claims of the CTA's above columns
_S_EQ = 9  # local claims of the CTA's prefix-sharing columns
_S_EQN = 10  # the CTA's count in the threshold bin
_S_BASE_A = 11  # the CTA's first output position
_S_BASE_E = 12  # the CTA's first gather or tie slot
_S_OWNER = 13  # active CTA rank owning the threshold bin
_S_CBEFORE = 14  # cumulative count across chunks before `_S_OWNER`
_SCALARS = 16
assert (
    len(
        {
            _S_OUT,
            _S_TIE,
            _S_NEG,
            _S_RNEG,
            _S_ABOVE,
            _S_EQ,
            _S_EQN,
            _S_BASE_A,
            _S_BASE_E,
            _S_OWNER,
            _S_CBEFORE,
        }
    )
    == 11
)

# Mbarrier slots (uint64): 0..2 hist, 3..5 chunk totals, 6..8 threshold broadcast, 9 done.
_MBAR_HIST = 0
_MBAR_CHUNK = 3
_MBAR_THR = 6
_MBAR_DONE = 9
_NUM_MBARS = 16


@dsl_user_op
def _mapa(saddr, rank, *, loc=None, ip=None):
    """The shared::cluster address of this CTA's shared address `saddr` in CTA `rank`."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [saddr.ir_value(loc=loc, ip=ip), rank.ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_cluster(caddr, value, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [caddr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_cluster(caddr, value, *, loc=None, ip=None):
    """atom.shared::cluster.add: the counter's value before adding `value`."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [caddr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
            "atom.shared::cluster.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_init(saddr, count, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_arrive_expect_tx(saddr, nbytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_test_wait(saddr, parity, *, loc=None, ip=None):
    done = cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.u32 $0, 1, 0, p;\n\t}",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
    return done != cutlass.Int32(0)


@dsl_user_op
def _bar_arrive_cluster(remote_mbar, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(remote_mbar).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0], 1;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_mbarrier_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_cluster(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v4(remote_dst, w0, w1, w2, w3, remote_mbar, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(remote_dst).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(remote_mbar).ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _score_floor(key_max):
    """A floor of the scores whose keys are at most `key_max`: every such score but a NaN compares
    >= it. Past key(-inf) (negative NaNs' keys) it is -inf; below key(+inf) a NaN, which only the
    positive NaNs, the sole scores with such keys, pass (by `_passes`' NaN test)."""
    bits = key_max
    if (key_max & cutlass.Uint32(0x80000000)) == cutlass.Uint32(0):
        bits = (key_max ^ cutlass.Uint32(0xFFFFFFFF)) & cutlass.Uint32(0x7FFFFFFF)
    if key_max > cutlass.Uint32(NEG_INF_KEY):
        bits = cutlass.Uint32(NEG_INF_KEY)
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, bits.ir_value()))


@cute.jit
def _passes(x, floor):
    """Whether a score may hold a key at most the one `floor` came from: not below it, or a NaN."""
    return (x >= floor) | (x != x)


def _saddr(tensor, index):
    """The shared address of `tensor[index]` (a 1-D shared-memory tensor)."""
    return (tensor.iterator + index).toint()


def _align_up(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def cluster_kernel_smem_bytes(cluster: int, threads: int) -> int:
    """Dynamic shared memory footprint (bytes) of `ClusterRadixTopkDecodeKernel.cluster_kernel`."""
    warps = threads // 32
    allocs = (
        (D1_BINS * 4, 128),  # s_hist (4096 int32; also fallback histogram slab)
        (
            L0_BINS * 4,
            128,
        ),  # s_slots (4096 int32; self-slot holds reduced owned bins, fallback s_out)
        (LIST_CAPACITY * 4, 128),  # s_lkey
        (LIST_CAPACITY * 4, 128),  # s_lcol
        (warps * 4, 128),  # s_warp
        (warps * 4, 128),  # s_red
        (8 * 4, 16),  # s_thr
        (_SCALARS * 4, 16),  # s_scal
        (8 * 4, 16),  # s_fb
        (4 * cluster * 4, 16),  # s_chunk
        (_COUNTERS * 4, 16),  # s_cnt
        (MAX_REQUESTS * 4, 16),  # s_order
        (_NUM_MBARS * 8, 16),  # s_mbar
    )
    offset = 0
    for size, align in allocs:
        offset = _align_up(offset, align) + size
    return _align_up(offset, 128)


class ClusterRadixTopkDecodeKernel(PartitionedRadixTopkDecodeBase):
    """`cluster` CTAs of `threads` threads per row, `unroll` 16-byte vectors per thread in each
    batch of a pass over the slice, the next batch's loads issued before a batch is processed
    (`pipe`), at least `min_blocks` CTAs per SM when nonzero; `next_n` is a compile-time
    constant."""

    def __init__(
        self,
        next_n: int,
        cluster: int,
        threads: int,
        unroll: int,
        use_pdl: bool,
        pipe: bool = True,
        min_blocks: int = 0,
        active_c8_max_end: int = _ACTIVE_C8_MAX_END,
    ):
        super().__init__(next_n, PARTITIONS, use_pdl)
        assert (
            2 <= cluster <= 32
            and (cluster & (cluster - 1)) == 0
            and threads % 32 == 0
            and L0_BINS % threads == 0
            and L2_BINS % threads == 0
            and L2_BINS % (cluster * 4) == 0
        )
        self.C = cluster
        self.T = threads
        self.W = threads // 32
        self.U = unroll
        self.pipe = pipe
        self.min_blocks = min_blocks
        self.active_c8_max_end = int(active_c8_max_end)

    # ------------------------------------------------------------------ passes over the slice
    @cute.jit
    def _load(self, row_addr, lo, i0, n4, vals, tid):
        """The thread's `self.U` vectors of the batch at vector `i0` into `vals`; a vector past
        the slice reads its last one again."""
        last = n4 - cutlass.Int32(1)
        for u in cutlass.range_constexpr(self.U):
            idx = i0 + cutlass.Int32(u * self.T) + tid
            if idx > last:
                idx = last
            x = _ld_g_nc_v4_f32(row_addr + cutlass.Int64(lo + idx * cutlass.Int32(4)) * 4)
            for j in cutlass.range_constexpr(4):
                vals[u * 4 + j] = x[j]

    @cute.jit
    def _count_batch(
        self, vals, i0, n4, lo, hi, s_hist, level: cutlass.Constexpr[int], prefix, neg, tid
    ):
        """Digit `level` of the batch's keys that share `prefix` above it into `s_hist`; returns
        `neg` plus the batch's negative NaNs (first level only)."""
        shift, mask, _ = LEVELS[level]
        for u in cutlass.range_constexpr(self.U):
            idx = i0 + cutlass.Int32(u * self.T) + tid
            for j in cutlass.range_constexpr(4):
                c = lo + idx * cutlass.Int32(4) + cutlass.Int32(j)
                if (idx < n4) & (c < hi):
                    key = _key(vals[u * 4 + j])
                    if cutlass.const_expr(level == 0):
                        self._count(s_hist, _digit(key, shift, mask), cutlass.Int32(1))
                        if key > cutlass.Uint32(NEG_INF_KEY):
                            neg = neg + cutlass.Int32(1)
                    else:
                        up = cutlass.const_expr(LEVELS[level - 1][0])
                        if (key >> up) == (prefix >> up):
                            self._count(s_hist, _digit(key, shift, mask), cutlass.Int32(1))
        return neg

    @cute.jit
    def _count_slice(self, row_addr, lo, hi, s_hist, level: cutlass.Constexpr[int], prefix, tid):
        """Digit `level` of the slice's keys that share `prefix` above it into `s_hist`. Returns
        the thread's count of negative NaNs (first level only). With `pipe`, each batch's loads
        are in flight while the previous batch is counted."""
        neg = cutlass.Int32(0)
        n4 = (hi - lo + cutlass.Int32(3)) // cutlass.Int32(4)
        step = cutlass.Int32(self.U * self.T)
        va = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Float32)
        vb = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Float32)
        i0 = cutlass.Int32(0)
        if cutlass.const_expr(self.pipe):
            if n4 > cutlass.Int32(0):
                self._load(row_addr, lo, i0, n4, va, tid)
            while i0 < n4:
                self._load(row_addr, lo, i0 + step, n4, vb, tid)
                neg = self._count_batch(
                    va,
                    i0,
                    n4,
                    lo,
                    hi,
                    s_hist,
                    level,
                    prefix,
                    neg,
                    tid,
                )
                self._load(row_addr, lo, i0 + step + step, n4, va, tid)
                neg = self._count_batch(
                    vb,
                    i0 + step,
                    n4,
                    lo,
                    hi,
                    s_hist,
                    level,
                    prefix,
                    neg,
                    tid,
                )
                i0 = i0 + step + step
        else:
            while i0 < n4:
                self._load(row_addr, lo, i0, n4, va, tid)
                neg = self._count_batch(
                    va,
                    i0,
                    n4,
                    lo,
                    hi,
                    s_hist,
                    level,
                    prefix,
                    neg,
                    tid,
                )
                i0 = i0 + step
        return neg

    @cute.jit
    def _claim_n(self, s_scal, slot: cutlass.Constexpr[int], n):
        """The first of `n` consecutive positions of the counter `s_scal[slot]` per thread, one
        atomic per warp."""
        lane = cute.arch.lane_idx()
        inclusive = self._warp_scan(n)
        total = cute.arch.shuffle_sync(inclusive, 31)
        base = cutlass.Int32(0)
        if (lane == cutlass.Int32(31)) & (total > cutlass.Int32(0)):
            base = cute.arch.atomic_add(
                ptr=(s_scal.iterator + slot).llvm_ptr, val=total, sem="relaxed", scope="cta"
            )
        return cute.arch.shuffle_sync(base, 31) + inclusive - n

    @cute.jit
    def _emit_batch(
        self, vals, i0, n4, lo, hi, prefix, shift, floor, gather, take, a_total, dst, s_lkey,
        s_lcol, s_scal, tid,
    ):  # fmt: skip
        """`_emit_slice` over one batch: the thread's counts, one claim per warp and class, then
        its writes."""
        zero = cutlass.Int32(0)
        n_above = zero
        n_eq = zero
        # Almost every batch of a long slice holds nothing to write: a thread whose scores all
        # fall below `floor` skips them, and a warp of such threads skips the claims.
        has = cutlass.Boolean(False)
        for v in cutlass.range_constexpr(self.U * 4):
            has = has | _passes(vals[v], floor)
        if has:
            for u in cutlass.range_constexpr(self.U):
                idx = i0 + cutlass.Int32(u * self.T) + tid
                for j in cutlass.range_constexpr(4):
                    c = lo + idx * cutlass.Int32(4) + cutlass.Int32(j)
                    if (idx < n4) & (c < hi):
                        top = _key(vals[u * 4 + j]) >> shift
                        if top < (prefix >> shift):
                            n_above = n_above + cutlass.Int32(1)
                        elif top == (prefix >> shift):
                            n_eq = n_eq + cutlass.Int32(1)
        if cute.arch.vote_ballot_sync((n_above + n_eq) > zero) != 0:
            pa = s_scal[_S_BASE_A] + self._claim_n(s_scal, _S_ABOVE, n_above)
            pe = s_scal[_S_BASE_E] + self._claim_n(s_scal, _S_EQ, n_eq)
            for u in cutlass.range_constexpr(self.U):
                idx = i0 + cutlass.Int32(u * self.T) + tid
                for j in cutlass.range_constexpr(4):
                    c = lo + idx * cutlass.Int32(4) + cutlass.Int32(j)
                    if (idx < n4) & (c < hi):
                        key = _key(vals[u * 4 + j])
                        top = key >> shift
                        if top < (prefix >> shift):
                            dst[pa] = c
                            pa = pa + cutlass.Int32(1)
                        elif top == (prefix >> shift):
                            if gather:
                                _st_cluster(_mapa(_saddr(s_lkey, pe), zero), key)
                                _st_cluster(_mapa(_saddr(s_lcol, pe), zero), c)
                            elif pe < take:
                                dst[a_total + pe] = c
                            pe = pe + cutlass.Int32(1)

    @cute.jit
    def _emit_slice(
        self, row_addr, lo, hi, prefix, shift, gather, take, a_total, dst, s_lkey, s_lcol,
        s_scal, tid,
    ):  # fmt: skip
        """Each column of the slice above the prefix to `dst` from the CTA's base; each one
        sharing it to rank 0's list (`gather`) or, among the first `take` of the tie group, to
        `dst` after the `a_total` columns above."""
        n4 = (hi - lo + cutlass.Int32(3)) // cutlass.Int32(4)
        step = cutlass.Int32(self.U * self.T)
        # Every column at or above the prefix (above it or sharing it) scores at least this.
        floor = _score_floor((((prefix >> shift) + cutlass.Uint32(1)) << shift) - cutlass.Uint32(1))
        va = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Float32)
        vb = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Float32)
        i0 = cutlass.Int32(0)
        if cutlass.const_expr(self.pipe):
            if n4 > cutlass.Int32(0):
                self._load(row_addr, lo, i0, n4, va, tid)
            while i0 < n4:
                self._load(row_addr, lo, i0 + step, n4, vb, tid)
                self._emit_batch(
                    va, i0, n4, lo, hi, prefix, shift, floor, gather, take, a_total, dst,
                    s_lkey, s_lcol, s_scal, tid,
                )  # fmt: skip
                self._load(row_addr, lo, i0 + step + step, n4, va, tid)
                self._emit_batch(
                    vb, i0 + step, n4, lo, hi, prefix, shift, floor, gather, take, a_total, dst,
                    s_lkey, s_lcol, s_scal, tid,
                )  # fmt: skip
                i0 = i0 + step + step
        else:
            while i0 < n4:
                self._load(row_addr, lo, i0, n4, va, tid)
                self._emit_batch(
                    va, i0, n4, lo, hi, prefix, shift, floor, gather, take, a_total, dst,
                    s_lkey, s_lcol, s_scal, tid,
                )  # fmt: skip
                i0 = i0 + step

    # ------------------------------------------------------------------ owner-bin st.async push
    @cute.jit
    def _push_and_reduce_hist(
        self,
        s_hist,
        s_slots,
        s_chunk,
        s_red,
        s_scal,
        s_mbar,
        nbins: cutlass.Constexpr[int],
        level: cutlass.Constexpr[int],
        active_C,
        log2_C,
        rank,
        need,
        tid,
    ):
        """Push each peer's owned `nbins // active_C` bins with `st.async.shared::cluster`, wait
        on the single histogram mbarrier, reduce this CTA's owned bins in place into its uncontested
        `s_slots[rank * per_cta : (rank + 1) * per_cta]` slice, exchange scalar chunk totals (plus
        level-0 negative-NaN counts), and return `(rneg, owner_cta, chunk_before, per_cta,
        per_shift)` identically on every active CTA."""
        zero = cutlass.Int32(0)
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        log2_nbins = cutlass.const_expr(nbins.bit_length() - 1)
        per_shift = cutlass.Int32(log2_nbins) - log2_C
        per_cta = cutlass.Int32(1) << per_shift
        vecs_shift = per_shift - cutlass.Int32(2)
        vecs_mask = (cutlass.Int32(1) << vecs_shift) - cutlass.Int32(1)
        total_vecs = cutlass.Int32(nbins // 4)
        mbar_hist_slot = cutlass.const_expr(_MBAR_HIST + level)
        mbar_chunk_slot = cutlass.const_expr(_MBAR_CHUNK + level)

        i = tid
        while i < total_vecs:
            owner = i >> vecs_shift
            if owner != rank:
                k = i & vecs_mask
                src_base = i << cutlass.Int32(2)
                dst_addr = _mapa(
                    _saddr(s_slots, (rank << per_shift) + (k << cutlass.Int32(2))), owner
                )
                mbar_addr = _mapa(_saddr(s_mbar, mbar_hist_slot), owner)
                _st_async_v4(
                    dst_addr,
                    s_hist[src_base],
                    s_hist[src_base + cutlass.Int32(1)],
                    s_hist[src_base + cutlass.Int32(2)],
                    s_hist[src_base + cutlass.Int32(3)],
                    mbar_addr,
                )
            i = i + cutlass.Int32(self.T)

        if tid == zero:
            mbar_local = _saddr(s_mbar, mbar_hist_slot)
            while not _bar_test_wait(mbar_local, zero):
                pass
        cute.arch.barrier()

        rank_off = rank << per_shift
        my_sum = zero
        b = tid
        while b < per_cta:
            s = s_hist[rank_off + b]
            q = zero
            while q < active_C:
                if q != rank:
                    s = s + s_slots[(q << per_shift) + b]
                q = q + cutlass.Int32(1)
            s_slots[rank_off + b] = s
            my_sum = my_sum + s
            b = b + cutlass.Int32(self.T)

        wsum = cute.arch.warp_reduction(my_sum, lambda x, y: x + y)
        if lane == zero:
            s_red[warp] = wsum
        # Orders all reads of `s_slots` before any peer can start the next level's push.
        cute.arch.barrier()

        if warp == zero:
            wval = zero
            if lane < cutlass.Int32(self.W):
                wval = s_red[lane]
            chunk_total = cute.arch.warp_reduction(wval, lambda x, y: x + y)
            cta_neg = zero
            if cutlass.const_expr(level == 0):
                cta_neg = s_scal[_S_NEG]
            if lane == zero:
                s_chunk[rank * cutlass.Int32(4)] = chunk_total
                s_chunk[rank * cutlass.Int32(4) + cutlass.Int32(1)] = cta_neg
            if (lane < active_C) & (lane != rank):
                _st_async_v4(
                    _mapa(_saddr(s_chunk, rank * cutlass.Int32(4)), lane),
                    chunk_total,
                    cta_neg,
                    zero,
                    zero,
                    _mapa(_saddr(s_mbar, mbar_chunk_slot), lane),
                )

        if tid == zero:
            mbar_c = _saddr(s_mbar, mbar_chunk_slot)
            while not _bar_test_wait(mbar_c, zero):
                pass
        cute.arch.barrier()

        if warp == zero:
            ct = zero
            cn = zero
            if lane < active_C:
                ct = s_chunk[lane * cutlass.Int32(4)]
                cn = s_chunk[lane * cutlass.Int32(4) + cutlass.Int32(1)]
            rneg = cute.arch.warp_reduction(cn, lambda x, y: x + y)
            incl = self._warp_scan(ct)
            excl = incl - ct
            if lane == zero:
                s_scal[_S_RNEG] = rneg
            if (lane < active_C) & (excl < need) & (incl >= need):
                s_scal[_S_OWNER] = lane
                s_scal[_S_CBEFORE] = excl
            elif (lane == active_C - cutlass.Int32(1)) & (incl < need):
                s_scal[_S_OWNER] = lane
                s_scal[_S_CBEFORE] = excl
        cute.arch.barrier()
        return s_scal[_S_RNEG], s_scal[_S_OWNER], s_scal[_S_CBEFORE], per_cta, per_shift

    @cute.jit
    def _owner_threshold_bcast(
        self,
        s_slots,
        s_warp,
        s_thr,
        s_mbar,
        level: cutlass.Constexpr[int],
        owner_cta,
        chunk_before,
        per_cta,
        per_shift,
        active_C,
        rank,
        need,
        tid,
    ):
        """Only `owner_cta` scans its `per_cta` local bins in `s_slots[rank * per_cta + ...]` and
        broadcasts `(t, before, count)` to all other active CTAs via `st.async.v4`; returns
        `(t, before, count)` on every active CTA."""
        zero = cutlass.Int32(0)
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        mbar_thr_slot = cutlass.const_expr(_MBAR_THR + level)

        if rank == owner_cta:
            rank_off = rank << per_shift
            need_in = need - chunk_before
            per_t = per_cta // cutlass.Int32(self.T)
            if per_t < cutlass.Int32(1):
                per_t = cutlass.Int32(1)
            base = tid * per_t
            local_sum = zero
            j = zero
            while j < per_t:
                if base + j < per_cta:
                    local_sum = local_sum + s_slots[rank_off + base + j]
                j = j + cutlass.Int32(1)
            inclusive = self._warp_scan(local_sum)
            if lane == cutlass.Int32(31):
                s_warp[warp] = inclusive
            cute.arch.barrier()
            prefix_w, _ = self._warp_offsets(s_warp, warp)
            p = prefix_w + inclusive - local_sum
            j = zero
            while j < per_t:
                if base + j < per_cta:
                    c = s_slots[rank_off + base + j]
                    if (p < need_in) & (p + c >= need_in):
                        s_thr[0] = rank_off + base + j
                        s_thr[1] = chunk_before + p
                        s_thr[2] = c
                    p = p + c
                j = j + cutlass.Int32(1)
            cute.arch.barrier()
            if (tid < active_C) & (tid != rank):
                _st_async_v4(
                    _mapa(_saddr(s_thr, zero), tid),
                    s_thr[0],
                    s_thr[1],
                    s_thr[2],
                    zero,
                    _mapa(_saddr(s_mbar, mbar_thr_slot), tid),
                )
        else:
            if tid == zero:
                mbar_t = _saddr(s_mbar, mbar_thr_slot)
                while not _bar_test_wait(mbar_t, zero):
                    pass
            cute.arch.barrier()

        return s_thr[0], s_thr[1], s_thr[2]

    @cute.jit
    def _short_row(
        self, logits, seq_lens, aux_indices, aux_logits, out, row, end, dst, s_hist, s_out,
        s_lkey, s_lcol, s_warp, s_scal, tid,
    ):  # fmt: skip
        """Rank 0 alone, a row of at most top_k columns: every column whose key is at most
        key(-FLT_MAX), in column order, then -1; a row holding a negative NaN runs the ten
        partitions and the merge here."""
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        score = logits[row, None]
        per = cutlass.const_expr(TOP_K // self.T)
        c0 = tid * cutlass.Int32(per)
        if tid == cutlass.Int32(0):
            s_scal[0] = cutlass.Int32(0)
        cute.arch.barrier()
        keep = cute.make_rmem_tensor(cute.make_layout((per,)), cutlass.Int32)
        neg = cutlass.Int32(0)
        local = cutlass.Int32(0)
        for e in cutlass.range_constexpr(per):
            keep[e] = cutlass.Int32(0)
            if c0 + cutlass.Int32(e) < end:
                key = _key(score[c0 + cutlass.Int32(e)])
                if key <= cutlass.Uint32(PAD_KEY):
                    keep[e] = cutlass.Int32(1)
                if key > cutlass.Uint32(NEG_INF_KEY):
                    neg = neg + cutlass.Int32(1)
            local = local + keep[e]
        if neg > cutlass.Int32(0):
            self._count(s_scal, cutlass.Int32(0), neg)
        inclusive = self._warp_scan(local)
        if lane == cutlass.Int32(31):
            s_warp[warp] = inclusive
        cute.arch.barrier()
        if s_scal[0] == cutlass.Int32(0):
            pos, total = self._warp_offsets(s_warp, warp)
            pos = pos + inclusive - local
            for e in cutlass.range_constexpr(per):
                if keep[e] == cutlass.Int32(1):
                    dst[pos] = c0 + cutlass.Int32(e)
                pos = pos + keep[e]
            k = total + tid
            while k < cutlass.Int32(TOP_K):
                dst[k] = cutlass.Int32(-1)
                k = k + cutlass.Int32(self.T)
        else:
            cute.arch.barrier()
            for part in cutlass.range_constexpr(PARTITIONS):
                self._partition(
                    logits, seq_lens, aux_indices, aux_logits, row, cutlass.Int32(part),
                    s_hist, s_out, s_lkey, s_lcol, s_warp, s_scal, tid,
                )  # fmt: skip
                cute.arch.barrier()
            self._merge(
                aux_indices, aux_logits, out, row, s_hist, s_out, s_lkey, s_lcol, s_warp, s_scal,
                tid,
            )  # fmt: skip

    @cute.jit
    def _split_at(self, s_hist, nbins: cutlass.Constexpr[int], t, s_red, s_scal, tid):
        """The CTA's count below bin `t`; its count in it goes to `s_scal[_S_EQN]`."""
        per = cutlass.const_expr(nbins // self.T)
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        base = tid * cutlass.Int32(per)
        below = cutlass.Int32(0)
        for j in cutlass.range_constexpr(per):
            b = base + cutlass.Int32(j)
            v = s_hist[b]
            if b < t:
                below = below + v
            if b == t:
                s_scal[_S_EQN] = v
        below = cute.arch.warp_reduction(below, lambda x, y: x + y)
        if lane == cutlass.Int32(0):
            s_red[warp] = below
        cute.arch.barrier()
        total = cutlass.Int32(0)
        if lane < cutlass.Int32(self.W):
            total = s_red[lane]
        return cute.arch.warp_reduction(total, lambda x, y: x + y)

    # ------------------------------------------------------------------ rank 0's list
    @cute.jit
    def _resolve_list(
        self, n_list, need, pad_in, prefix, shift, a_total, dst, s_hist, s_lkey, s_lcol, s_warp,
        s_thr, s_scal, tid,
    ):  # fmt: skip
        """Rank 0: the digits below `shift` over the gathered list and the `pad_in` pads that
        share the prefix; the winners to `dst` after the `a_total` columns above. Returns how many
        columns it wrote."""
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        pad_key = cutlass.Uint32(PAD_KEY)
        for level in cutlass.range_constexpr(1, 3):
            sh, mask, nbins = LEVELS[level]
            up = cutlass.const_expr(LEVELS[level - 1][0])
            if shift > cutlass.Int32(sh):
                self._clear(s_hist, nbins, tid)
                j = tid
                while j < n_list:
                    key = s_lkey[j]
                    if (key >> up) == (prefix >> up):
                        self._count(s_hist, _digit(key, sh, mask), cutlass.Int32(1))
                    j = j + cutlass.Int32(self.T)
                if (tid == cutlass.Int32(0)) & (pad_in > cutlass.Int32(0)):
                    self._count(s_hist, _digit(pad_key, sh, mask), pad_in)
                cute.arch.barrier()
                t, before, count = self._threshold(s_hist, s_warp, s_thr, nbins, need, tid)
                need = need - before
                prefix = prefix | (cutlass.Uint32(t) << sh)
                if _digit(pad_key, sh, mask) != t:
                    pad_in = cutlass.Int32(0)
                if cutlass.const_expr(level == 2):
                    take = need
                    if count - pad_in < take:
                        take = count - pad_in
                    # Above the threshold key: selected; equal to it: `take` of them.
                    lbase = warp * cutlass.Int32(32)
                    while lbase < n_list:
                        j = lbase + lane
                        live = j < n_list
                        key = prefix
                        col = cutlass.Int32(-1)
                        if live:
                            key = s_lkey[j]
                            col = s_lcol[j]
                        above = live & (key < prefix)
                        share = live & (key == prefix)
                        pos = self._claim(s_scal, _S_OUT, above)
                        if above:
                            dst[a_total + pos] = col
                        slot = self._claim(s_scal, _S_TIE, share)
                        win = share & (slot < take)
                        pos = self._claim(s_scal, _S_OUT, win)
                        if win:
                            dst[a_total + pos] = col
                        lbase = lbase + cutlass.Int32(self.T)
                    cute.arch.barrier()
        return s_scal[_S_OUT]

    # ------------------------------------------------------------------ kernel
    @cute.kernel
    def cluster_kernel(
        self,
        logits: cute.Tensor,
        seq_lens: cute.Tensor,
        aux_indices: cute.Tensor,
        aux_logits: cute.Tensor,
        out: cute.Tensor,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        rank = bid % cutlass.Int32(self.C)
        top_k = cutlass.Int32(TOP_K)
        zero = cutlass.Int32(0)

        smem = SmemAllocator()
        # Local level histogram (4096 at level 0, 1024 at levels 1/2, or D1_BINS on fallback).
        s_hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((D1_BINS,)), 128)
        s_slots = smem.allocate_tensor(cutlass.Int32, cute.make_layout((L0_BINS,)), 128)
        s_out = cute.make_tensor(s_slots.iterator, cute.make_layout((TOP_K,)))
        s_lkey = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((LIST_CAPACITY,)), 128)
        s_lcol = smem.allocate_tensor(cutlass.Int32, cute.make_layout((LIST_CAPACITY,)), 128)
        s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
        s_red = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
        s_thr = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_scal = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SCALARS,)), 16)
        s_fb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_chunk = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4 * self.C,)), 16)
        s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_COUNTERS,)), 16)
        s_order = smem.allocate_tensor(cutlass.Int32, cute.make_layout((MAX_REQUESTS,)), 16)
        s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((_NUM_MBARS,)), 16)

        # Overlap SMEM zeroing with the predecessor's tail (e.g. fp8_paged_mqa_logits PDL).
        i = tid
        while i < cutlass.Int32(L0_BINS):
            s_hist[i] = zero
            i = i + cutlass.Int32(self.T)
        if tid < cutlass.Int32(_SCALARS):
            s_scal[tid] = zero
        if tid < cutlass.Int32(_COUNTERS):
            s_cnt[tid] = zero

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # The clusters take the requests longest first (ties by index): not every cluster of a
        # call fits on the GPU at once, and those it starts late then hold the short rows.
        requests = cute.size(seq_lens, mode=[0])
        if tid < requests:
            mine = seq_lens[tid]
            place = zero
            b = zero
            while b < requests:
                other = seq_lens[b]
                if (other > mine) | ((other == mine) & (b < tid)):
                    place = place + cutlass.Int32(1)
                b = b + cutlass.Int32(1)
            s_order[place] = tid
        cute.arch.barrier()
        slot = bid // cutlass.Int32(self.C)
        row = s_order[slot // cutlass.Int32(self.next_n)] * cutlass.Int32(self.next_n)
        row = row + slot % cutlass.Int32(self.next_n)

        end = self._row_end(logits, seq_lens, row)
        row_addr = logits[row, None].iterator.toint()
        dst = out[row, None]

        if end <= top_k:
            # A short row (a padding dummy among them): rank 0 alone, the others exit.
            if rank == zero:
                self._short_row(
                    logits, seq_lens, aux_indices, aux_logits, out, row, end, dst, s_hist,
                    s_out, s_lkey, s_lcol, s_warp, s_fb, tid,
                )  # fmt: skip
        else:
            # Runtime active-CTA gating inside a single captured graph (never drops below min(C, 8)).
            active_C = cutlass.Int32(self.C)
            log2_C = cutlass.Int32(self.C.bit_length() - 1)
            if cutlass.const_expr(self.C > 8):
                if end <= cutlass.Int32(self.active_c8_max_end):
                    active_C = cutlass.Int32(8)
                    log2_C = cutlass.Int32(3)
                elif cutlass.const_expr(self.C > 16):
                    if end <= cutlass.Int32(_ACTIVE_C16_MAX_END):
                        active_C = cutlass.Int32(16)
                        log2_C = cutlass.Int32(4)

            if (rank < active_C) & (tid == zero):
                peers = active_C - cutlass.Int32(1)
                for lv in cutlass.range_constexpr(3):
                    nbins_lv = cutlass.const_expr(LEVELS[lv][2])
                    per_lv = cutlass.Int32(nbins_lv) >> log2_C
                    m_h = _saddr(s_mbar, _MBAR_HIST + lv)
                    _bar_init(m_h, cutlass.Int32(1))
                    _bar_arrive_expect_tx(m_h, peers * per_lv * cutlass.Int32(4))
                    m_c = _saddr(s_mbar, _MBAR_CHUNK + lv)
                    _bar_init(m_c, cutlass.Int32(1))
                    _bar_arrive_expect_tx(m_c, peers * cutlass.Int32(16))
                    m_t = _saddr(s_mbar, _MBAR_THR + lv)
                    _bar_init(m_t, cutlass.Int32(1))
                    _bar_arrive_expect_tx(m_t, cutlass.Int32(16))
                if rank == zero:
                    _bar_init(_saddr(s_mbar, _MBAR_DONE), peers)
                _fence_mbarrier_init()
            cute.arch.barrier()
            # One entry rendezvous across all C CTAs overlaps with level-0 slice counting and
            # guarantees every active CTA's mbarriers are resident before any DSMEM push.
            cute.arch.cluster_arrive()

            lo = zero
            hi = zero
            pad = zero
            if rank < active_C:
                span = (end + active_C - cutlass.Int32(1)) >> log2_C
                span = (span + cutlass.Int32(7)) // cutlass.Int32(8) * cutlass.Int32(8)
                lo = rank * span
                if lo > end:
                    lo = end
                hi = lo + span
                if hi > end:
                    hi = end
                block = end // cutlass.Int32(PARTITIONS)
                last = end - block * cutlass.Int32(PARTITIONS - 1)
                if block < top_k:
                    pad = cutlass.Int32(PARTITIONS - 1) * (top_k - block)
                if last < top_k:
                    pad = pad + top_k - last

                neg0 = self._count_slice(row_addr, lo, hi, s_hist, 0, cutlass.Uint32(0), tid)
                if neg0 > zero:
                    self._count(s_scal, cutlass.Int32(_S_NEG), neg0)
                pad_d0 = cutlass.const_expr((PAD_KEY >> LEVELS[0][0]) & LEVELS[0][1])
                if (rank == zero) & (tid == zero) & (pad > zero):
                    self._count(s_hist, cutlass.Int32(pad_d0), pad)
                cute.arch.barrier()

            cute.arch.cluster_wait()

            if rank < active_C:
                mode = cutlass.Int32(_NARROW)
                need = top_k
                pad_in = pad
                prefix = cutlass.Uint32(0)
                shift = cutlass.Int32(32)
                a_total = zero  # columns above the prefix, over the row
                my_above = zero  # of them in this slice
                my_eq = zero  # this slice's columns sharing the prefix
                count_cols = zero  # the row's columns sharing the prefix

                for level in cutlass.range_constexpr(3):
                    sh, mask, nbins = LEVELS[level]
                    pad_digit = cutlass.const_expr((PAD_KEY >> sh) & mask)
                    if mode == cutlass.Int32(_NARROW):
                        if cutlass.const_expr(level > 0):
                            self._clear(s_hist, nbins, tid)
                            self._count_slice(row_addr, lo, hi, s_hist, level, prefix, tid)
                            if (rank == zero) & (tid == zero) & (pad_in > zero):
                                self._count(s_hist, cutlass.Int32(pad_digit), pad_in)
                            cute.arch.barrier()
                        rneg, owner_cta, chunk_before, per_cta, per_shift = (
                            self._push_and_reduce_hist(
                                s_hist,
                                s_slots,
                                s_chunk,
                                s_red,
                                s_scal,
                                s_mbar,
                                nbins,
                                level,
                                active_C,
                                log2_C,
                                rank,
                                need,
                                tid,
                            )
                        )
                        if rneg > zero:
                            mode = cutlass.Int32(_FALLBACK)
                        else:
                            t, before, count = self._owner_threshold_bcast(
                                s_slots, s_warp, s_thr, s_mbar, level, owner_cta, chunk_before,
                                per_cta, per_shift, active_C, rank, need, tid,
                            )  # fmt: skip
                            below = self._split_at(s_hist, nbins, t, s_red, s_scal, tid)
                            eq = s_scal[_S_EQN]
                            pads_before = zero
                            if cutlass.Int32(pad_digit) < t:
                                pads_before = pad_in
                            if cutlass.Int32(pad_digit) != t:
                                pad_in = zero
                            if rank == zero:
                                below = below - pads_before
                                eq = eq - pad_in
                            a_total = a_total + before - pads_before
                            need = need - before
                            my_above = my_above + below
                            my_eq = eq
                            count_cols = count - pad_in
                            prefix = prefix | (cutlass.Uint32(t) << sh)
                            shift = cutlass.Int32(sh)
                            if cutlass.const_expr(level == 2):
                                mode = cutlass.Int32(_DIRECT)
                            else:
                                if count_cols <= cutlass.Int32(GATHER_CAPACITY):
                                    mode = cutlass.Int32(_GATHER)

                if mode == cutlass.Int32(_FALLBACK):
                    part = rank
                    while part < cutlass.Int32(PARTITIONS):
                        self._partition(
                            logits, seq_lens, aux_indices, aux_logits, row, part,
                            s_hist, s_out, s_lkey, s_lcol, s_warp, s_fb, tid,
                        )  # fmt: skip
                        cute.arch.barrier()
                        part = part + active_C
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier()
                    if rank != zero:
                        if tid == zero:
                            _bar_arrive_cluster(_mapa(_saddr(s_mbar, _MBAR_DONE), zero))
                    else:
                        if tid == zero:
                            mbar_d = _saddr(s_mbar, _MBAR_DONE)
                            while not _bar_test_wait(mbar_d, zero):
                                pass
                        cute.arch.barrier()
                        self._merge(
                            aux_indices, aux_logits, out, row, s_hist, s_out, s_lkey, s_lcol,
                            s_warp, s_fb, tid,
                        )  # fmt: skip
                else:
                    gather = mode == cutlass.Int32(_GATHER)
                    if tid == zero:
                        if my_above > zero:
                            s_scal[_S_BASE_A] = _atom_add_cluster(
                                _mapa(_saddr(s_cnt, _C_ABOVE), zero), my_above
                            )
                        if my_eq > zero:
                            cslot = cutlass.Int32(_C_TIE)
                            if gather:
                                cslot = cutlass.Int32(_C_LIST)
                            s_scal[_S_BASE_E] = _atom_add_cluster(
                                _mapa(_saddr(s_cnt, cslot), zero), my_eq
                            )
                    cute.arch.barrier()
                    take = need
                    if count_cols < take:
                        take = count_cols
                    emit_eq = (my_eq > zero) & (gather | (s_scal[_S_BASE_E] < take))
                    if (my_above > zero) | emit_eq:
                        self._emit_slice(
                            row_addr, lo, hi, prefix, shift, gather, take, a_total, dst, s_lkey,
                            s_lcol, s_scal, tid,
                        )  # fmt: skip
                        if gather:
                            _fence_acq_rel_cluster()
                    cute.arch.barrier()
                    if rank != zero:
                        if tid == zero:
                            _bar_arrive_cluster(_mapa(_saddr(s_mbar, _MBAR_DONE), zero))
                    else:
                        if tid == zero:
                            mbar_d = _saddr(s_mbar, _MBAR_DONE)
                            while not _bar_test_wait(mbar_d, zero):
                                pass
                        cute.arch.barrier()
                        written = take
                        if gather:
                            written = self._resolve_list(
                                s_cnt[_C_LIST], need, pad_in, prefix, shift, a_total, dst,
                                s_hist, s_lkey, s_lcol, s_warp, s_thr, s_scal, tid,
                            )  # fmt: skip
                        k = a_total + written + tid
                        while k < top_k:
                            dst[k] = cutlass.Int32(-1)
                            k = k + cutlass.Int32(self.T)

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        seq_lens: cute.Tensor,
        aux_indices: cute.Tensor,
        aux_logits: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = cute.size(logits, mode=[0])
        self.cluster_kernel(logits, seq_lens, aux_indices, aux_logits, out).launch(
            grid=(rows * self.C, 1, 1),
            block=(self.T, 1, 1),
            cluster=(self.C, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
            use_pdl=self.use_pdl,
        )


ClusterRadixTopkDecodeKernel.cluster_kernel.set_name_prefix(
    ClusterRadixTopkDecodeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
