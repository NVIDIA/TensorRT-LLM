# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ===========================================================================
# ==== family: regclus =========================================
# ===========================================================================
"""gvr_reg_clus — CLUSTERED register-resident GVR: the register algorithm
(T = GMIN directly, one float-space histogram, one register sweep) run
across a cluster of CS CTAs; per-CTA instruction stream intentionally
identical to the single-CTA reg path plus two hardware cluster barriers and
CS DSMEM reads per bin. Signedness rule applied at every unsigned
compare/shift in/after dynamic loops.

Template knobs (CUDA `gvr_reg_clus<BLK,VPT,CS>`, all instantiations
BLK=BLKC=1024): ctor args of :class:`GvrRegClusKernel`. Runtime args mirror
the CUDA `(n, npad, k)` — npad/k come from tensor shapes, so only `n` crosses
the ABI. Launch: grid=(CS, b), cluster=(CS,1,1), block=1024, dynamic smem
45,056 B (+512 B static-mirror prelude), `__launch_bounds__(1024,1)` ==
min_blocks_per_mp=1 -> 64-register wall.

Shared-memory map (single dynamic window, word offsets; the CUDA static
__shared__ block folded into the first 512 B — byte-identical layout in every
CTA, a mapa/DSMEM requirement):

    [0..5]        s_res   (shared slot map RES_B/M/ABOVE/TOT/B2/B3)
    [6..7]        s_cnt   (s_o1, s_o2)
    [8..9]        s_kmm   (s_kmin, s_kmax — Uint32)
    [16..16+32)   ws      (scan_cross_w workspace)
    [48..48+32)   wmn     (Uint32 warp min partials)
    [80..80+32)   wmx     (Uint32 warp max partials)
    [128..1152)   hist    (this CTA's raw counts)
    [1152..2176)  mrg     (cluster totals -> per-CTA global write cursors)
    [2176..3200)  hoff    (this CTA's rank-exclusive bin offset)
    [3200..7296)  ck      (crossing keys, Uint32, CMPC=4096 slots)
    [7296..11392) ci      (crossing indices, Int32, CMPC slots)

Launch smem = 45,568 B (compile-time constant -> plain int at .launch();
MINB==1 so the _build_kernel_attrs carveout path is not taken and the reg
family's _no_carveout workaround is unnecessary here).
"""

from typing import Any, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import arith as mlir_arith
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import math as mlir_math
from cutlass.cutlass_dsl import dsl_user_op

# The shared device units, the main family and the families before this one, from the module that
# re-exports this one (``C`` as in that module, where it is the module itself).
try:
    from ..comm import lamport_ar as _lam
    from . import dsa_key_shard_prune as _ks
    from . import gvr_topk_decode as C
except ImportError:  # standalone dir
    import gvr_topk_decode as C

    _ks = None
    _lam = None

RES_ABOVE = C.RES_ABOVE
RES_B = C.RES_B
RES_M = C.RES_M
SENT_HI = C.SENT_HI
SENT_LO = C.SENT_LO
_POS_INF = C._POS_INF
_NAN = float("nan")
_cluster_sync_aligned = C._cluster_sync_aligned
_ld_shared_cluster_i32 = C._ld_shared_cluster_i32
_mapa_shared_cluster_addr = C._mapa_shared_cluster_addr
_st_shared_cluster_i32 = C._st_shared_cluster_i32
atomic_add_cta = C.atomic_add_cta
atomic_max_cta = C.atomic_max_cta
atomic_min_cta = C.atomic_min_cta
ballot = C.ballot
clz_i32 = C.clz_i32
f2u_rz = C.f2u_rz
f32_of_u32 = C.f32_of_u32
ffs_m1 = C.ffs_m1
find_cross = C.find_cross
fkey = C.fkey
g2r_atom_f32 = C.g2r_atom_f32
invkey = C.invkey
ld_g_f32x4 = C.ld_g_f32x4
ld_g_i32 = C.ld_g_i32
ldg_f32 = C.ldg_f32
popc = C.popc
scan_cross_w = C.scan_cross_w
u32_of_f32 = C.u32_of_f32
warp_add_i32 = C.warp_add_i32
warp_max_u32 = C.warp_max_u32
warp_min_u32 = C.warp_min_u32


# ---- constants --------------------------------------------------------------
NB__regclus = 1024  # histogram bins; == BLKC here
LNB = 10  # log2(NB__regclus) — reg_clus narrowing shift
QUADC__regclus = 96  # O(mc^2) rank gate
CMPC = 4096  # crossing slots PER CTA (pow2)
LCMPC = 12  # log2(CMPC)
BLKC = 1024  # CTA size

STATIC_WORDS__regclus = 128  # DSL smem prelude (static-__shared__ mirror)
STATIC_BYTES__regclus = STATIC_WORDS__regclus * 4
DYN_SMEM_BYTES = (3 * NB__regclus + 2 * CMPC) * 4  # 45,056
SMEM_BYTES = STATIC_BYTES__regclus + DYN_SMEM_BYTES  # 45,568

# word offsets into the shared window (module docstring)
W_HIST = STATIC_WORDS__regclus
W_MRG = STATIC_WORDS__regclus + NB__regclus
W_HOFF = STATIC_WORDS__regclus + 2 * NB__regclus
W_CK = STATIC_WORDS__regclus + 3 * NB__regclus
W_CI = STATIC_WORDS__regclus + 3 * NB__regclus + CMPC

_NEG_INF__regclus = float("-inf")


# ---------------------------------------------------------------------------
# module-local FP/util spellings (same forms as the reg family)
# ---------------------------------------------------------------------------
@dsl_user_op
def _fmaf__regclus(a, b, c, *, loc=None, ip=None):
    """CUDA fmaf: single fma.rn.f32 (classify == emit bit-exact)."""
    return cutlass.Float32(
        mlir_math.fma(
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            fastmath=mlir_arith.FastMathFlags.none,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _umin_u32__regclus(a, b):
    """unsigned min(a, b) — CUDA min() on the bin clamp (IMNMX)."""
    r = a
    if b < a:
        r = b
    return r


@cute.jit
def _fabsf__regclus(x):
    """|x| via sign-bit clear (exact, matches fabsf)."""
    return f32_of_u32(u32_of_f32(x) & cutlass.Uint32(0x7FFFFFFF))


def _smem_view__regclus(dtype, sbase, word_off: int, length: int, align: int = 16):
    """Typed tensor view at a constexpr word offset into the smem window."""
    p = cute.make_ptr(
        dtype, sbase + cutlass.Int32(word_off * 4), cute.AddressSpace.smem, assumed_align=align
    )
    return cute.make_tensor(p, cute.make_layout((length,)))


def _val__regclus(frags, s: int):
    """val[s] accessor over the float4[VPT] register batch (constexpr s)."""
    return frags[s // 4][s % 4]


@cute.jit
def _cluster_histogram_bin(address, lane, rank, cluster_size: cutlass.Constexpr):
    counts = []
    for peer in cutlass.range_constexpr(cluster_size):
        remote = _mapa_shared_cluster_addr(address + lane * 4, cutlass.Int32(peer))
        counts.append(_ld_shared_cluster_i32(remote))
    total = cutlass.Int32(0)
    before_rank = cutlass.Int32(0)
    for peer in cutlass.range_constexpr(cluster_size):
        total += counts[peer]
        if rank > peer:
            before_rank += counts[peer]
    return total, before_rank


@cute.jit
def _find_cluster_bin(count, before_rank, target, lane):
    suffix = C.warp_suffix_scan_add(count, lane)
    crossing = C.hi_bit_or_zero(ballot(suffix >= target))
    above = cute.arch.shuffle_sync(suffix - count, crossing)
    population = cute.arch.shuffle_sync(count, crossing)
    earlier_above = cutlass.Int32(
        warp_add_i32(cutlass.select_(lane > crossing, before_rank, cutlass.Int32(0)))
    )
    earlier_equal = cute.arch.shuffle_sync(before_rank, crossing)
    return crossing, above, population, earlier_above, earlier_equal


@cute.jit
def _cluster_crossing_32x32(
    rank,
    tid,
    lane,
    warp,
    hist,
    coarse,
    cursors,
    result,
    hist_addr,
    coarse_addr,
    target,
    cluster_size: cutlass.Constexpr,
    threads: cutlass.Constexpr,
):
    """Find the exact cutoff and preceding CTAs' output offsets in a 1,024-bin histogram."""
    cute.arch.barrier()
    subtotal = cutlass.Int32(warp_add_i32(hist[tid]))
    if lane == 0:
        coarse[warp] = subtotal
    if cutlass.const_expr(threads < NB__regclus):
        # Whole warps own the remaining groups of 32 bins.
        if tid + threads < NB__regclus:
            upper = cutlass.Int32(warp_add_i32(hist[tid + threads]))
            if lane == 0:
                coarse[warp + threads // 32] = upper
    _cluster_sync_aligned()
    if warp == 0:
        total, prefix = _cluster_histogram_bin(coarse_addr, lane, rank, cluster_size)
        group, above_group, _, earlier_groups, _ = _find_cluster_bin(total, prefix, target, lane)
        # Only this group of 32 original bins can contain the cutoff.
        fine, fine_prefix = _cluster_histogram_bin(
            hist_addr + group * 128, lane, rank, cluster_size
        )
        bin_in_group, above_bin, matches, earlier_bins, earlier_matches = _find_cluster_bin(
            fine, fine_prefix, target - above_group, lane
        )
        if lane == 0:
            result[RES_B] = group * 32 + bin_in_group
            result[RES_M] = matches
            result[RES_ABOVE] = above_group + above_bin
            cursors[0] = earlier_groups + earlier_bins
            cursors[1] = earlier_matches
    cute.arch.barrier()


@cute.jit
def _scan_cluster_histogram(
    rank,
    tid,
    lane,
    warp,
    hist,
    merged,
    cursors,
    result,
    warp_scratch,
    prefix_scratch,
    hist_addr,
    coarse_addr,
    target,
    threads: cutlass.Constexpr,
    cluster_size: cutlass.Constexpr,
    scan_32x32: cutlass.Constexpr,
):
    if cutlass.const_expr(scan_32x32):
        _cluster_crossing_32x32(
            rank,
            tid,
            lane,
            warp,
            hist,
            merged,
            cursors,
            result,
            hist_addr,
            coarse_addr,
            target,
            cluster_size,
            threads,
        )
        return cursors[0], cursors[1]
    else:
        _cluster_sync_aligned()
        for part in cutlass.range_constexpr(NB__regclus // threads):
            bucket = tid + cutlass.Int32(part * threads)
            total, before_rank = _cluster_histogram_bin(hist_addr, bucket, rank, cluster_size)
            merged[bucket] = total
            cursors[bucket] = before_rank
        cute.arch.barrier()
        scan_cross_w(merged, warp_scratch, target, tid, result, blk=threads, nb=NB__regclus)
        cute.arch.barrier()
        crossing = result[RES_B]
        preceding = cutlass.Int32(0)
        for part in cutlass.range_constexpr(NB__regclus // threads):
            bucket = tid + cutlass.Int32(part * threads)
            if bucket > crossing:
                preceding += cursors[bucket]
        warp_sum = cutlass.Int32(warp_add_i32(preceding))
        if lane == 0:
            prefix_scratch[warp] = warp_sum
        cute.arch.barrier()
        value = cutlass.Int32(0)
        if lane < threads // 32:
            value = prefix_scratch[lane]
        return cutlass.Int32(warp_add_i32(value)), cursors[crossing]


@dsl_user_op
def _red_cluster_or(address, bits, *, loc=None, ip=None):
    args = [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (address, bits)]
    llvm.inline_asm(
        None,
        args,
        "red.relaxed.cluster.shared::cluster.or.b32 [$0],$1;",
        "r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _set_winner(
    bitmap_address,
    token,
    vectors: cutlass.Constexpr,
    stripe,
    origin,
    local_owner: cutlass.Constexpr,
):
    """Mark the token in the bitmap covering its contiguous portion of the row."""
    if cutlass.const_expr(vectors == 3):
        owner = origin
        if cutlass.const_expr(not local_owner):
            owner = token // 12288
            if stripe == 4096:
                owner = token >> 12
            elif stripe == 8192:
                owner = token >> 13
        word = bitmap_address + ((token - owner * stripe) >> 5) * 4
    else:
        width = cutlass.const_expr(4096 * vectors)
        word = bitmap_address + ((token % width) >> 5) * 4
        owner = origin if cutlass.const_expr(local_owner) else token // width
    bit = cutlass.Int32(1) << (token & 31)
    _red_cluster_or(_mapa_shared_cluster_addr(word, owner), bit)


@cute.jit
def _map_pool(tab, req, tok, page_stride, layer_offset):
    value = cutlass.Int32(-1)
    if (tok >= 0) & ((tok >> 6) < cutlass.Int32(tab.shape[1])):
        pg = tab[req, tok >> 6]
        if pg >= 0:
            value = pg * page_stride + layer_offset + (tok & 63)
    return value


@cute.jit
def _write_ordered_pool_rows(
    bitmap_address,
    tail,
    tab,
    out,
    row,
    page_stride,
    layer_offset,
    rank,
    tid,
    vectors: cutlass.Constexpr,
    cs: cutlass.Constexpr,
    stripe,
):
    """Scan local winner words and earlier CTA populations to emit pool rows in token order."""
    words = cutlass.const_expr(128 * vectors)
    bitmap = _smem_view__regclus(cutlass.Int32, bitmap_address, 0, words)
    warp_sums = _smem_view__regclus(cutlass.Int32, tail, 0, 32)
    bits = cutlass.Int32(0)
    if tid < words:
        bits = bitmap[tid]
    count = popc(bits)
    run = C.warp_incl_scan_add(count, tid & 31)
    lane = tid & 31
    warp = tid >> 5
    if lane == 31:
        warp_sums[warp] = run
    cute.arch.barrier()
    if warp == 0:
        v = warp_sums[lane]
        tot = C.warp_incl_scan_add(v, lane)
        warp_sums[lane] = tot - v
        if lane == 31:
            _smem_view__regclus(cutlass.Int32, tail, 32, 1)[0] = tot
    _cluster_sync_aligned()
    prev = cutlass.Int32(0)
    for peer in cutlass.range_constexpr(cs):
        c = _ld_shared_cluster_i32(_mapa_shared_cluster_addr(tail + 128, cutlass.Int32(peer)))
        if rank > peer:
            prev += c
    place = prev + warp_sums[warp] + run - count
    if bits != 0:
        first = rank * stripe + tid * 32
        page = cutlass.Int32(-1)
        if (first >> 6) < tab.shape[1]:
            page = tab[row // 8, first >> 6]
        base = page * page_stride + layer_offset + (first & 63)
        while bits != 0:
            bit = ffs_m1(bits)
            v = cutlass.Int32(-1)
            if page >= 0:
                v = base + bit
            out[row, place] = v
            place += 1
            bits = bits & (bits - 1)
    _cluster_sync_aligned()


class GvrRegClusKernel:
    """gvr_reg_clus<BLK, VPT, CS, K>; K specializes only hint-slot unrolling."""

    def __init__(
        self,
        tpl: tuple[int, int, int, int],
        varlen: bool = False,
        next_n: int = 1,
        cr_shift: int = 0,
        hint_free: bool = False,
        adaptive_local: bool = False,
        use_pdl: bool = False,
        pool_rows: bool = False,
    ) -> None:
        blk, vpt, cs, k = tpl
        assert 0 < k <= 2 * blk, "reg_clus supports at most two hint slots per thread"
        self.pool_rows = pool_rows
        if pool_rows and not (
            varlen
            and hint_free
            and use_pdl
            and next_n == 8
            and cr_shift == 0
            and tuple(tpl) in ((1024, 2, 8, 2048), (1024, 3, 8, 2048), (1024, 4, 8, 2048))
            and adaptive_local == (vpt == 4)
        ):
            raise ValueError("Ordered pool rows require the bounded eight-row register selector")
        self.shared_bytes = SMEM_BYTES + (4 * (128 * vpt + 36) if pool_rows else 0)
        self.top_k = k
        assert blk == BLKC, "all instantiations BLK=BLKC=1024"
        assert (vpt in (1, 2, 4) or (pool_rows and vpt == 3)) and cs in (2, 4, 8)
        self.blk = blk
        self.vpt = vpt
        self.cs = cs
        # per-row varlen mode (production heuristicTopKDecode contract, same
        # semantics as GvrMainKernel): n is re-derived PER ROW in-kernel from
        # a device kv_lens tensor; the scalar n launch arg becomes the
        # envelope clamp bound. next_n / cr_shift are compile-time.
        self.varlen = bool(varlen)
        self.next_n = int(next_n)
        self.cr_shift = int(cr_shift)
        if self.varlen:
            assert self.next_n >= 1 and self.cr_shift in (0, 2)
        # hint-free: P0 samples K values in uniform contiguous blocks instead of the hint
        self.hint_free = bool(hint_free)
        self.use_pdl = use_pdl
        self.adaptive_local = adaptive_local
        if adaptive_local and (
            not varlen or cr_shift != 0 or next_n != 8 or (blk, vpt, cs, k) != (1024, 4, 8, 2048)
        ):
            raise ValueError(
                "Adaptive local selection requires an eight-row, eight-CTA Top-2048 launch"
            )
        self.S = vpt * 4
        self.span = blk * vpt  # float4 per CTA

    # ------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        n: cutlass.Int32,
        page_stride: cutlass.Int32,
        layer_offset: cutlass.Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.adaptive_local):
            _, row, _ = cute.arch.block_idx()
            row_length = kv_lens[row // self.next_n] - self.next_n + row % self.next_n + 1
            if row_length <= 65536:
                self._select(logits, pre_idx, kv_lens, out, n, 2, page_stride, layer_offset)
            else:
                self._select(logits, pre_idx, kv_lens, out, n, 4, page_stride, layer_offset)
        else:
            self._select(logits, pre_idx, kv_lens, out, n, self.vpt, page_stride, layer_offset)

    @cute.jit
    def _emit(
        self,
        out_row,
        slot,
        token,
        bitmap_address,
        vectors: cutlass.Constexpr,
        stripe,
        rank,
        local_owner: cutlass.Constexpr,
    ):
        if cutlass.const_expr(self.pool_rows):
            _set_winner(bitmap_address, token, vectors, stripe, rank, local_owner)
        else:
            out_row[slot] = token

    @cute.jit
    def _select(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        n: cutlass.Int32,
        vectors: cutlass.Constexpr[int],
        page_stride: cutlass.Int32,
        layer_offset: cutlass.Int32,
    ):
        BLK = cutlass.const_expr(self.blk)
        VPT = cutlass.const_expr(vectors)
        CS = cutlass.const_expr(self.cs)
        S = cutlass.const_expr(vectors * 4)
        NW = cutlass.const_expr(self.blk // 32)
        # Keep tensor shapes dynamic: specializing selection arithmetic can
        # regress the exact-rescue path. Static K only controls slot unrolling.
        K = cutlass.const_expr(self.top_k)
        HINT_SLOTS = cutlass.const_expr((K + self.blk - 1) // self.blk)

        ma = cutlass.Int32(0)
        v1 = cutlass.Int32(0)
        tid, _, _ = cute.arch.thread_idx()
        rank, row, _ = cute.arch.block_idx()  # bx=rank
        lane = tid & cutlass.Int32(31)
        dw = tid >> cutlass.Int32(5)  # DET SLOTS: warp index

        # ============ per-row varlen prologue — shared contract lives in ======
        # GvrMainKernel's prologue (per-row n from kv_lens, clamped to the
        # envelope arg; the launcher admits this family only when the envelope
        # fits its capacity window). Pure functions of `row` keep the body
        # guard and cluster barriers cluster-uniform. Short rows (n <= k):
        # rank 0 emits identity + (-1) and the body is SKIPped — a zero-work
        # pass would reach the crossing-overflow emitter and poison the output.
        short = cutlass.Int32(0)
        prow = row
        if cutlass.const_expr(self.varlen):
            kq = (
                cutlass.Int32(out.shape[1])
                if cutlass.const_expr(self.pool_rows)
                else cutlass.Int32(pre_idx.shape[1])
            )
            req = row // cutlass.Int32(self.next_n)
            rr = row % cutlass.Int32(self.next_n)
            prow = req
            kvl = kv_lens[req]
            nv = (kvl - cutlass.Int32(self.next_n) + rr + cutlass.Int32(1)) >> cutlass.Int32(
                self.cr_shift
            )
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv > n:
                nv = n
            if nv <= kq:
                short = cutlass.Int32(1)
            if short == cutlass.Int32(0):
                n = nv
            if short != cutlass.Int32(0):
                if rank == cutlass.Int32(0):
                    for h in cutlass.range_constexpr(HINT_SLOTS):
                        th = tid + cutlass.Int32(h * self.blk)
                        if th < kq:
                            ov = cutlass.Int32(-1)
                            if th < nv:
                                ov = th
                            if cutlass.const_expr(self.pool_rows):
                                ov = _map_pool(pre_idx, req, ov, page_stride, layer_offset)
                            out[row, th] = ov

        # ------------------------------------------------------------------
        # Predeclarations (DSL AST rule: every scalar (re)assigned under a
        # dynamic if/while must pre-exist with a stable type; constant inits
        # are dead-coded).
        # ------------------------------------------------------------------
        i = cutlass.Int32(0)
        j = cutlass.Int32(0)
        rnk = cutlass.Int32(0)
        tinc = cutlass.Int32(0)
        mc = cutlass.Int32(0)
        idx = cutlass.Int32(0)
        lim1 = cutlass.Int32(0)
        aboveC = cutlass.Int32(0)
        needC = cutlass.Int32(0)
        mm = cutlass.Int32(0)
        lev = cutlass.Int32(0)
        done = cutlass.Int32(0)
        b2w = cutlass.Int32(0)
        sh2 = cutlass.Int32(0)
        b_lv = cutlass.Int32(0)
        it = cutlass.Int32(0)
        it2 = cutlass.Int32(0)
        idv = cutlass.Int32(0)
        q1f = cutlass.Int32(0)
        q2f = cutlass.Int32(0)
        n1 = cutlass.Int32(0)
        n2 = cutlass.Int32(0)
        b1 = cutlass.Int32(0)
        b2 = cutlass.Int32(0)
        p1e = cutlass.Int32(0)
        p2e = cutlass.Int32(0)
        lml = cutlass.Int32(0)
        nA = cutlass.Int32(0)
        nT = cutlass.Int32(0)
        tie_m = cutlass.Int32(0)
        pv0 = cutlass.Int32(-1)
        pv1 = cutlass.Int32(-1)
        okc = cutlass.Int32(0)
        whole = cutlass.Int32(0)
        degen = cutlass.Int32(0)
        tot_a = cutlass.Int32(0)
        uk = cutlass.Uint32(0)
        uq = cutlass.Uint32(0)
        vq = cutlass.Uint32(0)
        kv = cutlass.Uint32(0)
        rlo = cutlass.Uint32(0)
        rhi = cutlass.Uint32(0)
        d2 = cutlass.Uint32(0)
        unar = cutlass.Uint32(0)
        bnn = cutlass.Uint32(0)
        nlo = cutlass.Uint32(0)
        uke = cutlass.Uint32(0)
        bn = cutlass.Uint32(0)
        ethr = cutlass.Int64(0)
        tval = cutlass.Float32(_NEG_INF__regclus)
        qv = cutlass.Float32(0.0)

        if short == cutlass.Int32(0):
            npad = cutlass.Int32(logits.shape[1])  # noqa: F841
            k = (
                cutlass.Int32(out.shape[1])
                if cutlass.const_expr(self.pool_rows)
                else cutlass.Int32(pre_idx.shape[1])
            )
            out_row = out[row, None]
            x_addr = logits[row, None].iterator.toint()  # Int64 gmem byte base
            p_addr = pre_idx[prow, None].iterator.toint()  # request-level under varlen

            # ---- shared-memory window (map in module docstring) ----
            sptr = cute.arch.get_dyn_smem(cutlass.Int32, alignment=16)
            sbase = sptr.toint()  # Int32 shared addr
            bitmap_address = cutlass.Int32(0)
            row_counts_address = cutlass.Int32(0)
            if cutlass.const_expr(self.pool_rows):
                bitmap_address = sbase + cutlass.Int32(SMEM_BYTES)
                row_counts_address = bitmap_address + cutlass.Int32(4 * 128 * self.vpt)
                bitmap = _smem_view__regclus(cutlass.Int32, bitmap_address, 0, 128 * vectors)
                if tid < 128 * vectors:
                    bitmap[tid] = cutlass.Int32(0)

            s_res = _smem_view__regclus(cutlass.Int32, sbase, 0, 6)
            s_cnt = _smem_view__regclus(cutlass.Int32, sbase, 6, 2)  # [0]=s_o1 [1]=s_o2
            s_kmm = _smem_view__regclus(cutlass.Uint32, sbase, 8, 2)  # [0]=s_kmin [1]=s_kmax
            s_ws = _smem_view__regclus(cutlass.Int32, sbase, 16, 32)
            s_wmn = _smem_view__regclus(cutlass.Uint32, sbase, 48, 32)
            s_wmx = _smem_view__regclus(cutlass.Uint32, sbase, 80, 32)
            s_dw = _smem_view__regclus(
                cutlass.Int32, sbase, 16, 64
            )  # DET SLOTS: per-warp class counts (aliases ws+wmn)
            s_dx = _smem_view__regclus(
                cutlass.Int32, sbase, 80, 32
            )  # DET SLOTS: per-warp hoff partials (aliases wmx)
            s_hist = _smem_view__regclus(cutlass.Int32, sbase, W_HIST, NB__regclus)
            s_mrg = _smem_view__regclus(cutlass.Int32, sbase, W_MRG, NB__regclus)
            s_hoff = _smem_view__regclus(cutlass.Int32, sbase, W_HOFF, NB__regclus)
            s_ck = _smem_view__regclus(cutlass.Uint32, sbase, W_CK, CMPC)
            s_ci = _smem_view__regclus(cutlass.Int32, sbase, W_CI, CMPC, align=4)
            # raw byte bases for DSMEM (mapa) addressing
            hist_addr = sbase + cutlass.Int32(W_HIST * 4)
            ck_addr = sbase + cutlass.Int32(W_CK * 4)
            ci_addr = sbase + cutlass.Int32(W_CI * 4)

            n4 = n >> cutlass.Int32(2)
            ntail = n - (n4 << cutlass.Int32(2))
            stripe = cutlass.Int32(4 * BLK * vectors)
            if cutlass.const_expr(self.pool_rows and vectors == 3):
                # Each CTA owns up to three float4 vectors per lane; short rows use one or two.
                stripe = ((n + 32767) >> 15) << 12
            base4 = (rank * stripe) >> 2
            tix = (n4 << cutlass.Int32(2)) + tid  # CUDA `tidx`

            if cutlass.const_expr(self.pool_rows and vectors == 3):
                n4 = cutlass.min(n4, base4 + (stripe >> 2))

            # ---- P0: redundant hint gather, EVERY CTA (ceil(K/BLK) slots).
            # One coalesced word per thread per slot, NO cluster barrier —
            # GMIN/GMAX identical everywhere by construction.
            if cutlass.const_expr(self.hint_free):
                # Uniformly sample across [0, n) using all 1024 threads (16 x 64-element
                # endpoint-inclusive blocks when HINT_SLOTS == 1, or K blocks when HINT_SLOTS == 2)
                # so GMIN/GMAX brackets the top-K tightly even when k <= 256 (e.g. local_k=192/256).
                if cutlass.const_expr(HINT_SLOTS == 1):
                    if n >= cutlass.Int32(1024):
                        pv0 = (
                            (tid // cutlass.Int32(64)) * (n - cutlass.Int32(64))
                        ) // cutlass.Int32(15) + (tid & cutlass.Int32(63))
                    elif tid < n:
                        pv0 = tid
                else:
                    if tid < k:
                        pv0 = tid
                    if tid + cutlass.Int32(self.blk) < k:
                        pv1 = tid + cutlass.Int32(self.blk)
                    if k == cutlass.Int32(2048):
                        sample_blocks = k // cutlass.Int32(64)
                        if tid < k:
                            pv0 = ((tid // cutlass.Int32(64)) * (n - cutlass.Int32(64))) // (
                                sample_blocks - cutlass.Int32(1)
                            ) + tid % cutlass.Int32(64)
                        sample_id = tid + cutlass.Int32(self.blk)
                        if sample_id < k:
                            pv1 = ((sample_id // cutlass.Int32(64)) * (n - cutlass.Int32(64))) // (
                                sample_blocks - cutlass.Int32(1)
                            ) + sample_id % cutlass.Int32(64)
            else:
                if tid < k:
                    pv0 = ld_g_i32(p_addr, tid)
                if cutlass.const_expr(HINT_SLOTS == 2):
                    if tid + cutlass.Int32(self.blk) < k:
                        pv1 = ld_g_i32(p_addr, tid + cutlass.Int32(self.blk))

            # ---- P1: row load — predicated flat float4[VPT] batch (the CUDA
            # has NO exact-fit peel here, guard is per-load). Issue all loads
            # first, then -INFINITY-fill missed slots.
            atom128 = g2r_atom_f32(128, invariant=True)
            frags = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(VPT)]
            for u in cutlass.range_constexpr(VPT):
                i = base4 + tid + cutlass.Int32(u * self.blk)
                if i < n4:
                    ld_g_f32x4(atom128, x_addr, i, frags[u])
            for u in cutlass.range_constexpr(VPT):
                i = base4 + tid + cutlass.Int32(u * self.blk)
                if i >= n4:  # -INFINITY fill
                    for z in cutlass.range_constexpr(4):
                        frags[u][z] = cutlass.Float32(_NEG_INF__regclus)
            # tail element: rank 0 only
            if rank == cutlass.Int32(0):
                if tid < ntail:
                    tval = ldg_f32(x_addr, tix)

            # ---- P2: init. NB__regclus == BLK -> single-pass hist clear.
            if tid == cutlass.Int32(0):
                s_cnt[0] = cutlass.Int32(0)
                s_cnt[1] = cutlass.Int32(0)
            for z in cutlass.range_constexpr(NB__regclus // self.blk):
                s_hist[tid + cutlass.Int32(z * self.blk)] = cutlass.Int32(0)

            # ---- P3: GMIN/GMAX from the hint, ONE barrier fold.
            lmin = cutlass.Uint32(0xFFFFFFFF)
            lmax = cutlass.Uint32(0)
            if cutlass.Uint32(pv0) < cutlass.Uint32(n):
                uk = fkey(ldg_f32(x_addr, pv0))  # __ldg(X+pv0)
                lmin = uk
                lmax = uk
            if cutlass.const_expr(HINT_SLOTS == 2):
                if cutlass.Uint32(pv1) < cutlass.Uint32(n):
                    uk = fkey(ldg_f32(x_addr, pv1))
                    if uk < lmin:
                        lmin = uk
                    if uk > lmax:
                        lmax = uk
            lmin = warp_min_u32(lmin)
            lmax = warp_max_u32(lmax)
            if lane == cutlass.Int32(0):
                s_wmn[tid >> cutlass.Int32(5)] = lmin
                s_wmx[tid >> cutlass.Int32(5)] = lmax
            cute.arch.barrier()  # warp partials published
            a = cutlass.Uint32(0xFFFFFFFF)
            c = cutlass.Uint32(0)
            if lane < cutlass.Int32(NW):
                a = cutlass.Uint32(s_wmn[lane])
                c = cutlass.Uint32(s_wmx[lane])
            lmin = warp_min_u32(a)
            lmax = warp_max_u32(c)
            Tv = invkey(lmin)
            GMAX = invkey(lmax)

            # ---- collapse guard, NaN-safe. Reject infinite width as well:
            # otherwise SC becomes zero and can collapse +inf into a finite
            # histogram bin.
            okc = cutlass.Int32(0)
            if Tv < GMAX:
                w_ = GMAX - Tv
                if w_ > cutlass.Float32(1e-30) and w_ < cutlass.Float32(3.4e38):
                    okc = cutlass.Int32(1)
            if okc == cutlass.Int32(0):
                Tv = cutlass.Float32(SENT_LO)
                GMAX = cutlass.Float32(SENT_HI)

            # ---- bin transform constants: branchless trash bin.
            WD = (GMAX - Tv) * cutlass.Float32(1.0 / float(NB__regclus - 2))
            wsel = cutlass.Float32(1e-30)
            if WD > cutlass.Float32(0.0):
                wsel = WD
            # MUFU.RCP spelling (mirrors the reg family's site):
            # wsel >= 1e-30 finite; bucketing is SC-invariant for any SC > 0.
            SC = cute.arch.rcp_approx(wsel)
            CQ0 = cutlass.Float32(1.0) - Tv * SC
            CQ = CQ0 + cutlass.Float32(1e-6) * (_fabsf__regclus(CQ0) + cutlass.Float32(1.0))

            if okc != cutlass.Int32(0) or cutlass.const_expr(not self.hint_free):
                if cutlass.const_expr(self.use_pdl):
                    # Count out-of-row float4s and absent scalar tails once per CTA.
                    for u in cutlass.range_constexpr(VPT):
                        if base4 + tid + u * BLK < n4:
                            for e in cutlass.range_constexpr(4):
                                value = _fmaf__regclus(frags[u][e], SC, CQ)
                                bucket = _umin_u32__regclus(
                                    f2u_rz(value), cutlass.Uint32(NB__regclus - 1)
                                )
                                atomic_add_cta(
                                    s_hist.iterator + cutlass.Int32(bucket), cutlass.Int32(1)
                                )
                    if rank == 0 and tid < ntail:
                        value = _fmaf__regclus(tval, SC, CQ)
                        bucket = _umin_u32__regclus(f2u_rz(value), cutlass.Uint32(NB__regclus - 1))
                        atomic_add_cta(s_hist.iterator + cutlass.Int32(bucket), cutlass.Int32(1))
                    if tid == 0:
                        vectors_in_row = cutlass.max(
                            cutlass.Int32(0), cutlass.min(cutlass.Int32(VPT * BLK), n4 - base4)
                        )
                        scalars_in_row = cutlass.select_(rank == 0, ntail, cutlass.Int32(0))
                        padding = (VPT * BLK - vectors_in_row) * 4 + BLK - scalars_in_row
                        value = _fmaf__regclus(cutlass.Float32(_NEG_INF__regclus), SC, CQ)
                        bucket = _umin_u32__regclus(f2u_rz(value), cutlass.Uint32(NB__regclus - 1))
                        atomic_add_cta(s_hist.iterator + cutlass.Int32(bucket), padding)
                else:
                    for s in cutlass.range_constexpr(S):
                        qv = _fmaf__regclus(_val__regclus(frags, s), SC, CQ)
                        bn = _umin_u32__regclus(f2u_rz(qv), cutlass.Uint32(NB__regclus - 1))
                        atomic_add_cta(s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1))
                    qv = _fmaf__regclus(tval, SC, CQ)
                    bn = _umin_u32__regclus(f2u_rz(qv), cutlass.Uint32(NB__regclus - 1))
                    atomic_add_cta(s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1))

            else:
                # Publish a scan sentinel; exact rescue uses all valid row keys.
                if rank == cutlass.Int32(0) and tid == cutlass.Int32(0):
                    s_hist[NB__regclus - 1] = k

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            dR1, dR2 = _scan_cluster_histogram(
                rank,
                tid,
                lane,
                dw,
                s_hist,
                s_mrg,
                s_hoff,
                s_res,
                s_ws,
                s_dx,
                hist_addr,
                sbase + W_MRG * 4,
                k,
                BLK,
                CS,
                self.use_pdl
                and self.blk == 1024
                and self.top_k == 2048
                and self.next_n == 8
                and self.hint_free,
            )
            above = s_res[RES_ABOVE]
            m = s_res[RES_M]
            Bv = s_res[RES_B]
            need = k - above
            whole = cutlass.Int32(0)
            if need >= m:
                whole = cutlass.Int32(1)
            degen = cutlass.Int32(0)
            rescue_limit = cutlass.Int32(CS * CMPC)
            if cutlass.const_expr(self.hint_free):
                # Serial refinement becomes expensive before the candidate buffer fills.
                # Cap work independently of K so K=2048 also takes the parallel escape.
                rescue_limit = min(rescue_limit, cutlass.Int32(32) * k)
                rescue_limit = min(rescue_limit, cutlass.Int32(16384))
            if m > rescue_limit:
                degen = cutlass.Int32(1)
            # The sentinel bracket also has infinite width. Bypass its
            # collapsed histogram and enter the exact whole-row key-space
            # fallback, where fkey(+inf) is the maximum key.
            if okc == cutlass.Int32(0):
                whole = cutlass.Int32(0)
                degen = cutlass.Int32(1)
            if whole == cutlass.Int32(1):
                dR1 = dR1 + dR2
            t1 = cutlass.Int32(0)
            if degen == cutlass.Int32(0):
                # NaN: nothing tests as above the crossing bin when that bin is the top bin, so
                # an unsampled +inf (saturated into the top bin by P4) stays a crossing candidate.
                HIf = cutlass.Float32(_NAN)
                LOf = cutlass.Float32(_POS_INF)
                if whole == cutlass.Int32(1):
                    HIf = cutlass.Float32(Bv)
                else:
                    if Bv < cutlass.Int32(NB__regclus - 1):
                        HIf = cutlass.Float32(Bv + cutlass.Int32(1))
                    LOf = cutlass.Float32(Bv)
                m1 = cutlass.Int32(0)
                m2 = cutlass.Int32(0)
                for s in cutlass.range_constexpr(S):
                    qv = _fmaf__regclus(_val__regclus(frags, s), SC, CQ)  # bit-identical
                    if qv >= HIf:
                        m1 = m1 | cutlass.Int32(1 << s)
                    else:
                        if qv >= LOf:
                            m2 = m2 | cutlass.Int32(1 << s)
                qv = _fmaf__regclus(tval, SC, CQ)  # tail (rank 0 only; -INF elsewhere)
                t1 = cutlass.Int32(0)
                t2 = cutlass.Int32(0)
                if qv >= HIf:
                    t1 = cutlass.Int32(1)
                else:
                    if qv >= LOf:
                        t2 = cutlass.Int32(1)
                lml = cutlass.Int32(cute.arch.lanemask_lt())
                if cutlass.const_expr(self.pool_rows):
                    for tile in cutlass.range_constexpr(vectors):
                        nib = (m1 >> (tile * 4)) & 15
                        if base4 + tile * BLK + tid >= n4:
                            nib = cutlass.Int32(0)
                        packed = nib << ((lane & 7) * 4)
                        for stride_lane in (1, 2, 4):
                            packed = packed | cute.arch.shuffle_sync_bfly(packed, stride_lane)
                        if (lane & 7) == 0:
                            bitmap[(tile * BLK + tid) >> 3] = packed
                    c2 = popc(m2) + t2
                    scan2 = C.warp_incl_scan_add(c2, lane)
                    if lane == 31:
                        s_dw[dw] = scan2
                    cute.arch.barrier()
                    v2 = cutlass.Int32(0)
                    if lane < dw:
                        v2 = s_dw[lane]
                    p2 = dR2 + cutlass.Int32(warp_add_i32(v2)) + scan2 - c2
                else:
                    c1 = popc(m1) + t1
                    c2 = popc(m2) + t2
                    w1 = cutlass.Int32(warp_add_i32(c1))
                    w2 = cutlass.Int32(warp_add_i32(c2))
                    x1 = cutlass.Int32(0)
                    x1 = x1 + (
                        popc(
                            ballot(
                                ((c1 >> cutlass.Int32(0)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(0)
                    )
                    x1 = x1 + (
                        popc(
                            ballot(
                                ((c1 >> cutlass.Int32(1)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(1)
                    )
                    x1 = x1 + (
                        popc(
                            ballot(
                                ((c1 >> cutlass.Int32(2)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(2)
                    )
                    x1 = x1 + (
                        popc(
                            ballot(
                                ((c1 >> cutlass.Int32(3)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(3)
                    )
                    x1 = x1 + (
                        popc(
                            ballot(
                                ((c1 >> cutlass.Int32(4)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(4)
                    )
                    if cutlass.const_expr(S + 1 >= 32):
                        x1 = x1 + (
                            popc(
                                ballot(
                                    ((c1 >> cutlass.Int32(5)) & cutlass.Int32(1))
                                    == cutlass.Int32(1)
                                )
                                & lml
                            )
                            << cutlass.Int32(5)
                        )
                    x2 = cutlass.Int32(0)
                    x2 = x2 + (
                        popc(
                            ballot(
                                ((c2 >> cutlass.Int32(0)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(0)
                    )
                    x2 = x2 + (
                        popc(
                            ballot(
                                ((c2 >> cutlass.Int32(1)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(1)
                    )
                    x2 = x2 + (
                        popc(
                            ballot(
                                ((c2 >> cutlass.Int32(2)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(2)
                    )
                    x2 = x2 + (
                        popc(
                            ballot(
                                ((c2 >> cutlass.Int32(3)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(3)
                    )
                    x2 = x2 + (
                        popc(
                            ballot(
                                ((c2 >> cutlass.Int32(4)) & cutlass.Int32(1)) == cutlass.Int32(1)
                            )
                            & lml
                        )
                        << cutlass.Int32(4)
                    )
                    if cutlass.const_expr(S + 1 >= 32):
                        x2 = x2 + (
                            popc(
                                ballot(
                                    ((c2 >> cutlass.Int32(5)) & cutlass.Int32(1))
                                    == cutlass.Int32(1)
                                )
                                & lml
                            )
                            << cutlass.Int32(5)
                        )
                    if lane == cutlass.Int32(0):
                        s_dw[dw] = w1
                        s_dw[32 + dw] = w2
                    cute.arch.barrier()  # DET SLOTS: warp totals published
                    v1 = cutlass.Int32(0)
                    v2 = cutlass.Int32(0)
                    if lane < cutlass.Int32(NW):
                        v1 = s_dw[lane]
                        v2 = s_dw[32 + lane]
                    tot1 = cutlass.Int32(warp_add_i32(v1))
                    tot2 = cutlass.Int32(warp_add_i32(v2))
                    if lane >= dw:
                        v1 = cutlass.Int32(0)
                        v2 = cutlass.Int32(0)
                    b1 = cutlass.Int32(warp_add_i32(v1))
                    b2 = cutlass.Int32(warp_add_i32(v2))
                    p1 = dR1 + b1 + x1
                    p2 = dR2 + b2 + x2
                    lim1 = above
                    if whole == cutlass.Int32(1):
                        lim1 = above + m
                    ewm = m1
                    while ewm != cutlass.Int32(0):
                        esd = ffs_m1(ewm)
                        idx = (
                            ((base4 + tid) + (esd >> cutlass.Int32(2)) * cutlass.Int32(self.blk))
                            << cutlass.Int32(2)
                        ) + (esd & cutlass.Int32(3))
                        if p1 < lim1:
                            self._emit(
                                out_row, p1, idx, bitmap_address, vectors, stripe, rank, True
                            )
                        p1 = p1 + cutlass.Int32(1)
                        ewm = ewm & (ewm - cutlass.Int32(1))
                    if t1 == cutlass.Int32(1):
                        if p1 < lim1:
                            self._emit(
                                out_row, p1, tix, bitmap_address, vectors, stripe, rank, False
                            )
                        p1 = p1 + cutlass.Int32(1)
                if m2 != cutlass.Int32(0):  # static-unrolled: striped DSMEM slabs
                    for s in cutlass.range_constexpr(S):
                        if (m2 & cutlass.Int32(1 << s)) != cutlass.Int32(0):
                            idx = (
                                (base4 + tid + cutlass.Int32((s // 4) * self.blk))
                                << cutlass.Int32(2)
                            ) + cutlass.Int32(s % 4)
                            rnk = p2 >> cutlass.Int32(LCMPC)
                            j = (p2 & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)
                            _st_shared_cluster_i32(
                                _mapa_shared_cluster_addr(ck_addr + j, rnk),
                                fkey(_val__regclus(frags, s)),
                            )
                            _st_shared_cluster_i32(_mapa_shared_cluster_addr(ci_addr + j, rnk), idx)
                            p2 = p2 + cutlass.Int32(1)
                if t2 == cutlass.Int32(1):
                    rnk = p2 >> cutlass.Int32(LCMPC)
                    j = (p2 & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)
                    _st_shared_cluster_i32(_mapa_shared_cluster_addr(ck_addr + j, rnk), fkey(tval))
                    _st_shared_cluster_i32(_mapa_shared_cluster_addr(ci_addr + j, rnk), tix)
                    p2 = p2 + cutlass.Int32(1)

            # ---- P8: release staging to rank 0
            cute.arch.barrier()
            _cluster_sync_aligned()
            if cutlass.const_expr(self.pool_rows):
                if (degen == 0) & (rank == 0) & (tid < ntail) & (t1 != 0):
                    _set_winner(bitmap_address, tix, vectors, stripe, rank, False)

            if cutlass.const_expr(self.hint_free):
                # All cluster CTAs retain their register fragments for exact rescue.
                # Only complete float4 loads are resident; rank 0 owns the scalar tail.
                if degen != cutlass.Int32(0):
                    rlo = cutlass.Uint32(0)
                    rhi = cutlass.Uint32(0xFFFFFFFF)
                    needC = k
                    aboveC = cutlass.Int32(0)
                    mm = n
                    done = cutlass.Int32(0)
                    tie_m = cutlass.Int32(1)
                    ethr = cutlass.Int64(0)
                    for level in cutlass.range_constexpr(4):
                        if done == cutlass.Int32(0):
                            if needC == mm:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                aboveC = k
                                needC = cutlass.Int32(0)
                                tie_m = cutlass.Int32(0)
                                done = cutlass.Int32(1)

                        if done == cutlass.Int32(0):
                            sh2 = cutlass.Int32(0)
                            if cutlass.const_expr(level < 3):
                                sh2 = cutlass.Int32(22 - level * 10)
                            for z in cutlass.range_constexpr(NB__regclus // self.blk):
                                s_hist[tid + cutlass.Int32(z * self.blk)] = cutlass.Int32(0)
                            cute.arch.barrier()
                            for s in cutlass.range_constexpr(S):
                                idx = (
                                    (base4 + tid + cutlass.Int32((s // 4) * self.blk))
                                    << cutlass.Int32(2)
                                ) + cutlass.Int32(s % 4)
                                uk = fkey(_val__regclus(frags, s))
                                if (
                                    idx < (n4 << cutlass.Int32(2))
                                    and cutlass.Uint32(uk) >= cutlass.Uint32(rlo)
                                    and cutlass.Uint32(uk) <= cutlass.Uint32(rhi)
                                ):
                                    bn = (
                                        cutlass.Uint32(uk) - cutlass.Uint32(rlo)
                                    ) >> cutlass.Uint32(sh2)
                                    atomic_add_cta(
                                        s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1)
                                    )
                            if rank == cutlass.Int32(0) and tid < ntail:
                                uk = fkey(tval)
                                if cutlass.Uint32(uk) >= cutlass.Uint32(rlo) and cutlass.Uint32(
                                    uk
                                ) <= cutlass.Uint32(rhi):
                                    bn = (
                                        cutlass.Uint32(uk) - cutlass.Uint32(rlo)
                                    ) >> cutlass.Uint32(sh2)
                                    atomic_add_cta(
                                        s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1)
                                    )
                            _cluster_sync_aligned()
                            for z in cutlass.range_constexpr(NB__regclus // self.blk):
                                i = tid + cutlass.Int32(z * self.blk)
                                tot_a = cutlass.Int32(0)
                                for r in cutlass.range_constexpr(CS):
                                    ma = _mapa_shared_cluster_addr(
                                        hist_addr + (i << cutlass.Int32(2)), cutlass.Int32(r)
                                    )
                                    tot_a = tot_a + _ld_shared_cluster_i32(ma)
                                s_mrg[i] = tot_a
                            cute.arch.barrier()
                            find_cross(s_mrg, needC, tid, s_res, nb=NB__regclus)
                            cute.arch.barrier()
                            aboveC = aboveC + s_res[RES_ABOVE]
                            needC = needC - s_res[RES_ABOVE]
                            mm = s_res[RES_M]
                            rlo = cutlass.Uint32(rlo) + (
                                cutlass.Uint32(s_res[RES_B]) << cutlass.Uint32(sh2)
                            )
                            rhi = cutlass.Uint32(rlo) + (
                                (cutlass.Uint32(1) << cutlass.Uint32(sh2)) - cutlass.Uint32(1)
                            )
                            ethr = cutlass.Int64(cutlass.Uint32(rlo))
                            _cluster_sync_aligned()
                    # Deterministic rescue: count full fragments separately from the
                    # tail owned by rank 0, whose logical indices follow every rank.
                    masks_a = cutlass.Int32(0)
                    masks_t = cutlass.Int32(0)
                    for s in cutlass.range_constexpr(S):
                        idx = (
                            (base4 + tid + cutlass.Int32((s // 4) * self.blk)) << cutlass.Int32(2)
                        ) + cutlass.Int32(s % 4)
                        uk = fkey(_val__regclus(frags, s))
                        if idx < (n4 << cutlass.Int32(2)):
                            if cutlass.Int64(cutlass.Uint32(uk)) > ethr:
                                masks_a = masks_a | cutlass.Int32(1 << s)
                            if (
                                tie_m != cutlass.Int32(0)
                                and cutlass.Int64(cutlass.Uint32(uk)) == ethr
                            ):
                                masks_t = masks_t | cutlass.Int32(1 << s)
                    count_a = cutlass.Int32(warp_add_i32(popc(masks_a)))
                    count_t = cutlass.Int32(warp_add_i32(popc(masks_t)))
                    if lane == cutlass.Int32(0):
                        s_dw[dw] = count_a
                        s_dw[32 + dw] = count_t
                    cute.arch.barrier()
                    ca = cutlass.Int32(0)
                    ct = cutlass.Int32(0)
                    if lane < cutlass.Int32(NW):
                        ca = s_dw[lane]
                        ct = s_dw[32 + lane]
                    ca = cutlass.Int32(warp_add_i32(ca))
                    ct = cutlass.Int32(warp_add_i32(ct))
                    if tid == cutlass.Int32(0):
                        s_cnt[0] = ca
                        s_cnt[1] = ct
                    _cluster_sync_aligned()
                    rank_a = cutlass.Int32(0)
                    rank_t = cutlass.Int32(0)
                    full_a = cutlass.Int32(0)
                    full_t = cutlass.Int32(0)
                    for r in cutlass.range_constexpr(CS):
                        ma = _mapa_shared_cluster_addr(
                            sbase + cutlass.Int32(6 * 4), cutlass.Int32(r)
                        )
                        ca = _ld_shared_cluster_i32(ma)
                        ma = _mapa_shared_cluster_addr(
                            sbase + cutlass.Int32(7 * 4), cutlass.Int32(r)
                        )
                        ct = _ld_shared_cluster_i32(ma)
                        if cutlass.Int32(r) < rank:
                            rank_a = rank_a + ca
                            rank_t = rank_t + ct
                        full_a = full_a + ca
                        full_t = full_t + ct
                    _cluster_sync_aligned()
                    run_a = rank_a
                    run_t = rank_t
                    lml = cutlass.Int32(cute.arch.lanemask_lt())
                    # Order is rank, float4 fragment, thread, then component.
                    # Thus the first needC equal keys have the smallest indices.
                    for u in cutlass.range_constexpr(VPT):
                        bits_a = (masks_a >> cutlass.Int32(4 * u)) & cutlass.Int32(15)
                        bits_t = (masks_t >> cutlass.Int32(4 * u)) & cutlass.Int32(15)
                        ca = popc(bits_a)
                        ct = popc(bits_t)
                        wa = cutlass.Int32(warp_add_i32(ca))
                        wt = cutlass.Int32(warp_add_i32(ct))
                        xa = cutlass.Int32(0)
                        xt = cutlass.Int32(0)
                        for bit in cutlass.range_constexpr(3):
                            ba = ballot(
                                ((ca >> cutlass.Int32(bit)) & cutlass.Int32(1)) != cutlass.Int32(0)
                            )
                            bt = ballot(
                                ((ct >> cutlass.Int32(bit)) & cutlass.Int32(1)) != cutlass.Int32(0)
                            )
                            xa = xa + (popc(ba & lml) << cutlass.Int32(bit))
                            xt = xt + (popc(bt & lml) << cutlass.Int32(bit))
                        if lane == cutlass.Int32(0):
                            s_dw[dw] = wa
                            s_dw[32 + dw] = wt
                        cute.arch.barrier()
                        va = cutlass.Int32(0)
                        vt = cutlass.Int32(0)
                        if lane < cutlass.Int32(NW):
                            va = s_dw[lane]
                            vt = s_dw[32 + lane]
                        total_a = cutlass.Int32(warp_add_i32(va))
                        total_t = cutlass.Int32(warp_add_i32(vt))
                        if lane >= dw:
                            va = cutlass.Int32(0)
                            vt = cutlass.Int32(0)
                        pa = run_a + cutlass.Int32(warp_add_i32(va)) + xa
                        pt = run_t + cutlass.Int32(warp_add_i32(vt)) + xt
                        cute.arch.barrier()
                        for z in cutlass.range_constexpr(4):
                            idx = (
                                (base4 + tid + cutlass.Int32(u * self.blk)) << cutlass.Int32(2)
                            ) + cutlass.Int32(z)
                            if (bits_a & cutlass.Int32(1 << z)) != cutlass.Int32(0):
                                if pa < aboveC:
                                    self._emit(
                                        out_row,
                                        pa,
                                        idx,
                                        bitmap_address,
                                        vectors,
                                        stripe,
                                        rank,
                                        True,
                                    )
                                pa = pa + cutlass.Int32(1)
                            if (bits_t & cutlass.Int32(1 << z)) != cutlass.Int32(0):
                                if pt < needC:
                                    self._emit(
                                        out_row,
                                        aboveC + pt,
                                        idx,
                                        bitmap_address,
                                        vectors,
                                        stripe,
                                        rank,
                                        True,
                                    )
                                pt = pt + cutlass.Int32(1)
                        run_a = run_a + total_a
                        run_t = run_t + total_t
                    if rank == cutlass.Int32(0):
                        uk = fkey(tval)
                        qa = cutlass.Int32(0)
                        qt = cutlass.Int32(0)
                        if tid < ntail:
                            qa = cutlass.Int32(cutlass.Int64(cutlass.Uint32(uk)) > ethr)
                            qt = cutlass.Int32(
                                tie_m != cutlass.Int32(0)
                                and cutlass.Int64(cutlass.Uint32(uk)) == ethr
                            )
                        ba = ballot(qa != cutlass.Int32(0))
                        bt = ballot(qt != cutlass.Int32(0))
                        pa = full_a + popc(ba & lml)
                        pt = full_t + popc(bt & lml)
                        if qa != cutlass.Int32(0) and pa < aboveC:
                            self._emit(
                                out_row, pa, tix, bitmap_address, vectors, stripe, rank, False
                            )
                        if qt != cutlass.Int32(0) and pt < needC:
                            self._emit(
                                out_row,
                                aboveC + pt,
                                tix,
                                bitmap_address,
                                vectors,
                                stripe,
                                rank,
                                False,
                            )

            # ---- P9: rank-0 selection
            if rank == cutlass.Int32(0) and (
                degen == cutlass.Int32(0) or cutlass.const_expr(not self.hint_free)
            ):
                if whole == cutlass.Int32(0):
                    mc = m
                    if degen == cutlass.Int32(1):
                        mc = cutlass.Int32(0)
                    if degen == cutlass.Int32(0):
                        if mc <= cutlass.Int32(QUADC__regclus):
                            # (1) quad-96: all candidates LOCAL (96 < CMPC),
                            # O(mc^2) slot-order tie-broken rank
                            i = tid
                            while i < mc:
                                uq = cutlass.Uint32(s_ck[i])
                                uci = s_ci[i]  # DET: logical-index tie-break
                                rnk = cutlass.Int32(0)
                                j = cutlass.Int32(0)
                                while j < mc:
                                    vq = cutlass.Uint32(s_ck[j])
                                    tinc = cutlass.Int32(0)
                                    if vq > uq:
                                        tinc = cutlass.Int32(1)
                                    if vq == uq:
                                        if s_ci[j] < uci:
                                            tinc = cutlass.Int32(1)
                                    rnk = rnk + tinc
                                    j = j + cutlass.Int32(1)
                                if rnk < need:
                                    self._emit(
                                        out_row,
                                        above + rnk,
                                        uci,
                                        bitmap_address,
                                        vectors,
                                        stripe,
                                        rank,
                                        False,
                                    )
                                i = i + cutlass.Int32(BLK)
                        else:
                            if tid == cutlass.Int32(0):
                                s_kmm[0] = cutlass.Uint32(0xFFFFFFFF)
                                s_kmm[1] = cutlass.Uint32(0)
                            cute.arch.barrier()  # kmm init
                            i = tid
                            while i < mc:
                                kv = cutlass.Uint32(
                                    _ld_shared_cluster_i32(
                                        _mapa_shared_cluster_addr(
                                            ck_addr
                                            + ((i & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)),
                                            i >> cutlass.Int32(LCMPC),
                                        )
                                    )
                                )
                                atomic_min_cta(s_kmm.iterator, kv)
                                atomic_max_cta(s_kmm.iterator + 1, kv)
                                i = i + cutlass.Int32(BLK)
                            cute.arch.barrier()  # key range published
                            rlo = cutlass.Uint32(s_kmm[0])
                            rhi = cutlass.Uint32(s_kmm[1])
                            ethr = cutlass.Int64(cutlass.Uint32(rlo))
                            aboveC = cutlass.Int32(0)
                            needC = need
                            mm = mc
                            lev = cutlass.Int32(0)
                            done = cutlass.Int32(0)
                            while done == cutlass.Int32(0):  # <=6 levels
                                if needC == mm:
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                    aboveC = aboveC + mm
                                    needC = cutlass.Int32(0)
                                    done = cutlass.Int32(1)
                                if done == cutlass.Int32(0):
                                    if cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                        ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                        done = cutlass.Int32(1)
                                    if lev >= cutlass.Int32(6):
                                        ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                        done = cutlass.Int32(1)
                                if done == cutlass.Int32(0):
                                    d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                    b2w = cutlass.Int32(32) - clz_i32(
                                        cutlass.Int32(d2 | cutlass.Uint32(1))
                                    )
                                    sh2 = cutlass.Int32(0)
                                    if b2w > cutlass.Int32(LNB):
                                        sh2 = b2w - cutlass.Int32(LNB)
                                    for z in cutlass.range_constexpr(NB__regclus // self.blk):
                                        s_hist[tid + cutlass.Int32(z * self.blk)] = cutlass.Int32(0)
                                    cute.arch.barrier()  # level clear
                                    i = tid
                                    while i < mc:
                                        unar = cutlass.Uint32(
                                            _ld_shared_cluster_i32(
                                                _mapa_shared_cluster_addr(
                                                    ck_addr
                                                    + (
                                                        (i & cutlass.Int32(CMPC - 1))
                                                        << cutlass.Int32(2)
                                                    ),
                                                    i >> cutlass.Int32(LCMPC),
                                                )
                                            )
                                        )
                                        if cutlass.Uint32(unar) >= cutlass.Uint32(rlo):
                                            if cutlass.Uint32(unar) <= cutlass.Uint32(rhi):
                                                bnn = (
                                                    cutlass.Uint32(unar) - cutlass.Uint32(rlo)
                                                ) >> cutlass.Uint32(sh2)
                                                bnn = _umin_u32__regclus(
                                                    bnn, cutlass.Uint32(NB__regclus - 1)
                                                )
                                                atomic_add_cta(
                                                    s_hist.iterator + cutlass.Int32(bnn),
                                                    cutlass.Int32(1),
                                                )
                                        i = i + cutlass.Int32(BLK)
                                    cute.arch.barrier()  # level hist
                                    find_cross(s_hist, needC, tid, s_res, nb=NB__regclus)
                                    cute.arch.barrier()  # level scan
                                    aboveC = aboveC + s_res[RES_ABOVE]
                                    needC = needC - s_res[RES_ABOVE]
                                    mm = s_res[RES_M]
                                    b_lv = s_res[RES_B]
                                    nlo = cutlass.Uint32(rlo) + (
                                        cutlass.Uint32(b_lv) << cutlass.Uint32(sh2)
                                    )
                                    rhi = C._radix_bin_hi(nlo, rhi, cutlass.Uint32(sh2))
                                    rlo = nlo
                                    lev = lev + cutlass.Int32(1)
                            cute.arch.barrier()  # narrowing done
                            # two-predicate ballot emit over the striped slabs
                            lml = cutlass.Int32(cute.arch.lanemask_lt())
                            it2 = (mc + cutlass.Int32(self.blk - 1)) // cutlass.Int32(self.blk)
                            run1 = cutlass.Int32(0)  # DET SLOTS
                            run2 = cutlass.Int32(0)
                            det_lo = cutlass.Uint32(0xFFFFFFFF) - (
                                cutlass.Uint32(n) - cutlass.Uint32(1)
                            )  # ~idx >= 2^32 - n
                            det_hi = cutlass.Uint32(0xFFFFFFFF)
                            det_need = needC
                            det_thr = cutlass.Int64(-1)
                            det_sh = cutlass.Uint32(0)
                            det_ph = cutlass.Int32(1)
                            if needC > cutlass.Int32(0):
                                if mm > needC:
                                    det_ph = cutlass.Int32(0)
                            while det_ph <= cutlass.Int32(1):
                                if det_ph == cutlass.Int32(0):
                                    det_d = cutlass.Uint32(det_hi) - cutlass.Uint32(det_lo)
                                    det_bw = cutlass.Int32(32) - clz_i32(
                                        cutlass.Int32(det_d | cutlass.Uint32(1))
                                    )
                                    det_s = det_bw - cutlass.Int32(LNB)
                                    if det_s < cutlass.Int32(0):
                                        det_s = cutlass.Int32(0)
                                    det_sh = cutlass.Uint32(det_s)
                                    for z in cutlass.range_constexpr(NB__regclus // self.blk):
                                        s_hist[tid + cutlass.Int32(z * self.blk)] = cutlass.Int32(0)
                                    cute.arch.barrier()  # ---- barrier (det level clear) ----
                                it = cutlass.Int32(0)
                                while it < it2:
                                    i = it * cutlass.Int32(BLK) + tid
                                    uke = cutlass.Uint32(0)
                                    idv = cutlass.Int32(0)
                                    if i < mc:  # predicated remote
                                        uke = cutlass.Uint32(
                                            _ld_shared_cluster_i32(
                                                _mapa_shared_cluster_addr(
                                                    ck_addr
                                                    + (
                                                        (i & cutlass.Int32(CMPC - 1))
                                                        << cutlass.Int32(2)
                                                    ),
                                                    i >> cutlass.Int32(LCMPC),
                                                )
                                            )
                                        )
                                        idv = _ld_shared_cluster_i32(
                                            _mapa_shared_cluster_addr(
                                                ci_addr
                                                + (
                                                    (i & cutlass.Int32(CMPC - 1))
                                                    << cutlass.Int32(2)
                                                ),
                                                i >> cutlass.Int32(LCMPC),
                                            )
                                        )
                                    q1f = cutlass.Int32(0)
                                    q2f = cutlass.Int32(0)
                                    if i < mc:
                                        if cutlass.Int64(cutlass.Uint32(uke)) > ethr:
                                            q1f = cutlass.Int32(1)
                                        if cutlass.Int64(cutlass.Uint32(uke)) == ethr:
                                            det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(idv)
                                            if det_ph == cutlass.Int32(0):
                                                if cutlass.Uint32(det_u) >= cutlass.Uint32(det_lo):
                                                    if cutlass.Uint32(det_u) <= cutlass.Uint32(
                                                        det_hi
                                                    ):
                                                        det_b = (
                                                            cutlass.Uint32(det_u)
                                                            - cutlass.Uint32(det_lo)
                                                        ) >> cutlass.Uint32(det_sh)
                                                        if det_b > cutlass.Uint32(NB__regclus - 1):
                                                            det_b = cutlass.Uint32(NB__regclus - 1)
                                                        atomic_add_cta(
                                                            s_hist.iterator + cutlass.Int32(det_b),
                                                            cutlass.Int32(1),
                                                        )
                                            else:
                                                if cutlass.Int64(cutlass.Uint32(det_u)) > det_thr:
                                                    q2f = cutlass.Int32(1)
                                    if det_ph == cutlass.Int32(1):
                                        n1 = ballot(q1f == cutlass.Int32(1))
                                        n2 = ballot(q2f == cutlass.Int32(1))
                                        if lane == cutlass.Int32(0):
                                            s_dw[dw] = popc(n1)
                                            s_dw[32 + dw] = popc(n2)
                                        cute.arch.barrier()  # DET SLOTS: warp totals published
                                        v1 = cutlass.Int32(0)
                                        v2 = cutlass.Int32(0)
                                        if lane < cutlass.Int32(NW):
                                            v1 = s_dw[lane]
                                            v2 = s_dw[32 + lane]
                                        tot1 = cutlass.Int32(warp_add_i32(v1))
                                        tot2 = cutlass.Int32(warp_add_i32(v2))
                                        if lane >= dw:
                                            v1 = cutlass.Int32(0)
                                            v2 = cutlass.Int32(0)
                                        b1 = cutlass.Int32(warp_add_i32(v1))
                                        b2 = cutlass.Int32(warp_add_i32(v2))
                                        b1 = run1 + b1
                                        b2 = run2 + b2
                                        run1 = run1 + tot1
                                        run2 = run2 + tot2
                                        if it + cutlass.Int32(1) < it2:
                                            cute.arch.barrier()  # DET SLOTS: scratch reusable by the next it
                                        p1e = b1 + popc(n1 & lml)
                                        p2e = b2 + popc(n2 & lml)
                                        if q1f == cutlass.Int32(1):
                                            if p1e < aboveC:
                                                self._emit(
                                                    out_row,
                                                    above + p1e,
                                                    idv,
                                                    bitmap_address,
                                                    vectors,
                                                    stripe,
                                                    rank,
                                                    False,
                                                )
                                        if q2f == cutlass.Int32(1):
                                            if p2e < needC:
                                                self._emit(
                                                    out_row,
                                                    above + aboveC + p2e,
                                                    idv,
                                                    bitmap_address,
                                                    vectors,
                                                    stripe,
                                                    rank,
                                                    False,
                                                )
                                    it = it + cutlass.Int32(1)
                                if det_ph == cutlass.Int32(0):
                                    cute.arch.barrier()  # ---- barrier (det level hist) ----
                                    find_cross(s_hist, det_need, tid, s_res, nb=NB__regclus)
                                    cute.arch.barrier()  # ---- barrier (det level scan) ----
                                    det_need = det_need - s_res[RES_ABOVE]
                                    det_m = s_res[RES_M]
                                    det_bin = s_res[RES_B]
                                    det_nlo = cutlass.Uint32(det_lo) + (
                                        cutlass.Uint32(det_bin) << cutlass.Uint32(det_sh)
                                    )
                                    if det_bin != cutlass.Int32(NB__regclus - 1):
                                        det_top = det_nlo + (
                                            (cutlass.Uint32(1) << cutlass.Uint32(det_sh))
                                            - cutlass.Uint32(1)
                                        )
                                        # clamped top edge: the ~index range starts at 2^32 - n,
                                        # so the top bin can wrap past 2^32 - 1
                                        if cutlass.Uint32(det_top) >= cutlass.Uint32(det_nlo):
                                            if cutlass.Uint32(det_top) < cutlass.Uint32(det_hi):
                                                det_hi = det_top
                                    det_lo = det_nlo
                                    if det_need == det_m:
                                        det_thr = cutlass.Int64(
                                            cutlass.Uint32(det_lo)
                                        ) - cutlass.Int64(1)
                                        det_ph = cutlass.Int32(1)
                                    elif cutlass.Uint32(det_lo) >= cutlass.Uint32(det_hi):
                                        det_thr = cutlass.Int64(
                                            cutlass.Uint32(det_lo)
                                        ) - cutlass.Int64(1)
                                        det_ph = cutlass.Int32(1)
                                else:
                                    det_ph = cutlass.Int32(2)
                    else:
                        rlo = cutlass.Uint32(0)
                        rhi = cutlass.Uint32(0xFFFFFFFF)
                        aboveC = cutlass.Int32(0)  # above2
                        needC = k  # need2
                        mm = n  # m2
                        ethr = cutlass.Int64(0)
                        tie_m = cutlass.Int32(1)
                        lev = cutlass.Int32(0)
                        done = cutlass.Int32(0)
                        while done == cutlass.Int32(0):
                            if needC == mm:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                aboveC = aboveC + mm
                                needC = cutlass.Int32(0)
                                tie_m = cutlass.Int32(0)
                                done = cutlass.Int32(1)
                            if done == cutlass.Int32(0):
                                if cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                    done = cutlass.Int32(1)
                                if lev >= cutlass.Int32(8):
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                    done = cutlass.Int32(1)
                            if done == cutlass.Int32(0):
                                d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                b2w = cutlass.Int32(32) - clz_i32(
                                    cutlass.Int32(d2 | cutlass.Uint32(1))
                                )
                                sh2 = cutlass.Int32(0)
                                if b2w > cutlass.Int32(LNB):
                                    sh2 = b2w - cutlass.Int32(LNB)
                                for z in cutlass.range_constexpr(NB__regclus // self.blk):
                                    s_hist[tid + cutlass.Int32(z * self.blk)] = cutlass.Int32(0)
                                cute.arch.barrier()  # level clear
                                i = tid
                                while i < n:  # whole-row bin
                                    unar = fkey(ldg_f32(x_addr, i))
                                    if cutlass.Uint32(unar) >= cutlass.Uint32(rlo):
                                        if cutlass.Uint32(unar) <= cutlass.Uint32(rhi):
                                            bnn = (
                                                cutlass.Uint32(unar) - cutlass.Uint32(rlo)
                                            ) >> cutlass.Uint32(sh2)
                                            bnn = _umin_u32__regclus(
                                                bnn, cutlass.Uint32(NB__regclus - 1)
                                            )
                                            atomic_add_cta(
                                                s_hist.iterator + cutlass.Int32(bnn),
                                                cutlass.Int32(1),
                                            )
                                    i = i + cutlass.Int32(BLK)
                                cute.arch.barrier()  # level hist
                                find_cross(s_hist, needC, tid, s_res, nb=NB__regclus)
                                cute.arch.barrier()  # level scan
                                aboveC = aboveC + s_res[RES_ABOVE]
                                needC = needC - s_res[RES_ABOVE]
                                mm = s_res[RES_M]
                                b_lv = s_res[RES_B]
                                nlo = cutlass.Uint32(rlo) + (
                                    cutlass.Uint32(b_lv) << cutlass.Uint32(sh2)
                                )
                                if b_lv != cutlass.Int32(NB__regclus - 1):
                                    rhi = nlo + (
                                        (cutlass.Uint32(1) << cutlass.Uint32(sh2))
                                        - cutlass.Uint32(1)
                                    )
                                rlo = nlo
                                lev = lev + cutlass.Int32(1)
                        cute.arch.barrier()  # narrowing done
                        nA = k  # tie_m ? above2 : k
                        if tie_m == cutlass.Int32(1):
                            nA = aboveC
                        nT = cutlass.Int32(0)
                        if tie_m == cutlass.Int32(1):
                            nT = needC
                        lml = cutlass.Int32(cute.arch.lanemask_lt())
                        it2 = (n + cutlass.Int32(self.blk - 1)) // cutlass.Int32(self.blk)
                        run1 = cutlass.Int32(0)  # DET SLOTS
                        run2 = cutlass.Int32(0)
                        det_lo = cutlass.Uint32(0xFFFFFFFF) - (
                            cutlass.Uint32(n) - cutlass.Uint32(1)
                        )  # ~idx >= 2^32 - n
                        det_hi = cutlass.Uint32(0xFFFFFFFF)
                        det_need = needC
                        det_thr = cutlass.Int64(-1)
                        det_sh = cutlass.Uint32(0)
                        det_ph = cutlass.Int32(1)
                        if needC > cutlass.Int32(0):
                            if mm > needC:
                                det_ph = cutlass.Int32(0)
                        det_direct = cutlass.Int32(
                            0
                        )  # DET SLOTS: all positions tie -> emit [0, L) directly
                        if det_ph == cutlass.Int32(0):
                            if mm == n:  # every valid position ties: take the first L positions
                                if nA == cutlass.Int32(0):
                                    det_direct = cutlass.Int32(1)
                                det_thr = cutlass.Int64(
                                    cutlass.Uint32(0xFFFFFFFF)
                                    - cutlass.Uint32(cutlass.Int32(0) + needC - cutlass.Int32(1))
                                ) - cutlass.Int64(1)
                                det_ph = cutlass.Int32(1)
                        if det_direct == cutlass.Int32(0):
                            while det_ph <= cutlass.Int32(1):
                                if det_ph == cutlass.Int32(0):
                                    det_d = cutlass.Uint32(det_hi) - cutlass.Uint32(det_lo)
                                    det_bw = cutlass.Int32(32) - clz_i32(
                                        cutlass.Int32(det_d | cutlass.Uint32(1))
                                    )
                                    det_s = det_bw - cutlass.Int32(LNB)
                                    if det_s < cutlass.Int32(0):
                                        det_s = cutlass.Int32(0)
                                    det_sh = cutlass.Uint32(det_s)
                                    for z in cutlass.range_constexpr(NB__regclus // self.blk):
                                        s_hist[tid + cutlass.Int32(z * self.blk)] = cutlass.Int32(0)
                                    cute.arch.barrier()  # ---- barrier (det level clear) ----
                                it = cutlass.Int32(0)
                                while it < it2:
                                    i = it * cutlass.Int32(BLK) + tid
                                    uke = cutlass.Uint32(0)
                                    if i < n:
                                        uke = fkey(ldg_f32(x_addr, i))
                                    q1f = cutlass.Int32(0)
                                    q2f = cutlass.Int32(0)
                                    if i < n:
                                        if cutlass.Int64(cutlass.Uint32(uke)) > ethr:
                                            q1f = cutlass.Int32(1)
                                        if tie_m == cutlass.Int32(1):
                                            if cutlass.Int64(cutlass.Uint32(uke)) == ethr:
                                                det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(
                                                    i
                                                )
                                                if det_ph == cutlass.Int32(0):
                                                    if cutlass.Uint32(det_u) >= cutlass.Uint32(
                                                        det_lo
                                                    ):
                                                        if cutlass.Uint32(det_u) <= cutlass.Uint32(
                                                            det_hi
                                                        ):
                                                            det_b = (
                                                                cutlass.Uint32(det_u)
                                                                - cutlass.Uint32(det_lo)
                                                            ) >> cutlass.Uint32(det_sh)
                                                            if det_b > cutlass.Uint32(
                                                                NB__regclus - 1
                                                            ):
                                                                det_b = cutlass.Uint32(
                                                                    NB__regclus - 1
                                                                )
                                                            atomic_add_cta(
                                                                s_hist.iterator
                                                                + cutlass.Int32(det_b),
                                                                cutlass.Int32(1),
                                                            )
                                                else:
                                                    if (
                                                        cutlass.Int64(cutlass.Uint32(det_u))
                                                        > det_thr
                                                    ):
                                                        q2f = cutlass.Int32(1)
                                    if det_ph == cutlass.Int32(1):
                                        n1 = ballot(q1f == cutlass.Int32(1))
                                        n2 = ballot(q2f == cutlass.Int32(1))
                                        if lane == cutlass.Int32(0):
                                            s_dw[dw] = popc(n1)
                                            s_dw[32 + dw] = popc(n2)
                                        cute.arch.barrier()  # DET SLOTS: warp totals published
                                        v1 = cutlass.Int32(0)
                                        v2 = cutlass.Int32(0)
                                        if lane < cutlass.Int32(NW):
                                            v1 = s_dw[lane]
                                            v2 = s_dw[32 + lane]
                                        tot1 = cutlass.Int32(warp_add_i32(v1))
                                        tot2 = cutlass.Int32(warp_add_i32(v2))
                                        if lane >= dw:
                                            v1 = cutlass.Int32(0)
                                            v2 = cutlass.Int32(0)
                                        b1 = cutlass.Int32(warp_add_i32(v1))
                                        b2 = cutlass.Int32(warp_add_i32(v2))
                                        b1 = run1 + b1
                                        b2 = run2 + b2
                                        run1 = run1 + tot1
                                        run2 = run2 + tot2
                                        if it + cutlass.Int32(1) < it2:
                                            cute.arch.barrier()  # DET SLOTS: scratch reusable by the next it
                                        p1e = b1 + popc(n1 & lml)
                                        p2e = b2 + popc(n2 & lml)
                                        if q1f == cutlass.Int32(1):
                                            if p1e < nA:
                                                self._emit(
                                                    out_row,
                                                    p1e,
                                                    i,
                                                    bitmap_address,
                                                    vectors,
                                                    stripe,
                                                    rank,
                                                    False,
                                                )
                                        if q2f == cutlass.Int32(1):
                                            if p2e < nT:
                                                self._emit(
                                                    out_row,
                                                    nA + p2e,
                                                    i,
                                                    bitmap_address,
                                                    vectors,
                                                    stripe,
                                                    rank,
                                                    False,
                                                )
                                    it = it + cutlass.Int32(1)
                                if det_ph == cutlass.Int32(0):
                                    cute.arch.barrier()  # ---- barrier (det level hist) ----
                                    find_cross(s_hist, det_need, tid, s_res, nb=NB__regclus)
                                    cute.arch.barrier()  # ---- barrier (det level scan) ----
                                    det_need = det_need - s_res[RES_ABOVE]
                                    det_m = s_res[RES_M]
                                    det_bin = s_res[RES_B]
                                    det_nlo = cutlass.Uint32(det_lo) + (
                                        cutlass.Uint32(det_bin) << cutlass.Uint32(det_sh)
                                    )
                                    if det_bin != cutlass.Int32(NB__regclus - 1):
                                        det_top = det_nlo + (
                                            (cutlass.Uint32(1) << cutlass.Uint32(det_sh))
                                            - cutlass.Uint32(1)
                                        )
                                        # clamped top edge: the ~index range starts at 2^32 - n,
                                        # so the top bin can wrap past 2^32 - 1
                                        if cutlass.Uint32(det_top) >= cutlass.Uint32(det_nlo):
                                            if cutlass.Uint32(det_top) < cutlass.Uint32(det_hi):
                                                det_hi = det_top
                                    det_lo = det_nlo
                                    if det_need == det_m:
                                        det_thr = cutlass.Int64(
                                            cutlass.Uint32(det_lo)
                                        ) - cutlass.Int64(1)
                                        det_ph = cutlass.Int32(1)
                                    elif cutlass.Uint32(det_lo) >= cutlass.Uint32(det_hi):
                                        det_thr = cutlass.Int64(
                                            cutlass.Uint32(det_lo)
                                        ) - cutlass.Int64(1)
                                        det_ph = cutlass.Int32(1)
                                else:
                                    det_ph = cutlass.Int32(2)

                        else:
                            i = tid
                            while i < nT:
                                self._emit(
                                    out_row, nA + i, i, bitmap_address, vectors, stripe, rank, False
                                )
                                i = i + cutlass.Int32(BLK)

            # ---- P10: FINAL cluster rendezvous — ALL ranks reach it;
            # keeps peers resident until rank 0 has read their ck/ci.
            _cluster_sync_aligned()
            if cutlass.const_expr(self.pool_rows):
                _write_ordered_pool_rows(
                    bitmap_address,
                    row_counts_address,
                    pre_idx,
                    out,
                    row,
                    page_stride,
                    layer_offset,
                    rank,
                    tid,
                    vectors,
                    self.cs,
                    stripe,
                )

    # ------------------------------------------------------------------
    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        n: cutlass.Int32,
        stream,
    ):
        self.launch(logits, pre_idx, kv_lens, out, n, cutlass.Int32(0), cutlass.Int32(0), stream)

    @cute.jit
    def launch(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        n: cutlass.Int32,
        page_stride: cutlass.Int32,
        layer_offset: cutlass.Int32,
        stream,
    ):
        b = out.shape[0]
        self.kernel(logits, pre_idx, kv_lens, out, n, page_stride, layer_offset).launch(
            grid=(self.cs, b, 1),
            block=(self.blk, 1, 1),
            cluster=(self.cs, 1, 1),
            stream=stream,
            smem=self.shared_bytes,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )


# ---------------------------------------------------------------------------
# host wrapper: compile cache + route()-driven entry
# ---------------------------------------------------------------------------
GvrRegClusKernel.kernel.set_name_prefix(
    GvrRegClusKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


_COMPILE_CACHE__regclus: dict = {}


def get_compiled__regclus(
    tpl: tuple,
    varlen: bool = False,
    next_n: int = 1,
    cr_shift: int = 0,
    hint_free: bool = False,
    adaptive_local: bool = False,
    use_pdl: bool = False,
    pool_rows: bool = False,
) -> Any:
    """Compile (or fetch) the variant for constexpr tuple (BLK, VPT, CS, K)."""
    key = (
        tuple(tpl),
        bool(varlen),
        int(next_n),
        int(cr_shift),
        bool(hint_free),
        adaptive_local,
        use_pdl,
        pool_rows,
    )
    compiled = _COMPILE_CACHE__regclus.get(key)
    if compiled is None:
        from cutlass.cute import runtime as _crt

        kernel = GvrRegClusKernel(
            tpl,
            varlen=varlen,
            next_n=next_n,
            cr_shift=cr_shift,
            hint_free=hint_free,
            adaptive_local=adaptive_local,
            use_pdl=use_pdl,
            pool_rows=pool_rows,
        )
        entry = kernel.launch if pool_rows else kernel
        nb_, nc_ = cute.sym_int(), cute.sym_int()
        nb2_, nc2_ = cute.sym_int(), cute.sym_int()
        nb3_, nc3_ = cute.sym_int(), cute.sym_int()
        lg_fake = _crt.make_fake_compact_tensor(
            cutlass.Float32, (nb_, nc_), stride_order=(1, 0), assumed_align=16
        )
        pi_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (nb2_, nc2_), stride_order=(1, 0), assumed_align=4 if pool_rows else 16
        )
        out_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (nb3_, nc3_), stride_order=(1, 0), assumed_align=16
        )
        v0_ = cute.sym_int()
        kv_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (v0_,), stride_order=(0,), assumed_align=4
        )
        fake_stream = _crt.make_fake_stream(use_tvm_ffi_env_stream=True)
        compiled = cute.compile(
            entry,
            lg_fake,
            pi_fake,
            kv_fake,
            out_fake,
            cutlass.Int32(0),
            *((cutlass.Int32(64), cutlass.Int32(0)) if pool_rows else ()),
            stream=fake_stream,
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE__regclus[key] = compiled
    return compiled


# ===========================================================================
# ==== key-shard fused epilogue push (GvrRegClusPushKernel) =================
# ===========================================================================
#: Rank-0 SMEM word offset of the ``s_push[K]`` int64 candidate staging buffer (16B aligned).
W_PUSH = W_CI + CMPC


@cute.jit
def _clear_push_histogram(hist, tid, threads: cutlass.Constexpr):
    hist[tid] = cutlass.Int32(0)
    if cutlass.const_expr(threads < NB__regclus):
        if tid + threads < NB__regclus:
            hist[tid + threads] = cutlass.Int32(0)


class GvrRegClusPushKernel:
    """Clustered register-resident GVR local Top-K with fused epilogue Lamport push + PDL.

    Stages each row's exact local Top-``K`` candidate keys directly into rank-0 shared memory
    (eliminating the HBM ``local_topk`` write + gather roundtrip), multicasts (or LL64-pushes)
    them with the 16-byte certificate header into peers' Lamport receive slots, and releases the
    dependent :class:`OneShotKeyShardMergeRemapKernel` via PDL immediately after the P8 cluster
    sync so launch and polling overlap with rank-0's crossing-bin selection and push.
    """

    def __init__(
        self,
        tpl: tuple[int, int, int, int],
        ks_world: int,
        ks_mcast: bool,
        order_stripes: bool = False,
        adaptive: bool = False,
    ) -> None:
        blk, vpt, cs, k = tpl
        self.compact = blk != BLKC
        if self.compact and not (ks_mcast and adaptive and blk == 640):
            raise ValueError("Compact clusters require TP16 multicast striping")
        assert vpt in (1, 2, 4) and cs in (2, 4, 8)
        assert k in (256, 512, 1024)
        assert ks_world & (ks_world - 1) == 0 and 4 <= ks_world <= 32
        self.blk = blk
        self.vpt = vpt
        self.cs = cs
        self.adaptive = adaptive
        if adaptive and (vpt, cs, k, ks_world) != (4, 8, 256, 16):
            raise ValueError("Adaptive striping requires an eight-CTA TP16 Top-256 producer")
        self.order_stripes = order_stripes
        if order_stripes and (vpt, cs, k, ks_world) != (1, 4, 256, 16):
            raise ValueError("Striped order requires four CTAs, one vector and TP16 Top-256")
        self.top_k = k
        self.ks_world = ks_world
        self.ks_mcast = bool(ks_mcast)
        self.S = vpt * 4
        self.span = blk * vpt
        self.smem_bytes = SMEM_BYTES + k * 8

    @cute.jit
    def _stage_push_remote(
        self, push_addr: cutlass.Int32, slot: cutlass.Int32, val_u64: cutlass.Uint64
    ):
        C._st_shared_cluster_u64(
            _mapa_shared_cluster_addr(push_addr + (slot << cutlass.Int32(3)), cutlass.Int32(0)),
            val_u64,
        )

    @cute.jit
    def _emit_push_epilogue(
        self,
        tid: cutlass.Int32,
        lane: cutlass.Int32,
        dw: cutlass.Int32,
        row: cutlass.Int32,
        push_addr: cutlass.Int32,
        s_wmn,
        complete: cutlass.Int32,
        ws_mc: cutlass.Int64,
        peers: cutlass.Int64,
        hdr_off: cutlass.Int64,
        cand_off: cutlass.Int64,
        state: cutlass.Int64,
        rows_max: cutlass.Int32,
        tp_rank: cutlass.Int32,
    ):
        """Rank-0 epilogue: push ``s_push[0..K-1]`` candidates + certificate header over NVLink."""
        W = cutlass.const_expr(self.ks_world)
        K = cutlass.const_expr(self.top_k)
        HALF_K = cutlass.const_expr(K // 2)
        PUSH_WARPS = cutlass.const_expr(HALF_K // 32)
        buf = (_ks._ldv32(state) + 1) & 1
        rb = cutlass.Int64(buf) * cutlass.Int64(rows_max) + cutlass.Int64(row)
        cand_my_base = (
            cand_off + (rb * cutlass.Int64(W) + cutlass.Int64(tp_rank)) * cutlass.Int64(K) * 8
        )

        t_min = cutlass.Int32(_ks._INT32_MAX)
        if cutlass.const_expr(self.ks_mcast):
            if tid < cutlass.Int32(HALF_K):
                lo0, hi0, lo1, hi1 = _ks._lds_v4(push_addr + (tid << cutlass.Int32(4)))
                _lam.multimem_st_v4(
                    ws_mc + cand_my_base + cutlass.Int64(tid) * 16, lo0, hi0, lo1, hi1
                )
                if _ks._join(lo0, hi0) != cutlass.Int64(_ks._ABSENT):
                    t_min = _ks._min32(t_min, hi0)
                if _ks._join(lo1, hi1) != cutlass.Int64(_ks._ABSENT):
                    t_min = _ks._min32(t_min, hi1)
        else:
            total_st = cutlass.const_expr(W * HALF_K)
            for idx_st in cutlass.range(tid, total_st, self.blk, unroll=1):
                p_dst = idx_st // cutlass.Int32(HALF_K)
                c_pair = idx_st - p_dst * cutlass.Int32(HALF_K)
                lo0, hi0, lo1, hi1 = _ks._lds_v4(push_addr + (c_pair << cutlass.Int32(4)))
                _ks._st_relaxed_sys_v2_b64(
                    _lam.ld_nc_u64(peers + cutlass.Int64(p_dst) * 8)
                    + cand_my_base
                    + cutlass.Int64(c_pair) * 16,
                    lo0,
                    hi0,
                    lo1,
                    hi1,
                )
            if tid < cutlass.Int32(HALF_K):
                lo0, hi0, lo1, hi1 = _ks._lds_v4(push_addr + (tid << cutlass.Int32(4)))
                if _ks._join(lo0, hi0) != cutlass.Int64(_ks._ABSENT):
                    t_min = _ks._min32(t_min, hi0)
                if _ks._join(lo1, hi1) != cutlass.Int64(_ks._ABSENT):
                    t_min = _ks._min32(t_min, hi1)

        if complete == cutlass.Int32(1):
            if tid < cutlass.Int32(HALF_K):
                w_min = _ks._warp_min_s32(t_min)
                if lane == cutlass.Int32(0):
                    s_wmn[dw] = w_min
            cute.arch.barrier()
            if tid == cutlass.Int32(0):
                b_hi = s_wmn[0]
                for w in cutlass.range_constexpr(1, PUSH_WARPS):
                    b_hi = _ks._min32(b_hi, s_wmn[w])
                hoff = hdr_off + (rb * cutlass.Int64(W) + cutlass.Int64(tp_rank)) * 16
                _ks._send_v4_sys(
                    self.ks_mcast,
                    W,
                    ws_mc,
                    peers,
                    hoff,
                    cutlass.Int32(1),
                    b_hi,
                    cutlass.Int32(1),
                    cutlass.Int32(1),
                )
        else:
            if tid == cutlass.Int32(0):
                hoff = hdr_off + (rb * cutlass.Int64(W) + cutlass.Int64(tp_rank)) * 16
                _ks._send_v4_sys(
                    self.ks_mcast,
                    W,
                    ws_mc,
                    peers,
                    hoff,
                    cutlass.Int32(2),
                    cutlass.Int32(1),
                    cutlass.Int32(1),
                    cutlass.Int32(1),
                )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        row_lens: cute.Tensor,
        n: cutlass.Int32,
        ks_kv_lens: cutlass.Int64,
        ks_next_n: cutlass.Int32,
        ws_mc: cutlass.Int64,
        peers: cutlass.Int64,
        hdr_off: cutlass.Int64,
        cand_off: cutlass.Int64,
        state: cutlass.Int64,
        rows_max: cutlass.Int32,
        tp_rank: cutlass.Int32,
    ):
        args = (
            logits,
            row_lens,
            n,
            ks_kv_lens,
            ks_next_n,
            ws_mc,
            peers,
            hdr_off,
            cand_off,
            state,
            rows_max,
            tp_rank,
        )
        if cutlass.const_expr(self.adaptive):
            _, row, _ = cute.arch.block_idx()
            # Each cluster reads one corrected device length. All three widths publish the same slot order.
            if cutlass.const_expr(self.compact):
                if row_lens[row] <= 40960:
                    self._select(*args, 2, True)
                else:
                    self._select(*args, 4, True)
            elif row_lens[row] <= 32768:
                self._select(*args, 1, True)
            elif row_lens[row] <= 65536:
                self._select(*args, 2, True)
            else:
                self._select(*args, 4, False)
        else:
            self._select(*args, self.vpt, self.order_stripes)

    @cute.jit
    def _select(
        self,
        logits: cute.Tensor,
        row_lens: cute.Tensor,
        n: cutlass.Int32,
        ks_kv_lens: cutlass.Int64,
        ks_next_n: cutlass.Int32,
        ws_mc: cutlass.Int64,
        peers: cutlass.Int64,
        hdr_off: cutlass.Int64,
        cand_off: cutlass.Int64,
        state: cutlass.Int64,
        rows_max: cutlass.Int32,
        tp_rank: cutlass.Int32,
        vectors: cutlass.Constexpr[int],
        striped: cutlass.Constexpr[bool],
    ):
        BLK = cutlass.const_expr(self.blk)
        VPT = cutlass.const_expr(vectors)
        CS = cutlass.const_expr(self.cs)
        S = cutlass.const_expr(vectors * 4)
        NW = cutlass.const_expr(self.blk // 32)
        K = cutlass.const_expr(self.top_k)
        W = cutlass.const_expr(self.ks_world)
        NB = cutlass.const_expr(NB__regclus)

        ma = cutlass.Int32(0)
        v1 = cutlass.Int32(0)
        tid, _, _ = cute.arch.thread_idx()
        rank, row, _ = cute.arch.block_idx()
        lane = tid & cutlass.Int32(31)
        dw = tid >> cutlass.Int32(5)

        n_row = _ks._row_len(ks_kv_lens, ks_next_n, row)
        skip_all = cutlass.Int32(n_row <= cutlass.Int32(_ks.TOPK))
        short = cutlass.Int32(0)
        nv = cutlass.Int32(0)
        if skip_all == cutlass.Int32(0):
            nv = row_lens[row]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv > n:
                nv = n
            if nv <= cutlass.Int32(K):
                short = cutlass.Int32(1)
            else:
                n = nv

        sptr = cute.arch.get_dyn_smem(cutlass.Int32, alignment=16)
        sbase = sptr.toint()
        push_addr = sbase + cutlass.Int32(W_PUSH * 4)
        s_wmn = _smem_view__regclus(cutlass.Uint32, sbase, 48, 32)
        s_wmn_i32 = _smem_view__regclus(cutlass.Int32, sbase, 48, 32)

        cute.arch.griddepcontrol_wait()

        if skip_all != cutlass.Int32(0):
            cute.arch.griddepcontrol_launch_dependents()
        elif short != cutlass.Int32(0):
            cute.arch.griddepcontrol_launch_dependents()
            if rank == cutlass.Int32(0):
                x_addr = logits[row, None].iterator.toint()
                if tid < cutlass.Int32(K):
                    kv64 = cutlass.Uint64(_ks._ABSENT_U64)
                    if tid < nv:
                        bits = _ks._ldg32(x_addr + cutlass.Int64(tid) * 4)
                        kv64 = _ks._mkkey_u64_from_bits(bits, _ks._token(tid, tp_rank, W))
                    _ks._sts64_u64(push_addr + (tid << cutlass.Int32(3)), kv64)
                cute.arch.barrier()
                self._emit_push_epilogue(
                    tid,
                    lane,
                    dw,
                    row,
                    push_addr,
                    s_wmn_i32,
                    cutlass.Int32(2),
                    ws_mc,
                    peers,
                    hdr_off,
                    cand_off,
                    state,
                    rows_max,
                    tp_rank,
                )
        else:
            i = cutlass.Int32(0)
            j = cutlass.Int32(0)
            rnk = cutlass.Int32(0)
            mc = cutlass.Int32(0)
            idx = cutlass.Int32(0)
            lim1 = cutlass.Int32(0)
            aboveC = cutlass.Int32(0)
            needC = cutlass.Int32(0)
            mm = cutlass.Int32(0)
            lev = cutlass.Int32(0)
            done = cutlass.Int32(0)
            b2w = cutlass.Int32(0)
            sh2 = cutlass.Int32(0)
            b_lv = cutlass.Int32(0)
            it = cutlass.Int32(0)
            it2 = cutlass.Int32(0)
            idv = cutlass.Int32(0)
            q1f = cutlass.Int32(0)
            q2f = cutlass.Int32(0)
            n1 = cutlass.Int32(0)
            n2 = cutlass.Int32(0)
            b1 = cutlass.Int32(0)
            b2 = cutlass.Int32(0)
            p1e = cutlass.Int32(0)
            p2e = cutlass.Int32(0)
            lml = cutlass.Int32(0)
            tie_m = cutlass.Int32(0)
            pv0 = cutlass.Int32(-1)
            okc = cutlass.Int32(0)
            whole = cutlass.Int32(0)
            degen = cutlass.Int32(0)
            tot_a = cutlass.Int32(0)
            uk = cutlass.Uint32(0)
            uq = cutlass.Uint32(0)
            vq = cutlass.Uint32(0)
            kv = cutlass.Uint32(0)
            rlo = cutlass.Uint32(0)
            rhi = cutlass.Uint32(0)
            d2 = cutlass.Uint32(0)
            unar = cutlass.Uint32(0)
            bnn = cutlass.Uint32(0)
            nlo = cutlass.Uint32(0)
            uke = cutlass.Uint32(0)
            bn = cutlass.Uint32(0)
            ethr = cutlass.Int64(0)
            tval = cutlass.Float32(_NEG_INF__regclus)
            qv = cutlass.Float32(0.0)

            k = cutlass.Int32(K)
            x_addr = logits[row, None].iterator.toint()

            s_res = _smem_view__regclus(cutlass.Int32, sbase, 0, 6)
            s_cnt = _smem_view__regclus(cutlass.Int32, sbase, 6, 2)
            s_kmm = _smem_view__regclus(cutlass.Uint32, sbase, 8, 2)
            s_ws = _smem_view__regclus(cutlass.Int32, sbase, 16, 32)
            s_wmx = _smem_view__regclus(cutlass.Uint32, sbase, 80, 32)
            s_dw = _smem_view__regclus(cutlass.Int32, sbase, 16, 64)
            s_dx = _smem_view__regclus(cutlass.Int32, sbase, 80, 32)
            s_hist = _smem_view__regclus(cutlass.Int32, sbase, W_HIST, NB)
            s_mrg = _smem_view__regclus(cutlass.Int32, sbase, W_MRG, NB)
            s_hoff = _smem_view__regclus(cutlass.Int32, sbase, W_HOFF, NB)
            s_ck = _smem_view__regclus(cutlass.Uint32, sbase, W_CK, CMPC)
            s_ci = _smem_view__regclus(cutlass.Int32, sbase, W_CI, CMPC, align=4)
            hist_addr = sbase + cutlass.Int32(W_HIST * 4)
            ck_addr = sbase + cutlass.Int32(W_CK * 4)
            ci_addr = sbase + cutlass.Int32(W_CI * 4)

            n4 = n >> cutlass.Int32(2)
            ntail = n - (n4 << cutlass.Int32(2))
            base4 = rank * cutlass.Int32(BLK * vectors)
            tail_tid = tid
            tail_owner = tid < ntail
            if cutlass.const_expr(striped):
                # A logical column still emits its four vectors in order across CTA boundaries.
                vector = (rank * BLK + tid) * vectors
                group = vector // (4 * BLKC)
                within = vector % (4 * BLKC)
                base4 = group * (4 * BLKC) + (within >> 2) + (within & 3) * BLKC - tid
                if cutlass.const_expr(self.compact and self.adaptive and vectors == 2):
                    # The first 4,096 threads cover two full groups. Only the first
                    # two stripes of the final group fit, so use one thread per column.
                    if rank * BLK + tid >= 4096:
                        base4 = 8192 + (rank * BLK - 4096)
                stripes = 4 // vectors
                tail_tid = tid // stripes
                tail_owner = ((tid % stripes) == stripes - 1) & (tail_tid < ntail)
            tix = (n4 << cutlass.Int32(2)) + tail_tid

            # P0: uniform 1024-sample bracket (HINT_SLOTS == 1 for K <= 1024).
            if n >= cutlass.Int32(1024):
                pv0 = ((tid // cutlass.Int32(64)) * (n - cutlass.Int32(64))) // cutlass.Int32(
                    15
                ) + (tid & cutlass.Int32(63))
            elif tid < n:
                pv0 = tid

            # P1: row load.
            atom128 = g2r_atom_f32(128, invariant=True)
            frags = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(VPT)]
            for u in cutlass.range_constexpr(VPT):
                i = base4 + tid + cutlass.Int32(u * BLKC)
                if i < n4:
                    ld_g_f32x4(atom128, x_addr, i, frags[u])
            for u in cutlass.range_constexpr(VPT):
                i = base4 + tid + cutlass.Int32(u * BLKC)
                if i >= n4:
                    for z in cutlass.range_constexpr(4):
                        frags[u][z] = cutlass.Float32(_NEG_INF__regclus)
            if rank == cutlass.Int32(0):
                if tail_owner:
                    tval = ldg_f32(x_addr, tix)

            # P2: init.
            if tid == cutlass.Int32(0):
                s_cnt[0] = cutlass.Int32(0)
                s_cnt[1] = cutlass.Int32(0)
            _clear_push_histogram(s_hist, tid, BLK)

            # P3: GMIN/GMAX from sample.
            lmin = cutlass.Uint32(0xFFFFFFFF)
            lmax = cutlass.Uint32(0)
            if cutlass.Uint32(pv0) < cutlass.Uint32(n):
                uk = fkey(ldg_f32(x_addr, pv0))
                lmin = uk
                lmax = uk
            if cutlass.const_expr(self.compact):
                # Cover the same sixteen 64-score windows with fewer physical warps.
                extra = tid + BLK
                sample = extra
                if n >= 1024:
                    sample = ((extra // 64) * (n - 64)) // 15 + (extra & 63)
                if (extra < 1024) & (sample < n):
                    value = cutlass.Int32(fkey(ldg_f32(x_addr, sample)))
                    lmin = cutlass.Uint32(_ks._min_u32(cutlass.Int32(lmin), value))
                    lmax = cutlass.Uint32(_ks._max_u32(cutlass.Int32(lmax), value))
            lmin = warp_min_u32(lmin)
            lmax = warp_max_u32(lmax)
            if lane == cutlass.Int32(0):
                s_wmn[dw] = lmin
                s_wmx[dw] = lmax
            cute.arch.barrier()
            a = cutlass.Uint32(0xFFFFFFFF)
            c = cutlass.Uint32(0)
            if lane < cutlass.Int32(NW):
                a = cutlass.Uint32(s_wmn[lane])
                c = cutlass.Uint32(s_wmx[lane])
            lmin = warp_min_u32(a)
            lmax = warp_max_u32(c)
            Tv = invkey(lmin)
            GMAX = invkey(lmax)

            okc = cutlass.Int32(0)
            if Tv < GMAX:
                w_ = GMAX - Tv
                if w_ > cutlass.Float32(1e-30) and w_ < cutlass.Float32(3.4e38):
                    okc = cutlass.Int32(1)
            if okc == cutlass.Int32(0):
                Tv = cutlass.Float32(SENT_LO)
                GMAX = cutlass.Float32(SENT_HI)

            WD = (GMAX - Tv) * cutlass.Float32(1.0 / float(NB - 2))
            wsel = cutlass.Float32(1e-30)
            if WD > cutlass.Float32(0.0):
                wsel = WD
            SC = cute.arch.rcp_approx(wsel)
            CQ0 = cutlass.Float32(1.0) - Tv * SC
            CQ = CQ0 + cutlass.Float32(1e-6) * (_fabsf__regclus(CQ0) + cutlass.Float32(1.0))

            if okc != cutlass.Int32(0):
                if cutlass.const_expr(self.compact):
                    for u in cutlass.range_constexpr(VPT):
                        if base4 + tid + u * BLKC < n4:
                            for z in cutlass.range_constexpr(4):
                                qv = _fmaf__regclus(frags[u][z], SC, CQ)
                                bn = _umin_u32__regclus(f2u_rz(qv), cutlass.Uint32(NB - 1))
                                atomic_add_cta(
                                    s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1)
                                )
                    if (rank == 0) & tail_owner:
                        qv = _fmaf__regclus(tval, SC, CQ)
                        bn = _umin_u32__regclus(f2u_rz(qv), cutlass.Uint32(NB - 1))
                        atomic_add_cta(s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1))
                    # Padding votes into bin zero. Preserve its population and hence
                    # the decision to rerun a degenerate cut in natural token order.
                    if (rank == 0) & (tid == 0):
                        slots = cutlass.Int32(CS * BLKC * 5)
                        if n > 32768:
                            slots = cutlass.Int32(CS * BLKC * 9)
                        if n > 65536:
                            slots = cutlass.Int32(CS * BLKC * 17)
                        atomic_add_cta(s_hist.iterator, slots - n)
                else:
                    for s in cutlass.range_constexpr(S):
                        qv = _fmaf__regclus(_val__regclus(frags, s), SC, CQ)
                        bn = _umin_u32__regclus(f2u_rz(qv), cutlass.Uint32(NB - 1))
                        atomic_add_cta(s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1))
                    qv = _fmaf__regclus(tval, SC, CQ)
                    bn = _umin_u32__regclus(f2u_rz(qv), cutlass.Uint32(NB - 1))
                    atomic_add_cta(s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1))
            else:
                if rank == cutlass.Int32(0) and tid == cutlass.Int32(0):
                    s_hist[NB - 1] = k

            dR1, dR2 = _scan_cluster_histogram(
                rank,
                tid,
                lane,
                dw,
                s_hist,
                s_mrg,
                s_hoff,
                s_res,
                s_ws,
                s_dx,
                hist_addr,
                sbase + W_MRG * 4,
                k,
                BLK,
                CS,
                self.ks_world == 16 and self.top_k == 256 and (self.order_stripes or self.adaptive),
            )
            above = s_res[RES_ABOVE]
            m = s_res[RES_M]
            Bv = s_res[RES_B]
            need = k - above
            whole = cutlass.Int32(0)
            if need >= m:
                whole = cutlass.Int32(1)
            degen = cutlass.Int32(0)
            rescue_limit = min(
                cutlass.Int32(CS * CMPC), min(cutlass.Int32(32) * k, cutlass.Int32(16384))
            )
            if m > rescue_limit:
                degen = cutlass.Int32(1)
            if okc == cutlass.Int32(0):
                whole = cutlass.Int32(0)
                degen = cutlass.Int32(1)
            if whole == cutlass.Int32(1):
                dR1 = dR1 + dR2
            if degen == cutlass.Int32(0):
                # NaN: nothing tests as above the crossing bin when that bin is the top bin, so
                # an unsampled +inf (saturated into the top bin by P4) stays a crossing candidate.
                HIf = cutlass.Float32(_NAN)
                LOf = cutlass.Float32(_POS_INF)
                if whole == cutlass.Int32(1):
                    HIf = cutlass.Float32(Bv)
                else:
                    if Bv < cutlass.Int32(NB - 1):
                        HIf = cutlass.Float32(Bv + cutlass.Int32(1))
                    LOf = cutlass.Float32(Bv)
                m1 = cutlass.Int32(0)
                m2 = cutlass.Int32(0)
                for s in cutlass.range_constexpr(S):
                    qv = _fmaf__regclus(_val__regclus(frags, s), SC, CQ)
                    if qv >= HIf:
                        m1 = m1 | cutlass.Int32(1 << s)
                    elif qv >= LOf:
                        m2 = m2 | cutlass.Int32(1 << s)
                qv = _fmaf__regclus(tval, SC, CQ)
                t1 = cutlass.Int32(0)
                t2 = cutlass.Int32(0)
                if qv >= HIf:
                    t1 = cutlass.Int32(1)
                elif qv >= LOf:
                    t2 = cutlass.Int32(1)
                # The saturated bin includes +inf. No key lies above that bin.
                if (Bv == NB - 1) & (whole == 0):
                    m2 = m2 | m1
                    t2 = t2 | t1
                    m1 = cutlass.Int32(0)
                    t1 = cutlass.Int32(0)
                # The low count cannot exceed K <= 1024; the high count is bounded by rescue_limit <= 16384.
                packed = (popc(m1) + t1) + ((popc(m2) + t2) << 12)
                inclusive = C.warp_incl_scan_add(packed, lane)
                if lane == 31:
                    s_dw[dw] = inclusive
                cute.arch.barrier()
                prior = cutlass.Int32(0)
                if lane < dw:
                    prior = s_dw[lane]
                cursor = cutlass.Int32(warp_add_i32(prior)) + inclusive - packed
                p1 = dR1 + (cursor & 4095)
                p2 = dR2 + (cursor >> 12)
                lim1 = above
                if whole == cutlass.Int32(1):
                    lim1 = above + m
                if m1 != cutlass.Int32(0):
                    for s in cutlass.range_constexpr(S):
                        if (m1 & cutlass.Int32(1 << s)) != cutlass.Int32(0):
                            idx = (
                                (base4 + tid + cutlass.Int32((s // 4) * BLKC)) << cutlass.Int32(2)
                            ) + cutlass.Int32(s % 4)
                            if p1 < lim1:
                                kv64 = _ks._mkkey_u64_from_bits(
                                    u32_of_f32(_val__regclus(frags, s)),
                                    _ks._token(idx, tp_rank, W),
                                )
                                self._stage_push_remote(push_addr, p1, kv64)
                            p1 = p1 + cutlass.Int32(1)
                if t1 == cutlass.Int32(1):
                    if p1 < lim1:
                        kv64 = _ks._mkkey_u64_from_bits(
                            u32_of_f32(tval), _ks._token(tix, tp_rank, W)
                        )
                        self._stage_push_remote(push_addr, p1, kv64)
                    p1 = p1 + cutlass.Int32(1)
                if m2 != cutlass.Int32(0):
                    for s in cutlass.range_constexpr(S):
                        if (m2 & cutlass.Int32(1 << s)) != cutlass.Int32(0):
                            idx = (
                                (base4 + tid + cutlass.Int32((s // 4) * BLKC)) << cutlass.Int32(2)
                            ) + cutlass.Int32(s % 4)
                            rnk = p2 >> cutlass.Int32(LCMPC)
                            j = (p2 & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)
                            _st_shared_cluster_i32(
                                _mapa_shared_cluster_addr(ck_addr + j, rnk),
                                fkey(_val__regclus(frags, s)),
                            )
                            _st_shared_cluster_i32(_mapa_shared_cluster_addr(ci_addr + j, rnk), idx)
                            p2 = p2 + cutlass.Int32(1)
                if t2 == cutlass.Int32(1):
                    rnk = p2 >> cutlass.Int32(LCMPC)
                    j = (p2 & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)
                    _st_shared_cluster_i32(_mapa_shared_cluster_addr(ck_addr + j, rnk), fkey(tval))
                    _st_shared_cluster_i32(_mapa_shared_cluster_addr(ci_addr + j, rnk), tix)
                    p2 = p2 + cutlass.Int32(1)

            # P8: cluster sync + early PDL release of the dependent 1-shot merge kernel.
            cute.arch.barrier()
            _cluster_sync_aligned()
            cute.arch.griddepcontrol_launch_dependents()

            # Degenerate exact cluster rescue (hint_free): stage into rank-0 s_push.
            if degen != cutlass.Int32(0):
                if cutlass.const_expr(striped):
                    # Degenerate and tied rows use the radix fallback's natural token order.
                    base4 = rank * BLK * vectors
                    tix = (n4 << 2) + tid
                    for part in cutlass.range_constexpr(vectors):
                        index = base4 + tid + part * BLK
                        if index < n4:
                            ld_g_f32x4(atom128, x_addr, index, frags[part])
                        else:
                            for elem in cutlass.range_constexpr(4):
                                frags[part][elem] = cutlass.Float32(_NEG_INF__regclus)
                    if (rank == 0) & (tid < ntail):
                        tval = ldg_f32(x_addr, tix)
                rlo = cutlass.Uint32(0)
                rhi = cutlass.Uint32(0xFFFFFFFF)
                needC = k
                aboveC = cutlass.Int32(0)
                mm = n
                done = cutlass.Int32(0)
                tie_m = cutlass.Int32(1)
                ethr = cutlass.Int64(0)
                for level in cutlass.range_constexpr(4):
                    if done == cutlass.Int32(0):
                        if needC == mm:
                            ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                            aboveC = k
                            needC = cutlass.Int32(0)
                            tie_m = cutlass.Int32(0)
                            done = cutlass.Int32(1)
                    if done == cutlass.Int32(0):
                        sh2 = cutlass.Int32(0)
                        if cutlass.const_expr(level < 3):
                            sh2 = cutlass.Int32(22 - level * 10)
                        _clear_push_histogram(s_hist, tid, BLK)
                        cute.arch.barrier()
                        for s in cutlass.range_constexpr(S):
                            idx = (
                                (base4 + tid + cutlass.Int32((s // 4) * self.blk))
                                << cutlass.Int32(2)
                            ) + cutlass.Int32(s % 4)
                            uk = fkey(_val__regclus(frags, s))
                            if (
                                idx < (n4 << cutlass.Int32(2))
                                and cutlass.Uint32(uk) >= cutlass.Uint32(rlo)
                                and cutlass.Uint32(uk) <= cutlass.Uint32(rhi)
                            ):
                                bn = (cutlass.Uint32(uk) - cutlass.Uint32(rlo)) >> cutlass.Uint32(
                                    sh2
                                )
                                atomic_add_cta(
                                    s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1)
                                )
                        if rank == cutlass.Int32(0) and tid < ntail:
                            uk = fkey(tval)
                            if cutlass.Uint32(uk) >= cutlass.Uint32(rlo) and cutlass.Uint32(
                                uk
                            ) <= cutlass.Uint32(rhi):
                                bn = (cutlass.Uint32(uk) - cutlass.Uint32(rlo)) >> cutlass.Uint32(
                                    sh2
                                )
                                atomic_add_cta(
                                    s_hist.iterator + cutlass.Int32(bn), cutlass.Int32(1)
                                )
                        _cluster_sync_aligned()
                        tot_a = cutlass.Int32(0)
                        for r_c in cutlass.range_constexpr(CS):
                            ma = _mapa_shared_cluster_addr(
                                hist_addr + (tid << cutlass.Int32(2)), cutlass.Int32(r_c)
                            )
                            tot_a = tot_a + _ld_shared_cluster_i32(ma)
                        s_mrg[tid] = tot_a
                        if cutlass.const_expr(self.compact):
                            if tid + BLK < NB:
                                upper, _ = _cluster_histogram_bin(hist_addr, tid + BLK, rank, CS)
                                s_mrg[tid + BLK] = upper
                        cute.arch.barrier()
                        find_cross(s_mrg, needC, tid, s_res, nb=NB)
                        cute.arch.barrier()
                        aboveC = aboveC + s_res[RES_ABOVE]
                        needC = needC - s_res[RES_ABOVE]
                        mm = s_res[RES_M]
                        rlo = cutlass.Uint32(rlo) + (
                            cutlass.Uint32(s_res[RES_B]) << cutlass.Uint32(sh2)
                        )
                        rhi = cutlass.Uint32(rlo) + (
                            (cutlass.Uint32(1) << cutlass.Uint32(sh2)) - cutlass.Uint32(1)
                        )
                        ethr = cutlass.Int64(cutlass.Uint32(rlo))
                        _cluster_sync_aligned()
                masks_a = cutlass.Int32(0)
                masks_t = cutlass.Int32(0)
                for s in cutlass.range_constexpr(S):
                    idx = (
                        (base4 + tid + cutlass.Int32((s // 4) * self.blk)) << cutlass.Int32(2)
                    ) + cutlass.Int32(s % 4)
                    uk = fkey(_val__regclus(frags, s))
                    if idx < (n4 << cutlass.Int32(2)):
                        if cutlass.Int64(cutlass.Uint32(uk)) > ethr:
                            masks_a = masks_a | cutlass.Int32(1 << s)
                        if tie_m != cutlass.Int32(0) and cutlass.Int64(cutlass.Uint32(uk)) == ethr:
                            masks_t = masks_t | cutlass.Int32(1 << s)
                count_a = cutlass.Int32(warp_add_i32(popc(masks_a)))
                count_t = cutlass.Int32(warp_add_i32(popc(masks_t)))
                if lane == cutlass.Int32(0):
                    s_dw[dw] = count_a
                    s_dw[32 + dw] = count_t
                cute.arch.barrier()
                ca = cutlass.Int32(0)
                ct = cutlass.Int32(0)
                if lane < cutlass.Int32(NW):
                    ca = s_dw[lane]
                    ct = s_dw[32 + lane]
                ca = cutlass.Int32(warp_add_i32(ca))
                ct = cutlass.Int32(warp_add_i32(ct))
                if tid == cutlass.Int32(0):
                    s_cnt[0] = ca
                    s_cnt[1] = ct
                _cluster_sync_aligned()
                rank_a = cutlass.Int32(0)
                rank_t = cutlass.Int32(0)
                full_a = cutlass.Int32(0)
                full_t = cutlass.Int32(0)
                for r_c in cutlass.range_constexpr(CS):
                    ca = _ld_shared_cluster_i32(
                        _mapa_shared_cluster_addr(sbase + cutlass.Int32(6 * 4), cutlass.Int32(r_c))
                    )
                    ct = _ld_shared_cluster_i32(
                        _mapa_shared_cluster_addr(sbase + cutlass.Int32(7 * 4), cutlass.Int32(r_c))
                    )
                    if cutlass.Int32(r_c) < rank:
                        rank_a = rank_a + ca
                        rank_t = rank_t + ct
                    full_a = full_a + ca
                    full_t = full_t + ct
                _cluster_sync_aligned()
                run_a = rank_a
                run_t = rank_t
                lml = cutlass.Int32(cute.arch.lanemask_lt())
                for u in cutlass.range_constexpr(VPT):
                    bits_a = (masks_a >> cutlass.Int32(4 * u)) & cutlass.Int32(15)
                    bits_t = (masks_t >> cutlass.Int32(4 * u)) & cutlass.Int32(15)
                    ca = popc(bits_a)
                    ct = popc(bits_t)
                    wa = cutlass.Int32(warp_add_i32(ca))
                    wt = cutlass.Int32(warp_add_i32(ct))
                    xa = cutlass.Int32(0)
                    xt = cutlass.Int32(0)
                    for bit in cutlass.range_constexpr(3):
                        ba = ballot(
                            ((ca >> cutlass.Int32(bit)) & cutlass.Int32(1)) != cutlass.Int32(0)
                        )
                        bt = ballot(
                            ((ct >> cutlass.Int32(bit)) & cutlass.Int32(1)) != cutlass.Int32(0)
                        )
                        xa = xa + (popc(ba & lml) << cutlass.Int32(bit))
                        xt = xt + (popc(bt & lml) << cutlass.Int32(bit))
                    if lane == cutlass.Int32(0):
                        s_dw[dw] = wa
                        s_dw[32 + dw] = wt
                    cute.arch.barrier()
                    va = cutlass.Int32(0)
                    vt = cutlass.Int32(0)
                    if lane < cutlass.Int32(NW):
                        va = s_dw[lane]
                        vt = s_dw[32 + lane]
                    total_a = cutlass.Int32(warp_add_i32(va))
                    total_t = cutlass.Int32(warp_add_i32(vt))
                    if lane >= dw:
                        va = cutlass.Int32(0)
                        vt = cutlass.Int32(0)
                    pa = run_a + cutlass.Int32(warp_add_i32(va)) + xa
                    pt = run_t + cutlass.Int32(warp_add_i32(vt)) + xt
                    cute.arch.barrier()
                    for z in cutlass.range_constexpr(4):
                        idx = (
                            (base4 + tid + cutlass.Int32(u * self.blk)) << cutlass.Int32(2)
                        ) + cutlass.Int32(z)
                        if (bits_a & cutlass.Int32(1 << z)) != cutlass.Int32(0):
                            if pa < aboveC:
                                kv64 = _ks._mkkey_u64_from_bits(
                                    u32_of_f32(frags[u][z]), _ks._token(idx, tp_rank, W)
                                )
                                self._stage_push_remote(push_addr, pa, kv64)
                            pa = pa + cutlass.Int32(1)
                        if (bits_t & cutlass.Int32(1 << z)) != cutlass.Int32(0):
                            if pt < needC:
                                kv64 = _ks._mkkey_u64_from_bits(
                                    u32_of_f32(frags[u][z]), _ks._token(idx, tp_rank, W)
                                )
                                self._stage_push_remote(push_addr, aboveC + pt, kv64)
                            pt = pt + cutlass.Int32(1)
                    run_a = run_a + total_a
                    run_t = run_t + total_t
                if rank == cutlass.Int32(0):
                    uk = fkey(tval)
                    qa = cutlass.Int32(0)
                    qt = cutlass.Int32(0)
                    if tid < ntail:
                        qa = cutlass.Int32(cutlass.Int64(cutlass.Uint32(uk)) > ethr)
                        qt = cutlass.Int32(
                            tie_m != cutlass.Int32(0) and cutlass.Int64(cutlass.Uint32(uk)) == ethr
                        )
                    ba = ballot(qa != cutlass.Int32(0))
                    bt = ballot(qt != cutlass.Int32(0))
                    pa = full_a + popc(ba & lml)
                    pt = full_t + popc(bt & lml)
                    if qa != cutlass.Int32(0) and pa < aboveC:
                        kv64 = _ks._mkkey_u64_from_bits(
                            u32_of_f32(tval), _ks._token(tix, tp_rank, W)
                        )
                        _ks._sts64_u64(push_addr + (pa << cutlass.Int32(3)), kv64)
                    if qt != cutlass.Int32(0) and pt < needC:
                        kv64 = _ks._mkkey_u64_from_bits(
                            u32_of_f32(tval), _ks._token(tix, tp_rank, W)
                        )
                        _ks._sts64_u64(push_addr + ((aboveC + pt) << cutlass.Int32(3)), kv64)
                _cluster_sync_aligned()

            # P9: rank-0 crossing-bin selection -> local SMEM s_push.
            if rank == cutlass.Int32(0) and degen == cutlass.Int32(0):
                if whole == cutlass.Int32(0):
                    mc = m
                    if mc <= cutlass.Int32(QUADC__regclus):
                        # Each group ranks one candidate against the crossing set.
                        # A lower token id breaks an equal-score tie.
                        i = dw
                        while i < mc:
                            uq = cutlass.Uint32(s_ck[i])
                            uci = s_ci[i]
                            better = cutlass.Int32(0)
                            j = lane
                            while j < mc:
                                vq = cutlass.Uint32(s_ck[j])
                                better += cutlass.Int32((vq > uq) | ((vq == uq) & (s_ci[j] < uci)))
                                j += 32
                            rnk = cutlass.Int32(warp_add_i32(better))
                            if (lane == 0) & (rnk < need):
                                kv64 = _ks._mkkey_u64_from_fkey(uq, _ks._token(uci, tp_rank, W))
                                _ks._sts64_u64(push_addr + ((above + rnk) << 3), kv64)
                            i += BLK // 32
                    else:
                        if tid == cutlass.Int32(0):
                            s_kmm[0] = cutlass.Uint32(0xFFFFFFFF)
                            s_kmm[1] = cutlass.Uint32(0)
                        cute.arch.barrier()
                        i = tid
                        while i < mc:
                            kv = cutlass.Uint32(
                                _ld_shared_cluster_i32(
                                    _mapa_shared_cluster_addr(
                                        ck_addr
                                        + ((i & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)),
                                        i >> cutlass.Int32(LCMPC),
                                    )
                                )
                            )
                            atomic_min_cta(s_kmm.iterator, kv)
                            atomic_max_cta(s_kmm.iterator + 1, kv)
                            i = i + cutlass.Int32(BLK)
                        cute.arch.barrier()
                        rlo = cutlass.Uint32(s_kmm[0])
                        rhi = cutlass.Uint32(s_kmm[1])
                        ethr = cutlass.Int64(cutlass.Uint32(rlo))
                        aboveC = cutlass.Int32(0)
                        needC = need
                        mm = mc
                        lev = cutlass.Int32(0)
                        done = cutlass.Int32(0)
                        while done == cutlass.Int32(0):
                            if needC == mm:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                aboveC = aboveC + mm
                                needC = cutlass.Int32(0)
                                done = cutlass.Int32(1)
                            if done == cutlass.Int32(0):
                                if cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                    done = cutlass.Int32(1)
                                if lev >= cutlass.Int32(6):
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                    done = cutlass.Int32(1)
                            if done == cutlass.Int32(0):
                                d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                b2w = cutlass.Int32(32) - clz_i32(
                                    cutlass.Int32(d2 | cutlass.Uint32(1))
                                )
                                sh2 = cutlass.Int32(0)
                                if b2w > cutlass.Int32(LNB):
                                    sh2 = b2w - cutlass.Int32(LNB)
                                _clear_push_histogram(s_hist, tid, BLK)
                                cute.arch.barrier()
                                i = tid
                                while i < mc:
                                    unar = cutlass.Uint32(
                                        _ld_shared_cluster_i32(
                                            _mapa_shared_cluster_addr(
                                                ck_addr
                                                + (
                                                    (i & cutlass.Int32(CMPC - 1))
                                                    << cutlass.Int32(2)
                                                ),
                                                i >> cutlass.Int32(LCMPC),
                                            )
                                        )
                                    )
                                    if cutlass.Uint32(unar) >= cutlass.Uint32(rlo):
                                        if cutlass.Uint32(unar) <= cutlass.Uint32(rhi):
                                            bnn = (
                                                cutlass.Uint32(unar) - cutlass.Uint32(rlo)
                                            ) >> cutlass.Uint32(sh2)
                                            bnn = _umin_u32__regclus(bnn, cutlass.Uint32(NB - 1))
                                            atomic_add_cta(
                                                s_hist.iterator + cutlass.Int32(bnn),
                                                cutlass.Int32(1),
                                            )
                                    i = i + cutlass.Int32(BLK)
                                cute.arch.barrier()
                                find_cross(s_hist, needC, tid, s_res, nb=NB)
                                cute.arch.barrier()
                                aboveC = aboveC + s_res[RES_ABOVE]
                                needC = needC - s_res[RES_ABOVE]
                                mm = s_res[RES_M]
                                b_lv = s_res[RES_B]
                                nlo = cutlass.Uint32(rlo) + (
                                    cutlass.Uint32(b_lv) << cutlass.Uint32(sh2)
                                )
                                if b_lv != cutlass.Int32(NB - 1):
                                    rhi = nlo + (
                                        (cutlass.Uint32(1) << cutlass.Uint32(sh2))
                                        - cutlass.Uint32(1)
                                    )
                                rlo = nlo
                                lev = lev + cutlass.Int32(1)
                        cute.arch.barrier()
                        lml = cutlass.Int32(cute.arch.lanemask_lt())
                        it2 = (mc + cutlass.Int32(self.blk - 1)) // cutlass.Int32(self.blk)
                        run1 = cutlass.Int32(0)
                        run2 = cutlass.Int32(0)
                        det_lo = cutlass.Uint32(0xFFFFFFFF) - (
                            cutlass.Uint32(n) - cutlass.Uint32(1)
                        )
                        det_hi = cutlass.Uint32(0xFFFFFFFF)
                        det_need = needC
                        det_thr = cutlass.Int64(-1)
                        det_sh = cutlass.Uint32(0)
                        det_ph = cutlass.Int32(1)
                        if needC > cutlass.Int32(0):
                            if mm > needC:
                                det_ph = cutlass.Int32(0)
                        while det_ph <= cutlass.Int32(1):
                            if det_ph == cutlass.Int32(0):
                                det_d = cutlass.Uint32(det_hi) - cutlass.Uint32(det_lo)
                                det_bw = cutlass.Int32(32) - clz_i32(
                                    cutlass.Int32(det_d | cutlass.Uint32(1))
                                )
                                det_s = det_bw - cutlass.Int32(LNB)
                                if det_s < cutlass.Int32(0):
                                    det_s = cutlass.Int32(0)
                                det_sh = cutlass.Uint32(det_s)
                                _clear_push_histogram(s_hist, tid, BLK)
                                cute.arch.barrier()
                            it = cutlass.Int32(0)
                            while it < it2:
                                i = it * cutlass.Int32(BLK) + tid
                                uke = cutlass.Uint32(0)
                                idv = cutlass.Int32(0)
                                if i < mc:
                                    uke = cutlass.Uint32(
                                        _ld_shared_cluster_i32(
                                            _mapa_shared_cluster_addr(
                                                ck_addr
                                                + (
                                                    (i & cutlass.Int32(CMPC - 1))
                                                    << cutlass.Int32(2)
                                                ),
                                                i >> cutlass.Int32(LCMPC),
                                            )
                                        )
                                    )
                                    idv = _ld_shared_cluster_i32(
                                        _mapa_shared_cluster_addr(
                                            ci_addr
                                            + ((i & cutlass.Int32(CMPC - 1)) << cutlass.Int32(2)),
                                            i >> cutlass.Int32(LCMPC),
                                        )
                                    )
                                q1f = cutlass.Int32(0)
                                q2f = cutlass.Int32(0)
                                if i < mc:
                                    if cutlass.Int64(cutlass.Uint32(uke)) > ethr:
                                        q1f = cutlass.Int32(1)
                                    if cutlass.Int64(cutlass.Uint32(uke)) == ethr:
                                        det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(idv)
                                        if det_ph == cutlass.Int32(0):
                                            if cutlass.Uint32(det_u) >= cutlass.Uint32(det_lo):
                                                if cutlass.Uint32(det_u) <= cutlass.Uint32(det_hi):
                                                    det_b = (
                                                        cutlass.Uint32(det_u)
                                                        - cutlass.Uint32(det_lo)
                                                    ) >> cutlass.Uint32(det_sh)
                                                    if det_b > cutlass.Uint32(NB - 1):
                                                        det_b = cutlass.Uint32(NB - 1)
                                                    atomic_add_cta(
                                                        s_hist.iterator + cutlass.Int32(det_b),
                                                        cutlass.Int32(1),
                                                    )
                                        else:
                                            if cutlass.Int64(cutlass.Uint32(det_u)) > det_thr:
                                                q2f = cutlass.Int32(1)
                                if det_ph == cutlass.Int32(1):
                                    n1 = ballot(q1f == cutlass.Int32(1))
                                    n2 = ballot(q2f == cutlass.Int32(1))
                                    if lane == cutlass.Int32(0):
                                        s_dw[dw] = popc(n1)
                                        s_dw[32 + dw] = popc(n2)
                                    cute.arch.barrier()
                                    v1 = cutlass.Int32(0)
                                    v2 = cutlass.Int32(0)
                                    if lane < cutlass.Int32(NW):
                                        v1 = s_dw[lane]
                                        v2 = s_dw[32 + lane]
                                    tot1 = cutlass.Int32(warp_add_i32(v1))
                                    tot2 = cutlass.Int32(warp_add_i32(v2))
                                    if lane >= dw:
                                        v1 = cutlass.Int32(0)
                                        v2 = cutlass.Int32(0)
                                    b1 = run1 + cutlass.Int32(warp_add_i32(v1))
                                    b2 = run2 + cutlass.Int32(warp_add_i32(v2))
                                    run1 = run1 + tot1
                                    run2 = run2 + tot2
                                    if it + cutlass.Int32(1) < it2:
                                        cute.arch.barrier()
                                    p1e = b1 + popc(n1 & lml)
                                    p2e = b2 + popc(n2 & lml)
                                    if q1f == cutlass.Int32(1):
                                        if p1e < aboveC:
                                            kv64 = _ks._mkkey_u64_from_fkey(
                                                uke, _ks._token(idv, tp_rank, W)
                                            )
                                            _ks._sts64_u64(
                                                push_addr + ((above + p1e) << cutlass.Int32(3)),
                                                kv64,
                                            )
                                    if q2f == cutlass.Int32(1):
                                        if p2e < needC:
                                            kv64 = _ks._mkkey_u64_from_fkey(
                                                uke, _ks._token(idv, tp_rank, W)
                                            )
                                            _ks._sts64_u64(
                                                push_addr
                                                + ((above + aboveC + p2e) << cutlass.Int32(3)),
                                                kv64,
                                            )
                                it = it + cutlass.Int32(1)
                            if det_ph == cutlass.Int32(0):
                                cute.arch.barrier()
                                find_cross(s_hist, det_need, tid, s_res, nb=NB)
                                cute.arch.barrier()
                                det_need = det_need - s_res[RES_ABOVE]
                                det_m = s_res[RES_M]
                                det_bin = s_res[RES_B]
                                det_nlo = cutlass.Uint32(det_lo) + (
                                    cutlass.Uint32(det_bin) << cutlass.Uint32(det_sh)
                                )
                                if det_bin != cutlass.Int32(NB - 1):
                                    det_top = det_nlo + (
                                        (cutlass.Uint32(1) << cutlass.Uint32(det_sh))
                                        - cutlass.Uint32(1)
                                    )
                                    if cutlass.Uint32(det_top) >= cutlass.Uint32(det_nlo):
                                        if cutlass.Uint32(det_top) < cutlass.Uint32(det_hi):
                                            det_hi = det_top
                                det_lo = det_nlo
                                if det_need == det_m:
                                    det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(
                                        1
                                    )
                                    det_ph = cutlass.Int32(1)
                                elif cutlass.Uint32(det_lo) >= cutlass.Uint32(det_hi):
                                    det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(
                                        1
                                    )
                                    det_ph = cutlass.Int32(1)
                            else:
                                det_ph = cutlass.Int32(2)

            # P9.5: Rank 0 pushes all K staged keys + certificate header over NVLink.
            if rank == cutlass.Int32(0):
                cute.arch.barrier()
                self._emit_push_epilogue(
                    tid,
                    lane,
                    dw,
                    row,
                    push_addr,
                    s_wmn_i32,
                    cutlass.Int32(1),
                    ws_mc,
                    peers,
                    hdr_off,
                    cand_off,
                    state,
                    rows_max,
                    tp_rank,
                )

            # P10: Final cluster rendezvous.
            _cluster_sync_aligned()

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        row_lens: cute.Tensor,
        n: cutlass.Int32,
        ks_kv_lens: cutlass.Int64,
        ks_next_n: cutlass.Int32,
        ws_mc: cutlass.Int64,
        peers: cutlass.Int64,
        hdr_off: cutlass.Int64,
        cand_off: cutlass.Int64,
        state: cutlass.Int64,
        rows_max: cutlass.Int32,
        tp_rank: cutlass.Int32,
        stream,
    ):
        b = logits.shape[0]
        self.kernel(
            logits,
            row_lens,
            n,
            ks_kv_lens,
            ks_next_n,
            ws_mc,
            peers,
            hdr_off,
            cand_off,
            state,
            rows_max,
            tp_rank,
        ).launch(
            grid=(self.cs, b, 1),
            block=(self.blk, 1, 1),
            cluster=(self.cs, 1, 1),
            stream=stream,
            smem=self.smem_bytes,
            min_blocks_per_mp=1,
            use_pdl=True,
        )


GvrRegClusPushKernel.kernel.set_name_prefix(
    GvrRegClusPushKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_COMPILE_CACHE__regclus_push: dict = {}


def get_compiled__regclus_push(
    tpl: tuple[int, int, int, int],
    ks_world: int,
    ks_mcast: bool,
    options: str = "",
    order_stripes: bool = False,
    adaptive: bool = False,
) -> Any:
    """Compile (or fetch) the ``GvrRegClusPushKernel`` for ``(tpl, ks_world, ks_mcast)``."""
    key = (tuple(tpl), int(ks_world), bool(ks_mcast), str(options), order_stripes, adaptive)
    compiled = _COMPILE_CACHE__regclus_push.get(key)
    if compiled is None:
        from cutlass.cute import runtime as _crt

        kernel = GvrRegClusPushKernel(
            tpl,
            ks_world=ks_world,
            ks_mcast=ks_mcast,
            order_stripes=order_stripes,
            adaptive=adaptive,
        )
        nb_, nc_ = cute.sym_int(), cute.sym_int()
        lg_fake = _crt.make_fake_compact_tensor(
            cutlass.Float32, (nb_, nc_), stride_order=(1, 0), assumed_align=16
        )
        v0_ = cute.sym_int()
        rl_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (v0_,), stride_order=(0,), assumed_align=4
        )
        fake_stream = _crt.make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = ("--enable-tvm-ffi " + options).strip()
        compiled = cute.compile(
            kernel,
            lg_fake,
            rl_fake,
            cutlass.Int32(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            cutlass.Int32(0),
            stream=fake_stream,
            options=opts,
        )
        _COMPILE_CACHE__regclus_push[key] = compiled
    return compiled


def can_use_regclus_push(
    rows: int,
    npad: int,
    local_k: int,
    max_local_len: int,
    ks_world: int,
    num_sms: int = 148,
    sm_version: int = 103,
) -> Optional[tuple[int, int, int, int]]:
    """Return ``(BLK, VPT, CS, K)`` if :class:`GvrRegClusPushKernel` serves this local Top-L
    shape directly into the key-shard Lamport workspace, else None."""
    if (
        rows <= 0
        or max_local_len <= 0
        or npad <= 0
        or local_k not in (256, 512, 1024)
        or ks_world < 4
        or ks_world > 32
        or (ks_world & (ks_world - 1)) != 0
        or ks_world * local_k > 8192
    ):
        return None
    from .gvr_topk_decode_host import route

    n_env = min(max(int(max_local_len), 1), int(npad))
    plan = route(rows, n_env, npad, local_k, num_sms=num_sms, sm_version=sm_version)
    if plan.get("kernel") != "reg_clus":
        return None
    tpl = tuple(plan["tpl"])
    if len(tpl) != 4 or tpl[0] != BLKC or tpl[1] not in (1, 2, 4) or tpl[2] not in (2, 4, 8):
        return None
    return tpl


def run_regclus_push(
    tpl: tuple[int, int, int, int],
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    max_local_len: int,
    merge: Any,
    kv_lens: torch.Tensor,
    next_n: int,
    order_stripes: bool = False,
    adaptive: bool = False,
) -> None:
    """Launch :class:`GvrRegClusPushKernel` directly into ``merge``'s Lamport slots."""
    rows = logits.shape[0]
    if rows == 0:
        return
    npad = logits.stride(0) if rows > 1 else logits.shape[1]
    lg = logits
    if not logits.is_contiguous():
        need = logits.storage_offset() + rows * npad
        if logits.untyped_storage().size() // logits.element_size() < need:
            raise RuntimeError("logits view storage too small to widen to its row stride")
        lg = logits.as_strided((rows, npad), (npad, 1), logits.storage_offset())
    n_env = min(max(int(max_local_len), 1), npad)
    if rows == next_n == 8 and merge.world == 16 and merge.mc:
        if adaptive and tpl == (BLKC, 4, 8, 256) and n_env <= 65792:
            tpl = (640, 4, 8, 256)
    key = (tuple(tpl), int(merge.world), bool(merge.mc != 0), "", order_stripes, adaptive)
    fn = _COMPILE_CACHE__regclus_push.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "regclus push kernel not compiled for this shape — warm up before CUDA graph capture"
            )
        fn = get_compiled__regclus_push(
            tpl, merge.world, merge.mc != 0, order_stripes=order_stripes, adaptive=adaptive
        )
    fn(
        lg,
        row_lens,
        int(n_env),
        int(kv_lens.data_ptr()),
        int(next_n),
        int(merge.mc),
        int(merge.peers.data_ptr()),
        int(merge.hdr_off),
        int(merge.cand_off),
        int(merge.state.data_ptr()),
        int(merge.rows_max),
        int(merge.rank),
    )
