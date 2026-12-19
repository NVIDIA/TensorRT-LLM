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
# O is the output accumulator and l the row sum of P.
# ruff: noqa: E741
"""NVFP4 QK + NVFP4 PV attention for sm_120a (RTX PRO 6000), built on the warp-level MMAs (mma.sync).

One CTA per work unit (128 query rows of one (batch, head)) runs the whole key sequence, a tile of 128 keys at a time:
    * QK: S = Q' K'^T over the 192 channels of Q' and K' on the block-scaled NVFP4 MMA (kind::mxf4nvf4, m16n8k64).
    * Softmax (softmax.py): log2 units, lazy rescale at the threshold T of the build, I-ExpCast, NVFP4 P coded
      against its decoded scales.
    * PV: O += P V' on the same MMA, with V' = V minus its 16-key means in V's own 128 channels (key-contiguous E2M1
      codes, UE4M3 scales per channel and 16 keys).
    * Means: the 16-key block sums of the unquantized P times v_mean on BF16 MMAs (m16n8k16, one k per block of a
      tile pair). o = (P V' + means) * v4_scale / (row sum).
Schedule:
    * Eight query warps of 16 rows keep Q', P, the scores and O in registers. The warps w and w + 4 form a pair and
      alternate their MMA bursts [QK(kt), PV(kt - 1), means] under a turn barrier, so that each warp runs its softmax
      while its partner issues MMAs.
    * The key tiles come from the packed images of layout.py through a ring of NST = 4 shared-memory stages (K' and
      V' codes and scales) and two means slots (one per tile pair), filled by TMA bulk copies.
    * A full mbarrier per stage signals the landing, and an empty mbarrier with a release counter lets the last warp
      that leaves a stage refill it, so no warp waits for the others. The tile loop is unrolled over the four stages
      (static stage addresses, one phase toggle of the barriers per cycle).
    * An unpaired last tile shares its means slot with the pair that ends three tiles before it: its means copy is
      deferred until the last reader of that pair has left, and completes the same full-barrier phase as its codes.
Variants:
    * SQ, SK, H and the split plan are run-time arguments: thread 0 writes the valid keys and the key range of the CTA
      into words of shared memory, which the tile ring, the mask and the epilogue read where they need them.
    * The last tile of the keys is masked past them.
    * The last units % nsm units (query tile, head, batch) of the grid (nsm: the SM count) run as two CTAs over half
      of the keys each; the half that finishes second merges them in key order (split_plan, epilogue_partial).
"""

import math

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32, Int64, Uint32

from ...common.expmath import bf16x2, f2u, subnormal_scale, u2f
from ...common.mem import gptr, load_invariant, load_vector, mbar_wait, sptr, store_vector
from ...common.state import State
from ...constants import E2M1_MAX, E4M3_MAX, LSE_LANDING_BIAS_LOG2_NVFP4
from ..ptx.nvfp4pv import (
    atom_add_shared_u32_elect,
    barrier_turn,
    bulk_complete,
    ld_global_nc_b32_pred,
)
from ..ptx.shared import ldsm_b16_x4, ldsm_b16_x4_trans, mma_bf16, mma_nvf4
from ..valid_len import live_rows, valid_len
from .layout import IMG_NOVM, SK_OFF, SKSF_OFF, STAGE, SV_OFF, SVM_OFF, SVSF_OFF, key_tiles
from .softmax import softmax_phase

NWARPS = 8
NTHREADS = 32 * NWARPS
# shared memory (bytes): NST stages of a tile's K' and V' codes and scales, two means slots (one per tile pair), then
# the full mbarriers (8 B each), the empty mbarriers and the release counters (4 B each)
NST = 4
CODE_STAGE = IMG_NOVM
MEANS_OFF = NST * CODE_STAGE
MEANS_STAGE = STAGE - SVM_OFF
BAR_OFF = MEANS_OFF + 2 * MEANS_STAGE
EBAR_OFF = BAR_OFF + 8 * NST
CNT_OFF = EBAR_OFF + 8 * NST
# offsets from the release counters of the words of the CTA: the arrival count of a split unit's halves, the valid keys
# of its batch element, the first and the end tile of its key range
CNT_ARRIVED = 4 * NST
CNT_VALID = CNT_ARRIVED + 4
CNT_FIRST = CNT_VALID + 4
CNT_END = CNT_FIRST + 4
SMEM_BYTES = BAR_OFF + 128
# a thread's record of a split half: its 64 O values, two row sums and two anchors (f32); a unit's two halves
PART_BYTES = 272
RECORD_BYTES = 2 * NTHREADS * PART_BYTES
assert SMEM_BYTES <= 99 * 1024


# ------------------------------------------------------------------------------------------------ tile ring
def cta_word(st, off):
    """A word of the CTA (CNT_VALID, CNT_FIRST, CNT_END), read where it is used from shared memory (thread 0 writes
    the words before the first CTA barrier)."""
    return cute.arch.load(sptr(Int32, st.cnt + off), Int32)


def _arm_and_copy(dst, src, mb, vm, counted, copied):
    """Arm the full barrier at mb (counted: plus means bytes), copy a tile's codes and scales (copied: its means)."""
    cute.arch.mbarrier_arrive_and_expect_tx(
        sptr(Int64, mb), IMG_NOVM + (MEANS_STAGE if counted else 0)
    )
    bulk_complete(dst, src, IMG_NOVM, mb)
    if copied:
        bulk_complete(vm, src + IMG_NOVM, MEANS_STAGE, mb)


@cute.jit
def load_tile(st, kt, stage, initial: cutlass.Constexpr):
    """Issue the TMA copies of tile kt into stage `stage` and arm its full barrier: the codes and scales and, for an
    odd tile (the means of its pair) or the unpaired last tile, the means rows into the means slot of the stage pair.
    initial: one of the first loads of the range, into an empty ring. The barrier's byte count includes a deferred
    means copy. stage is known at trace time, except in the last iterations of a range."""
    dst = st.smem + stage * CODE_STAGE
    mb = st.bar + 8 * stage
    src = st.img + Int64(kt) * STAGE
    vm = st.smem + MEANS_OFF + (stage // 2) * MEANS_STAGE
    if cutlass.const_expr(not isinstance(stage, int)):
        # a refill into a stage known at run time: an odd tile with the means of its pair, the unpaired last tile
        # with its means deferred, any other even tile without
        if ((stage & 1) == 1) | (kt == cta_word(st, CNT_END) - 1):
            _arm_and_copy(dst, src, mb, vm, True, False)
            if (stage & 1) == 1:
                bulk_complete(vm, src + IMG_NOVM, MEANS_STAGE, mb)
        else:
            _arm_and_copy(dst, src, mb, vm, False, False)
    elif cutlass.const_expr(stage % 2 == 1):
        _arm_and_copy(dst, src, mb, vm, True, True)
    else:
        if kt == cta_word(st, CNT_END) - 1:
            # The barrier counts the means bytes too. A short initial range has no older pair in the means slot and
            # copies them here; otherwise the last releaser of odd tile kt - 3, whose means the slot holds, does.
            _arm_and_copy(dst, src, mb, vm, True, initial)
        else:
            _arm_and_copy(dst, src, mb, vm, False, False)


def _copy_tail_means(st, s, ph, tail):
    """Copy the means rows of the unpaired last tile `tail` into the slot of those of the released tile tail - 3 (in
    stage s), all reads of which finish before these bytes complete the tail's full barrier."""
    mbar_wait(st.ebar + 8 * s, ph)
    cute.arch.fence_proxy("async.shared", space="cta")
    tail_stage = (s + NST - 1) & (NST - 1)
    bulk_complete(
        st.smem + MEANS_OFF + (tail_stage >> 1) * MEANS_STAGE,
        st.img + Int64(tail) * STAGE + SVM_OFF,
        MEANS_STAGE,
        st.bar + 8 * tail_stage,
    )


@cute.jit
def release_tile(st, kt, stage, phase):
    """This warp is done with tile kt's stage `stage` (empty-barrier phase parity `phase`): every thread fences its
    reads into the async proxy and arrives on the stage's empty mbarrier; the last of the 8 warps (elected by a shared
    counter) waits for that phase, which has then completed, and refills the stage with tile kt + NST (below the end
    tile of the range). No warp waits for the others here."""
    s = Int32(stage)
    ph = Int32(phase)
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.mbarrier_arrive(sptr(Int64, st.ebar + 8 * s))
    cute.arch.sync_warp()
    old = atom_add_shared_u32_elect(st.cnt + 4 * s)
    nxt = kt + NST
    if (old & 7) == 7:
        end = cta_word(st, CNT_END)
        if nxt < end:
            mbar_wait(st.ebar + 8 * s, ph)
            cute.arch.fence_proxy("async.shared", space="cta")
            load_tile(st, nxt, stage, False)
        elif cutlass.const_expr(not isinstance(stage, int) or stage % 2 == 1):
            if (kt == end - 4) & ((end & 1) == 1):
                _copy_tail_means(st, s, ph, end - 1)


# ------------------------------------------------------------------------------------------------ MMA bursts
@cute.jit
def qk_phase(st, masked: cutlass.Constexpr, pre):
    """S = Q' K'^T of the tile at pre["sbq"] (its first B fragments preloaded in pre["bq"]); masked: the keys from the
    run-time count st.mask[0] on are masked."""
    sb = pre["sbq"]
    # The K' scale words are loaded after the turn barrier.
    ksw = [load_vector(sptr(Int32, sb + st.ksf_lane + 512 * a, 16), 4) for a in range(3)]
    Sacc = [[Float32(0.0)] * 4 for _ in range(16)]
    for a in cutlass.range_constexpr(3):
        for jp in cutlass.range_constexpr(8):
            if cutlass.const_expr(a == 0 and jp < len(pre["bq"])):
                bfr = pre["bq"][jp]
            else:
                bfr = ldsm_b16_x4(sb + SK_OFF + a * 4096 + jp * 256 + st.ldsm_off)
            for e in cutlass.range_constexpr(2):
                j = 2 * jp + e
                sidx = 2 * (j >> 3) + ((j >> 2) & 1)
                Sacc[j] = mma_nvf4(
                    Sacc[j], st.qa[a], [bfr[2 * e], bfr[2 * e + 1]], st.qsf[a], ksw[a][sidx], j & 3
                )
    if cutlass.const_expr(masked):
        for j in cutlass.range_constexpr(16):
            s_, h_, i_ = j >> 3, (j >> 2) & 1, j & 3
            for e in cutlass.range_constexpr(2):
                bad = Int32(64 * s_ + 32 * h_ + 2 * i_ + e + 8 * st.t >= st.mask[0])
                Sacc[j][e] = Float32(cutlass.select_(bad != 0, st.ninf, Sacc[j][e]))
                Sacc[j][2 + e] = Float32(cutlass.select_(bad != 0, st.ninf, Sacc[j][2 + e]))
    return Sacc


# straight-line emitters (plain Python: unrolled at trace time)
def emit_pv_kstep(st, sb, Pold, vsw, s_, pre_b=None):
    """O += P(k-step s_) V'(k-step s_), block-scaled FP4, 16 channel tiles (the first B fragments preloaded when
    pre_b is given)."""
    O = st.O
    pa = [Pold[4 * s_ + i] for i in range(4)]
    psf = Pold[8 + s_]
    for jp in range(8):
        if pre_b is not None and jp < len(pre_b):
            bfr = pre_b[jp]
        else:
            bfr = ldsm_b16_x4(sb + SV_OFF + s_ * 4096 + jp * 256 + st.ldsm_off)
        for e in range(2):
            jc = 2 * jp + e
            acc = mma_nvf4(
                [O[4 * jc + x] for x in range(4)],
                pa,
                [bfr[2 * e], bfr[2 * e + 1]],
                psf,
                vsw[jc >> 2][s_],
                jc & 3,
            )
            for x in range(4):
                O[4 * jc + x] = acc[x]


def emit_means(st, mb, lo, hi):
    """O += block sums of the tile pair x v_mean (bf16 m16n8k16: k 0..7 the even tile's blocks in k order, k 8..15
    the odd tile's)."""
    O = st.O
    a = [lo[0], lo[1], hi[0], hi[1]]
    for jp in range(8):
        bvm = ldsm_b16_x4_trans(mb + st.vm_lane + ((((2 * jp) + st.vm_mh) ^ st.vm_pb) << 4))
        for e in range(2):
            jc = 2 * jp + e
            acc = mma_bf16([O[4 * jc + x] for x in range(4)], a, [bvm[2 * e], bvm[2 * e + 1]])
            for x in range(4):
                O[4 * jc + x] = acc[x]


NPRE = 4  # B fragments (ldmatrix.x4) of the QK and of the PV loaded before the turn


def preload(st, has_qk, has_pv, stage):
    """Shared-memory operands of the start of a burst whose QK tile is in stage `stage` (its PV tile in the stage
    before), loaded before the turn barrier, ahead of the burst's first MMAs."""
    pre = {}
    if has_qk:
        sb = st.smem + stage * CODE_STAGE
        pre["sbq"] = sb
        pre["bq"] = [ldsm_b16_x4(sb + SK_OFF + jp * 256 + st.ldsm_off) for jp in range(NPRE)]
    if has_pv:
        prev = (stage + NST - 1) % NST
        sbp = st.smem + prev * CODE_STAGE
        pre["sbp"] = sbp
        mean_slot = prev // 2
        pre["mbp"] = st.smem + MEANS_OFF + mean_slot * MEANS_STAGE
        pre["bv"] = [ldsm_b16_x4(sbp + SV_OFF + jp * 256 + st.ldsm_off) for jp in range(NPRE)]
    return pre


@cute.jit
def burst(
    st,
    masked: cutlass.Constexpr,
    has_qk: cutlass.Constexpr,
    has_pv: cutlass.Constexpr,
    prev_odd: cutlass.Constexpr,
    pre,
):
    """The MMA burst of iteration kt (its operands preloaded in pre): QK(kt), then PV(kt - 1) and the means MMAs of
    the pair ending at kt - 1, back to back. prev_odd: the parity of tile kt - 1; None: an iteration kt of the
    run-time parity st.odd; "last": the last burst of a range whose last tile has parity st.odd (the means of an
    unpaired last tile with zeros)."""
    Sacc = None
    if cutlass.const_expr(has_qk):
        Sacc = qk_phase(st, masked, pre)
    if cutlass.const_expr(has_pv):
        sbp = pre["sbp"]
        Pold = [st.Pst[i] for i in range(12)]
        # The V' scale words are loaded after the turn barrier; the first code fragments come preloaded (pre["bv"]).
        vv = [load_vector(sptr(Int32, sbp + st.vsf_lane + 512 * u, 16), 4) for u in range(2)]
        vsw = [[vv[u >> 1][2 * (u & 1) + s] for s in range(2)] for u in range(4)]
        emit_pv_kstep(st, sbp, Pold, vsw, 0, pre["bv"])
        emit_pv_kstep(st, sbp, Pold, vsw, 1)
        if cutlass.const_expr(prev_odd is None):
            if st.odd == 0:
                emit_means(st, pre["mbp"], [st.Mlo[0], st.Mlo[1]], [Pold[10], Pold[11]])
        elif cutlass.const_expr(prev_odd == "last"):
            hi = [Int32(cutlass.select_(st.odd != 0, Pold[10 + i], Int32(0))) for i in range(2)]
            emit_means(st, pre["mbp"], [st.Mlo[0], st.Mlo[1]], hi)
        elif cutlass.const_expr(prev_odd):
            emit_means(st, pre["mbp"], [st.Mlo[0], st.Mlo[1]], [Pold[10], Pold[11]])
    return Sacc


@cute.jit
def iter_step(st, kt, masked: cutlass.Constexpr, cur_odd: cutlass.Constexpr, stage, phase):
    """Iteration kt (its tile in stage `stage`, full-barrier phase parity `phase`): wait for its tile, take the turn of
    the warp pair, the burst [QK(kt), PV(kt - 1)], hand the turn over, release tile kt - 1, then the softmax of tile kt
    (while the partner warp runs its burst). cur_odd: the parity of kt, None: the run-time parity st.odd."""
    mbar_wait(st.bar + 8 * stage, Int32(phase))
    pre = preload(st, True, True, stage)
    cute.arch.barrier(barrier_id=st.turn_wait, number_of_threads=64)
    Sacc = burst(st, masked, True, True, None if cur_odd is None else not cur_odd, pre)
    cute.arch.barrier_arrive(barrier_id=st.turn_post, number_of_threads=64)
    wrapped = int(stage == 0) if isinstance(stage, int) else Int32(stage == 0)
    release_tile(st, kt - 1, (stage + NST - 1) & (NST - 1), phase ^ wrapped)
    softmax_phase(st, Sacc, masked, cur_odd)


def tile_mask(st, kt):
    """The mask of tile kt (st.mask, read by qk_phase and softmax_phase): its valid keys and the floor of its block
    maxima, those of a tile with keys past the sequence for the last tile of the keys."""
    nv = cta_word(st, CNT_VALID)
    last = kt == (nv - 1) >> 7
    st.mask = (
        Int32(cutlass.select_(last, nv - ((nv - 1) >> 7) * 128, Int32(128))),
        Float32(cutlass.select_(last, Float32(-1e30), st.ninf)),
    )


@cute.jit
def first_iteration(st, k0, n):
    """Start a range of n key tiles from k0 (all initial full barriers begin in relative phase zero): thread 0 issues
    the first loads; iteration k0 is the QK burst only (warp w of a pair takes the first turn) and its softmax."""
    if st.tidx == 0:
        for s in cutlass.range_constexpr(NST):
            if s < n:
                load_tile(st, k0 + s, s, True)
    st.odd = Int32(0)
    tile_mask(st, k0)
    mbar_wait(st.bar, Int32(0))
    pre0 = preload(st, True, False, 0)
    barrier_turn(st.turn_wait, st.isB, "sync")
    Sacc = burst(st, True, True, False, False, pre0)
    cute.arch.barrier_arrive(barrier_id=st.turn_post, number_of_threads=64)
    softmax_phase(st, Sacc, True, False)


@cute.jit
def cycles(st, k0, ncycles):
    """Run ncycles cycles of four unmasked iterations from k0 + 1 (an odd tile first), in the stages 1, 2, 3, 0."""
    phase = Int32(0)
    for mp in cutlass.range(ncycles, unroll=1):
        kt = k0 + 1 + 4 * mp
        next_phase = phase ^ 1
        for j in cutlass.range_constexpr(4):
            ph = next_phase if cutlass.const_expr(j == 3) else phase
            iter_step(st, kt + j, False, j % 2 == 0, (1 + j) % NST, ph)
        phase = next_phase


@cute.jit
def iter_step_tail(st, kt, k0):
    """iter_step for one of the last iterations of a range from k0, whose stage, parity and mask are known at run
    time."""
    stage = kt & 3
    phase = ((kt - k0) >> 2) & 1
    st.odd = kt & 1
    tile_mask(st, kt)
    iter_step(st, kt, True, None, stage, phase)


@cute.jit
def last_burst(st, stage):
    """The last burst of a range (last tile, of parity st.odd, in the stage before `stage`): PV, means; warp w + 4
    hands no turn over."""
    pre1 = preload(st, False, True, stage)
    cute.arch.barrier(barrier_id=st.turn_wait, number_of_threads=64)
    burst(st, False, False, True, "last", pre1)
    barrier_turn(st.turn_post, Int32(1) - st.isB, "arrive")


@cute.jit
def run_range(st):
    """Run the key tiles of the CTA, from its first tile (a multiple of 4) to its end tile. Iteration kt runs the burst
    [QK(kt), PV(kt - 1) (+ means of the pair kt - 2, kt - 1 for an odd kt - 1)] in its turn (warp w of a pair first),
    then the softmax of kt. The up to four iterations after the cycles take their stage at run time; the last tile of
    the keys is masked from its valid keys."""
    k0 = cta_word(st, CNT_FIRST)
    n = cta_word(st, CNT_END) - k0
    first_iteration(st, k0, n)
    cycles(st, k0, cutlass.max(n - 2, 0) >> 2)
    k0 = cta_word(st, CNT_FIRST)
    kend = cta_word(st, CNT_END)
    for kk in cutlass.range(k0 + 1 + 4 * (cutlass.max(kend - k0 - 2, 0) >> 2), kend, unroll=1):
        iter_step_tail(st, kk, k0)
    st.odd = (kend - 1) & 1
    last_burst(st, kend & 3)


# ------------------------------------------------------------------------------------------------ attention kernel
@cute.kernel
def attn_kernel(
    q_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    score_scale_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    img_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    ws_ptr: cute.Pointer,
    SQ: Int32,
    SK: Int32,
    H: Int32,
    NFULL: Int32,
    RSPLIT: Int32,
    KMID: Int32,
    lens_ptr,
    lse_ptr,
    *,
    rescale_threshold: cutlass.Constexpr,
):
    """One work unit per CTA, NTHREADS threads: thread (warp, g, t) holds the query rows 16 warp + g and + 8 of the
    unit's tile, as the warp-level MMAs lay out their fragments. SQ, SK: the sequence lengths of q and of k and v.
    NFULL, RSPLIT, KMID: split_plan of the grid; ws_ptr: the split units' partials and arrival counters. lens_ptr:
    None, or the valid lengths (constants.Lens): the keys of the unit's batch element then end at their length (the
    tiles after the one that holds it are not run), and the query rows that are not valid are zero in o. lse_ptr:
    None, or the FP32 [B, SQ, H] log2 LSE output (store_lse). rescale_threshold: the rescale threshold of the softmax,
    from 0 to log2(448) (ValueError while the kernel is traced otherwise)."""
    nQ = key_tiles(SQ)
    lens = None if cutlass.const_expr(lens_ptr is None) else lens_ptr.map(lambda p: p.toint())

    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    # work unit (query tile, head, batch) of this CTA; the units from NFULL on run as two key halves (part 1, 2)
    unit = bidx
    part = Int32(0)
    if bidx >= NFULL:
        j = bidx - NFULL
        unit = NFULL + (j >> 1)
        part = 1 + (j & 1)
    qt = unit % nQ
    hh = (unit // nQ) % H
    bb = unit // (nQ * H)
    warp = tidx // 32
    lane = tidx % 32
    g = lane // 4
    t = lane % 4
    par = t & 1
    smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024).toint()
    bar = smem + BAR_OFF
    ebar = smem + EBAR_OFF
    cnt = smem + CNT_OFF
    bh = bb * H + hh
    img = img_ptr.toint() + Int64(bh * key_tiles(SK)) * STAGE

    if tidx == 0:
        for s in cutlass.range_constexpr(NST):
            cute.arch.mbarrier_init(sptr(Int64, bar + 8 * s), 1)
            cute.arch.mbarrier_init(sptr(Int64, ebar + 8 * s), NTHREADS)
            cute.arch.store(sptr(Int32, cnt + 4 * s), Int32(0))
        cute.arch.mbarrier_init_fence()
        # the words of the CTA: the keys end at the valid length; a split unit whose keys end in its first half runs
        # in its first CTA alone
        nv = valid_len(None if cutlass.const_expr(lens is None) else lens.keys, bb, SK)
        vt = key_tiles(nv)
        cute.arch.store(sptr(Int32, cnt + CNT_VALID), nv)
        cute.arch.store(
            sptr(Int32, cnt + CNT_FIRST), Int32(cutlass.select_(part == 2, KMID, Int32(0)))
        )
        cute.arch.store(
            sptr(Int32, cnt + CNT_END),
            Int32(cutlass.select_((part == 1) & (vt > KMID), KMID, vt)),
        )
    cute.arch.sync_threads()

    # ---------------------------------------------------------------- per-thread fragment addressing
    m4 = lane >> 3
    r8 = lane & 7
    # ldmatrix.x4 over a pair of 8-row blocks of two 16-byte chunk arrays: matrix m -> (block m >> 1, array m & 1)
    ldsm_off = (m4 & 1) * 2048 + ((m4 >> 1) * 8 + r8) * 16
    # K' scale words of n-tiles i = t: (r % 32) * 4 + r // 32 for the keys 8 (g // 2) + 2 t + g % 2 + 32 (2 s + h)
    ksf_lane = SKSF_OFF + 16 * (8 * (g >> 1) + 2 * t + (g & 1))
    # V' scale words of channel tiles jc = t + 4 u
    vsf_lane = SVSF_OFF + 16 * lane
    # v_mean rows in k order (k position r8 -> block perm[r8] = 2 (r8 % 4) + r8 // 4), chunks swizzled by the block
    # (matrices m: k half m & 1, channel tile 2 jp + (m >> 1)); chunk jc of row r stored at jc ^ (r % 8)
    vm_pb = 2 * (r8 & 3) + (r8 >> 2)
    vm_mh = m4 >> 1
    vm_lane = ((m4 & 1) * 8 + vm_pb) * 256

    # ---------------------------------------------------------------- Q' fragments and scales (registers)
    row_g = qt * 128 + warp * 16 + g
    row_g8 = row_g + 8
    qa = []
    for a in cutlass.range_constexpr(3):
        ag = q_ptr.toint() + Int64((bb * SQ + row_g) * H + hh) * 128 + 32 * a + 4 * t
        ag8 = q_ptr.toint() + Int64((bb * SQ + row_g8) * H + hh) * 128 + 32 * a + 4 * t
        vg = Int32(row_g < SQ)
        vg8 = Int32(row_g8 < SQ)
        qa.append(
            [
                ld_global_nc_b32_pred(ag, vg),
                ld_global_nc_b32_pred(ag8, vg8),
                ld_global_nc_b32_pred(ag + 16, vg),
                ld_global_nc_b32_pred(ag8 + 16, vg8),
            ]
        )
    qr = warp * 16 + g + 8 * par
    qsf = []
    for a in cutlass.range_constexpr(3):
        qsf.append(
            ld_global_nc_b32_pred(
                qsf_ptr.toint()
                + Int64((bh * nQ + qt) * 3 + a) * 512
                + 4 * ((qr % 32) * 4 + qr // 32),
                Int32(1),
            )
        )

    c = load_invariant(Float32, score_scale_ptr.toint())
    vscale = load_invariant(Float32, vs_ptr.toint())
    # c * 2^-139: a subnormal multiplier (exact for a power-of-two c >= 2^-10)
    M = subnormal_scale(c)
    ninf = Float32(-math.inf)

    # ---------------------------------------------------------------- accumulators and softmax state (registers)
    # O: 16 channel tiles x 4 accumulators; per row (g, g + 8) the anchor, the row sum and the raw threshold of an
    # anchor move; the warp's fold-safety flag; Pst: the P of the last tile (8 code words, 2 scale words, the means
    # operand of an odd tile); Mlo: the means operand of the even tile of a pair
    O = cute.make_rmem_tensor((64,), Float32)
    for i in cutlass.range_constexpr(64):
        O[i] = Float32(0.0)
    anchor = cute.make_rmem_tensor((2,), Float32)
    lsum = cute.make_rmem_tensor((2,), Float32)
    thr = cute.make_rmem_tensor((2,), Float32)
    safe = cute.make_rmem_tensor((1,), Int32)
    for r in cutlass.range_constexpr(2):
        anchor[r] = ninf
        lsum[r] = Float32(0.0)
        thr[r] = ninf
    safe[0] = Int32(0)
    Pst = cute.make_rmem_tensor((12,), Int32)
    Mlo = cute.make_rmem_tensor((2,), Int32)

    # the turn of the warp pair (w, w + 4): named barriers 1 + w and 5 + w, each warp syncs on its own and arrives on
    # the other's
    isB = warp >> 2
    pp = warp & 3
    turn_wait = 1 + pp + 4 * isB
    turn_post = 5 + pp - 4 * isB
    st = State(
        smem=smem,
        bar=bar,
        ebar=ebar,
        cnt=cnt,
        isB=isB,
        turn_wait=turn_wait,
        turn_post=turn_post,
        img=img,
        SQ=SQ,
        H=H,
        bb=bb,
        hh=hh,
        row_g=row_g,
        row_g8=row_g8,
        vscale=vscale,
        o_base=o_ptr.toint(),
        lse_base=None if cutlass.const_expr(lse_ptr is None) else lse_ptr.toint(),
        ws=ws_ptr.toint(),
        cnt_g=ws_ptr.toint() + Int64(RSPLIT) * RECORD_BYTES,
        tidx=tidx,
        t=t,
        par=par,
        ldsm_off=ldsm_off,
        ksf_lane=ksf_lane,
        vsf_lane=vsf_lane,
        vm_lane=vm_lane,
        vm_pb=vm_pb,
        vm_mh=vm_mh,
        qa=qa,
        qsf=qsf,
        ninf=ninf,
        c=c,
        M=M,
        anchor=anchor,
        O=O,
        lsum=lsum,
        Pst=Pst,
        Mlo=Mlo,
        thr=thr,
        safe=safe,
        rescale_threshold=rescale_threshold,
    )

    # the valid query rows of the batch element: every row of q without lengths, those below the valid keys with
    # seq lengths, else live_rows
    if cutlass.const_expr(lens is None):
        st.nq = SQ
    elif cutlass.const_expr(lens.seq is not None):
        st.nq = cta_word(st, CNT_VALID)
    else:
        st.nq = live_rows(lens, valid_len(lens.queries, bb, SQ), cta_word(st, CNT_VALID))
    # A CTA with keys runs them; with lengths only a unit with a valid query row, any other unit stores zeros.
    if (qt * 128 < st.nq) & (cta_word(st, CNT_FIRST) < cta_word(st, CNT_END)):
        run_range(st)
        # all keys of the unit, or one half of a split unit (part 1: the tiles below KMID, part 2: the others)
        if (part == 0) | (key_tiles(cta_word(st, CNT_VALID)) <= KMID):
            epilogue_final(st)
        else:
            epilogue_partial(st, unit - NFULL, part)
    elif (part != 2) & (qt * 128 >= st.nq):
        # a unit without a valid query row: zeros, by its only CTA or by the first of its two
        for rr in cutlass.range_constexpr(2):
            row = row_g + 8 * rr
            if row < SQ:
                ob = o_ptr.toint() + Int64((bb * SQ + row) * H + hh) * 256 + 4 * t
                for jc in cutlass.range_constexpr(16):
                    cute.arch.store(gptr(Uint32, ob + 16 * jc), Uint32(0))
        if cutlass.const_expr(lse_ptr is not None):
            store_lse(st, [ninf, ninf], [Float32(0.0), Float32(0.0)])


# ------------------------------------------------------------------------------------------------ epilogues
def row_sum(st, rr):
    """Return the row sum of the thread's row rr (0: row g, 1: row g + 8) over the four lanes of the row."""
    l = st.lsum[rr]
    l = l + cute.arch.shuffle_sync_bfly(l, offset=1)
    return l + cute.arch.shuffle_sync_bfly(l, offset=2)


@cute.jit
def store_lse(st, anchors, sums):
    """Store the log2 LSE of the thread's rows g and g + 8 into FP32 [B, SQ, H] at st.lse_base, by lane t = 0.

    * anchors: the anchors of the rows (log2 units); sums: their row sums over the four lanes of the row.
    * A P element codes 6 * 448 * 2^(c s - anchor - T) (softmax.py), so the log2 LSE is
      anchor + log2 l + T - log2(6 * 448), less the landing bias (constants.LSE_LANDING_BIAS_LOG2_NVFP4).
    * A row without weight (l = 0), or from the valid rows on, gets -inf.
    """
    if st.t == 0:
        rows = [st.row_g, st.row_g8]
        for rr in cutlass.range_constexpr(2):
            lse = anchors[rr] + cute.math.log2(sums[rr], fastmath=True)
            lse = lse + Float32(
                st.rescale_threshold - math.log2(E2M1_MAX * E4M3_MAX) - LSE_LANDING_BIAS_LOG2_NVFP4
            )
            empty = (sums[rr] == Float32(0.0)) | (rows[rr] >= st.nq)
            if rows[rr] < st.SQ:
                dst = st.lse_base + Int64((st.bb * st.SQ + rows[rr]) * st.H + st.hh) * 4
                cute.arch.store(
                    gptr(Float32, dst), Float32(cutlass.select_(empty, -Float32.inf, lse))
                )


@cute.jit
def store_o(st, word):
    """Store the thread's 16 words word(rr, jc) of each of its two rows of o, zeros for a row from the valid rows on."""
    rows = [st.row_g, st.row_g8]
    nv = st.nq
    for rr in cutlass.range_constexpr(2):
        if rows[rr] < st.SQ:
            ob = st.o_base + Int64((st.bb * st.SQ + rows[rr]) * st.H + st.hh) * 256 + 4 * st.t
            for jc in cutlass.range_constexpr(16):
                w = Uint32(cutlass.select_(rows[rr] < nv, word(rr, jc), Uint32(0)))
                cute.arch.store(gptr(Uint32, ob + 16 * jc), w)


@cute.jit
def epilogue_final(st):
    """o = O * v4_scale / l, l the row sum over the four lanes of the row."""
    O = st.O
    ls = [row_sum(st, rr) for rr in range(2)]
    if cutlass.const_expr(st.lse_base is not None):
        store_lse(st, [st.anchor[0], st.anchor[1]], ls)
    inv = [st.vscale * cute.arch.rcp_approx(ls[rr]) for rr in range(2)]
    store_o(
        st, lambda rr, jc: bf16x2(O[4 * jc + 2 * rr] * inv[rr], O[4 * jc + 2 * rr + 1] * inv[rr])
    )


def _merged_word(O, w, is_part1, f1, f2, inv, rr, jc):
    """The word jc of row rr of o from both halves of a split unit: O of this half and w of the other, part 1 first."""
    x = []
    for e in range(2):
        p = O[4 * jc + 2 * rr + e]
        o = u2f(w[jc][2 * rr + e])
        x.append(
            (
                Float32(cutlass.select_(is_part1 != 0, p, o)) * f1[rr]
                + Float32(cutlass.select_(is_part1 != 0, o, p)) * f2[rr]
            )
            * inv[rr]
        )
    return bf16x2(x[0], x[1])


@cute.jit
def epilogue_partial(st, slot, part):
    """One key half of a split unit: write O, l and the anchors (per thread) to its record; the half that finishes
    second (a device-scope counter per unit) merges both halves, in key order, to the new common anchor and stores o."""
    O = st.O
    anchor = st.anchor
    ls = [row_sum(st, rr) for rr in range(2)]
    mine = st.ws + Int64((slot * 2 + (part - 1)) * NTHREADS + st.tidx) * PART_BYTES
    for i in cutlass.range_constexpr(16):
        store_vector(gptr(Uint32, mine + 16 * i, 16), [f2u(O[4 * i + x]) for x in range(4)])
    store_vector(
        gptr(Uint32, mine + 256, 16),
        [f2u(ls[0]), f2u(ls[1]), f2u(anchor[0]), f2u(anchor[1])],
    )
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    if st.tidx == 0:
        old = cute.arch.atomic_add(
            gptr(Int32, st.cnt_g + 4 * slot), Int32(1), sem="acq_rel", scope="gpu"
        )
        cute.arch.store(sptr(Int32, st.cnt + CNT_ARRIVED), old)
    cute.arch.sync_threads()
    old2 = cute.arch.load(sptr(Int32, st.cnt + CNT_ARRIVED), Int32)
    if old2 == 1:
        cute.arch.fence_acq_rel_gpu()
        other = st.ws + Int64((slot * 2 + (2 - part)) * NTHREADS + st.tidx) * PART_BYTES
        w = [load_vector(gptr(Int32, other + 16 * i, 16), 4, cop="cg") for i in range(17)]
        # the halves combine in key order (part 1, then part 2) whichever of them merges: the products contract into
        # FMAs, which round differently with the halves swapped: an order by arrival would make the output depend on it
        is_part1 = Int32(2) - part
        f1 = []
        f2 = []
        inv = []
        merged_anchor = []
        merged_sum = []
        for rr in cutlass.range_constexpr(2):
            ao = u2f(w[16][2 + rr])
            lo = u2f(w[16][rr])
            a1 = Float32(cutlass.select_(is_part1 != 0, anchor[rr], ao))
            a2 = Float32(cutlass.select_(is_part1 != 0, ao, anchor[rr]))
            am = cute.arch.fmax(a1, a2)
            e1 = cute.arch.exp2(a1 - am)
            e2 = cute.arch.exp2(a2 - am)
            f1.append(e1)
            f2.append(e2)
            lm = (
                Float32(cutlass.select_(is_part1 != 0, ls[rr], lo)) * e1
                + Float32(cutlass.select_(is_part1 != 0, lo, ls[rr])) * e2
            )
            merged_anchor.append(am)
            merged_sum.append(lm)
            inv.append(st.vscale * cute.arch.rcp_approx(lm))
        if cutlass.const_expr(st.lse_base is not None):
            store_lse(st, merged_anchor, merged_sum)
        store_o(st, lambda rr, jc: _merged_word(O, w, is_part1, f1, f2, inv, rr, jc))
        if st.tidx == 0:
            cute.arch.store(gptr(Int32, st.cnt_g + 4 * slot), Int32(0))
