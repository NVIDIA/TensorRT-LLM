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
"""Q'/K' pass of the sm_120 preparation: rotation, NVFP4 body and compensation channels, per 16-token warp tile.

* Per tile: the Hadamard rotation, NVFP4 of the 8 body blocks, the projections of q1 (the dequantized body) and dq
  (its quantization residual) on the compensation basis (their A fragments come from the accumulators of the
  rotation), NVFP4 of the compensation blocks.
* Compensation channels, rank = (r_q, r_k) directions: the blocks of the Q-residual term (Q: dq B_q, K: k1 B_q),
  the blocks of the K-residual term (Q: q1 B_k, K: dk B_k), then zero blocks up to COMP_CHANNELS. B_q and B_k
  are the leading r_q and r_k directions of the basis of each term (chain.basis_rows): of the one basis
  with bases "shared", of a basis of its own with "separate".
* Projections: on the min(r_q, r_k) leading directions of both terms the body and the residual are each projected,
  and the two results change places with the side; the further directions of the wider term take one projection, of
  the operand that the term has on the side of the tile. One MMA per 8 directions of a term and body block.
* Outputs: codes through a per-warp smem stage, provisional (unencoded) block scales as BF16 in the final atom
  layout, per-CTA group maxima (the encode launch turns them into the group scales and the UE4M3 bytes).
* A fragments come straight from 8-byte global loads: k-step a (16 channels 16a..16a+15) maps logical k = 2t + e to
  channel 16a + 4t + e and k = 2t + 8 + e to channel 16a + 4t + 2 + e, for both the general rotation (B fragments of
  Hd: _hd_fragment) and the fast path.
* Fast path (Hd verified on device to be diag(s) x Sylvester H128 = H8 (x) H16): one MMA per 16-channel block against
  diag(s_a) H16 (= Hd[16a.., 0..15]), then an 8-point FWHT across the blocks in registers (every thread holds the
  same in-block positions of all eight blocks).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.utils import SmemAllocator

from ...common.expmath import bf16x2, f2u, round_m3, u2f, warp_max
from ...common.hot_tile import SCORE_PARTS
from ...common.mem import gptr, load_invariant, load_vector, sptr, store_vector
from ...constants import (
    COMP_CHANNELS,
    E2M1_MAX,
    QK_CHANNELS,
    QK_SCALE_ATOMS,
    QPRE,
    TRANSFORM_BYTES,
    TRANSFORM_CENTER,
    TRANSFORM_D,
    TRANSFORM_INV_D,
)
from ..ptx.shared import (
    e2m1x2_to_f32x2,
    f32x4_to_e2m1x4,
    ld_global_nc_b32_hint_pred,
    mma_bf16,
    st_global_b32_v2_hint,
)
from ..valid_len import valid_len
from .basis import of_side
from .kv import kv_rows, live_key_tiles, row_addr, tok_addr

QK_THREADS = 256
# most Q heads per K/V head for which the Q'/K' pass scores the keys (register limit)
SCORE_GROUPS = 2
# block scales of a key tile of Q' or K': one per token and 16 channels, in the atom layout of the QK MMA
TILE_SCALES = QK_SCALE_ATOMS * 512
K_CHUNKS = QK_CHANNELS // 32
K_ARRAY = 128 * 16

# shared memory map (bytes): Hd^T from 0 in rows of 256 B (8-byte slots, slot ^ 4 (row & 3)), the U stage (the
# directions of the two terms in BF16, rows of 272 B), the per-warp code and scale stages, the reduction area
STG_W = 16 * 144 + 16 * 24  # per warp: codes 16 x 144 B, scales 16 x 24 B


def _smem_map(stage_rows):
    """Return (rows of Hd^T, offset of the U stage, of the per-warp stages, of the reduction area, bytes) for a U
    stage of stage_rows rows: all of Hd^T beside up to 32 rows of directions; beside more, 64 rows of directions and
    16 rows of Hd^T: those that the fast path reads, or in the general rotation those of the block in work."""
    hd_rows, u_rows = (128, 32) if stage_rows <= 32 else (16, 64)
    uts = hd_rows * 256
    stg = uts + u_rows * 272
    red = stg + 8 * STG_W  # 64 floats + flag
    return hd_rows, uts, stg, red, red + 512


def _hd_slot(hdt, stage_row, c, j):
    """The shared address of Hd[c][j] in the Hd^T stage, whose row stage_row holds output channel j."""
    return sptr(Uint16, hdt + stage_row * 256 + ((c >> 2) ^ ((j & 3) << 2)) * 8 + (c & 3) * 2)


def _hd_fragment(hdt, stage_row, j, s, t):
    """The B fragment of a rotation MMA, Hd[16 s + 4 t .. + 3][j], from its slot of the Hd^T stage, whose row
    stage_row holds output channel j."""
    return load_vector(
        sptr(Uint32, hdt + stage_row * 256 + ((4 * s + t) ^ ((j & 3) << 2)) * 8, 8), 2
    )


def _stage_rotation(hdt, had_p, c, j0, row0, fac, in_place=False):
    """Store Hd[c][j0 .. j0 + 7] * fac in the Hd^T stage (row j - row0 holds output channel j). Because Hd entries
    are exact +-1.0 in BF16 and fac is a positive BF16 bit pattern in the low 16 bits, combining sign bits is exact.

    * in_place: the stage holds these entries already (only their magnitudes differ). The sign bits come from the
      stage, not from had_p.
    """
    if in_place:
        for e in range(8):
            slot = _hd_slot(hdt, j0 + e - row0, c, j0 + e)
            hv = Uint32(cute.arch.load(slot, Uint16))
            cute.arch.store(slot, ((hv & Uint32(0x8000)) | fac).to(Uint16))
        return
    w = load_invariant(Uint32, had_p + Int64(c * 128 + j0) * 2, 4)
    fac_pair = fac | (fac << Uint32(16))
    for i in range(4):
        pair = (w[i] & Uint32(0x80008000)) | fac_pair
        for e in range(2):
            j = j0 + 2 * i + e
            cute.arch.store(_hd_slot(hdt, j - row0, c, j), (pair >> Uint32(16 * e)).to(Uint16))


def _centered(x, cen, bo, t, on_row):
    """Return x[0..7] of head block bo minus the rotated K center FP32 [128] at `cen` on live rows."""
    out = []
    for n in range(2):
        c2 = load_vector(sptr(Float32, cen + (16 * bo + 8 * n + 2 * t) * 4, 8), 2)
        out += [
            x[4 * n + 2 * hh + e] - Float32(cutlass.select_(on_row[hh], c2[e], Float32(0.0)))
            for hh in range(2)
            for e in range(2)
        ]
    return out


@cute.jit
def _quant_block(x0: Float32, x1: Float32, x2: Float32, x3: Float32):
    """One 16-channel NVFP4 block spread over a quad (4 values per thread).
    Returns (code word: low byte = (x1,x0), high byte = (x3,x2); scale; dequantized x0..x3)."""
    a0, a1, a2, a3 = (cute.math.abs(x) for x in (x0, x1, x2, x3))
    am = cute.arch.fmax(cute.arch.fmax(a0, a1), cute.arch.fmax(a2, a3))
    am = cute.arch.fmax(Float32(0.0), am)
    am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, offset=1))
    am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, offset=2))
    sc = round_m3(am * Float32(1.0 / E2M1_MAX))
    inv = Float32(cutlass.select_(sc > Float32(1e-30), cute.arch.rcp_approx(sc), Float32(0.0)))
    cw = f32x4_to_e2m1x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv)
    d0, d1 = e2m1x2_to_f32x2(cw & Uint32(0xFF))
    d2, d3 = e2m1x2_to_f32x2(cw >> Uint32(8))
    return cw, sc, d0 * sc, d1 * sc, d2 * sc, d3 * sc


@cute.jit
def _emit(
    stg: Int32,
    sst: Int32,
    g: Int32,
    t: Int32,
    blk: Int32,
    cw0: Uint32,
    cw1: Uint32,
    sc0: Float32,
    sc1: Float32,
):
    """codes of rows g / g+8 for block blk (bytes 8 blk + t, 8 blk + 4 + t), scales by thread blk % 4."""
    cute.arch.store(sptr(Uint8, stg + g * 144 + 8 * blk + t), cw0.to(Uint8))
    cute.arch.store(sptr(Uint8, stg + g * 144 + 8 * blk + 4 + t), (cw0 >> Uint32(8)).to(Uint8))
    cute.arch.store(sptr(Uint8, stg + (g + 8) * 144 + 8 * blk + t), cw1.to(Uint8))
    cute.arch.store(
        sptr(Uint8, stg + (g + 8) * 144 + 8 * blk + 4 + t), (cw1 >> Uint32(8)).to(Uint8)
    )
    if t == (blk & 3):
        cute.arch.store(sptr(Uint16, sst + (g * 12 + blk) * 2), (f2u(sc0) >> Uint32(16)).to(Uint16))
        cute.arch.store(
            sptr(Uint16, sst + ((g + 8) * 12 + blk) * 2), (f2u(sc1) >> Uint32(16)).to(Uint16)
        )


def _stage_rows(rank, separate):
    """Return the first rows in the U stage of the directions that the residual and the wider term's further
    projection take, and the rows of the stage; the directions of the body start at row 0.

    * Bases "shared": the one basis is staged once, the leading direction first, and all three read it from their
      first direction.
    * Bases "separate": staged by use: the min(r_q, r_k) leading directions of the basis that the body takes on
      the side of the tile, those of the basis of the residual, then the further directions of the wider term.
    """
    both, top = min(rank), max(rank)
    return (both, 2 * both, both + top) if separate else (0, both, top)


def _body_block(bo, x, side, proj, uts, stg, sst, g, t):
    """Quantize and emit body block bo and accumulate its projections; return the larger of its two block scales.

    * A trace-time helper. x[0..7]: n-tile 0 c0..c3, n-tile 1 c0..c3.
    * proj = (body, residual, further), each (accumulators, directions, first row in the U stage).
    * Body and residual: the dequantized body and the residual, on the leading directions that both terms have.
    * Further (its fourth entry: the index of the wider term): the operand that the wider term has on this side,
      on that term's further directions.
    """
    cw0, sc0, d00, d01, d02, d03 = _quant_block(x[0], x[1], x[4], x[5])
    cw1, sc1, d10, d11, d12, d13 = _quant_block(x[2], x[3], x[6], x[7])
    _emit(stg, sst, g, t, Int32(bo), cw0, cw1, sc0, sc1)
    aq = [bf16x2(d00, d01), bf16x2(d10, d11), bf16x2(d02, d03), bf16x2(d12, d13)]
    ad = [
        bf16x2(x[0] - d00, x[1] - d01),
        bf16x2(x[2] - d10, x[3] - d11),
        bf16x2(x[4] - d02, x[5] - d03),
        bf16x2(x[6] - d12, x[7] - d13),
    ]
    (pb, both, rb), (pr, _, rr), (pw, further, rw, wide) = proj

    def fragment(row):
        ub = uts + (row + g) * 272 + (16 * bo + 2 * t) * 2
        return [
            cute.arch.load(sptr(Uint32, ub), Uint32),
            cute.arch.load(sptr(Uint32, ub + 16), Uint32),
        ]

    def project(acc, n, a, bv):
        r = mma_bf16([acc[4 * n + e] for e in range(4)], a, bv)
        for e in range(4):
            acc[4 * n + e] = r[e]

    for n in range(both // 8):
        bv = fragment(rb + 8 * n)
        project(pb, n, aq, bv)
        project(pr, n, ad, bv if rr == rb else fragment(rr + 8 * n))
    if further:
        # the Q-residual term has the residual of a Q tile and the body of a K tile, the K-residual term the
        # other one
        of_q, of_k = (aq, ad) if wide else (ad, aq)
        aw = [Uint32(cutlass.select_(side != 0, of_k[i], of_q[i])) for i in range(4)]
        for n in range(further // 8):
            project(pw, n, aw, fragment(rw + 8 * n))
    return cute.arch.fmax(sc0, sc1)


def _group_range(cta, ncta, bh, T, TK, H, k_lens):
    # Group consecutive CTA maxima by (batch, head). Each CTA covers either Q or K,
    # so its run stays contiguous in the side-major provisional scale buffer.
    count = ncta // bh
    group = cta // count
    local = cta % count
    live_k = live_key_tiles(k_lens, group // H, TK)
    # Give each operand at least one CTA, then split in proportion to live tiles.
    total = T + live_k
    q_ctas = cutlass.max(Int32(1), cutlass.min(count - 1, (T * count + total // 2) // total))
    on_k = local >= q_ctas
    first = Int32(cutlass.select_(on_k, bh * T + group * TK, group * T))
    tiles = Int32(cutlass.select_(on_k, live_k, T))
    idx = Int32(cutlass.select_(on_k, local - q_ctas, local))
    units = Int32(cutlass.select_(on_k, count - q_ctas, q_ctas))
    return first + (idx * tiles) // units, first + ((idx + 1) * tiles) // units


def _item_coords(item, T, TK, BH, H):
    """The coordinates of an item: the T tiles of every (batch, head) of q, then the TK tiles of every one of k."""
    side = Int32(item >= BH * T)
    tiles = Int32(cutlass.select_(side != 0, TK, T))
    bh = (item - side * BH * T) // tiles
    tile = item - side * BH * T - bh * tiles
    bb = bh // H
    return side * BH + bh, tile, side, bh, bb, bh - bb * H


@cute.jit
def _rows_base(
    qk,
    pitches,
    head_groups: cutlass.Constexpr,
    side,
    bb,
    hh,
    rg,
    seqs,
    t,
    B,
    pages,
    page_size: cutlass.Constexpr,
):
    """Addresses of rows rg, rg + 8. The one-item lookahead can be past the last batch."""
    head = of_side(Int32, (hh, hh // head_groups), side)
    pitch = of_side(Int64, pitches, side)
    base = (
        tok_addr(of_side(Int64, qk, side), bb, rg, head, of_side(Int32, seqs, side), pitch) + t * 8
    )
    base8 = base + pitch * 8
    valid, valid8 = Int32(1), Int32(1)
    if cutlass.const_expr(pages is not None):
        if side != 0:
            base, base8, valid, valid8 = kv_rows(
                qk[1], cutlass.min(bb, B - 1), rg, head, seqs[1], pitch, t * 8, pages, page_size
            )
    return base, base8, valid, valid8


def _side_len(lens, b, side, seqs):
    """Return the valid tokens of q (side 0) or k (side 1) of batch element b; seqs: (SQ, SK)."""
    if cutlass.const_expr(lens is None):
        return of_side(Int32, seqs, side)
    if cutlass.const_expr(lens.seq is not None):
        return valid_len(lens.seq, b, of_side(Int32, seqs, side))
    return Int32(
        cutlass.select_(
            side != 0, valid_len(lens.keys, b, seqs[1]), valid_len(lens.queries, b, seqs[0])
        )
    )


def _item_len(item, T, TK, BH, H, B, lens, seqs):
    """Return the valid tokens of the side and batch element of an item; past the last item, of batch element B - 1."""
    _, _, side, _, bb, _ = _item_coords(item, T, TK, BH, H)
    return _side_len(lens, cutlass.min(bb, B - 1), side, seqs)


def _load_rows(afn, bases, rg, nv, live=None):
    """A fragments of rows rg, rg + 8 into afn[4a + 0/1], afn[4a + 2/3] (channels 16a + 4t + 0..3); zero from row nv."""

    base, base8, valid, valid8 = bases

    def ok(row):
        return Int32(row < nv) if live is None else live & Int32(row < nv)

    for a in range(8):
        wa = ld_global_nc_b32_hint_pred(base + a * 32, ok(rg) & valid, "evict_first", 2)
        wb = ld_global_nc_b32_hint_pred(base8 + a * 32, ok(rg + 8) & valid8, "evict_first", 2)
        afn[4 * a] = wa[0]
        afn[4 * a + 1] = wa[1]
        afn[4 * a + 2] = wb[0]
        afn[4 * a + 3] = wb[1]


def _score_words(af, t):
    """Return the words of the K row that thread t scores (row g on an even t, g + 8 on an odd one), in the channel
    order of k_score_kernel."""
    odd = (t & 1) != 0
    kv = []
    for a in range(8):
        own = [Uint32(cutlass.select_(odd, af[4 * a + 2 + i], af[4 * a + i])) for i in range(2)]
        send = [Uint32(cutlass.select_(odd, af[4 * a + i], af[4 * a + 2 + i])) for i in range(2)]
        recv = [cute.arch.shuffle_sync_bfly(send[i], offset=Int32(1)) for i in range(2)]
        kv += [Uint32(cutlass.select_(odd, recv[i], own[i])) for i in range(2)]
        kv += [Uint32(cutlass.select_(odd, own[i], recv[i])) for i in range(2)]
    return kv


def _head_score(kv, t, bb, head, H, sums_p):
    """Return the score of the row kv for Q head `head`. It adds the products in the order of k_score_kernel, so both
    give the same bits."""
    means = (
        sums_p
        + ((Int64(bb) * Int64(SCORE_PARTS) * Int64(H) + Int64(head)) * 128 + Int64((t >> 1) * 8))
        * 4
    )
    parts = []
    for a in range(8):
        m0 = load_invariant(Float32, means + a * 64, 4)
        m1 = load_invariant(Float32, means + a * 64 + 16, 4)
        m = [m0[e] for e in range(4)] + [m1[e] for e in range(4)]
        part = Float32(0.0)
        for e in range(8):
            w = kv[4 * a + e // 2]
            x = u2f(w << Uint32(16)) if e % 2 == 0 else u2f(w & Uint32(0xFFFF0000))
            part = part + x * m[e]
        parts.append(part)
    s1 = [parts[a] + parts[a + 4] for a in range(4)]
    s2 = [s1[a] + s1[a + 2] for a in range(2)]
    s3 = s2[0] + s2[1]
    return s3 + cute.arch.shuffle_sync_bfly(s3, offset=Int32(2))


@cute.jit
def _store_rows(stg, lane, tok0, dst, bb, hh, S, H):
    for m in cutlass.range_constexpr(4):
        idx = lane + 32 * m
        rl = idx >> 3
        chn = idx & 7
        wv = load_vector(sptr(Uint32, stg + rl * 144 + chn * 16, 16), 4)
        tok = tok0 + rl
        if tok < S:
            row_dst = row_addr(dst, bb, tok, hh, S, H, 128) + chn * 16
            store_vector(gptr(Uint32, row_dst, 16), wv, cop="cs")


def ntile_row(r):
    rp = r & 31
    return 8 * (8 * (r >> 6) + 4 * ((r >> 5) & 1) + ((rp & 7) >> 1)) + 2 * (rp >> 3) + (rp & 1)


def _store_tile(stg, lane, warp, tok0, kimg, SK):
    """Store the warp's staged K' rows in the tile image at kimg: K_CHUNKS arrays of 128 16-byte rows, n-tile order."""
    rl = lane & 15
    chn = lane >> 4
    src = stg + rl * 144 + chn * 16
    key_dst = kimg + (chn * K_ARRAY + ntile_row(warp * 16 + rl) * 16)
    for m in range(K_CHUNKS // 2):
        wv = load_vector(sptr(Uint32, src + 32 * m, 16), 4)
        kv = [Uint32(cutlass.select_(tok0 + rl < SK, w, Uint32(0))) for w in wv]
        store_vector(gptr(Uint32, key_dst + 2 * K_ARRAY * m, 16), kv, cop="cs")


@cute.kernel
def qk_kernel(
    q_p: Int64,
    k_p: Int64,
    had_p: Int64,
    ut_q_p: Int64,
    ut_k_p: Int64,
    q4_p: Int64,
    k4_p: Int64,
    prov_p: Int64,
    gmax_p: Int64,
    B: Int32,
    SQ: Int32,
    SK: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    T: Int32,
    TK: Int32,
    nitems: Int32,
    ncta: Int32,
    lens,
    *,
    tile_pitch: cutlass.Constexpr = None,
    rank: cutlass.Constexpr,
    separate: cutlass.Constexpr,
    head_groups: cutlass.Constexpr,
    qk_smoothing: cutlass.Constexpr = False,
    tr_p=None,
    hot_score=None,
    grouped: cutlass.Constexpr = False,
    pages=None,
    page_size: cutlass.Constexpr = 0,
):
    """Run the Q'/K' pass of the CTA's share of the nitems items (side, batch, head, tile).

    * SQ, T and SK, TK: the tokens and the 128-token tiles of q and of k.
    * head_groups: the Q heads per head of k (chain.make_host): the k tile of head h reads head h // head_groups.
    * hot_score: None, or the addresses of the hot tile's Q mean rows and key scores. The pass then writes the key
      scores in place of k_score_kernel.
    * lens: None, or the valid lengths (constants.Lens).
    """
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g = lane >> 2
    t = lane & 3
    res_row, fur_row, stage_rows = _stage_rows(rank, separate)
    both, wide = min(rank), int(rank[1] > rank[0])
    hd_rows, sq_uts, sq_stg, sq_red, sq_bytes = _smem_map(stage_rows)
    smem = SmemAllocator()
    # With qk_smoothing the rotated K center (FP32 [128]) sits right behind the standard SMEM map.
    buf = smem.allocate_array(
        Uint32, (sq_bytes + (512 if qk_smoothing else 0)) // 4, byte_alignment=128
    )
    sb = Int32(buf.toint())
    hdt = sb
    uts = sb + sq_uts
    stg = sb + sq_stg + warp * STG_W
    sst = stg + 16 * 144
    red = sb + sq_red
    flag = red + 256
    cen = sb + sq_bytes

    if tid == 0:
        cute.arch.store(sptr(Uint32, flag), Uint32(1))
    # Hd^T into smem (row j < hd_rows = output channel, _hd_slot); check Hd == diag(s) x H128
    ok = Uint32(1)
    for it in cutlass.range_constexpr(8):
        idx = it * QK_THREADS + tid  # 2048 chunks of 8 output channels
        c = idx >> 4
        j0 = (idx & 15) * 8
        w = load_invariant(Uint32, had_p + Int64(c * 128 + j0) * 2, 4)
        s0 = Uint32(load_invariant(Uint16, had_p + Int64(c * 128) * 2))
        ok = ok & Uint32((s0 == Uint32(0x3F80)) | (s0 == Uint32(0xBF80)))
        for e in cutlass.range_constexpr(8):
            j = j0 + e
            hv = (w[e // 2] if e % 2 == 0 else w[e // 2] >> Uint32(16)) & Uint32(0xFFFF)
            staged = cutlass.const_expr(hd_rows == 128) or j < hd_rows
            if staged:
                cute.arch.store(_hd_slot(hdt, j, c, j), hv.to(Uint16))
            par = Uint32(cute.arch.popc(Uint32(c & j)) & 1)
            ok = ok & Uint32(hv == (s0 ^ (par << Uint32(15))))
    # zero the code stage (bytes 96..127 of every row stay zero), and with zero blocks the scale stage behind it
    stage_bytes = 16 * 144 if sum(rank) == COMP_CHANNELS else STG_W
    zz = Uint32(0)
    for it in cutlass.range_constexpr((stage_bytes + 511) // 512):
        off = it * 512 + lane * 16
        if off < stage_bytes:
            store_vector(sptr(Uint32, stg + off, 16), (zz, zz, zz, zz))
    cute.arch.sync_threads()
    if ok == Uint32(0):
        cute.arch.store(sptr(Uint32, flag), Uint32(0))
    cute.arch.sync_threads()
    fast = Int32(cute.arch.load(sptr(Uint32, flag), Uint32))
    gm = cute.make_rmem_tensor((6,), Float32)
    gm.fill(0.0)
    if cutlass.const_expr(grouped):
        k_lens = lens.keys if cutlass.const_expr(pages is not None) else None
        item_lo, item_hi = _group_range(cta, ncta, B * H, T, TK, H, k_lens)
    else:
        item_lo = (cta * nitems) // ncta
        item_hi = ((cta + 1) * nitems) // ncta
    cur = Int32(-1)
    pitches = (QP, KP)
    seqs = (SQ, SK)
    BH = B * H
    af = cute.make_rmem_tensor((32,), Uint32)
    afn = cute.make_rmem_tensor((32,), Uint32)
    if cutlass.const_expr(qk_smoothing):
        fac = Uint32(0x3F80)
    # with lengths: the valid tokens of the item (held) and of the next item (nlen), loaded one item ahead
    held = Int32(0)
    nlen = Int32(0)

    if item_lo < item_hi:
        _, tile0, side0, _, bb0, hh0 = _item_coords(item_lo, T, TK, BH, H)
        rg0 = tile0 * 128 + warp * 16 + g
        nv0 = _side_len(lens, bb0, side0, seqs)
        if cutlass.const_expr(lens is not None):
            held = nv0
            nlen = _item_len(item_lo + 1, T, TK, BH, H, B, lens, seqs)
        _load_rows(
            afn,
            _rows_base(
                (q_p, k_p),
                pitches,
                head_groups,
                side0,
                bb0,
                hh0,
                rg0,
                seqs,
                t,
                B,
                pages,
                page_size,
            ),
            rg0,
            nv0,
        )
    for item in cutlass.range(item_lo, item_hi, unroll=1):
        for i in cutlass.range_constexpr(32):
            af[i] = afn[i]
        bhs, tile, side, bh, bb, hh = _item_coords(item, T, TK, BH, H)
        seq = of_side(Int32, seqs, side)
        # prefetch the next item's rows (zeros past the range / past the sequence)
        nitem = item + 1
        _, ntile, nside, _, nbb, nhh = _item_coords(nitem, T, TK, BH, H)
        nrg = ntile * 128 + warp * 16 + g
        nok = Int32(nitem < item_hi)
        if cutlass.const_expr(lens is None):
            nvn = of_side(Int32, seqs, nside)
        else:
            nvn = nlen
            nlen = _item_len(item + 2, T, TK, BH, H, B, lens, seqs)
        _load_rows(
            afn,
            _rows_base(
                (q_p, k_p),
                pitches,
                head_groups,
                nside,
                nbb,
                nhh,
                nrg,
                seqs,
                t,
                B,
                pages,
                page_size,
            ),
            nrg,
            nvn,
            nok,
        )
        if cutlass.const_expr(hot_score is not None):
            if (side != 0) & (hh % head_groups == 0):
                # the maximum over the Q heads of the group; the words are rebuilt per head to save registers
                best = _head_score(_score_words(af, t), t, bb, hh, H, hot_score[0])
                for i in cutlass.range_constexpr(1, head_groups):
                    best = cute.arch.fmax(
                        best, _head_score(_score_words(af, t), t, bb, hh + i, H, hot_score[0])
                    )
                key = tile * 128 + warp * 16 + g + 8 * (t & 1)
                if (t < 2) & (key < SK):
                    row = Int64(bb * (H // head_groups) + hh // head_groups) * Int64(SK)
                    cute.arch.store(gptr(Float32, hot_score[1] + (row + Int64(key)) * 4), best)
        live = cutlass.const_expr(lens is None) or tile * 128 < held
        if live:
            if bhs != cur:
                cute.arch.sync_threads()
                for it in cutlass.range_constexpr(stage_rows // 8):
                    idx = it * QK_THREADS + tid  # 8 rows of 32 chunks of four directions' channels
                    r = idx >> 5
                    cc = idx & 31
                    # stage row r holds direction r - first of a basis that has `directions` of them (_stage_rows):
                    #   * bases "shared": the one basis
                    #   * rows of the body: the basis of the K-residual term on a Q tile, of the Q-residual term
                    #     on a K tile; rows of the residual: that of the other term
                    #   * further rows: the basis of the wider term, from its direction `both` on
                    first, directions, basis_p = 0, stage_rows, ut_q_p
                    if cutlass.const_expr(separate and 8 * it >= fur_row):
                        first, directions, basis_p = both, rank[wide], (ut_q_p, ut_k_p)[wide]
                    elif cutlass.const_expr(separate):
                        first = res_row if 8 * it >= res_row else 0
                        q_term = (side != 0) if first == 0 else (side == 0)
                        directions = Int64(cutlass.select_(q_term, Int64(rank[0]), Int64(rank[1])))
                        basis_p = Int64(cutlass.select_(q_term, ut_q_p, ut_k_p))
                    src = Int64(bh) * directions + Int64(directions - 1 - (r - first))
                    u4 = load_invariant(Float32, basis_p + (src * 128 + Int64(cc * 4)) * 4, 4)
                    store_vector(
                        sptr(Uint32, uts + r * 272 + cc * 8, 8),
                        (bf16x2(u4[0], u4[1]), bf16x2(u4[2], u4[3])),
                    )
                if cutlass.const_expr(qk_smoothing):
                    rec = tr_p + Int64(bh) * TRANSFORM_BYTES
                    factors = rec + Int64(
                        cutlass.select_(side != 0, Int32(TRANSFORM_INV_D), Int32(TRANSFORM_D))
                    )
                    fac = Uint32(load_invariant(Uint16, factors + Int64(tid >> 1) * 2))
                    if cutlass.const_expr(hd_rows < 128) or fast != 0:
                        _stage_rotation(hdt, had_p, tid >> 1, (tid & 1) * 8, 0, fac)
                    else:
                        for it in cutlass.range_constexpr(8):
                            idx = it * QK_THREADS + tid
                            c = idx >> 4
                            fc = Uint32(load_invariant(Uint16, factors + Int64(c) * 2))
                            _stage_rotation(hdt, had_p, c, (idx & 15) * 8, 0, fc, in_place=True)
                    if tid < 128:
                        cv = load_invariant(Float32, rec + Int64(TRANSFORM_CENTER + tid * 4))
                        cute.arch.store(
                            sptr(Float32, cen + tid * 4),
                            Float32(cutlass.select_(side != 0, cv, Float32(0.0))),
                        )
                cute.arch.sync_threads()
                cur = bhs
            if cutlass.const_expr(tile_pitch is None):
                dst = Int64(cutlass.select_(side != 0, k4_p, q4_p))
            pre = Float32(cutlass.select_(side != 0, Float32(1.0), Float32(QPRE)))
            tok0 = tile * 128 + warp * 16
            if cutlass.const_expr(qk_smoothing):
                valid = seq if cutlass.const_expr(lens is None) else held
                on_row = [tok0 + g + 8 * hh < valid for hh in range(2)]
            # the projections (module docstring), 4 accumulators per 8 directions: the body and the residual on the
            # directions both terms have, and the wider term's further directions, from their rows of the stage
            pb = cute.make_rmem_tensor((COMP_CHANNELS // 2,), Float32)
            pr = cute.make_rmem_tensor((COMP_CHANNELS // 2,), Float32)
            pw = cute.make_rmem_tensor((COMP_CHANNELS // 2,), Float32)
            pb.fill(0.0)
            pr.fill(0.0)
            pw.fill(0.0)
            proj = (
                (pb, both, 0),
                (pr, both, res_row),
                (pw, max(rank) - both, fur_row, wide),
            )
            gb = Float32(0.0)
            if fast != 0:
                # stage 1: z_a = x_a (diag(s_a) H16), 16-channel blocks
                yv = cute.make_rmem_tensor((64,), Float32)
                for a in cutlass.range_constexpr(8):
                    aa = [af[4 * a], af[4 * a + 2], af[4 * a + 1], af[4 * a + 3]]
                    for n in cutlass.range_constexpr(2):
                        # B fragment of block a, n-tile n: Hd[16a + 4t .. +3][8n + g]
                        hb = _hd_fragment(hdt, 8 * n + g, 8 * n + g, a, t)
                        r = mma_bf16([Float32(0.0)] * 4, aa, hb)
                        for e in cutlass.range_constexpr(4):
                            yv[a * 8 + n * 4 + e] = r[e]
                # stage 2: 8-point FWHT across the blocks, per in-block position
                for pos in cutlass.range_constexpr(8):
                    for hstep in (1, 2, 4):
                        for a in cutlass.range_constexpr(8):
                            if (a & hstep) == 0:
                                u0 = yv[a * 8 + pos]
                                u1 = yv[(a + hstep) * 8 + pos]
                                yv[a * 8 + pos] = u0 + u1
                                yv[(a + hstep) * 8 + pos] = u0 - u1
                if cutlass.const_expr(qk_smoothing):
                    for bo in cutlass.range_constexpr(8):
                        xc = _centered([yv[bo * 8 + i] for i in range(8)], cen, bo, t, on_row)
                        for i in cutlass.range_constexpr(8):
                            yv[bo * 8 + i] = xc[i]
                for bo in cutlass.range_constexpr(8):
                    x = [yv[bo * 8 + i] * pre for i in range(8)]
                    gb = cute.arch.fmax(gb, _body_block(bo, x, side, proj, uts, stg, sst, g, t))
            else:
                for bo in cutlass.range_constexpr(8):
                    if cutlass.const_expr(hd_rows < 128):
                        # the stage holds the 16 rows of Hd^T of one block at a time: thread = (input channel,
                        # 8 output channels of the block)
                        cute.arch.sync_threads()
                        hc = tid >> 1
                        hj = 16 * bo + (tid & 1) * 8
                        if cutlass.const_expr(qk_smoothing):
                            _stage_rotation(hdt, had_p, hc, hj, 16 * bo, fac)
                        else:
                            hw = load_invariant(Uint32, had_p + Int64(hc * 128 + hj) * 2, 4)
                            for e in cutlass.range_constexpr(8):
                                hv = (
                                    hw[e // 2] if e % 2 == 0 else hw[e // 2] >> Uint32(16)
                                ) & Uint32(0xFFFF)
                                cute.arch.store(
                                    _hd_slot(hdt, hj + e - 16 * bo, hc, hj + e), hv.to(Uint16)
                                )
                        cute.arch.sync_threads()
                    acc = [Float32(0.0)] * 8
                    for s in cutlass.range_constexpr(8):
                        aa = [af[4 * s], af[4 * s + 2], af[4 * s + 1], af[4 * s + 3]]
                        for n in cutlass.range_constexpr(2):
                            row = 8 * (2 * bo + n) + g
                            bv = _hd_fragment(
                                hdt, row - (16 * bo if hd_rows < 128 else 0), row, s, t
                            )
                            r = mma_bf16(
                                [acc[4 * n], acc[4 * n + 1], acc[4 * n + 2], acc[4 * n + 3]], aa, bv
                            )
                            for e in cutlass.range_constexpr(4):
                                acc[4 * n + e] = r[e]
                    x = [acc[i] * pre for i in range(8)]
                    if cutlass.const_expr(qk_smoothing):
                        x = _centered(x, cen, bo, t, on_row)
                    gb = cute.arch.fmax(gb, _body_block(bo, x, side, proj, uts, stg, sst, g, t))
            # the projections of the two terms: the Q-residual term has the residual of a Q tile and the body of a K
            # tile, the K-residual term the other one; then the further directions of the wider term
            term = [
                [Float32(cutlass.select_(side != 0, pb[i], pr[i])) for i in range(both // 2)],
                [Float32(cutlass.select_(side != 0, pr[i], pb[i])) for i in range(both // 2)],
            ]
            term[wide] = term[wide] + [pw[i] for i in range((max(rank) - both) // 2)]
            # compensation channels: the 16-channel blocks of the Q-residual term, then of the K-residual term (the
            # stage holds zeros behind them); gc: the larger block scale of each term
            gc = [Float32(0.0)] * 2
            for cb in cutlass.range_constexpr(sum(rank) // 16):
                ti = int(cb >= rank[0] // 16)
                nb = 2 * cb - ti * rank[0] // 8
                v = term[ti][4 * nb : 4 * nb + 8]
                cw0, sc0, *_ = _quant_block(v[0], v[1], v[4], v[5])
                cw1, sc1, *_ = _quant_block(v[2], v[3], v[6], v[7])
                gc[ti] = cute.arch.fmax(gc[ti], cute.arch.fmax(sc0, sc1))
                _emit(stg, sst, g, t, Int32(8 + cb), cw0, cw1, sc0, sc1)
            isk = Int32(side == 1)
            groups = (gb, gc[0], gc[1])
            for j in cutlass.range_constexpr(3):
                gm[j] = cute.arch.fmax(
                    gm[j], Float32(cutlass.select_(isk != 0, Float32(0.0), groups[j]))
                )
            for j in cutlass.range_constexpr(3):
                gm[3 + j] = cute.arch.fmax(
                    gm[3 + j], Float32(cutlass.select_(isk != 0, groups[j], Float32(0.0)))
                )
            cute.arch.sync_warp()
            # codes: 16 rows x 128 B (tile_pitch: K' to the tile images that many bytes apart from k4_p, zero past SK)
            if cutlass.const_expr(tile_pitch is None):
                _store_rows(stg, lane, tok0, dst, bb, hh, seq, H)
            elif side == 0:
                _store_rows(stg, lane, tok0, q4_p, bb, hh, SQ, H)
            else:
                _store_tile(stg, lane, warp, tok0, k4_p + Int64(bh * TK + tile) * tile_pitch, SK)
            # provisional scales: 16 rows x 3 atoms x 8 B
            pbase = prov_p + Int64(item) * (2 * TILE_SCALES)
            for m in cutlass.range_constexpr(2):
                idx = lane + 32 * m
                if idx < 48:
                    rl = idx // 3
                    at = idx - rl * 3
                    sv = load_vector(sptr(Uint32, sst + rl * 24 + at * 8, 8), 2)
                    rw = warp * 16 + rl
                    st_global_b32_v2_hint(
                        pbase + (at * 512 + (rw & 31) * 16 + (rw >> 5) * 4) * 2,
                        sv[0],
                        sv[1],
                        "evict_last",
                    )
            cute.arch.sync_warp()
        else:
            # a tile past the valid length writes no codes, and zero provisional scales: the encode kernel reads them
            pbase = prov_p + Int64(item) * (2 * TILE_SCALES)
            if tid < TILE_SCALES // 8:
                store_vector(
                    gptr(Uint32, pbase + Int64(tid) * 16, 16),
                    (Uint32(0), Uint32(0), Uint32(0), Uint32(0)),
                )
        if cutlass.const_expr(lens is not None):
            held = nvn
    for i in cutlass.range_constexpr(6):
        mv = warp_max(gm[i])
        if lane == 0:
            cute.arch.store(sptr(Float32, red + (warp * 8 + i) * 4), mv)
    cute.arch.sync_threads()
    if tid < 6:
        mv = Float32(0.0)
        for wi in cutlass.range_constexpr(8):
            mv = cute.arch.fmax(
                mv, cute.arch.load(sptr(Float32, red + (wi * 8 + tid) * 4), Float32)
            )
        cute.arch.store(gptr(Float32, gmax_p + (Int64(cta) * 8 + Int64(tid)) * 4), mv)
