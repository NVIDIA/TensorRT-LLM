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
"""Q'/K' pass of the DeCo preparation: rotation, NVFP4 quantization and compensation channels of every 128-token tile.

* A tile of q or k is rotated by the Hadamard matrix (BF16 MMA) and quantized to NVFP4 in 16-channel blocks; the
  quantization residual dq and the body x - dq are projected on the directions of the two compensation terms (TF32
  MMAs) and quantized the same way into the compensation channels.
* RANK = (r_q, r_k): Q' = [x - dq | dq B_q | (x - dq) B_k] and K' = [x - dk | (x - dk) B_q | dk B_k], B_q the r_q
  directions of the Q-residual term and B_k the r_k directions of the K-residual term: Q' K'^T adds the two
  first-order error terms dq (k - dk)^T and (q - dq) dk^T, projected on B_q and on B_k, to the product of the
  quantized bodies. A term of 0 directions is absent.
* Basis: the leading r_q and r_k directions of one basis (the last rows of its U^T), or with SEPARATE each term's
  directions of its own basis.
* Out: E2M1 codes to q4 / k4 (the head channels, the two terms, then zero codes up to the channels of the QK build,
  constants.qk_channels); block scales, as BF16, in a write-coalesced tile layout that the Q/K scale encoding
  (encode.py) converts to UE4M3; the maxima of each tensor's three scale groups (head channels, Q-residual term,
  K-residual term) to gmax.
* QPRE, the score prescale log2(e) / sqrt(128), multiplies the rotated Q before its quantization: the scores arrive
  in the log2 units the attention exponentiates while the score scale stays a power of two.
* With QK_DTYPE "mxfp8" the blocks have 32 channels. The pass writes E4M3 codes and the UE8M0 scale atoms the
  attention's QK reads, and the Q/K scale encoding does not run.
* With fused Q/K smoothing (qk_smooth_kernel) a Q tile is rotated by diag(d) Hd and a K tile by diag(1 / d) Hd, and
  the rotated center of K is subtracted from the valid rows of a K tile before quantization.

TMEM columns of a CTA:
    * Two rotated tiles (2 x 128), the residual dq as the A operand of the projections (128) and, from TM_D on, the
      projections of a tile (_d_layout):
        - "pair": two buffers of r_q + r_k columns alternate, so the MMA warp projects a tile while the compensation
          warps still read the previous one;
        - "ring": three slots of D_SLOT columns, a term per slot, where two such buffers do not fit: the MMA warp
          reuses a slot once the compensation warps loaded the term in it;
        - "single": one buffer, where a term is wider than a slot; the MMA warp reuses it once those warps loaded it.
    * The CTA allocates at least 512 columns. Wider layouts on SM107 use an exclusive allocation of 544 or 576.

Kernel body (qk_kernel): the setup of the CTA and one role per warp, each a function of this module.
    * A CTA takes a contiguous range of tiles in the order (batch, head), 128-token block, q then k; every role walks
      that range with its own copy of the tile iterator (_first_tile, _next_tile). Where q and k differ in length,
      the blocks past the shorter tensor hold a tile of the longer one alone.
    * With seq lengths, or lengths of k, the CTAs share the live tiles in the same order (_live_tiles,
      _live_k_tiles). Paged NVFP4 also limits scale encoding to live tiles. For other paths the
      load warp stores zero block scales for the remaining tiles (_zero_scales).
    * The state object holds what the roles share: the thread's warp and lane, the shared-memory and TMEM addresses,
      the tile range and the trace-time constants.

Mbarriers, on which the roles meet. A full barrier completes when its producer has published the data, an empty barrier
when its consumers have released it; the arrivals of a phase are in parentheses.
    XFULL, XEMPTY    per X ring stage: the tile is copied (the TMA bytes); the rotation that read it is done (MMA warp)
    XRFULL, XREMPTY  per rotated tile buffer: the rotation is done (MMA warp); the projections that read the buffer are
                     done (MMA warp)
    AFULL, AEMPTY    the residual dq, and the prescaled values of a Q tile, are in TMEM (the 16 math warps); the
                     projections that read them are done (MMA warp)
    DFULL, DEMPTY    per projection buffer or slot: the projections are done (MMA warp); their last channels are in
                     registers (the 4 compensation warps)
    UFULL, UEMPTY    per U operand stage: the basis of a (batch, head) is staged (load warp); the last projection that
                     reads the stage is done (MMA warp)
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.cute.nvgpu import cpasync

from ... import target
from ...common.dsl import (
    CTAGroup,
    ReductionKind,
    Tcgen05Fence,
    Tcgen05LdStShape,
    Tcgen05MMAKind,
    Tcgen05Wait,
    make_tmem_ptr,
    tcgen05_fence,
    tcgen05_ld_red,
    tcgen05_mma,
    tcgen05_wait,
)
from ...common.expmath import f2u, warp_max
from ...common.mem import cp_async16, gptr, load_invariant, load_vector, sptr, store_vector
from ...common.state import State
from ...constants import (
    HEAD_DIM,
    MXFP8_BLOCK,
    QK_BLOCK,
    QPRE,
    qk_channels,
    qk_row_bytes,
    qk_scale_atoms,
)
from ..ptx import idesc_bf16, idesc_tf32, mbar_wait_bounded, smem_desc_sw128
from ..tmem import (
    ld_tmem_16x32bx2_f32_x32_absmax_wait,
    ld_tmem_f32,
    ld_tmem_f32_x32_wait,
    st_tmem_16x32bx2_f32_x32_wait,
    tc_commit,
    tc_mma,
)
from ..valid_len import valid_len
from .basis import (
    GMAX_K,
    GMAX_Q,
    TRANSFORM_BYTES,
    TRANSFORM_CENTER,
    TRANSFORM_D,
    TRANSFORM_INV_D,
    eig_directions,
    gmax_addr,
)
from .encode import sfv_tile_bytes
from .quant import absmax, quant16, quant16_dq_knownmax, quant32_mxf8, quant32_mxf8_dq_knownmax

QK_THREADS = 22 * 32  # 16 math warps, load warp 16, MMA warp 17, compensation warps 18-21
# Basis rows of a block that the load warp stages through registers (_stage_basis), the rest by cp.async: all 16
# rows, and 8 with lengths for NVFP4 codes or fused smoothing, where the load warp holds more state.
U_REG_ROWS = 16
U_REG_ROWS_LENS = 8
X_STAGES = 3  # input tile ring depth
# Rows of the U operand up to which two stages of it fit the shared memory of a CTA beside the X ring and the rotation
U_TWO_STAGE_ROWS = 96
TM_XR, TM_DQ, TM_D = 0, 256, 384
D_SLOT = 64  # columns of a slot of the projection ring
# mbarrier slots (module docstring: Mbarriers)
B_XFULL, B_XEMPTY, B_XRFULL, B_XREMPTY = 0, X_STAGES, 2 * X_STAGES, 2 * X_STAGES + 2
B_AFULL, B_AEMPTY, B_DFULL, B_DEMPTY = (
    2 * X_STAGES + 4,
    2 * X_STAGES + 5,
    2 * X_STAGES + 6,
    2 * X_STAGES + 8,
)
B_UFULL, B_UEMPTY = 2 * X_STAGES + 10, 2 * X_STAGES + 12
QK_NBARS = 2 * X_STAGES + 14
# the projection ring has barriers of its own after those: DFULL and DEMPTY of its three slots
B_RFULL, B_REMPTY, QK_RING_NBARS = QK_NBARS, QK_NBARS + 3, QK_NBARS + 6


def _d_layout(rank: tuple[int, int], columns: int) -> str:
    """Return the layout of the projections of a tile in the TMEM columns from TM_D on, of the `columns` columns a
    CTA can allocate (module docstring: TMEM columns): "pair" where two buffers of all projected channels fit;
    "ring" where three slots of D_SLOT columns fit and each of the two terms fits a slot; else "single"."""
    r_q, r_k = rank
    if TM_D + 2 * (r_q + r_k) <= columns:
        return "pair"
    if TM_D + 3 * D_SLOT <= columns and 0 < r_q <= D_SLOT and 0 < r_k <= D_SLOT:
        return "ring"
    return "single"


def _d_columns(rank: tuple[int, int], layout: str) -> int:
    """Return the TMEM columns that the projections take from TM_D on in a layout of _d_layout."""
    comp = rank[0] + rank[1]
    return {"pair": 2 * comp, "ring": 3 * D_SLOT, "single": comp}[layout]


def _d_buffer(st, i, term):
    """Return the projection buffer or ring slot of term `term` (0: the Q-residual term, 1: the K-residual term) of
    tile i, and its first DFULL and DEMPTY barrier.

    * "pair", "single": one buffer for both terms, that of the tile's parity or the only one.
    * "ring": slot 2 i mod 3 for the Q-residual term, the slot after it for the K-residual term.
    """
    if st.d_layout == "ring":
        return (2 * i + term) % 3, B_RFULL, B_REMPTY
    return (i & 1 if st.d_layout == "pair" else 0), B_DFULL, B_DEMPTY


def _d_rounds(st, i, term):
    """Return the earlier uses of the projection buffer or ring slot of a term of tile i (_d_buffer)."""
    if st.d_layout == "ring":
        return (2 * i + term) // 3
    return i >> 1 if st.d_layout == "pair" else i


def _d_column(st, i, term):
    """Return the first TMEM column after TM_D of the buffer or ring slot of a term of tile i (_d_buffer); in a
    buffer the K-residual term follows the Q-residual term."""
    buffer = _d_buffer(st, i, term)[0]
    return buffer * (D_SLOT if st.d_layout == "ring" else st.comp)


def _d_loads(rank, layout):
    """Return the 32-column TMEM loads of a tile's projected channels by a compensation warp, in order: per load (the
    term whose buffer or slot it reads from its first column on (_d_column), its first column there, the 16-channel
    blocks it holds, numbered over the compensation channels, whether it is the last load of that buffer or slot).
    Outside the ring the loads run through both terms from the columns of the Q-residual term on."""
    blocks_q, blocks_k = rank[0] // QK_BLOCK, rank[1] // QK_BLOCK
    spans = [(0, 0, blocks_q + blocks_k)]
    if layout == "ring":
        spans = [(0, 0, blocks_q), (1, blocks_q, blocks_q + blocks_k)]
    loads = []
    for term, first, end in spans:
        for j in range(first, end, 2):
            loads.append(
                (term, (j - first) * QK_BLOCK, list(range(j, min(j + 2, end))), j + 2 >= end)
            )
    return loads


def _u_stage(ucount, stages):
    """Return the U operand stage of the CTA's (batch, head) number ucount in the ring of `stages` stages (two or
    one)."""
    return ucount & 1 if stages == 2 else 0


def _u_rounds(ucount, stages):
    """Return the earlier uses of the U operand stage of (batch, head) number ucount in the ring of `stages` stages."""
    return ucount >> 1 if stages == 2 else ucount


def _u_rows(rank, separate):
    """Return the rows of the U operand of the projections: (rows staged, first row of the Q-residual term, first row
    of the K-residual term, per block of 16 staged rows its (basis, first row counted from the end of the basis)).

    * One basis: its last max(r_q, r_k) rows are staged; a term takes the last r of them.
    * Separate bases: the last r_q rows of the basis of the Q-residual term (0), then the last r_k rows of the basis
      of the K-residual term (1).
    """
    r_q, r_k = rank
    if separate:
        source = [(0, r_q - row) for row in range(0, r_q, QK_BLOCK)]
        source += [(1, r_k - row) for row in range(0, r_k, QK_BLOCK)]
        return r_q + r_k, 0, r_q, source
    rows = max(r_q, r_k)
    return rows, rows - r_q, rows - r_k, [(0, rows - row) for row in range(0, rows, QK_BLOCK)]


# ------------------------------------------------------------------------------------------------ setup
def _init_barriers(bars, ring):
    """Thread 0: every mbarrier of the CTA, with the arrivals of one phase (16 on AFULL, 4 on each DEMPTY, else one);
    ring: those of the projection ring too."""
    for i in range(X_STAGES):
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_XFULL + i)), 1)
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_XEMPTY + i)), 1)
    for i in range(2):
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_XRFULL + i)), 1)
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_XREMPTY + i)), 1)
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_DFULL + i)), 1)
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_DEMPTY + i)), 4)
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_UFULL + i)), 1)
        cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_UEMPTY + i)), 1)
    cute.arch.mbarrier_init(sptr(Int64, bars + 8 * B_AFULL), 16)
    cute.arch.mbarrier_init(sptr(Int64, bars + 8 * B_AEMPTY), 1)
    if ring:
        for i in range(3):
            cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_RFULL + i)), 1)
            cute.arch.mbarrier_init(sptr(Int64, bars + 8 * (B_REMPTY + i)), 4)
    cute.arch.mbarrier_init_fence()


@cute.jit
def _stage_hadamard(hadamard, tidx, ht_base):
    """Every thread: stage its 16-byte chunks (tidx, tidx + QK_THREADS, ...) of the Hadamard matrix as the B operand of
    the rotation at the shared address ht_base: element (k, n) = hadamard[k, n] at row n, column k (K-major, SW128)."""
    had = Int64(hadamard.iterator.toint())
    hws = []
    for it in cutlass.range_constexpr(4):
        ch = cutlass.min(tidx + QK_THREADS * it, 2047)
        hws.append(load_invariant(Uint32, had + Int64(ch * 16), 4))
    for it in cutlass.range_constexpr(4):
        ch = tidx + QK_THREADS * it
        if ch < 2048:
            kk = ch >> 4
            kb = kk & 63
            for e in cutlass.range_constexpr(8):
                nn = (ch & 15) * 8 + e
                hv = hws[it][e // 2] >> Uint32(16 * (e % 2)) & Uint32(0xFFFF)
                dst = (
                    ht_base
                    + (kk >> 6) * 16384
                    + nn * 128
                    + ((((kb >> 3) ^ (nn & 7)) << 4) | ((kb & 7) * 2))
                )
                cute.arch.store(sptr(Uint16, dst), hv.to(Uint16))


@cute.jit
def _stage_transform(st, bh, slot):
    """Load warp: stage the Q/K smoothing transforms of (batch, head) bh from its record: diag(d) Hd in ht_base,
    diag(1 / d) Hd in hk_base, and rotated center in c_base[slot]."""
    record = st.records + Int64(bh) * Int64(TRANSFORM_BYTES)
    kc = st.lane & 15
    d = load_invariant(Uint32, record + Int64(TRANSFORM_D) + Int64(kc) * Int64(16), 4)
    inv_d = load_invariant(Uint32, record + Int64(TRANSFORM_INV_D) + Int64(kc) * Int64(16), 4)
    for group in cutlass.range(8):
        loaded = []
        for e in cutlass.range_constexpr(8):
            ch = st.lane + 32 * (8 * group + e)
            loaded.append((ch, load_invariant(Uint32, st.had_t + Int64(ch) * Int64(16), 4)))
        for e in cutlass.range_constexpr(8):
            n = loaded[e][0] >> 4
            signs = [w & Uint32(0x80008000) for w in loaded[e][1]]
            off = (kc >> 3) * 16384 + n * 128 + (((kc & 7) ^ (n & 7)) << 4)
            store_vector(
                sptr(Uint32, st.ht_base + off, 16), tuple(signs[w] | d[w] for w in range(4))
            )
            store_vector(
                sptr(Uint32, st.hk_base + off, 16), tuple(signs[w] | inv_d[w] for w in range(4))
            )
    c = load_invariant(Float32, record + Int64(TRANSFORM_CENTER) + Int64(st.lane) * Int64(16), 4)
    store_vector(sptr(Float32, st.c_base + slot * 512 + st.lane * 16, 16), (c[0], c[1], c[2], c[3]))
    cute.arch.fence_proxy("async.shared", space="cta")


# ------------------------------------------------------------------------------------------------ steps of the roles
def _tile_origin(st):
    """Return (bh, rem) of the CTA's first tile t0: its (batch, head) and its position among that bh's nb2 tiles."""
    bh = st.t0 // st.nb2
    return bh, st.t0 - bh * st.nb2


def _tile_at(st, rem):
    """Return (kind, sblk) of tile rem of a (batch, head) of all tiles (_pair_at)."""
    return _pair_at(rem, st.NB, st.NBK)


@cute.jit
def _pair_at(rem, nbq, nbk):
    """Return (kind, sblk) of tile rem of a (batch, head) of nbq q blocks and nbk k blocks: the q and the k tile of
    each block that both have, then the tiles of the blocks past the shorter one."""
    kind = rem & 1
    sblk = rem >> 1
    paired = cutlass.min(nbq, nbk)
    if rem >= 2 * paired:
        kind = Int32(nbk > nbq)
        sblk = rem - paired
    return kind, sblk


def _kind_len(st, kind):
    """Return (tokens, 128-token blocks) of the tensor of a tile: those of q for kind 0, of k for kind 1."""
    q_tile = kind == 0
    return (
        Int32(cutlass.select_(q_tile, st.SQ, st.SK)),
        Int32(cutlass.select_(q_tile, st.NB, st.NBK)),
    )


def _blocks(lens, b, SQ):
    """With lengths: the 128-token blocks of batch element b that hold a valid token."""
    return (valid_len(lens, b, SQ) + 127) >> 7


def _live_blocks(st, b):
    return _blocks(st.lens, cutlass.min(b, st.B - 1), st.SQ)


def _k_blocks(st, b):
    """The k blocks of batch element b that the pass visits: those below its valid keys with st.k_lens, else NBK."""
    if cutlass.const_expr(st.k_lens is None):
        return st.NBK
    return _uniform_blocks(st.k_lens, cutlass.min(b, st.B - 1), st.SK)


def _uniform_blocks(lens, b, SQ):
    """_blocks as a warp-uniform value, so the tile iterator stays in uniform registers."""
    return cute.arch.make_warp_uniform(_blocks(lens, b, SQ))


def _key_live(st, kind, tok, b):
    """With st.kv_lens: whether token tok of a q (kind 0) or k tile of batch element b is below its valid length."""
    if cutlass.const_expr(st.kv_lens.q is not None):
        n_q = valid_len(st.kv_lens.q, b, st.SQ)
        n_k = valid_len(st.kv_lens.kv, b, st.SK)
        return tok < Int32(cutlass.select_(kind == 0, n_q, n_k))
    return (kind == 0) | (tok < valid_len(st.kv_lens.kv, b, st.SK))


def _first_tile(st):
    """Return the CTA's first tile as the iterator (kind, sblk, bh, h, b, nbk), fastest first: kind 0 for the q tile of
    a block and 1 for its k tile, 128-token block sblk, (batch, head) index bh = b H + h, head h, batch b, and the k
    blocks of batch b that the pass visits (_k_blocks)."""
    if st.k_lens is not None:
        return st.first
    if st.lens is not None:
        return *st.first, st.NBK
    bh, rem = _tile_origin(st)
    kind, sblk = _tile_at(st, rem)
    b = bh // st.H
    h = bh - b * st.H
    return kind, sblk, bh, h, b, st.NBK


@cute.jit
def _next_tile(st, kind, sblk, bh, h, b, nbk):
    """Return the tile after (kind, sblk, bh, h, b, nbk): the k tile of the block, then the q tile of the next block,
    of the next head, of the next batch; a block past the end of q or of k holds the tile of the other alone. The
    iterator advances without divisions. With seq lengths a head ends with the last live block of its batch element,
    and the batch elements without a valid token are passed over. With st.k_lens the k blocks end at nbk, which the
    iterator reads once per batch element."""
    kind = kind ^ 1
    if (kind == 1) & (sblk >= nbk):
        kind = Int32(0)
    if kind == 0:
        sblk = sblk + 1
        blocks = cutlass.max(st.NB, nbk)
        if cutlass.const_expr(st.lens is not None):
            blocks = _live_blocks(st, b)
        if sblk >= st.NB:
            kind = Int32(1)
        if sblk == blocks:
            kind = Int32(0)
            sblk = 0
            bh = bh + 1
            h = h + 1
            if h == st.H:
                h = 0
                b = b + 1
                if cutlass.const_expr(st.lens is not None):
                    while (b < st.B) & (_live_blocks(st, b) == 0):
                        b = b + 1
                        bh = bh + st.H
                if cutlass.const_expr(st.k_lens is not None):
                    nbk = _k_blocks(st, b)
    return kind, sblk, bh, h, b, nbk


@cute.jit
def _warp_arrive(st, slot):
    """Arrive once for the warp on mbarrier `slot`: by lane 0, once every lane of the warp has reached this point."""
    cute.arch.sync_warp()
    if st.lane == 0:
        cute.arch.mbarrier_arrive(sptr(Int64, st.bars + 8 * slot))


@cute.jit
def _tile_outputs(st, codes, scales, rstride, kind, sblk, b, h):
    """Return where the results of a tile go: the global addresses of its tensor's code rows and scale tiles (kind 0:
    Q, 1: K; codes: the addresses of q4 and k4, scales: of q_sfv and k_sfv) and the offset of the code row of the tile's
    first token at head h. A code row is the 128 bytes of a (token, head); rstride: the bytes of a token, 128 H."""
    code_base = codes[0]
    scale_base = scales[0]
    if kind == 1:
        code_base = codes[1]
        scale_base = scales[1]
    row0 = (Int64(b) * Int64(_kind_len(st, kind)[0]) + Int64(sblk * 128)) * rstride + Int64(
        h
    ) * Int64(st.row_bytes)
    return code_base, scale_base, row0


def _scale_tile(st, kind, bh, sblk):
    """Return the index of the first BF16 scale of a tile among the scale tiles of its tensor. A tile holds sfv_tile
    scales: 1024 of the body, (32-channel group, token, 16-channel block), then the 128 tokens of each 16-channel
    block of the compensation channels."""
    return (Int64(bh) * Int64(_kind_len(st, kind)[1]) + Int64(sblk)) * Int64(st.sfv_tile)


@cute.jit
def _reduce_maxima(st, gmax, maxima):
    """Reduce each maximum over the warp and, by lane 0, into its word of gmax across the CTAs. maxima: (word of gmax,
    the thread's maximum) pairs; gmax: its global address."""
    reduced = [(word, warp_max(value)) for word, value in maxima]
    if st.lane == 0:
        # the maxima are non-negative floats: the unsigned maximum of their bits orders them
        for word, m in reduced:
            max_dst = gmax + Int64(4 * word)
            max_bits = f2u(m)
            cute.arch.red(
                gptr(Uint32, max_dst),
                max_bits,
                op="max",
                dtype="u32",
                sem="relaxed",
                scope="gpu",
            )


# ------------------------------------------------------------------------------------------------ load warp
def _x_views(st, tma, tiles):
    """Return the views of the TMA copy of a tile into the X ring: (the ring by stage, `tiles` by block and (head,
    batch)); tiles: the 128-token tiles of the tensor of tma (q or k)."""
    return cpasync.tma_partition(
        tma.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(st.sX, 0, 3),
        cute.group_modes(st.thr_mma.partition_A(tiles), 0, 3),
    )


def paged_k_layout(a_layout, page_size):
    """Retile the same swizzled X ring as [(page_size, 128), pages_per_tile, stages] for paged K TMA."""
    mk = cute.composition(a_layout, cute.make_layout((128, 128, X_STAGES)))
    return cute.select(cute.tiled_divide(mk, (page_size, 128)), mode=[0, 1, 3])


def _paged_k_views(st):
    """Partition global K by physical page and the shared X ring by page within the tile."""
    gk = cute.local_tile(st.tma_k.tma_tensor, (st.page_size, 128), (0, 0, None))
    sk = cute.make_tensor(st.sX.iterator, paged_k_layout(st.sX.layout, st.page_size))
    return cpasync.tma_partition(
        st.tma_k.atom, 0, cute.make_layout(1), sk, cute.group_modes(gk, 0, 2)
    )


@cute.jit
def _copy_paged_k(st, tKs, tKg, b, h, sblk, xs):
    """Assemble one 128-token K tile in the X ring. All pages complete the same XFULL barrier."""
    size = st.page_size
    pages = 128 // size
    lens = st.k_lens if st.k_lens is not None else st.lens
    live = (valid_len(lens, b, st.SK) + size - 1) // size
    table = st.page_table + Int64(b) * Int64(st.SK // size) * Int64(4)
    for i in cutlass.range_constexpr(pages):
        logical = sblk * pages + i
        # Every visited K tile has at least one live page. Never read padding in the page table.
        page = load_invariant(Int32, table + Int64(cutlass.min(logical, live - 1)) * Int64(4))
        physical = Int32(cutlass.select_(logical < live, page, Int32(-1)))  # TMA zero fill
        cute.copy(
            st.tma_k.atom,
            tKg[None, (h, physical)],
            tKs[None, i, xs],
            tma_bar_ptr=st.bars_p + (B_XFULL + xs),
        )


def _u_chunk(st, us, nrow):
    """Return the shared address of the lane's 16-byte chunk of row nrow of U stage us (K-major SW128)."""
    cc = st.lane
    return (
        st.u_base
        + us * st.ustage
        + (cc >> 3) * (st.urows * 128)
        + nrow * 128
        + (((cc & 7) ^ (nrow & 7)) << 4)
    )


@cute.jit
def _stage_basis(st, ut_addrs, bh, ucount):
    """Load warp: stage the rows of the basis of (batch, head) bh that the projections read (st.u_source; a basis is
    U^T, FP32 [st.directions][128] per (batch, head), at its global address in ut_addrs) into the U stage of ucount
    as the K-major SW128 TF32 B operand: 4 K-boxes of st.urows rows x 128 B. Waits UEMPTY of the stage and arrives on
    its UFULL."""
    us = _u_stage(ucount, st.u_stages)
    reg_rows = U_REG_ROWS
    if cutlass.const_expr(
        (st.lens is not None or st.k_lens is not None)
        and (st.QK_DTYPE == "nvfp4" or st.qk_smoothing)
    ):
        reg_rows = U_REG_ROWS_LENS
    mbar_wait_bounded(st.bars + 8 * (B_UEMPTY + us), (_u_rounds(ucount, st.u_stages) + 1) & 1)
    for blk in cutlass.range_constexpr(st.urows // QK_BLOCK):
        basis, from_end = st.u_source[blk]
        src = ut_addrs[basis] + (
            Int64(bh) * Int64(st.directions) + Int64(st.directions - from_end)
        ) * Int64(512)
        # lane: 16-byte chunk of row it of the block. The first reg_rows rows go through registers, the others by
        # cp.async; the copies of all rows are in flight together.
        uws = []
        for it in cutlass.range_constexpr(reg_rows):
            uws.append(load_invariant(Uint32, src + Int64(it * 512 + st.lane * 16), 4))
        for it in cutlass.range_constexpr(reg_rows, 16):
            cp_async16(_u_chunk(st, us, blk * 16 + it), src + Int64(it * 512 + st.lane * 16))
        for it in cutlass.range_constexpr(reg_rows):
            w = uws[it]
            store_vector(
                sptr(Uint32, _u_chunk(st, us, blk * 16 + it), 16), (w[0], w[1], w[2], w[3])
            )
    if cutlass.const_expr(reg_rows < 16):
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    cute.arch.fence_proxy("async.shared", space="cta")
    _warp_arrive(st, B_UFULL + us)


@cute.jit
def _load_warp(st, ut_addrs, scales):
    """Load warp (16): stage the U operand of each (batch, head) from the basis at ut_addrs; copy tiles to the X ring.

    * _stage_basis waits UEMPTY and arrives on UFULL at the first tile of a (batch, head): with two U stages before
      the copy of that tile, with one stage after it. The one stage is released by the projections of the tile
      before, and the MMA warp rotates the first tile ahead of them: its copy must be on the way.
    * A tile waits XEMPTY of its ring stage (the rotation that read the stage is done); its TMA copy completes XFULL.
    * The k tile of head h is copied from head h // st.HEAD_GROUPS of k (st.HEAD_GROUPS: the Q heads per head of k).
    """
    gQ = cute.local_tile(st.tma_q.tma_tensor, (128, 128), (None, 0, None))
    tQs, tQg = _x_views(st, st.tma_q, gQ)
    if cutlass.const_expr(st.page_size):
        tKs, tKg = _paged_k_views(st)
    else:
        gK = cute.local_tile(st.tma_k.tma_tensor, (128, 128), (None, 0, None))
        tKs, tKg = _x_views(st, st.tma_k, gK)
    bh_prev = Int32(-1)
    ucount = Int32(-1)
    kind, sblk, bh, h, b, nbk = _first_tile(st)
    bh_staged = Int32(-1)
    slot = Int32(1)
    for i in cutlass.range(st.n):
        if cutlass.const_expr(st.urows > 0 and st.u_stages == 2):
            if bh != bh_prev:
                ucount = ucount + 1
                bh_prev = bh
                _stage_basis(st, ut_addrs, bh, ucount)
        if cutlass.const_expr(st.qk_smoothing):
            if bh != bh_staged:
                bh_staged = bh
                slot = slot ^ 1
                if i > 0:
                    mbar_wait_bounded(
                        st.bars + 8 * (B_XEMPTY + (i - 1) % X_STAGES), ((i - 1) // X_STAGES) & 1
                    )
                _stage_transform(st, bh, slot)
            if st.lane == 0:
                cute.arch.store(sptr(Int32, st.slot_base + (i & 7) * 4), slot)
        xs = i % X_STAGES
        mbar_wait_bounded(st.bars + 8 * (B_XEMPTY + xs), ((i // X_STAGES) + 1) & 1)
        if st.lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                sptr(Int64, st.bars + 8 * (B_XFULL + xs)), 32768
            )
        cute.arch.sync_warp()
        if kind == 0:
            cute.copy(
                st.tma_q.atom,
                tQg[(None, sblk, (h, b))],
                tQs[(None, xs)],
                tma_bar_ptr=st.bars_p + (B_XFULL + xs),
            )
        else:
            if cutlass.const_expr(st.page_size):
                _copy_paged_k(st, tKs, tKg, b, h, sblk, xs)
            else:
                cute.copy(
                    st.tma_k.atom,
                    tKg[(None, sblk, (h // st.HEAD_GROUPS, b))],
                    tKs[(None, xs)],
                    tma_bar_ptr=st.bars_p + (B_XFULL + xs),
                )
        if cutlass.const_expr(st.urows > 0 and st.u_stages == 1):
            if bh != bh_prev:
                ucount = ucount + 1
                bh_prev = bh
                _stage_basis(st, ut_addrs, bh, ucount)
        kind, sblk, bh, h, b, nbk = _next_tile(st, kind, sblk, bh, h, b, nbk)
    # Paged NVFP4 encoding and attention both stop at the last live K tile.
    if cutlass.const_expr(
        (st.lens is not None or st.k_lens is not None)
        and not (st.page_size and st.QK_DTYPE == "nvfp4")
    ):
        _zero_scales(st, scales)


@cute.jit
def _zero_scales(st, scales):
    """Load warp, with lengths: store zero block scales for the tiles of the CTA's range of all tiles that no role
    visits: those without a valid token, or with st.k_lens the k tiles past the valid keys. scales: the global
    addresses of (q_sfv, k_sfv)."""
    t0_all = st.t0
    end = t0_all + st.n_all
    for bh in cutlass.range(t0_all // st.nb2, (end + st.nb2 - 1) // st.nb2):
        t0 = bh * st.nb2
        if cutlass.const_expr(st.k_lens is None):
            # the tiles of the (batch, head) from the first block without a valid token on
            for t in cutlass.range(
                cutlass.max(t0_all, t0 + 2 * _live_blocks(st, bh // st.H)),
                cutlass.min(end, t0 + st.nb2),
            ):
                rem = t - t0
                _zero_tile(st, scales, rem & 1, bh, rem >> 1)
        else:
            # the k tiles of the (batch, head) past the valid keys, at their places among all tiles (_pair_at)
            paired = cutlass.min(st.NB, st.NBK)
            for sblk in cutlass.range(_k_blocks(st, bh // st.H), st.NBK):
                t = t0 + cutlass.select_(sblk < paired, 2 * sblk + 1, paired + sblk)
                if (t >= t0_all) & (t < end):
                    _zero_tile(st, scales, Int32(1), bh, sblk)


@cute.jit
def _zero_tile(st, scales, kind, bh, sblk):
    """Load warp: store zero block scales for tile (kind, sblk) of (batch, head) bh."""
    z = Uint32(0)
    base = scales[0]
    if kind == 1:
        base = scales[1]
    if cutlass.const_expr(st.QK_DTYPE == "mxfp8"):
        t_off = _mxf8_scale_tile(st, kind, bh, sblk)
        for c in cutlass.range(st.lane, st.mxf8_sf_bytes // 16, 32):
            store_vector(gptr(Uint32, base + t_off + Int64(c * 16), 16), (z, z, z, z))
    else:
        base = base + _scale_tile(st, kind, bh, sblk) * Int64(2)
        for c in cutlass.range(st.lane, st.sfv_tile // 8, 32):
            store_vector(gptr(Uint32, base + Int64(c * 16), 16), (z, z, z, z))


# ------------------------------------------------------------------------------------------------ MMA warp
def _qk_rotation(st, j, idesc, operand=None):
    """MMA warp: rotate tile j, xr[j & 1] = X[j % X_STAGES] * Hd. Waits XFULL of the ring stage and XREMPTY of the
    rotated tile buffer; commits XRFULL of the buffer and XEMPTY of the stage."""
    if operand is None:
        operand = st.ht_base
    xs = j % X_STAGES
    s = j & 1
    mbar_wait_bounded(st.bars + 8 * (B_XFULL + xs), (j // X_STAGES) & 1)
    mbar_wait_bounded(st.bars + 8 * (B_XREMPTY + s), ((j >> 1) + 1) & 1)
    tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
    xa = st.x_base + xs * 32768
    for kk in range(8):
        off = (kk >> 2) * 16384 + (kk & 3) * 32
        tc_mma(
            st.tm + TM_XR + s * 128,
            smem_desc_sw128(xa + off),
            smem_desc_sw128(operand + off),
            idesc,
            Int32(kk),
            kind="f16",
            a_tmem=False,
        )
    tc_commit(st.bars + 8 * (B_XRFULL + s))
    tc_commit(st.bars + 8 * (B_XEMPTY + xs))


def _rotation_operand(st, kind):
    """Return the shared address of the rotation operand of a tile of `kind` (qk_smoothing): diag(d) Hd for Q,
    diag(1 / d) Hd for K."""
    return Int32(cutlass.select_(kind == 0, st.ht_base, st.hk_base))


def _by_kind(q_tile, for_q, for_k):
    """Return for_q for a Q tile and for_k for a K tile: a trace-time value when both are equal."""
    return for_q if for_q == for_k else Int32(cutlass.select_(q_tile, Int32(for_q), Int32(for_k)))


def _project(st, d, a, ua, row, idesc, accumulate):
    """MMA warp: the TMEM columns at d = (or, with accumulate, +=) the 128 TMEM columns at a times the rows of the U
    operand at the shared address ua from byte offset `row` on, as 16 MMAs of kind::tf32 (K = 8 each) of the
    descriptor idesc, which holds the number of columns."""
    for kk in range(16):
        bd = smem_desc_sw128(ua + (kk >> 2) * (st.urows * 128) + row + (kk & 3) * 32)
        tc_mma(d, a + 8 * kk, bd, idesc, Int32(1 if accumulate else kk), kind="tf32", a_tmem=True)


def _project_run(st, d, a, ua, row, idesc, first):
    """MMA warp: _project with the 16 MMAs issued by one elected lane; first: an Int32 value, nonzero when the first
    MMA accumulates on the columns at d (the others always do)."""
    with cute.arch.elect_one():
        for kk in range(16):
            bd = smem_desc_sw128(ua + (kk >> 2) * (st.urows * 128) + row + (kk & 3) * 32)
            tcgen05_mma(
                Tcgen05MMAKind("tf32"),
                CTAGroup.CTA_1,
                make_tmem_ptr(d, Float32),
                make_tmem_ptr(a + 8 * kk, Float32),
                Int64(bd),
                Int32(idesc),
                (first if kk == 0 else Int32(1)) != 0,
            )


@cute.jit
def _qk_projections(st, kind, i, us):
    """MMA warp: the projections of tile i, in xr[i & 1] (kind 0: a Q tile, 1: a K tile), with the basis in U stage
    us, at the columns of the tile's compensation channels in its buffer (_d_column): the Q-residual term (r_q
    columns), then the K-residual term (r_k columns). The ring has _ring_projections.

    * Q tile: the Q-residual term is the residual dq B_q, the K-residual term the body (x - dq) B_k.
    * K tile: the Q-residual term is the body (x - dk) B_q, the K-residual term the residual dk B_k.
    * The residual is FP32 in the A region; a body is x B + (-residual) B with x still in xr[p], the negated product
      by the descriptor's negate-A bit. A term of 0 columns has no MMA.
    * A tile of either kind takes the same MMAs, the residual projection first; the rows of the U operand, the
      descriptors and the columns of the two projections follow the kind as values.
    """
    r_q, r_k = st.RANK
    ua = st.u_base + us * st.ustage
    d = st.tm + TM_D + _d_column(st, i, 0)
    dq = st.tm + TM_DQ
    x = st.tm + (i & 1) * 128
    rows = (st.u_row_q * 128, st.u_row_k * 128)
    idesc = (idesc_tf32(128, r_q), idesc_tf32(128, r_k))
    neg = 1 << 13
    q_tile = kind == 0
    if cutlass.const_expr(r_q > 0 and r_k > 0):
        row_res = _by_kind(q_tile, rows[0], rows[1])
        row_body = _by_kind(q_tile, rows[1], rows[0])
        d_res = d + _by_kind(q_tile, 0, r_q)
        d_body = d + _by_kind(q_tile, r_q, 0)
        _project(st, d_res, dq, ua, row_res, Int32(_by_kind(q_tile, idesc[0], idesc[1])), False)
        _project(st, d_body, x, ua, row_body, Int32(_by_kind(q_tile, idesc[1], idesc[0])), False)
        _project(
            st,
            d_body,
            dq,
            ua,
            row_body,
            Int32(_by_kind(q_tile, idesc[1] | neg, idesc[0] | neg)),
            True,
        )
    elif cutlass.const_expr(r_q > 0):
        # the Q-residual term alone: the residual of a Q tile, the body of a K tile
        if q_tile:
            _project(st, d, dq, ua, rows[0], Int32(idesc[0]), False)
        else:
            _project(st, d, x, ua, rows[0], Int32(idesc[0]), False)
            _project(st, d, dq, ua, rows[0], Int32(idesc[0] | neg), True)
    elif cutlass.const_expr(r_k > 0):
        # the K-residual term alone: the body of a Q tile, the residual of a K tile
        if q_tile:
            _project(st, d, x, ua, rows[1], Int32(idesc[1]), False)
            _project(st, d, dq, ua, rows[1], Int32(idesc[1] | neg), True)
        else:
            _project(st, d, dq, ua, rows[1], Int32(idesc[1]), False)


@cute.jit
def _ring_projections(st, kind, i, us):
    """MMA warp, projection ring: the projections of tile i (as _qk_projections forms them), each term into its slot.

    * The slot of the Q-residual term is free when the tile starts. The slot of the K-residual term held the
      Q-residual term of the tile before: its DEMPTY is waited for after the first MMAs into the other slot.
    * Q tile: the residual dq B_q; then the body x B_k and - dq B_k. K tile: the body x B_q and - dk B_q; then the
      residual dk B_k. Three runs of 16 MMAs for either kind, each issued by one elected lane (_project_run): the
      first into the slot of the Q-residual term, the last into that of the K-residual term; the operands, the rows
      of U, the descriptors, the slot of the second run and what the second and third run accumulate on follow the
      kind as values.
    * Commits DFULL of each slot after its last run.
    """
    r_q, r_k = st.RANK
    ua = st.u_base + us * st.ustage
    d_q = st.tm + TM_D + _d_column(st, i, 0)
    d_k = st.tm + TM_D + _d_column(st, i, 1)
    dq = st.tm + TM_DQ
    x = st.tm + (i & 1) * 128
    rows = (st.u_row_q * 128, st.u_row_k * 128)
    idesc = (idesc_tf32(128, r_q), idesc_tf32(128, r_k))
    neg = 1 << 13
    q_tile = kind == 0
    _project_run(
        st, d_q, Int32(cutlass.select_(q_tile, dq, x)), ua, rows[0], Int32(idesc[0]), Int32(0)
    )
    slot, full, empty = _d_buffer(st, i, 1)
    mbar_wait_bounded(st.bars + 8 * (empty + slot), (_d_rounds(st, i, 1) + 1) & 1)
    tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
    _project_run(
        st,
        Int32(cutlass.select_(q_tile, d_k, d_q)),
        Int32(cutlass.select_(q_tile, x, dq)),
        ua,
        _by_kind(q_tile, rows[1], rows[0]),
        Int32(_by_kind(q_tile, idesc[1], idesc[0] | neg)),
        Int32(cutlass.select_(q_tile, Int32(0), Int32(1))),
    )
    slot_q, full_q, _ = _d_buffer(st, i, 0)
    tc_commit(st.bars + 8 * (full_q + slot_q))
    _project_run(
        st,
        d_k,
        dq,
        ua,
        rows[1],
        Int32(_by_kind(q_tile, idesc[1] | neg, idesc[1])),
        Int32(cutlass.select_(q_tile, Int32(1), Int32(0))),
    )
    tc_commit(st.bars + 8 * (full + slot))


@cute.jit
def _mma_warp(st):
    """MMA warp (17): rotate every tile and project it on the basis.

    * The rotation (_qk_rotation) runs one tile ahead: the math warps work on tile i + 1, the compensation warps on i.
    * The projections of tile i wait UFULL at the first tile of a (batch, head), AFULL (the math warps have stored the
      residual) and DEMPTY of the tile's projection buffer (in the ring: of the slot of the Q-residual term;
      _ring_projections); they commit DFULL of the same, AEMPTY and XREMPTY, and UEMPTY after the last tile of the
      (batch, head) or of the CTA.
    """
    idesc1 = Int32(idesc_bf16(128, 128))

    if cutlass.const_expr(not st.qk_smoothing):
        if st.n > 0:
            _qk_rotation(st, Int32(0), idesc1)
    bh_prev = Int32(-1)
    ucount = Int32(-1)
    live = st.lens is not None or st.k_lens is not None
    if cutlass.const_expr(live):
        kind, sblk, bh, h, b, nbk = _first_tile(st)
        rem = Int32(0)
    else:
        bh, rem = _tile_origin(st)
        kind, _ = _tile_at(st, rem)
    if cutlass.const_expr(st.qk_smoothing):
        if st.n > 0:
            _qk_rotation(st, Int32(0), idesc1, _rotation_operand(st, kind))
    for i in cutlass.range(st.n):
        if cutlass.const_expr(st.qk_smoothing):
            if i + 1 < st.n:
                # the kind of tile i + 1: q and k tiles alternate only over the blocks that both tensors have
                if cutlass.const_expr(live):
                    next_kind = _next_tile(st, kind, sblk, bh, h, b, nbk)[0]
                else:
                    next_rem = rem + 1
                    if next_rem == st.nb2:
                        next_rem = 0
                    next_kind, _ = _tile_at(st, next_rem)
                _qk_rotation(st, i + 1, idesc1, _rotation_operand(st, next_kind))
        else:
            if i + 1 < st.n:
                _qk_rotation(st, i + 1, idesc1)
        if bh != bh_prev:
            ucount = ucount + 1
            bh_prev = bh
            if cutlass.const_expr(st.urows > 0):
                mbar_wait_bounded(
                    st.bars + 8 * (B_UFULL + _u_stage(ucount, st.u_stages)),
                    _u_rounds(ucount, st.u_stages) & 1,
                )
        us = _u_stage(ucount, st.u_stages)
        p = i & 1
        dp, full, empty = _d_buffer(st, i, 0)
        mbar_wait_bounded(st.bars + 8 * B_AFULL, i & 1)
        mbar_wait_bounded(st.bars + 8 * (empty + dp), (_d_rounds(st, i, 0) + 1) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        if cutlass.const_expr(st.d_layout == "ring"):
            _ring_projections(st, kind, i, us)
        else:
            _qk_projections(st, kind, i, us)
            tc_commit(st.bars + 8 * (full + dp))
        tc_commit(st.bars + 8 * B_AEMPTY)
        tc_commit(st.bars + 8 * (B_XREMPTY + p))
        # the tile's position in its (batch, head): the U stage is released after the last one
        if cutlass.const_expr(st.lens is not None):
            # with lengths the last one is the k tile of the last live block of the batch element
            if cutlass.const_expr(st.urows > 0):
                if (i + 1 == st.n) or ((kind == 1) & (sblk + 1 == _live_blocks(st, b))):
                    tc_commit(st.bars + 8 * (B_UEMPTY + us))
            kind, sblk, bh, h, b, nbk = _next_tile(st, kind, sblk, bh, h, b, nbk)
        elif cutlass.const_expr(st.k_lens is not None):
            # with lengths of k the last one is the tile before the next (batch, head)
            nxt = _next_tile(st, kind, sblk, bh, h, b, nbk)
            if cutlass.const_expr(st.urows > 0):
                if (i + 1 == st.n) or (nxt[2] != bh):
                    tc_commit(st.bars + 8 * (B_UEMPTY + us))
            kind, sblk, bh, h, b, nbk = nxt
        else:
            rem = rem + 1
            if rem == st.nb2:
                rem = 0
            if cutlass.const_expr(st.urows > 0):
                if (i + 1 == st.n) or (rem == 0):
                    tc_commit(st.bars + 8 * (B_UEMPTY + us))
            if rem == 0:
                bh = bh + 1
            kind, _ = _tile_at(st, rem)


# ------------------------------------------------------------------------------------------------ compensation warps
def _ld_blocks_absmax_wait(addr, count):
    """Return `count` 16-channel blocks of the thread's TMEM lane from the TMEM address addr on, as lists of 16 f32,
    and the max |x| of each: one tcgen05.ld.red (32x32b, max.abs) per block and one wait for the loads."""
    blocks, maxima = [], []
    for block in range(count):
        data, maximum = tcgen05_ld_red(
            Tcgen05LdStShape.SHAPE_32X32B,
            make_tmem_ptr(addr + 16 * block, Float32),
            ReductionKind.MAX,
            num=16,
            abs=True,
        )
        data = cutlass.Vector(data, dtype=Float32)
        blocks.append([data[i] for i in range(16)])
        maxima.append(Float32(maximum))
    tcgen05_wait(Tcgen05Wait.LOAD)
    return blocks, maxima


def _mxf8_scale_tile(st, kind, bh, sblk):
    """Return the byte offset of the MXFP8 UE8M0 scale atoms for tile (bh, sblk) of the tensor of kind (0: q, 1: k),
    widened to Int64 first."""
    return (Int64(bh) * Int64(_kind_len(st, kind)[1]) + Int64(sblk)) * Int64(st.mxf8_sf_bytes)


@cute.jit
def _compensation_warps_mxf8(st, codes: tuple, scales: tuple) -> None:
    """Compensation warps (18-21) for MXFP8 QK: quantize projected channels in 32-value UE8M0 blocks and write
    E4M3 codes and 512-byte UE8M0 scale atoms directly (no encode launch)."""
    assert st.d_layout != "ring", "MXFP8 compensation supports at most 64 channels (pair layout)"
    loads = _d_loads(st.RANK, st.d_layout)
    lq = st.warp & 3
    row = lq * 32 + st.lane
    tl = (lq * 32) << 16
    sf_row_off = Int64((row & 31) * 16 + (row >> 5) * 4)
    kind, sblk, bh, h, b, nbk = _first_tile(st)
    rstride = Int64(st.H) * Int64(st.row_bytes)
    thr_off = Int64(row) * rstride
    comp_mxf8_blocks = (st.channels - HEAD_DIM) // MXFP8_BLOCK
    for i in cutlass.range(st.n):
        dp, full, empty = _d_buffer(st, i, 0)
        mbar_wait_bounded(st.bars + 8 * (full + dp), _d_rounds(st, i, 0) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        tok = sblk * 128 + row
        live = tok < _kind_len(st, kind)[0]
        if cutlass.const_expr(st.kv_lens is not None):
            live = live & _key_live(st, kind, tok, b)
        if cutlass.const_expr(st.lens is not None):
            live = live & (tok < valid_len(st.lens, b, st.SQ))
        code_base, scale_base, row0 = _tile_outputs(st, codes, scales, rstride, kind, sblk, b, h)
        if cutlass.const_expr(len(loads) == 0):
            _warp_arrive(st, empty + dp)
        sf_word = Uint32(0)
        for number in cutlass.range_constexpr(len(loads)):
            term, column, held, last = loads[number]
            d_addr = st.tm + tl + TM_D + _d_column(st, i, term) + column
            if cutlass.const_expr(target.has_tmem_ld_red()):
                dv, dv_max = _ld_blocks_absmax_wait(d_addr, len(held))
            else:
                loaded = ld_tmem_f32_x32_wait(d_addr)
                dv, dv_max = [loaded[0:16], loaded[16:32]], [None, None]
            if cutlass.const_expr(last):
                tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
                _warp_arrive(st, empty + dp)
            if cutlass.const_expr(len(held) == 2):
                am = None if dv_max[0] is None else cute.arch.fmax(dv_max[0], dv_max[1])
                ue8m0, ws = quant32_mxf8(dv[0] + dv[1], am)
            else:
                zeros16 = [Float32(0.0)] * 16
                ue8m0, ws = quant32_mxf8(dv[0] + zeros16, dv_max[0])
            sc_byte = Uint32(cutlass.select_(live, ue8m0.to(Uint32), Uint32(0)))
            sf_word = sf_word | (sc_byte << Uint32(8 * number))
            if tok < _kind_len(st, kind)[0]:
                at = Int64(HEAD_DIM + number * MXFP8_BLOCK)
                dst = code_base + row0 + thr_off + at
                store_vector(gptr(Uint32, dst, 16), (ws[0], ws[1], ws[2], ws[3]))
                store_vector(gptr(Uint32, dst + Int64(16), 16), (ws[4], ws[5], ws[6], ws[7]))
        if cutlass.const_expr(len(loads) < comp_mxf8_blocks):
            if tok < _kind_len(st, kind)[0]:
                z = Uint32(0)
                for zb in cutlass.range_constexpr(len(loads), comp_mxf8_blocks):
                    dst = code_base + row0 + thr_off + Int64(HEAD_DIM + zb * MXFP8_BLOCK)
                    store_vector(gptr(Uint32, dst, 16), (z, z, z, z))
                    store_vector(gptr(Uint32, dst + Int64(16), 16), (z, z, z, z))
        if cutlass.const_expr(comp_mxf8_blocks > 0):
            sf_dst = scale_base + _mxf8_scale_tile(st, kind, bh, sblk) + Int64(512) + sf_row_off
            cute.arch.store(gptr(Uint32, sf_dst), sf_word)
        kind, sblk, bh, h, b, nbk = _next_tile(st, kind, sblk, bh, h, b, nbk)


@cute.jit
def _compensation_warps(st, codes, scales, gmax):
    """Compensation warps (18-21), one per TMEM lane quadrant: quantize the projected channels of every tile to NVFP4.

    * A thread takes the full row of the projected channels of its token (the tile's compensation channels in D),
      loaded 32 channels at a time, and stores their NVFP4 codes and block scales; the maxima of the scales of each
      term go to gmax. codes, scales, gmax: the global addresses of (q4, k4), (q_sfv, k_sfv) and gmax.
    * Where the target has it, the load of a block returns its max |x| (tcgen05.ld.red).
    * The compensation channels after the two terms get zero codes; their scales are zero in the scale encoding.
    * A tile waits DFULL of its projection buffer; the warp arrives on DEMPTY once its last channels are in registers.
      In the ring a term waits DFULL of its slot, and the warp arrives on the slot's DEMPTY once the term's last
      channels are in registers.
    """
    r_q = st.RANK[0]
    blocks = st.comp // QK_BLOCK  # 16-channel blocks of the two terms
    loads = _d_loads(st.RANK, st.d_layout)  # 32-channel loads that hold them
    lq = st.warp & 3
    row = lq * 32 + st.lane
    tl = (lq * 32) << 16
    mq1 = Float32(0.0)
    mq2 = Float32(0.0)
    mk1 = Float32(0.0)
    mk2 = Float32(0.0)
    kind, sblk, bh, h, b, nbk = _first_tile(st)
    rstride = Int64(st.H) * Int64(128)
    thr_off = Int64(row) * rstride
    for i in cutlass.range(st.n):
        dp, full, empty = _d_buffer(st, i, 0)
        mbar_wait_bounded(st.bars + 8 * (full + dp), _d_rounds(st, i, 0) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        tok = sblk * 128 + row
        if cutlass.const_expr(st.lens is not None):
            n_tok = valid_len(st.lens, b, st.SQ)
        if cutlass.const_expr(st.kv_lens is not None):
            live_tok = _key_live(st, kind, tok, b)
        code_base, scale_base, row0 = _tile_outputs(st, codes, scales, rstride, kind, sblk, b, h)
        soff = _scale_tile(st, kind, bh, sblk) + Int64(1024 + lq * 32 + st.lane)
        if cutlass.const_expr(len(loads) == 0):
            _warp_arrive(st, empty + dp)
        for number in cutlass.range_constexpr(len(loads)):
            term, column, held, last = loads[number]
            if cutlass.const_expr(term == 1 and column == 0):
                # the ring: the K-residual term has a slot of its own
                dp, full, empty = _d_buffer(st, i, 1)
                mbar_wait_bounded(st.bars + 8 * (full + dp), _d_rounds(st, i, 1) & 1)
                tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
            d_addr = st.tm + tl + TM_D + _d_column(st, i, term) + column
            ws = []
            # a block at a time: the load of a block, then its quantization
            for grp in cutlass.range_constexpr(2):
                if cutlass.const_expr(grp < len(held)):
                    j = held[grp]
                    if cutlass.const_expr(target.has_tmem_ld_red()):
                        dv, dv_max = _ld_blocks_absmax_wait(d_addr + 16 * grp, 1)
                    else:
                        dv, dv_max = [ld_tmem_f32(d_addr + 16 * grp, 16)], [None]
                        tcgen05_wait(Tcgen05Wait.LOAD)
                    if cutlass.const_expr(last and grp == len(held) - 1):
                        # the last channels are in registers: release the buffer or slot to the MMA warp
                        tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
                        _warp_arrive(st, empty + dp)
                    sg, w0, w1 = quant16(dv[0], dv_max[0])
                    if cutlass.const_expr(st.lens is not None):
                        sg = Float32(cutlass.select_(tok < n_tok, sg, Float32(0.0)))
                    if cutlass.const_expr(st.kv_lens is not None):
                        sg = Float32(cutlass.select_(live_tok, sg, Float32(0.0)))
                    ws.append(w0)
                    ws.append(w1)
                    sg_dst = scale_base + Int64((soff + Int64(j * 128)) * 2)
                    sg_bits = sg.to(BFloat16).bitcast(Uint16)
                    cute.arch.store(gptr(Uint16, sg_dst), sg_bits)
                    if kind == 1:
                        if cutlass.const_expr(j * QK_BLOCK < r_q):
                            mk1 = cute.arch.fmax(mk1, sg)
                        else:
                            mk2 = cute.arch.fmax(mk2, sg)
                    else:
                        if cutlass.const_expr(j * QK_BLOCK < r_q):
                            mq1 = cute.arch.fmax(mq1, sg)
                        else:
                            mq2 = cute.arch.fmax(mq2, sg)
            # the blocks of the load: 8 bytes each in the token row, after the 64 bytes of the head channels; one
            # store where they start at a multiple of their size
            at = 64 + held[0] * 8
            pieces = [ws] if at % (4 * len(ws)) == 0 else [ws[0:2], ws[2:4]]
            if tok < _kind_len(st, kind)[0]:
                for nth in cutlass.range_constexpr(len(pieces)):
                    store_vector(
                        gptr(
                            Uint32,
                            code_base + row0 + thr_off + Int64(at + 8 * nth),
                            4 * len(pieces[nth]),
                        ),
                        pieces[nth],
                    )
        # zero codes in the blocks after the two terms, 16 bytes at a time from an even block on
        if cutlass.const_expr(blocks < st.comp_blocks):
            if tok < _kind_len(st, kind)[0]:
                z = Uint32(0)
                rest = code_base + row0 + thr_off + Int64(64)
                if cutlass.const_expr(blocks % 2 == 1):
                    store_vector(gptr(Uint32, rest + Int64(blocks * 8), 8), (z, z))
                for zb in cutlass.range_constexpr(blocks + blocks % 2, st.comp_blocks, 2):
                    store_vector(gptr(Uint32, rest + Int64(zb * 8), 16), (z, z, z, z))
        kind, sblk, bh, h, b, nbk = _next_tile(st, kind, sblk, bh, h, b, nbk)
    _reduce_maxima(
        st, gmax, ((GMAX_Q + 1, mq1), (GMAX_Q + 2, mq2), (GMAX_K + 1, mk1), (GMAX_K + 2, mk2))
    )


# ------------------------------------------------------------------------------------------------ math warps
def _prescaled(x, am0, am1):
    """Return the 32 values x and the maxima of their two blocks, each times the score prescale QPRE."""
    pre = Float32(QPRE)
    xs = []
    for j in range(0, 32, 2):
        ps = cute.arch.mul_packed_f32x2((x[j], x[j + 1]), (pre, pre))
        xs += [ps[0], ps[1]]
    return xs, am0 * pre, am1 * pre


def _centered(x, addr, live):
    """Return the 32 values x minus the 32 FP32 values at shared address addr on live rows (unchanged on tail/padded
    rows), and the absmax of each 16-value half. Caller keeps the enclosing branch warp-uniform for tcgen05.st."""
    zero = Float32(0.0)
    xs = []
    for j in range(0, 32, 4):
        c = load_vector(sptr(Float32, addr + j * 4, 16), 4)
        xs += [x[j + e] - Float32(cutlass.select_(live, c[e], zero)) for e in range(4)]
    return xs, absmax(xs[0:16]), absmax(xs[16:32])


@cute.jit
def _math_warps_mxf8(st, codes, scales):
    """Math warps (0-15) for MXFP8 QK: quantize rotated head channels to 32-element MXFP8 blocks, write residual dq
    to TMEM for the projections, and store E4M3 codes and atom-0 UE8M0 scale bytes directly."""
    lq = st.warp & 3
    row_half = (st.warp >> 2) & 1
    n_pair = st.warp >> 3
    row_lane = row_half * 16 + (st.lane & 15)
    row = lq * 32 + row_lane
    cq = n_pair * 2 + (st.lane >> 4)
    tl = (lq * 32 + row_half * 16) << 16
    sf_byte_off = Int64(row_lane * 16 + lq * 4 + cq)
    kind, sblk, bh, h, b, nbk = _first_tile(st)
    rstride = Int64(st.H) * Int64(st.row_bytes)
    thr_off = Int64(row) * rstride
    for i in cutlass.range(st.n):
        s = i & 1
        mbar_wait_bounded(st.bars + 8 * (B_XRFULL + s), (i >> 1) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        xr = st.tm + tl + TM_XR + s * 128 + n_pair * 64
        x, am0, am1 = ld_tmem_16x32bx2_f32_x32_absmax_wait(xr, target.has_tmem_ld_red())
        if kind == 0:
            x, am0, am1 = _prescaled(x, am0, am1)
            st_tmem_16x32bx2_f32_x32_wait(xr, x)
        tok = sblk * 128 + row
        live = tok < _kind_len(st, kind)[0]
        if cutlass.const_expr(st.kv_lens is not None):
            live = live & _key_live(st, kind, tok, b)
        if cutlass.const_expr(st.lens is not None):
            live = live & (tok < valid_len(st.lens, b, st.SQ))
        if cutlass.const_expr(st.qk_smoothing):
            if kind == 1:
                slot = cute.arch.load(sptr(Int32, st.slot_base + (i & 7) * 4), Int32)
                x, am0, am1 = _centered(x, st.c_base + slot * 512 + cq * 128, live)
                st_tmem_16x32bx2_f32_x32_wait(xr, x)
        ue8m0, ws, dq = quant32_mxf8_dq_knownmax(x, am0, am1)
        mbar_wait_bounded(st.bars + 8 * B_AEMPTY, (i + 1) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        st_tmem_16x32bx2_f32_x32_wait(st.tm + tl + TM_DQ + n_pair * 64, dq)
        tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
        _warp_arrive(st, B_AFULL)
        code_base, scale_base, row0 = _tile_outputs(st, codes, scales, rstride, kind, sblk, b, h)
        if tok < _kind_len(st, kind)[0]:
            dst = code_base + row0 + thr_off + Int64(cq * 32)
            store_vector(gptr(Uint32, dst, 16), (ws[0], ws[1], ws[2], ws[3]))
            store_vector(gptr(Uint32, dst + Int64(16), 16), (ws[4], ws[5], ws[6], ws[7]))
        sc_u8 = Uint32(cutlass.select_(live, ue8m0.to(Uint32), Uint32(0))).to(Uint8)
        sf_dst = scale_base + _mxf8_scale_tile(st, kind, bh, sblk) + sf_byte_off
        cute.arch.store(gptr(Uint8, sf_dst), sc_u8)
        kind, sblk, bh, h, b, nbk = _next_tile(st, kind, sblk, bh, h, b, nbk)


@cute.jit
def _math_warps(st, codes, scales, gmax):
    """Math warps (0-15): quantize the rotated tiles to NVFP4 and write the residual for the projections.

    * A thread takes 32 channels of a token of the rotated tile, quantizes them to NVFP4 in two 16-channel blocks,
      writes the quantization residual to the A columns of the projections and stores the codes and the block scales;
      the maxima of the scales go to gmax. codes, scales, gmax: as in _compensation_warps.
    * A tile waits XRFULL of its rotated buffer, and AEMPTY (the projections of the tile before are done) before the
      residual is overwritten; the warp arrives on AFULL once its residual and a Q tile's prescaled values are in TMEM.
    """
    lq = st.warp & 3
    row_half = (st.warp >> 2) & 1
    n_pair = st.warp >> 3
    # 16x32bx2 TMEM shape: lanes 0..15 and 16..31 read the same 16 rows at two column bases, so a thread keeps
    # contiguous 16-channel blocks and code stores. row_half: the first or second 16 rows of the warp's 32 TMEM lanes.
    row_lane = row_half * 16 + (st.lane & 15)
    row = lq * 32 + row_lane
    cq = n_pair * 2 + (st.lane >> 4)
    tl = (lq * 32 + row_half * 16) << 16
    mq0 = Float32(0.0)
    mk0 = Float32(0.0)
    kind, sblk, bh, h, b, nbk = _first_tile(st)
    rstride = Int64(st.H) * Int64(128)
    thr_off = Int64(row) * rstride
    for i in cutlass.range(st.n):
        s = i & 1
        mbar_wait_bounded(st.bars + 8 * (B_XRFULL + s), (i >> 1) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        xr = st.tm + tl + TM_XR + s * 128 + n_pair * 64
        x, am0, am1 = ld_tmem_16x32bx2_f32_x32_absmax_wait(xr, target.has_tmem_ld_red())
        # Q tiles carry the score prescale: the rotated values are scaled before the quantization, and the scaled tile
        # goes back to TMEM, where the compensation MMAs read it (the AFULL arrive below orders the store before them)
        if kind == 0:
            x, am0, am1 = _prescaled(x, am0, am1)
            st_tmem_16x32bx2_f32_x32_wait(xr, x)
        tok = sblk * 128 + row
        if cutlass.const_expr(st.kv_lens is not None):
            key_live = _key_live(st, kind, tok, b)
        if cutlass.const_expr(st.qk_smoothing):
            if kind == 1:
                if cutlass.const_expr(st.kv_lens is not None):
                    live_row = key_live
                else:
                    live_row = tok < st.SK
                if cutlass.const_expr(st.lens is not None):
                    live_row = live_row & (tok < valid_len(st.lens, b, st.SQ))
                slot = cute.arch.load(sptr(Int32, st.slot_base + (i & 7) * 4), Int32)
                x, am0, am1 = _centered(x, st.c_base + slot * 512 + cq * 128, live_row)
                st_tmem_16x32bx2_f32_x32_wait(xr, x)
        sc0, w0, w1, dq0 = quant16_dq_knownmax(x[0:16], am0)
        sc1, w2, w3, dq1 = quant16_dq_knownmax(x[16:32], am1)
        mbar_wait_bounded(st.bars + 8 * B_AEMPTY, (i + 1) & 1)
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
        st_tmem_16x32bx2_f32_x32_wait(st.tm + tl + TM_DQ + n_pair * 64, dq0 + dq1)
        tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
        _warp_arrive(st, B_AFULL)
        if cutlass.const_expr(st.lens is not None or st.kv_lens is not None):
            # a token past the valid prefix of its batch element: zero block scales, outside the maxima
            if cutlass.const_expr(st.lens is not None):
                live = tok < valid_len(st.lens, b, st.SQ)
            else:
                live = key_live
            sc0 = Float32(cutlass.select_(live, sc0, Float32(0.0)))
            sc1 = Float32(cutlass.select_(live, sc1, Float32(0.0)))
        code_base, scale_base, row0 = _tile_outputs(st, codes, scales, rstride, kind, sblk, b, h)
        if tok < _kind_len(st, kind)[0]:
            store_vector(
                gptr(Uint32, code_base + row0 + thr_off + Int64(cq * 16), 16), (w0, w1, w2, w3)
            )
        # provisional scales, write-coalesced tile layout (the Q/K scale encoding permutes them)
        soff = _scale_tile(st, kind, bh, sblk) + Int64(((cq * 4 + lq) * 32 + row_lane) * 2)
        cute.arch.store(
            gptr(Uint32, scale_base + Int64(soff * 2)),
            sc0.to(BFloat16).bitcast(Uint16).to(Uint32)
            | (sc1.to(BFloat16).bitcast(Uint16).to(Uint32) << Uint32(16)),
        )
        m01 = cute.arch.fmax(sc0, sc1)
        if kind == 1:
            mk0 = cute.arch.fmax(mk0, m01)
        else:
            mq0 = cute.arch.fmax(mq0, m01)
        kind, sblk, bh, h, b, nbk = _next_tile(st, kind, sblk, bh, h, b, nbk)
    _reduce_maxima(st, gmax, ((GMAX_Q, mq0), (GMAX_K, mk0)))


# ------------------------------------------------------------------------------------------------ kernel
@cute.jit
def _qk_body(
    tiled_mma,
    tma_q,
    tma_k,
    hadamard,
    ut_addrs,
    q4,
    k4,
    q_sfv,
    k_sfv,
    gmax,
    SQ,
    SK,
    H,
    NB,
    NBK,
    ntiles,
    page_table,
    PAGE_SIZE,
    RANK,
    lens,
    HEAD_GROUPS,
    QK_DTYPE="nvfp4",
    smoothing=None,
):
    """Run the Q'/K' pass of the CTA's share of the ntiles tiles: the setup, the role of the thread's warp, the release.

    * RANK: (r_q, r_k), the channels of the two compensation terms. ut_addrs: the global address of the basis U^T
      [B, H, directions, 128] of both terms, directions = eig_directions(RANK), or of two of them: the basis of the
      Q-residual term and that of the K-residual term.
    * lens: None or addresses of valid lengths (constants.Lens). Invalid tokens of the final
      live tile have zero scales and stay out of the maxima. With seq lengths the CTAs share
      the live tiles (_live_tiles). Other lengths (kv_lens) bound each token (_key_live).
      With lengths of k the CTAs share the q tiles and live k tiles (_live_k_tiles).
    * HEAD_GROUPS: the Q heads per head of k (_load_warp).
    * smoothing: None, or (records, rotation_t) for fused Q/K smoothing.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, group, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32
    kv_lens = None
    if cutlass.const_expr(lens is not None and lens.seq is None):
        lens, kv_lens = None, lens
    elif cutlass.const_expr(lens is not None):
        lens = lens.seq
    k_lens = None if kv_lens is None else kv_lens.kv

    smem = utils.SmemAllocator()
    # The layout sets the projection footprint. CuTe emits an exclusive allocation on SM107 above 512 columns.
    d_layout = _d_layout(RANK, cute.arch.get_max_tmem_alloc_cols(target.arch_name()))
    tmem_columns = max(512, TM_D + _d_columns(RANK, d_layout))
    tmem_arch = target.arch_name() if tmem_columns > 512 else "sm_100"
    nbars = QK_RING_NBARS if d_layout == "ring" else QK_NBARS
    qk_smoothing = smoothing is not None
    bars_p = smem.allocate_array(Int64, nbars, byte_alignment=8)
    hold_p = smem.allocate_array(Int32, 4, byte_alignment=16)
    c_base = Int32(0)
    slot_base = Int32(0)
    if cutlass.const_expr(qk_smoothing):
        sC = smem.allocate_array(Float32, 2 * HEAD_DIM, byte_alignment=16)
        sSlot = smem.allocate_array(Int32, 8, byte_alignment=4)
        c_base = Int32(sC.toint())
        slot_base = Int32(sSlot.toint())
    sX = smem.allocate_tensor(
        BFloat16, tma_q.smem_layout.outer, byte_alignment=1024, swizzle=tma_q.smem_layout.inner
    )
    sHT = smem.allocate_array(Uint8, 32768, byte_alignment=1024)
    # The U operand has urows rows of 128 FP32 per stage. The projection buffers start at TM_D.
    comp = RANK[0] + RANK[1]
    urows, u_row_q, u_row_k, u_source = _u_rows(RANK, len(ut_addrs) == 2)
    ustage = urows * 512
    u_two_stage_rows = 32 if qk_smoothing else U_TWO_STAGE_ROWS
    u_stages = 2 if urows <= u_two_stage_rows else 1
    # BF16 block scales of a tile in the write-coalesced layout (NVFP4), or final 512B UE8M0 scale atoms (MXFP8)
    mxf8_k = target.mxfp8_mma_k()
    channels = qk_channels(RANK, QK_DTYPE, mxfp8_k=mxf8_k)
    row_bytes = qk_row_bytes(channels, QK_DTYPE)
    sfv_tile = 0 if QK_DTYPE == "mxfp8" else sfv_tile_bytes(channels) // 2
    mxf8_sf_bytes = 512 * qk_scale_atoms(channels, QK_DTYPE) if QK_DTYPE == "mxfp8" else 0
    comp_blocks = (channels - HEAD_DIM) // QK_BLOCK
    bars = Int32(bars_p.toint())
    hold = Int32(hold_p.toint())
    x_base = Int32(sX.iterator.toint())
    ht_base = Int32(sHT.toint())
    u_base = Int32(0)
    if cutlass.const_expr(urows > 0):
        sU = smem.allocate_array(Uint8, u_stages * ustage, byte_alignment=1024)
        u_base = Int32(sU.toint())
    hk_base = ht_base
    if cutlass.const_expr(qk_smoothing):
        sHK = smem.allocate_array(Uint8, 32768, byte_alignment=1024)
        hk_base = Int32(sHK.toint())

    # the tiles of this CTA: n tiles from t0
    nb2 = NB + NBK
    grouped = len(gmax.shape) == 2
    total = nb2 if grouped else ntiles
    t0 = (bidx * total) // gdim
    n_all = ((bidx + 1) * total) // gdim - t0
    n = n_all
    if cutlass.const_expr(grouped):
        t0 = t0 + group * nb2

    if tidx == 0:
        _init_barriers(bars, d_layout == "ring")
    if warp == 0:
        cute.arch.alloc_tmem(tmem_columns, sptr(Uint32, hold), arch=tmem_arch)
        cute.arch.relinquish_tmem_alloc_permit()
    if cutlass.const_expr(not qk_smoothing):
        _stage_hadamard(hadamard, tidx, ht_base)
    # the barriers, the TMEM address and the Hadamard operand are set for every thread after this barrier
    cute.arch.fence_proxy("async.shared", space="cta")
    tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_threads()
    tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
    tm = Int32(cute.arch.load(sptr(Uint32, hold), Uint32))

    thr_mma = tiled_mma.get_slice(0)
    first, batch = None, None
    if cutlass.const_expr(grouped and (lens is not None or k_lens is not None)):
        # A grid row owns one (batch, KV head), so its CTA reductions never mix scales.
        # Distribute only this row's live tiles, leaving the full range to _zero_scales.
        batch = ntiles // (nb2 * H)
        b = group // H
        h = group - b * H
        if cutlass.const_expr(lens is not None):
            live = 2 * _uniform_blocks(lens, b, SQ)
            start = (bidx * live) // gdim
            first = (start & 1, start >> 1, group, h, b)
        else:
            nbk = _uniform_blocks(k_lens, b, SK)
            live = NB + nbk
            start = (bidx * live) // gdim
            kind, sblk = _pair_at(start, NB, nbk)
            first = (kind, sblk, group, h, b, nbk)
        n = ((bidx + 1) * live) // gdim - start
    elif cutlass.const_expr(lens is not None):
        batch = ntiles // (nb2 * H)
        n, first = _live_tiles(lens, SQ, H, batch, bidx, gdim)
    elif cutlass.const_expr(k_lens is not None):
        batch = ntiles // (nb2 * H)
        n, first = _live_k_tiles(k_lens, SK, NB, H, batch, bidx, gdim)
    st = State(
        warp=warp,
        lane=lane,
        # shared memory: the mbarrier array (address, and pointer for the TMA copies), the X ring (tensor and
        # address), the Hadamard operand and the U operand stages; the TMEM base
        bars=bars,
        bars_p=bars_p,
        sX=sX,
        x_base=x_base,
        ht_base=ht_base,
        u_base=u_base,
        tm=tm,
        # the tiles of the CTA and the shape of the problem
        t0=t0,
        n=n,
        nb2=nb2,
        SQ=SQ,
        SK=SK,
        H=H,
        NB=NB,
        NBK=NBK,
        # with lengths: n counts the live tiles of the CTA from the tile `first`, n_all counts all tiles of the
        # CTA and B is the batch size
        lens=lens,
        kv_lens=kv_lens,
        k_lens=k_lens,
        first=first,
        n_all=n_all,
        B=batch,
        page_table=page_table,
        page_size=PAGE_SIZE,
        # fused Q/K smoothing state
        qk_smoothing=qk_smoothing,
        records=smoothing[0] if smoothing is not None else None,
        had_t=smoothing[1] if smoothing is not None else None,
        hk_base=hk_base,
        c_base=c_base,
        slot_base=slot_base,
        # trace-time constants
        RANK=RANK,
        HEAD_GROUPS=HEAD_GROUPS,
        QK_DTYPE=QK_DTYPE,
        channels=channels,
        row_bytes=row_bytes,
        mxf8_sf_bytes=mxf8_sf_bytes,
        comp=comp,
        comp_blocks=comp_blocks,
        directions=eig_directions(RANK),
        urows=urows,
        u_row_q=u_row_q,
        u_row_k=u_row_k,
        u_source=u_source,
        ustage=ustage,
        u_stages=u_stages,
        d_layout=d_layout,
        sfv_tile=sfv_tile,
        # the TMA of q and k and the MMA slice that partitions their tiles
        tma_q=tma_q,
        tma_k=tma_k,
        thr_mma=thr_mma,
    )
    # One role per warp; the global addresses a role reads or writes are read from the tensors in its branch.
    if warp == 16:
        _load_warp(
            st,
            ut_addrs,
            (Int64(q_sfv.iterator.toint()), Int64(k_sfv.iterator.toint())),
        )
    elif warp == 17:
        _mma_warp(st)
    elif warp >= 18:
        if cutlass.const_expr(QK_DTYPE == "mxfp8"):
            _compensation_warps_mxf8(
                st,
                codes=(Int64(q4.iterator.toint()), Int64(k4.iterator.toint())),
                scales=(Int64(q_sfv.iterator.toint()), Int64(k_sfv.iterator.toint())),
            )
        else:
            _compensation_warps(
                st,
                codes=(Int64(q4.iterator.toint()), Int64(k4.iterator.toint())),
                scales=(Int64(q_sfv.iterator.toint()), Int64(k_sfv.iterator.toint())),
                gmax=gmax_addr(gmax, group),
            )
    else:
        if cutlass.const_expr(QK_DTYPE == "mxfp8"):
            _math_warps_mxf8(
                st,
                codes=(Int64(q4.iterator.toint()), Int64(k4.iterator.toint())),
                scales=(Int64(q_sfv.iterator.toint()), Int64(k_sfv.iterator.toint())),
            )
        else:
            _math_warps(
                st,
                codes=(Int64(q4.iterator.toint()), Int64(k4.iterator.toint())),
                scales=(Int64(q_sfv.iterator.toint()), Int64(k_sfv.iterator.toint())),
                gmax=gmax_addr(gmax, group),
            )
    # every role has finished its n tiles: warp 0 releases the TMEM columns
    tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_threads()
    tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)
    if warp == 0:
        cute.arch.dealloc_tmem(
            cute.make_ptr(Float32, tm, cute.AddressSpace.tmem, assumed_align=16),
            tmem_columns,
            arch=tmem_arch,
        )


@cute.jit
def _live_tiles(lens, SQ, H, batch, bidx, gdim):
    """With lengths: return (the number of live tiles of CTA bidx of gdim, its first one as the tile iterator). The
    live tiles, in the order of all tiles, are the q and k tiles of the blocks that hold a valid token, in every head
    of their batch element; the CTAs take contiguous ranges of them of the same size."""
    total = Int32(0)
    for b in cutlass.range(batch):
        total = total + H * 2 * _blocks(lens, b, SQ)
    l0 = (bidx * total) // gdim
    n = ((bidx + 1) * total) // gdim - l0
    # the batch element that holds live tile l0, and the live tiles before it
    b = Int32(0)
    before = Int32(0)
    per_head = 2 * _blocks(lens, cutlass.min(b, batch - 1), SQ)
    while (b < batch) & (l0 >= before + H * per_head):
        before = before + H * per_head
        b = b + 1
        per_head = 2 * _blocks(lens, cutlass.min(b, batch - 1), SQ)
    local = l0 - before
    h = local // cutlass.max(per_head, Int32(1))
    rem = local - h * per_head
    return n, (rem & 1, rem >> 1, b * H + h, h, b)


@cute.jit
def _live_k_tiles(k_lens, SK, NB, H, batch, bidx, gdim):
    """With lengths of k: _live_tiles over the q tiles of every block and the k tiles of the blocks below the valid
    keys of each batch element."""
    total = Int32(0)
    for b in cutlass.range(batch):
        total = total + H * (NB + _uniform_blocks(k_lens, b, SK))
    l0 = (bidx * total) // gdim
    n = ((bidx + 1) * total) // gdim - l0
    # the batch element that holds live tile l0, and the live tiles before it
    b = Int32(0)
    before = Int32(0)
    nbk = _uniform_blocks(k_lens, b, SK)
    while (b < batch) & (l0 >= before + H * (NB + nbk)):
        before = before + H * (NB + nbk)
        b = b + 1
        nbk = _uniform_blocks(k_lens, cutlass.min(b, batch - 1), SK)
    local = l0 - before
    h = local // (NB + nbk)
    kind, sblk = _pair_at(local - h * (NB + nbk), NB, nbk)
    return n, (kind, sblk, b * H + h, h, b, nbk)


@cute.kernel
def qk_kernel(
    tiled_mma: cute.TiledMma,
    tma_q: cpasync.TmaInfo,
    tma_k: cpasync.TmaInfo,
    hadamard: cute.Tensor,
    ut_q: cute.Tensor,
    ut_k: Int64,
    q4: cute.Tensor,
    k4: cute.Tensor,
    q_sfv: cute.Tensor,
    k_sfv: cute.Tensor,
    gmax: cute.Tensor,
    SQ: Int32,
    SK: Int32,
    H: Int32,
    NB: Int32,
    NBK: Int32,
    ntiles: Int32,
    lens,
    page_table: Int64,
    PAGE_SIZE: cutlass.Constexpr,
    RANK: cutlass.Constexpr,
    LENS: cutlass.Constexpr,
    SEPARATE: cutlass.Constexpr,
    HEAD_GROUPS: cutlass.Constexpr,
    QK_DTYPE: cutlass.Constexpr = "nvfp4",
):
    """Run the Q'/K' pass (_qk_body) of RANK = (r_q, r_k) and QK_DTYPE ("nvfp4" or "mxfp8"). HEAD_GROUPS: the Q heads
    per head of k (_load_warp). With LENS, lens holds the addresses of the valid lengths (constants.Lens)."""
    _qk_body(
        tiled_mma,
        tma_q,
        tma_k,
        hadamard,
        (Int64(ut_q.iterator.toint()), ut_k) if SEPARATE else (Int64(ut_q.iterator.toint()),),
        q4,
        k4,
        q_sfv,
        k_sfv,
        gmax,
        SQ,
        SK,
        H,
        NB,
        NBK,
        ntiles,
        page_table,
        PAGE_SIZE,
        RANK,
        lens if LENS else None,
        HEAD_GROUPS,
        QK_DTYPE,
    )


@cute.kernel
def qk_smooth_kernel(
    tiled_mma: cute.TiledMma,
    tma_q: cpasync.TmaInfo,
    tma_k: cpasync.TmaInfo,
    hadamard: cute.Tensor,
    ut_q: cute.Tensor,
    ut_k: Int64,
    q4: cute.Tensor,
    k4: cute.Tensor,
    q_sfv: cute.Tensor,
    k_sfv: cute.Tensor,
    gmax: cute.Tensor,
    SQ: Int32,
    SK: Int32,
    H: Int32,
    NB: Int32,
    NBK: Int32,
    ntiles: Int32,
    lens,
    page_table: Int64,
    PAGE_SIZE: cutlass.Constexpr,
    records: Int64,
    rotation_t: Int64,
    RANK: cutlass.Constexpr,
    LENS: cutlass.Constexpr,
    SEPARATE: cutlass.Constexpr,
    HEAD_GROUPS: cutlass.Constexpr,
    QK_DTYPE: cutlass.Constexpr = "nvfp4",
):
    """Run the Q'/K' pass (_qk_body) with fused Q/K smoothing from `records` and `rotation_t`."""
    _qk_body(
        tiled_mma,
        tma_q,
        tma_k,
        hadamard,
        (Int64(ut_q.iterator.toint()), ut_k) if SEPARATE else (Int64(ut_q.iterator.toint()),),
        q4,
        k4,
        q_sfv,
        k_sfv,
        gmax,
        SQ,
        SK,
        H,
        NB,
        NBK,
        ntiles,
        page_table,
        PAGE_SIZE,
        RANK,
        lens if LENS else None,
        HEAD_GROUPS,
        QK_DTYPE,
        (records, rotation_t),
    )
