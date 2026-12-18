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
"""Encode launch of the sm_120 preparation: the Q/K group scales from the group maxima of the Q'/K' pass, the
score-scale floor (2^msl, by growing the Q group scales), score_scale, and the UE4M3 Q'/K' block scales from the
provisional BF16 scales. The groups: the head channels, the Q-residual term and the K-residual term, whose blocks
follow each other in the last scale atom (rank: the channels of the two terms; the blocks behind them hold zero
scales)."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from ...common.expmath import e4m3x4, f2u, pow2_ceil_448, u2f, warp_max
from ...common.mem import gptr, load_vector, sptr, store_vector
from .basis import bf16_f32
from .kv import live_key_tiles
from .qk_pass import TILE_SCALES

ENCODE_THREADS = 256
TILE_CHUNKS = TILE_SCALES // 8  # 8-scale chunks of a key tile


@cute.kernel
def encode_kernel(
    prov_p: Int64,
    gmax_p: Int64,
    qsf_p: Int64,
    ksf_p: Int64,
    score_scale_p: Int64,
    B: Int32,
    H: Int32,
    T: Int32,
    TK: Int32,
    nqk_cta: Int32,
    msl: Int32,
    ncta: Int32,
    *,
    tile_pitch: cutlass.Constexpr = None,
    rank: cutlass.Constexpr,
    grouped: cutlass.Constexpr = False,
    k_lens=None,
):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, 64, byte_alignment=16)
    red = Int32(buf.toint())
    groups = B * H
    if cutlass.const_expr(grouped):
        ncta = ncta // groups
        group = cta // ncta
        cta = cta % ncta
        nqk_cta = nqk_cta // groups
        gmax_p = gmax_p + Int64(group * nqk_cta) * 32
        score_scale_p = score_scale_p + Int64(group) * 4
    # group maxima over the Q/K pass CTAs: 6 values
    gmv = cute.make_rmem_tensor((6,), Float32)
    gmv.fill(0.0)
    for i in cutlass.range(tid, nqk_cta, ENCODE_THREADS, unroll=1):
        for j in cutlass.range_constexpr(6):
            gmv[j] = cute.arch.fmax(
                gmv[j], u2f(cute.arch.load(gptr(Uint32, gmax_p + (Int64(i) * 8 + j) * 4), Uint32))
            )
    for j in cutlass.range_constexpr(6):
        mv = warp_max(gmv[j])
        if lane == 0:
            cute.arch.store(sptr(Float32, red + (warp * 6 + j) * 4), mv)
    cute.arch.sync_threads()
    for j in cutlass.range_constexpr(6):
        mv = Float32(0.0)
        for wi in cutlass.range_constexpr(ENCODE_THREADS // 32):
            mv = cute.arch.fmax(mv, cute.arch.load(sptr(Float32, red + (wi * 6 + j) * 4), Float32))
        gmv[j] = mv
    gq = [pow2_ceil_448(gmv[j]) for j in range(3)]
    gk = [pow2_ceil_448(gmv[3 + j]) for j in range(3)]
    prod = cute.arch.fmax(cute.arch.fmax(gq[0] * gk[0], gq[1] * gk[1]), gq[2] * gk[2])
    minp = u2f(Uint32((127 + 7 + msl) << 23))
    ep = Int32(f2u(prod) >> Uint32(23))
    em = Int32(f2u(minp) >> Uint32(23))
    raise_ = Int32(prod < minp)
    gap = em - ep
    up = u2f(Uint32((127 + ((gap + 1) >> 1)) << 23))
    upf = Float32(cutlass.select_(raise_ != 0, up, Float32(1.0)))
    gq = [x * upf for x in gq]
    prod = Float32(cutlass.select_(raise_ != 0, minp, prod))
    if cta == 0 and tid == 0:
        score_scale = prod * Float32(1.0 / 128.0)
        cute.arch.store(gptr(Float32, score_scale_p), score_scale)
    iq = [cute.math.rcp(x) for x in gq]
    ik = [x * cute.math.rcp(prod) for x in gq]
    # provisional BF16 scales -> UE4M3 bytes, 8 per thread-iteration (tile_pitch: the pitch of the K' tiles from ksf_p)
    span = Int32(1) if cutlass.const_expr(grouped) else groups
    q_chunks = span * T * TILE_CHUNKS
    live_k = live_key_tiles(k_lens, group // H, TK) if cutlass.const_expr(grouped) else TK
    nch = q_chunks + span * live_k * TILE_CHUNKS
    for i in cutlass.range(cta * ENCODE_THREADS + tid, nch, ncta * ENCODE_THREADS, unroll=1):
        side = Int32(i >= q_chunks)
        li = i - side * q_chunks
        src = i
        if cutlass.const_expr(grouped):
            # Return from local Q/K chunks to the side-major [B, H, tiles] layouts.
            li = li + group * Int32(cutlass.select_(side != 0, TK, T)) * TILE_CHUNKS
            src = li + side * groups * T * TILE_CHUNKS
        atom = (li % TILE_CHUNKS) >> 6
        w = load_vector(gptr(Uint32, prov_p + Int64(src) * 16, 16), 4)
        f = [Float32(0.0)] * 8
        for e in cutlass.range_constexpr(4):
            f[2 * e] = bf16_f32(w[e], 0)
            f[2 * e + 1] = bf16_f32(w[e], 1)
        d = [Float32(cutlass.select_(side != 0, ik[j], iq[j])) for j in range(3)]
        # the factor of each of the four blocks of a row: the head group, or in the last atom the term of the block
        term = [Float32(cutlass.select_(atom == 2, d[j], d[0])) for j in (1, 2)]
        db = [term[int(16 * blk >= rank[0])] for blk in range(4)]
        lo = e4m3x4(f[0] * db[0], f[1] * db[1], f[2] * db[2], f[3] * db[3])
        hi = e4m3x4(f[4] * db[0], f[5] * db[1], f[6] * db[2], f[7] * db[3])
        if side == 0:
            store_vector(gptr(Uint32, qsf_p + Int64(li) * 8, 8), (lo, hi))
        elif cutlass.const_expr(tile_pitch is None):
            store_vector(gptr(Uint32, ksf_p + Int64(li) * 8, 8), (lo, hi))
        else:
            ktile = ksf_p + Int64(li // TILE_CHUNKS) * tile_pitch
            store_vector(gptr(Uint32, ktile + (li % TILE_CHUNKS) * 8, 8), (lo, hi))
