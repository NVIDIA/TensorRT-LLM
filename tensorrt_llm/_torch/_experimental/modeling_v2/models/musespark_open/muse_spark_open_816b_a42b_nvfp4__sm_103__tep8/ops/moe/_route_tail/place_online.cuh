// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// place_online: the online replicas' placement (steps 2-5), one warp-level device function shared by the online
// replicas' placement kernel (ops/moe/_online_replicas/online_replicas.cu, assignKernel) and the fused route tail
// (route_tail_cuda PLACE_MODE 1, which takes this file as an NVRTC header). Plain CUDA: no torch or host headers.
// The specification is ops/moe/online_replica_assign.py::reference.
//
// Run by one full warp (one warp of a block at a time: the scratch is static shared memory). Lane l holds experts
// l + 32 q (block q, local index l):
//   cnt[q]    the step's slots of expert l + 32 q (> 0: present);
//   table     the layer's table, int32 [256] (global or shared): -1 or (holder << 8) | slot, at most one replica per
//             expert, holder != owner;
//   rank, window   this rank and its stack window 32 + R (R <= 32);
//   loc[q]    out: the expert's id in this rank's stack [own 32 | R replica slots] (own e -> e - 32 rank, replica
//             slot k -> 32 + k) when this rank runs it, else window + e % (256 - window);
//   st_load   out (lanes 0..7, each its own address): block `lane`'s present experts (every expert on its owner);
//   st_after  out (lanes 0..7, each its own address): the experts placed on rank `lane`;
//   split, member  EP16 dealing (TEP8 1 / 0; split a power of two): the experts placed on rank are dealt in id
//             order, the k-th to member k mod split;
//   dest      optional out, int16 [256] (shared): every expert's placed rank (-1: not present).
// Returns (T* << 8) | augmenting paths on every lane (T* = the Hall bound = the busiest placed load).
//
// The steps (integer functions of the present set and the table, so every rank derives the same placement):
//  2. start: owner-only experts on their owner; in round r every owner's r-th two-holder expert (id order) goes to its
//     holder when the holder's load at the round's start is below the owner's, else stays;
//  3. repair: T from ceil(D / 8); while a rank is above T, push the bottleneck along a shortest path of the 8-rank
//     residual graph (edge g -> h while flow[g][h] > 0) from the ranks above T (a node's predecessor is the
//     lowest-index frontier node reaching it, the target the lowest-index rank below T of the first level reaching
//     one); no path: T += 1. The first T reached is T*;
//  4. which experts of a pair move: of the owner's experts replicated on h, the lowest-id flow[owner][h] stay;
//  5. EP16 dealing.
#pragma once

__device__ __forceinline__ int place_online(int const cnt[8], int const* __restrict__ table, int rank, int window,
    int loc[8], int* st_load, int* st_after, int split = 1, int member = 0, short* dest = nullptr)
{
    __shared__ int po_holder[256];
    __shared__ unsigned po_dmask[8][8]; // [owner][holder]: present experts of owner's block replicated on holder
    __shared__ __align__(16) int po_flow[64];
    __shared__ unsigned po_moved[8];
    __shared__ int po_ld[8], po_fixed[8], po_two[8];
    int const lane = threadIdx.x & 31;
    int holder[8], slot[8];
    bool present[8], two[8];
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        int const e = 32 * q + lane;
        int const entry = table[e];
        int h = entry < 0 ? -1 : ((entry >> 8) & 0xff);
        if (h == q || h >= 8)
            h = -1;
        holder[q] = h;
        slot[q] = entry & 0xff;
        po_holder[e] = h;
        present[q] = cnt[q] > 0;
        two[q] = present[q] && h >= 0;
    }
    // dmask[q][h] from the two-holder mask and the holder's three bits (lane h < 8 writes its own column)
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        unsigned const single = __ballot_sync(0xffffffffu, present[q] && !two[q]);
        unsigned const twoMask = __ballot_sync(0xffffffffu, two[q]);
        unsigned const b0 = __ballot_sync(0xffffffffu, two[q] && (holder[q] & 1));
        unsigned const b1 = __ballot_sync(0xffffffffu, two[q] && (holder[q] & 2));
        unsigned const b2 = __ballot_sync(0xffffffffu, two[q] && (holder[q] & 4));
        if (lane < 8)
        {
            po_dmask[q][lane] = twoMask & ((lane & 1) ? b0 : ~b0) & ((lane & 2) ? b1 : ~b1) & ((lane & 4) ? b2 : ~b2);
        }
        if (lane == 0)
        {
            po_fixed[q] = __popc(single);
            po_two[q] = __popc(twoMask);
        }
    }
    __syncwarp();
    // the start, in rounds (lane g < 8 is owner g); loads in registers, a round's placements in one warp sum
    {
        unsigned bits = 0u, moved = 0u;
        int load = 0;
        if (lane < 8)
        {
            load = po_fixed[lane];
#pragma unroll
            for (int h = 0; h < 8; ++h)
                bits |= po_dmask[lane][h];
        }
        while (__any_sync(0xffffffffu, bits != 0u))
        {
            bool const has = bits != 0u;
            int i = 0, h = 0;
            if (has)
            {
                i = __ffs(bits) - 1;
                bits &= bits - 1u;
                h = po_holder[lane * 32 + i];
            }
            int const holderLoad = __shfl_sync(0xffffffffu, load, h);
            unsigned add = 0u;
            if (has)
            {
                bool const move = holderLoad < load;
                moved |= static_cast<unsigned>(move) << i;
                add = 1u << (4 * (move ? h : lane));
            }
            unsigned const sum = __reduce_add_sync(0xffffffffu, add);
            load += lane < 8 ? static_cast<int>((sum >> (4 * lane)) & 0xfu) : 0;
        }
        if (lane < 8)
        {
            po_moved[lane] = moved;
            po_ld[lane] = load;
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            int const idx = lane + 32 * k;
            int const g = idx >> 3, h = idx & 7;
            po_flow[idx] = __popc(po_dmask[g][h] & ~po_moved[g]) + __popc(po_dmask[h][g] & po_moved[h]);
        }
        __syncwarp();
    }
    // T* and the repair (lane 0)
    int result = 0;
    if (lane == 0)
    {
        unsigned long long packed = 0ull;
        int d = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g)
        {
            packed |= static_cast<unsigned long long>(po_ld[g]) << (8 * g);
            d += po_two[g] + po_fixed[g];
        }
        int t = (d + 7) / 8;
        unsigned long long adj = 0ull;
#pragma unroll
        for (int k = 0; k < 64; ++k)
            adj |= static_cast<unsigned long long>(po_flow[k] > 0) << k;
        int n = 0;
        while (n < 64)
        {
            unsigned over = 0u, under = 0u;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                int const l = static_cast<int>((packed >> (8 * g)) & 0xffull);
                over |= static_cast<unsigned>(l > t) << g;
                under |= static_cast<unsigned>(l < t) << g;
            }
            if (over == 0u)
                break;
            unsigned seen = over, frontier = over, prev = 0xffffffffu;
            int found = -1;
            for (int level = 0; level < 8 && frontier != 0u && found < 0; ++level)
            {
                unsigned next = 0u;
#pragma unroll
                for (int g = 0; g < 8; ++g)
                {
                    if ((frontier >> g) & 1u)
                    {
                        unsigned nb = static_cast<unsigned>((adj >> (8 * g)) & 0xffull) & ~seen & ~next;
                        next |= nb;
                        while (nb != 0u)
                        {
                            int const h = __ffs(nb) - 1;
                            nb &= nb - 1u;
                            prev = (prev & ~(0xfu << (4 * h))) | (static_cast<unsigned>(g) << (4 * h));
                        }
                    }
                }
                seen |= next;
                unsigned const hit = next & under;
                if (hit != 0u)
                    found = __ffs(hit) - 1;
                frontier = next;
            }
            if (found < 0)
            {
                ++t;
                continue;
            }
            int dd = t - static_cast<int>((packed >> (8 * found)) & 0xffull);
            int c = found;
            for (int p = (prev >> (4 * c)) & 0xf; p != 0xf; p = (prev >> (4 * c)) & 0xf)
            {
                int const f = po_flow[p * 8 + c];
                dd = f < dd ? f : dd;
                c = p;
            }
            int const source = c;
            int const excess = static_cast<int>((packed >> (8 * source)) & 0xffull) - t;
            dd = excess < dd ? excess : dd;
            c = found;
            for (int p = (prev >> (4 * c)) & 0xf; p != 0xf; p = (prev >> (4 * c)) & 0xf)
            {
                int const fw = po_flow[p * 8 + c] - dd;
                po_flow[p * 8 + c] = fw;
                po_flow[c * 8 + p] += dd;
                if (fw == 0)
                    adj &= ~(1ull << (p * 8 + c));
                adj |= 1ull << (c * 8 + p);
                c = p;
            }
            packed -= static_cast<unsigned long long>(dd) << (8 * source);
            packed += static_cast<unsigned long long>(dd) << (8 * found);
            ++n;
        }
        result = (t << 8) | n;
    }
    __syncwarp();
    // which experts of a pair move: of the owner's experts replicated on h, the first flow[owner][h] by id stay; then
    // this rank's experts in its stack id space (EP16: dealt in id order)
    // (branch-free and in three passes, so the shared loads of the eight blocks overlap)
    unsigned const below = (1u << lane) - 1u;
    int dq[8];
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        int const hq = holder[q] < 0 ? 0 : holder[q];
        unsigned const mine = po_dmask[q][hq];
        int const fl = po_flow[q * 8 + hq];
        int const pair = __popc(mine & below) < fl ? q : holder[q];
        dq[q] = !present[q] ? -1 : (two[q] ? pair : q);
    }
    unsigned sumLo = 0u, sumHi = 0u; // placed per rank, 8 bits each (a rank places at most 64): ranks 0..3, 4..7
    unsigned hm[8];
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        int const d = dq[q];
        unsigned const bit = 1u << (8 * (d & 3));
        sumLo += (d >= 0 && d < 4) ? bit : 0u;
        sumHi += d >= 4 ? bit : 0u;
        if (dest != nullptr)
            dest[32 * q + lane] = static_cast<short>(d);
        hm[q] = __ballot_sync(0xffffffffu, d == rank);
    }
    int before = 0;
    int const other = 256 - window; // e % other == (e < other ? e : e - other): e < 256 < 2 other
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        int const e = 32 * q + lane;
        int const k = before + __popc(hm[q] & below);
        before += __popc(hm[q]);
        // EP16: the k-th of this rank's experts to member k mod split (split a power of two)
        bool const runs = dq[q] == rank && (split <= 1 || (k & (split - 1)) == member);
        int const here = q == rank ? lane : 32 + slot[q];
        loc[q] = runs ? here : window + (e < other ? e : e - other);
    }
    sumLo = __reduce_add_sync(0xffffffffu, sumLo);
    sumHi = __reduce_add_sync(0xffffffffu, sumHi);
    if (lane < 8)
    {
        *st_load = po_fixed[lane] + po_two[lane];
        *st_after = static_cast<int>(((lane < 4 ? sumLo : sumHi) >> (8 * (lane & 3))) & 0xffu);
    }
    return __shfl_sync(0xffffffffu, result, 0);
}
