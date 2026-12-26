# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): CUDA source appended to the packaged build_k2q_csr.cu, which has no persistent entry.
# ruff: noqa: E501  (CUDA source lines, kept as written)
"""Persistent, LPT-ordered k2q CSR build in one cooperative launch (`run_build_k2q_csr_lpt_persist`).

:func:`apply` inserts `CUDA_SOURCE` before the packaged `PYBIND11_MODULE` block and `PYBIND_DEF` inside it.

The launch replaces the build followed by `run_lpt_reorder`, in three phases split by grid barriers:

* A: per query tile, rank each edge within its (head, row) and count rows; ranks stay in registers.
* B: a few CTAs write `row_ptr` and each (head, row)'s item positions in LPT order without sorting (full items by
  (head, row), then partial items by a stable counting sort on q_count, descending); the rest compute tile prefixes.
* C: each CTA places its tile's edges, writes the work items and tails, and resets `row_counts` for the next call.

Outputs match the build and reorder pair bit for bit where the pair applies LPT order. Beyond the sort's SMEM budget
this entry still applies LPT order; issue order never changes the attention output.
"""

CUDA_SOURCE = r"""
// ===========================================================================
// The persistent k2q CSR build: run_build_k2q_csr_with_schedule + run_lpt_reorder's order in ONE cooperative launch
// (phase A: edge ranks and tile counts; grid barrier; phase B: row_ptr + the work-item positions in LPT order, tile
// prefix; grid barrier; phase C: q_idx / qsplit, the work items, the tails). No memset, no copy. See
// msa_ctx/k2q_persist.py of the MiniMax-M3.1 sm_103 DEP4 context ModelCore.
// ===========================================================================
namespace {

constexpr int kPersistWarps = 16;
constexpr int kPersistThreads = kPersistWarps * kWarpSize;
constexpr int kPersistMaxB = 64;

struct K2qPersistArgs {
    int const* q2k;
    int const* cu_q;
    int const* cu_k;
    int* row_ptr;
    int* q_idx;
    int* qsplit_idx;
    int* split_counts;
    int* sched;
    int* work_count;
    int* row_counts;      // [H, tr]: zero on entry, zero again on exit
    int* tile_counts;     // [G, H, tr]
    int* row_coords;      // [tr, 2]
    int* ent;             // [2, H * tr]: per (head, row), its first full item's and its partial item's position (-1: none)
    int* chunk;           // [K, 2 + H] each LPT chunk's row_count, full items, row_count per head | [K, T] its partials per q_count
    unsigned int* flags;  // [K]: chunk k published (zero between launches)
    unsigned int* bar;    // grid barrier word (its low 31 bits are zero between barriers)
    int H, B, S_Q, tr, mkv, T, n, G, QT, wph, qpw;
    int CR;               // rows per column-scan unit (a multiple of 32)
    int rbits, tbits;     // bits of a row index (tr - 1) and of a partial item's q_count (T - 1)
    int K;                // LPT chunks (the last K CTAs), at most 16
    int coal;             // phase C writes q_idx through SMEM (its slot buffers fit)
};

// Grid-wide barrier of a cooperative launch (the cooperative-groups scheme: the arrivals add up to 2^31, so the top
// bit flips once every CTA has arrived and the low bits return to zero).
__device__ __forceinline__ void k2q_persist_grid_sync(unsigned int* bar)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int const inc = blockIdx.x == 0 ? 0x80000000u - (gridDim.x - 1u) : 1u;
        __threadfence();
        unsigned int const old = atomicAdd(bar, inc);
        unsigned int cur;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(bar) : "memory");
        } while (((old ^ cur) & 0x80000000u) == 0u);
        __threadfence();
    }
    __syncthreads();
}

// row_map[b][level] of k2q_build_row_map_kernel (rb = rows per batch, in SMEM).
__device__ __forceinline__ int k2q_persist_row_of(int const* rb, int B, int b, int level)
{
    int rows_before = 0, active_before = 0;
    for (int bb = 0; bb < B; ++bb) {
        int const r = rb[bb];
        rows_before += r < level ? r : level;
        active_before += (bb < b && r > level) ? 1 : 0;
    }
    return rb[b] > level ? rows_before + active_before : -1;
}

__device__ __forceinline__ int k2q_persist_warp_incl(int x)
{
    int const lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int const y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += y;
    }
    return x;
}

// __match_any_sync(0xFFFFFFFF, valid ? key : -1 - lane) for 0 <= key < 2^nbits, from one ballot per key bit (the
// lanes whose key matches on every bit; an invalid lane is its own only peer).
__device__ __forceinline__ unsigned int k2q_persist_peers(int key, bool valid, int nbits)
{
    unsigned int m = __ballot_sync(0xFFFFFFFFu, valid);
    for (int b = 0; b < nbits; ++b) {
        int const bit = (key >> b) & 1;
        unsigned int const x = __ballot_sync(0xFFFFFFFFu, bit);
        m &= bit ? x : ~x;
    }
    return valid ? m : (1u << (threadIdx.x & 31));
}

__device__ __forceinline__ int k2q_persist_warp_sum(int x)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    return x;
}

// dst[i] = src[i] over [0, L) from L2, whole block, 8 loads in flight per thread (a plain loop waits one round trip
// per load).
__device__ __forceinline__ void k2q_persist_stage(int* dst, int const* src, int L)
{
    for (int i0 = threadIdx.x; i0 < L; i0 += 8 * kPersistThreads) {
        int v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int const i = i0 + k * kPersistThreads;
            v[k] = i < L ? __ldcg(&src[i]) : 0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int const i = i0 + k * kPersistThreads;
            if (i < L) dst[i] = v[k];
        }
    }
}

// In place over s[0, L): the exclusive prefix sum; returns the total. Whole block: warp w scans a contiguous range,
// 32 entries at a time (no bank conflicts).
__device__ int k2q_persist_prefix(int* s, int L, int* tmp)
{
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const ew = (L + kPersistWarps - 1) / kPersistWarps;
    int const e0 = min(warp * ew, L), e1 = min(e0 + ew, L);
    int sum = 0;
    for (int e = e0 + lane; e < e1; e += 32) sum += s[e];
    sum = k2q_persist_warp_sum(sum);
    if (lane == 0) tmp[warp] = sum;
    __syncthreads();
    int run = 0, total = 0;
    for (int w = 0; w < kPersistWarps; ++w) {
        int const x = tmp[w];
        run += w < warp ? x : 0;
        total += x;
    }
    for (int eb = e0; eb < e1; eb += 32) {
        int const e = eb + lane;
        int const x = e < e1 ? s[e] : 0;
        int const inc = k2q_persist_warp_incl(x);
        if (e < e1) s[e] = run + inc - x;
        run += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    __syncthreads();
    return total;
}

// In place over s[0, L): s[v] = base + sum of s[v'] for v' > v. Returns base + the sum of all. Whole block.
__device__ int k2q_persist_suffix(int* s, int L, int base, int* tmp)
{
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const ch = (L + kPersistThreads - 1) / kPersistThreads;
    int const j0 = min(tid * ch, L), j1 = min(j0 + ch, L);
    int sum = 0;
    for (int j = j0; j < j1; ++j) sum += s[L - 1 - j];
    int const incl = k2q_persist_warp_incl(sum);
    if (lane == 31) tmp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int const v = lane < kPersistWarps ? tmp[lane] : 0;
        int const vi = k2q_persist_warp_incl(v);
        if (lane < kPersistWarps) tmp[lane] = vi - v;
        if (lane == 31) tmp[kPersistWarps] = vi;
    }
    __syncthreads();
    int run = base + tmp[warp] + incl - sum;
    int const total = base + tmp[kPersistWarps];
    for (int j = j0; j < j1; ++j) {
        int const v = L - 1 - j;
        int const x = s[v];
        s[v] = run;
        run += x;
    }
    __syncthreads();
    return total;
}

// Phase B, one of the K LPT CTAs, chunk k of the (head, row) entries e = h * tr + r: row_ptr and the positions of the
// work list's items in LPT order (q_count descending, then head, row, q_begin ascending: the order of run_lpt_reorder's
// unique key). Pass 1 sums row_count and row_count / T per warp and per head and counts row_count % T per warp and bin
// over the chunk; the chunk publishes its totals and its bin counts (then its flag) and waits for every chunk's; it
// then has its bases (row_count and full items before it, full items in all, each head's base; per bin, the partial
// items of a larger q_count, then those of earlier chunks); pass 2 writes row_ptr and each entry's first full item's
// and its partial item's position (equal bins ranked in lane order, k2q_persist_peers). Every CTA writes the items in
// phase C (k2q_persist_items).
__device__ void k2q_persist_lpt(K2qPersistArgs const& p, int* smem, int k)
{
    __shared__ int s_wsum[kPersistWarps][2];
    __shared__ int s_head[17];
    __shared__ int s_htot[16];
    __shared__ int s_tmp[kPersistWarps + 1];
    __shared__ int s_base[3];
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const T = p.T, tr = p.tr, H = p.H, E = H * tr, K = p.K, CW = 2 + H;
    int const ce = (E + K - 1) / K, c0 = min(k * ce, E), L = min(c0 + ce, E) - c0;
    int* hist = smem;                          // [kPersistWarps][T]
    int* binbase = hist + kPersistWarps * T;   // [T]
    int* binbef = binbase + T;                 // [T]
    int* cnts = binbef + T;                    // [L]: this chunk's row_counts
    for (int i = tid; i < kPersistWarps * T; i += kPersistThreads) hist[i] = 0;
    if (tid < 16) s_htot[tid] = 0;
    k2q_persist_stage(cnts, p.row_counts + c0, L);
    __syncthreads();
    int const ew = (L + kPersistWarps - 1) / kPersistWarps;
    int const e0 = min(warp * ew, L), e1 = min(e0 + ew, L);
    int* my_hist = hist + warp * T;
    unsigned int const lt = lane == 0 ? 0u : ((1u << lane) - 1u);

    // pass 1
    int acc_c = 0, acc_f = 0;
    for (int eb = e0; eb < e1; eb += 32) {
        int const e = eb + lane;
        int const cnt = e < e1 ? cnts[e] : 0;
        int const nf = cnt / T, rem = cnt - nf * T;
        acc_c += cnt;
        acc_f += nf;
        if (cnt > 0) atomicAdd(&s_htot[(c0 + e) / tr], cnt);
        unsigned int const peers = k2q_persist_peers(rem, rem > 0, p.tbits);
        if (rem > 0 && lane == __ffs(peers) - 1) my_hist[rem] += __popc(peers);
        __syncwarp();
    }
    acc_c = k2q_persist_warp_sum(acc_c);
    acc_f = k2q_persist_warp_sum(acc_f);
    if (lane == 0) {
        s_wsum[warp][0] = acc_c;
        s_wsum[warp][1] = acc_f;
    }
    __syncthreads();
    int* ch = p.chunk + (size_t)k * CW;
    int* cb = p.chunk + (size_t)K * CW + (size_t)k * T;
    for (int v = tid; v < T; v += kPersistThreads) {  // per bin: exclusive over warps; the chunk's count -> published
        int run = 0;
        for (int w = 0; w < kPersistWarps; ++w) {
            int const x = hist[w * T + v];
            hist[w * T + v] = run;
            run += x;
        }
        cb[v] = run;
    }
    if (tid == 0) {
        int sc = 0, sf = 0;
        for (int w = 0; w < kPersistWarps; ++w) {
            int const x = s_wsum[w][0], y = s_wsum[w][1];
            s_wsum[w][0] = sc;
            s_wsum[w][1] = sf;
            sc += x;
            sf += y;
        }
        ch[0] = sc;
        ch[1] = sf;
    }
    if (tid < H) ch[2 + tid] = s_htot[tid];
    __syncthreads();
    if (tid == 0) {  // publish, then wait for every chunk (all CTAs are resident: a cooperative launch)
        __threadfence();
        atomicExch(&p.flags[k], 1u);
        for (int j = 0; j < K; ++j) {
            unsigned int f;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(p.flags + j) : "memory");
            } while (f == 0u);
        }
        __threadfence();
    }
    __syncthreads();
    if (warp == 0) {  // lane j reads chunk j's totals
        int x = 0, y = 0;
        if (lane < K) {
            x = __ldcg(&p.chunk[(size_t)lane * CW]);
            y = __ldcg(&p.chunk[(size_t)lane * CW + 1]);
        }
        int const bc = k2q_persist_warp_sum(lane < k ? x : 0);
        int const bf = k2q_persist_warp_sum(lane < k ? y : 0);
        int const tf = k2q_persist_warp_sum(y);
        int run = 0;
        for (int h = 0; h < H; ++h) {
            int const ht = k2q_persist_warp_sum(lane < K ? __ldcg(&p.chunk[(size_t)lane * CW + 2 + h]) : 0);
            if (lane == 0) s_head[h] = run;
            run += ht;
        }
        if (lane == 0) {
            s_base[0] = bc;
            s_base[1] = bf;
            s_base[2] = tf;
        }
    }
    for (int v = tid; v < T; v += kPersistThreads) {  // per bin: every chunk's count, and the earlier chunks'
        int tot = 0, bef = 0;
        for (int j = 0; j < K; ++j) {
            int const x = __ldcg(&p.chunk[(size_t)K * CW + (size_t)j * T + v]);
            tot += x;
            bef += j < k ? x : 0;
        }
        binbase[v] = tot;
        binbef[v] = bef;
    }
    __syncthreads();
    // bin v starts after every full item and every partial item of a larger q_count; this chunk's, after the earlier ones'
    int const wc = k2q_persist_suffix(binbase, T, s_base[2], s_tmp);
    for (int v = tid; v < T; v += kPersistThreads) binbase[v] += binbef[v];
    __syncthreads();

    // pass 2: row_ptr and the item positions
    {
        int run_c = s_base[0] + s_wsum[warp][0], run_f = s_base[1] + s_wsum[warp][1];
        for (int eb = e0; eb < e1; eb += 32) {
            int const el = eb + lane;
            bool const in = el < e1;
            int const cnt = in ? cnts[el] : 0;
            int const nf = cnt / T, rem = cnt - nf * T;
            int const inc_c = k2q_persist_warp_incl(cnt);
            int const inc_f = k2q_persist_warp_incl(nf);
            unsigned int const peers = k2q_persist_peers(rem, rem > 0, p.tbits);
            int const leader = __ffs(peers) - 1;
            int old = 0;
            if (rem > 0 && lane == leader) {
                old = my_hist[rem];
                my_hist[rem] = old + __popc(peers);
            }
            old = __shfl_sync(0xFFFFFFFFu, old, leader);
            if (in) {
                int const e = c0 + el;
                int const h = e / tr, r = e - h * tr;
                int* hrp = p.row_ptr + (size_t)h * (tr + 1);
                if (r == 0) hrp[0] = 0;
                hrp[r + 1] = run_c + inc_c - s_head[h];
                p.ent[e] = run_f + inc_f - nf;
                p.ent[E + e] = rem > 0 ? binbase[rem] + old + __popc(peers & lt) : -1;
            }
            run_c += __shfl_sync(0xFFFFFFFFu, inc_c, 31);
            run_f += __shfl_sync(0xFFFFFFFFu, inc_f, 31);
            __syncwarp();
        }
    }
    if (k == 0 && tid == 0) *p.work_count = wc;
    __syncthreads();
}

// Phase C, every CTA: the work list's items, a thread per (head, row) writing its full items and its partial item;
// row_counts back to zero; the work list's tail (from work_count to its capacity) zero.
__device__ void k2q_persist_items(K2qPersistArgs const& p)
{
    int const E = p.H * p.tr, T = p.T, tr = p.tr;
    int const gt = (int)blockIdx.x * kPersistThreads + (int)threadIdx.x, gs = (int)gridDim.x * kPersistThreads;
    for (int e = gt; e < E; e += gs) {
        int const h = e / tr, r = e - h * tr;
        int const cnt = __ldcg(&p.row_counts[e]);
        int const f0 = __ldcg(&p.ent[e]), pp = __ldcg(&p.ent[E + e]);
        int const b = __ldcg(&p.row_coords[2 * r]), lev = __ldcg(&p.row_coords[2 * r + 1]);
        p.row_counts[e] = 0;
        int const nf = cnt / T, rem = cnt - nf * T;
        for (int k = 0; k < nf; ++k) {
            if (f0 + k < p.n) {
                int* m = p.sched + (size_t)(f0 + k) * 6;
                m[0] = h; m[1] = r; m[2] = k * T; m[3] = T; m[4] = b; m[5] = lev;
            }
        }
        if (rem > 0 && pp >= 0 && pp < p.n) {
            int* m = p.sched + (size_t)pp * 6;
            m[0] = h; m[1] = r; m[2] = nf * T; m[3] = rem; m[4] = b; m[5] = lev;
        }
    }
    long long const wc6 = (long long)__ldcg(p.work_count) * 6, n6 = (long long)p.n * 6;
    for (long long i = wc6 + gt; i < n6; i += gs) p.sched[i] = 0;
}

// Phase B, one unit: the exclusive prefix over tiles of tile_counts[., h, r0 .. r0 + 32), in place (rows staged in
// SMEM as k2q_tile_prefix_smem_kernel does; the row_ptr base is added when phase C stages it).
__device__ void k2q_persist_colscan(K2qPersistArgs const& p, int* smem, int unit)
{
    int const nch = (p.tr + p.CR - 1) / p.CR;
    int const h = unit / nch, r0 = (unit - h * nch) * p.CR;
    int const M = min(p.CR, p.tr - r0), G = p.G, Gs = G | 1;  // odd SMEM row stride: no bank conflicts
    size_t const stride_g = (size_t)p.H * p.tr;
    int* base = p.tile_counts + (size_t)h * p.tr + r0;
    int const total = G * M;
    for (int i0 = threadIdx.x; i0 < total; i0 += 8 * kPersistThreads) {
        int v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int const i = i0 + k * kPersistThreads;
            v[k] = i < total ? __ldcg(&base[(size_t)(i / M) * stride_g + i % M]) : 0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int const i = i0 + k * kPersistThreads;
            if (i < total) smem[(i % M) * Gs + i / M] = v[k];
        }
    }
    __syncthreads();
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int ro = warp; ro < M; ro += kPersistWarps) {
        int* row = smem + ro * Gs;
        int run = 0;
        for (int g0 = 0; g0 < G; g0 += 32) {
            int const g = g0 + lane;
            int const v = g < G ? row[g] : 0;
            int const inc = k2q_persist_warp_incl(v);
            if (g < G) row[g] = run + inc - v;
            run += __shfl_sync(0xFFFFFFFFu, inc, 31);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < total; i += kPersistThreads) {
        int const ro = i % M, g = i / M;
        base[g * stride_g + ro] = smem[ro * Gs + g];
    }
    __syncthreads();
}

template <int kIters>
__global__ void __launch_bounds__(kPersistThreads, 1) k2q_persist_kernel(K2qPersistArgs p)
{
    extern __shared__ int k2q_persist_smem[];
    __shared__ int s_rb[kPersistMaxB];
    __shared__ int s_cuq[kPersistMaxB + 1];
    __shared__ int s_wtmp[kPersistWarps];
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const c = blockIdx.x;
    for (int i = tid; i < p.B; i += kPersistThreads) s_rb[i] = (p.cu_k[i + 1] - p.cu_k[i] + 127) / 128;
    for (int i = tid; i <= p.B; i += kPersistThreads) s_cuq[i] = p.cu_q[i];
    __syncthreads();

    // the row coords table (k2q_build_row_map_kernel's), grid-stride over levels
    for (int level = c * kPersistThreads + tid; level < p.mkv; level += gridDim.x * kPersistThreads) {
        int rows_before = 0;
        for (int b = 0; b < p.B; ++b) rows_before += s_rb[b] < level ? s_rb[b] : level;
        int active = 0;
        for (int b = 0; b < p.B; ++b) {
            if (s_rb[b] > level) {
                int const row = rows_before + active;
                if (row < p.tr) {
                    p.row_coords[2 * row] = b;
                    p.row_coords[2 * row + 1] = level;
                }
                ++active;
            }
        }
    }

    // ---- phase A: edge ranks of this CTA's tile, every head at once (k2q_hist_rank_kernel's ranks) ----
    int const h_w = warp / p.wph, sub = warp - h_w * p.wph;
    int const q_in = lane >> 4, slot = lane & 15;
    unsigned int const lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    unsigned int const gm = 0xFFFFu << (q_in << 4);
    int const qt0 = c * p.QT, qt1 = min(qt0 + p.QT, p.S_Q);
    int const qw0 = min(qt0 + sub * p.qpw, qt1), qw1 = min(qw0 + p.qpw, qt1);
    bool const has_tile = c < p.G;
    int const ppw = (p.tr + 1) >> 1;
    unsigned int pk[kIters];  // (row << 16) | rank in the tile, or ~0u: no edge
    if (has_tile) {
        int* my_hist = k2q_persist_smem + warp * ppw;
        for (int i = lane; i < ppw; i += kWarpSize) my_hist[i] = 0;
        __syncwarp();
        int const* hq = p.q2k + (size_t)h_w * p.S_Q * 16;
        int kvb[kIters];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            int const q = qw0 + 2 * it + q_in;
            kvb[it] = q < qw1 ? __ldg(&hq[(size_t)q * 16 + slot]) : -1;
        }
        int bi = 0;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            int const q = qw0 + 2 * it + q_in;
            int r = -1;
            if (q < qw1) {
                while (bi < p.B && s_cuq[bi + 1] <= q) ++bi;
                int const kv = kvb[it];
                if (bi < p.B && kv >= 0 && kv < p.mkv) {
                    int const rr = k2q_persist_row_of(s_rb, p.B, bi, kv);
                    if (rr >= 0 && rr < p.tr) r = rr;
                }
            }
            unsigned int const vm = __ballot_sync(0xFFFFFFFFu, r >= 0);
            if (slot == 0 && q < qw1) p.split_counts[(size_t)q * p.H + h_w] = __popc(vm & gm);
            unsigned int const peers = k2q_persist_peers(r, r >= 0, p.rbits);
            int const leader = __ffs(peers) - 1;
            int base = 0;
            if (r >= 0 && lane == leader) {
                int const sh = (r & 1) << 4;
                base = (atomicAdd(&my_hist[r >> 1], __popc(peers) << sh) >> sh) & 0xFFFF;
            }
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            pk[it] = r >= 0 ? (((unsigned int)r << 16) | (unsigned int)(base + __popc(peers & lt))) : 0xFFFFFFFFu;
            __syncwarp();
        }
        __syncthreads();
        // per head: exclusive cross-warp prefix in place (packed int16 halves add without carry: a tile's count per
        // row < 32768); the tile's totals -> tile_counts, row_counts
        int const words = p.H * ppw;
        for (int j = tid; j < words; j += kPersistThreads) {
            int const h = j / ppw, jj = j - h * ppw;
            int* col = k2q_persist_smem + h * p.wph * ppw + jj;
            int run = 0;
            for (int w = 0; w < p.wph; ++w) {
                int const x = col[w * ppw];
                col[w * ppw] = run;
                run += x;
            }
            int const r0 = 2 * jj, s0 = run & 0xFFFF, s1 = (run >> 16) & 0xFFFF;
            int* tc = p.tile_counts + ((size_t)c * p.H + h) * p.tr;
            int* rc = p.row_counts + (size_t)h * p.tr;
            tc[r0] = s0;
            if (s0 > 0) atomicAdd(&rc[r0], s0);
            if (r0 + 1 < p.tr) {
                tc[r0 + 1] = s1;
                if (s1 > 0) atomicAdd(&rc[r0 + 1], s1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            unsigned int const v = pk[it];
            if (v != 0xFFFFFFFFu) pk[it] = v + (unsigned int)read_int16_packed(my_hist, (int)(v >> 16));
        }
    }
    k2q_persist_grid_sync(p.bar);

    // ---- phase B: row_ptr + the LPT work-item positions (the last K CTAs); the tile prefix (the others) ----
    int const lpt0 = (int)gridDim.x - p.K;
    if (c >= lpt0) {
        k2q_persist_lpt(p, k2q_persist_smem, c - lpt0);
    } else {
        int const units = p.H * ((p.tr + p.CR - 1) / p.CR);
        for (int u = c; u < units; u += lpt0) k2q_persist_colscan(p, k2q_persist_smem, u);
    }
    k2q_persist_grid_sync(p.bar);

    // ---- phase C: this CTA's tile (through SMEM where its slot buffers fit, so that each row's run is written
    // contiguously); the work list's items; q_idx's tail ----
    if (has_tile) {
        int const E = p.H * p.tr;
        int const* tcc = p.tile_counts + (size_t)c * E;
        int* sb = k2q_persist_smem;  // [E]: the q_idx index of the tile's run in (head, row): row_ptr + tile prefix
        if (p.coal) {
            int const per = p.S_Q * 16;
            int* lp = sb + E;                 // [E]: the tile's count in (head, row), then the run's first slot
            int* oa = lp + E;                 // [H * QT * 16]: q_idx index of each slot, in (head, row, rank) order
            int* ov = oa + p.H * p.QT * 16;   // [H * QT * 16]: qsplit value of each slot (q_idx's: its low 24 bits)
            for (int i = tid; i < E; i += kPersistThreads) lp[i] = 0;
            __syncthreads();
#pragma unroll
            for (int it = 0; it < kIters; ++it) {  // a run's count is its largest rank + 1
                unsigned int const v = pk[it];
                if (v != 0xFFFFFFFFu) atomicMax(&lp[h_w * p.tr + (int)(v >> 16)], (int)(v & 0xFFFFu) + 1);
            }
            __syncthreads();
            for (int i0 = tid; i0 < E; i0 += 8 * kPersistThreads) {  // the runs this tile has; 16 loads in flight
                int v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int const i = i0 + k * kPersistThreads, h = i / p.tr;
                    v[k] = (i < E && lp[i] > 0) ? h * per + __ldcg(&p.row_ptr[i + h]) + __ldcg(&tcc[i]) : 0;
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int const i = i0 + k * kPersistThreads;
                    if (i < E) sb[i] = v[k];
                }
            }
            int const slots = k2q_persist_prefix(lp, E, s_wtmp);
            int bi = 0;
#pragma unroll
            for (int it = 0; it < kIters; ++it) {
                unsigned int const v = pk[it];
                bool const valid = v != 0xFFFFFFFFu;
                unsigned int const vm = __ballot_sync(0xFFFFFFFFu, valid);
                if (valid) {
                    int const q = qw0 + 2 * it + q_in;
                    while (bi < p.B && s_cuq[bi + 1] <= q) ++bi;
                    int const qloc = q - s_cuq[bi];
                    int const e = h_w * p.tr + (int)(v >> 16), rank = (int)(v & 0xFFFFu);
                    int const ss = __popc(vm & gm & lt);
                    int const slot = lp[e] + rank;
                    oa[slot] = sb[e] + rank;
                    ov[slot] = qloc | ((ss & 0xFF) << 24);
                }
            }
            __syncthreads();
            for (int j = tid; j < slots; j += kPersistThreads) {
                int const a = oa[j], v = ov[j];
                p.q_idx[a] = v & 0xFFFFFF;
                p.qsplit_idx[a] = v;
            }
        } else {
            for (int i0 = tid; i0 < E; i0 += 8 * kPersistThreads) {  // 16 loads in flight per thread
                int v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int const i = i0 + k * kPersistThreads;
                    v[k] = i < E ? __ldcg(&p.row_ptr[i + i / p.tr]) + __ldcg(&tcc[i]) : 0;  // row_ptr[h][r], h = i / tr
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int const i = i0 + k * kPersistThreads;
                    if (i < E) sb[i] = v[k];
                }
            }
            __syncthreads();
            int* hqi = p.q_idx + (size_t)h_w * p.S_Q * 16;
            int* hqs = p.qsplit_idx + (size_t)h_w * p.S_Q * 16;
            int const* hsb = sb + h_w * p.tr;
            int bi = 0;
#pragma unroll
            for (int it = 0; it < kIters; ++it) {
                unsigned int const v = pk[it];
                bool const valid = v != 0xFFFFFFFFu;
                unsigned int const vm = __ballot_sync(0xFFFFFFFFu, valid);
                if (valid) {
                    int const q = qw0 + 2 * it + q_in;
                    while (bi < p.B && s_cuq[bi + 1] <= q) ++bi;
                    int const qloc = q - s_cuq[bi];
                    int const pos = hsb[v >> 16] + (int)(v & 0xFFFFu);
                    int const ss = __popc(vm & gm & lt);
                    hqi[pos] = qloc;
                    hqs[pos] = qloc | ((ss & 0xFF) << 24);
                }
            }
        }
    }
    if (c == 0 && tid < p.K) p.flags[tid] = 0u;  // every LPT chunk has passed its wait (the barrier above)
    k2q_persist_items(p);
    {
        long long const gt = (long long)c * kPersistThreads + tid, gs = (long long)gridDim.x * kPersistThreads;
        long long const per = (long long)p.S_Q * 16;
        for (int h = 0; h < p.H; ++h) {
            long long const start = __ldcg(&p.row_ptr[(size_t)h * (p.tr + 1) + p.tr]);
            int* dst = p.q_idx + (size_t)h * per;
            for (long long i = start + gt; i < per; i += gs) dst[i] = -1;
        }
    }
}

}  // anonymous namespace

static torch::Tensor* const k2q_persist_ws = new torch::Tensor[64];    // tile_counts | row_coords | ent | chunk
static torch::Tensor* const k2q_persist_zero = new torch::Tensor[64];  // barrier | chunk flags | row_counts: kept zero
static cudaStream_t k2q_persist_stream[64] = {};
static bool k2q_persist_bound[64] = {};

// The build + LPT order in one cooperative launch. Returns false (nothing launched) outside its shapes; the caller
// then takes another path (run_build_k2q_csr_lpt_fused, or run_build_k2q_csr_with_schedule + run_lpt_reorder).
bool run_build_k2q_csr_lpt_persist(
    torch::Tensor q2k, torch::Tensor cu_q, torch::Tensor cu_k, torch::Tensor row_ptr, torch::Tensor q_idx,
    torch::Tensor scheduler_metadata, torch::Tensor work_count, torch::Tensor qsplit_idx, torch::Tensor split_counts,
    int64_t topk, int64_t blk_kv, int64_t total_rows, int64_t max_kv_blocks, int64_t target_q_per_cta,
    int64_t work_capacity, int64_t max_seqlen_q, int64_t min_q_per_tile)
{
    (void)max_seqlen_q;
    if (topk != 16 || blk_kv != 128) return false;
    for (torch::Tensor const* t : {&q2k, &cu_q, &cu_k, &row_ptr, &q_idx, &scheduler_metadata, &work_count, &qsplit_idx,
                                   &split_counts}) {
        if (!t->defined() || !t->is_cuda() || !t->is_contiguous() || t->scalar_type() != at::kInt) return false;
    }
    if (q2k.dim() != 3 || q2k.size(2) != 16) return false;
    int const H = (int)q2k.size(0);
    int const S_Q = (int)q2k.size(1);
    int const B = (int)cu_q.size(0) - 1;
    int const tr = (int)total_rows;
    int const mkv = (int)max_kv_blocks;
    int const T = (int)target_q_per_cta;
    int const n = (int)work_capacity;
    if (S_Q <= 0 || H <= 0 || 16 % H != 0 || tr <= 0 || tr >= 65536 || mkv <= 0 || T <= 0 || n <= 0) return false;
    if (S_Q >= (1 << 24) || (int64_t)H * S_Q * 16 >= ((int64_t)1 << 31)) return false;  // phase C's slot encoding
    if (B < 1 || B > kPersistMaxB || cu_k.size(0) != B + 1) return false;
    if (row_ptr.dim() != 2 || row_ptr.size(0) != H || row_ptr.size(1) != tr + 1) return false;
    if (q_idx.dim() != 2 || q_idx.size(0) != H || q_idx.size(1) != (int64_t)S_Q * 16) return false;
    if (qsplit_idx.sizes() != q_idx.sizes()) return false;
    if (scheduler_metadata.dim() != 2 || scheduler_metadata.size(0) != n || scheduler_metadata.size(1) != 6) return false;
    if (work_count.numel() != 1) return false;
    if (split_counts.dim() != 2 || split_counts.size(0) != S_Q || split_counts.size(1) != H) return false;
    // No work item can be dropped (flat_schedule_capacity's bound), so work_count is the item count, as in the pair.
    if ((int64_t)n < (int64_t)H * tr + ((int64_t)H * S_Q * 16 + T - 1) / T) return false;
    int const dev = q2k.get_device();
    static int cc_by_dev[64] = {};
    static int sms_by_dev[64] = {};
    if (cc_by_dev[dev & 63] == 0) {
        int major = 0, sms = 0;
        AT_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        AT_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        cc_by_dev[dev & 63] = major == 10 ? 1 : 2;
        sms_by_dev[dev & 63] = sms;
    }
    if (cc_by_dev[dev & 63] != 1) return false;
    int const num_sms = sms_by_dev[dev & 63];
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    AT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    // The workspace is bound to the first stream that uses it (reuse stays stream-ordered); others decline.
    if (!k2q_persist_bound[dev & 63]) {
        k2q_persist_stream[dev & 63] = stream;
        k2q_persist_bound[dev & 63] = true;
    }
    if (k2q_persist_stream[dev & 63] != stream) return false;

    // Tiles: at most one per CTA, a multiple of 2 queries per warp, at least min_q_per_tile queries.
    int const wph = 16 / H;
    int const step = 2 * wph;
    int QT = std::max<int>((int)std::max<int64_t>(min_q_per_tile, 1), (S_Q + num_sms - 1) / num_sms);
    QT = (QT + step - 1) / step * step;
    int const G = (S_Q + QT - 1) / QT;
    int const qpw = QT / wph;
    int const iters = qpw / 2;
    if (iters > 32 || G > num_sms) return false;
    // LPT chunks: about 512 (head, row)s each, at most 16; column-scan units: rows per unit (a multiple of 32) such
    // that one round of the other CTAs covers every (head, row) where it can
    int const E = H * tr;
    int const K = std::min({16, num_sms - 1, std::max(1, (E + 511) / 512)});
    if (K < 1) return false;
    int const ce = (E + K - 1) / K;
    int const cph = std::max(1, (num_sms - K) / H);
    int const CR = std::max(32, ((tr + cph - 1) / cph + 31) / 32 * 32);
    size_t const smem_max = 224 * 1024;
    size_t const ppw = (size_t)(tr + 1) / 2;
    size_t const smem_coal = ((size_t)2 * H * tr + (size_t)2 * H * QT * 16) * sizeof(int);
    int const coal = smem_coal <= smem_max ? 1 : 0;
    size_t const smem = std::max({(size_t)kPersistWarps * ppw * sizeof(int), (size_t)H * tr * sizeof(int),
                                  ((size_t)(kPersistWarps + 2) * T + (size_t)ce) * sizeof(int),
                                  (size_t)CR * (G | 1) * sizeof(int), coal ? smem_coal : (size_t)0});
    if (smem > smem_max) return false;

    void const* kern = nullptr;
    if (iters <= 1) kern = (void const*)k2q_persist_kernel<1>;
    else if (iters <= 2) kern = (void const*)k2q_persist_kernel<2>;
    else if (iters <= 4) kern = (void const*)k2q_persist_kernel<4>;
    else if (iters <= 8) kern = (void const*)k2q_persist_kernel<8>;
    else if (iters <= 16) kern = (void const*)k2q_persist_kernel<16>;
    else kern = (void const*)k2q_persist_kernel<32>;
    k2q_set_max_dyn_smem(true, dev, kern, (int)smem);
    {
        // one resident CTA per SM must fit (the cooperative launch's condition); the answer is cached per kernel/SMEM
        static void const* occ_kern[64] = {};
        static size_t occ_smem[64] = {};
        static int occ_val[64] = {};
        if (occ_kern[dev & 63] != kern || occ_smem[dev & 63] != smem) {
            int occ = 0;
            AT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, kPersistThreads, smem));
            occ_kern[dev & 63] = kern;
            occ_smem[dev & 63] = smem;
            occ_val[dev & 63] = occ;
        }
        if (occ_val[dev & 63] < 1) return false;
    }
    int const P = num_sms;

    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(q2k.device());
    auto pad = [](int64_t w) { return (w + 31) / 32 * 32; };
    int64_t const n_tc = (int64_t)G * H * tr, n_co = (int64_t)tr * 2, n_en = (int64_t)2 * H * tr;
    int64_t const n_ch = (int64_t)K * (2 + H) + (int64_t)K * T;
    int64_t const ws_words = pad(n_tc) + pad(n_co) + pad(n_en) + pad(n_ch);
    torch::Tensor& ws = k2q_persist_ws[dev & 63];
    if (!ws.defined() || ws.numel() < ws_words) {
        int64_t const grow = ws.defined() ? std::max<int64_t>(ws_words, ws.numel() + ws.numel() / 2) : ws_words;
        ws = torch::empty({grow}, opts);
    }
    int64_t const z_words = 32 + (int64_t)H * tr;
    torch::Tensor& zb = k2q_persist_zero[dev & 63];
    if (!zb.defined() || zb.numel() < z_words) {
        int64_t const grow = zb.defined() ? std::max<int64_t>(z_words, zb.numel() + zb.numel() / 2) : z_words;
        zb = torch::zeros({grow}, opts);
    }

    K2qPersistArgs a;
    a.q2k = q2k.data_ptr<int>();
    a.cu_q = cu_q.data_ptr<int>();
    a.cu_k = cu_k.data_ptr<int>();
    a.row_ptr = row_ptr.data_ptr<int>();
    a.q_idx = q_idx.data_ptr<int>();
    a.qsplit_idx = qsplit_idx.data_ptr<int>();
    a.split_counts = split_counts.data_ptr<int>();
    a.sched = scheduler_metadata.data_ptr<int>();
    a.work_count = work_count.data_ptr<int>();
    a.bar = reinterpret_cast<unsigned int*>(zb.data_ptr<int>());
    a.row_counts = zb.data_ptr<int>() + 32;
    a.tile_counts = ws.data_ptr<int>();
    a.row_coords = ws.data_ptr<int>() + pad(n_tc);
    a.ent = ws.data_ptr<int>() + pad(n_tc) + pad(n_co);
    a.chunk = ws.data_ptr<int>() + pad(n_tc) + pad(n_co) + pad(n_en);
    a.flags = reinterpret_cast<unsigned int*>(zb.data_ptr<int>()) + 1;  // words 1 .. 16 of the zero buffer
    a.H = H; a.B = B; a.S_Q = S_Q; a.tr = tr; a.mkv = mkv; a.T = T; a.n = n;
    a.G = G; a.QT = QT; a.wph = wph; a.qpw = qpw; a.CR = CR; a.coal = coal;
    auto bits = [](int v) { int b = 0; while (v > 0) { ++b; v >>= 1; } return b; };
    a.rbits = bits(tr - 1);
    a.tbits = bits(T - 1);
    a.K = K;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(P);
    cfg.blockDim = dim3(kPersistThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    void* params[] = {&a};
    AT_CUDA_CHECK(cudaLaunchKernelExC(&cfg, kern, params));
    return true;
}
"""

PYBIND_DEF = r"""
    m.def("run_build_k2q_csr_lpt_persist", &run_build_k2q_csr_lpt_persist,
          "run_build_k2q_csr_with_schedule + run_lpt_reorder's order in one cooperative "
          "launch (returns false, launching nothing, outside its shapes)",
          pybind11::arg("q2k"), pybind11::arg("cu_q"), pybind11::arg("cu_k"), pybind11::arg("row_ptr"),
          pybind11::arg("q_idx"), pybind11::arg("scheduler_metadata"), pybind11::arg("work_count"),
          pybind11::arg("qsplit_idx"), pybind11::arg("split_counts"), pybind11::arg("topk"), pybind11::arg("blk_kv"),
          pybind11::arg("total_rows"), pybind11::arg("max_kv_blocks"), pybind11::arg("target_q_per_cta"),
          pybind11::arg("work_capacity"), pybind11::arg("max_seqlen_q"), pybind11::arg("min_q_per_tile") = 64);
"""

PYBIND_ANCHOR = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"


def apply(src: str) -> str:
    """Insert the persistent entry into `src` (build_k2q_csr.cu)."""
    if src.count(PYBIND_ANCHOR) != 1:
        raise RuntimeError("the PYBIND11_MODULE block of build_k2q_csr.cu is not where expected")
    return src.replace(PYBIND_ANCHOR, CUDA_SOURCE + "\n" + PYBIND_ANCHOR + PYBIND_DEF, 1)
