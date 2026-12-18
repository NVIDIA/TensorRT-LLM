// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// dep8_dielocal.cu -- the C ABI of the global_decode_dielocal fast path. JIT-built for sm_107a by library.py next to
// this file (torch.utils.cpp_extension.load, is_python_module=False) and bound with ctypes. Every entry returns 0 or
// a nonzero code; dep8_dielocal_last_error() names the failure (thread-local).
//
//   dep8_dielocal_abi()                        ABI version (kAbi)
//   dep8_dielocal_sizes(out, n)                sizeof(DlArgs), kNPM, stage bytes, stages per pipe, threads per CTA,
//                                              dynamic smem, max chunk, max batch the buffers below are sized for
//   dep8_dielocal_kernel_info(which, out, n)   registers, local bytes, static smem, max dynamic smem, opt-in smem of
//                                              k_attnK<4, 0, ...> (which 0: no prefetch) or k_attnK<4, 2, ...> (1: the
//                                              L2 prefetch two blocks ahead)
//   dep8_dielocal_attn(args, stream)           one layer: k2::k_attnK<4, args->pf, 0, 0, 0, 1, 1, 0, 0>, one plain
//   launch
//                                              (a full edge from its predecessor; it writes `out` itself: the merge is
//                                              its epilogue, the counters it uses are left zero by every completed
//                                              launch)
//   dep8_dielocal_learn(...)                   per-2 MiB-page parity + SM -> die table of a pool (latency probes)
//   dep8_dielocal_probe_pairs(...)             near/far latency of (a, a + delta) granule pairs from one SM
//
// The attention launch is graph-capturable (one kernel node, no memset node, no host sync). learn and probe_pairs
// synchronize the given stream and must never run inside a stream capture.
//
// The test build (-DDEP8_DIELOCAL_TEST_KERNELS, another library name; never served) adds
//   dep8_dielocal_attn_delayed(args, stream, dly, merge_wait)   the delayed-producer test of the epilogue's wait
//   dep8_dielocal_attn_s6a(args, stream)                        the two-kernel form (k_attnD + k_merge11<5>): the
//                                                               bitwise reference of the served kernel
#include "dielocal.cuh"

#include <chrono>
#include <cstring>

namespace dep8_dielocal
{

constexpr int kAbi = 2;
constexpr int kSt0 = 4, kSt1 = 3; // stages of pipe 0 / pipe 1 (the served build: 4 + 3; k_attnK fixes ST1 = 3)
constexpr int kMaxChunk = 128;    // compact block list (CL 1)
constexpr int kMaxBatch = 32;     // the counters and partials the target allocates
constexpr int kThreadsPerCta = (kNcw + 1) * NP * 32;
constexpr size_t kDynSmem = (size_t) (kSt0 + kSt1) * kStageBytes; // 229,376 B
constexpr int kFmWaits = 64; // fm[kFmWaits + 2 r + c]: the epilogue's passed-wait count of (r, c)
static_assert(kSt1 == 3, "k2::k_attnK fixes pipe 1 at 3 stages");
static_assert((size_t) kNPM * (512 + 16 + 8 + 8) * 4 <= kDynSmem, "the epilogue stages kNPM partials in stage smem");

// The served instantiations (FM1 and FM1PF2): ST0 4, PF 0 | 2, PB 0, MX 0, DR 0, FM 1, FMW 1, DBG
// 0, TL 0 (LA 0 by default).
#define DEP8_DL_ATTN_PF0 k2::k_attnK<kSt0, 0, 0, 0, 0, 1, 1, 0, 0>
#define DEP8_DL_ATTN_PF2 k2::k_attnK<kSt0, 2, 0, 0, 0, 1, 1, 0, 0>

thread_local std::string g_err;

// Per-device attribute cache (a process may drive several devices; each entry is written once).
int device_attr(cudaDeviceAttr attr, int (&cache)[64])
{
    int d = 0;
    CK(cudaGetDevice(&d));
    if (d < 0 || d >= 64)
        throw std::runtime_error("device index out of range");
    if (!cache[d])
    {
        int v = 0;
        CK(cudaDeviceGetAttribute(&v, attr, d));
        cache[d] = v;
    }
    return cache[d];
}

int sms()
{
    static int cache[64] = {};
    return device_attr(cudaDevAttrMultiProcessorCount, cache);
}

int smem_optin()
{
    static int cache[64] = {};
    return device_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, cache);
}

using KFn = void (*)(AP, k2::KX);
using AttnFn = void (*)(AP, const CUtensorMap, const CUtensorMap);
using MergeFn = void (*)(float const*, float const*, int, int, __nv_bfloat16*, int const*, int);

// cudaFuncSetAttribute once per (device, kernel) (the attribute is per device and function).
void set_attrs(void const* f)
{
    static std::vector<std::pair<int, void const*>> done;
    int d = 0;
    CK(cudaGetDevice(&d));
    for (auto const& e : done)
        if (e.first == d && e.second == f)
            return;
    cudaFuncAttributes fa{};
    CK(cudaFuncGetAttributes(&fa, f));
    CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_optin() - (int) fa.sharedSizeBytes));
    done.emplace_back(d, f);
}

// ------------------------------------------------------------------------------------------------ learn (host)
// The reference two_means / popc / probe_pages / learn_dies, with three changes: every launch, copy and sync is on the
// caller's stream (not the legacy default stream and device 0); the L2 flush buffer is the caller's (a torch
// allocation, not a buffer kept for the process); the result goes to caller-owned host arrays.
double two_means(std::vector<uint32_t> x, double* lo_out, double* hi_out)
{
    std::vector<double> v;
    for (auto q : x)
        if (q > 50 && q < 100000)
            v.push_back(q);
    std::sort(v.begin(), v.end());
    if (v.size() < 4)
        return 0;
    double lo = v[v.size() / 10], hi = v[v.size() * 9 / 10];
    for (int it = 0; it < 100; ++it)
    {
        double const t = 0.5 * (lo + hi);
        double sa = 0, sb = 0;
        size_t na = 0, nb = 0;
        for (double q : v)
        {
            if (q <= t)
            {
                sa += q;
                na++;
            }
            else
            {
                sb += q;
                nb++;
            }
        }
        if (!na || !nb)
            break;
        double const l2 = sa / na, h2 = sb / nb;
        if (fabs(l2 - lo) < 1e-9 && fabs(h2 - hi) < 1e-9)
            break;
        lo = l2;
        hi = h2;
    }
    if (lo_out)
        *lo_out = lo;
    if (hi_out)
        *hi_out = hi;
    return 0.5 * (lo + hi);
}

int popc(unsigned long long x)
{
    return __builtin_popcountll(x) & 1;
}

double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Flush
{
    float* p;
    size_t n;
    cudaStream_t s;

    void operator()() const
    {
        if (!p || !n)
            return;
        k_flush<<<1024, 256, 0, s>>>(p, n);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(s));
    }
};

std::vector<uint32_t> probe_pages(
    uint8_t const* base, long long p0, long long np, std::vector<int> const& probers, const PG& pg, Flush const& flush)
{
    cudaStream_t s = flush.s;
    std::vector<int> idx(1024, -1);
    for (size_t i = 0; i < probers.size(); ++i)
        idx[probers[i]] = (int) i;
    int *d_idx = nullptr, *d_claims = nullptr;
    uint32_t* d_lat = nullptr;
    CK(cudaMalloc(&d_idx, 1024 * 4));
    CK(cudaMalloc(&d_claims, 1024 * 4));
    CK(cudaMalloc(&d_lat, (size_t) std::max<long long>(np, 1) * pg.n * 4));
    CK(cudaMemcpyAsync(d_idx, idx.data(), 1024 * 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemsetAsync(d_claims, 0, 1024 * 4, s));
    CK(cudaMemsetAsync(d_lat, 0xff, (size_t) std::max<long long>(np, 1) * pg.n * 4, s));
    flush();
    for (int attempt = 0; attempt < 20; ++attempt)
    {
        k_probe_pages<<<sms() * 4, 32, 0, s>>>(base, p0, np, (int) probers.size(), d_idx, pg, d_claims, d_lat, 0u);
        CK(cudaGetLastError());
        std::vector<int> cl(1024);
        CK(cudaMemcpyAsync(cl.data(), d_claims, 1024 * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        bool all = true;
        for (int sm : probers)
            all = all && cl[sm];
        if (all)
            break;
    }
    std::vector<uint32_t> h((size_t) np * pg.n);
    if (np > 0)
        CK(cudaMemcpyAsync(h.data(), d_lat, h.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(d_idx));
    CK(cudaFree(d_claims));
    CK(cudaFree(d_lat));
    return h;
}

// stats layout (kNStats doubles): see the names in library.py (LEARN_STATS); the order below is the ABI.
constexpr int kNStats = 20;

void learn_impl(uint8_t const* base, long long nbytes, unsigned long long gmask_bits, int probers_per_die,
    long long boot_pages, Flush const& flush, uint8_t* par_out, long long par_len, uint8_t* dtab_out, double* st)
{
    cudaStream_t s = flush.s;
    if ((unsigned long long) base & ((2ull << 20) - 1))
        throw std::runtime_error("pool base must be 2 MiB aligned");
    long long const npages = nbytes >> 21;
    if (npages < 2)
        throw std::runtime_error("pool smaller than two 2 MiB pages");
    if (par_len < npages)
        throw std::runtime_error("par buffer shorter than the pool's 2 MiB pages");
    unsigned long long const gm = gmask_bits >> 12;
    double const T0 = now_s();
    // (1) bootstrap: pages [0, P0) from SM 0, 7 granules each
    const uint32_t gl[7] = {1, 2, 3, 5, 100, 300, 400};
    PG pg{};
    pg.n = 7;
    for (int i = 0; i < 7; ++i)
        pg.g[i] = gl[i];
    long long const P0 = std::min<long long>(boot_pages, npages);
    auto hb = probe_pages(base, 0, P0, {0}, pg, flush);
    double lo = 0, hi = 0;
    double const thr = two_means(hb, &lo, &hi);
    std::vector<uint8_t> par(npages, 0);
    auto vote
        = [&](std::vector<uint32_t> const& h, long long p0, long long np, int flip, long long* minor, long long* unan)
    {
        for (long long p = 0; p < np; ++p)
        {
            int ones = 0;
            for (int i = 0; i < 7; ++i)
                ones += ((h[p * 7 + i] > thr) ? 1 : 0) ^ popc(gl[i] & gm);
            par[p0 + p] = (uint8_t) ((ones >= 4 ? 1 : 0) ^ flip);
            const int mn = std::min(ones, 7 - ones);
            if (minor)
                *minor += mn;
            if (unan)
                *unan += mn == 0;
        }
    };
    vote(hb, 0, P0, 0, nullptr, nullptr);
    double const T1 = now_s();
    // (2) SM census on pages [0, P0)
    int* d_claims = nullptr;
    uint32_t* d_lat = nullptr;
    int* d_seen = nullptr;
    CK(cudaMalloc(&d_claims, 1024 * 4));
    CK(cudaMalloc(&d_lat, 1024 * 32 * 4));
    CK(cudaMalloc(&d_seen, 1024 * 4));
    CK(cudaMemsetAsync(d_claims, 0, 1024 * 4, s));
    CK(cudaMemsetAsync(d_lat, 0xff, 1024 * 32 * 4, s));
    CK(cudaMemsetAsync(d_seen, 0, 1024 * 4, s));
    k_census_sm<<<sms() * 16, 32, 0, s>>>(d_seen);
    CK(cudaGetLastError());
    std::vector<int> seen(1024);
    CK(cudaMemcpyAsync(seen.data(), d_seen, 1024 * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(d_seen));
    flush();
    k_probe_census<<<sms() * 8, 32, 0, s>>>(base, P0, 256, 32, d_claims, d_lat, 0u);
    CK(cudaGetLastError());
    std::vector<uint32_t> hc(1024 * 32);
    CK(cudaMemcpyAsync(hc.data(), d_lat, hc.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(d_claims));
    CK(cudaFree(d_lat));
    std::vector<uint8_t> dtab(1024, 0);
    int n0 = 0, n1 = 0, nmiss = 0, nseen = 0;
    double min_sep = 1e9;
    std::vector<int> die0, die1;
    for (int sm = 0; sm < 1024; ++sm)
    {
        if (!seen[sm])
            continue;
        nseen++;
        long long const p = (1ll + 37ll * sm) % P0;
        double s0 = 0, s1 = 0;
        int c0 = 0, c1 = 0;
        for (int i = 0; i < 32; ++i)
        {
            const uint32_t l = hc[(size_t) sm * 32 + i];
            if (l == 0xffffffffu)
                continue;
            int const lab = (par[p] ^ popc((256ull + i) & gm)) & 1;
            if (lab)
            {
                s1 += l;
                c1++;
            }
            else
            {
                s0 += l;
                c0++;
            }
        }
        if (!c0 || !c1)
        {
            nmiss++;
            continue;
        }
        double const m0 = s0 / c0, m1 = s1 / c1;
        dtab[sm] = m0 < m1 ? 0 : 1;
        min_sep = std::min(min_sep, fabs(m0 - m1));
        if (dtab[sm])
        {
            n1++;
            die1.push_back(sm);
        }
        else
        {
            n0++;
            die0.push_back(sm);
        }
    }
    double const T2 = now_s();
    // (3) all pages: probers_per_die SMs from each die (labels from a die-1 prober are inverted)
    std::vector<int> pr0, pr1;
    for (int i = 0; i < probers_per_die && i < (int) die0.size(); ++i)
        pr0.push_back(die0[(i * 37) % die0.size()]);
    for (int i = 0; i < probers_per_die && i < (int) die1.size(); ++i)
        pr1.push_back(die1[(i * 37) % die1.size()]);
    long long minor = 0, unan = 0;
    long long const half = pr1.empty() ? npages : npages / 2;
    if (!pr0.empty())
    {
        auto h0 = probe_pages(base, 0, half, pr0, pg, flush);
        vote(h0, 0, half, 0, &minor, &unan);
    }
    if (!pr1.empty() && half < npages)
    {
        auto h1 = probe_pages(base, half, npages - half, pr1, pg, flush);
        vote(h1, half, npages - half, 1, &minor, &unan);
    }
    double const T3 = now_s();
    // (4) validation: fresh granules of up to 512 pages from SM 0 and from the first die-1 SM
    const uint32_t gv[7] = {7, 50, 150, 250, 350, 450, 500};
    PG pv{};
    pv.n = 7;
    for (int i = 0; i < 7; ++i)
        pv.g[i] = gv[i];
    double agree[2] = {-1, -1};
    for (int which = 0; which < 2; ++which)
    {
        int const sm = which == 0 ? 0 : (die1.empty() ? -1 : die1[0]);
        if (sm < 0)
            continue;
        long long const p0 = which == 0 ? 0 : npages / 2;
        long long const np = std::min<long long>(512, npages / 2);
        auto hv = probe_pages(base, p0, np, {sm}, pv, flush);
        long long ok = 0;
        for (long long p = 0; p < np; ++p)
            for (int i = 0; i < 7; ++i)
            {
                int const pred = (par[p0 + p] ^ popc(gv[i] & gm) ^ dtab[sm]) & 1;
                ok += ((hv[p * 7 + i] > thr) ? 1 : 0) == pred;
            }
        agree[which] = (double) ok / (np * 7.0);
    }
    double const T4 = now_s();
    std::memcpy(par_out, par.data(), (size_t) npages);
    std::memcpy(dtab_out, dtab.data(), 1024);
    double const vals[kNStats]
        = {(double) npages, thr, lo, hi, (double) nseen, (double) n0, (double) n1, (double) nmiss, min_sep,
            (double) minor / (std::max<long long>(1, npages) * 7.0), (double) unan / std::max<long long>(1, npages),
            agree[0], agree[1], (double) pr0.size(), (double) pr1.size(), T1 - T0, T2 - T1, T3 - T2, T4 - T3, T3 - T0};
    std::memcpy(st, vals, sizeof(vals));
}

} // namespace dep8_dielocal

using namespace dep8_dielocal;

extern "C"
{

    // The argument block of dep8_dielocal_attn (library.py mirrors it field by field; sizes() reports sizeof).
    struct DlArgs
    {
        void const* pool;       // pool base (2 MiB aligned: par is indexed by (address >> 21) - (pool >> 21))
        int32_t const* table;   // block table: request r's entry of block b at table[r * row_stride + b]
        int32_t const* kv_lens; // [B] lengths including this step's token
        void const* q;          // [B][128][64] bf16, contiguous
        void* out;              // [B][128][64] bf16, contiguous
        uint8_t const* par;     // [pool pages] parity of each 2 MiB page
        uint8_t const* dtab;    // [1024] die of each SM id
        long long* tickets;     // [96] int64 (3 queues x 32 words): zero before a launch, zero after it (last CTA)
        int* done;      // [2 * B] arrival counters: zero before a launch, zero after it (8th merge task of (r, c))
        int* err;       // [1] set to 1 when a kv_len exceeds nbcap * 32 (clamped); never reset here
        int* fm;        // [64 + 2 * B] merge task / exit counters ([0], [1]) and passed-wait counts ([64 + 2 r + c]):
                        // zero before a launch, zero after it
        float* part_o;  // [B * nchunks * 2 * 2 * 8 * 512]
        float* part_ml; // [B * nchunks * 2 * 2 * 8 * 16]
        long long entry_bytes;         // bytes per block-table unit (the kernel's slot_bytes)
        long long koff;                // K offset of the layer from (pool + entry * entry_bytes)
        long long voff;                // V - K
        long long part_o_numel, part_ml_numel, done_numel, tickets_numel, fm_numel;
        unsigned long long gmask_bits; // die-hash address bits (bit 12 and up)
        double sm_scale;
        int B, row_stride, nbcap, chunk;
        int mode; // 0 die-local (served), 1 die-agnostic (self-test control); no other
        int steal, hint;
        int pf;   // the producer's L2 prefetch distance in blocks: 0 (none) or 2
    };

    char const* dep8_dielocal_last_error()
    {
        return g_err.c_str();
    }

    int dep8_dielocal_abi()
    {
        return kAbi;
    }

    int dep8_dielocal_sizes(int64_t* out, int n)
    {
        const int64_t v[] = {(int64_t) sizeof(DlArgs), kNPM, kStageBytes, kSt0, kSt1, kThreadsPerCta,
            (int64_t) kDynSmem, kMaxChunk, kMaxBatch, kNStats};
        int const m = (int) (sizeof(v) / sizeof(v[0]));
        for (int i = 0; i < n && i < m; ++i)
            out[i] = v[i];
        return m;
    }

    int dep8_dielocal_kernel_info(int which, int64_t* out, int n)
    {
        try
        {
            if (which != 0 && which != 1)
                throw std::runtime_error("kernel_info: which 0 (k_attnK PF 0) | 1 (k_attnK PF 2)");
            void const* f = which == 0 ? (void const*) DEP8_DL_ATTN_PF0 : (void const*) DEP8_DL_ATTN_PF2;
            set_attrs(f);
            cudaFuncAttributes fa{};
            CK(cudaFuncGetAttributes(&fa, f));
            const int64_t v[] = {fa.numRegs, (int64_t) fa.localSizeBytes, (int64_t) fa.sharedSizeBytes,
                fa.maxDynamicSharedSizeBytes, smem_optin(), fa.maxThreadsPerBlock, sms()};
            for (int i = 0; i < n && i < 7; ++i)
                out[i] = v[i];
            return 0;
        }
        catch (std::exception const& e)
        {
            g_err = e.what();
            return 1;
        }
    }

} // extern "C"

namespace dep8_dielocal
{

// The kernel arguments of one layer from the ABI block, with every check both launch forms share.
AP make_ap(DlArgs const* x, long long dly)
{
    AP a{};
    a.pool = reinterpret_cast<uint8_t const*>(x->pool);
    a.slots = x->table;
    a.kvlen = x->kv_lens;
    a.q = reinterpret_cast<__nv_bfloat16 const*>(x->q);
    a.slot_bytes = x->entry_bytes;
    a.koff = x->koff;
    a.voff = x->voff;
    a.B = x->B;
    a.nbmax = x->row_stride;
    a.nbcap = x->nbcap;
    a.chunk = x->chunk;
    a.nchunks = a.chunk > 0 ? (a.nbcap + a.chunk - 1) / a.chunk : 0;
    a.mode = x->mode;
    a.steal = x->steal;
    a.st0 = kSt0;
    a.st1 = kSt1;
    a.hint = x->hint;
    a.cover = 0;
    a.pdl = 0;
    a.par = x->par;
    a.dtab = x->dtab;
    a.page0 = (unsigned long long) x->pool >> 21;
    a.gmask = (unsigned) (x->gmask_bits >> 12);
    a.tickets = reinterpret_cast<unsigned long long*>(x->tickets);
    a.part_o = x->part_o;
    a.part_ml = x->part_ml;
    a.sl2 = (float) (x->sm_scale * 1.4426950408889634);
    a.cnt = nullptr;
    a.xo = nullptr;
    a.stats = nullptr;
    a.done = x->done;
    a.err = x->err;
    a.dly = dly;
    if (a.B < 1 || a.B > kMaxBatch)
        throw std::runtime_error("batch must be 1.." + std::to_string(kMaxBatch));
    if (!a.pool || !a.slots || !a.kvlen || !a.q || !x->out || !a.par || !a.dtab || !a.tickets || !a.done || !a.part_o
        || !a.part_ml)
        throw std::runtime_error("a null pointer argument");
    if ((unsigned long long) x->pool & ((2ull << 20) - 1))
        throw std::runtime_error("pool base must be 2 MiB aligned");
    if (a.chunk < 1 || a.chunk > kMaxChunk)
        throw std::runtime_error("chunk must be 1..128 (compact block list)");
    if (a.nbcap < 1 || a.nbcap > a.nbmax)
        throw std::runtime_error("nbcap must be 1..row_stride");
    if (a.nbmax > 65535)
        throw std::runtime_error("row stride above 65,535 (16-bit block index of the compact list)");
    if (a.nchunks * 2 > kNPM)
        throw std::runtime_error("more than 72 partials per (request, class): nbcap above 36 chunks");
    if (x->part_o_numel < (long long) a.B * a.nchunks * 2 * 2 * kNcw * 512)
        throw std::runtime_error("part_o too small");
    if (x->part_ml_numel < (long long) a.B * a.nchunks * 2 * 2 * kNcw * 16)
        throw std::runtime_error("part_ml too small");
    if (x->done_numel < (long long) a.B * 2)
        throw std::runtime_error("done too small");
    if (x->tickets_numel < 96)
        throw std::runtime_error("tickets too small");
    if (a.koff % 32768 || a.voff % 32768 || a.slot_bytes % 32768 || a.slot_bytes <= 0)
        throw std::runtime_error("koff / voff / entry_bytes must be 32 KiB multiples");
    if (a.mode < 0 || a.mode > 1)
        throw std::runtime_error("mode 0|1");
    if (a.steal != 1)
        throw std::runtime_error("steal must be 1 (the epilogue waits only for items already claimed)");
    return a;
}

void check_smem(void const* f)
{
    set_attrs(f);
    cudaFuncAttributes fa{};
    CK(cudaFuncGetAttributes(&fa, f));
    if ((long long) kDynSmem + (long long) fa.sharedSizeBytes > smem_optin())
        throw std::runtime_error("4 + 3 stages need " + std::to_string(kDynSmem + fa.sharedSizeBytes)
            + " B smem > opt-in " + std::to_string(smem_optin()));
}

// One layer, the served form: k_attnK (plain launch, one CTA per SM). Its CTAs, once both pipes are done (every item
// claimed: steal 1), merge the partials of (request, head) tasks in an epilogue that waits on done[r][c]; the counters
// are left zero for the next launch. No memset node, no merge kernel, no PDL attribute, and a.pdl 0: the kernel never
// executes griddepcontrol.launch_dependents. Its successor reads `out`, so it must wait for this grid's completion:
// in the served graph it is a plain launch (norm_gate_retiled), a full edge.
void launch_k(DlArgs const* x, void* stream, KFn attn, long long dly)
{
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    AP a = make_ap(x, dly);
    if (!x->fm || x->fm_numel < kFmWaits + 2LL * a.B)
        throw std::runtime_error("fm counters missing or too small");
    k2::KX kx{};
    kx.ord = 0;
    kx.fm = x->fm;
    kx.out = reinterpret_cast<__nv_bfloat16*>(x->out);
    kx.tl = nullptr;
    check_smem((void const*) attn);
    attn<<<sms(), kThreadsPerCta, kDynSmem, s>>>(a, kx);
    CK(cudaGetLastError());
}

KFn served_kernel(int pf)
{
    if (pf == 0)
        return &DEP8_DL_ATTN_PF0;
    if (pf == 2)
        return &DEP8_DL_ATTN_PF2;
    throw std::runtime_error("pf must be 0 or 2 (the instantiated prefetch distances)");
}

} // namespace dep8_dielocal

extern "C"
{

    int dep8_dielocal_attn(DlArgs const* x, void* stream)
    {
        try
        {
            launch_k(x, stream, served_kernel(x->pf), 0);
            return 0;
        }
        catch (std::exception const& e)
        {
            g_err = e.what();
            return 1;
        }
    }

    int dep8_dielocal_learn(void const* base, long long nbytes, unsigned long long gmask_bits, int probers_per_die,
        long long boot_pages, float* flush, long long flush_floats, uint8_t* par_out, long long par_len,
        uint8_t* dtab_out, double* stats, int nstats, void* stream)
    {
        try
        {
            if (nstats < kNStats)
                throw std::runtime_error("stats buffer shorter than " + std::to_string(kNStats));
            const Flush f{flush, (size_t) std::max<long long>(flush_floats, 0), reinterpret_cast<cudaStream_t>(stream)};
            learn_impl(reinterpret_cast<uint8_t const*>(base), nbytes, gmask_bits, probers_per_die, boot_pages, f,
                par_out, par_len, dtab_out, stats);
            return 0;
        }
        catch (std::exception const& e)
        {
            g_err = e.what();
            return 1;
        }
    }

    // lat_out: [n][2] int64 cycles (a, a + delta) from SM `target`; offs: device int64 offsets from base.
    int dep8_dielocal_probe_pairs(void const* base, long long const* offs, int n, long long delta, int target,
        long long* lat_out, float* flush, long long flush_floats, void* stream)
    {
        try
        {
            cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
            const Flush f{flush, (size_t) std::max<long long>(flush_floats, 0), s};
            int* d_claims = nullptr;
            uint32_t* d_lat = nullptr;
            CK(cudaMalloc(&d_claims, 1024 * 4));
            CK(cudaMalloc(&d_lat, (size_t) std::max(n, 1) * 2 * 4));
            CK(cudaMemsetAsync(d_claims, 0, 1024 * 4, s));
            CK(cudaMemsetAsync(d_lat, 0xff, (size_t) std::max(n, 1) * 2 * 4, s));
            f();
            for (int attempt = 0; attempt < 20; ++attempt)
            {
                k_probe_pairs<<<sms() * 4, 32, 0, s>>>(
                    reinterpret_cast<uint8_t const*>(base), offs, n, delta, target, d_claims, d_lat, 0u);
                CK(cudaGetLastError());
                int cl = 0;
                CK(cudaMemcpyAsync(&cl, d_claims + target, 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                if (cl)
                    break;
            }
            std::vector<uint32_t> h((size_t) std::max(n, 1) * 2);
            CK(cudaMemcpyAsync(h.data(), d_lat, h.size() * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            CK(cudaFree(d_claims));
            CK(cudaFree(d_lat));
            for (int i = 0; i < 2 * n; ++i)
                lat_out[i] = h[i];
            return 0;
        }
        catch (std::exception const& e)
        {
            g_err = e.what();
            return 1;
        }
    }

} // extern "C"

#ifdef DEP8_DIELOCAL_TEST_KERNELS
// Test build only (library.build(test=True) defines DEP8_DIELOCAL_TEST_KERNELS; the served library never carries
// these).
namespace dep8_dielocal
{

// the two-kernel form: memset tickets + counters, k_attnD (plain launch),
// k_merge11<5> (PDL launch); then two more memsets that put the counter block back to the zero state k_attnK expects
// (k_attnD leaves the tickets and k_merge11 the arrival counters at their final values).
void launch_s6a(DlArgs const* x, void* stream, AttnFn attn, MergeFn merge)
{
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    AP a = make_ap(x, 0);
    a.pdl = 1;
    check_smem((void const*) attn);
    CUtensorMap m2{}, m4{}; // DP 0 issues bulk copies: the tensor maps are never read
    CK(cudaMemsetAsync(a.tickets, 0, 3 * 256, s));
    CK(cudaMemsetAsync(a.done, 0, (size_t) a.B * 2 * 4, s));
    attn<<<sms(), kThreadsPerCta, kDynSmem, s>>>(a, m2, m4);
    CK(cudaGetLastError());
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(a.B, kHkv);
    cfg.blockDim = dim3(512);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    float const* po = a.part_o;
    float const* pm = a.part_ml;
    int const* dn = a.done;
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(x->out);
    int Bv = a.B, nc = a.nchunks, target = 2 * a.nchunks * kNcw;
    CK(cudaLaunchKernelEx(&cfg, merge, po, pm, Bv, nc, o, dn, target));
    CK(cudaGetLastError());
    CK(cudaMemsetAsync(a.tickets, 0, 3 * 256, s));
    CK(cudaMemsetAsync(a.done, 0, (size_t) a.B * 2 * 4, s));
}

} // namespace dep8_dielocal

// The delayed-producer test of the epilogue's wait: k_attnK with DBG 1 makes request 0's consumer warps spin `dly`
// clock cycles before storing their partials. `merge_wait` 1 runs the served wait (FMW 1: the epilogue waits on
// done[r][c] and resets it); 0 runs FMW 0 (no wait: the negative control, which must read stale partials under the
// delay; it neither waits on nor resets done, so done is zeroed before and after it here).
extern "C" int dep8_dielocal_attn_delayed(DlArgs const* x, void* stream, long long dly, int merge_wait)
{
    try
    {
        if (x->pf != 0 && x->pf != 2)
            throw std::runtime_error("pf must be 0 or 2");
        KFn f = nullptr;
        if (merge_wait && x->pf == 2)
            f = k2::k_attnK<kSt0, 2, 0, 0, 0, 1, 1, 1, 0>;
        else if (merge_wait)
            f = k2::k_attnK<kSt0, 0, 0, 0, 0, 1, 1, 1, 0>;
        else if (x->pf == 2)
            f = k2::k_attnK<kSt0, 2, 0, 0, 0, 1, 0, 1, 0>;
        else
            f = k2::k_attnK<kSt0, 0, 0, 0, 0, 1, 0, 1, 0>;
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        if (!merge_wait)
            CK(cudaMemsetAsync(x->done, 0, (size_t) x->B * 2 * 4, s));
        launch_k(x, stream, f, dly);
        if (!merge_wait)
            CK(cudaMemsetAsync(x->done, 0, (size_t) x->B * 2 * 4, s));
        return 0;
    }
    catch (std::exception const& e)
    {
        g_err = e.what();
        return 1;
    }
}

extern "C" int dep8_dielocal_attn_s6a(DlArgs const* x, void* stream)
{
    try
    {
        launch_s6a(x, stream, k_attnD<0, 1, 1, 1, 1, kSt0, kSt1, 1, 0, 1, 1>, k_merge11<5>);
        return 0;
    }
    catch (std::exception const& e)
    {
        g_err = e.what();
        return 1;
    }
}
#endif
