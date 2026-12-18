// swaf.cu -- the dep8 swa_persist kernel: one launch per sliding-window (SWA) decode layer of Muse Spark Open DEP8
// (sm_107a), behind the C ABI at the end of this file (bound by library.py with ctypes).
//
// k_swaf = q/k RMSNorm + q pre-scale + RoPE (GPT-J) + e4m3 Q + K/V append at slot L-1 (the statements of the catalog
// preattn_prep followed by the thop preprocess, so the e4m3 Q and the appended bytes are the served bytes) +
// sliding-window attention over the window pages + in-kernel merge of a (request, KV head) split over two CTAs + the
// output norm-gate (norm_gate_retiled's arithmetic and summation tree).
//
// Port of the research kernel k_swaf. The
// arithmetic, the work split, the data path and the merge protocol are that kernel's, statement for statement; three
// things differ:
//   1. the piece table holds kMaxP = 320 pieces per CTA (the study's held 8 and refused a CTA with more: one short
//   request
//      among long ones, or several short requests, left output rows unwritten and could leave a cross-CTA counter set).
//      A CTA's pieces are at most its unit range, and the range is at most max(2 * maxpages, ceil(B * 16 * maxpages /
//      grid)) units (pieces_bound below), so no batch the launcher accepts is
//      refused: the launcher checks the bound, and a CTA that would exceed the table traps (unreachable). The table is
//      filled in place (the study built it in per-thread arrays and copied it); the processing order is the study's:
//      the pieces split with a neighbour CTA first, then the whole ones in unit order.
//   2. an optional launch counter (Params::launches): CTA 0's merge warp adds 1 after its griddepcontrol.wait, so every
//      launch -- CUDA-graph replays included -- is counted on the device (the fast path's engagement evidence).
//   3. no torch extension: the C ABI below; the test-only entries (the norm-gate epilogue alone, the delayed PDL
//   producer,
//      the no-wait control flag) exist only in the test build (DEP8_SWAF_TEST_KERNELS; the served build defines
//      SWAF_NO_TEST_PATHS).
//
// Shape: 128 q heads / 16 KV heads (GQA 8), head dim 64, e4m3 paged KV (32-token pages, entry = [16 heads][32 tok][64
// B] = 32 KiB, K and V entry per page from the block table), window W, kv scale 1. Inputs: qkv [B][18432] bf16
// (checkpoint order: [q0|gate0|...|q127|gate127|k0..k15|v0..v15]), RoPE table fp32 [pos][2][32], positions [B] int32,
// seq_lens [B] (L = kv length incl. the new token), block table int32 with strides. Output: out [B][8192] bf16 =
// norm_gate(attention).
//
// Work split (persistent, grid = #SMs, 1 CTA/SM): units = (request b, KV head h, window page p), b-major, h, p. N
// units; G' = min(grid, max(1, N / maxpages)) CTAs take contiguous balanced ranges, so an item (b,h) spans at most 2
// CTAs. A CTA's units form <= kMaxP pieces (runs of one item). Pieces split with a neighbour CTA are processed first.
// Units go round-robin to the 16 consumer warps (one (b,h,page) per warp: S^T = K Q^T, O^T = V^T P^T with mma.sync f16,
// K/V e4m3 -> f16 exact, f32 online softmax in the log2 domain with a lazy reference max, P = 2^(s c - m c + 8) in
// f16). After a piece: each warp writes its f32 partial to smem, a named barrier, warps 0..7 merge head w over the 16
// partials (fixed order), then either the norm-gate epilogue (whole item) or the cross-CTA protocol (split item: write
// partial, fence, atomic; the second arriver merges in page order and runs the epilogue). Producer warps: all KV loads
// (cached tokens) are issued before griddepcontrol.wait; slot L-1 of the last page is patched in shared memory by the
// consuming warp with the bytes this kernel appends.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace
{

constexpr int kHkv = 16, kHq = 128, kD = 64, kPage = 32;
constexpr int kQkvW = 18432;                       // projection row width
constexpr int kKOff = 2 * kHq * kD;                // 16384: k heads start
constexpr int kVOff = kKOff + kHkv * kD;           // 17408
constexpr int kEnt = 32768;                        // one K or V entry (16 heads x 32 tokens x 64 B)
constexpr int kHeadBytes = 2048;                   // one head of an entry
constexpr int kUnitBytes = 4096;                   // K head + V head of one page
constexpr int kNCW = 16;                           // consumer warps
constexpr int kMaxB = 64;
constexpr int kMaxP = 320;                         // pieces per CTA (>= pieces_bound at kMaxB and the served shape)
constexpr int kMaxRing = 48;
constexpr int kPartBytes = 8 * 64 * 4 + 8 * 4 * 2; // one global (cross-CTA) partial: O[8][64] f32, m[8], l[8]
constexpr int kPS = 8 * 64 * 2 + 8 * 4 * 2;        // one warp's smem partial: O/l [8][64] f16, m[8], l[8] f32
constexpr int kBatch = 4;                          // pieces whose partials / prep live in smem at once

__device__ __forceinline__ uint32_t su32(void const* p)
{
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void mbar_init(uint32_t b, int c)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t b)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph)
{
    asm volatile(
        "{\n.reg .pred P1;\nWAIT1:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra WAIT1;\n}\n" ::"r"(b),
        "r"(ph)
        : "memory");
}

__device__ __forceinline__ void bulk_g2s(uint32_t dst, void const* src, uint32_t bytes, uint32_t bar, uint64_t pol)
{
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
            "r"(dst),
        "l"(src), "r"(bytes), "r"(bar), "l"(pol)
        : "memory");
}

__device__ __forceinline__ void gdc_wait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void gdc_launch()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// griddepcontrol.wait of the consumer and merge warps. flags bit 3 (test only: a negative control) skips it; a
// build with -DSWAF_NO_TEST_PATHS has no such path (the SASS pre-wait map is taken on that build).
#ifdef SWAF_NO_TEST_PATHS
#define SWAF_WAIT(P) gdc_wait()
#else
#define SWAF_WAIT(P)                                                                                                   \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!((P).flags & 8))                                                                                          \
            gdc_wait();                                                                                                \
    } while (0)
#endif
__device__ __forceinline__ void named_sync(int id, int n)
{
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ uint32_t e2h(uint32_t w)
{ // 2 x e4m3 (low 16 bits) -> f16x2, exact
    uint32_t r;
    const uint16_t s = (uint16_t) (w & 0xFFFFu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(s));
    return r;
}

__device__ __forceinline__ uint32_t f2h2(float lo, float hi)
{
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s)
{
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}

__device__ __forceinline__ void hmma4(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t movt(uint32_t x)
{
    uint32_t r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// ---- the exact statements of the catalog preattn_prep (fp32 ops pinned; FTZ only where it pins it)
__device__ __forceinline__ float rsqrt_approx_ftz(float x)
{
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mul_ftz(float a, float b)
{
    float y;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float fma_ftz(float a, float b, float c)
{
    float y;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
    return y;
}

__device__ __forceinline__ float mul_rn(float a, float b)
{
    float y;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float add_rn(float a, float b)
{
    float y;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float bf16r(float x)
{
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint8_t to_e4m3(float x)
{ // cvt.rn.satfinite.e4m3x2.f32 of one value
    return (uint8_t) (__nv_cvt_float2_to_fp8x2(make_float2(x, 0.f), __NV_SATFINITE, __NV_E4M3) & 0xFFu);
}

// ---- norm_gate_retiled's arithmetic for one 64-wide head: lane j holds dims j (x0, g0) and j + 32 (x1, g1).
// Sum tree: within each 32-channel half a butterfly at distances 16, 8, 4, 2, 1 (s[j] + s[j+16], ...), then half0 +
// half1. NGV selects the variance/rsqrt/sigmoid statement set (set from the dumped Triton PTX).
__device__ __forceinline__ float div_full(float a, float b)
{
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float add_rn_ftz(float a, float b)
{
    float y;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

// Statements of _norm_gate_retiled_kernel's PTX: s = mul.f32 x*x; adds add.f32;
// variance = div.full.f32(sum, 64); rsqrt.approx.ftz.f32(eps + variance); normed = cvt.rn.bf16(mul.f32(rs, x));
// sigmoid = div.full.f32(1, add.f32(ex2.approx.f32(mul.f32(g, -log2e)), 1)) -> cvt.rn.bf16; out = mul.bf16x2(normed,
// sig).
__device__ __forceinline__ float ng_sigmoid(float g)
{
    float t = mul_rn(g, __int_as_float(0xBFB8AA3B));
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
    return div_full(1.f, add_rn(e, 1.f));
}

__device__ __forceinline__ __nv_bfloat16 bf16_mul(__nv_bfloat16 a, __nv_bfloat16 b)
{
    uint32_t r;
    const uint32_t ua = (uint32_t) __bfloat16_as_ushort(a), ub = (uint32_t) __bfloat16_as_ushort(b);
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(ua), "r"(ub));
    return __ushort_as_bfloat16((unsigned short) (r & 0xFFFFu));
}

__device__ __forceinline__ void norm_gate_pair(
    float x0, float x1, float g0, float g1, float eps, __nv_bfloat16& y0, __nv_bfloat16& y1)
{
    float s0 = mul_rn(x0, x0), s1 = mul_rn(x1, x1);
#pragma unroll
    for (int o = 16; o; o >>= 1)
    {
        s0 = add_rn(s0, __shfl_xor_sync(0xffffffffu, s0, o));
        s1 = add_rn(s1, __shfl_xor_sync(0xffffffffu, s1, o));
    }
    float const tot = add_rn(s0, s1);
    float const var = div_full(tot, 64.f);
    float const rs = rsqrt_approx_ftz(add_rn(eps, var));
    const __nv_bfloat16 n0 = __float2bfloat16_rn(mul_rn(rs, x0)), n1 = __float2bfloat16_rn(mul_rn(rs, x1));
    const __nv_bfloat16 q0 = __float2bfloat16_rn(ng_sigmoid(g0)), q1 = __float2bfloat16_rn(ng_sigmoid(g1));
    y0 = bf16_mul(n0, q0);
    y1 = bf16_mul(n1, q1);
}

struct Params
{
    __nv_bfloat16 const* qkv;
    int qkv_stride;
    float const* cos_sin; // [pos][2][32] or null (NoPE: not supported here)
    int const* positions; // [B] or null (then L-1)
    int const* seq_lens;  // [B] L
    int const* bt;
    int bt_sb;
    int bt_skv;    // bt[b*bt_sb + kv*bt_skv + page]
    uint8_t* pool; // layer view base
    int B, W, maxpages;
    float eps_qk, q_scale, c, bmm2, eps_o;
    __nv_bfloat16* out;      // [B][8192]
    float* ws;               // [B*16][2][kPartBytes/4]
    int* cnt;                // [B*16], zero at start, reset by the merger
    uint8_t* dbg_q8;         // [B][128][64] or null
    __nv_bfloat16* dbg_attn; // [B][8192] pre-norm-gate or null
    int ring;                // slots
    int flags;    // bit0: trigger dependents after the last unit; bit1: lazy max; bit2: data path only; bit3: no wait
                  // (test); bit4: LDGSTS producers
    unsigned* xo; // data-path-only mode (flags bit 2): XOR of the bytes read, or null
    unsigned long long* launches; // + 1 per launch by CTA 0's merge warp after its griddepcontrol.wait, or null
};

// smem layout (dynamic): ring | partials (kBatch x 16 x kPS) | per-item prep (kBatch x: q8 512, gate 1024, newk 64,
// newv 64)
constexpr int kItemBytes = 512 + 1024 + 64 + 64;
constexpr int kMaxItems = kBatch;

// merge the 16 consumer warps' f16 partials of one piece slot for head hd; lane j: dims j, j + 32. Fixed order (warp
// 0..15). Returns the piece's (M, S, o) with o = sum_w wt_w O_w / S, wt_w = l_w 2^((m_w - M) c), S = sum_w wt_w.
__device__ __forceinline__ void merge16(
    uint8_t const* partp, int slot, int hd, int lane, float c, float& M, float& S, float& o0, float& o1)
{
    uint8_t const* base = partp + (size_t) slot * kNCW * kPS;
    M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < kNCW; ++w2)
        M = fmaxf(M, reinterpret_cast<float const*>(base + w2 * kPS + 1024)[hd]);
    float s = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int w2 = 0; w2 < kNCW; ++w2)
    {
        uint8_t const* q = base + w2 * kPS;
        float const mm = reinterpret_cast<float const*>(q + 1024)[hd],
                    ll = reinterpret_cast<float const*>(q + 1056)[hd];
        float const wt = (mm == -INFINITY) ? 0.f : ll * ex2((mm - M) * c);
        __half const* oh = reinterpret_cast<__half const*>(q);
        s += wt;
        a0 = fmaf(wt, __half2float(oh[hd * 64 + lane]), a0);
        a1 = fmaf(wt, __half2float(oh[hd * 64 + 32 + lane]), a1);
    }
    S = s;
    float const is = s > 0.f ? 1.f / s : 0.f;
    o0 = a0 * is;
    o1 = a1 * is;
}

// attention output of q head 8h+hd (normalized, f32; lane j: dims j, j + 32) -> bf16 (as an FMHA would store it) ->
// norm-gate
__device__ __forceinline__ void epilogue(
    Params const& P, uint8_t const* ip, int b, int h, int hd, int lane, float a0, float a1)
{
    const __nv_bfloat16 x0b = __float2bfloat16_rn(a0 * P.bmm2), x1b = __float2bfloat16_rn(a1 * P.bmm2);
    int const qh = 8 * h + hd;
    if (P.dbg_attn)
    {
        P.dbg_attn[(size_t) b * (kHq * kD) + qh * kD + lane] = x0b;
        P.dbg_attn[(size_t) b * (kHq * kD) + qh * kD + 32 + lane] = x1b;
    }
    __nv_bfloat16 const* gt = reinterpret_cast<__nv_bfloat16 const*>(ip + 512 + hd * 128);
    __nv_bfloat16 y0, y1;
    norm_gate_pair(__bfloat162float(x0b), __bfloat162float(x1b), __bfloat162float(gt[lane]),
        __bfloat162float(gt[32 + lane]), P.eps_o, y0, y1);
    P.out[(size_t) b * (kHq * kD) + qh * kD + lane] = y0;
    P.out[(size_t) b * (kHq * kD) + qh * kD + 32 + lane] = y1;
}

template <int NPW>
__global__ void __launch_bounds__((kNCW + NPW + 1) * 32, 1) k_swaf(Params P)
{
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ __align__(8) uint64_t full[kMaxRing], empty[kMaxRing];
    __shared__ int s_cu[kMaxB + 1], s_np[kMaxB], s_first[kMaxB], s_len[kMaxB], s_lo[kMaxB];
    // pieces in processing order: item b, h, page range [p0, p1) (window page offsets), seq start, split side (0 none,
    // 1 the item continues in the previous CTA (this piece = later pages), 2 continues in the next CTA (this piece =
    // earlier pages))
    __shared__ int s_pb[kMaxP], s_ph[kMaxP], s_pp0[kMaxP], s_pp1[kMaxP], s_pseq[kMaxP + 1], s_psplit[kMaxP], s_np_cta;
    __shared__ int s_done[kMaxP];
    __shared__ int s_mdone;
    __shared__ int s_sready[2];
    __shared__ float s_sp[2][8][66]; // merged split pieces: per head o[64], M, S
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const ring = P.ring;
    uint8_t* ringp = smem;
    uint8_t* partp = smem + (size_t) ring * kUnitBytes;
    uint8_t* itemp = smem + (size_t) ring * kUnitBytes + (size_t) kBatch * kNCW * kPS;

    // ---- request table (seq_lens and the block table are prepared before the step: read before griddepcontrol.wait)
    if (warp == 0)
    {
        int carry = 0;
        for (int b0 = 0; b0 < P.B; b0 += 32)
        {
            int const b = b0 + lane;
            int n = 0;
            if (b < P.B)
            {
                int const L = P.seq_lens[b];
                int const lo = max(L - P.W, 0);
                int const fp = lo >> 5, lp = (L - 1) >> 5;
                n = L > 0 ? lp - fp + 1 : 0;
                s_len[b] = L;
                s_lo[b] = lo;
                s_first[b] = fp;
                s_np[b] = n;
            }
            int x = n * kHkv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                int const y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o)
                    x += y;
            }
            if (b < P.B)
                s_cu[b + 1] = carry + x;
            carry += __shfl_sync(0xffffffffu, x, 31);
        }
        if (lane == 0)
            s_cu[0] = 0;
    }
    if (threadIdx.x == 64)
    {
        for (int i = 0; i < kMaxP; ++i)
            s_done[i] = 0;
        s_mdone = 0;
        s_sready[0] = s_sready[1] = 0;
    }
    if (threadIdx.x == 32)
    {
        for (int s = 0; s < ring; ++s)
        {
            mbar_init(su32(&full[s]), (P.flags & 16) ? 32 : 1);
            mbar_init(su32(&empty[s]), 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    int const N = s_cu[P.B];
    int G = (int) gridDim.x;
    G = min(G, max(1, N / P.maxpages));
    int const cta = blockIdx.x;
    if (cta >= G || N == 0)
    {
        if (P.flags & 1)
            gdc_launch();
        return;
    }
    long long const U0 = (long long) cta * N / G, U1 = (long long) (cta + 1) * N / G;

    // ---- pieces of [U0, U1), split ones first. Only the first piece can continue in the previous CTA (split side 1)
    // and only the last in the next (side 2); the order is the study's: the split ones first, then the whole ones in
    // unit order.
    if (threadIdx.x == 0)
    {
        int np = 0;
        long long u = U0;
        int b = 0;
        while (u < U1)
        {
            while (s_cu[b + 1] <= u)
                ++b;
            int const npg = s_np[b];
            int const h = (int) ((u - s_cu[b]) / npg);
            long long const istart = s_cu[b] + (long long) h * npg, iend = istart + npg;
            long long const e = min(iend, U1);
            if (np == kMaxP)
                __trap(); // unreachable: pieces <= U1 - U0 <= pieces_bound, which the launcher checks <= kMaxP
            s_pb[np] = b;
            s_ph[np] = h;
            s_pp0[np] = (int) (u - istart);
            s_pp1[np] = (int) (e - istart);
            s_psplit[np] = (istart < U0) ? 1 : ((iend > U1) ? 2 : 0);
            ++np;
            u = e;
        }
        if (np > 1 && s_psplit[np - 1] != 0)
        { // the last piece goes right after the first split one (or first)
            int const at = s_psplit[0] != 0 ? 1 : 0;
            int const tb = s_pb[np - 1], th = s_ph[np - 1], t0 = s_pp0[np - 1], t1 = s_pp1[np - 1],
                      ts = s_psplit[np - 1];
            for (int i = np - 1; i > at; --i)
            {
                s_pb[i] = s_pb[i - 1];
                s_ph[i] = s_ph[i - 1];
                s_pp0[i] = s_pp0[i - 1];
                s_pp1[i] = s_pp1[i - 1];
                s_psplit[i] = s_psplit[i - 1];
            }
            s_pb[at] = tb;
            s_ph[at] = th;
            s_pp0[at] = t0;
            s_pp1[at] = t1;
            s_psplit[at] = ts;
        }
        int seq = 0;
        for (int i = 0; i < np; ++i)
        {
            s_pseq[i] = seq;
            seq += s_pp1[i] - s_pp0[i];
        }
        s_pseq[np] = seq;
        s_np_cta = np;
    }
    __syncthreads();
    int const npc = s_np_cta;
    int const nseq = s_pseq[npc];

    if (warp >= kNCW && warp < kNCW + NPW)
    { // ------------------------------------- producers (all loads pre-wait)
        // NPW producer warps; warp pw issues seq k = pw, pw + NPW, ...; slot = k % ring kept incrementally (no
        // division). flags bit 4: LDGSTS mode (every lane copies 16 B chunks with cp.async, then
        // cp.async.mbarrier.arrive.noinc on the slot's full barrier, count 32); otherwise lane 0 issues two
        // cp.async.bulk (TMA) copies with expect_tx.
        int const pw = warp - kNCW;
        bool const ldgsts = (P.flags & 16) != 0;
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        int const nmine = nseq > pw ? (nseq - pw + NPW - 1) / NPW : 0;
        int pc = 0, s = pw, wrap = 0;
        for (int j0 = 0; j0 < nmine; j0 += 32)
        {
            int const k = pw + NPW * (j0 + lane);
            uint8_t const* ksrc = nullptr;
            uint8_t const* vsrc = nullptr;
            if (j0 + lane < nmine)
            {
                while (s_pseq[pc + 1] <= k)
                    ++pc;
                int const b = s_pb[pc], h = s_ph[pc];
                int const page = s_first[b] + s_pp0[pc] + (k - s_pseq[pc]);
                int const* row = P.bt + (size_t) b * P.bt_sb;
                long long const ke = __ldg(row + page), ve = __ldg(row + P.bt_skv + page);
                ksrc = P.pool + ke * kEnt + h * kHeadBytes;
                vsrc = P.pool + ve * kEnt + h * kHeadBytes;
            }
            int const cnt = min(32, nmine - j0);
            for (int i = 0; i < cnt; ++i)
            {
                unsigned long long const ka = __shfl_sync(0xffffffffu, (unsigned long long) ksrc, i);
                unsigned long long const va = __shfl_sync(0xffffffffu, (unsigned long long) vsrc, i);
                if (wrap > 0)
                    mbar_wait(su32(&empty[s]), (uint32_t) (wrap & 1) ^ 1u);
                const uint32_t dst = su32(ringp + (size_t) s * kUnitBytes);
                if (!ldgsts)
                {
                    if (lane == 0)
                    {
                        mbar_expect(su32(&full[s]), kUnitBytes);
                        bulk_g2s(dst, (void const*) ka, kHeadBytes, su32(&full[s]), pol);
                        bulk_g2s(dst + kHeadBytes, (void const*) va, kHeadBytes, su32(&full[s]), pol);
                    }
                }
                else
                {
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        int const c16 = 16 * (lane + 32 * q);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + c16), "l"(ka + c16)
                                     : "memory");
                        asm volatile(
                            "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + kHeadBytes + c16), "l"(va + c16)
                            : "memory");
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(&full[s]))
                                 : "memory");
                }
                s += NPW;
                if (s >= ring)
                {
                    s -= ring;
                    ++wrap;
                }
            }
        }
        return;
    }

    // ---- merge warp: cross-CTA protocol of the (<= 2) pieces split with a neighbour CTA. The 16 consumer warps merge
    // their partials of a split piece (in parallel, one head each) right after its units, store the piece partial to
    // the global workspace and to smem, and count s_sready[pc]; this warp then does fence + atomic and, as the item's
    // second arriver, merges the two pieces in page order and runs the epilogue, while the consumers stream the
    // remaining pieces.
    if (warp == kNCW + NPW)
    {
        if (P.flags & 4)
            return;
        SWAF_WAIT(
            P); // it only ever runs after the consumers' wait (s_sready); the wait keeps its stores post-wait in SASS
        if (cta == 0 && lane == 0 && P.launches)
            atomicAdd(P.launches, 1ull); // the launch counter (post-wait store)
        for (int pc = 0; pc < min(npc, 2); ++pc)
        {
            int const split = s_psplit[pc];
            if (!split)
                break;
            while (*reinterpret_cast<int volatile*>(&s_sready[pc]) < 8)
                __nanosleep(100);
            __threadfence_block();
            __threadfence();
            int const b = s_pb[pc], h = s_ph[pc];
            int const item = b * kHkv + h;
            int const mine
                = (split == 2) ? 0 : 1; // piece index 0 = earlier pages (split side 2), 1 = later pages (side 1)
            int old = 0;
            if (lane == 0)
                old = atomicAdd(P.cnt + item, 1);
            old = __shfl_sync(0xffffffffu, old, 0);
            if (old == 0)
                continue; // first arriver: the other CTA finishes the item
            __threadfence();
            float const* wo = P.ws + (size_t) item * 2 * (kPartBytes / 4) + (1 - mine) * (kPartBytes / 4);
            uint8_t const* ip = itemp + (size_t) pc * kItemBytes;
            float om[8], os[8], p0[8], p1[8];
#pragma unroll
            for (int hd = 0; hd < 8; ++hd)
            { // all loads first (one L2 round trip)
                om[hd] = __ldcg(wo + 512 + hd);
                os[hd] = __ldcg(wo + 520 + hd);
                p0[hd] = __ldcg(wo + hd * 64 + lane);
                p1[hd] = __ldcg(wo + hd * 64 + 32 + lane);
            }
#pragma unroll
            for (int hd = 0; hd < 8; ++hd)
            {
                float const* sp = s_sp[pc][hd];
                float const hM = sp[64], hS = sp[65], h0 = sp[lane], h1 = sp[32 + lane];
                float const mA = mine == 0 ? hM : om[hd], sA = mine == 0 ? hS : os[hd];
                float const aA0 = mine == 0 ? h0 : p0[hd], aA1 = mine == 0 ? h1 : p1[hd];
                float const mB = mine == 0 ? om[hd] : hM, sB = mine == 0 ? os[hd] : hS;
                float const aB0 = mine == 0 ? p0[hd] : h0, aB1 = mine == 0 ? p1[hd] : h1;
                float const MM = fmaxf(mA, mB);
                float const wA = (mA == -INFINITY) ? 0.f : sA * ex2((mA - MM) * P.c);
                float const wB = (mB == -INFINITY) ? 0.f : sB * ex2((mB - MM) * P.c);
                float const iw = 1.f / (wA + wB);
                epilogue(P, ip, b, h, hd, lane, fmaf(wB, aB0, wA * aA0) * iw, fmaf(wB, aB1, wA * aA1) * iw);
            }
            if (lane == 0)
                P.cnt[item] = 0; // reset for the next launch (only this CTA touches it now)
        }
        __threadfence_block();
        *reinterpret_cast<int volatile*>(&s_mdone) = 1;
        return;
    }

    // -------------------------------------------------------------------------------------- consumers
    SWAF_WAIT(P); // flags bit 3: test-only negative control (no wait)
    if (P.flags & 4)
    {             // data path only
        unsigned acc = 0;
        for (int k = warp; k < nseq; k += kNCW)
        {
            int const s = k % ring;
            mbar_wait(su32(&full[s]), (k / ring) & 1);
            uint4 const* p4 = reinterpret_cast<uint4 const*>(ringp + (size_t) s * kUnitBytes);
#pragma unroll
            for (int j = lane; j < kUnitBytes / 16; j += 32)
            {
                const uint4 v = p4[j];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            __syncwarp();
            if (lane == 0)
                mbar_arrive(su32(&empty[s]));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
            acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0 && P.xo)
            atomicXor(P.xo, acc);
        if ((P.flags & 1))
            gdc_launch();
        return;
    }

    int const g = lane >> 2, t = lane & 3;
    bool const lazy = (P.flags & 2) != 0;
    float const c = P.c;
    float const tau = 7.f / c;
    int const qsel = (t >> 1) & 1;
    const uint32_t selA = qsel ? 0x1504u : 0x5140u, selB = qsel ? 0x3726u : 0x7362u;
    int kseq = warp; // my next seq index (round-robin over the CTA's whole unit sequence)
    for (int pb0 = 0; pb0 < npc; pb0 += kBatch)
    {
        int const pb1 = min(npc, pb0 + kBatch);
        if (pb0 > 0) // the merge warp reads batch 0's split pieces' slots: wait before overwriting them
            while (*reinterpret_cast<int volatile*>(&s_mdone) == 0)
                __nanosleep(64);
        // ---- prep: tasks (item i, head task t in 0..9: 0..7 q heads, 8 k, 9 v), 8 lanes per task, 4 tasks per warp.
        // The loop is warp-uniform (the shuffles below need every lane); statements per _preattn_prep_kernel's PTX
        // (Triton-generated): in-lane squares mul.f32, in-lane sums add.rn.ftz.f32, lane-bit sums add.f32
        // (bits 0, 1, 2), div.full.f32(sum, 64), add.f32 eps, rsqrt.approx.ftz.f32, mul.f32 + cvt.rn.bf16 (twice with
        // the q scale), RoPE mul.rn.ftz / fma.rn.ftz.
        {
            int const ntask = (pb1 - pb0) * 10;
            for (int tb = warp * 4; tb < ntask; tb += kNCW * 4)
            {
                int const tsk = tb + (lane >> 3);
                bool const act = tsk < ntask;
                int const i = act ? tsk / 10 : 0, t = act ? tsk % 10 : 0, l8 = lane & 7;
                int const b = s_pb[pb0 + i], h = s_ph[pb0 + i];
                __nv_bfloat16 const* row = P.qkv + (size_t) b * P.qkv_stride;
                uint8_t* ip = itemp + (size_t) i * kItemBytes;
                int const L = s_len[b];
                bool const owner = (s_pp1[pb0 + i] == s_np[b]); // this piece holds the item's last page: it appends
                bool const isq = t < 8, isv = t == 9;
                int const qh = 8 * h + t;
                int const in_off = isv ? kVOff + h * kD : (isq ? qh * 2 * kD : kKOff + h * kD);
                uint4 raw = make_uint4(0, 0, 0, 0);
                if (act)
                    raw = *reinterpret_cast<uint4 const*>(row + in_off + 8 * l8);
                __nv_bfloat16 const* xb = reinterpret_cast<__nv_bfloat16 const*>(&raw);
                float x[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    x[e] = __bfloat162float(xb[e]);
                float s = add_rn_ftz(mul_rn(x[0], x[0]), mul_rn(x[1], x[1]));
#pragma unroll
                for (int e = 2; e < 8; ++e)
                    s = add_rn_ftz(s, mul_rn(x[e], x[e]));
                s = add_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
                s = add_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
                s = add_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
                if (!act)
                    continue;
                if (isv)
                { // v: bf16 -> e4m3 (scale 1)
                    uint8_t v8[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        v8[e] = to_e4m3(x[e]);
                    const uint2 w = *reinterpret_cast<uint2 const*>(v8);
                    *reinterpret_cast<uint2*>(ip + 1600 + 8 * l8) = w;
                    if (owner)
                    {
                        int const page = s_first[b] + s_np[b] - 1;
                        long long const ve = P.bt[(size_t) b * P.bt_sb + P.bt_skv + page];
                        *reinterpret_cast<uint2*>(P.pool + ve * kEnt + h * kHeadBytes + ((L - 1) & 31) * kD + 8 * l8)
                            = w;
                    }
                    continue;
                }
                if (isq)
                { // gate head copy for the epilogue
                    const uint4 graw = *reinterpret_cast<uint4 const*>(row + qh * 2 * kD + kD + 8 * l8);
                    *reinterpret_cast<uint4*>(ip + 512 + t * 128 + 16 * l8) = graw;
                }
                float const inv = rsqrt_approx_ftz(add_rn(P.eps_qk, div_full(s, 64.f)));
                float const sc = isq ? P.q_scale : 1.0f;
                float y[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    y[e] = bf16r(mul_rn(sc, bf16r(mul_rn(inv, x[e]))));
                if (P.cos_sin)
                {
                    int const pos = P.positions ? P.positions[b] : L - 1;
                    float const* tab = P.cos_sin + (size_t) pos * kD + 4 * l8;
#pragma unroll
                    for (int i2 = 0; i2 < 4; ++i2)
                    {
                        float const cs = tab[i2], sn = tab[32 + i2];
                        float const ev = y[2 * i2], od = y[2 * i2 + 1];
                        y[2 * i2] = fma_ftz(ev, cs, mul_ftz(-od, sn));
                        y[2 * i2 + 1] = fma_ftz(od, cs, mul_ftz(ev, sn));
                    }
                }
                uint8_t o8[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    o8[e] = to_e4m3(bf16r(y[e]));
                const uint2 w = *reinterpret_cast<uint2 const*>(o8);
                if (isq)
                {
                    *reinterpret_cast<uint2*>(ip + t * 64 + 8 * l8) = w;
                    if (P.dbg_q8 && owner)
                        *reinterpret_cast<uint2*>(P.dbg_q8 + ((size_t) b * kHq + qh) * kD + 8 * l8) = w;
                }
                else
                {
                    *reinterpret_cast<uint2*>(ip + 1536 + 8 * l8) = w;
                    if (owner)
                    {
                        int const page = s_first[b] + s_np[b] - 1;
                        long long const ke = P.bt[(size_t) b * P.bt_sb + page];
                        *reinterpret_cast<uint2*>(P.pool + ke * kEnt + h * kHeadBytes + ((L - 1) & 31) * kD + 8 * l8)
                            = w;
                    }
                }
            }
        }
        named_sync(1, kNCW * 32);
        for (int pc = pb0; pc < pb1; ++pc)
        {
            int const b = s_pb[pc], h = s_ph[pc];
            int const L = s_len[b], lo = s_lo[b], fp = s_first[b], npg = s_np[b];
            uint8_t const* ip = itemp + (size_t) (pc - pb0) * kItemBytes;
            // Q^T B fragments from the item's e4m3 Q (q head g, dims 16t..16t+15)
            uint32_t qb[8];
            {
                const uint4 qw = *reinterpret_cast<uint4 const*>(ip + g * 64 + 16 * t);
                qb[0] = e2h(qw.x);
                qb[1] = e2h(qw.x >> 16);
                qb[2] = e2h(qw.y);
                qb[3] = e2h(qw.y >> 16);
                qb[4] = e2h(qw.z);
                qb[5] = e2h(qw.z >> 16);
                qb[6] = e2h(qw.w);
                qb[7] = e2h(qw.w >> 16);
            }
            float O[4][4];
            float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
            int const seq1 = s_pseq[pc + 1];
            for (; kseq < seq1; kseq += kNCW)
            {
                int const pw = s_pp0[pc] + (kseq - s_pseq[pc]); // window page offset within the item
                int const p = fp + pw;
                bool const first_pg = (pw == 0), last_pg = (pw == npg - 1);
                int const s = kseq % ring;
                mbar_wait(su32(&full[s]), (kseq / ring) & 1);
                uint8_t* Kp = ringp + (size_t) s * kUnitBytes;
                uint8_t* Vp = Kp + kHeadBytes;
                if (last_pg)
                { // slot L-1: the bytes this kernel appends (this warp owns the slot until it arrives on empty)
                    int const r = (L - 1) & 31;
                    if (lane < 8)
                        *reinterpret_cast<uint2*>(Kp + r * kD + 8 * lane)
                            = *reinterpret_cast<uint2 const*>(ip + 1536 + 8 * lane);
                    else if (lane < 16)
                        *reinterpret_cast<uint2*>(Vp + r * kD + 8 * (lane - 8))
                            = *reinterpret_cast<uint2 const*>(ip + 1600 + 8 * (lane - 8));
                    __syncwarp();
                }
                float sc[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    sc[mt][0] = sc[mt][1] = sc[mt][2] = sc[mt][3] = 0.f;
                    const uint4 k0 = *reinterpret_cast<uint4 const*>(Kp + (16 * mt + g) * 64 + 16 * t);
                    const uint4 k1 = *reinterpret_cast<uint4 const*>(Kp + (16 * mt + g + 8) * 64 + 16 * t);
                    hmma4(sc[mt], e2h(k0.x), e2h(k1.x), e2h(k0.x >> 16), e2h(k1.x >> 16), qb[0], qb[1]);
                    hmma4(sc[mt], e2h(k0.y), e2h(k1.y), e2h(k0.y >> 16), e2h(k1.y >> 16), qb[2], qb[3]);
                    hmma4(sc[mt], e2h(k0.z), e2h(k1.z), e2h(k0.z >> 16), e2h(k1.z >> 16), qb[4], qb[5]);
                    hmma4(sc[mt], e2h(k0.w), e2h(k1.w), e2h(k0.w >> 16), e2h(k1.w >> 16), qb[6], qb[7]);
                }
                if (first_pg || last_pg)
                {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                        {
                            int const ta = 32 * p + 16 * mt + g + 8 * (e >> 1);
                            if (ta < lo || ta >= L)
                                sc[mt][e] = -INFINITY;
                        }
                }
                float mx0 = fmaxf(fmaxf(sc[0][0], sc[0][2]), fmaxf(sc[1][0], sc[1][2]));
                float mx1 = fmaxf(fmaxf(sc[0][1], sc[0][3]), fmaxf(sc[1][1], sc[1][3]));
                if (!lazy || __any_sync(0xffffffffu, (mx0 > m[0] + tau) || (mx1 > m[1] + tau)))
                {
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1)
                    {
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                    }
                    float const n0 = fmaxf(m[0], mx0), n1 = fmaxf(m[1], mx1);
                    float const a0 = ex2((m[0] - n0) * c), a1 = ex2((m[1] - n1) * c);
                    l[0] *= a0;
                    l[1] *= a1;
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
                    {
                        O[mt][0] *= a0;
                        O[mt][2] *= a0;
                        O[mt][1] *= a1;
                        O[mt][3] *= a1;
                    }
                    m[0] = n0;
                    m[1] = n1;
                }
                float const nb0 = 8.f - m[0] * c, nb1 = 8.f - m[1] * c;
                float pr[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        pr[mt][e] = ex2(fmaf(sc[mt][e], c, (e & 1) ? nb1 : nb0));
                l[0] += (pr[0][0] + pr[0][2]) + (pr[1][0] + pr[1][2]);
                l[1] += (pr[0][1] + pr[0][3]) + (pr[1][1] + pr[1][3]);
                uint32_t pb[2][2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    pb[mt][0] = movt(f2h2(pr[mt][0], pr[mt][1]));
                    pb[mt][1] = movt(f2h2(pr[mt][2], pr[mt][3]));
                }
                int const hi = last_pg ? L - 32 * p : 32; // V rows >= hi and < lo0 are zeroed (NaN-safe tails)
                int const lo0 = first_pg ? lo - 32 * p : 0;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                {
                    int const t0 = 16 * ks + 2 * t;
                    int const ra = t0 + qsel, rb = t0 + 1 - qsel;
                    uint2 v0 = *reinterpret_cast<uint2 const*>(Vp + ra * 64 + 8 * g);
                    uint2 v1 = *reinterpret_cast<uint2 const*>(Vp + rb * 64 + 8 * g);
                    uint2 v2 = *reinterpret_cast<uint2 const*>(Vp + (ra + 8) * 64 + 8 * g);
                    uint2 v3 = *reinterpret_cast<uint2 const*>(Vp + (rb + 8) * 64 + 8 * g);
                    if (first_pg || last_pg)
                    {
                        if (ra >= hi || ra < lo0)
                            v0 = make_uint2(0, 0);
                        if (rb >= hi || rb < lo0)
                            v1 = make_uint2(0, 0);
                        if (ra + 8 >= hi || ra + 8 < lo0)
                            v2 = make_uint2(0, 0);
                        if (rb + 8 >= hi || rb + 8 < lo0)
                            v3 = make_uint2(0, 0);
                    }
                    const uint32_t x0 = prmt(v0.x, v1.x, selA), y0 = prmt(v0.x, v1.x, selB);
                    const uint32_t z0 = prmt(v0.y, v1.y, selA), w0 = prmt(v0.y, v1.y, selB);
                    const uint32_t x1 = prmt(v2.x, v3.x, selA), y1 = prmt(v2.x, v3.x, selB);
                    const uint32_t z1 = prmt(v2.y, v3.y, selA), w1 = prmt(v2.y, v3.y, selB);
                    hmma4(O[0], e2h(x0), e2h(x0 >> 16), e2h(x1), e2h(x1 >> 16), pb[ks][0], pb[ks][1]);
                    hmma4(O[1], e2h(y0), e2h(y0 >> 16), e2h(y1), e2h(y1 >> 16), pb[ks][0], pb[ks][1]);
                    hmma4(O[2], e2h(z0), e2h(z0 >> 16), e2h(z1), e2h(z1 >> 16), pb[ks][0], pb[ks][1]);
                    hmma4(O[3], e2h(w0), e2h(w0 >> 16), e2h(w1), e2h(w1 >> 16), pb[ks][0], pb[ks][1]);
                }
                if (last_pg)
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0)
                    mbar_arrive(su32(&empty[s]));
            }
            // ---- this warp's partial for the piece: O/l in f16 (heads 2t, 2t+1; dims 8g..8g+7), m and l in f32
            uint8_t* ps = partp + ((size_t) (pc - pb0) * kNCW + warp) * kPS;
#pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                float lr = l[e];
                lr += __shfl_xor_sync(0xffffffffu, lr, 4);
                lr += __shfl_xor_sync(0xffffffffu, lr, 8);
                lr += __shfl_xor_sync(0xffffffffu, lr, 16);
                float const il = lr > 0.f ? 1.f / lr : 0.f;
                int const row = 2 * t + e;
                *reinterpret_cast<uint4*>(ps + (row * 64 + 8 * g) * 2)
                    = make_uint4(f2h2(O[0][e] * il, O[0][2 + e] * il), f2h2(O[1][e] * il, O[1][2 + e] * il),
                        f2h2(O[2][e] * il, O[2][2 + e] * il), f2h2(O[3][e] * il, O[3][2 + e] * il));
                if (g == 0)
                {
                    reinterpret_cast<float*>(ps + 1024)[row] = m[e];
                    reinterpret_cast<float*>(ps + 1056)[row] = lr;
                }
            }
            __syncwarp();
            if (lane == 0)
            {
                __threadfence_block();
                atomicAdd(&s_done[pc], 1);
            }
            if (pb0 == 0 && s_psplit[pc] && (pc + 1 == npc || pc + 1 == 2 || !s_psplit[pc + 1]))
            {
                // every split piece's units are done: one barrier, then (split piece, head) merges over the 16 warps
                named_sync(5, kNCW * 32);
                for (int task = warp; task < (pc + 1) * 8; task += kNCW)
                {
                    int const sp = task / 8, hd = task % 8;
                    float M, S, o0, o1;
                    merge16(partp, sp, hd, lane, c, M, S, o0, o1);
                    int const item = s_pb[sp] * kHkv + s_ph[sp];
                    int const mine = (s_psplit[sp] == 2) ? 0 : 1;
                    float* wm = P.ws + (size_t) item * 2 * (kPartBytes / 4) + mine * (kPartBytes / 4);
                    wm[hd * 64 + lane] = o0;
                    wm[hd * 64 + 32 + lane] = o1;
                    s_sp[sp][hd][lane] = o0;
                    s_sp[sp][hd][32 + lane] = o1;
                    if (lane == 0)
                    {
                        wm[512 + hd] = M;
                        wm[520 + hd] = S;
                        s_sp[sp][hd][64] = M;
                        s_sp[sp][hd][65] = S;
                    }
                    __syncwarp();
                    if (lane == 0)
                    {
                        __threadfence_block();
                        atomicAdd(&s_sready[sp], 1);
                    }
                }
            }
        }
        if (pb1 == npc && (P.flags & 1))
            gdc_launch();
        named_sync(2, kNCW * 32);
        // merge + epilogue of the batch's whole pieces: (piece, head) tasks over the 16 consumer warps
        for (int task = warp; task < (pb1 - pb0) * 8; task += kNCW)
        {
            int const pc = pb0 + task / 8, hd = task % 8;
            if (s_psplit[pc])
                continue;
            float M, S, o0, o1;
            merge16(partp, pc - pb0, hd, lane, c, M, S, o0, o1);
            epilogue(P, itemp + (size_t) (pc - pb0) * kItemBytes, s_pb[pc], s_ph[pc], hd, lane, o0, o1);
        }
        if (pb1 < npc)
            named_sync(3, kNCW * 32); // every merge has read the slots before the next batch writes them
    }
}

#ifdef DEP8_SWAF_TEST_KERNELS
// test kernel: the norm-gate epilogue alone on a given attention output; one warp per (row, head)
__global__ void k_ng_test(__nv_bfloat16 const* __restrict__ x, __nv_bfloat16 const* __restrict__ gate, int gate_stride,
    __nv_bfloat16* __restrict__ out, int rows, float eps)
{
    int const w = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= rows * kHq)
        return;
    int const r = w / kHq, hd = w % kHq;
    __nv_bfloat16 const* xp = x + (size_t) r * (kHq * kD) + hd * kD;
    __nv_bfloat16 const* gp = gate + (size_t) r * gate_stride + hd * kD;
    __nv_bfloat16 y0, y1;
    norm_gate_pair(__bfloat162float(xp[lane]), __bfloat162float(xp[32 + lane]), __bfloat162float(gp[lane]),
        __bfloat162float(gp[32 + lane]), eps, y0, y1);
    out[(size_t) r * (kHq * kD) + hd * kD + lane] = y0;
    out[(size_t) r * (kHq * kD) + hd * kD + 32 + lane] = y1;
}

// delayed producer for the pre-wait test: triggers its dependents at entry, every block spins spin_ns
// (globaltimer), then copies src -> dst. A dependent that read dst before its griddepcontrol.wait would see stale
// bytes.
__global__ void k_delay(uint4 const* __restrict__ src, uint4* __restrict__ dst, long long n16, long long spin_ns)
{
    gdc_launch();
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do
    {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while ((long long) (t1 - t0) < spin_ns);
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n16;
         i += (long long) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
#endif // DEP8_SWAF_TEST_KERNELS

} // namespace

// ------------------------------------------------------------------------------------------------ host side (C ABI)
namespace
{

constexpr int kAbi = 1;
thread_local char g_error[512];

int set_error(char const* what, cudaError_t e)
{
    snprintf(g_error, sizeof(g_error), "%s%s%s", what, e == cudaSuccess ? "" : ": ",
        e == cudaSuccess ? "" : cudaGetErrorString(e));
    return 1;
}

size_t smem_bytes_for(int ring)
{
    return (size_t) ring * kUnitBytes + (size_t) kBatch * kNCW * kPS + (size_t) kMaxItems * kItemBytes;
}

// The most units (so pieces) one CTA's range can hold over every batch of B requests whose windows have at most
// maxpages pages each: G' = min(grid, max(1, N / maxpages)); with N / maxpages >= 1 and <= grid a range is < 2 *
// maxpages units, with N / maxpages > grid it is <= ceil(N / grid) <= ceil(B * 16 * maxpages / grid), with N < maxpages
// it is N.
long long pieces_bound_of(long long B, long long maxpages, long long grid)
{
    long long const a = 2 * maxpages, c = (B * kHkv * maxpages + grid - 1) / grid;
    return a > c ? a : c;
}

constexpr int kMaxDevices = 64;
int g_prepared[3][kMaxDevices]; // per producer-warp count (1, 2, 4) and device: the ring the smem attribute allows

int npw_slot(int npw)
{
    return npw == 1 ? 0 : (npw == 2 ? 1 : (npw == 4 ? 2 : -1));
}

template <int NPW>
cudaError_t set_smem_attr(int ring)
{
    return cudaFuncSetAttribute(k_swaf<NPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes_for(ring));
}

cudaError_t prepare(int npw, int ring)
{
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess)
        return e;
    int const slot = npw_slot(npw);
    if (dev < 0 || dev >= kMaxDevices || slot < 0)
        return cudaErrorInvalidValue;
    if (g_prepared[slot][dev] >= ring)
        return cudaSuccess;
    e = npw == 1 ? set_smem_attr<1>(ring) : (npw == 2 ? set_smem_attr<2>(ring) : set_smem_attr<4>(ring));
    if (e == cudaSuccess)
        g_prepared[slot][dev] = ring;
    return e;
}

template <int NPW>
cudaError_t launch_t(Params const& p, int grid, bool pdl, cudaStream_t st)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3((kNCW + NPW + 1) * 32);
    cfg.dynamicSmemBytes = smem_bytes_for(p.ring);
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, k_swaf<NPW>, p);
}

template <int NPW>
cudaError_t info_t(cudaFuncAttributes* a)
{
    return cudaFuncGetAttributes(a, k_swaf<NPW>);
}

} // namespace

extern "C"
{

    // One launch's arguments; mirrored field by field by library.SwafArgs (the sizes are checked at bind time).
    struct SwafArgs
    {
        void const* qkv;       // [B][18432] bf16, row stride qkv_stride elements
        long long qkv_stride;
        void const* cos_sin;   // [positions][2][32] fp32 RoPE table
        void const* positions; // [B] int32, or null (then L - 1)
        void const* seq_lens;  // [B] int32: L, the KV length including this step's token
        void const* bt;        // int32 block offsets: bt[b * bt_sb + kv * bt_skv + page], kv 0 = K entry, 1 = V entry
        long long bt_sb;
        long long bt_skv;
        void* pool;     // the layer's view base: entry e at pool + e * 32 KiB
        void* out;      // [B][8192] bf16, contiguous
        void* ws;       // fp32 [B * 16][2][kPartBytes / 4] cross-CTA partials
        void* cnt;      // int32 [B * 16] arrival counters: zero before the first launch, zero after every launch
        void* dbg_q8;   // [B][128][64] e4m3 Q, or null
        void* dbg_attn; // [B][8192] bf16 attention before the norm-gate, or null
        void* xo;       // unsigned: data-path-only XOR (flags bit 2), or null
        void* launches; // unsigned long long launch counter, or null
        double eps_qk;
        double q_scale;
        double sm_scale;
        double eps_o;
        int B;
        int W;
        int maxpages;
        int ring;
        int flags;
        int grid;
        int pdl;
        int npw;
    };

    int dep8_swaf_abi()
    {
        return kAbi;
    }

    char const* dep8_swaf_last_error()
    {
        return g_error;
    }

    // sizeof(SwafArgs), kMaxB, kMaxP, q heads, KV heads, head dim, page, projection width, floats per cross-CTA
    // partial, max ring, dynamic smem at ring 32, output width
    int dep8_swaf_sizes(long long* out, int n)
    {
        long long const v[] = {(long long) sizeof(SwafArgs), kMaxB, kMaxP, kHq, kHkv, kD, kPage, kQkvW, kPartBytes / 4,
            kMaxRing, (long long) smem_bytes_for(32), kHq * kD};
        int const m = (int) (sizeof(v) / sizeof(v[0]));
        for (int i = 0; i < n && i < m; ++i)
            out[i] = v[i];
        return m;
    }

    long long dep8_swaf_pieces_bound(long long B, long long maxpages, long long grid)
    {
        return pieces_bound_of(B, maxpages, grid);
    }

    long long dep8_swaf_smem_bytes(int ring)
    {
        return (long long) smem_bytes_for(ring);
    }

    // registers, local bytes, static smem, max dynamic smem, max threads per block, binary version of k_swaf<npw>
    int dep8_swaf_kernel_info(int npw, long long* out, int n)
    {
        cudaFuncAttributes a{};
        const cudaError_t e = npw == 1
            ? info_t<1>(&a)
            : (npw == 2 ? info_t<2>(&a) : (npw == 4 ? info_t<4>(&a) : cudaErrorInvalidValue));
        if (e != cudaSuccess)
            return set_error("k_swaf attributes", e);
        long long const v[] = {a.numRegs, (long long) a.localSizeBytes, (long long) a.sharedSizeBytes,
            a.maxDynamicSharedSizeBytes, a.maxThreadsPerBlock, a.binaryVersion};
        for (int i = 0; i < n && i < 6; ++i)
            out[i] = v[i];
        return 0;
    }

    // Sets k_swaf<npw>'s dynamic shared memory limit for `ring` on the current device (outside any stream capture).
    int dep8_swaf_prepare(int npw, int ring)
    {
        if (ring % kNCW != 0 || ring < kNCW || ring > kMaxRing || npw_slot(npw) < 0 || ring % npw != 0)
            return set_error("swaf prepare: ring a multiple of 16 and of npw, <= 48; npw in {1, 2, 4}", cudaSuccess);
        const cudaError_t e = prepare(npw, ring);
        return e == cudaSuccess ? 0 : set_error("swaf prepare", e);
    }

    int dep8_swaf_launch(SwafArgs const* a, void* stream)
    {
        if (a == nullptr)
            return set_error("swaf: no arguments", cudaSuccess);
        // ring: a multiple of 16 (round-robin consumers; mbarrier parity) and of npw (every slot is refilled by the
        // same producer warp, else a producer two wraps ahead of another passes the empty barrier's parity test early)
        if (a->ring % kNCW != 0 || a->ring < kNCW || a->ring > kMaxRing || npw_slot(a->npw) < 0
            || a->ring % a->npw != 0)
            return set_error("swaf: ring a multiple of 16 and of npw, <= 48; npw in {1, 2, 4}", cudaSuccess);
        if (a->B < 1 || a->B > kMaxB)
            return set_error("swaf: batch outside 1..64", cudaSuccess);
        if (a->W < 1 || a->maxpages < (a->W + kPage - 1) / kPage + 1)
            return set_error("swaf: maxpages below the window's page count + 1", cudaSuccess);
        if (a->grid < 1)
            return set_error("swaf: grid < 1", cudaSuccess);
        if (pieces_bound_of(a->B, a->maxpages, a->grid) > kMaxP)
            return set_error(
                "swaf: batch x window x grid can put more pieces on one CTA than the table holds", cudaSuccess);
        if (a->qkv_stride < kQkvW)
            return set_error("swaf: projection row stride below 18432", cudaSuccess);
        if (!a->qkv || !a->cos_sin || !a->seq_lens || !a->bt || !a->pool || !a->out || !a->ws || !a->cnt)
            return set_error("swaf: a required pointer is null", cudaSuccess);
        cudaError_t e = prepare(a->npw, a->ring);
        if (e != cudaSuccess)
            return set_error("swaf smem attribute", e);
        Params p{};
        p.qkv = reinterpret_cast<__nv_bfloat16 const*>(a->qkv);
        p.qkv_stride = (int) a->qkv_stride;
        p.cos_sin = reinterpret_cast<float const*>(a->cos_sin);
        p.positions = reinterpret_cast<int const*>(a->positions);
        p.seq_lens = reinterpret_cast<int const*>(a->seq_lens);
        p.bt = reinterpret_cast<int const*>(a->bt);
        p.bt_sb = (int) a->bt_sb;
        p.bt_skv = (int) a->bt_skv;
        p.pool = reinterpret_cast<uint8_t*>(a->pool);
        p.B = a->B;
        p.W = a->W;
        p.maxpages = a->maxpages;
        p.eps_qk = (float) a->eps_qk;
        p.q_scale = (float) a->q_scale;
        p.c = (float) (a->sm_scale * 1.4426950408889634);
        p.bmm2 = 1.0f;
        p.eps_o = (float) a->eps_o;
        p.out = reinterpret_cast<__nv_bfloat16*>(a->out);
        p.ws = reinterpret_cast<float*>(a->ws);
        p.cnt = reinterpret_cast<int*>(a->cnt);
        p.dbg_q8 = reinterpret_cast<uint8_t*>(a->dbg_q8);
        p.dbg_attn = reinterpret_cast<__nv_bfloat16*>(a->dbg_attn);
        p.ring = a->ring;
        p.flags = a->flags;
        p.xo = reinterpret_cast<unsigned*>(a->xo);
        p.launches = reinterpret_cast<unsigned long long*>(a->launches);
        const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
        switch (a->npw)
        {
        case 1: e = launch_t<1>(p, a->grid, a->pdl != 0, st); break;
        case 2: e = launch_t<2>(p, a->grid, a->pdl != 0, st); break;
        default: e = launch_t<4>(p, a->grid, a->pdl != 0, st); break;
        }
        return e == cudaSuccess ? 0 : set_error("swaf launch", e);
    }

#ifdef DEP8_SWAF_TEST_KERNELS
    // the norm-gate epilogue alone on a given attention output [rows][8192] (test build only)
    int dep8_swaf_ng_test(
        void const* x, void const* gate, long long gate_stride, void* out, int rows, double eps, void* stream)
    {
        int const warps = rows * kHq;
        k_ng_test<<<(warps + 3) / 4, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<__nv_bfloat16 const*>(x), reinterpret_cast<__nv_bfloat16 const*>(gate), (int) gate_stride,
            reinterpret_cast<__nv_bfloat16*>(out), rows, (float) eps);
        const cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? 0 : set_error("swaf ng_test", e);
    }

    // a PDL predecessor that triggers its dependents at entry, spins spin_ns, then copies n16 x 16 B src -> dst (test
    // build only)
    int dep8_swaf_delay_copy(void const* src, void* dst, long long n16, long long spin_ns, void* stream)
    {
        k_delay<<<64, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<uint4 const*>(src), reinterpret_cast<uint4*>(dst), n16, spin_ns);
        const cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? 0 : set_error("swaf delay_copy", e);
    }
#endif // DEP8_SWAF_TEST_KERNELS

} // extern "C"
