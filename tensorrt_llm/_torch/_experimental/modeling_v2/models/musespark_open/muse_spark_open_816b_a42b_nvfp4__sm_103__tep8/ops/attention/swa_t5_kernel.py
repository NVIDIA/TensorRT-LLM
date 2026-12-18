"""swa_t5 family: two kernel variants (VARIANTS below: 6ded, bddf)
for the TEP8 SWA decode block at 9..16 requests (GB300). Source = the variant's kernel.cu
verbatim, minus its host launcher (the served swa_block._cl8_launch launches it: same argument list as swa_cl8f /
swa_cl8q, grid (4, 2, requests), 4-CTA clusters). Precision class of the served CL8 builds: E4M3 KV pool (append
bitwise), Q rounded to E4M3 at the CL8 point, QK E4M3 x E4M3 and P.V BF16 P x BF16 V (V E4M3 -> BF16 exact) with FP32
accumulation, ex2.approx.ftz / div.full as CL8_EXACT. Order-only vs swa_cl8f (summation order of the UMMA K loop /
partition halves), so gated by an accuracy check. Compiled with NVRTC for sm_103a (tcgen05). The two eps
overrides (1e-6) removed from both variants; the kernel uses the caller's eps (the model's 1e-5)."""

SRC_6ded = r"""// swa_t5: the TEP8 sliding-window decode block (fused q/k prep + RoPE, E4M3 K/V append, 2048-key window
// attention, 8-partial merge, norm-gate) with the served swa_cl8f / swa_cl8q statements at every rounding point,
// restructured:
//  - grid (4, KV heads, requests), 4-CTA clusters, one CTA per SM: CTA c owns the key partitions 2c, 2c + 1 (288 keys
//    = 9 pages each, swa_cl8f's partitions) and merges tokens 2c, 2c + 1;
//  - the cached K/V pages of a partition arrive by one bulk copy per 2 KB page (cp.async.bulk + mbarrier); K is then
//    swizzled in place (64-B rows, the UMMA K-major SWIZZLE_64B layout) and V converted to BF16 (128-B rows, the UMMA
//    MN-major SWIZZLE_128B layout);
//  - four prep warps run the dependency wait at entry: q rows of the CTA's two tokens (prep, E4M3, multicast to the
//    cluster) and the step's K / V rows (prep, E4M3 append, SMEM);
//  - QK (E4M3 x E4M3, fp32 accumulation) and P.V (BF16 P from TMEM x BF16 V, fp32 accumulation) on tcgen05 (M = 64):
//    the two 144-key halves of a partition in the two 16-lane halves of TMEM;
//  - softmax per partition: sc = S * qk_scale, -inf outside the row's window, m = max(-1e30, max sc) over the 288 keys,
//    p = ex2.approx.ftz(sc - m), fp32 row sum, P rounded once to BF16; O halves added in fp32, x dequant;
//  - partials (O, m, l in fp32) to the owner CTA by one DSMEM bulk copy per destination; the merge reads the 8 partials
//    in partition order (w = ex2(m_s - m_max), fp32 sums, div.full), then the norm-gate.
// (launch.h: host launcher only; not needed under NVRTC)

typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;
typedef int pos_t;

#define HKV 2
#define D 64
#define PG 32
#define GQ 8
#define PAGES 9
#define KEYS (PAGES * PG)   // keys per partition
#define NPART 8             // partitions per (request, KV head)
#define CL 4                // CTAs per cluster
#define PPC 2               // partitions per CTA
#define WINDOW 2048
#define ROWF 68             // partial row: 64 O + m + l + pad
#define NAT 512             // attention threads: 16 warps, partition = warp / 8
#define NTHR 640            // + 4 prep warps
#define NEG_INF __int_as_float(0xff800000)
#define LDP(p) (*(p))       // a load of a graph input / older cache bytes (allowed before the dependency wait)

// SMEM, 115 KB per CTA (one CTA per SM leaves room for a ~100 KB neighbour CTA):
#define R0_OFF 0                                    // K: E4M3 [576][64 B] (swz8); after every QK of the cluster, the
                                                    // received partials [8 partitions][16 rows][ROWF] floats
// raw V pages E4M3 [576][64 B]; then partition 1's BF16 V; its partials
#define R1_OFF (R0_OFF + PPC * KEYS * 64)
#define R2_OFF (R1_OFF + PPC * KEYS * 64)           // partition 0's BF16 V [288][128 B] (swz); then its partials
#define SQ_OFF (R2_OFF + KEYS * 128)                // Q: E4M3 [64][64 B] (swz8), row = token * 8 + head
#define MX_OFF (SQ_OFF + 64 * 64)                   // per partition: row maxima [64][2], row sums [64][2]
#define SK_OFF R0_OFF
#define SR_OFF R1_OFF
#define RECV_OFF R0_OFF
#define SVP_OFF(pp) ((pp) ? R1_OFF : R2_OFF)        // partition pp's BF16 V, later its staged partials
#define WID_OFF (MX_OFF + PPC * 1024)               // the step's page ids [8 tokens][K, V]
#define BAR_OFF (WID_OFF + 64)
#define QBAR_OFF (BAR_OFF + 8)
#define KBAR_OFF (BAR_OFF + 16)    // [2]
#define VBAR_OFF (BAR_OFF + 32)    // [2]
#define MMABAR_OFF (BAR_OFF + 48)  // [2]
#define PVBAR_OFF (BAR_OFF + 64)   // [2]
// [2][3]: partition pp's P of key chunk c (48 keys per half) is in TMEM (256 arrivals)
#define CHUNK_OFF (BAR_OFF + 80)
#define TMEM_OFF (BAR_OFF + 128)
// the peers' K regions are free for this CTA's partials (24 tx bytes: 4 per peer partition)
#define FREE_OFF (BAR_OFF + 136)
#define FREESLOT_OFF (BAR_OFF + 144)  // [8] u32 landing words of those notifications (one per sender CTA x partition)
#define SMEM_BYTES (BAR_OFF + 192)

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;"
    : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;"
    : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;"
    : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
    : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
    : "=r"(r) : "h"(h)); return r; }
// two fp32 -> bf16x2 (lo in the low half), RN
__device__ __forceinline__ u32 bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
    : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// Packed BF16 pair -> two E4M3 bytes (RN, satfinite). This keeps the served
// FP32 -> BF16 -> E4M3 rounding points while issuing the packed conversion.
__device__ __forceinline__ u32 bf16x2_e4m3x2(u32 v) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(r) : "r"(v));
  return (u32)r;
}
// two E4M3 bytes (low byte first) -> bf16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_bf16x2(u32 v) {
  u32 r; const u16 h = (u16)v;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
  return r;
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
    : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_async_u2(u32 addr, u32 a, u32 b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void mbar_wait0(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
__device__ __forceinline__ void mbar_init(u32 bar, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
    :: "r"(bar), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// preattn_prep's norm (+ scale) and RoPE of one thread's 8 dims (8 lanes per 64-wide row: quarter qt = (lane >> 1) & 3,
// half j = lane & 1), the RoPE values in registers (c / sn = cos_sin[pos][qt * 8 + 4 j + p], [32 + ...]).
// y: BF16 values as fp32.
__device__ __forceinline__ void prep8c(const float* x, float* y, float eps, float scale, float4 c4v, float4 s4v,
                                       int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));
  float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
    const float cc[4] = {c4v.x, c4v.y, c4v.z, c4v.w}, ss[4] = {s4v.x, s4v.y, s4v.z, s4v.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, cc[p], f_mul_ftz(-od, ss[p])));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, cc[p], f_mul_ftz(e, ss[p])));
    }
  }
}
__device__ __forceinline__ void unpack8(uint4 v, float* x) {
  x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
  x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
}
// UMMA shared-memory descriptors (sm_100: start >> 4, LBO >> 4 @16, SBO >> 4 @32, version 1 @46, layout @61)
__device__ __forceinline__ u64 sw64_desc(u32 addr) {    // K-major SWIZZLE_64B: 64-B rows, 8-row groups 512 B apart
  return (u64)((addr >> 4) & 0x3fff) | ((u64)1 << 16) | ((u64)(512 >> 4) << 32) | ((u64)1 << 46) | ((u64)4 << 61);
}
// MN-major SWIZZLE_128B: 128-B rows (64 BF16), 8-row groups 1024 B apart
__device__ __forceinline__ u64 sw128mn_desc(u32 addr) {
  return (u64)((addr >> 4) & 0x3fff) | ((u64)(8192 >> 4) << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 46) |
         ((u64)2 << 61);
}
__device__ __forceinline__ void umma_f8(u32 d, u64 ad, u64 bd, u32 idesc, int acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}"
               :: "r"(d), "l"(ad), "l"(bd), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_bf16_ts(u32 d, u32 a_tmem, u64 bd, u32 idesc, int acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}"
               :: "r"(d), "r"(a_tmem), "l"(bd), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_commit(u32 bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void tm_ld8(u32 addr, float* v) {
  u32 r[8];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ void tm_ld16(u32 addr, float* v) {
  u32 r[16];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ float tm_ld8_redmax(u32 addr) {
  u32 r[8]; float m;
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x8.max.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, [%9];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=f"(m)
               : "r"(addr) : "memory");
  return m;
}
__device__ __forceinline__ float tm_ld16_redmax(u32 addr) {
  u32 r[16]; float m;
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {%0,%1,%2,%3,%4,%5,%6,%7,"
               "%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=f"(m)
               : "r"(addr) : "memory");
  return m;
}
__device__ __forceinline__ void tm_ld32(u32 addr, float* v) {
  u32 r[32];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 32; ++i) v[i] = __uint_as_float(r[i]);
}
// Read the same row from both 16-lane TMEM halves without register shuffles.
__device__ __forceinline__ void tm_ld16x2_16(u32 addr, float* v) {
  u32 r[16];
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,"
               "%8,%9,%10,%11,%12,%13,%14,%15}, [%16], 16;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ void tm_st4(u32 addr, const u32* v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
}
__device__ __forceinline__ void tm_st8(u32 addr, const u32* v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
               : "memory");
}
__device__ __forceinline__ void tm_st16(u32 addr, const u32* v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
                  "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
    :: "r"(bar) : "memory"); }
// a 4-byte notification to a peer CTA: st.async completes 4 tx bytes on the peer's mbarrier (fire and forget)
__device__ __forceinline__ void st_async_u1(u32 addr, u32 a, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(addr), "r"(a), "r"(rbar) : "memory");
}
__device__ __forceinline__ void mbar_wait0_cluster(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
__device__ __forceinline__ float fmax3(float a, float b, float c) { float r; asm("max.f32 %0, %1, %2, %3;"
    : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
// packed fp32 pairs (each lane IEEE RN, the same results as two mul.rn / sub.rn / add.rn)
__device__ __forceinline__ void mul2s(float& a, float& b, float s) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %4};\n\tmul.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(s));
}
__device__ __forceinline__ void sub2s(float& a, float& b, float s) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %4};\n\tsub.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(s));
}
__device__ __forceinline__ void add2(float& a, float& b, float c, float d) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %5};\n\tadd.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(c), "f"(d));
}
#ifdef SWA_ABL
// diagnostic stage exits (benchmark-only builds): the stage comes from kv_scale = 3 + stage / 16
#define ABL_AT(k) (abl == (k))
#define ABL_ATT_EXIT(tm) do { tc_fence_before(); asm volatile("bar.sync 3, 512;" ::: "memory"); \
    if (warp == 15) { tc_fence_after(); asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" \
        :: "r"(tm), "r"(512) : "memory"); } \
    return; } while (0)
#else
#define ABL_AT(k) false
#define ABL_ATT_EXIT(tm) do {} while (0)
#endif
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor: those two pointers carry
// no __restrict__ and are read only after griddepcontrol.wait.
extern "C" __global__ void __launch_bounds__(NTHR, 1)
swa_c14(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
       long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
       const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
       float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
       const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
       int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(1024) u8 smem[];
  // Fixed by this kernel's definition. Keep the served arithmetic explicit;
  // these assignments only specialize tensor geometry and ABI flags.
  qkv_stride = 2304;
  out_stride = 1024;
  gate_tok_stride = 2304;
  gate_head_stride = 128;
  M = 8;
  q_stride = 128;
  k_col0 = 2048;
  v_col0 = 2176;
  rope = 1;
  pdl = 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  // PDL: release the dependent grid at entry (its griddepcontrol.wait still waits for this whole grid); with 115 KB of
  // SMEM per CTA its ~100 KB CTAs can then start their own pre-wait prologue beside this one
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  (void)tbuf;
  if (tid == 0 && (sm32(smem) & 1023)) __trap();  // the UMMA swizzle atoms assume a 1 KB aligned SMEM base
  // ---------------- graph inputs (allowed before the dependency wait)
  const int L = LDP(seq_lens + req);
  const float scale = LDP(kv_scale);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    // Warm L2 with this CTA's eighth of the request's block-table row (K and V page ids, contiguous): the window's
    // ids are read once the sequence length has arrived and then hit L2 instead of DRAM. A hint only (no SMEM).
    const unsigned long long a0 = reinterpret_cast<unsigned long long>(btr) & ~15ull;
    const unsigned long long a1 = reinterpret_cast<unsigned long long>(btr + 2 * bt_kv_stride) & ~15ull;
    const unsigned long long piece = ((((a1 - a0) >> 4) + 7) >> 3) << 4;
    const unsigned long long s0 = a0 + (unsigned long long)(rank + CL * h) * piece;
    if (s0 < a1) {
      const u32 n = (u32)(a1 - s0 < piece ? a1 - s0 : piece);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(s0), "r"(n) : "memory");
    }
  }
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int fp_cta = (lo >> 5) + rank * (PPC * PAGES);  // partition pp of this CTA: pages fp_cta + 9 pp ..
  const int key0 = fp_cta * PG;
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);
#ifdef SWA_ABL
  const int abl = scale >= 3.0f ? (int)((scale - 3.0f) * 16.0f + 0.5f) : 0;
#endif
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  const int ntok = max(0, min(M - 2 * rank, 2));  // tokens this CTA merges: 2 rank, 2 rank + 1
  if (tid == 0) {
    mbar_init(sm32(smem + BAR_OFF), 1);
    mbar_init(sm32(smem + QBAR_OFF), 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) mbar_init(sm32(smem + KBAR_OFF + 8 * i), 1);
#pragma unroll
    for (int i = 0; i < 6; ++i) mbar_init(sm32(smem + CHUNK_OFF + 8 * i), 256);
    mbar_init(sm32(smem + FREE_OFF), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();  // order every local mbarrier init before any warp arms, waits on, or targets it
  if (tid == 19 * 32) {
    mbar_expect(sm32(smem + FREE_OFF), (CL - 1) * PPC * 4);
    mbar_expect(sm32(smem + BAR_OFF), (NPART - PPC) * ntok * 8 * ROWF * 4);
    mbar_expect(sm32(smem + QBAR_OFF), M * 512);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  if (warp == 15) {  // TMEM: 512 columns; partition pp at column 256 pp: S 0..143 (then O 0..63), P 144..215
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(sm32(smem + TMEM_OFF)), "r"(512) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (warp < 16) {
    // ======== attention warps: partition pp = warp / 8 on its 8 warps: thread = (row 16 sp + lane % 16, key half
    // lane / 16, column group cg): in each of the half's 3 48-key chunks c the 24 keys 48 c + 24 cg ..
    const int pp = warp >> 3, wl = warp & 7, sp = wl & 3, cg = wl >> 2, hh = lane >> 4;
    const int row = 16 * sp + (lane & 15), tk = row >> 3;  // q row = token * 8 + head
    const int kp0 = key0 + pp * KEYS;
    const int nvp = min(PAGES, max(0, (past - kp0 + PG - 1) >> 5));  // pages holding a cached key
    u8* sk = smem + SK_OFF + pp * KEYS * 64;
    tc_fence_before();
    asm volatile("bar.sync 3, 512;" ::: "memory");  // the TMEM address
    tc_fence_after();
    const u32 tmem = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * pp;
    const u32 tl = tmem + ((u32)(32 * sp) << 16);  // this warp's TMEM lane quarter
#ifdef SWA_ABL
    if (abl == 72) ABL_ATT_EXIT(tmem - 256 * pp);
#endif
    if (warp == 0) {
      // ---------------- the cached K/V pages of both partitions (keys < past), one bulk copy per 2 KB page, all K
      // pages issued before any V page (raw E4M3: K in place, V into the raw area)
      const int qpp = lane >= PAGES, p = lane - PAGES * qpp, kq = key0 + qpp * KEYS;
      const int nvq = min(PAGES, max(0, (past - kq + PG - 1) >> 5));
      int pidk = -1, pidv = -1;
      if (lane < PPC * PAGES && p < nvq) {
        const int* e = btr + (kq >> 5) + p;
        pidk = LDP(e);
        pidv = LDP(e + bt_kv_stride);
      }
#ifdef SWA_ABL
      if (abl == 70) { if (pidk + pidv == 123456789) out[0] = 1; }
#endif
      if (lane == 0) {
        const int nv1 = min(PAGES, max(0, (past - key0 - KEYS + PG - 1) >> 5));
        const int nv0 = min(PAGES, max(0, (past - key0 + PG - 1) >> 5));
        mbar_expect(sm32(smem + KBAR_OFF), nv0 * PG * D);
        mbar_expect(sm32(smem + KBAR_OFF + 8), nv1 * PG * D);
        mbar_expect(sm32(smem + VBAR_OFF), nv0 * PG * D);
        mbar_expect(sm32(smem + VBAR_OFF + 8), nv1 * PG * D);
      }
      __syncwarp();
      if (pidk >= 0 && !ABL_AT(70))
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sm32(smem + SK_OFF + qpp * KEYS * 64 + p * (PG * D))),
                        "l"(pool + ((long long)pidk * HKV + h) * (PG * D)),
                        "r"(PG * D), "r"(sm32(smem + KBAR_OFF + 8 * qpp)) : "memory");
      if (pidv >= 0 && !ABL_AT(70))
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sm32(smem + SR_OFF + qpp * KEYS * 64 + p * (PG * D))),
                        "l"(pool + ((long long)pidv * HKV + h) * (PG * D)),
                        "r"(PG * D), "r"(sm32(smem + VBAR_OFF + 8 * qpp)) : "memory");
    }
    const int qp = past + tk;
    const int jlo = max(lo, qp - WINDOW + 1), jhi = tk < M ? qp : -1;
    const int kb = kp0 + hh * 144 + cg * 24;  // this thread's first key (chunk c: kb + 48 c ..)
#ifdef SWA_ABL
    if (abl == 70) ABL_ATT_EXIT(tmem - 256 * pp);
#endif
    // S starts as the row's window mask (0 inside [jlo, jhi], -inf outside: swa_cl8f's MASKINIT values) and QK
    // accumulates onto it, so the softmax below needs no per-key test
    {
#pragma unroll
      for (int c3 = 0; c3 < 3; ++c3) {
        const int kc = kb + 48 * c3;
        const u32 ta = tl + 48 * c3 + 24 * cg;
        if (__all_sync(0xffffffffu, kc >= jlo && kc + 23 <= jhi)) {
          const u32 z[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
          tm_st16(ta, z); tm_st8(ta + 16, z);
        } else {
          u32 mv[24];
#pragma unroll
          for (int e = 0; e < 24; ++e) mv[e] = ((unsigned)(kc + e - jlo) > (unsigned)(jhi - jlo)) ? 0xff800000u : 0u;
          tm_st16(ta, mv); tm_st8(ta + 16, mv + 16);
        }
      }
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    if (ABL_AT(6)) ABL_ATT_EXIT(tmem - 256 * pp);
    mbar_wait0(sm32(smem + KBAR_OFF + 8 * pp));
    if (ABL_AT(2)) { mbar_wait0(sm32(smem + VBAR_OFF + 8 * pp)); ABL_ATT_EXIT(tmem - 256 * pp); }
    // K: 8-row blocks (512 B) swizzled in place by one warp each (a row keeps its bytes; its 16-B chunks permute);
    // keys >= past other than the step's own rows (prep warps) and pages past the window are zero
    for (int blk = wl; blk < KEYS / 8; blk += 8) {
      const int krow = blk * 8 + (lane >> 2), chunk = lane & 3, key = kp0 + krow;
      const bool step_row = key >= past && key < L;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (!step_row) v = *reinterpret_cast<const uint4*>(sk + blk * 512 + lane * 16);
      __syncwarp();
      if (!step_row) {
        if ((krow >> 5) >= nvp || key >= past) v = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sk + swz8(krow, chunk)) = v;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // K is ready for QK
    if (ABL_AT(31) || ABL_AT(35) || ABL_AT(36)) ABL_ATT_EXIT(tmem - 256 * pp);
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    tc_fence_before();
    // this partition's K (all its warps) and the prep warps' step K rows are in SMEM: its warp 0 issues its QK
    if (pp == 0) asm volatile("bar.sync 11, 384;" ::: "memory"); else asm volatile("bar.sync 12, 384;" ::: "memory");
    if (wl == 0 && lane == 0) {
      tc_fence_after();
      mbar_wait0(sm32(smem + QBAR_OFF));
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      const u32 idesc = (1u << 4) | ((144u >> 3) << 17) | ((64u >> 4) << 24);
      const u32 sk0 = sm32(smem + SK_OFF + pp * KEYS * 64);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          umma_f8(tmem + ((u32)(16 * h2) << 16), sw64_desc(sm32(smem + SQ_OFF) + 32 * ks),
                  sw64_desc(sk0 + h2 * 144 * 64 + 32 * ks), idesc, 1);
      }
      umma_commit(sm32(smem + MMABAR_OFF + 8 * pp));
    }
    __syncwarp();
    if (ABL_AT(32) || ABL_AT(33)) ABL_ATT_EXIT(tmem - 256 * pp);
    const u32 barid = 1 + pp;
    float mrow, lrow;
    mbar_wait0(sm32(smem + MMABAR_OFF + 8 * pp));
    __syncwarp();
    // this partition's QK has read its K (and the step's K rows): tell every peer, whose partials then may land in R0
    if (wl == 0 && lane < CL && lane != rank)
      st_async_u1(mapa(sm32(smem + FREESLOT_OFF + 4 * (PPC * rank + pp)), lane), 0u, mapa(sm32(smem + FREE_OFF), lane));

    tc_fence_after();
    if (ABL_AT(3)) ABL_ATT_EXIT(tmem - 256 * pp);
    // the partition row max on the raw (masked) scores: fl(S qk_scale) is monotone in S for qk_scale > 0, so the max
    // of the scaled scores is fl(max S x qk_scale) exactly
    mrow = NEG_INF;
#pragma unroll
    for (int c3 = 0; c3 < 3; ++c3) {
      const float mr0 = tm_ld16_redmax(tl + 48 * c3 + 24 * cg);
      const float mr1 = tm_ld8_redmax(tl + 48 * c3 + 24 * cg + 16);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      mrow = fmax3(mrow, mr0, mr1);
    }
    mrow = fmaxf(mrow, __shfl_xor_sync(0xffffffffu, mrow, 16));
    float* mx = reinterpret_cast<float*>(smem + MX_OFF + pp * 1024);
    float* lx = mx + 128;
    if (hh == 0) mx[row * 2 + cg] = mrow;
    asm volatile("bar.sync %0, 256;" :: "r"(barid) : "memory");
    mrow = fmaxf(mrow, mx[row * 2 + (cg ^ 1)]);
    if (ABL_AT(13)) { if (mrow == 1.2345f) out[tid] = 1; ABL_ATT_EXIT(tmem - 256 * pp); }
    mrow = fmaxf(f_mul(mrow, qk_scale), -1.0e30f);  // m = max(-1e30, max sc)
    {
      float l0 = 0.f, l1 = 0.f;
#pragma unroll
      for (int c3 = 0; c3 < 3; ++c3) {
        float v[24];
        tm_ld16(tl + 48 * c3 + 24 * cg, v); tm_ld8(tl + 48 * c3 + 24 * cg + 16, v + 16);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        u32 pk[12];
#pragma unroll
        for (int e = 0; e < 24; e += 2) {
          float a = v[e], b = v[e + 1];
          mul2s(a, b, qk_scale);  // sc = S * qk_scale (-inf outside the window)
          sub2s(a, b, mrow);
          const float p0 = t_ex2(a), p1 = t_ex2(b);
          add2(l0, l1, p0, p1);
          pk[e >> 1] = bf16x2(p0, p1);
        }
        tm_st8(tl + 144 + 24 * c3 + 12 * cg, pk); tm_st4(tl + 144 + 24 * c3 + 12 * cg + 8, pk + 8);
        // chunk c3's P is in TMEM: the prep warps' issuer runs its 6 P.V steps while this warp goes on
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        tc_fence_before();
        mbar_arrive(sm32(smem + CHUNK_OFF + 8 * (3 * pp + c3)));
      }
      lrow = f_add(l0, l1);
    }
    // the row sum over the partition's 288 keys (two key halves x two column groups)
    lrow = f_add(lrow, __shfl_xor_sync(0xffffffffu, lrow, 16));
    if (hh == 0) lx[row * 2 + cg] = lrow;
    mbar_wait0(sm32(smem + PVBAR_OFF + 8 * pp));
    __syncwarp();
    tc_fence_after();
    float o[16], o1[16];
    tm_ld16x2_16(tl + cg * 32, o);
    tm_ld16x2_16(tl + (16u << 16) + cg * 32, o1);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (ABL_AT(4)) {
      float acc = 0.f;
#pragma unroll
      for (int d = 0; d < 16; ++d) acc += o[d] + o1[d];
      if (acc == 1.2345f) out[tid] = 1;
      ABL_ATT_EXIT(tmem - 256 * pp);
    }
    tc_fence_before();
    asm volatile("bar.sync %0, 256;" :: "r"(barid) : "memory");  // lx
    // the key halves combined (fp32), x dequant; staged per destination CTA on the partition's V (dead after its P.V):
    // row = token * 8 + head -> CTA token / 2, its row (token % 2) * 8 + head
    u8* stgb = smem + SVP_OFF(pp);
    float* stg = reinterpret_cast<float*>(stgb) + row * ROWF;
    asm volatile("bar.sync 6, 640;" ::: "memory");  // the prep warps' writes to the V regions precede the staging
    // Each warp half reads both key halves for its 16-column slice directly.
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d] = f_mul(f_add(o[d], o1[d]), dequant);
    float* dst = stg + cg * 32 + 16 * hh;
#pragma unroll
    for (int d = 0; d < 16; d += 4) *reinterpret_cast<float4*>(dst + d) =
        make_float4(o[d], o[d + 1], o[d + 2], o[d + 3]);
    if (hh == 0 && cg == 0) *reinterpret_cast<float2*>(stg + 64) =
        make_float2(mrow, f_add(lx[row * 2], lx[row * 2 + 1]));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 256;" :: "r"(barid) : "memory");

    if (wl < CL && lane == 0 && wl != rank && 2 * wl < M) {  // remote destination CTA d = wl
      mbar_wait0_cluster(sm32(smem + FREE_OFF));  // every peer's R0 (K) has been read by its QKs
      const int d = wl, nrow = 8 * min(2, M - 2 * d);
      const u32 src = sm32(stgb + d * 16 * ROWF * 4);
      const u32 dst = mapa(sm32(smem + RECV_OFF + (2 * rank + pp) * 16 * ROWF * 4), d),
                mb = mapa(sm32(smem + BAR_OFF), d);
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(dst), "r"(src), "r"(nrow * ROWF * 4), "r"(mb) : "memory");
    }
    asm volatile("bar.sync 3, 512;" ::: "memory");  // both partitions are done with TMEM
    if (warp == 15) {
      tc_fence_after();
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem - 256), "r"(512) : "memory");
    }
    // ---------------- merge (row warp = token 2 rank + warp / 8, head warp % 8) once its 8 partials have landed
    const int mrow_t = 2 * rank + (warp >> 3), mrow_h = warp & 7;
    if (mrow_t < M) {
      const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mrow_t) * gate_tok_stride +
                                                   (long long)(h * GQ + mrow_h) * gate_head_stride + 2 * lane);
      const float gv0 = bf2f(g2), gv1 = bf2f(g2 >> 16);
      const float sg0 = bf16r(1.f / (1.f + __expf(-gv0))), sg1 = bf16r(1.f / (1.f + __expf(-gv1)));
      mbar_wait0(sm32(smem + BAR_OFF));
#ifdef SWA_ABL
      if (abl == 16) return;
#endif
      const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
      const int rr = warp;
      float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
      for (int s = 0; s < NPART; ++s) {
        const bool local = (s >> 1) == rank;
        const float* part = local
            ? reinterpret_cast<const float*>(smem + SVP_OFF(s & 1)) + (rank * 16 + rr) * ROWF
            : recv + (s * 16 + rr) * ROWF;
        const float2 ml = *reinterpret_cast<const float2*>(part + 64);
        ms[s] = ml.x; ls[s] = ml.y;
        mmax = fmaxf(mmax, ms[s]);
      }
      float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
      for (int s = 0; s < NPART; ++s) {
        const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
        den = f_add(den, f_mul(w, ls[s]));
        const bool local = (s >> 1) == rank;
        const float* part = local
            ? reinterpret_cast<const float*>(smem + SVP_OFF(s & 1)) + (rank * 16 + rr) * ROWF
            : recv + (s * 16 + rr) * ROWF;
        const float2 o2 = *reinterpret_cast<const float2*>(part + 2 * lane);
        n0 = f_add(n0, f_mul(o2.x, w)); n1 = f_add(n1, f_mul(o2.y, w));
      }
      const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
      float sq = a0 * a0 + a1 * a1;
#pragma unroll
      for (int of = 1; of < 32; of <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, of);
      const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
      const float r0 = bf16r(a0 * inv) * sg0;
      const float r1 = bf16r(a1 * inv) * sg1;
      *reinterpret_cast<u32*>(out + (long long)(req * M + mrow_t) * out_stride + (h * GQ + mrow_h) * D + 2 * lane) =
          (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
    }
  } else {
#ifdef SWA_ABL
    if (abl == 2 || abl == 6 || abl == 31 || abl == 70 || abl == 72) return;
    if (abl == 35 || abl == 36 || abl == 32) { if (tid == NAT && abl != 35 && abl != 36) {} }
#endif
    // ======== prep warps: positions and the step's page ids (graph inputs), the dependency wait, then the projection
    // rows: q of the CTA's two tokens (16 rows, 8 lanes per row) multicast as E4M3 to the cluster;
    // the step's K / V rows (warps 16-17, 8 lanes per token) appended to the pool and to SMEM; the two partitions' QK;
    // the cached V -> BF16
    const int u = tid - NAT;  // 0..127
    const int r = u >> 3, qt = (u >> 1) & 3, j = u & 1;
    const int qtok = 2 * rank + (r >> 3), head = r & 7, t = u >> 3;
    const bool kvw = u < 64;  // warps 16-17
    const int pos_q = qtok < M ? (int)LDP(positions + req * M + qtok) : 0;
    const int pos_k = (kvw && t < M) ? (int)LDP(positions + req * M + t) : 0;
    if (u < 16) {
      const int tt = u >> 1, kv = u & 1, pos = past + tt, page = pos >> 5;
      int pid = -1;
      if (tt < M && page >= fp_cta && page < fp_cta + PPC * PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * tt + kv] = pid;
    }
    float4 cq = make_float4(0.f, 0.f, 0.f, 0.f), sq = cq, ck = cq, sk4 = cq;
    if (rope) {
      const float* rq = cos_sin + (long long)pos_q * 64 + qt * 8 + 4 * j;
      cq = LDP(reinterpret_cast<const float4*>(rq)); sq = LDP(reinterpret_cast<const float4*>(rq + 32));
      if (kvw) {
        const float* rk = cos_sin + (long long)pos_k * 64 + qt * 8 + 4 * j;
        ck = LDP(reinterpret_cast<const float4*>(rk)); sk4 = LDP(reinterpret_cast<const float4*>(rk + 32));
      }
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (u < 16) {  // warm the merge rows' gate lines (read by the merge warps)
      const int mt = 2 * rank + (u >> 3);
      if (mt < M)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                         (long long)(h * GQ + (u & 7)) * gate_head_stride) : "memory");
    }
    uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv4 = qv, vv4 = qv;
    if (qtok < M) qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + qtok) * qkv_stride +
                                                       (long long)(h * GQ + head) * q_stride + qt * 16 + 8 * j);
    if (kvw && t < M) {
      kv4 = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride +
                                            k_col0 + h * D + qt * 16 + 8 * j);
      vv4 = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride +
                                            v_col0 + h * D + qt * 16 + 8 * j);
    }
    asm volatile("bar.sync 4, 128;" ::: "memory");  // wpid
    const bool kvwork = wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0;  // this CTA's pages hold step keys
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's Q mbarrier is armed
    if (qtok < M) {
      float x[8], y[8];
      unpack8(qv, x);
      prep8c(x, y, prep_eps, q_scale, cq, sq, rope);
      u32 q8[2];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));
        const u32 e = bf16x2_e4m3x2(ab);
        if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
      }
      const u32 qbar = sm32(smem + QBAR_OFF);
      const u32 dst = sm32(smem + SQ_OFF + swz8(qtok * 8 + head, qt) + 8 * j);
#pragma unroll
      for (int c = 0; c < CL; ++c) st_async_u2(mapa(dst, c), q8[0], q8[1], mapa(qbar, c));
    }
#ifdef SWA_ABL
    if (abl == 35) { if (u == 0) mbar_wait0(sm32(smem + QBAR_OFF)); return; }
#endif
    uint4 stepv = make_uint4(0u, 0u, 0u, 0u);
    int stepv_off = -1;
    if (kvw && kvwork) {
      const int pidk = t < M ? wpid[2 * t] : -1, pidv = t < M ? wpid[2 * t + 1] : -1;
      float x[8], y[8];
      unpack8(kv4, x);
      prep8c(x, y, prep_eps, 1.0f, ck, sk4, rope);  // keys
      const int pos = past + t, krow = pos - key0;
      u32 ke[2], ve[2], w[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));
        const u32 e = bf16x2_e4m3x2(ab);
        if (p & 1) ke[p >> 1] |= e << 16; else ke[p >> 1] = e;
      }
      unpack8(vv4, x);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32 ab = bf16x2(f_mul(x[2 * p], sb), f_mul(x[2 * p + 1], sb));
        const u32 e = bf16x2_e4m3x2(ab);
        if (p & 1) ve[p >> 1] |= e << 16; else ve[p >> 1] = e;
        w[p] = e4m3x2_bf16x2(e);
      }
      if (pidk >= 0)
        *reinterpret_cast<uint2*>(pool + ((long long)pidk * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j) =
            make_uint2(ke[0], ke[1]);
      if (pidv >= 0)
        *reinterpret_cast<uint2*>(pool + ((long long)pidv * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j) =
            make_uint2(ve[0], ve[1]);
      mbar_wait0(sm32(smem + KBAR_OFF));      // the cached K pages (raw step rows included) have landed
      mbar_wait0(sm32(smem + KBAR_OFF + 8));
      if (pidk >= 0) *reinterpret_cast<uint2*>(smem + SK_OFF + swz8(krow, qt) + 8 * j) = make_uint2(ke[0], ke[1]);
      // the step's BF16 V row goes to its partition's V after the conversion (R1 holds raw pages until then)
      if (pidv >= 0) { stepv = make_uint4(w[0], w[1], w[2], w[3]);
                       stepv_off = SVP_OFF(krow >= KEYS) + swz(krow % KEYS, 2 * qt + j); }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncwarp();

#ifdef SWA_ABL
    if (abl == 36) { if (u == 0) mbar_wait0(sm32(smem + QBAR_OFF)); return; }
#endif
    // the step's K rows are in SMEM: each partition's warp 0 issues its QK; the prep warps go on to the V conversion
    asm volatile("bar.arrive 11, 384;" ::: "memory");
    asm volatile("bar.arrive 12, 384;" ::: "memory");
    const int ipp = warp - 16;
    // the cached V of both partitions -> BF16 (128-B rows, the UMMA MN-major SWIZZLE_128B layout); the step's rows
    // (written above) are skipped, keys >= past and pages past the window are zero
#pragma unroll 1
    for (int vp = 0; vp < PPC; ++vp) {
      const int kp0 = key0 + vp * KEYS;
      const int nvp = min(PAGES, max(0, (past - kp0 + PG - 1) >> 5));
      const u8* sr = smem + SR_OFF + vp * KEYS * 64;
      u8* sv = smem + SVP_OFF(vp);
      mbar_wait0(sm32(smem + VBAR_OFF + 8 * vp));
      uint4 vr[KEYS * 4 / 128];  // all of this thread's raw chunks first (independent SMEM loads), then convert
#pragma unroll
      for (int i = 0; i < KEYS * 4 / 128; ++i) {
        const int c = u + 128 * i, vrow = c >> 2, part = c & 3, key = kp0 + vrow;
        vr[i] = make_uint4(0u, 0u, 0u, 0u);
        if ((vrow >> 5) < nvp && key < past) vr[i] = *reinterpret_cast<const uint4*>(sr + vrow * 64 + part * 16);
      }
      __syncwarp();
      if (vp == 1) asm volatile("bar.sync 4, 128;" ::: "memory");  // every raw read of R1 precedes the in-place stores
#pragma unroll
      for (int i = 0; i < KEYS * 4 / 128; ++i) {
        const int c = u + 128 * i, vrow = c >> 2, part = c & 3, key = kp0 + vrow;
        if (key >= past && key < L) continue;
        const uint4 v = vr[i];
        uint4 a, b;
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16);
        a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16);
        b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part + 1)) = b;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (stepv_off >= 0) *reinterpret_cast<uint4*>(smem + stepv_off) = stepv;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    asm volatile("bar.arrive 6, 640;" ::: "memory");  // the V regions' prep writes precede the partials' staging
    asm volatile("bar.sync 4, 128;" ::: "memory");  // both partitions' V are staged
    if (ipp < 2 && lane == 0) {
      // partition ipp's P.V, a 48-key chunk (3 16-key steps per half) as soon as its P is in TMEM
      // idesc: D f32, A / B BF16, A (TMEM) K-major, B (V) MN-major, N = 64, M = 64
      const u32 idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((64u >> 3) << 17) | ((64u >> 4) << 24);
      const u32 tm = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * ipp;
      const u32 svb = sm32(smem + SVP_OFF(ipp));
#pragma unroll 1
      for (int c3 = 0; c3 < 3; ++c3) {
        mbar_wait0(sm32(smem + CHUNK_OFF + 8 * (3 * ipp + c3)));
        tc_fence_after();
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
          for (int s3 = 0; s3 < 3; ++s3) {
            const int s = 3 * c3 + s3;
            umma_bf16_ts(tm + ((u32)(16 * h2) << 16), tm + ((u32)(16 * h2) << 16) + 144 + 8 * s,
                         sw128mn_desc(svb + (h2 * 144 + 16 * s) * 128), idesc, s);
          }
        }
      }
      umma_commit(sm32(smem + PVBAR_OFF + 8 * ipp));
    }
    __syncwarp();

  }
}

// host launcher replaced by swa_block._cl8_launch; launch shape exported for it:
extern "C" __device__ const int swa_kf_smem_bytes = SMEM_BYTES;
extern "C" __device__ const int swa_kf_threads = NTHR;
extern "C" __device__ const int swa_kf_cluster = 4;

"""

SRC_bddf = r"""// swa_t5: the TEP8 sliding-window decode block (fused q/k prep + RoPE, E4M3 K/V append, 2048-key window
// attention, 8-partition merge, norm-gate) with the served swa_cl8f / swa_cl8q statements at every rounding point,
// restructured:
//  - grid (4, KV heads, requests), 4-CTA clusters, one CTA per SM: CTA c owns swa_cl8f's key partitions 2c, 2c + 1
//    (288 keys = 9 pages each; partition pp on warps 8 pp .. 8 pp + 7 and TMEM columns 256 pp ..) and merges tokens
//    2c, 2c + 1;
//  - before griddepcontrol.wait: the block-table row is touched by real 16-B reads at entry (L2 / TLB warm-up), then
//    every attention thread loads the page ids of its 16-B chunks and issues cp.async for cached K straight into the
//    UMMA K-major SWIZZLE_64B position and plain loads of cached V into registers (BF16, UMMA MN-major SWIZZLE_128B,
//    after the wait while QK runs);
//  - four prep warps: q rows of the CTA's two tokens (prep, E4M3, 16-B st.async multicast to the cluster), the step's
//    K / V rows (prep, E4M3 append, SMEM), the gate sigmoid, the QK and chunked P.V issue;
//  - QK (E4M3 x E4M3, fp32 accumulation) and P.V (BF16 P from TMEM x BF16 V, fp32 accumulation) on tcgen05 (M = 64):
//    the two 144-key halves of a partition in the two 16-lane halves of TMEM;
//  - softmax per 288-key partition (as served): sc = S * qk_scale, -inf outside the row's window,
//    m_s = max(-1e30, max sc), p = ex2.approx.ftz(sc - m_s), fp32 row sum l_s, P rounded once to BF16; O_s = key halves
//    added in fp32, x dequant;
//  - merge = the served one with its sums re-associated: the 8 partitions' row maxima are broadcast in the cluster
//    during the exp pass; each CTA computes the served weights w_s = ex2.approx.ftz(m_s - m_max) (0 for an empty
//    partition) of its two partitions while its last P.V steps run, stages w O_2c + w O_2c+1 and w l_2c + w l_2c+1
//    (fp32) per row and sends each remote row block to its owner by one bulk copy; the owner adds the 4 shares (fp32),
//    a = BF16(div.full(num, den)), then the norm-gate with the gate sigmoid precomputed by the prep warps.
// (launch.h: host launcher only; not needed under NVRTC)

typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;
typedef int pos_t;

#define HKV 2
#define D 64
#define PG 32
#define GQ 8
#define PAGES 9
#define KEYS (PAGES * PG)   // keys per partition
#define NPART 8             // softmax partitions per (request, KV head): 288 keys each, two per CTA
#define CL 4                // CTAs per cluster
#define PPC 2               // partitions per CTA
#define WINDOW 2048
#define ROWF 68             // partial row: 64 O + m + l + pad
#define NAT 512             // attention threads: 16 warps, partition = warp / 8
#define NTHR 640            // + 4 prep warps
#define NEG_INF __int_as_float(0xff800000)
#define LDP(p) (*(p))       // a load of a graph input / older cache bytes (allowed before the dependency wait)

// SMEM (121,600 B = 118.75 KiB): [0, 36 K) K (E4M3 [576][64 B], swz8), then -- once both QKs are done, signalled to
// the peers -- the received merge shares; [36 K, 108 K) V (BF16 [576][128 B], swz); all 64 rows' shares are staged
// on partition 0's V after both P.Vs; the gate and row-max regions double as the block-table warm-up scratch
#define SK_OFF 0                                    // K: E4M3 [576][64 B] (swz8)
#define RECV_OFF SK_OFF                             // received merge shares [4 CTAs][16 rows][ROWF] floats
#define SV_OFF (SK_OFF + PPC * KEYS * 64)           // V: BF16 [576][128 B] (swz)
#define SQ_OFF (SV_OFF + PPC * KEYS * 128)          // Q: E4M3 [64][64 B] (swz8), row = token * 8 + head
#define MX_OFF (SQ_OFF + 64 * 64)                   // row maxima [64][half pp][cg], row sums [64][half pp][cg]
#define VST_OFF (MX_OFF + PPC * 1024)               // the step's V rows (E4M3 [8 tokens][64 B]) for the V conversion
#define WID_OFF (VST_OFF + 8 * 64)                  // the step's page ids [8 tokens][K, V]
// sigmoid(gate) of the CTA's 16 merge rows (BF16 [16][64]), by the prep warps
#define GATE_OFF (WID_OFF + 64)
// the 8 partitions' row maxima m_s [8][64] floats (the 6 remote ones received)
#define MAXB_OFF (GATE_OFF + 2048)
#define BAR_OFF (MAXB_OFF + 2048)
#define QBAR_OFF (BAR_OFF + 8)
#define KBAR_OFF (BAR_OFF + 16)    // [2]
#define VBAR_OFF (BAR_OFF + 32)    // [2]
#define MMABAR_OFF (BAR_OFF + 48)  // [2]
#define PVBAR_OFF (BAR_OFF + 64)   // [2]
#define VSTBAR_OFF (BAR_OFF + 160) // the step's V rows are in the V stash (64 arrivals)
#define KFREE_OFF (BAR_OFF + 168)  // the 3 peers' K regions are free for this CTA's partials (3 remote arrivals)
// [2][3]: partition pp's P of key chunk c (48 keys per half) is in TMEM (256 arrivals)
#define CHUNK_OFF (BAR_OFF + 80)
#define TMEM_OFF (BAR_OFF + 128)
#define PVBAR1_OFF (BAR_OFF + 136)  // [2]: completion from the second P.V key-half issuer
#define MAXBAR_OFF (BAR_OFF + 176)  // the 6 remote partitions' row maxima have landed (complete_tx)
#define SMEM_BYTES (BAR_OFF + 192)

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;"
    : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;"
    : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;"
    : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;"
    : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
    : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
    : "=r"(r) : "h"(h)); return r; }
// two fp32 -> bf16x2 (lo in the low half), RN
__device__ __forceinline__ u32 bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
    : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// Packed BF16 pair -> two E4M3 bytes (RN, satfinite). This keeps the served
// FP32 -> BF16 -> E4M3 rounding points while issuing the packed conversion.
__device__ __forceinline__ u32 bf16x2_e4m3x2(u32 v) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(r) : "r"(v));
  return (u32)r;
}
// two E4M3 bytes (low byte first) -> bf16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_bf16x2(u32 v) {
  u32 r; const u16 h = (u16)v;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
  return r;
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
    : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_async_u2(u32 addr, u32 a, u32 b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async_u4(u32 addr, float a, float b, float c, float d, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)),
                  "r"(__float_as_uint(d)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async_q4(u32 addr, u32 a, u32 b, u32 c, u32 d, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void mbar_wait0(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
__device__ __forceinline__ void mbar_init(u32 bar, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
    :: "r"(bar), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// preattn_prep's norm (+ scale) and RoPE of one thread's 8 dims (8 lanes per 64-wide row: quarter qt = (lane >> 1) & 3,
// half j = lane & 1), the RoPE values in registers (c / sn = cos_sin[pos][qt * 8 + 4 j + p], [32 + ...]).
// y: BF16 values as fp32.
__device__ __forceinline__ void prep8c(const float* x, float* y, float eps, float scale, float4 c4v, float4 s4v,
                                       int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));
  float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
    const float cc[4] = {c4v.x, c4v.y, c4v.z, c4v.w}, ss[4] = {s4v.x, s4v.y, s4v.z, s4v.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, cc[p], f_mul_ftz(-od, ss[p])));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, cc[p], f_mul_ftz(e, ss[p])));
    }
  }
}
__device__ __forceinline__ void unpack8(uint4 v, float* x) {
  x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
  x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
}
// UMMA shared-memory descriptors (sm_100: start >> 4, LBO >> 4 @16, SBO >> 4 @32, version 1 @46, layout @61)
__device__ __forceinline__ u64 sw64_desc(u32 addr) {    // K-major SWIZZLE_64B: 64-B rows, 8-row groups 512 B apart
  return (u64)((addr >> 4) & 0x3fff) | ((u64)1 << 16) | ((u64)(512 >> 4) << 32) | ((u64)1 << 46) | ((u64)4 << 61);
}
// MN-major SWIZZLE_128B: 128-B rows (64 BF16), 8-row groups 1024 B apart
__device__ __forceinline__ u64 sw128mn_desc(u32 addr) {
  return (u64)((addr >> 4) & 0x3fff) | ((u64)(8192 >> 4) << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 46) |
         ((u64)2 << 61);
}
__device__ __forceinline__ void umma_f8(u32 d, u64 ad, u64 bd, u32 idesc, int acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}"
               :: "r"(d), "l"(ad), "l"(bd), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_bf16_ts(u32 d, u32 a_tmem, u64 bd, u32 idesc, int acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}"
               :: "r"(d), "r"(a_tmem), "l"(bd), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_commit(u32 bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void tm_ld8(u32 addr, float* v) {
  u32 r[8];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ void tm_ld16(u32 addr, float* v) {
  u32 r[16];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ float tm_ld8_redmax(u32 addr) {
  u32 r[8]; float m;
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x8.max.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, [%9];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=f"(m)
               : "r"(addr) : "memory");
  return m;
}
__device__ __forceinline__ float tm_ld16_redmax(u32 addr) {
  u32 r[16]; float m;
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {%0,%1,%2,%3,%4,%5,%6,%7,"
               "%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=f"(m)
               : "r"(addr) : "memory");
  return m;
}
__device__ __forceinline__ void tm_ld32(u32 addr, float* v) {
  u32 r[32];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 32; ++i) v[i] = __uint_as_float(r[i]);
}
// .16x32bx2: threads t and t + 16 both read TMEM lane (taddr lane + t % 16); thread t < 16 at columns taddr ..,
// thread t >= 16 at columns taddr + 16 ..
__device__ __forceinline__ void tm_ld16x2_16(u32 addr, float* v) {
  u32 r[16];
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,"
               "%8,%9,%10,%11,%12,%13,%14,%15}, [%16], 16;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(r[i]);
}
// .16x32bx2 .x8: threads t and t + 16 both read TMEM lane (taddr lane + t % 16); thread t < 16 at columns taddr ..
// + 7, thread t >= 16 at columns taddr + 8 .. + 15
__device__ __forceinline__ void tm_ld16x2_8(u32 addr, float* v) {
  u32 r[8];
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], 8;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(addr) : "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ void tm_st4(u32 addr, const u32* v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
}
__device__ __forceinline__ void tm_st8(u32 addr, const u32* v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
               : "memory");
}
__device__ __forceinline__ void tm_st16(u32 addr, const u32* v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
                  "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
    :: "r"(bar) : "memory"); }
__device__ __forceinline__ float fmax3(float a, float b, float c) { float r; asm("max.f32 %0, %1, %2, %3;"
    : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
// packed fp32 pairs (each lane IEEE RN, the same results as two mul.rn / sub.rn / add.rn)
__device__ __forceinline__ void mul2s(float& a, float& b, float s) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %4};\n\tmul.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(s));
}
__device__ __forceinline__ void mul2(float& a, float& b, float c, float d) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %5};\n\tmul.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(c), "f"(d));
}
__device__ __forceinline__ void sub2s(float& a, float& b, float s) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %4};\n\tsub.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(s));
}
__device__ __forceinline__ void add2(float& a, float& b, float c, float d) {
  asm("{\n\t.reg .b64 x, y, z;\n\tmov.b64 x, {%2, %3};\n\tmov.b64 y, {%4, %5};\n\tadd.rn.f32x2 z, x, y;\n\t"
      "mov.b64 {%0, %1}, z;\n\t}"
      : "=f"(a), "=f"(b) : "f"(a), "f"(b), "f"(c), "f"(d));
}
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor: those two pointers carry
// no __restrict__ and are read only after griddepcontrol.wait.
extern "C" __global__ void __launch_bounds__(NTHR, 1)
swa_t5(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
       long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
       const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
       float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
       const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
       int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(1024) u8 smem[];
  // Fixed by this kernel's definition. Keep the served arithmetic explicit;
  // these assignments only specialize tensor geometry and ABI flags.
  qkv_stride = 2304;
  out_stride = 1024;
  gate_tok_stride = 2304;
  gate_head_stride = 128;
  M = 8;
  q_stride = 128;
  k_col0 = 2048;
  v_col0 = 2176;
  rope = 1;
  pdl = 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  (void)tbuf;
  if (tid == 0 && (sm32(smem) & 1023)) __trap();  // the UMMA swizzle atoms assume a 1 KB aligned SMEM base
  // ---------------- graph inputs (allowed before the dependency wait)
  const int L = LDP(seq_lens + req);
  const float scale = LDP(kv_scale);
  const int* btr = bt + (long long)req * bt_req_stride;
  {
    // Warm L2 (and the TLB) with this CTA's eighth of the request's block-table row (K and V page ids, contiguous):
    // real 16-B reads, one per 32-B sector, by cp.async into scratch (the gate / row-max SMEM, written only after
    // bar 7 completes, i.e. after every attention thread's cp.async.wait_all); the window's ids are then read once the
    // sequence length has arrived. (Prefetch hints alone did not help.)
    const unsigned long long a0 = reinterpret_cast<unsigned long long>(btr) & ~31ull;
    const unsigned long long a1 = reinterpret_cast<unsigned long long>(btr + 2 * bt_kv_stride);
    const unsigned long long ns = (a1 - a0 + 31) >> 5, per = (ns + 7) >> 3;
    const unsigned long long sct = (unsigned long long)(rank + CL * h) * per + tid;
    if (tid < 256 && (unsigned long long)tid < per && sct < ns)  // (at most 256 sectors: the scratch is 4 KB)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(sm32(smem + (tid < 128 ? GATE_OFF + 16 * tid : MX_OFF + 16 * (tid - 128)))),
                      "l"(a0 + (sct << 5))
                   : "memory");
  }
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int fp_cta = (lo >> 5) + rank * (PPC * PAGES);  // partition pp of this CTA: pages fp_cta + 9 pp ..
  const int key0 = fp_cta * PG;
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  const int ntok = max(0, min(M - 2 * rank, 2));  // tokens this CTA merges: 2 rank, 2 rank + 1
  if (tid == 0) {
    mbar_init(sm32(smem + BAR_OFF), 1);
    mbar_init(sm32(smem + QBAR_OFF), 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) mbar_init(sm32(smem + KBAR_OFF + 8 * i), 1);
#pragma unroll
    for (int i = 0; i < PPC; ++i) mbar_init(sm32(smem + PVBAR_OFF + 8 * i), 2);
#pragma unroll
    for (int i = 0; i < 6; ++i) mbar_init(sm32(smem + CHUNK_OFF + 8 * i), 256);
    mbar_init(sm32(smem + KFREE_OFF), CL - 1);
    mbar_init(sm32(smem + MAXBAR_OFF), 1);
    mbar_init(sm32(smem + VSTBAR_OFF), 64);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();  // order every local mbarrier init before any warp arms, waits on, or targets it
  if (tid == 19 * 32) {
    mbar_expect(sm32(smem + BAR_OFF), (CL - 1) * ntok * 8 * ROWF * 4);
    mbar_expect(sm32(smem + MAXBAR_OFF), (CL - 1) * PPC * 64 * 4);
    mbar_expect(sm32(smem + QBAR_OFF), M * 512);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  if (warp == 15) {  // TMEM: 512 columns; partition pp at column 256 pp: S 0..143 (then O 0..63), P 144..215
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(sm32(smem + TMEM_OFF)), "r"(512) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (warp < 16) {
    // ======== attention warps: partition pp = warp / 8 on its 8 warps: thread = (row 16 sp + lane % 16, key half
    // lane / 16, column group cg): in each of the half's 3 48-key chunks c the 24 keys 48 c + 24 cg ..
    const int pp = warp >> 3, wl = warp & 7, sp = wl & 3, cg = wl >> 2, hh = lane >> 4;
    const int row = 16 * sp + (lane & 15), tk = row >> 3;  // q row = token * 8 + head
    const int kp0 = key0 + pp * KEYS;
    const int nvp = min(PAGES, max(0, (past - kp0 + PG - 1) >> 5));  // pages holding a cached key
    u8* sk = smem + SK_OFF + pp * KEYS * 64;
    // ---------------- the cached K/V of this half (keys < past): thread ptid owns the 16-B chunks c = ptid + 256 i of
    // its 288 rows (row c / 4, chunk c % 4, page 2 i + ptid / 128) and loads their page ids itself; K goes by cp.async
    // straight into the UMMA K-major SWIZZLE_64B position, V into registers (to BF16 after the wait); keys >= past
    // other than the step's own rows (written by the prep warps) and pages past the window are zero
    const int ptid = tid & 255;
    uint4 vr[5];
    {
      int pk[5], pv[5];
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int p = 2 * i + (ptid >> 7);
        pk[i] = pv[i] = -1;
        if (p < nvp) {
          const int* e = btr + (kp0 >> 5) + p;
          pk[i] = LDP(e);
          pv[i] = LDP(e + bt_kv_stride);
        }
      }
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int c = ptid + 256 * i, krow = c >> 2, chunk = c & 3, key = kp0 + krow;
        vr[i] = make_uint4(0u, 0u, 0u, 0u);
        if (c >= KEYS * 4) continue;
        if (key < past && pk[i] >= 0 && pv[i] >= 0) {
          const long long off = (krow & 31) * D + chunk * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(sm32(sk + swz8(krow, chunk))), "l"(pool + ((long long)pk[i] * HKV + h) * (PG * D) + off)
                       : "memory");
          vr[i] = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pv[i] * HKV + h) * (PG * D) + off));
        } else if (key < past || key >= L) {
          *reinterpret_cast<uint4*>(sk + swz8(krow, chunk)) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    tc_fence_before();
    asm volatile("bar.sync 3, 512;" ::: "memory");  // the TMEM address
    tc_fence_after();
    const u32 tmem = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * pp;
    const u32 tl = tmem + ((u32)(32 * sp) << 16);  // this warp's TMEM lane quarter
    const int qp = past + tk;
    const int jlo = max(lo, qp - WINDOW + 1), jhi = tk < M ? qp : -1;
    const int kb = kp0 + hh * 144 + cg * 24;  // this thread's first key (chunk c: kb + 48 c ..)
    // S starts as the row's window mask (0 inside [jlo, jhi], -inf outside: swa_cl8f's MASKINIT values) and QK
    // accumulates onto it, so the softmax below needs no per-key test
    {
#pragma unroll
      for (int c3 = 0; c3 < 3; ++c3) {
        const int kc = kb + 48 * c3;
        const u32 ta = tl + 48 * c3 + 24 * cg;
        if (__all_sync(0xffffffffu, kc >= jlo && kc + 23 <= jhi)) {
          const u32 z[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
          tm_st16(ta, z); tm_st8(ta + 16, z);
        } else {
          u32 mv[24];
#pragma unroll
          for (int e = 0; e < 24; ++e) mv[e] = ((unsigned)(kc + e - jlo) > (unsigned)(jhi - jlo)) ? 0xff800000u : 0u;
          tm_st16(ta, mv); tm_st8(ta + 16, mv + 16);
        }
      }
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");  // this thread's K chunks have landed
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // K is ready for QK
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    tc_fence_before();
    asm volatile("bar.arrive 7, 640;" ::: "memory");  // cached K and the mask are ready; prep may issue QK
    // One invocation per CTA is sufficient; repeated calls by other threads
    // have no additional side effect (PTX griddepcontrol contract).
    if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    {
      // this thread's cached V chunks -> BF16 (128-B rows, the UMMA MN-major SWIZZLE_128B layout) while QK runs; the
      // step's E4M3 rows from the prep warps' stash
      u8* sv = smem + SV_OFF + pp * KEYS * 128;
      const u8* vst = smem + VST_OFF;
      mbar_wait0(sm32(smem + VSTBAR_OFF));
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int c = ptid + 256 * i, vrow = c >> 2, part = c & 3, key = kp0 + vrow;
        if (c >= KEYS * 4) continue;
        const uint4 v = (key >= past && key < L)
            ? *reinterpret_cast<const uint4*>(vst + (key - past) * 64 + 16 * part)
            : vr[i];
        uint4 a, b;
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16);
        a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16);
        b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(sv + swz(vrow, 2 * part + 1)) = b;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // V is ready for the chunk P.V steps
    }
    const u32 quadbar = 8 + sp;  // one 128-thread barrier per row block: its 4 warps (2 partitions x 2 column groups)
    float mrow, lrow;
    mbar_wait0(sm32(smem + MMABAR_OFF + 8 * pp));
    __syncwarp();
    tc_fence_after();

    // the CTA's 576 keys (both 288-key halves pp) are one softmax partition: the row max on the raw (masked) scores
    // over both; fl(S qk_scale) is monotone in S for qk_scale > 0, so the max of the scaled scores is
    // fl(max S x qk_scale) exactly
    mrow = NEG_INF;
#pragma unroll
    for (int c3 = 0; c3 < 3; ++c3) {
      const float mr0 = tm_ld16_redmax(tl + 48 * c3 + 24 * cg);
      const float mr1 = tm_ld8_redmax(tl + 48 * c3 + 24 * cg + 16);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      mrow = fmax3(mrow, mr0, mr1);
    }
    mrow = fmaxf(mrow, __shfl_xor_sync(0xffffffffu, mrow, 16));
    float* mx = reinterpret_cast<float*>(smem + MX_OFF);  // [64 rows][pp][cg]
    float* lx = mx + 256;
    if (hh == 0) mx[row * 4 + pp * 2 + cg] = mrow;
    asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");
    {
      const float4 m4 = *reinterpret_cast<const float4*>(mx + row * 4);
      mrow = pp ? fmaxf(m4.z, m4.w) : fmaxf(m4.x, m4.y);  // this 288-key partition's row max
    }
    mrow = fmaxf(f_mul(mrow, qk_scale), -1.0e30f);  // m = max(-1e30, max sc)
    if (cg == 0) {
      // the partition's row maxima m_s (s = 2 rank + pp) to the 3 peers (4 rows per st.async), consumed by their
      // merge weights after P.V: lanes 0..15 hold rows 16 sp + lane
      const float m1 = __shfl_down_sync(0xffffffffu, mrow, 1), m2 = __shfl_down_sync(0xffffffffu, mrow, 2);
      const float m3 = __shfl_down_sync(0xffffffffu, mrow, 3);
      if (lane < 16 && (lane & 3) == 0) {
        const u32 off = sm32(smem + MAXB_OFF + ((2 * rank + pp) * 64 + 16 * sp + lane) * 4);
#pragma unroll
        for (int d = 1; d < CL; ++d) {
          const u32 dc = (rank + d) & (CL - 1);
          st_async_u4(mapa(off, dc), mrow, m1, m2, m3, mapa(sm32(smem + MAXBAR_OFF), dc));
        }
      }
    }
    {
      float l0 = 0.f, l1 = 0.f;
      float v[24];
      tm_ld16(tl + 24 * cg, v); tm_ld8(tl + 24 * cg + 16, v + 16);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int c3 = 0; c3 < 3; ++c3) {
        u32 pk[12];
#pragma unroll
        for (int e = 0; e < 24; e += 2) {
          float a = v[e], b = v[e + 1];
          mul2s(a, b, qk_scale);  // sc = S * qk_scale (-inf outside the window)
          sub2s(a, b, mrow);
          const float p0 = t_ex2(a), p1 = t_ex2(b);
          add2(l0, l1, p0, p1);
          pk[e >> 1] = bf16x2(p0, p1);
        }
        tm_st8(tl + 144 + 24 * c3 + 12 * cg, pk); tm_st4(tl + 144 + 24 * c3 + 12 * cg + 8, pk + 8);
        if (c3 < 2) {
          // the next chunk's scores are read before this chunk's P.V may start: the P.V accumulator (columns 0..63)
          // overlaps the score columns of chunks 0 and 1
          tm_ld16(tl + 48 * (c3 + 1) + 24 * cg, v); tm_ld8(tl + 48 * (c3 + 1) + 24 * cg + 16, v + 16);
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        }
        // chunk c3's P is in TMEM: the prep warps' issuer runs its 6 P.V steps while this warp goes on
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        tc_fence_before();
        mbar_arrive(sm32(smem + CHUNK_OFF + 8 * (3 * pp + c3)));
      }
      lrow = f_add(l0, l1);
    }
    // this thread's share of the partition's row sum (key halves here, cg via SMEM)
    lrow = f_add(lrow, __shfl_xor_sync(0xffffffffu, lrow, 16));
    if (hh == 0) lx[row * 4 + pp * 2 + cg] = lrow;
    asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");  // lx of this row block
    // the served merge's weights of this CTA's two partitions s = 2 rank + q, computed while the last P.V steps run:
    // w_s = ex2(m_s - m_max) over the 8 partitions' maxima (0 for an empty partition); this CTA's share of the merge
    // sums: sum_q w_s O_s, sum_q w_s l_s
    float den, w0, w1;
    {
      const float l0 = f_add(lx[row * 4], lx[row * 4 + 1]), l1 = f_add(lx[row * 4 + 2], lx[row * 4 + 3]);
      const float4 m4 = *reinterpret_cast<const float4*>(mx + row * 4);
      const float mp0 = fmaxf(f_mul(fmaxf(m4.x, m4.y), qk_scale), -1.0e30f);
      const float mp1 = fmaxf(f_mul(fmaxf(m4.z, m4.w), qk_scale), -1.0e30f);
      mbar_wait0(sm32(smem + MAXBAR_OFF));
      const float* mb8 = reinterpret_cast<const float*>(smem + MAXB_OFF) + row;
      float mmax = fmaxf(mp0, mp1);
#pragma unroll
      for (int s = 0; s < NPART; ++s)
        if ((s >> 1) != rank) mmax = fmaxf(mmax, mb8[s * 64]);
      w0 = l0 > 0.f ? t_ex2(f_sub(mp0, mmax)) : 0.f;
      w1 = l1 > 0.f ? t_ex2(f_sub(mp1, mmax)) : 0.f;
      den = f_add(f_mul(w0, l0), f_mul(w1, l1));
    }
    mbar_wait0(sm32(smem + PVBAR_OFF));
    mbar_wait0(sm32(smem + PVBAR_OFF + 8));
    __syncwarp();
    tc_fence_after();
    // O of this thread's row (lane % 16), columns cb .. cb + 7, cb = cg * 32 + pp * 16 + 8 hh, of both partitions
    // (each: its two key halves, TMEM lanes 16 sp .. and + 16, added in fp32, x dequant), weighted and added
    const int cb = cg * 32 + pp * 16 + 8 * hh;
    float o[8];
    {
      const u32 tq = tmem - 256 * pp + ((u32)(32 * sp) << 16) + cg * 32 + pp * 16;
      float oa[8], ob[8], oc[8], od[8];
      tm_ld16x2_8(tq, oa);
      tm_ld16x2_8(tq + (16u << 16), ob);
      tm_ld16x2_8(tq + 256, oc);
      tm_ld16x2_8(tq + 256 + (16u << 16), od);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      tc_fence_before();
#pragma unroll
      for (int d = 0; d < 8; d += 2) {
        float a = f_mul(f_add(oa[d], ob[d]), dequant), b = f_mul(f_add(oa[d + 1], ob[d + 1]), dequant);
        float c = f_mul(f_add(oc[d], od[d]), dequant), e = f_mul(f_add(oc[d + 1], od[d + 1]), dequant);
        mul2s(a, b, w0);
        mul2s(c, e, w1);
        add2(a, b, c, e);
        o[d] = a; o[d + 1] = b;
      }
    }
    // row = token * 8 + head belongs to CTA token / 2 = sp (its row lane % 16): every row's share is staged on
    // partition 0's V region (dead after both P.Vs) at row * ROWF; the local rows are read there by the merge, each
    // remote row block (16 rows, 4352 B) goes to its owner's receive slot (rank) by one bulk copy
    {
      float* stg = reinterpret_cast<float*>(smem + SV_OFF) + row * ROWF;
      *reinterpret_cast<float4*>(stg + cb) = make_float4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<float4*>(stg + cb + 4) = make_float4(o[4], o[5], o[6], o[7]);
      if (pp == 0 && cg == 0 && hh == 0) *reinterpret_cast<float4*>(stg + 64) = make_float4(den, 0.f, 0.f, 0.f);
    }
    if (sp != rank && 2 * sp < M) {  // warp-uniform
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the staged rows are read by the bulk copy
      asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");  // row block sp is staged
      if (pp == 0 && cg == 0 && lane == 0) {
        mbar_wait0(sm32(smem + KFREE_OFF));  // the peers' K regions are free
        const u32 src = sm32(smem + SV_OFF + 16 * sp * ROWF * 4);
        const u32 dst = mapa(sm32(smem + RECV_OFF + rank * 16 * ROWF * 4), sp), mb = mapa(sm32(smem + BAR_OFF), sp);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(src), "r"(16 * ROWF * 4), "r"(mb) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
    asm volatile("bar.sync 6, 640;" ::: "memory");  // both partitions are done with TMEM and staged; gate in SMEM
    if (warp == 15) {
      tc_fence_after();
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem - 256), "r"(512) : "memory");
    }
    // ---------------- merge (row warp = token 2 rank + warp / 8, head warp % 8) once its 8 partials have landed
    const int mrow_t = 2 * rank + (warp >> 3), mrow_h = warp & 7;
    if (mrow_t < M) {
      const u32 g2 = *reinterpret_cast<const u32*>(smem + GATE_OFF + warp * 128 + lane * 4);
      const float sg0 = bf2f(g2), sg1 = bf2f(g2 >> 16);  // BF16(1 / (1 + exp(-gate)))
      mbar_wait0(sm32(smem + BAR_OFF));

      const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
      const int rr = warp;
      // the served merge's sums: the 4 CTAs' pre-weighted shares (partitions 2c, 2c + 1) added in CTA order
      float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
      for (int c = 0; c < CL; ++c) {
        const float* part = c == rank ? reinterpret_cast<const float*>(smem + SV_OFF) + (rank * 16 + rr) * ROWF
                                      : recv + (c * 16 + rr) * ROWF;
        den = f_add(den, part[64]);
        const float2 o2 = *reinterpret_cast<const float2*>(part + 2 * lane);
        add2(n0, n1, o2.x, o2.y);
      }
      const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
      float s0 = a0, s1 = a1;
      mul2(s0, s1, a0, a1);
      float sq = f_add(s0, s1);
#pragma unroll
      for (int of = 1; of < 32; of <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, of);
      const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
      float r0 = a0, r1 = a1;
      mul2s(r0, r1, inv);
      const u32 nr = bf16x2(r0, r1);
      r0 = bf2f(nr); r1 = bf2f(nr >> 16);
      mul2(r0, r1, sg0, sg1);
      *reinterpret_cast<u32*>(out + (long long)(req * M + mrow_t) * out_stride + (h * GQ + mrow_h) * D + 2 * lane) =
          bf16x2(r0, r1);
      // (the bulk copy issuer: its source rows have been read before the CTA may exit)
      if (warp < CL && warp != rank && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");

    }
  } else {
    // ======== prep warps: positions and the step's page ids (graph inputs), the dependency wait, then the projection
    // rows: q of the CTA's two tokens (16 rows, 8 lanes per row) multicast as E4M3 to the cluster;
    // the step's K / V rows (warps 16-17, 8 lanes per token) appended to the pool and to SMEM; the two partitions' QK;
    // the cached V -> BF16
    const int u = tid - NAT;  // 0..127
    const int r = u >> 3, qt = (u >> 1) & 3, j = u & 1;
    const int qtok = 2 * rank + (r >> 3), head = r & 7, t = u >> 3;
    const bool kvw = u < 64;  // warps 16-17
    const int pos_q = qtok < M ? (int)LDP(positions + req * M + qtok) : 0;
    const int pos_k = (kvw && t < M) ? (int)LDP(positions + req * M + t) : 0;
    if (u < 16) {
      const int tt = u >> 1, kv = u & 1, pos = past + tt, page = pos >> 5;
      int pid = -1;
      if (tt < M && page >= fp_cta && page < fp_cta + PPC * PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * tt + kv] = pid;
    }
    float4 cq = make_float4(0.f, 0.f, 0.f, 0.f), sq = cq, ck = cq, sk4 = cq;
    if (rope) {
      const float* rq = cos_sin + (long long)pos_q * 64 + qt * 8 + 4 * j;
      cq = LDP(reinterpret_cast<const float4*>(rq)); sq = LDP(reinterpret_cast<const float4*>(rq + 32));
      if (kvw) {
        const float* rk = cos_sin + (long long)pos_k * 64 + qt * 8 + 4 * j;
        ck = LDP(reinterpret_cast<const float4*>(rk)); sk4 = LDP(reinterpret_cast<const float4*>(rk + 32));
      }
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    // the merge rows' gate (row u / 8 = token 2 rank + u / 64, head (u / 8) % 8; 8 values per thread): sigmoid on the
    // prep warps once the QKs are issued, BF16 into SMEM for the merge warps
    const int gmt = 2 * rank + (u >> 6);
    uint4 gv4 = make_uint4(0u, 0u, 0u, 0u);
    if (gmt < M)
      gv4 = *reinterpret_cast<const uint4*>(gate + (long long)(req * M + gmt) * gate_tok_stride +
                                            (long long)(h * GQ + ((u >> 3) & 7)) * gate_head_stride + 8 * (u & 7));
    uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv4 = qv, vv4 = qv;
    if (qtok < M) qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + qtok) * qkv_stride +
                                                       (long long)(h * GQ + head) * q_stride + qt * 16 + 8 * j);
    if (kvw && t < M) {
      kv4 = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride +
                                            k_col0 + h * D + qt * 16 + 8 * j);
      vv4 = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride +
                                            v_col0 + h * D + qt * 16 + 8 * j);
    }
    asm volatile("bar.sync 4, 128;" ::: "memory");  // wpid
    const bool kvwork = wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0;  // this CTA's pages hold step keys
    if (kvw && !kvwork) mbar_arrive(sm32(smem + VSTBAR_OFF));  // (no step rows here)
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's Q mbarrier is armed
    if (qtok < M) {
      float x[8], y[8];
      unpack8(qv, x);
      prep8c(x, y, prep_eps, q_scale, cq, sq, rope);
      u32 q8[2];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));
        const u32 e = bf16x2_e4m3x2(ab);
        if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
      }
      // the lane pair j = 0 / 1 holds one 16-B chunk of the row: sent as one st.async per CTA by j = 0
      const u32 p0 = __shfl_down_sync(0xffffffffu, q8[0], 1), p1 = __shfl_down_sync(0xffffffffu, q8[1], 1);
      const u32 qbar = sm32(smem + QBAR_OFF);
      const u32 dst = sm32(smem + SQ_OFF + swz8(qtok * 8 + head, qt));
      if (j == 0) {
#pragma unroll
        for (int c = 0; c < CL; ++c) st_async_q4(mapa(dst, c), q8[0], q8[1], p0, p1, mapa(qbar, c));
      }
    }
    int pidv = -1;
    if (kvw && kvwork) {
      const int pidk = t < M ? wpid[2 * t] : -1;
      pidv = t < M ? wpid[2 * t + 1] : -1;
      float x[8], y[8];
      unpack8(kv4, x);
      prep8c(x, y, prep_eps, 1.0f, ck, sk4, rope);  // keys
      const int pos = past + t, krow = pos - key0;
      u32 ke[2], ve[2];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32 ab = bf16x2(f_mul(y[2 * p], sb), f_mul(y[2 * p + 1], sb));
        const u32 e = bf16x2_e4m3x2(ab);
        if (p & 1) ke[p >> 1] |= e << 16; else ke[p >> 1] = e;
      }
      unpack8(vv4, x);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32 ab = bf16x2(f_mul(x[2 * p], sb), f_mul(x[2 * p + 1], sb));
        const u32 e = bf16x2_e4m3x2(ab);
        if (p & 1) ve[p >> 1] |= e << 16; else ve[p >> 1] = e;
      }
      if (pidk >= 0)
        *reinterpret_cast<uint2*>(pool + ((long long)pidk * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j) =
            make_uint2(ke[0], ke[1]);
      if (pidv >= 0)
        *reinterpret_cast<uint2*>(pool + ((long long)pidv * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j) =
            make_uint2(ve[0], ve[1]);
      if (pidv >= 0) *reinterpret_cast<uint2*>(smem + VST_OFF + t * 64 + qt * 16 + 8 * j) = make_uint2(ve[0], ve[1]);
      mbar_arrive(sm32(smem + VSTBAR_OFF));  // the step's V row is in the stash
      if (pidk >= 0) *reinterpret_cast<uint2*>(smem + SK_OFF + swz8(krow, qt) + 8 * j) = make_uint2(ke[0], ke[1]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    // Complete the local writer barrier with the 512 attention threads, then issue this CTA's two partition QKs
    // (accumulating onto the masks) from prep warps 16 and 17
    tc_fence_before();
    asm volatile("bar.sync 7, 640;" ::: "memory");
    const int ipp = warp - 16;
    if (ipp < 2 && lane == 0) {
      tc_fence_after();
      mbar_wait0(sm32(smem + QBAR_OFF));
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      const u32 tmem0 = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * ipp;
      const u32 idesc = (1u << 4) | ((144u >> 3) << 17) | ((64u >> 4) << 24);
      const u32 sk0 = sm32(smem + SK_OFF + ipp * KEYS * 64);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          umma_f8(tmem0 + ((u32)(16 * h2) << 16), sw64_desc(sm32(smem + SQ_OFF) + 32 * ks),
                  sw64_desc(sk0 + h2 * 144 * 64 + 32 * ks), idesc, 1);
      }
      umma_commit(sm32(smem + MMABAR_OFF + 8 * ipp));
    }
    {
      float gx[8];
      unpack8(gv4, gx);
      u32 sgp[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float s0 = 1.f / (1.f + __expf(-gx[2 * p])), s1 = 1.f / (1.f + __expf(-gx[2 * p + 1]));
        sgp[p] = bf16x2(s0, s1);
      }
      *reinterpret_cast<uint4*>(smem + GATE_OFF + u * 16) = make_uint4(sgp[0], sgp[1], sgp[2], sgp[3]);
    }
    asm volatile("bar.arrive 6, 640;" ::: "memory");  // the gate sigmoids are in SMEM (read by the merge)
    if (u == 64) {
      // (an idle prep thread) both QKs have read K: the K region may now receive the peers' partials
      mbar_wait0(sm32(smem + MMABAR_OFF));
      mbar_wait0(sm32(smem + MMABAR_OFF + 8));
#pragma unroll
      for (int d = 1; d < CL; ++d)
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                     :: "r"(mapa(sm32(smem + KFREE_OFF), (rank + d) & (CL - 1))) : "memory");
    }
    const int pipp = ipp >> 1, ih = ipp & 1;
    if (pipp < 2 && lane == 0) {
      // One prep warp owns one key half of partition pipp: three 16-key
      // P.V steps per 48-key chunk as soon as that chunk's P is in TMEM.
      // idesc: D f32, A / B BF16, A (TMEM) K-major, B (V) MN-major, N = 64, M = 64
      const u32 idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((64u >> 3) << 17) | ((64u >> 4) << 24);
      const u32 tm = *reinterpret_cast<volatile u32*>(smem + TMEM_OFF) + 256 * pipp;
      const u32 svb = sm32(smem + SV_OFF + pipp * KEYS * 128);
#pragma unroll 1
      for (int c3 = 0; c3 < 3; ++c3) {
        mbar_wait0(sm32(smem + CHUNK_OFF + 8 * (3 * pipp + c3)));
        tc_fence_after();
#pragma unroll
        for (int s3 = 0; s3 < 3; ++s3) {
          const int s = 3 * c3 + s3;
          umma_bf16_ts(tm + ((u32)(16 * ih) << 16), tm + ((u32)(16 * ih) << 16) + 144 + 8 * s,
                       sw128mn_desc(svb + (ih * 144 + 16 * s) * 128), idesc, s);
        }
      }
      umma_commit(sm32(smem + PVBAR_OFF + 8 * pipp));
    }
  }
}

// host launcher replaced by swa_block._cl8_launch; launch shape exported for it:
extern "C" __device__ const int swa_kf_smem_bytes = SMEM_BYTES;
extern "C" __device__ const int swa_kf_threads = NTHR;
extern "C" __device__ const int swa_kf_cluster = 4;

"""

#: variant -> (NVRTC source, kernel name):
#: 6ded (chunked P.V, 115 KB SMEM: co-resides with a 100 KB consumer CTA),
#: bddf (576-key structure with the served rounding points, 117.5 KB).
VARIANTS = {"bddf": (SRC_bddf, "swa_t5"), "6ded": (SRC_6ded, "swa_c14")}
