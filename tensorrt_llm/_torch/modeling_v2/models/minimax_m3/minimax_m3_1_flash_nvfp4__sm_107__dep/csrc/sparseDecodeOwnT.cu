/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// OWN-K: MiniMax-M3 block-sparse decode over the packed-NVFP4 paged cache with the KeepsAb M = 128 query tile (a
// request's 8 MTP rows x 16 heads), each union block's K / V dequantized once.
//
// Work: the union of the blocks a (request, KV head)'s 8 MTP rows selected, split into equal weighted shares per CTA
// (a block weighs kWBlock + kWUnit per row that selected it, and each item adds kWSeg; a block goes to the CTA whose
// share holds its start). Per union block x: K_x and V_x are dequantized once into smem; S = Q . K_x^T (M 128
// queries, N 128 keys) into S buffer x % 2; softmax WG g takes keys 64 g .. 64 g + 63 with one query per thread (rows
// that did not select the block get P = 0); O_g += P_g . V_x over those keys (P in TMEM). The segment epilogue combines
// the two WGs' O, m and l.
// Main-kernel roles, 20 warps:
//   warps 0-3 / 4-7   softmax WG 0 / 1 (each block's first / last 64 keys): per thread, the max, a lazy rescale of O_g
//                     and l when it exceeds the stale max by 2^8, ex2, l, P (FP16) over S; both run each epilogue;
//   warps 10, 11, 14, 15 K transform (+ each segment's Q tile), on sub-partitions 2 and 3: smem packed row ->
//                        FP16 -> the K tile;
//   warps 8, 9, 12, 13   V transform, on sub-partitions 0 and 1: smem packed row -> FP16 -> the V tile;
//   (each transform's code then fills only its own sub-partitions' instruction caches; within a role, warp
//   8 + 4 b2 + 2 b1 + b0 takes rows 32 (b0 + 2 b2) .. + 31);
//   warp 16           one thread issuing tcgen05 kind::f16: QK of block x, then PV of block x - 1; also allocates
//                     TMEM;
//   warp 17           one thread issuing cp.async.bulk of each block's packed K / V + scales into a 3-stage ring;
//   warps 18-19       idle.
// The merges wait per item, on the range its last CTA publishes once every CTA covering it has written its
// segment (DEP_OWNT_MREL: on the range its first CTA publishes and its CTAs' arrival count), so a finished item's merge
// runs during the main kernel's tail.
// Numerics: NVFP4 K / V dequantized to FP16 (exact), E4M3 q widened to FP16, QK and PV on FP16 tensor cores with FP32
// accumulation, a base-2 online softmax. Not bitwise LC2: both stay within the float64-reference band.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/csrc/sparseDecodeOwnT.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

// tcgen05, setmaxnreg and cp.async.bulk need an arch- or family-specific SM10x target. Every other architecture of
// the build compiles the kernels to empty bodies, which minimaxM3Sm107SparseDecodeOwnTConfigure refuses.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1100)                                        \
    && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)                                      \
        || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define MINIMAX_M3_OWN_T_ENABLED 1
#else
#define MINIMAX_M3_OWN_T_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

#define OWNT_WAIT_ACC(acc, a, parity, tag) mbar_wait(a, parity, tag)

namespace
{

using Params = MinimaxM3Sm107SparseDecodeOwnTParams;

constexpr int kMaxItems = kMinimaxM3Sm107SparseDecodeOwnTMaxItems;

constexpr int kHeads = 16;
constexpr int kDim = 128;
constexpr int kPage = 128;
constexpr int kTopk = 16;
constexpr int kRows = kMinimaxM3Sm107SparseDecodeOwnTRows;
constexpr int kQ = kRows * kHeads;
constexpr int kU = kRows * kTopk;
constexpr int kWarps = 20;
constexpr int kThreads = kWarps * 32;
constexpr int kMaxSegs = 16;
constexpr int kMaxBlocks = 256;
// Items whose span meets a share: all own a block start there but at most one, the item holding the share's start.
constexpr int kMaxCands = kMaxSegs + 1;
// Work-partition weights: a union block costs the same whichever of its rows selected it (both WGs take all of its
// keys for every query; a warp whose rows did not select it only zeroes its P), and a segment about four blocks (its
// epilogue). kMaxBlockW bounds one block's weight.
constexpr int kWUnit = 0;
constexpr int kWBlock = 60;
constexpr int kWSeg = 240;
constexpr int kMaxBlockW = kWBlock + kWUnit * kRows;
// Fixed block weights (kWUnit 0): an item's block j starts kWBlock j after the item, which weighs kWBlock count + kWSeg
// (0 without blocks), so the fast plan derives own_t_union's u_wpre / u_wt instead of loading them.
constexpr bool kFixedBlockWeights = kWUnit == 0;
// plan()'s 32-item chunks per lane for up to 64 items (16 requests x 4 KV heads); larger launches take kMaxItems / 32.
constexpr int kSmallPlanPer = 2;
constexpr float kNegInf = -__builtin_huge_valf();
constexpr float kRescaleLog2 = 8.0F;

// setmaxnreg budgets. setmaxnreg.inc only draws on registers released by setmaxnreg.dec, so the five warps of an SMSP
// (one per role group) must fit the launch allocation; minimaxM3Sm107SparseDecodeOwnTConfigure refuses any other
// register count.
constexpr int kRegLaunch = 96;
constexpr int kRegSoftmax = 144;
constexpr int kRegTransform = 64;
constexpr int kRegAux = 64;
static_assert(2 * kRegSoftmax + 2 * kRegTransform + kRegAux <= 5 * kRegLaunch, "setmaxnreg pool");
static_assert(kWarps == 20 && kRegLaunch * kThreads <= 65536, "launch allocation");

constexpr int kPkStages = 3;
constexpr int kPkBytes = 18432; // per stage: K 8192 | K scales 1024 | V 8192 | V scales 1024
constexpr int kPkKsc = 8192;
constexpr int kPkV = 9216;
constexpr int kPkVsc = 17408;
// FP16 tiles in the no-swizzle canonical layout, 128 rows x 128 columns: element (row n, column d) at
// (n / 8) 2048 + (d / 8) 128 + (n % 8) 16 + (d % 8) 2.
constexpr int kSmemPk = 0;
constexpr int kSmemK = kSmemPk + kPkStages * kPkBytes; // 2 x 32768: K (QK B, K-major: row = key, column = dim)
constexpr int kSmemV = kSmemK + 2 * 32768;             // 2 x 32768: V (PV B, MN-major: row = key, column = dim)
constexpr int kSmemQ = kSmemV + 2 * 32768;             // 32768: Q (QK A, K-major: row = query, column = dim)
constexpr int kSmemML = kSmemQ + kQ * kDim * 2;        // [2 WG][128 queries] (m, l) for the epilogue
constexpr int kSmemSeg = kSmemML + 2 * kQ * 8;
constexpr int kSmemBlk = kSmemSeg + kMaxSegs * 40;
constexpr int kSmemBar = kSmemBlk + kMaxBlocks * 16;
constexpr int kSmemMisc = kSmemBar + 512;
constexpr int kSmemBytes = kSmemMisc + 64;
static_assert(kSmemBytes <= 227 * 1024, "the main kernel's dynamic shared memory exceeds the SM10x opt-in limit");

constexpr uint32_t kTmemCols = 512;
// Lane = query (row 16 r + head). S buffer b: fp32, column = key, of the blocks x with x % 2 = b; WG g's P (FP16 pairs,
// keys 2 c, 2 c + 1 in column c) over the first 32 columns of its keys 64 g .. 64 g + 63. O_g: fp32, column = dim,
// over WG g's keys of the segment's blocks.
constexpr uint32_t kColS = 0;   // 2 buffers x 128
constexpr uint32_t kColO = 256; // 2 WG x 128
// The split-P pipeline (DEP_OWNT_XL one S, kXl == 3): one S buffer (columns 0 .. 127) and two P buffers in the
// second S buffer's columns: P buffer b, WG g at kColP + 64 b + 32 g (FP16 pairs of the WG's 64 keys). The softmax
// releases S once it has loaded it (SFree), so the next block's QK runs while it computes P.
constexpr uint32_t kColP = 128;

enum : int
{
    kBarPkFull = 0,
    kBarPkFree = 4,
    kBarKFull = 8,
    kBarKFree = 10,
    kBarVFull = 12,
    kBarVFree = 14,
    kBarQFull = 16,
    kBarQFree = 17,
    kBarSFull = 18, // per S buffer
    kBarPFull = 20, // per S buffer: both WGs' P
    kBarPDone = 22, // per S buffer: the block's PVs are done (P read, O_0 / O_1 written)
    kBarOReady = 24,
    kBarOFree = 25,
    kBarSFree = 26, // split-P: the softmax has loaded the S buffer (both WGs)
    kBarSpec = 27,  // DEP_OWNT_MSPEC: the plan's union window has landed
    kBarSLoad = 28, // kLvQ4, per S buffer: the softmax has loaded the block's S (both WGs)
    kBarQg = 30,    // kLvQ4, per segment: the segment's query scales are in shared memory
    kBarCount = 46
};

static_assert(8 * kBarCount <= kSmemMisc - kSmemBar, "the barriers fit their smem area");

// kind::f16: D F32, A / B F16, M 128, N 128. QK: A (Q) and B (K) K-major in smem. PV: A (P) in TMEM, B (V) MN-major.
constexpr uint32_t kIdescQK = (1U << 4) | (16U << 17) | (8U << 24);
constexpr uint32_t kIdescPV = kIdescQK | (1U << 16);

struct Seg
{
    int item, a, n, split, seg_id, req, kvh, seq;
    int cf, nsg; // the item's CTAs: cf .. cf + nsg - 1
};

static_assert(kMaxCands * (kU * 16 + static_cast<int>(sizeof(Seg))) <= 2 * 32768, "plan()'s staging fits the K tile");

static_assert(sizeof(Seg) == 40, "the segment table's smem stride");

// The stock plan's levers, the main kernel's kLv template bits (other prologues take none). Each gives the same plan,
// segments, block list and ring contents, so the same outputs, bitwise; kLv 0 is the stock kernel.
//   kLvSpec (DEP_OWNT_MSPEC): the request lengths are staged in shared memory before the dependency wait (not in late
//     CTAs, late_cta(), which load them in the plan as the stock kernel does), and an idle warp bulk-copies the union
//     entries (page, block, mask) of a window of kSpecItems items around the CTA's proportional item into shared
//     memory right after the wait, beside the plan's count loads; a candidate inside the window reads its entries
//     there instead of a second dependent L2 round trip.
//   kLvWarm (DEP_OWNT_MWARM): the plan warps run plan() twice through one loop: a dry pass before their dependency wait
//     on fake inputs (no union loads, no global stores, its shared-memory results rewritten), so the real pass after
//     the wait runs code the SM has already fetched. Late CTAs (late_cta()) skip the dry pass.
//   kLvRel (DEP_OWNT_MREL, with its merge kernel instance): the merge handshake. At the next segment's first PV and
//     at the CTA's end the MMA issuer counts the segment's arrival with a release reduction (release_arrive) instead of
//     a fence, an atomic it waits on and, from the item's last CTA, the range's publication (arrive_item); the item's
//     first CTA publishes the range with its arrival. The merge waits for the range, then for the item's arrival count,
//     and loads the V global scale before its waits.
constexpr int kLvSpec = 1;
constexpr int kLvWarm = 8;
constexpr int kLvRel = 16;
// kLvQ4 (DEP_OWNT_Q4, not bitwise; opt-in): QK on kind::mxf4nvf4 with block-16 UE4M3 scales. K enters the MMA as the
// cache holds it (E2M1 codes and their scales: the K transform only re-lays the bytes out, no conversion); each query
// is the sum of two NVFP4 terms (hi + lo, own_t_qsplit's split of the E4M3 query, with a power-of-two row scale g that
// the softmax applies), so QK is four K-64 MMAs (hi then lo, accumulating into one S). PV is unchanged.
//   The scale factors live in tensor memory, which S, O_0 and O_1 fill: block x's six scale atoms (Q hi / lo and K,
//   K 0..63 and 64..127, 4 columns each) go to columns 32 .. 55 of the other S buffer, dead once softmax WG 0 (the only
//   reader of columns 0 .. 63; P uses 0 .. 31 and 64 .. 95) has loaded block x - 1's S from it (kBarSLoad). The K
//   transform, on warps 8 .. 11 (one per TMEM lane quarter; the V transform on 12 .. 15), stores them there
//   (tcgen05.st) after its byte copy and before it arrives K-full: no scale copies on the tensor pipe.
constexpr int kLvQ4 = 4096;
// kLvP16 (DEP_OWNT_P16, not bitwise; default ON): a split segment's partial O goes to the workspace in BF16 (8 bytes
// per query and dim quad, same [segment][dim / 4][query] order) instead of FP32, and the merge (its kP16 instance)
// reads it so; its m and l stay FP32. Half the partial bytes the main kernel writes and the merge reads.
constexpr int kLvP16 = 16384;
// The smallest call DEP_OWNT_P16 takes, in (request, KV head) items.
constexpr int kP16MinItems = 32;

// kLvQ4's tiles: the no-swizzle K-major E2M1 layout, 128 rows x 64 bytes, element (row n, column d) in the byte at
// (n / 8) 512 + (d / 32) 128 + (n % 8) 16 + (d % 32) / 2 (the even column in the low nibble), so LBO 128, SBO 512, and
// the K 64 .. 127 MMA starts 256 bytes in. A scale atom is the 512-byte unit tcgen05.cp 32x128b.warpx4 copies: the
// 4 scale bytes of row m's 64 columns at (m % 32) 16 + (m / 32) 4.
constexpr int kQ4Tile = 8192;
constexpr int kQ4Atom = 512;
constexpr int kSmemQ4Hi = kSmemQ;                 // Q hi codes
constexpr int kSmemQ4Lo = kSmemQ + kQ4Tile;       // Q lo codes
constexpr int kSmemQ4Sf = kSmemQ + 2 * kQ4Tile;   // 4 atoms: hi K 0..63, hi K 64..127, lo K 0..63, lo 64..127
constexpr int kSmemQ4G = kSmemQ4Sf + 4 * kQ4Atom; // [kMaxSegs][kQ] float: each segment's query row scales g
constexpr int kSmemQ4K = kSmemK;                  // 2 buffers of K codes
constexpr int kSmemQ4Ksf = kSmemK + 2 * kQ4Tile;  // 2 buffers x 2 atoms of K scales
static_assert(kSmemQ4G + kMaxSegs * kQ * 4 <= kSmemQ + kQ * kDim * 2, "kLvQ4's query tiles fit the Q tile");
static_assert(kSmemQ4Ksf + 4 * kQ4Atom <= kSmemK + 2 * 32768, "kLvQ4's K tiles fit the K tiles");
// The scale atoms of block x: columns kColS + 128 ((x + 1) % 2) + kColQ4Sf + 4 j, j = Q hi 0 / 1, Q lo 0 / 1, K 0 / 1.
constexpr uint32_t kColQ4Sf = 32;
// own_t_qsplit's record of one query (token t, query head hq) in the workspace, at (t kv_heads 16 + hq) kQ4Rec:
// hi codes 64 bytes | lo codes 64 | hi scales 8 (UE4M3, one per 16 columns) | lo scales 8 | g (float) | padding.
constexpr int kQ4Rec = 160;
// kind::mxf4nvf4: A / B E2M1 (format 1), K-major, UE4M3 scales (bit 23 0), scale ids 0, N 128, M 128, K 64.
constexpr uint32_t kIdescQ4 = (1U << 7) | (1U << 10) | (16U << 17) | (8U << 24);

constexpr int kSpecHalf = 5;
constexpr int kSpecItems = 2 * kSpecHalf + 1;
// The window lives in the V tiles, which only the V transform writes, after the plan.
constexpr int kSmemSpecSeq = kSmemV; // [kMaxItems] request lengths (requests <= items)
constexpr int kSmemSpecPage = kSmemSpecSeq + kMaxItems * 4;
constexpr int kSmemSpecBlk = kSmemSpecPage + kSpecItems * kU * 4;
constexpr int kSmemSpecMask = kSmemSpecBlk + kSpecItems * kU * 4;
static_assert(kSmemSpecMask + kSpecItems * kU <= kSmemV + 2 * 32768, "the plan's union window fits the V tiles");
static_assert(kSmemSpecPage % 16 == 0 && kSmemSpecBlk % 16 == 0 && kSmemSpecMask % 16 == 0, "bulk-copy alignment");

struct Ws
{
    int* u_count;
    int* u_start;
    int* u_page;
    int* u_blk;
    uint8_t* u_mask;
    int* u_wpre; // [items][kU]: the weight of the item's union blocks before block j
    int* u_wt;   // [items]: the item's weight on the work line (0 without blocks)
    float* part_o;
    float* part_m;
    float* part_l;
    int* u_arrive;              // [items]: the item's CTAs whose outputs are written
    unsigned long long* u_desc; // [items]: the item's CTA range for the merge (see pack_desc), stored inverted
    int* u_readers;             // [items]: the merge CTAs that have read the item's range
};

// kLvQ4: own_t_qsplit's records, [items * kQ][kQ4Rec] (see kQ4Rec), right after part_l in the workspace (carve). Not a
// Ws field, so the kernels without kLvQ4 keep their parameter layout.
static_assert(sizeof(float) * kQ % 256 == 0, "part_l ends 256-aligned, where carve puts the split's records");

__host__ __device__ __forceinline__ uint8_t* q4_records(Ws const& ws, int grid, int items)
{
    return reinterpret_cast<uint8_t*>(ws.part_l + (static_cast<int64_t>(grid) + items) * kQ);
}

size_t align256(size_t x)
{
    return (x + 255) & ~static_cast<size_t>(255);
}

// With base 0 the pointers are the byte offsets.
Ws carve(void* base, int items, int grid, size_t* total)
{
    Ws w;
    uintptr_t const b = reinterpret_cast<uintptr_t>(base);
    size_t off = 0;
    auto take = [&](size_t bytes)
    {
        auto* p = reinterpret_cast<uint8_t*>(b + off);
        off += align256(bytes);
        return p;
    };
    int64_t const segs = static_cast<int64_t>(grid) + items;
    // The per-item merge handshake first, at offsets no call's item count or grid moves: it starts zeroed and each
    // call leaves it zeroed (the merge's last reader of every item), whichever calls share the workspace.
    w.u_arrive = reinterpret_cast<int*>(take(sizeof(int) * kMaxItems));
    w.u_desc = reinterpret_cast<unsigned long long*>(take(sizeof(unsigned long long) * kMaxItems));
    w.u_readers = reinterpret_cast<int*>(take(sizeof(int) * kMaxItems));
    w.u_count = reinterpret_cast<int*>(take(sizeof(int) * items));
    w.u_start = reinterpret_cast<int*>(take(sizeof(int) * (items + 1)));
    w.u_page = reinterpret_cast<int*>(take(sizeof(int) * items * kU));
    w.u_blk = reinterpret_cast<int*>(take(sizeof(int) * items * kU));
    w.u_mask = take(static_cast<size_t>(items) * kU);
    w.u_wpre = reinterpret_cast<int*>(take(sizeof(int) * items * kU));
    w.u_wt = reinterpret_cast<int*>(take(sizeof(int) * items));
    w.part_o = reinterpret_cast<float*>(take(sizeof(float) * segs * kQ * kDim));
    w.part_m = reinterpret_cast<float*>(take(sizeof(float) * segs * kQ));
    w.part_l = reinterpret_cast<float*>(take(sizeof(float) * segs * kQ));
    take(static_cast<size_t>(items) * kQ * kQ4Rec); // kLvQ4's split records, at q4_records()
    if (total != nullptr)
        *total = off;
    return w;
}

__device__ __forceinline__ uint32_t smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint32_t a)
{
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" ::"r"(a) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}

__device__ __forceinline__ bool mbar_try(uint32_t a, uint32_t parity)
{
    uint32_t ok;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(a), "r"(parity)
        : "memory");
    return ok != 0;
}

// A plain try-wait loop (tag names the barrier at the call site).
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity, [[maybe_unused]] int tag)
{
    while (!mbar_try(a, parity))
    {
    }
}

__device__ __forceinline__ void bulk_g2s(uint32_t dst, void const* src, uint32_t bytes, uint32_t bar)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
}

__device__ __forceinline__ void tc_fence_before()
{
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_fence_after()
{
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void fence_async_smem()
{
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tc_commit(uint32_t bar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mma_ts(uint32_t d, uint32_t a, uint64_t bdesc, uint32_t idesc, uint32_t acc)
{
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}\n" ::
            "r"(d),
        "r"(a), "l"(bdesc), "r"(idesc), "r"(acc));
}

__device__ __forceinline__ void mma_ss(uint32_t d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t acc)
{
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::
            "r"(d),
        "l"(adesc), "l"(bdesc), "r"(idesc), "r"(acc));
}

// No-swizzle canonical layout: core matrices of 8 rows x 16 bytes; LBO / SBO in bytes.
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo)
{
    uint64_t d = static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    d |= static_cast<uint64_t>(lbo >> 4) << 16;
    d |= static_cast<uint64_t>(sbo >> 4) << 32;
    d |= static_cast<uint64_t>(1) << 46;
    return d;
}

// kLvQ4: one K-64 MMA of E2M1 A and B (K-major in smem) with their block-16 UE4M3 scales at TMEM columns sfa / sfb.
__device__ __forceinline__ void mma_q4(
    uint32_t d, uint64_t adesc, uint64_t bdesc, uint32_t sfa, uint32_t sfb, uint32_t acc)
{
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
        " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n" ::"r"(d),
        "l"(adesc), "l"(bdesc), "r"(kIdescQ4), "r"(acc), "r"(sfa), "r"(sfb));
}

// kLvQ4: one 512-byte scale atom from smem into TMEM columns taddr .. taddr + 3 (every lane quarter).
__device__ __forceinline__ void tc_cp_atom(uint32_t taddr, uint32_t satom)
{
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(smem_desc(satom, 16, 128))
                 : "memory");
}

__device__ __forceinline__ void tmem_st16(uint32_t taddr, uint32_t const* v)
{
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(
            taddr),
        "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
        "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]));
}

__device__ __forceinline__ void tmem_ld16(uint32_t taddr, uint32_t* r)
{
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr));
}

__device__ __forceinline__ void tmem_ld32(uint32_t taddr, uint32_t* r)
{
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,"
        "%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]),
        "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
        "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(taddr));
}

__device__ __forceinline__ void tmem_wait_ld()
{
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_wait_st()
{
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wg_bar(int id)
{
    asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}

// Both softmax WGs (warps 0-7).
__device__ __forceinline__ void pair_bar()
{
    asm volatile("bar.sync 3, 256;" ::: "memory");
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t pair)
{
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t byte)
{
    return e4m3x2_to_f16x2(static_cast<uint16_t>(byte | (byte << 8)));
}

// 8 E2M1 values (4 bytes, low nibble = even dim) -> 4 f16x2, scaled (ADD31's byte-select form; exact).
__device__ __forceinline__ void dq8(uint32_t w, uint32_t s2, uint32_t* o)
{
    asm("{\n .reg .b8 b0, b1, b2, b3;\n .reg .b32 t0, t1, t2, t3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 t0, b0;\n cvt.rn.f16x2.e2m1x2 t1, b1;\n cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        " cvt.rn.f16x2.e2m1x2 t3, b3;\n mul.rn.f16x2 %0, t0, %5;\n mul.rn.f16x2 %1, t1, %5;\n"
        " mul.rn.f16x2 %2, t2, %5;\n mul.rn.f16x2 %3, t3, %5;\n}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
        : "r"(w), "r"(s2));
}

__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// An item's CTA range for the merge: cf in the low 32 bits, cl in the high; kDescUnset until it is published,
// kDescEmpty for an item without blocks. Memory holds the range inverted, so a zeroed word reads as kDescUnset: the
// workspace starts zeroed and each item's last merge reader zeroes its range, arrival count and reader count again.
constexpr uint32_t kDescUnset = 0xFFFFFFFFU;
constexpr uint32_t kDescEmpty = 0xFFFFFFFEU;

__device__ __forceinline__ unsigned long long pack_desc(int cf, int cl)
{
    return (static_cast<unsigned long long>(static_cast<uint32_t>(cl)) << 32) | static_cast<uint32_t>(cf);
}

__device__ __forceinline__ unsigned long long ld_acquire_u64(unsigned long long const* a)
{
    unsigned long long v;
    asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u64(unsigned long long* a, unsigned long long v)
{
    asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}

__device__ __forceinline__ void publish_desc(unsigned long long* a, unsigned long long v)
{
    st_release_u64(a, ~v);
}

// Spins until the item's range is published. A wait past ~1 s means a lost arrival: it traps.
__device__ __forceinline__ unsigned long long wait_desc(unsigned long long const* a)
{
    unsigned long long d = ~ld_acquire_u64(a);
    for (int spin = 0; static_cast<uint32_t>(d) == kDescUnset; ++spin)
    {
        if (spin == (1 << 23))
        {
            printf("OWNT_MERGE_WAIT item %d\n", static_cast<int>(blockIdx.x));
            __trap();
        }
        __nanosleep(128);
        d = ~ld_acquire_u64(a);
    }
    return d;
}

// A CTA's arrival for a segment its epilogue has written (the wait on the epilogue's OFree orders those stores
// before this thread's fence): the item's last CTA publishes the item's range.
__device__ __forceinline__ void arrive_item(Ws const& ws, Seg const& sg)
{
    __threadfence();
    if (atomicAdd(ws.u_arrive + sg.item, 1) == sg.nsg - 1)
    {
        __threadfence();
        publish_desc(ws.u_desc + sg.item, pack_desc(sg.cf, sg.cf + sg.nsg - 1));
    }
}

// DEP_OWNT_MREL: a segment's arrival from the MMA issuer once it has waited the epilogue's OFree (which orders the
// epilogue's stores before this thread's releases): the item's first CTA publishes the item's CTA range, then the
// arrival is counted with a release reduction, without waiting on the count; the merge waits for the range and then for
// the arrivals to reach the range's CTA count.
__device__ __forceinline__ void release_arrive(Ws const& ws, Seg const& sg)
{
    if (sg.cf == static_cast<int>(blockIdx.x))
        publish_desc(ws.u_desc + sg.item, pack_desc(sg.cf, sg.cf + sg.nsg - 1));
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(ws.u_arrive + sg.item) : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi)
{
    __nv_bfloat162 const h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t const*>(&h);
}

// The max of a 32-key S chunk (keys base .. base + 31; with MASKED only those below nvalid) into 4 accumulators.
template <bool MASKED>
__device__ __forceinline__ void max_chunk(uint32_t const (&s)[32], int base, int nvalid, float (&bm)[4])
{
#pragma unroll
    for (int i = 0; i < 32; ++i)
    {
        float const v = __uint_as_float(s[i]);
        if (MASKED)
            bm[i & 3] = base + i < nvalid ? fmaxf(bm[i & 3], v) : bm[i & 3];
        else
            bm[i & 3] = fmaxf(bm[i & 3], v);
    }
}

// A 32-key chunk of P: p = 2^(s ct + mneg) (0 at keys from nvalid on with MASKED), summed into 4 accumulators, as
// FP16 pairs (the even key in the low half).
template <bool MASKED>
__device__ __forceinline__ void p_chunk(
    uint32_t const (&s)[32], float ct, float mneg, int base, int nvalid, float (&l)[4], uint32_t (&pk)[16])
{
#pragma unroll
    for (int i = 0; i < 32; i += 2)
    {
        float p0 = ex2(fmaf(__uint_as_float(s[i]), ct, mneg));
        float p1 = ex2(fmaf(__uint_as_float(s[i + 1]), ct, mneg));
        if (MASKED)
        {
            p0 = base + i < nvalid ? p0 : 0.F;
            p1 = base + i + 1 < nvalid ? p1 : 0.F;
        }
        l[(i >> 1) & 3] += p0 + p1;
        __half2 const hp = __floats2half2_rn(p0, p1);
        pk[i >> 1] = *reinterpret_cast<uint32_t const*>(&hp);
    }
}

// kLvQ4: the four query scale atoms' rows at qsf (atom j at qsf + j kQ4Atom: 16 bytes = the scales of rows i, i + 32,
// i + 64, i + 96 for the warp's lane i) into TMEM columns dst .. dst + 15 of the warp's lanes, the layout
// tcgen05.cp 32x128b.warpx4 gives every lane quarter. Warp-collective.
__device__ __forceinline__ void q4_sf_store(uint32_t dst, uint8_t const* qsf)
{
    uint32_t w[16];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        uint4 const a = *reinterpret_cast<uint4 const*>(qsf + j * kQ4Atom);
        w[4 * j] = a.x;
        w[4 * j + 1] = a.y;
        w[4 * j + 2] = a.z;
        w[4 * j + 3] = a.w;
    }
    tmem_st16(dst, w);
}

__device__ __forceinline__ void tmem_st8(uint32_t taddr, uint32_t const* v)
{
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr), "r"(v[0]),
        "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]));
}

// kLvQ4: the two K scale atoms' rows at ksf (atom j at ksf + j kQ4Atom) into TMEM columns dst .. dst + 7.
__device__ __forceinline__ void q4_sf_store8(uint32_t dst, uint8_t const* ksf)
{
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
    {
        uint4 const a = *reinterpret_cast<uint4 const*>(ksf + j * kQ4Atom);
        w[4 * j] = a.x;
        w[4 * j + 1] = a.y;
        w[4 * j + 2] = a.z;
        w[4 * j + 3] = a.w;
    }
    tmem_st8(dst, w);
}

// One block of a softmax thread over its WG's 64 keys kb .. kb + 63 of the block (its query's S half-row at s_col, its
// O_g row at o_col) in a warp holding a selected row: the max over the row's keys (with MASKED only those below
// nvalid); when it exceeds the stale max by 2^8, O_g and l are rescaled once the previous block's PV is done (pdone at
// parity); then P over the half-row's first 32 columns and its sum into l. A thread whose row did not select the
// block (sel 0) writes P = 0 and keeps m and l. kSLoad (kLvQ4), in WG 0 (sfree != 0): once the warp has loaded S, it
// writes the next block's query scale atoms (the 4 smem atoms' rows at qsf) to TMEM columns sf_dst .. + 15 when
// sf_dst != 0, and after its max pass arrives on sfree (kBarSLoad); P stays in the S buffer.
template <bool MASKED, bool kSplitP = false, bool kSLoad = false>
__device__ __forceinline__ void softmax_block(uint32_t s_col, uint32_t o_col, int kb, float cs, uint32_t sel,
    int nvalid, uint32_t pdone, uint32_t parity, float& m_run, float& l_run, uint32_t p_col = 0, uint32_t sfree = 0,
    uint32_t sf_dst = 0, uint8_t const* qsf = nullptr)
{
    uint32_t s0[32];
    uint32_t s1[32];
    tmem_ld32(s_col, s0);
    tmem_ld32(s_col + 32, s1);
    tmem_wait_ld();
    if constexpr (kSplitP)
    {
        tc_fence_before();
        mbar_arrive(sfree);
    }
    if constexpr (kSLoad)
    {
        if (sf_dst != 0U)
        {
            q4_sf_store(sf_dst, qsf);
        }
        else if (sfree != 0U)
        {
            tc_fence_before();
            mbar_arrive(sfree);
        }
    }
    if constexpr (!kSplitP)
    {
        p_col = s_col;
    }
    float bmx[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
    max_chunk<MASKED>(s0, kb, nvalid, bmx);
    max_chunk<MASKED>(s1, kb + 32, nvalid, bmx);
    float const bm = fmaxf(fmaxf(bmx[0], bmx[1]), fmaxf(bmx[2], bmx[3]));
    if constexpr (kSLoad)
    {
        if (sfree != 0U && sf_dst != 0U)
        {
            tmem_wait_st();
            tc_fence_before();
            mbar_arrive(sfree);
        }
    }
    float const mc = (sel != 0U && bm != kNegInf) ? bm * cs : kNegInf;
    bool const up = mc > m_run + kRescaleLog2;
    bool const scale = up && m_run != kNegInf;
    // The TMEM accesses are warp-collective: the warp rescales together, f = 1 for its threads that need none.
    if (__any_sync(0xffffffffU, scale))
    {
        float const f = scale ? ex2(m_run - mc) : 1.F;
        mbar_wait(pdone, parity, 10);
        tc_fence_after();
        // 16 columns at a time: the S chunks stay live across this path.
#pragma unroll 1
        for (int c = 0; c < 8; ++c)
        {
            uint32_t o[16];
            tmem_ld16(o_col + 16 * c, o);
            tmem_wait_ld();
#pragma unroll
            for (int i = 0; i < 16; ++i)
                o[i] = __float_as_uint(__uint_as_float(o[i]) * f);
            tmem_st16(o_col + 16 * c, o);
        }
        tmem_wait_st();
        l_run *= f;
    }
    if (up)
        m_run = mc;
    // A key outside the row (an unselected row, or past its length) gets p = 0.
    float const ct = sel != 0U ? cs : 0.F;
    float const mneg = (sel != 0U && m_run != kNegInf) ? -m_run : kNegInf;
    float lacc[4] = {0.F, 0.F, 0.F, 0.F};
    uint32_t pk[16];
    p_chunk<MASKED>(s0, ct, mneg, kb, nvalid, lacc, pk);
    tmem_st16(p_col, pk);
    p_chunk<MASKED>(s1, ct, mneg, kb + 32, nvalid, lacc, pk);
    tmem_st16(p_col + 16, pk);
    l_run += (lacc[0] + lacc[1]) + (lacc[2] + lacc[3]);
}

// trtllm::mxfp8_quantize's scale of a 32-value group from its amax: the UE8M0 byte, and the factor taking the group to
// E4M3 (0 for byte 0: 0 < amax <= 448 * 2^-127 quantizes to zero like an all-zero group).
__device__ __forceinline__ int mxfp8_scale(float amax, float& qs)
{
    float rcp;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"(448.0F));
    int const e = __nv_cvt_float_to_e8m0(amax * rcp, __NV_SATFINITE, cudaRoundPosInf);
    qs = amax != 0.F && e != 0 ? __int_as_float((254 - e) << 23) : 0.F;
    return e;
}

__device__ __forceinline__ uint32_t mxfp8_e4m3(float x)
{
    uint16_t q2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q2) : "f"(0.F), "f"(x));
    return q2 & 0xFFU;
}

// The byte of row tok's scale k in the 128x4 swizzled layout of trtllm::mxfp8_quantize(x, true).
__device__ __forceinline__ int64_t mxfp8_sf_offset(Params const& p, int tok, int k)
{
    return static_cast<int64_t>(tok / 128) * p.num_sf_k_tiles * 512 + (k / 4) * 512 + (tok % 32) * 16
        + ((tok % 128) / 32) * 4 + k % 4;
}

// The merge's MXFP8 copy of 4 BF16 values: dims 4 lane .. 4 lane + 3 of head `head` in row tok. A 32-value group is
// 8 lanes.
__device__ __forceinline__ void mxfp8_quad(Params const& p, int tok, int head, int lane, uint2 packed)
{
    __nv_bfloat162 const lo = *reinterpret_cast<__nv_bfloat162 const*>(&packed.x);
    __nv_bfloat162 const hi = *reinterpret_cast<__nv_bfloat162 const*>(&packed.y);
    float const v[4] = {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
    float qs;
    int const e = mxfp8_scale(amax, qs);
    *reinterpret_cast<uint32_t*>(p.q8 + static_cast<int64_t>(tok) * (p.num_sf_k_tiles * 128) + head * kDim + 4 * lane)
        = mxfp8_e4m3(v[0] * qs) | (mxfp8_e4m3(v[1] * qs) << 8) | (mxfp8_e4m3(v[2] * qs) << 16)
        | (mxfp8_e4m3(v[3] * qs) << 24);
    if ((lane & 7) == 0)
        p.sf[mxfp8_sf_offset(p, tok, head * 4 + (lane >> 3))] = static_cast<uint8_t>(e);
}

// One item (request, KV head) on one warp: lane l holds entries 4 l .. 4 l + 3 = (row l / 4, slots 4 (l % 4) .. + 3).
// LC2's selection: slot < min(16, row blocks) with id >= 0; ids past the request's last block hold no key of any row
// and are dropped. Sorted keys (block, then row) give the ascending union; each block's run ORs its rows. kToSmem
// (the fused union): the union goes to s_list[item * kU + j] = block << 8 | row mask and s_count[item] in shared
// memory, without its pages (the plan looks up only the blocks its CTA owns, in the same block table); otherwise to
// the workspace as own_t_union writes it. keys_w: the warp's kU-int scratch. kTableInGrid: the table was written by
// this grid (the fused top-k + union), so its loads go through L2 instead of the non-coherent path.
template <bool kToSmem, bool kTableInGrid = false>
__device__ __forceinline__ void union_item(
    Params const& p, Ws const& ws, int item, int lane, int* keys_w, int* s_list, int* s_count)
{
    int const req = item / p.num_kv_heads;
    int const kvh = item - req * p.num_kv_heads;
    int const r = lane >> 2;
    int const slot0 = (lane & 3) * 4;
    int const* const tp = p.topk + kvh * p.t_h + (req * p.dql + r) * p.t_tok + slot0 * p.t_k;
    // Every row has kTopk slots, so the slot loads need not wait for seq_lens.
    int raw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        raw[i] = kTableInGrid ? __ldcg(tp + i * p.t_k) : __ldg(tp + i * p.t_k);
    int const seq = __ldg(p.seq_lens + req);
    int const kv_len = max(seq - p.dql + r + 1, 0);
    int const real = min(kTopk, (kv_len + kPage - 1) / kPage);
    int const nb_max = (max(seq, 0) + kPage - 1) / kPage;
    // Key = block << 10 | row << 7 | the entry's slot in the warp (4 lane + i): the pages are looked up before the
    // sort, and a block's first key takes its page from the slot that loaded it.
    int key[4];
    int pg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const id = slot0 + i < real ? raw[i] : -1;
        bool const sel = id >= 0 && id < nb_max;
        key[i] = sel ? ((id << 10) | (r << 7) | (4 * lane + i)) : INT_MAX;
        if constexpr (!kToSmem)
            pg[i] = sel ? __ldg(p.block_table + req * p.bt_stride + id) : 0;
    }
#pragma unroll
    for (int size = 2; size <= kU; size <<= 1)
    {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1)
        {
            if (stride >= 4)
            {
                int const lx = stride >> 2;
                bool const lower = (lane & lx) == 0;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    int const other = __shfl_xor_sync(0xffffffffU, key[i], lx);
                    bool const up = ((4 * lane + i) & size) == 0;
                    key[i] = (lower == up) ? min(key[i], other) : max(key[i], other);
                }
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    if ((i & stride) == 0)
                    {
                        int const jj = i | stride;
                        bool const up = ((4 * lane + i) & size) == 0;
                        int const a = key[i];
                        int const bb = key[jj];
                        if ((a > bb) == up)
                        {
                            key[i] = bb;
                            key[jj] = a;
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        keys_w[4 * lane + i] = key[i];
    __syncwarp();
    bool first[4];
    int mask[4];
    int cnt = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const e = 4 * lane + i;
        int const kk = key[i];
        first[i] = kk != INT_MAX && (e == 0 || (keys_w[e - 1] >> 10) != (kk >> 10));
        mask[i] = 0;
        if (first[i])
        {
            for (int jj = e; jj < kU; ++jj)
            {
                int const kj = keys_w[jj];
                if (kj == INT_MAX || (kj >> 10) != (kk >> 10))
                    break;
                mask[i] |= 1 << ((kj >> 7) & 7);
            }
        }
        cnt += first[i] ? 1 : 0;
    }
    int wsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        wsum += first[i] ? kWBlock + kWUnit * __popc(mask[i]) : 0;
    int incl = cnt;
    int wincl = wsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int const y = __shfl_up_sync(0xffffffffU, incl, o);
        int const wy = __shfl_up_sync(0xffffffffU, wincl, o);
        if (lane >= o)
        {
            incl += y;
            wincl += wy;
        }
    }
    int pos = incl - cnt;
    int wpos = wincl - wsum;
    int const total = __shfl_sync(0xffffffffU, incl, 31);
    int const wtotal = __shfl_sync(0xffffffffU, wincl, 31);
    // Each key's page from the slot that loaded it (every lane shuffles; only a block's first key uses its page).
    int kpg[4];
#pragma unroll
    for (int i = 0; i < 4 && !kToSmem; ++i)
    {
        int const src = key[i] & 127;
        int const a0 = __shfl_sync(0xffffffffU, pg[0], src >> 2);
        int const a1 = __shfl_sync(0xffffffffU, pg[1], src >> 2);
        int const a2 = __shfl_sync(0xffffffffU, pg[2], src >> 2);
        int const a3 = __shfl_sync(0xffffffffU, pg[3], src >> 2);
        int const sl = src & 3;
        kpg[i] = sl == 0 ? a0 : sl == 1 ? a1 : sl == 2 ? a2 : a3;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (first[i])
        {
            int const u = item * kU + pos;
            int const blk = key[i] >> 10;
            if constexpr (kToSmem)
            {
                s_list[u] = (blk << 8) | mask[i];
            }
            else
            {
                ws.u_blk[u] = blk;
                ws.u_page[u] = kpg[i];
                ws.u_mask[u] = static_cast<uint8_t>(mask[i]);
                ws.u_wpre[u] = wpos;
                wpos += kWBlock + kWUnit * __popc(mask[i]);
            }
            ++pos;
        }
    }
    if (lane == 0)
    {
        if constexpr (kToSmem)
        {
            s_count[item] = total;
            (void) wtotal;
            (void) wpos;
        }
        else
        {
            ws.u_count[item] = total;
            ws.u_wt[item] = total > 0 ? wtotal + kWSeg : 0;
            // Unset for this call's arrivals (the merge's last reader also leaves them so).
            ws.u_arrive[item] = 0;
            ws.u_desc[item] = 0ULL;
            ws.u_readers[item] = 0;
        }
    }
}

// The fused union's fast form of union_item<true>: the same entries (LC2's selection) set bits in one block bitmap per
// row (kBitmapBlocks blocks each, in the warp's rows scratch), and the ascending scan of their OR lists the union in
// block order with each block's row mask: union_item<true>'s list and count. Returns false, writing nothing, for an
// item whose request has more than kBitmapBlocks blocks (union_item<true> takes it).
constexpr int kBitmapBlocks = 2048;
constexpr int kBitmapWords = kBitmapBlocks / 32;

// An item's loads for union_item_bitmap, issued ahead so a warp's items load together.
struct UnionLoads
{
    int raw[4];
    int seq;
};

__device__ __forceinline__ UnionLoads union_loads(Params const& p, int item, int lane)
{
    UnionLoads u;
    int const req = item / p.num_kv_heads;
    int const kvh = item - req * p.num_kv_heads;
    int const r = lane >> 2;
    int const slot0 = (lane & 3) * 4;
    int const* const tp = p.topk + kvh * p.t_h + (req * p.dql + r) * p.t_tok + slot0 * p.t_k;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        u.raw[i] = __ldg(tp + i * p.t_k);
    u.seq = __ldg(p.seq_lens + req);
    return u;
}

__device__ __forceinline__ bool union_item_bitmap(
    Params const& p, int item, int lane, UnionLoads const& ld, uint32_t* rows, int* s_list, int* s_count)
{
    int const r = lane >> 2;
    int const slot0 = (lane & 3) * 4;
    int const* const raw = ld.raw;
    int const seq = ld.seq;
    int const kv_len = max(seq - p.dql + r + 1, 0);
    int const real = min(kTopk, (kv_len + kPage - 1) / kPage);
    int const nb_max = (max(seq, 0) + kPage - 1) / kPage;
    if (nb_max > kBitmapBlocks)
        return false;
#pragma unroll
    for (int w = lane; w < kRows * kBitmapWords; w += 32)
        rows[w] = 0U;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const id = slot0 + i < real ? raw[i] : -1;
        if (id >= 0 && id < nb_max)
            atomicOr(rows + r * kBitmapWords + (id >> 5), 1U << (id & 31));
    }
    __syncwarp();
    constexpr int kPerLane = kBitmapWords / 32;
    uint32_t un[kPerLane];
    int cnt = 0;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
    {
        uint32_t u = 0U;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            u |= rows[rr * kBitmapWords + lane * kPerLane + k];
        un[k] = u;
        cnt += __popc(u);
    }
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int const y = __shfl_up_sync(0xffffffffU, incl, o);
        if (lane >= o)
            incl += y;
    }
    int pos = incl - cnt;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
    {
        int const w = lane * kPerLane + k;
        uint32_t u = un[k];
        while (u != 0U)
        {
            int const b = __ffs(u) - 1;
            u &= u - 1U;
            int mask = 0;
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr)
                mask |= static_cast<int>((rows[rr * kBitmapWords + w] >> b) & 1U) << rr;
            s_list[item * kU + pos] = ((w * 32 + b) << 8) | mask;
            ++pos;
        }
    }
    if (lane == 31)
        s_count[item] = incl;
    __syncwarp();
    return true;
}

// DEP_OWNT_UBMP: union_item<false>'s outputs from union_item_bitmap's scan instead of the 128-key sort. Each entry's
// page is loaded as union_item<false> loads it (one per entry, in parallel with the bitmap build) into a per-warp
// block -> page map, so the list, masks, pages, weights and count are the sorted path's, bitwise. Returns false,
// writing nothing, when the request has more than kBitmapBlocks blocks (union_item<false> takes it).
__device__ __forceinline__ void union_bitmap_emit(
    Ws const& ws, int item, int lane, int const (&id)[4], int const (&pg)[4], uint32_t* rows, int* page_map);

__device__ __forceinline__ bool union_item_bitmap_ws(
    Params const& p, Ws const& ws, int item, int lane, UnionLoads const& ld, uint32_t* rows, int* page_map)
{
    int const req = item / p.num_kv_heads;
    int const r = lane >> 2;
    int const slot0 = (lane & 3) * 4;
    int const seq = ld.seq;
    int const kv_len = max(seq - p.dql + r + 1, 0);
    int const real = min(kTopk, (kv_len + kPage - 1) / kPage);
    int const nb_max = (max(seq, 0) + kPage - 1) / kPage;
    if (nb_max > kBitmapBlocks)
        return false;
    int id[4];
    int pg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int const x = slot0 + i < real ? ld.raw[i] : -1;
        id[i] = x >= 0 && x < nb_max ? x : -1;
        pg[i] = id[i] >= 0 ? __ldg(p.block_table + req * p.bt_stride + id[i]) : 0;
    }
    union_bitmap_emit(ws, item, lane, id, pg, rows, page_map);
    return true;
}

// union_item_bitmap_ws's bitmap, scan and writes from each lane's four entries: id (a block id, or -1 for an entry
// LC2's selection drops) and its page.
__device__ __forceinline__ void union_bitmap_emit(
    Ws const& ws, int item, int lane, int const (&id)[4], int const (&pg)[4], uint32_t* rows, int* page_map)
{
    int const r = lane >> 2;
#pragma unroll
    for (int w = lane; w < kRows * kBitmapWords; w += 32)
        rows[w] = 0U;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (id[i] >= 0)
            atomicOr(rows + r * kBitmapWords + (id[i] >> 5), 1U << (id[i] & 31));
    }
    // Every entry of a block stores the same page (one block table entry).
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (id[i] >= 0)
            page_map[id[i]] = pg[i];
    }
    __syncwarp();
    constexpr int kPerLane = kBitmapWords / 32;
    uint32_t un[kPerLane];
    int cnt = 0;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
    {
        uint32_t u = 0U;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            u |= rows[rr * kBitmapWords + lane * kPerLane + k];
        un[k] = u;
        cnt += __popc(u);
    }
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int const y = __shfl_up_sync(0xffffffffU, incl, o);
        if (lane >= o)
            incl += y;
    }
    int pos = incl - cnt;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
    {
        int const w = lane * kPerLane + k;
        uint32_t u = un[k];
        while (u != 0U)
        {
            int const b = __ffs(u) - 1;
            u &= u - 1U;
            int mask = 0;
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr)
                mask |= static_cast<int>((rows[rr * kBitmapWords + w] >> b) & 1U) << rr;
            int const blk = w * 32 + b;
            int const u_idx = item * kU + pos;
            ws.u_blk[u_idx] = blk;
            ws.u_page[u_idx] = page_map[blk];
            ws.u_mask[u_idx] = static_cast<uint8_t>(mask);
            ws.u_wpre[u_idx] = kWBlock * pos; // fixed block weights only (unionBitmap)
            ++pos;
        }
    }
    if (lane == 31)
    {
        ws.u_count[item] = incl;
        ws.u_wt[item] = incl > 0 ? incl * kWBlock + kWSeg : 0;
        ws.u_arrive[item] = 0;
        ws.u_desc[item] = 0ULL;
        ws.u_readers[item] = 0;
    }
}

// The CTAs that take work: every share is wider than any block, so every CTA whose share meets the span from an
// item's first block start to its last owns at least one of its blocks.
__host__ __device__ inline long long work_grid(long long total, long long grid)
{
    long long const g = total / (kMaxBlockW + 1);
    return g < 1 ? 1 : (g < grid ? g : grid);
}

// Warps 0-3: this CTA's equal share [lo, hi) of the weighted work line, its segments and block list. Item i spans
// u_wt[i] from its start; its block j starts at start_i + u_wpre[i][j] and belongs to the CTA whose share holds that
// start. The items whose span meets the share are the candidates: warp w loads candidates w, w + 4, ... (block starts
// and block data in one round trip) and stages their owned blocks in scratch; warp 0 then lays out the segments and
// the block list in item order. CTA 0 publishes the item starts for the merge. kPer = 32-item chunks per lane:
// every chunk's loads, prefix and candidate scan are unrolled, so a launch runs the instance its item count needs.
// kFast (fixed block weights only): the item and block weights are derived, not loaded; the same values.
// The main CTAs dispatched only once the union kernel's CTAs (one per item) leave their SMs: the last `items` block
// indices. They reach the dependency wait with no time before it, so the levers' pre-wait work is skipped there.
__device__ __forceinline__ bool late_cta(int items)
{
    return static_cast<int>(blockIdx.x) + items >= static_cast<int>(gridDim.x);
}

// kLvSpec's window: kSpecItems items around the item at the CTA's proportional place on the item list, [x, y).
__device__ __forceinline__ int2 spec_window(int items)
{
    int const pr = static_cast<int>(static_cast<long long>(blockIdx.x) * items / gridDim.x);
    return make_int2(max(0, pr - kSpecHalf), min(items, pr + kSpecHalf + 1));
}

// kLvSpec: one thread off the plan warps bulk-copies the window's union entries (page, block, mask) into the V tiles.
__device__ __forceinline__ void spec_issue(Ws const& ws, int items, uint8_t* smem)
{
    int2 const w = spec_window(items);
    uint32_t const nw = static_cast<uint32_t>(w.y - w.x) * kU;
    uint32_t const sb = smem_u32(smem + kSmemBar) + 8U * kBarSpec;
    mbar_expect_tx(sb, nw * 9U);
    bulk_g2s(smem_u32(smem + kSmemSpecPage), ws.u_page + w.x * kU, nw * 4U, sb);
    bulk_g2s(smem_u32(smem + kSmemSpecBlk), ws.u_blk + w.x * kU, nw * 4U, sb);
    bulk_g2s(smem_u32(smem + kSmemSpecMask), ws.u_mask + w.x * kU, nw, sb);
}

// kLv: kLvSpec (the stock fast plan only; see its definition) changes how the plan reaches the same plan.
// dry (kLvWarm's pass before the dependency wait): fake inputs (every item count 1, the union entries' loads
// predicated off), no global stores and no overflow trap; the shared-memory results are rewritten by the real pass.
template <int kPer, bool kFast, bool kFused, int kLv = 0>
__device__ void plan(Params const& p, Ws const& ws, int items, Seg* segs, int4* blocks, int* misc, uint8_t* scratch,
    int const* s_list, int const* s_count, uint8_t* smem, bool dry = false)
{
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int4* const stage = reinterpret_cast<int4*>(scratch);                     // [kMaxCands][kU]
    Seg* const cands = reinterpret_cast<Seg*>(scratch + kMaxCands * kU * 16); // [kMaxCands]
    static_assert(kPer >= 1 && kPer * 32 <= kMaxItems, "plan chunks");
    static_assert(!kFast || kFixedBlockWeights, "the fast plan derives fixed block weights only");
    static_assert(!kFused || kFast, "the fused union's plan derives the block weights");
    static_assert(kLv == 0 || (kFast && !kFused), "the levers take the stock fast plan");
    constexpr bool spec = (kLv & kLvSpec) != 0;
    uint32_t const bar0 = smem_u32(smem + kSmemBar);
    int const* const s_seq = reinterpret_cast<int const*>(smem + kSmemSpecSeq);
    int const* const s_page = reinterpret_cast<int const*>(smem + kSmemSpecPage);
    int const* const s_blk = reinterpret_cast<int const*>(smem + kSmemSpecBlk);
    uint8_t const* const s_mask = smem + kSmemSpecMask;
    // kLvSpec: the window spec_window() names, bulk-copied by an idle warp (spec_issue) right after the wait.
    int w0 = 0;
    int w1 = 0;
    if constexpr (spec)
    {
        int2 const w = spec_window(items);
        w0 = w.x;
        w1 = w.y;
    }
    int cnt[kPer];
    int wgt[kPer];
    int start[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k)
    {
        int const i = k * 32 + lane;
        if constexpr (kFused)
            cnt[k] = i < items ? s_count[i] : 0;
        else
            cnt[k] = i < items ? (dry ? 1 : __ldcg(ws.u_count + i)) : 0;
        if constexpr (kFast)
            wgt[k] = cnt[k] > 0 ? cnt[k] * kWBlock + kWSeg : 0;
        else
            wgt[k] = i < items ? __ldcg(ws.u_wt + i) : 0;
    }
    int run = 0;
#pragma unroll
    for (int k = 0; k < kPer; ++k)
    {
        int x = wgt[k];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const y = __shfl_up_sync(0xffffffffU, x, o);
            if (lane >= o)
                x += y;
        }
        start[k] = run + x - wgt[k];
        run += __shfl_sync(0xffffffffU, x, 31);
    }
    long long const total = run;
    long long const grid = work_grid(total, gridDim.x);
    long long const c = blockIdx.x;
    if (blockIdx.x == 0 && warp == 0 && !dry)
    {
#pragma unroll
        for (int k = 0; k < kPer; ++k)
        {
            int const i = k * 32 + lane;
            if (i < items)
            {
                ws.u_start[i] = start[k];
                if (cnt[k] == 0)
                    publish_desc(ws.u_desc + i, pack_desc(-2, -2));
            }
        }
        if (lane == 0)
            ws.u_start[items] = run;
    }
    long long const lo = total > 0 && c < grid ? c * total / grid : 0;
    long long const hi = total > 0 && c < grid ? (c + 1) * total / grid : 0;
    int nc = 0;
#pragma unroll
    for (int k = 0; k < kPer; ++k)
    {
        int const i = k * 32 + lane;
        long long const s0 = start[k];
        bool const cand = i < items && cnt[k] > 0 && s0 < hi && s0 + wgt[k] > lo;
        unsigned b = __ballot_sync(0xffffffffU, cand);
        while (b != 0U)
        {
            int const src = __ffs(b) - 1;
            b &= b - 1U;
            int const cc = nc++;
            if ((cc & 3) != warp || cc >= kMaxCands)
                continue;
            int const it = k * 32 + src;
            long long const t0 = __shfl_sync(0xffffffffU, s0, src);
            int const n = __shfl_sync(0xffffffffU, cnt[k], src);
            int const req = it / p.num_kv_heads;
            int sq;
            bool hit = false;
            if constexpr (spec)
            {
                // The request lengths are staged before the wait except in late CTAs.
                sq = late_cta(items) ? __ldg(p.seq_lens + req) : s_seq[req];
                hit = !dry && it >= w0 && it < w1;
                if (hit)
                    mbar_wait(bar0 + 8U * kBarSpec, 0, 31);
            }
            else
            {
                sq = __ldg(p.seq_lens + req);
            }
            int wp[kU / 32];
            int pg[kU / 32];
            int bk[kU / 32];
            int mk[kU / 32];
#pragma unroll
            for (int m = 0; m < kU / 32; ++m)
            {
                int const j = m * 32 + lane;
                int const u = it * kU + j;
                bool const in = j < n;
                if constexpr (kFast)
                    wp[m] = in ? kWBlock * j : 0;
                else
                    wp[m] = in ? __ldcg(ws.u_wpre + u) : 0;
                if constexpr (kFused)
                {
                    // The page is looked up below, for the blocks this CTA owns.
                    int const entry = in ? s_list[u] : 0;
                    pg[m] = 0;
                    bk[m] = entry >> 8;
                    mk[m] = entry & 0xFF;
                }
                else if (spec && hit)
                {
                    int const v = (it - w0) * kU + j;
                    pg[m] = in ? s_page[v] : 0;
                    bk[m] = in ? s_blk[v] : 0;
                    mk[m] = in ? static_cast<int>(s_mask[v]) : 0;
                }
                else
                {
                    pg[m] = in && !dry ? __ldcg(ws.u_page + u) : 0;
                    bk[m] = in && !dry ? __ldcg(ws.u_blk + u) : 0;
                    mk[m] = in && !dry ? static_cast<int>(__ldcg(ws.u_mask + u)) : 0;
                }
            }
            // The block starts ascend with j: blocks a .. e - 1 start in [lo, hi); tl is the last block's start.
            int a = 0;
            int e = 0;
            long long tl = t0;
#pragma unroll
            for (int m = 0; m < kU / 32; ++m)
            {
                int const j = m * 32 + lane;
                long long const st = j < n ? t0 + wp[m] : LLONG_MAX;
                a += __popc(__ballot_sync(0xffffffffU, st < lo));
                e += __popc(__ballot_sync(0xffffffffU, st < hi));
                long long const sm = __shfl_sync(0xffffffffU, st, (n - 1) & 31);
                if (m == ((n - 1) >> 5))
                    tl = sm;
            }
#pragma unroll
            for (int m = 0; m < kU / 32; ++m)
            {
                int const j = m * 32 + lane;
                if (j >= a && j < e)
                {
                    if constexpr (kFused)
                        pg[m] = __ldg(p.block_table + req * p.bt_stride + bk[m]);
                    stage[cc * kU + j - a] = make_int4(pg[m], bk[m], mk[m], 0);
                }
            }
            if (lane == 0)
            {
                long long const cf = ((t0 + 1) * grid - 1) / total;
                long long const cl = ((tl + 1) * grid - 1) / total;
                Seg sg;
                sg.item = it;
                sg.a = a;
                sg.n = e - a;
                sg.split = cl > cf ? 1 : 0;
                sg.seg_id = static_cast<int>(c) + it;
                sg.req = req;
                sg.kvh = it - req * p.num_kv_heads;
                sg.seq = sq;
                sg.cf = static_cast<int>(cf);
                sg.nsg = static_cast<int>(cl - cf + 1);
                cands[cc] = sg;
            }
        }
    }
    if constexpr (spec)
    {
        // The window's async writes are complete before the V tiles are written again (after the plan's barrier).
        if (!dry)
            mbar_wait(bar0 + 8U * kBarSpec, 0, 31);
    }
    wg_bar(1); // warps 0-3
    if (warp == 0)
    {
        // Candidates owning no block start (only an item's tail weight meets the share) make no segment.
        int nseg = 0;
        int owned = 0;
        int const ncand = nc < kMaxCands ? nc : kMaxCands;
        for (int cc = 0; cc < ncand; ++cc)
        {
            Seg const sg = cands[cc];
            if (sg.n == 0)
                continue;
            if (nseg < kMaxSegs && owned + sg.n <= kMaxBlocks)
            {
                for (int j = lane; j < sg.n; j += 32)
                {
                    int4 v = stage[cc * kU + j];
                    v.w = nseg;
                    blocks[owned + j] = v;
                }
                if (lane == 0)
                    segs[nseg] = sg;
            }
            ++nseg;
            owned += sg.n;
        }
        if (!dry && (nc > kMaxCands || nseg > kMaxSegs || owned > kMaxBlocks))
        {
            if (lane == 0)
                printf("OWNT_PLAN_OVERFLOW cta %d cands %d segs %d blocks %d\n", static_cast<int>(blockIdx.x), nc, nseg,
                    owned);
            __trap();
        }
        if (lane == 0)
        {
            misc[1] = nseg;
            misc[2] = owned;
        }
    }
    // The scratch is the K tile, which only the K transform's generic stores write next, each followed by that
    // transform's own proxy fence before the MMA reads it: no fence here.
}

// The one-launch prologue (DEP_OWNT_XL): the main kernel finds its work without the union kernel or a workspace round
// trip, with plan()'s split, segments and block list (so the same outputs, bitwise).
//   1. Counts: each warp takes items warp, warp + kWarps, ... (top-k loads of all its items issued first); an item's
//      selected entries (LC2's selection, as union_item) set bits in one bitmap per row (kXlWords words each), and the
//      union's size is the popcount of their OR. An item whose request has more blocks than the bitmaps hold takes
//      union_item<true> instead (its sorted list in the list area).
//   2. Plan (warp 0): plan()'s split in closed form: with fixed block weights an item's block j starts kWBlock j after
//      the item, so the blocks of a candidate that start in the share are a count, not a scan.
//   3. Blocks: warp s lists segment s's blocks: union entry j is the j-th set bit of the OR words (their exclusive
//      prefix counts, a binary search, then __fns), its row mask the row bitmaps' bits, its page the block table's.
// Shared memory during the prologue (the roles write it only after it): the row bitmaps in the K and V tiles, the
// sorted lists in the Q tile, the sort scratch and the segment warps' words in the packed-page ring, the counts in
// the epilogue's (m, l) area.
constexpr int kXlMaxItems = 64;
constexpr int kXlWords = 64;
constexpr int kXlPerWarp = (kXlMaxItems + kWarps - 1) / kWarps;
constexpr int kSmemXlRows = kSmemK;
constexpr int kSmemXlList = kSmemQ;
constexpr int kSmemXlKeys = kSmemPk;
constexpr int kSmemXlWords = kSmemXlKeys + kWarps * kU * 4;
constexpr int kSmemXlCount = kSmemML;
constexpr int kSmemXlSeq = kSmemXlCount + kXlMaxItems * 4;
constexpr int kSmemXlSorted = kSmemXlSeq + kXlMaxItems * 4;
static_assert(kSmemV == kSmemK + 2 * 32768, "the row bitmaps span the K and V tiles");
static_assert(kXlMaxItems * kRows * kXlWords * 4 <= 4 * 32768, "the XL row bitmaps fit the K and V tiles");
static_assert(kXlMaxItems * kU * 4 <= kQ * kDim * 2, "the XL sorted lists fit the Q tile");
static_assert(kSmemXlWords + kMaxSegs * 2 * kXlWords * 4 <= kSmemPk + kPkStages * kPkBytes, "XL scratch fits the ring");
static_assert(kSmemXlSorted + kXlMaxItems * 4 <= kSmemSeg, "XL counts fit the (m, l) area");
static_assert(kXlMaxItems == 2 * 32, "the XL plan takes two items per lane");
static_assert(kXlPerWarp % 2 == 0, "the XL counts take items in pairs");

__device__ __forceinline__ void xl_counts(Params const& p, Ws const& ws, int items, uint8_t* smem)
{
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int* const counts = reinterpret_cast<int*>(smem + kSmemXlCount);
    int* const seqs = reinterpret_cast<int*>(smem + kSmemXlSeq);
    int* const sorted = reinterpret_cast<int*>(smem + kSmemXlSorted);
    int const r = lane >> 2;
    int const slot0 = (lane & 3) * 4;
#pragma unroll 1
    for (int k0 = 0; k0 < kXlPerWarp; k0 += 2)
    {
        if (warp + k0 * kWarps >= items)
            break;
        // Two items per round, both loaded before either is counted.
        int raw[2][4];
        int seq[2];
#pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            int const item = warp + (k0 + k) * kWarps;
            if (item < items)
            {
                int const req = item / p.num_kv_heads;
                int const kvh = item - req * p.num_kv_heads;
                int const* const tp = p.topk + kvh * p.t_h + (req * p.dql + r) * p.t_tok + slot0 * p.t_k;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    raw[k][i] = __ldg(tp + i * p.t_k);
                seq[k] = __ldg(p.seq_lens + req);
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            int const item = warp + (k0 + k) * kWarps;
            if (item >= items)
                break;
            int const sq = seq[k];
            int const nb_max = (max(sq, 0) + kPage - 1) / kPage;
            if (nb_max > kXlWords * 32)
            {
                union_item<true>(p, ws, item, lane, reinterpret_cast<int*>(smem + kSmemXlKeys) + warp * kU,
                    reinterpret_cast<int*>(smem + kSmemXlList), counts);
                if (lane == 0)
                {
                    seqs[item] = sq;
                    sorted[item] = 1;
                }
                continue;
            }
            uint32_t* const rows = reinterpret_cast<uint32_t*>(smem + kSmemXlRows) + item * kRows * kXlWords;
            int const nw = (nb_max + 31) >> 5;
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr)
            {
                for (int w = lane; w < nw; w += 32)
                    rows[rr * kXlWords + w] = 0U;
            }
            __syncwarp();
            int const kv_len = max(sq - p.dql + r + 1, 0);
            int const real = min(kTopk, (kv_len + kPage - 1) / kPage);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                int const id = slot0 + i < real ? raw[k][i] : -1;
                if (id >= 0 && id < nb_max)
                    atomicOr(rows + r * kXlWords + (id >> 5), 1U << (id & 31));
            }
            __syncwarp();
            int cnt = 0;
            for (int w = lane; w < nw; w += 32)
            {
                uint32_t u = 0U;
#pragma unroll
                for (int rr = 0; rr < kRows; ++rr)
                    u |= rows[rr * kXlWords + w];
                cnt += __popc(u);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                cnt += __shfl_xor_sync(0xffffffffU, cnt, o);
            if (lane == 0)
            {
                counts[item] = cnt;
                seqs[item] = sq;
                sorted[item] = 0;
            }
        }
    }
}

// Warp 0: plan()'s segments and block count for this CTA (segs, misc[1] / misc[2]); CTA 0 also publishes the item
// starts and the empty items' ranges as plan() does.
template <bool kMergeKernel>
__device__ __forceinline__ void xl_plan(Params const& p, Ws const& ws, int items, Seg* segs, int* misc, uint8_t* smem)
{
    int const lane = threadIdx.x & 31;
    int const* const counts = reinterpret_cast<int const*>(smem + kSmemXlCount);
    int const* const seqs = reinterpret_cast<int const*>(smem + kSmemXlSeq);
    int cnt[2];
    int wgt[2];
    int start[2];
    int run = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        int const i = k * 32 + lane;
        cnt[k] = i < items ? counts[i] : 0;
        wgt[k] = cnt[k] > 0 ? cnt[k] * kWBlock + kWSeg : 0;
        int x = wgt[k];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const y = __shfl_up_sync(0xffffffffU, x, o);
            if (lane >= o)
                x += y;
        }
        start[k] = run + x - wgt[k];
        run += __shfl_sync(0xffffffffU, x, 31);
    }
    long long const total = run;
    long long const grid = work_grid(total, gridDim.x);
    long long const c = blockIdx.x;
    if (kMergeKernel && blockIdx.x == 0)
    {
#pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            int const i = k * 32 + lane;
            if (i < items)
            {
                ws.u_start[i] = start[k];
                if (cnt[k] == 0)
                    publish_desc(ws.u_desc + i, pack_desc(-2, -2));
            }
        }
        if (lane == 0)
            ws.u_start[items] = run;
    }
    if (!kMergeKernel)
    {
        // The items without blocks, for xl_merge's zero fill.
#pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            unsigned const em = __ballot_sync(0xffffffffU, k * 32 + lane < items && cnt[k] == 0);
            if (lane == 0)
                misc[4 + k] = static_cast<int>(em);
        }
    }
    long long const lo = total > 0 && c < grid ? c * total / grid : 0;
    long long const hi = total > 0 && c < grid ? (c + 1) * total / grid : 0;
    unsigned const lt = (1U << lane) - 1U;
    int nc = 0;
    int nseg = 0;
    int owned = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        int const i = k * 32 + lane;
        long long const t0 = start[k];
        int const n = cnt[k];
        bool const cand = i < items && n > 0 && t0 < hi && t0 + wgt[k] > lo;
        // The blocks j with t0 + kWBlock j in [lo, hi): a .. e - 1.
        int const a = !cand || lo <= t0
            ? 0
            : static_cast<int>(min(static_cast<long long>(n), (lo - t0 + kWBlock - 1) / kWBlock));
        int const e = !cand || hi <= t0
            ? 0
            : static_cast<int>(min(static_cast<long long>(n), (hi - t0 + kWBlock - 1) / kWBlock));
        bool const own = cand && e > a;
        unsigned const bc = __ballot_sync(0xffffffffU, cand);
        unsigned const bo = __ballot_sync(0xffffffffU, own);
        int x = own ? e - a : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const y = __shfl_up_sync(0xffffffffU, x, o);
            if (lane >= o)
                x += y;
        }
        int const cc = nc + __popc(bc & lt);
        int const sgi = nseg + __popc(bo & lt);
        if (own && cc < kMaxCands && sgi < kMaxSegs)
        {
            long long const tl = t0 + static_cast<long long>(kWBlock) * (n - 1);
            long long const cf = ((t0 + 1) * grid - 1) / total;
            long long const cl = ((tl + 1) * grid - 1) / total;
            int const req = i / p.num_kv_heads;
            Seg sg;
            sg.item = i;
            sg.a = a;
            sg.n = e - a;
            sg.split = cl > cf ? 1 : 0;
            sg.seg_id = static_cast<int>(c) + i;
            sg.req = req;
            sg.kvh = i - req * p.num_kv_heads;
            sg.seq = seqs[i];
            sg.cf = static_cast<int>(cf);
            sg.nsg = static_cast<int>(cl - cf + 1);
            segs[sgi] = sg;
        }
        nc += __popc(bc);
        nseg += __popc(bo);
        owned += __shfl_sync(0xffffffffU, x, 31);
    }
    if (nc > kMaxCands || nseg > kMaxSegs || owned > kMaxBlocks)
    {
        if (lane == 0)
            printf("OWNT_PLAN_OVERFLOW cta %d cands %d segs %d blocks %d\n", static_cast<int>(blockIdx.x), nc, nseg,
                owned);
        __trap();
    }
    if (lane == 0)
    {
        misc[1] = nseg;
        misc[2] = owned;
    }
}

// Warp s < nseg: segment s's blocks (page, block, row mask, s) at its offset in the block list.
__device__ __forceinline__ void xl_blocks(Params const& p, Seg const* segs, int4* blocks, int nseg, uint8_t* smem)
{
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    if (warp >= nseg)
        return;
    int off = 0;
    for (int s = 0; s < warp; ++s)
        off += segs[s].n;
    Seg const sg = segs[warp];
    int const* const sorted = reinterpret_cast<int const*>(smem + kSmemXlSorted);
    int const* const bt = p.block_table + sg.req * p.bt_stride;
    if (sorted[sg.item] != 0)
    {
        int const* const list = reinterpret_cast<int const*>(smem + kSmemXlList) + sg.item * kU;
        for (int j = sg.a + lane; j < sg.a + sg.n; j += 32)
        {
            int const entry = list[j];
            int const blk = entry >> 8;
            blocks[off + j - sg.a] = make_int4(__ldg(bt + blk), blk, entry & 0xFF, warp);
        }
        return;
    }
    uint32_t const* const rows = reinterpret_cast<uint32_t const*>(smem + kSmemXlRows) + sg.item * kRows * kXlWords;
    uint32_t* const words = reinterpret_cast<uint32_t*>(smem + kSmemXlWords) + warp * 2 * kXlWords;
    uint32_t* const wpre = words + kXlWords;
    int const nw = (max(sg.seq, 0) + 32 * kPage - 1) / (32 * kPage);
    // Words lane and lane + 32 (in block order: all lanes' first words, then their second ones).
    int base = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        int const w = k * 32 + lane;
        uint32_t u = 0U;
        if (w < nw)
        {
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr)
                u |= rows[rr * kXlWords + w];
        }
        int const c = __popc(u);
        int x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const y = __shfl_up_sync(0xffffffffU, x, o);
            if (lane >= o)
                x += y;
        }
        words[w] = u;
        wpre[w] = static_cast<uint32_t>(base + x - c);
        base += __shfl_sync(0xffffffffU, x, 31);
    }
    __syncwarp();
    for (int j = sg.a + lane; j < sg.a + sg.n; j += 32)
    {
        // The last word whose exclusive prefix count is <= j holds union entry j.
        int w = 0;
#pragma unroll
        for (int step = kXlWords / 2; step > 0; step >>= 1)
            w = w + step < nw && static_cast<int>(wpre[w + step]) <= j ? w + step : w;
        int const b = static_cast<int>(__fns(words[w], 0U, j - static_cast<int>(wpre[w]) + 1));
        int mask = 0;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            mask |= static_cast<int>((rows[rr * kXlWords + w] >> b) & 1U) << rr;
        int const blk = w * 32 + b;
        blocks[off + j - sg.a] = make_int4(__ldg(bt + blk), blk, mask, warp);
    }
}

// The in-kernel merge (DEP_OWNT_XL merge, kXl == 2): no merge kernel. A CTA writes the MXFP8 copy of the items it
// covers alone in its epilogue (mxfp8_group: own_t_merge's values from the same BF16 row); a split item's CTAs, once
// all have written their partials (the arrival count reaches the item's CTA count), each merge a slice of it with
// own_t_merge's arithmetic and order (xl_merge_slice); CTA item % grid zero-fills an item without blocks.
// The MXFP8 group of 32 BF16 values (dims col .. col + 31 of one head of row tok), as mxfp8_quad writes it.
__device__ __forceinline__ void mxfp8_group(Params const& p, int tok, int head, int col, uint32_t const (&bf)[16])
{
    float amax = 0.F;
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        __nv_bfloat162 const h2 = *reinterpret_cast<__nv_bfloat162 const*>(&bf[i]);
        amax = fmaxf(amax, fmaxf(fabsf(__low2float(h2)), fabsf(__high2float(h2))));
    }
    float qs;
    int const e = mxfp8_scale(amax, qs);
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        __nv_bfloat162 const lo = *reinterpret_cast<__nv_bfloat162 const*>(&bf[2 * i]);
        __nv_bfloat162 const hi = *reinterpret_cast<__nv_bfloat162 const*>(&bf[2 * i + 1]);
        w[i] = mxfp8_e4m3(__low2float(lo) * qs) | (mxfp8_e4m3(__high2float(lo) * qs) << 8)
            | (mxfp8_e4m3(__low2float(hi) * qs) << 16) | (mxfp8_e4m3(__high2float(hi) * qs) << 24);
    }
    uint4* const dst
        = reinterpret_cast<uint4*>(p.q8 + static_cast<int64_t>(tok) * (p.num_sf_k_tiles * 128) + head * kDim + col);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    p.sf[mxfp8_sf_offset(p, tok, head * 4 + col / 32)] = static_cast<uint8_t>(e);
}

// A split item's arrival: the CTA's partials of it are written (the wait on the epilogue's OFree orders those stores
// before this thread's fence).
__device__ __forceinline__ void xl_arrive(Ws const& ws, Seg const& sg)
{
    __threadfence();
    atomicAdd(ws.u_arrive + sg.item, 1);
}

__device__ __forceinline__ int ld_acquire_s32(int const* a)
{
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    return v;
}

// One warp, unit u of a split item: queries 4 (u / 4) .. + 3, dim group u % 4 (dims 32 (u % 4) .. + 31). Lane =
// 8 (query % 4) + quad, so a group's 8 quads are 8 adjacent lanes (mxfp8_quad's layout). own_t_merge's arithmetic.
__device__ __forceinline__ void xl_merge_unit(Params const& p, Ws const& ws, Seg const& sg, int u, int lane)
{
    int const q = 4 * (u >> 2) + (lane >> 3);
    int const quad = 8 * (u & 3) + (lane & 7);
    int const tok = sg.req * p.dql + (q >> 4);
    int const head = sg.kvh * kHeads + (q & 15);
    long long const cf = sg.cf;
    long long const cl = sg.cf + sg.nsg - 1;
    constexpr int kB = 8;
    float mmax = kNegInf;
    float den = 0.F;
    float4 acc = make_float4(0.F, 0.F, 0.F, 0.F);
    for (long long c0 = cf; c0 <= cl; c0 += kB)
    {
        float m[kB];
        float l[kB];
        float4 o[kB];
#pragma unroll
        for (int i = 0; i < kB; ++i)
        {
            bool const in = c0 + i <= cl;
            int64_t const sid = c0 + i + sg.item;
            m[i] = in ? __ldcg(ws.part_m + sid * kQ + q) : kNegInf;
            l[i] = in ? __ldcg(ws.part_l + sid * kQ + q) : 0.F;
            o[i] = in ? __ldcg(reinterpret_cast<float4 const*>(ws.part_o) + (sid * (kDim / 4) + quad) * kQ + q)
                      : make_float4(0.F, 0.F, 0.F, 0.F);
        }
        float mb = mmax;
#pragma unroll
        for (int i = 0; i < kB; ++i)
            mb = fmaxf(mb, m[i]);
        float const rs = (mmax == kNegInf) ? 0.F : ex2(mmax - mb);
        den *= rs;
        acc.x *= rs;
        acc.y *= rs;
        acc.z *= rs;
        acc.w *= rs;
#pragma unroll
        for (int i = 0; i < kB; ++i)
        {
            if (m[i] == kNegInf)
                continue;
            float const wgt = ex2(m[i] - mb);
            den += wgt * l[i];
            acc.x += wgt * o[i].x;
            acc.y += wgt * o[i].y;
            acc.z += wgt * o[i].z;
            acc.w += wgt * o[i].w;
        }
        mmax = mb;
    }
    float const f = den > 0.F ? __ldg(p.vgs) / den : 0.F;
    uint2 const packed = make_uint2(pack_bf16(acc.x * f, acc.y * f), pack_bf16(acc.z * f, acc.w * f));
    *reinterpret_cast<uint2*>(p.out + tok * p.out_stride + head * kDim + quad * 4) = packed;
    if (p.q8 != nullptr)
        mxfp8_quad(p, tok, head, quad, packed);
}

// After the roles: this CTA's slice of every split item it covers, once the item is complete; the item's last
// merging CTA leaves its counters zeroed for the next call. Then the empty items this CTA zero-fills.
template <bool kEmptyFromCounts>
__device__ __forceinline__ void xl_merge(
    Params const& p, Ws const& ws, Seg const* segs, int nseg, int items, uint32_t const* empty)
{
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    constexpr int kUnits = kQ / 4 * 4;
    for (int k = 0; k < nseg; ++k)
    {
        Seg const sg = segs[k];
        if (!sg.split)
            continue;
        if (threadIdx.x == 0)
        {
            for (int spin = 0; ld_acquire_s32(ws.u_arrive + sg.item) < sg.nsg; ++spin)
            {
                __nanosleep(64);
                if (spin == (1 << 23))
                {
                    printf("OWNT_XL_MERGE_WAIT item %d\n", sg.item);
                    __trap();
                }
            }
        }
        __syncthreads();
        int const slice = static_cast<int>(blockIdx.x) - sg.cf;
        int const u0 = slice * kUnits / sg.nsg;
        int const u1 = (slice + 1) * kUnits / sg.nsg;
        for (int u = u0 + warp; u < u1; u += kWarps)
            xl_merge_unit(p, ws, sg, u, lane);
        __syncthreads();
        if (threadIdx.x == 0 && atomicAdd(ws.u_readers + sg.item, 1) == sg.nsg - 1)
        {
            ws.u_readers[sg.item] = 0;
            ws.u_arrive[sg.item] = 0;
            ws.u_desc[sg.item] = 0ULL;
        }
    }
    // Items without blocks (empty[] from the plan): zero rows and their MXFP8 copy, as own_t_merge writes them.
    for (int it = blockIdx.x; it < items; it += gridDim.x)
    {
        // With the union kernel, its counts (written before this grid's dependency wait) say which items are empty.
        bool const is_empty
            = kEmptyFromCounts ? __ldcg(ws.u_count + it) == 0 : ((empty[it >> 5] >> (it & 31)) & 1U) != 0U;
        if (!is_empty)
            continue;
        int const req = it / p.num_kv_heads;
        int const kvh = it - req * p.num_kv_heads;
        for (int x = warp; x < kQ; x += kWarps)
        {
            int const tok = req * p.dql + (x >> 4);
            int const head = kvh * kHeads + (x & 15);
            *reinterpret_cast<uint2*>(p.out + tok * p.out_stride + head * kDim + lane * 4) = make_uint2(0U, 0U);
            if (p.q8 != nullptr)
                mxfp8_quad(p, tok, head, lane, make_uint2(0U, 0U));
        }
    }
}

template <int kPlanPer, bool kFastPlan, bool kFusedUnion, int kXl = 0, int kPro = 0, int kLv = 0>
__global__ void __launch_bounds__(kThreads, 1) own_t_main(__grid_constant__ Params const p, Ws const ws, int items)
{
#if MINIMAX_M3_OWN_T_ENABLED
    // kXl: 0 stock; 1 XL prologue; 2 + in-kernel merge; 3 + split-P; 4 stock prologue (union kernel) + in-kernel
    // merge; 5 = 4 + split-P.
    constexpr bool kUseXlPrologue = kXl >= 1 && kXl <= 3;
    constexpr bool kUseInMerge = kXl >= 2 && kXl <= 5;
    constexpr bool kUseSplitP = kXl == 3 || kXl == 5 || kXl == 7;
    // 6: stock prologue and merge kernel, the MMA issue split over two threads (QK on warp 16, PV on warp 18), so the
    // next block's QK no longer waits behind the previous block's PV in one in-order issue stream; 7 = 6 + split-P.
    constexpr bool kUseDualMma = kXl == 6 || kXl == 7;
    constexpr bool kRel = (kLv & kLvRel) != 0;
    constexpr bool kQ4 = (kLv & kLvQ4) != 0;
    constexpr bool kP16 = (kLv & kLvP16) != 0;
    constexpr bool kSoftSt = false;
    static_assert(!kSoftSt || kQ4, "a kLvQ4 variant");
    // kLvQ4's scale atoms: stored by the K transform (kKSt), or by softmax WG 0 and the MMA thread (kSoftSt).
    constexpr bool kKSt = kQ4 && !kSoftSt;
    extern __shared__ __align__(1024) uint8_t smem[];
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    uint32_t const bar0 = smem_u32(smem + kSmemBar);
    auto bar = [&](int i) { return bar0 + 8U * static_cast<uint32_t>(i); };
    int* const misc = reinterpret_cast<int*>(smem + kSmemMisc);
    Seg* const segs = reinterpret_cast<Seg*>(smem + kSmemSeg);
    int4* const blocks = reinterpret_cast<int4*>(smem + kSmemBlk);

    if (tid == 0)
    {
        for (int i = 0; i < kPkStages; ++i)
        {
            mbar_init(bar(kBarPkFull + i), 1);
            mbar_init(bar(kBarPkFree + i), 256);
        }
        for (int i = 0; i < 2; ++i)
        {
            mbar_init(bar(kBarKFull + i), 128);
            mbar_init(bar(kBarKFree + i), 1);
            mbar_init(bar(kBarVFull + i), 128);
            mbar_init(bar(kBarVFree + i), 1);
            mbar_init(bar(kBarSFull + i), 1);
            mbar_init(bar(kBarPFull + i), 256);
            mbar_init(bar(kBarPDone + i), 1);
        }
        mbar_init(bar(kBarQFull), 128);
        mbar_init(bar(kBarQFree), 1);
        mbar_init(bar(kBarOReady), 1);
        mbar_init(bar(kBarOFree), 256);
        mbar_init(bar(kBarSFree), 256);
        if constexpr ((kLv & kLvSpec) != 0)
            mbar_init(bar(kBarSpec), 1);
        if constexpr (kQ4)
        {
            for (int i = 0; i < 2; ++i)
                mbar_init(bar(kBarSLoad + i), 128);
            for (int i = 0; i < kMaxSegs; ++i)
                mbar_init(bar(kBarQg + i), 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    if (warp == 16)
    {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(misc)), "r"(kTmemCols));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    // The stock plan's levers (kLv). Before the dependency wait: the request lengths (kLvSpec; pre-wait read contract
    // as DEP_OWNT_UPRE: seq_lens is complete before the kernel ahead of the call starts); then one barrier, so the plan
    // warps see the barriers initialized and the staged lengths before they use them.
    static_assert(kLv == 0 || (kFastPlan && !kFusedUnion && kXl == 0 && kPro == 0), "levers: the stock plan only");
    if constexpr (kLv != 0)
    {
        if constexpr ((kLv & kLvSpec) != 0)
        {
            if (!late_cta(items))
            {
                int* const s_seq = reinterpret_cast<int*>(smem + kSmemSpecSeq);
                for (int r = tid; r < p.num_requests && r < kMaxItems; r += kThreads)
                    s_seq[r] = __ldg(p.seq_lens + r);
            }
        }
        __syncthreads();
    }
    // kLvWarm: the plan warps wait inside their plan loop (after the dry pass).
    constexpr bool kWarm = (kLv & kLvWarm) != 0;
    if (!kWarm || warp >= 4)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;");
    }
    // The fused union: every item's union, one warp per item (all 20 warps), into shared memory the transforms only
    // write after the plan: the list in the V tiles, each warp's sort scratch in the Q tile, the counts in the
    // epilogue's (m, l) area. The plan then reads them in place of the union kernel's workspace.
    int* const s_list = reinterpret_cast<int*>(smem + kSmemV);
    int* const s_count = reinterpret_cast<int*>(smem + kSmemML);
    if constexpr (kFusedUnion)
    {
        uint32_t* const rows = reinterpret_cast<uint32_t*>(smem + kSmemK) + warp * kRows * kBitmapWords;
        int* const keys = reinterpret_cast<int*>(smem + kSmemQ) + warp * kU;
        // Two items per warp per round, both loaded before either is scanned.
        for (int it = warp; it < items; it += 2 * kWarps)
        {
            int const it2 = it + kWarps;
            UnionLoads const l0 = union_loads(p, it, lane);
            UnionLoads l1{};
            if (it2 < items)
                l1 = union_loads(p, it2, lane);
            if (!union_item_bitmap(p, it, lane, l0, rows, s_list, s_count))
                union_item<true>(p, ws, it, lane, keys, s_list, s_count);
            if (it2 < items && !union_item_bitmap(p, it2, lane, l1, rows, s_list, s_count))
                union_item<true>(p, ws, it2, lane, keys, s_list, s_count);
        }
        __syncthreads();
    }
    if constexpr (kUseXlPrologue)
    {
        xl_counts(p, ws, items, smem);
        __syncthreads();
        if (warp == 0)
            xl_plan<kXl == 1>(p, ws, items, segs, misc, smem);
        __syncthreads();
        xl_blocks(p, segs, blocks, misc[1], smem);
        // The ring held prologue scratch (generic stores); the producer's bulk copies (async proxy) write it next.
        fence_async_smem();
    }
    else if (warp < 4 && kPro == 0)
    {
        if constexpr (kWarm)
        {
            // One copy of plan()'s code, run twice: dry before the dependency wait, then for real.
            int const first_pass = late_cta(items) ? 1 : 0;
#pragma unroll 1
            for (int pass = first_pass; pass < 2; ++pass)
            {
                if (pass == 1)
                {
                    asm volatile("griddepcontrol.wait;" ::: "memory");
                    asm volatile("griddepcontrol.launch_dependents;");
                }
                plan<kPlanPer, kFastPlan, kFusedUnion, kLv>(
                    p, ws, items, segs, blocks, misc, smem + kSmemK, s_list, s_count, smem, pass == 0);
            }
        }
        else
        {
            plan<kPlanPer, kFastPlan, kFusedUnion, kLv>(
                p, ws, items, segs, blocks, misc, smem + kSmemK, s_list, s_count, smem);
        }
    }
    else if ((kLv & kLvSpec) != 0 && tid == 4 * 32)
        spec_issue(ws, items, smem);
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    uint32_t const tmem = static_cast<uint32_t>(misc[0]);
    int const nseg = misc[1];
    int const nblk = misc[2];
    if (tid == 0)
    {
        // Stamp build: the instance's plan levers (kLv), the engagement receipt of a stamped run.
    }

    // Each role sets its register budget inside its own branch, so no code is compiled under a mix of budgets.
    if (warp == 17)
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegAux));
        // Producer: one block's packed K, K scales, V, V scales per ring stage.
        if (lane == 0)
        {
            [[maybe_unused]] long long w_pf = 0;
            for (int x = 0; x < nblk; ++x)
            {
                int const st = x % kPkStages;
                uint32_t const ph = (x / kPkStages) & 1;
                OWNT_WAIT_ACC(w_pf, bar(kBarPkFree + st), ph ^ 1, 30);
                int4 const b = blocks[x];
                Seg const& sg = segs[b.w];
                int64_t const page = b.x;
                uint32_t const dst = smem_u32(smem + kSmemPk + st * kPkBytes);
                uint32_t const full = bar(kBarPkFull + st);
                mbar_expect_tx(full, kPkBytes);
                bulk_g2s(dst, p.k + page * p.k_blk + sg.kvh * p.k_h, 8192, full);
                bulk_g2s(dst + kPkKsc, p.ksc + page * p.ksc_blk + sg.kvh * p.ksc_h, 1024, full);
                bulk_g2s(dst + kPkV, p.v + page * p.v_blk + sg.kvh * p.v_h, 8192, full);
                bulk_g2s(dst + kPkVsc, p.vsc + page * p.vsc_blk + sg.kvh * p.vsc_h, 1024, full);
            }
        }
        __syncwarp();
    }
    else if (kKSt ? (warp >= 8 && warp < 12) : (warp >= 8 && warp < 16 && (warp & 2) != 0))
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegTransform));
        // K transform (+ each segment's Q tile): key / query n. Warps 10, 11, 14, 15 (sub-partitions 2 / 3; the V
        // transform on 8, 9, 12, 13); with kKSt warps 8 .. 11, one per TMEM lane quarter (the V transform on 12 .. 15).
        int const n = kKSt ? ((warp & 3) << 5) + lane : (((warp & 1) | ((warp >> 1) & 2)) << 5) + lane;
        [[maybe_unused]] long long w_kq = 0;
        [[maybe_unused]] long long w_kr = 0;
        [[maybe_unused]] long long w_kf = 0;
        [[maybe_unused]] long long t_k0 = 0;
        [[maybe_unused]] long long t_k1 = 0;
        for (int x = 0; x < nblk; ++x)
        {
            int4 const b = blocks[x];
            int const k = b.w;
            Seg const sg = segs[k];
            if (x == 0 || blocks[x - 1].w != k)
            {
                if (k > 0)
                    OWNT_WAIT_ACC(w_kq, bar(kBarQFree), (k - 1) & 1, 20);
                int const r = n >> 4;
                int const h = n & 15;
                if constexpr (kQ4)
                {
                    // Query n = (row n / 16, head n % 16): its own_t_qsplit record -> row n of the hi / lo code
                    // tiles, its scale words -> the four atoms, g -> the segment's row scales.
                    uint4 const* rec = reinterpret_cast<uint4 const*>(q4_records(ws, static_cast<int>(gridDim.x), items)
                        + (static_cast<int64_t>(sg.req * p.dql + r) * (p.num_kv_heads * kHeads) + sg.kvh * kHeads + h)
                            * kQ4Rec);
                    uint4 hi[4];
                    uint4 lo[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        hi[c] = __ldg(rec + c);
                        lo[c] = __ldg(rec + 4 + c);
                    }
                    uint4 const sc = __ldg(rec + 8);
                    float const g = __ldg(reinterpret_cast<float const*>(rec + 9));
                    int const toff = (n >> 3) * 512 + (n & 7) * 16;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        *reinterpret_cast<uint4*>(smem + kSmemQ4Hi + toff + c * 128) = hi[c];
                        *reinterpret_cast<uint4*>(smem + kSmemQ4Lo + toff + c * 128) = lo[c];
                    }
                    uint8_t* const qa = smem + kSmemQ4Sf + (n & 31) * 16 + (n >> 5) * 4;
                    *reinterpret_cast<uint32_t*>(qa) = sc.x;
                    *reinterpret_cast<uint32_t*>(qa + kQ4Atom) = sc.y;
                    *reinterpret_cast<uint32_t*>(qa + 2 * kQ4Atom) = sc.z;
                    *reinterpret_cast<uint32_t*>(qa + 3 * kQ4Atom) = sc.w;
                    reinterpret_cast<float*>(smem + kSmemQ4G)[k * kQ + n] = g;
                }
                else
                {
                    // Query n = (row n / 16, head n % 16): E4M3 -> FP16 into row n of the QK A tile (K-major).
                    uint4 const* src = reinterpret_cast<uint4 const*>(
                        p.q + (sg.req * p.dql + r) * p.q_tok + (sg.kvh * kHeads + h) * p.q_head);
                    uint8_t* const qt = smem + kSmemQ + (n >> 3) * 2048 + (n & 7) * 16;
#pragma unroll
                    for (int c = 0; c < 8; ++c)
                    {
                        uint4 const w = __ldg(src + c);
                        uint32_t const words[4] = {w.x, w.y, w.z, w.w};
                        uint32_t d[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            d[2 * i] = e4m3x2_to_f16x2(static_cast<uint16_t>(words[i] & 0xFFFF));
                            d[2 * i + 1] = e4m3x2_to_f16x2(static_cast<uint16_t>(words[i] >> 16));
                        }
                        // dims 16 c .. 16 c + 15 = chunks 2 c, 2 c + 1
                        *reinterpret_cast<uint4*>(qt + (2 * c) * 128) = make_uint4(d[0], d[1], d[2], d[3]);
                        *reinterpret_cast<uint4*>(qt + (2 * c + 1) * 128) = make_uint4(d[4], d[5], d[6], d[7]);
                    }
                }
                fence_async_smem();
                mbar_arrive(bar(kBarQFull));
                if constexpr (kQ4)
                    mbar_arrive(bar(kBarQg + k));
            }
            int const st = x % kPkStages;
            OWNT_WAIT_ACC(w_kr, bar(kBarPkFull + st), (x / kPkStages) & 1, 21);
            uint8_t const* const pk = smem + kSmemPk + st * kPkBytes;
            bool const valid = b.y * kPage + n < sg.seq;
            uint4 kw[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                kw[c] = valid ? *reinterpret_cast<uint4 const*>(pk + n * 64 + 16 * c) : make_uint4(0, 0, 0, 0);
            uint2 const ksc = valid ? *reinterpret_cast<uint2 const*>(pk + kPkKsc + n * 8) : make_uint2(0, 0);
            mbar_arrive(bar(kBarPkFree + st));
            int const ks = x & 1;
            OWNT_WAIT_ACC(w_kf, bar(kBarKFree + ks), ((x >> 1) & 1) ^ 1, 22);
            if constexpr (kQ4)
            {
                // Key n's codes -> row n of the E2M1 K tile, its two scale words -> the K tile's two atoms (rows past
                // the sequence: zero codes and scales).
                uint8_t* const kt = smem + kSmemQ4K + ks * kQ4Tile + (n >> 3) * 512 + (n & 7) * 16;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    *reinterpret_cast<uint4*>(kt + c * 128) = kw[c];
                uint8_t* const ka = smem + kSmemQ4Ksf + ks * 2 * kQ4Atom + (n & 31) * 16 + (n >> 5) * 4;
                *reinterpret_cast<uint32_t*>(ka) = ksc.x;
                *reinterpret_cast<uint32_t*>(ka + kQ4Atom) = ksc.y;
            }
            else
            {
                uint32_t const words[16] = {kw[0].x, kw[0].y, kw[0].z, kw[0].w, kw[1].x, kw[1].y, kw[1].z, kw[1].w,
                    kw[2].x, kw[2].y, kw[2].z, kw[2].w, kw[3].x, kw[3].y, kw[3].z, kw[3].w};
                // Key n -> row n of the QK B tile (K-major, the V tile's layout).
                uint8_t* const row = smem + kSmemK + ks * 32768 + (n >> 3) * 2048 + (n & 7) * 16;
#pragma unroll
                for (int sci = 0; sci < 8; ++sci)
                {
                    uint32_t const scw = sci < 4 ? ksc.x : ksc.y;
                    uint32_t const s2 = scale_pair((scw >> (8 * (sci & 3))) & 0xFF);
                    // scale column sci = dims 16 sci .. 16 sci + 15 = packed words 2 sci, 2 sci + 1
                    uint32_t o[8];
                    dq8(words[2 * sci], s2, o);
                    dq8(words[2 * sci + 1], s2, o + 4);
                    *reinterpret_cast<uint4*>(row + (2 * sci) * 128) = make_uint4(o[0], o[1], o[2], o[3]);
                    *reinterpret_cast<uint4*>(row + (2 * sci + 1) * 128) = make_uint4(o[4], o[5], o[6], o[7]);
                }
            }
            fence_async_smem();
            if constexpr (kKSt)
            {
                // Every key's scale words are in the atoms (the 4 K warps); once the softmax has loaded block
                // x - 1's S, this warp's lane quarter of block x's six atoms goes to the other S buffer's dead columns.
                asm volatile("bar.sync 5, 128;" ::: "memory");
                if (x >= 1)
                    mbar_wait(bar(kBarSLoad + ((x - 1) & 1)), ((x - 1) >> 1) & 1, 26);
                tc_fence_after();
                uint32_t const sfc = tmem + (static_cast<uint32_t>(32 * (warp & 3)) << 16) + kColS
                    + 128U * static_cast<uint32_t>((x + 1) & 1) + kColQ4Sf;
                q4_sf_store(sfc, smem + kSmemQ4Sf + lane * 16);
                q4_sf_store8(sfc + 16, smem + kSmemQ4Ksf + 2 * ks * kQ4Atom + lane * 16);
                tmem_wait_st();
                tc_fence_before();
            }
            mbar_arrive(bar(kBarKFull + ks));
        }
    }
    else if (kKSt ? (warp >= 12 && warp < 16) : (warp >= 8 && warp < 16 && (warp & 2) == 0))
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegTransform));
        // V transform: key n -> row n of the PV B tile (MN-major).
        int const n = kKSt ? ((warp & 3) << 5) + lane : (((warp & 1) | ((warp >> 1) & 2)) << 5) + lane;
        [[maybe_unused]] long long w_vr = 0;
        [[maybe_unused]] long long w_vf = 0;
        [[maybe_unused]] long long t_v0 = 0;
        [[maybe_unused]] long long t_v1 = 0;
        for (int x = 0; x < nblk; ++x)
        {
            int4 const b = blocks[x];
            Seg const& sg = segs[b.w];
            int const st = x % kPkStages;
            OWNT_WAIT_ACC(w_vr, bar(kBarPkFull + st), (x / kPkStages) & 1, 23);
            uint8_t const* const pk = smem + kSmemPk + st * kPkBytes;
            bool const valid = b.y * kPage + n < sg.seq;
            uint4 vw[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                vw[c] = valid ? *reinterpret_cast<uint4 const*>(pk + kPkV + n * 64 + 16 * c) : make_uint4(0, 0, 0, 0);
            uint4 const* const vsp = reinterpret_cast<uint4 const*>(pk + kPkVsc + (n >> 2) * 32);
            uint4 const sw0 = valid ? vsp[0] : make_uint4(0, 0, 0, 0);
            uint4 const sw1 = valid ? vsp[1] : make_uint4(0, 0, 0, 0);
            mbar_arrive(bar(kBarPkFree + st));
            int const vs = x & 1;
            OWNT_WAIT_ACC(w_vf, bar(kBarVFree + vs), ((x >> 1) & 1) ^ 1, 24);
            uint32_t const sw[8] = {sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w};
            int const sh = 8 * (n & 3);
            uint8_t* const row = smem + kSmemV + vs * 32768 + (n >> 3) * 2048 + (n & 7) * 16;
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                uint32_t const words[4] = {vw[c].x, vw[c].y, vw[c].z, vw[c].w};
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    // scale column 2 c + h = dims 32 c + 16 h .. + 15 = packed words 2 h, 2 h + 1 of chunk c
                    uint32_t const s2 = scale_pair((sw[2 * c + h] >> sh) & 0xFF);
                    uint32_t o[8];
                    dq8(words[2 * h], s2, o);
                    dq8(words[2 * h + 1], s2, o + 4);
                    int const d0 = c * 32 + h * 16;
                    *reinterpret_cast<uint4*>(row + (d0 >> 3) * 128) = make_uint4(o[0], o[1], o[2], o[3]);
                    *reinterpret_cast<uint4*>(row + ((d0 >> 3) + 1) * 128) = make_uint4(o[4], o[5], o[6], o[7]);
                }
            }
            fence_async_smem();
            mbar_arrive(bar(kBarVFull + vs));
        }
    }
    else if (warp == 16)
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegAux));
        // MMA issue, one thread: for each block x, S buffer x % 2 = Q . K_x^T (M 128 queries, N 128 keys), then for
        // block x - 1 O_g += P_g . V over WG g's 64 keys (M 128 queries, N 128 dims; P in TMEM).
        if (lane == 0)
        {
            [[maybe_unused]] uint32_t const q_base = smem_u32(smem + kSmemQ);
            [[maybe_unused]] uint32_t const k_base = smem_u32(smem + kSmemK);
            uint32_t const v_base = smem_u32(smem + kSmemV);
            bool fresh = false;    // the segment's first PV overwrites O_0 and O_1
            bool seg_open = false; // the segment's first PV has waited for the previous segment's epilogue
            // Stamp build only: the issuer's wait / issue cycles by kind.
            [[maybe_unused]] long long w_k = 0;
            [[maybe_unused]] long long w_pd = 0;
            [[maybe_unused]] long long w_v = 0;
            [[maybe_unused]] long long w_p = 0;
            [[maybe_unused]] long long w_of = 0;
            [[maybe_unused]] long long w_q = 0;
            [[maybe_unused]] long long w_sl = 0;
            [[maybe_unused]] long long t_i0 = 0;
            [[maybe_unused]] long long t_i1 = 0;
            auto issue_pv = [&](int y, int k)
            {
                int const sb = y & 1;
                int const vs = y & 1;
                OWNT_WAIT_ACC(w_v, bar(kBarVFull + vs), (y >> 1) & 1, 3);
                OWNT_WAIT_ACC(w_p, bar(kBarPFull + sb), (y >> 1) & 1, 4);
                if (!seg_open)
                {
                    if (k > 0)
                    {
                        OWNT_WAIT_ACC(w_of, bar(kBarOFree), (k - 1) & 1, 5);
                        if constexpr (kUseInMerge)
                        {
                            if (segs[k - 1].split)
                                xl_arrive(ws, segs[k - 1]);
                        }
                        else if constexpr (!kRel)
                            arrive_item(ws, segs[k - 1]);
                        else
                            release_arrive(ws, segs[k - 1]);
                    }
                    seg_open = true;
                }
                uint32_t const acc = fresh ? 0U : 1U;
                fresh = false;
                tc_fence_after();
                // O_g += P_g . V over WG g's keys 64 g .. 64 g + 63 (the V tile's rows 64 g ..).
#pragma unroll
                for (int g = 0; g < 2; ++g)
                {
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk)
                    {
                        uint64_t const db = smem_desc(v_base + vs * 32768 + g * 16384 + kk * 4096, 2048, 128);
                        uint32_t const pa = kUseSplitP ? tmem + kColP + 64 * sb + 32 * g + 8 * kk
                                                       : tmem + kColS + 128 * sb + 64 * g + 8 * kk;
                        mma_ts(tmem + kColO + 128 * g, pa, db, kIdescPV, (acc != 0U || kk > 0) ? 1U : 0U);
                    }
                }
                tc_commit(bar(kBarPDone + sb));
                tc_commit(bar(kBarVFree + vs));
            };
            int x = 0;
            for (int k = 0; k < nseg; ++k)
            {
                int const n_k = segs[k].n;
                OWNT_WAIT_ACC(w_q, bar(kBarQFull), k & 1, 6);
                fresh = true;
                seg_open = false;
                for (int jx = 0; jx < n_k; ++jx, ++x)
                {
                    int const sb = x & 1;
                    int const ks = x & 1;
                    OWNT_WAIT_ACC(w_k, bar(kBarKFull + ks), (x >> 1) & 1, 7);
                    if constexpr (kUseSplitP)
                    {
                        // The one S buffer: the softmax has loaded block x - 1's S.
                        if (x >= 1)
                            mbar_wait(bar(kBarSFree), (x - 1) & 1, 8);
                    }
                    else
                    {
                        // S buffer sb holds P of block x - 2 until that block's PV has read it.
                        if (x >= 2)
                            OWNT_WAIT_ACC(w_pd, bar(kBarPDone + sb), ((x >> 1) & 1) ^ 1, 8);
                    }
                    if constexpr (kQ4 && !kKSt)
                    {
                        // The other S buffer's scale columns are dead once the softmax has loaded block x - 1's S.
                        if (x >= 1)
                            OWNT_WAIT_ACC(w_sl, bar(kBarSLoad + (sb ^ 1)), ((x - 1) >> 1) & 1, 11);
                    }
                    tc_fence_after();
                    uint32_t const s_dst = kUseSplitP ? tmem + kColS : tmem + kColS + 128 * sb;
                    if constexpr (kQ4)
                    {
                        // Block x's scale atoms (Q hi, Q lo, K; K 0..63 then 64..127) in the other S buffer's
                        // columns 32 .. 55 (the query atoms from softmax WG 0 within a segment, copied here at its
                        // first block), then S = Q_hi . K^T + Q_lo . K^T as four K-64 MMAs (the copies and the MMAs
                        // execute in issue order).
                        uint32_t const sf = tmem + kColS + 128 * (sb ^ 1) + kColQ4Sf;
                        if constexpr (!kKSt)
                        {
                            if (jx == 0)
                            {
#pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    tc_cp_atom(sf + 4 * j, smem_u32(smem + kSmemQ4Sf + j * kQ4Atom));
                            }
#pragma unroll
                            for (int j = 0; j < 2; ++j)
                                tc_cp_atom(sf + 16 + 4 * j, smem_u32(smem + kSmemQ4Ksf + (2 * ks + j) * kQ4Atom));
                        }
                        uint32_t const kt = smem_u32(smem + kSmemQ4K + ks * kQ4Tile);
#pragma unroll
                        for (int t = 0; t < 2; ++t)
                        {
                            uint32_t const qt = smem_u32(smem + (t == 0 ? kSmemQ4Hi : kSmemQ4Lo));
#pragma unroll
                            for (int kb = 0; kb < 2; ++kb)
                            {
                                mma_q4(s_dst, smem_desc(qt + kb * 256, 128, 512), smem_desc(kt + kb * 256, 128, 512),
                                    sf + 8 * t + 4 * kb, sf + 16 + 4 * kb, (t | kb) != 0 ? 1U : 0U);
                            }
                        }
                    }
                    else
                    {
#pragma unroll
                        for (int kstep = 0; kstep < 8; ++kstep)
                        {
                            uint64_t const da = smem_desc(q_base + kstep * 256, 128, 2048);
                            uint64_t const db = smem_desc(k_base + ks * 32768 + kstep * 256, 128, 2048);
                            mma_ss(s_dst, da, db, kIdescQK, kstep > 0 ? 1U : 0U);
                        }
                    }
                    tc_commit(bar(kBarSFull + sb));
                    tc_commit(bar(kBarKFree + ks));
                    if (jx == n_k - 1)
                        tc_commit(bar(kBarQFree));
                    if (!kUseDualMma && jx > 0)
                        issue_pv(x - 1, k);
                }
                if (!kUseDualMma)
                {
                    if (n_k > 0)
                        issue_pv(x - 1, k);
                    tc_commit(bar(kBarOReady));
                }
            }
            // Drain: every commit's arrive lands before the CTA's smem is released.
            for (int s = 0; s < 2; ++s)
            {
                int const xs = nblk - 1 - ((nblk - 1 - s) & 1);
                if (xs >= 0)
                {
                    mbar_wait(bar(kBarKFree + s), (xs >> 1) & 1, 12);
                    if (!kUseDualMma)
                    {
                        mbar_wait(bar(kBarVFree + s), (xs >> 1) & 1, 13);
                        mbar_wait(bar(kBarPDone + s), (xs >> 1) & 1, 14);
                    }
                }
            }
            if (kUseDualMma && nseg > 0)
                mbar_wait(bar(kBarQFree), (nseg - 1) & 1, 15);
            if (!kUseDualMma && nseg > 0)
            {
                mbar_wait(bar(kBarQFree), (nseg - 1) & 1, 15);
                mbar_wait(bar(kBarOReady), (nseg - 1) & 1, 16);
                // The last segment's epilogue frees O after its outputs.
                mbar_wait(bar(kBarOFree), (nseg - 1) & 1, 18);
                if constexpr (kUseInMerge)
                {
                    if (segs[nseg - 1].split)
                        xl_arrive(ws, segs[nseg - 1]);
                }
                else
                {
                    if constexpr (kRel)
                        release_arrive(ws, segs[nseg - 1]);
                    else
                        arrive_item(ws, segs[nseg - 1]);
                    // Stamp build: the CTA's last arrival is counted.
                }
            }
        }
        __syncwarp();
    }
    else if (warp < 8)
    {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegSoftmax));
        // Softmax WG g, keys 64 g .. 64 g + 63 of every block (S buffer x % 2): thread t = TMEM lane t = query (row
        // t / 16, head t % 16). Online softmax in-thread with a lazy max (O_g and l rescaled only when a block's max
        // exceeds the stale one by 2^8); P (FP16) back over the first 32 columns of the WG's 64.
        int const g = warp >> 2;
        int const wq = warp & 3;
        int const t = tid - 128 * g;
        int const r = t >> 4;
        uint32_t const lq = static_cast<uint32_t>(32 * wq) << 16;
        int const kb = 64 * g; // the WG's keys of every block: kb .. kb + 63
        uint32_t const s_base = tmem + lq + kColS + static_cast<uint32_t>(kb);
        uint32_t const o_col = tmem + lq + kColO + 128 * g;
        float const cs = p.sm_scale * 1.4426950409F * __ldg(p.kgs);
        // Stamp build only (thread 0): S-full / O-ready wait cycles and the whole loop.
        [[maybe_unused]] long long w_s = 0;
        [[maybe_unused]] long long w_or = 0;
        [[maybe_unused]] long long t_s0 = 0;
        [[maybe_unused]] long long t_s1 = 0;
        int x = 0;
        for (int k = 0; k < nseg; ++k)
        {
            Seg const& sg = segs[k];
            int const kv_len = max(sg.seq - p.dql + r + 1, 0);
            int const n_k = sg.n;
            float m_run = kNegInf;
            float l_run = 0.F;
            // kLvQ4: S carries the query's row scale g (own_t_qsplit's), applied here.
            float csk = cs;
            if constexpr (kQ4)
            {
                mbar_wait(bar(kBarQg + k), 0, 25);
                csk = cs * reinterpret_cast<float const*>(smem + kSmemQ4G)[k * kQ + t];
            }
            for (int jx = 0; jx < n_k; ++jx, ++x)
            {
                uint32_t const z = static_cast<uint32_t>(blocks[x].z);
                int const by = blocks[x].y;
                int const sb = x & 1;
                OWNT_WAIT_ACC(w_s, bar(kBarSFull + sb), (x >> 1) & 1, 9);
                tc_fence_after();
                uint32_t const s_col = kUseSplitP ? s_base : s_base + 128U * static_cast<uint32_t>(sb);
                // Split-P: P buffer sb, free once block x - 2's PV has read it.
                uint32_t const p_col = tmem + lq + kColP + 64U * static_cast<uint32_t>(sb) + 32U * g;
                // kLvQ4, WG 0: the next block's query scale atoms go to this S buffer's columns 32 .. 47 when it
                // continues the segment (else the MMA thread copies them).
                uint32_t const q4_sf = kSoftSt && g == 0 && jx + 1 < n_k
                    ? tmem + lq + kColS + 128U * static_cast<uint32_t>(sb) + kColQ4Sf
                    : 0U;
                [[maybe_unused]] uint8_t const* const q4_qsf = smem + kSmemQ4Sf + (t & 31) * 16;
                if constexpr (kUseSplitP)
                {
                    if (x >= 2)
                        mbar_wait(bar(kBarPDone + sb), ((x >> 1) & 1) ^ 1, 19);
                }
                if (((z >> (2 * wq)) & 3U) == 0U)
                {
                    // Neither of this warp's rows selected the block: its P rows are zero.
                    if constexpr (kUseSplitP)
                    {
                        tc_fence_before();
                        mbar_arrive(bar(kBarSFree));
                    }
                    if constexpr (kQ4)
                    {
                        if (g == 0)
                        {
                            if (q4_sf != 0U)
                            {
                                q4_sf_store(q4_sf, q4_qsf);
                                tmem_wait_st();
                            }
                            tc_fence_before();
                            mbar_arrive(bar(kBarSLoad + sb));
                        }
                    }
                    uint32_t zz[16];
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        zz[i] = 0U;
                    tmem_st16(kUseSplitP ? p_col : s_col, zz);
                    tmem_st16((kUseSplitP ? p_col : s_col) + 16, zz);
                }
                else
                {
                    uint32_t const sel = (z >> r) & 1U;
                    int const nvalid = min(max(kv_len - by * kPage, 0), kPage);
                    // O_g's last PV is the previous block's.
                    uint32_t const pdone = bar(kBarPDone + (sb ^ 1));
                    uint32_t const parity = static_cast<uint32_t>(((x - 1) >> 1) & 1);
                    // Every selected row of the warp holds all of the WG's 64 keys: all blocks but a sequence's last.
                    uint32_t const sfree = kQ4 ? (g == 0 ? bar(kBarSLoad + sb) : 0U) : bar(kBarSFree);
                    if (__all_sync(0xffffffffU, sel == 0U || nvalid >= kb + 64))
                        softmax_block<false, kUseSplitP, kQ4>(s_col, o_col, kb, csk, sel, nvalid, pdone, parity, m_run,
                            l_run, p_col, sfree, q4_sf, q4_qsf);
                    else
                        softmax_block<true, kUseSplitP, kQ4>(s_col, o_col, kb, csk, sel, nvalid, pdone, parity, m_run,
                            l_run, p_col, sfree, q4_sf, q4_qsf);
                }
                tmem_wait_st();
                tc_fence_before();
                mbar_arrive(bar(kBarPFull + sb));
            }
            // Epilogue (both WGs): O = O_0 2^(m_0 - m) + O_1 2^(m_1 - m), l likewise; WG g writes dims 64 g .. + 63.
            // Its values are made here: held across the block loop they would be spilled.
            OWNT_WAIT_ACC(w_or, bar(kBarOReady), k & 1, 17);
            tc_fence_after();
            float2* const ml = reinterpret_cast<float2*>(smem + kSmemML);
            float const vgs = __ldg(p.vgs);
            int const h = t & 15;
            ml[g * kQ + t] = make_float2(m_run, l_run);
            pair_bar();
            float2 const a0 = ml[t];
            float2 const a1 = ml[kQ + t];
            float const mm = fmaxf(a0.x, a1.x);
            float const f0 = a0.x == kNegInf ? 0.F : ex2(a0.x - mm);
            float const f1 = a1.x == kNegInf ? 0.F : ex2(a1.x - mm);
            float const ll = a0.y * f0 + a1.y * f1;
            int const tok = sg.req * p.dql + r;
            int64_t const q0 = static_cast<int64_t>(sg.seg_id) * kQ + t;
            // The fast division: the IEEE one's slow-path call would spill the registers live across it.
            float const sc = (mm != kNegInf && ll > 0.F) ? __fdividef(vgs, ll) : 0.F;
#pragma unroll
            for (int c = 0; c < 2; ++c)
            {
                int const col = 64 * g + 32 * c;
                uint32_t o0[32];
                uint32_t o1[32];
                tmem_ld32(tmem + lq + kColO + col, o0);
                tmem_ld32(tmem + lq + kColO + 128 + col, o1);
                tmem_wait_ld();
                float v[32];
#pragma unroll
                for (int i = 0; i < 32; ++i)
                {
                    float const x0 = f0 != 0.F ? __uint_as_float(o0[i]) * f0 : 0.F;
                    float const x1 = f1 != 0.F ? __uint_as_float(o1[i]) * f1 : 0.F;
                    v[i] = x0 + x1;
                }
                if (!sg.split)
                {
                    uint4* const dst
                        = reinterpret_cast<uint4*>(p.out + tok * p.out_stride + (sg.kvh * kHeads + h) * kDim + col);
                    uint32_t bf[16];
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        bf[i] = pack_bf16(v[2 * i] * sc, v[2 * i + 1] * sc);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        dst[i] = make_uint4(bf[4 * i], bf[4 * i + 1], bf[4 * i + 2], bf[4 * i + 3]);
                    if constexpr (kUseInMerge)
                    {
                        if (p.q8 != nullptr)
                            mxfp8_group(p, tok, sg.kvh * kHeads + h, col, bf);
                    }
                }
                else if constexpr (kP16)
                {
                    // Partial O is [segment][dim / 4][query][4] in BF16: a warp's store is 32 queries' 8 B, contiguous.
                    uint2* const dst = reinterpret_cast<uint2*>(ws.part_o)
                        + (static_cast<int64_t>(sg.seg_id) * (kDim / 4) + (col >> 2)) * kQ + t;
                    bool const live = mm != kNegInf;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        __stcg(dst + i * kQ,
                            live ? make_uint2(pack_bf16(v[4 * i], v[4 * i + 1]), pack_bf16(v[4 * i + 2], v[4 * i + 3]))
                                 : make_uint2(0U, 0U));
                }
                else
                {
                    // Partial O is [segment][dim / 4][query][4]: a warp's store is 32 queries' 16 B, contiguous.
                    float4* const dst = reinterpret_cast<float4*>(ws.part_o)
                        + (static_cast<int64_t>(sg.seg_id) * (kDim / 4) + (col >> 2)) * kQ + t;
                    bool const live = mm != kNegInf;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        __stcg(dst + i * kQ,
                            live ? make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3])
                                 : make_float4(0.F, 0.F, 0.F, 0.F));
                }
            }
            if (sg.split && g == 0)
            {
                __stcg(ws.part_m + q0, mm);
                __stcg(ws.part_l + q0, mm != kNegInf ? ll : 0.F);
            }
            tc_fence_before();
            pair_bar(); // ml is rewritten by the next segment
            mbar_arrive(bar(kBarOFree));
        }
    }
    else if (kUseDualMma && warp == 18)
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegAux));
        // The PV issuer (dual MMA issue): for every block x of every segment, O_g += P_g . V_x once its P and V are
        // ready, in block order (the single issuer's PV sequence); the segment's first PV waits for the previous
        // segment's epilogue, and the segment's last commits OReady.
        if (lane == 0)
        {
            uint32_t const v_base = smem_u32(smem + kSmemV);
            int x = 0;
            for (int k = 0; k < nseg; ++k)
            {
                int const n_k = segs[k].n;
                for (int jx = 0; jx < n_k; ++jx, ++x)
                {
                    int const sb = x & 1;
                    int const vs = x & 1;
                    mbar_wait(bar(kBarVFull + vs), (x >> 1) & 1, 3);
                    mbar_wait(bar(kBarPFull + sb), (x >> 1) & 1, 4);
                    if (jx == 0 && k > 0)
                    {
                        mbar_wait(bar(kBarOFree), (k - 1) & 1, 5);
                        arrive_item(ws, segs[k - 1]);
                    }
                    tc_fence_after();
#pragma unroll
                    for (int g = 0; g < 2; ++g)
                    {
#pragma unroll
                        for (int kk = 0; kk < 4; ++kk)
                        {
                            uint64_t const db = smem_desc(v_base + vs * 32768 + g * 16384 + kk * 4096, 2048, 128);
                            uint32_t const pa = kUseSplitP ? tmem + kColP + 64 * sb + 32 * g + 8 * kk
                                                           : tmem + kColS + 128 * sb + 64 * g + 8 * kk;
                            mma_ts(tmem + kColO + 128 * g, pa, db, kIdescPV, (jx > 0 || kk > 0) ? 1U : 0U);
                        }
                    }
                    tc_commit(bar(kBarPDone + sb));
                    tc_commit(bar(kBarVFree + vs));
                }
                tc_commit(bar(kBarOReady));
            }
            // Drain: every commit's arrive lands before the CTA's smem is released.
            for (int s = 0; s < 2; ++s)
            {
                int const xs = nblk - 1 - ((nblk - 1 - s) & 1);
                if (xs >= 0)
                {
                    mbar_wait(bar(kBarVFree + s), (xs >> 1) & 1, 13);
                    mbar_wait(bar(kBarPDone + s), (xs >> 1) & 1, 14);
                }
            }
            if (nseg > 0)
            {
                mbar_wait(bar(kBarOReady), (nseg - 1) & 1, 16);
                // The last segment's epilogue frees O after its outputs.
                mbar_wait(bar(kBarOFree), (nseg - 1) & 1, 18);
                arrive_item(ws, segs[nseg - 1]);
            }
        }
        __syncwarp();
    }
    else
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegAux));
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    if (warp == 16)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols));
    if constexpr (kUseInMerge)
    {
        uint32_t const empty[2] = {static_cast<uint32_t>(misc[4]), static_cast<uint32_t>(misc[5])};
        xl_merge<!kUseXlPrologue>(p, ws, segs, nseg, items, empty);
    }
#endif // MINIMAX_M3_OWN_T_ENABLED
}

// The union kernel (the main kernel's fused union replaces it when DEP_OWNT_FUSED_UNION takes the call): one warp per
// item (union_item). With PDL the launch overlaps the previous kernel's tail; griddepcontrol.wait orders the reads
// after it.
template <bool kBitmap>
__global__ void __launch_bounds__(128) own_t_union(Params const p, Ws const ws, int items)
{
#if MINIMAX_M3_OWN_T_ENABLED
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ int keys_s[4][kU];
    int const w = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const item = blockIdx.x * 4 + w;
    if (item >= items)
        return;
    if constexpr (kBitmap)
    {
        __shared__ uint32_t rows_s[4][kRows * kBitmapWords];
        __shared__ int pages_s[4][kBitmapBlocks];
        UnionLoads const ld = union_loads(p, item, lane);
        if (!union_item_bitmap_ws(p, ws, item, lane, ld, rows_s[w], pages_s[w]))
            union_item<false>(p, ws, item, lane, keys_s[w], nullptr, nullptr);
    }
    else
    {
        union_item<false>(p, ws, item, lane, keys_s[w], nullptr, nullptr);
    }
#endif // MINIMAX_M3_OWN_T_ENABLED
}

// DEP_OWNT_UEMIT: union_bitmap_emit's union of one item on a whole CTA of kT threads (kT a multiple of 32, at least
// kU): thread t < kU holds entry t (row t / kTopk, slot t % kTopk) -- id (or -1 for an entry LC2's selection drops) and
// page; thread t < 2 kBitmapWords then takes half a word of the rows' OR (blocks 16 t .. 16 t + 15) and writes its
// blocks at its exclusive prefix over the threads, i.e. in ascending block order: union_bitmap_emit's list, masks,
// pages, weights and count, bitwise. Every thread of the CTA calls it (block barriers). sums: kT / 32 ints of scratch.
// kStaged (DEP_OWNT_UPRE): the caller has zeroed the row bitmaps and staged the request's block-table row in page_map
// (page_map[b] = block b's page) behind a CTA barrier, so pg is not used; a block's page is the same block-table entry.
// kParts: the parts of a bitmap word one thread scans (2: half-words; 4: quarter-words, at most 8 blocks per thread, on
// a CTA of 4 kBitmapWords threads).
template <int kT, bool kStaged = false, int kParts = 2>
__device__ __forceinline__ void union_bitmap_emit_cta(
    Ws const& ws, int item, int id, int pg, uint32_t* rows, int* page_map, int* sums)
{
    static_assert(kT % 32 == 0 && kT >= kU && kT >= kParts * kBitmapWords, "one entry and one word part per thread");
    static_assert(kParts == 2 || kParts == 4, "half- or quarter-words");
    constexpr int kPartBits = 32 / kParts;
    int const t = static_cast<int>(threadIdx.x);
    if constexpr (!kStaged)
    {
        for (int w = t; w < kRows * kBitmapWords; w += kT)
            rows[w] = 0U;
        __syncthreads();
    }
    if (t < kU && id >= 0)
    {
        atomicOr(rows + (t / kTopk) * kBitmapWords + (id >> 5), 1U << (id & 31));
        // Every entry of a block stores the same page (one block table entry).
        if constexpr (!kStaged)
            page_map[id] = pg;
    }
    __syncthreads();
    int const w = t / kParts;
    int const shift = (t % kParts) * kPartBits;
    uint32_t u = 0U;
    if (t < kParts * kBitmapWords)
    {
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            u |= rows[rr * kBitmapWords + w];
        u = (u >> shift) & ((1U << kPartBits) - 1U);
    }
    int const cnt = __popc(u);
    int const lane = t & 31;
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int const y = __shfl_up_sync(0xffffffffU, incl, o);
        if (lane >= o)
            incl += y;
    }
    if (lane == 31)
        sums[t >> 5] = incl;
    __syncthreads();
    int base = 0;
    int total = 0;
#pragma unroll
    for (int k = 0; k < kT / 32; ++k)
    {
        base += k < (t >> 5) ? sums[k] : 0;
        total += sums[k];
    }
    int pos = base + incl - cnt;
    while (u != 0U)
    {
        int const bit = shift + __ffs(u) - 1;
        u &= u - 1U;
        int mask = 0;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            mask |= static_cast<int>((rows[rr * kBitmapWords + w] >> bit) & 1U) << rr;
        int const blk = w * 32 + bit;
        int const u_idx = item * kU + pos;
        ws.u_blk[u_idx] = blk;
        ws.u_page[u_idx] = page_map[blk];
        ws.u_mask[u_idx] = static_cast<uint8_t>(mask);
        ws.u_wpre[u_idx] = kWBlock * pos; // fixed block weights only (unionBitmap)
        ++pos;
    }
    if (t == 0)
    {
        ws.u_count[item] = total;
        ws.u_wt[item] = total > 0 ? total * kWBlock + kWSeg : 0;
        ws.u_arrive[item] = 0;
        ws.u_desc[item] = 0ULL;
        ws.u_readers[item] = 0;
    }
}

// DEP_OWNT_UBIG: requests of kBitmapBlocks + 1 .. kBigBlocks blocks (262,145 .. 1,048,576 tokens) take the row
// bitmaps too, instead of the 128-key sort on one warp. The bitmap rows are kBigWords words apart and live in the union
// kernel's page-map array (the big path stages no page map), so the kernel's shared memory stays the stock size.
constexpr int kBigBlocks = 8192;
constexpr int kBigWords = kBigBlocks / 32;
static_assert(kRows * kBigWords <= kBitmapBlocks, "the big row bitmaps fit the page-map array");
static_assert(kBigWords <= kRows * kBitmapWords, "the big path's word prefixes fit the row-bitmap array");

// DEP_OWNT_UBIG's emit, for a request of nb blocks (kBitmapBlocks < nb <= kBigBlocks): zeroes the request's words of
// the row bitmaps, sets each kept entry's bit (thread t < kU: id, or -1, and its page pg), counts the union blocks of
// each word (thread t takes words t * per .. t * per + per - 1) and scans the counts once: wpre[w] = the union position
// of word w's first block. Then every kept entry writes its block's union entry at position wpre[w] + the union blocks
// below it in its word: the block, the OR of the rows' bits as the row mask, its page and the fixed weight before it.
// The entries of one block write the same values. The list, masks, pages, weights and count are union_item<false>'s,
// bitwise (ascending blocks, fixed block weights). rows: kRows x kBigWords words; wpre: kBigWords ints; sums: kT / 32
// ints. u_blk / u_page / u_mask / u_wpre: the item's rows of the workspace lists. Returns the union's block count (the
// caller writes the item's count, weight and handshake). Every thread of the CTA calls it (block barriers). kZero:
// zero the request's bitmap words first (else the caller has, behind a CTA barrier).
template <int kT, bool kZero>
__device__ __forceinline__ int union_bitmap_emit_big(
    int* u_blk, int* u_page, uint8_t* u_mask, int* u_wpre, int nb, int id, int pg, uint32_t* rows, int* wpre, int* sums)
{
    static_assert(kT % 32 == 0 && kT >= kU, "one entry a thread");
    int const t = static_cast<int>(threadIdx.x);
    int const nw = (nb + 31) >> 5;
    if constexpr (kZero)
    {
#pragma unroll 1
        for (int rr = 0; rr < kRows; ++rr)
#pragma unroll 1
            for (int w = t; w < nw; w += kT)
                rows[rr * kBigWords + w] = 0U;
        __syncthreads();
    }
    if (t < kU && id >= 0)
        atomicOr(rows + (t / kTopk) * kBigWords + (id >> 5), 1U << (id & 31));
    __syncthreads();
    int const per = (nw + kT - 1) / kT;
    int const w0 = min(t * per, nw);
    int const w1 = min(w0 + per, nw);
    int cnt = 0;
#pragma unroll 1
    for (int w = w0; w < w1; ++w)
    {
        uint32_t u = 0U;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            u |= rows[rr * kBigWords + w];
        cnt += __popc(u);
    }
    int const lane = t & 31;
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int const y = __shfl_up_sync(0xffffffffU, incl, o);
        if (lane >= o)
            incl += y;
    }
    if (lane == 31)
        sums[t >> 5] = incl;
    __syncthreads();
    int base = 0;
    int total = 0;
#pragma unroll
    for (int k = 0; k < kT / 32; ++k)
    {
        base += k < (t >> 5) ? sums[k] : 0;
        total += sums[k];
    }
    int pos = base + incl - cnt;
#pragma unroll 1
    for (int w = w0; w < w1; ++w)
    {
        wpre[w] = pos;
        uint32_t u = 0U;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
            u |= rows[rr * kBigWords + w];
        pos += __popc(u);
    }
    __syncthreads();
    if (t < kU && id >= 0)
    {
        int const w = id >> 5;
        int const bit = id & 31;
        uint32_t u = 0U;
        int mask = 0;
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr)
        {
            uint32_t const x = rows[rr * kBigWords + w];
            u |= x;
            mask |= static_cast<int>((x >> bit) & 1U) << rr;
        }
        int const at = wpre[w] + __popc(u & ((1U << bit) - 1U));
        u_blk[at] = id;
        u_mask[at] = static_cast<uint8_t>(mask);
        u_page[at] = pg;
        u_wpre[at] = kWBlock * at; // fixed block weights only (unionBitmap)
    }
    return total;
}

// DEP_OWNT_UBIG's union of one item whose request has nb blocks (kBitmapBlocks < nb <= kBigBlocks), on the whole CTA,
// in the union kernel's arrays (the row bitmaps in page_map, the word prefixes in rows). kWait: called before the grid
// dependency wait, which it takes after zeroing the bitmap words (else called after it, the raw entries loaded).
// entry: thread t's top-k table entry address (t < kU), loaded after the wait (kWait), else raw: the loaded entry; bt
// the request's block-table row; u_* the item's rows of the workspace lists. Returns the union's block count (the
// caller writes the item's count, weight and handshake as union_item<false> does). Out of line, entered before the
// wait: the union kernel's common path keeps its instructions and their order (the kernel runs with a cold instruction
// cache at every call, so code placed in or ahead of the common path costs every call), and the big path's code is
// fetched in order from its start while the CTA waits. The pointers are the kernel's shared arrays, asserted so, so
// the accesses stay shared-memory instructions.
template <int kT, bool kWait>
__device__ __noinline__ int union_cta_big(int const* entry, int raw, int seq, int dql, int nb, int const* bt,
    int* u_blk, int* u_page, uint8_t* u_mask, int* u_wpre, uint32_t* rows, int* page_map, int* sums)
{
    __builtin_assume(__isShared(rows));
    __builtin_assume(__isShared(page_map));
    __builtin_assume(__isShared(sums));
    int const t = static_cast<int>(threadIdx.x);
    uint32_t* const big_rows = reinterpret_cast<uint32_t*>(page_map);
    if constexpr (kWait)
    {
        int const nw = (nb + 31) >> 5;
#pragma unroll 1
        for (int rr = 0; rr < kRows; ++rr)
#pragma unroll 1
            for (int w = t; w < nw; w += kT)
                big_rows[rr * kBigWords + w] = 0U;
        __syncthreads();
        asm volatile("griddepcontrol.wait;" ::: "memory");
        // A plain (coherent) load: the table is written by the previous kernel, and a read-only (non-coherent) load
        // may be scheduled above the wait in an out-of-line function.
        raw = t < kU ? *entry : -1;
    }
    int const r = t / kTopk;
    int const slot = t - r * kTopk;
    int const kv_len = max(seq - dql + r + 1, 0);
    int const real = min(kTopk, (kv_len + kPage - 1) / kPage);
    int const x = t < kU && slot < real ? raw : -1;
    int const id = x >= 0 && x < nb ? x : -1;
    int const pg = id >= 0 ? __ldg(bt + id) : 0;
    return union_bitmap_emit_big<kT, !kWait>(
        u_blk, u_page, u_mask, u_wpre, nb, id, pg, big_rows, reinterpret_cast<int*>(rows), sums);
}

// DEP_OWNT_UEMIT's union kernel: one CTA of kU threads per item (thread t loads entry t and its page), the item's union
// by union_bitmap_emit_cta (union_item's on warp 0 past kBitmapBlocks blocks). The outputs are own_t_union's, bitwise.
// kPrewait (DEP_OWNT_UPRE): what does not depend on the top-k table is done before the grid dependency wait -- the
// request's length, the zeroed row bitmaps and the request's block-table row staged in shared memory -- so after the
// wait the CTA loads only its table entries and takes each block's page from shared memory (the same block-table entry
// the one-load-per-entry form reads). Pre-wait read contract (as LC2's PREWAIT): seq_lens and the block table are
// complete before the kernel launched right ahead of this one starts: written before the graph runs or at the start of
// the step, or (the pad-row copy of the lengths) right ahead of a call the DEP decode hook then launches plainly
// (lc2_decode.py, DEP_LC2_PDL); the top-k table, written by the previous kernel, is read after the wait.
// kT: the CTA's threads (kU, or 2 kU with DEP_OWNT_UWIDE: quarter-words in the emit, threads past kU load no entry).
// kBig (DEP_OWNT_UBIG): an item whose request has kBitmapBlocks + 1 .. kBigBlocks blocks takes union_cta_big (out of
// line, called where the common path stages its block-table row, behind the common path in program order: the
// kernel's instructions are fetched cold at every call) instead of union_item's sort on warp 0. The shared memory is
// the stock kernel's.
template <bool kPrewait, int kT = kU, bool kBig = false>
__global__ void __launch_bounds__(kT) own_t_union_cta(Params const p, Ws const ws, int items)
{
#if MINIMAX_M3_OWN_T_ENABLED
    asm volatile("griddepcontrol.launch_dependents;");
    __shared__ uint32_t rows_s[kRows * kBitmapWords];
    __shared__ int pages_s[kBitmapBlocks];
    __shared__ int keys_s[kU];
    __shared__ int sums_s[kT / 32];
    int const item = static_cast<int>(blockIdx.x);
    int const t = static_cast<int>(threadIdx.x);
    int const req = item / p.num_kv_heads;
    int const kvh = item - req * p.num_kv_heads;
    int const r = t / kTopk;
    int const slot = t - r * kTopk;
    int seq = 0;
    if constexpr (kPrewait)
    {
        seq = __ldg(p.seq_lens + req);
        int const nb = (max(seq, 0) + kPage - 1) / kPage;
        if (nb <= kBitmapBlocks)
        {
            for (int w = t; w < kRows * kBitmapWords; w += kT)
                rows_s[w] = 0U;
            int const* const bt = p.block_table + req * p.bt_stride;
            for (int b = t; b < nb; b += kT)
                pages_s[b] = __ldg(bt + b);
        }
        else if (kBig && nb <= kBigBlocks)
        {
            int const u0 = item * kU;
            int const total = union_cta_big<kT, true>(p.topk + kvh * p.t_h + (req * p.dql + r) * p.t_tok + slot * p.t_k,
                0, seq, p.dql, nb, p.block_table + req * p.bt_stride, ws.u_blk + u0, ws.u_page + u0, ws.u_mask + u0,
                ws.u_wpre + u0, rows_s, pages_s, sums_s);
            if (t == 0)
            {
                ws.u_count[item] = total;
                ws.u_wt[item] = total > 0 ? total * kWBlock + kWSeg : 0;
                ws.u_arrive[item] = 0;
                ws.u_desc[item] = 0ULL;
                ws.u_readers[item] = 0;
            }
            return;
        }
        __syncthreads();
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int const raw = t < kU ? __ldg(p.topk + kvh * p.t_h + (req * p.dql + r) * p.t_tok + slot * p.t_k) : -1;
    if constexpr (!kPrewait)
        seq = __ldg(p.seq_lens + req);
    int const nb_max = (max(seq, 0) + kPage - 1) / kPage;
    if (nb_max > kBitmapBlocks)
    {
        if (kBig && !kPrewait && nb_max <= kBigBlocks)
        {
            int const u0 = item * kU;
            int const total
                = union_cta_big<kT, false>(nullptr, raw, seq, p.dql, nb_max, p.block_table + req * p.bt_stride,
                    ws.u_blk + u0, ws.u_page + u0, ws.u_mask + u0, ws.u_wpre + u0, rows_s, pages_s, sums_s);
            if (t == 0)
            {
                ws.u_count[item] = total;
                ws.u_wt[item] = total > 0 ? total * kWBlock + kWSeg : 0;
                ws.u_arrive[item] = 0;
                ws.u_desc[item] = 0ULL;
                ws.u_readers[item] = 0;
            }
        }
        else if (t < 32)
            union_item<false>(p, ws, item, t, keys_s, nullptr, nullptr);
    }
    else
    {
        int const kv_len = max(seq - p.dql + r + 1, 0);
        int const real = min(kTopk, (kv_len + kPage - 1) / kPage);
        int const x = t < kU && slot < real ? raw : -1;
        int const id = x >= 0 && x < nb_max ? x : -1;
        if constexpr (kPrewait)
        {
            union_bitmap_emit_cta<kT, true, kT / kBitmapWords>(ws, item, id, 0, rows_s, pages_s, sums_s);
        }
        else
        {
            int const pg = id >= 0 ? __ldg(p.block_table + req * p.bt_stride + id) : 0;
            union_bitmap_emit_cta<kT, false, kT / kBitmapWords>(ws, item, id, pg, rows_s, pages_s, sums_s);
        }
    }
#endif // MINIMAX_M3_OWN_T_ENABLED
}

// DEP_OWNT_MREL: the item's range d is published; spins until its CTAs' arrivals reach the range's CTA count (no wait
// for an item without blocks). A wait past ~1 s means a lost arrival: it traps.
__device__ __forceinline__ void wait_arrivals(Ws const& ws, int item, unsigned long long d)
{
    if (static_cast<uint32_t>(d) == kDescEmpty)
        return;
    int const n = static_cast<int>(d >> 32) - static_cast<int>(static_cast<uint32_t>(d)) + 1;
    for (int spin = 0; ld_acquire_s32(ws.u_arrive + item) < n; ++spin)
    {
        if (spin == (1 << 23))
        {
            printf("OWNT_MERGE_WAIT item %d\n", item);
            __trap();
        }
        __nanosleep(128);
    }
}

// cvt.rn.satfinite to E4M3 of a non-negative float: its byte, and its value as a float.
__device__ __forceinline__ float e4m3_rn(float y, uint32_t& byte)
{
    uint16_t q2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q2) : "f"(0.F), "f"(y));
    byte = q2 & 0xFFU;
    uint32_t const h2 = e4m3x2_to_f16x2(static_cast<uint16_t>(byte));
    return __low2float(*reinterpret_cast<__half2 const*>(&h2));
}

// 8 floats -> 8 E2M1 codes (round to nearest even, saturating), value 2 i in the low nibble of byte i.
__device__ __forceinline__ uint32_t e2m1x8(float const* v)
{
    uint32_t out;
    asm("{\n .reg .b8 b0, b1, b2, b3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        " mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(out)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return out;
}

// One NVFP4 term of a 16-value block of x: the scale s = e4m3(amax / (6 g)) (its byte to sf), the codes of x (1 / (s
// g)) (two words; 1 / (s g) correctly rounded, then each product), and x minus the term's values in place.
__device__ __forceinline__ void q4_term(float (&x)[16], float g, uint32_t& sf, uint32_t (&codes)[2])
{
    float amax = 0.F;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        amax = fmaxf(amax, fabsf(x[i]));
    float const s = e4m3_rn(__fdiv_rn(amax, 6.F * g), sf);
    float const d = s * g;
    float const inv = d > 0.F ? __frcp_rn(d) : 0.F;
    float y[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        y[i] = __fmul_rn(x[i], inv);
    codes[0] = e2m1x8(y);
    codes[1] = e2m1x8(y + 8);
    // The codes' values (exact in FP16), times d: x minus them is exact in fp32.
    uint32_t o[8];
    dq8(codes[0], 0x3C003C00U, o);
    dq8(codes[1], 0x3C003C00U, o + 4);
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float2 const c = __half22float2(*reinterpret_cast<__half2 const*>(&o[i]));
        x[2 * i] -= c.x * d;
        x[2 * i + 1] -= c.y * d;
    }
}

// Split items: O = sum_c w_c O_c / sum_c w_c l_c, w_c = 2^(m_c - max m), over the CTAs that covered the item (CTAs
// whose row had no key are skipped); items without blocks are zero-filled; items one CTA covered were written by it.
// A CTA takes 32 queries (lane) x 8 dim quads (warp), so the partials ([segment][dim / 4][query][4]) load coalesced;
// every partial's loads are issued before any is used. The BF16 result goes out through smem: thread i writes query
// i / 8's quad i % 8, so a query's 32 dims (one MXFP8 group) are 8 adjacent lanes. With MXFP8 the merge also writes the
// MXFP8 copy of every row, reading back the rows a single CTA wrote, so the main kernel has no MXFP8 code.
// A partial's 4 dims at quad index e of the [segment][dim / 4][query] array: FP32, or BF16 with kP16 (DEP_OWNT_P16).
template <bool kP16>
__device__ __forceinline__ float4 part_o_load(Ws const& ws, int64_t e)
{
    if constexpr (kP16)
    {
        uint2 const w = __ldcg(reinterpret_cast<uint2 const*>(ws.part_o) + e);
        return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xFFFF0000U), __uint_as_float(w.y << 16),
            __uint_as_float(w.y & 0xFFFF0000U));
    }
    else
    {
        return __ldcg(reinterpret_cast<float4 const*>(ws.part_o) + e);
    }
}

template <bool MXFP8, bool kRel, bool kP16>
__global__ void __launch_bounds__(256) own_t_merge(Params const p, Ws const ws, int items, int grid)
{
#if MINIMAX_M3_OWN_T_ENABLED
    __shared__ uint2 stage[32][9]; // [query][dim quad], padded against bank conflicts
    __shared__ unsigned long long desc_s;
    int const item = blockIdx.x;
    int const req = item / p.num_kv_heads;
    int const kvh = item - req * p.num_kv_heads;
    int const qg = (blockIdx.y & 3) * 32;
    int const quad0 = (blockIdx.y >> 2) * 8;
    // The output side of this thread.
    int const qo = qg + (threadIdx.x >> 3);
    int const oquad = quad0 + (threadIdx.x & 7);
    int const tok = req * p.dql + (qo >> 4);
    int const head = kvh * kHeads + (qo & 15);
    __nv_bfloat16* const dst = p.out + tok * p.out_stride + head * kDim + oquad * 4;
    // The item's CTA range, published by its last CTA (by CTA 0 for an item without blocks); with kRel by its first
    // CTA, and the item is complete once its arrivals reach the range's CTA count.
    [[maybe_unused]] float const vgs_early = kRel ? __ldg(p.vgs) : 0.F;
    if (threadIdx.x == 0)
    {
        desc_s = wait_desc(ws.u_desc + item);
        if constexpr (kRel)
            wait_arrivals(ws, item, desc_s);
    }
    __syncthreads();
    // The item's last reader leaves its range, arrivals and readers unset for the next call. The count is taken now
    // and checked on the way out, so its round trip overlaps the merge.
    int const reader = threadIdx.x == 0 ? atomicAdd(ws.u_readers + item, 1) : -1;
    auto const release = [&]()
    {
        if (reader == static_cast<int>(gridDim.y) - 1)
        {
            ws.u_readers[item] = 0;
            ws.u_arrive[item] = 0;
            ws.u_desc[item] = 0ULL;
        }
    };
    unsigned long long const d = desc_s;
    if (static_cast<uint32_t>(d) == kDescEmpty)
    {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0U, 0U);
        if constexpr (MXFP8)
        {
            mxfp8_quad(p, tok, head, oquad, make_uint2(0U, 0U));
        }
        release();
        return;
    }
    long long const cf = static_cast<int>(static_cast<uint32_t>(d));
    long long const cl = static_cast<int>(d >> 32);
    if (cl == cf)
    {
        // The one CTA that covered the item wrote its rows before it published the range.
        if constexpr (MXFP8)
        {
            mxfp8_quad(p, tok, head, oquad, __ldcg(reinterpret_cast<uint2 const*>(dst)));
        }
        release();
        return;
    }
    // The load side: query q, dims 4 quad .. 4 quad + 3.
    int const lane = threadIdx.x & 31;
    int const wq = threadIdx.x >> 5;
    int const q = qg + lane;
    int const quad = quad0 + wq;
    constexpr int kB = 8;
    float mmax = kNegInf;
    float den = 0.F;
    float4 acc = make_float4(0.F, 0.F, 0.F, 0.F);
    for (long long c0 = cf; c0 <= cl; c0 += kB)
    {
        float m[kB];
        float l[kB];
        float4 o[kB];
#pragma unroll
        for (int i = 0; i < kB; ++i)
        {
            bool const in = c0 + i <= cl;
            int64_t const sid = c0 + i + item;
            m[i] = in ? __ldcg(ws.part_m + sid * kQ + q) : kNegInf;
            l[i] = in ? __ldcg(ws.part_l + sid * kQ + q) : 0.F;
            o[i] = in ? part_o_load<kP16>(ws, (sid * (kDim / 4) + quad) * kQ + q) : make_float4(0.F, 0.F, 0.F, 0.F);
        }
        float mb = mmax;
#pragma unroll
        for (int i = 0; i < kB; ++i)
            mb = fmaxf(mb, m[i]);
        float const rs = (mmax == kNegInf) ? 0.F : ex2(mmax - mb);
        den *= rs;
        acc.x *= rs;
        acc.y *= rs;
        acc.z *= rs;
        acc.w *= rs;
#pragma unroll
        for (int i = 0; i < kB; ++i)
        {
            if (m[i] == kNegInf)
                continue;
            float const wgt = ex2(m[i] - mb);
            den += wgt * l[i];
            acc.x += wgt * o[i].x;
            acc.y += wgt * o[i].y;
            acc.z += wgt * o[i].z;
            acc.w += wgt * o[i].w;
        }
        mmax = mb;
    }
    float const f = den > 0.F ? (kRel ? vgs_early : __ldg(p.vgs)) / den : 0.F;
    stage[lane][wq] = make_uint2(pack_bf16(acc.x * f, acc.y * f), pack_bf16(acc.z * f, acc.w * f));
    __syncthreads();
    uint2 const packed = stage[threadIdx.x >> 3][threadIdx.x & 7];
    *reinterpret_cast<uint2*>(dst) = packed;
    if constexpr (MXFP8)
    {
        mxfp8_quad(p, tok, head, oquad, packed);
    }
    release();
#endif // MINIMAX_M3_OWN_T_ENABLED
}

// own_t_merge for launches whose items span more than 8 CTAs on average: both 8-CTA batches' partials load before
// they are combined in own_t_merge's order, so the result is own_t_merge's.
template <bool MXFP8, bool kRel, bool kP16>
__global__ void __launch_bounds__(256, 2) own_t_merge_wide(Params const p, Ws const ws, int items, int grid)
{
#if MINIMAX_M3_OWN_T_ENABLED
    __shared__ uint2 stage[32][9]; // [query][dim quad], padded against bank conflicts
    __shared__ unsigned long long desc_s;
    int const item = blockIdx.x;
    int const req = item / p.num_kv_heads;
    int const kvh = item - req * p.num_kv_heads;
    int const qg = (blockIdx.y & 3) * 32;
    int const quad0 = (blockIdx.y >> 2) * 8;
    // The output side of this thread.
    int const qo = qg + (threadIdx.x >> 3);
    int const oquad = quad0 + (threadIdx.x & 7);
    int const tok = req * p.dql + (qo >> 4);
    int const head = kvh * kHeads + (qo & 15);
    __nv_bfloat16* const dst = p.out + tok * p.out_stride + head * kDim + oquad * 4;
    // The item's CTA range, published by its last CTA (by CTA 0 for an item without blocks); with kRel by its first
    // CTA, and the item is complete once its arrivals reach the range's CTA count.
    [[maybe_unused]] float const vgs_early = kRel ? __ldg(p.vgs) : 0.F;
    if (threadIdx.x == 0)
    {
        desc_s = wait_desc(ws.u_desc + item);
        if constexpr (kRel)
            wait_arrivals(ws, item, desc_s);
    }
    __syncthreads();
    // The item's last reader leaves its range, arrivals and readers unset for the next call. The count is taken now
    // and checked on the way out, so its round trip overlaps the merge.
    int const reader = threadIdx.x == 0 ? atomicAdd(ws.u_readers + item, 1) : -1;
    auto const release = [&]()
    {
        if (reader == static_cast<int>(gridDim.y) - 1)
        {
            ws.u_readers[item] = 0;
            ws.u_arrive[item] = 0;
            ws.u_desc[item] = 0ULL;
        }
    };
    unsigned long long const d = desc_s;
    if (static_cast<uint32_t>(d) == kDescEmpty)
    {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0U, 0U);
        if constexpr (MXFP8)
        {
            mxfp8_quad(p, tok, head, oquad, make_uint2(0U, 0U));
        }
        release();
        return;
    }
    int const cf = static_cast<int>(static_cast<uint32_t>(d));
    int const cl = static_cast<int>(d >> 32);
    if (cl == cf)
    {
        // The one CTA that covered the item wrote its rows before it published the range.
        if constexpr (MXFP8)
        {
            mxfp8_quad(p, tok, head, oquad, __ldcg(reinterpret_cast<uint2 const*>(dst)));
        }
        release();
        return;
    }
    // The load side: query q, dims 4 quad .. 4 quad + 3.
    int const lane = threadIdx.x & 31;
    int const wq = threadIdx.x >> 5;
    int const q = qg + lane;
    int const quad = quad0 + wq;
    constexpr int kB = 8;
    constexpr int kLoad = 2 * kB;
    float mmax = kNegInf;
    float den = 0.F;
    float4 acc = make_float4(0.F, 0.F, 0.F, 0.F);
    for (int c0 = cf; c0 <= cl; c0 += kLoad)
    {
        float m[kLoad];
        float l[kLoad];
        float4 o[kLoad];
#pragma unroll
        for (int i = 0; i < kLoad; ++i)
        {
            bool const in = c0 + i <= cl;
            // A slot past the item's last CTA reads that CTA's partials (in bounds) and is not used.
            int64_t const sid = static_cast<int64_t>(in ? c0 + i : cl) + item;
            m[i] = in ? __ldcg(ws.part_m + sid * kQ + q) : kNegInf;
            l[i] = in ? __ldcg(ws.part_l + sid * kQ + q) : 0.F;
            o[i] = in ? part_o_load<kP16>(ws, (sid * (kDim / 4) + quad) * kQ + q) : make_float4(0.F, 0.F, 0.F, 0.F);
        }
#pragma unroll
        for (int hb = 0; hb < kLoad / kB; ++hb)
        {
            if (c0 + hb * kB > cl)
                break;
            float mb = mmax;
#pragma unroll
            for (int i = hb * kB; i < hb * kB + kB; ++i)
                mb = fmaxf(mb, m[i]);
            float const rs = (mmax == kNegInf) ? 0.F : ex2(mmax - mb);
            den *= rs;
            acc.x *= rs;
            acc.y *= rs;
            acc.z *= rs;
            acc.w *= rs;
#pragma unroll
            for (int i = hb * kB; i < hb * kB + kB; ++i)
            {
                if (m[i] == kNegInf)
                    continue;
                float const wgt = ex2(m[i] - mb);
                den += wgt * l[i];
                acc.x += wgt * o[i].x;
                acc.y += wgt * o[i].y;
                acc.z += wgt * o[i].z;
                acc.w += wgt * o[i].w;
            }
            mmax = mb;
        }
    }
    float const f = den > 0.F ? (kRel ? vgs_early : __ldg(p.vgs)) / den : 0.F;
    stage[lane][wq] = make_uint2(pack_bf16(acc.x * f, acc.y * f), pack_bf16(acc.z * f, acc.w * f));
    __syncthreads();
    uint2 const packed = stage[threadIdx.x >> 3][threadIdx.x & 7];
    *reinterpret_cast<uint2*>(dst) = packed;
    if constexpr (MXFP8)
    {
        mxfp8_quad(p, tok, head, oquad, packed);
    }
    release();
#endif // MINIMAX_M3_OWN_T_ENABLED
}

// DEP_OWNT_MSTAGE's staging in a merge CTA's dynamic shared memory, per CTA of the item (its place in the item's range,
// the first kStageCap places): the thread's partial-O quad ([place][thread], 4096 bytes a place), then m and l of the
// 32 queries ([place][query] float2).
constexpr int kStageCap = 24;
constexpr int kStageOBytes = 256 * 16;
constexpr int kStageBytes = kStageCap * (kStageOBytes + 32 * 8);
// The dynamic shared memory that keeps a merge CTA alone on its SM (more than half an SM's).
constexpr int kStageAloneBytes = 116 * 1024;
static_assert(kStageBytes <= kStageAloneBytes, "the staging fits the alone request");

__device__ __forceinline__ void cp_async16(uint32_t dst, void const* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}

// DEP_OWNT_MSTAGE (FP32 partials, the DEP_OWNT_MREL handshake): own_t_merge_wide's grid, waits, output and handshake
// reset; an item of at most kStageCap CTAs loads all of its partials in one round: every thread copies its partial-O
// quad of each CTA into shared memory (cp.async) and m / l of each CTA are loaded once (warp w takes CTAs w, w + 8,
// ...), not by every warp; then own_t_merge's arithmetic over 8-CTA batches from cf, from shared memory. The rows and
// their MXFP8 copy are own_t_merge's. Wider items take own_t_merge_wide's loads.
// kTrigger (DEP_OWNT_MTRIG): the merge lets its programmatic dependent launch at the merge's start (the dependent's
// grid-dependency wait still waits for the whole merge grid and its memory), so the next kernel (the o_proj GEMM)
// launches and runs its pre-wait prologue during the merge instead of after the merge's last CTA exits.
template <bool MXFP8, bool kTrigger>
__global__ void __launch_bounds__(256, 2) own_t_merge_stage(Params const p, Ws const ws, int items, int grid)
{
#if MINIMAX_M3_OWN_T_ENABLED
    if constexpr (kTrigger)
        asm volatile("griddepcontrol.launch_dependents;");
    extern __shared__ __align__(16) uint8_t stage_s[]; // [kStageCap][256] quads | [kStageCap][32] (m, l)
    __shared__ uint2 stage[32][9];                     // [query][dim quad], padded against bank conflicts
    __shared__ unsigned long long desc_s;
    int const item = blockIdx.x;
    int const req = item / p.num_kv_heads;
    int const kvh = item - req * p.num_kv_heads;
    int const qg = (blockIdx.y & 3) * 32;
    int const quad0 = (blockIdx.y >> 2) * 8;
    // The output side of this thread.
    int const qo = qg + (threadIdx.x >> 3);
    int const oquad = quad0 + (threadIdx.x & 7);
    int const tok = req * p.dql + (qo >> 4);
    int const head = kvh * kHeads + (qo & 15);
    __nv_bfloat16* const dst = p.out + tok * p.out_stride + head * kDim + oquad * 4;
    // The item's CTA range, published by its first CTA; the item is complete once its arrivals reach the range's CTA
    // count (DEP_OWNT_MREL).
    float const vgs_early = __ldg(p.vgs);
    if (threadIdx.x == 0)
    {
        desc_s = wait_desc(ws.u_desc + item);
        wait_arrivals(ws, item, desc_s);
    }
    __syncthreads();
    // The item's last reader leaves its range, arrivals and readers unset for the next call. The count is taken now
    // and checked on the way out, so its round trip overlaps the merge.
    int const reader = threadIdx.x == 0 ? atomicAdd(ws.u_readers + item, 1) : -1;
    auto const release = [&]()
    {
        if (reader == static_cast<int>(gridDim.y) - 1)
        {
            ws.u_readers[item] = 0;
            ws.u_arrive[item] = 0;
            ws.u_desc[item] = 0ULL;
        }
    };
    unsigned long long const d = desc_s;
    if (static_cast<uint32_t>(d) == kDescEmpty)
    {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0U, 0U);
        if constexpr (MXFP8)
        {
            mxfp8_quad(p, tok, head, oquad, make_uint2(0U, 0U));
        }
        release();
        return;
    }
    int const cf = static_cast<int>(static_cast<uint32_t>(d));
    int const cl = static_cast<int>(d >> 32);
    if (cl == cf)
    {
        // The one CTA that covered the item wrote its rows before it published the range.
        if constexpr (MXFP8)
        {
            mxfp8_quad(p, tok, head, oquad, __ldcg(reinterpret_cast<uint2 const*>(dst)));
        }
        release();
        return;
    }
    // The load side: query q, dims 4 quad .. 4 quad + 3.
    int const lane = threadIdx.x & 31;
    int const wq = threadIdx.x >> 5;
    int const q = qg + lane;
    int const quad = quad0 + wq;
    int const n = cl - cf + 1;
    constexpr int kB = 8;
    float mmax = kNegInf;
    float den = 0.F;
    float4 acc = make_float4(0.F, 0.F, 0.F, 0.F);
    if (n <= kStageCap)
    {
        uint32_t const so = smem_u32(stage_s) + 16U * threadIdx.x;
        float2* const ml = reinterpret_cast<float2*>(stage_s + kStageCap * kStageOBytes);
#pragma unroll
        for (int i = 0; i < kStageCap; ++i)
        {
            if (i < n)
            {
                int64_t const sid = static_cast<int64_t>(cf) + i + item;
                cp_async16(so + static_cast<uint32_t>(i) * kStageOBytes,
                    reinterpret_cast<float4 const*>(ws.part_o) + (sid * (kDim / 4) + quad) * kQ + q);
            }
        }
        for (int i = wq; i < n; i += 8)
        {
            int64_t const sid = static_cast<int64_t>(cf) + i + item;
            ml[i * 32 + lane] = make_float2(__ldcg(ws.part_m + sid * kQ + q), __ldcg(ws.part_l + sid * kQ + q));
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kStageCap / kB; ++b)
        {
            if (b * kB >= n)
                break;
            float m[kB];
            float l[kB];
            float4 o[kB];
#pragma unroll
            for (int j = 0; j < kB; ++j)
            {
                int const i = b * kB + j;
                bool const in = i < n;
                float2 const v = in ? ml[i * 32 + lane] : make_float2(kNegInf, 0.F);
                m[j] = v.x;
                l[j] = v.y;
                o[j] = in ? *reinterpret_cast<float4 const*>(stage_s + i * kStageOBytes + 16 * threadIdx.x)
                          : make_float4(0.F, 0.F, 0.F, 0.F);
            }
            float mb = mmax;
#pragma unroll
            for (int j = 0; j < kB; ++j)
                mb = fmaxf(mb, m[j]);
            float const rs = (mmax == kNegInf) ? 0.F : ex2(mmax - mb);
            den *= rs;
            acc.x *= rs;
            acc.y *= rs;
            acc.z *= rs;
            acc.w *= rs;
#pragma unroll
            for (int j = 0; j < kB; ++j)
            {
                if (m[j] == kNegInf)
                    continue;
                float const wgt = ex2(m[j] - mb);
                den += wgt * l[j];
                acc.x += wgt * o[j].x;
                acc.y += wgt * o[j].y;
                acc.z += wgt * o[j].z;
                acc.w += wgt * o[j].w;
            }
            mmax = mb;
        }
    }
    else
    {
        // own_t_merge_wide's loads and arithmetic.
        constexpr int kLoad = 2 * kB;
        for (int c0 = cf; c0 <= cl; c0 += kLoad)
        {
            float m[kLoad];
            float l[kLoad];
            float4 o[kLoad];
#pragma unroll
            for (int i = 0; i < kLoad; ++i)
            {
                bool const in = c0 + i <= cl;
                int64_t const sid = static_cast<int64_t>(in ? c0 + i : cl) + item;
                m[i] = in ? __ldcg(ws.part_m + sid * kQ + q) : kNegInf;
                l[i] = in ? __ldcg(ws.part_l + sid * kQ + q) : 0.F;
                o[i]
                    = in ? part_o_load<false>(ws, (sid * (kDim / 4) + quad) * kQ + q) : make_float4(0.F, 0.F, 0.F, 0.F);
            }
#pragma unroll
            for (int hb = 0; hb < kLoad / kB; ++hb)
            {
                if (c0 + hb * kB > cl)
                    break;
                float mb = mmax;
#pragma unroll
                for (int i = hb * kB; i < hb * kB + kB; ++i)
                    mb = fmaxf(mb, m[i]);
                float const rs = (mmax == kNegInf) ? 0.F : ex2(mmax - mb);
                den *= rs;
                acc.x *= rs;
                acc.y *= rs;
                acc.z *= rs;
                acc.w *= rs;
#pragma unroll
                for (int i = hb * kB; i < hb * kB + kB; ++i)
                {
                    if (m[i] == kNegInf)
                        continue;
                    float const wgt = ex2(m[i] - mb);
                    den += wgt * l[i];
                    acc.x += wgt * o[i].x;
                    acc.y += wgt * o[i].y;
                    acc.z += wgt * o[i].z;
                    acc.w += wgt * o[i].w;
                }
                mmax = mb;
            }
        }
    }
    float const f = den > 0.F ? vgs_early / den : 0.F;
    stage[lane][wq] = make_uint2(pack_bf16(acc.x * f, acc.y * f), pack_bf16(acc.z * f, acc.w * f));
    __syncthreads();
    uint2 const packed = stage[threadIdx.x >> 3][threadIdx.x & 7];
    *reinterpret_cast<uint2*>(dst) = packed;
    if constexpr (MXFP8)
    {
        mxfp8_quad(p, tok, head, oquad, packed);
    }
    release();
#endif // MINIMAX_M3_OWN_T_ENABLED
}

// DEP_OWNT_FASTPLAN: the main kernel's plan derives the union's block weights (kFastPlan) when they are fixed
// (kFixedBlockWeights) and the caller allows it; otherwise (the kill switch, or weights that are not fixed) they are
// loaded. Both give the same split, bitwise.
bool fastPlan(bool allowed)
{
    return kFixedBlockWeights && allowed;
}

// The fused union (the main kernel computes the union itself, no union kernel) is not taken: the served shapes measured
// slower with it. kFusedUnionMaxItems bounds the instance the kernel table still carries.
constexpr int kFusedUnionMaxItems = 2 * 32768 / (kU * static_cast<int>(sizeof(int)));
static_assert(kFusedUnionMaxItems * static_cast<int>(sizeof(int)) <= 2 * kQ * 8, "the fused union's counts fit");
static_assert(kWarps * kU * static_cast<int>(sizeof(int)) <= kQ * kDim * 2, "the fused union's scratch fits");
static_assert(kWarps * kRows * kBitmapWords * 4 <= 2 * 32768, "the fused union's row bitmaps fit the K tiles");

constexpr bool fusedUnion()
{
    return false;
}

// The XL prologue / merge modes are not taken (stock: union kernel, main kernel, merge kernel): on the DEP8 shapes they
// were slower or within noise of stock.
constexpr int xlMode()
{
    return 0;
}

// The union kernel builds each item's union from row bitmaps instead of sorting its 128 keys (the same list, masks,
// pages and weights, bitwise; requests past kBitmapBlocks blocks take the sort; union kernel 2.9 -> 1.4 us at 64 / 80
// rows per rank), with a whole CTA per item (bitwise one warp's), that CTA staging the request's length, its zeroed row
// bitmaps and its block-table row before the grid dependency wait (own_t_union_cta<true>), on 2 kU threads, and from
// row bitmaps up to kBigBlocks blocks too (union_cta_big). Every form gives the same outputs, bitwise.
constexpr bool unionBitmap()
{
    return kFixedBlockWeights;
}

constexpr bool unionCtaEmit()
{
    return true;
}

constexpr bool unionPrewait()
{
    return true;
}

constexpr bool unionWide()
{
    return true;
}

constexpr bool unionBig()
{
    return true;
}

// The stock plan's levers kLvSpec / kLvWarm / kLvRel are main-kernel instances (kLvRel with its merge kernel instance)
// with the same plan and the same arithmetic in the same order, so the same outputs, bitwise. kLvP16 (BF16 split
// partials, not bitwise; calls of at least kP16MinItems items only) when the caller asks for it. kLvQ4 (the query as
// two NVFP4 terms for an NVFP4 QK) is not taken.
int mainLevers(bool bf16Partials)
{
    return kLvSpec | kLvWarm | kLvRel | (bf16Partials ? kLvP16 : 0);
}

// Calls of kStageMinItems .. kStageMaxItems items with kLvRel and FP32 partials merge with own_t_merge_stage (one load
// round, m / l once per CTA, alone on its SM when the grid fits the SMs), the same rows and MXFP8 copy, bitwise. When
// its merge CTAs are alone on their SMs, that merge triggers its programmatic dependent at its start (the kernel after
// the merge takes the merge's outputs only after its grid-dependency wait, the PDL contract); with two merge CTAs a SM
// the early dependent could share their SMs, so the trigger stays at the merge's exit there.
constexpr int kStageMinItems = 12;
constexpr int kStageMaxItems = 24;

constexpr bool mergeStage()
{
    return true;
}

constexpr bool mergeTrigger()
{
    return true;
}

// The main kernel's instances: [loading plan / fast plan][plan chunks]. Without fixed block weights the fast entries
// are the loading instances.
using MainKernel = void (*)(Params, Ws, int);
MainKernel const kMainKernels[2][2]
    = {{own_t_main<kSmallPlanPer, false, false>, own_t_main<kMaxItems / 32, false, false>},
        {own_t_main<kSmallPlanPer, kFixedBlockWeights, false>, own_t_main<kMaxItems / 32, kFixedBlockWeights, false>}};
static_assert(!fusedUnion() && xlMode() == 0, "only the loading and fast-plan instances are built");

// The stock fast plan with the levers mainLevers() takes (both plan levers and kLvRel, with or without kLvP16), by
// plan chunks (kLv 0, the stock kernel, without fixed block weights,
// where no lever applies).
constexpr int kLvPlan = kLvSpec | kLvWarm;
constexpr int kNumLeverSets = 2;
constexpr int kLeverSets[kNumLeverSets] = {kLvPlan | kLvRel, kLvPlan | kLvRel | kLvP16};

constexpr int leverSet(int i)
{
    return kFixedBlockWeights ? kLeverSets[i] : 0;
}

template <int... I>
constexpr auto leverMainKernelTable(std::integer_sequence<int, I...>)
{
    return std::array<std::array<MainKernel, 2>, sizeof...(I)>{
        std::array<MainKernel, 2>{own_t_main<kSmallPlanPer, kFixedBlockWeights, false, 0, 0, leverSet(I)>,
            own_t_main<kMaxItems / 32, kFixedBlockWeights, false, 0, 0, leverSet(I)>}...};
}

std::array<std::array<MainKernel, 2>, kNumLeverSets> const kLeverMainKernels
    = leverMainKernelTable(std::make_integer_sequence<int, kNumLeverSets>{});

// The instance of a non-empty lever set (nullptr: not a set the table carries).
MainKernel leverMainKernel(int levers, int items)
{
    for (int i = 0; i < kNumLeverSets; ++i)
    {
        if (kLeverSets[i] == levers)
        {
            return kLeverMainKernels[i][items <= kSmallPlanPer * 32 ? 0 : 1];
        }
    }
    return nullptr;
}

// The merge instances by [wide][MXFP8][kRel][kP16]: own_t_merge_wide when an item spans more than 8 CTAs on average.
using MergeKernel = void (*)(Params, Ws, int, int);
// [kTrigger (DEP_OWNT_MTRIG)][MXFP8]
MergeKernel const kStageMergeKernels[2][2] = {{own_t_merge_stage<false, false>, own_t_merge_stage<true, false>},
    {own_t_merge_stage<false, true>, own_t_merge_stage<true, true>}};
MergeKernel const kMergeKernels[2][2][2][2]
    = {{{{own_t_merge<false, false, false>, own_t_merge<false, false, true>},
            {own_t_merge<false, true, false>, own_t_merge<false, true, true>}},
           {{own_t_merge<true, false, false>, own_t_merge<true, false, true>},
               {own_t_merge<true, true, false>, own_t_merge<true, true, true>}}},
        {{{own_t_merge_wide<false, false, false>, own_t_merge_wide<false, false, true>},
             {own_t_merge_wide<false, true, false>, own_t_merge_wide<false, true, true>}},
            {{own_t_merge_wide<true, false, false>, own_t_merge_wide<true, false, true>},
                {own_t_merge_wide<true, true, false>, own_t_merge_wide<true, true, true>}}}};

// A call's main-kernel route: fused (the fused union), xlmode (an XL prologue / merge), leverable (the stock fast plan,
// which the levers take) and its lever set (0: the stock kernel).
struct MainRoute
{
    bool fused;
    int xlmode;
    bool leverable;
    int levers;
};

MainRoute mainRoute(int items, bool allowFastPlan, bool bf16Partials)
{
    MainRoute r{};
    r.fused = fastPlan(allowFastPlan) && fusedUnion() && kFixedBlockWeights && items <= kFusedUnionMaxItems;
    int const mode = r.fused ? 0 : xlMode();
    r.xlmode
        = (mode >= 1 && mode <= 3 && items <= kXlMaxItems) || (mode >= 4 && items <= kSmallPlanPer * 32) ? mode : 0;
    r.leverable = r.xlmode == 0 && !r.fused && fastPlan(allowFastPlan) && kFixedBlockWeights;
    r.levers = r.leverable ? mainLevers(bf16Partials) : 0;
    // BF16 partials pay from 32 (request, KV head) items (64 rows at 4 KV heads) up, not below.
    if (items < kP16MinItems)
    {
        r.levers &= ~kLvP16;
    }
    return r;
}

} // namespace

size_t minimaxM3Sm107SparseDecodeOwnTWorkspaceBytes(int32_t numItems, int32_t grid)
{
    size_t total = 0;
    carve(nullptr, numItems, grid, &total);
    return total;
}

cudaError_t minimaxM3Sm107SparseDecodeOwnTConfigure()
{
    std::vector<MainKernel> kernels = {kMainKernels[0][0], kMainKernels[0][1], kMainKernels[1][0], kMainKernels[1][1]};
    for (auto const& pair : kLeverMainKernels)
    {
        kernels.push_back(pair[0]);
        kernels.push_back(pair[1]);
    }
    for (auto const& row : kStageMergeKernels)
    {
        for (MergeKernel const kernel : row)
        {
            cudaError_t const err = cudaFuncSetAttribute(
                reinterpret_cast<void const*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, kStageAloneBytes);
            if (err != cudaSuccess)
            {
                return err;
            }
        }
    }
    for (MainKernel const kernel : kernels)
    {
        void const* const fn = reinterpret_cast<void const*>(kernel);
        cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
        if (err != cudaSuccess)
        {
            return err;
        }
        cudaFuncAttributes attrs{};
        err = cudaFuncGetAttributes(&attrs, fn);
        if (err != cudaSuccess)
        {
            return err;
        }
        if (attrs.numRegs != kRegLaunch)
        {
            return cudaErrorInvalidDeviceFunction;
        }
    }
    return cudaSuccess;
}

cudaError_t invokeMinimaxM3Sm107SparseDecodeOwnT(MinimaxM3Sm107SparseDecodeOwnTParams const& params, void* workspace,
    size_t workspaceBytes, int32_t grid, bool usePdl, cudaStream_t stream, bool allowFastPlan, bool bf16Partials,
    cudaEvent_t join)
{
    int const items = params.num_requests * params.num_kv_heads;
    if (items <= 0 || items > kMaxItems || params.dql != kRows || grid <= 0)
    {
        return cudaErrorInvalidValue;
    }
    bool const mxfp8 = params.q8 != nullptr;
    if (mxfp8 && (params.sf == nullptr || params.num_sf_k_tiles * 128 < params.num_kv_heads * kHeads * kDim))
    {
        return cudaErrorInvalidValue;
    }
    size_t need = 0;
    Ws const ws = carve(workspace, items, grid, &need);
    if (workspace == nullptr || workspaceBytes < need)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((items + 3) / 4);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = usePdl ? attr : nullptr;
    cfg.numAttrs = usePdl ? 1 : 0;
    MainRoute const route = mainRoute(items, allowFastPlan, bf16Partials);
    bool const fused = route.fused;
    int const xlmode = route.xlmode;
    bool const xl = xlmode >= 1 && xlmode <= 3;
    bool const xlm = xlmode >= 2 && xlmode <= 5;
    cudaError_t err = cudaSuccess;
    bool const unionKernel = !fused && !xl;
    if (unionKernel)
    {
        if (unionBitmap() && unionCtaEmit())
        {
            cudaLaunchConfig_t ucfg = cfg;
            ucfg.gridDim = dim3(items);
            ucfg.blockDim = dim3(kU);
            {
                bool const pre = unionPrewait();
                bool const wide = unionWide();
                bool const big = unionBig();
                ucfg.blockDim = dim3(wide ? 2 * kU : kU);
                using UnionKernel = void (*)(Params, Ws, int);
                // [DEP_OWNT_UBIG][DEP_OWNT_UPRE][DEP_OWNT_UWIDE]
                static constexpr UnionKernel kUnionKernels[2][2][2]
                    = {{{own_t_union_cta<false, kU>, own_t_union_cta<false, 2 * kU>},
                           {own_t_union_cta<true, kU>, own_t_union_cta<true, 2 * kU>}},
                        {{own_t_union_cta<false, kU, true>, own_t_union_cta<false, 2 * kU, true>},
                            {own_t_union_cta<true, kU, true>, own_t_union_cta<true, 2 * kU, true>}}};
                err = cudaLaunchKernelEx(&ucfg, kUnionKernels[big][pre][wide], params, ws, items);
            }
        }
        else
        {
            err = unionBitmap() ? cudaLaunchKernelEx(&cfg, own_t_union<kFixedBlockWeights>, params, ws, items)
                                : cudaLaunchKernelEx(&cfg, own_t_union<false>, params, ws, items);
        }
        if (err != cudaSuccess)
        {
            return err;
        }
    }
    if (join != nullptr)
    {
        // The main kernel is the first launch that reads the joined work's outputs (q, the step's KV rows).
        err = cudaStreamWaitEvent(stream, join, 0);
        if (err != cudaSuccess)
        {
            return err;
        }
    }
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = kSmemBytes;
    MainKernel mainKernel = kMainKernels[fastPlan(allowFastPlan) ? 1 : 0][items <= kSmallPlanPer * 32 ? 0 : 1];
    // The levers take the stock fast plan only (not the fused union, the XL prologues or the loading plan).
    bool const leverable = route.leverable;
    int const levers = route.levers;
    if (levers != 0)
    {
        if (!leverable)
        {
            return cudaErrorInvalidValue;
        }
        mainKernel = leverMainKernel(levers, items);
        if (mainKernel == nullptr)
        {
            return cudaErrorInvalidValue;
        }
    }
    // kLvRel: the main instance's handshake and its merge kernel's.
    bool const rel = (levers & kLvRel) != 0;
    err = cudaLaunchKernelEx(&cfg, mainKernel, params, ws, items);
    if (err != cudaSuccess)
    {
        return err;
    }
    if (xlm)
    {
        return cudaGetLastError();
    }
    cfg.gridDim = dim3(items, kQ / 8);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    // An item spans grid / items CTAs on average: past 8, the wide merge loads its two batches at once. The instance
    // takes the main instance's handshake (DEP_OWNT_MREL) and partial format (DEP_OWNT_P16: BF16).
    bool const p16 = (levers & kLvP16) != 0;
    bool const stage_on = mergeStage() && items >= kStageMinItems && items <= kStageMaxItems;
    if (stage_on && rel && !p16)
    {
        // DEP_OWNT_MSTAGE: alone on its SM when the merge grid fits the SMs, else two a SM.
        bool const alone = items * (kQ / 8) <= grid;
        // The merge triggers its dependent at its start when its CTAs are alone on their SMs.
        bool const trigger = mergeTrigger() && alone;
        cfg.dynamicSmemBytes = alone ? kStageAloneBytes : kStageBytes;
        err = cudaLaunchKernelEx(&cfg, kStageMergeKernels[trigger ? 1 : 0][mxfp8], params, ws, items, grid);
        return err != cudaSuccess ? err : cudaGetLastError();
    }
    err = cudaLaunchKernelEx(&cfg, kMergeKernels[items * 8 < grid ? 1 : 0][mxfp8][rel][p16], params, ws, items, grid);
    if (err != cudaSuccess)
    {
        return err;
    }
    return cudaGetLastError();
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
