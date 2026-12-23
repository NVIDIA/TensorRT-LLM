/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// rs_e2: fused rejection sampling for multi-request decode steps on contiguous vocab shards.
//
// Rows: rows = 8 B, row 8 b + t is request b's target row t (t < 7 verifies draft d_t, t = 7 is the bonus row).
// Rank r holds the logits columns [shardBase, shardBase + shard) of every row (the column-parallel LM head's
// pending_local); the ranks' ranges partition [0, vocab).
//
// K1 (rsMrFoldPartialKernel + rsMrFoldCombineKernel), on every rank over its own shard, per row:
//   x_v = capOf(bf16 logit) * (1 / T) with the stock FP32 statements (s2_sampler.cu Cap / capOf, loadRowParams);
//   {M_r, Z_r}: max_v x_v and sum_v exp(x_v - M_r) over the shard;
//   the exponential race over the shard's ids that are NOT a candidate of the row's valid record:
//     key_v = x_v - rs::logE(seed, raceSubseq(offset), v), winner = rs::better (larger key, ties to the lower id);
//   x of the row's candidate ids and of its draft that lie in the shard (the "captures").
//   Output: kWords FP32-encoded words per row (layout below), exchanged by an all-gather into [world][rows][kWords].
// K2 (rsMrDecideKernel), on every rank over the gathered words, one warp per row, one CTA per request:
//   M = max_r M_r, Z = sum_r Z_r exp(M_r - M) in rank order; off-candidate winner over the ranks;
//   t < 7 with a usable record: accept iff u q_d Z < w_d (w_d = exp(x_d - M), u = unif(acceptSubseq word .x);
//   q_d = 0 on the draft's lane: accepted iff w_d > 0, the stock rule u q < p); on a rejection the residual race
//   over the candidates c != d (key log max(w_c - q_c Z, 0) + M - logE_c) against the off-candidate winner;
//   a valid (1) record whose draft is not among its 16 ids is inconsistent (the served draft is always one of them):
//   counted, the request refused (emit -1), never sampled;
//   row 7, rows without a usable record: the plain race (the candidates re-enter with x_c - logE_c).
//   emit = leading accepts (strict rows: accept iff the race token equals the draft).
// Every rank decides from the same gathered words with the same code, so every rank emits the same tokens.
//
// Stale records. valid 2 marks a slot whose record the latest draft step did not write: target_head's mark
// (only over a valid 1) after the greedy draft branch, a K = 0 skip_drafting step or a partial-K block; the next record
// write sets 1 (or 0) again. Such a record is an older step's (or the slot's previous occupant's), and the verified
// drafts are not its samples. Stock and rs_fast read it as the dense q row, so q_d = 0 for a draft outside it and the
// stock rule u q < p accepts iff p_target(d) > 0. For a valid-2 row ("stale"):
//   K1: the rank that owns the draft's column also captures x_d (word kWordXd = kWordRsv, owner bit kOwnDraft);
//   K2: a stale row whose draft is not among the record's ids takes the stock rule with q_d = 0: accepted iff
//       p_d = w_d * (1 / Z) >= FLT_MIN (w_d = exp(x_d - M), the stock fused probability's statements; stock's
//       chain is built with fast-math, so its u q < p flushes a denormal p to 0 and rejects it); on a rejection the
//       residual race over max(p - q_record, 0), exactly the race of a record row (d is off the candidates, so it
//       races in K1 with weight e^x_d, i.e. p_d, which is 0 in FP32 when the row rejects). Exactly one rank must
//       own d (else the claims invariant). Counted stale_first_rows / stale_first_rejects; never refused, no trap.
//   A stale row whose draft IS among the ids, and every valid-1 row, decide exactly as before (valid 1 with the
//   draft outside the record stays draft_not_in_record: refused / trap).
//
// Non-finite logits follow the stock path:
//   - padding requests (RowSrc::pad, or slots[b] == dummySlot > 0: interface.py _zero_padding_rows) are read as
//     +0.0 logits, i.e. stock's zero fill, before any arithmetic, and are record-less (strict) rows: they share the
//     dummy slot's record, whose ids need not hold their drafts; they never refuse or trap;
//   - a NaN logit in any other row makes stock's probability row NaN (fused_compute_probs: the online sum is NaN);
//     stock then emits garbage exactly when its chain reaches that row. rs_e2 flags such rows (match false); when the
//     request's chain reaches one (emit == the first NaN row t), the default build rejects there deterministically:
//     emit = t (earlier accepts stand), token = the exponential-race winner over the row's finite entries (the same
//     Philox keys; NaN entries skipped; 0 if none), counter nonfinite_reached, never a trap (a data condition must
//     not kill the server). The test build refuses the request instead (emit -1). An unreached NaN row is never
//     consulted, as in stock. +-inf logits are finite after the cap.
//
// Float order (fixed; nothing depends on grid occupancy, timing or the run):
//   - K1: CTA (row, c) covers the c-th of `chunks` equal runs of the shard's aligned quads (chunks is a launch
//     argument the wrapper derives from the shard width alone); thread i folds the quads c0 + i + THREADS j in
//     increasing j, each quad's elements in order; M of the CTA is an exact max; Z of the CTA is
//     sum_i Z_i exp(M_i - M) by a fixed shuffle-down tree per warp, then the warps in index order; no atomics.
//   - Combine: partials c = 0 .. chunks-1 in index order (M exact max, Z sum in index order).
//   - K2: ranks in rank order. The race winner is an argmax under a strict total order, so it is order-free.
// The screen (FoldArgs::screen) only skips elements that provably lose the race (see screenFloor): it changes the
// work, never the result; screen on and off agree bitwise.
//
// Filtered rows (kcap > 0: graphs keyed with sampling filters). A row with 1 <= top_k <= kcap (any min_p / top_p on top)
// is decided by the stock filtered law: p = w / Z_kept on the kept set {w >= threshold}, the threshold of
// fusedSamplingKernelsCommon.cuh (min_p floor, then the top_k count, then top_p over the surviving mass), with
// w = __expf(x - M). It takes a second exchange round:
//   collect (rsMrCollectKernel), on every rank after the first round (which gives every rank the global M): t_r = the
//     k-th largest w of the shard (all ids, with multiplicity), every non-record id with w > t_r as (w, id) (at most
//     k - 1), and the non-record ids with w == t_r as one tie group (count, race winner). Any id it does not send has
//     w < t_r <= the global k-th largest w <= threshold, so it is never kept: the kept set is exact.
//     The shard is pruned by bf16 key (capOf and __expf are non-decreasing: rs_mr.self_test checks both at setup);
//     when the candidate buffer overflows, an exact two-pass radix select over the shard runs instead, and when an id
//     outside the buffer could reach t_r (ties or exp collisions), a full classify sweep with w per element.
//   filtered decision (rsMrFiltDecideKernel), on every rank over both rounds' words: the threshold over the gathered
//     multiset (candidates, tie groups, the record's captures), Z_kept summed in (w desc, id asc) order, and the two
//     races over the kept set: residual log max(w_c - q_c Z_kept, 0) - logE_c and plain log w_c - logE_c.
//   rsMrDecideKernel then decides the row as an unfiltered one with Z_kept for Z, p_d = 0 for a draft outside the
//     kept set, and those races for its tokens.
// A filtered row outside that contract (top_p or min_p without such a top_k, top_k > kcap, or kcap = 0) is refused.
//
// RS_MR_TRAP (default 1): a refused filtered row (top-k / top-p / min-p outside the filtered law), a valid (1) record whose draft is not among its ids,
// candidate ownership that is not exactly one rank, or a per-row digest (draft, validity, seed, offset, temperature,
// candidate ids) that differs across ranks traps after setting the trap words of `counters`. RS_MR_TRAP=0 (tests
// only): count, mark and continue; a refused request (filtered / draft not in record) emits -1 tokens and emit -1,
// never a sample.

#pragma once

#include "rs_common.cuh"

#include <cfloat>
#include <climits>
#include <cstdint>
#include <cuda_bf16.h>

#ifndef RS_MR_TRAP
#define RS_MR_TRAP 1
#endif

// RS_MR_DEBUG=1 (rs_mr.build(debug=True)): bounds checks on every indexed access that depends on
// launch arguments; a failure prints the site and traps (whatever RS_MR_TRAP). Off by default (no code emitted).
#ifndef RS_MR_DEBUG
#define RS_MR_DEBUG 0
#endif
#if RS_MR_DEBUG
#define RS_MR_CHECK(cond, what, v0, v1)                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            printf("rs_mr bounds: %s (%lld, %lld) block (%d, %d) thread %d\n", what, static_cast<long long>(v0),     \
                static_cast<long long>(v1), static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),                \
                static_cast<int>(threadIdx.x));                                                                        \
            __trap();                                                                                                  \
        }                                                                                                              \
    } while (0)
#else
#define RS_MR_CHECK(cond, what, v0, v1)                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
    } while (0)
#endif

namespace rsmr
{

constexpr int kLanes = rs::kLanes;            // 16 candidate lanes per position
constexpr int kPos = rs::kPos;                // 7 draft positions
constexpr int kRowsPerRequest = rs::kPos + 1; // 8 target rows per request
constexpr unsigned kCaptureMask = (1u << kLanes) - 1u;

// ---- the exchanged words of one row (FP32 tensor; integer words are bit casts) -----------------------------------
constexpr int kWords = 24;
constexpr int kWordM = 0;     // max x over the shard (-FLT_MAX: empty shard)
constexpr int kWordZ = 1;     // sum exp(x - M) over the shard
constexpr int kWordKey = 2;   // off-candidate race winner's key (-inf: none)
constexpr int kWordId = 3;    // its id (int bits; INT_MAX: none)
constexpr int kWordX = 4;     // 4 .. 19: x of candidate lane k when this rank owns it (else 0)
constexpr int kWordRsv = 20;  // stale rows (record valid 2): x of the draft when this rank owns it; else 0
constexpr int kWordOwn = 21;  // uint bits: bit k (k < 16) candidate lane k owned here; bit 16 (kOwnDraft) stale d
constexpr int kWordHD = 22;   // uint bits: digest of protocol words (t, validity, draft, seed, offset, T, cap, ids)
constexpr int kWordHQ = 23;   // uint bits: digest of the record's q values
//! The stale row's draft capture: lane kLanes of the combine warp writes it, so its owner bit is bit kLanes.
constexpr int kWordXd = kWordRsv;
constexpr unsigned kOwnDraft = 1u << kLanes;

constexpr int kMaxWorld = 32;
constexpr int kMaxChunks = 64;
constexpr int kFoldThreads = 256;
constexpr int kCombineWarps = 4;
constexpr int kDecideThreads = 32 * kRowsPerRequest;
//! fusedSamplingKernelsCommon.cuh kTempEpsilon (a zero temperature reaches the kernel as 1 / kTempEpsilon).
constexpr float kTempEpsilon = 1e-6f;

// ---- counters (int64 [kCounterWords], optional; integer atomics, diagnostics only) ---------------------------------
enum Counter : int
{
    kCRows = 0,           // rows decided
    kCRequests = 1,       // requests decided
    kCRsRows = 2,         // rows t < 7 decided by the RS test
    kCAccepts = 3,        //
    kCRejects = 4,        //
    kCStrictKind = 5,     // t < 7 rows without a valid record (strict: accept iff the race token equals the draft)
    kCNonFinite = 6,      // rows with a NaN logit outside padding (the request is refused / traps if reached)
    kCStrictQdiv = 7,     // q digest differs across ranks
    kCStrictDup = 8,      // duplicate / out-of-range ids or q not in [0, inf) on a valid record
    kCRefused = 9,        // requests refused (filtered, or a valid (1) record whose draft is not among its ids)
    kCFallback = 10,      // no finite race key: token 0 emitted
    kCFiltered = 11,      // rows with top-k / top-p / min-p (trap unless RS_MR_TRAP=0)
    kCClaims = 12,        // candidate owned by != 1 rank (trap unless RS_MR_TRAP=0)
    kCDigestD = 13,       // protocol digest differs across ranks (trap unless RS_MR_TRAP=0)
    kCDraftNotInRecord = 14, // valid-1-record rows whose draft is not among the 16 ids (trap unless RS_MR_TRAP=0)
    kCQzero = 15,         // usable rows whose draft's lane has q = 0 (accepted iff w_d > 0, the stock rule)
    kCSlotOob = 16,       // store layout: slot id out of range (the request's rows are strict)
    kCPadRows = 17,       // padding rows (read as +0.0 logits, stock's zero fill)
    kCNonFiniteReached = 18, // requests whose chain reached a NaN row (default build: deterministic reject there)
    kCStaleFirstRows = 19,   // stale-record rows (valid 2) whose draft is not in the record: the stock rule q_d = 0
    kCStaleFirstRejects = 20, // of those, rejected (p_d = 0): the record rows' residual race
    kCStaleFirstRequests = 21, // requests with at least one row decided by the stale-record rule
    kCFiltRows = 22,         // rows decided by the filtered law
    kCFiltSlow = 23,         // of those, rows where some rank took the exact radix select or the classify sweep
    kCFiltBad = 24,          // filtered rows with an impossible collect (list overflow, a shard with < k ids, k differs)
    kCSteps = 25,            // decide launches
    kCFiltSteps = 26,        // decide launches with filtered rows enabled (kcap > 0)
    kCTrapCode = 30,
    kCTrapDetail = 31,
};
constexpr int kCounterWords = 32;

enum TrapCode : int
{
    kTrapFiltered = 1,
    kTrapClaims = 2,
    kTrapDigestD = 3,
    kTrapDraftNotInRecord = 4,
    kTrapFiltBad = 5,
};

//! Why a row t < 7 is not decided by the RS test (0: it is).
enum Reason : int
{
    kUsable = 0,
    kKind = 1,     // no valid record (or the bonus row)
    kNonFinite = 2, // NaN logit outside padding: match false; reached: deterministic reject (test build: refused)
    kDigestD = 3,
    kClaims = 4,
    kQdiv = 5,
    kDup = 6,
    kDraftNotInRecord = 7, // refused
    kFiltered = 8,         // refused
    kFiltBad = 9,          // refused (filtered row whose collect is inconsistent)
};

//! rowInfo flags (rowInfo [rows][4] = {token before the tail mask, flags, reason, kd}).
constexpr int kFlagAcc = 1;
constexpr int kFlagUsable = 2;
constexpr int kFlagRecord = 4;
constexpr int kFlagPoison = 8;
constexpr int kFlagFallback = 16;
constexpr int kFlagFiltered = 32;
constexpr int kFlagMatch = 64;
constexpr int kFlagNotInRecord = 128;
constexpr int kFlagStale = 256; // decided by the stale-record rule (valid 2, draft not in the record)

// ---- the stock soft cap and temperature (s2_sampler.cu Cap / capOf; fusedSamplingKernelsCommon.cuh loadRowParams) --

//! The soft cap's FP32 constants: multiplier m, 1/cap (rounded once to FP32, as ATen's division by a scalar
//! multiplies by it) and cap (logit_soft_cap.soft_cap_constants).
struct Cap
{
    float multiplier;
    float invCap;
    float cap;
};

//! The torch chain logits.float() * m, / cap, tanh, cap * t, statement for statement (s2_sampler.cu capOf).
__device__ __forceinline__ float capOf(float x, Cap const& c)
{
    float y = __fmul_rn(x, c.multiplier);
    y = __fmul_rn(y, c.invCap);
    y = tanhf(y);
    return __fmul_rn(c.cap, y);
}

//! loadRowParams' tempInv: temperature > 0 ? 1 / temperature : 1 / kTempEpsilon (IEEE division).
__device__ __forceinline__ float tempInvOf(float temperature)
{
    return temperature > 0.0f ? __fdiv_rn(1.0f, temperature) : __fdiv_rn(1.0f, kTempEpsilon);
}

//! The row's x of one BF16 logit: __fmul_rn(capOf(logit), tempInv) (s2FoldPublishKernel phase 1).
__device__ __forceinline__ float xOf(__nv_bfloat16 v, Cap const& c, float tempInv)
{
    return __fmul_rn(capOf(__bfloat162float(v), c), tempInv);
}

// ---- sampling filters ----------------------------------------------------------------------------------------------

//! Most top_k the filtered law takes (the collect list holds at most kcap - 1 ids per rank).
constexpr int kMaxKcap = 128;

//! A row's sampling filters as the stock body reads them (fusedSamplingKernelsCommon.cuh loadRowParams: every disabled
//! spelling collapses). k > 0 iff the filtered law decides the row: it filters, it is not padding and
//! 1 <= top_k <= kcap (top_k < vocab).
struct Filt
{
    bool any;
    int k;
    float topP;
    float minP;
    bool needTopP;
    bool needMinP;
};

__device__ __forceinline__ Filt filtOf(int32_t const* topKs, float const* topPs, float const* minPs, int row,
    int64_t vocab, int kcap, bool pad)
{
    Filt f;
    int32_t const topK = topKs != nullptr ? topKs[row] : 0;
    f.topP = topPs != nullptr ? topPs[row] : 1.0f;
    f.minP = fminf(fmaxf(minPs != nullptr ? minPs[row] : 0.0f, 0.0f), 1.0f);
    bool const needTopK = topK > 0 && topK < vocab;
    f.needTopP = f.topP < 1.0f;
    f.needMinP = f.minP > 0.0f;
    f.any = !pad && (needTopK || f.needTopP || f.needMinP);
    f.k = (f.any && needTopK && topK <= kcap) ? topK : 0;
    return f;
}

//! The collect round's words of one row (FP32 tensor [rows][collectWords(kcap)]; integer words are bit casts).
constexpr int kCWordT = 0;     // t_r: the k-th largest w of the shard (0 on rows the filtered law does not decide)
constexpr int kCWordNA = 1;    // ids sent with w > t_r (int)
constexpr int kCWordNT = 2;    // non-record ids with w == t_r (int)
constexpr int kCWordTieE = 3;  // logE of the tie group's race winner
constexpr int kCWordTieId = 4; // its id (int; INT_MAX: none)
constexpr int kCWordFlags = 5; // kCollect* flags (int)
constexpr int kCWordK = 6;     // the k this rank used (int; 0: not a filtered row)
constexpr int kCWordList = 8;  // (w, id bits) pairs, kCWordNA of them
__host__ __device__ constexpr int collectWords(int kcap)
{
    return kCWordList + 2 * kcap;
}
constexpr int kCollectSlow = 1;     // the candidate buffer overflowed: exact radix select over the shard
constexpr int kCollectSweep = 2;    // an id outside the buffer could reach t_r: classify sweep over the shard
constexpr int kCollectFew = 4;      // fewer than k non-NaN ids in the shard
constexpr int kCollectOverflow = 8; // more than kcap - 1 ids with w > t_r (impossible: count of w > k-th largest < k)
constexpr int kCollectThreads = 512;
constexpr int kCollectBuf = 2048;
constexpr int kFiltDecideThreads = 256;
//! rowF flags (the filtered decision's per-row result).
constexpr int kRowFSlow = 1;
constexpr int kRowFBad = 2;

//! Ordered 16-bit key of a BF16 logit (larger key = larger value; -1 for NaN). x of a key is non-decreasing in the key.
__device__ __forceinline__ int keyOf(uint16_t b)
{
    if ((b & 0x7FFFu) > 0x7F80u)
    {
        return -1;
    }
    return (b & 0x8000u) != 0u ? static_cast<int>(~b & 0xFFFFu) : static_cast<int>(b | 0x8000u);
}

__device__ __forceinline__ uint16_t bitsOfKey(int key)
{
    return (key & 0x8000) != 0 ? static_cast<uint16_t>(key & 0x7FFF) : static_cast<uint16_t>(~key & 0xFFFF);
}

//! w of a logit: __expf(x - M), the stock fused probability's statements (weightOf).
__device__ __forceinline__ float wOfBits(uint16_t b, Cap const& c, float tempInv, float M)
{
    return __expf(__fsub_rn(xOf(__ushort_as_bfloat16(b), c, tempInv), M));
}

// ---- the rows' records -------------------------------------------------------------------------------------------

//! Where the rows' candidates, q, validity and drafts live.
//! Per-row layout (slots == nullptr): ids [rows][16] int32, q [rows][16] fp32, valid [rows] int32, draft [rows]
//!   int32 (entries of rows 8 b + 7 are ignored).
//! Store layout (slots != nullptr; rs_fast's compact q store): ids [numSlots][storeK][16], q likewise, valid
//!   [numSlots] (one flag per slot), draft [B][draftStride] (the verify's draft tokens), slots [B] int64.
//! Padding requests (either layout): pad [B] int32 (nonzero: padding), and / or, with slots, slots[b] == dummySlot
//!   when dummySlot > 0 (interface.py _zero_padding_rows' rule). Their logits are read as +0.0.
//! valid: 0 no record (strict rows), 1 the request's record, 2 a stale record (the latest draft step did not write it;
//!   see "Stale records" above). Any nonzero value is a record.
struct RowSrc
{
    int32_t const* ids{nullptr};
    float const* q{nullptr};
    int32_t const* valid{nullptr};
    int32_t const* draft{nullptr};
    int64_t const* slots{nullptr};
    int numSlots{0};
    int storeK{0};
    int draftStride{0};
    int32_t const* pad{nullptr};
    int64_t dummySlot{-1};
};

//! Whether row `row` belongs to a padding request (its logits are read as +0.0, stock's zero fill).
__device__ __forceinline__ bool rowPad(RowSrc const& s, int row)
{
    int const b = row / kRowsPerRequest;
    return (s.pad != nullptr && s.pad[b] != 0) || (s.slots != nullptr && s.dummySlot > 0 && s.slots[b] == s.dummySlot);
}

struct RowView
{
    bool rec;              // t < 7 and the record is valid: the row's candidates are excluded from K1's race
    bool stale;            // rec and the record is stale (valid 2): K1 captures x_d, K2 may take the stock q_d = 0 rule
    bool slotBad;          // store layout: the request's slot is out of range
    bool pad;              // padding request: logits read as +0.0
    int t;                 // position in the request
    int d;                 // draft token (-1 for t = 7)
    int32_t const* ids;    // [16] when rec
    float const* q;        // [16] when rec
};

//! The stale-record value of RowSrc::valid (set by target_head's first-step mark, only over a valid 1).
constexpr int32_t kValidStale = 2;

__device__ __forceinline__ RowView rowView(RowSrc const& s, int row)
{
    RowView v{false, false, false, rowPad(s, row), row % kRowsPerRequest, -1, nullptr, nullptr};
    int const b = row / kRowsPerRequest;
    if (v.t >= kPos)
    {
        return v;
    }
    int32_t valid = 0;
    if (s.slots == nullptr)
    {
        v.d = s.draft[row];
        valid = s.valid[row];
        v.ids = s.ids + static_cast<int64_t>(row) * kLanes;
        v.q = s.q + static_cast<int64_t>(row) * kLanes;
    }
    else
    {
        v.d = s.draft[static_cast<int64_t>(b) * s.draftStride + v.t];
        int64_t const slot = s.slots[b];
        if (slot >= 0 && slot < s.numSlots)
        {
            valid = s.valid[slot];
            int64_t const at = (slot * s.storeK + v.t) * kLanes;
            v.ids = s.ids + at;
            v.q = s.q + at;
        }
        else
        {
            v.slotBad = true;
        }
    }
    v.rec = valid != 0;
    v.stale = valid == kValidStale;
    if (v.pad)
    {
        // CUDA-graph padding requests share the dummy slot's record (last writer wins), so its ids need not hold
        // their drafts: a padding row is record-less (the strict race on its zeroed logits). No draft-in-record,
        // claims or slot checks apply; its outputs are never kept (interface.py:921).
        v.rec = false;
        v.slotBad = false;
    }
    if (!v.rec)
    {
        v.stale = false;
        v.ids = nullptr;
        v.q = nullptr;
    }
    return v;
}

// ---- small helpers -----------------------------------------------------------------------------------------------

__device__ __forceinline__ float negInf()
{
    return -__int_as_float(0x7F800000);
}

__device__ __forceinline__ float warpMax(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

//! The race winner of the warp (rs::better is a strict total order on (key, id): order-free).
__device__ __forceinline__ void warpBest(float& key, int& id)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        float const k2 = __shfl_xor_sync(0xFFFFFFFFu, key, off);
        int const i2 = __shfl_xor_sync(0xFFFFFFFFu, id, off);
        if (rs::better(k2, i2, key, id))
        {
            key = k2;
            id = i2;
        }
    }
}

//! One element of the online softmax (the stock fold's statement, every operation spelled with its rounding).
__device__ __forceinline__ void onlineAdd(float x, float& runMax, float& runSum)
{
    bool const keep = runMax >= x;
    float const w = keep ? __expf(__fsub_rn(x, runMax)) : __expf(__fsub_rn(runMax, x));
    runSum = keep ? __fadd_rn(runSum, w) : __fadd_rn(1.0f, __fmul_rn(runSum, w));
    runMax = keep ? runMax : x;
}

//! A lower bound of logf(rs::expo(h, lo)) over every lo, for a hi word h != 0. With k = clz(h): h >= 2^(31-k), so
//! u = fma(float(h), 2^-32, s > 0) >= 2^-(k+1) (monotone rounding of exact powers of two), E = min(-log1pf(-u), 23)
//! >= u (1 - 2^-23) (-log(1 - u) >= u, log1pf within 1 ulp), and logf(E) >= -(k + 1) ln 2 - 2.2e-6 (logf within
//! 1 ulp). The returned value is below -(k + 1) ln 2 - 0.0078 (FP32 ln 2 rounds up, 2^-7 margin). Hence for any x:
//! __fsub_rn(x, logE) <= __fsub_rn(x, screenFloor(h)) (subtraction rounding is monotone), and an element whose
//! bound is below a key some raced element already reached cannot win (nor tie) the race.
__device__ __forceinline__ float screenFloor(uint32_t h)
{
    float const n = __int2float_rn(__clz(static_cast<int>(h)) + 1);
    return -__fadd_rn(__fmul_rn(n, 0.69314718f), 0x1p-7f);
}

// ---- K1: the fold ---------------------------------------------------------------------------------------------------

struct FoldArgs
{
    //! This rank's logits [rows][ldLocal] BF16 (unit column stride); column j is global id shardBase + j.
    __nv_bfloat16 const* local{nullptr};
    int64_t ldLocal{0};
    int rows{0};
    int64_t shardBase{0};
    //! Columns of the shard that are vocabulary ids: min(local width, vocab - shardBase).
    int64_t shard{0};
    int64_t vocab{0};
    Cap cap{};
    float const* temperatures{nullptr}; // [rows]
    int64_t const* seeds{nullptr};      // [rows]
    int64_t const* offsets{nullptr};    // [rows]
    RowSrc src{};
    int chunks{1};
    int screen{1};
    float4* partials{nullptr}; // [rows][chunks] {M, Z, key, id bits}
    float* words{nullptr};     // [rows][kWords]
    //! Filtered graphs (kcap > 0): the rows' filters. A row the filtered law decides skips the race here, and the
    //! filters join the protocol digest. kcap = 0: every row as without filters.
    int32_t const* topKs{nullptr};
    float const* topPs{nullptr};
    float const* minPs{nullptr};
    int kcap{0};
};

//! The quad range [q0, q1) of chunk c: the shard's aligned quads (global vector v = id >> 2) in `chunks` equal runs.
__device__ __forceinline__ void chunkQuads(FoldArgs const& a, int c, int64_t& q0, int64_t& q1)
{
    int64_t const qLo = a.shardBase >> 2;
    int64_t const qHi = (a.shardBase + a.shard + 3) >> 2;
    int64_t const per = (qHi - qLo + a.chunks - 1) / a.chunks;
    q0 = qLo + per * c;
    q1 = q0 + per < qHi ? q0 + per : qHi;
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) rsMrFoldPartialKernel(FoldArgs const a)
{
    static_assert(THREADS % 32 == 0 && THREADS <= 1024, "CTA shape");
    constexpr int kWarps = THREADS / 32;
    __shared__ int sExcl[kLanes];
    __shared__ int sNExcl;
    __shared__ float sM[kWarps];
    __shared__ float sZ[kWarps];
    __shared__ float sK[kWarps];
    __shared__ int sI[kWarps];
    int const row = blockIdx.x;
    int const c = blockIdx.y;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    float const tempInv = tempInvOf(a.temperatures[row]);
    uint64_t const seed = static_cast<uint64_t>(a.seeds[row]);
    uint64_t const sub = rs::raceSubseq(a.offsets[row]);
    RS_MR_CHECK(row < a.rows && c < a.chunks, "fold grid", row, c);
    bool const padRow = rowPad(a.src, row);
    // A row the filtered law decides races over its kept set in the decision, not here (CTA-uniform).
    bool const noRace = a.kcap > 0 && filtOf(a.topKs, a.topPs, a.minPs, row, a.vocab, a.kcap, padRow).k > 0;
    int64_t q0, q1;
    chunkQuads(a, c, q0, q1);
    // The row's candidates in this CTA's quads (valid records only): excluded from the race (K2 adds them back).
    if (warp == 0)
    {
        RowView const v = rowView(a.src, row);
        int const id = (v.rec && lane < kLanes) ? v.ids[lane] : -1;
        bool const in = !noRace && id >= 0 && id < a.vocab && id >= a.shardBase && id < a.shardBase + a.shard
            && (id >> 2) >= q0 && (id >> 2) < q1;
        unsigned const m = __ballot_sync(0xFFFFFFFFu, in);
        if (in)
        {
            sExcl[__popc(m & ((1u << lane) - 1u))] = id;
        }
        if (lane == 0)
        {
            sNExcl = __popc(m);
        }
    }
    __syncthreads();
    int const nEx = sNExcl;
    __nv_bfloat16 const* rowPtr = a.local + static_cast<int64_t>(row) * a.ldLocal;
    bool const vec = (a.shardBase & 3) == 0 && (a.ldLocal & 3) == 0 && (reinterpret_cast<uintptr_t>(a.local) & 7) == 0;
    float runMax = -FLT_MAX;
    float runSum = 0.0f;
    float bestKey = negInf();
    int bestId = INT_MAX;
    // A key some raced element of this warp reached: any element whose bound lies below it loses (see screenFloor).
    float thr = negInf();
    int64_t const span = q1 > q0 ? q1 - q0 : 0;
    int const iters = static_cast<int>((span + THREADS - 1) / THREADS);
    for (int it = 0; it < iters; ++it)
    {
        int64_t const gq = q0 + tid + static_cast<int64_t>(it) * THREADS;
        if (gq < q1)
        {
            int64_t const g0 = gq * 4;
            int64_t const l0 = g0 - a.shardBase;
            float xs[4];
            bool in[4];
            if (padRow)
            {
                // Stock zero-fills a padding request's rows: x = capOf(+0) / T = +0, read nothing.
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    in[k] = l0 + k >= 0 && l0 + k < a.shard;
                    xs[k] = 0.0f;
                }
            }
            else if (vec && l0 >= 0 && l0 + 4 <= a.shard)
            {
                RS_MR_CHECK(l0 + 4 <= a.ldLocal, "fold vector load", row, l0);
                uint2 const packed = __ldg(reinterpret_cast<uint2 const*>(rowPtr + l0));
                __nv_bfloat16 const* e = reinterpret_cast<__nv_bfloat16 const*>(&packed);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    xs[k] = xOf(e[k], a.cap, tempInv);
                    in[k] = true;
                }
            }
            else
            {
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    int64_t const li = l0 + k;
                    in[k] = li >= 0 && li < a.shard;
                    RS_MR_CHECK(!in[k] || li < a.ldLocal, "fold load", row, li);
                    xs[k] = in[k] ? xOf(rowPtr[li], a.cap, tempInv) : 0.0f;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                if (in[k])
                {
                    onlineAdd(xs[k], runMax, runSum);
                }
            }
            uint32_t excl = 0u;
            for (int i = 0; i < nEx; ++i)
            {
                int const id = sExcl[i];
                excl |= static_cast<int64_t>(id >> 2) == gq ? 1u << (id & 3) : 0u;
            }
            // A row without the race (filtered law) skips the Philox words: h = 0 never screens, raced is false.
            uint4 const hi = noRace ? make_uint4(0u, 0u, 0u, 0u) : rs::Ph(seed, sub, 2u * static_cast<uint64_t>(gq));
            uint4 lo = make_uint4(0u, 0u, 0u, 0u);
            bool haveLo = false;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                // Raced: in the shard, not an excluded candidate, x not NaN (a NaN x never wins; K2 detects the
                // poisoned row through Z). The cut is re-read per element, so the quad's later elements are
                // screened against its earlier keys too; the lo word is computed once, on the first need.
                bool const raced = !noRace && in[k] && ((excl >> k) & 1u) == 0u && xs[k] == xs[k];
                uint32_t const h = rs::philoxWord(hi, k);
                bool const loses
                    = a.screen != 0 && h != 0u && __fsub_rn(xs[k], screenFloor(h)) < fmaxf(thr, bestKey);
                if (raced && !loses)
                {
                    if (!haveLo)
                    {
                        lo = rs::Ph(seed, sub, 2u * static_cast<uint64_t>(gq) + 1u);
                        haveLo = true;
                    }
                    float const logE = logf(rs::expo(h, rs::philoxWord(lo, k)));
                    float const key = __fsub_rn(xs[k], logE);
                    int const id = static_cast<int>(g0) + k;
                    if (rs::better(key, id, bestKey, bestId))
                    {
                        bestKey = key;
                        bestId = id;
                    }
                }
            }
        }
        if (a.screen != 0)
        {
            thr = fmaxf(thr, warpMax(bestKey));
        }
    }
    // M: exact max (fmaxf drops a NaN max; the thread's NaN sum carries the poison into Z).
    float const wm = warpMax(runMax);
    float k = bestKey;
    int i = bestId;
    warpBest(k, i);
    if (lane == 0)
    {
        sM[warp] = wm;
        sK[warp] = k;
        sI[warp] = i;
    }
    __syncthreads();
    float M = sM[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w)
    {
        M = fmaxf(M, sM[w]);
    }
    // Z: sum_i Z_i exp(M_i - M), fixed tree (lane 0 of each warp), then warps in index order.
    float z = __fmul_rn(runSum, __expf(__fsub_rn(runMax, M)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        z = __fadd_rn(z, __shfl_down_sync(0xFFFFFFFFu, z, off));
    }
    if (lane == 0)
    {
        sZ[warp] = z;
    }
    __syncthreads();
    if (tid == 0)
    {
        float Z = sZ[0];
        float key = sK[0];
        int id = sI[0];
        for (int w = 1; w < kWarps; ++w)
        {
            Z = __fadd_rn(Z, sZ[w]);
            if (rs::better(sK[w], sI[w], key, id))
            {
                key = sK[w];
                id = sI[w];
            }
        }
        a.partials[static_cast<int64_t>(row) * a.chunks + c] = make_float4(M, Z, key, __int_as_float(id));
    }
}

//! The protocol digest of a row: what every rank must agree on for K2 to decide the same way everywhere.
__device__ __forceinline__ uint32_t digestD(RowView const& v, uint64_t seed, int64_t offset, float tempInv, Cap const& c)
{
    // Bit 10: the stale mark (rank-uniform: every rank's store gets the same mark), so ranks that disagree on it
    // trap as a digest mismatch rather than decide differently. It is 0 on every non-stale row: their digest is unchanged
    // by the mark.
    uint32_t const head = static_cast<uint32_t>(v.t) | (v.rec ? 1u : 0u) << 8 | (v.pad ? 1u : 0u) << 9
        | (v.stale ? 1u : 0u) << 10;
    uint32_t h = rs::hashStep(rs::kHashInit, head);
    h = rs::hashStep(h, static_cast<uint32_t>(v.d));
    h = rs::hashStep(h, static_cast<uint32_t>(seed));
    h = rs::hashStep(h, static_cast<uint32_t>(seed >> 32));
    h = rs::hashStep(h, static_cast<uint32_t>(static_cast<uint64_t>(offset)));
    h = rs::hashStep(h, static_cast<uint32_t>(static_cast<uint64_t>(offset) >> 32));
    h = rs::hashStep(h, __float_as_uint(tempInv));
    h = rs::hashStep(h, __float_as_uint(c.multiplier));
    h = rs::hashStep(h, __float_as_uint(c.invCap));
    h = rs::hashStep(h, __float_as_uint(c.cap));
    for (int k = 0; k < kLanes; ++k)
    {
        h = rs::hashStep(h, v.rec ? static_cast<uint32_t>(v.ids[k]) : 0xFFFFFFFFu);
    }
    return h;
}

__device__ __forceinline__ uint32_t digestQ(RowView const& v)
{
    uint32_t h = rs::kHashInit;
    for (int k = 0; k < kLanes; ++k)
    {
        h = rs::hashStep(h, v.rec ? __float_as_uint(v.q[k]) : 0u);
    }
    return h;
}

//! The partials of every row combined in chunk order, the captures and the digests into words. One warp per row.
__global__ void __launch_bounds__(kCombineWarps * 32) rsMrFoldCombineKernel(FoldArgs const a)
{
    int const lane = threadIdx.x & 31;
    int const row = blockIdx.x * kCombineWarps + (threadIdx.x >> 5);
    if (row >= a.rows)
    {
        return; // the whole warp
    }
    float4 const* P = a.partials + static_cast<int64_t>(row) * a.chunks;
    float M = -FLT_MAX;
    for (int c = 0; c < a.chunks; ++c)
    {
        M = fmaxf(M, P[c].x);
    }
    float Z = 0.0f;
    float key = negInf();
    int id = INT_MAX;
    for (int c = 0; c < a.chunks; ++c)
    {
        float4 const p = P[c];
        Z = __fadd_rn(Z, __fmul_rn(p.y, __expf(__fsub_rn(p.x, M))));
        if (rs::better(p.z, __float_as_int(p.w), key, id))
        {
            key = p.z;
            id = __float_as_int(p.w);
        }
    }
    float const tempInv = tempInvOf(a.temperatures[row]);
    RowView const v = rowView(a.src, row);
    // Lanes 0..15 capture the record's candidates; lane 16 the draft of a stale row (K2 needs x_d when the draft is
    // not among the stale record's ids; captured on every stale row, which costs one load on one rank). The ballot
    // bit of lane 16 is its owner bit kOwnDraft. Non-stale rows: lane 16 owns nothing, word kWordXd stays 0.
    int const cid = (lane < kLanes && v.rec) ? v.ids[lane] : ((lane == kLanes && v.stale) ? v.d : -1);
    bool const owned = cid >= 0 && cid < a.vocab && cid >= a.shardBase && cid < a.shardBase + a.shard;
    RS_MR_CHECK(!owned || cid - a.shardBase < a.ldLocal, "capture load", row, cid);
    float const x = (owned && !v.pad)
        ? xOf(a.local[static_cast<int64_t>(row) * a.ldLocal + (cid - a.shardBase)], a.cap, tempInv)
        : 0.0f;
    unsigned const own = __ballot_sync(0xFFFFFFFFu, owned) & (kCaptureMask | kOwnDraft);
    float* w = a.words + static_cast<int64_t>(row) * kWords;
    if (lane < kLanes)
    {
        w[kWordX + lane] = x;
    }
    else if (lane == kLanes)
    {
        w[kWordXd] = x;
    }
    else if (lane == 31)
    {
        w[kWordM] = M;
        w[kWordZ] = Z;
        w[kWordKey] = key;
        w[kWordId] = __int_as_float(id);
        w[kWordOwn] = __uint_as_float(own);
        uint32_t hd = digestD(v, static_cast<uint64_t>(a.seeds[row]), static_cast<int64_t>(a.offsets[row]), tempInv, a.cap);
        if (a.kcap > 0)
        {
            // Every rank must apply the same filters (the filtered law and the collect depend on them).
            Filt const f = filtOf(a.topKs, a.topPs, a.minPs, row, a.vocab, a.kcap, v.pad);
            hd = rs::hashStep(hd, static_cast<uint32_t>(a.topKs != nullptr ? a.topKs[row] : 0));
            hd = rs::hashStep(hd, __float_as_uint(f.topP));
            hd = rs::hashStep(hd, __float_as_uint(f.minP));
            hd = rs::hashStep(hd, static_cast<uint32_t>(a.kcap));
        }
        w[kWordHD] = __uint_as_float(hd);
        w[kWordHQ] = __uint_as_float(digestQ(v));
    }
}

// ---- the collect round (filtered rows) -----------------------------------------------------------------------------

//! The k-th largest (with multiplicity) of the 16-bit keys the block visits through feed(visit), by two 8-bit
//! histogram passes (counts are integers: the result does not depend on the visiting order); -1 when fewer than k
//! keys are visited. Every thread of the block calls it (it synchronizes).
template <typename Feed>
__device__ int blockKthKey(Feed const& feed, int k, int* sHist, int* sSel)
{
    int prefix = 0;
    int need = k;
    for (int pass = 0; pass < 2; ++pass)
    {
        for (int b = threadIdx.x; b < 256; b += blockDim.x)
        {
            sHist[b] = 0;
        }
        __syncthreads();
        feed(
            [&](int key)
            {
                if (pass == 0)
                {
                    atomicAdd(&sHist[key >> 8], 1);
                }
                else if ((key >> 8) == prefix)
                {
                    atomicAdd(&sHist[key & 0xFF], 1);
                }
            });
        __syncthreads();
        if (threadIdx.x < 32)
        {
            int const lane = threadIdx.x;
            int h[8];
            int tot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                h[j] = sHist[lane * 8 + j];
                tot += h[j];
            }
            // incl = sum of the totals of lanes >= lane (bins >= 8 lane).
            int incl = tot;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const v = __shfl_down_sync(0xFFFFFFFFu, incl, off);
                if (lane + off < 32)
                {
                    incl += v;
                }
            }
            // The largest bin b whose count of keys in bins >= b reaches `need`.
            int run = incl - tot;
            int chosen = -1;
            int chosenAbove = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j)
            {
                if (chosen < 0 && run + h[j] >= need)
                {
                    chosen = lane * 8 + j;
                    chosenAbove = run;
                }
                run += h[j];
            }
            int best = chosen;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                best = max(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
            }
            if (best >= 0 && chosen == best)
            {
                sSel[0] = best;
                sSel[1] = chosenAbove;
            }
            else if (best < 0 && lane == 0)
            {
                sSel[0] = -1;
                sSel[1] = 0;
            }
        }
        __syncthreads();
        int const b = sSel[0];
        int const above = sSel[1];
        if (b < 0)
        {
            return -1; // block-uniform
        }
        need -= above;
        if (pass == 0)
        {
            prefix = b;
        }
        else
        {
            return (prefix << 8) | b;
        }
    }
    return -1;
}

struct CollectArgs
{
    //! This rank's logits [rows][ldLocal] BF16 (unit column stride); column j is global id shardBase + j.
    __nv_bfloat16 const* local{nullptr};
    int64_t ldLocal{0};
    int rows{0};
    int64_t shardBase{0};
    int64_t shard{0};
    int64_t vocab{0};
    Cap cap{};
    float const* temperatures{nullptr};
    int64_t const* seeds{nullptr};
    int64_t const* offsets{nullptr};
    RowSrc src{};
    int32_t const* topKs{nullptr};
    float const* topPs{nullptr};
    float const* minPs{nullptr};
    int kcap{0};
    //! The first round's gathered words [world][rows][kWords] (the global M of each row).
    float const* gathered{nullptr};
    int world{1};
    float* out{nullptr}; // [rows][collectWords(kcap)]
};

//! One CTA per row. Rows the filtered law does not decide get an empty header (k 0).
template <int THREADS>
__global__ void __launch_bounds__(THREADS) rsMrCollectKernel(CollectArgs const a)
{
    static_assert(THREADS % 32 == 0 && THREADS <= 1024, "CTA shape");
    constexpr int kWarps = THREADS / 32;
    __shared__ int sHist[256];
    __shared__ int sSel[2];
    __shared__ int sExcl[kLanes];
    __shared__ int sNExcl;
    __shared__ uint16_t sBufKey[kCollectBuf];
    __shared__ int sBufCol[kCollectBuf];
    __shared__ int sN;
    __shared__ int sWit;
    __shared__ int sNA;
    __shared__ int sNT;
    __shared__ float sTK[kWarps];
    __shared__ int sTI[kWarps];
    int const row = blockIdx.x;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const stride = collectWords(a.kcap);
    float* out = a.out + static_cast<int64_t>(row) * stride;
    RS_MR_CHECK(row < a.rows, "collect grid", row, a.rows);
    RowView const v = rowView(a.src, row);
    Filt const f = filtOf(a.topKs, a.topPs, a.minPs, row, a.vocab, a.kcap, v.pad);
    int const k = f.k;
    if (k == 0)
    {
        if (tid < kCWordList)
        {
            out[tid] = tid == kCWordTieId ? __int_as_float(INT_MAX) : 0.0f;
        }
        return;
    }
    // The row's global M (the decision's statement: fmaxf over the ranks in rank order).
    float M = -FLT_MAX;
    for (int r = 0; r < a.world; ++r)
    {
        M = fmaxf(M, a.gathered[(static_cast<int64_t>(r) * a.rows + row) * kWords + kWordM]);
    }
    float const tempInv = tempInvOf(a.temperatures[row]);
    uint64_t const seed = static_cast<uint64_t>(a.seeds[row]);
    uint64_t const sub = rs::raceSubseq(a.offsets[row]);
    // The record's ids in this shard: not sent (the decision reads them from the first round's captures), but counted
    // in the select like every other id.
    if (warp == 0)
    {
        int const id = (v.rec && lane < kLanes) ? v.ids[lane] : -1;
        bool const in = id >= 0 && id < a.vocab && id >= a.shardBase && id < a.shardBase + a.shard;
        unsigned const m = __ballot_sync(0xFFFFFFFFu, in);
        if (in)
        {
            sExcl[__popc(m & ((1u << lane) - 1u))] = id;
        }
        if (lane == 0)
        {
            sNExcl = __popc(m);
            sN = 0;
            sWit = -1;
            sNA = 0;
            sNT = 0;
        }
    }
    __syncthreads();
    int const nEx = sNExcl;
    uint16_t const* rowPtr = reinterpret_cast<uint16_t const*>(a.local) + static_cast<int64_t>(row) * a.ldLocal;
    bool const vec = (a.ldLocal & 3) == 0 && (reinterpret_cast<uintptr_t>(a.local) & 7) == 0;
    int64_t const nq = (a.shard + 3) >> 2;
    auto forEach = [&](auto const& fn)
    {
        for (int64_t q = tid; q < nq; q += THREADS)
        {
            int64_t const c0 = q * 4;
            if (vec && c0 + 4 <= a.shard)
            {
                RS_MR_CHECK(c0 + 4 <= a.ldLocal, "collect vector load", row, c0);
                uint2 const packed = __ldg(reinterpret_cast<uint2 const*>(rowPtr + c0));
                uint16_t const* e = reinterpret_cast<uint16_t const*>(&packed);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    fn(c0 + j, e[j]);
                }
            }
            else
            {
                for (int j = 0; j < 4; ++j)
                {
                    if (c0 + j < a.shard)
                    {
                        RS_MR_CHECK(c0 + j < a.ldLocal, "collect load", row, c0 + j);
                        fn(c0 + j, rowPtr[c0 + j]);
                    }
                }
            }
        }
    };
    // Pass 1: each thread's largest key; the k-th largest of those bounds the shard's k-th largest key from below.
    int myMax = -1;
    forEach([&](int64_t, uint16_t b) { myMax = max(myMax, keyOf(b)); });
    int f0 = blockKthKey([&](auto const& visit)
        {
            if (myMax >= 0)
            {
                visit(myMax);
            }
        },
        k, sHist, sSel);
    f0 = f0 < 0 ? 0 : f0;
    // Pass 2: every id with key >= f0 into the buffer; the largest key of the others.
    int myWit = -1;
    forEach(
        [&](int64_t col, uint16_t b)
        {
            int const key = keyOf(b);
            if (key < 0)
            {
                return;
            }
            if (key >= f0)
            {
                int const s = atomicAdd(&sN, 1);
                if (s < kCollectBuf)
                {
                    sBufKey[s] = static_cast<uint16_t>(key);
                    sBufCol[s] = static_cast<int>(col);
                }
            }
            else
            {
                myWit = max(myWit, key);
            }
        });
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        myWit = max(myWit, __shfl_xor_sync(0xFFFFFFFFu, myWit, off));
    }
    if (lane == 0 && myWit >= 0)
    {
        atomicMax(&sWit, myWit);
    }
    __syncthreads();
    int const n = sN;
    int const witKey = sWit;
    bool const slow = n > kCollectBuf;
    int const nb = slow ? 0 : n;
    // The shard's exact k-th largest key: from the buffer (it holds every key >= f0, and f0 is at most that key), or
    // by the radix select over the whole shard when the buffer overflowed.
    int const kkey = slow ? blockKthKey(
                         [&](auto const& visit)
                         {
                             forEach(
                                 [&](int64_t, uint16_t b)
                                 {
                                     int const key = keyOf(b);
                                     if (key >= 0)
                                     {
                                         visit(key);
                                     }
                                 });
                         },
                         k, sHist, sSel)
                          : blockKthKey(
                              [&](auto const& visit)
                              {
                                  for (int i = tid; i < nb; i += THREADS)
                                  {
                                      visit(static_cast<int>(sBufKey[i]));
                                  }
                              },
                              k, sHist, sSel);
    if (kkey < 0)
    {
        // Fewer than k non-NaN ids in the shard (a NaN row: the decision takes its non-finite path).
        if (tid < kCWordList)
        {
            out[tid] = tid == kCWordTieId ? __int_as_float(INT_MAX)
                                          : (tid == kCWordFlags ? __int_as_float(kCollectFew)
                                                                : (tid == kCWordK ? __int_as_float(k) : 0.0f));
        }
        return;
    }
    // t_r = the k-th largest w (x and __expf are non-decreasing in the key, so it is w of the k-th largest key).
    float const t = wOfBits(bitsOfKey(kkey), a.cap, tempInv, M);
    // Ids outside the buffer have w <= w(witKey); if that reaches t, ties or exp collisions extend past the buffer.
    bool const sweep = slow || (witKey >= 0 && wOfBits(bitsOfKey(witKey), a.cap, tempInv, M) >= t);
    float tieKey = negInf();
    int tieId = INT_MAX;
    int const listCap = a.kcap - 1;
    auto classify = [&](int64_t col, float w)
    {
        int const id = static_cast<int>(a.shardBase + col);
        for (int i = 0; i < nEx; ++i)
        {
            if (sExcl[i] == id)
            {
                return;
            }
        }
        if (w > t)
        {
            int const s = atomicAdd(&sNA, 1);
            if (s < listCap)
            {
                out[kCWordList + 2 * s] = w;
                out[kCWordList + 2 * s + 1] = __int_as_float(id);
            }
        }
        else if (w == t)
        {
            atomicAdd(&sNT, 1);
            // The group's race winner: the smallest logE (every member has the same w), ties to the lower id.
            float const key = -rs::logE(seed, sub, id);
            if (rs::better(key, id, tieKey, tieId))
            {
                tieKey = key;
                tieId = id;
            }
        }
    };
    if (sweep)
    {
        forEach(
            [&](int64_t col, uint16_t b)
            {
                if (keyOf(b) >= 0)
                {
                    classify(col, wOfBits(b, a.cap, tempInv, M));
                }
            });
    }
    else
    {
        for (int i = tid; i < nb; i += THREADS)
        {
            classify(sBufCol[i], wOfBits(bitsOfKey(sBufKey[i]), a.cap, tempInv, M));
        }
    }
    warpBest(tieKey, tieId);
    if (lane == 0)
    {
        sTK[warp] = tieKey;
        sTI[warp] = tieId;
    }
    __syncthreads();
    if (tid == 0)
    {
        float key = sTK[0];
        int id = sTI[0];
        for (int w = 1; w < kWarps; ++w)
        {
            if (rs::better(sTK[w], sTI[w], key, id))
            {
                key = sTK[w];
                id = sTI[w];
            }
        }
        int const na = sNA;
        int const flags = (slow ? kCollectSlow : 0) | (sweep ? kCollectSweep : 0) | (na > listCap ? kCollectOverflow : 0);
        out[kCWordT] = t;
        out[kCWordNA] = __int_as_float(min(na, listCap));
        out[kCWordNT] = __int_as_float(sNT);
        out[kCWordTieE] = id != INT_MAX ? -key : 0.0f;
        out[kCWordTieId] = __int_as_float(id);
        out[kCWordFlags] = __int_as_float(flags);
        out[kCWordK] = __int_as_float(k);
        out[kCWordK + 1] = 0.0f;
    }
}

// ---- K2: the decision -------------------------------------------------------------------------------------------

struct DecideArgs
{
    float const* gathered{nullptr}; // [world][rows][kWords], rank order
    int world{1};
    int rows{0};
    int64_t vocab{0};
    RowSrc src{};
    int64_t const* seeds{nullptr};   // [rows]
    int64_t const* offsets{nullptr}; // [rows]
    //! Optional per-row sampling filters (stock disabled spellings: top_k <= 0 or >= vocab, top_p >= 1, min_p <= 0).
    int32_t const* topKs{nullptr};
    float const* topPs{nullptr};
    float const* minPs{nullptr};
    //! Tests only: the accept uniforms [rows] instead of the Philox draws.
    float const* forceUa{nullptr};
    //! 1: positions after the emitted token are -1 (flashinfer chain_speculative_sampling's output convention).
    int maskTail{1};
    int32_t* outTokens{nullptr}; // [B][8]
    int32_t* emit{nullptr};      // [B] accepted drafts (num_accepted = emit + 1)
    int32_t* rowInfo{nullptr};   // optional [rows][4]
    unsigned long long* counters{nullptr};
    //! Filtered graphs (kcap > 0): the collect round's gathered words [world][rows][collectWords(kcap)], the filtered
    //! decision's per-row results [rows][2] and its candidate capacity per row (filtCandidates).
    float const* gathered2{nullptr};
    int kcap{0};
    float4* rowF{nullptr};
    int candCap{0};
};

__device__ __forceinline__ void countAdd(unsigned long long* counters, int index, unsigned long long n = 1ull)
{
    if (counters != nullptr)
    {
        atomicAdd(counters + index, n);
    }
}

//! Record the code and detail, make them visible, trap (RS_MR_TRAP=0: nothing; the caller has counted).
__device__ __forceinline__ void fail(unsigned long long* counters, int code, long long detail)
{
#if RS_MR_TRAP
    if (counters != nullptr)
    {
        counters[kCTrapCode] = static_cast<unsigned long long>(code);
        counters[kCTrapDetail] = static_cast<unsigned long long>(detail);
        __threadfence_system();
    }
    __trap();
#else
    (void) counters;
    (void) code;
    (void) detail;
#endif
}

//! The filtered decision's candidate capacity per row: every rank's list and tie group, plus the record's captures.
__host__ __device__ constexpr int filtCandidates(int world, int kcap)
{
    return world * kcap + kLanes;
}

//! Dynamic shared memory of rsMrFiltDecideKernel for `cand` candidates (8 words per candidate).
__host__ __device__ constexpr size_t filtDecideSmem(int cand)
{
    return static_cast<size_t>(cand) * 8u * sizeof(float);
}

//! One CTA per row the filtered law decides (other rows return at once). Writes rowF[2 row .. 2 row + 1] =
//! {threshold, Z_kept, residual key, residual id bits}, {plain key, plain id bits, flags bits, kept ids bits}.
__global__ void __launch_bounds__(kFiltDecideThreads) rsMrFiltDecideKernel(DecideArgs const a)
{
    constexpr int kWarps = kFiltDecideThreads / 32;
    extern __shared__ float sDyn[];
    int const cap = a.candCap;
    float* cw = sDyn;                                       // w
    int* cid = reinterpret_cast<int*>(sDyn + cap);          // id
    int* cm = reinterpret_cast<int*>(sDyn + 2 * cap);       // multiplicity (tie groups: their count)
    float* ce = sDyn + 3 * cap;                             // tie groups: the winner's logE
    float* cq = sDyn + 4 * cap;                             // record captures: q
    int* ck = reinterpret_cast<int*>(sDyn + 5 * cap);       // 0 list, 1 record capture, 2 tie group
    int* kidx = reinterpret_cast<int*>(sDyn + 6 * cap);     // selected / kept candidates
    int* sorted = reinterpret_cast<int*>(sDyn + 7 * cap);   // kept, by (w desc, id asc); reused for the masses
    __shared__ int sNC;
    __shared__ int sNK;
    __shared__ int sCnt;
    __shared__ unsigned sTk;
    __shared__ int sPfirst;
    __shared__ int sP;
    __shared__ int sKeptIds;
    __shared__ int sBad;
    __shared__ float sRK[kWarps];
    __shared__ int sRI[kWarps];
    __shared__ float sPK[kWarps];
    __shared__ int sPI[kWarps];
    int const row = blockIdx.x;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const W = a.world;
    RowView const v = rowView(a.src, row);
    Filt const f = filtOf(a.topKs, a.topPs, a.minPs, row, a.vocab, a.kcap, v.pad);
    int const k = f.k;
    if (k == 0)
    {
        return;
    }
    int const stride2 = collectWords(a.kcap);
    auto g1 = [&](int r) { return a.gathered + (static_cast<int64_t>(r) * a.rows + row) * kWords; };
    auto g2 = [&](int r) { return a.gathered2 + (static_cast<int64_t>(r) * a.rows + row) * stride2; };
    // M and Z with the decision's statements (rank order).
    float M = -FLT_MAX;
    for (int r = 0; r < W; ++r)
    {
        M = fmaxf(M, g1(r)[kWordM]);
    }
    float Z = 0.0f;
    bool mNaN = false;
    int flagsOr = 0;
    bool kBad = false;
    float tmax = 0.0f;
    for (int r = 0; r < W; ++r)
    {
        float const m = g1(r)[kWordM];
        mNaN = mNaN || !(m == m);
        Z = __fadd_rn(Z, __fmul_rn(g1(r)[kWordZ], __expf(__fsub_rn(m, M))));
        flagsOr |= __float_as_int(g2(r)[kCWordFlags]);
        kBad = kBad || __float_as_int(g2(r)[kCWordK]) != k;
        tmax = fmaxf(tmax, g2(r)[kCWordT]);
    }
    float const kNegInf = negInf();
    // A NaN logit poisons the row (the decision's non-finite path, as for unfiltered rows); a shard with fewer than k
    // non-NaN ids on a finite row, a list overflow or ranks that disagree on k are inconsistent (refused).
    bool const poison = mNaN || !(M > kNegInf && M < -kNegInf) || !(Z >= 1.0f && Z < -kNegInf);
    bool const bad = !poison && (kBad || (flagsOr & (kCollectOverflow | kCollectFew)) != 0);
    if (poison || bad)
    {
        // Non-finite rows take the decision's non-finite path (token 0 here); an inconsistent collect is refused.
        if (tid == 0)
        {
            a.rowF[2 * row] = make_float4(0.0f, Z, kNegInf, __int_as_float(INT_MAX));
            a.rowF[2 * row + 1] = make_float4(kNegInf, __int_as_float(INT_MAX), __int_as_float(bad ? kRowFBad : 0),
                __int_as_float(0));
        }
        return;
    }
    if (tid == 0)
    {
        sNC = 0;
        sNK = 0;
        sCnt = 0;
        sTk = 0u;
        sPfirst = INT_MAX;
        sP = 0;
        sKeptIds = 0;
        sBad = 0;
    }
    __syncthreads();
    // ---- the candidates: every rank's list and tie group, then the record's captures (deduplicated).
    for (int r = 0; r < W; ++r)
    {
        float const* g = g2(r);
        int const na = __float_as_int(g[kCWordNA]);
        int const nt = __float_as_int(g[kCWordNT]);
        int const total = na + (nt > 0 ? 1 : 0);
        for (int j = tid; j < total; j += kFiltDecideThreads)
        {
            int const s = atomicAdd(&sNC, 1);
            if (s >= cap)
            {
                atomicOr(&sBad, 1);
                continue;
            }
            if (j < na)
            {
                cw[s] = g[kCWordList + 2 * j];
                cid[s] = __float_as_int(g[kCWordList + 2 * j + 1]);
                cm[s] = 1;
                ce[s] = 0.0f;
                ck[s] = 0;
            }
            else
            {
                cw[s] = g[kCWordT];
                cid[s] = __float_as_int(g[kCWordTieId]);
                cm[s] = nt;
                ce[s] = g[kCWordTieE];
                ck[s] = 2;
            }
            cq[s] = 0.0f;
        }
    }
    if (v.rec && tid < kLanes)
    {
        int const id = v.ids[tid];
        bool dup = false;
        for (int j = 0; j < tid; ++j)
        {
            dup = dup || v.ids[j] == id;
        }
        int owners = 0;
        int ownerR = 0;
        for (int r = 0; r < W; ++r)
        {
            if (((__float_as_uint(g1(r)[kWordOwn]) >> tid) & 1u) != 0u)
            {
                ++owners;
                ownerR = r;
            }
        }
        if (!dup && id >= 0 && id < a.vocab && owners == 1)
        {
            float const x = g1(ownerR)[kWordX + tid];
            int const s = atomicAdd(&sNC, 1);
            if (s < cap)
            {
                cw[s] = __expf(__fsub_rn(x, M));
                cid[s] = id;
                cm[s] = 1;
                ce[s] = 0.0f;
                cq[s] = v.q[tid];
                ck[s] = 1;
            }
            else
            {
                atomicOr(&sBad, 1);
            }
        }
    }
    __syncthreads();
    int const n = min(sNC, cap);
    // ---- top_k: the k-th largest w over the multiset of ids with w >= floor (min_p), 0 if fewer than k survive
    // (findThreshold byCount). Every id with w >= max_r t_r is a candidate (counted with its multiplicity), and the
    // k-th largest is at least max_r t_r, so the candidates decide it.
    float const floorW = f.needMinP ? f.minP : 0.0f;
    float const lo = fmaxf(floorW, tmax);
    int myCnt = 0;
    for (int i = tid; i < n; i += kFiltDecideThreads)
    {
        myCnt += cw[i] >= floorW ? cm[i] : 0;
        if (cw[i] >= lo)
        {
            kidx[atomicAdd(&sNK, 1)] = i;
        }
    }
    atomicAdd(&sCnt, myCnt);
    __syncthreads();
    int const nSel = sNK;
    if (sCnt >= k)
    {
        for (int ii = tid; ii < nSel; ii += kFiltDecideThreads)
        {
            int const i = kidx[ii];
            float const wi = cw[i];
            int ge = 0;
            for (int jj = 0; jj < nSel; ++jj)
            {
                int const j = kidx[jj];
                ge += cw[j] >= wi ? cm[j] : 0;
            }
            if (ge >= k)
            {
                atomicMax(&sTk, __float_as_uint(wi)); // w >= 0: the bit order is the value order
            }
        }
    }
    __syncthreads();
    float const tk = __uint_as_float(sTk);
    float thr = f.needMinP ? fmaxf(f.minP, tk) : tk;
    // ---- the surviving set {w >= thr} (all candidates when thr is 0), sorted by (w desc, id asc).
    if (tid == 0)
    {
        sNK = 0;
    }
    __syncthreads();
    for (int i = tid; i < n; i += kFiltDecideThreads)
    {
        if (!(thr > 0.0f) || cw[i] >= thr)
        {
            kidx[atomicAdd(&sNK, 1)] = i;
        }
    }
    __syncthreads();
    int const m = sNK;
    for (int ii = tid; ii < m; ii += kFiltDecideThreads)
    {
        int const i = kidx[ii];
        float const wi = cw[i];
        int const di = cid[i];
        int rank = 0;
        for (int jj = 0; jj < m; ++jj)
        {
            int const j = kidx[jj];
            rank += (cw[j] > wi || (cw[j] == wi && cid[j] < di)) ? 1 : 0;
        }
        sorted[rank] = i;
    }
    __syncthreads();
    // ---- masses in sorted order: cum[p] = sum of the first p + 1 (a tie group: count * w), warp 0, fixed order.
    // cum is kept in kidx's storage (kidx is no longer needed).
    float* cum = reinterpret_cast<float*>(kidx);
    if (warp == 0)
    {
        float carry = 0.0f;
        for (int base = 0; base < m; base += 32)
        {
            int const p = base + lane;
            float val = 0.0f;
            if (p < m)
            {
                int const i = sorted[p];
                val = cm[i] == 1 ? cw[i] : __fmul_rn(static_cast<float>(cm[i]), cw[i]);
            }
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                float const u = __shfl_up_sync(0xFFFFFFFFu, val, off);
                if (lane >= off)
                {
                    val = __fadd_rn(val, u);
                }
            }
            val = __fadd_rn(val, carry);
            if (p < m)
            {
                cum[p] = val;
            }
            carry = __shfl_sync(0xFFFFFFFFu, val, 31);
        }
    }
    __syncthreads();
    // ---- top_p over the surviving mass: the largest w-level t with mass(w >= t) > top_p * surviving
    // (findThreshold byMass's firing rule; a level's mass includes all of its ties).
    if (f.needTopP && m > 0)
    {
        float const target = __fmul_rn(f.topP, cum[m - 1]);
        for (int p = tid; p < m; p += kFiltDecideThreads)
        {
            bool const last = p == m - 1 || cw[sorted[p + 1]] != cw[sorted[p]];
            if (last && cum[p] > target)
            {
                atomicMin(&sPfirst, p);
            }
        }
        __syncthreads();
        if (sPfirst < m)
        {
            thr = fmaxf(thr, cw[sorted[sPfirst]]);
        }
    }
    // ---- kept = the sorted prefix with w >= thr; Z_kept = its mass.
    int myP = 0;
    int myIds = 0;
    for (int p = tid; p < m; p += kFiltDecideThreads)
    {
        bool const in = !(thr > 0.0f) || cw[sorted[p]] >= thr;
        myP += in ? 1 : 0;
        myIds += in ? cm[sorted[p]] : 0;
    }
    atomicAdd(&sP, myP);
    atomicAdd(&sKeptIds, myIds);
    __syncthreads();
    int const P = sP;
    float const zk = P > 0 ? cum[P - 1] : 0.0f;
    // ---- the races over the kept set (one logE per id; a tie group's winner carries its own).
    uint64_t const seed = static_cast<uint64_t>(a.seeds[row]);
    uint64_t const sub = rs::raceSubseq(a.offsets[row]);
    float rk = kNegInf;
    int ri = INT_MAX;
    float pk = kNegInf;
    int pi = INT_MAX;
    for (int p = tid; p < P; p += kFiltDecideThreads)
    {
        int const i = sorted[p];
        float const w = cw[i];
        int const id = cid[i];
        float const e = ck[i] == 2 ? ce[i] : rs::logE(seed, sub, id);
        float const plain = w > 0.0f ? __fsub_rn(logf(w), e) : kNegInf;
        if (rs::better(plain, id, pk, pi))
        {
            pk = plain;
            pi = id;
        }
        // Residual max(p - q, 0) Z_kept; the record's draft has none (a rejection means q_d Z_kept > w_d).
        float const r = (ck[i] == 1 && id == v.d) ? 0.0f : fmaxf(__fsub_rn(w, __fmul_rn(cq[i], zk)), 0.0f);
        float const res = r > 0.0f ? __fsub_rn(logf(r), e) : kNegInf;
        if (rs::better(res, id, rk, ri))
        {
            rk = res;
            ri = id;
        }
    }
    warpBest(pk, pi);
    warpBest(rk, ri);
    if (lane == 0)
    {
        sPK[warp] = pk;
        sPI[warp] = pi;
        sRK[warp] = rk;
        sRI[warp] = ri;
    }
    __syncthreads();
    if (tid == 0)
    {
        for (int w = 1; w < kWarps; ++w)
        {
            if (rs::better(sPK[w], sPI[w], sPK[0], sPI[0]))
            {
                sPK[0] = sPK[w];
                sPI[0] = sPI[w];
            }
            if (rs::better(sRK[w], sRI[w], sRK[0], sRI[0]))
            {
                sRK[0] = sRK[w];
                sRI[0] = sRI[w];
            }
        }
        // Z_kept >= 1 for a finite row (w = 1 exactly at the argmax, always kept); anything else is inconsistent.
        bool const fbad = sBad != 0 || !(zk >= 1.0f && zk < -kNegInf);
        int const flags = ((flagsOr & (kCollectSlow | kCollectSweep)) != 0 ? kRowFSlow : 0) | (fbad ? kRowFBad : 0);
        a.rowF[2 * row] = make_float4(thr, zk, sRK[0], __int_as_float(sRI[0]));
        a.rowF[2 * row + 1] = make_float4(sPK[0], __int_as_float(sPI[0]), __int_as_float(flags), __int_as_float(sKeptIds));
    }
}

//! Grid B (one CTA per request), block 256: warp t decides row 8 b + t.
__global__ void __launch_bounds__(kDecideThreads) rsMrDecideKernel(DecideArgs const a)
{
    __shared__ int sTok[kRowsPerRequest];
    __shared__ int sMatch[kRowsPerRequest];
    __shared__ int sRefuse[kRowsPerRequest];
    __shared__ int sNaN[kRowsPerRequest];
    __shared__ int sStale[kRowsPerRequest];
    __shared__ int sEmit;
    float const kNegInf = negInf();
    int const b = blockIdx.x;
    int const t = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const row = b * kRowsPerRequest + t;
    int const W = a.world;
    RS_MR_CHECK(row < a.rows && W >= 1 && W <= kMaxWorld, "decide row", row, W);

    // ---- the ranks' words (lane r holds rank r's)
    float Mr = -FLT_MAX, Zr = 0.0f, Kr = kNegInf;
    int Ir = INT_MAX;
    uint32_t Or = 0u, Dr = 0u, Qr = 0u;
    if (lane < W)
    {
        float const* g = a.gathered + (static_cast<int64_t>(lane) * a.rows + row) * kWords;
        Mr = g[kWordM];
        Zr = g[kWordZ];
        Kr = g[kWordKey];
        Ir = __float_as_int(g[kWordId]);
        Or = __float_as_uint(g[kWordOwn]);
        Dr = __float_as_uint(g[kWordHD]);
        Qr = __float_as_uint(g[kWordHQ]);
    }
    float M = -FLT_MAX;
    bool mNaN = false;
    for (int r = 0; r < W; ++r)
    {
        float const m = __shfl_sync(0xFFFFFFFFu, Mr, r);
        mNaN = mNaN || !(m == m);
        M = fmaxf(M, m);
    }
    float Z = 0.0f;
    float koff = kNegInf;
    int ioff = INT_MAX;
    for (int r = 0; r < W; ++r)
    {
        float const m = __shfl_sync(0xFFFFFFFFu, Mr, r);
        float const z = __shfl_sync(0xFFFFFFFFu, Zr, r);
        float const k = __shfl_sync(0xFFFFFFFFu, Kr, r);
        int const i = __shfl_sync(0xFFFFFFFFu, Ir, r);
        Z = __fadd_rn(Z, __fmul_rn(z, __expf(__fsub_rn(m, M))));
        if (rs::better(k, i, koff, ioff))
        {
            koff = k;
            ioff = i;
        }
    }
    uint32_t const d0 = __shfl_sync(0xFFFFFFFFu, Dr, 0);
    uint32_t const q0 = __shfl_sync(0xFFFFFFFFu, Qr, 0);
    bool const dBad = __ballot_sync(0xFFFFFFFFu, lane < W && Dr != d0) != 0u;
    bool const qBad = __ballot_sync(0xFFFFFFFFu, lane < W && Qr != q0) != 0u;

    // ---- the row
    RowView const v = rowView(a.src, row);
    bool const rsRow = v.rec;
    int const d = v.d;
    // A padding row is never filtered / refused (its law is irrelevant: outputs never kept; zeroed logits).
    Filt const fl = filtOf(a.topKs, a.topPs, a.minPs, row, a.vocab, a.kcap, v.pad);
    bool const filtered = fl.any;
    // fRow: the filtered law decides the row (rsMrFiltDecideKernel's results); a filtered row outside it is refused.
    bool const fRow = fl.k > 0;
    bool const refusedFilter = filtered && !fRow;
    float4 const fa = fRow ? a.rowF[2 * row] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 const fb = fRow ? a.rowF[2 * row + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float const thrF = fa.x;
    int const fFlags = fRow ? __float_as_int(fb.z) : 0;
    bool const fBad = (fFlags & kRowFBad) != 0;
    int const id = (rsRow && lane < kLanes) ? v.ids[lane] : -1;
    float const qv = (rsRow && lane < kLanes) ? v.q[lane] : 0.0f;
    bool const has = lane < kLanes && id >= 0 && id < a.vocab;
    // The capture of candidate lane `lane` from the one rank that owns it (lane kLanes: bit kOwnDraft, the draft of
    // a stale row).
    int owners = 0;
    int ownerR = 0;
    for (int r = 0; r < W; ++r)
    {
        uint32_t const o = __shfl_sync(0xFFFFFFFFu, Or, r);
        if (((o >> lane) & 1u) != 0u)
        {
            ++owners;
            ownerR = r;
        }
    }
    float x = kNegInf;
    if (has && owners == 1)
    {
        x = a.gathered[(static_cast<int64_t>(ownerR) * a.rows + row) * kWords + kWordX + lane];
    }
    bool const claimsBad = __ballot_sync(0xFFFFFFFFu, has && owners != 1) != 0u;
    uint64_t const seed = static_cast<uint64_t>(a.seeds[row]);
    int64_t const off = a.offsets[row];
    float const logE = has ? rs::logE(seed, rs::raceSubseq(off), id) : 0.0f;
    float ua = 0.0f;
    if (lane == 0)
    {
        ua = a.forceUa != nullptr ? a.forceUa[row] : rs::unif(rs::Ph(seed, rs::acceptSubseq(off), 0).x);
    }
    ua = __shfl_sync(0xFFFFFFFFu, ua, 0);

    // ---- the decision (s2RsDrawKernel's warp-0 body; q_d = 0 on the draft's lane: the stock rule u q < p)
    // A filtered row normalizes by its kept mass; a draft outside the kept set has p_d = 0.
    float const Zp = fRow ? fa.y : Z;
    auto kept = [&](float wv) { return !fRow || !(thrF > 0.0f) || wv >= thrF; };
    float const w = has ? __expf(__fsub_rn(x, M)) : 0.0f;
    float const qZ = has ? __fmul_rn(qv, Zp) : 0.0f;
    uint32_t const hit = __ballot_sync(0xFFFFFFFFu, has && id == d);
    int const kd = hit != 0u ? __ffs(hit) - 1 : -1;
    // A stale record (valid 2) without the draft: the stock rule with q_d = 0 ("Stale records"). Warp-uniform. x_d
    // comes from the one rank whose owner bit kOwnDraft is set (lane kLanes counted them in the loop above).
    bool const staleRule = rsRow && v.stale && kd < 0;
    int const ownersD = __shfl_sync(0xFFFFFFFFu, owners, kLanes);
    int const ownerD = __shfl_sync(0xFFFFFFFFu, ownerR, kLanes);
    bool const dClaimsBad = staleRule && ownersD != 1;
    float xd = kNegInf;
    if (staleRule && ownersD == 1)
    {
        xd = a.gathered[(static_cast<int64_t>(ownerD) * a.rows + row) * kWords + kWordXd];
    }
    // w_d = exp(x_d - M) with the statements of w above (the stock fold's / fused probability's __expf(x - max)).
    float const wStale = staleRule ? __expf(__fsub_rn(xd, M)) : 0.0f;
    uint32_t const peers = __match_any_sync(0xFFFFFFFFu, has ? id : -(lane + 2));
    bool const dupAny = __ballot_sync(0xFFFFFFFFu, has && __popc(peers) > 1) != 0u;
    bool const rangeOk = __ballot_sync(0xFFFFFFFFu, lane < kLanes && rsRow && !(id >= -1 && id < a.vocab)) == 0u;
    bool const qOk = __ballot_sync(0xFFFFFFFFu, has && !(qv >= 0.0f && qv < -kNegInf)) == 0u;
    bool const poison = mNaN || !(M > kNegInf && M < -kNegInf) || !(Z >= 1.0f && Z < -kNegInf)
        || __ballot_sync(0xFFFFFFFFu, has && !(w == w)) != 0u || !(wStale == wStale);
    int const kdc = kd < 0 ? 0 : kd;
    float const wd = __shfl_sync(0xFFFFFFFFu, w, kdc);
    float const qZd = __shfl_sync(0xFFFFFFFFu, qZ, kdc);
    // The stock probability of the stale row's draft: p = w * scale, scale = 1 / keptMass (fusedSamplingKernelsCommon
    // .cuh:1053 / :1075, IEEE statements: the sampler library is built without fast-math, so the product keeps a
    // denormal: a normal w_d below Z * FLT_MIN gives a denormal p_d).
    float const pStale = kept(wStale) ? __fmul_rn(wStale, __fdiv_rn(1.0f, Zp)) : 0.0f;
    int reason = kUsable;
    if (refusedFilter)
    {
        reason = kFiltered;
    }
    else if (fBad)
    {
        reason = kFiltBad;
    }
    else if (rsRow && kd < 0 && !staleRule)
    {
        // The served draft is always one of its record's 16 ids: a valid record without it is inconsistent
        // (refused whatever the logits). A stale record (staleRule) is an older step's: not a bug.
        reason = kDraftNotInRecord;
    }
    else if (poison)
    {
        // A NaN logit (padding rows are zeroed, so this is a real row): stock's probability row is NaN.
        reason = kNonFinite;
    }
    else if (!rsRow)
    {
        reason = kKind;
    }
    else if (dBad)
    {
        reason = kDigestD;
    }
    else if (claimsBad || dClaimsBad)
    {
        reason = kClaims;
    }
    else if (qBad)
    {
        reason = kQdiv;
    }
    else if (dupAny || !rangeOk || !qOk)
    {
        reason = kDup;
    }
    bool const usable = reason == kUsable;
    bool const refused = reason == kFiltered || reason == kDraftNotInRecord || reason == kFiltBad;
    // Stale rule: stock's u * q_d < p_d with q_d = 0. Stock's chain (flashinfer ChainSpeculativeSampling; rs_fast's
    // bitwise copy rsx_chain.cu builds with -use_fast_math too) compares with ftz: a denormal p_d reads as 0 and
    // 0 < 0 rejects. So accepted iff p_d >= FLT_MIN (accepting any p_d > 0 would let a normal w_d with a denormal
    // p_d diverge from the real chain). The threshold is on the product, not on u.
    bool const acc = usable && (staleRule ? pStale >= FLT_MIN : (kept(wd) && __fmul_rn(ua, qZd) < wd));
    float kc = kNegInf;
    if (usable && !acc)
    {
        // The residual: rho(c) = e^M max(w_c - q_c Z, 0), rho(d) = 0; off the candidates rho = e^x (K1's race).
        // A stale-rule row (kd = -1) has every candidate's max(w_c - q_c Z, 0) and d off the candidates (in K1's race
        // with e^x_d: its residual p_d - 0, which is 0 in FP32 when the row rejects).
        float const r = lane == kd ? 0.0f : fmaxf(__fsub_rn(w, qZ), 0.0f);
        kc = has && r > 0.0f ? __fsub_rn(__fadd_rn(logf(r), M), logE) : kNegInf;
    }
    else if (rsRow)
    {
        // Strict with a record: the plain race; K1 excluded this row's candidates, so they enter here.
        kc = has ? __fsub_rn(x, logE) : kNegInf;
    }
    kc = kc == kc ? kc : kNegInf;
    float key = kc;
    // A lane without a finite key carries no id: a row with no finite entry at all falls back to token 0.
    int kid = (has && kc > kNegInf) ? id : INT_MAX;
    if (lane == kLanes)
    {
        key = koff;
        kid = ioff;
    }
    warpBest(key, kid);
    if (fRow)
    {
        // The filtered row's races ran over its kept set: the residual race on a rejection, else the plain race.
        bool const useRes = usable && !acc;
        key = useRes ? fa.z : fb.x;
        kid = useRes ? __float_as_int(fa.w) : __float_as_int(fb.y);
        kid = key > kNegInf ? kid : INT_MAX;
    }
    int out = acc ? d : kid;
    bool const fallback = !(out >= 0 && out < a.vocab);
    if (fallback)
    {
        out = 0;
    }
    bool const nonFinite = reason == kNonFinite;
    bool match = v.t < kPos && !nonFinite && (usable ? acc : (!fallback && out == d));
    if (refused)
    {
        out = -1;
        match = false;
    }
    if (lane == 0)
    {
        sTok[t] = out;
        sMatch[t] = match ? 1 : 0;
        sRefuse[t] = refused ? 1 : 0;
        sNaN[t] = nonFinite ? 1 : 0;
        sStale[t] = staleRule && usable ? 1 : 0;
        if (a.rowInfo != nullptr)
        {
            int32_t* ri = a.rowInfo + static_cast<int64_t>(row) * 4;
            ri[0] = out;
            ri[1] = (acc ? kFlagAcc : 0) | (usable ? kFlagUsable : 0) | (rsRow ? kFlagRecord : 0)
                | (poison ? kFlagPoison : 0) | (fallback ? kFlagFallback : 0) | (filtered ? kFlagFiltered : 0)
                | (match ? kFlagMatch : 0) | (reason == kDraftNotInRecord ? kFlagNotInRecord : 0)
                | (staleRule ? kFlagStale : 0);
            ri[2] = reason;
            ri[3] = kd;
        }
        unsigned long long* const c = a.counters;
        countAdd(c, kCRows);
        if (fallback)
        {
            countAdd(c, kCFallback);
        }
        if (v.slotBad && t == 0)
        {
            countAdd(c, kCSlotOob);
        }
        if (v.pad)
        {
            countAdd(c, kCPadRows);
        }
        if (nonFinite)
        {
            countAdd(c, kCNonFinite);
        }
        if (v.t < kPos)
        {
            switch (reason)
            {
            case kUsable:
                countAdd(c, kCRsRows);
                countAdd(c, acc ? kCAccepts : kCRejects);
                if (staleRule)
                {
                    countAdd(c, kCStaleFirstRows);
                    if (!acc)
                    {
                        countAdd(c, kCStaleFirstRejects);
                    }
                }
                else if (qZd == 0.0f)
                {
                    countAdd(c, kCQzero);
                }
                break;
            case kKind: countAdd(c, kCStrictKind); break;
            case kQdiv: countAdd(c, kCStrictQdiv); break;
            case kDup: countAdd(c, kCStrictDup); break;
            default: break;
            }
        }
        if (refusedFilter)
        {
            countAdd(c, kCFiltered);
            fail(c, kTrapFiltered, row);
        }
        if (fRow)
        {
            countAdd(c, kCFiltRows);
            if ((fFlags & kRowFSlow) != 0)
            {
                countAdd(c, kCFiltSlow);
            }
            if (fBad)
            {
                countAdd(c, kCFiltBad);
                fail(c, kTrapFiltBad, row);
            }
        }
        if (dBad)
        {
            // Counted on every row; a padding row (never kept, its params from the dummy slot) never traps.
            countAdd(c, kCDigestD);
            if (!v.pad)
            {
                fail(c, kTrapDigestD, row);
            }
        }
        if (rsRow && (claimsBad || dClaimsBad) && !refusedFilter)
        {
            // dClaimsBad: a stale-rule row whose draft column no rank, or several, captured (a draft outside
            // [0, vocab) or overlapping shards): the same invariant as a candidate's.
            countAdd(c, kCClaims);
            fail(c, kTrapClaims, row);
        }
        if (reason == kDraftNotInRecord)
        {
            countAdd(c, kCDraftNotInRecord);
            fail(c, kTrapDraftNotInRecord, row);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        bool anyRefused = false;
        bool anyStale = false;
        for (int r = 0; r < kRowsPerRequest; ++r)
        {
            anyRefused = anyRefused || sRefuse[r] != 0;
            anyStale = anyStale || sStale[r] != 0;
        }
        int e = 0;
        while (e < kPos && sMatch[e] != 0)
        {
            ++e;
        }
        // The chain reaches a NaN row (stock would emit garbage there) iff every row before the first one matched.
        int firstNaN = kRowsPerRequest;
        for (int r = kRowsPerRequest - 1; r >= 0; --r)
        {
            firstNaN = sNaN[r] != 0 ? r : firstNaN;
        }
        bool const nanReached = firstNaN < kRowsPerRequest && e == firstNaN;
        // Default build: a reached NaN row is a deterministic rejection at e = firstNaN; sTok[e] already holds the
        // row's plain race over its finite entries (K1 skips NaN elements, K2 re-adds the finite candidates; 0 when
        // none). Test build: the request is refused like the other refusals.
#if RS_MR_TRAP
        bool const refuseReq = anyRefused;
#else
        bool const refuseReq = anyRefused || nanReached;
#endif
        // A refused request: emit -1 (num_accepted 0), every token -1; the caller hands it to the built-in path.
        sEmit = refuseReq ? -1 : e;
        a.emit[b] = sEmit;
        countAdd(a.counters, kCRequests);
        if (b == 0)
        {
            countAdd(a.counters, kCSteps);
            if (a.kcap > 0)
            {
                countAdd(a.counters, kCFiltSteps);
            }
        }
        if (refuseReq)
        {
            countAdd(a.counters, kCRefused);
        }
        if (nanReached)
        {
            countAdd(a.counters, kCNonFiniteReached);
        }
        if (anyStale)
        {
            countAdd(a.counters, kCStaleFirstRequests);
        }
    }
    __syncthreads();
    if (threadIdx.x < kRowsPerRequest)
    {
        int const e = sEmit;
        a.outTokens[static_cast<int64_t>(b) * kRowsPerRequest + threadIdx.x]
            = (e < 0 || (a.maskTail != 0 && static_cast<int>(threadIdx.x) > e)) ? -1 : sTok[threadIdx.x];
    }
}

} // namespace rsmr
