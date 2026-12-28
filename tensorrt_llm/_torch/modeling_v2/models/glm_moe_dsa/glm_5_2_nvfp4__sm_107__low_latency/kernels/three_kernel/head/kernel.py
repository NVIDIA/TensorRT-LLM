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
"""Head of the GLM-5.2 MoE block under TP8, as one kernel (the unit form of the Kimi K3 MoE head).

Per TP rank and decode row the head of the block is

    logits        = x @ gate_w.T                                        [256 experts]
    score         = sigmoid(logits) + bias, sigmoid(v) = 0.5 tanh(v / 2) + 0.5
    ids, weights  = top 8 of score (ties: the smaller expert), weights (score - bias) * scale / sum of the eight
    codes, sf     = NVFP4 of x under the routed experts' global input scale
    h             = SwiGLU of x @ gate_up_w.T                           [256: this rank's shared hidden row]

for the routed-expert kernel (ids, weights, codes, sf) and the tail kernel (h) behind it on the stream. The
kernel releases its dependents with its first instruction; those kernels poll the words below, not this
grid's end.

Products. The tensor cores multiply BF16 operands 16 elements of K at a time, and one such MMA takes 21 to 27
ns whatever its other dimensions are (up to 64 columns), so the 768 weight rows (9.4 MB) want many SMs. A unit
CTA owns eight weight rows with their whole K in shared memory, laid out as 128 MMA rows = (16 segments of K)
x (8 rows): segment ``j`` of a row is multiplied by column ``j`` of the token operand, which holds that
segment of the token. One MMA advances every segment of every row by 16 elements, 24 MMAs finish the CTA's
eight dot products, and no partial sums pass between CTAs: the column of an MMA row's own segment holds its
part, the other columns are never read. Units ``0 .. 31`` are the router rows, units ``32 .. 95`` the shared
expert's rows (four gate rows and their four up rows per unit, finished as ``g * sigmoid(g) * u`` on the
products rounded to BF16, in the FP32 operations of the staircase's Triton ``silu_and_mul`` behind its BF16
GEMM: see ``ptx.swiglu_bf16``). The 96 units are one
wave of CTAs: no CTA has a second unit. All tokens are one pass over the weights: ``16 * pow2ceil(T)`` columns
an MMA (16 to 128; 128 columns cost an MMA more than 64, but less than a second pass of 64, which repeats the
copy of the tokens, the MMAs' wait and the read-out).

Hand-overs inside the grid. A router CTA publishes its rows' results into ``aux``, a cache line per token of
its own (stores of several SMs to one line reach its readers one after the other): a router row as an 8-byte
word (score - bias, score), the first half the FP32 ``(sigmoid + bias) - bias`` that the staircase's router
weighs an expert by. A host CTA per token, which holds no weights, polls the token's 256 words, 16 bytes a
load (an SM serves only a few L2 loads per nanosecond), and selects the top eight: the best scores of 16
groups of 16 experts bound the eighth best score from below, the rows at or above the bound are the
candidates, and a warp per candidate counts the candidates ahead of it. A polled word is empty (0x80000000 in
its lower half: ``score - bias`` is never -0, as ``score`` >= ``bias`` once rounded) until stored, and its one
reader empties it again before the kernel ends.

Hand-overs to the kernels behind (see the block's interface spec).
* Routing (I1). The lane that has ranked an expert among the eight stores its word of ``route_ids`` at once:
  the id (bits 0-9) and the call's tag (bits 26-31), the weight's bits zero. The weights need the sum of the
  eight ``score - bias`` and a quotient each; the words with them (id, the weight's BF16 bits in bits 10-25, tag) go
  to ``route_idw``, in the same places. A word is stored whole: nothing is fenced, the reader polls the words
  themselves. A token's eight places are in the order of the ranking (the best first).
* Activations (I2). Twelve warps of a token's host quantize the token's row, a group of 16 elements a lane, in
  the FP32 operations of ``fp4_quantize(x, gsf, 16, False, False)``: the E4M3 scale
  ``e4m3(gsf * (amax * rcp(6)))`` and the E2M1 codes of ``x * rcp(f32(scale) * rcp(gsf))``, with ``rcp`` the
  approximate reciprocal; a group of zeros has scale 0 and zero codes. Codes [tokens, 3072] (two a byte, the
  element of even index in the low four bits) and scales [tokens, 384], row-major. Every warp fences what it
  stored (a fence orders only the stores of the thread that executes it), and behind a barrier over those
  warps word ``t`` of ``x_ready`` takes the tag: one word per token, stored by the token's host.
* Shared hidden rows (I3). A shared unit's CTA stores its four elements of ``h`` of every token (8 bytes a
  token), fences, and stores the tag into its word of ``h_ready``: one word per shared unit (64).
Nothing empties the words of the three hand-overs: a word keeps a call's tag until a later call stores it, so
a call's tag differs from the tag of every earlier call whose words still stand among those it stores.

The post-attention hop (``hop``). With it the block's input arrives as this rank's attention-output partial
(``shard``) and the residual, and the head is the block's first kernel. Unit ``u`` holds columns ``[64 u, 64 u +
64)`` of the hop: warp ``t`` the row of token ``t``, a lane two columns (4 bytes); the unit's other warps copy its
weights meanwhile (a CTA that starts late does both at once). Behind the grid dependency wait the lane stores its
two partial elements (each -0.0 as +0.0) through the multicast mapping into slot ``rank`` of the row in every
rank's copy of the partial slots ``[sets, T_MAX, 8, H]``, polls its word in the eight slots of its copy
(system-scope loads, the warp's lanes together, until no word is 0x80000000, the empty pattern), empties them
again (their one reader) and adds them in rank order in FP32; the sum rounded to BF16, the residual added in BF16
is ``residual_out``, which the lane stores. The warp's sum of its squares, behind a fence of every lane, goes with
the tag into word ``(t, u)`` of ``sq_words`` (the FP32 bits low, the tag high; a cache line each, as 96 SMs store
and poll them). Every CTA that needs a token's ``x`` (all units, the token's host) polls the token's 96 words with
a warp, sums them in one order (the same bits everywhere) and computes ``x = (residual_out * rsqrt(sum / H +
eps)) * gamma`` in BF16 from the token's ``residual_out`` row as it copies it: the units into their token operand,
the host's quantizing lanes for their NVFP4 groups (they also store ``x``). Consecutive calls on a GPU use
different sets of slots: a rank stores into a set again only behind a later call of every rank (the tail between
them waits for every rank's routed rows), by when each rank has emptied it.

Order of memory accesses. The weights and the bias are read before ``griddepcontrol.wait``; the tokens ``x``
only after it, with volatile loads (a plain load may be moved ahead of the wait); ``aux`` is polled after it.
Every CTA calls ``griddepcontrol.launch_dependents`` with its first instruction.

Weights that leave the L2 first (``w_evict``). A step's weights pass through the L2 once; loaded with the
eviction priority "evict first" they then make room for themselves, not for what the kernels behind read
again. A thread then copies 32 bytes a load, both 16-byte chunks of a step of four of the unit's rows (the
assembler takes the priority on 32-byte loads only), so the weights start on 32-byte boundaries. Everything
the kernel stores has the same bits.

The kernel has no FP64 operation (on Rubin a CTA with FP64 arithmetic delays the CTAs around it): the weights
are the FP32 ``((score - bias) * scale) / sum`` of the staircase's router, the sum in its order
(((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)) over the places), each operation rounded to nearest.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cutlass_dsl import Float32, Int32, Int64

from . import ptx

HID, EXPERTS, TOPK = 6144, 256, 8
I_S = 256  # this rank's width of the shared expert's hidden rows (2048 over the 8 ranks)
FP4_GROUP = 16  # elements per NVFP4 scale
N_GROUPS = HID // FP4_GROUP
T_MAX = 8
N_STAMPS = 16
THREADS = 768  # a thread per 16-byte chunk of a weight row
WARPS = THREADS // 32
ROWS = 8  # weight rows of a unit CTA
SEGS = 16  # segments of K: ROWS * SEGS = 128 MMA rows
STEPS = HID // (16 * SEGS)  # MMAs of a pass of a unit CTA
ROW_CHUNKS = HID // 8  # 16-byte chunks of a row: one per thread
SEG_CHUNKS = ROW_CHUNKS // SEGS
G_ROUTER = EXPERTS // ROWS  # router units
SH = I_S // 4  # shared units: four gate rows and their up rows
UNITS = G_ROUTER + SH
HOP_COLS = HID // UNITS  # columns of a unit's share of the post-attention hop
SQ_STRIDE = 16  # 8-byte words from one sum-of-squares word to the next: a cache line each
DBG_W = EXPERTS + 2 * I_S  # FP32 products a token: the logits, the gate rows, the up rows
EMPTY_I32 = -2147483648
EMPTY64 = -9223372034707292160  # 0x8000000080000000 as a signed 64-bit integer
INT_MIN = -2147483648
INT_MAX = 2147483647
RANKS = 8  # TP ranks of the post-attention hop (``hop``)
EMPTY_W = -2147483648  # 0x80000000: an empty 32-bit word of the hop's slots
# Operands in shared memory are unswizzled K-major: core matrices of 8 rows by 16 bytes. Two core matrices hold
# the 16 elements of a step, KA apart; the next eight rows follow GS on; a step's rows end PAD short of the
# next step. The 16 and 32 bytes beyond the dense 128 and step size put the 16-byte chunks that the lanes of a
# warp store at once (adjacent chunks of a row: two per step) into different shared-memory banks; dense, every
# other lane would hit the same bank and the copy takes three times as long. Where a thread copies both chunks
# of a step (``w_evict``), the lanes of a warp store adjacent steps at once, and the weight operand's steps end
# PAD_X4 short of the next for the same reason.
KA, GS, PAD, PAD_X4 = 144, 272, 32, 16
ISSUERS = 2  # warps that issue MMAs, each into accumulators of its own: one warp alone leaves the tensor core idle
KEY_ROW = ROWS * 8  # bytes of a token in a router CTA's block of ``aux``: a cache line
KEY_BLOCK = T_MAX * KEY_ROW
AUX_BYTES = G_ROUTER * KEY_BLOCK
KPT = 2  # router rows per polling lane: one 16-byte load
FW = EXPERTS // (32 * KPT)  # warps of a host that poll the token's router rows
QW = N_GROUPS // 32  # warps of a host that quantize the token's row: a group a lane
GROUPS = 2 * KPT * FW  # groups of 16 experts whose best scores bound the eighth best
CMAX = 64  # most candidates the fast selection ranks
assert THREADS == ROW_CHUNKS and STEPS % ISSUERS == 0 and ROW_CHUNKS % (2 * SEGS) == 0
assert FW + QW <= WARPS and TOPK <= GROUPS <= 32 and FW + ISSUERS <= WARPS


def _pow2ceil(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _sel(c, a, b):
    return Int32(cutlass.select_(c, Int32(a), Int32(b)))


def _sel64(c, a, b):
    return Int64(cutlass.select_(c, Int64(a), Int64(b)))


def _self(c, a, b):
    return Float32(cutlass.select_(c, Float32(a), Float32(b)))


def _lo(w: Int64):
    return Int32(w & Int64(0xFFFFFFFF))


def _hi(w: Int64):
    return Int32((w >> 32) & Int64(0xFFFFFFFF))


def _pack(lo: Int32, hi: Int32):
    return (Int64(lo) & Int64(0xFFFFFFFF)) | (Int64(hi) << 32)


def _unpack2(w: Int32):
    """The two BF16 of a 32-bit word as FP32."""
    return [ptx.bits_f32(w << 16), ptx.bits_f32(w & Int32(-65536))]


def _no_negative_zero32(w: Int32) -> Int32:
    """``w`` with each of its two BF16 that is -0.0 replaced by +0.0."""
    lo = w & Int32(0xFFFF)
    hi = w & Int32(-65536)
    lo = _sel(lo == Int32(0x8000), 0, lo)
    hi = _sel(hi == Int32(-2147483648), 0, hi)
    return hi | lo


def _unpack4(w: Int64):
    """The four BF16 of an 8-byte word as FP32: a BF16 is the high half of the FP32 of the same value."""
    lo, hi = _lo(w), _hi(w)
    return [
        ptx.bits_f32(lo << 16),
        ptx.bits_f32(lo & Int32(-65536)),
        ptx.bits_f32(hi << 16),
        ptx.bits_f32(hi & Int32(-65536)),
    ]


def _pick(vals, sl, tpc, t):
    """Of the warp's four segments' columns of token ``t``, the one of this lane's segment ``sl``."""
    lo_pair = _sel((sl & 1) != 0, vals[tpc + t], vals[t])
    hi_pair = _sel((sl & 1) != 0, vals[3 * tpc + t], vals[2 * tpc + t])
    return ptx.bits_f32(_sel((sl & 2) != 0, hi_pair, lo_pair))


def _picks(vals, sl, tpc):
    return [_pick(vals, sl, tpc, t) for t in range(tpc)]


def _bfly(v, off):
    if isinstance(v, Float32):
        return ptx.bfly_f32(v, off)
    return ptx.bfly_i32(v, off)


def _hop_rrms(sq_words, row, lane, tag, eps_bits):
    """rsqrt(mean + eps) of a row from its 96 tagged words (polled by the whole warp), in one order everywhere."""
    base = sq_words.toint() + Int64(row * UNITS * SQ_STRIDE * 8)
    wv = ptx.make_poll_tag(3)(
        [base + Int64((lane + 32 * k) * SQ_STRIDE * 8) for k in range(3)], tag
    )
    p = ptx.add_rn(
        ptx.add_rn(ptx.bits_f32(_lo(wv[0])), ptx.bits_f32(_lo(wv[1]))), ptx.bits_f32(_lo(wv[2]))
    )
    return ptx.rsqrt(_warp_sum(p) / Float32(HID) + ptx.bits_f32(eps_bits))


def _hop_x8(w2, gv, rr):
    """Eight elements of x = (r * rr) * gamma in BF16 from two 8-byte words of residual_out."""
    rv = _unpack4(w2[0]) + _unpack4(w2[1])
    xs = [
        ptx.bf16x2_bits(
            ptx.mul_rn(ptx.mul_rn(rv[2 * i], rr), gv[2 * i]),
            ptx.mul_rn(ptx.mul_rn(rv[2 * i + 1], rr), gv[2 * i + 1]),
        )
        for i in range(4)
    ]
    return [_pack(xs[0], xs[1]), _pack(xs[2], xs[3])]


def _warp_sum(v):
    """Sum over a warp in the order of a cooperative-groups reduce: butterflies 16, 8, 4, 2, 1."""
    for off in (16, 8, 4, 2, 1):
        v = v + _bfly(v, off)
    return v


def _better(h, e, bh, be):
    """Whether key (h, e) is ahead of (bh, be): the larger score, then the smaller expert."""
    return (h > bh) | ((h == bh) & (e < be))


def _key(score_bits):
    """A score's FP32 bits as a signed integer of the same order."""
    return score_bits ^ ((score_bits >> 31) & Int32(0x7FFFFFFF))


class GlmMoeHead:
    """One compiled variant: ``tokens`` rows.

    ``dbg`` also writes the FP32 products ([tokens, 768]: logits, then the shared expert's gate rows, then its
    up rows) for tests, ``prof`` the stamps of a bench ([GRID, N_STAMPS] int64). ``aux`` (``AUX_BYTES``, every
    32-bit word 0x80000000 before the first call) is the kernel's own between its CTAs; calls that share it
    must not overlap. ``sms`` is the number of SMs: the grid is one wave of CTAs. ``w_evict``: the weights are
    loaded with the L2 eviction priority "evict first" (see the module docstring).
    """

    def __init__(
        self,
        tokens: int,
        *,
        pdl: bool = True,
        prof: bool = False,
        dbg: bool = False,
        sms: int = 148,
        w_evict: int = 0,
        hop: bool = False,
        part: str = "all",
        l2pf: bool = False,
    ):
        assert 1 <= tokens <= T_MAX
        self.T = tokens
        self.pdl, self.prof, self.dbg = pdl, prof, dbg
        # ``hop``: the post-attention hop of the block's input runs in the kernel (see the module docstring).
        self.hop = bool(hop)
        self.TPC = _pow2ceil(tokens)  # token columns per segment: every token is in the one pass
        self.N = SEGS * self.TPC  # columns of an MMA: 16 to 128
        self.FINW = -(-tokens // 4)  # warps that finish the rows: four tokens (32 lanes) a warp
        self.TMEM_COLS = max(32, self.N * ISSUERS)
        self.WX4 = bool(w_evict)
        assert not (self.hop and self.WX4), "hop has no w_evict variant"
        self.HOP_COPY_THREADS = (
            THREADS - 32 * self.T
        )  # warps T .. copy a unit's weights while warps 0 .. T - 1 hop
        self.HOP_COPY_ROUNDS = -(-ROW_CHUNKS // self.HOP_COPY_THREADS)
        self.A_PAD = PAD_X4 if self.WX4 else PAD
        self.A_STEP = SEGS * GS + self.A_PAD  # bytes of a step of the weight operand (128 MMA rows)
        self.A_BYTES = STEPS * self.A_STEP
        self.B_STEP = (
            self.N // 8 * GS + PAD
        )  # the token operand: per step N / 8 groups of eight columns
        self.B_BYTES = STEPS * self.B_STEP
        if part == "pack":
            # ("pack": hosts only, the operands are not used)
            self.A_BYTES = self.B_BYTES = 128
        # Dynamic shared memory of a CTA: the operands, then the readers' sums and the hosts' small buffers.
        self.SMEM = (
            self.A_BYTES
            + self.B_BYTES
            + 4 * 32 * self.TPC
            + 16
            + 16
            + 4 * 32
            + 16
            + 4 * CMAX * 3
            + 4 * TOPK * 2
            + 4 * 64
        )
        # ``part``: "all" (every unit and a host per token), "router" (the router units and the hosts: no h) or
        # "shared" (the shared-expert units alone, unit u = CTA + G_ROUTER: h and h_ready only), for a block that
        # runs the shared expert's gate_up on a stream of its own; "pack" (the hosts alone: the routing words from
        # a routing the hop computed, and the NVFP4 x), for a block whose hop ranks the experts.
        assert part in ("all", "router", "shared", "pack")
        assert part == "all" or not self.hop, "hop needs the whole head"
        self.PART = part
        assert not l2pf or part == "pack"
        self.L2PF = bool(l2pf)
        self.C = {"all": UNITS, "router": G_ROUTER, "shared": SH, "pack": 0}[part]  # unit CTAs
        self.U0 = G_ROUTER if part == "shared" else 0  # unit of CTA 0
        self.HS = 0 if part == "shared" else tokens  # host CTAs: one per token
        self.GRID = self.C + self.HS
        assert self.GRID <= sms, f"{self.GRID} CTAs are more than one wave on {sms} SMs"

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        gate_w: cute.Pointer,
        bias: cute.Pointer,
        gu_w: cute.Pointer,
        aux: cute.Pointer,
        route_ids: cute.Pointer,
        route_idw: cute.Pointer,
        x_codes: cute.Pointer,
        x_sf: cute.Pointer,
        x_ready: cute.Pointer,
        h: cute.Pointer,
        h_ready: cute.Pointer,
        dbg: cute.Pointer,
        stamps: cute.Pointer,
        shard: cute.Pointer,
        residual: cute.Pointer,
        gamma: cute.Pointer,
        residual_out: cute.Pointer,
        pxch: cute.Pointer,
        pxch_mc: cute.Pointer,
        sq_words: cute.Pointer,
        routing: cute.Pointer,
        scale_bits: Int32,
        tag: Int32,
        gsf_bits: Int32,
        pset_off: Int32,
        rank: Int32,
        eps_bits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            gate_w,
            bias,
            gu_w,
            aux,
            route_ids,
            route_idw,
            x_codes,
            x_sf,
            x_ready,
            h,
            h_ready,
            dbg,
            stamps,
            shard,
            residual,
            gamma,
            residual_out,
            pxch,
            pxch_mc,
            sq_words,
            routing,
            scale_bits,
            tag,
            gsf_bits,
            pset_off,
            rank,
            eps_bits,
        ).launch(
            grid=(self.GRID, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        gate_w: cute.Pointer,
        bias: cute.Pointer,
        gu_w: cute.Pointer,
        aux: cute.Pointer,
        route_ids: cute.Pointer,
        route_idw: cute.Pointer,
        x_codes: cute.Pointer,
        x_sf: cute.Pointer,
        x_ready: cute.Pointer,
        h: cute.Pointer,
        h_ready: cute.Pointer,
        dbg: cute.Pointer,
        stamps: cute.Pointer,
        shard: cute.Pointer,
        residual: cute.Pointer,
        gamma: cute.Pointer,
        residual_out: cute.Pointer,
        pxch: cute.Pointer,
        pxch_mc: cute.Pointer,
        sq_words: cute.Pointer,
        routing: cute.Pointer,
        scale_bits: Int32,
        tag: Int32,
        gsf_bits: Int32,
        pset_off: Int32,
        rank: Int32,
        eps_bits: Int32,
    ):
        T, TPC, N, C = self.T, self.TPC, self.N, self.C
        tidx, _, _ = cute.arch.thread_idx()
        # The grid is one wave of CTAs: the unit CTAs, then a host per token.
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = utils.SmemAllocator()
        sA = smem.allocate_tensor(
            element_type=Int64, layout=cute.make_layout((self.A_BYTES // 8,)), byte_alignment=128
        )
        sB = smem.allocate_tensor(
            element_type=Int64, layout=cute.make_layout((self.B_BYTES // 8,)), byte_alignment=128
        )
        red = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((32 * TPC,)), byte_alignment=16
        )
        bar = smem.allocate_tensor(
            element_type=Int64, layout=cute.make_layout((2,)), byte_alignment=16
        )
        hold = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )
        # A host: the groups' best scores, the bound and the number of candidates, the candidates (score,
        # expert, sigmoid), the eight selected (expert, sigmoid), and each warp's best of a fallback round.
        gm = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((32,)), byte_alignment=16
        )
        bnd = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )
        cand = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((CMAX * 3,)), byte_alignment=16
        )
        sel = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((TOPK * 2,)), byte_alignment=16
        )
        wbest = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((32 * 2,)), byte_alignment=16
        )
        st = cute.make_tensor(
            cute.recast_ptr(stamps, dtype=cutlass.Int64),
            cute.make_layout((self.GRID, N_STAMPS), stride=(N_STAMPS, 1)),
        )
        dbg_t = cute.make_tensor(
            cute.recast_ptr(dbg, dtype=Float32),
            cute.make_layout((T, DBG_W), stride=(DBG_W, 1)),
        )
        aux_a = aux.toint()
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                st[bidx, 0] = ptx.globaltimer()
        if warp == WARPS - 1:
            cute.arch.griddepcontrol_launch_dependents()

        if bidx < C:
            # ================================================================================ a unit CTA
            if warp == 0:
                ptx.tmem_alloc(hold.iterator.toint(), Int32(self.TMEM_COLS))
                ptx.tc_fence_before()
            if tidx == 0:
                cute.arch.mbarrier_init(bar.iterator, ISSUERS)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            ptx.tc_fence_after()
        tbase = hold[0]
        a_base = sA.iterator.toint()
        b_base = sB.iterator.toint()
        # Thread i copies the 16-byte chunk i of each of a unit's eight rows: a warp's load covers whole cache
        # lines. MMA row segment * 8 + row; chunk i is step (i % 48) / 2 of segment i / 48.
        seg = tidx // SEG_CHUNKS
        rem = tidx % SEG_CHUNKS
        if cutlass.const_expr(self.WX4):
            # With ``w_evict`` thread i copies both chunks of step i % 384 of four of the unit's rows, 0-3 or 4-7.
            w_step = tidx % (ROW_CHUNKS // 2)
            w_row = (tidx // (ROW_CHUNKS // 2)) * 4
            w_off = w_step * 32
            a_dst = (
                a_base
                + (w_step % (SEG_CHUNKS // 2)) * self.A_STEP
                + (w_step // (SEG_CHUNKS // 2)) * GS
                + 16 * w_row
            )
        else:
            w_off = tidx * 16
            a_dst = a_base + (rem >> 1) * self.A_STEP + seg * GS + (rem & 1) * KA
        # The same thread loads chunk i of every token: column segment * tokens + token of the token operand.
        xa = x.toint() + Int64(tidx * 16)
        xd = (
            b_base
            + (rem >> 1) * self.B_STEP
            + ((seg * TPC) >> 3) * GS
            + ((seg * TPC) & 7) * 16
            + (rem & 1) * KA
        )

        if bidx < C:
            u = bidx + self.U0
            is_router = u < G_ROUTER
            # ------------------------------------------------------------ weights to shared memory
            # A shared unit: gate rows 4 s .. 4 s + 3, then their up rows, I_S rows on.
            w_base = _sel64(
                is_router,
                gate_w.toint() + Int64(u) * (ROWS * HID * 2),
                gu_w.toint() + Int64(u - G_ROUTER) * (4 * HID * 2),
            )
            src = w_base + Int64(w_off)
            jump = _sel64(is_router, 0, (I_S - 4) * (HID * 2))
            if cutlass.const_expr(self.hop):
                # Warps 0 .. T - 1 pass the grid dependency wait at once and run the hop of the unit's columns;
                # the other warps copy the weights meanwhile (a late CTA does both at the same time).
                g_w = ptx.ld_x2(gamma.toint() + Int64(tidx * 16))
                if warp >= T:
                    hj = tidx - 32 * T
                    for k in cutlass.range_constexpr(self.HOP_COPY_ROUNDS):
                        c = hj + k * self.HOP_COPY_THREADS
                        if c < ROW_CHUNKS:
                            c_seg = c // SEG_CHUNKS
                            c_rem = c % SEG_CHUNKS
                            c_dst = (
                                a_base + (c_rem >> 1) * self.A_STEP + c_seg * GS + (c_rem & 1) * KA
                            )
                            c_src = w_base + Int64(c * 16)
                            for r in cutlass.range_constexpr(ROWS):
                                wv = ptx.ld_x2(c_src + r * (HID * 2) + jump * (r // 4))
                                ptx.st_sh_x2(c_dst + 16 * r, wv[0], wv[1])
                    if cutlass.const_expr(self.prof):
                        cute.arch.barrier(barrier_id=13, number_of_threads=self.HOP_COPY_THREADS)
                        if tidx == 32 * T:
                            if sA[(self.A_BYTES - self.A_PAD) // 8 - 1] != Int64(
                                0x7FF0123456789ABC
                            ):
                                st[bidx, 1] = ptx.globaltimer()
                else:
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_wait()
                    if cutlass.const_expr(self.prof):
                        if tidx == 0:
                            st[bidx, 2] = ptx.globaltimer()
                    # ---------------------------------------------------- the hop of the unit's 64 columns
                    # Warp t: row t; lane l: columns 64 u + 2 l and the next (4 bytes). The partial (each -0.0 as
                    # +0.0) into slot ``rank`` of every rank's copy (multicast), the eight slots polled together,
                    # emptied again (their one reader), summed in rank order in FP32 and rounded to BF16, the
                    # residual added in BF16: residual_out. The warp's sum of its squares goes to word (t, u) of
                    # ``sq_words`` with the tag, behind a fence of every lane's residual_out.
                    hc = Int64(u * HOP_COLS + 2 * lane)
                    ra = (Int64(warp * HID) + hc) * 2
                    pw = _no_negative_zero32(ptx.ld_sys_u32(shard.toint() + ra))
                    slot0 = (Int64(pset_off) + Int64(warp * RANKS * HID) + hc) * 2
                    ptx.st_u32(pxch_mc.toint() + slot0 + Int64(rank) * (HID * 2), pw)
                    rw = ptx.ld_sys_u32(residual.toint() + ra)
                    srcs = [pxch.toint() + slot0 + Int64(r * HID * 2) for r in range(RANKS)]
                    vals = ptx.make_poll_u32(RANKS)(srcs)
                    for r in cutlass.range_constexpr(RANKS):
                        ptx.st_u32(srcs[r], Int32(EMPTY_W))
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    for r in cutlass.range_constexpr(RANKS):
                        fr = _unpack2(vals[r])
                        a0 = ptx.add_rn(a0, fr[0])
                        a1 = ptx.add_rn(a1, fr[1])
                    sw = _unpack2(ptx.bf16x2_bits(a0, a1))
                    rv = _unpack2(rw)
                    res_w = ptx.bf16x2_bits(ptx.add_rn(sw[0], rv[0]), ptx.add_rn(sw[1], rv[1]))
                    ptx.st_u32(residual_out.toint() + ra, res_w)
                    rf = _unpack2(res_w)
                    sq = _warp_sum(ptx.add_rn(ptx.mul_rn(rf[0], rf[0]), ptx.mul_rn(rf[1], rf[1])))
                    ptx.fence_gpu()
                    ptx.warp_sync()
                    if lane == 0:
                        ptx.st_release_gpu_u64(
                            sq_words.toint() + Int64((warp * UNITS + u) * SQ_STRIDE * 8),
                            _pack(ptx.f32_bits(sq), tag),
                        )
                    if cutlass.const_expr(self.prof):
                        if tidx == 0:
                            st[bidx, 7] = ptx.globaltimer()
                    red[warp] = _hop_rrms(sq_words, warp, lane, tag, eps_bits)
                # The first lanes of warp 0 finish the rows: lane = token * 8 + row; their biases.
                bias_r = ptx.ld_f32(
                    bias.toint() + Int64(_sel(is_router, u * ROWS + lane % ROWS, 0)) * 4
                )
                cute.arch.sync_threads()
                if cutlass.const_expr(self.prof):
                    if tidx == 0:
                        st[bidx, 12] = ptx.globaltimer()
            else:
                if cutlass.const_expr(self.WX4):
                    w_src = src + Int64(w_row) * (HID * 2) + jump * Int64(w_row // 4)
                    for r in cutlass.range_constexpr(ROWS // 2):
                        wx = ptx.ld_x4_evict_first(w_src + r * (HID * 2))
                        ptx.st_sh_x2(a_dst + 16 * r, wx[0], wx[1])
                        ptx.st_sh_x2(a_dst + KA + 16 * r, wx[2], wx[3])
                else:
                    for r in cutlass.range_constexpr(ROWS):
                        wv = ptx.ld_x2(src + r * (HID * 2) + jump * (r // 4))
                        ptx.st_sh_x2(a_dst + 16 * r, wv[0], wv[1])
                # The first lanes of warp 0 finish the rows: lane = token * 8 + row; their biases.
                bias_r = ptx.ld_f32(
                    bias.toint() + Int64(_sel(is_router, u * ROWS + lane % ROWS, 0)) * 4
                )
                if cutlass.const_expr(self.prof):
                    # A stamp is behind an event only if it depends on a value that exists after it: here a word
                    # that the last warp copied.
                    cute.arch.sync_threads()
                    if tidx == 0:
                        if sA[(self.A_BYTES - self.A_PAD) // 8 - 1] != Int64(0x7FF0123456789ABC):
                            st[bidx, 1] = ptx.globaltimer()
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.prof):
                    if tidx == 0:
                        st[bidx, 2] = ptx.globaltimer()

            # -------------------------------------------------------- tokens to shared memory
            xv = []
            if cutlass.const_expr(self.hop):
                # x = (residual_out * rrms) * gamma of the thread's chunk, from the units' residual_out rows.
                gv = _unpack4(g_w[0]) + _unpack4(g_w[1])
                for t in cutlass.range_constexpr(T):
                    rw2 = ptx.ld_vol_x2(
                        residual_out.toint() + Int64(t * HID * 2) + Int64(tidx * 16)
                    )
                    xv.append(_hop_x8(rw2, gv, red[t]))
            else:
                for t in cutlass.range_constexpr(T):
                    xv.append(ptx.ld_vol_x2(xa + Int64(t * HID * 2)))
            for t in cutlass.range_constexpr(T):
                ptx.st_sh_x2(xd + 16 * t, xv[t][0], xv[t][1])
            # The tensor cores read the operands that the threads stored: every writer fences them.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    if sB[(self.B_BYTES - PAD) // 8 - 1] != Int64(0x7FF0123456789ABC):
                        st[bidx, 3] = ptx.globaltimer()
            # -------------------------------------------------------- two threads issue the MMAs
            if (warp >= 4) & (warp < 4 + ISSUERS):
                if lane == 0:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    ptx.tc_fence_after()
                    iss = warp - 4
                    a_desc = ptx.smem_desc(a_base, KA, GS) + Int64(iss * (self.A_STEP // 16))
                    b_desc = ptx.smem_desc(b_base, KA, GS) + Int64(iss * (self.B_STEP // 16))
                    idesc = Int32(ptx.instr_desc(128, N))
                    tcol = tbase + iss * N
                    for s in cutlass.range_constexpr(STEPS // ISSUERS):
                        ptx.mma_bf16(
                            tcol,
                            a_desc + Int64(s * ISSUERS * (self.A_STEP // 16)),
                            b_desc + Int64(s * ISSUERS * (self.B_STEP // 16)),
                            idesc,
                            Int32(min(s, 1)),
                        )
                    cute.nvgpu.tcgen05.commit(bar.iterator)
                ptx.warp_sync()
            # -------------------------------------------------------- four warps read the accumulators
            if warp < 4:
                # Every reading thread waits for the MMAs. (Not one thread with a barrier for the others: a
                # barrier counts whole warps, so the lanes of a warp that one thread left for a wait pass
                # it without that thread whenever the compiler lets the two paths run apart.)
                cute.arch.mbarrier_wait(bar.iterator, 0)
                ptx.tc_fence_after()
                # Warp w holds segments 4 w .. 4 w + 3: lane = segment * 8 + row. Its columns of them.
                sl = lane // ROWS
                parts = []
                for i in cutlass.range_constexpr(ISSUERS):
                    vals = ptx.make_tmem_ld(4 * TPC)(
                        tbase + ((warp * 32) << 16) + i * N + warp * 4 * TPC
                    )
                    parts.append(_picks(vals, sl, TPC))
                for t in cutlass.range_constexpr(T):
                    v = parts[0][t]
                    for i in cutlass.range_constexpr(1, ISSUERS):
                        v = v + parts[i][t]
                    v = v + _bfly(v, 16)
                    v = v + _bfly(v, 8)
                    if lane < ROWS:
                        red[(warp * ROWS + lane) * TPC + t] = v
                ptx.tc_fence_before()
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                if warp < self.FINW:
                    # Lane = token * 8 + row of the warp's four tokens: warp w finishes tokens 4 w .. 4 w + 3.
                    r2 = lane % ROWS
                    tok = warp * 4 + lane // ROWS
                    live = tok < T
                    t2c = _sel(live, tok, 0)
                    tot = Float32(0.0)
                    for qq in cutlass.range_constexpr(4):
                        tot = tot + red[(qq * ROWS + r2) * TPC + t2c]
                    if cutlass.const_expr(self.prof):
                        # Not right behind the tensor-memory loads: a lane-dependent branch there has the
                        # compiler duplicate those warp-wide instructions into its arms.
                        if lane == 0:
                            if tot != Float32(1.2345e33):
                                st[bidx, 5] = ptx.globaltimer()
                    if cutlass.const_expr(self.dbg):
                        if live:
                            col_s = EXPERTS + (u - G_ROUTER) * 4 + r2 % 4 + (r2 // 4) * I_S
                            dbg_t[tok, _sel(is_router, u * ROWS + r2, col_s)] = tot
                    if is_router:
                        # Router rows: the score that ranks the expert and score - bias, which weighs it.
                        sig = Float32(0.5) * cute.math.tanh(Float32(0.5) * tot) + Float32(0.5)
                        score = sig + bias_r
                        word = _pack(ptx.f32_bits(score - bias_r), ptx.f32_bits(score))
                        if live:
                            ptx.st_u64(
                                aux_a + Int64(u) * KEY_BLOCK + Int64(tok * KEY_ROW + r2 * 8),
                                word,
                            )
                        if cutlass.const_expr(self.prof):
                            if lane == 0:
                                st[bidx, 4] = ptx.globaltimer()
                    else:
                        # Shared rows. Rows 0 .. 3 are gate rows, the lanes four on their up rows; the
                        # products are rounded to BF16 before the activation, as a GEMM that stores BF16
                        # in front of a SwiGLU kernel leaves them.
                        g16 = ptx.bits_f32(ptx.bf16_bits(tot) << 16)
                        u16 = _bfly(g16, 4)
                        hb = ptx.swiglu_bf16(g16, u16)
                        hw = hb | (_bfly(hb, 1) << 16)
                        word3 = _pack(hw, _bfly(hw, 2))
                        if live & (r2 == 0):
                            ptx.st_u64(h.toint() + Int64(tok * I_S + (u - G_ROUTER) * 4) * 2, word3)
                        if cutlass.const_expr(self.prof):
                            if lane == 0:
                                st[bidx, 8] = ptx.globaltimer()
            if (u >= G_ROUTER) & (warp < self.FINW):
                # The shared rows of every token are stored: each lane fences its own stores, the finishing warps
                # meet, then the word.
                ptx.fence_gpu()
                ptx.warp_sync()
                if cutlass.const_expr(self.FINW > 1):
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.FINW * 32)
                if (warp == 0) & (lane == 0):
                    ptx.st_release_gpu_u32(h_ready.toint() + Int64(u - G_ROUTER) * 4, tag)
                    if cutlass.const_expr(self.prof):
                        st[bidx, 9] = ptx.globaltimer()
            if warp == 0:
                ptx.tc_fence_after()
                ptx.tmem_dealloc(tbase, Int32(self.TMEM_COLS))
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    st[bidx, 13] = ptx.globaltimer()

        if bidx >= C:
            # ================================================================================ a token's host
            if tidx == 0:
                bnd[1] = Int32(0)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.L2PF):
                # ``l2pf`` ("pack"): while the hop runs, the hosts start the shared expert's gate_up weights on their
                # way into the L2 (host t takes 1 / T of the lines), for the GEMM behind the hop on another stream.
                pf_lines = (2 * I_S * HID * 2) // 128
                pf_per = (pf_lines + T - 1) // T
                pf_first = (bidx - C) * pf_per
                for pf_i in range(tidx, pf_per, THREADS):
                    if pf_first + pf_i < pf_lines:
                        ptx.prefetch_l2(gu_w.toint() + Int64(pf_first + pf_i) * 128)
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.prof):
                if tidx == FW * 32:
                    st[bidx, 2] = ptx.globaltimer()
            tok_h = bidx - C
            if (warp >= FW) & (warp < FW + QW):
                # -------------------------------------------------------- the token's row to NVFP4
                # Lane l of quantizing warp q holds group 32 q + l: 16 elements, two 16-byte loads. In the
                # operations of ``fp4_quantize``: the scale e4m3(gsf * (amax * rcp(6))), and the elements
                # times rcp(f32(scale) * rcp(gsf)) rounded to E2M1, four bits each, the first lowest.
                qg = (warp - FW) * 32 + lane
                xq_a = x.toint() + Int64(tok_h * HID + qg * FP4_GROUP) * 2
                if cutlass.const_expr(self.hop):
                    # The token's x from the units' residual_out row and the 96 sums of squares (as the units).
                    col = Int64(qg * FP4_GROUP) * 2
                    g01 = ptx.ld_x2(gamma.toint() + col)
                    g23 = ptx.ld_x2(gamma.toint() + col + 16)
                    rr = _hop_rrms(sq_words, tok_h, lane, tag, eps_bits)
                    row_a = Int64(tok_h * HID * 2) + col
                    x01 = _hop_x8(
                        ptx.ld_vol_x2(residual_out.toint() + row_a),
                        _unpack4(g01[0]) + _unpack4(g01[1]),
                        rr,
                    )
                    x23 = _hop_x8(
                        ptx.ld_vol_x2(residual_out.toint() + row_a + 16),
                        _unpack4(g23[0]) + _unpack4(g23[1]),
                        rr,
                    )
                    ptx.st_x4(xq_a, x01[0], x01[1], x23[0], x23[1])
                    fv = _unpack4(x01[0]) + _unpack4(x01[1]) + _unpack4(x23[0]) + _unpack4(x23[1])
                    if cutlass.const_expr(self.prof):
                        if tidx == FW * 32:
                            st[bidx, 12] = ptx.globaltimer()
                else:
                    w01 = ptx.ld_vol_x2(xq_a)
                    w23 = ptx.ld_vol_x2(xq_a + 16)
                    fv = _unpack4(w01[0]) + _unpack4(w01[1]) + _unpack4(w23[0]) + _unpack4(w23[1])
                gsf = ptx.bits_f32(gsf_bits)
                sf, inv = ptx.nvfp4_scale(
                    ptx.abs_max_f32(fv), gsf, ptx.rcp_approx(gsf), ptx.rcp_approx(Float32(6.0))
                )
                q_lo = ptx.e2m1x8(fv[0:8], inv)
                q_hi = ptx.e2m1x8(fv[8:16], inv)
                ptx.st_u64(x_codes.toint() + Int64(tok_h * (HID // 2) + qg * 8), _pack(q_lo, q_hi))
                ptx.st_u8(x_sf.toint() + Int64(tok_h * N_GROUPS + qg), sf)
                # Every warp fences the part it stored; the word the routed kernel polls is stored once all
                # of them are through.
                ptx.fence_gpu()
                cute.arch.fence_proxy("async.global")
                cute.arch.barrier(barrier_id=7, number_of_threads=QW * 32)
                if tidx == FW * 32:
                    ptx.st_release_gpu_u32(x_ready.toint() + Int64(tok_h * 4), tag)
                    if cutlass.const_expr(self.prof):
                        if ptx.ld_u32(x_ready.toint() + Int64(tok_h * 4)) != Int32(0x12345678):
                            st[bidx, 10] = ptx.globaltimer()

            if cutlass.const_expr(self.PART == "pack"):
                # ``part="pack"``: the hop ranked the experts (``routing`` int32 [2, T, 8]: the ids, then the FP32
                # bits of the weights); warp 0's first eight lanes store the token's words of both hand-overs.
                if warp == 0:
                    if lane < TOPK:
                        r_at = routing.toint() + Int64(tok_h * TOPK + lane) * 4
                        r_id = ptx.ld_sys_u32(r_at)
                        r_w = ptx.ld_sys_u32(r_at + Int64(T * TOPK * 4))
                        wb = ptx.bf16x2_bits(ptx.bits_f32(r_w), Float32(0.0)) & Int32(0xFFFF)
                        ptx.st_relaxed_gpu_u32(
                            route_ids.toint() + Int64(tok_h * TOPK + lane) * 4, r_id | (tag << 26)
                        )
                        ptx.st_relaxed_gpu_u32(
                            route_idw.toint() + Int64(tok_h * TOPK + lane) * 4,
                            r_id | (wb << 10) | (tag << 26),
                        )
            else:
                # ------------------------------------------------------------ top 8 of the token's 256 router rows
                # Lane l of polling warp w holds the experts 64 w + 2 l and the next: two adjacent rows of a unit
                # CTA, one 16-byte load. A round of polling a token is 128 loads, and the hand-over ends a round
                # after the words are visible.
                e_a = (warp % FW) * 64 + 2 * lane
                ka = (
                    aux_a
                    + Int64(e_a // ROWS) * KEY_BLOCK
                    + Int64(tok_h * KEY_ROW + (e_a % ROWS) * 8)
                )
                kh0 = Int32(INT_MIN)
                kh1 = Int32(INT_MIN)
                ks0 = Int32(0)
                ks1 = Int32(0)
                if warp < FW:
                    kw = ptx.make_poll_x2(1, False, True)([ka], Int32(-1))
                    kh0 = _key(_hi(kw[0]))
                    kh1 = _key(_hi(kw[1]))
                    ks0 = _lo(kw[0])
                    ks1 = _lo(kw[1])
                    if cutlass.const_expr(self.prof):
                        if tidx == 0:
                            if ks1 != Int32(EMPTY_I32):
                                st[bidx, 1] = ptx.globaltimer()
                    # The best score of each half of the warp, for either row of a lane: 16 groups of 16 experts.
                    # The eighth best of the groups' best scores bounds the eighth best score from below.
                    g0 = kh0
                    g1 = kh1
                    for off in (8, 4, 2, 1):
                        o0 = _bfly(g0, off)
                        o1 = _bfly(g1, off)
                        g0 = _sel(o0 > g0, o0, g0)
                        g1 = _sel(o1 > g1, o1, g1)
                    if lane % 16 == 0:
                        gm[warp * 4 + lane // 16] = g0
                        gm[warp * 4 + 2 + lane // 16] = g1
                    cute.arch.barrier(barrier_id=2, number_of_threads=FW * 32)
                    g_l = _sel(lane < GROUPS, gm[lane % GROUPS], INT_MIN)
                    for gsrc in cutlass.range_constexpr(4):
                        gv = cute.arch.shuffle_sync(g0 if gsrc < 2 else g1, (gsrc % 2) * 16)
                        n_gt = cute.arch.popc(cute.arch.vote_ballot_sync(g_l > gv))
                        n_ge = cute.arch.popc(cute.arch.vote_ballot_sync(g_l >= gv))
                        if (n_gt < TOPK) & (n_ge >= TOPK):
                            if lane == 0:
                                bnd[0] = gv
                    cute.arch.barrier(barrier_id=2, number_of_threads=FW * 32)
                    bound = bnd[0]
                    if cutlass.const_expr(self.prof):
                        if tidx == 0:
                            if bound != Int32(0x12345678):
                                st[bidx, 3] = ptx.globaltimer()
                    # The rows at or above the bound are the candidates: a dozen or two unless scores tie.
                    m0 = cute.arch.vote_ballot_sync(kh0 >= bound)
                    m1 = cute.arch.vote_ballot_sync(kh1 >= bound)
                    n_mine = cute.arch.popc(m0) + cute.arch.popc(m1)
                    base = Int32(0)
                    if lane == 0:
                        base = ptx.atom_sh_add_u32(bnd.iterator.toint() + 4, n_mine)
                    base = cute.arch.shuffle_sync(base, 0)
                    below = (Int32(1) << lane) - 1
                    pos0 = base + cute.arch.popc(m0 & below)
                    if (kh0 >= bound) & (pos0 < CMAX):
                        cand[pos0 * 3] = kh0
                        cand[pos0 * 3 + 1] = e_a
                        cand[pos0 * 3 + 2] = ks0
                    pos1 = base + cute.arch.popc(m0) + cute.arch.popc(m1 & below)
                    if (kh1 >= bound) & (pos1 < CMAX):
                        cand[pos1 * 3] = kh1
                        cand[pos1 * 3 + 1] = e_a + 1
                        cand[pos1 * 3 + 2] = ks1
                # Every warp of the host ranks: the quantizing warps are through long before the router rows land.
                cute.arch.barrier(barrier_id=10, number_of_threads=THREADS)
                n_cand = bnd[1]
                if cutlass.const_expr(self.prof):
                    if tidx == 0:
                        if n_cand != Int32(0x12345678):
                            st[bidx, 5] = ptx.globaltimer()
                            st[bidx, 14] = Int64(n_cand)
                if n_cand <= CMAX:
                    # A warp per candidate counts the candidates ahead of it: that is its place among the eight.
                    c = warp
                    while c < n_cand:
                        m_h = cand[c * 3]
                        m_e = cand[c * 3 + 1]
                        m_s = cand[c * 3 + 2]
                        ahead = Int32(0)
                        j0 = Int32(0)
                        while j0 < n_cand:
                            jj = j0 + lane
                            jc = _sel(jj < n_cand, jj, 0)
                            ahead = ahead + cute.arch.popc(
                                cute.arch.vote_ballot_sync(
                                    (jj < n_cand)
                                    & _better(cand[jc * 3], cand[jc * 3 + 1], m_h, m_e)
                                )
                            )
                            j0 = j0 + 32
                        if ahead < TOPK:
                            if lane == 0:
                                sel[ahead * 2] = m_e
                                sel[ahead * 2 + 1] = m_s
                                # The routed kernel's word of this place, ahead of its weight.
                                ptx.st_relaxed_gpu_u32(
                                    route_ids.toint() + Int64(tok_h * TOPK + ahead) * 4,
                                    m_e | (tag << 26),
                                )
                        c = c + WARPS
                else:
                    if warp < FW:
                        # Too many equal scores: eight rounds, each taking the best row behind the previous one.
                        p_h = Int32(INT_MAX)
                        p_e = Int32(-1)
                        rnd = Int32(0)
                        while rnd < TOPK:
                            b_h = Int32(INT_MIN)
                            b_e = Int32(INT_MAX)
                            b_s = Int32(0)
                            take0 = _better(p_h, p_e, kh0, e_a) & _better(kh0, e_a, b_h, b_e)
                            b_h = _sel(take0, kh0, b_h)
                            b_e = _sel(take0, e_a, b_e)
                            b_s = _sel(take0, ks0, b_s)
                            take1 = _better(p_h, p_e, kh1, e_a + 1) & _better(
                                kh1, e_a + 1, b_h, b_e
                            )
                            b_h = _sel(take1, kh1, b_h)
                            b_e = _sel(take1, e_a + 1, b_e)
                            b_s = _sel(take1, ks1, b_s)
                            w_h = cute.arch.warp_redux_sync(b_h, "max")
                            w_e = cute.arch.warp_redux_sync(_sel(b_h == w_h, b_e, INT_MAX), "min")
                            if lane == 0:
                                wbest[warp * 2] = w_h
                                wbest[warp * 2 + 1] = w_e
                            cute.arch.barrier(barrier_id=2, number_of_threads=FW * 32)
                            lc = _sel(lane < FW, lane, 0)
                            l_h = _sel(lane < FW, wbest[lc * 2], INT_MIN)
                            l_e = _sel(lane < FW, wbest[lc * 2 + 1], INT_MAX)
                            p_h = cute.arch.warp_redux_sync(l_h, "max")
                            p_e = cute.arch.warp_redux_sync(_sel(l_h == p_h, l_e, INT_MAX), "min")
                            if (b_h == p_h) & (b_e == p_e):
                                sel[rnd * 2] = b_e
                                sel[rnd * 2 + 1] = b_s
                                ptx.st_relaxed_gpu_u32(
                                    route_ids.toint() + Int64(tok_h * TOPK + rnd) * 4,
                                    b_e | (tag << 26),
                                )
                            cute.arch.barrier(barrier_id=2, number_of_threads=FW * 32)
                            rnd = rnd + 1
                cute.arch.barrier(barrier_id=11, number_of_threads=THREADS)
                if warp == 0:
                    # Lane k writes the k-th expert with its weight (score - bias) * scale / (sum of the eight).
                    s_e = sel[(lane % TOPK) * 2]
                    if cutlass.const_expr(self.prof):
                        if lane == 0:
                            if s_e != Int32(0x12345678):
                                st[bidx, 6] = ptx.globaltimer()
                    s_s = _self(lane < TOPK, ptx.bits_f32(sel[(lane % TOPK) * 2 + 1]), 0.0)
                    wb = ptx.weight_bits_f32(s_s, _warp_sum(s_s), ptx.bits_f32(scale_bits))
                    if lane < TOPK:
                        # The words with the weights (id, weight bits, tag), which the routed kernel polls where
                        # it takes the weights.
                        ptx.st_relaxed_gpu_u32(
                            route_idw.toint() + Int64(tok_h * TOPK + lane) * 4,
                            s_e | (wb << 10) | (tag << 26),
                        )
                    if cutlass.const_expr(self.prof):
                        if lane == 0:
                            if wb != Int32(0x12345678):
                                st[bidx, 11] = ptx.globaltimer()
                if warp < FW:
                    # Behind the words, every polling warp empties what it read. (A barrier counts whole warps: the
                    # warp that stored the weights first waits for its lanes.)
                    ptx.warp_sync()
                    cute.arch.barrier(barrier_id=6, number_of_threads=FW * 32)
                    ptx.st_x2(ka, Int64(EMPTY64), Int64(EMPTY64))
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    st[bidx, 13] = ptx.globaltimer()


GlmMoeHead.kernel.set_name_prefix(
    GlmMoeHead.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
